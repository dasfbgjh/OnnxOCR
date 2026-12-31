#include "onnx_session.h"
#include "logger.h"

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifdef _MSC_VER
#include <dml_provider_factory.h>
#else
/* MinGW 环境缺少 DirectML.h 与 d3d12.h，无法包含 dml_provider_factory.h；
 * 该入口由 onnxruntime.dll 直接导出，这里按原始签名自行声明。 */
extern "C" OrtStatus *ORT_API_CALL OrtSessionOptionsAppendExecutionProvider_DML(
    OrtSessionOptions *options, int device_id );
#endif
#endif

namespace ocr {

namespace {

/* C API 返回错误时统一抛出 std::runtime_error。 */
void ThrowOnError( const OrtApi *api, OrtStatus *status ) {
    if ( status == nullptr ) {
        return;
    }
    std::string message = api->GetErrorMessage( status );
    api->ReleaseStatus( status );
    throw std::runtime_error( message );
}

/* 接管 OrtValue 的所有权。 */
struct ValueDeleter {
    const OrtApi *api;
    void operator()( OrtValue *value ) const {
        if ( value != nullptr ) {
            api->ReleaseValue( value );
        }
    }
};
using ValuePtr = std::unique_ptr<OrtValue, ValueDeleter>;

/* 接管 OrtSessionOptions 的所有权。 */
struct SessionOptionsDeleter {
    const OrtApi *api;
    void operator()( OrtSessionOptions *options ) const {
        if ( options != nullptr ) {
            api->ReleaseSessionOptions( options );
        }
    }
};
using SessionOptionsPtr = std::unique_ptr<OrtSessionOptions, SessionOptionsDeleter>;

/* 接管 OrtTypeInfo 的所有权。 */
struct TypeInfoDeleter {
    const OrtApi *api;
    void operator()( OrtTypeInfo *type_info ) const {
        if ( type_info != nullptr ) {
            api->ReleaseTypeInfo( type_info );
        }
    }
};
using TypeInfoPtr = std::unique_ptr<OrtTypeInfo, TypeInfoDeleter>;

/* 接管 OrtTensorTypeAndShapeInfo 的所有权。 */
struct TensorTypeAndShapeInfoDeleter {
    const OrtApi *api;
    void operator()( OrtTensorTypeAndShapeInfo *info ) const {
        if ( info != nullptr ) {
            api->ReleaseTensorTypeAndShapeInfo( info );
        }
    }
};
using TensorTypeAndShapeInfoPtr =
    std::unique_ptr<OrtTensorTypeAndShapeInfo, TensorTypeAndShapeInfoDeleter>;

/* 接管 OrtModelMetadata 的所有权。 */
struct ModelMetadataDeleter {
    const OrtApi *api;
    void operator()( OrtModelMetadata *metadata ) const {
        if ( metadata != nullptr ) {
            api->ReleaseModelMetadata( metadata );
        }
    }
};
using ModelMetadataPtr = std::unique_ptr<OrtModelMetadata, ModelMetadataDeleter>;

/* Run 的输出数组守卫：析构时释放尚未被 Tensor 取走的 OrtValue。
   数组本身由调用方（std::vector）持有，无需 AllocatorFree。 */
class OutputValueHolder {
public:
    OutputValueHolder( const OrtApi *api, size_t count )
        : api_( api ), values_( count, nullptr ) {
    }

    ~OutputValueHolder() {
        for ( auto &value : values_ ) {
            if ( value != nullptr ) {
                api_->ReleaseValue( value );
            }
        }
    }

    OutputValueHolder( const OutputValueHolder & ) = delete;
    OutputValueHolder &operator=( const OutputValueHolder & ) = delete;

    OrtValue **data() {
        return values_.data();
    }
    size_t size() const {
        return values_.size();
    }

    /* 把输出转成 Tensor 列表，OrtValue 所有权随 Tensor 转移。 */
    std::vector<Tensor> Take() {
        std::vector<Tensor> outputs;
        outputs.reserve( values_.size() );
        for ( auto &value : values_ ) {
            outputs.emplace_back( api_, value );
            value = nullptr;
        }
        return outputs;
    }

private:
    const OrtApi *api_;
    std::vector<OrtValue *> values_;
};

/* 查询张量形状与元素类型。 */
Tensor::Info ReadTensorInfo( const OrtApi *api, const OrtValue *value ) {
    if ( value == nullptr ) {
        return Tensor::Info();
    }

    OrtTensorTypeAndShapeInfo *raw_info = nullptr;
    ThrowOnError( api, api->GetTensorTypeAndShape( value, &raw_info ) );
    TensorTypeAndShapeInfoPtr info( raw_info, TensorTypeAndShapeInfoDeleter{ api } );

    size_t dim_count = 0;
    ThrowOnError( api, api->GetDimensionsCount( info.get(), &dim_count ) );
    std::vector<int64_t> shape( dim_count );
    if ( dim_count > 0 ) {
        ThrowOnError( api, api->GetDimensions( info.get(), shape.data(), dim_count ) );
    }

    ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    ThrowOnError( api, api->GetTensorElementType( info.get(), &type ) );

    return Tensor::Info( std::move( shape ), type );
}

} // namespace

/* 惰性获取 OrtApi 单例。函数局部 static 在首次调用 OnnxSession 构造时
   才初始化（C++11 线程安全），避免在 DllMain 期间触碰 ORT 运行时。 */
const OrtApi *OnnxSession::api() {
    static const OrtApi *api_instance = OrtGetApiBase()->GetApi( ORT_API_VERSION );
    return api_instance;
}

/* 惰性创建的共享 OrtEnv。日志级别设为 ERROR，屏蔽 paddle2onnx 导出模型
   遗留的标量形状警告（logical_and/fill_constant 等，ORT 会自动 lenient
   merge 兜底）。Env 有意不在进程退出时释放，避免静态析构顺序早于
   仍在销毁的 OnnxSession 而导致访问已释放的 Env。 */
OrtEnv *OnnxSession::env() {
    static OrtEnv *env_instance = [] {
        OrtEnv *created = nullptr;
        ThrowOnError( api(), api()->CreateEnv( ORT_LOGGING_LEVEL_ERROR, "ocr", &created ) );
        return created;
    }();
    return env_instance;
}

Tensor::Tensor( const OrtApi *api, OrtValue *value )
    : api_( api ), value_( value ) {
}

Tensor::Tensor( Tensor &&other ) noexcept
    : api_( other.api_ ), value_( other.value_ ) {
    other.value_ = nullptr;
}

Tensor &Tensor::operator=( Tensor &&other ) noexcept {
    if ( this != &other ) {
        Reset();
        api_ = other.api_;
        value_ = other.value_;
        other.value_ = nullptr;
    }
    return *this;
}

Tensor::~Tensor() {
    Reset();
}

void Tensor::Reset() {
    if ( value_ != nullptr && api_ != nullptr ) {
        api_->ReleaseValue( value_ );
    }
    value_ = nullptr;
}

void Tensor::CheckStatus( OrtStatus *status ) const {
    ThrowOnError( api_, status );
}

Tensor::Info Tensor::GetTensorTypeAndShapeInfo() const {
    return ReadTensorInfo( api_, value_ );
}

OnnxSession::OnnxSession( const std::string &model_path, DeviceType device_type, int device_id )
    : api_( api() ) {

    const char *device_name =
        device_type == DeviceType::CUDA       ? "CUDA"
        : device_type == DeviceType::DIRECTML ? "DirectML"
                                              : "CPU";
    OCR_LOG_INFO( "session", "loading model: %s (device=%s id=%d)",
                  model_path.c_str(), device_name, device_id );

    OrtEnv *ort_env = env();

    OrtSessionOptions *raw_opts = nullptr;
    ThrowOnError( api_, api_->CreateSessionOptions( &raw_opts ) );
    SessionOptionsPtr opts( raw_opts, SessionOptionsDeleter{ api_ } );

    ThrowOnError( api_, api_->SetIntraOpNumThreads( opts.get(), 4 ) );
    ThrowOnError( api_, api_->SetSessionGraphOptimizationLevel( opts.get(), ORT_ENABLE_ALL ) );
    ThrowOnError( api_, api_->SetSessionExecutionMode( opts.get(), ORT_SEQUENTIAL ) );
    ThrowOnError( api_, api_->EnableMemPattern( opts.get() ) );

    if ( device_type == DeviceType::CUDA ) {
        OrtCUDAProviderOptions cuda_opts{};
        cuda_opts.device_id = device_id;
        cuda_opts.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchDefault;
        ThrowOnError( api_, api_->SessionOptionsAppendExecutionProvider_CUDA( opts.get(), &cuda_opts ) );
    } else if ( device_type == DeviceType::DIRECTML ) {
#ifdef _WIN32
        ThrowOnError( api_, OrtSessionOptionsAppendExecutionProvider_DML( opts.get(), device_id ) );
#else
        throw std::runtime_error( "DirectML execution provider is only available on Windows" );
#endif
    }

#ifdef _WIN32
    std::wstring wide_path( model_path.begin(), model_path.end() );
    ThrowOnError( api_, api_->CreateSession( ort_env, wide_path.c_str(), opts.get(), &session_ ) );
#else
    ThrowOnError( api_, api_->CreateSession( ort_env, model_path.c_str(), opts.get(), &session_ ) );
#endif

    ThrowOnError( api_, api_->CreateCpuMemoryInfo( OrtArenaAllocator, OrtMemTypeDefault, &memory_info_ ) );
    ThrowOnError( api_, api_->GetAllocatorWithDefaultOptions( &allocator_ ) );

    // Cache input / output names
    size_t num_inputs = 0;
    size_t num_outputs = 0;
    ThrowOnError( api_, api_->SessionGetInputCount( session_, &num_inputs ) );
    ThrowOnError( api_, api_->SessionGetOutputCount( session_, &num_outputs ) );

    for ( size_t i = 0; i < num_inputs; ++i ) {
        char *name = nullptr;
        ThrowOnError( api_, api_->SessionGetInputName( session_, i, allocator_, &name ) );
        input_names_.emplace_back( name );
        ThrowOnError( api_, api_->AllocatorFree( allocator_, name ) );
    }
    for ( size_t i = 0; i < num_outputs; ++i ) {
        char *name = nullptr;
        ThrowOnError( api_, api_->SessionGetOutputName( session_, i, allocator_, &name ) );
        output_names_.emplace_back( name );
        ThrowOnError( api_, api_->AllocatorFree( allocator_, name ) );
    }

    input_name_ptrs_.reserve( input_names_.size() );
    for ( const auto &name : input_names_ ) {
        input_name_ptrs_.push_back( name.c_str() );
    }
    output_name_ptrs_.reserve( output_names_.size() );
    for ( const auto &name : output_names_ ) {
        output_name_ptrs_.push_back( name.c_str() );
    }

    OCR_LOG_INFO( "session", "model loaded: %s, inputs=%d, outputs=%d",
                  model_path.c_str(), static_cast<int>( num_inputs ), static_cast<int>( num_outputs ) );
}

OnnxSession::~OnnxSession() {
    if ( session_ != nullptr ) {
        api_->ReleaseSession( session_ );
        session_ = nullptr;
    }
    if ( memory_info_ != nullptr ) {
        api_->ReleaseMemoryInfo( memory_info_ );
        memory_info_ = nullptr;
    }
}

std::vector<Tensor> OnnxSession::run(
    const std::vector<int64_t> &input_shape,
    const std::vector<float> &input_data ) {

    auto t0 = std::chrono::steady_clock::now();

    OrtValue *raw_input = nullptr;
    ThrowOnError( api_, api_->CreateTensorWithDataAsOrtValue(
                            memory_info_,
                            const_cast<float *>( input_data.data() ),
                            input_data.size() * sizeof( float ),
                            input_shape.data(),
                            input_shape.size(),
                            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                            &raw_input ) );
    ValuePtr input_tensor( raw_input, ValueDeleter{ api_ } );

    std::vector<const OrtValue *> input_values = { input_tensor.get() };
    OutputValueHolder output_values( api_, output_name_ptrs_.size() );

    ThrowOnError( api_, api_->Run(
                            session_,
                            nullptr,
                            input_name_ptrs_.data(),
                            input_values.data(),
                            input_values.size(),
                            output_name_ptrs_.data(),
                            output_name_ptrs_.size(),
                            output_values.data() ) );

    auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0 )
                  .count();
    OCR_LOG_TRACE( "session", "run: inference took %lld ms", static_cast<long long>( dt ) );

    return output_values.Take();
}

std::vector<Tensor> OnnxSession::run_multi(
    const std::vector<std::vector<int64_t>> &input_shapes,
    const std::vector<std::vector<float>> &input_data_list ) {

    auto t0 = std::chrono::steady_clock::now();

    std::vector<ValuePtr> input_tensors;
    input_tensors.reserve( input_shapes.size() );
    for ( size_t i = 0; i < input_shapes.size(); ++i ) {
        OrtValue *raw_input = nullptr;
        ThrowOnError( api_, api_->CreateTensorWithDataAsOrtValue(
                                memory_info_,
                                const_cast<float *>( input_data_list[i].data() ),
                                input_data_list[i].size() * sizeof( float ),
                                input_shapes[i].data(),
                                input_shapes[i].size(),
                                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                &raw_input ) );
        input_tensors.emplace_back( raw_input, ValueDeleter{ api_ } );
    }

    std::vector<const OrtValue *> input_values;
    input_values.reserve( input_tensors.size() );
    for ( const auto &tensor : input_tensors ) {
        input_values.push_back( tensor.get() );
    }

    OutputValueHolder output_values( api_, output_name_ptrs_.size() );

    ThrowOnError( api_, api_->Run(
                            session_,
                            nullptr,
                            input_name_ptrs_.data(),
                            input_values.data(),
                            input_values.size(),
                            output_name_ptrs_.data(),
                            output_name_ptrs_.size(),
                            output_values.data() ) );

    auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0 )
                  .count();
    OCR_LOG_TRACE( "session", "run_multi: inference took %lld ms", static_cast<long long>( dt ) );

    return output_values.Take();
}

std::vector<int64_t> OnnxSession::get_input_shape( size_t index ) const {
    OrtTypeInfo *raw_type_info = nullptr;
    ThrowOnError( api_, api_->SessionGetInputTypeInfo( session_, index, &raw_type_info ) );
    TypeInfoPtr type_info( raw_type_info, TypeInfoDeleter{ api_ } );

    const OrtTensorTypeAndShapeInfo *tensor_info = nullptr;
    ThrowOnError( api_, api_->CastTypeInfoToTensorInfo( type_info.get(), &tensor_info ) );

    size_t dim_count = 0;
    ThrowOnError( api_, api_->GetDimensionsCount( tensor_info, &dim_count ) );
    std::vector<int64_t> shape( dim_count );
    if ( dim_count > 0 ) {
        ThrowOnError( api_, api_->GetDimensions( tensor_info, shape.data(), dim_count ) );
    }
    return shape;
}

std::unordered_map<std::string, std::string> OnnxSession::get_metadata() const {
    std::unordered_map<std::string, std::string> result;

    OrtModelMetadata *raw_metadata = nullptr;
    ThrowOnError( api_, api_->SessionGetModelMetadata( session_, &raw_metadata ) );
    ModelMetadataPtr metadata( raw_metadata, ModelMetadataDeleter{ api_ } );

    char **keys = nullptr;
    int64_t num_keys = 0;
    ThrowOnError( api_, api_->ModelMetadataGetCustomMetadataMapKeys(
                            metadata.get(), allocator_, &keys, &num_keys ) );

    for ( int64_t i = 0; i < num_keys; ++i ) {
        char *value = nullptr;
        ThrowOnError( api_, api_->ModelMetadataLookupCustomMetadataMap(
                                metadata.get(), allocator_, keys[i], &value ) );
        if ( value != nullptr ) {
            result[keys[i]] = value;
            ThrowOnError( api_, api_->AllocatorFree( allocator_, value ) );
        }
        ThrowOnError( api_, api_->AllocatorFree( allocator_, keys[i] ) );
    }
    if ( keys != nullptr ) {
        ThrowOnError( api_, api_->AllocatorFree( allocator_, keys ) );
    }

    return result;
}

} // namespace ocr