#ifndef ONNX_SESSION_H
#define ONNX_SESSION_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <onnxruntime_c_api.h>

namespace ocr {

/* 推理设备类型。CPU 始终可用；CUDA 需要 onnxruntime_providers_cuda.dll；
   DIRECTML 需要 DirectML.dll（Windows）。 */
enum class DeviceType {
    CPU = 0,
    CUDA = 1,
    DIRECTML = 2,
};

/* 输出张量的轻量封装，接管 OrtValue 的所有权，只依赖 ONNX Runtime C API。
   对外保留与后处理代码一致的访问方式：
     GetTensorTypeAndShapeInfo().GetShape() / .GetElementType()
     GetTensorData<T>()                                 */
class Tensor {
public:
    /* 张量形状与元素类型的快照（首次查询时一次性读取）。 */
    class Info {
    public:
        Info() = default;
        Info(std::vector<int64_t> shape, ONNXTensorElementDataType type)
            : shape_(std::move(shape)), type_(type) {}

        const std::vector<int64_t>& GetShape() const { return shape_; }
        ONNXTensorElementDataType GetElementType() const { return type_; }

    private:
        std::vector<int64_t> shape_;
        ONNXTensorElementDataType type_ = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    };

    Tensor() = default;
    /* 接管 value 的所有权；api 用于后续的数据访问。 */
    Tensor(const OrtApi* api, OrtValue* value);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;
    ~Tensor();

    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    bool IsValid() const { return value_ != nullptr; }

    /* 通过 C API 读取张量形状与元素类型。 */
    Info GetTensorTypeAndShapeInfo() const;

    /* 张量数据的只读指针；T 必须与元素类型一致。 */
    template <typename T>
    const T* GetTensorData() const {
        if (value_ == nullptr) {
            return nullptr;
        }
        const void* data = nullptr;
        CheckStatus(api_->GetTensorData(value_, &data));
        return static_cast<const T*>(data);
    }

private:
    void CheckStatus(OrtStatus* status) const;
    void Reset();

    const OrtApi* api_ = nullptr;
    OrtValue* value_ = nullptr;
};

/* RAII wrapper around an ONNX Runtime inference session (C API only).
   Handles model loading, input/output name caching, and inference. */
class OnnxSession {
public:
    OnnxSession(const std::string& model_path,
                DeviceType device_type = DeviceType::CPU,
                int device_id = 0);
    ~OnnxSession();

    OnnxSession(const OnnxSession&) = delete;
    OnnxSession& operator=(const OnnxSession&) = delete;

    /* Run inference with a single input. `inputs` is a flat float vector; the
       input shape is described by `input_shape`. Returns the output tensor(s). */
    std::vector<Tensor> run(
        const std::vector<int64_t>& input_shape,
        const std::vector<float>& input_data);

    /* Run inference with multiple inputs. Each pair of (shape, data) forms one
       input tensor, in the same order as the model's input names. */
    std::vector<Tensor> run_multi(
        const std::vector<std::vector<int64_t>>& input_shapes,
        const std::vector<std::vector<float>>& input_data_list);

    std::vector<int64_t> get_input_shape(size_t index = 0) const;
    const std::string& get_input_name(size_t index = 0) const { return input_names_[index]; }
    const std::vector<std::string>& get_input_names() const { return input_names_; }
    const std::vector<std::string>& get_output_names() const { return output_names_; }

    /* Get custom metadata map from the model. */
    std::unordered_map<std::string, std::string> get_metadata() const;

private:
    /* OrtApi / OrtEnv 不能作为静态全局成员在 DllMain 期间构造——ORT 静态状态
       可能尚未初始化，会导致 DLL 加载失败(ERROR_DLL_INIT_FAILED 1114)。
       改为函数局部 static 惰性初始化：首次调用 OnnxSession 构造时才创建，
       若失败则抛出异常由 ocr_create 捕获并报告。 */
    static const OrtApi* api();
    static OrtEnv* env();

    const OrtApi* api_ = nullptr;
    OrtSession* session_ = nullptr;
    OrtMemoryInfo* memory_info_ = nullptr;
    /* 默认分配器由 ORT 持有，这里只借用，不释放。 */
    OrtAllocator* allocator_ = nullptr;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;
    std::vector<const char*> input_name_ptrs_;
    std::vector<const char*> output_name_ptrs_;
};

} // namespace ocr

#endif /* ONNX_SESSION_H */