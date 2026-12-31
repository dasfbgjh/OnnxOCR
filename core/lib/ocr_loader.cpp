#include "ocr_loader.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ocr {

// ---- 平台辅助函数 ----
#ifdef OCR_DYNAMIC_LOADER
#ifdef _WIN32

static std::string extract_dir( const std::string &path ) {
    size_t pos = path.find_last_of( "/\\" );
    if ( pos == std::string::npos )
        return ".";
    return path.substr( 0, pos );
}

static void *platform_load( const std::string &path ) {
    std::string p = path.empty() ? std::string( "OnnxOCR.dll" ) : path;
    std::string dir = extract_dir( p );

    std::wstring wDir( dir.begin(), dir.end() );

    HMODULE h = nullptr;

#if _WIN32_WINNT >= 0x0602
    typedef DLL_DIRECTORY_COOKIE( WINAPI * AddDllDirectory_t )( PCWSTR );
    typedef BOOL( WINAPI * RemoveDllDirectory_t )( DLL_DIRECTORY_COOKIE );

    HMODULE k32 = GetModuleHandleA( "kernel32.dll" );
    auto pAdd = reinterpret_cast<AddDllDirectory_t>(
        GetProcAddress( k32, "AddDllDirectory" ) );
    auto pRemove = reinterpret_cast<RemoveDllDirectory_t>(
        GetProcAddress( k32, "RemoveDllDirectory" ) );

    if ( pAdd ) {
        DLL_DIRECTORY_COOKIE cookie = pAdd( wDir.c_str() );
        if ( cookie == 0 )
            return nullptr;
        h = LoadLibraryExA( p.c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                LOAD_LIBRARY_SEARCH_DEFAULT_DIRS );
        if ( !h && pRemove )
            pRemove( cookie );
    } else {
        std::string oldDir;
        char buf[MAX_PATH] = {};
        if ( GetDllDirectoryA( MAX_PATH, buf ) )
            oldDir = buf;
        SetDllDirectoryA( dir.c_str() );
        h = LoadLibraryA( p.c_str() );
        SetDllDirectoryA( oldDir.empty() ? nullptr : oldDir.c_str() );
    }
#else
    std::string oldDir;
    char buf[MAX_PATH] = {};
    if ( GetDllDirectoryA( MAX_PATH, buf ) )
        oldDir = buf;
    SetDllDirectoryA( dir.c_str() );
    h = LoadLibraryA( p.c_str() );
    SetDllDirectoryA( oldDir.empty() ? nullptr : oldDir.c_str() );
#endif

    return reinterpret_cast<void *>( h );
}

static void platform_unload( void *handle ) {
    if ( handle )
        FreeLibrary( reinterpret_cast<HMODULE>( handle ) );
}

static void *platform_resolve( void *handle, const char *name ) {
    if ( !handle )
        return nullptr;
    return reinterpret_cast<void *>( GetProcAddress( reinterpret_cast<HMODULE>( handle ), name ) );
}

static std::string platform_error() {
    DWORD err = GetLastError();
    if ( err == 0 )
        return "no error";
    LPSTR buf = nullptr;
    FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, err, MAKELANGID( LANG_NEUTRAL, SUBLANG_DEFAULT ),
        reinterpret_cast<LPSTR>( &buf ), 0, nullptr );
    std::string msg( buf ? buf : "unknown error" );
    if ( buf )
        LocalFree( buf );
    return msg;
}
#else
static void *platform_load( const std::string &path ) {
    std::string p;
    if ( path.empty() ) {
#if defined( __APPLE__ )
        p = "libOnnxOCR.dylib";
#else
        p = "libOnnxOCR.so";
#endif
    } else {
        p = path;
    }
    return dlopen( p.c_str(), RTLD_NOW | RTLD_GLOBAL );
}

static void platform_unload( void *handle ) {
    if ( handle )
        dlclose( handle );
}

static void *platform_resolve( void *handle, const char *name ) {
    if ( !handle )
        return nullptr;
    return dlsym( handle, name );
}

static std::string platform_error() {
    const char *err = dlerror();
    return err ? err : "no error";
}
#endif
#endif
// ---- OcrLoader ----

OcrLoader::OcrLoader( const std::string &lib_path ) {
#ifdef OCR_DYNAMIC_LOADER
    lib_handle_ = platform_load( lib_path );
    if ( !lib_handle_ ) {
        throw LoaderError(
            "failed to load OnnxOCR library '" +
            ( lib_path.empty() ? std::string( "default" ) : lib_path ) +
            "': " + platform_error() );
    }

    try {
        resolve_symbols();
    } catch ( ... ) {
        platform_unload( lib_handle_ );
        lib_handle_ = nullptr;
        throw;
    }
#else
    resolve_symbols();
#endif
}

OcrLoader::~OcrLoader() {
#ifdef OCR_DYNAMIC_LOADER
    if ( lib_handle_ ) {
        platform_unload( lib_handle_ );
        lib_handle_ = nullptr;
    }
#endif
}

void OcrLoader::resolve_symbols() {
#ifdef OCR_DYNAMIC_LOADER
#define RESOLVE_SYMBOL( name ) resolve( #name, reinterpret_cast<void **>( &name##_fn_ ) )
    auto resolve = [this]( const char *name, void **target ) {
        *target = platform_resolve( lib_handle_, name );
        if ( !*target ) {
            throw LoaderError(
                std::string( "failed to resolve symbol '" ) + name +
                "': " + platform_error() );
        }
    };
#else
#define RESOLVE_SYMBOL( name ) name##_fn_ = ::name
#endif

    RESOLVE_SYMBOL( ocr_last_error );
    RESOLVE_SYMBOL( ocr_version );

    // 日志API
    RESOLVE_SYMBOL( ocr_set_log_level );
    RESOLVE_SYMBOL( ocr_get_log_level );
    RESOLVE_SYMBOL( ocr_set_log_callback );

    // OCR API
    RESOLVE_SYMBOL( ocr_create );
    RESOLVE_SYMBOL( ocr_destroy );
    RESOLVE_SYMBOL( ocr_run );
    RESOLVE_SYMBOL( ocr_run_file );
    RESOLVE_SYMBOL( ocr_free_results );

    // 车牌识别API
    RESOLVE_SYMBOL( plate_create );
    RESOLVE_SYMBOL( plate_destroy );
    RESOLVE_SYMBOL( plate_run );
    RESOLVE_SYMBOL( plate_run_file );
    RESOLVE_SYMBOL( plate_free_results );

    // 表格识别API
    RESOLVE_SYMBOL( table_create );
    RESOLVE_SYMBOL( table_destroy );
    RESOLVE_SYMBOL( table_run );
    RESOLVE_SYMBOL( table_run_file );
    RESOLVE_SYMBOL( table_free_result );

    // 版面分析统一API
    RESOLVE_SYMBOL( doclayout_yolo_create );
    RESOLVE_SYMBOL( doclayout_yolo_destroy );
    RESOLVE_SYMBOL( doclayout_yolo_run );
    RESOLVE_SYMBOL( doclayout_yolo_run_file );
    RESOLVE_SYMBOL( doc_layout_free_results );

    // 图像裁剪API
    RESOLVE_SYMBOL( ocr_crop_image_file );

    // 图像显示API
    RESOLVE_SYMBOL( image_show_rects );
    RESOLVE_SYMBOL( image_show_rects_file );

#undef RESOLVE_SYMBOL
}

} // namespace ocr