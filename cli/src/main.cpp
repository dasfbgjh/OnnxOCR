#include "OcrCliConfig.h"
#include "OcrCliEngine.h"
#include "HtmlResultWriter.h"
#include "ocr.h"

#include "cli11/CLI11.hpp"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

#ifdef _WIN32
static std::wstring utf8ToWide( const std::string &s ) {
    if ( s.empty() )
        return std::wstring();
    int len = ::MultiByteToWideChar( CP_UTF8, 0, s.c_str(), static_cast<int>( s.size() ), nullptr, 0 );
    if ( len <= 0 )
        return std::wstring();
    std::wstring w( static_cast<size_t>( len ), L'\0' );
    ::MultiByteToWideChar( CP_UTF8, 0, s.c_str(), static_cast<int>( s.size() ), w.data(), len );
    return w;
}

static std::wstring ansiToWide( const std::string &s ) {
    if ( s.empty() )
        return std::wstring();
    int len = ::MultiByteToWideChar( CP_ACP, 0, s.c_str(), static_cast<int>( s.size() ), nullptr, 0 );
    if ( len <= 0 )
        return std::wstring();
    std::wstring w( static_cast<size_t>( len ), L'\0' );
    ::MultiByteToWideChar( CP_ACP, 0, s.c_str(), static_cast<int>( s.size() ), w.data(), len );
    return w;
}

static std::string wideToUtf8( const std::wstring &w ) {
    if ( w.empty() )
        return std::string();
    int len = ::WideCharToMultiByte( CP_UTF8, 0, w.c_str(), static_cast<int>( w.size() ),
                                     nullptr, 0, nullptr, nullptr );
    if ( len <= 0 )
        return std::string();
    std::string s( static_cast<size_t>( len ), '\0' );
    ::WideCharToMultiByte( CP_UTF8, 0, w.c_str(), static_cast<int>( w.size() ),
                           s.data(), len, nullptr, nullptr );
    return s;
}
#endif

// 路径转为 UTF-8 文本，用于控制台输出与 HTML/JSON 结果，避免中文文件名乱码
static std::string pathToUtf8( const fs::path &p ) {
#ifdef _WIN32
    return wideToUtf8( p.native() );
#else
    return p.string();
#endif
}

// 判断字符串是否为合法的 UTF-8 编码
static bool isValidUtf8( const std::string &s ) {
    size_t i = 0;
    while ( i < s.size() ) {
        unsigned char c = static_cast<unsigned char>( s[i] );
        if ( c < 0x80 ) {
            i += 1;
            continue;
        }
        size_t need = 0;
        if ( ( c & 0xE0 ) == 0xC0 )
            need = 1;
        else if ( ( c & 0xF0 ) == 0xE0 )
            need = 2;
        else if ( ( c & 0xF8 ) == 0xF0 )
            need = 3;
        else
            return false;
        if ( i + need >= s.size() )
            return false;
        for ( size_t k = 1; k <= need; k++ ) {
            unsigned char cc = static_cast<unsigned char>( s[i + k] );
            if ( ( cc & 0xC0 ) != 0x80 )
                return false;
        }
        i += need + 1;
    }
    return true;
}

// 命令行输入的路径转为 fs::path：合法 UTF-8 按 UTF-8 解释，否则按系统 ANSI 解释
static fs::path inputToPath( const std::string &raw ) {
#ifdef _WIN32
    return fs::path( isValidUtf8( raw ) ? utf8ToWide( raw ) : ansiToWide( raw ) );
#else
    return fs::path( raw );
#endif
}

static fs::path getExeDir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW( nullptr, buf, MAX_PATH );
    if ( len > 0 && len < MAX_PATH ) {
        fs::path p( buf );
        return p.parent_path();
    }
#endif
    return fs::current_path();
}

static std::string formatMs( int64_t ms ) {
    if ( ms <= 0 )
        return "--";
    auto s = ms / 1000;
    if ( s < 60 )
        return std::to_string( s ) + "秒";
    auto m = s / 60;
    auto rs = s % 60;
    if ( m < 60 )
        return std::to_string( m ) + "分" + std::to_string( rs ) + "秒";
    auto h = m / 60;
    auto rm = m % 60;
    return std::to_string( h ) + "时" + std::to_string( rm ) + "分" + std::to_string( rs ) + "秒";
}

static fs::path resolveModelDir( const fs::path &exeDir ) {
    std::vector<fs::path> candidates;
    candidates.push_back( exeDir / "models" );
    for ( const auto &c : candidates ) {
        std::error_code ec;
        if ( fs::is_directory( c, ec ) )
            return c;
    }
    return candidates.front();
}

static bool isImageFile( const fs::path &p ) {
    std::string ext = p.extension().string();
    std::transform( ext.begin(), ext.end(), ext.begin(),
                    []( unsigned char c ) { return static_cast<char>( std::tolower( c ) ); } );
    static const char *exts[] = { ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp" };
    for ( const char *e : exts )
        if ( ext == e )
            return true;
    return false;
}

static std::vector<fs::path> collectImageFiles( const std::vector<std::string> &inputs ) {
    std::vector<fs::path> out;
    for ( const auto &input : inputs ) {
        fs::path inputPath = inputToPath( input );
        std::error_code ec;
        if ( fs::is_directory( inputPath, ec ) ) {
            std::vector<fs::path> found;
            std::error_code iterEc;
            for ( const auto &entry : fs::recursive_directory_iterator(
                      inputPath, fs::directory_options::skip_permission_denied, iterEc ) ) {
                if ( iterEc )
                    break;
                if ( !entry.is_regular_file() )
                    continue;
                if ( !isImageFile( entry.path() ) )
                    continue;
                found.push_back( entry.path() );
            }
            std::sort( found.begin(), found.end(), []( const fs::path &a, const fs::path &b ) {
                return pathToUtf8( a ) < pathToUtf8( b );
            } );
            if ( found.empty() )
                std::cerr << "警告: 目录中未找到图片文件: " << pathToUtf8( inputPath ) << std::endl;
            out.insert( out.end(), found.begin(), found.end() );
        } else if ( !fs::exists( inputPath, ec ) ) {
            std::cerr << "警告: 文件不存在，跳过: " << pathToUtf8( inputPath ) << std::endl;
        } else {
            out.push_back( inputPath );
        }
    }
    return out;
}

static bool writeJsonToFile( const fs::path &path, const std::vector<HtmlResultItem> &results ) {
    int successCount = 0;
    int failCount = 0;
    json files = json::array();
    for ( const auto &r : results ) {
        json item;
        item["file"] = r.filePath;
        item["name"] = r.fileName;
        if ( r.error.empty() ) {
            item["result"] = r.data;
            successCount++;
        } else {
            item["error"] = r.error;
            failCount++;
        }
        files.push_back( std::move( item ) );
    }

    json root;
    root["summary"] = { { "total", static_cast<int>( results.size() ) },
                        { "success", successCount },
                        { "failure", failCount } };
    root["files"] = std::move( files );

    std::string text = root.dump( 2, ' ', false, json::error_handler_t::replace );
    std::ofstream ofs( path, std::ios::binary );
    if ( !ofs.is_open() )
        return false;
    ofs << text << std::endl;
    return true;
}

// 从图片块的 box（四点多边形）计算外接矩形，返回像素坐标
static bool figureBoxToRect( const json &box, int &x1, int &y1, int &x2, int &y2 ) {
    if ( !box.is_array() || box.empty() )
        return false;

    float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
    for ( const auto &pt : box ) {
        if ( !pt.is_object() || !pt.contains( "x" ) || !pt.contains( "y" ) )
            return false;
        float px = pt.value( "x", 0.0f );
        float py = pt.value( "y", 0.0f );
        minX = std::min( minX, px );
        minY = std::min( minY, py );
        maxX = std::max( maxX, px );
        maxY = std::max( maxY, py );
    }
    if ( maxX <= minX || maxY <= minY )
        return false;

    x1 = static_cast<int>( std::floor( minX ) );
    y1 = static_cast<int>( std::floor( minY ) );
    x2 = static_cast<int>( std::ceil( maxX ) );
    y2 = static_cast<int>( std::ceil( maxY ) );
    return x2 > x1 && y2 > y1;
}

static void printModels( OcrCliEngine &engine ) {
    std::cout << "\n=== 可用模型列表 ===\n";

    std::cout << "\n[文本识别模型]\n";
    const auto &textModels = engine.getTextModels();
    if ( textModels.empty() ) {
        std::cout << "  (无)\n";
    } else {
        for ( size_t i = 0; i < textModels.size(); i++ )
            std::cout << "  " << ( i + 1 ) << ". " << textModels[i].id << "\n";
    }

    std::cout << "\n[角度检测模型]\n";
    const auto &clsModels = engine.getClsModels();
    if ( clsModels.empty() ) {
        std::cout << "  (无)\n";
    } else {
        for ( size_t i = 0; i < clsModels.size(); i++ ) {
            std::string mode = ( clsModels[i].clsModelType == 2 ) ? "方向检测" : "角度分类";
            std::cout << "  " << ( i + 1 ) << ". " << clsModels[i].id << " [" << mode << "]\n";
        }
    }

    std::cout << "\n[版面分析模型]\n";
    const auto &layoutModels = engine.getLayoutModels();
    if ( layoutModels.empty() ) {
        std::cout << "  (无)\n";
    } else {
        for ( size_t i = 0; i < layoutModels.size(); i++ )
            std::cout << "  " << ( i + 1 ) << ". " << layoutModels[i].id << "\n";
    }

    std::cout << "\n[表格识别模型]\n";
    const auto &tableModels = engine.getTableModels();
    if ( tableModels.empty() ) {
        std::cout << "  (无)\n";
    } else {
        for ( size_t i = 0; i < tableModels.size(); i++ ) {
            std::string type = ( tableModels[i].modelType == 1 ) ? "有线" : "无线";
            std::cout << "  " << ( i + 1 ) << ". " << tableModels[i].id << " [" << type << "]\n";
        }
    }

    std::cout << "\n[车牌识别模型]\n";
    const auto &plateModels = engine.getPlateModels();
    if ( plateModels.empty() ) {
        std::cout << "  (无)\n";
    } else {
        for ( size_t i = 0; i < plateModels.size(); i++ )
            std::cout << "  " << ( i + 1 ) << ". " << plateModels[i].id << "\n";
    }

    std::cout << "\n";
}

static int deviceTypeFromString( const std::string &device ) {
    if ( device == "gpu" )
        return OCR_DEVICE_GPU;
    if ( device == "directml" )
        return OCR_DEVICE_DIRECTML;
    return OCR_DEVICE_CPU;
}

static int runMain( int argc, char *argv[] ) {
    CLI::App app{ "图片批量OCR命令行工具" };
    app.set_version_flag( "-V,--version", OCR_VERSION );

    std::string configPath;
    app.add_option( "-c,--config", configPath, "配置JSON文件路径" );

    std::string modelRoot;
    app.add_option( "--model-root", modelRoot, "模型根目录（覆盖配置文件中的modelRoot）" );

    std::string textModelId;
    app.add_option( "--text-model", textModelId, "文本识别模型ID（覆盖配置文件）" );

    std::string clsModelId;
    app.add_option( "--cls-model", clsModelId, "角度检测模型ID（覆盖配置文件）" );

    std::string layoutModelId;
    app.add_option( "--layout-model", layoutModelId, "版面分析模型ID（覆盖配置文件）" );

    std::string mode;
    app.add_option( "--mode", mode, "识别模式: doc(文档) / table(表格) / plate(车牌)" )->check( []( const std::string &v ) -> std::string {
        if ( v != "doc" && v != "table" && v != "plate" )
            return "模式必须是 doc/table/plate";
        return {};
    } );

    std::string tableAlgo;
    app.add_option( "--table-algo", tableAlgo, "表格算法: wireless/wired/combined" )->check( []( const std::string &v ) -> std::string {
        if ( v != "wireless" && v != "wired" && v != "combined" )
            return "表格算法必须是 wireless/wired/combined";
        return {};
    } );

    std::string tableModelId;
    app.add_option( "--table-model", tableModelId, "表格模型ID" );

    std::string tableClsModel;
    app.add_option( "--table-cls-model", tableClsModel, "表格分类模型文件路径（combined 模式）" );

    std::string tableWiredModel;
    app.add_option( "--table-wired-model", tableWiredModel, "有线表格模型ID（combined 模式）" );

    std::string tableWirelessModel;
    app.add_option( "--table-wireless-model", tableWirelessModel, "无线表格模型ID（combined 模式）" );

    std::string plateModelId;
    app.add_option( "--plate-model", plateModelId, "车牌模型ID" );

    std::string deviceStr;
    app.add_option( "--device", deviceStr, "推理设备: cpu/gpu/directml（覆盖配置文件）" )->check( []( const std::string &v ) -> std::string {
        if ( v != "cpu" && v != "gpu" && v != "directml" )
            return "设备必须是 cpu/gpu/directml";
        return {};
    } );

    int deviceId = -1;
    app.add_option( "--device-id", deviceId, "设备ID（CUDA显卡编号或DirectML适配器序号，默认0）" );

    std::string outputPath;
    app.add_option( "-o,--output", outputPath, "输出HTML文件路径（默认: ocr_results.html）" );

    std::string jsonPath;
    app.add_option( "--json", jsonPath, "同时输出JSON结果文件路径" );

    bool verbose = false;
    app.add_flag( "-v,--verbose", verbose, "输出OCR引擎调试日志" );

    bool listModels = false;
    app.add_flag( "--list-models", listModels, "列出可用模型并退出" );

    bool genConfig = false;
    app.add_flag( "--gen-config", genConfig, "生成默认配置文件并退出" );

    std::vector<std::string> imageFiles;
    app.add_option( "images", imageFiles, "图片文件或目录路径（目录将递归扫描图片）" );

    try {
        app.parse( argc, argv );
    } catch ( const CLI::ParseError &e ) {
        return app.exit( e );
    }

    fs::path exeDirPath = getExeDir();
    std::string exeDir = pathToUtf8( exeDirPath );
    std::string defaultModelDir = pathToUtf8( resolveModelDir( exeDirPath ) );
    fs::path configFilePath =
        configPath.empty() ? ( exeDirPath / "ocr.json" ) : inputToPath( configPath );
    std::string configPathDisplay = pathToUtf8( configFilePath );

    // Generate default config
    if ( genConfig ) {
        OcrCliConfig defaultCfg;
        defaultCfg.modelRoot = defaultModelDir;
        std::string err;
        if ( saveConfigToFile( configFilePath, defaultCfg, err ) ) {
            std::cout << "已生成默认配置文件: " << configPathDisplay << std::endl;
            return 0;
        } else {
            std::cerr << "生成配置文件失败: " << err << std::endl;
            return 1;
        }
    }

    // Load config: if not specified, default to <exeDir>/ocr.json
    // If file doesn't exist or format error, create with defaults
    OcrCliConfig cfg;
    if ( fs::exists( configFilePath ) ) {
        std::string err;
        if ( !loadConfigFromFile( configFilePath, cfg, err ) ) {
            std::cerr << "配置文件格式错误(" << configPathDisplay << "): " << err
                      << "，将使用默认配置并重新生成" << std::endl;
            cfg = OcrCliConfig();
            cfg.modelRoot = defaultModelDir;
            std::string saveErr;
            saveConfigToFile( configFilePath, cfg, saveErr );
        }
    } else {
        cfg = OcrCliConfig();
        cfg.modelRoot = defaultModelDir;
        std::string saveErr;
        saveConfigToFile( configFilePath, cfg, saveErr );
        std::cout << "配置文件不存在，已生成默认配置: " << configPathDisplay << std::endl;
    }

    // CLI args override config
    if ( !modelRoot.empty() )
        cfg.modelRoot = pathToUtf8( inputToPath( modelRoot ) );
    if ( !textModelId.empty() )
        cfg.textModel = textModelId;
    if ( !clsModelId.empty() )
        cfg.clsModel = clsModelId;
    if ( !layoutModelId.empty() )
        cfg.layoutModel = layoutModelId;
    if ( !mode.empty() )
        cfg.mode = mode;
    if ( !tableAlgo.empty() )
        cfg.tableAlgo = tableAlgo;
    if ( !tableModelId.empty() )
        cfg.tableModel = tableModelId;
    if ( !tableClsModel.empty() )
        cfg.tableClsModel = pathToUtf8( inputToPath( tableClsModel ) );
    if ( !tableWiredModel.empty() )
        cfg.tableWiredModel = tableWiredModel;
    if ( !tableWirelessModel.empty() )
        cfg.tableWirelessModel = tableWirelessModel;
    if ( !plateModelId.empty() )
        cfg.plateModel = plateModelId;
    if ( !deviceStr.empty() )
        cfg.device = deviceStr;
    if ( deviceId >= 0 )
        cfg.deviceId = deviceId;

    // Determine model dir
    if ( cfg.modelRoot.empty() ) {
        cfg.modelRoot = defaultModelDir;
    }

    // Create engine: exeDir for DLL, modelRoot for models
    OcrCliEngine engine( exeDir, cfg.modelRoot );
    engine.setLogLevel( verbose ? OCR_LOG_DEBUG : OCR_LOG_WARN );

    // List models
    if ( listModels ) {
        printModels( engine );
        return 0;
    }

    // Validate images
    if ( imageFiles.empty() ) {
        std::cerr << "错误: 未指定图片文件。用法: ocr-cli [选项] <图片或目录> [图片或目录] ..." << std::endl;
        std::cerr << "运行 ocr-cli --help 查看帮助" << std::endl;
        return 1;
    }

    std::vector<fs::path> validFiles = collectImageFiles( imageFiles );
    if ( validFiles.empty() ) {
        std::cerr << "错误: 没有有效的图片文件" << std::endl;
        return 1;
    }

    // Build run param
    OcrCliRunParam param;
    param.deviceType = deviceTypeFromString( cfg.device );
    param.deviceId = cfg.deviceId;
    param.maxSideLen = cfg.maxSideLen;
    param.limitType = cfg.limitType;
    param.boxScoreThresh = cfg.boxScoreThresh;
    param.boxThresh = cfg.boxThresh;
    param.unClipRatio = cfg.unClipRatio;
    param.useDilation = cfg.dilation;
    param.scoreMode = cfg.scoreMode;
    param.boxType = cfg.boxType;
    param.useSpaceChar = cfg.spaceChar;
    param.recBatchNum = cfg.recBatchNum;
    param.dropScore = cfg.dropScore;
    param.clsBatchNum = cfg.clsBatchNum;
    param.clsThresh = cfg.clsThresh;

    // Auto-select default models if not specified
    if ( cfg.textModel.empty() && !engine.getTextModels().empty() )
        cfg.textModel = engine.getTextModels()[0].id;
    if ( cfg.clsModel.empty() && !engine.getClsModels().empty() )
        cfg.clsModel = engine.getClsModels()[0].id;
    if ( cfg.layoutModel.empty() && cfg.mode == "doc" && !engine.getLayoutModels().empty() )
        cfg.layoutModel = engine.getLayoutModels()[0].id;
    if ( cfg.plateModel.empty() && !engine.getPlateModels().empty() )
        cfg.plateModel = engine.getPlateModels()[0].id;

    // Auto-select table model based on algo
    if ( cfg.mode != "plate" && !cfg.tableAlgo.empty() ) {
        const auto &tableModels = engine.getTableModels();
        if ( cfg.tableAlgo == "wired" ) {
            if ( cfg.tableWiredModel.empty() ) {
                for ( const auto &m : tableModels ) {
                    if ( m.modelType == 1 ) {
                        cfg.tableWiredModel = m.id;
                        break;
                    }
                }
            }
        } else {
            if ( cfg.tableWirelessModel.empty() ) {
                for ( const auto &m : tableModels ) {
                    if ( m.modelType == 0 ) {
                        cfg.tableWirelessModel = m.id;
                        break;
                    }
                }
            }
        }
    }

    // Resolve table model
    std::string resolvedTableModel = cfg.tableModel;
    if ( cfg.tableAlgo == "wired" && !cfg.tableWiredModel.empty() )
        resolvedTableModel = cfg.tableWiredModel;
    else if ( ( cfg.tableAlgo == "wireless" || cfg.tableAlgo == "combined" ) && !cfg.tableWirelessModel.empty() )
        resolvedTableModel = cfg.tableWirelessModel;

    // Ensure engine loaded
    std::string err;
    if ( !engine.ensureLoaded( cfg.mode, cfg.textModel, cfg.clsModel, cfg.layoutModel,
                               resolvedTableModel, cfg.tableAlgo,
                               cfg.tableClsModel, cfg.tableWiredModel,
                               cfg.plateModel, param, err ) ) {
        std::cerr << "OCR引擎初始化失败: " << err << std::endl;
        return 1;
    }

    if ( cfg.mode == "table" && !engine.hasTableEngine() ) {
        std::cerr << "错误: 表格识别引擎未初始化，请检查表格模型配置（--table-model / --table-algo）" << std::endl;
        return 1;
    }

    // Output paths
    fs::path htmlFilePath = outputPath.empty() ? fs::path( "ocr_results.html" ) : inputToPath( outputPath );
    std::string htmlDisplay = pathToUtf8( htmlFilePath );

    // Process images
    std::vector<HtmlResultItem> results;
    int doneCount = 0;
    int failCount = 0;
    auto totalStartMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch() )
                            .count();

    std::cout << "开始识别 " << validFiles.size() << " 张图片 (模式: " << cfg.mode << ")...\n";

    for ( size_t i = 0; i < validFiles.size(); i++ ) {
        const fs::path &filePath = validFiles[i];
        std::string filePathUtf8 = pathToUtf8( filePath );
        std::string fileName = pathToUtf8( filePath.filename() );

        std::cout << "  [" << ( i + 1 ) << "/" << validFiles.size() << "] " << fileName << " ... ";

        auto startMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::system_clock::now().time_since_epoch() )
                           .count();

        json out;
        std::string detectErr;
        bool ok = engine.detect( filePathUtf8, cfg.mode, out, detectErr );

        auto finishMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch() )
                            .count();

        HtmlResultItem item;
        item.filePath = filePathUtf8;
        item.fileName = fileName;

        if ( ok ) {
            item.data = std::move( out );
            doneCount++;
            auto elapsed = finishMs - startMs;
            std::cout << "OK (" << elapsed << "ms)";
            if ( item.data.contains( "stats" ) && item.data["stats"].contains( "blockCount" ) )
                std::cout << " " << item.data["stats"]["blockCount"].get<int>() << " blocks";
            std::cout << "\n";
        } else {
            item.error = std::move( detectErr );
            failCount++;
            std::cout << "FAILED (" << item.error << ")\n";
        }

        results.push_back( std::move( item ) );
    }

    auto totalFinishMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::system_clock::now().time_since_epoch() )
                             .count();
    auto totalElapsed = totalFinishMs - totalStartMs;

    std::cout << "\n识别完成: 成功 " << doneCount << "/" << validFiles.size();
    if ( failCount > 0 )
        std::cout << " 失败 " << failCount;
    std::cout << " 耗时 " << formatMs( totalElapsed ) << "\n";

    // Export figure blocks: crop the source image region and save it next to the HTML file
    fs::path htmlDir = fs::absolute( htmlFilePath ).parent_path();
    if ( htmlDir.empty() )
        htmlDir = fs::current_path();
    int exportedFigures = 0;
    int failedFigures = 0;
    for ( auto &r : results ) {
        if ( !r.error.empty() || !r.data.is_object() )
            continue;
        if ( !r.data.contains( "blocks" ) || !r.data["blocks"].is_array() )
            continue;

        fs::path srcPath = inputToPath( r.filePath );
        std::string srcStem = pathToUtf8( srcPath.stem() );
        int figureIndex = 0;
        for ( auto &block : r.data["blocks"] ) {
            if ( !block.is_object() || block.value( "type", "" ) != "figure" )
                continue;
            figureIndex++;

            int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
            if ( !figureBoxToRect( block.value( "box", json::array() ), x1, y1, x2, y2 ) )
                continue;

            std::string baseName = srcStem + "_fig" + std::to_string( figureIndex );
            fs::path outPath = htmlDir / ( baseName + ".png" );
            int dup = 1;
            while ( fs::exists( outPath ) ) {
                outPath = htmlDir / ( baseName + "_" + std::to_string( dup ) + ".png" );
                dup++;
            }

            std::string cropErr;
            if ( engine.cropImageRegion( r.filePath, x1, y1, x2, y2,
                                         pathToUtf8( outPath ), cropErr ) ) {
                block["image"] = pathToUtf8( outPath.filename() );
                exportedFigures++;
            } else {
                failedFigures++;
                std::cerr << "警告: 图片块导出失败(" << r.fileName << "): " << cropErr << std::endl;
            }
        }
    }
    if ( exportedFigures > 0 || failedFigures > 0 )
        std::cout << "图片块导出: 成功 " << exportedFigures << " 张";
    if ( failedFigures > 0 )
        std::cout << " 失败 " << failedFigures << " 张";
    if ( exportedFigures > 0 || failedFigures > 0 )
        std::cout << " (目录: " << pathToUtf8( htmlDir ) << ")\n";

    // Write HTML output
    if ( writeHtmlToFile( htmlFilePath, results ) ) {
        std::cout << "结果已保存到: " << htmlDisplay << std::endl;
    } else {
        std::cerr << "写入HTML文件失败: " << htmlDisplay << std::endl;
        return 1;
    }

    if ( !jsonPath.empty() ) {
        fs::path jsonFilePath = inputToPath( jsonPath );
        std::string jsonDisplay = pathToUtf8( jsonFilePath );
        if ( writeJsonToFile( jsonFilePath, results ) ) {
            std::cout << "JSON结果已保存到: " << jsonDisplay << std::endl;
        } else {
            std::cerr << "写入JSON文件失败: " << jsonDisplay << std::endl;
            return 1;
        }
    }

    return failCount > 0 ? 1 : 0;
}

int main( int argc, char *argv[] ) {
#ifdef _WIN32
    SetConsoleOutputCP( CP_UTF8 );
    SetConsoleCP( CP_UTF8 );
#endif
    try {
        return runMain( argc, argv );
    } catch ( const std::exception &e ) {
        std::cerr << "运行失败: " << e.what() << std::endl;
        return 1;
    } catch ( ... ) {
        std::cerr << "运行失败: 未知异常" << std::endl;
        return 1;
    }
}