#include "OcrCliEngine.h"
#include "ocr_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <memory>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace fs = std::filesystem;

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

#ifdef _WIN32
// UTF-8 转为系统 ANSI 窄路径，供文件系统与核心库使用
static std::string utf8ToAnsi( const std::string &s ) {
    int wlen = ::MultiByteToWideChar( CP_UTF8, 0, s.c_str(), static_cast<int>( s.size() ), nullptr, 0 );
    if ( wlen <= 0 )
        return s;
    std::wstring w( static_cast<size_t>( wlen ), L'\0' );
    ::MultiByteToWideChar( CP_UTF8, 0, s.c_str(), static_cast<int>( s.size() ), w.data(), wlen );
    int alen = ::WideCharToMultiByte( CP_ACP, 0, w.c_str(), wlen, nullptr, 0, nullptr, nullptr );
    if ( alen <= 0 )
        return s;
    std::string a( static_cast<size_t>( alen ), '\0' );
    ::WideCharToMultiByte( CP_ACP, 0, w.c_str(), wlen, a.data(), alen, nullptr, nullptr );
    return a;
}
#endif

static std::string toNative( const std::string &path ) {
    std::string out = path;
#ifdef _WIN32
    if ( isValidUtf8( out ) )
        out = utf8ToAnsi( out );
    std::replace( out.begin(), out.end(), '/', '\\' );
#else
    std::replace( out.begin(), out.end(), '\\', '/' );
#endif
    return out;
}

static std::string toLower( const std::string &str ) {
    std::string result = str;
    std::transform( result.begin(), result.end(), result.begin(),
                    []( unsigned char c ) { return static_cast<char>( std::tolower( c ) ); } );
    return result;
}

static std::string generateId() {
    auto now = std::chrono::system_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                  now.time_since_epoch() )
                  .count();
    return std::to_string( ms );
}

#define LOG_INFO std::cout << "[INFO] "
#define LOG_WARN std::cerr << "[WARN] "
#define LOG_ERROR std::cerr << "[ERROR] "
#define LOG_DEBUG \
    if ( false )  \
    std::cerr << "[DEBUG] "

namespace {

void setOcrLog( ocr::OcrLoader *loader, int logLevel ) {
    loader->set_log_level( logLevel );
    loader->set_log_callback( []( int level, const char *tag, const char *msg ) {
        static const char *levelNames[] = { "TRACE", "DEBUG", "INFO", "WARN", "ERROR" };
        const char *name = ( level >= 0 && level <= 4 ) ? levelNames[level] : "LOG";
        std::cerr << "[" << name << "] OCR->" << ( tag ? tag : "" ) << " "
                  << ( msg ? msg : "" ) << std::endl;
    } );
}

} // namespace

// ========================================================================
// OcrCliEngine Implementation
// ========================================================================

struct OcrCliEngine::Impl {
    std::mutex mutex;
    std::unique_ptr<ocr::OcrLoader> loader;
    int logLevel = OCR_LOG_WARN;
    OcrHandle *handle = nullptr;
    DocLayoutYOLOHandle *layoutHandle = nullptr;
    TableHandle *tableHandle = nullptr;
    PlateHandle *plateHandle = nullptr;
    std::string currentModelId;
    std::string currentClsModelId;
    std::string currentLayoutId;
    std::string currentTableId;
    std::string currentTableAlgo;
    std::string currentTableClsModelId;
    std::string currentTableWiredModelId;
    std::string currentPlateModelId;
    OcrCliRunParam currentParam;
    bool libraryLoadFailed = false;
    std::string lastError;

    bool ensureDllLoadedInternal( const std::string &exeDir, std::string &err ) {
        if ( loader )
            return true;
        if ( libraryLoadFailed ) {
            err = lastError;
            return false;
        }

        std::string dllPath = toNative( exeDir + "/OnnxOCR.dll" );
        if ( !fs::exists( dllPath ) ) {
            lastError = "无法加载 OnnxOCR.dll，请确认该文件存在于 " + exeDir + " 目录";
            libraryLoadFailed = true;
            LOG_ERROR << lastError << " path=" << dllPath << std::endl;
            err = lastError;
            return false;
        }

        try {
            loader = std::make_unique<ocr::OcrLoader>( dllPath );
            setOcrLog( loader.get(), logLevel );
            LOG_INFO << "已加载 OnnxOCR DLL:" << dllPath << " version=" << loader->version()
                     << std::endl;
        } catch ( const ocr::LoaderError &e ) {
            lastError = std::string( "加载 OnnxOCR.dll 失败:" ) + e.what();
            libraryLoadFailed = true;
            LOG_ERROR << lastError << std::endl;
            err = lastError;
            return false;
        }
        return true;
    }

    bool initModelInternal( const OcrCliModelInfo &info, const OcrCliClsModelInfo *clsInfo,
                            const OcrCliRunParam &param, std::string &err ) {
        OcrConfig cfg = {};
        cfg.det_model_path = info.detPath.c_str();
        cfg.rec_model_path = info.recPath.c_str();
        cfg.rec_char_dict_path = info.keyPath.c_str();

        if ( clsInfo && !clsInfo->modelPath.empty() && fs::exists( clsInfo->modelPath ) ) {
            cfg.cls_model_path = clsInfo->modelPath.c_str();
            cfg.cls_model_type = clsInfo->clsModelType;
        } else {
            cfg.cls_model_path = nullptr;
            cfg.cls_model_type = CLS_MODEL_NONE;
        }
        cfg.device_type = param.deviceType;
        cfg.device_id = param.deviceId;

        cfg.det_limit_side_len = static_cast<float>( param.maxSideLen > 0 ? param.maxSideLen : 960 );
        cfg.det_limit_type = !param.limitType.empty() ? param.limitType.c_str() : "max";
        cfg.det_db_thresh = param.boxScoreThresh > 0.0f ? param.boxScoreThresh : 0.3f;
        cfg.det_db_box_thresh = param.boxThresh > 0.0f ? param.boxThresh : 0.6f;
        cfg.det_db_unclip_ratio = param.unClipRatio > 0.0f ? param.unClipRatio : 1.5f;
        cfg.use_dilation = param.useDilation;
        cfg.det_db_score_mode = !param.scoreMode.empty() ? param.scoreMode.c_str() : "fast";
        cfg.det_box_type = !param.boxType.empty() ? param.boxType.c_str() : "quad";

        cfg.rec_batch_num = param.recBatchNum > 0 ? param.recBatchNum : 6;
        cfg.rec_image_c = 3;
        cfg.rec_image_h = 48;
        cfg.rec_image_w = 320;
        cfg.use_space_char = param.useSpaceChar;
        cfg.drop_score = param.dropScore > 0.0f ? param.dropScore : 0.5f;

        cfg.cls_batch_num = param.clsBatchNum > 0 ? param.clsBatchNum : 6;
        cfg.cls_image_c = 3;
        if ( cfg.cls_model_type == CLS_MODEL_ORIENTATION ) {
            cfg.cls_image_h = 224;
            cfg.cls_image_w = 224;
        } else {
            cfg.cls_image_h = 48;
            cfg.cls_image_w = 192;
        }
        cfg.cls_thresh = param.clsThresh > 0.0f ? param.clsThresh : 0.9f;

        handle = loader->create( &cfg );
        if ( !handle ) {
            const char *libErr = loader->last_error();
            lastError = libErr ? std::string( "OnnxOCR 初始化失败:" ) + libErr
                               : "OnnxOCR 初始化失败 (模型:" + info.id + ")";
            LOG_ERROR << lastError << std::endl;
            err = lastError;
            return false;
        }
        currentModelId = info.id;
        LOG_INFO << "OCR 引擎初始化成功，模型:" << info.id << std::endl;
        return true;
    }

    void initLayoutInternal( const std::string &layoutId, const std::vector<OcrCliLayoutModelInfo> &layoutModels,
                             const OcrCliRunParam &param, std::string &err ) {
        if ( layoutHandle )
            return;
        const OcrCliLayoutModelInfo *info = nullptr;
        for ( const auto &m : layoutModels ) {
            if ( m.id == layoutId ) {
                info = &m;
                break;
            }
        }
        if ( !info ) {
            err = "未找到版面模型: " + layoutId;
            LOG_WARN << err << std::endl;
            return;
        }
        DocLayoutYOLOConfig cfg = {};
        cfg.model_path = info->modelPath.c_str();
        cfg.model_type = info->modelType;
        cfg.device_type = param.deviceType;
        cfg.device_id = param.deviceId;
        cfg.conf_thresh = 0.5f;
        cfg.iou_thresh = 0.5f;

        layoutHandle = loader->doclayout_yolo_create( &cfg );
        if ( !layoutHandle ) {
            const char *libErr = loader->last_error();
            err = std::string( "版面分析引擎初始化失败: " ) + ( libErr ? libErr : "unknown" );
            LOG_WARN << err << "（将回退为纯OCR）" << std::endl;
        } else {
            currentLayoutId = layoutId;
            LOG_INFO << "版面分析引擎初始化成功，模型: " << layoutId << std::endl;
        }
    }

    void initTableInternal( const std::string &tableId,
                            const std::string &tableAlgo,
                            const std::string &tableClsModelId,
                            const std::string &tableWiredModelId,
                            const std::vector<OcrCliTableModelInfo> &tableModels,
                            const std::vector<std::string> &tableClsModels,
                            const OcrCliRunParam &param,
                            std::string &err ) {
        if ( tableHandle )
            return;
        const OcrCliTableModelInfo *info = nullptr;
        for ( const auto &m : tableModels ) {
            if ( m.id == tableId ) {
                info = &m;
                break;
            }
        }
        if ( !info ) {
            LOG_WARN << "未找到表格模型: " << tableId << std::endl;
            return;
        }
        TableConfig cfg = {};
        cfg.model_path = info->modelPath.c_str();
        cfg.model_type = info->modelType;

        if ( tableAlgo == "combined" ) {
            cfg.model_type = TABLE_MODEL_UNET_SLANET_PLUS;
            if ( !tableClsModelId.empty() && fs::exists( tableClsModelId ) )
                cfg.cls_model_path = tableClsModelId.c_str();
            else if ( !tableClsModels.empty() )
                cfg.cls_model_path = tableClsModels[0].c_str();

            if ( !tableWiredModelId.empty() ) {
                for ( const auto &m : tableModels ) {
                    if ( m.id == tableWiredModelId && !m.modelPath.empty() ) {
                        cfg.unet_model_path = m.modelPath.c_str();
                        break;
                    }
                }
                if ( !cfg.unet_model_path && fs::exists( tableWiredModelId ) )
                    cfg.unet_model_path = tableWiredModelId.c_str();
            }
            if ( !cfg.unet_model_path ) {
                for ( const auto &m : tableModels ) {
                    if ( m.modelType == TABLE_MODEL_UNET && !m.modelPath.empty() ) {
                        cfg.unet_model_path = m.modelPath.c_str();
                        break;
                    }
                }
            }
        } else {
            cfg.cls_model_path = nullptr;
            cfg.unet_model_path = nullptr;
        }

        cfg.device_type = param.deviceType;
        cfg.device_id = param.deviceId;

        tableHandle = loader->table_create( &cfg );
        if ( !tableHandle ) {
            const char *libErr = loader->last_error();
            LOG_WARN << "表格识别引擎初始化失败（表格将降级为OCR）: "
                     << ( libErr ? libErr : "unknown" ) << std::endl;
        } else {
            currentTableId = tableId;
            currentTableAlgo = tableAlgo;
            currentTableClsModelId = tableClsModelId;
            currentTableWiredModelId = tableWiredModelId;
            LOG_INFO << "表格识别引擎初始化成功，模型: " << tableId
                     << " 算法: " << tableAlgo << std::endl;
        }
    }

    void initPlateInternal( const std::string &plateModelId,
                            const std::vector<OcrCliPlateModelInfo> &plateModels,
                            const OcrCliRunParam &param,
                            std::string &err ) {
        if ( plateHandle )
            return;
        const OcrCliPlateModelInfo *info = nullptr;
        for ( const auto &m : plateModels ) {
            if ( m.id == plateModelId ) {
                info = &m;
                break;
            }
        }
        if ( !info ) {
            err = "未找到车牌模型: " + plateModelId;
            LOG_WARN << err << std::endl;
            return;
        }
        PlateConfig cfg = {};
        cfg.detect_model_path = info->detPath.c_str();
        cfg.rec_model_path = info->recPath.c_str();
        cfg.device_type = param.deviceType;
        cfg.device_id = param.deviceId;
        cfg.min_score = 0.4f;
        cfg.iou_thresh = 0.5f;

        plateHandle = loader->plate_create( &cfg );
        if ( !plateHandle ) {
            const char *libErr = loader->last_error();
            err = std::string( "车牌识别引擎初始化失败: " ) + ( libErr ? libErr : "unknown" );
            LOG_WARN << err << std::endl;
        } else {
            currentPlateModelId = info->id;
            LOG_INFO << "车牌识别引擎初始化成功，模型: " << info->id << std::endl;
        }
    }

    json recognizeTable( const std::string &imgPath ) {
        if ( !tableHandle )
            return {};

        TableResult tableResult;
        memset( &tableResult, 0, sizeof( tableResult ) );

        int rc = loader->table_run_file( tableHandle, imgPath.c_str(), &tableResult );
        if ( rc != 0 || tableResult.cell_count <= 0 || !tableResult.logic_points ) {
            loader->table_free_result( &tableResult );
            LOG_DEBUG << "表格结构识别失败或无单元格";
            return {};
        }

        int maxRow = 0, maxCol = 0;
        for ( int i = 0; i < tableResult.cell_count; ++i ) {
            const RectBox &lp = tableResult.logic_points[i];
            if ( lp.y1 + 1 > maxRow )
                maxRow = lp.y1 + 1;
            if ( lp.y2 + 1 > maxCol )
                maxCol = lp.y2 + 1;
        }
        if ( maxRow <= 0 || maxCol <= 0 ) {
            loader->table_free_result( &tableResult );
            return {};
        }

        std::vector<std::vector<std::string>> grid(
            maxRow, std::vector<std::string>( maxCol ) );
        json cellBoxes = json::array();

        for ( int i = 0; i < tableResult.cell_count; ++i ) {
            const TableCell &cell = tableResult.cells[i];
            const RectBox &lp = tableResult.logic_points[i];

            float minX = cell.bbox[0].x, minY = cell.bbox[0].y;
            float maxX = cell.bbox[0].x, maxY = cell.bbox[0].y;
            for ( int k = 1; k < 4; ++k ) {
                float cx = cell.bbox[k].x;
                float cy = cell.bbox[k].y;
                if ( cx < minX )
                    minX = cx;
                if ( cx > maxX )
                    maxX = cx;
                if ( cy < minY )
                    minY = cy;
                if ( cy > maxY )
                    maxY = cy;
            }

            cellBoxes.push_back( { minX, minY, maxX, maxY } );

            int x1 = static_cast<int>( minX );
            int y1 = static_cast<int>( minY );
            int x2 = static_cast<int>( maxX );
            int y2 = static_cast<int>( maxY );

            OcrResultList ocrResults;
            memset( &ocrResults, 0, sizeof( ocrResults ) );
            int ocrRc = loader->run_file( handle, imgPath.c_str(),
                                          x1, y1, x2, y2, &ocrResults );
            if ( ocrRc == 0 ) {
                std::string cellText;
                for ( int j = 0; j < ocrResults.count; ++j ) {
                    const char *t = ocrResults.items[j].text;
                    if ( t && t[0] != '\0' ) {
                        if ( !cellText.empty() )
                            cellText += " ";
                        cellText += t;
                    }
                }
                for ( int r = lp.x1; r <= lp.y1 && r < maxRow; ++r )
                    for ( int c = lp.x2; c <= lp.y2 && c < maxCol; ++c )
                        grid[r][c] = cellText;
            }
            loader->free_results( &ocrResults );
        }

        int cellCount = tableResult.cell_count;
        loader->table_free_result( &tableResult );

        json rows = json::array();
        for ( int r = 0; r < maxRow; ++r ) {
            json row = json::array();
            for ( int c = 0; c < maxCol; ++c )
                row.push_back( grid[r][c] );
            rows.push_back( row );
        }

        LOG_DEBUG << "表格识别成功 行=" << maxRow << " 列=" << maxCol << " 单元格=" << cellCount;
        return { { "rows", rows }, { "rowCount", maxRow }, { "colCount", maxCol }, { "cellBoxes", cellBoxes } };
    }

    bool detectPlateOnly( const std::string &imgPath, json &out, std::string &err ) {
        if ( !plateHandle ) {
            err = "车牌识别引擎未初始化";
            return false;
        }
        PlateResultList results;
        memset( &results, 0, sizeof( results ) );

        int rc = loader->plate_run_file( plateHandle, imgPath.c_str(), &results );
        if ( rc != 0 ) {
            const char *libErr = loader->last_error();
            err = libErr ? std::string( "车牌识别失败: " ) + libErr : "车牌识别失败";
            LOG_ERROR << "车牌识别失败 imgPath=" << imgPath << " err=" << err << std::endl;
            return false;
        }

        json blocks = json::array();
        std::string fullText;
        for ( int i = 0; i < results.count; i++ ) {
            const PlateResult &r = results.items[i];
            json boxJson = json::array();
            boxJson.push_back( { { "x", r.box.x1 }, { "y", r.box.y1 } } );
            boxJson.push_back( { { "x", r.box.x2 }, { "y", r.box.y1 } } );
            boxJson.push_back( { { "x", r.box.x2 }, { "y", r.box.y2 } } );
            boxJson.push_back( { { "x", r.box.x1 }, { "y", r.box.y2 } } );
            std::string plate = r.plate ? r.plate : "";
            std::string type = r.type ? r.type : "";
            blocks.push_back( {
                { "type", std::string( "plate" ) },
                { "text", plate },
                { "score", r.score },
                { "box", boxJson },
                { "plateType", type },
            } );
            if ( !fullText.empty() )
                fullText += "\n";
            fullText += plate;
        }

        out = {
            { "text", fullText },
            { "blocks", blocks },
            { "stats", { { "blockCount", results.count } } } };

        loader->plate_free_results( &results );
        return true;
    }

    static std::string layoutClassToType( const std::string &className ) {
        if ( className == "title" || className == "Title" )
            return "title";
        if ( className == "text" || className == "Text" || className == "paragraph" )
            return "text";
        if ( className == "figure" || className == "Figure" || className == "image" )
            return "figure";
        if ( className == "figure_caption" || className == "Figure Caption" )
            return "figure_caption";
        if ( className == "table" || className == "Table" )
            return "table";
        if ( className == "table_caption" || className == "Table Caption" )
            return "table_caption";
        if ( className == "header" || className == "Header" )
            return "header";
        if ( className == "footer" || className == "Footer" )
            return "footer";
        if ( className == "reference" || className == "Reference" )
            return "reference";
        if ( className == "equation" || className == "Equation" )
            return "equation";
        if ( className == "list" || className == "List" )
            return "list";
        if ( className == "abandon" )
            return "abandon";
        return "text";
    }

    bool detectWithLayout( const std::string &imgPath, json &out, std::string &err ) {
        DocLayoutItemList layoutResults;
        memset( &layoutResults, 0, sizeof( layoutResults ) );

        int layoutRc = loader->doclayout_yolo_run_file( layoutHandle, imgPath.c_str(), &layoutResults );
        if ( layoutRc != 0 ) {
            const char *libErr = loader->last_error();
            LOG_WARN << "版面分析失败，回退为纯OCR: " << ( libErr ? libErr : "unknown" )
                     << std::endl;
            loader->doc_layout_free_results( &layoutResults );
            OcrResultList ocrResults;
            memset( &ocrResults, 0, sizeof( ocrResults ) );
            int rc = loader->run_file( handle, imgPath.c_str(), -1, -1, -1, -1, &ocrResults );
            if ( rc != 0 ) {
                libErr = loader->last_error();
                err = libErr ? std::string( "OCR识别失败: " ) + libErr : "OCR识别失败";
                return false;
            }
            json blocks = json::array();
            std::string fullText;
            for ( int i = 0; i < ocrResults.count; i++ ) {
                const OcrResult &r = ocrResults.items[i];
                json box = json::array();
                for ( int j = 0; j < 4; j++ )
                    box.push_back( { { "x", r.box[j].x }, { "y", r.box[j].y } } );
                std::string text = r.text ? r.text : "";
                blocks.push_back( { { "type", std::string( "text" ) }, { "text", text }, { "score", r.score }, { "box", box } } );
                if ( !fullText.empty() )
                    fullText += "\n";
                fullText += text;
            }
            out = { { "text", fullText }, { "blocks", blocks }, { "stats", { { "blockCount", ocrResults.count } } } };
            loader->free_results( &ocrResults );
            return true;
        }

        LOG_DEBUG << "版面分析完成 区域数=" << layoutResults.count;

        std::vector<std::pair<int, DocLayoutItem>> sortedItems;
        for ( int i = 0; i < layoutResults.count; i++ )
            sortedItems.emplace_back( layoutResults.items[i].order, layoutResults.items[i] );
        std::sort( sortedItems.begin(), sortedItems.end(),
                   []( const auto &a, const auto &b ) { return a.first < b.first; } );

        json blocks = json::array();
        std::string fullText;
        int textBlockCount = 0;

        for ( auto &[order, item] : sortedItems ) {
            std::string className = item.class_name ? item.class_name : "";
            std::string type = layoutClassToType( className );

            if ( type == "abandon" )
                continue;

            json boxJson = json::array();
            float x1 = item.box[0], y1 = item.box[1], x2 = item.box[2], y2 = item.box[3];
            boxJson.push_back( { { "x", x1 }, { "y", y1 } } );
            boxJson.push_back( { { "x", x2 }, { "y", y1 } } );
            boxJson.push_back( { { "x", x2 }, { "y", y2 } } );
            boxJson.push_back( { { "x", x1 }, { "y", y2 } } );

            if ( type == "figure" ) {
                blocks.push_back( {
                    { "type", std::string( "figure" ) },
                    { "text", std::string( "" ) },
                    { "score", item.score },
                    { "box", boxJson },
                    { "class", className },
                } );
                continue;
            }

            int cx1 = static_cast<int>( std::floor( x1 ) );
            int cy1 = static_cast<int>( std::floor( y1 ) );
            int cx2 = static_cast<int>( std::ceil( x2 ) );
            int cy2 = static_cast<int>( std::ceil( y2 ) );

            if ( type == "table" && tableHandle ) {
                json tableJson = recognizeTable( imgPath );
                if ( !tableJson.is_null() ) {
                    blocks.push_back( {
                        { "type", std::string( "table" ) },
                        { "text", std::string( "" ) },
                        { "score", item.score },
                        { "box", boxJson },
                        { "class", className },
                        { "table", tableJson },
                    } );
                    textBlockCount++;
                    continue;
                }
            }

            OcrResultList ocrResults;
            memset( &ocrResults, 0, sizeof( ocrResults ) );
            int rc = loader->run_file( handle, imgPath.c_str(),
                                       cx1, cy1, cx2, cy2, &ocrResults );
            if ( rc != 0 ) {
                loader->free_results( &ocrResults );
                continue;
            }

            std::string regionText;
            for ( int i = 0; i < ocrResults.count; i++ ) {
                const OcrResult &r = ocrResults.items[i];
                std::string t = r.text ? r.text : "";
                if ( !regionText.empty() )
                    regionText += "\n";
                regionText += t;
            }
            loader->free_results( &ocrResults );

            if ( regionText.empty() )
                continue;

            blocks.push_back( {
                { "type", type },
                { "text", regionText },
                { "score", item.score },
                { "box", boxJson },
                { "class", className },
            } );
            textBlockCount++;
            if ( !fullText.empty() )
                fullText += "\n";
            fullText += regionText;
        }

        int layoutCount = layoutResults.count;
        loader->doc_layout_free_results( &layoutResults );

        out = {
            { "text", fullText },
            { "blocks", blocks },
            { "stats", { { "blockCount", textBlockCount }, { "layoutCount", layoutCount } } } };

        LOG_DEBUG << "文档识别完成 版面区域=" << layoutCount << " 文本块=" << textBlockCount;
        return true;
    }

    bool detectTableOnly( const std::string &imgPath, json &out, std::string &err ) {
        json tableJson = recognizeTable( imgPath );
        if ( tableJson.is_null() ) {
            err = "表格识别失败";
            return false;
        }

        json blocks = json::array();

        json cellBoxes = tableJson.value( "cellBoxes", json::array() );
        if ( cellBoxes.is_array() && !cellBoxes.empty() ) {
            float overallMinX = 1e9f, overallMinY = 1e9f;
            float overallMaxX = 0, overallMaxY = 0;
            for ( const auto &cb : cellBoxes ) {
                if ( !cb.is_array() || cb.size() < 4 )
                    continue;
                float bx1 = cb[0].get<float>(), by1 = cb[1].get<float>();
                float bx2 = cb[2].get<float>(), by2 = cb[3].get<float>();
                if ( bx1 < overallMinX )
                    overallMinX = bx1;
                if ( by1 < overallMinY )
                    overallMinY = by1;
                if ( bx2 > overallMaxX )
                    overallMaxX = bx2;
                if ( by2 > overallMaxY )
                    overallMaxY = by2;
            }
            if ( overallMinX < 1e9f ) {
                json tableBox = json::array();
                tableBox.push_back( { { "x", overallMinX }, { "y", overallMinY } } );
                tableBox.push_back( { { "x", overallMaxX }, { "y", overallMinY } } );
                tableBox.push_back( { { "x", overallMaxX }, { "y", overallMaxY } } );
                tableBox.push_back( { { "x", overallMinX }, { "y", overallMaxY } } );
                blocks.push_back( {
                    { "type", std::string( "table" ) },
                    { "text", std::string( "" ) },
                    { "score", 1.0 },
                    { "box", tableBox },
                    { "table", tableJson },
                } );
            } else {
                blocks.push_back( {
                    { "type", std::string( "table" ) },
                    { "text", std::string( "" ) },
                    { "score", 1.0 },
                    { "box", json::array() },
                    { "table", tableJson },
                } );
            }
        } else {
            blocks.push_back( {
                { "type", std::string( "table" ) },
                { "text", std::string( "" ) },
                { "score", 1.0 },
                { "box", json::array() },
                { "table", tableJson },
            } );
        }

        out = {
            { "text", std::string( "" ) },
            { "blocks", blocks },
            { "stats", { { "blockCount", 1 }, { "tableRows", tableJson.value( "rowCount", 0 ) }, { "tableCols", tableJson.value( "colCount", 0 ) } } } };

        LOG_DEBUG << "表格识别完成 行=" << tableJson.value( "rowCount", 0 )
                  << " 列=" << tableJson.value( "colCount", 0 );
        return true;
    }
};

// ========================================================================
// OcrCliEngine Public Interface
// ========================================================================

OcrCliEngine::OcrCliEngine( const std::string &exeDir, const std::string &modelDir )
    : m_exeDir( exeDir ), m_modelRoot( modelDir ) {
    scanModels();
}

OcrCliEngine::~OcrCliEngine() {
    if ( m_impl ) {
        if ( m_impl->plateHandle && m_impl->loader ) {
            m_impl->loader->plate_destroy( m_impl->plateHandle );
            m_impl->plateHandle = nullptr;
        }
        if ( m_impl->tableHandle && m_impl->loader ) {
            m_impl->loader->table_destroy( m_impl->tableHandle );
            m_impl->tableHandle = nullptr;
        }
        if ( m_impl->layoutHandle && m_impl->loader ) {
            m_impl->loader->doclayout_yolo_destroy( m_impl->layoutHandle );
            m_impl->layoutHandle = nullptr;
        }
        if ( m_impl->handle && m_impl->loader ) {
            m_impl->loader->destroy( m_impl->handle );
            m_impl->handle = nullptr;
        }
    }
}

void OcrCliEngine::setLogLevel( int level ) {
    if ( !m_impl )
        m_impl = std::make_unique<Impl>();
    m_impl->logLevel = level;
    if ( m_impl->loader )
        setOcrLog( m_impl->loader.get(), level );
}

bool OcrCliEngine::hasTableEngine() const {
    return m_impl && m_impl->tableHandle != nullptr;
}

void OcrCliEngine::scanModels() {
    std::string onnxDir = toNative( m_modelRoot );

    // Scan text models
    {
        std::string textDir = toNative( onnxDir + "/text" );
        if ( fs::exists( textDir ) ) {
            std::error_code ec;
            for ( const auto &entry : fs::directory_iterator( textDir, ec ) ) {
                if ( ec )
                    break;
                if ( !entry.is_directory() )
                    continue;
                auto dirPath = entry.path();
                std::string id = dirPath.filename().string();
                if ( id.empty() || id[0] == '.' )
                    continue;

                std::string detPath = toNative( dirPath.string() + "/det.onnx" );
                std::string recPath = toNative( dirPath.string() + "/rec.onnx" );
                std::string keyPath = toNative( dirPath.string() + "/keys.txt" );

                if ( fs::exists( detPath ) && fs::exists( recPath ) && fs::exists( keyPath ) ) {
                    OcrCliModelInfo info;
                    info.id = id;
                    info.name = id;
                    info.detPath = detPath;
                    info.recPath = recPath;
                    info.keyPath = keyPath;
                    m_textModels.push_back( std::move( info ) );
                }
            }
        }
    }

    // Scan cls models
    {
        std::string clsDir = toNative( onnxDir + "/text_cls" );
        if ( fs::exists( clsDir ) ) {
            std::error_code ec;
            for ( const auto &entry : fs::directory_iterator( clsDir, ec ) ) {
                if ( ec )
                    break;
                if ( !entry.is_directory() )
                    continue;
                auto dirPath = entry.path();
                std::string id = dirPath.filename().string();
                if ( id.empty() || id[0] == '.' )
                    continue;
                std::error_code ec2;
                for ( const auto &f : fs::directory_iterator( dirPath, ec2 ) ) {
                    if ( ec2 )
                        break;
                    if ( !f.is_regular_file() )
                        continue;
                    std::string ext = f.path().extension().string();
                    if ( ext != ".onnx" )
                        continue;
                    std::string modelFile = f.path().filename().string();
                    std::string modelPath = toNative( f.path().string() );
                    OcrCliClsModelInfo info;
                    info.id = id + "/" + modelFile;
                    info.name = id + " / " + modelFile;
                    info.modelPath = modelPath;
                    info.clsModelType = ( id.find( "orientation" ) != std::string::npos )
                                            ? CLS_MODEL_ORIENTATION
                                            : CLS_MODEL_ANGLE;
                    m_clsModels.push_back( std::move( info ) );
                }
            }
        }
    }

    // Scan layout models
    {
        std::string layoutDir = toNative( onnxDir + "/layout" );
        if ( fs::exists( layoutDir ) ) {
            std::error_code ec;
            for ( const auto &entry : fs::directory_iterator( layoutDir, ec ) ) {
                if ( ec )
                    break;
                if ( !entry.is_directory() )
                    continue;
                auto dirPath = entry.path();
                std::string id = dirPath.filename().string();
                if ( id.empty() || id[0] == '.' )
                    continue;
                std::error_code ec2;
                for ( const auto &f : fs::directory_iterator( dirPath, ec2 ) ) {
                    if ( ec2 )
                        break;
                    if ( !f.is_regular_file() )
                        continue;
                    std::string ext = f.path().extension().string();
                    if ( ext != ".onnx" )
                        continue;
                    std::string modelFile = f.path().filename().string();
                    std::string modelPath = toNative( f.path().string() );
                    OcrCliLayoutModelInfo info;
                    info.id = id + "/" + modelFile;
                    info.name = id + " / " + modelFile;
                    info.modelPath = modelPath;
                    if ( id.find( "pp_doclayout" ) != std::string::npos )
                        info.modelType = PP_DOCLAYOUT_V2;
                    else if ( id.find( "pp_layout" ) != std::string::npos || id.find( "cdla" ) != std::string::npos )
                        info.modelType = PP_LAYOUT_CDLA;
                    else if ( id.find( "doclayout_yolo" ) != std::string::npos || id.find( "doclayout-yolo" ) != std::string::npos )
                        info.modelType = DOCLAYOUT_YOLO_DOCSTRUCTBENCH;
                    else if ( id.find( "yolov8" ) != std::string::npos || id.find( "yolo" ) != std::string::npos )
                        info.modelType = YOLO_LAYOUT_PAPER;
                    else
                        info.modelType = PP_DOCLAYOUT_V2;
                    m_layoutModels.push_back( std::move( info ) );
                }
            }
        }
    }

    // Scan table models
    {
        std::string tableDir = toNative( onnxDir + "/table" );
        if ( fs::exists( tableDir ) ) {
            std::error_code ec;
            for ( const auto &entry : fs::directory_iterator( tableDir, ec ) ) {
                if ( ec )
                    break;
                if ( !entry.is_directory() )
                    continue;
                auto dirPath = entry.path();
                std::string id = dirPath.filename().string();
                if ( id.empty() || id[0] == '.' || id == "cls" )
                    continue;
                std::error_code ec2;
                for ( const auto &f : fs::directory_iterator( dirPath, ec2 ) ) {
                    if ( ec2 )
                        break;
                    if ( !f.is_regular_file() )
                        continue;
                    std::string ext = f.path().extension().string();
                    if ( ext != ".onnx" )
                        continue;
                    std::string modelFile = f.path().filename().string();
                    std::string lowerFile = toLower( modelFile );
                    if ( lowerFile.find( "cls" ) != std::string::npos )
                        continue;
                    std::string modelPath = toNative( f.path().string() );
                    OcrCliTableModelInfo info;
                    info.id = id + "/" + modelFile;
                    info.name = id + " / " + modelFile;
                    info.modelPath = modelPath;
                    if ( lowerFile.find( "unet" ) != std::string::npos )
                        info.modelType = TABLE_MODEL_UNET;
                    else
                        info.modelType = TABLE_MODEL_SLANET_PLUS;
                    m_tableModels.push_back( std::move( info ) );
                }
            }
        }
    }

    // Scan table cls models
    {
        std::string clsDir = toNative( onnxDir + "/table/cls" );
        if ( fs::exists( clsDir ) ) {
            std::error_code ec;
            for ( const auto &f : fs::directory_iterator( clsDir, ec ) ) {
                if ( ec )
                    break;
                if ( !f.is_regular_file() )
                    continue;
                std::string ext = f.path().extension().string();
                if ( ext != ".onnx" )
                    continue;
                m_tableClsModels.push_back( toNative( f.path().string() ) );
            }
        }
    }

    // Scan plate models
    {
        std::string plateDir = toNative( onnxDir + "/car_plate" );
        if ( fs::exists( plateDir ) ) {
            std::error_code ec;
            for ( const auto &entry : fs::directory_iterator( plateDir, ec ) ) {
                if ( ec )
                    break;
                if ( !entry.is_directory() )
                    continue;
                auto dirPath = entry.path();
                std::string id = dirPath.filename().string();
                if ( id.empty() || id[0] == '.' )
                    continue;
                std::string detPath = toNative( dirPath.string() + "/det.onnx" );
                std::string recPath = toNative( dirPath.string() + "/rec.onnx" );
                if ( fs::exists( detPath ) && fs::exists( recPath ) ) {
                    OcrCliPlateModelInfo info;
                    info.id = id;
                    info.name = id;
                    info.detPath = detPath;
                    info.recPath = recPath;
                    m_plateModels.push_back( std::move( info ) );
                }
            }
            // Also check root level
            std::string detPath = toNative( plateDir + "/det.onnx" );
            std::string recPath = toNative( plateDir + "/rec.onnx" );
            if ( fs::exists( detPath ) && fs::exists( recPath ) ) {
                OcrCliPlateModelInfo info;
                info.id = "car_plate";
                info.name = "car_plate";
                info.detPath = detPath;
                info.recPath = recPath;
                m_plateModels.push_back( std::move( info ) );
            }
        }
    }
}

const OcrCliModelInfo *OcrCliEngine::findTextModel( const std::string &id ) const {
    for ( const auto &m : m_textModels )
        if ( m.id == id )
            return &m;
    if ( !m_textModels.empty() )
        return &m_textModels[0];
    return nullptr;
}

const OcrCliClsModelInfo *OcrCliEngine::findClsModel( const std::string &id ) const {
    for ( const auto &m : m_clsModels )
        if ( m.id == id )
            return &m;
    return nullptr;
}

const OcrCliLayoutModelInfo *OcrCliEngine::findLayoutModel( const std::string &id ) const {
    for ( const auto &m : m_layoutModels )
        if ( m.id == id )
            return &m;
    return nullptr;
}

const OcrCliTableModelInfo *OcrCliEngine::findTableModel( const std::string &id ) const {
    for ( const auto &m : m_tableModels )
        if ( m.id == id )
            return &m;
    return nullptr;
}

const OcrCliPlateModelInfo *OcrCliEngine::findPlateModel( const std::string &id ) const {
    for ( const auto &m : m_plateModels )
        if ( m.id == id )
            return &m;
    return nullptr;
}

bool OcrCliEngine::ensureLoaded( const std::string &mode,
                                 const std::string &modelId,
                                 const std::string &clsModelId,
                                 const std::string &layoutId,
                                 const std::string &tableId,
                                 const std::string &tableAlgo,
                                 const std::string &tableClsModelId,
                                 const std::string &tableWiredModelId,
                                 const std::string &plateModelId,
                                 const OcrCliRunParam &param,
                                 std::string &err ) {
    if ( !m_impl )
        m_impl = std::make_unique<Impl>();

    std::lock_guard<std::mutex> lk( m_impl->mutex );
    if ( !m_impl->ensureDllLoadedInternal( m_exeDir, err ) )
        return false;

    bool isPlateMode = ( mode == "plate" );
    if ( !isPlateMode ) {
        const OcrCliModelInfo *info = findTextModel( modelId );
        if ( !info ) {
            err = "未找到有效的 OCR 模型: " + modelId;
            LOG_ERROR << err << std::endl;
            return false;
        }
    }

    bool plateChanged = m_impl->currentPlateModelId != plateModelId;
    if ( plateChanged && m_impl->plateHandle ) {
        m_impl->loader->plate_destroy( m_impl->plateHandle );
        m_impl->plateHandle = nullptr;
        m_impl->currentPlateModelId.clear();
    }
    if ( isPlateMode && plateChanged && !plateModelId.empty() ) {
        m_impl->initPlateInternal( plateModelId, m_plateModels, param, err );
    }

    if ( isPlateMode ) {
        if ( !m_impl->plateHandle ) {
            err = "车牌识别引擎初始化失败";
            return false;
        }
        m_impl->currentParam = param;
        return true;
    }

    const OcrCliModelInfo *info = findTextModel( modelId );
    if ( !info ) {
        err = "未找到有效的 OCR 模型: " + modelId;
        LOG_ERROR << err << std::endl;
        return false;
    }

    if ( m_impl->handle && m_impl->currentModelId == info->id ) {
        bool clsChanged = m_impl->currentClsModelId != clsModelId;
        bool layoutChanged = m_impl->currentLayoutId != layoutId;
        bool tableChanged = ( m_impl->currentTableId != tableId ||
                              m_impl->currentTableAlgo != tableAlgo ||
                              m_impl->currentTableClsModelId != tableClsModelId ||
                              m_impl->currentTableWiredModelId != tableWiredModelId );
        bool paramChanged = ( param.deviceType != m_impl->currentParam.deviceType ||
                              param.deviceId != m_impl->currentParam.deviceId ||
                              param.maxSideLen != m_impl->currentParam.maxSideLen ||
                              param.limitType != m_impl->currentParam.limitType ||
                              param.boxScoreThresh != m_impl->currentParam.boxScoreThresh ||
                              param.boxThresh != m_impl->currentParam.boxThresh ||
                              param.unClipRatio != m_impl->currentParam.unClipRatio ||
                              param.useDilation != m_impl->currentParam.useDilation ||
                              param.scoreMode != m_impl->currentParam.scoreMode ||
                              param.boxType != m_impl->currentParam.boxType ||
                              param.useSpaceChar != m_impl->currentParam.useSpaceChar ||
                              param.recBatchNum != m_impl->currentParam.recBatchNum ||
                              param.dropScore != m_impl->currentParam.dropScore ||
                              param.clsBatchNum != m_impl->currentParam.clsBatchNum ||
                              param.clsThresh != m_impl->currentParam.clsThresh );

        if ( !clsChanged && !layoutChanged && !tableChanged && !paramChanged )
            return true;

        if ( paramChanged || clsChanged ) {
            m_impl->loader->destroy( m_impl->handle );
            m_impl->handle = nullptr;
            m_impl->currentModelId.clear();
            m_impl->currentClsModelId.clear();
            const OcrCliClsModelInfo *clsInfo = findClsModel( clsModelId );
            if ( !m_impl->initModelInternal( *info, clsInfo, param, err ) )
                return false;
            m_impl->currentModelId = info->id;
            m_impl->currentClsModelId = clsModelId;
            m_impl->currentParam = param;
        }
        if ( layoutChanged && m_impl->layoutHandle ) {
            m_impl->loader->doclayout_yolo_destroy( m_impl->layoutHandle );
            m_impl->layoutHandle = nullptr;
            m_impl->currentLayoutId.clear();
        }
        if ( tableChanged && m_impl->tableHandle ) {
            m_impl->loader->table_destroy( m_impl->tableHandle );
            m_impl->tableHandle = nullptr;
            m_impl->currentTableId.clear();
            m_impl->currentTableAlgo.clear();
            m_impl->currentTableClsModelId.clear();
            m_impl->currentTableWiredModelId.clear();
        }
        if ( layoutChanged ) {
            if ( !layoutId.empty() )
                m_impl->initLayoutInternal( layoutId, m_layoutModels, param, err );
        }
        if ( tableChanged ) {
            if ( !tableId.empty() )
                m_impl->initTableInternal( tableId, tableAlgo, tableClsModelId, tableWiredModelId,
                                           m_tableModels, m_tableClsModels, param, err );
        }
        return true;
    }

    if ( m_impl->handle ) {
        m_impl->loader->destroy( m_impl->handle );
        m_impl->handle = nullptr;
    }
    if ( m_impl->layoutHandle ) {
        m_impl->loader->doclayout_yolo_destroy( m_impl->layoutHandle );
        m_impl->layoutHandle = nullptr;
    }
    if ( m_impl->tableHandle ) {
        m_impl->loader->table_destroy( m_impl->tableHandle );
        m_impl->tableHandle = nullptr;
    }
    m_impl->currentModelId.clear();
    m_impl->currentLayoutId.clear();
    m_impl->currentTableId.clear();
    m_impl->currentTableAlgo.clear();
    m_impl->currentTableClsModelId.clear();
    m_impl->currentTableWiredModelId.clear();
    m_impl->currentClsModelId.clear();

    const OcrCliClsModelInfo *clsInfo = findClsModel( clsModelId );
    if ( !m_impl->initModelInternal( *info, clsInfo, param, err ) )
        return false;
    m_impl->currentClsModelId = clsModelId;
    m_impl->currentParam = param;

    if ( !layoutId.empty() )
        m_impl->initLayoutInternal( layoutId, m_layoutModels, param, err );
    if ( !tableId.empty() )
        m_impl->initTableInternal( tableId, tableAlgo, tableClsModelId, tableWiredModelId,
                                   m_tableModels, m_tableClsModels, param, err );
    return true;
}

bool OcrCliEngine::detect( const std::string &imgPath, const std::string &mode,
                           json &out, std::string &err ) {
    if ( !m_impl ) {
        err = "OCR引擎未初始化";
        return false;
    }
    std::lock_guard<std::mutex> lk( m_impl->mutex );
    if ( !m_impl->loader ) {
        err = "OCR引擎未初始化";
        return false;
    }

    if ( mode == "plate" && m_impl->plateHandle ) {
        return m_impl->detectPlateOnly( imgPath, out, err );
    }

    if ( !m_impl->handle ) {
        err = "OCR引擎未初始化";
        return false;
    }

    if ( mode == "table" && m_impl->tableHandle ) {
        return m_impl->detectTableOnly( imgPath, out, err );
    }

    if ( m_impl->layoutHandle ) {
        return m_impl->detectWithLayout( imgPath, out, err );
    }

    OcrResultList results;
    memset( &results, 0, sizeof( results ) );

    int rc = m_impl->loader->run_file( m_impl->handle, imgPath.c_str(),
                                       -1, -1, -1, -1, &results );
    if ( rc != 0 ) {
        const char *libErr = m_impl->loader->last_error();
        err = libErr ? std::string( "OCR识别失败: " ) + libErr : "OCR识别失败";
        LOG_ERROR << "OCR识别失败 imgPath=" << imgPath << " err=" << err << std::endl;
        return false;
    }

    json blocks = json::array();
    std::string fullText;
    for ( int i = 0; i < results.count; i++ ) {
        const OcrResult &r = results.items[i];
        json box = json::array();
        for ( int j = 0; j < 4; j++ )
            box.push_back( { { "x", r.box[j].x }, { "y", r.box[j].y } } );
        std::string text = r.text ? r.text : "";
        blocks.push_back( {
            { "type", std::string( "text" ) },
            { "text", text },
            { "score", r.score },
            { "box", box },
        } );
        if ( !fullText.empty() )
            fullText += "\n";
        fullText += text;
    }

    out = {
        { "text", fullText },
        { "blocks", blocks },
        { "stats", { { "blockCount", results.count } } } };

    int blockCount = results.count;
    m_impl->loader->free_results( &results );
    LOG_DEBUG << "OCR识别成功 文本块数=" << blockCount;
    return true;
}

bool OcrCliEngine::cropImageRegion( const std::string &imgPath,
                                    int x1, int y1, int x2, int y2,
                                    const std::string &outPath, std::string &err ) {
    if ( !m_impl || !m_impl->loader ) {
        err = "OCR引擎未初始化";
        return false;
    }
    std::lock_guard<std::mutex> lk( m_impl->mutex );
    int rc = m_impl->loader->crop_image_file( imgPath.c_str(), x1, y1, x2, y2,
                                              outPath.c_str() );
    if ( rc != 0 ) {
        const char *libErr = m_impl->loader->last_error();
        err = libErr ? std::string( "裁剪图片区域失败: " ) + libErr : "裁剪图片区域失败";
        return false;
    }
    return true;
}