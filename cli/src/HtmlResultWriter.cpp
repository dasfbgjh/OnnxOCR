#include "HtmlResultWriter.h"
#include <fstream>
#include <sstream>

static std::string escapeHtml( const std::string &s ) {
    std::string out;
    out.reserve( s.size() );
    for ( char c : s ) {
        switch ( c ) {
        case '&': out += "&amp;"; break;
        case '<': out += "&lt;"; break;
        case '>': out += "&gt;"; break;
        case '"': out += "&quot;"; break;
        default: out += c; break;
        }
    }
    return out;
}

// 将文件路径编码为可安全放入 HTML src 属性的 URL（保留路径分隔符）
static std::string urlEncodePath( const std::string &s ) {
    static const char hex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve( s.size() );
    for ( unsigned char c : s ) {
        if ( ( c >= 'A' && c <= 'Z' ) || ( c >= 'a' && c <= 'z' ) ||
             ( c >= '0' && c <= '9' ) || c == '-' || c == '_' || c == '.' ||
             c == '~' || c == '/' ) {
            out += static_cast<char>( c );
        } else {
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 0x0F];
        }
    }
    return out;
}

std::string buildHtmlResult( const std::vector<HtmlResultItem> &results ) {
    std::ostringstream html;

    html << "<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n";
    html << "<meta charset=\"UTF-8\">\n";
    html << "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n";
    html << "<title>OCR识别结果</title>\n";
    html << "<style>\n";
    html << "body { font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, sans-serif; max-width: 900px; margin: 0 auto; padding: 1rem; color: #333; }\n";
    html << "h1 { font-size: 1.25rem; border-bottom: 1px solid #ddd; padding-bottom: 0.5rem; }\n";
    html << "h2 { font-size: 1rem; margin-top: 1.5rem; color: #555; word-break: break-all; }\n";
    html << ".page { margin-bottom: 2rem; padding-bottom: 1rem; border-bottom: 1px solid #eee; }\n";
    html << ".page:last-child { border-bottom: none; }\n";
    html << ".text-block { font-size: 0.875rem; line-height: 1.6; margin: 0.25rem 0; }\n";
    html << ".title-block { font-size: 1rem; font-weight: 600; margin: 0.5rem 0; }\n";
    html << "table { border-collapse: collapse; width: 100%; margin: 0.5rem 0; font-size: 0.8125rem; }\n";
    html << "td, th { border: 1px solid #ddd; padding: 0.25rem 0.5rem; text-align: left; }\n";
    html << ".figure-block { color: #888; font-style: italic; margin: 0.5rem 0; }\n";
    html << ".figure-block img { display: block; max-width: 100%; border: 1px solid #eee; }\n";
    html << ".plate-block { font-size: 0.9375rem; font-weight: 600; letter-spacing: 0.05em; margin: 0.375rem 0; padding: 0.5rem 0.75rem; background: #f5f5f5; border: 1px solid #ddd; border-radius: 4px; }\n";
    html << ".stats { font-size: 0.75rem; color: #888; margin-top: 0.25rem; }\n";
    html << ".error-block { color: #b91c1c; font-size: 0.8125rem; margin: 0.25rem 0; }\n";
    html << ".summary { font-size: 0.875rem; color: #555; margin-bottom: 1rem; }\n";
    html << "</style>\n</head>\n<body>\n";
    html << "<h1>OCR识别结果</h1>\n";

    int totalFiles = static_cast<int>( results.size() );
    int successCount = 0;
    int failCount = 0;
    for ( const auto &r : results ) {
        if ( r.error.empty() )
            successCount++;
        else
            failCount++;
    }

    html << "<div class=\"summary\">共 " << totalFiles << " 张图片，成功 "
         << successCount << " 张";
    if ( failCount > 0 )
        html << "，失败 " << failCount << " 张";
    html << "</div>\n";

    for ( const auto &r : results ) {
        html << "<div class=\"page\">\n";
        html << "<h2>" << escapeHtml( r.fileName.empty() ? r.filePath : r.fileName ) << "</h2>\n";

        if ( !r.error.empty() ) {
            html << "<div class=\"error-block\">识别失败: " << escapeHtml( r.error ) << "</div>\n";
        } else if ( !r.data.is_null() ) {
            const json &data = r.data;
            if ( data.contains( "blocks" ) && data["blocks"].is_array() && !data["blocks"].empty() ) {
                for ( const auto &block : data["blocks"] ) {
                    std::string type = block.value( "type", "text" );
                    if ( type == "title" ) {
                        html << "<div class=\"title-block\">" << escapeHtml( block.value( "text", "" ) ) << "</div>\n";
                    } else if ( type == "figure" ) {
                        std::string image = block.value( "image", "" );
                        if ( !image.empty() ) {
                            html << "<div class=\"figure-block\"><img src=\""
                                 << urlEncodePath( image ) << "\" alt=\"图片区域\"></div>\n";
                        } else {
                            html << "<div class=\"figure-block\">[图片区域]</div>\n";
                        }
                    } else if ( type == "table" && block.contains( "table" ) && block["table"].contains( "rows" ) ) {
                        html << "<table>\n";
                        for ( const auto &row : block["table"]["rows"] ) {
                            if ( !row.is_array() ) continue;
                            bool allEmpty = true;
                            for ( const auto &cell : row ) {
                                if ( cell.is_string() && !cell.get<std::string>().empty() ) {
                                    allEmpty = false;
                                    break;
                                }
                            }
                            if ( allEmpty ) continue;
                            html << "<tr>";
                            for ( const auto &cell : row ) {
                                html << "<td>" << escapeHtml( cell.is_string() ? cell.get<std::string>() : "" ) << "</td>";
                            }
                            html << "</tr>\n";
                        }
                        html << "</table>\n";
                    } else if ( type == "plate" ) {
                        std::string plateText = escapeHtml( block.value( "text", "" ) );
                        std::string plateType = block.value( "plateType", "" );
                        std::string plateTypeLabel;
                        if ( plateType == "single_layer" ) plateTypeLabel = "单层";
                        else if ( plateType == "double_layer" ) plateTypeLabel = "双层";
                        html << "<div class=\"plate-block\">" << plateText;
                        if ( !plateTypeLabel.empty() )
                            html << "  [" << escapeHtml( plateTypeLabel ) << "]";
                        html << "</div>\n";
                    } else {
                        std::string text = block.value( "text", "" );
                        std::string cleaned;
                        for ( char c : text ) {
                            if ( c == '\r' || c == '\n' )
                                cleaned += ' ';
                            else
                                cleaned += c;
                        }
                        html << "<div class=\"text-block\">" << escapeHtml( cleaned ) << "</div>\n";
                    }
                }
                html << "<div class=\"stats\">共 " << data["blocks"].size() << " 个文本块</div>\n";
            } else {
                html << "<div class=\"text-block\">" << escapeHtml( data.value( "text", "(未识别到文本)" ) ) << "</div>\n";
            }
        } else {
            html << "<div class=\"text-block\">(无结果)</div>\n";
        }

        html << "</div>\n";
    }

    html << "</body>\n</html>";
    return html.str();
}

bool writeHtmlToFile( const std::filesystem::path &path, const std::vector<HtmlResultItem> &results ) {
    std::string html = buildHtmlResult( results );
    std::ofstream ofs( path, std::ios::binary );
    if ( !ofs.is_open() )
        return false;
    ofs << html;
    return true;
}