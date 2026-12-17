#ifndef HTML_RESULT_WRITER_H
#define HTML_RESULT_WRITER_H

#include <nlohmann/json.hpp>
#include <filesystem>
#include <string>
#include <vector>

using json = nlohmann::json;

struct HtmlResultItem {
    std::string filePath;
    std::string fileName;
    json data;
    std::string error;
};

std::string buildHtmlResult( const std::vector<HtmlResultItem> &results );
bool writeHtmlToFile( const std::filesystem::path &path, const std::vector<HtmlResultItem> &results );

#endif // HTML_RESULT_WRITER_H