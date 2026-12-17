#ifndef OCR_CLI_CONFIG_H
#define OCR_CLI_CONFIG_H

#include <filesystem>
#include <string>

struct OcrCliConfig {
    std::string ocrDir;
    std::string model;
    std::string clsModel;
    std::string layout;
    std::string tableAlgo = "wireless";
    std::string tableModel;
    std::string tableWirelessModel;
    std::string tableWiredModel;
    std::string tableClsModel;
    std::string plateModel;
    std::string mode = "doc";
    int maxSideLen = 960;
    std::string limitType = "max";
    float boxScoreThresh = 0.3f;
    float boxThresh = 0.6f;
    float unClipRatio = 1.5f;
    int dilation = 0;
    std::string scoreMode = "fast";
    std::string boxType = "quad";
    int spaceChar = 1;
    int recBatchNum = 6;
    float dropScore = 0.5f;
    int clsBatchNum = 6;
    float clsThresh = 0.9f;
};

bool loadConfigFromFile( const std::filesystem::path &path, OcrCliConfig &cfg, std::string &err );
bool saveConfigToFile( const std::filesystem::path &path, const OcrCliConfig &cfg, std::string &err );

#endif // OCR_CLI_CONFIG_H