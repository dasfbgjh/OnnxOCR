#ifndef OCR_CLI_ENGINE_H
#define OCR_CLI_ENGINE_H

#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <filesystem>

namespace fs = std::filesystem;
using json = nlohmann::json;

struct OcrCliModelInfo {
    std::string id;
    std::string name;
    std::string detPath;
    std::string recPath;
    std::string keyPath;
};

struct OcrCliLayoutModelInfo {
    std::string id;
    std::string name;
    std::string modelPath;
    int modelType = 0;
};

struct OcrCliTableModelInfo {
    std::string id;
    std::string name;
    std::string modelPath;
    int modelType = 0;
};

struct OcrCliClsModelInfo {
    std::string id;
    std::string name;
    std::string modelPath;
    int clsModelType = 0;
};

struct OcrCliPlateModelInfo {
    std::string id;
    std::string name;
    std::string detPath;
    std::string recPath;
};

struct OcrCliRunParam {
    int deviceType = 0;
    int deviceId = 0;
    int maxSideLen = 960;
    std::string limitType = "max";
    float boxScoreThresh = 0.3f;
    float boxThresh = 0.6f;
    float unClipRatio = 1.5f;
    int useDilation = 0;
    std::string scoreMode = "fast";
    std::string boxType = "quad";
    int useSpaceChar = 1;
    int recBatchNum = 6;
    float dropScore = 0.5f;
    int clsBatchNum = 6;
    float clsThresh = 0.9f;
};

class OcrCliEngine {
public:
    OcrCliEngine( const std::string &exeDir, const std::string &modelDir );
    ~OcrCliEngine();

    OcrCliEngine( const OcrCliEngine & ) = delete;
    OcrCliEngine &operator=( const OcrCliEngine & ) = delete;

    bool ensureLoaded( const std::string &mode,
                       const std::string &modelId,
                       const std::string &clsModelId,
                       const std::string &layoutId,
                       const std::string &tableId,
                       const std::string &tableAlgo,
                       const std::string &tableClsModelId,
                       const std::string &tableWiredModelId,
                       const std::string &plateModelId,
                       const OcrCliRunParam &param,
                       std::string &err );

    bool detect( const std::string &imgPath, const std::string &mode,
                 json &out, std::string &err );

    /* 裁剪原图中的指定矩形区域并保存为图片文件（用于图片块导出） */
    bool cropImageRegion( const std::string &imgPath,
                          int x1, int y1, int x2, int y2,
                          const std::string &outPath, std::string &err );

    const std::vector<OcrCliModelInfo> &getTextModels() const { return m_textModels; }
    const std::vector<OcrCliClsModelInfo> &getClsModels() const { return m_clsModels; }
    const std::vector<OcrCliLayoutModelInfo> &getLayoutModels() const { return m_layoutModels; }
    const std::vector<OcrCliTableModelInfo> &getTableModels() const { return m_tableModels; }
    const std::vector<std::string> &getTableClsModels() const { return m_tableClsModels; }
    const std::vector<OcrCliPlateModelInfo> &getPlateModels() const { return m_plateModels; }

    /* 表格识别引擎是否就绪 */
    bool hasTableEngine() const;

    /* 设置 OCR 引擎日志等级（OCR_LOG_* 枚举值） */
    void setLogLevel( int level );

private:
    std::string m_exeDir;
    std::string m_modelRoot;
    std::vector<OcrCliModelInfo> m_textModels;
    std::vector<OcrCliClsModelInfo> m_clsModels;
    std::vector<OcrCliLayoutModelInfo> m_layoutModels;
    std::vector<OcrCliTableModelInfo> m_tableModels;
    std::vector<std::string> m_tableClsModels;
    std::vector<OcrCliPlateModelInfo> m_plateModels;

    void scanModels();

    const OcrCliModelInfo *findTextModel( const std::string &id ) const;
    const OcrCliClsModelInfo *findClsModel( const std::string &id ) const;
    const OcrCliLayoutModelInfo *findLayoutModel( const std::string &id ) const;
    const OcrCliTableModelInfo *findTableModel( const std::string &id ) const;
    const OcrCliPlateModelInfo *findPlateModel( const std::string &id ) const;

    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

#endif // OCR_CLI_ENGINE_H