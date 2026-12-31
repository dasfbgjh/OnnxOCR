#ifndef OCR_CLI_CONFIG_H
#define OCR_CLI_CONFIG_H

#include <filesystem>
#include <string>

struct OcrCliConfig {
    std::string modelRoot;             /* 模型根目录，为空时使用 <exe目录>/models */
    std::string textModel;             /* 文本识别模型ID，即 models/text 下的子目录名，如 paddle-server-v5 */
    std::string clsModel;              /* 方向分类模型相对路径，如 angle/paddle-v5.onnx、orientation/rapid.onnx，为空则禁用 */
    std::string layoutModel;           /* 版面分析模型相对路径，如 pp_layout_cdla/layout_cdla.onnx，为空则不启用版面分析 */
    std::string tableAlgo = "wireless"; /* 表格算法：wireless(无线表格) / wired(有线表格) / combined(自动分类) */
    std::string tableModel;            /* 表格模型相对路径，如 slanet_plus/slanet-plus.onnx，指定后忽略 tableAlgo 的自动选择 */
    std::string tableWirelessModel;    /* 无线表格模型ID，仅 combined 模式使用，为空时自动选取第一个无线模型 */
    std::string tableWiredModel;       /* 有线表格模型ID，仅 combined 模式使用，为空时自动选取第一个有线模型 */
    std::string tableClsModel;         /* 表格分类模型文件路径，仅 combined 模式使用，用于区分有线/无线表格 */
    std::string plateModel;            /* 车牌模型ID，对应 models/car_plate 下的模型目录 */
    std::string mode = "doc";          /* 识别模式：doc(文档) / table(表格) / plate(车牌) */
    std::string device = "cpu";        /* 推理设备：cpu / gpu(CUDA) / directml(DirectML，仅 Windows) */
    int deviceId = 0;                  /* 设备ID：CUDA 为显卡编号，DirectML 为适配器序号 */
    int maxSideLen = 960;              /* 检测输入图像边长限制，最长边(或最短边)缩放到此值，影响精度与速度 */
    std::string limitType = "max";     /* 缩放限制方式：max(限制最长边) / min(限制最短边) */
    float boxScoreThresh = 0.3f;       /* DB 概率图二值化阈值，值越大检测框越少 */
    float boxThresh = 0.6f;            /* 文本框置信度阈值，值越大保留框越少 */
    float unClipRatio = 1.5f;          /* 检测框膨胀比例，值越大框越宽松 */
    int dilation = 0;                  /* 是否对概率图做形态学膨胀：0禁用 / 1启用（改善密集文字检测） */
    std::string scoreMode = "fast";    /* 框置信度计算方式：fast(取框内最小概率) / slow(取框内平均概率) */
    std::string boxType = "quad";      /* 输出框类型：quad(四边形4点) / poly(多边形>4点) */
    int spaceChar = 1;                 /* 是否启用空格字符识别：0禁用 / 1启用 */
    int recBatchNum = 6;               /* 识别批处理大小，增大可提升吞吐但占用更多显存 */
    float dropScore = 0.5f;            /* 识别结果丢弃阈值，低于此置信度的文本被丢弃 */
    int clsBatchNum = 6;               /* 方向分类批处理大小，增大可提升吞吐但占用更多显存 */
    float clsThresh = 0.9f;            /* 方向分类置信度阈值，低于此值不采纳分类结果 */
};

bool loadConfigFromFile( const std::filesystem::path &path, OcrCliConfig &cfg, std::string &err );
bool saveConfigToFile( const std::filesystem::path &path, const OcrCliConfig &cfg, std::string &err );

#endif // OCR_CLI_CONFIG_H