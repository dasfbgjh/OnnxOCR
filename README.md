# OnnxOCR — C++ ONNX OCR Library

基于 ONNX Runtime + OpenCV 的多功能文档智能 C++ 库，提供纯 C 导出接口。将 Python 版 [OnnxOCR](https://github.com/jingsongliujing/OnnxOCR) 的核心功能用 C++ 重新实现，编译为跨平台共享库（Windows: `OnnxOCR.dll`，Linux: `libOnnxOCR.so`，macOS: `libOnnxOCR.dylib`）。

## 功能概览

| 功能模块 | 说明 | C API 前缀 |
|---------|------|-----------|
| **文本识别 (OCR)** | 文本检测 → 角度分类 → 文本识别完整管线 | `ocr_` |
| **车牌识别** | 车牌检测 + 车牌文本识别 | `plate_` |
| **版面分析（统一）** | PP-Structure / pp_doclayoutv2 / YOLOv8 / DocLayout YOLO 版面检测 | `doclayout_yolo_` |
| **表格识别** | SLANet+/PP-Structure/UNet 表格结构识别 | `table_` |
| **命令行工具** | `ocr-cli`：批量图片 OCR、目录递归扫描、HTML/JSON 结果输出 | — |

## 特性

- **纯 C 导出接口**：可在 C/C++、C#、Python ctypes、Java JNI 等环境调用
- **动态加载支持**：内置 `ocr::OcrLoader` 类，运行时加载库无需导入库
- **RAII 资源管理**：`OcrHandleGuard`/`OcrResultGuard`/`PlateHandleGuard`/`TableHandleGuard`/`DocLayoutYOLOHandleGuard` 等守卫类自动释放资源
- **GPU 加速**：可选 CUDA / DirectML 后端（所有模块均支持）
- **PaddleOCR 兼容**：支持 PPOCRv4 / PPOCRv5 模型
- **多版面分析引擎**：PP-Structure / pp_doclayoutv2 / YOLOv8 / DocLayout YOLO（统一接口）
- **多表格识别引擎**：SLANet+（无线表格）/ UNet（有线表格）/ 自动分类模式
- **图像显示辅助**：`image_show_rects` / `image_show_rects_file` 可视化调试
- **日志系统**：可配置日志等级 + 自定义回调函数，各模块关键位置内置日志输出
- **命令行工具**：内置 `ocr-cli`，支持文档/表格/车牌三种模式、批量图片与目录递归扫描、HTML/JSON 双格式结果输出

## 目录结构

```
OnnxOCR/
├── CMakeLists.txt                      # 根构建配置（库版本 1.0.1）
├── README.md
├── core/                               # 核心库（编译为 OnnxOCR 动态库）
│   ├── CMakeLists.txt
│   ├── lib/                            # 公开头文件与辅助库
│   │   ├── ocr.h                       #   C API 定义（所有模块）
│   │   └── ocr_loader.h/.cpp           #   OcrLoader 动态加载器 + RAII 守卫
│   ├── src/                            # 源码（按功能模块组织）
│   │   ├── ocr.cpp                     #   C API 统一实现入口
│   │   ├── common/                     #   公共组件（会话/预处理/CTC/日志/工具）
│   │   ├── text/                       #   文本检测、识别、角度分类、OCR 管线
│   │   ├── plate/                      #   车牌检测 + 识别
│   │   ├── table/                      #   SLANet+/UNet 表格识别、表格分类
│   │   └── layout/                     #   PP-Structure/pp_doclayoutv2/YOLOv8/DocLayout YOLO
│   └── 3rdparty/                       #   ONNX Runtime + OpenCV 静态库
├── cli/                                # 命令行工具 ocr-cli
│   ├── CMakeLists.txt
│   ├── src/                            #   主程序、引擎封装、配置加载、HTML 输出
│   └── 3rdparty/                       #   CLI11 + nlohmann/json 头文件
├── test/                               # 示例/测试程序
│   ├── test1.cpp                       #   静态链接示例（直接调用 C API）
│   └── test2.cpp                       #   动态加载示例（OcrLoader）
├── models/                             # 模型文件目录
│   ├── text/                           #   文本识别模型（每个子目录含 det.onnx/rec.onnx/keys.txt）
│   ├── text_cls/                       #   角度/方向分类模型
│   │   ├── angle/                      #     2类角度分类（0°/180°）
│   │   └── orientation/                #     4类方向分类（0°/90°/180°/270°）
│   ├── car_plate/                      #   车牌识别模型
│   ├── table/                          #   表格识别模型
│   └── layout/                         #   版面分析模型
└── build/                              # 构建输出（生成后可见）
```

## 构建

### 前置要求

- CMake ≥ 3.10
- C++17 编译器（Windows: MSVC 2019+，Linux: GCC 7+，macOS: Clang 10+）

### 构建步骤

Windows：

```bash
cmake -B build -G "Visual Studio 16 2019" -A x64
cmake --build build --config Release --parallel
```

Linux / macOS：

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

构建产物：

| 平台    | 输出 |
|---------|------|
| Windows | `build/bin/Release/OnnxOCR.dll` + `build/lib/Release/OnnxOCR.lib` |
| Linux   | `build/bin/libOnnxOCR.so` |
| macOS   | `build/bin/libOnnxOCR.dylib` |

同时会构建命令行工具 `ocr-cli`，Windows 下输出到 `build/bin/Release/ocr-cli.exe`，并自动把 `OnnxOCR.dll`、`onnxruntime.dll` 拷贝到同目录，可直接运行。若需 CUDA 推理，额外把 `3rdparty/onnxruntime-1.24.26/windows-x64/lib/onnxruntime_providers_cuda.dll` 拷贝到 exe 同目录（或用 `-DONNXRUNTIME_COPY_CUDA_PROVIDER=ON` 让构建自动拷贝）；若需 DirectML 推理，把 `DirectML.dll`（及 `dxcompiler.dll`）拷贝到 exe 同目录。

## 命令行工具 ocr-cli

`ocr-cli` 是基于动态加载方式封装的批量 OCR 工具，无需编译依赖即可使用：它通过 `ocr::OcrLoader` 在运行时加载 `OnnxOCR.dll`/`libOnnxOCR.so`，因此**替换模型或升级核心库都不需要重新编译 CLI**。

### 基本用法

```bash
ocr-cli [选项] <图片或目录> [图片或目录] ...
```

- 位置参数可以混用：既支持单个图片文件，也支持目录（目录会**递归**扫描 `.jpg/.jpeg/.png/.bmp/.tif/.tiff/.webp` 并按文件名排序）
- 未指定模型时自动选择 `models` 目录下的第一个可用模型
- 未指定 `-o` 时默认输出 `ocr_results.html`

### 命令行选项

| 选项 | 说明 |
|------|------|
| `-h,--help` | 显示帮助信息 |
| `-V,--version` | 显示版本号（与核心库版本一致） |
| `-c,--config` | 配置文件路径（默认 `<exe目录>/ocr.json`） |
| `--model-root` | 模型根目录（覆盖配置文件中的 `modelRoot`） |
| `--text-model` | 文本识别模型 ID（`models/text` 下的子目录名，如 `paddle-server-v5`） |
| `--cls-model` | 角度/方向检测模型 ID（`models/text_cls` 下的相对路径，如 `angle/paddle-v5.onnx`、`orientation/rapid.onnx`） |
| `--layout-model` | 版面分析模型 ID（`models/layout` 下的相对路径，如 `pp_layout_cdla/layout_cdla.onnx`） |
| `--mode` | 识别模式：`doc`（文档，默认）/ `table`（表格）/ `plate`（车牌） |
| `--table-algo` | 表格算法：`wireless`（默认）/ `wired` / `combined` |
| `--table-model` | 表格模型 ID（`models/table` 下的相对路径，如 `slanet_plus/slanet-plus.onnx`） |
| `--table-wireless-model` | 无线表格模型 ID（combined 模式） |
| `--table-wired-model` | 有线表格模型 ID（combined 模式） |
| `--table-cls-model` | 表格分类模型文件路径（combined 模式） |
| `--plate-model` | 车牌模型 ID |
| `--device` | 推理设备：`cpu`（默认）/ `gpu`（NVIDIA CUDA）/ `directml`（DirectML，仅 Windows） |
| `--device-id` | 设备 ID：CUDA 为显卡编号，DirectML 为适配器序号，默认 `0` |
| `-o,--output` | 输出 HTML 文件路径（默认 `ocr_results.html`） |
| `--json` | 同时输出 JSON 结果文件 |
| `-v,--verbose` | 打开引擎调试日志（等价于 `OCR_LOG_DEBUG`，默认 `OCR_LOG_WARN`） |
| `--list-models` | 列出所有可用模型并退出 |
| `--gen-config` | 生成默认配置文件并退出 |

### 使用示例

查看可用模型（首次运行会自动生成默认配置 `ocr.json`）：

```bash
ocr-cli --list-models
```

文档模式识别单张图片，同时输出 HTML 和 JSON：

```bash
ocr-cli --json out.json -o out.html docs/sample.png
```

文档模式下若找到版面分析模型，会先做版面分析再按阅读顺序逐区域 OCR，表格区域交给表格引擎识别，图片区域仅保留位置；版面分析失败时自动回退为整图纯 OCR。

批量处理整个目录（递归扫描子目录），并打开调试日志观察各阶段耗时：

```bash
ocr-cli -v --mode doc --json results.json -o results.html ./scans
```

表格识别（无线表格 / 有线表格 / 自动分类）：

```bash
ocr-cli --mode table --table-algo wireless table.png
ocr-cli --mode table --table-algo wired table.png
ocr-cli --mode table --table-algo combined \
        --table-cls-model models/table/cls/cls.onnx \
        --table-wireless-model slanet_plus/slanet-plus.onnx \
        --table-wired-model unet/unet.onnx table.png
```

车牌识别：

```bash
ocr-cli --mode plate car.jpg
```

使用 GPU 加速（CUDA 需将 `onnxruntime_providers_cuda.dll` 放到 exe 同目录；DirectML 需 `DirectML.dll`）：

```bash
ocr-cli --device gpu --device-id 0 test.jpg
ocr-cli --device directml --device-id 0 test.jpg
```

指定模型与模型目录（模型目录默认为 `<exe目录>/models`，可用 `--model-root` 指向其他位置）：

```bash
ocr-cli --model-root D:/models --text-model paddle-server-v5 --cls-model angle/paddle-v5.onnx test.jpg
```

### 配置文件 ocr.json

CLI 启动时读取 `<exe目录>/ocr.json`；文件不存在或格式错误时会自动生成/重建默认配置，命令行参数优先级高于配置文件。

| 字段 | 说明 | 默认值 |
|------|------|--------|
| `modelRoot` | 模型根目录 | 自动探测 |
| `textModel` | 文本识别模型 ID | 空（自动选第一个） |
| `clsModel` | 角度/方向模型 ID（`angle/*.onnx` 为 2 类角度，`orientation/*.onnx` 为 4 类方向） | 空（自动选第一个） |
| `layoutModel` | 版面分析模型 ID | 空（doc 模式自动选第一个） |
| `plateModel` | 车牌模型 ID | 空（自动选第一个） |
| `mode` | 识别模式 | `doc` |
| `tableAlgo` | 表格算法 | `wireless` |
| `tableModel` / `tableWirelessModel` / `tableWiredModel` / `tableClsModel` | 表格模型配置 | 空 |
| `maxSideLen` | 检测长边限制 | `960` |
| `limitType` | `max` / `min` | `max` |
| `boxScoreThresh` / `boxThresh` / `unClipRatio` | DB 检测参数 | `0.3` / `0.6` / `1.5` |
| `dilation` / `scoreMode` / `boxType` | DB 后处理参数 | `0` / `fast` / `quad` |
| `recBatchNum` / `dropScore` | 识别批大小与过滤阈值 | `6` / `0.5` |
| `clsBatchNum` / `clsThresh` | 分类批大小与阈值 | `6` / `0.9` |
| `spaceChar` | 是否保留空格字符 | `1` |

### 输出格式

**HTML**：按图片分页展示，标题、正文、表格（渲染为 `<table>`）、图片区域、车牌均按版面类型分别排版，末尾附带文本块统计，可直接用浏览器打开或打印。

**JSON**（`--json` 指定路径）：

```json
{
  "summary": { "total": 2, "success": 2, "failure": 0 },
  "files": [
    {
      "file": "docs/a.png",
      "name": "a.png",
      "result": {
        "text": "Helo OCR 2026",
        "blocks": [
          { "type": "text", "class": "text", "score": 0.56, "text": "Helo OCR 2026",
            "box": [ { "x": 62.4, "y": 150.8 }, { "x": 385.0, "y": 150.8 },
                     { "x": 385.0, "y": 197.5 }, { "x": 62.4, "y": 197.5 } ] }
        ],
        "stats": { "blockCount": 1, "layoutCount": 1 }
      }
    }
  ]
}
```

表格模式的结果在 `blocks` 中额外包含 `table` 字段（`rows` 二维数组、`rowCount`、`colCount`、`cellBoxes`），车牌模式的结果包含 `plateType`。

### 退出码

| 退出码 | 含义 |
|--------|------|
| `0` | 全部图片识别成功 |
| `1` | 参数错误、引擎初始化失败、无有效图片、写文件失败，或存在识别失败的图片 |

## 快速开始

### 文本识别 (OCR)

```cpp
#include "ocr.h"

int main() {
    OcrConfig config = {};
    config.det_model_path       = "models/text/paddle-ch-mobile-v4/det.onnx";
    config.rec_model_path       = "models/text/paddle-ch-mobile-v4/rec.onnx";
    config.rec_char_dict_path   = "models/text/paddle-ch-mobile-v4/keys.txt";
    config.cls_model_path       = "models/text_cls/angle/paddle-v4.onnx";
    config.cls_model_type       = CLS_MODEL_ANGLE;   // 2类角度；4类方向用 CLS_MODEL_ORIENTATION

    OcrHandle* handle = ocr_create(&config);
    if (!handle) { printf("Error: %s\n", ocr_last_error()); return 1; }

    OcrResultList results = {};
    if (ocr_run_file(handle, "test.jpg", -1,-1,-1,-1, &results) == 0) {
        for (int i = 0; i < results.count; ++i)
            printf("[%d] text='%s' score=%.3f\n", i, results.items[i].text, results.items[i].score);
        ocr_free_results(&results);
    }
    ocr_destroy(handle);
    return 0;
}
```

### 车牌识别

```cpp
PlateConfig cfg = {};
cfg.detect_model_path = "models/car_plate/det.onnx";
cfg.rec_model_path    = "models/car_plate/rec.onnx";
cfg.min_score         = 0.4f;

PlateHandle* handle = plate_create(&cfg);
PlateResultList results = {};
plate_run_file(handle, "car.jpg", &results);
for (int i = 0; i < results.count; ++i)
    printf("Plate: %s (%s) score=%.3f\n", results.items[i].plate, results.items[i].type, results.items[i].score);
plate_free_results(&results);
plate_destroy(handle);
```

### 版面分析

PP-Structure、pp_doclayoutv2、YOLOv8 版面和 DocLayout YOLO 版面已合并为统一接口，通过 `model_type` 区分。

```cpp
// PP-Structure CDLA（中文文档）
DocLayoutYOLOConfig cfg = {};
cfg.model_path = "models/layout/pp_layout_cdla/layout_cdla.onnx";
cfg.model_type = PP_LAYOUT_CDLA;

// pp_doclayoutv2（含阅读顺序）
cfg.model_path = "models/layout/pp_doclayout_v2/doclayout_pp_v2.onnx";
cfg.model_type = PP_DOCLAYOUT_V2;

// YOLOv8-paper 版面分析
cfg.model_path = "models/yolov8_layout_paper.onnx";
cfg.model_type = YOLO_LAYOUT_PAPER;

// DocLayout YOLO 版面分析
cfg.model_path = "models/doclayout_yolo.onnx";
cfg.model_type = DOCLAYOUT_YOLO_DOCSTRUCTBENCH;
cfg.conf_thresh = 0.2f;

DocLayoutYOLOHandle* handle = doclayout_yolo_create(&cfg);
DocLayoutItemList results = {};
doclayout_yolo_run_file(handle, "doc.jpg", &results);
for (int i = 0; i < results.count; ++i)
    printf("[%d] %s order=%d (%.3f)\n",
           results.items[i].class_id, results.items[i].class_name,
           results.items[i].order, results.items[i].score);
doc_layout_free_results(&results);
doclayout_yolo_destroy(handle);
```

### 表格识别

```cpp
// SLANet+ 无线表格
TableConfig cfg = {};
cfg.model_path = "models/table/slanet_plus/slanet-plus.onnx";
cfg.model_type = TABLE_MODEL_SLANET_PLUS;

// UNet 有线表格
cfg.model_path = "models/table/unet/unet.onnx";
cfg.model_type = TABLE_MODEL_UNET;

// 自动分类模式（先分类再选模型）
cfg.model_type = TABLE_MODEL_UNET_SLANET_PLUS;
cfg.model_path      = "models/table/slanet_plus/slanet-plus.onnx";  // SLANet+模型
cfg.unet_model_path = "models/table/unet/unet.onnx";
cfg.cls_model_path  = "models/table/cls/cls.onnx";

TableHandle* handle = table_create(&cfg);
TableResult result = {};
table_run_file(handle, "table.jpg", &result);
printf("Cells: %d, Score: %.3f\n", result.cell_count, result.score);
table_free_result(&result);
table_destroy(handle);
```

### 动态加载方式（无需导入库）

```cpp
#include "ocr_loader.h"

ocr::OcrLoader loader("OnnxOCR.dll");
ocr::OcrHandleGuard handle(loader, loader.create_or_throw(&config));
ocr::OcrResultGuard results(loader);
loader.run_file(handle.get(), "test.jpg", -1,-1,-1,-1, results.get());
```

其他模块同样提供了 `PlateHandleGuard`/`PlateResultGuard`、`TableHandleGuard`/`TableResultGuard`、`DocLayoutYOLOHandleGuard`/`DocLayoutResultGuard` 等守卫类。

### 从内存运行（无需图片文件）

```c
OcrResultList results;
ocr_run(handle, bgr_buffer, width, height, -1,-1,-1,-1, &results);
ocr_free_results(&results);
```

### 日志系统

库内置日志系统，支持设置日志等级和注册回调函数，所有日志输出均通过回调函数传递给调用方。

#### 日志等级

| 等级 | 值 | 说明 |
|------|---|------|
| `OCR_LOG_TRACE` | 0 | 最详细：每帧图像尺寸、推理形状、推理耗时(ms)、每批次处理细节 |
| `OCR_LOG_DEBUG` | 1 | 调试信息：检测框数量、NMS 结果、识别完成数、过滤统计 |
| `OCR_LOG_INFO` | 2 | 关键流程：模块初始化参数、模型加载完成 |
| `OCR_LOG_WARN` | 3 | 警告：warm-up 推理失败等非致命异常 |
| `OCR_LOG_ERROR` | 4 | 错误 |
| `OCR_LOG_OFF` | 5 | 关闭所有日志 |

默认等级为 `OCR_LOG_WARN`（仅输出警告和错误）。

#### 使用示例

```c
#include "ocr.h"

// 自定义日志回调
void my_log_callback(int level, const char* tag, const char* msg) {
    const char* level_names[] = {"TRACE", "DEBUG", "INFO", "WARN", "ERROR"};
    printf("[%s][%s] %s\n", level_names[level], tag, msg);
}

int main() {
    // 设置日志等级（开启 DEBUG 级别）
    ocr_set_log_level(OCR_LOG_DEBUG);

    // 注册日志回调
    ocr_set_log_callback(my_log_callback);

    // 之后所有模块的日志都会通过 my_log_callback 输出
    OcrConfig config = {};
    // ... 配置省略 ...
    OcrHandle* handle = ocr_create(&config);
    // 创建时会输出 INFO 级别日志：
    //   [INFO][ocr] ocr_create: det=... rec=... dict=... cls=... device=CPU id=0

    OcrResultList results = {};
    ocr_run_file(handle, "test.jpg", -1,-1,-1,-1, &results);
    // 运行时会输出 DEBUG 级别日志：
    //   [DEBUG][ocr] TextSystem: detected 5 text boxes
    //   [DEBUG][ocr] TextSystem: cropped 5 text regions (from 5 boxes)
    //   [DEBUG][ocr] TextSystem: 5 results after drop_score filter (threshold=0.50, dropped=0)

    ocr_free_results(&results);
    ocr_destroy(handle);
    return 0;
}
```

#### 各模块日志标签

| 标签 | 模块 | 典型日志内容 |
|------|------|-------------|
| `session` | ONNX 推理会话 | 模型加载、输入输出数量、推理耗时(ms) |
| `det` | 文本检测 | 预处理尺寸/缩放比、输出形状、DB 后处理框数 |
| `rec` | 文本识别 | 批次信息、max_wh_ratio、推理形状、CTC 解码维度 |
| `cls` | 方向分类 | 批次信息、旋转操作(90°/180°/270°)及分数 |
| `ocr` | OCR 管线 | 检测/裁剪/分类/识别各步骤数量、drop_score 过滤统计 |
| `plate` | 车牌识别 | letterbox 参数、检测数/NMS 结果、车牌文本/分数 |
| `table` | 表格识别 | 模型类型选择、表格分类结果、解码 token/cell/score |
| `layout` | 版面分析 | 输入尺寸、推理形状、NMS 前后检测数量 |

#### 动态加载方式

```cpp
ocr::OcrLoader loader("OnnxOCR.dll");
loader.set_log_level(OCR_LOG_DEBUG);
loader.set_log_callback(my_log_callback);
```

## API 参考

完整接口定义见 [core/lib/ocr.h](core/lib/ocr.h)，动态加载器见 [core/lib/ocr_loader.h](core/lib/ocr_loader.h)。

### 核心 API 一览

| 函数 | 说明 |
|------|------|
| **文本识别** | |
| `ocr_create` / `ocr_destroy` | 创建/销毁 OCR 引擎 |
| `ocr_run` / `ocr_run_file` | 对内存图像/文件执行 OCR |
| `ocr_free_results` | 释放结果列表 |
| **车牌识别** | |
| `plate_create` / `plate_destroy` | 创建/销毁车牌识别器 |
| `plate_run` / `plate_run_file` | 识别车牌 |
| `plate_free_results` | 释放结果列表 |
| **版面分析** | |
| `doclayout_yolo_create` / `doclayout_yolo_destroy` | 创建/销毁版面分析器 |
| `doclayout_yolo_run` / `doclayout_yolo_run_file` | 分析文档版面 |
| `doc_layout_free_results` | 释放结果列表 |
| **表格识别** | |
| `table_create` / `table_destroy` | 创建/销毁表格识别器 |
| `table_run` / `table_run_file` | 识别表格结构 |
| `table_free_result` | 释放结果 |
| **辅助** | |
| `ocr_last_error` | 获取最近错误信息（线程局部） |
| `ocr_version` | 获取库版本 |
| `image_show_rects` / `image_show_rects_file` | 可视化调试 |
| **日志** | |
| `ocr_set_log_level` | 设置日志等级（`OcrLogLevel` 枚举值） |
| `ocr_get_log_level` | 获取当前日志等级 |
| `ocr_set_log_callback` | 注册日志回调函数（`OcrLogCallback` 类型） |

### OcrConfig 字段

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `det_model_path` | string | — | 检测 ONNX 模型路径（必填） |
| `rec_model_path` | string | — | 识别 ONNX 模型路径（必填） |
| `rec_char_dict_path` | string | — | 字符字典路径（必填） |
| `cls_model_path` | string | NULL | 方向分类模型路径（NULL 禁用） |
| `cls_model_type` | int | 0 | `ClsModelType`枚举值：0=`CLS_MODEL_NONE`（禁用），1=`CLS_MODEL_ANGLE`（2类角度 0°/180°），2=`CLS_MODEL_ORIENTATION`（4类方向 0°/90°/180°/270°） |
| `device_type` | int | 0 | `OcrDeviceType`枚举值：0=`OCR_DEVICE_CPU`（CPU），1=`OCR_DEVICE_GPU`（NVIDIA GPU / CUDA），2=`OCR_DEVICE_DIRECTML`（DirectML，仅 Windows） |
| `device_id` | int | 0 | 设备ID：CUDA 为显卡编号，DirectML 为适配器序号 |
| `det_limit_side_len` | float | 960 | 检测图像长边限制 |
| `det_limit_type` | string | "max" | "max" 或 "min" |
| `det_db_thresh` | float | 0.3 | DB 二值化阈值 |
| `det_db_box_thresh` | float | 0.6 | 文本框平均分阈值 |
| `det_db_unclip_ratio` | float | 1.5 | 多边形扩展比例 |
| `use_dilation` | int | 0 | 是否对分割图膨胀 |
| `det_db_score_mode` | string | "fast" | "fast" 或 "slow" |
| `det_box_type` | string | "quad" | "quad" 或 "poly" |
| `rec_batch_num` | int | 6 | 识别批大小 |
| `rec_image_c` | int | 3 | 识别输入图像通道数 |
| `rec_image_h` / `rec_image_w` | int | 48 / 320 | 识别输入图像尺寸 |
| `use_space_char` | int | 1 | 是否在字典中包含空格字符 |
| `drop_score` | float | 0.5 | 丢弃低于此分数的结果 |
| `cls_batch_num` | int | 6 | 分类批大小 |
| `cls_image_c` | int | 3 | 分类输入图像通道数 |
| `cls_image_h` / `cls_image_w` | int | 48 / 192（方向模型 224 / 224） | 分类输入图像尺寸 |
| `cls_thresh` | float | 0.9 | 分类置信度阈值 |

### 结果结构

```c
// 基础几何类型
typedef struct { float x; float y; } PointF;              // 二维点
typedef struct { int x1, y1, x2, y2; } RectBox;           // 矩形区域

// OCR 结果：4角点 + 文本 + 置信度
typedef struct { PointF box[4]; const char* text; float score; } OcrResult;

// 车牌结果：框 + 置信度 + 车牌号 + 类型 + 关键点
typedef struct { RectBox box; float score; const char* plate; const char* type; PointF landmarks[4]; } PlateResult;

// 版面结果：框 + 置信度 + 类别 + 阅读顺序
typedef struct { float box[4]; float score; int class_id; const char* class_name; int order; } DocLayoutItem;

// 表格结果：单元格 + 逻辑位置
typedef struct { PointF bbox[4]; } TableCell;              // 4个角点
// logic_points 为 RectBox 数组：x1=row_start, y1=row_end, x2=col_start, y2=col_end
```

### 日志相关类型

```c
// 日志等级枚举
typedef enum {
    OCR_LOG_TRACE = 0,  // 最详细
    OCR_LOG_DEBUG = 1,  // 调试
    OCR_LOG_INFO  = 2,  // 关键流程
    OCR_LOG_WARN  = 3,  // 警告（默认等级）
    OCR_LOG_ERROR = 4,  // 错误
    OCR_LOG_OFF   = 5   // 关闭
} OcrLogLevel;

// 日志回调函数类型
//   level: 日志等级（OcrLogLevel 枚举值）
//   tag:   模块标签（如 "ocr", "det", "rec", "cls", "plate", "table", "layout", "session"）
//   msg:   格式化后的日志消息
typedef void (*OcrLogCallback)(int level, const char* tag, const char* msg);
```

## 技术细节

### 文本识别管线

```
输入图像 (BGR)
  → TextDetector (DB算法, 检测文本框)
  → crop + TextClassifier/RapidOrientation (角度矫正)
  → TextRecognizer (CTC解码, 输出文本)
```

- **TextDetector**：DB (Differentiable Binarization) 算法，输入经 resize（长边≤960，32对齐）+ ImageNet 归一化
- **TextClassifier**：2类分类（0°/180°），输入 48×192
- **RapidOrientationClassifier**：4类方向分类（0°/90°/180°/270°），输入 224×224 center crop
- **TextRecognizer**：CTC 解码，输入 48×320（保持宽高比缩放+填充）

### 版面分析引擎对比

| 引擎 | 模型 | 输入尺寸 | 预处理 | 特点 |
|------|------|---------|--------|------|
| PP-Structure | CDLA/PublayNet | 800×608 | ImageNet 归一化 | DFL解码 + 多尺度NMS |
| pp_doclayoutv2 | doclayout_pp_v2 | 800×800 | Letterbox + /255 | 含阅读顺序，25类 |
| YOLOv8 | YOLOv8-paper/report/... | 640×640 | 直接resize + /255 | 轻量级，多种类别集 |
| DocLayout YOLO | docstructbench/d4la/... | 1024/1120/1600 | Letterbox + /255 | 高精度，11类 |


### 表格识别引擎对比

| 引擎 | 模型 | 输入尺寸 | 适用场景 |
|------|------|---------|---------|
| TableRecognizer (SLANet+) | slanet_plus/slanet-plus.onnx | 488×488 | 无线表格（最高精度） |
| TableRecognizer (PP-Structure) | slanet_plus/paddle-ch-mobile-v2.onnx、paddle-en-mobile-v2.onnx | 488×488 | 无线表格（中/英文） |
| UnetTableRecognizer | unet/unet.onnx | 1024×1024 | 有线/边框表格 |
| 自动分类模式 | cls/cls.onnx + UNet + SLANet+ | — | 自动判断有线/无线 |

## 许可证

遵循 OnnxOCR 项目许可证。