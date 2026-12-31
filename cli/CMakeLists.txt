cmake_minimum_required(VERSION 3.10)
project(OnnxOCRCli)

add_executable(ocr-cli
    src/main.cpp
    src/OcrCliConfig.cpp
    src/OcrCliEngine.cpp
    src/HtmlResultWriter.cpp
    ${ONNXOCR_LIB_PATH}/ocr_loader.cpp
)
target_include_directories(ocr-cli PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/3rdparty

    ${ONNXOCR_LIB_PATH}
)
target_compile_definitions(ocr-cli PRIVATE
    -DOCR_VERSION="${OnnxOCR_VERSION}"
)

if(MSVC)
    target_compile_options(ocr-cli PRIVATE /MT)
else()
    target_link_options(ocr-cli PRIVATE -static-libstdc++ -static-libgcc -static)
endif()

target_link_libraries(ocr-cli PRIVATE OnnxOCR)
set_output_directory(ocr-cli)