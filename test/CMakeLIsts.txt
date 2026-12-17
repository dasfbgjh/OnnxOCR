cmake_minimum_required(VERSION 3.10)
project(OnnxOCRTest)

add_executable(test1 test1.cpp)
target_link_libraries(test1 PRIVATE OnnxOCR)
set_output_directory(test1)

add_executable(test2
    test2.cpp
    ${ONNXOCR_LIB_PATH}/ocr_loader.cpp
)
target_link_libraries(test2 PRIVATE OnnxOCR)
set_output_directory(test2)