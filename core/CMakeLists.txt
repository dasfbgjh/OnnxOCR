cmake_minimum_required(VERSION 3.10)
project(OnnxOCRCore
    LANGUAGES CXX
)

include(${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/onnxruntime/OnnxRuntimeWrapper.cmake)

# --- OpenCV setup ---
# 直接以 3rdparty/opencv 源码工程构建静态 OpenCV，并导出聚合目标 cv_all
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/opencv)

# --- ONNX Runtime setup ---
include(${OnnxRuntime_DIR}/OnnxRuntimeConfig.cmake)

# --- Build shared library ---
add_library(OnnxOCR SHARED
    src/common/onnx_session.cpp
    src/common/utils.cpp
    src/common/pre_process.cpp
    src/common/ctc_decode.cpp
    src/common/logger.cpp
    src/text/db_post_process.cpp
    src/text/text_detector.cpp
    src/text/text_recognizer.cpp
    src/text/text_classifier.cpp
    src/text/rapid_orientation.cpp
    src/text/text_system.cpp
    src/plate/license_plate.cpp
    src/layout/layout_analyzer.cpp
    src/layout/doc_layout_analyzer.cpp
    src/layout/doclayout_yolo_analyzer.cpp
    src/table/table_recognizer.cpp
    src/table/table_cls.cpp
    src/table/unet_table_rec.cpp
    src/ocr.cpp
)

target_include_directories(OnnxOCR
    PRIVATE
    ${OnnxRuntime_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/common
    ${CMAKE_CURRENT_SOURCE_DIR}/src/text
    ${CMAKE_CURRENT_SOURCE_DIR}/src/plate
    ${CMAKE_CURRENT_SOURCE_DIR}/src/table
    ${CMAKE_CURRENT_SOURCE_DIR}/src/layout

    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/lib
)

set(ONNXOCR_LIB_PATH ${CMAKE_CURRENT_SOURCE_DIR}/lib PARENT_SCOPE)

target_compile_definitions(OnnxOCR PRIVATE
    -DOCR_EXPORTS
    -DOCR_VERSION="${OnnxOCR_VERSION}"
)

target_link_libraries(OnnxOCR
    PRIVATE
    ${OnnxRuntime_LIBS}
    cv_all
)

if(WIN32)
    if(MSVC)
        target_link_libraries(OnnxOCR PRIVATE ws2_32 advapi32 user32)
        set_property(TARGET OnnxOCR PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        target_compile_options(OnnxOCR PRIVATE $<$<CONFIG:Release>:/MT> $<$<CONFIG:Debug>:/MTd>)
    endif()

    # 复制 onnxruntime.dll 到输出目录（仅动态库版本需要）
    if(EXISTS "${OnnxRuntime_DLL}")
        add_custom_command(TARGET OnnxOCR POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${OnnxRuntime_DLL}"
            $<TARGET_FILE_DIR:OnnxOCR>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${OnnxRuntime_PROVIDERS_SHARED_DLL}"
            $<TARGET_FILE_DIR:OnnxOCR>
            COMMENT "Copying onnxruntime.dll to output directory"
        )
    endif()

    set_target_properties(OnnxOCR PROPERTIES
        OUTPUT_NAME "OnnxOCR"
        PREFIX ""
        SUFFIX ".dll"
    )
else()
    target_link_libraries(OnnxOCR PRIVATE pthread)
endif()

set_output_directory(OnnxOCR)

# --- Install rules ---
install(TARGETS OnnxOCR
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(FILES lib/ocr.h lib/ocr_loader.h DESTINATION include)
install(FILES lib/ocr_loader.cpp DESTINATION src)