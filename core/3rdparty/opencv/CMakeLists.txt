cmake_minimum_required(VERSION 3.20)
project(cv CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_opencv_world OFF CACHE BOOL "" FORCE)
set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_PERF_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_opencv_apps OFF CACHE BOOL "" FORCE)
set(BUILD_JAVA OFF CACHE BOOL "" FORCE)
set(BUILD_OPENEXR OFF CACHE BOOL "" FORCE)
set(BUILD_OPENJPEG OFF CACHE BOOL "" FORCE)
set(BUILD_JASPER OFF CACHE BOOL "" FORCE)
set(BUILD_ITT OFF CACHE BOOL "" FORCE)
set(WITH_OPENEXR OFF CACHE BOOL "" FORCE)
set(WITH_OPENJPEG OFF CACHE BOOL "" FORCE)
set(WITH_JASPER OFF CACHE BOOL "" FORCE)
set(WITH_LAPACK OFF CACHE BOOL "" FORCE)
set(WITH_PROTOBUF OFF CACHE BOOL "" FORCE)
set(WITH_ITT OFF CACHE BOOL "" FORCE)
set(WITH_OPENCL OFF CACHE BOOL "" FORCE)
set(WITH_FFMPEG OFF CACHE BOOL "" FORCE)
set(WITH_TBB OFF CACHE BOOL "" FORCE)
set(WITH_QT OFF CACHE BOOL "" FORCE)
set(WITH_AVIF OFF CACHE BOOL "" FORCE)
set(WITH_FLATBUFFERS OFF CACHE BOOL "" FORCE)
set(WITH_IPP OFF CACHE BOOL "" FORCE)
set(BUILD_opencv_python3 OFF CACHE BOOL "" FORCE)

if(MSVC)
    set(BUILD_WITH_STATIC_CRT ON CACHE BOOL "" FORCE)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    foreach(flag_var
            CMAKE_C_FLAGS CMAKE_C_FLAGS_DEBUG CMAKE_C_FLAGS_RELEASE
            CMAKE_C_FLAGS_MINSIZEREL CMAKE_C_FLAGS_RELWITHDEBINFO
            CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELEASE
            CMAKE_CXX_FLAGS_MINSIZEREL CMAKE_CXX_FLAGS_RELWITHDEBINFO)
        string(REGEX REPLACE "/MD" "/MT" ${flag_var} "${${flag_var}}")
    endforeach()
endif()
set(OCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/4.15.0" CACHE PATH "OpenCV source dir")

# 屏蔽 OpenCV 自身的安装规则：作为内嵌子工程时不需要安装其静态库/头文件/Config，
# 该变量仅在本目录及 opencv 子目录生效，不影响上层 OnnxOCR 的 install 规则
set(CMAKE_SKIP_INSTALL_RULES TRUE)

add_subdirectory("${OCV_DIR}" "${CMAKE_BINARY_DIR}/opencv")

# CMAKE_SKIP_INSTALL_RULES 会让 CMake 不再生成这两级目录的 cmake_install.cmake，
# 但父目录的安装脚本会无条件 include 子目录脚本，故写入空占位脚本，
# 既保证上层 cmake --install 可正常执行，又不会安装任何 OpenCV 产物
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cmake_install.cmake" "# OpenCV install rules disabled\n")
file(WRITE "${CMAKE_BINARY_DIR}/opencv/cmake_install.cmake" "# OpenCV install rules disabled\n")
 
# 为每个已构建的 OpenCV 模块生成同名接口目标 cv_<module>，
# 把该模块的库、头文件目录和编译宏一并转发给使用方
set(CV_EXPORT_TARGETS "")

foreach(m IN LISTS OPENCV_MODULES_BUILD)
    if(NOT TARGET ${m})
        continue()
    endif()

    string(REGEX REPLACE "^opencv_" "" short "${m}")
    add_library(cv_${short} INTERFACE)
    target_link_libraries(cv_${short} INTERFACE ${m})
    target_include_directories(cv_${short} INTERFACE
        "${OPENCV_CONFIG_FILE_INCLUDE_DIR}"
        "${OCV_DIR}/include"
        "${OPENCV_MODULE_${m}_LOCATION}/include"
    )
    target_compile_definitions(cv_${short} INTERFACE
        _USE_MATH_DEFINES
    )
    list(APPEND CV_EXPORT_TARGETS cv_${short})
endforeach()

# 聚合目标：链接 cv_all 即得到全部库
add_library(cv_all INTERFACE)
target_link_libraries(cv_all INTERFACE ${CV_EXPORT_TARGETS})
message(STATUS "CV exported targets: ${CV_EXPORT_TARGETS} cv_all")