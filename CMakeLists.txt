cmake_minimum_required(VERSION 3.10)
project(OnnxOCR
    VERSION 1.0.2
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>)
else()
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C,CXX>:-finput-charset=UTF-8>
        $<$<COMPILE_LANGUAGE:C,CXX>:-fexec-charset=UTF-8>
    )
endif()

macro(set_output_directory target)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
        POSITION_INDEPENDENT_CODE ON
    )
endmacro()

set(OnnxOCR_VERSION ${PROJECT_VERSION})

add_subdirectory(core)
add_subdirectory(cli)
add_subdirectory(test)