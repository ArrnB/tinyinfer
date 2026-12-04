cmake_minimum_required(VERSION 3.16)
project(tinyinfer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(TINYINFER_NATIVE "Optimise for this machine's CPU (-march=native)" ON)
option(TINYINFER_OPENMP "Use OpenMP threads if available" ON)

add_library(tinyinfer src/tensor.cpp src/gemm.cpp src/layers.cpp src/model.cpp)
target_include_directories(tinyinfer PUBLIC include)
target_compile_options(tinyinfer PRIVATE -Wall -Wextra -Wno-unknown-pragmas)
if(TINYINFER_NATIVE)
  target_compile_options(tinyinfer PRIVATE -march=native)
endif()

if(TINYINFER_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(tinyinfer PUBLIC OpenMP::OpenMP_CXX)
  endif()
endif()

add_executable(tinyinfer_cli tools/main.cpp)
set_target_properties(tinyinfer_cli PROPERTIES OUTPUT_NAME tinyinfer)
target_link_libraries(tinyinfer_cli PRIVATE tinyinfer)

enable_testing()
add_executable(tinyinfer_tests tests/test_main.cpp)
target_link_libraries(tinyinfer_tests PRIVATE tinyinfer)
add_test(NAME tinyinfer_tests COMMAND tinyinfer_tests ${CMAKE_SOURCE_DIR}/tests/fixtures)
