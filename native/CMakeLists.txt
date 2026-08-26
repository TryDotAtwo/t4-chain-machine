cmake_minimum_required(VERSION 3.24)
project(t4chain_native LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75 86)

add_library(t4chain_cuda STATIC src/mxfp4_wmma.cu src/persistent_route.cu src/gqa_attention.cu src/mxfp4_swiglu.cu src/physical_cell.cu src/chain_core.cu)
target_include_directories(t4chain_cuda PUBLIC include)
target_compile_options(t4chain_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-lineinfo>)

add_executable(test_mxfp4_wmma tests/test_mxfp4_wmma.cu)
target_link_libraries(test_mxfp4_wmma PRIVATE t4chain_cuda)

add_executable(test_persistent_contract tests/test_persistent_contract.cu)
target_link_libraries(test_persistent_contract PRIVATE t4chain_cuda)

add_executable(test_gqa_attention tests/test_gqa_attention.cu)
target_link_libraries(test_gqa_attention PRIVATE t4chain_cuda)

add_executable(test_mxfp4_swiglu tests/test_mxfp4_swiglu.cu)
target_link_libraries(test_mxfp4_swiglu PRIVATE t4chain_cuda)

enable_testing()
add_test(NAME mxfp4_wmma COMMAND test_mxfp4_wmma)
add_test(NAME persistent_contract COMMAND test_persistent_contract)
add_test(NAME gqa_attention COMMAND test_gqa_attention)
add_test(NAME mxfp4_swiglu COMMAND test_mxfp4_swiglu)

add_executable(test_physical_cell tests/test_physical_cell.cu)
target_link_libraries(test_physical_cell PRIVATE t4chain_cuda)
add_test(NAME physical_cell COMMAND test_physical_cell)

add_executable(test_physical_cell tests/test_physical_cell.cu)
target_link_libraries(test_physical_cell PRIVATE t4chain_cuda)
add_test(NAME physical_cell COMMAND test_physical_cell)
