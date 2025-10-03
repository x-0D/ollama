cmake_minimum_required(VERSION 3.16)
project(rwkv_embeddings)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find required packages
find_package(PkgConfig REQUIRED)

# Include directories for llama.cpp
set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../llama/llama.cpp")
include_directories(${LLAMA_CPP_DIR})
include_directories(${LLAMA_CPP_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Source files
set(RWKV_EMBEDDING_SOURCES
    rwkv_embedding_adapter.cpp
    rwkv_embedding_extractor.cpp
)

set(EXAMPLE_SOURCES
    example.cpp
    example_scalable.cpp
)

set(TEST_SOURCES
    test_architecture.cpp
    test_scalability.cpp
)

# Create static library for RWKV embeddings
add_library(rwkv_embeddings STATIC ${RWKV_EMBEDDING_SOURCES})

# Link with llama.cpp
target_link_libraries(rwkv_embeddings 
    ${LLAMA_CPP_DIR}/build/libllama.a
    ${LLAMA_CPP_DIR}/build/ggml/src/libggml.a
    pthread
    dl
)

# Create example executables
add_executable(rwkv_example ${EXAMPLE_SOURCES})
target_link_libraries(rwkv_example rwkv_embeddings)

add_executable(rwkv_scalable_demo example_scalable.cpp)
target_link_libraries(rwkv_scalable_demo rwkv_embeddings)

# Create test executables
add_executable(rwkv_test ${TEST_SOURCES})
target_link_libraries(rwkv_test rwkv_embeddings)

# Compiler flags
target_compile_options(rwkv_embeddings PRIVATE -Wall -Wextra -O3)
target_compile_options(rwkv_example PRIVATE -Wall -Wextra -O3)
target_compile_options(rwkv_scalable_demo PRIVATE -Wall -Wextra -O3)
target_compile_options(rwkv_test PRIVATE -Wall -Wextra -O3)

# Installation
install(TARGETS rwkv_embeddings rwkv_example rwkv_scalable_demo rwkv_test
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES 
    rwkv_embedding_adapter.h
    rwkv_embedding_extractor.h
    DESTINATION include
)