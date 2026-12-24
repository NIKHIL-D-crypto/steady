cmake_minimum_required(VERSION 3.22.1)
project(steady_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(steady_native SHARED
    steady_native.cpp
    photo_merge.cpp
    raw_stack.cpp
    raw_hdr.cpp
)

target_compile_options(steady_native PRIVATE
    -O3
    -Wall
    -Wextra
)

# Keeps 16 KB ELF alignment even if built locally with an older NDK (NDK r28+ does this by default).
target_link_options(steady_native PRIVATE
    -Wl,-z,max-page-size=16384
)

target_link_libraries(steady_native PRIVATE
    log
)
