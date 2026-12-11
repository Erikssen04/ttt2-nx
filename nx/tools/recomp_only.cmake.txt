# Builds only cafe-recomp (no ZArchive, addrlib, SDL or Vulkan). Used by nx/tools/gen_code.sh.
cmake_minimum_required(VERSION 3.20)
project(nx_recomp LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(ZLIB REQUIRED)
find_package(OpenSSL 3 REQUIRED COMPONENTS Crypto)
add_subdirectory(${SRC}/recomp ${CMAKE_BINARY_DIR}/recomp)
