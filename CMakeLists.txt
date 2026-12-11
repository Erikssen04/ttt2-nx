cmake_minimum_required(VERSION 3.20)
project(ttt2_recomp_tools LANGUAGES C CXX)

# ttt2-nx builds only for the Nintendo Switch (devkitA64 + libnx): see cmake/SwitchPort.cmake and builder/.
# cafe-recomp (recomp/) is built on its own by builder/inner/gen.sh through nx/tools/recomp_only.cmake.txt.
include(cmake/SwitchPort.cmake)
