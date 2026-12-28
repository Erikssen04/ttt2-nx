# nx: build for Nintendo Switch (devkitA64 + libnx), included from the top-level CMakeLists.txt when the
# devkitPro Switch toolchain is in use. Phase F1: the runtime with the null GPU backend only (no Vulkan,
# SDL, shaderc or OpenSSL). Generated code from cafe-recomp: -DTTT2_GENERATED_DIR=<dir with sources.cmake>.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

set(TTT2_GENERATED_DIR "" CACHE PATH "cafe-recomp output directory")
if(NOT TTT2_GENERATED_DIR)
    message(FATAL_ERROR "nx: set TTT2_GENERATED_DIR to the cafe-recomp output (local/gen)")
endif()

set(NX_WARNINGS -Wall -Wextra -Wno-missing-field-initializers)
# F1.8c: paired-single multiplies without the 25-bit frC rounding and the halfway correction (ppc_ops.h).
# For every target, so the inline helpers have one definition across the program.
option(NX_FAST_PS "Fast paired-single (not bit-exact in rare cases)" ON)
if(NX_FAST_PS)
    add_compile_definitions(CAFE_NX_FAST_PS=1)
endif()
# S3-K: GQR0 is verified never written in TTT2 (0 writes across all shards; only GQR5 is written)
# and starts at 0 (float). Folding &gqr == &ctx.gqr[0] removes 62,407 cold quantized branches/calls
# and context escapes across the generated code; GQR1..7 keep the exact quantized path.
option(NX_GQR0_FLOAT "Assume GQR0 is always float (verified 0 writes in TTT2)" ON)
if(NX_GQR0_FLOAT)
    add_compile_definitions(CAFE_NX_GQR0_FLOAT=1)
endif()

# devkitPro's portlibs (zlib, zstd, mbedtls)
include_directories(SYSTEM ${DEVKITPRO}/portlibs/switch/include)

# ---- third-party: the files the build uses, copied into third_party/ (revisions in THIRD_PARTY_NOTICES.md)
set(ADDRLIB_DIR ${CMAKE_SOURCE_DIR}/third_party/addrlib)
add_library(amd_addrlib STATIC
    ${ADDRLIB_DIR}/src/addrinterface.cpp ${ADDRLIB_DIR}/src/core/addrelemlib.cpp
    ${ADDRLIB_DIR}/src/core/addrlib.cpp ${ADDRLIB_DIR}/src/core/addrobject.cpp
    ${ADDRLIB_DIR}/src/r600/r600addrlib.cpp)
target_include_directories(amd_addrlib SYSTEM PUBLIC ${ADDRLIB_DIR}/include)
target_include_directories(amd_addrlib PRIVATE ${ADDRLIB_DIR}/src)
target_compile_options(amd_addrlib PRIVATE -w)

set(ZARCHIVE_DIR ${CMAKE_SOURCE_DIR}/third_party/ZArchive)
add_library(nx_zarchive STATIC ${ZARCHIVE_DIR}/src/zarchivereader.cpp ${ZARCHIVE_DIR}/src/sha_256.c)
target_include_directories(nx_zarchive PUBLIC ${ZARCHIVE_DIR}/include)
target_compile_options(nx_zarchive PRIVATE -w $<$<COMPILE_LANGUAGE:CXX>:-include cstdlib>)
target_link_libraries(nx_zarchive PUBLIC zstd)

# ---- the port's own libraries (as runtime/CMakeLists.txt and recomp/CMakeLists.txt define them)
add_library(cafe_rpx STATIC recomp/src/rpx.cpp)
target_include_directories(cafe_rpx PUBLIC recomp/src runtime/include)
target_link_libraries(cafe_rpx PUBLIC z)

add_library(cafe_title STATIC
    runtime/src/title/archive.cpp runtime/src/title/draw.cpp runtime/src/title/font.cpp
    runtime/src/title/image.cpp runtime/src/title/menudata.cpp runtime/src/title/pictures.cpp
    runtime/src/title/text.cpp runtime/src/title/title_screen.cpp)
target_include_directories(cafe_title PUBLIC runtime/src)
target_link_libraries(cafe_title PUBLIC z)

add_library(cafe_latte STATIC
    runtime/src/latte/isa.cpp runtime/src/latte/decode.cpp runtime/src/latte/disassemble.cpp
    runtime/src/latte/environment.cpp runtime/src/latte/translate.cpp)
target_include_directories(cafe_latte PUBLIC runtime/src)
target_compile_options(cafe_latte PRIVATE -O3 -mcpu=cortex-a57+crc+crypto -fomit-frame-pointer
    -mno-outline-atomics -mearly-ra=none)
# nx (G159, C3): the SD's shader translation cache (S2-T) is tagged with a hash of the translator's sources, not with
# when translate.cpp was compiled (__DATE__ __TIME__ dropped the cache at every build with the translator unchanged:
# b21-1, 106 KB thrown away; b21-4, 117 translations in 509 ms). CMake configures again when one of these changes.
set(CAFE_LATTE_TAG_SOURCES
    runtime/src/latte/isa.cpp runtime/src/latte/isa.h runtime/src/latte/decode.cpp runtime/src/latte/environment.cpp
    runtime/src/latte/translate.cpp runtime/src/latte/translate.h runtime/src/latte/program.h
    runtime/src/latte/shader_abi.h runtime/src/gpu/latte.h)
set(CAFE_LATTE_TAG_TEXT "")
foreach(f IN LISTS CAFE_LATTE_TAG_SOURCES)
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/${f}" CAFE_LATTE_TAG_PART)
    string(REPLACE "\r" "" CAFE_LATTE_TAG_PART "${CAFE_LATTE_TAG_PART}") # same tag from a CRLF or an LF checkout
    string(APPEND CAFE_LATTE_TAG_TEXT "${f}\n${CAFE_LATTE_TAG_PART}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${f}")
endforeach()
string(SHA256 CAFE_LATTE_TAG "${CAFE_LATTE_TAG_TEXT}")
string(SUBSTRING "${CAFE_LATTE_TAG}" 0 16 CAFE_LATTE_TAG)
set_source_files_properties(runtime/src/latte/translate.cpp PROPERTIES COMPILE_DEFINITIONS "CAFE_LATTE_TAG=\"${CAFE_LATTE_TAG}\"")
message(STATUS "Latte translator tag (S2-T cache): ${CAFE_LATTE_TAG}")

# The Wii U runtime without upstream's PC host (SDL window, audio, keymap), installer and Vulkan renderer:
# runtime/src/host/switch/ and the deko3d renderer stand in for them.
add_library(cafe_runtime OBJECT
    runtime/src/memory.cpp runtime/src/loader.cpp runtime/src/dispatch.cpp runtime/src/diagnostics.cpp
    runtime/src/exports.cpp runtime/src/sysmem.cpp
    runtime/src/os/thread.cpp runtime/src/os/sync.cpp runtime/src/os/alarm.cpp runtime/src/os/heap.cpp
    runtime/src/os/dynload.cpp runtime/src/os/coreinit_misc.cpp runtime/src/os/guest_format.cpp
    runtime/src/os/nn_services.cpp runtime/src/os/proc_ui.cpp runtime/src/os/system_config.cpp
    runtime/src/os/input.cpp runtime/src/os/fs.cpp runtime/src/os/ax.cpp runtime/src/os/snd_user.cpp
    runtime/src/os/network.cpp runtime/src/os/swkbd.cpp runtime/src/os/erreula.cpp runtime/src/os/dmae.cpp
    runtime/src/os/hardware.cpp
    runtime/src/vfs.cpp runtime/src/wua.cpp
    runtime/src/gpu/command_processor.cpp runtime/src/gpu/display.cpp runtime/src/gpu/looks.cpp
    runtime/src/gpu/null_backend.cpp runtime/src/gpu/overlay.cpp runtime/src/gpu/replacements.cpp
    runtime/src/gpu/shader_dump.cpp runtime/src/gpu/tiling.cpp
    runtime/src/host/display_settings.cpp
    runtime/src/gx2/cbpool.cpp runtime/src/gx2/display.cpp runtime/src/gx2/draw.cpp runtime/src/gx2/format.cpp
    runtime/src/gx2/gx2r.cpp runtime/src/gx2/registers.cpp runtime/src/gx2/shader.cpp runtime/src/gx2/state.cpp
    runtime/src/gx2/surface.cpp runtime/src/gx2/texture.cpp
    runtime/src/title/framedata.cpp runtime/src/title/gauge.cpp runtime/src/title/input_delay.cpp
    runtime/src/title/controllers.cpp runtime/src/title/practice.cpp runtime/src/title/presentation.cpp
    runtime/src/title/roster.cpp runtime/src/title/skinning_wait.cpp runtime/src/title/solo_ghost.cpp runtime/src/title/warp.cpp
    runtime/src/title/video_clock.cpp runtime/src/title/video_hevc.cpp runtime/src/title/hevc_movies.cpp
    runtime/src/title/audio_tweaks.cpp
    runtime/src/title/nx_hot_funcs.cpp
    runtime/src/host/switch/guest_memory.cpp
    runtime/src/host/switch/crash.cpp
    runtime/src/host/switch/window_switch.cpp
    runtime/src/host/switch/input.cpp
    runtime/src/host/switch/joycon_profiles.cpp
    runtime/src/host/switch/audio_switch.cpp
    runtime/src/host/switch/posix_switch.cpp
    runtime/src/host/switch/threads.cpp
    runtime/src/host/switch/frametrace.cpp
    runtime/src/host/switch/debug_menu.cpp
    runtime/src/gpu/deko3d/renderer.cpp
    runtime/src/gpu/deko3d/formats.cpp
    runtime/src/gpu/deko3d/shader_compiler.cpp) # G204
target_include_directories(cafe_runtime PUBLIC runtime/include PRIVATE runtime/src)
# host/window.h names Vulkan types in its renderer functions: headers only, nothing links Vulkan.
target_include_directories(cafe_runtime SYSTEM PRIVATE ${CMAKE_SOURCE_DIR}/third_party/Vulkan-Headers/include)
target_compile_options(cafe_runtime PRIVATE ${NX_WARNINGS} -O3 -mcpu=cortex-a57+crc+crypto -fomit-frame-pointer
    -mno-outline-atomics -mearly-ra=none)
# S2-I: nx_hot_funcs.cpp includes natives that nx/tools/gen_local_stack.py writes into local/gen (game-derived,
# never in git; without them the originals run) and must round as the Espresso does, like the generated code.
# G163: nx_overrides.inc lists the guest functions the runtime replaces (cmake/nx_overrides.cmake), so leaf
# virtual callees are only run in line from their guest code when nothing replaced them.
file(GLOB_RECURSE NX_OVERRIDE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/runtime/src/*.cpp)
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/nx_overrides/nx_overrides.inc
    COMMAND ${CMAKE_COMMAND} -DOUT=${CMAKE_BINARY_DIR}/nx_overrides/nx_overrides.inc
            "-DSOURCES=${NX_OVERRIDE_SOURCES}" -P ${CMAKE_SOURCE_DIR}/cmake/nx_overrides.cmake
    DEPENDS ${NX_OVERRIDE_SOURCES} ${CMAKE_SOURCE_DIR}/cmake/nx_overrides.cmake VERBATIM)
set_source_files_properties(runtime/src/title/nx_hot_funcs.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${TTT2_GENERATED_DIR};${CMAKE_BINARY_DIR}/nx_overrides" COMPILE_OPTIONS "-ffp-contract=off"
    OBJECT_DEPENDS ${CMAKE_BINARY_DIR}/nx_overrides/nx_overrides.inc)
target_compile_definitions(cafe_runtime PRIVATE _GNU_SOURCE) # newlib declares pthread_setname_np only so
# Patched deko3d 0.5.0 built from source (nx/third_party/deko3d/PATCHES.md: patches 1-3).
add_subdirectory(nx/third_party/deko3d)
# G204: uam on the console (shaders missing from shaders.dkc; gpu/deko3d/shader_compiler.cpp). Same source as the builder's.
option(TTT2_NX_UAM "G204: link uam for the console's shader safety net" ON)
if(TTT2_NX_UAM)
    add_subdirectory(nx/third_party/uam/src EXCLUDE_FROM_ALL)
    set(NX_UAM_LIB uamlib)
else()
    set(NX_UAM_LIB "")
    target_compile_definitions(cafe_runtime PRIVATE TTT2_NX_NO_UAM=1)
endif()

# G209: the movies' H.265 pictures on NVDEC (host/switch/nx_video.cpp) with devkitPro's FFmpeg 7.1 (nvtegra).
# OFF by default: devkitPro's FFmpeg is configured with --enable-gpl, so an nro linking it is GPL when shared.
# G219: the deko3d renderer without its per-draw statistics counters and draw timing (to measure what they cost).
option(TTT2_NX_NO_COUNTERS "G219: compile the renderer's per-draw counters out" OFF)
if(TTT2_NX_NO_COUNTERS)
    set_source_files_properties(runtime/src/gpu/deko3d/renderer.cpp PROPERTIES COMPILE_DEFINITIONS TTT2_NX_NO_COUNTERS=1)
endif()

option(TTT2_NX_VIDEO "G209: H.265 movies on NVDEC (links devkitPro's GPL FFmpeg)" OFF)
target_sources(cafe_runtime PRIVATE runtime/src/host/switch/nx_video.cpp)
set(NX_VIDEO_LIBS "")
if(TTT2_NX_VIDEO)
    target_compile_definitions(cafe_runtime PRIVATE TTT2_NX_VIDEO=1)
    target_include_directories(cafe_runtime PRIVATE ${DEVKITPRO}/portlibs/switch/include)
    set(NX_VIDEO_LIBS -L${DEVKITPRO}/portlibs/switch/lib avcodec swresample avutil dav1d z)
endif()

target_link_libraries(cafe_runtime PUBLIC cafe_rpx cafe_title nx_zarchive amd_addrlib cafe_latte mbedcrypto
    deko3d_release ${NX_UAM_LIB} ${NX_VIDEO_LIBS}) # P2: patched release deko3d (no per-call debug validation)

# F2.3e: the deko3d backend's own draw self-test shaders, compiled with uam and embedded (selftest/*.glsl).
enable_language(ASM)
set(NX_SELFTEST_DIR ${CMAKE_SOURCE_DIR}/runtime/src/gpu/deko3d/selftest)
nx_add_shader_program(nx_st_tri_vs ${NX_SELFTEST_DIR}/st_tri_vs.glsl vert)
nx_add_shader_program(nx_st_solid_fs ${NX_SELFTEST_DIR}/st_solid_fs.glsl frag)
nx_add_shader_program(nx_st_guest_vs ${NX_SELFTEST_DIR}/st_guest_vs.glsl vert)
nx_add_shader_program(nx_st_guest_fs ${NX_SELFTEST_DIR}/st_guest_fs.glsl frag)
nx_add_shader_program(nx_st_probe_vs ${NX_SELFTEST_DIR}/st_probe_vs.glsl vert) # F2.3g
nx_add_shader_program(nx_st_tex_fs ${NX_SELFTEST_DIR}/st_tex_fs.glsl frag)
nx_add_shader_program(nx_fxaa_fs ${NX_SELFTEST_DIR}/fxaa_fs.glsl frag)
nx_add_shader_program(nx_gsr1_fs ${NX_SELFTEST_DIR}/gsr1_fs.glsl frag)
dkp_add_embedded_binary_library(nx_selftest_shaders nx_st_tri_vs nx_st_solid_fs nx_st_guest_vs nx_st_guest_fs nx_st_probe_vs nx_st_tex_fs nx_fxaa_fs nx_gsr1_fs)
target_link_libraries(cafe_runtime PRIVATE nx_selftest_shaders)

# ---- generated code: the guest program. -ffp-contract=off: GCC's GNU mode fuses a*b+c by default, and
# the generated code must round as the Espresso does (its fused ops are explicit std::fma).
include(${TTT2_GENERATED_DIR}/sources.cmake)
# P5 guard (S2): the generated code is built with -DCAFE_NO_VOLATILE=1, which is only safe when
# nx/tools/loop_barriers_ttt2.py has put CAFE_LOOP_BARRIER() in the guest loops (else polling loops can hang).
# After regenerating local/gen with cafe-recomp, run that script again; this check refuses to build without it.
set(_nx_barrier_found FALSE)
foreach(_nx_src IN LISTS CAFE_GENERATED_SOURCES)
    if(_nx_src MATCHES "shard_[0-9]+\\.cpp$")
        file(STRINGS "${_nx_src}" _nx_hit REGEX "CAFE_LOOP_BARRIER\\(\\)" LIMIT_COUNT 1)
        if(_nx_hit)
            set(_nx_barrier_found TRUE)
            break()
        endif()
    endif()
endforeach()
if(NOT _nx_barrier_found)
    message(FATAL_ERROR "nx: local/gen has no CAFE_LOOP_BARRIER() (CAFE_NO_VOLATILE needs them): "
                        "run python nx/tools/loop_barriers_ttt2.py first")
endif()
add_library(ttt2_generated OBJECT ${CAFE_GENERATED_SOURCES})
target_include_directories(ttt2_generated PRIVATE runtime/include)
target_compile_options(ttt2_generated PRIVATE -O3 -mcpu=cortex-a57 -fno-exceptions -ffp-contract=off
    -fwrapv -fno-strict-aliasing -fvisibility=hidden -fomit-frame-pointer -mno-outline-atomics
    -mearly-ra=none -fno-var-tracking-assignments -DPPC_CHECK_RETURNS=0 -DCAFE_NO_VOLATILE=1 -Wno-unused-label -w)

add_executable(ttt2-nx runtime/src/host/switch/main_switch.cpp)
target_include_directories(ttt2-nx PRIVATE runtime/src)
target_compile_options(ttt2-nx PRIVATE ${NX_WARNINGS})
target_link_libraries(ttt2-nx PRIVATE cafe_runtime ttt2_generated nx_selftest_shaders) # (object files: direct consumer)
target_link_options(ttt2-nx PRIVATE -Wl,-Map=${CMAKE_BINARY_DIR}/ttt2-nx.map)

nx_generate_nacp(ttt2-nx.nacp NAME "Tekken Tag Tournament 2" AUTHOR "Erikssen04" VERSION "1.1.0")
# Icon (256x256 JPEG) from the user's own art, kept out of git in local/icon/; without it, libnx's default icon.
set(TTT2_NX_ICON "${CMAKE_SOURCE_DIR}/local/icon/ttt2-icon.jpg" CACHE FILEPATH "NRO icon (256x256 JPEG)")
if(EXISTS "${TTT2_NX_ICON}")
    nx_create_nro(ttt2-nx NACP ttt2-nx.nacp ICON "${TTT2_NX_ICON}")
else()
    nx_create_nro(ttt2-nx NACP ttt2-nx.nacp)
endif()
