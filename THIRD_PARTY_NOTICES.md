# Third-party notices

`ttt2-nx` includes, links or uses the following third-party software. Each keeps its own license and copyright.

## Upstream

- **Tekken Tag 2 Ultimate Edition** (Petexy), the base of this project: MIT License (`LICENSE`).

## In this repository

| Component | Where | Used for | License |
|---|---|---|---|
| AMD addrlib ([decaf-emu/addrlib](https://github.com/decaf-emu/addrlib) `194162c4`), only the files the build uses | `third_party/addrlib/` | Wii U (Latte/GX2) surface tiling | MIT (`third_party/addrlib/LICENSE`) |
| ZArchive (Exzap, [Exzap/ZArchive](https://github.com/Exzap/ZArchive) `965b66c8`), reader only | `third_party/ZArchive/` | Archive reading | MIT No Attribution (`third_party/ZArchive/LICENSE`) |
| Vulkan-Headers (Khronos, [KhronosGroup/Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) `73814d00`), `vulkan.h`, `vulkan_core.h`, `vk_platform.h` and `vk_video/` only | `third_party/Vulkan-Headers/` | Type declarations in a runtime header (nothing links Vulkan) | Apache-2.0 / MIT (`third_party/Vulkan-Headers/LICENSE.md`, `LICENSES/`) |
| deko3d 0.5.0 (fincs, devkitPro), patched | `nx/third_party/deko3d/` | The Switch GPU API, built from source with the patches in `PATCHES.md` | zlib (`nx/third_party/deko3d/LICENSE`) |
| uam (fincs, devkitPro), patched, with code imported from Mesa | `nx/third_party/uam/src/` | Shader compiler: in the PC builder, and in the `.nro` for shaders missing from the cache | zlib; Mesa parts MIT (`nx/third_party/uam/src/LICENSE`) |
| Snapdragon Game Super Resolution v1 (Qualcomm Innovation Center, Inc.) | `runtime/src/gpu/deko3d/selftest/gsr1_fs.glsl` | Single-pass spatial edge-directed upscaler for `deko3d::present()` | BSD-3-Clause |

## Linked into the `.nro` (from the devkitPro toolchain image)

| Component | Used for | License |
|---|---|---|
| libnx | Switch system library | ISC |
| FFmpeg 7.1 (`libavcodec`, `libavutil`, `libswresample`), devkitPro's Switch port with the nvtegra (NVDEC) backend | Decoding the H.265 movies | Built with `--enable-gpl`: GPL. The `.nro` that links it is GPL if distributed. |
| dav1d | Linked with FFmpeg | BSD-2-Clause |
| zlib | Wii U RPX and archive decompression | zlib |
| mbed TLS (`mbedcrypto`) | Hashing | Apache-2.0 |

## Used by the builder only (in Docker or on your PC; nothing is distributed)

| Component | Used for | License |
|---|---|---|
| devkitA64 / GCC (pinned `devkitpro/devkita64` image) | Compiling the `.nro` | GPL (toolchain) |
| Debian `trixie` with GCC, CMake, Ninja, Python 3, OpenSSL | Building and running `cafe-recomp` and the tools | Various free licenses |
| FFmpeg with libx265 (Debian, or the one on your PC; NVENC on NVIDIA GPUs) | Re-encoding the movies to H.265 | GPL (libx265) / LGPL-GPL (FFmpeg) |
