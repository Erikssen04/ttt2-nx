# ttt2-nx architecture

How *Tekken Tag Tournament 2 Wii U Edition* runs natively on the Nintendo Switch. This is a summary for people who
want to read or change the code. Paths point into this repository. The base (recompiler, Wii U runtime, GX2 and Latte
emulation, the Ultimate Edition features) comes from Petexy's
[Tekken Tag 2 Ultimate Edition](https://github.com/Petexy/Tekken-Tag-2-Ultimate-Edition); everything under
`runtime/src/host/switch/`, `runtime/src/gpu/deko3d/`, `cmake/SwitchPort.cmake`, `builder/` and `nx/` is the Switch port.

```
Tekken.rpx ──► cafe-recomp ──► generated C++ (one function per guest function)      [player's PC, builder]
                                     │
   runtime/ (Wii U OS in C++: coreinit, GX2, AX audio, VPAD, FS)                       [in the .nro]
     ├─ host/switch/   Horizon: memory, threads, audio, controllers, menus, logs
     └─ gpu/deko3d/    Latte command processor ──► deko3d on the Tegra X1
                                     │
                                ttt2-nx.nro (ARM64, libnx)
```

## 1. No emulation: static recompilation

`recomp/` (`cafe-recomp`) reads the Wii U executable (`code/Tekken.rpx`, PowerPC "Espresso") and writes C++:

- **One C++ function per guest function**: `void sub_XXXXXXXX(PPCContext& ctx, uint8_t* base)`. The RPX symbol table
  gives exact function boundaries. A guest `bl` becomes a C++ call, `blr` a return; indirect calls (`bctrl`) go through
  a guest-address → host-function table; jump tables become `switch` + `goto`.
- **Guest state** is a `PPCContext` (GPRs, FPRs as paired singles, CR, LR, CTR, XER, FPSCR, GQRs). **Guest memory** is a
  4 GiB window: guest address `a` is `base + a`. Data stays big-endian; loads and stores byte-swap (`runtime/include/cafe/ppc_ops.h`).
- **Every generated function is a weak alias** of `sub_XXXXXXXX_orig`: the runtime replaces a game function by defining
  `PPC_FUNC(sub_XXXXXXXX)` and can still call the original. This is how the Ultimate Edition features and the Switch
  speed-ups hook the game.
- **OS imports** become calls to `cafe_import_<module>_<name>`, implemented by the runtime.

The Switch build adds passes on top of plain recompilation (`builder/inner/gen.sh`, reproduced byte for byte from the
tested console builds):

- `--reg-diet` (`recomp/src/regdiet.cpp`): keeps CR0/CR1/CTR/CA in C locals where it is provably safe. Green Hills (the
  Wii U compiler) does not follow the EABI between direct calls, so the pass works out, per function, which registers a
  callee can really change.
- **Loop barriers** (`nx/tools/loop_barriers_ttt2.py`): guest polling loops must re-read memory. With the barriers in
  place the rest of the code is compiled without `volatile` (`CAFE_NO_VOLATILE`); `cmake/SwitchPort.cmake` refuses to
  build generated code that lacks them.
- **Stack-local natives** (`nx/tools/gen_local_stack.py`): five hot matrix functions get their stack frame in a local
  array instead of byte-swapped guest memory. They are generated from the player's own code and included by
  `runtime/src/title/nx_hot_funcs.cpp`, which also holds hand-written exact replacements of other hot functions.
- Compiled with `-ffp-contract=off` so floating point rounds as on the Espresso (its fused ops are explicit `std::fma`).

## 2. The Wii U runtime (`runtime/src/`)

The Wii U system libraries reimplemented in C++, no guest-code interpretation:

- `os/`: **coreinit** (heaps, threads, mutexes, conditions, semaphores, events, alarms, message queues, time,
  OSDynLoad), **FS** over the game folder on the SD card, **AX** audio mixing, **VPAD/WPAD** input, offline network and
  account stubs, software keyboard and error viewer without a UI.
- `gx2/`: **GX2** writes real PM4 command buffers into guest memory, as on the console. Surface layouts come from AMD's
  `addrlib` (R600 variant) because the game ships pre-tiled textures.
- `gpu/`: the **command processor** thread executes those buffers against a Latte register file and hands draws,
  clears, copies and flips to a backend (`gpu/backend.h`). Display timing follows the game's swap interval.
- `latte/`: decodes **Latte shader microcode** and translates it to GLSL (`translate.cpp`), with the parts the microcode
  does not decide taken from the register state (`environment.cpp`).
- `title/`: game-specific code: archive reader, Practice Mode, frame data, Solo Ghost Battle, input delay, roster and
  presentation (from the Ultimate Edition), and the Switch movie path (§6).

Guest threads are host threads. All kernel objects are changed under one lock, and a blocked thread sleeps on a wait
channel for the object it waits on, so a wake-up only wakes the threads that care.

## 3. The Switch host (`runtime/src/host/switch/`)

- `main_switch.cpp`: start-up, `settings.ini` (written with commented defaults on the first start, then read into the
  runtime's switches), the log, and the process core mask in the log.
- `guest_memory.cpp`: the 4 GiB guest window is reserved in the code region and backed with
  `svcMapProcessCodeMemory`. This needs **title override or a forwarder**: applet mode does not have the memory. Before the
  GPU reads guest memory, the CPU cache is flushed on the game's own `DCFlushRange` and `GX2Invalidate` calls.
- `threads.cpp`: guest threads run at priority 0x3B (the level at which Horizon time-shares a core), on their guest core.
  The game's audio middleware threads run higher. A forwarder whose NPDM allows **core 3** gives the game a fourth core;
  hbmenu gives three.
- `audio_switch.cpp`: AX's 3 ms frames to `audout`, 48 kHz stereo, with AX's clock following the device's.
- `input.cpp`: Joy-Con, Pro Controller and handheld mapped to the GamePad and Pro Controllers by button position; the
  GamePad's touch screen from the Switch's. `joycon_profiles.cpp`: per-player button profiles for a single Joy-Con held
  sideways.
- `debug_menu.cpp`: the **R3 + Minus** quick menu and the docked/handheld graphics profiles (`AutoProfile`), switched
  when the console docks or undocks.
- `crash.cpp`, `frametrace.cpp`: crash reports with the guest address and backtrace, and frame timing traces, off
  unless enabled under `[dev]`.
- `posix_switch.cpp`: POSIX calls newlib declares and libnx lacks. Finished guest threads are joined by a reaper thread
  (`os/thread.cpp`): libnx frees a thread only on join, and the console allows 96.
- Exit is `svcExitProcess()` after flushing the log.

## 4. The deko3d renderer (`runtime/src/gpu/deko3d/`)

`renderer.cpp` is a backend of the command processor, built on deko3d (built from source with three patches,
`nx/third_party/deko3d/PATCHES.md`).

- **The GPU reads guest memory in place.** Guest memory is mapped as deko3d memory blocks; vertex buffers, uniform
  blocks and stream-out are bound at their guest addresses, never copied per draw. The game's uniform blocks are bound as
  real uniform buffers.
- **Render targets and textures** are created by address, format and size, kept in free lists with LRU eviction.
  Textures are untiled on the CPU straight into upload memory, with a NEON change-detection hash.
- **State is bound directly** from the Latte registers per draw (deko3d has no pipeline objects). Viewports keep a
  positive size and flip with a viewport swizzle: a negative height makes the real GPU discard everything.
- **GPU-side texture compression**: the game draws BC1/BC3 blocks into render targets and samples them as compressed
  textures; the renderer copies through a buffer to reinterpret them. Small targets the game reads with the CPU are read
  back and retiled into guest memory.
- **Presentation**: a swapchain on the default window, paced by the real display vsync (`viGetDisplayVsyncEvent`) on a
  fixed grid; FXAA as an optional final pass (`selftest/fxaa_fs.glsl`).
- **Options** (`settings.ini`, quick menu): internal resolution 360p-1080p, shadows at full/half rate or low resolution,
  bloom, depth of field, light shafts, heat haze and weather can be turned off.

## 5. Shaders: Latte → GLSL → DKSH

deko3d does not compile GLSL on the console, so shaders are compiled ahead of time:

1. The game's own archives (`content/hdd/data002-003`) hold its shader programs as GFD `Gfx2` files
   (`nx/tools/game_shaders_extract.cpp`).
2. `nx/release/manifest.bin` lists the render states each program is used with: hashes, sizes and register values, no
   game bytes.
3. The builder translates every program/state pair to GLSL with the runtime's own translator (`cafe-shader`), compiles
   it with **uam** (patched, `nx/third_party/uam/`) to DKSH, and packs ~13,100 shaders into `shaders.dkc` +
   `shadercache.bin` (`builder/inner/shaders.sh`).
4. On the console, a draw looks its shader up by the GLSL's key. A shader missing from the cache is compiled by uam on a
   background thread (`shader_compiler.cpp`) and its draws are skipped until it is ready. Translations are cached on the
   SD card, tagged with a hash of the translator's sources so a new build with the same translator keeps them.

## 6. Movies on the hardware decoder

The game's movies are CRI USM files with MPEG-1 video. The builder re-encodes each picture to H.265 (NVENC on NVIDIA
GPUs, else libx265) and writes `dataNNN.hevc` next to the game (`nx/tools/video/`). The game still reads
`dataNNN.bin` byte for byte (archive, audio and headers unchanged) but each picture is a short tag; the hook in the
movie decoder (`title/video_hevc.cpp`, `title/hevc_movies.cpp`) replaces it with the H.265 picture decoded by **NVDEC**
through devkitPro's FFmpeg (`host/switch/nx_video.cpp`). Movie timing uses a clock locked to vsync
(`title/video_clock.cpp`), so 29.97 fps movies play without judder. This frees the CPU during movies and saves ~5.6 GB.

## 7. Building (`builder/`)

Nothing made from the game is distributed. The builder runs in Docker on the player's PC:

1. Check `code/Tekken.rpx` by SHA-256.
2. Recompile it with the passes of §1 (`builder/inner/gen.sh`).
3. Compile `ttt2-nx.nro` with devkitA64 (`builder/inner/nro.sh`, `cmake/SwitchPort.cmake`).
4. Build the shader cache (§5).
5. Convert the movies (§6).
6. Lay out `switch/ttt2-nx/` for the SD card.

Every step is cached and incremental. Options and troubleshooting: [builder/README.md](../builder/README.md).

## 8. Diagnostics

Everything is off by default and enabled under `[dev]` in `settings.ini` (runtime switches named `TTT2_*`): periodic
CPU/GPU/memory statistics (`TTT2_NX_STATS=1`), GPU timestamps per pass, frame traces and file traces. The session log is `sdmc:/switch/ttt2-nx/logs/console logs/ttt2-nx.log`; useful lines are listed in
[NOTES.md](../NOTES.md). Lessons learned while porting, with how each was measured:
[wii-u-to-switch-lessons.md](wii-u-to-switch-lessons.md).
