# Wii U → Switch: lessons from ttt2-nx

What porting *Tekken Tag Tournament 2 Wii U Edition* to the Switch taught us: a statically recompiled Wii U game
(`cafe-recomp`, Petexy's PowerPC-to-C++ recompiler and Wii U HLE runtime) running natively on libnx with a deko3d
renderer. It is meant for anyone starting another Wii U port on the same base; the companion prompt is
[porting-a-wii-u-game-prompt.md](porting-a-wii-u-game-prompt.md).

Every item says how sure it is:

- **[console]**: measured on a retail Switch (Atmosphère), usually at stock clocks (CPU 1020 MHz, GPU 768 MHz docked).
- **[Ryujinx]**: seen in Ryujinx 1.3.3/1.4.0 only. Good for "does it run", never for speed.
- **[source]**: read in the code of deko3d, uam, libnx or FFmpeg, or proven offline on the PC; not timed on the console.
- **[not measured]**: a reasoned expectation.

File paths point into this repository.

## 1. Method

- **Decide viability on the console's CPU first, with an empty graphics backend.** Before any renderer work, run the
  recompiled game on the Switch with a null GPU backend and look at the busiest guest threads. In TTT2 the fight ran at
  40-45 fps under sys-clk (1785 MHz) with the two main guest threads at 86-96 % each **[console]**, which was a "yes, with
  work". A game whose busiest thread is already saturated there will not reach full speed by renderer work alone.
- **Measure before optimising; count before measuring.** A cheap counter in the periodic stats line tells you whether a
  path even runs. One reviewed plan (copying constant registers per draw) was implemented and then counted 0 uses: no
  TTT2 shader used that register block **[console + Ryujinx]**. Another switch that "felt much better" in play had
  skipped 0 draws all session **[console]**. No change is "an improvement" until a counter explains it.
- **One change per commit, with an on/off switch** (a `[dev]` key in `settings.ini`) when it can be A/B tested. Several
  changes may share a build if each can be turned off.
- **At 60 fps, FPS does not separate variants.** Once the game is near its cap, compare per-function profile time,
  GPU ms per frame and per-draw GPU timestamps instead. Different sessions with random opponents are not comparable;
  A/B inside one session where you can.
- **Check how each test was launched.** The same `.nro` gets 3 cores (mask 0x7) from hbmenu title override and 4 cores
  (0xF) from a forwarder whose NPDM allows core 3 **[console]**. Log the process core mask at start-up and refuse to
  compare runs with different masks.
- **Read the `[dev]` lines at the top of a log before reading the rest.** A test once ran with the wrong
  `settings.ini`; without that check a fix that never ran would have been declared good.
- **Measure at stock clocks.** Overclocks (sys-clk) hide problems; keep them for the end.
- **Ryujinx proves almost nothing about the renderer.** It draws things the GPU rejects (see §4) and its timings
  say nothing about the console's. Use it for CPU-side logic, boot problems, menus and automated checks; use console dumps for graphics.

## 2. Bringing a PC runtime up on libnx

- **`std::thread::detach()` hangs** until you define `extern "C" int __syscall_thread_detach(void*) { return 0; }`
  (libsysbase calls a weak symbol libnx does not provide) **[Ryujinx]**. **But that stub leaks every detached thread
  that ends:** libnx frees a thread only in `pthread_join`. Live threads grew 54 → 72 in one Arcade run and never went
  down; the console limit is **96**, after which `pthread_create` fails with `ENOMEM` and `std::thread` throws
  "Not enough space" with plenty of heap free **[console]**. Fix: a reaper thread that joins finished threads, and never
  create threads per task during play (one worker with a queue). After the fix: flat at 50/96 for a whole Arcade, and
  ~140 MiB less heap **[console]** (`runtime/src/os/thread.cpp`).
- **Priorities.** At libnx's default priority (0x2C) a spinning thread owns its core and equal-priority threads never
  run. A runtime written for a time-sharing OS (guest threads that busy-wait) needs its worker threads at 0x3B and pinned
  to a core.
- **Stacks are physical memory.** A PC runtime that gives every thread 64 MiB of stack does not boot.
- **Mapping the guest's code region:** on the console, `svcMapProcessCodeMemory` with `envGetOwnProcessHandle()` maps
  1.2 GiB fine **[console]**. Ryujinx returns handle 0 there; use `svcCreateCodeMemory` +
  `svcControlCodeMemory(MapOwner)` as a fallback, and zero the destination afterwards (Ryujinx showed `.bss` as
  `0xFFFFFFFF`) **[Ryujinx]**.
- **Title override is required**: applet mode (the album) does not give a Wii U game enough memory.
- **Settings read in static initialisers are read too early.** `const bool g_x = getenv(...)` runs before the runtime
  has loaded `settings.ini` into the environment; read on first use (function-local `static`) **[Ryujinx]**. Also check
  that `VAR=0` really disables a trace: many only test whether the variable exists.
- **Avoid new `thread_local` variables.** Adding four to one source file stopped the `.nro` from reaching `main` (no
  log at all), even with the code never executed; the exact cause was not found **[Ryujinx]**.
- **Exit with `svcExitProcess()`** after flushing the log. `exit()` from any thread tears down libnx (`hidExit`) while
  another thread still polls the pad: Atmosphère then reports a crash in HID that has nothing to do with HID
  **[console]**.
- **Logs:** one `NEW SESSION` marker per start (the file accumulates sessions), line-buffered or flushed by a thread
  every 0.5 s, and flushed before any exit. Open diagnostic files at start-up, not when first needed.
- **Never write to the SD from the thread that feeds the GPU.** A 2.7 MB BMP written in 3,840-byte `fwrite` calls took
  ~6 s on the console; the game, waiting on the GPU, hit one of its own assertions **[console]**. Build the file in memory and write it once from
  another thread. The same applies to sampling profilers: many small `fwrite` calls left a 1 s hole every 2 s;
  hand whole buffers to a writer thread instead.
- **Do not create files from a hook running on a guest thread.** Creating a directory and a file from a wrapped game
  function hung the game 2 of 2 times; printing the same data to the already-open log worked 5 of 5 **[Ryujinx]**.
- **Memory accounting:** `dkMemBlockCreate` with no storage allocates from the newlib heap, so "heap in use" includes
  deko3d image memory. In TTT2 an apparent +483 MiB "leak" per Arcade was image blocks growing to their eviction budget;
  the rest grew 24 MiB **[console]**. Log heap, deko3d block MiB and real occupancy together. `svcGetInfo(UsedMemorySize)`
  does not see newlib heap leaks (libnx reserves the whole heap at start); use `mallinfo().uordblks`.

## 3. The recompiled code

- **Do not assume the EABI between direct calls.** Green Hills (the Wii U SDK compiler) allocates registers across
  calls: in `Tekken.rpx`, 66,496 direct calls keep a volatile register (r0, r5-r12) live across the call because the
  callee is known not to touch it. It also uses shared save/restore routines entered by `bl`, `b` or fall-through
  **[source: whole-RPX analysis]**. Any optimisation that keeps guest registers in C locals ("register diet") needs, per
  function, the set of registers it can really change (abstract interpretation + a fixed point over the call graph), not
  the ABI. See `recomp/src/regdiet.cpp`.
- **Loop barriers cost stores.** A loop barrier of the form `asm volatile("" : "+m"(guest memory))` (needed so polling
  loops re-read guest memory) makes GCC store every changed guest register back to `ctx` on every iteration, even with
  `ctx` `__restrict`. 5.5 % of hot-code PC samples were `ctx` loads/stores inside call-free loops **[console profile]**.
  Keeping guest registers in C locals avoids it; "laundering" the base pointer makes it worse.
- **Hand-written replacements for hot functions:** override a generated function through its weak alias and keep the
  generated one as `_orig`. A hot-check mode (1 in K calls runs `_orig` on a copy of the context first and compares
  non-volatile registers, LR, both paired-single halves bit for bit, and the memory written) proves exactness; use the
  same `ppc::` rounding helpers as the generated code, not plain C++ `float`. Ryujinx is fine for this check
  **[console + Ryujinx]**; see `runtime/src/title/nx_hot_funcs.cpp`. Each such function was worth well under 1 FPS:
  pick by profile.
- **Stack-local natives generated from the recompiled code:** functions doing matrix maths through temporaries on the
  guest stack spend their time byte-swapping loads and stores GCC cannot forward. `nx/tools/gen_local_stack.py`
  rewrites the generated C++ of one function so the low stack frame lives in a local array, with an interval analysis
  that aborts on any doubtful stack pointer. One function dropped 0.57 → 0.15 % of the main thread with 0 mismatches
  **[console]**. The output is derived from the game: generate it into an ignored folder and include it with
  `__has_include`. Compile it with `-ffp-contract=off`.
- **`-ffp-contract=off`** for all translated code; GCC otherwise fuses multiplies and adds that PowerPC rounded
  separately.
- **AArch64 NaN signs:** `fneg` + `fmul` flips the sign of a NaN, `fnmul` does not (like PowerPC). The same source
  compiled at different optimisation levels can produce NaNs with different sign bits **[source: ELF disassembly]**;
  treat sign-only NaN differences in a hot-check as noise once explained.
- **A player-side builder must reproduce the tested code generation byte for byte** (same recompiler flags, same
  post-passes, same natives). Generate into a separate folder and `diff -r` against the tested output until nothing
  differs. Use `set -o pipefail`: a `| tail` once hid a failing step.
- **ninja and restored generated code:** restoring older generated sources keeps their old timestamps, ninja rebuilds
  nothing and links the other variant silently. `touch` the generated tree after swapping it and check the step count
  and binary size.

## 4. deko3d renderer

- **Let the GPU read guest memory in place.** deko3d accepts a memblock over your own page-aligned memory
  (`DkMemBlockMaker::storage`). uam has no `GL_EXT_buffer_reference`, so bind guest ranges as SSBOs/UBOs. Never copy
  buffers per draw (the cause of an earlier TTT2 fork's slowness and broken textures).
- **Negative viewports make the real GPU discard every pixel, silently.** `dkCmdBufSetViewports` also programs the
  hardware viewport clip with unsigned maths; GX2's usual `y = H, height = -H` flip yields an empty clip. Ryujinx ignores
  that clip and draws everything. Keep the size positive and flip with
  `dkCmdBufSetViewportSwizzles(..., NegativeY, ...)`. In TTT2 this alone took the console from no game image to the whole
  game **[console]**. Method lesson: when "everything fails only on hardware", look for the state all failures share.
- **Bind the game's uniform blocks as uniform buffers in place** (`dkCmdBufBindUniformBuffers` at the guest address;
  GX2 aligns them to 256 bytes as deko3d requires). Versus reading them through SSBOs: ~70 → ~25 µs GPU per scene draw,
  GPU 23-25.7 → 18.5-19 ms per frame **[console]**.
- **Wii U games compress textures on the GPU**: TTT2 draws BC1/BC3 blocks as 64/128-bit texels into render targets and
  then samples them as BC. A backend that only aliases uncompressed targets reads garbage. deko3d cannot copy between
  compressed and uncompressed images; go through a buffer (`CopyImageToBuffer` + `CopyBufferToImage`) **[console]**.
- **Some games read render targets with the CPU** (TTT2's auto-exposure reduces the scene to 64x64 and reads it). Copy
  small targets (≤ 64 KiB) back, retile them into guest memory after the fence, and flush the CPU cache **[console]**.
- **Every cache keyed by a guest address needs invalidation on CPU writes.** TTT2 loads new shaders over old ones when
  changing stage. On the console, missing shaders and faces without skin appeared only in Arcade, and the log showed
  programs whose bytes no longer matched their address's hash **[console]**; a program cache keyed by address with no
  invalidation explains it, and Petexy's Vulkan backend already invalidated by page. The fix (re-hash on CPU writes) has
  not been exercised in a console test yet **[not measured]**. Compare each cache with the upstream PC backend's when porting.
- **Depth read as a texture can be smaller than its depth buffer** (dynamic-resolution post effects sample a
  sub-rectangle). Aliasing the whole image stretches the UVs into stale padding.
- **Image memory runs out near 900 MiB if never freed**: a bump allocator plus a game that creates targets per stage and
  per dynamic-resolution width ended in `dkMemBlockCreate` failure after ~14 stages **[console]**. Use free lists, LRU by
  last-used frame, and release only after more frames than are in flight.
- **Barriers:** `DkBarrier_Fragments` does not wait for the copy engine; only `DkBarrier_Full` waits for every engine
  **[source]**. Do not downgrade the barrier after an upload. Deferring full barriers per resource *increased* them
  (6.2-6.7 → 8.4-9.2 per frame) because one global "uploads pending" flag batches several uploads **[console]**.
  `DkInvalidateFlags_Shader` also invalidates global-data and constant caches: keep it when one draw reads what a
  previous one wrote.
- **Submitting in chunks did not help**: kicking every 64 draws cut GPU idle a little, made recording ~40 % slower per
  draw and lowered FPS **[console]**. If the CPU has no headroom, idle GPU time cannot be recovered.
- **GPU timestamps**: `dkCmdBufReportCounter(DkCounter_Timestamp)` per pass (not per draw: each adds a tiled-cache flush).
  The console timer runs at 614.4 MHz (ns = ticks × 625 / 384); Ryujinx gives 2.4 MHz. Invocation counters are reliable
  on hardware, garbage in Ryujinx.
- **Depth compression** (`DkImageFlags_HwCompression`) on depth targets: −3 % GPU, no artefacts. **Tiled cache**: +4 %,
  worse for a game with many small passes **[console]**.
- **Is it CPU or GPU?** Change the resolution live. If FPS stays put from 360p to 720p and the GPU has idle time, the CPU
  is the limit **[console]**. Likewise an "expensive" effect can cost CPU, not GPU: TTT2's shadows cost +0.4 ms GPU but
  +0.9 ms of command recording and +64 draws **[console]**: fewer draws helps, fewer pixels does not.
- **Shadows at half rate or 256 px** without flicker: skip the shadow clear and blur on the skipped frames too, never skip
  if that exact target was not rendered before at that size **[console]**.
- **Wii U vsync timing:** many Wii U games wait for a vsync after each flip before starting the next frame. A GPU frame
  that runs past its tick then costs a whole tick (17-18 ms GPU frames became 33 ms cycles; ~80 % of lost FPS in one
  test) **[console]**. Moving the vsync phase to "flip + period" made it permanent (54.6 → 49.7 FPS) **[console]**:
  keep a fixed grid. A free-running 59.94 Hz timer against a 60 Hz panel drops a frame every ~16.7 s; the real vsync is
  `viGetDisplayVsyncEvent`, which needs the default window's display (libnx already opened it: override
  `__nx_win_init`/`nwindowGetDefault`). With it, the console showed perfectly regular real vsyncs **[console]**.
- **Ryujinx and huge writable SSBOs:** binding the whole guest memory as a writable SSBO (stream-out emulation) makes
  Ryujinx copy stale GPU data back over CPU memory and corrupt guest stacks **[Ryujinx]**; the console is fine. Bind only
  the real stream-out range, or keep a switch to skip those draws when testing in Ryujinx.

## 5. Shaders (Latte → GLSL → uam → DKSH)

- **deko3d does not compile shaders at run time.** Translate Latte microcode to GLSL, compile with uam to DKSH, and ship
  a cache. Collecting shaders by playing never converges (45-74 new ones per fight with a new opponent) **[console]**.
- **The programs are in the game's files.** TTT2's archives hold standard GFD `Gfx2` files; 2,751 distinct programs came
  out without playing **[source]**. Look in the base's code for the archive reader before calling a format unknown. What
  you cannot get offline is the draw state each program is used with: we ship a manifest of render states (hashes,
  sizes, register state, no game bytes; `nx/release/manifest.bin`, audited: 0 matching 16-byte windows against the
  game's 2,757 programs) and the player's builder compiles ~13,100 shaders from their own game.
- **uam is slow and the tail still needs an on-console compiler.** 28 ms to 73 s per shader on a PC (median ~0.5 s) for
  translator-sized GLSL **[source]**. Keep a background uam thread on the console for whatever the cache misses.
- **Cache translations, not only DKSH.** Translating microcode to GLSL just to compute the cache key cost ~1.4 ms per
  vertex shader on average (up to 10.7 ms) at 1020 MHz. A translation cache on the SD (key = programs + only the environment the translator reads) took the
  first-frame shader cost from 148 to 0.4 ms **[console]**. Make the key exactly what the translator reads: an over-wide
  key caused 224 re-translations of known programs in 25 s **[console]**.
- **Tag SD caches with a hash of the code that produces them**, not `__DATE__ __TIME__`: otherwise every build's first
  session pays all the hitches and misleads tests **[console]**. Keep the key and file format in shared code used by both
  the runtime and the PC tool.
- **uam miscompiles a float select written as `(a == 0.0 || b == 0.0) ? 0.0 : a * b`** (Latte's `MUL`, where 0 × anything
  is 0): impossible colours on hardware, correct on PC Vulkan with the same GLSL. An integer mask
  (`uintBitsToFloat(floatBitsToUint(a*b) & mask)`) or an early `if/return` works **[console]**.
- **Alpha test at 8 bits.** With `SX_ALPHA_REF` = 1.0 and `>=`, alpha that ends at 0.99x in float discards pixels the
  Wii U keeps; compare `floor(a*255+0.5)` against the reference **[console]**.
- **128-bit memory access.** Per-word bounds checks stop nouveau from merging four loads; a fast path reading `uvec4`
  from a second declaration on the same binding (uam assigns SSBO slots by `binding`) cut stream-out skinning 26 % per
  vertex, and the same for stores another 23 % **[console]**. Pick between SSBOs with an indexed block array, not a
  branch: −17 % per skinning draw **[console]**. Declare something at binding 0, or uam segfaults on dynamic indexing.
- **Keep duplicated bodies inside `main()`**: the same code moved to a helper function compiled to twice the
  instructions (global arrays stop being promoted to locals) **[source]**.
- **Swapping a shader's code without a new `.nro`**: if the cache is keyed by the hash of the generated GLSL, rewrite
  the GLSL only for uam and store it under the original key. A/B tests become a file swap
  (`nx/tools/glsl_fastload.py`). Always check that the pipeline without the rewrite
  reproduces the old package byte for byte.
- **Shader variants from the SD** chosen live from the pad isolate a shader that is wrong only on hardware: an identical
  control, intermediate values painted as colour, suspect constructs rewritten. One build and one session cover many
  hypotheses.
- **Per-warp scratch**: deko3d reserves 2 KiB per warp by default; a shader with large local arrays needs more in the
  `DkQueueMaker`. Read `per_warp_scratch_sz` from each DKSH on the PC.

## 6. Textures

- **The hash and per-element copies are the CPU cost.** A multiply-chained change-detection hash ran at ~0.9 GB/s on the
  A57; a 4-lane NEON hash, 2.1 GB/s. Untiling with element size as a template parameter, writing straight into
  `CpuUncached` upload memory: 1.3-1.6 GB/s, versus ~0.9 with a cached intermediate buffer **[console]**.
- **Replace per-microtile addrlib calls with the R600 formula** (~30 lines for thin, single-sample modes) and validate it
  exhaustively on the PC against the real addrlib: 55,440 shapes, 298 M microtiles, 0 differences **[source]**.
- **Leftover diagnostics are often the slowest path**: turning off a per-texture report and an unused level copy took
  the first frame of a stage from 172 to 129 ms **[console]**. Put every diagnostic behind a switch that is off by
  default.

## 7. Movies, audio and input

- **Movies on NVDEC.** Re-encode the game's movies to H.265 (Main, 8-bit 4:2:0, no B-frames, with AUD) and decode them
  with devkitPro's FFmpeg (nvtegra). libx265 output decodes like `hevc_nvenc` output, so players without an NVIDIA GPU
  can build too **[console]**. The CPU copy of a 1280x720 NV12 picture costs 1.64 ms; the VIC path hung on the console
  **[console]**, so it stays off.
- **FFmpeg 7.1 nvtegra: take `av_nvtegra_driver_init()` once and never release it.** Its first caller gets the static
  reference itself; closing that first decoder while another is open leaves a dangling pointer and corrupts the heap
  later (crash in `_malloc_r`) **[console]**. Also release idle decoders: a middleware that creates one player per movie
  exhausted the heap after 17 gallery movies **[console]**.
- **Movie judder: give the player a clock locked to vsync.** CRI Mana picks pictures by its master clock; 29.97 fps movies
  showed bursts of 3- and 1-vsync pictures every ~15-17 s **[console]**. The obvious suspect (AX voice position moving in
  3 ms steps) was wrong: interpolating it, or switching Mana to the system clock, left the bursts as they were
  **[console]**. The cause was *when* the video thread read the clock relative to vsync (~5 ms of jitter). A clock
  quantised to the last vsync, together with the real vsync, gave exactly one 3-vsync picture every 16.6 s and no bursts
  **[console]** (`runtime/src/title/video_clock.cpp`). Trap found on the way: the game's own time conversion multiplies in
  64 bits and wraps; a host replacement must reproduce that or the movie freezes and races. Measure with a per-flip hash
  of the movie's textures (new or repeated picture) and a histogram of vsyncs per picture.
- **CRI Mana frame pitch**: the luma pitch is the low half of the pitch word and the chroma pitch the high half, not
  `pitch/2` (green band otherwise).
- **GamePad touch from the Switch:** the game reads raw touch from `VPADStatus` and calibrates it with
  `VPADGetTPCalibratedPoint`; feed Cemu's raw encoding (`raw_x = x·3883 + 92`, `raw_y = 4095 − y·3694 − 254`).
- **Check inherited PC defaults.** A stub controller type left from the PC host made the game swap its confirm button
  **[console]**.

## 8. Game state, saves and screens

- **Detect a game screen by the files it reads**: a trace of archive entry reads showed one entry read 6 of 6 times on
  entering a given screen and never elsewhere.
- **Encrypted saves: let the game decrypt them.** Log the guest return chain on `FSReadFile`/`FSWriteFile` of the save,
  find the crypto call, wrap it with `PPC_FUNC(sub_X) { ...; sub_X_orig(ctx, base); dump }`, and run the console's save
  in Ryujinx **[Ryujinx]**.
- **Do not capture game state from memory without validating it.** A host thread found a table 33 ms after start, before
  the game had filled it, saved the zeros as "the original", and the game later saved zeros to its save file
  **[console]**. Validate with format invariants, follow the address if it moves, treat the game's own save reload as
  the source of truth, and repair invalid values when writing.

## 9. Building for players

- **Distribute nothing made from the game.** No `.nro`, no shaders, no movies, no generated code. Ship a builder that
  checks the player's RPX by SHA-256, recompiles it, builds the `.nro`, compiles the shader cache from the player's
  files plus a game-free manifest, converts the movies, and lays out the SD folder (`builder/`).
- **On Windows, `cmd` may not be `cmd.exe`** (an MSYS2 `cmd` script earlier in `PATH` broke `cmd /c "docker info"`): call
  programs directly and use `$env:ComSpec`.
- **Git Bash rewrites POSIX-looking arguments** (`/w` became `W:/`), also for Python scripts: pass container paths with
  `MSYS_NO_PATHCONV=1` and check the output.
- **Docker Desktop memory:** each large generated file needs ~1.3 GB in GCC. Raising WSL's memory (`.wslconfig`) took the
  build from `-j 6` to `-j 12`. An LTO link failing with "Input/output error" was a full disk.
- **The NPDM matters:** a forwarder that allows cores 0-3 gives the game a fourth core (~60 % used in fights); hbloader
  gives 0-2.
