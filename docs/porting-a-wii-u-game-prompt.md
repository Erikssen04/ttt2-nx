# Prompt: port a Wii U game to the Switch

A fill-in prompt for starting a new Wii U → Switch port in a coding-agent session (Claude Code or similar). Replace the
placeholders, then paste the block into a new session in an empty working folder.

It starts from this repository (ttt2-nx), which is itself built on Petexy's
[Tekken Tag 2 Ultimate Edition](https://github.com/Petexy/Tekken-Tag-2-Ultimate-Edition): `cafe-recomp` (a static
PowerPC → C++ recompiler for Wii U RPX files), a Wii U HLE runtime with a Vulkan backend for PC, and our Switch host
(libnx), deko3d renderer, shader pipeline and player-side builder. What we learned on the way is in
[wii-u-to-switch-lessons.md](wii-u-to-switch-lessons.md); the prompt asks the agent to read it first.

**Be realistic.** `cafe-recomp` and the runtime have only been proven on one game. A new game will hit imports the
runtime does not implement, middleware it has never seen, and title-specific code (`runtime/src/title/`) that has to be
replaced. The first milestone is therefore a yes/no answer on the console's CPU, not a playable game.

| Placeholder | What it is | Example (TTT2) |
|---|---|---|
| `<GAME>` | The game's name | Tekken Tag Tournament 2 Wii U Edition |
| `<SHORT>` | Short name for folders, the `.nro`, the SD folder and settings keys | `ttt2` |
| `<TITLE_ID>` and `<VERSION>` | Title ID and update version of the copy you own | `000500001010F800`, v16 |
| `<GAME_DIR>` | Your extracted game (update merged): `code/`, `content/`, `meta/` | `D:\games\TTT2` |
| `<RPX_SHA256>` | SHA-256 of `<GAME_DIR>\code\<name>.rpx` | `fc0270465d…de5019` |
| `<WORK_DIR>` | The new port's repository | `D:\ports\<SHORT>-nx` |
| `<BASE_DIR>` | Your copy of this repository (read-only reference) | `D:\ports\ttt2-nx` |
| `<LOG_DIR>` | Where you copy the console's logs after each test | `D:\ports\console-logs\<SHORT>-nx` |
| `<RYUJINX>` | Ryujinx executable (functional checks only) | `D:\emu\ryujinx\Ryujinx.exe` |
| `<SD_FOLDER>` | The only SD folder this port may use | `sdmc:/switch/<SHORT>-nx` |
| `<LANGUAGE>` | The language the agent should talk to you in | English |

```text
Port the Wii U game <GAME> (title ID <TITLE_ID>, update <VERSION>) to the Nintendo Switch as native homebrew (.nro,
Atmosphère, hbmenu title override), by static recompilation with cafe-recomp and a deko3d renderer, starting from the
ttt2-nx repository at <BASE_DIR>. Talk to me in <LANGUAGE>, briefly and honestly: never call something fixed without
evidence from a log, a test or a console run, and always say what is tested and what is not.

Inputs
- Game: <GAME_DIR> (code/, content/, meta/). code/*.rpx must have SHA-256 <RPX_SHA256>; check it first.
  Game files are never committed, uploaded or distributed: no RPX, generated C++, shaders, movies, textures or .nro in
  git. Keep them in ignored folders (game/, local/, build/).
- Base: <BASE_DIR>. Read it, copy from it piece by piece, never edit it.
- Console logs: I copy them to <LOG_DIR>\<test name>\ after each console test. Read them yourself.
- Ryujinx: <RYUJINX>. Use it to check that something runs, never to measure speed or to approve graphics.

Read first, in this order
1. <BASE_DIR>\docs\wii-u-to-switch-lessons.md, all of it. Every rule there cost days; follow them.
2. <BASE_DIR>\docs\ARCHITECTURE.md: how cafe-recomp, the runtime and the PC backend fit together.
3. <BASE_DIR>\README.md, NOTES.md and builder\README.md: what the finished port looks like for a player.
4. The code, as you need it: recomp\src (the recompiler, regdiet.cpp), runtime\src\os (coreinit, AX, FS, input, threads),
   runtime\src\gx2 and runtime\src\latte (GX2 and the Latte shader translator), runtime\src\gpu\deko3d (the Switch
   renderer), runtime\src\host\switch (libnx host: memory, threads, input, audio, video, menu, logs),
   runtime\src\title (TTT2-only code: replace it), cmake\SwitchPort.cmake, nx\tools and builder\.

Set-up
- Create <WORK_DIR> as a local git repository with a .gitignore that excludes game/, local/, build/ and every
  derived file. Commit with the author name and email I give you. Never push anywhere; I publish when I decide to.
- Build in Docker with the pinned devkitpro/devkita64 image (GCC, libnx, deko3d, uam), as the base does. Keep a
  journal (docs/JOURNAL.md): every session adds an entry with what changed, its commit, what was measured, and labels
  [console], [Ryujinx] or [not measured].

The work, in order (each phase ends with a measurement and a decision written in the journal)
0. Inventory. Run cafe-recomp's census on the RPX: imports per library, functions, size. List which imports the
   runtime already implements and which are missing. Identify middleware (CRI, Bink, FMOD…) from strings and imports.
   Find how the game packs its data and look in the base's code for a matching reader before calling a format unknown.
   Write the plan.
1. PC first. Recompile the RPX and get the game to its title screen and then gameplay on PC with the runtime's Vulkan
   backend, implementing missing imports and replacing runtime\src\title with this game's own (empty to start). The PC
   build is where tracing is cheap: add counters (draws, uploads, shader programs, file reads per second) before
   moving on, because the counts are the same on the console.
2. The CPU yes/no test on the Switch, with an empty (null) GPU backend: no renderer work before this passes.
   Bring the runtime up on libnx following the lessons (thread detach and reaping, priorities, stacks, code memory,
   title override, logs, svcExitProcess). Measure in gameplay at stock clocks (CPU 1020 MHz): per guest thread CPU %,
   the frame rate the game logic reaches, and a sampling profile. Decision: go on, go on with named optimisations, or
   stop. Write it down with the numbers.
3. The deko3d renderer, by the lessons' section 4: guest memory in a memblock read in place (no per-draw copies),
   positive viewports with the Y flip by swizzle, uniform blocks bound in place, GPU-compressed textures, small render
   targets read back when the CPU reads them, invalidation of every address-keyed cache on CPU writes, image memory
   with eviction, full barriers after copies. Verify on the console with GPU readbacks and image dumps, never with
   Ryujinx alone.
4. Shaders: Latte → GLSL → uam → DKSH. Extract the programs from the game files offline, record the draw states the
   game uses into a game-free manifest, compile the cache on the PC, keep an on-console uam thread for misses, and
   cache translations on the SD keyed by a hash of the translator's code. Count misses per session in the log.
5. Platform: audio (AX → audren), input (VPAD/WPAD/KPAD → HID, two players, Joy-Con pairs and handheld), saves on the
   SD, movies (H.265 on NVDEC through devkitPro's FFmpeg if the game's movies are MPEG/Mana; respect the nvtegra rules),
   real vsync pacing, docked/handheld detection.
6. Performance, only with a profile in hand: register diet with a real interprocedural analysis (never the EABI),
   loop barriers that do not spill the context, stack-local natives generated from the recompiled code and checked
   against _orig, hand-written natives with a hot-check, PGO + LTO last. One change per commit, each behind a
   settings.ini switch when it can be A/B tested in one console session.
7. Release: a quick settings menu, settings.ini with docked and handheld profiles, a player-side builder that turns
   the player's own game into the SD folder (code generation byte-identical to the tested build), and a public branch
   with nothing derived from the game, scanned for personal data before I publish it.

Console tests
- I run them; you prepare them. For each test give me numbered steps: which .nro and files to copy to which SD path,
  which settings.ini keys, how to launch (title override or forwarder), what to do in the game (menus and buttons),
  how long (at most 4-5 minutes), and where to put the logs (<LOG_DIR>\<test name>\). Then read the logs yourself.
- Stock clocks unless I say otherwise. Log at start-up: build commit, clocks, process core mask, docked or
  handheld, and every [dev] switch in effect. Check those lines before reading anything else.

Rules
- Measure before optimising; a counter before a measurement. Nothing is "better" without a number that explains it.
- One change per commit; several changes per build are fine if each can be switched off.
- Do what can be done in the session; when the session grows long, update the journal and a handoff file and tell
  me to start a new session with it.
- Anything that applies to other Switch ports (Horizon, libnx, deko3d, uam, GCC, measurement) goes into a lessons
  file with its evidence, as in the base.
- Do not copy code from other projects wholesale: bring pieces one at a time after reading them, with their licence.
```

## Appendix A: what a console test entry looks like

A good recipe the user can follow without guessing, and the agent can check afterwards:

```text
Test b07 (shader cache misses in the first stage), about 4 minutes, docked, stock clocks.
1. On the PC, copy build\sd\switch\<SHORT>-nx\<SHORT>-nx.nro and shaders.dkc to sdmc:/switch/<SHORT>-nx/ (replace both).
2. In sdmc:/switch/<SHORT>-nx/settings.ini, under [dev], set STATS=1. Change nothing else.
3. Launch from hbmenu in title override: hold R while starting any installed game, then pick <SHORT>-nx.nro.
4. Title screen: press A. Main menu: Arcade. Pick the first character with A twice.
5. Play the first round, then press HOME and close the software.
6. Copy sdmc:/switch/<SHORT>-nx/logs/ to <LOG_DIR>\b07\.
What I will look at: the start-up lines (commit, clocks, core mask), "shader miss" per minute, frames over 20 ms.
```

## Appendix B: tools in this repository worth reusing

- `runtime/src/host/switch/frametrace.cpp`: per-frame anatomy (first-use loads versus GPU spikes).
- `nx/tools/gen_local_stack.py`: stack-local natives from the generated C++.
- `nx/tools/glsl_fastload.py`: shader rewrites keyed by the original GLSL hash.
- `nx/tools/game_shaders_extract.cpp` + `nx/release/manifest.bin`: shader programs from the game's own archives and the
  game-free manifest of render states.
- `nx/tools/video/`: movie conversion to H.265 for NVDEC.
- `builder/`: the player-side builder (Windows GUI, PowerShell, shell).

Most of them name TTT2 addresses or formats; adapt them, and check every `file:line` claim from another session by
opening the file before relying on it.
