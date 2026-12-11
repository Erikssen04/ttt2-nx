# ttt2-nx Local Builder

Builds everything the Switch needs from **your own extracted copy** of *Tekken Tag Tournament 2 Wii U Edition*, on your PC:

| Output | What it is | Made from |
|---|---|---|
| `ttt2-nx.nro` | The game, recompiled from PowerPC to native ARM64 | `code/Tekken.rpx` |
| `shaders.dkc` + `shadercache.bin` | ~13,100 precompiled Tegra X1 shaders (no shader stutter) | `content/hdd/data002-003` + `Tekken.rpx` |
| `content/hdd/dataNNN.hevc` | The game's movies re-encoded to H.265 for the Switch's hardware decoder (~5.6 GB smaller) | the 22 movie archives in `content/hdd/` |

Nothing derived from the game is downloaded or shipped with this repository: it is all made here, from your files.

## Requirements

- **Docker Desktop** (Windows, macOS) or **Docker Engine** (Linux). Nothing else: compilers, devkitPro, Python and FFmpeg run inside Docker. On Windows the GUI can download the Docker Desktop installer for you; on Linux and macOS (with Homebrew) `build.sh` offers to install Docker.
  - Give Docker at least **8 GB of RAM** (Docker Desktop: *Settings > Resources*; with WSL2 it gets half of the PC's RAM by default). More RAM means more parallel compile jobs: each needs ~1.5 GB.
- **Disk space:** ~12 GB for the build cache, plus ~10 GB for the output folder if the builder copies the game into it.
- **Time (first build):** about 1 hour to compile the `.nro` (depends on CPU cores and RAM), a few minutes for the shaders, and for the movies either ~10-20 minutes with an **NVIDIA GPU** (NVENC) or **1-3 hours** on the CPU (libx265). Later builds reuse the cache and take minutes.
- Optional, Windows with an NVIDIA GPU: **Python 3** and **FFmpeg** on the PC, for the fast NVENC movie conversion. The GUI installs both with `winget` if you leave *"install Python and FFmpeg with winget"* ticked.
- **No NVIDIA GPU?** Nothing to do: the builder detects it and encodes the movies with **libx265 on the CPU** (in Docker, or with your own FFmpeg if you have it). The result on the Switch is the same: same format, similar size (one archive: 195 MB with libx265, 197 MB with NVENC), and the console decodes both in hardware. Only the build is slower: 1-3 hours for the movies instead of 10-20 minutes, and only the first time.

## Your game files

An extracted (decrypted) copy of *Tekken Tag Tournament 2 Wii U Edition*, **EUR, title `000500001010F800`, with update v16**: one folder with `code/`, `content/` and `meta/` (the update's files merged over the base game, as Cemu or a dump tool lays them out).

- `code/Tekken.rpx` must have SHA-256 `fc0270465d384386f67804e48716e30bfbe85a5a1004e3a6bfe3ac75f9de5019`. The builder checks it first and stops if it differs.
- Dumping your own console's copy is your responsibility.

## Building

### Windows

Double-click **`ttt2-nx Builder.bat`** in the repository root. In the window:

1. *Environment*: if Docker Desktop is missing or stopped, click the button to install or start it.
2. *Your game*: choose the extracted game folder (the one with `code`, `content` and `meta`) and, optionally, an icon (`.jpg`/`.png`, any size; it is made 256x256). A good place to get one: [SteamGridDB](https://www.steamgriddb.com/) (search *Tekken Tag Tournament 2*, then an icon or a square grid image).
3. *Options*: leave the defaults unless you need something else (see [Options](#options)).
4. Click **Build**. The log shows each step; the first build takes a while.
5. When it says *Done*, insert the microSD card, pick its drive and click **Copy to SD card** (or copy the folder yourself, see [Installing](#installing-on-the-switch)).

Or from PowerShell:

```powershell
.\builder\build.ps1 -GameDir "D:\WiiU\TTT2" [-Icon icon.png] [-Videos auto|host|docker|skip] [-GameCopy copy|link|skip] [-InstallTools] [-OutDir dir] [-WorkDir dir] [-Jobs n] [-Clean]
.\builder\build.ps1 -DeleteCache [-WorkDir dir] [-Yes]
```

### macOS

Double-click **`ttt2-nx Builder.command`** (the first time: right-click > *Open*). It asks for the game folder and an optional icon, then builds in the Terminal window.

### Linux (and macOS, WSL or Git Bash from a terminal)

`--icon` is optional (any `.jpg`/`.png`; [SteamGridDB](https://www.steamgriddb.com/) has good ones). Movies are converted by default (`--videos auto`).

```sh
./builder/build.sh --game /path/to/TTT2 [--icon icon.png] [--videos auto|host|docker|skip] [--game-copy copy|link|skip] [--out dir] [--work dir] [--jobs n] [--clean] [--yes]
./builder/build.sh --delete-cache [--work dir] [--yes]
```

## Options

| GUI | PowerShell / shell | Default | What it does |
|---|---|---|---|
| Movies | `-Videos` / `--videos` | `auto` | `auto`: Windows uses this PC's FFmpeg when it has Python and FFmpeg (or an NVIDIA GPU and permission to install them), else Docker; Linux/macOS use your `ffmpeg` and `python3` if both are installed, else Docker. `host`: always this PC's FFmpeg (NVENC on NVIDIA GPUs, else libx265). `docker`: libx265 in Docker. `skip`: keep the original movies (decoded by the CPU; ~5.6 GB more on the card). |
| Game files | `-GameCopy` / `--game-copy` | `copy` | `copy`: the output folder gets the game files too, so it is complete. `link`: hard links instead of copies (same disk only; no extra space). `skip`: only the files the builder makes; you copy the game yourself (see below). |
| Install Python and FFmpeg | `-InstallTools` | on in the GUI | Lets the Windows builder install them with `winget` for the NVENC path. |
| Output folder | `-OutDir` / `--out` | `build\sd` | The SD card folder goes in `switch\ttt2-nx\` inside it. |
| | `-WorkDir` / `--work` | `%LOCALAPPDATA%\ttt2-nx-builder` / `~/.cache/ttt2-nx-builder` | Build cache. Safe to delete; the next build starts from scratch. |
| | `-Jobs` / `--jobs` | from Docker's RAM | Parallel compile jobs. Lower it if the build runs out of memory. |
| Clean build | `-Clean` / `--clean` | off | Wipes the cache first, then builds. |
| Delete cache | `-DeleteCache` / `--delete-cache` | off | Only wipes the cache and stops (no game folder or Docker needed). It shows the size, warns, and asks you to type `YES` (skip with `-Yes` / `--yes`). Your game files, the output folder and the Docker images are not touched. In the GUI: **Delete cache...** (asks to confirm; the GUI keeps its own settings). |

Every step is incremental: the recompiled code is redone only when the game or the recompiler changes, the `.nro` only rebuilds what changed, shaders only compile new or changed ones, and movies already converted are skipped.

## What the builder does

1. **Checks** `code/Tekken.rpx` (SHA-256) and the files the next steps read.
2. **Recompiles** `Tekken.rpx` to C++ with `cafe-recomp` (in Docker), with the same passes as the tested console builds (`--reg-diet`, loop barriers, five stack-local natives).
3. **Compiles** `ttt2-nx.nro` with devkitA64 (pinned `devkitpro/devkita64` image), with the shader safety net (`uam`) and the H.265 movie decoder (FFmpeg + NVDEC). The renderer's per-draw counters are compiled out (`TTT2_NX_NO_COUNTERS=ON`), so the HUD shows `Draws:0` and `rec:0.0ms`.
4. **Builds the shader cache** from the game's own shader archives and `nx/release/manifest.bin`, a list of render states with **no game code or data** in it.
5. **Converts the movies**: each `content/hdd/dataNNN.bin` that holds movies becomes a `dataNNN.hevc` that stands in for it. Audio, timing and every other byte the game reads stay as they were; only the pictures are H.265. Each file is checked after it is written; one that fails is left as `dataNNN.hevc.bad` and the game keeps using the original `.bin`.
6. **Puts the SD card folder together** in `<output>/switch/ttt2-nx/`.

## Installing on the Switch

Copy the `switch` folder from the output folder to the root of the microSD card. It ends up like this:

```text
sdmc:/switch/ttt2-nx/
  ttt2-nx.nro          the game
  shaders.dkc          precompiled shaders
  shadercache.bin      shader lookup table
  settings.ini         created on the first start; edit it to change the defaults
  game/
    code/  meta/       from your game
    content/hdd/       your game's files, with dataNNN.hevc in place of the movie archives' dataNNN.bin
  logs/                session logs
```

If you chose **not to copy the game** (`skip`), copy your game's `code`, `content` and `meta` folders into `sdmc:/switch/ttt2-nx/game/` yourself, and then copy the `.hevc` files over them. Leave out every `content/hdd/dataNNN.bin` that has a `dataNNN.hevc` next to it: the `.hevc` replaces it, and the `.bin` only wastes space.

Start the game from a forwarder made with [Sphaira](https://github.com/NaGaa95/sphaira) with **39-bit address space** and **4 CPU cores** (recommended; do not skip those two options), or from **hbmenu in title override mode** (hold **R** while starting any installed game). **Applet mode** (the album) does not give the game enough memory.

## Troubleshooting

- **`Tekken.rpx SHA-256 is ...`**: only the EUR game with update v16 is supported. Make sure the update's `code/` is merged over the base game.
- **The `.nro` build stops with `Killed` or "out of memory"**: give Docker more RAM, or build with fewer jobs (`-Jobs 4` / `--jobs 4`).
- **Docker is installed but "not running"**: open Docker Desktop and wait until it says *Engine running*, then build again.
- **The movie step is very slow**: without an NVIDIA GPU it encodes on the CPU (1-3 hours, only once). You can also build with *Movies: Don't convert* and convert later: the next build only does the movies.
- **A `dataNNN.hevc.bad` file**: that archive failed its check; the game uses its original `.bin`. Build again to retry it, and report it with the log if it keeps failing.
- **The game closes at start-up**: check that `sdmc:/switch/ttt2-nx/game/code/Tekken.rpx` exists, and that you did not launch from applet mode.
- Logs: the builder's full log (GUI) is `%LOCALAPPDATA%\ttt2-nx-builder\gui-last-run.log`, and the `.nro` compile log is `build-nro.log` in the build cache. On the Switch: `sdmc:/switch/ttt2-nx/logs/`.
