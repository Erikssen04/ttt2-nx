# ttt2-nx

*Tekken Tag Tournament 2 Wii U Edition* on the Nintendo Switch, as native homebrew. Built on [Tekken Tag 2 Ultimate Edition](https://github.com/Petexy/Tekken-Tag-2-Ultimate-Edition) by Petexy.

This is not an emulator. The game's Wii U PowerPC executable (`Tekken.rpx`) is statically recompiled to C++ ahead of time, linked against a native Wii U HLE runtime and a **deko3d** GPU backend written for the Switch's Tegra X1, and compiled into an ARM64 `.nro`.

**This repository contains no game code, data, shaders or movies, and no pre-built `.nro`.** You build your own package on your PC from your own copy of the game with the included builder.

> **To build and install the game, follow the step-by-step guide in [builder/README.md](builder/README.md).** It covers the requirements, every option, the SD card layout and troubleshooting.

## Features

- **Native deko3d renderer**: direct Tegra X1 command submission, hardware vsync pacing, FXAA and bilinear filtering.
- **No shader stutter**: the builder compiles ~13,100 shaders from your game ahead of time (`shaders.dkc` + `shadercache.bin`); any shader still missing is compiled on the console in the background.
- **Hardware-decoded movies**: the builder re-encodes the game's MPEG-1 movies to H.265 for the Switch's video decoder (NVDEC). The CPU is free during movies and the game takes ~5.6 GB less on the card. Audio and timing are the original ones.
- **From Petexy's Ultimate Edition**: no forced input delay, Solo Ghost Battle, Tekken 8-style Practice Mode (live frame data, 3D hitboxes, top-down view, input history, position reset), and local multiplayer.

## Resolution

- **Docked: 720p. Handheld: 540p.** These are the defaults, at the console's stock clocks.
- **Stable 60 fps in fights.**
- With an overclock (for example with sys-clk), **1080p docked** is playable.

## What you need

- A Switch running **Atmosphère**, with **hbmenu**.
- Your own extracted copy of *Tekken Tag Tournament 2 Wii U Edition*, **EUR (`000500001010F800`) with update v16**: a folder with `code/`, `content/` and `meta/`. Its `code/Tekken.rpx` must have SHA-256 `fc0270465d384386f67804e48716e30bfbe85a5a1004e3a6bfe3ac75f9de5019`.
- A microSD card with at least **9.5 GB free** if you let the builder compress the movies (the default); about 15 GB if you keep the original movies.
- A PC (Windows, Linux or macOS) with **Docker** and ~22 GB free (build cache + output).

## Building

**Full guide: [builder/README.md](builder/README.md).** In short:

- **Windows**: double-click **`ttt2-nx Builder.bat`**, choose your game folder and click *Build*.
- **macOS**: double-click **`ttt2-nx Builder.command`**.
- **Linux**: `./builder/build.sh --game /path/to/TTT2 [--icon icon.png]` (`--icon` is optional: a `.jpg` or `.png` of any size, used as the icon of the `.nro`)

Movies are compressed to H.265 by default (`--videos auto`; to keep the originals use `--videos skip`). The builder checks the game, recompiles it, builds the `.nro`, the shader cache and the H.265 movies, and leaves a ready-to-copy `build/sd/switch/ttt2-nx/` folder. It installs what it needs (Docker images; on Windows, optionally Python and FFmpeg for fast NVENC encoding on NVIDIA GPUs). The first build takes about 1-2 hours; later ones reuse the cache.

**Icon:** the `.nro` can have a custom icon (any `.jpg` or `.png`, it is resized to 256x256). A good source is [SteamGridDB](https://www.steamgriddb.com/).

## Installing on the Switch

Copy the `switch` folder from `build/sd/` to the root of the microSD card (the Windows builder can do it for you):

```text
sdmc:/switch/ttt2-nx/
  ttt2-nx.nro          the game
  shaders.dkc          precompiled shaders
  shadercache.bin      shader lookup table
  settings.ini         created on the first start
  game/                your game: code/, content/, meta/ (movie archives as dataNNN.hevc)
  logs/                session logs
```

Then start the game in one of these ways. Applet mode (launching from the album) does not have enough memory. Exit with the **HOME** button.

- **Recommended: a forwarder made with [Sphaira](https://github.com/NaGaa95/sphaira)**, with these two options:
  - **39-bit address space**
  - **4 CPU cores**

  **Do not skip them.** The forwarder is what gives the game its fourth CPU core, which it uses.
- **hbmenu in title override mode**: hold **R** while starting any installed game, then pick `ttt2-nx.nro`.

## Quick menu (R3 + Minus)

In game, hold **R3** (click the right stick) and press **Minus** to open the quick menu. You can change the resolution, shadows, FXAA, bloom, depth of field, light shafts, heat haze, weather and the performance HUD live, to see what each one does. Navigate with the **D-Pad** (up/down to choose, left/right or **A** to change) and close with **B**.

**What you change in the quick menu is not saved**: the next time you start the game it uses the values in `settings.ini` again. To keep a setting, write it in `settings.ini` (below).

## Settings

Everything you can configure is in `sdmc:/switch/ttt2-nx/settings.ini`. The game writes it the first time it starts, with a comment on every option (what it does, its possible values and its default). Open it with any text editor, change what you want and start the game again. Delete the file to get the defaults back.

| Option | Section | Values | Default |
|---|---|---|---|
| `AutoProfile` | `[game]` | `on` / `off`: switch between the docked and handheld graphics when you dock or undock | `on` |
| `Language` | `[game]` | `auto` (Switch system language), `en`, `es`, `fr`, `de`, `it`, `ru`, `ja`, `ko`, `nl`, `pt`, `zhs`, `zht` | `auto` |
| `PlayerName` | `[game]` | `auto` (Switch user profile selector) / `manual` (use `PlayerUsername`) | `auto` |
| `PlayerUsername` | `[game]` | Custom player name when `PlayerName=manual` (up to 16 chars) | `""` |
| `Rumble` | `[game]` | `on` / `off`: controller HD Rumble (also respects the in-game Rumble option) | `on` |
| `PerformanceHUD` | `[game]` | `on` / `off`: FPS strip at the top of the screen | `off` |
| `SelectScreenWelcome` | `[game]` | `on` / `off`: the announcer's "Welcome" on the character select screen | `on` |
| `StartupGoodMorning` | `[game]` | `on` / `off`: the announcer's "Good morning" on startup | `on` |
| `QuickMenu` | `[game]` | `on` / `off`: the R3 + Minus menu | `on` |
| `Resolution` | `[docked]`, `[handheld]` | `auto`, `360`, `480`, `540`, `720`, `900`, `1080` | `720` docked, `540` handheld |
| `Shadows` | `[docked]`, `[handheld]` | `full`, `half`, `low`, `chars`, `off` | `full` |
| `FXAA`, `Bloom`, `DepthOfField`, `LightShafts`, `HeatHaze` | `[docked]`, `[handheld]` | `on` / `off` | `on` |
| `Weather` | `[docked]`, `[handheld]` | `on` / `off` | `off` |

Details of every option: [NOTES.md](NOTES.md).

## Known issues

No documented issues.

If you hit a bug, open an issue with `sdmc:/switch/ttt2-nx/logs/console logs/ttt2-nx.log` attached (and your `settings.ini` if you changed it). Logs hold diagnostics only, never game files.

## Planned for a future release

- Compatibility with Petexy's Tekken 7 and 8 characters
- Other console versions' exclusive features

## Documentation

- [builder/README.md](builder/README.md): **how to build and install**: the builder, its options and troubleshooting
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the port works: recompiler, Wii U runtime, deko3d renderer, shaders, movies, Switch host
- [NOTES.md](NOTES.md): `settings.ini`, the R3 + Minus menu and the log
- [docs/wii-u-to-switch-lessons.md](docs/wii-u-to-switch-lessons.md): what this port taught us, for other Wii U → Switch ports

## Credits

Special thanks to **[Petexy](https://github.com/Petexy)** for [Tekken Tag 2 Ultimate Edition](https://github.com/Petexy/Tekken-Tag-2-Ultimate-Edition): the PowerPC-to-C++ static recompiler (`cafe-recomp`), the Wii U HLE runtime and the Ultimate Edition features this port is built on.

- **[Erikssen](https://github.com/Erikssen04)**: Nintendo Switch homebrew port: deko3d renderer, Tegra X1 shader pipeline with ahead-of-time shader cache, H.265 movies on NVDEC, CPU and memory optimisations, audio/video timing, R3 + Minus quick menu, and the cross-platform local builder.
- **[DeReggie](https://github.com/DeReggie)**: contributions to the Ultimate Edition upstream (Windows launcher and setup, imported fighters and moves).
- **[devkitPro](https://github.com/devkitPro) and [Switchbrew](https://github.com/switchbrew)**: `devkitA64`, `libnx`, and the Switch [`FFmpeg`](https://github.com/FFmpeg/FFmpeg) port with its nvtegra (NVDEC) backend.
- **[fincs](https://github.com/fincs)**: [`deko3d`](https://github.com/devkitPro/deko3d), the Switch GPU API, and [`uam`](https://github.com/devkitPro/uam), its shader compiler (with code from [Mesa](https://www.mesa3d.org)).
- **[Cemu](https://github.com/cemu-project/Cemu) and [decaf-emu](https://github.com/decaf-emu/decaf-emu)**: references for the Wii U system and GPU behaviour; **[Exzap](https://github.com/Exzap)** for [`ZArchive`](https://github.com/Exzap/ZArchive).
- **Third-party libraries**: AMD `addrlib`, Khronos [`Vulkan-Headers`](https://github.com/KhronosGroup/Vulkan-Headers), [`FFmpeg`](https://github.com/FFmpeg/FFmpeg), `x265`, [`dav1d`](https://github.com/videolan/dav1d), [`zlib`](https://github.com/madler/zlib), [`mbed TLS`](https://github.com/Mbed-TLS/mbedtls).
- **[SwitchWakerHD](https://github.com/centollOS/SwitchWakerHD)**: deko3d patterns for a Wii U port that guided the renderer.
- **Bandai Namco Entertainment**: developers of *Tekken Tag Tournament 2* and its Wii U Edition.

## Legal

Unofficial fan project, with no affiliation with Bandai Namco Entertainment or Nintendo. You must use your own legally obtained copy of the game. Running homebrew requires custom firmware, which breaks Nintendo's terms of service. This project is free; if you paid for it, you were scammed.

The source code is under the MIT License ([LICENSE](LICENSE)); third-party components keep their own licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The `.nro` you build links devkitPro's FFmpeg, which is built with `--enable-gpl`: the resulting binary falls under the GPL if you distribute it. Do not distribute it anyway: it is made from the game.
