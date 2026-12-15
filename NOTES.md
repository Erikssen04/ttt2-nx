# Notes: settings, quick menu and logs (`ttt2-nx`)

## Quick menu (R3 + Minus)

Hold **R3** (click the right stick) and press **Minus** in game to open the quick settings menu (the menu opens when you let go of R3; while R3 is held, Minus does not reach the game):

- **D-Pad up / down**: choose an option
- **D-Pad left / right** or **A**: change it
- **B** or **R3 + Minus**: close

Changes apply at once and last until you quit. The menu's last line says which profile you are changing (docked or handheld); to keep the changes, write them in that section of `settings.ini`.

## `settings.ini`

`sdmc:/switch/ttt2-nx/settings.ini` is read at start-up. The game writes it with the defaults the first time it starts; delete it to get the defaults back (do that once after updating from a version without `[docked]` / `[handheld]`).
The file it writes explains every option in comments, with its possible values and its default.

The `[game]` section:

| Key | Values | Default | Notes |
|---|---|---|---|
| `AutoProfile` | `on` / `off` | `on` | The `[docked]` or `[handheld]` graphics profile follows the console's mode, also when you dock or undock while playing. `off`: always `[docked]`. |
| `Language` | `auto`, `en`, `es`, `fr`, `de`, `it`, `ru`, `ja`, `ko`, `nl`, `pt`, `zhs`, `zht` | `auto` | Game language. `auto` matches the Switch system language. |
| `PlayerName` | `auto` / `manual` | `auto` | `auto` uses your Switch user profile (prompts the profile selector if needed); `manual` uses `PlayerUsername` without showing the selector. |
| `PlayerUsername` | string (up to 16 chars) | `""` | Custom player name shown in Player Information and menus when `PlayerName=manual`. |
| `Rumble` | `on` / `off` | `on` | Controller HD Rumble. Also respects the in-game Rumble option. |
| `PerformanceHUD` | `on` / `off` | `off` | FPS and timing strip at the top of the screen. |
| `SelectScreenWelcome` | `on` / `off` | `on` | The announcer's "Welcome" on the character select screen. |
| `StartupGoodMorning` | `on` / `off` | `on` | The announcer's "Good morning" on startup. |
| `QuickMenu` | `on` / `off` | `on` | R3 + Minus opens the quick menu. |
| `DebugMenu` | `on` / `off` | `off` | The full development menu (for testing). |

The `[docked]` and `[handheld]` sections hold the graphics profile of each mode:

| Key | Values | Docked | Handheld | Notes |
|---|---|---|---|---|
| `Resolution` | `auto`, `360`, `480`, `540`, `720`, `900`, `1080` | `720` | `540` | Internal rendering resolution. |
| `Shadows` | `full`, `half`, `low`, `chars`, `off` | `full` | `full` | `half`: updated at 30 Hz; `low`: 256 px; `chars`: fighters only. |
| `FXAA` | `on` / `off` | `on` | `on` | Anti-aliasing pass. |
| `Bloom` | `on` / `off` | `on` | `on` | Glow around bright areas. |
| `DepthOfField` | `on` / `off` | `on` | `on` | |
| `LightShafts` | `on` / `off` | `on` | `on` | |
| `HeatHaze` | `on` / `off` | `on` | `on` | |
| `Weather` | `on` / `off` | `off` | `off` | Weather particles. |

A key a profile leaves out takes the value written under `[game]`, if any (older files keep working, with one profile for both modes). Changes made in the quick menu belong to the profile in use: they are kept when you dock or undock, until you quit.

A `[dev]` section takes the runtime's internal `TTT2_*` switches (development and diagnostics); a line there wins over `[game]`. You should not need it.

## Logs

Each session writes `sdmc:/switch/ttt2-nx/logs/console logs/ttt2-nx.log`. Attach it to bug reports. Useful lines:

- `ttt2: deko3d: N compiled shaders in sdmc:/switch/ttt2-nx/shaders.dkc`: the shader cache was found.
- `ttt2: deko3d: S2-T: shader translation cache: N kept`: `shadercache.bin` matches your `.nro`.
- `ttt2: video: G209: dataNNN.hevc stands in for its .bin`: the H.265 movies were found.
- `ttt2: nx: settings.ini written with the defaults`: first start, or `settings.ini` was deleted.
- `ttt2: nx: profile (G228): ...`: the graphics profile in use at start-up, and each switch when you dock or undock.

The periodic statistics (FPS, CPU, GPU and memory every few seconds) are off by default; to get them, add
`TTT2_NX_STATS=1` under `[dev]` in `settings.ini`.
