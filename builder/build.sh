#!/usr/bin/env bash
# ttt2-nx local builder (Linux / macOS / WSL / Git Bash).
# Builds ttt2-nx.nro, the shader cache and the H.265 movies from YOUR OWN extracted copy of Tekken Tag Tournament 2
# Wii U Edition, and puts everything in a folder ready to copy to the root of the Switch's microSD card.
# Nothing derived from the game is downloaded or shipped: it is all made here, from your files.
set -euo pipefail

TOOLS_IMAGE="ttt2-nx-tools:1"
DEVKIT_IMAGE="ttt2-nx-devkit:1"
EXPECTED_RPX_SHA256="fc0270465d384386f67804e48716e30bfbe85a5a1004e3a6bfe3ac75f9de5019"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GAME_DIR=""
OUT_DIR="$REPO_ROOT/build/sd"
WORK_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/ttt2-nx-builder"
ICON=""
VIDEOS="auto"
GAME_COPY="copy"
JOBS=""
CLEAN=0
DELETE_CACHE=0
YES=0

usage() {
    cat <<'EOF'
Usage: builder/build.sh --game <extracted game folder> [options]

  --game <dir>        Your extracted Wii U game: the folder with code/, content/ and meta/
  --out <dir>         Output folder (default: build/sd); the SD card folder is <out>/switch/ttt2-nx/
  --work <dir>        Build cache (default: ~/.cache/ttt2-nx-builder, ~10 GB)
  --icon <file>       Optional .jpg or .png icon for the .nro (made 256x256)
  --videos <mode>     auto (default): your ffmpeg + python3 if you have them, else Docker
                      host: your ffmpeg + python3 (NVIDIA GPU: NVENC, much faster)
                      docker: ffmpeg in Docker (libx265, CPU; 1-3 hours)
                      skip: keep the original MPEG-1 movies (decoded by the CPU, ~6 GB more)
  --game-copy <mode>  copy (default): put the game files in the output folder
                      link: hard links instead of copies (same disk only; no extra space)
                      skip: do not copy the game (copy it to the SD card yourself; see builder/README.md)
  --jobs <n>          Parallel compile jobs (default: what Docker's memory allows)
  --clean             Wipe the build cache first
  --delete-cache      Only wipe the build cache (asks first), then stop; --game is not needed
  --yes               Answer yes to "install Docker?" and to "delete the cache?"
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --game) GAME_DIR="${2:-}"; shift 2 ;;
        --out) OUT_DIR="${2:-}"; shift 2 ;;
        --work) WORK_DIR="${2:-}"; shift 2 ;;
        --icon) ICON="${2:-}"; shift 2 ;;
        --videos) VIDEOS="${2:-}"; shift 2 ;;
        --game-copy) GAME_COPY="${2:-}"; shift 2 ;;
        --jobs) JOBS="${2:-}"; shift 2 ;;
        --clean) CLEAN=1; shift ;;
        --delete-cache) DELETE_CACHE=1; shift ;;
        --yes) YES=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done
if [ "$DELETE_CACHE" = "1" ]; then
    case "$WORK_DIR" in ""|"/"|"$HOME"|"$HOME/") echo "ERROR: refusing to delete '$WORK_DIR': it is not a build cache folder." >&2; exit 1 ;; esac
    if [ ! -d "$WORK_DIR" ] || [ -z "$(ls -A "$WORK_DIR" 2>/dev/null)" ]; then echo "There is no build cache at $WORK_DIR. Nothing to delete."; exit 0; fi
    size="$(du -sh "$WORK_DIR" 2>/dev/null | awk '{print $1}')"
    echo ""
    echo "WARNING: this deletes the build cache: $WORK_DIR ($size)."
    echo "  The next build starts from scratch (compiled code, shaders and converted movies): 1-2 hours or more."
    echo "  Not deleted: your game files, the output folder, the SD card and the Docker images (docker rmi ttt2-nx-tools:1 ttt2-nx-devkit:1)."
    if [ "$YES" != "1" ]; then
        [ -t 0 ] || { echo "Cancelled (not interactive; use --yes). Nothing was deleted." >&2; exit 1; }
        printf "Type YES to delete it: "
        read -r ans
        [ "$ans" = "YES" ] || { echo "Cancelled. Nothing was deleted."; exit 1; }
    fi
    rm -rf "$WORK_DIR" || { echo "ERROR: could not delete $WORK_DIR." >&2; exit 1; }
    echo "Build cache deleted."
    exit 0
fi
[ -n "$GAME_DIR" ] || { usage >&2; exit 1; }
case "$VIDEOS" in auto|host|docker|skip) ;; *) echo "ERROR: --videos must be auto, host, docker or skip" >&2; exit 1 ;; esac
case "$GAME_COPY" in copy|link|skip) ;; *) echo "ERROR: --game-copy must be copy, link or skip" >&2; exit 1 ;; esac

echo "ttt2-nx builder - unofficial fan project; needs your own copy of the game."
echo ""

# ---------------------------------------------------------------------------------------------------------------
# 1. The game files
# ---------------------------------------------------------------------------------------------------------------
[ -d "$GAME_DIR" ] || { echo "ERROR: game folder not found: $GAME_DIR" >&2; exit 1; }
GAME_DIR="$(cd "$GAME_DIR" && pwd)"
RPX="$GAME_DIR/code/Tekken.rpx"
if [ ! -f "$RPX" ]; then
    echo "ERROR: no code/Tekken.rpx in $GAME_DIR. Point --game at the extracted game folder (the one with code/, content/ and meta/)." >&2
    exit 1
fi
for rel in meta/meta.xml content/hdd/data002.bin content/hdd/data002.ofs content/hdd/data003.bin content/hdd/data003.ofs; do
    [ -f "$GAME_DIR/$rel" ] || { echo "ERROR: $rel is missing in $GAME_DIR (incomplete extraction?)" >&2; exit 1; }
done

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | awk '{print tolower($1)}'
    else shasum -a 256 "$1" | awk '{print tolower($1)}'; fi
}
echo "[1/6] Checking code/Tekken.rpx..."
ACTUAL="$(sha256_of "$RPX")"
if [ "$ACTUAL" != "$EXPECTED_RPX_SHA256" ]; then
    echo "ERROR: Tekken.rpx SHA-256 is $ACTUAL." >&2
    echo "       Only Tekken Tag Tournament 2 Wii U Edition (EUR, title 000500001010F800, update v16) is supported:" >&2
    echo "       $EXPECTED_RPX_SHA256" >&2
    exit 1
fi
echo "  SHA-256 OK"

# ---------------------------------------------------------------------------------------------------------------
# Docker (installed on request)
# ---------------------------------------------------------------------------------------------------------------
ask() { # ask "question" -> 0 for yes
    [ "$YES" = "1" ] && return 0
    [ -t 0 ] || return 1
    printf "%s [y/N] " "$1"
    read -r ans
    case "$ans" in y|Y|yes|YES) return 0 ;; *) return 1 ;; esac
}
OS="$(uname -s)"
if ! command -v docker >/dev/null 2>&1; then
    echo "Docker is not installed."
    if [ "$OS" = "Linux" ] && command -v curl >/dev/null 2>&1 && ask "Install Docker Engine now (official get.docker.com script, needs sudo)?"; then
        curl -fsSL https://get.docker.com | sudo sh
        sudo usermod -aG docker "$USER" || true
        sudo systemctl enable --now docker || true
        echo "Docker installed. If you get 'permission denied' below, log out and back in (or run: newgrp docker)."
    elif [ "$OS" = "Darwin" ] && command -v brew >/dev/null 2>&1 && ask "Install Docker Desktop with Homebrew now?"; then
        brew install --cask docker
        open -a Docker || true
    else
        echo "ERROR: install Docker Desktop (https://www.docker.com/products/docker-desktop/) and run this again." >&2
        exit 1
    fi
fi
if ! docker info >/dev/null 2>&1; then
    if [ "$OS" = "Darwin" ]; then open -a Docker >/dev/null 2>&1 || true; fi
    echo "Waiting for the Docker engine to start..."
    for _ in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 2; done
    docker info >/dev/null 2>&1 || { echo "ERROR: Docker is not running. Start Docker and run this again." >&2; exit 1; }
fi

# ---------------------------------------------------------------------------------------------------------------
# Folders and free space
# ---------------------------------------------------------------------------------------------------------------
if [ "$CLEAN" = "1" ] && [ -d "$WORK_DIR" ]; then
    echo "Cleaning the build cache ($WORK_DIR)..."
    rm -rf "$WORK_DIR"
fi
mkdir -p "$WORK_DIR" "$OUT_DIR"
WORK_DIR="$(cd "$WORK_DIR" && pwd)"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
SD_DIR="$OUT_DIR/switch/ttt2-nx"
mkdir -p "$SD_DIR"

free_gb() { df -Pk "$1" | awk 'NR==2 {printf "%d", $4 / 1048576}'; }
need_work=12
[ "$(free_gb "$WORK_DIR")" -ge "$need_work" ] || echo "WARNING: less than $need_work GB free for the build cache ($WORK_DIR)."
if [ "$GAME_COPY" = "copy" ] && [ "$(free_gb "$OUT_DIR")" -lt 10 ]; then
    echo "WARNING: less than 10 GB free in $OUT_DIR for the game files."
fi

host_path() { # Docker on Windows (Git Bash / MSYS2) wants Windows paths
    case "$OS" in MINGW*|MSYS*|CYGWIN*) cygpath -w "$1" ;; *) printf '%s\n' "$1" ;; esac
}
export MSYS_NO_PATHCONV=1
USER_ARGS=()
[ "$OS" = "Linux" ] && USER_ARGS=(-u "$(id -u):$(id -g)")
ENV_ARGS=()
[ -n "$JOBS" ] && ENV_ARGS=(-e "TTT2_JOBS=$JOBS")
SRC_V="$(host_path "$REPO_ROOT"):/src:ro"
GAME_V="$(host_path "$GAME_DIR"):/game:ro"
WORK_V="$(host_path "$WORK_DIR"):/work"

ensure_image() { # ensure_image tag dockerfile
    # "docker image ls -q": "docker image inspect name:tag" misses locally built images on some Docker 28 setups
    if [ -z "$(docker image ls -q "$1" 2>/dev/null)" ]; then
        echo "  Preparing the Docker image $1 (first run only; downloads ~1-2 GB)..."
        docker build -q -t "$1" -f "$SCRIPT_DIR/docker/$2" "$SCRIPT_DIR/docker" >/dev/null
    fi
}
run_inner() { # run_inner image script
    docker run --rm ${USER_ARGS[@]+"${USER_ARGS[@]}"} ${ENV_ARGS[@]+"${ENV_ARGS[@]}"} -v "$SRC_V" -v "$GAME_V" -v "$WORK_V" -w /work "$1" \
        sh -c "tr -d '\r' < /src/builder/inner/$2 > /tmp/step && exec bash /tmp/step"
}

START_TS="$(date +%s)"
ensure_image "$TOOLS_IMAGE" tools.Dockerfile
ensure_image "$DEVKIT_IMAGE" devkit.Dockerfile

# Icon (optional): any .jpg/.png made into the 256x256 JPEG the .nro wants
rm -f "$WORK_DIR/icon.jpg" "$WORK_DIR/icon.in"
if [ -n "$ICON" ]; then
    [ -f "$ICON" ] || { echo "ERROR: icon not found: $ICON" >&2; exit 1; }
    cp "$ICON" "$WORK_DIR/icon.in"
    docker run --rm ${USER_ARGS[@]+"${USER_ARGS[@]}"} -v "$WORK_V" "$TOOLS_IMAGE" ffmpeg -v error -y -i /work/icon.in \
        -vf "scale=256:256:force_original_aspect_ratio=increase,crop=256:256" -q:v 2 /work/icon.jpg \
        || { echo "ERROR: could not read the icon (use a .jpg or .png)" >&2; exit 1; }
    rm -f "$WORK_DIR/icon.in"
    echo "  Icon: $(basename "$ICON") (256x256)"
fi

# ---------------------------------------------------------------------------------------------------------------
# 2-4. Code, .nro and shaders (Docker)
# ---------------------------------------------------------------------------------------------------------------
run_inner "$TOOLS_IMAGE" gen.sh
run_inner "$DEVKIT_IMAGE" nro.sh
run_inner "$DEVKIT_IMAGE" shaders.sh

# ---------------------------------------------------------------------------------------------------------------
# 5. Movies: USM (MPEG-1) -> dataNNN.hevc (H.265, decoded by the Switch's NVDEC)
# ---------------------------------------------------------------------------------------------------------------
HEVC_DIR="$WORK_DIR/hevc"
mkdir -p "$HEVC_DIR"
PY=""
for c in python3 python; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 8))' 2>/dev/null; then PY="$c"; break; fi
done
mode="$VIDEOS"
if [ "$mode" = "auto" ]; then
    if [ -n "$PY" ] && command -v ffmpeg >/dev/null 2>&1; then mode=host; else mode=docker; fi
fi
case "$mode" in
    skip)
        echo "[5/6] Movies: skipped (the original MPEG-1 movies are used; converted ones stay in the cache)"
        ;;
    host)
        [ -n "$PY" ] || { echo "ERROR: --videos host needs python3 (3.8+)" >&2; exit 1; }
        command -v ffmpeg >/dev/null 2>&1 || { echo "ERROR: --videos host needs ffmpeg in PATH" >&2; exit 1; }
        echo "[5/6] Converting the movies to H.265 with your ffmpeg (NVENC if you have an NVIDIA GPU, else libx265)..."
        "$PY" -I "$REPO_ROOT/nx/tools/video/build_pc_videos.py" "$GAME_DIR" "$HEVC_DIR" --encoder auto
        ;;
    docker)
        echo "[5/6] Converting the movies to H.265 in Docker (libx265 on the CPU; this is the long step: 1-3 hours)..."
        docker run --rm ${USER_ARGS[@]+"${USER_ARGS[@]}"} -v "$SRC_V" -v "$GAME_V" -v "$WORK_V" "$TOOLS_IMAGE" \
            python3 -I /src/nx/tools/video/build_pc_videos.py /game /work/hevc --encoder libx265 --ffmpeg ffmpeg
        ;;
esac

# ---------------------------------------------------------------------------------------------------------------
# 6. The SD card folder
# ---------------------------------------------------------------------------------------------------------------
echo "[6/6] Putting the SD card folder together ($SD_DIR)..."
cp -f "$WORK_DIR/build-nro/ttt2-nx.nro" "$SD_DIR/ttt2-nx.nro"
cp -f "$WORK_DIR/shaders/shaders.dkc" "$SD_DIR/shaders.dkc"
cp -f "$WORK_DIR/shaders/shadercache.bin" "$SD_DIR/shadercache.bin"
# settings.ini: the .nro writes its defaults on the first start (and never overwrites yours)
mkdir -p "$SD_DIR/logs"

hevc_count=0
place() { # place src dst: copy or hard-link, skipped when already there with the same size
    local s="$1" d="$2"
    if [ -f "$d" ] && [ "$(wc -c < "$s")" = "$(wc -c < "$d")" ]; then return 0; fi
    mkdir -p "$(dirname "$d")"
    rm -f "$d"
    if [ "$GAME_COPY" = "link" ] && ln "$s" "$d" 2>/dev/null; then return 0; fi
    cp "$s" "$d"
}
for h in "$HEVC_DIR"/*.hevc; do
    [ -f "$h" ] || continue
    [ "$mode" = "skip" ] && break
    n="$(basename "$h")"
    place "$h" "$SD_DIR/game/content/hdd/$n"
    rm -f "$SD_DIR/game/content/hdd/${n%.hevc}.bin" # the .hevc stands in for it
    hevc_count=$((hevc_count + 1))
done
if [ "$mode" = "skip" ]; then rm -f "$SD_DIR"/game/content/hdd/*.hevc; fi
echo "  Movies: $hevc_count dataNNN.hevc"

if [ "$GAME_COPY" != "skip" ]; then
    echo "  Game files ($GAME_COPY; only new or changed files)..."
    (cd "$GAME_DIR" && find code content meta -type f) | while IFS= read -r rel; do
        case "$rel" in
            content/hdd/data*.bin)
                n="$(basename "$rel" .bin)"
                [ "$mode" != "skip" ] && [ -f "$HEVC_DIR/$n.hevc" ] && continue ;; # replaced by its .hevc
        esac
        place "$GAME_DIR/$rel" "$SD_DIR/game/$rel"
    done
fi

ELAPSED=$(( $(date +%s) - START_TS ))
echo ""
echo "Done in $((ELAPSED / 60)) min $((ELAPSED % 60)) s."
echo "SD card folder: $SD_DIR"
echo "Copy the 'switch' folder in $OUT_DIR to the root of your microSD card (sdmc:/switch/ttt2-nx/)."
if [ "$GAME_COPY" = "skip" ]; then
    echo "You chose not to copy the game: put your game's code/, content/ and meta/ in sdmc:/switch/ttt2-nx/game/,"
    echo "leaving out every content/hdd/dataNNN.bin that has a dataNNN.hevc (see builder/README.md)."
fi
