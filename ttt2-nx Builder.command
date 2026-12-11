#!/bin/bash
# ttt2-nx Builder for macOS: double-click in Finder. Asks for the extracted game folder and runs builder/build.sh
# in this Terminal window (Linux: run builder/build.sh --game <folder> from a terminal).
cd "$(dirname "$0")" || exit 1
GAME=$(osascript -e 'POSIX path of (choose folder with prompt "Choose your extracted Tekken Tag Tournament 2 (Wii U) folder: the one with code, content and meta")' 2>/dev/null) || exit 0
ICON=$(osascript -e 'try' -e 'POSIX path of (choose file with prompt "Optional: choose an icon (.jpg or .png) for the .nro, or press Cancel" of type {"public.jpeg", "public.png"})' -e 'end try' 2>/dev/null)
ARGS=(--game "$GAME")
[ -n "$ICON" ] && ARGS+=(--icon "$ICON")
bash builder/build.sh "${ARGS[@]}"
status=$?
echo ""
[ $status -eq 0 ] && open build/sd/switch 2>/dev/null
read -r -p "Press Enter to close this window..." _
exit $status
