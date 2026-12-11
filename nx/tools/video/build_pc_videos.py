#!/usr/bin/env python3
"""ttt2-nx (G213): the builder's video step. On the player's PC, with their own game, converts every movie archive of
content/hdd (the dataNNN.bin holding CRI USM movies) to its H.265 stand-in dataNNN.hevc (usm_hevc_pack.py) and checks
each one (usm_hevc_check.py). Nothing of the game is shipped: the output goes to the player's SD folder.

Usage:
  build_pc_videos.py <game_dir> <out_dir> [--ffmpeg PATH] [--encoder auto|hevc_nvenc|libx265] [--cache DIR]
                     [--force] [--decode-check] [--archives data029,data049,...]
  <game_dir>: the folder with content/hdd/ (dataNNN.ofs + .bin).
  <out_dir>:  the dataNNN.hevc files go here (for the SD: sdmc:/switch/ttt2-nx/game/content/hdd/).
  --ffmpeg:   default: ffmpeg in PATH, else the one installed by winget (Gyan.FFmpeg).
  --encoder:  auto (default): hevc_nvenc if this PC can encode with it (an NVIDIA GPU), else libx265 (CPU, slower).
  --cache:    keeps each movie's H.265 stream (dataNNN_E.hevc) and reuses it: repacking then needs no encoding.
  --force:    converts again the archives whose .hevc is already up to date.
  Incremental: an archive is skipped when its .hevc is newer than its .bin and than the packer.
  Exit code 0 only if every archive was converted (or up to date) and passed the check.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import usm_lib  # noqa: E402

PACKER = os.path.join(HERE, 'usm_hevc_pack.py')
CHECKER = os.path.join(HERE, 'usm_hevc_check.py')


def find_ffmpeg(given):
    if given:
        return given
    p = shutil.which('ffmpeg')
    if p:
        return p
    local = os.environ.get('LOCALAPPDATA')
    if local:
        hits = sorted(glob.glob(os.path.join(local, 'Microsoft', 'WinGet', 'Packages', 'Gyan.FFmpeg*', '*', 'bin',
                                             'ffmpeg.exe')))
        if hits:
            return hits[-1]
    return None


def pick_encoder(ffmpeg, wanted):
    """auto: a 1-second test encode with hevc_nvenc (it needs the GPU and its driver, not only the build)."""
    if wanted != 'auto':
        return wanted
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'lavfi', '-i',
                            'testsrc=size=1280x720:rate=30:duration=1', '-c:v', 'hevc_nvenc', '-bf', '0',
                            '-f', 'hevc', os.path.join(t, 'probe.hevc')], capture_output=True, text=True)
        probe = os.path.join(t, 'probe.hevc')
        ok = r.returncode == 0 and os.path.exists(probe) and os.path.getsize(probe) > 0
    return 'hevc_nvenc' if ok else 'libx265'


def movie_archives(hdd):
    """{archive name: number of movies} for the archives holding USM movies."""
    out = {}
    for name, i, h, start, size in usm_lib.movies(hdd):
        out[name] = out.get(name, 0) + 1
    return out


def up_to_date(hevc, binp):
    if not os.path.exists(hevc):
        return False
    t = os.path.getmtime(hevc)
    return t >= os.path.getmtime(binp) and t >= os.path.getmtime(PACKER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('game_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--ffmpeg', default=None)
    ap.add_argument('--encoder', default='auto', choices=('auto', 'hevc_nvenc', 'libx265'))
    ap.add_argument('--cache', default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--decode-check', action='store_true')
    ap.add_argument('--archives', default=None)
    a = ap.parse_args()

    hdd = os.path.join(a.game_dir, 'content', 'hdd')
    if not os.path.isdir(hdd):
        raise SystemExit(f'no {hdd}: give the game folder (the one with content/ and code/)')
    ffmpeg = find_ffmpeg(a.ffmpeg)
    if not ffmpeg:
        raise SystemExit('ffmpeg not found. On Windows: "winget install Gyan.FFmpeg" (then run this again), or --ffmpeg PATH')
    encoder = pick_encoder(ffmpeg, a.encoder)
    print(f'ffmpeg: {ffmpeg}\nencoder: {encoder}', flush=True)

    archives = movie_archives(hdd)
    if a.archives:
        wanted = [x.strip().lower().replace('.bin', '') for x in a.archives.split(',')]
        missing = [x for x in wanted if x not in archives]
        if missing:
            raise SystemExit(f'not movie archives: {", ".join(missing)}')
        archives = {k: archives[k] for k in wanted}
    if not archives:
        raise SystemExit(f'no movie archive in {hdd}')
    print(f'{len(archives)} movie archives, {sum(archives.values())} movies', flush=True)
    os.makedirs(a.out_dir, exist_ok=True)

    t0 = time.time()
    done, skipped, failed = [], [], []
    bin_total = hevc_total = 0
    for k, name in enumerate(sorted(archives)):
        binp = os.path.join(hdd, name + '.bin')
        hevc = os.path.join(a.out_dir, name + '.hevc')
        tag = f'[{k + 1}/{len(archives)}] {name} ({archives[name]} movies)'
        if not a.force and up_to_date(hevc, binp):
            print(f'{tag}: up to date', flush=True)
            skipped.append(name)
        else:
            print(f'{tag}: converting', flush=True)
            cmd = [sys.executable, PACKER, hdd, name, '--out', a.out_dir, '--ffmpeg', ffmpeg, '--encoder', encoder]
            if a.cache:
                cmd += ['--cache', a.cache]
            t1 = time.time()
            if subprocess.run(cmd).returncode != 0:
                print(f'{tag}: FAILED (packer)', flush=True)
                failed.append(name)
                continue
            print(f'{tag}: packed in {time.time() - t1:.0f} s', flush=True)
            done.append(name)
        cmd = [sys.executable, CHECKER, hevc, binp]
        if a.decode_check:
            cmd += ['--ffmpeg', ffmpeg]
        r = subprocess.run(cmd, capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ['?'])[-1]
        if r.returncode != 0 or last != 'OK' or 'False' in r.stdout:
            print(f'{tag}: CHECK FAILED\n{r.stdout}{r.stderr}', flush=True)
            failed.append(name)
            if name in done:
                done.remove(name)
            os.replace(hevc, hevc + '.bad')  # the console must not serve a broken stand-in
            continue
        bin_total += os.path.getsize(binp)
        hevc_total += os.path.getsize(hevc)
    mins = (time.time() - t0) / 60
    print(f'videos: {len(done)} converted, {len(skipped)} up to date, {len(failed)} failed, {mins:.1f} min; '
          f'{bin_total / 2**20:.0f} MiB of .bin -> {hevc_total / 2**20:.0f} MiB of .hevc')
    if failed:
        print(f'failed: {", ".join(failed)} (their .bin keeps working on the console)')
        sys.exit(1)


if __name__ == '__main__':
    main()
