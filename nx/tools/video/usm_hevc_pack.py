#!/usr/bin/env python3
"""ttt2-nx (G209): makes content/hdd/dataNNN.hevc, the H.265 stand-in of a movie archive dataNNN.bin
(format: runtime/src/title/hevc_movies.h; design: nx/docs/DISENO-VIDEO-H265.md). Runs on the player's PC with their own
game files; nothing of the game is shipped.

Usage:
  usm_hevc_pack.py <game>/content/hdd dataNNN [--out DIR] [--ffmpeg PATH] [--fraction 0.35] [--encoder libx265|hevc_nvenc]
                   [--only N[,N...]] [--keep-tmp] [--cache DIR]
  --cache: keeps each movie's H.265 stream there (dataNNN_E.hevc) and reuses it: repacking needs no encoding.
  --only: the movies (entry numbers) to convert; the others stay MPEG-1 (stored as they are: the hook leaves them be).

For each movie: its MPEG-1 pictures (@SFV data chunks, coded order) are decoded by ffmpeg and encoded to H.265 (display
order, no B-frames, an AUD before each frame, parameter sets on every keyframe, a keyframe every 120 frames). In the
stand-in, each picture's bytes after its first slice start code (00 00 01 01) are the 10-byte tag and zeros; every other
byte of the .bin (archive header, USM headers, audio, picture/sequence/GOP headers, padding) is stored as it was.
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usm_lib  # noqa: E402

TAG_MAGIC = bytes([0xD4, 0x32, 0xC3])
ZEROS = 0xFFFFFFFFFFFFFFFF


def tag(movie_id, index):
    """movie_id: the movie (bits 0-15) and the picture's coding type (bits 16-17: 1 I, 2 P, 3 B)."""
    b = []
    for v in (movie_id, index):
        b += [0x80 | (v >> 14) & 0x7F, 0x80 | (v >> 7) & 0x7F, 0x80 | v & 0x7F]
    return TAG_MAGIC + bytes(b) + bytes([0x80 | (sum(b) & 0x7F)])


def find_start(data, code, start=0):
    """Offset of the first 00 00 01 <code> (code: int or a predicate)."""
    i = start
    while True:
        i = data.find(b'\x00\x00\x01', i)
        if i < 0 or i + 3 >= len(data):
            return -1
        c = data[i + 3]
        if (c == code) if isinstance(code, int) else code(c):
            return i
        i += 3


def analyse_movie(f, start, size):
    """[(chunk, payload offset, payload length, display index, slice offset in payload, coding type)] in coded
    order; coding type 1 I, 2 P, 3 B (the hook writes I/P and B pictures to different frames of criVmpv)."""
    out = []
    gop_base = coded = 0
    for c in usm_lib.pictures(f, start, size):
        off, n = c.payload
        f.seek(off)
        data = f.read(n)
        if find_start(data, 0xB8) >= 0:  # a GOP header: temporal references restart
            gop_base = coded
        p = find_start(data, 0x00)
        if p < 0:
            raise ValueError(f'picture without a picture start code at {off:#x}')
        tref = data[p + 4] << 2 | data[p + 5] >> 6
        ctype = (data[p + 5] >> 3) & 7
        s = find_start(data, lambda c: 0x01 <= c <= 0xAF, p + 4)
        if s < 0:
            raise ValueError(f'picture without a slice at {off:#x}')
        out.append((c, off, n, gop_base + tref, s, ctype))
        coded += 1
    # each display index exactly once
    idx = sorted(p[3] for p in out)
    if idx != list(range(len(out))):
        raise ValueError('display indices are not 0..N-1 (open GOP or a broken picture): not converted')
    return out


def encode(ffmpeg, es_path, out_path, fps, kbps, encoder, nframes):
    common = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'mpegvideo', '-i', es_path,
              '-an', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough']
    if encoder == 'hevc_nvenc':
        venc = ['-c:v', 'hevc_nvenc', '-preset', 'p7', '-tune', 'hq', '-rc', 'vbr', '-b:v', f'{kbps}k',
                '-maxrate', f'{kbps * 2}k', '-bufsize', f'{kbps * 2}k', '-bf', '0', '-g', '120', '-forced-idr', '1',
                '-no-scenecut', '1', '-aud', '1']
    else:
        venc = ['-c:v', 'libx265', '-preset', 'medium', '-b:v', f'{kbps}k', '-x265-params',
                f'keyint=120:min-keyint=120:bframes=0:scenecut=0:aud=1:repeat-headers=1:vbv-maxrate={kbps * 2}:'
                f'vbv-bufsize={kbps * 2}:log-level=error']
    subprocess.run(common + venc + ['-f', 'hevc', out_path], check=True)


def split_frames(path):
    """Annex B stream -> [(bytes, keyframe)], split at the access unit delimiters (NAL type 35)."""
    data = open(path, 'rb').read()
    starts = []
    i = 0
    while True:
        i = data.find(b'\x00\x00\x01', i)
        if i < 0:
            break
        if (data[i + 3] >> 1) & 0x3F == 35:
            starts.append(i - 1 if i > 0 and data[i - 1] == 0 else i)
        i += 3
    frames = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(data)
        fr = data[s:e]
        key = False
        j = 0
        while True:
            j = fr.find(b'\x00\x00\x01', j)
            if j < 0:
                break
            if (fr[j + 3] >> 1) & 0x3F == 32:  # VPS: a keyframe carrying the parameter sets
                key = True
                break
            j += 3
        frames.append((fr, key))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('hdd')
    ap.add_argument('archive')
    ap.add_argument('--out', default=None)
    ap.add_argument('--ffmpeg', default='ffmpeg')
    ap.add_argument('--fraction', type=float, default=0.35)
    ap.add_argument('--encoder', default='libx265')
    ap.add_argument('--only', default=None)
    ap.add_argument('--keep-tmp', action='store_true')
    ap.add_argument('--cache', default=None)
    a = ap.parse_args()
    name = a.archive.lower().replace('.bin', '')
    bin_path = os.path.join(a.hdd, name + '.bin')
    out_dir = a.out or a.hdd
    out_path = os.path.join(out_dir, name + '.hevc')
    only = None if a.only is None else {int(x) for x in a.only.split(',')}
    archive_no = int(name[4:])
    tmp = tempfile.mkdtemp(prefix='ttt2hevc_')
    bin_size = os.path.getsize(bin_path)
    regions = []  # (start, end, bytes or None for zeros), sorted, inside the .bin
    movies = []   # (id, w, h, fps_milli, [(frame bytes, key)])
    with open(bin_path, 'rb') as f:
        for i, (h, start, size) in enumerate(usm_lib.read_ofs(os.path.join(a.hdd, name + '.ofs'))):
            f.seek(start)
            if f.read(4) != b'CRID' or (only is not None and i not in only):
                continue
            movie_id = archive_no * 16 + i
            pics = analyse_movie(f, start, size)
            es = os.path.join(tmp, f'{i}.m1v')
            with open(es, 'wb') as o:
                for c, off, n, disp, s, ct in pics:
                    f.seek(off)
                    o.write(f.read(n))
            # frame rate and size from the sequence header of the first picture
            f.seek(pics[0][1])
            first = f.read(pics[0][2])
            q = find_start(first, 0xB3)
            w = first[q + 4] << 4 | first[q + 5] >> 4
            hgt = (first[q + 5] & 0xF) << 8 | first[q + 6]
            fps_milli = {1: 23976, 2: 24000, 3: 25000, 4: 29970, 5: 30000, 6: 50000, 7: 59940, 8: 60000}[first[q + 7] & 0xF]
            seconds = len(pics) * 1000 / fps_milli
            kbps = max(300, int(sum(p[2] for p in pics) * 8 / seconds / 1000 * a.fraction))
            hv = os.path.join(a.cache, f'{name}_{i}.hevc') if a.cache else os.path.join(tmp, f'{i}.hevc')
            print(f'{name} #{i}: {len(pics)} pictures {w}x{hgt} {fps_milli / 1000:.3f} fps, {kbps} kbit/s ...', flush=True)
            if not (a.cache and os.path.exists(hv)):
                if a.cache:
                    os.makedirs(a.cache, exist_ok=True)
                encode(a.ffmpeg, es, hv + '.part', fps_milli, kbps, a.encoder, len(pics))
                os.replace(hv + '.part', hv)
            frames = split_frames(hv)
            if len(frames) != len(pics):
                raise SystemExit(f'{name} #{i}: {len(frames)} H.265 frames for {len(pics)} pictures: stopped')
            if not frames[0][1]:
                raise SystemExit(f'{name} #{i}: the first frame is not a keyframe: stopped')
            for c, off, n, disp, s, ct in pics:
                t = off + s + 4
                regions.append((t, t + 10, tag(movie_id | ct << 16, disp)))
                regions.append((t + 10, off + n, None))
            movies.append((movie_id, w, hgt, fps_milli, frames))
            vbytes = sum(p[2] for p in pics)
            hbytes = sum(len(fr) for fr, _ in frames)
            print(f'  MPEG-1 {vbytes / 2**20:.1f} MiB -> H.265 {hbytes / 2**20:.1f} MiB ({hbytes / vbytes:.1%})', flush=True)
            if not a.keep_tmp:
                os.remove(es)
                if not a.cache:
                    os.remove(hv)
        if not movies:
            raise SystemExit(f'{name}: no movie converted')
        regions.sort()
        # segments: stored bytes between the regions, tags stored, zeros
        segs, pos = [], 0
        part = out_path + '.part'
        with open(part, 'wb') as o:
            o.write(bytes(64))
            def store(at, length, data=None):
                src = o.tell()
                if data is None:
                    f.seek(at)
                    left = length
                    while left:
                        blk = f.read(min(left, 1 << 22))
                        o.write(blk)
                        left -= len(blk)
                else:
                    o.write(data)
                segs.append((at, length, src))
            for s, e, data in regions:
                if s > pos:
                    store(pos, s - pos)
                if data is None:
                    segs.append((s, e - s, ZEROS))
                else:
                    store(s, e - s, data)
                pos = e
            if pos < bin_size:
                store(pos, bin_size - pos)
            tables = []
            for movie_id, w, hgt, fps_milli, frames in movies:
                t = []
                for fr, key in frames:
                    t.append((o.tell(), len(fr), 1 if key else 0))
                    o.write(fr)
                tables.append(t)
            seg_off = o.tell()
            for at, length, src in segs:
                o.write(struct.pack('<QQQ', at, length, src))
            ft_offs = []
            for t in tables:
                ft_offs.append(o.tell())
                for off, n, fl in t:
                    o.write(struct.pack('<QII', off, n, fl))
            mov_off = o.tell()
            for (movie_id, w, hgt, fps_milli, frames), fo in zip(movies, ft_offs):
                o.write(struct.pack('<IIIIII', movie_id, w, hgt, len(frames), fps_milli, 0) + struct.pack('<QQQ', fo, 0, 0))
            o.seek(0)
            o.write(b'TTT2HV01' + struct.pack('<IIQQIIQQQ', 1, len(segs), bin_size, seg_off, len(movies), 0, mov_off, 0, 0))
        os.replace(part, out_path)
    if not a.keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f'{out_path}: {os.path.getsize(out_path) / 2**20:.1f} MiB (the .bin: {bin_size / 2**20:.1f} MiB)')


if __name__ == '__main__':
    main()
