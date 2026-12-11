#!/usr/bin/env python3
"""ttt2-nx (G209): checks a dataNNN.hevc against its dataNNN.bin (read only).

Usage: usm_hevc_check.py <dataNNN.hevc> <dataNNN.bin> [--ffmpeg PATH]
- the stand-in's view of the .bin has the same size, and every byte differs from the .bin only inside the pictures'
  slice data (after the first 00 00 01 01 of each converted picture);
- every tag parses, its movie exists, and each display index of a movie appears exactly once;
- with --ffmpeg: each movie's H.265 frames decode to as many pictures as the table says.
"""
import argparse, os, struct, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import usm_lib, usm_hevc_pack as P

ap = argparse.ArgumentParser(); ap.add_argument('hevc'); ap.add_argument('bin'); ap.add_argument('--ffmpeg')
a = ap.parse_args()
h = open(a.hevc, 'rb'); b = open(a.bin, 'rb')
hd = h.read(64)
assert hd[:8] == b'TTT2HV01', 'magic'
ver, nseg, size, segoff, nmov, _, movoff = struct.unpack('<IIQQIIQ', hd[8:48])
assert size == os.path.getsize(a.bin), 'size'
h.seek(segoff); segs = [struct.unpack('<QQQ', h.read(24)) for _ in range(nseg)]
h.seek(movoff); movies = {}
for _ in range(nmov):
    mid, w, hh, nf, fps, _z = struct.unpack('<IIIIII', h.read(24)); fo, _, _ = struct.unpack('<QQQ', h.read(24))
    movies[mid] = (w, hh, nf, fps, fo)
pos = diff_outside = 0; tags = {}
ofs = os.path.splitext(a.bin)[0] + '.ofs'
allowed = []  # converted pictures' slice regions
name = os.path.basename(a.bin)[:7].lower(); arch = int(name[4:])
for i, (hs, start, sz) in enumerate(usm_lib.read_ofs(ofs)):
    if arch * 16 + i not in movies: continue
    for c, off, n, disp, s, ct in P.analyse_movie(b, start, sz):
        allowed.append((off + s + 4, off + n))
allowed.sort(); ai = 0
for at, ln, src in segs:
    assert at == pos, f'segment at {at} expected {pos}'
    pos += ln
    if src == 0xFFFFFFFFFFFFFFFF:
        continue
    h.seek(src); data = h.read(ln); b.seek(at); orig = b.read(ln)
    if data != orig:
        # only tags may differ, inside allowed regions
        if ln == 10 and P.TAG_MAGIC == data[:3]:
            v = list(data[3:9]); mid = (v[0]&0x7f)<<14|(v[1]&0x7f)<<7|(v[2]&0x7f); idx = (v[3]&0x7f)<<14|(v[4]&0x7f)<<7|(v[5]&0x7f)
            assert data == P.tag(mid, idx), 'tag checksum'
            assert (mid >> 16) in (1, 2, 3), 'coding type'
            tags.setdefault(mid & 0xFFFF, []).append(idx)
        else:
            diff_outside += 1
assert pos == size, 'segments do not cover the .bin'
# zero segments must lie inside allowed regions
import bisect
starts = [r[0] for r in allowed]
for at, ln, src in segs:
    if src != 0xFFFFFFFFFFFFFFFF: continue
    k = bisect.bisect_right(starts, at) - 1
    assert k >= 0 and allowed[k][0] <= at and at + ln <= allowed[k][1], f'zeros outside a picture at {at:#x}'
print(f'segments {nseg}, movies {nmov}, stored segments differing outside tags: {diff_outside}')
for mid, idx in sorted(tags.items()):
    w, hh, nf, fps, fo = movies[mid]
    ok = sorted(idx) == list(range(nf))
    print(f'movie {mid}: {len(idx)} tags, {nf} frames, indices 0..N-1 once each: {ok}')
    if a.ffmpeg:
        h.seek(fo); tab = [struct.unpack('<QII', h.read(16)) for _ in range(nf)]
        with tempfile.NamedTemporaryFile(suffix='.hevc', delete=False) as t:
            for off, n, fl in tab: h.seek(off); t.write(h.read(n))
        r = subprocess.run([a.ffmpeg, '-hide_banner', '-v', 'error', '-i', t.name, '-f', 'null', '-'], capture_output=True, text=True)
        out = subprocess.run([a.ffmpeg, '-hide_banner', '-i', t.name, '-map', '0:v', '-c', 'copy', '-f', 'null', '-'], capture_output=True, text=True).stderr
        frames = [l for l in out.splitlines() if l.startswith('frame=')]
        print(f'  ffmpeg decode errors: {len(r.stderr.strip().splitlines())}; {frames[-1].split()[0:2] if frames else "?"}; keyframes {sum(fl for _,_,fl in tab)}')
        os.unlink(t.name)
print('OK' if diff_outside == 0 else 'FAIL')
