"""ttt2-nx (G209): the CRI USM movies inside the title's archives (content/hdd/dataNNN.ofs + .bin), read only.

Archive (runtime/src/title/archive.*): .ofs chunks ftyp/head/ofsi (hash + word per entry)/ofsd (BE u32 offsets, one per
entry + the end; low 4 bits = length mod 16); the payload starts at 0x100 in the .bin. The movies are stored as they
are (a USM starts with 'CRID'), not scrambled nor zlib'd.

USM chunk: 4-byte id, u32 BE size of what follows; then u16 header size (payload at +8+hdr), u16 footer (padding at
the end), 2 bytes 0, u8 channel, u8 type (0 data, 1 @UTF header, 2 #HEADER END / #METADATA END, 3 seek table),
u32 time, u32 time unit. One @SFV type-0 chunk holds one MPEG-1 picture (coded order), the first one with the
sequence and GOP headers too.
"""
import os
import struct

PAYLOAD = 0x100
IDS = (b'CRID', b'@SFV', b'@SFA', b'@ALP', b'@SBT', b'@CUE')


def read_ofs(path):
    d = open(path, 'rb').read()
    pos, hashes, offsets = 0, [], []
    while pos + 8 <= len(d):
        size, cid = struct.unpack('>I4s', d[pos:pos + 8])
        body = d[pos + 8:pos + size]
        if cid == b'ofsi':
            hashes = [struct.unpack('>I', body[i:i + 4])[0] for i in range(0, len(body), 8)]
        elif cid == b'ofsd':
            offsets = [struct.unpack('>I', body[i:i + 4])[0] for i in range(0, len(body) - 3, 4)]
        pos += size
    entries = []
    for i, h in enumerate(hashes):
        start, end, tail = offsets[i] & ~0xF, offsets[i + 1] & ~0xF, offsets[i] & 0xF
        size = end - start if tail == 0 else max(end - start, 16) - 16 + tail
        entries.append((h, PAYLOAD + start, size))
    return entries


class Chunk:
    __slots__ = ('pos', 'cid', 'size', 'hdr', 'ftr', 'ch', 'type', 'time', 'unit')

    @property
    def payload(self):  # (absolute offset, length) of the payload
        return self.pos + 8 + self.hdr, self.size - self.hdr - self.ftr


def chunks(f, start, size):
    pos, end = start, start + size
    while pos + 0x20 <= end:
        f.seek(pos)
        h = f.read(0x20)
        if h[:4] not in IDS:
            return
        c = Chunk()
        c.pos, c.cid = pos, h[:4]
        c.size = struct.unpack('>I', h[4:8])[0]
        c.hdr, c.ftr = struct.unpack('>HH', h[8:12])
        c.ch, c.type = h[14], h[15]
        c.time, c.unit = struct.unpack('>II', h[16:24])
        yield c
        pos += 8 + c.size


def movies(game_hdd):
    """(archive name, entry index, hash, start, size) of every movie, in archive order."""
    out = []
    for n in range(0, 200):
        name = f'data{n:03d}'
        ofs, binp = os.path.join(game_hdd, name + '.ofs'), os.path.join(game_hdd, name + '.bin')
        if not os.path.exists(ofs):
            continue
        with open(binp, 'rb') as f:
            for i, (h, start, size) in enumerate(read_ofs(ofs)):
                f.seek(start)
                if f.read(4) == b'CRID':
                    out.append((name, i, h, start, size))
    return out


def pictures(f, start, size):
    """The movie's @SFV data chunks (pictures in coded order)."""
    return [c for c in chunks(f, start, size) if c.cid == b'@SFV' and c.type == 0]
