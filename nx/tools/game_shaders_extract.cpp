// ttt2-nx (Paso 1, Camino C): extract every Latte shader program from the user's own game files:
//   - <game_dir>/content/hdd/data002.{ofs,bin} and data003.{ofs,bin}: NSP3 entries -> GFD 'Gfx2' blocks 3/5 (VS) and 6/7 (PS)
//   - <game_dir>/code/Tekken.rpx: ELF sections (zlib SHF_DEFLATE) searched for any (hash, size) hint in <manifest.bin>
//     not already found in NSP3 (the 6 engine shaders).
//
// Usage:
//   game_shaders_extract <game_dir> <out_dir> [--manifest <manifest.bin>]
//
// Outputs into <out_dir> (under local/, ignored by git):
//   - p_<fnv1a64>.bin: every distinct VS/PS program binary (native little-endian Latte microcode)
//   - gfx2_pairs.bin:  "TTT2GP01" + distinct (VS, PS) Gfx2 header pairs from NSP3 (for Paso 2 / capa 2c)
//
// Build (Docker devkitpro/devkita64, apt-get install -y zlib1g-dev):
//   g++ -std=gnu++20 -O2 -Iruntime/src -Iruntime/include nx/tools/game_shaders_extract.cpp runtime/src/title/archive.cpp -lz -o local/extract-b1/game_shaders_extract

#include "title/archive.h"

#include <zlib.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;
namespace ar = cafe::title::archive;

namespace {

uint32_t rd_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
uint16_t rd_be16(const uint8_t* p) { return uint16_t((uint16_t(p[0]) << 8) | p[1]); }

uint64_t fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

std::vector<uint8_t> read_all(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool write_file_if_new(const fs::path& p, const uint8_t* data, size_t size) {
    if (fs::exists(p) && fs::file_size(p) == size) return false;
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data), std::streamsize(size));
    return true;
}

struct Gfx2Item {
    bool is_vs = false;
    uint64_t hash = 0;
    std::vector<uint8_t> hdr;
};

struct ProgramHint {
    uint64_t hash;
    uint32_t size;
};

bool read_manifest_hints(const fs::path& path, std::vector<ProgramHint>& out) {
    const std::vector<uint8_t> raw = read_all(path);
    if (raw.size() < 32 || std::memcmp(raw.data(), "TTT2MF01", 8) != 0) return false;
    uint32_t ver, env_sz, n_rec, n_hint, n_ent, pad;
    std::memcpy(&ver, raw.data() + 8, 4);
    std::memcpy(&env_sz, raw.data() + 12, 4);
    std::memcpy(&n_rec, raw.data() + 16, 4);
    std::memcpy(&n_hint, raw.data() + 20, 4);
    std::memcpy(&n_ent, raw.data() + 24, 4);
    std::memcpy(&pad, raw.data() + 28, 4);
    if (ver != 1) return false;

    size_t pos = 32;
    for (uint32_t i = 0; i < n_rec; ++i) {
        if (pos + 16 > raw.size()) return false;
        uint32_t acnt = 0;
        std::memcpy(&acnt, raw.data() + pos + 8, 4);
        pos += 16 + size_t(acnt) * 16;
    }
    if (pos + size_t(n_hint) * 16 > raw.size()) return false;
    out.reserve(n_hint);
    for (uint32_t i = 0; i < n_hint; ++i) {
        ProgramHint h{};
        std::memcpy(&h.hash, raw.data() + pos, 8);
        std::memcpy(&h.size, raw.data() + pos + 8, 4);
        pos += 16;
        out.push_back(h);
    }
    return true;
}

std::vector<std::vector<uint8_t>> load_rpx_sections(const fs::path& rpx_path) {
    std::vector<std::vector<uint8_t>> secs;
    const std::vector<uint8_t> rpx = read_all(rpx_path);
    if (rpx.size() < 0x34) return secs;
    const uint32_t shoff = rd_be32(rpx.data() + 0x20);
    const uint16_t shentsize = rd_be16(rpx.data() + 0x2E);
    const uint16_t shnum = rd_be16(rpx.data() + 0x30);
    for (uint16_t i = 0; i < shnum; ++i) {
        const size_t base = size_t(shoff) + size_t(i) * shentsize;
        if (base + 24 > rpx.size()) break;
        const uint32_t typ = rd_be32(rpx.data() + base + 4);
        const uint32_t flags = rd_be32(rpx.data() + base + 8);
        const uint32_t off = rd_be32(rpx.data() + base + 16);
        const uint32_t size = rd_be32(rpx.data() + base + 20);
        if (typ == 8 || size == 0 || (flags & 4u) || size_t(off) + size > rpx.size()) continue;  // skip NOBITS and SHF_EXECINSTR (.text)
        if (flags & 0x08000000u) {  // SHF_DEFLATE
            if (size < 4) continue;
            const uint32_t out_sz = rd_be32(rpx.data() + off);
            std::vector<uint8_t> dec(out_sz);
            uLongf dst_len = out_sz;
            if (uncompress(dec.data(), &dst_len, rpx.data() + off + 4, size - 4) == Z_OK) {
                dec.resize(dst_len);
                secs.push_back(std::move(dec));
            }
        } else {
            secs.emplace_back(rpx.begin() + off, rpx.begin() + off + size);
        }
    }
    return secs;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <game_dir> <out_dir> [--manifest <manifest.bin>]\n", argv[0]);
        return 1;
    }
    const fs::path game_dir = argv[1];
    const fs::path out_dir = argv[2];
    fs::path manifest_path;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--manifest") == 0 && i + 1 < argc) manifest_path = argv[++i];
    }
    fs::create_directories(out_dir);

    const auto t0 = std::chrono::steady_clock::now();

    // 1. Extract all NSP3 -> Gfx2 VS/PS programs from data002 and data003
    std::unordered_set<uint64_t> extracted_vs, extracted_ps, extracted_all;
    struct PairRec {
        uint64_t vs_hash, ps_hash;
        std::vector<uint8_t> vs_hdr, ps_hdr;
    };
    std::map<std::pair<uint64_t, uint64_t>, PairRec> pairs;
    size_t nsp3_entries = 0, gfx2_files = 0, files_written = 0;

    const fs::path hdd_dir = game_dir / "content" / "hdd";
    for (const char* name : {"data002", "data003"}) {
        const fs::path ofs_path = hdd_dir / (std::string(name) + ".ofs");
        const fs::path bin_path = hdd_dir / (std::string(name) + ".bin");
        const auto idx = ar::parse_index(read_all(ofs_path));
        if (!idx) {
            std::fprintf(stderr, "error: cannot parse %s\n", ofs_path.string().c_str());
            return 1;
        }
        std::ifstream bin(bin_path, std::ios::binary);
        if (!bin) {
            std::fprintf(stderr, "error: cannot open %s\n", bin_path.string().c_str());
            return 1;
        }
        for (const ar::Entry& e : idx->entries) {
            if (e.size == 0) continue;
            std::vector<uint8_t> stored(e.size);
            bin.seekg(std::streamoff(ar::kPayload + e.offset));
            bin.read(reinterpret_cast<char*>(stored.data()), std::streamsize(e.size));
            if (!bin) {
                bin.clear();
                continue;
            }
            const auto c = ar::unpack(std::move(stored), e.hash);
            if (!c || c->size() < 4 || std::memcmp(c->data(), "NSP3", 4) != 0) continue;
            ++nsp3_entries;

            const uint8_t* d = c->data();
            const size_t n = c->size();
            std::vector<Gfx2Item> items;
            for (size_t pos = 0; pos + 0x20 <= n; ) {
                // Find next "Gfx2"
                const uint8_t* p = static_cast<const uint8_t*>(std::memchr(d + pos, 'G', n - pos));
                if (!p) break;
                const size_t i = size_t(p - d);
                pos = i + 1;
                if (i + 0x20 > n || std::memcmp(d + i, "Gfx2", 4) != 0) continue;
                const uint32_t hs = rd_be32(d + i + 4);
                if (hs != 0x20) continue;
                pos = i + 4;
                ++gfx2_files;

                size_t o = i + hs;
                const uint8_t* vs_h = nullptr; size_t vs_hs = 0;
                const uint8_t* vs_p = nullptr; size_t vs_ps = 0;
                const uint8_t* ps_h = nullptr; size_t ps_hs = 0;
                const uint8_t* ps_p = nullptr; size_t ps_ps = 0;
                while (o + 0x20 <= n && std::memcmp(d + o, "BLK{", 4) == 0) {
                    const uint32_t bhs = rd_be32(d + o + 4);
                    const uint32_t typ = rd_be32(d + o + 16);
                    const uint32_t bsz = rd_be32(d + o + 20);
                    if (o + bhs + bsz > n) break;
                    const uint8_t* bdata = d + o + bhs;
                    if (typ == 3) { vs_h = bdata; vs_hs = bsz; }
                    else if (typ == 5) { vs_p = bdata; vs_ps = bsz; }
                    else if (typ == 6) { ps_h = bdata; ps_hs = bsz; }
                    else if (typ == 7) { ps_p = bdata; ps_ps = bsz; }
                    if (typ == 1) break;
                    o += bhs + bsz;
                }
                if (vs_p && vs_ps > 0) {
                    const uint64_t h = fnv1a(vs_p, vs_ps);
                    if (extracted_vs.insert(h).second) {
                        extracted_all.insert(h);
                        char fn[32];
                        std::snprintf(fn, sizeof fn, "p_%016llx.bin", static_cast<unsigned long long>(h));
                        if (write_file_if_new(out_dir / fn, vs_p, vs_ps)) ++files_written;
                    }
                    if (vs_h) items.push_back({true, h, {vs_h, vs_h + vs_hs}});
                } else if (ps_p && ps_ps > 0) {
                    const uint64_t h = fnv1a(ps_p, ps_ps);
                    if (extracted_ps.insert(h).second) {
                        extracted_all.insert(h);
                        char fn[32];
                        std::snprintf(fn, sizeof fn, "p_%016llx.bin", static_cast<unsigned long long>(h));
                        if (write_file_if_new(out_dir / fn, ps_p, ps_ps)) ++files_written;
                    }
                    if (ps_h) items.push_back({false, h, {ps_h, ps_h + ps_hs}});
                }
            }
            for (size_t k = 0; k + 1 < items.size(); k += 2) {
                if (items[k].is_vs && !items[k + 1].is_vs) {
                    const auto key = std::make_pair(items[k].hash, items[k + 1].hash);
                    if (!pairs.count(key)) {
                        pairs.emplace(key, PairRec{items[k].hash, items[k + 1].hash, std::move(items[k].hdr),
                                                   std::move(items[k + 1].hdr)});
                    }
                }
            }
        }
    }

    // Save distinct Gfx2 header pairs for Paso 2 (capa 2c)
    {
        std::ofstream pf(out_dir / "gfx2_pairs.bin", std::ios::binary);
        const char magic[8] = {'T', 'T', 'T', '2', 'G', 'P', '0', '1'};
        const uint32_t count = static_cast<uint32_t>(pairs.size());
        const uint32_t pad = 0;
        pf.write(magic, 8);
        pf.write(reinterpret_cast<const char*>(&count), 4);
        pf.write(reinterpret_cast<const char*>(&pad), 4);
        for (const auto& [key, pr] : pairs) {
            const uint32_t vsz = static_cast<uint32_t>(pr.vs_hdr.size());
            const uint32_t psz = static_cast<uint32_t>(pr.ps_hdr.size());
            pf.write(reinterpret_cast<const char*>(&pr.vs_hash), 8);
            pf.write(reinterpret_cast<const char*>(&pr.ps_hash), 8);
            pf.write(reinterpret_cast<const char*>(&vsz), 4);
            pf.write(reinterpret_cast<const char*>(&psz), 4);
            pf.write(reinterpret_cast<const char*>(pr.vs_hdr.data()), vsz);
            pf.write(reinterpret_cast<const char*>(pr.ps_hdr.data()), psz);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double nsp3_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("NSP3: %zu entries, %zu Gfx2 files -> %zu distinct programs (%zu VS + %zu PS), %zu pairs (%.1f ms)\n",
                nsp3_entries, gfx2_files, extracted_all.size(), extracted_vs.size(), extracted_ps.size(), pairs.size(),
                nsp3_ms);
    std::fflush(stdout);

    // 2. If a manifest is given, locate any remaining program hints in Tekken.rpx
    if (!manifest_path.empty()) {
        std::vector<ProgramHint> hints;
        if (!read_manifest_hints(manifest_path, hints)) {
            std::fprintf(stderr, "error: cannot read manifest %s\n", manifest_path.string().c_str());
            return 1;
        }
        std::unordered_map<uint32_t, std::unordered_set<uint64_t>> missing_by_size;
        size_t missing_total = 0;
        for (const auto& h : hints) {
            if (!extracted_all.count(h.hash)) {
                missing_by_size[h.size].insert(h.hash);
                ++missing_total;
            }
        }
        size_t rpx_found = 0;
        if (missing_total > 0) {
            const fs::path rpx_path = game_dir / "code" / "Tekken.rpx";
            const auto secs = load_rpx_sections(rpx_path);
            auto search_pass = [&](size_t step) {
                for (const auto& sec : secs) {
                    for (auto it = missing_by_size.begin(); it != missing_by_size.end(); ) {
                        const uint32_t sz = it->first;
                        auto& want = it->second;
                        if (sz <= sec.size()) {
                            for (size_t o = 0; o + sz <= sec.size() && !want.empty(); o += step) {
                                const uint64_t h = fnv1a(sec.data() + o, sz);
                                if (want.erase(h)) {
                                    extracted_all.insert(h);
                                    ++rpx_found;
                                    char fn[32];
                                    std::snprintf(fn, sizeof fn, "p_%016llx.bin", static_cast<unsigned long long>(h));
                                    if (write_file_if_new(out_dir / fn, sec.data() + o, sz)) ++files_written;
                                }
                            }
                        }
                        if (want.empty()) it = missing_by_size.erase(it);
                        else ++it;
                    }
                }
            };
            search_pass(256);  // GX2 shader alignment (finds 5/6 immediately)
            if (!missing_by_size.empty()) search_pass(4);  // fallback for 4-byte aligned programs
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double rpx_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        std::printf("RPX:  found %zu / %zu missing manifest hints in Tekken.rpx (%.1f ms)\n", rpx_found, missing_total,
                    rpx_ms);
        if (rpx_found != missing_total) {
            std::fprintf(stderr, "warning: %zu manifest hints still not found!\n", missing_total - rpx_found);
            return 2;
        }
    }

    const auto tend = std::chrono::steady_clock::now();
    std::printf("done: %zu programs total (%zu newly written to %s) in %.2f s\n", extracted_all.size(), files_written,
                out_dir.string().c_str(), std::chrono::duration<double>(tend - t0).count());
    return 0;
}
