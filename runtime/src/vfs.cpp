#include "cafe/vfs.h"

#include "cafe/runtime.h"
#include "title/archive.h"
#include "title/hevc_movies.h"
#include "wua.h"

#include "host/file_io.h"
#include "host/switch/stats_log.h" // nx: the 10 s fs report only with TTT2_NX_STATS=1

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <functional>
#include <cerrno>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace cafe {
const char* current_thread_label(); // diagnostics.cpp (nx, build 6)
} // namespace cafe

namespace cafe::vfs {
namespace {

namespace fs = std::filesystem;

struct Source {
    std::unique_ptr<ZArchiveReader> archive; // null: host directory
    std::vector<std::string> layers;         // the game's folders in the archive, the first winning
    fs::path directory;
};

Source g_source;
fs::path g_save_root;
std::mutex g_mutex;

// Archives served with entries replaced or added (set_archive_entries), by
// the relative path without extension, lower case: the entries asked for so
// far, and the archive rebuilt with them.
std::map<std::string, std::map<uint32_t, std::shared_ptr<const title::archive::Source>>> g_overlay_entries;
std::map<std::string, std::shared_ptr<const title::archive::Rebuilt>> g_overlays;

// Recently made lazy archive entries (LRU, capped for Switch memory headroom).
constexpr uint64_t kMadeLimit = 32ull << 20;
struct Made {
    const title::archive::Source* entry = nullptr;
    std::shared_ptr<const std::vector<uint8_t>> stored;
};
std::recursive_mutex g_made_mutex; // making an entry may read another archive's made entry
std::list<Made> g_made;            // newest first

std::shared_ptr<const std::vector<uint8_t>> made_entry(const title::archive::Source& entry) {
    std::lock_guard lock(g_made_mutex);
    for (auto it = g_made.begin(); it != g_made.end(); ++it) {
        if (it->entry != &entry) continue;
        g_made.splice(g_made.begin(), g_made, it);
        return g_made.front().stored;
    }
    auto bytes = entry.make();
    if (!bytes || bytes->size() != entry.size) {
        static bool told = false;
        if (!told) std::fprintf(stderr, "ttt2: warning: an added archive entry could not be read again (a file of a character pack changed or went away?)\n");
        told = true;
        return nullptr;
    }
    auto stored = std::make_shared<const std::vector<uint8_t>>(std::move(*bytes));
    g_made.push_front(Made{&entry, stored});
    uint64_t kept = 0;
    for (auto it = g_made.begin(); it != g_made.end();) {
        kept += it->stored->size();
        it = kept > kMadeLimit && it != g_made.begin() ? g_made.erase(it) : std::next(it);
    }
    return stored;
}

struct File {
    bool archive = false;
    ZArchiveNodeHandle node = ZARCHIVE_INVALID_NODE;
    int fd = -1;
    uint64_t size = 0;
    uint64_t position = 0;
    bool readable = false;
    bool writable = false;
    bool append = false;
    // An overlaid archive's index (served from memory) or data (pieces of
    // the file opened above and of the replacements).
    std::shared_ptr<const title::archive::Rebuilt> overlay;
    bool overlay_index = false;
    std::string archive_bin; // "content/hdd/data003" for an archive's .bin (watch_entry_reads)
    std::shared_ptr<const title::hevc::StandIn> hevc; // G209: dataNNN.bin served from dataNNN.hevc
};
struct Dir {
    std::vector<DirEntry> entries;
    size_t next = 0;
};
std::unordered_map<int32_t, File> g_files;

// watch_entry_reads: the callbacks, and each archive's entries as {start,
// end, name hash} in its .bin, sorted.
std::vector<std::function<void(uint32_t)>> g_entry_readers;
// TTT2_TRACE_ENTRIES=1: every archive entry the title reads, with the time.
const bool g_trace_entries = std::getenv("TTT2_TRACE_ENTRIES") != nullptr;
const auto g_trace_start = std::chrono::steady_clock::now();
struct EntrySpan {
    uint64_t start, end;
    uint32_t hash;
};
std::map<std::string, std::vector<EntrySpan>> g_entry_spans;
std::unordered_map<int32_t, Dir> g_dirs;
int32_t g_next_handle = 1;

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// The overlay serving `relative` ("content/hdd/data003.bin"), if any;
// `index` tells the .ofs from the .bin.
std::shared_ptr<const title::archive::Rebuilt> overlay_of(const std::string& relative, bool& index) {
    if (g_overlays.empty() || relative.size() < 4) return nullptr;
    const std::string name = lower(relative);
    const std::string extension = name.substr(name.size() - 4);
    if (extension != ".ofs" && extension != ".bin") return nullptr;
    const auto it = g_overlays.find(name.substr(0, name.size() - 4));
    if (it == g_overlays.end()) return nullptr;
    index = extension == ".ofs";
    return it->second;
}

bool iequals(std::string_view a, std::string_view b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
           });
}

// "/vol/content/./a//b/../c" -> {"vol", "content", "a", "c"}
std::vector<std::string> components(std::string_view path) {
    std::vector<std::string> parts;
    size_t i = 0;
    while (i < path.size()) {
        while (i < path.size() && path[i] == '/') ++i;
        size_t j = i;
        while (j < path.size() && path[j] != '/') ++j;
        const std::string_view part = path.substr(i, j - i);
        if (part == "..") {
            if (!parts.empty()) parts.pop_back();
        } else if (!part.empty() && part != ".") {
            parts.emplace_back(part);
        }
        i = j;
    }
    return parts;
}

enum class Area { kGame, kSave, kNone };

struct Resolved {
    Area area = Area::kNone;
    std::string relative;              // inside the game source: "content/hdd/x.bin"
    std::vector<std::string> save_parts; // inside the save root
};

Resolved resolve(std::string_view path) {
    const auto parts = components(path);
    Resolved r;
    if (parts.size() < 2 || !iequals(parts[0], "vol")) return r;
    if (iequals(parts[1], "save")) {
        r.area = Area::kSave;
        r.save_parts.assign(parts.begin() + 2, parts.end());
        return r;
    }
    if (iequals(parts[1], "content") || iequals(parts[1], "code") || iequals(parts[1], "meta")) {
        r.area = Area::kGame;
        for (size_t i = 1; i < parts.size(); ++i) {
            if (!r.relative.empty()) r.relative += '/';
            std::string part = parts[i];
            if (i == 1) std::transform(part.begin(), part.end(), part.begin(), ::tolower);
            r.relative += part;
        }
    }
    return r;
}

// Finds a host path component case-insensitively; keeps `name` if none
// exists yet (for creating files).
fs::path host_resolve(const fs::path& root, const std::vector<std::string>& parts) {
    fs::path current = root;
    for (const std::string& part : parts) {
        fs::path exact = current / part;
        std::error_code ec;
        if (fs::exists(exact, ec)) {
            current = exact;
            continue;
        }
        fs::path found;
        for (const auto& entry : fs::directory_iterator(current, ec)) {
            if (iequals(entry.path().filename().string(), part)) {
                found = entry.path();
                break;
            }
        }
        current = found.empty() ? exact : found;
    }
    return current;
}

fs::path game_host_path(const std::string& relative);

// G209: content/hdd/dataNNN.hevc stands in for dataNNN.bin (H.265 movies; title/hevc_movies.h), host folders only.
// Opened once and kept (the title keeps its archives open). Called with g_mutex held.
std::map<std::string, std::shared_ptr<const title::hevc::StandIn>> g_hevc;
std::shared_ptr<const title::hevc::StandIn> hevc_stand_in(const std::string& relative) {
    if (g_source.archive) return nullptr;
    const std::string name = lower(relative);
    if (name.size() < 20 || name.compare(0, 16, "content/hdd/data") != 0 ||
        name.compare(name.size() - 4, 4, ".bin") != 0)
        return nullptr;
    if (const auto it = g_hevc.find(name); it != g_hevc.end()) return it->second;
    std::shared_ptr<const title::hevc::StandIn> s;
    if (!std::getenv("TTT2_NX_NO_HEVC")) { // [dev] TTT2_NX_NO_HEVC=1: the .bin even if a .hevc is there
        const fs::path path = game_host_path(relative.substr(0, relative.size() - 4) + ".hevc");
        host::io::Stat st;
        if (host::io::stat(path, &st) == 0) s = title::hevc::StandIn::open(path);
    }
    g_hevc[name] = s;
    return s;
}

fs::path game_host_path(const std::string& relative) {
    return host_resolve(g_source.directory, components(relative));
}

Status from_errno(int error) {
    switch (error) {
    case ENOENT: return kNotFound;
    case EISDIR: return kNotFile;
    case ENOTDIR: return kNotDir;
    case EACCES: case EPERM: case EROFS: return kPermissionError;
    case EEXIST: return kExists;
    case ENOSPC: return kStorageFull;
    case EMFILE: case ENFILE: return kMax;
    default: return kMediaError;
    }
}

Status open_host(const fs::path& path, std::string_view mode, int32_t& handle) {
    File file;
    int flags = 0;
    const bool plus = mode.find('+') != std::string_view::npos;
    switch (mode.empty() ? 'r' : mode[0]) {
    case 'r': flags = plus ? O_RDWR : O_RDONLY; file.readable = true; file.writable = plus; break;
    case 'w': flags = (plus ? O_RDWR : O_WRONLY) | O_CREAT | O_TRUNC; file.writable = true; file.readable = plus; break;
    case 'a': flags = (plus ? O_RDWR : O_WRONLY) | O_CREAT; file.writable = true; file.append = true; file.readable = plus; break;
    default: return kAccessError;
    }
    host::io::Stat st;
    if (host::io::stat(path, &st) == 0 && host::io::is_directory(st)) return kNotFile;
    file.fd = host::io::open(path, flags, 0644);
    if (file.fd < 0) return from_errno(errno);
    host::io::fstat(file.fd, &st);
    file.size = static_cast<uint64_t>(st.st_size);
    handle = g_next_handle++;
    g_files[handle] = file;
    return kOk;
}

Status stat_host(const fs::path& path, Stat& stat) {
    host::io::Stat st;
    if (host::io::stat(path, &st) != 0) return from_errno(errno);
    stat.directory = host::io::is_directory(st);
    stat.size = stat.directory ? 0 : static_cast<uint64_t>(st.st_size);
    return kOk;
}

Status list_host(const fs::path& path, Dir& dir) {
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return fs::exists(path, ec) ? kNotDir : kNotFound;
    for (const auto& entry : fs::directory_iterator(path, ec)) {
        DirEntry e;
        e.name = entry.path().filename().string();
        stat_host(entry.path(), e.stat);
        dir.entries.push_back(std::move(e));
    }
    return kOk;
}

// Opens a file of the game source for reading, without overlays.
Status open_underlying(const std::string& relative, File& file) {
    if (!g_source.archive) {
        const fs::path path = game_host_path(relative);
        host::io::Stat st;
        if (host::io::stat(path, &st) == 0 && host::io::is_directory(st)) return kNotFile;
        file.fd = host::io::open(path, O_RDONLY);
        if (file.fd < 0) return from_errno(errno);
        host::io::fstat(file.fd, &st);
        file.size = static_cast<uint64_t>(st.st_size);
        return kOk;
    }
    const ZArchiveNodeHandle node = wua::find(*g_source.archive, g_source.layers, relative);
    if (node == ZARCHIVE_INVALID_NODE) return kNotFound;
    if (!g_source.archive->IsFile(node)) return kNotFile;
    file.archive = true;
    file.node = node;
    file.size = g_source.archive->GetFileSize(node);
    return kOk;
}

uint64_t read_underlying(const File& file, uint64_t position, uint64_t size, void* buffer) {
    if (file.archive) return g_source.archive->ReadFromFile(file.node, position, size, buffer);
    uint64_t transferred = 0;
    while (transferred < size) {
        const int64_t n = host::io::pread(file.fd, static_cast<uint8_t*>(buffer) + transferred, size - transferred,
                                  position + transferred);
        if (n <= 0) break;
        transferred += static_cast<uint64_t>(n);
    }
    return transferred;
}

// The whole of a game file, or its start, without overlays.
std::optional<std::vector<uint8_t>> read_underlying(const std::string& relative, uint64_t limit) {
    File file;
    if (open_underlying(relative, file) != kOk) return std::nullopt;
    std::vector<uint8_t> data(std::min(file.size, limit));
    const uint64_t n = read_underlying(file, 0, data.size(), data.data());
    if (file.fd >= 0) host::io::close(file.fd);
    if (n != data.size()) return std::nullopt;
    return data;
}

// The entries of `archive` ("content/hdd/data003") a read of its .bin from
// `start` to `end` touches. Called with g_mutex held.
std::vector<uint32_t> entries_read(const std::string& archive, uint64_t start, uint64_t end) {
    auto it = g_entry_spans.find(archive);
    if (it == g_entry_spans.end()) {
        std::vector<EntrySpan> spans;
        std::optional<std::vector<uint8_t>> ofs;
        if (const auto overlay = g_overlays.find(archive); overlay != g_overlays.end()) {
            ofs = overlay->second->ofs;
        } else {
            ofs = read_underlying(archive + ".ofs", UINT64_MAX);
        }
        if (const auto index = ofs ? title::archive::parse_index(*ofs) : std::nullopt) {
            for (const title::archive::Entry& e : index->entries) {
                spans.push_back({title::archive::kPayload + e.offset, title::archive::kPayload + e.offset + e.size, e.hash});
            }
            std::sort(spans.begin(), spans.end(), [](const EntrySpan& a, const EntrySpan& b) { return a.start < b.start; });
        }
        it = g_entry_spans.emplace(archive, std::move(spans)).first;
    }
    std::vector<uint32_t> hashes;
    const auto& spans = it->second;
    auto span = std::upper_bound(spans.begin(), spans.end(), start, [](uint64_t at, const EntrySpan& s) { return at < s.start; });
    if (span != spans.begin()) --span;
    for (; span != spans.end() && span->start < end; ++span) {
        if (span->end > start) hashes.push_back(span->hash);
    }
    return hashes;
}

// nx (build 6, G135): TTT2_NX_FS_STATS (on unless 0). Every 10 s with reads: count, bytes and time of the reads
// that go to the underlying files (the SD), by size and by thread, and the longest. G134: Customize and the
// character select stall (frames of 100-200 ms, no thread busy, the main one waiting on a semaphore) while the
// title reads data013/data017; how long the reads take decides whether they are the wait.
struct FsThread {
    std::string name;
    uint64_t reads = 0, bytes = 0, ns = 0, max_ns = 0;
};
struct FsStats {
    std::mutex mutex;
    bool on = [] { // nx: only with [dev] TTT2_NX_STATS=1 (and TTT2_NX_FS_STATS not 0)
        if (!::cafe::host::nx::stats_log_enabled()) return false;
        const char* v = std::getenv("TTT2_NX_FS_STATS");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
    uint64_t reads = 0, bytes = 0, ns = 0, max_ns = 0, max_bytes = 0;
    uint64_t by_size[4] = {}, ns_by_size[4] = {}; // < 4 KiB, < 64 KiB, < 1 MiB, more
    uint64_t over_5ms = 0;
    std::string max_archive;
    std::vector<FsThread> threads;
    uint64_t cache_hits = 0, cache_hit_bytes = 0; // build 7: TTT2_NX_FS_CACHE
};
FsStats& fs_stats() {
    static FsStats s;
    return s;
}

void fs_stats_note(std::chrono::steady_clock::duration took, uint64_t bytes, const std::string& archive) {
    FsStats& s = fs_stats();
    if (!s.on) return;
    const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(took).count());
    const char* who = current_thread_label();
    std::lock_guard lock(s.mutex);
    ++s.reads;
    s.bytes += bytes;
    s.ns += ns;
    if (ns > 5'000'000) ++s.over_5ms;
    if (ns > s.max_ns) {
        s.max_ns = ns;
        s.max_bytes = bytes;
        s.max_archive = archive.size() > 12 ? archive.substr(12) : archive;
    }
    const int size_class = bytes < 4096 ? 0 : bytes < 65536 ? 1 : bytes < 1048576 ? 2 : 3;
    ++s.by_size[size_class];
    s.ns_by_size[size_class] += ns;
    auto it = std::find_if(s.threads.begin(), s.threads.end(), [&](const FsThread& t) { return t.name == who; });
    if (it == s.threads.end() && s.threads.size() < 16) it = s.threads.insert(s.threads.end(), FsThread{who});
    if (it != s.threads.end()) {
        ++it->reads;
        it->bytes += bytes;
        it->ns += ns;
        it->max_ns = std::max(it->max_ns, ns);
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - s.window).count();
    if (seconds < 10.0) return;
    std::fprintf(stderr,
                 "ttt2: nx: fs: last %.1f s: %llu reads, %.2f MiB, %.1f ms reading (%.1f%% of the time), longest %.2f ms "
                 "(%llu B, %s), %llu over 5 ms; by size <4K %llu (%.1f ms) <64K %llu (%.1f ms) <1M %llu (%.1f ms) "
                 ">=1M %llu (%.1f ms)\n",
                 seconds, static_cast<unsigned long long>(s.reads), s.bytes / 1048576.0, s.ns / 1e6,
                 s.ns / 1e7 / seconds, s.max_ns / 1e6, static_cast<unsigned long long>(s.max_bytes),
                 s.max_archive.empty() ? "-" : s.max_archive.c_str(), static_cast<unsigned long long>(s.over_5ms),
                 static_cast<unsigned long long>(s.by_size[0]), s.ns_by_size[0] / 1e6,
                 static_cast<unsigned long long>(s.by_size[1]), s.ns_by_size[1] / 1e6,
                 static_cast<unsigned long long>(s.by_size[2]), s.ns_by_size[2] / 1e6,
                 static_cast<unsigned long long>(s.by_size[3]), s.ns_by_size[3] / 1e6);
    for (const FsThread& t : s.threads) {
        std::fprintf(stderr, "ttt2: nx: fs:   thread %s: %llu reads, %.2f MiB, %.1f ms (longest %.2f ms)\n", t.name.c_str(),
                     static_cast<unsigned long long>(t.reads), t.bytes / 1048576.0, t.ns / 1e6, t.max_ns / 1e6);
    }
    std::fprintf(stderr, "ttt2: nx: fs:   cache (TTT2_NX_FS_CACHE): %llu reads served from memory, %.2f MiB\n",
                 static_cast<unsigned long long>(s.cache_hits), s.cache_hit_bytes / 1048576.0);
    s.cache_hits = s.cache_hit_bytes = 0;
    s.window = now;
    s.reads = s.bytes = s.ns = s.max_ns = s.max_bytes = s.over_5ms = 0;
    std::fill(std::begin(s.by_size), std::end(s.by_size), 0);
    std::fill(std::begin(s.ns_by_size), std::end(s.ns_by_size), 0);
    s.max_archive.clear();
    s.threads.clear();
}

// nx (build 7, G136): TTT2_NX_FS_CACHE=<MiB> (default 64; 0 = off). The title's data archives
// (content/hdd/data*.bin, read-only) read again from memory: in Customize each item change reads the same entries
// again (G136: 1,613 of 6,332 entry reads were repeats, some entries 30 times; a 3.5 MB one costs 55-70 ms from the
// SD). Exact reads only (archive, position, size), least recently used out first, 16 MiB per read at most.
struct FsCache {
    struct Key {
        std::string archive;
        uint64_t position = 0;
        uint64_t size = 0;
        bool operator==(const Key& o) const = default;
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            size_t h = std::hash<std::string>{}(k.archive);
            h ^= std::hash<uint64_t>{}(k.position) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint64_t>{}(k.size) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct Node {
        Key key;
        std::vector<uint8_t> data;
    };
    std::mutex mutex;
    uint64_t budget = [] {
        const char* v = std::getenv("TTT2_NX_FS_CACHE");
        return (v ? std::strtoull(v, nullptr, 10) : 128ull) << 20;
    }();
    uint64_t max_entry = [] {
        const char* v = std::getenv("TTT2_NX_FS_CACHE_MAX_ENTRY_KB");
        if (!v || !*v) return 16ull << 20; // default 16 MiB: keeps data028 (12.1 MiB) and data007 (5.4 MiB) cached
        const uint64_t kb = std::strtoull(v, nullptr, 10);
        return kb == 0 ? (16ull << 20) : (kb << 10);
    }();
    uint64_t used = 0;
    std::list<Node> lru; // MRU front, LRU back
    std::unordered_map<Key, std::list<Node>::iterator, KeyHash> index;
    bool logged = false;
};
FsCache& fs_cache() {
    static FsCache c;
    return c;
}

bool fs_cache_get(const std::string& archive, uint64_t position, uint64_t size, void* buffer) {
    FsCache& c = fs_cache();
    if (c.budget == 0 || size == 0) return false;
    {
        std::lock_guard lock(c.mutex);
        const auto it = c.index.find(FsCache::Key{archive, position, size});
        if (it == c.index.end()) return false;
        std::memcpy(buffer, it->second->data.data(), size);
        c.lru.splice(c.lru.begin(), c.lru, it->second);
    }
    FsStats& s = fs_stats();
    std::lock_guard lock(s.mutex);
    ++s.cache_hits;
    s.cache_hit_bytes += size;
    return true;
}

void fs_cache_put(const std::string& archive, uint64_t position, uint64_t size, const void* buffer) {
    FsCache& c = fs_cache();
    if (c.budget == 0 || size == 0 || size > c.max_entry || size > c.budget) return;
    std::lock_guard lock(c.mutex);
    if (!c.logged) {
        c.logged = true;
        std::fprintf(stderr, "ttt2: nx: fs: read cache on, %llu MiB (max entry %llu KiB, O(1) LRU; TTT2_NX_FS_CACHE)\n",
                     static_cast<unsigned long long>(c.budget >> 20),
                     static_cast<unsigned long long>(c.max_entry >> 10));
    }
    FsCache::Key key{archive, position, size};
    if (c.index.count(key)) return;
    while (c.used + size > c.budget && !c.lru.empty()) {
        auto last = std::prev(c.lru.end());
        c.used -= last->data.size();
        c.index.erase(last->key);
        c.lru.pop_back();
    }
    std::vector<uint8_t> data;
    try {
        data.assign(static_cast<const uint8_t*>(buffer), static_cast<const uint8_t*>(buffer) + size);
    } catch (const std::bad_alloc&) {
        return; // (no memory for it: read from the SD next time)
    }
    c.lru.push_front(FsCache::Node{key, std::move(data)});
    c.index.emplace(std::move(key), c.lru.begin());
    c.used += size;
}

} // namespace

void watch_entry_reads(std::function<void(uint32_t)> reader) {
    std::lock_guard lock(g_mutex);
    g_entry_readers.push_back(std::move(reader));
}

bool set_archive_entries(const std::string& archive, std::map<uint32_t, ArchiveEntry> added) {
    {
        std::lock_guard lock(g_mutex);
        const auto ofs = read_underlying(archive + ".ofs", UINT64_MAX);
        const auto header = read_underlying(archive + ".bin", title::archive::kPayload);
        if (!ofs || !header) return false;
        auto entries = g_overlay_entries[lower(archive)];
        for (auto& [hash, entry] : added) {
            auto source = std::make_shared<title::archive::Source>();
            if (entry.make) {
                source->size = entry.size;
                source->make = std::move(entry.make);
            } else {
                entry.stored.shrink_to_fit();
                *source = title::archive::held(std::move(entry.stored));
            }
            entries[hash] = std::move(source);
        }
        auto rebuilt = title::archive::rebuild(*ofs, *header, entries);
        if (!rebuilt) return false;
        g_overlay_entries[lower(archive)] = std::move(entries);
        g_overlays[lower(archive)] = std::make_shared<const title::archive::Rebuilt>(std::move(*rebuilt));
    }
    std::lock_guard lock(g_made_mutex);
    g_made.clear();
    return true;
}

bool set_archive_entries(const std::string& archive, const std::map<uint32_t, std::vector<uint8_t>>& stored) {
    std::map<uint32_t, ArchiveEntry> entries;
    for (const auto& [hash, data] : stored) entries[hash].stored = data;
    return set_archive_entries(archive, std::move(entries));
}

void open_game(const fs::path& source) {
    g_source = Source{};
    std::error_code ec;
    if (fs::is_directory(source, ec)) {
        g_source.directory = source;
        return;
    }
    g_source.archive.reset(ZArchiveReader::OpenFromFile(source));
    if (!g_source.archive) fatal("cannot open game archive %s", source.string().c_str());
    g_source.layers = wua::game_layers(*g_source.archive);
    if (g_source.layers.empty()) fatal("%s does not contain a title with code/Tekken.rpx", source.string().c_str());
    if (g_source.layers.size() > 1) {
        std::string order;
        for (const std::string& layer : g_source.layers) order += (order.empty() ? "" : " over ") + layer;
        std::fprintf(stderr, "ttt2: the game's files from %s\n", order.c_str());
    }
}

void set_save_root(const fs::path& root) {
    g_save_root = root;
    std::error_code ec;
    fs::create_directories(root, ec);
}

std::optional<std::vector<uint8_t>> read_whole(std::string_view path) {
    int32_t handle;
    if (open_file(path, "r", handle) != kOk) return std::nullopt;
    Stat stat;
    stat_file(handle, stat);
    std::vector<uint8_t> data(stat.size);
    uint64_t transferred = 0;
    read_file(handle, data.data(), data.size(), 0, transferred);
    close_file(handle);
    data.resize(transferred);
    return data;
}

Status open_file_impl(std::string_view path, std::string_view mode, int32_t& handle) {
    const Resolved r = resolve(path);
    if (r.area == Area::kSave) return open_host(host_resolve(g_save_root, r.save_parts), mode, handle);
    if (r.area != Area::kGame) return kNotFound;
    const bool writing = !mode.empty() && (mode[0] != 'r' || mode.find('+') != std::string_view::npos);
    bool index = false;
    if (auto overlay = overlay_of(r.relative, index)) {
        if (writing) return kPermissionError;
        File file;
        if (!index) { // the original data, read through
            const Status status = open_underlying(r.relative, file);
            if (status != kOk) return status;
        }
        file.overlay = std::move(overlay);
        file.overlay_index = index;
        file.size = index ? file.overlay->ofs.size() : file.overlay->bin_size;
        file.readable = true;
        handle = g_next_handle++;
        g_files[handle] = std::move(file);
        return kOk;
    }
    if (auto hevc = hevc_stand_in(r.relative)) {
        if (writing) return kPermissionError;
        File file;
        file.hevc = std::move(hevc);
        file.size = file.hevc->size();
        file.readable = true;
        handle = g_next_handle++;
        g_files[handle] = std::move(file);
        return kOk;
    }
    if (!g_source.archive) {
        if (writing) return kPermissionError;
        return open_host(game_host_path(r.relative), "r", handle);
    }
    const ZArchiveNodeHandle node = wua::find(*g_source.archive, g_source.layers, r.relative);
    if (node == ZARCHIVE_INVALID_NODE) return kNotFound;
    if (!g_source.archive->IsFile(node)) return kNotFile;
    if (writing) return kPermissionError;
    File file;
    file.archive = true;
    file.node = node;
    file.size = g_source.archive->GetFileSize(node);
    file.readable = true;
    handle = g_next_handle++;
    g_files[handle] = file;
    return kOk;
}

Status open_file(std::string_view path, std::string_view mode, int32_t& handle) {
    std::lock_guard lock(g_mutex);
    const Status status = open_file_impl(path, mode, handle);
    if (status == kOk && (!g_entry_readers.empty() || g_trace_entries)) {
        const Resolved r = resolve(path);
        const std::string name = lower(r.relative);
        if (r.area == Area::kGame && name.size() > 4 && name.compare(name.size() - 4, 4, ".bin") == 0 &&
            name.compare(0, 16, "content/hdd/data") == 0) {
            g_files[handle].archive_bin = name.substr(0, name.size() - 4);
        }
    }
    return status;
}

Status close_file(int32_t handle) {
    std::lock_guard lock(g_mutex);
    const auto it = g_files.find(handle);
    if (it == g_files.end()) return kFatal;
    if (it->second.fd >= 0) host::io::close(it->second.fd);
    g_files.erase(it);
    return kOk;
}

Status read_file(int32_t handle, void* buffer, uint64_t size, std::optional<uint64_t> position,
                 uint64_t& transferred) {
    File file;
    {
        std::lock_guard lock(g_mutex);
        const auto it = g_files.find(handle);
        if (it == g_files.end()) return kFatal;
        if (!it->second.readable) return kAccessError;
        if (position) it->second.position = *position;
        file = it->second;
    }
    transferred = 0;
    if (file.position < file.size) {
        const uint64_t want = std::min(size, file.size - file.position);
        if (file.hevc) {
            transferred = file.hevc->read(file.position, want, buffer);
        } else if (file.overlay && file.overlay_index) {
            std::memcpy(buffer, file.overlay->ofs.data() + file.position, want);
            transferred = want;
        } else if (file.overlay) {
            auto* out = static_cast<uint8_t*>(buffer);
            const auto& pieces = file.overlay->bin; // in the order of `at`, end to end
            auto piece = std::upper_bound(pieces.begin(), pieces.end(), file.position,
                                          [](uint64_t at, const title::archive::Piece& p) { return at < p.at; });
            if (piece != pieces.begin()) --piece;
            for (; piece != pieces.end() && transferred < want; ++piece) {
                const uint64_t at = file.position + transferred;
                if (piece->at + piece->size <= at || piece->at > at) continue;
                const uint64_t n = std::min(want - transferred, piece->at + piece->size - at);
                if (piece->entry) { // an entry's bytes, held or made now; its padding and what cannot be made: zeros
                    const auto data = piece->entry->data ? piece->entry->data : made_entry(*piece->entry);
                    const uint64_t from = at - piece->at, have = data ? data->size() : 0;
                    const uint64_t copied = from < have ? std::min(n, have - from) : 0;
                    if (copied != 0) std::memcpy(out + transferred, data->data() + from, copied);
                    std::memset(out + transferred + copied, 0, n - copied);
                } else if (read_underlying(file, piece->source + (at - piece->at), n, out + transferred) != n) {
                    break;
                }
                transferred += n;
            }
        } else if (!file.archive_bin.empty() && fs_cache_get(file.archive_bin, file.position, want, buffer)) {
            transferred = want; // build 7: TTT2_NX_FS_CACHE
        } else {
            const auto t0 = std::chrono::steady_clock::now(); // build 6: TTT2_NX_FS_STATS
            transferred = read_underlying(file, file.position, want, buffer);
            fs_stats_note(std::chrono::steady_clock::now() - t0, transferred, file.archive_bin);
            if (!file.archive_bin.empty() && transferred == want) fs_cache_put(file.archive_bin, file.position, want, buffer);
        }
    }
    std::vector<std::function<void(uint32_t)>> readers;
    std::vector<uint32_t> read_entries;
    {
        std::lock_guard lock(g_mutex);
        const auto it = g_files.find(handle);
        if (it != g_files.end()) it->second.position = file.position + transferred;
        if ((!g_entry_readers.empty() || g_trace_entries) && !file.archive_bin.empty() && transferred != 0) {
            readers = g_entry_readers;
            read_entries = entries_read(file.archive_bin, file.position, file.position + transferred);
        }
    }
    for (uint32_t hash : read_entries) {
        if (g_trace_entries) {
            const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_trace_start).count();
            std::fprintf(stderr, "entry: %8.3f %s %08x\n", t, file.archive_bin.c_str() + 12, hash);
        }
        for (const auto& reader : readers) reader(hash);
    }
    return kOk;
}

Status write_file(int32_t handle, const void* buffer, uint64_t size, std::optional<uint64_t> position,
                  uint64_t& transferred) {
    std::lock_guard lock(g_mutex);
    const auto it = g_files.find(handle);
    if (it == g_files.end()) return kFatal;
    File& file = it->second;
    if (!file.writable || file.fd < 0) return kAccessError;
    if (position) file.position = *position;
    if (file.append) file.position = file.size;
    transferred = 0;
    while (transferred < size) {
        const int64_t n = host::io::pwrite(file.fd, static_cast<const uint8_t*>(buffer) + transferred,
                                   size - transferred, file.position + transferred);
        if (n < 0) return from_errno(errno);
        if (n == 0) return kMediaError;
        transferred += static_cast<uint64_t>(n);
    }
    file.position += transferred;
    file.size = std::max(file.size, file.position);
    return kOk;
}

Status seek_file(int32_t handle, uint64_t position) {
    std::lock_guard lock(g_mutex);
    const auto it = g_files.find(handle);
    if (it == g_files.end()) return kFatal;
    it->second.position = position;
    return kOk;
}

Status tell_file(int32_t handle, uint64_t& position) {
    std::lock_guard lock(g_mutex);
    const auto it = g_files.find(handle);
    if (it == g_files.end()) return kFatal;
    position = it->second.position;
    return kOk;
}

Status stat_file(int32_t handle, Stat& stat) {
    std::lock_guard lock(g_mutex);
    const auto it = g_files.find(handle);
    if (it == g_files.end()) return kFatal;
    stat.directory = false;
    stat.size = it->second.size;
    return kOk;
}

Status flush_file(int32_t handle) {
    std::lock_guard lock(g_mutex);
    const auto it = g_files.find(handle);
    if (it == g_files.end()) return kFatal;
    if (it->second.fd >= 0) host::io::flush(it->second.fd);
    return kOk;
}

Status stat_path(std::string_view path, Stat& stat) {
    std::lock_guard lock(g_mutex);
    const Resolved r = resolve(path);
    if (r.area == Area::kSave) return stat_host(host_resolve(g_save_root, r.save_parts), stat);
    if (r.area != Area::kGame) return kNotFound;
    bool index = false;
    if (const auto overlay = overlay_of(r.relative, index)) {
        stat.directory = false;
        stat.size = index ? overlay->ofs.size() : overlay->bin_size;
        return kOk;
    }
    if (const auto hevc = hevc_stand_in(r.relative)) {
        stat.directory = false;
        stat.size = hevc->size();
        return kOk;
    }
    if (!g_source.archive) return stat_host(game_host_path(r.relative), stat);
    const ZArchiveNodeHandle node = wua::find(*g_source.archive, g_source.layers, r.relative);
    if (node == ZARCHIVE_INVALID_NODE) return kNotFound;
    stat.directory = g_source.archive->IsDirectory(node);
    stat.size = stat.directory ? 0 : g_source.archive->GetFileSize(node);
    return kOk;
}

Status make_dir(std::string_view path) {
    std::lock_guard lock(g_mutex);
    const Resolved r = resolve(path);
    if (r.area != Area::kSave) return kPermissionError;
    const fs::path host = host_resolve(g_save_root, r.save_parts);
    std::error_code ec;
    if (fs::exists(host, ec)) return kExists;
    if (!fs::create_directory(host, ec)) return from_errno(ec.value());
    return kOk;
}

Status open_dir(std::string_view path, int32_t& handle) {
    std::lock_guard lock(g_mutex);
    const Resolved r = resolve(path);
    Dir dir;
    Status status = kNotFound;
    if (r.area == Area::kSave) {
        status = list_host(host_resolve(g_save_root, r.save_parts), dir);
    } else if (r.area == Area::kGame && !g_source.archive) {
        status = list_host(game_host_path(r.relative), dir);
    } else if (r.area == Area::kGame) {
        const ZArchiveNodeHandle node = wua::find(*g_source.archive, g_source.layers, r.relative);
        std::vector<wua::Entry> entries;
        if (node == ZARCHIVE_INVALID_NODE) {
            status = kNotFound;
        } else if (!g_source.archive->IsDirectory(node)) {
            status = kNotDir;
        } else {
            wua::list(*g_source.archive, g_source.layers, r.relative, entries);
            for (wua::Entry& entry : entries) {
                DirEntry e;
                e.name = std::move(entry.name);
                e.stat.directory = entry.directory;
                e.stat.size = entry.size;
                dir.entries.push_back(std::move(e));
            }
            status = kOk;
        }
    }
    if (status != kOk) return status;
    for (DirEntry& e : dir.entries) {
        bool index = false;
        if (r.area != Area::kGame || e.stat.directory) continue;
        if (const auto overlay = overlay_of(r.relative + "/" + e.name, index)) {
            e.stat.size = index ? overlay->ofs.size() : overlay->bin_size;
        }
    }
    if (r.area == Area::kGame && !g_source.archive) {
        // G211: a dataNNN.hevc is listed as the dataNNN.bin it stands in for (so the .bin can be left off the SD)
        std::vector<DirEntry> listed;
        listed.reserve(dir.entries.size());
        for (DirEntry& e : dir.entries) {
            const std::string name = lower(e.name);
            if (!e.stat.directory && name.size() > 5 && name.compare(name.size() - 5, 5, ".hevc") == 0) {
                const std::string bin = name.substr(0, name.size() - 5) + ".bin";
                bool has_bin = false;
                for (const DirEntry& o : dir.entries) has_bin = has_bin || lower(o.name) == bin;
                if (has_bin) continue; // the .bin entry is the one listed
                const std::string stem = e.name.substr(0, e.name.size() - 5);
                if (const auto hevc = hevc_stand_in(r.relative + "/" + stem + ".bin")) {
                    e.name = stem + ".bin";
                    e.stat.size = hevc->size();
                }
            } else if (!e.stat.directory && name.size() > 4 && name.compare(name.size() - 4, 4, ".bin") == 0) {
                if (const auto hevc = hevc_stand_in(r.relative + "/" + e.name)) e.stat.size = hevc->size();
            }
            listed.push_back(std::move(e));
        }
        dir.entries = std::move(listed);
    }
    handle = g_next_handle++;
    g_dirs[handle] = std::move(dir);
    return kOk;
}

Status read_dir(int32_t handle, DirEntry& entry) {
    std::lock_guard lock(g_mutex);
    const auto it = g_dirs.find(handle);
    if (it == g_dirs.end()) return kFatal;
    if (it->second.next >= it->second.entries.size()) return kEnd;
    entry = it->second.entries[it->second.next++];
    return kOk;
}

Status close_dir(int32_t handle) {
    std::lock_guard lock(g_mutex);
    return g_dirs.erase(handle) ? kOk : kFatal;
}

} // namespace cafe::vfs
