// G209: dataNNN.hevc stand-ins for the movie archives (hevc_movies.h).

#include "title/hevc_movies.h"

#include "host/file_io.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

namespace cafe::title::hevc {

namespace {

uint32_t le32(const uint8_t* p) { return p[0] | p[1] << 8 | p[2] << 16 | static_cast<uint32_t>(p[3]) << 24; }
uint64_t le64(const uint8_t* p) { return le32(p) | static_cast<uint64_t>(le32(p + 4)) << 32; }

bool pread_all(int fd, void* buffer, uint64_t size, uint64_t at) {
    uint64_t done = 0;
    while (done < size) {
        const int64_t n = host::io::pread(fd, static_cast<uint8_t*>(buffer) + done, size - done, at + done);
        if (n <= 0) return false;
        done += static_cast<uint64_t>(n);
    }
    return true;
}

std::mutex g_mutex;
std::map<uint32_t, std::shared_ptr<const Movie>> g_movies;

} // namespace

std::shared_ptr<StandIn> StandIn::open(const std::filesystem::path& path) {
    const int fd = host::io::open(path, O_RDONLY);
    if (fd < 0) return nullptr;
    auto s = std::shared_ptr<StandIn>(new StandIn());
    s->fd_ = fd;
    uint8_t h[64];
    if (!pread_all(fd, h, sizeof h, 0) || std::memcmp(h, "TTT2HV01", 8) != 0 || le32(h + 8) != 1) {
        std::fprintf(stderr, "ttt2: video: %s is not a TTT2HV01 stand-in: ignored\n", path.string().c_str());
        return nullptr;
    }
    const uint32_t segments = le32(h + 12), movies = le32(h + 32);
    s->size_ = le64(h + 16);
    std::vector<uint8_t> raw(size_t{segments} * 24);
    if (!pread_all(fd, raw.data(), raw.size(), le64(h + 24))) return nullptr;
    uint64_t expect = 0;
    for (uint32_t i = 0; i < segments; ++i) {
        const uint8_t* p = &raw[size_t{i} * 24];
        Segment seg{le64(p), le64(p + 8), le64(p + 16)};
        if (seg.at != expect) {
            std::fprintf(stderr, "ttt2: video: %s: segment %u at %llu, expected %llu: ignored\n",
                         path.string().c_str(), i, static_cast<unsigned long long>(seg.at),
                         static_cast<unsigned long long>(expect));
            return nullptr;
        }
        expect += seg.length;
        s->segments_.push_back(seg);
    }
    if (expect != s->size_) return nullptr;
    std::vector<uint8_t> mraw(size_t{movies} * 48);
    if (!pread_all(fd, mraw.data(), mraw.size(), le64(h + 40))) return nullptr;
    size_t frames_total = 0;
    for (uint32_t i = 0; i < movies; ++i) {
        const uint8_t* p = &mraw[size_t{i} * 48];
        auto m = std::make_shared<Movie>();
        m->id = le32(p);
        m->width = le32(p + 4);
        m->height = le32(p + 8);
        const uint32_t frames = le32(p + 12);
        m->fps_milli = le32(p + 16);
        m->path = path.string();
        std::vector<uint8_t> t(size_t{frames} * 16);
        if (!pread_all(fd, t.data(), t.size(), le64(p + 24))) return nullptr;
        for (uint32_t k = 0; k < frames; ++k)
            m->frames.push_back({le64(&t[size_t{k} * 16]), le32(&t[size_t{k} * 16 + 8]),
                                 (le32(&t[size_t{k} * 16 + 12]) & 1) != 0});
        frames_total += frames;
        std::lock_guard lock(g_mutex);
        g_movies[m->id] = std::move(m);
    }
    std::fprintf(stderr, "ttt2: video: G209: %s stands in for its .bin (%llu B, %u segments, %u movies, %zu H.265 "
                 "frames)\n", path.filename().string().c_str(), static_cast<unsigned long long>(s->size_), segments,
                 movies, frames_total);
    return s;
}

StandIn::~StandIn() {
    if (fd_ >= 0) host::io::close(fd_);
}

uint64_t StandIn::read(uint64_t position, uint64_t length, void* buffer) const {
    if (position >= size_) return 0;
    length = std::min(length, size_ - position);
    auto* out = static_cast<uint8_t*>(buffer);
    auto it = std::upper_bound(segments_.begin(), segments_.end(), position,
                               [](uint64_t pos, const Segment& s) { return pos < s.at; });
    if (it == segments_.begin()) return 0;
    --it;
    uint64_t done = 0;
    for (; it != segments_.end() && done < length; ++it) {
        const uint64_t at = position + done, skip = at - it->at;
        const uint64_t n = std::min(length - done, it->length - skip);
        if (it->source == ~uint64_t{0}) {
            std::memset(out + done, 0, n);
        } else if (!pread_all(fd_, out + done, n, it->source + skip)) {
            break;
        }
        done += n;
    }
    return done;
}

bool parse_tag(const uint8_t* p, uint32_t& movie, uint32_t& index) {
    if (p[0] != kTagMagic[0] || p[1] != kTagMagic[1] || p[2] != kTagMagic[2]) return false;
    uint32_t sum = 0;
    movie = index = 0;
    for (int i = 0; i < 6; ++i) {
        if ((p[3 + i] & 0x80) == 0) return false;
        sum += p[3 + i];
        (i < 3 ? movie : index) = (i < 3 ? movie : index) << 7 | (p[3 + i] & 0x7F);
    }
    return p[9] == (0x80 | (sum & 0x7F));
}

std::shared_ptr<const Movie> find_movie(uint32_t id) {
    std::lock_guard lock(g_mutex);
    const auto it = g_movies.find(id);
    return it == g_movies.end() ? nullptr : it->second;
}

bool read_frame(const Movie& movie, uint32_t index, std::vector<uint8_t>& out) {
    if (index >= movie.frames.size()) return false;
    const Frame& f = movie.frames[index];
    // One descriptor per call: frames are read by the decoder thread only, a few per picture shown.
    const int fd = host::io::open(movie.path, O_RDONLY);
    if (fd < 0) return false;
    out.resize(f.size);
    const bool ok = pread_all(fd, out.data(), f.size, f.offset);
    host::io::close(fd);
    return ok;
}

namespace {
bool keep_fd() {
    static const bool on = [] {
        const char* v = std::getenv("TTT2_NX_VIDEO_KEEP_FD");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}
} // namespace

FrameReader& FrameReader::operator=(FrameReader&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        path_ = std::move(other.path_);
        other.fd_ = -1;
    }
    return *this;
}

void FrameReader::close() {
    if (fd_ >= 0) host::io::close(fd_);
    fd_ = -1;
    path_.clear();
}

bool FrameReader::read(const Movie& movie, uint32_t index, std::vector<uint8_t>& out) {
    if (!keep_fd()) return read_frame(movie, index, out);
    if (index >= movie.frames.size()) return false;
    if (fd_ < 0 || path_ != movie.path) {
        close();
        fd_ = host::io::open(movie.path, O_RDONLY);
        if (fd_ < 0) return false;
        path_ = movie.path;
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr, "ttt2: video: G214b: frames read with the .hevc kept open (TTT2_NX_VIDEO_KEEP_FD)\n");
        }
    }
    const Frame& f = movie.frames[index];
    out.resize(f.size);
    if (pread_all(fd_, out.data(), f.size, f.offset)) return true;
    close(); // the next read reopens it
    return false;
}

} // namespace cafe::title::hevc
