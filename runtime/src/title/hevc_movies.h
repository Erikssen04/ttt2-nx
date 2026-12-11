#pragma once

// G209: the title's movies with H.265 pictures (nx/docs/DISENO-VIDEO-H265.md).
//
// content/hdd/dataNNN.hevc stands in for dataNNN.bin (made on the player's PC by nx/tools/video/usm_hevc_pack.py from
// their own game files; nothing of the game is shipped). The title reads dataNNN.bin as it was: the same size, every
// archive, USM, audio and MPEG-1 header byte as it was, but each picture's slice data is a 10-byte tag and zeros.
// The movie decoder's hook (title/video_hevc.cpp) finds the tag and writes the H.265 picture it names in place of
// the MPEG-1 one. Timing, audio and the title's player are untouched.
//
// The file, little-endian:
//   header, 64 bytes:  "TTT2HV01", u32 version (1), u32 segment count, u64 size of dataNNN.bin, u64 offset of the
//                      segments, u32 movie count, u32 0, u64 offset of the movies, u64 0, u64 0
//   segments, 24 bytes each, in order, back to back from 0 to the .bin's size: u64 offset in the .bin, u64 length,
//                      u64 source (offset of the bytes in this file; ~0: zeros)
//   movies, 48 bytes each: u32 id, u32 width, u32 height, u32 frame count, u32 frame rate x 1000, u32 0,
//                      u64 offset of its frame table, u64 0, u64 0
//   frame table:       frame count x 16 bytes: u64 offset in this file, u32 size, u32 flags (1: keyframe with the
//                      parameter sets, decoding may start there); frames in display order, Annex B, no B-frames
//
// The tag (no zero byte, so it never makes an MPEG start code 00 00 01): 0xD4 0x32 0xC3, a 21-bit field in 3 bytes
// (the movie id in bits 0-15, the picture's MPEG-1 coding type in bits 16-17: 1 I, 2 P, 3 B) and the display index
// in 3 bytes (7 bits each, high bit set, most significant first), 0x80 | (sum of those 6 & 0x7F).

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace cafe::title::hevc {

constexpr uint32_t kTagBytes = 10;
constexpr uint8_t kTagMagic[3] = {0xD4, 0x32, 0xC3};

struct Frame {
    uint64_t offset = 0;
    uint32_t size = 0;
    bool keyframe = false;
};

struct Movie {
    uint32_t id = 0;
    uint32_t width = 0, height = 0, fps_milli = 0;
    std::vector<Frame> frames;
    std::string path; // the .hevc file, for the decoder's own reads
};

// A dataNNN.hevc opened: reads give dataNNN.bin's bytes as the title should see them.
class StandIn {
  public:
    static std::shared_ptr<StandIn> open(const std::filesystem::path& path);
    ~StandIn();
    uint64_t size() const { return size_; }
    uint64_t read(uint64_t position, uint64_t length, void* buffer) const;

  private:
    struct Segment {
        uint64_t at, length, source;
    };
    int fd_ = -1;
    uint64_t size_ = 0;
    std::vector<Segment> segments_;
};

// Decodes a tag at `p` (kTagBytes): false if it is not one. `movie` gets the whole 21-bit field.
bool parse_tag(const uint8_t* p, uint32_t& movie, uint32_t& index);

// The movie whose tags carry `id` (registered when its .hevc was opened); null when none.
std::shared_ptr<const Movie> find_movie(uint32_t id);

// Reads frame `index` of `movie` into `out`.
bool read_frame(const Movie& movie, uint32_t index, std::vector<uint8_t>& out);

// G214b: reads a movie's frames with one descriptor kept open while the reader lives (one per player), instead of
// read_frame's open and close per frame. [dev] TTT2_NX_VIDEO_KEEP_FD=0 goes back to read_frame.
class FrameReader {
  public:
    FrameReader() = default;
    FrameReader(FrameReader&& other) noexcept : fd_(other.fd_), path_(std::move(other.path_)) { other.fd_ = -1; }
    FrameReader& operator=(FrameReader&& other) noexcept;
    FrameReader(const FrameReader&) = delete;
    FrameReader& operator=(const FrameReader&) = delete;
    ~FrameReader() { close(); }
    bool read(const Movie& movie, uint32_t index, std::vector<uint8_t>& out);
    void close();

  private:
    int fd_ = -1;
    std::string path_;
};

} // namespace cafe::title::hevc
