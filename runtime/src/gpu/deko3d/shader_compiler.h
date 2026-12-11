#pragma once
// G204 (nx): the safety net for shaders.dkc. A shader the PC builder did not compile is compiled on the console with
// uam (nx/third_party/uam/src, the same compiler and patches as the builder). The DKSH is kept on the SD
// (shaders-local/) and loaded with shaders.dkc at the next start, so each shader is compiled once.
//
// G207: by default in the background (as Cemu): the draws that need it are skipped until it is ready, the game does not
// stop. [dev] TTT2_NX_SHADER_WAIT=1 brings back G204's wait (the draw waits: a pause, but drawn from the first frame).
//
// uam needs an 8 MiB stack (Mesa recurses deeply) and one thread (G178d: three threads were slower than one), so it
// runs on its own libnx thread, made at start-up (S3-X: no thread is made while the game runs).
#include <cstdint>
#include <string>
#include <vector>

namespace cafe::gpu::deko_compiler {

// At start-up. False when the net is off ([dev] TTT2_NX_SHADER_COMPILE=0) or the thread could not be made.
bool start();
bool running();
// G207: true when missing shaders are compiled in the background (the default), false when the draw waits for them.
bool background();

// Compiles one stage of the translator's GLSL to a whole DKSH file, waiting for it (any thread but the compiler's).
// False (and `log` says why) when uam rejects it or the net is not running.
bool compile(bool vertex, const std::string& glsl, std::vector<uint8_t>& dksh, std::string& log, double& ms);

// G207: the background jobs. submit() queues one and returns at once (false if the net is not running); take_done()
// hands over the finished ones, in the order they finished (the renderer's thread, once per frame or so).
struct Done {
    uint64_t key = 0; // the GLSL key the DKSH is for
    bool vertex = false;
    bool ok = false;
    std::vector<uint8_t> dksh;
    std::string log;
    size_t glsl_bytes = 0;
    double ms = 0;
};
bool submit(uint64_t key, bool vertex, std::string glsl);
void take_done(std::vector<Done>& out);

} // namespace cafe::gpu::deko_compiler
