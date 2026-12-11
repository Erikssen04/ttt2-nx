// cafe-shader: works on shaders dumped with TTT2_DUMP_SHADERS.
//
//   cafe-shader disasm FILE...           disassemble shader binaries
//   cafe-shader check DIRECTORY          decode every shader in a dump directory
//   cafe-shader translate DIRECTORY [OUT]
//                                        translate and compile the shaders of
//                                        every dumped draw; OUT receives the GLSL
//   cafe-shader translate --dialect=deko DIRECTORY OUT
//                                        nx: the deko3d dialect (Switch), GLSL
//                                        only (uam compiles it; nx/tools/deko_shaders.sh)
//   cafe-shader build OUT SOURCE...      nx (G172, B1 + A2): from the console's shaderrec/ records
//                                        (latte/shader_cache.h) and/or TTT2_DUMP_SHADERS dumps, the
//                                        GLSL the console would look up (OUT/glsl-raw/<vs|ps>_<key>.glsl)
//                                        and the whole S2-T translation cache (OUT/shadercache.bin);
//                                        nx/tools/user_shaders.sh compiles and packs the rest
//
// Built with CAFE_SHADER_NO_SHADERC (nx/tools/deko_shaders.sh, in Docker), only
// the deko dialect is available and nothing is compiled.

#include "latte/program.h"
#include "latte/shader_abi.h"
#include "latte/shader_cache.h"
#include "latte/translate.h"

#ifndef CAFE_SHADER_NO_SHADERC
#include <shaderc/shaderc.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

bool read_words(const std::filesystem::path& path, std::vector<uint32_t>& words) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    words.assign(bytes.size() / 4, 0);
    std::memcpy(words.data(), bytes.data(), words.size() * 4); // little-endian, as the GPU reads it
    return true;
}

int disasm(int argc, char** argv) {
    int status = 0;
    for (int i = 0; i < argc; ++i) {
        std::vector<uint32_t> words;
        if (!read_words(argv[i], words)) {
            std::fprintf(stderr, "%s: cannot read\n", argv[i]);
            status = 1;
            continue;
        }
        cafe::latte::Program program;
        std::string error;
        std::printf("; %s (%zu bytes)\n", argv[i], words.size() * 4);
        if (!cafe::latte::decode(words, program, error)) {
            std::printf("; decode error: %s\n", error.c_str());
            status = 1;
            continue;
        }
        std::fputs(cafe::latte::disassemble(program).c_str(), stdout);
    }
    return status;
}

int check(const char* directory) {
    std::map<std::string, int> opcodes;
    int shaders = 0, failures = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.path().extension() != ".bin") continue;
        std::vector<uint32_t> words;
        read_words(entry.path(), words);
        cafe::latte::Program program;
        std::string error;
        ++shaders;
        if (!cafe::latte::decode(words, program, error)) {
            std::printf("%s: %s\n", entry.path().filename().c_str(), error.c_str());
            ++failures;
            continue;
        }
        for (const auto& cf : program.cf) {
            if (cf.kind == cafe::latte::CfInstruction::kNormal) ++opcodes[std::string("CF ") + cafe::latte::isa::cf_name(cf.inst)];
            if (cf.kind == cafe::latte::CfInstruction::kExport) ++opcodes[std::string("CF ") + cafe::latte::isa::cf_export_name(cf.inst)];
            if (cf.kind == cafe::latte::CfInstruction::kAlu) ++opcodes[std::string("CF ") + cafe::latte::isa::cf_alu_name(cf.inst)];
        }
        for (const auto& clause : program.alu_clauses) {
            for (const auto& group : clause) {
                for (const auto& in : group.instructions) ++opcodes[std::string(in.op3 ? "OP3 " : "OP2 ") + in.info->name];
            }
        }
        for (const auto& clause : program.tex_clauses) {
            for (const auto& t : clause) {
                const char* name = cafe::latte::isa::tex::name(t.inst);
                ++opcodes[std::string("TEX ") + (name ? name : "?")];
            }
        }
        for (const auto& clause : program.vtx_clauses) {
            for (const auto& v : clause) ++opcodes[v.inst == 1 ? "VTX SEMANTIC" : "VTX FETCH"];
        }
    }
    std::printf("%d shaders, %d failed to decode\n", shaders, failures);
    for (const auto& [name, count] : opcodes) std::printf("%8d  %s\n", count, name.c_str());
    return failures == 0 ? 0 : 1;
}

#ifndef CAFE_SHADER_NO_SHADERC
// Compiles GLSL to SPIR-V; returns the error text, empty on success.
std::string compile(shaderc_compiler_t compiler, const std::string& glsl, bool vertex, const char* name) {
    shaderc_compile_options_t options = shaderc_compile_options_initialize();
    shaderc_compile_options_set_target_env(options, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    shaderc_compile_options_set_optimization_level(options, shaderc_optimization_level_performance);
    shaderc_compilation_result_t result =
        shaderc_compile_into_spv(compiler, glsl.data(), glsl.size(),
                                 vertex ? shaderc_vertex_shader : shaderc_fragment_shader, name, "main", options);
    std::string error;
    if (shaderc_result_get_compilation_status(result) != shaderc_compilation_status_success) {
        error = shaderc_result_get_error_message(result);
    }
    shaderc_result_release(result);
    shaderc_compile_options_release(options);
    return error;
}
#endif

int translate_all(const std::filesystem::path& directory, const char* out_dir, bool deko, bool ubo = false) {
#ifndef CAFE_SHADER_NO_SHADERC
    shaderc_compiler_t compiler = deko ? nullptr : shaderc_compiler_initialize();
#endif
    std::map<std::string, int> errors;
    int draws = 0, failures = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() != ".regs") continue;
        // draw_<vs>_<ps>_<fs>.regs
        const std::string vs = name.substr(5, 16), ps = name.substr(22, 16), fs = name.substr(39, 16);
        std::vector<uint32_t> regs_file;
        read_words(entry.path(), regs_file);
        std::vector<uint32_t> regs(0x10000, 0);
        if (regs_file.size() == regs.size()) regs = regs_file;
        else std::copy(regs_file.begin(), regs_file.end(), regs.begin() + 0x28000 / 4);
        cafe::latte::Program programs[3];
        bool ok = true;
        const std::string files[3] = {"vs_" + vs, "ps_" + ps, "fs_" + fs};
        for (int i = 0; i < 3; ++i) {
            std::vector<uint32_t> words;
            std::string error;
            if (!read_words(directory / (files[i] + ".bin"), words) || !cafe::latte::decode(words, programs[i], error)) {
                ok = i == 2 && fs == "0000000000000000"; // no fetch shader
                if (!ok) std::printf("%s: cannot decode %s %s\n", name.c_str(), files[i].c_str(), error.c_str());
            }
        }
        if (!ok) continue;
        ++draws;
        for (int stage = 0; stage < 2; ++stage) {
            cafe::latte::ShaderEnvironment env;
            cafe::latte::build_environment(regs.data(), stage == 0 ? cafe::latte::Stage::kVertex : cafe::latte::Stage::kPixel, env);
            cafe::latte::TranslatedShader shader;
            std::string error;
            const bool translated = cafe::latte::translate(programs[stage], stage == 0 ? &programs[2] : nullptr, env, shader, error,
                                                          ubo ? cafe::latte::Dialect::kDekoUbo : deko ? cafe::latte::Dialect::kDeko : cafe::latte::Dialect::kVulkan);
            const std::string label = files[stage] + " (" + name + ")";
            if (out_dir && deko && translated) {
                // One file per distinct shader, named by its shaders.dkc key: <vs|ps>_<key>.glsl, the GLSL exactly
                // as translated (the key is computed over it), for uam.
                char file[64];
                std::snprintf(file, sizeof file, "%s_%016llx.glsl", stage == 0 ? "vs" : "ps",
                              static_cast<unsigned long long>(cafe::latte::abi::deko::glsl_key(shader.glsl.data(), shader.glsl.size())));
                std::ofstream(std::filesystem::path(out_dir) / file, std::ios::binary) << shader.glsl;
            } else if (out_dir) {
                // (What the renderer predicts of the vertex shader's reads and
                // writes, as a comment before the GLSL.)
                std::string info;
                for (int n = 0; n < 16 && stage == 0; ++n) {
                    if (shader.vb_extent[n] == UINT32_MAX) info += " vb" + std::to_string(n) + ":any";
                    else if (shader.vb_extent[n]) info += " vb" + std::to_string(n) + ":" + std::to_string(shader.vb_extent[n]);
                }
                if (env.stream_out_mask) {
                    char so[64];
                    std::snprintf(so, sizeof(so), " stream-out 0x%X complete 0x%X", env.stream_out_mask,
                                  shader.stream_out_complete);
                    info += so;
                }
                std::ofstream(std::filesystem::path(out_dir) / (files[stage] + "_" + name.substr(5, 50) + ".glsl"))
                    << (info.empty() ? "" : "//" + info + "\n") << shader.glsl;
            }
            if (!translated) {
                std::printf("%s: translate: %s\n", label.c_str(), error.c_str());
                ++errors["translate: " + error];
                ++failures;
                continue;
            }
#ifndef CAFE_SHADER_NO_SHADERC
            if (deko) continue; // (uam compiles the deko dialect)
            const std::string compile_error = compile(compiler, shader.glsl, stage == 0, label.c_str());
            if (!compile_error.empty()) {
                std::printf("%s: compile:\n%s\n", label.c_str(), compile_error.c_str());
                ++errors["compile"];
                ++failures;
            }
#endif
        }
    }
#ifndef CAFE_SHADER_NO_SHADERC
    if (compiler) shaderc_compiler_release(compiler);
#endif
    std::printf("%d draws, %d shader failures\n", draws, failures);
    for (const auto& [message, count] : errors) std::printf("%6d  %s\n", count, message.c_str());
    return failures == 0 ? 0 : 1;
}

// nx (G172, B1 + A2): `build`. Each shader the console met (a record, or a dumped draw's two stages) is translated as
// the deko3d renderer does (DkRenderer::shader_translate: the uniform-buffer dialect, whose text is the storage-buffer
// one when it reads no bank 0-13) and gives the GLSL the console looks up in shaders.dkc and the S2-T entry under the
// reduced key the console computes (latte::masked_environment_key), so the console never translates them.
struct BuildInput {
    cafe::latte::Stage stage;
    std::vector<uint32_t> program, fetch; // fetch empty when none
    uint64_t program_hash, fetch_hash;
    cafe::latte::ShaderEnvironment env;
    uint32_t recorded_mask; // the console's texture mask (records), UINT32_MAX unknown (dumps)
    std::string from;
};

struct BuildState {
    std::filesystem::path glsl_dir;
    std::unordered_map<uint64_t, cafe::latte::cache::PersistEntry> entries; // by reduced key
    std::map<std::string, int> errors;
    int inputs = 0, translated = 0, failed = 0, new_glsl = 0, duplicates = 0, conflicts = 0, mask_differs = 0;
    // G177: the environments behind each (pair, GLSL), to tell which fields split one translation into several keys.
    struct KeyedEnv {
        uint64_t mkey;
        uint32_t texture_mask;
        cafe::latte::ShaderEnvironment env;
    };
    std::map<std::pair<uint64_t, uint64_t>, std::vector<KeyedEnv>> by_output;
};

// G177: the fields of two environments (as masked_environment_key sees them: textures outside the mask cleared) that
// differ. vs_out_semantic is compared as given, so a difference there may or may not reach the key (it goes in as links).
void env_diff(const cafe::latte::ShaderEnvironment& a0, uint32_t ma, const cafe::latte::ShaderEnvironment& b0, uint32_t mb,
              std::map<std::string, int>& fields) {
    using Env = cafe::latte::ShaderEnvironment;
    Env a = a0, b = b0;
    for (uint32_t s = 0; s < 18; ++s) {
        if (!(ma & (1u << s))) a.textures[s] = Env::Texture{};
        if (!(mb & (1u << s))) b.textures[s] = Env::Texture{};
    }
    const auto diff = [&](const char* name, const void* x, const void* y, size_t n) {
        if (std::memcmp(x, y, n) != 0) ++fields[name];
    };
#define ENV_DIFF(field) diff(#field, &a.field, &b.field, sizeof a.field)
    if (ma != mb) ++fields["texture_mask"];
    ENV_DIFF(stage);
    ENV_DIFF(uniform_registers);
    for (int s = 0; s < 18; ++s) {
        if (a.textures[s].dim != b.textures[s].dim) ++fields["textures[].dim"];
        if (a.textures[s].kind != b.textures[s].kind) ++fields["textures[].kind"];
    }
    ENV_DIFF(vtx_semantic);
    ENV_DIFF(vs_out_semantic);
    for (int q = 0; q < 32; ++q)
        if (a.vs_out_semantic[q] != b.vs_out_semantic[q]) ++fields[std::string(a.stage == cafe::latte::Stage::kVertex ? "vs" : "ps") + " vs_out_semantic[" + std::to_string(q) + "]"];
    ENV_DIFF(clip_space_dx);
    ENV_DIFF(point_size_export);
    ENV_DIFF(stream_out_mask);
    ENV_DIFF(stream_out_stride);
    ENV_DIFF(ps_input_count);
    const int n = std::min<int>(32, std::max(a.ps_input_count, b.ps_input_count));
    for (int k = 0; k < n; ++k) {
        const auto &x = a.ps_inputs[k], &y = b.ps_inputs[k];
        if (x.semantic != y.semantic) ++fields["ps_inputs[].semantic"];
        if (x.default_value != y.default_value) ++fields["ps_inputs[].default_value"];
        if (x.flat != y.flat) ++fields["ps_inputs[].flat"];
        if (x.linear != y.linear) ++fields["ps_inputs[].linear"];
        if (x.centroid != y.centroid) ++fields["ps_inputs[].centroid"];
        if (x.point_sprite != y.point_sprite) ++fields["ps_inputs[].point_sprite"];
    }
    ENV_DIFF(ps_position_input);
    ENV_DIFF(ps_param_gen_gpr);
    ENV_DIFF(point_sprite_override);
    ENV_DIFF(point_sprite_top_1);
    ENV_DIFF(ps_front_face);
    ENV_DIFF(ps_front_face_all_bits);
    ENV_DIFF(ps_front_face_gpr);
    ENV_DIFF(ps_front_face_chan);
    ENV_DIFF(cb_shader_mask);
    ENV_DIFF(multiwrite);
    ENV_DIFF(color_kind);
    ENV_DIFF(alpha_func);
    ENV_DIFF(fighter_look);
#undef ENV_DIFF
}

uint64_t bytes_hash(const std::vector<uint32_t>& words) { return cafe::latte::cache::fnv1a(words.data(), words.size() * 4); }

void build_one(BuildState& st, const BuildInput& in) {
    namespace latte = cafe::latte;
    ++st.inputs;
    latte::Program program, fetch;
    std::string error;
    if (!latte::decode(in.program, program, error) || (!in.fetch.empty() && !latte::decode(in.fetch, fetch, error))) {
        ++st.failed;
        ++st.errors["decode: " + error];
        return;
    }
    latte::TranslatedShader info;
    if (!latte::translate(program, in.fetch.empty() ? nullptr : &fetch, in.env, info, error, latte::Dialect::kDekoUbo)) {
        ++st.failed;
        ++st.errors["translate: " + error];
        std::printf("%s: translate: %s\n", in.from.c_str(), error.c_str());
        return;
    }
    ++st.translated;
    const bool ubo = (info.constant_bank_mask & ((1u << latte::abi::deko::kConstantBankUbos) - 1)) != 0;
    const uint64_t glsl = latte::abi::deko::glsl_key(info.glsl.data(), info.glsl.size());
    const uint64_t keys[2] = {in.program_hash, in.fetch_hash}; // (DkRenderer::shader: the pair is the programs only)
    const uint64_t pair = latte::cache::fnv1a(keys, sizeof keys);
    const uint64_t mkey = latte::masked_environment_key(pair, in.env, info.texture_mask);
    if (in.recorded_mask != UINT32_MAX && in.recorded_mask != info.texture_mask) ++st.mask_differs;
    char name[64];
    std::snprintf(name, sizeof name, "%s_%016llx.glsl", in.stage == latte::Stage::kVertex ? "vs" : "ps",
                  static_cast<unsigned long long>(glsl));
    const std::filesystem::path out = st.glsl_dir / name;
    if (!std::filesystem::exists(out)) {
        std::ofstream(out, std::ios::binary) << info.glsl;
        ++st.new_glsl;
    }
    const auto e = latte::cache::persist_entry(mkey, pair, glsl, info, ubo);
    {
        auto& v = st.by_output[{pair, glsl}];
        if (std::none_of(v.begin(), v.end(), [&](const auto& k) { return k.mkey == mkey; }))
            v.push_back({mkey, info.texture_mask, in.env});
    }
    auto [it, fresh] = st.entries.try_emplace(mkey, e);
    if (!fresh) {
        if (std::memcmp(&it->second, &e, sizeof e) == 0) ++st.duplicates;
        else ++st.conflicts;
    }
}

bool read_file(const std::filesystem::path& path, std::vector<char>& bytes) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

// The console's shaderrec/: draws.bin and the p_<hash>.bin it names.
void build_records(BuildState& st, const std::filesystem::path& dir) {
    namespace cache = cafe::latte::cache;
    std::vector<char> data;
    if (!read_file(dir / "draws.bin", data) || data.size() < sizeof(cache::RecordHeader)) {
        std::printf("%s: no draws.bin\n", dir.string().c_str());
        return;
    }
    cache::RecordHeader h;
    std::memcpy(&h, data.data(), sizeof h);
    if (std::memcmp(h.magic, "TTT2RC01", 8) != 0 || h.version != cache::kRecordVersion ||
        h.env_size != sizeof(cafe::latte::ShaderEnvironment) || h.record_size != sizeof(cache::DrawRecord)) {
        std::printf("%s: draws.bin from another layout (version %u, environment %u B, record %u B; here %u, %zu, %zu): skipped\n",
                    dir.string().c_str(), h.version, h.env_size, h.record_size, cache::kRecordVersion,
                    sizeof(cafe::latte::ShaderEnvironment), sizeof(cache::DrawRecord));
        return;
    }
    std::unordered_map<uint64_t, std::vector<uint32_t>> programs;
    const auto load = [&](uint64_t hash, uint32_t size, std::vector<uint32_t>& out) {
        auto it = programs.find(hash);
        if (it == programs.end()) {
            char name[40];
            std::snprintf(name, sizeof name, "p_%016llx.bin", static_cast<unsigned long long>(hash));
            std::vector<uint32_t> words;
            if (!read_words(dir / name, words) || bytes_hash(words) != hash) words.clear();
            it = programs.emplace(hash, std::move(words)).first;
        }
        out = it->second;
        return !out.empty() && out.size() * 4 == size;
    };
    const size_t n = (data.size() - sizeof h) / sizeof(cache::DrawRecord);
    int missing = 0;
    for (size_t i = 0; i < n; ++i) {
        cache::DrawRecord r;
        std::memcpy(&r, data.data() + sizeof h + i * sizeof r, sizeof r);
        BuildInput in{static_cast<cafe::latte::Stage>(r.stage), {}, {}, r.program_hash, r.fetch_hash, r.env, r.texture_mask,
                      dir.string() + " #" + std::to_string(i)};
        if (!load(r.program_hash, r.program_size, in.program) || (r.fetch_size && !load(r.fetch_hash, r.fetch_size, in.fetch))) {
            ++missing;
            continue;
        }
        build_one(st, in);
    }
    std::printf("%s: %zu records (%d without their program files)\n", dir.string().c_str(), n, missing);
}

// A TTT2_DUMP_SHADERS dump (draw_<vs>_<ps>_<fs>.regs + <vs|ps|fs>_<hash>.bin): both stages of each draw, with the
// environment the console builds from the same registers.
void build_dump(BuildState& st, const std::filesystem::path& dir) {
    int draws = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() != ".regs" || name.size() < 55) continue;
        const std::string vs = name.substr(5, 16), ps = name.substr(22, 16), fs = name.substr(39, 16);
        std::vector<uint32_t> regs_file;
        read_words(entry.path(), regs_file);
        std::vector<uint32_t> regs(0x10000, 0);
        if (regs_file.size() == regs.size()) regs = regs_file;
        else std::copy(regs_file.begin(), regs_file.end(), regs.begin() + 0x28000 / 4);
        std::vector<uint32_t> words[3];
        if (!read_words(dir / ("vs_" + vs + ".bin"), words[0]) || !read_words(dir / ("ps_" + ps + ".bin"), words[1])) continue;
        if (fs != "0000000000000000" && !read_words(dir / ("fs_" + fs + ".bin"), words[2])) continue;
        ++draws;
        for (int stage = 0; stage < 2; ++stage) {
            BuildInput in;
            in.stage = stage == 0 ? cafe::latte::Stage::kVertex : cafe::latte::Stage::kPixel;
            cafe::latte::build_environment(regs.data(), in.stage, in.env);
            in.program = words[stage];
            in.program_hash = bytes_hash(in.program);
            if (stage == 0 && !words[2].empty()) in.fetch = words[2];
            in.fetch_hash = in.fetch.empty() ? 0 : bytes_hash(in.fetch);
            in.recorded_mask = UINT32_MAX;
            in.from = (dir / name).string();
            build_one(st, in);
        }
    }
    std::printf("%s: %d dumped draws\n", dir.string().c_str(), draws);
}

int write_build_output(const std::filesystem::path& out, const BuildState& st) {
    namespace cache = cafe::latte::cache;
    std::vector<cache::PersistEntry> sorted;
    sorted.reserve(st.entries.size());
    for (const auto& [k, e] : st.entries) sorted.push_back(e);
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.mkey < b.mkey; });
    const uint64_t tag = cache::persist_tag(cafe::latte::translator_build_tag(), true);
    std::ofstream f(out / "shadercache.bin", std::ios::binary);
    f.write("TTT2SC01", 8);
    f.write(reinterpret_cast<const char*>(&tag), 8);
    f.write(reinterpret_cast<const char*>(sorted.data()), static_cast<std::streamsize>(sorted.size() * sizeof(sorted[0])));
    std::printf("build: %d shaders read, %d translated, %d failed; %d new GLSL files; S2-T: %zu entries (%d repeated, "
                "%d CONFLICTS), translator %s; texture mask differs from the console's: %d\n",
                st.inputs, st.translated, st.failed, st.new_glsl, sorted.size(), st.duplicates, st.conflicts,
                cafe::latte::translator_build_tag(), st.mask_differs);
    for (const auto& [message, n] : st.errors) std::printf("%6d  %s\n", n, message.c_str());
    { // G177: one translation under several keys, and the fields that split it (each against the group's first)
        int groups = 0, extra = 0;
        std::map<std::string, int> fields;
        for (const auto& [k, v] : st.by_output) {
            if (v.size() < 2) continue;
            ++groups;
            extra += static_cast<int>(v.size()) - 1;
            for (size_t i = 1; i < v.size(); ++i) env_diff(v[0].env, v[0].texture_mask, v[i].env, v[i].texture_mask, fields);
        }
        std::printf("keys: %zu (pair, GLSL) outputs, %d of them under more than one key (%d extra keys); fields that differ:\n",
                    st.by_output.size(), groups, extra);
        std::vector<std::pair<int, std::string>> order;
        for (const auto& [name, n] : fields) order.push_back({n, name});
        std::sort(order.rbegin(), order.rend());
        for (const auto& [n, name] : order) std::printf("%6d  %s\n", n, name.c_str());
    }
    return st.failed == 0 && st.conflicts == 0 ? 0 : 1;
}

int build(const std::filesystem::path& out, int count, char** sources) {
    BuildState st;
    st.glsl_dir = out / "glsl-raw";
    std::filesystem::create_directories(st.glsl_dir);
    for (int i = 0; i < count; ++i) {
        const std::filesystem::path src = sources[i];
        if (std::filesystem::exists(src / "draws.bin")) build_records(st, src);
        else build_dump(st, src);
    }
    return write_build_output(out, st);
}

// Reconstructs GX2InitFetchShaderEx Latte microcode from manifest AttribDesc entries (16 B each).
std::vector<uint32_t> encode_fetch_shader(const uint8_t* attribs, uint32_t count) {
    const uint32_t cfs = (count + 15u) / 16u + 1u;
    const uint32_t fetch_offset = (cfs * 8u + 15u) & ~15u;
    const uint32_t size = 16u * count + fetch_offset;
    std::vector<uint32_t> words(size / 4, 0);
    uint32_t cf_idx = 0;
    for (uint32_t clause = 0; clause + 1 < cfs; ++clause) {
        const uint32_t first = clause * 16u;
        const uint32_t cnt = std::min(16u, count - first);
        words[cf_idx++] = (fetch_offset + first * 16u) / 8u;
        words[cf_idx++] = (((cnt - 1u) & 7u) << 10) | (((cnt - 1u) >> 3) << 19) | (3u << 23);
    }
    words[cf_idx++] = 0;
    words[cf_idx++] = (0x14u << 23) | (1u << 31);
    uint32_t out_idx = fetch_offset / 4u;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* a = attribs + i * 16;
        const uint32_t loc = a[0], buf_id = a[1], dfmt = a[2], nfmt = a[3], sgn = a[4];
        const uint32_t mx = a[5], my = a[6], mz = a[7], mw = a[8], swap = a[9];
        const uint32_t is_inst = a[10], step_sel = a[11], mega_cnt = a[12], mega = a[13];
        const uint16_t byte_off = static_cast<uint16_t>(a[14] | (uint16_t{a[15]} << 8));
        words[out_idx++] = 1u | (buf_id << 8) | (mega_cnt << 26) | (is_inst << 5) | (step_sel << 24);
        words[out_idx++] = loc | (mx << 9) | (my << 12) | (mz << 15) | (mw << 18) | (dfmt << 22) | (nfmt << 28) | (sgn << 30);
        words[out_idx++] = byte_off | (swap << 16) | (mega << 19);
        words[out_idx++] = 0;
    }
    return words;
}

uint32_t rd_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

// Builds a baseline PS ShaderEnvironment (alpha_func=7) from Gfx2 blocks 3 (VS) and 6 (PS).
bool env_from_gfx2_ps(const std::vector<uint8_t>& vs_hdr, const std::vector<uint8_t>& ps_hdr, cafe::latte::ShaderEnvironment& env) {
    if (vs_hdr.size() < 0x38 || ps_hdr.size() < 0xD8) return false;
    env = cafe::latte::ShaderEnvironment{};
    env.stage = cafe::latte::Stage::kPixel;
    const uint32_t ps_mode = rd_be32(ps_hdr.data() + 0xAC);
    env.uniform_registers = (ps_mode == 0);
    env.num_gprs = static_cast<uint8_t>(rd_be32(ps_hdr.data() + 0x00) & 0xFFu);

    // PS GX2SamplerVar: name_ptr(4), type(4), location(4)
    const uint32_t sv_cnt = rd_be32(ps_hdr.data() + 0xD0);
    const uint32_t sv_ptr = rd_be32(ps_hdr.data() + 0xD4);
    const size_t sv_off = sv_ptr & 0x000FFFFFu;
    if (sv_cnt > 0 && sv_off + size_t(sv_cnt) * 12 <= ps_hdr.size()) {
        for (uint32_t i = 0; i < sv_cnt; ++i) {
            const uint32_t stype = rd_be32(ps_hdr.data() + sv_off + i * 12 + 4);
            const uint32_t sloc = rd_be32(ps_hdr.data() + sv_off + i * 12 + 8);
            if (sloc < 18) {
                env.textures[sloc].dim = (stype == 4) ? 3 : 1; // 4 = GX2_SAMPLER_VAR_TYPE_CUBE -> kCube(3), else k2D(1)
                env.textures[sloc].kind = cafe::latte::TextureKind::kFloat;
            }
        }
    }

    // VS outputs (cut to VS_EXPORT_COUNT + 1 as in G177)
    const uint32_t out_cfg = rd_be32(vs_hdr.data() + 0x08);
    const uint32_t num_out = std::min<uint32_t>(rd_be32(vs_hdr.data() + 0x0C), 8);
    for (uint32_t i = 0; i < num_out; ++i) {
        const uint32_t w = rd_be32(vs_hdr.data() + 0x10 + i * 4);
        for (int b = 0; b < 4; ++b) env.vs_out_semantic[i * 4 + b] = static_cast<uint8_t>(w >> (b * 8));
    }
    const uint32_t exports = ((out_cfg >> 1) & 0x1Fu) + 1u;
    for (uint32_t p = exports; p < 32; ++p) env.vs_out_semantic[p] = 0xFF;

    // PS inputs
    const uint32_t in0 = rd_be32(ps_hdr.data() + 0x08);
    const uint32_t in1 = rd_be32(ps_hdr.data() + 0x0C);
    env.ps_input_count = static_cast<uint8_t>(std::min<uint32_t>(in0 & 0x3Fu, 32));
    env.ps_position_input = ((in0 >> 8) & 1u) ? static_cast<int8_t>((in0 >> 10) & 0x1Fu) : -1;
    for (int k = 0; k < env.ps_input_count; ++k) {
        const uint32_t c = rd_be32(ps_hdr.data() + 0x14 + k * 4);
        auto& in = env.ps_inputs[k];
        in.semantic = static_cast<uint8_t>(c);
        in.default_value = static_cast<uint8_t>((c >> 8) & 3u);
        in.flat = (c >> 10) & 1u;
        in.centroid = (c >> 11) & 1u;
        in.linear = (c >> 12) & 1u;
        in.point_sprite = (c >> 17) & 1u;
    }
    env.ps_param_gen_gpr = ((in0 >> 15) & 0xFu) ? static_cast<int8_t>((in0 >> 19) & 0x7Fu) : -1;
    env.point_sprite_top_1 = true;
    env.ps_front_face = (in1 >> 8) & 1u;
    env.ps_front_face_all_bits = (in1 >> 11) & 1u;
    env.ps_front_face_gpr = static_cast<uint8_t>((in1 >> 12) & 0x1Fu);
    env.ps_front_face_chan = static_cast<uint8_t>((in1 >> 9) & 3u);
    env.cb_shader_mask = rd_be32(ps_hdr.data() + 0x94);
    env.alpha_func = 7;
    return true;
}

// G190: builds a VS ShaderEnvironment from Gfx2 blocks 3 (VS) and 6 (PS).
bool env_from_gfx2_vs(const std::vector<uint8_t>& vs_hdr, const std::vector<uint8_t>& ps_hdr,
                      cafe::latte::ShaderEnvironment& env, uint32_t& vs_sem_mask) {
    if (vs_hdr.size() < 0xDC || ps_hdr.size() < 0xD8) return false;
    env = cafe::latte::ShaderEnvironment{};
    env.stage = cafe::latte::Stage::kVertex;
    env.num_gprs = static_cast<uint8_t>(rd_be32(vs_hdr.data() + 0x00) & 0xFFu);
    env.uniform_registers = (rd_be32(vs_hdr.data() + 0xD8) == 0);
    env.point_size_export = ((rd_be32(vs_hdr.data() + 0x38) >> 24) & 1u) != 0;

    // vtx_semantic[32]
    const uint32_t cleared = rd_be32(vs_hdr.data() + 0x3C);
    const uint32_t num_sem = std::min<uint32_t>(rd_be32(vs_hdr.data() + 0x40), 32);
    vs_sem_mask = 0;
    for (uint32_t i = 0; i < 32; ++i) env.vtx_semantic[i] = 0xFF;
    for (uint32_t i = 0; i < num_sem; ++i) {
        if ((cleared >> i) & 1u) continue;
        const uint8_t sem = static_cast<uint8_t>(rd_be32(vs_hdr.data() + 0x44 + i * 4) & 0xFFu);
        env.vtx_semantic[i] = sem;
        if (sem != 0xFF && sem < 32) vs_sem_mask |= (1u << sem);
    }

    // VS outputs (cut to VS_EXPORT_COUNT + 1 as in G177)
    const uint32_t out_cfg = rd_be32(vs_hdr.data() + 0x08);
    const uint32_t num_out = std::min<uint32_t>(rd_be32(vs_hdr.data() + 0x0C), 8);
    for (uint32_t i = 0; i < num_out; ++i) {
        const uint32_t w = rd_be32(vs_hdr.data() + 0x10 + i * 4);
        for (int b = 0; b < 4; ++b) env.vs_out_semantic[i * 4 + b] = static_cast<uint8_t>(w >> (b * 8));
    }
    const uint32_t exports = ((out_cfg >> 1) & 0x1Fu) + 1u;
    for (uint32_t p = exports; p < 32; ++p) env.vs_out_semantic[p] = 0xFF;

    // PS inputs (needed by translate.cpp to compute VS->PS links[])
    const uint32_t in0 = rd_be32(ps_hdr.data() + 0x08);
    env.ps_input_count = static_cast<uint8_t>(std::min<uint32_t>(in0 & 0x3Fu, 32));
    for (int k = 0; k < env.ps_input_count; ++k) {
        const uint32_t c = rd_be32(ps_hdr.data() + 0x14 + k * 4);
        auto& in = env.ps_inputs[k];
        in.semantic = static_cast<uint8_t>(c);
        in.default_value = static_cast<uint8_t>((c >> 8) & 3u);
        in.flat = (c >> 10) & 1u;
        in.centroid = (c >> 11) & 1u;
        in.linear = (c >> 12) & 1u;
        in.point_sprite = (c >> 17) & 1u;
    }
    env.point_sprite_top_1 = true;
    return true;
}

// G188: detects texture slots sampled with cube-map coordinates produced by ALU CUBE (op2 0x52).
// Some Gfx2 headers omit or mark cube slots as 2D even when the Latte bytecode runs CUBE + 3-coord TEX_SAMPLE.
uint32_t detect_cube_slots(const cafe::latte::Program& p) {
    bool has_cube = false;
    for (const auto& clause : p.alu_clauses) {
        for (const auto& grp : clause) {
            for (const auto& inst : grp.instructions) {
                if (!inst.op3 && inst.opcode == cafe::latte::isa::alu::op2_code::kCube) {
                    has_cube = true;
                    break;
                }
            }
            if (has_cube) break;
        }
        if (has_cube) break;
    }
    if (!has_cube) return 0;
    uint32_t mask = 0;
    for (const auto& clause : p.tex_clauses) {
        for (const auto& t : clause) {
            if (t.vfetch || t.resource_id >= 18) continue;
            if (t.src_sel[2] < 4) mask |= (1u << t.resource_id);
        }
    }
    return mask;
}

// nx (Paso 2, Camino C): builds shaders.dkc inputs and S2-T shadercache.bin from extracted game programs + code-free manifest.
int build_pc(const std::filesystem::path& out, const std::filesystem::path& extracted_dir, const std::filesystem::path& manifest_path,
             bool gfx2_ps) {
    namespace cache = cafe::latte::cache;
    std::vector<char> raw;
    if (!read_file(manifest_path, raw) || raw.size() < 32 || std::memcmp(raw.data(), "TTT2MF01", 8) != 0) {
        std::fprintf(stderr, "error: cannot read manifest %s\n", manifest_path.string().c_str());
        return 1;
    }
    uint32_t ver, env_sz, n_rec, n_hint, n_ent, pad;
    std::memcpy(&ver, raw.data() + 8, 4);
    std::memcpy(&env_sz, raw.data() + 12, 4);
    std::memcpy(&n_rec, raw.data() + 16, 4);
    std::memcpy(&n_hint, raw.data() + 20, 4);
    std::memcpy(&n_ent, raw.data() + 24, 4);
    std::memcpy(&pad, raw.data() + 28, 4);
    if (ver != 1 || env_sz != sizeof(cafe::latte::ShaderEnvironment)) {
        std::fprintf(stderr, "error: incompatible manifest (ver=%u, env_sz=%u)\n", ver, env_sz);
        return 1;
    }

    size_t pos = 32;
    std::unordered_map<uint64_t, std::vector<uint32_t>> fetch_recipes;
    std::unordered_map<uint64_t, uint32_t> fetch_loc_masks;
    for (uint32_t i = 0; i < n_rec; ++i) {
        if (pos + 16 > raw.size()) return 1;
        uint64_t fh = 0;
        uint32_t acnt = 0;
        std::memcpy(&fh, raw.data() + pos, 8);
        std::memcpy(&acnt, raw.data() + pos + 8, 4);
        pos += 16;
        if (pos + size_t(acnt) * 16 > raw.size()) return 1;
        uint32_t lmask = 0;
        for (uint32_t a = 0; a < acnt; ++a) {
            const uint8_t loc = static_cast<uint8_t>(raw[pos + a * 16]);
            if (loc < 32) lmask |= (1u << loc);
        }
        auto words = encode_fetch_shader(reinterpret_cast<const uint8_t*>(raw.data() + pos), acnt);
        if (bytes_hash(words) != fh) {
            std::fprintf(stderr, "error: reconstructed fetch shader %016llx hash mismatch\n", static_cast<unsigned long long>(fh));
            return 1;
        }
        fetch_recipes.emplace(fh, std::move(words));
        fetch_loc_masks.emplace(fh, lmask);
        pos += size_t(acnt) * 16;
    }

    // Skip program hints section
    if (pos + size_t(n_hint) * 16 > raw.size()) return 1;
    pos += size_t(n_hint) * 16;

    if (pos + size_t(n_ent) * sizeof(cache::DrawRecord) != raw.size()) {
        std::fprintf(stderr, "error: manifest size mismatch\n");
        return 1;
    }

    std::unordered_map<uint64_t, std::vector<uint32_t>> programs;
    const auto load_prog = [&](uint64_t hash, uint32_t size, std::vector<uint32_t>& dst) {
        auto it = programs.find(hash);
        if (it == programs.end()) {
            char name[40];
            std::snprintf(name, sizeof name, "p_%016llx.bin", static_cast<unsigned long long>(hash));
            std::vector<uint32_t> words;
            if (!read_words(extracted_dir / name, words) || bytes_hash(words) != hash) words.clear();
            it = programs.emplace(hash, std::move(words)).first;
        }
        dst = it->second;
        return !dst.empty() && (size == 0 || dst.size() * 4 == size);
    };

    BuildState st;
    st.glsl_dir = out / "glsl-raw";
    std::filesystem::create_directories(st.glsl_dir);
    std::unordered_set<uint64_t> seen_ps;
    int missing = 0;
    for (uint32_t i = 0; i < n_ent; ++i) {
        cache::DrawRecord r;
        std::memcpy(&r, raw.data() + pos + size_t(i) * sizeof(r), sizeof(r));
        BuildInput in{static_cast<cafe::latte::Stage>(r.stage), {}, {}, r.program_hash, r.fetch_hash, r.env, r.texture_mask,
                      "manifest #" + std::to_string(i)};
        if (!load_prog(r.program_hash, r.program_size, in.program)) {
            ++missing;
            continue;
        }
        if (r.fetch_hash != 0) {
            auto fit = fetch_recipes.find(r.fetch_hash);
            if (fit == fetch_recipes.end()) {
                ++missing;
                continue;
            }
            in.fetch = fit->second;
        }
        if (in.stage == cafe::latte::Stage::kPixel) seen_ps.insert(r.program_hash);
        build_one(st, in);
    }
    std::printf("manifest: %u entries (%d missing programs), %zu fetch recipes\n", n_ent, missing, fetch_recipes.size());

    if (gfx2_ps) {
        std::vector<char> gp;
        if (read_file(extracted_dir / "gfx2_pairs.bin", gp) && gp.size() >= 16 && std::memcmp(gp.data(), "TTT2GP01", 8) == 0) {
            uint32_t count = 0;
            std::memcpy(&count, gp.data() + 8, 4);
            size_t gpos = 16;
            int added = 0, skipped_seen = 0, skipped_fail = 0, cube_fixed = 0;
            int vs_added = 0, vs_skipped_seen = 0, vs_skipped_fail = 0;
            std::unordered_set<uint64_t> extra_ps_keys;
            std::unordered_set<uint64_t> extra_vs_keys;
            static constexpr uint8_t kAlphaFuncs[] = {7, 6, 1, 4}; // off, >=, <, >
            for (uint32_t i = 0; i < count && gpos + 24 <= gp.size(); ++i) {
                uint64_t vh = 0, ph = 0;
                uint32_t vsz = 0, psz = 0;
                std::memcpy(&vh, gp.data() + gpos, 8);
                std::memcpy(&ph, gp.data() + gpos + 8, 8);
                std::memcpy(&vsz, gp.data() + gpos + 16, 4);
                std::memcpy(&psz, gp.data() + gpos + 20, 4);
                gpos += 24;
                if (gpos + vsz + psz > gp.size()) break;
                std::vector<uint8_t> vhdr(gp.data() + gpos, gp.data() + gpos + vsz);
                std::vector<uint8_t> phdr(gp.data() + gpos + vsz, gp.data() + gpos + vsz + psz);
                gpos += vsz + psz;
                // G190: also precompile all VS from Gfx2 matched against compatible manifest fetch recipes
                cafe::latte::ShaderEnvironment vs_env;
                uint32_t vs_sem_mask = 0;
                std::vector<uint32_t> vs_words;
                if (env_from_gfx2_vs(vhdr, phdr, vs_env, vs_sem_mask) && vs_sem_mask != 0 && load_prog(vh, 0, vs_words)) {
                    for (const auto& [fh, fwords] : fetch_recipes) {
                        const uint32_t fmask = fetch_loc_masks[fh];
                        if ((fmask & vs_sem_mask) != vs_sem_mask) continue;
                        const uint64_t vkeys[2] = {vh, fh};
                        const uint64_t vpair = cache::fnv1a(vkeys, sizeof vkeys);
                        const uint64_t vmkey = cafe::latte::masked_environment_key(vpair, vs_env, 0);
                        if (st.entries.count(vmkey)) {
                            ++vs_skipped_seen;
                            continue;
                        }
                        if (!extra_vs_keys.insert(vmkey).second) continue;
                        BuildInput vin{cafe::latte::Stage::kVertex, vs_words, fwords, vh, fh, vs_env, UINT32_MAX,
                                       "gfx2_vs #" + std::to_string(i)};
                        build_one(st, vin);
                        ++vs_added;
                    }
                }
                cafe::latte::ShaderEnvironment base_env;
                if (!env_from_gfx2_ps(vhdr, phdr, base_env)) continue;
                std::vector<uint32_t> prog_words;
                if (!load_prog(ph, 0, prog_words)) continue;
                cafe::latte::Program p;
                std::string err;
                if (!cafe::latte::decode(prog_words, p, err)) {
                    ++skipped_fail;
                    continue;
                }
                const uint32_t cube_mask = detect_cube_slots(p);
                for (uint32_t s = 0; s < 18; ++s) {
                    if ((cube_mask >> s) & 1u) {
                        if (base_env.textures[s].dim != 3) ++cube_fixed;
                        base_env.textures[s].dim = 3;
                        base_env.textures[s].kind = cafe::latte::TextureKind::kFloat;
                    }
                }
                const uint64_t keys[2] = {ph, 0};
                const uint64_t pair = cache::fnv1a(keys, sizeof keys);
                for (uint8_t af : kAlphaFuncs) {
                    cafe::latte::ShaderEnvironment env = base_env;
                    env.alpha_func = af;
                    cafe::latte::TranslatedShader info;
                    if (!cafe::latte::translate(p, nullptr, env, info, err, cafe::latte::Dialect::kDekoUbo)) {
                        ++skipped_fail;
                        continue;
                    }
                    const uint64_t mkey = cafe::latte::masked_environment_key(pair, env, info.texture_mask);
                    if (st.entries.count(mkey)) {
                        ++skipped_seen;
                        continue;
                    }
                    if (!extra_ps_keys.insert(mkey).second) continue;
                    BuildInput in{cafe::latte::Stage::kPixel, prog_words, {}, ph, 0, env, UINT32_MAX,
                                  "gfx2_ps #" + std::to_string(i)};
                    build_one(st, in);
                    ++added;
                }
            }
            std::printf("gfx2-ps (2c): %d PS variants added (%d already in manifest, %d skipped/unsupported, %d cube slots fixed)\n",
                        added, skipped_seen, skipped_fail, cube_fixed);
            std::printf("gfx2-vs (2c): %d VS variants added (%d already in manifest, %d skipped/unsupported)\n",
                        vs_added, vs_skipped_seen, vs_skipped_fail);
        } else {
            std::printf("warning: --gfx2-ps requested but gfx2_pairs.bin not found\n");
        }
    }

    const int rc = write_build_output(out, st);
    return (missing == 0 && rc == 0) ? 0 : 1;
}

// nx: packs DIRECTORY's <vs|ps>_<key>.dksh files (uam's output) into shaders.dkc (latte/shader_abi.h, deko).
int pack(const char* directory, const char* out_path) {
    struct Item {
        uint64_t key;
        std::vector<char> data;
    };
    std::vector<Item> items;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (entry.path().extension() != ".dksh" || name.size() != 3 + 16 + 5) continue;
        std::ifstream in(entry.path(), std::ios::binary);
        Item item{std::stoull(name.substr(3, 16), nullptr, 16),
                  std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>())};
        items.push_back(std::move(item));
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.key < b.key; });
    std::vector<cafe::latte::abi::deko::DkcEntry> index;
    uint32_t offset = static_cast<uint32_t>(16 + items.size() * sizeof(cafe::latte::abi::deko::DkcEntry));
    for (const Item& it : items) {
        offset = (offset + 255) & ~255u; // (DKSH control sections are read in place)
        index.push_back({it.key, offset, static_cast<uint32_t>(it.data.size())});
        offset += static_cast<uint32_t>(it.data.size());
    }
    std::ofstream out(out_path, std::ios::binary);
    const uint32_t header[2] = {static_cast<uint32_t>(items.size()), 0};
    out.write("TTT2DKC1", 8);
    out.write(reinterpret_cast<const char*>(header), sizeof header);
    out.write(reinterpret_cast<const char*>(index.data()), static_cast<std::streamsize>(index.size() * sizeof(index[0])));
    for (size_t i = 0; i < items.size(); ++i) {
        while (static_cast<uint32_t>(out.tellp()) < index[i].offset) out.put('\0');
        out.write(items[i].data.data(), static_cast<std::streamsize>(items[i].data.size()));
    }
    std::printf("%zu shaders, %u bytes\n", items.size(), offset);
    return items.empty() ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "pack") == 0) return pack(argv[2], argv[3]);
    if (argc >= 4 && std::strcmp(argv[1], "build") == 0) return build(argv[2], argc - 3, argv + 3);
    if ((argc == 5 || argc == 6) && std::strcmp(argv[1], "build-pc") == 0) {
        const bool gfx2_ps = (argc == 6 && std::strcmp(argv[5], "--gfx2-ps") == 0);
        return build_pc(argv[2], argv[3], argv[4], gfx2_ps);
    }
    if (argc >= 3 && std::strcmp(argv[1], "disasm") == 0) return disasm(argc - 2, argv + 2);
    if (argc == 3 && std::strcmp(argv[1], "check") == 0) return check(argv[2]);
    if (argc == 5 && std::strcmp(argv[1], "translate") == 0 && std::strcmp(argv[2], "--dialect=deko") == 0) {
        return translate_all(argv[3], argv[4], true);
    }
    if (argc == 5 && std::strcmp(argv[1], "translate") == 0 && std::strcmp(argv[2], "--dialect=deko-ubo") == 0) {
        return translate_all(argv[3], argv[4], true, true); // F2.5b: uniform blocks as uniform buffers
    }
#ifndef CAFE_SHADER_NO_SHADERC
    if ((argc == 3 || argc == 4) && std::strcmp(argv[1], "translate") == 0) {
        return translate_all(argv[2], argc == 4 ? argv[3] : nullptr, false);
    }
#endif
    std::fprintf(stderr, "usage: %s disasm FILE... | check DIRECTORY | translate [--dialect=deko|deko-ubo] DIRECTORY [OUT]\n",
                 argv[0]);
    return 2;
}
