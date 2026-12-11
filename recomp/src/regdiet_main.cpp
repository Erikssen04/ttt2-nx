// cafe-regdiet (ttt2-nx R1, 2026-12-03): report of the whole-program liveness the code generator uses with
// --reg-diet (recomp/src/regdiet.cpp): what each function reads from its caller, what call sites read from their
// callee, and which bodies must hand CR0/CR1/CTR/CA back in ctx. See nx/docs/R1-DIETA-REGISTROS.md.
//
// Usage: cafe-regdiet Tekken.rpx [report.txt]

#include "program.h"
#include "regdiet.h"
#include "rpx.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace cafe;
using namespace cafe::recomp;

namespace {

std::string mask_name(regdiet::Mask m) {
    static const char* b[] = {"lt", "gt", "eq", "so"};
    std::string s;
    for (int i = 0; i < 36; ++i) {
        if (!(m & regdiet::bit(i))) continue;
        if (!s.empty()) s += ",";
        if (i < 32) s += "cr" + std::to_string(i / 4) + "." + b[i % 4];
        else s += i == regdiet::kCtr ? "ctr" : i == regdiet::kCa ? "ca" : i == regdiet::kSo ? "so" : "ov";
    }
    return s.empty() ? "-" : s;
}

template <typename Map>
void histogram(FILE* out, const char* title, const Map& m, size_t limit) {
    std::map<regdiet::Mask, std::vector<uint32_t>> by;
    for (const auto& [a, v] : m) if (v) by[v].push_back(a);
    std::fprintf(out, "%s:\n", title);
    for (auto& [v, list] : by) {
        std::sort(list.begin(), list.end());
        std::fprintf(out, "  %-40s %6zu:", mask_name(v).c_str(), list.size());
        for (size_t i = 0; i < list.size() && i < limit; ++i) std::fprintf(out, " %08X", list[i]);
        std::fprintf(out, "%s\n", list.size() > limit ? " ..." : "");
    }
}

std::string gname(regdiet::GMask m) {
    std::string s;
    for (uint32_t r = 0; r < 32; ++r) {
        if (!(m & regdiet::gbit(r))) continue;
        if (!s.empty()) s += ",";
        s += "r" + std::to_string(r);
    }
    return s.empty() ? "-" : s;
}

template <typename Map>
void ghistogram(FILE* out, const char* title, const Map& m, size_t limit) {
    std::map<regdiet::GMask, std::vector<uint32_t>> by;
    size_t total = 0;
    for (const auto& [a, v] : m) if (v) by[v].push_back(a), ++total;
    std::fprintf(out, "%s: %zu\n", title, total);
    for (auto& [v, list] : by) {
        std::sort(list.begin(), list.end());
        std::fprintf(out, "  %-40s %6zu:", gname(v).c_str(), list.size());
        for (size_t i = 0; i < list.size() && i < limit; ++i) std::fprintf(out, " %08X", list[i]);
        std::fprintf(out, "%s\n", list.size() > limit ? " ..." : "");
    }
}

// R1 phase B (G168): GPR report and per-body costs.
int gpr_main(const char* rpx_path, const char* report, const char* tsv) {
    const Program program = Program::analyze(rpx::load(rpx_path));
    const regdiet::GprSummary s = regdiet::analyze_gpr(program);
    FILE* out = std::fopen(report, "w");
    if (!out) { std::fprintf(stderr, "cannot write %s\n", report); return 1; }
    std::fprintf(out, "GPR liveness (phase B model): fixed point after %d passes, r1 writes %llu\n", s.iterations,
                 static_cast<unsigned long long>(s.r1_writes));
    for (const auto& [op, c] : s.unknown_ops) std::fprintf(out, "GPR effect not modelled: %s %llu\n", op.c_str(), static_cast<unsigned long long>(c));
    std::fprintf(out, "\ncosts (ctx loads/stores of GPRs at sync points, static):\n");
    std::fprintf(out, "  %-14s %8s %10s %10s %10s %10s %10s %10s\n", "site", "sites", "base_st", "base_ld", "diet_st",
                 "diet_eabi", "diet_stat", "diet_ld");
    regdiet::GprCost t;
    for (const auto& [k, c] : s.cost) {
        std::fprintf(out, "  %-14s %8llu %10llu %10llu %10llu %10llu %10llu %10llu\n", k.c_str(),
                     (unsigned long long)c.sites, (unsigned long long)c.base_store, (unsigned long long)c.base_reload,
                     (unsigned long long)c.diet_store, (unsigned long long)c.diet_store_eabi,
                     (unsigned long long)c.diet_store_static, (unsigned long long)c.diet_reload);
        t.sites += c.sites; t.base_store += c.base_store; t.base_reload += c.base_reload; t.diet_store += c.diet_store;
        t.diet_store_eabi += c.diet_store_eabi; t.diet_store_static += c.diet_store_static; t.diet_reload += c.diet_reload;
    }
    std::fprintf(out, "  %-14s %8llu %10llu %10llu %10llu %10llu %10llu %10llu\n", "TOTAL", (unsigned long long)t.sites,
                 (unsigned long long)t.base_store, (unsigned long long)t.base_reload, (unsigned long long)t.diet_store,
                 (unsigned long long)t.diet_store_eabi, (unsigned long long)t.diet_store_static,
                 (unsigned long long)t.diet_reload);
    std::fprintf(out, "\nGPRs kept in a local across a call (the callee does not change them; host callee-saved x19-x28):\n");
    for (size_t i = 0; i < s.nonvol_live_across_call.size(); ++i) {
        if (s.nonvol_live_across_call[i]) std::fprintf(out, "  %2zu%s %llu\n", i, i == 19 ? "+" : " ", (unsigned long long)s.nonvol_live_across_call[i]);
    }
    std::fprintf(out, "\ndirect calls keeping a volatile GPR across (GHS interprocedural allocation): %llu\n",
                 (unsigned long long)s.ipa_volatile_sites);
    std::fprintf(out, "forward runs for the clobber sets: %llu; straight-line helpers inlined: %zu\n", (unsigned long long)s.forward_runs, s.helpers);
    std::fprintf(out, "\nEABI checks (each one breaks the model where it applies):\n");
    ghistogram(out, "saved caller r14-r31 read back into another register and used (memory, unseen by the liveness)", s.reads_caller_nonvol, 30);
    ghistogram(out, "volatile beyond r3/r4 read after a call to an import", s.after_import, 30);
    ghistogram(out, "volatile beyond r3/r4 read after an indirect call", s.after_indirect, 30);
    ghistogram(out, "address-taken entries reading beyond r1-r10/r13 (exact reads)", s.taken_need, 30);
    ghistogram(out, "address-taken entries changing r1/r2/r13/r14-r31", s.taken_clobber, 30);
    ghistogram(out, "indirect tail calls from bodies exporting beyond r3/r4", s.indirect_tail_export, 30);
    std::fprintf(out, "\nInformation (handled exactly by the model):\n");
    ghistogram(out, "entries changing r1/r2/r13/r14-r31 (IPA or tail-merged epilogues)", s.exit_not_restored, 30);
    ghistogram(out, "seeds: entries changing r1/r2/r13/r14-r31 by themselves (EABI callees)", s.clobber_seeds, 40);
    ghistogram(out, "bodies exporting volatile beyond r3/r4", s.exports_beyond_return, 30);
    ghistogram(out, "seeds: direct call sites reading after the call a volatile beyond r3/r4 that the callee changes (exports frozen at 0)", s.export_seeds, 30);
    std::map<uint32_t, regdiet::GMask> beyond;
    for (const auto& [a, m] : s.need_in) {
        const regdiet::GMask x = m & ~regdiet::kGArgs & ~regdiet::gbit(1) & ~regdiet::gbit(2) & ~regdiet::gbit(13);
        if (x) beyond[a] = x;
    }
    ghistogram(out, "entries reading beyond r3-r10 (direct calls: exact)", beyond, 30);
    std::fclose(out);
    FILE* t2 = std::fopen(tsv, "w");
    if (!t2) { std::fprintf(stderr, "cannot write %s\n", tsv); return 1; }
    std::fprintf(t2, "body	sites	base_st	base_ld	diet_st	diet_eabi	diet_stat	diet_ld\n");
    for (const auto& [a, c] : s.by_body) {
        std::fprintf(t2, "%08X	%llu	%llu	%llu	%llu	%llu	%llu	%llu\n", a, (unsigned long long)c.sites,
                     (unsigned long long)c.base_store, (unsigned long long)c.base_reload, (unsigned long long)c.diet_store,
                     (unsigned long long)c.diet_store_eabi, (unsigned long long)c.diet_store_static,
                     (unsigned long long)c.diet_reload);
    }
    std::fclose(t2);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::string(argv[1]) == "--gpr") {
        try {
            return gpr_main(argv[2], argv[3], argv[4]);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
    }
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "usage: %s Tekken.rpx [report.txt]\n", argv[0]);
        return 2;
    }
    try {
        const Program program = Program::analyze(rpx::load(argv[1]));
        const regdiet::Summary s = regdiet::analyze(program);
        FILE* out = argc == 3 ? std::fopen(argv[2], "w") : stdout;
        if (!out) { std::fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
        std::fprintf(out, "functions %zu, entries %zu, fixed point after %d passes\n", program.functions.size(),
                     s.need_in.size(), s.iterations);
        std::fprintf(out, "indirect calls store: %s\nevery body exports (live after an indirect call): %s\n",
                     mask_name(s.indirect_need).c_str(), mask_name(s.all_export).c_str());
        std::fprintf(out, "address-taken entries %zu\n", s.address_taken);
        for (const auto& [op, v] : s.cr1_readers) {
            std::fprintf(out, "reads CR1: %-8s %6llu:", op.c_str(), static_cast<unsigned long long>(s.cr1_reader_count.at(op)));
            for (uint32_t x : v) std::fprintf(out, " %08X", x);
            std::fputc('\n', out);
        }
        std::fprintf(out, "to review (EABI assumed on indirect edges):\n");
        for (const auto& [a, v] : s.indirect_after) std::fprintf(out, "  read after the indirect call at %08X: %s\n", a, mask_name(v).c_str());
        histogram(out, "  indirect tail calls from bodies that hand state back", s.indirect_tail, 40);
        histogram(out, "  address-taken entries reading more than CR1", s.taken_need, 40);
        histogram(out, "entries reading from their caller", s.need_in, 40);
        histogram(out, "call sites reading from their callee", s.after_call, 40);
        std::map<uint32_t, regdiet::Mask> exp;
        for (size_t i = 0; i < s.exports.size(); ++i) if (s.exports[i]) exp[program.functions[i].address] = s.exports[i];
        histogram(out, "bodies handing state back at return", exp, 40);
        std::fprintf(out, "after a call to an import: %zu", s.after_import.size());
        for (uint32_t a : s.after_import) std::fprintf(out, " %08X", a);
        std::fprintf(out, "\n");
        if (out != stdout) std::fclose(out);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
