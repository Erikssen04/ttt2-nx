#pragma once

// R1 (ttt2-nx, 2026-12-03): whole-program liveness of CR0, CR1, CTR and XER[CA] — the guest state the code generator
// keeps in locals when EmitOptions::reg_diet is on. See nx/docs/R1-DIETA-REGISTROS.md.
//
// Bits 0-31 are the CR bits (bit 0 = cr0.lt), then CTR, XER[CA], XER[SO], XER[OV]. Only CR0, CR1, CTR and CA are
// tracked (T); the game never uses CR2-CR7 and never sets SO or OV (checked by `analyze`, which throws otherwise).
//
// Interprocedural and exact for the code it sees: a call uses what the callee reads at its entry (`need_in`) and
// kills T (what is read after it comes from the callee); a return uses what any caller reads after the call
// (`exports`); a tail call uses the target's `need_in` and passes the caller's `exports` on to it. Indirect calls
// and tail calls follow the EABI (the callee reads nothing tracked but cr1.eq, which the caller stores by policy, and
// hands nothing back); where the code could break that, `analyze` lists it for review. Iterated to a fixed point.

#include "program.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

namespace cafe::recomp::regdiet {

using Mask = uint64_t;
constexpr int kCtr = 32, kCa = 33, kSo = 34, kOv = 35;
constexpr Mask bit(int i) { return Mask{1} << i; }
constexpr Mask field(uint32_t f) { return Mask{0xF} << (4 * f); }
constexpr Mask kTracked = field(0) | field(1) | bit(kCtr) | bit(kCa);

struct Summary {
    std::unordered_map<uint32_t, Mask> need_in;    // by entry address (function start or alternate entry)
    std::unordered_map<uint32_t, Mask> after_call; // by call-site address, only when non-zero
    std::vector<Mask> exports;                     // by function index; includes all_export
    std::vector<Mask> written;                     // by function index: what its code writes
    Mask indirect_need = 0;                        // stored before an indirect call or tail call (policy: CR1, CTR)
    Mask all_export = 0;                           // always 0 under the EABI assumption on indirect edges
    int iterations = 0;
    // Diagnostics: call sites reading something after a call to an import (the runtime never sets T).
    std::vector<uint32_t> after_import;
    std::map<std::string, std::vector<uint32_t>> cr1_readers; // instructions reading CR1 (examples by mnemonic)
    std::map<std::string, uint64_t> cr1_reader_count;
    size_t address_taken = 0;                                   // entries an indirect call can reach
    // Where the EABI assumption on indirect edges is not checked by the analysis (to review by hand; see the doc):
    std::vector<std::pair<uint32_t, Mask>> indirect_after; // indirect call sites reading something after the call
    std::unordered_map<uint32_t, Mask> indirect_tail;     // indirect tail calls from bodies that must export
    std::unordered_map<uint32_t, Mask> taken_need;        // address-taken entries reading more than CR1 at entry

    Mask need(const Program& p, uint32_t target) const;
};

Summary analyze(const Program& program);

// The target of the unconditional `bcctr` at `a` when a GHS far-jump veneer loads CTR with a constant, else 0.
uint32_t constant_ctr_target(const Program& program, const FunctionInfo& function, uint32_t a);

// R1 phase B0 (G170): control flow of the instruction at `a` as the generator emits it (the model the liveness uses).
enum class FlowKind : uint8_t { None, Local, Call, CallIndirect, Tail, TailIndirect, Return, End };
struct Flow {
    FlowKind kind = FlowKind::None;
    uint32_t target = 0; // Local, Call, Tail
    bool cond = false;   // conditional branch: also falls through
};
Flow flow(const Program& program, const FunctionInfo& function, uint32_t a);

// ---------------------------------------------------------------------------------------------------------------
// R1 phase B (G168, analysis only; the generator does not use it yet): GPRs in locals.
// Model (nx/docs/R1-DIETA-REGISTROS.md, "Fase B"): the volatile GPRs (r0, r3-r12) follow the same exact
// interprocedural liveness as phase A (stored before a call only if the callee reads them, reloaded after it only if
// read there); the non-volatile ones (r14-r31) are preserved by every call (EABI), so they never go through ctx at a
// call and a callee's copy of them is stale; r1 is written through to ctx; r2/r13 are never written. The analysis
// checks the EABI facts that model needs and counts what it would save.
using GMask = uint32_t;
constexpr GMask gbit(uint32_t r) { return GMask{1} << r; }
constexpr GMask kGVolatile = gbit(0) | 0x1FF8u;  // r0, r3-r12
constexpr GMask kGArgs = 0x7F8u;                 // r3-r10
constexpr GMask kGReturn = gbit(3) | gbit(4);
constexpr GMask kGNonVolatile = 0xFFFFC000u;     // r14-r31

struct GprCost {
    uint64_t sites = 0;
    uint64_t base_store = 0, base_reload = 0; // today: GCC stores what changed since the last call, reloads what is read
    uint64_t diet_store = 0, diet_reload = 0; // phase B (exact need_in; changed since the last call)
    uint64_t diet_store_eabi = 0;             // phase B storing need_in | r3-r10 at direct calls (natives safe)
    uint64_t diet_store_static = 0;           // phase B without a dirty analysis in the generator (written by the body)
};

struct GprSummary {
    std::unordered_map<uint32_t, GMask> need_in;    // volatile GPRs an entry reads from its caller
    std::unordered_map<uint32_t, GMask> after_call; // volatile GPRs read after a call (non-zero only)
    std::vector<GMask> exports;                     // volatile GPRs some caller reads after calling the body
    std::vector<GMask> written;
    int iterations = 0;
    // EABI checks (the model is wrong for these; each needs a decision before the generator uses phase B).
    std::map<uint32_t, GMask> reads_caller_nonvol;  // instruction -> caller's r14-r31 read (not a save to the frame)
    std::map<uint32_t, GMask> exit_not_restored;    // return/tail -> r1/r2/r13/r14-r31 not back to the entry value
    std::map<uint32_t, GMask> after_import;         // volatile beyond r3/r4 read after a call to an import
    std::map<uint32_t, GMask> after_indirect;       // ... after an indirect call
    std::map<uint32_t, GMask> taken_need;           // address-taken entries reading volatile beyond r3-r10
    std::map<uint32_t, GMask> indirect_tail_export; // indirect tail calls from bodies exporting beyond r3/r4
    std::map<uint32_t, GMask> exports_beyond_return; // body -> exported volatile beyond r3/r4
    std::unordered_map<uint32_t, GMask> clobber;    // by entry: GPRs it may hand back changed (with its callees)
    std::map<uint32_t, GMask> taken_clobber;        // address-taken entries changing r1/r2/r13/r14-r31
    std::map<uint32_t, GMask> clobber_seeds;        // entries changing r1/r2/r13/r14-r31 with EABI callees
    uint64_t ipa_volatile_sites = 0;                // direct calls keeping a volatile GPR across (GHS knows the callee)
    uint64_t forward_runs = 0;
    size_t helpers = 0;                             // straight-line helper entries simulated inline
    std::map<uint32_t, GMask> export_seeds;         // call sites reading volatile beyond r3/r4 by themselves
    std::map<std::string, uint64_t> unknown_ops;    // GPR effect not modelled (counted as reading everything)
    uint64_t r1_writes = 0;                         // extra stores of the r1 write-through
    std::vector<uint64_t> nonvol_live_across_call;  // histogram: r14-r31 live across a call (host callee-saved)
    std::map<std::string, GprCost> cost;            // by site kind
    std::vector<std::pair<uint32_t, GprCost>> by_body; // per body, all kinds together
};

GprSummary analyze_gpr(const Program& program);

} // namespace cafe::recomp::regdiet
