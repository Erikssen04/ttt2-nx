#pragma once

#include "program.h"
#include "regdiet.h"

#include <set>
#include <string>

namespace cafe::recomp {

struct EmitOptions {
    bool comments = true; // disassembly comment above each instruction
    bool mid_hooks = true; // calls to the runtime before the instructions of mid_hooks.h
    // R1: keep CR0, CR1, CTR and XER[CA] in locals, syncing ctx only where the whole-program liveness says
    // something reads them (nullptr: everything lives in ctx, as before).
    const regdiet::Summary* diet = nullptr;
    // R1 phase B0 (G170): GPRs and FPRs in C locals too (needs `diet`). ctx is synced conservatively: every
    // register the body uses goes to ctx before a call, tail call, return, hook or trap and comes back after a call.
    // Locals are not memory, so CAFE_LOOP_BARRIER() no longer forces them to ctx on every loop iteration.
    bool reg_locals = false;
};

// The name of the runtime function called before the instruction at `address`.
std::string mid_hook_name(uint32_t address);

// C++ definition of one entry (function start or alternate entry). Symbols it
// calls are added to `referenced` so the caller can declare them.
std::string emit_entry(const Program& program, const Entry& entry,
                       const EmitOptions& options,
                       std::set<std::string>& referenced);

} // namespace cafe::recomp
