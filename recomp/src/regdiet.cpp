#include "regdiet.h"

#include "ppc.h"

#include <algorithm>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace cafe::recomp::regdiet {
namespace {

using ppc::Op;

enum class Kind : uint8_t { None, Local, Call, CallIndirect, Tail, TailIndirect, Return, End };

struct Fx {
    Mask use = 0, def = 0;
    uint32_t target = 0;
    Kind kind = Kind::None;
    bool cond = false;
};

constexpr Mask kAllCr = 0xFFFFFFFFull;

// How an instruction touches GPR `r`: bit 0 read, bit 1 written, bit 2 unknown (not modelled: treat as a read).
int gpr_access(uint32_t w, uint32_t r) {
    const Op op = ppc::decode(w);
    const uint32_t d = ppc::rd(w), a = ppc::ra(w), b = ppc::rb(w);
    int acc = 0;
    const auto rd_ = [&](uint32_t x) { if (x == r) acc |= 1; };
    const auto ra0 = [&] { if (a != 0 && a == r) acc |= 1; };
    const auto wr = [&](uint32_t x) { if (x == r) acc |= 2; };
    switch (op) {
    case Op::addi: case Op::addis: ra0(); wr(d); break;
    case Op::addic: case Op::addic_rc: case Op::subfic: case Op::mulli: rd_(a); wr(d); break;
    case Op::add: case Op::addc: case Op::adde: case Op::subf: case Op::subfc: case Op::subfe: case Op::mullw:
    case Op::mulhw: case Op::mulhwu: case Op::divw: case Op::divwu:
        rd_(a); rd_(b); wr(d); break;
    case Op::addze: case Op::addme: case Op::subfze: case Op::subfme: case Op::neg: rd_(a); wr(d); break;
    case Op::cmp: case Op::cmpl: rd_(a); rd_(b); break;
    case Op::cmpi: case Op::cmpli: rd_(a); break;
    case Op::and_: case Op::andc: case Op::or_: case Op::orc: case Op::xor_: case Op::nand: case Op::nor:
    case Op::eqv: case Op::slw: case Op::srw: case Op::sraw: case Op::rlwnm:
        rd_(d); rd_(b); wr(a); break;
    case Op::andi_rc: case Op::andis_rc: case Op::ori: case Op::oris: case Op::xori: case Op::xoris:
    case Op::extsb: case Op::extsh: case Op::cntlzw: case Op::rlwinm: case Op::srawi:
        rd_(d); wr(a); break;
    case Op::rlwimi: rd_(d); rd_(a); wr(a); break;
    case Op::lbz: case Op::lhz: case Op::lha: case Op::lwz: ra0(); wr(d); break;
    case Op::lbzu: case Op::lhzu: case Op::lhau: case Op::lwzu: rd_(a); wr(d); wr(a); break;
    case Op::lbzx: case Op::lhzx: case Op::lhax: case Op::lwzx: case Op::lhbrx: case Op::lwbrx: case Op::lwarx:
        ra0(); rd_(b); wr(d); break;
    case Op::lbzux: case Op::lhzux: case Op::lhaux: case Op::lwzux: rd_(a); rd_(b); wr(d); wr(a); break;
    case Op::stb: case Op::sth: case Op::stw: rd_(d); ra0(); break;
    case Op::stbu: case Op::sthu: case Op::stwu: rd_(d); rd_(a); wr(a); break;
    case Op::stbx: case Op::sthx: case Op::stwx: case Op::sthbrx: case Op::stwbrx: case Op::stwcx:
        rd_(d); ra0(); rd_(b); break;
    case Op::stbux: case Op::sthux: case Op::stwux: rd_(d); rd_(a); rd_(b); wr(a); break;
    case Op::lfs: case Op::lfd: case Op::stfs: case Op::stfd: case Op::psq_l: case Op::psq_st: ra0(); break;
    case Op::lfsu: case Op::lfdu: case Op::stfsu: case Op::stfdu: case Op::psq_lu: case Op::psq_stu:
        rd_(a); wr(a); break;
    case Op::lfsx: case Op::lfdx: case Op::stfsx: case Op::stfdx: case Op::stfiwx: case Op::psq_lx: case Op::psq_stx:
    case Op::dcbf: case Op::dcbi: case Op::dcbst: case Op::dcbt: case Op::dcbtst: case Op::dcbz: case Op::dcbz_l:
    case Op::icbi:
        ra0(); rd_(b); break;
    case Op::lfsux: case Op::lfdux: case Op::stfsux: case Op::stfdux: case Op::psq_lux: case Op::psq_stux:
        rd_(a); rd_(b); wr(a); break;
    case Op::mfspr: case Op::mftb: case Op::mfcr: wr(d); break;
    case Op::mtspr: case Op::mtcrf: rd_(d); break;
    case Op::tw: rd_(a); rd_(b); break;
    case Op::twi: rd_(a); break;
    case Op::sync: case Op::isync: case Op::eieio:
    case Op::crand: case Op::crandc: case Op::creqv: case Op::crnand: case Op::crnor: case Op::cror: case Op::crorc:
    case Op::crxor: case Op::mcrf:
        break;
    default:
        if (op >= Op::fadd && op <= Op::ps_cmpo1 && op != Op::mffs && op != Op::mcrfs) break; // FPR only
        acc |= 4;
        break;
    }
    return acc;
}

// CR bits a `mfcr rD` feeds: GHS follows it, up to ~60 words later, with `rlwinm[.] rA, rD, sh, 31, 31` (one bit).
// Anything else reading rD first, a label or a branch before it, counts as reading all of CR; rD overwritten
// first means the value is dead.
Mask mfcr_bits(const Program& p, const FunctionInfo& f, uint32_t a, uint32_t rd) {
    const uint32_t end = f.address + f.size;
    for (uint32_t b = a + 4; b < end && b < a + 256; b += 4) {
        if (f.labels.count(b)) return kAllCr;
        const uint32_t w = p.word(b);
        const Op op = ppc::decode(w);
        if (op == Op::b || op == Op::bc || op == Op::bclr || op == Op::bcctr) return kAllCr;
        const int acc = gpr_access(w, rd);
        if (acc & 4) return kAllCr;
        if (acc & 1) {
            if (op == Op::rlwinm && ppc::mb(w) == 31 && ppc::me(w) == 31) {
                return bit(static_cast<int>((ppc::rb(w) + 31) % 32));
            }
            return kAllCr;
        }
        if (acc & 2) return 0;
    }
    return kAllCr;
}

} // namespace

// GHS far-jump veneers load CTR with a constant just before `bcctr`: `addis rX,0,hi; addi rX,rX,lo` (or `ori`),
// then `mtctr rX` and a few words that do not touch rX or CTR. Returns the target, or 0.
uint32_t constant_ctr_target(const Program& p, const FunctionInfo& f, uint32_t a) {
    for (uint32_t b = a; b > f.address && b + 24 > a;) {
        if (f.labels.count(b)) return 0;
        b -= 4;
        const uint32_t w = p.word(b);
        const Op op = ppc::decode(w);
        if (op == Op::mtspr && ppc::spr(w) == 9) {
            const uint32_t rx = ppc::rd(w);
            if (b < f.address + 8 || f.labels.count(b) || f.labels.count(b - 4)) return 0;
            const uint32_t lo = p.word(b - 4), hi = p.word(b - 8);
            const Op lo_op = ppc::decode(lo), hi_op = ppc::decode(hi);
            if (hi_op != Op::addis || ppc::rd(hi) != rx || ppc::ra(hi) != 0) return 0;
            if (ppc::rd(lo) == rx && ppc::ra(lo) == rx && lo_op == Op::addi) {
                return (static_cast<uint32_t>(ppc::simm(hi)) << 16) + static_cast<uint32_t>(ppc::simm(lo));
            }
            if (ppc::ra(lo) == rx && ppc::rd(lo) == rx && lo_op == Op::ori) {
                return (static_cast<uint32_t>(ppc::simm(hi)) << 16) | ppc::uimm(lo);
            }
            return 0;
        }
        // Between mtctr and bcctr: nothing that branches or writes CTR (a write to rX after mtctr is harmless).
        if (op == Op::b || op == Op::bc || op == Op::bclr || op == Op::bcctr || (op == Op::mtspr && ppc::spr(w) == 9)) {
            return 0;
        }
    }
    return 0;
}

namespace {

Fx effect(const Program& p, const FunctionInfo& f, uint32_t a) {
    const uint32_t w = p.word(a);
    const Op op = ppc::decode(w);
    const uint32_t end = f.address + f.size;
    Fx e;
    const auto rec = [&] { e.def |= field(0); e.use |= bit(kSo); };
    const auto oe = [&] { if (ppc::oe(w)) { e.def |= bit(kOv); e.use |= bit(kSo); e.def |= bit(kSo); } };
    const auto rc = [&] { if (ppc::rc(w)) { rec(); } };
    const auto cond = [&](uint32_t bo, uint32_t bi) {
        if (!(bo & 4)) { e.use |= bit(kCtr); e.def |= bit(kCtr); }
        if (!(bo & 0x10)) e.use |= bit(static_cast<int>(bi));
        return (bo & 0x14) != 0x14;
    };
    switch (op) {
    case Op::cmp: case Op::cmpl: case Op::cmpi: case Op::cmpli:
        e.def |= field(ppc::crfd(w)); e.use |= bit(kSo); break;
    case Op::fcmpu: case Op::fcmpo: case Op::ps_cmpu0: case Op::ps_cmpu1: case Op::ps_cmpo0: case Op::ps_cmpo1:
        e.def |= field(ppc::crfd(w)); break;
    case Op::addic: case Op::subfic: e.def |= bit(kCa); break;
    case Op::addic_rc: e.def |= bit(kCa); rec(); break;
    case Op::addc: case Op::subfc: e.def |= bit(kCa); oe(); rc(); break;
    case Op::adde: case Op::addze: case Op::addme: case Op::subfe: case Op::subfze: case Op::subfme:
        e.use |= bit(kCa); e.def |= bit(kCa); oe(); rc(); break;
    case Op::add: case Op::subf: case Op::neg: case Op::mullw: case Op::divw: case Op::divwu: oe(); rc(); break;
    case Op::sraw: case Op::srawi: e.def |= bit(kCa); rc(); break;
    case Op::mulhw: case Op::mulhwu: case Op::and_: case Op::andc: case Op::or_: case Op::orc: case Op::xor_:
    case Op::nand: case Op::nor: case Op::eqv: case Op::extsb: case Op::extsh: case Op::cntlzw:
    case Op::rlwinm: case Op::rlwnm: case Op::rlwimi: case Op::slw: case Op::srw:
        rc(); break;
    case Op::andi_rc: case Op::andis_rc: case Op::stwcx: rec(); break;
    case Op::mcrf: e.use |= field(ppc::crfs(w)); e.def |= field(ppc::crfd(w)); break;
    case Op::crand: case Op::crandc: case Op::creqv: case Op::crnand: case Op::crnor: case Op::cror:
    case Op::crorc: case Op::crxor: {
        const bool same = ppc::ra(w) == ppc::rb(w);
        // With both operands the same, crxor/crandc give 0 and creqv/crorc give 1 whatever the bit holds.
        const bool constant = same && (op == Op::crxor || op == Op::crandc || op == Op::creqv || op == Op::crorc);
        if (!constant) e.use |= bit(static_cast<int>(ppc::ra(w))) | bit(static_cast<int>(ppc::rb(w)));
        e.def |= bit(static_cast<int>(ppc::rd(w)));
        break;
    }
    case Op::mfcr: e.use |= mfcr_bits(p, f, a, ppc::rd(w)); break;
    case Op::mtcrf:
        for (uint32_t i = 0; i < 8; ++i) if (ppc::crm(w) & (0x80u >> i)) e.def |= field(i);
        break;
    case Op::mcrxr:
        e.use |= bit(kSo) | bit(kOv) | bit(kCa);
        e.def |= field(ppc::crfd(w)) | bit(kSo) | bit(kOv) | bit(kCa);
        break;
    case Op::mfspr:
        if (ppc::spr(w) == 1) e.use |= bit(kSo) | bit(kOv) | bit(kCa);
        if (ppc::spr(w) == 9) e.use |= bit(kCtr);
        break;
    case Op::mtspr:
        if (ppc::spr(w) == 1) e.def |= bit(kSo) | bit(kOv) | bit(kCa);
        if (ppc::spr(w) == 9) e.def |= bit(kCtr);
        break;
    case Op::b: case Op::bc: {
        const uint32_t bo = op == Op::b ? 0x14 : ppc::rd(w);
        e.cond = cond(bo, ppc::ra(w));
        const uint32_t t = p.branch_destination(a, w);
        e.target = t;
        if (ppc::lk(w)) {
            if (t != a + 4) e.kind = Kind::Call; // bl to the next word only reads the PC into LR
        } else if (t >= f.address && t < end) {
            e.kind = Kind::Local;
        } else {
            e.kind = Kind::Tail;
        }
        break;
    }
    case Op::bclr: case Op::bcctr: {
        e.cond = cond(ppc::rd(w), ppc::ra(w));
        if (op == Op::bcctr) e.use |= bit(kCtr);
        if (ppc::lk(w)) e.kind = Kind::CallIndirect;
        else e.kind = op == Op::bcctr ? Kind::TailIndirect : Kind::Return;
        if (op == Op::bcctr && !e.cond && f.switch_targets.empty()) {
            if (const uint32_t t = constant_ctr_target(p, f, a); t && p.entries.count(t)) {
                e.target = t;
                e.kind = ppc::lk(w) ? Kind::Call : Kind::Tail;
            }
        }
        break;
    }
    case Op::tw: if (ppc::rd(w) == 31) e.kind = Kind::End; break;
    case Op::sc: case Op::rfi: case Op::invalid: case Op::count:
    case Op::tdi: case Op::mfmsr: case Op::mtmsr: case Op::mfsr: case Op::mtsr: case Op::mfsrin: case Op::mtsrin:
    case Op::tlbie: case Op::tlbsync: case Op::eciwx: case Op::ecowx: case Op::mffs: case Op::mtfsf: case Op::mtfsfi:
    case Op::mtfsb0: case Op::mtfsb1: case Op::mcrfs:
        e.kind = Kind::End; break; // the generator emits cafe_ppc_illegal
    default: break;
    }
    // Record forms of FP instructions are illegal in the generator too.
    if (ppc::has_record_form(op) && ppc::rc(w) && op >= Op::fadd) e.kind = Kind::End;
    return e;
}

struct Body {
    std::vector<Fx> fx;
    bool falls_off = false;
};

} // namespace

Flow flow(const Program& program, const FunctionInfo& function, uint32_t a) {
    const Fx e = effect(program, function, a);
    static_assert(static_cast<int>(Kind::End) == static_cast<int>(FlowKind::End));
    return Flow{static_cast<FlowKind>(e.kind), e.target, e.cond};
}

Mask Summary::need(const Program& p, uint32_t target) const {
    (void)p;
    const auto it = need_in.find(target);
    return it == need_in.end() ? 0 : it->second;
}

Summary analyze(const Program& program) {
    const size_t nf = program.functions.size();
    Summary s;
    s.exports.assign(nf, 0);
    s.written.assign(nf, 0);
    std::vector<Body> bodies(nf);
    uint64_t oe = 0, sets_so = 0;
    // Only bodies with a reachable entry are generated (recompile_main); the others neither run nor call anything.
    std::vector<char> live(nf, 0);
    for (const auto& [addr, entry] : program.entries) {
        if (entry.reachable) live[entry.function] = 1;
    }
    for (size_t i = 0; i < nf; ++i) {
        const FunctionInfo& f = program.functions[i];
        Body& b = bodies[i];
        if (!live[i]) continue;
        b.fx.reserve(f.size / 4);
        for (uint32_t a = f.address; a < f.address + f.size; a += 4) {
            b.fx.push_back(effect(program, f, a));
            s.written[i] |= b.fx.back().def & kTracked;
            if (b.fx.back().use & field(1)) {
                auto& v = s.cr1_readers[ppc::op_name(ppc::decode(program.word(a)))];
                if (v.size() < 12) v.push_back(a);
                ++s.cr1_reader_count[ppc::op_name(ppc::decode(program.word(a)))];
            }
            if (b.fx.back().def & bit(kOv)) ++oe;
            if (b.fx.back().def & bit(kSo)) ++sets_so;
            if (b.fx.back().def & (kAllCr & ~kTracked)) {
                throw std::runtime_error("reg diet: the code writes CR2-CR7 at " + std::to_string(a));
            }
        }
        b.falls_off = f.size >= 4 && program.falls_off_end(f);
        s.need_in[f.address] = 0;
        for (uint32_t e : f.alternate_entries) s.need_in[e] = 0;
    }
    if (oe || sets_so) throw std::runtime_error("reg diet: the code can set XER[SO]/[OV]; it assumes they stay 0");

    // Entries whose address is stored somewhere (a relocation other than REL24): the only ones an indirect call or
    // jump can reach (Program::analyze uses the same bound for reachability).
    std::vector<uint32_t> taken;
    for (const auto& r : program.image.relocations) {
        if (r.type == rpx::kRPpcRel24 || r.symbol >= program.image.symbols.size()) continue;
        const uint32_t t = program.image.symbols[r.symbol].value + static_cast<uint32_t>(r.addend);
        if (s.need_in.count(t)) taken.push_back(t);
    }
    s.address_taken = taken.size();

    const auto body_of = [&](uint32_t target) -> long {
        const auto it = program.entries.find(target);
        return it == program.entries.end() ? -1 : static_cast<long>(it->second.function);
    };

    std::vector<Mask> in;
    bool changed = true;
    while (changed) {
        changed = false;
        ++s.iterations;
        for (size_t i = 0; i < nf; ++i) {
            const FunctionInfo& f = program.functions[i];
            const Body& b = bodies[i];
            const size_t n = b.fx.size();
            if (n == 0) continue;
            const uint32_t end = f.address + f.size;
            const Mask exp = s.exports[i] | s.all_export;
            const Mask fall_end = b.falls_off ? s.need(program, end) : 0;
            in.assign(n, 0);
            bool local = true;
            while (local) {
                local = false;
                for (size_t k = n; k-- > 0;) {
                    const Fx& e = b.fx[k];
                    const Mask next = k + 1 < n ? in[k + 1] : fall_end;
                    Mask out = 0;
                    switch (e.kind) {
                    case Kind::None: out = next; break;
                    case Kind::Local: out = in[(e.target - f.address) / 4] | (e.cond ? next : 0); break;
                    case Kind::Call: out = s.need(program, e.target) | (e.cond ? next : next & ~kTracked); break;
                    // EABI on indirect edges: the callee reads nothing tracked (cr1.eq of varargs is stored by policy).
                    case Kind::CallIndirect: out = e.cond ? next : next & ~kTracked; break;
                    case Kind::Tail: out = s.need(program, e.target) | (e.cond ? next : 0); break;
                    case Kind::TailIndirect:
                        out = e.cond ? next : 0;
                        for (uint32_t t : f.switch_targets) out |= in[(t - f.address) / 4];
                        break;
                    case Kind::Return: out = exp | (e.cond ? next : 0); break;
                    case Kind::End: out = 0; break;
                    }
                    const Mask v = e.use | (out & ~e.def);
                    if (v != in[k]) { in[k] = v; local = true; }
                }
            }
            const auto grow = [&](Mask& dst, Mask m) {
                if ((dst | m) != dst) { dst |= m; changed = true; }
            };
            grow(s.need_in[f.address], in[0] & kTracked);
            for (uint32_t e : f.alternate_entries) grow(s.need_in[e], in[(e - f.address) / 4] & kTracked);
            for (size_t k = 0; k < n; ++k) {
                const Fx& e = b.fx[k];
                const uint32_t a = f.address + static_cast<uint32_t>(k * 4);
                if (e.kind == Kind::Call || e.kind == Kind::CallIndirect) {
                    const Mask m = (k + 1 < n ? in[k + 1] : fall_end) & kTracked;
                    if (m) {
                        Mask& slot = s.after_call[a];
                        if ((slot | m) != slot) slot |= m;
                        if (e.kind == Kind::CallIndirect) {
                            if (s.iterations == 1) s.indirect_after.push_back({a, m});
                        } else if (const long h = body_of(e.target); h >= 0) {
                            grow(s.exports[static_cast<size_t>(h)], m);
                        } else if (s.iterations == 1) {
                            s.after_import.push_back(a);
                        }
                    }
                } else if (e.kind == Kind::Tail && exp) {
                    if (const long h = body_of(e.target); h >= 0) grow(s.exports[static_cast<size_t>(h)], exp);
                } else if (e.kind == Kind::TailIndirect && exp) {
                    s.indirect_tail[a] |= exp;
                }
            }
            if (b.falls_off && exp) {
                if (const long h = body_of(end); h >= 0) grow(s.exports[static_cast<size_t>(h)], exp);
            }
        }

    }
    // What an indirect call stores by policy: CR1 (varargs) and CTR (the runtime names an unimplemented export by it).
    s.indirect_need = field(1) | bit(kCtr);
    for (uint32_t t : taken) {
        const Mask m = s.need_in[t] & ~field(1);
        if (m) s.taken_need[t] = m;
    }
    for (const auto& [a, m] : s.after_call) (void)a, (void)m;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// Phase B analysis (G168). See regdiet.h.
namespace {

struct GFx {
    GMask use = 0, def = 0;
    bool unknown = false;
};

GMask from_reg(uint32_t r) { return ~GMask{0} << r; } // r..r31 (lmw/stmw)
GMask string_regs(uint32_t r, uint32_t nb) {          // lswi/stswi: ceil(NB/4) registers from r, wrapping
    const uint32_t n = ((nb ? nb : 32) + 3) / 4;
    GMask m = 0;
    for (uint32_t i = 0; i < n; ++i) m |= gbit((r + i) % 32);
    return m;
}

GFx gpr_fx(uint32_t w) {
    const Op op = ppc::decode(w);
    const uint32_t d = ppc::rd(w), a = ppc::ra(w), b = ppc::rb(w);
    const GMask A = gbit(a), A0 = a ? gbit(a) : 0, B = gbit(b), D = gbit(d);
    GFx g;
    switch (op) {
    case Op::addi: case Op::addis: g.use = A0; g.def = D; break;
    case Op::addic: case Op::addic_rc: case Op::subfic: case Op::mulli: g.use = A; g.def = D; break;
    case Op::add: case Op::addc: case Op::adde: case Op::subf: case Op::subfc: case Op::subfe: case Op::mullw:
    case Op::mulhw: case Op::mulhwu: case Op::divw: case Op::divwu:
        g.use = A | B; g.def = D; break;
    case Op::addze: case Op::addme: case Op::subfze: case Op::subfme: case Op::neg: g.use = A; g.def = D; break;
    case Op::cmp: case Op::cmpl: g.use = A | B; break;
    case Op::cmpi: case Op::cmpli: g.use = A; break;
    case Op::and_: case Op::andc: case Op::or_: case Op::orc: case Op::xor_: case Op::nand: case Op::nor:
    case Op::eqv: case Op::slw: case Op::srw: case Op::sraw: case Op::rlwnm:
        g.use = D | B; g.def = A; break;
    case Op::andi_rc: case Op::andis_rc: case Op::ori: case Op::oris: case Op::xori: case Op::xoris:
    case Op::extsb: case Op::extsh: case Op::cntlzw: case Op::rlwinm: case Op::srawi:
        g.use = D; g.def = A; break;
    case Op::rlwimi: g.use = D | A; g.def = A; break;
    case Op::lbz: case Op::lhz: case Op::lha: case Op::lwz: g.use = A0; g.def = D; break;
    case Op::lbzu: case Op::lhzu: case Op::lhau: case Op::lwzu: g.use = A; g.def = D | A; break;
    case Op::lbzx: case Op::lhzx: case Op::lhax: case Op::lwzx: case Op::lhbrx: case Op::lwbrx: case Op::lwarx:
        g.use = A0 | B; g.def = D; break;
    case Op::lbzux: case Op::lhzux: case Op::lhaux: case Op::lwzux: g.use = A | B; g.def = D | A; break;
    case Op::stb: case Op::sth: case Op::stw: g.use = D | A0; break;
    case Op::stbu: case Op::sthu: case Op::stwu: g.use = D | A; g.def = A; break;
    case Op::stbx: case Op::sthx: case Op::stwx: case Op::sthbrx: case Op::stwbrx: case Op::stwcx:
        g.use = D | A0 | B; break;
    case Op::stbux: case Op::sthux: case Op::stwux: g.use = D | A | B; g.def = A; break;
    case Op::lmw: g.use = A0; g.def = from_reg(d); break;
    case Op::stmw: g.use = from_reg(d) | A0; break;
    case Op::lswi: g.use = A0; g.def = string_regs(d, b); break;
    case Op::stswi: g.use = string_regs(d, b) | A0; break;
    case Op::lfs: case Op::lfd: case Op::stfs: case Op::stfd: case Op::psq_l: case Op::psq_st: g.use = A0; break;
    case Op::lfsu: case Op::lfdu: case Op::stfsu: case Op::stfdu: case Op::psq_lu: case Op::psq_stu:
        g.use = A; g.def = A; break;
    case Op::lfsx: case Op::lfdx: case Op::stfsx: case Op::stfdx: case Op::stfiwx: case Op::psq_lx: case Op::psq_stx:
    case Op::dcbf: case Op::dcbi: case Op::dcbst: case Op::dcbt: case Op::dcbtst: case Op::dcbz: case Op::dcbz_l:
    case Op::icbi:
        g.use = A0 | B; break;
    case Op::lfsux: case Op::lfdux: case Op::stfsux: case Op::stfdux: case Op::psq_lux: case Op::psq_stux:
        g.use = A | B; g.def = A; break;
    case Op::mfspr: case Op::mftb: case Op::mfcr: case Op::mfmsr: case Op::mfsr: g.def = D; break;
    case Op::mfsrin: g.use = B; g.def = D; break;
    case Op::mtspr: case Op::mtcrf: case Op::mtmsr: case Op::mtsr: g.use = D; break;
    case Op::mtsrin: g.use = D | B; break;
    case Op::tw: g.use = A | B; break;
    case Op::twi: case Op::tdi: g.use = A; break;
    case Op::eciwx: g.use = A0 | B; g.def = D; break;
    case Op::ecowx: g.use = D | A0 | B; break;
    case Op::tlbie: g.use = B; break;
    case Op::lswx: case Op::stswx:
        g.unknown = true; g.use = ~GMask{0}; break;
    case Op::invalid: case Op::count:
        g.unknown = true; break; // cafe_ppc_illegal: the generator stores everything written there

    default: break; // branches, CR ops, sync, FP and paired-single arithmetic: no GPR
    }
    return g;
}

// Abstract value of a GPR for the EABI check: unknown, the caller's value of register v, or the entry r1 plus v.
struct AV {
    uint8_t k = 0; // 0 unknown, 1 entry value of GPR v, 2 entry r1 + v, 3 constant v
    int32_t v = 0;
    bool operator==(const AV& o) const { return k == o.k && (k == 0 || v == o.v); }
    bool operator!=(const AV& o) const { return !(*this == o); }
};

struct AState {
    bool reached = false;
    AV r[32];
    GMask may_entry = 0;            // may hold a caller's r14-r31 (also copies)
    std::map<int32_t, AV> slot;     // frame words by offset from the entry r1
};

bool merge_into(AState& dst, const AState& src) {
    if (!src.reached) return false;
    if (!dst.reached) { dst = src; return true; }
    bool changed = false;
    for (int i = 0; i < 32; ++i) {
        if (dst.r[i] != src.r[i] && dst.r[i].k != 0) { dst.r[i] = AV{}; changed = true; }
    }
    if ((dst.may_entry | src.may_entry) != dst.may_entry) { dst.may_entry |= src.may_entry; changed = true; }
    for (auto it = dst.slot.begin(); it != dst.slot.end();) {
        const auto o = src.slot.find(it->first);
        if (o == src.slot.end() || o->second != it->second) { it = dst.slot.erase(it); changed = true; }
        else ++it;
    }
    return changed;
}

bool is_frame_store(Op op) {
    switch (op) {
    case Op::stb: case Op::sth: case Op::stw: case Op::stbu: case Op::sthu: case Op::stwu:
    case Op::stfs: case Op::stfd: case Op::stfsu: case Op::stfdu: case Op::psq_st: case Op::psq_stu:
        return true;
    default: return false;
    }
}

int popcount(GMask m) { return __builtin_popcount(m); }

} // namespace

namespace {
int store_size(Op op) {
    switch (op) {
    case Op::stb: case Op::stbu: return 1;
    case Op::sth: case Op::sthu: return 2;
    case Op::stfd: case Op::stfdu: case Op::psq_st: case Op::psq_stu: return 8;
    default: return 4;
    }
}

// Abstract transfer of one instruction without control flow. `saved`: the caller's r14-r31 it stores to the frame
// with their entry value (a save, not a read).
AState astep(const AState& cur, uint32_t w, const GFx& g, GMask& saved) {
    const Op op = ppc::decode(w);
    const uint32_t rd = ppc::rd(w), ra = ppc::ra(w), rb = ppc::rb(w);
    const bool frame_base = ra != 0 && cur.r[ra].k == 2;
    const auto entry_of = [&](uint32_t r) { return cur.r[r] == AV{1, static_cast<int32_t>(r)}; };
    saved = 0;
    if (frame_base && (op == Op::stw || op == Op::stwu) && rd >= 14 && rd != ra && entry_of(rd)) saved = gbit(rd);
    if (frame_base && op == Op::stmw) {
        for (uint32_t r = std::max<uint32_t>(rd, 14); r < 32; ++r) if (r != ra && entry_of(r)) saved |= gbit(r);
    }
    const bool copy = op == Op::or_ && rd == rb;
    AState nxt = cur;
    const auto av = [&](uint32_t r) { return cur.r[r]; };
    for (uint32_t r = 0; r < 32; ++r) if (g.def & gbit(r)) nxt.r[r] = AV{};
    GMask copied = 0;
    if (copy) { nxt.r[ra] = av(rd); if (cur.may_entry & gbit(rd)) copied |= gbit(ra); }
    // Constants and frame addresses (large frames: `lis/addi r12` + `stwux r1,r1,r12`, `addis r12,r1,hi`).
    const auto u32 = [](int64_t v) { return static_cast<int32_t>(static_cast<uint32_t>(v)); };
    if (op == Op::addi || op == Op::addis) {
        const int64_t imm = op == Op::addi ? ppc::simm(w) : static_cast<int64_t>(ppc::simm(w)) * 65536;
        if (ra == 0) nxt.r[rd] = AV{3, u32(imm)};
        else if (av(ra).k == 2 || av(ra).k == 3) nxt.r[rd] = AV{av(ra).k, u32(av(ra).v + imm)};
    }
    if (op == Op::ori && av(rd).k == 3) nxt.r[ra] = AV{3, u32(static_cast<uint32_t>(av(rd).v) | ppc::uimm(w))};
    if (op == Op::add && ((av(ra).k == 2 && av(rb).k == 3) || (av(ra).k == 3 && av(rb).k == 2))) {
        nxt.r[rd] = AV{2, u32(int64_t{av(ra).v} + av(rb).v)};
    }
    if (frame_base) {
        const int32_t off = av(ra).v + ppc::simm(w);
        if (is_frame_store(op) || op == Op::stmw) {
            const int32_t size = op == Op::stmw ? 4 * static_cast<int32_t>(32 - rd) : store_size(op);
            for (int32_t o = off - 3; o < off + size; ++o) nxt.slot.erase(o);
        }
        if (op == Op::stw || op == Op::stwu) nxt.slot[off] = av(rd);
        else if (op == Op::stmw) {
            for (uint32_t r = rd; r < 32; ++r) nxt.slot[off + 4 * static_cast<int32_t>(r - rd)] = av(r);
        }
        if (op == Op::stwu) nxt.r[ra] = AV{2, off};
        if (op == Op::lwz || op == Op::lwzu) {
            const auto it = cur.slot.find(off);
            nxt.r[rd] = it == cur.slot.end() ? AV{} : it->second;
            if (it != cur.slot.end() && it->second.k == 1 && it->second.v >= 14 &&
                static_cast<uint32_t>(it->second.v) != rd) {
                copied |= gbit(rd);
            }
            if (op == Op::lwzu) nxt.r[ra] = AV{2, off};
        } else if (op == Op::lmw) {
            for (uint32_t r = rd; r < 32; ++r) {
                const auto it = cur.slot.find(off + 4 * static_cast<int32_t>(r - rd));
                nxt.r[r] = it == cur.slot.end() ? AV{} : it->second;
                if (it != cur.slot.end() && it->second.k == 1 && it->second.v >= 14 &&
                    static_cast<uint32_t>(it->second.v) != r) {
                    copied |= gbit(r);
                }
            }
        }
    } else if (op == Op::stwux && ra == 1 && av(1).k == 2 && av(rb).k == 3) {
        // Large frame: `stwux r1,r1,r12` with a constant r12.
        const int32_t off = u32(int64_t{av(1).v} + av(rb).v);
        nxt.slot[off] = av(rd);
        nxt.r[1] = AV{2, off};
    } else if (op == Op::stwux && ra == 1) {
        // GHS stack alignment (`stwux r11,r1,r12`, r12 = -(r1 & 15)): below r1, not the save area.
    } else if (op == Op::stwx || op == Op::stwux || op == Op::stbx || op == Op::sthx ||
               op == Op::stfdx || op == Op::stfsx || op == Op::psq_stx) {
        // Indexed store into the frame (a local array): assumed not to reach the saved registers or the back chain.
        if ((ra && cur.r[ra].k == 2) || cur.r[rb].k == 2) {
            for (auto it = nxt.slot.begin(); it != nxt.slot.end();) {
                const bool keep = (it->second.k == 1 && it->second.v >= 14) || it->second.k == 2;
                it = keep ? std::next(it) : nxt.slot.erase(it);
            }
        }
    }
    if (op == Op::lwz && rd == 1 && ra == 1 && ppc::simm(w) == 0 && nxt.r[1].k != 2) nxt.r[1] = AV{2, 0};
    nxt.may_entry = (cur.may_entry & ~g.def) | copied;
    return nxt;
}

// Straight-line helpers (GHS savegpr/restgpr and the like): from an entry to an unconditional blr, only frame
// loads/stores, addi, mr, mfspr/mtspr. Their words (without the blr), by entry.
std::unordered_map<uint32_t, std::vector<uint32_t>> find_helpers(const Program& p) {
    std::unordered_map<uint32_t, std::vector<uint32_t>> h;
    for (const auto& [addr, entry] : p.entries) {
        if (!entry.reachable) continue;
        const FunctionInfo& f = p.functions[entry.function];
        std::vector<uint32_t> words;
        bool ok = false;
        int jumps = 0;
        for (uint32_t a = addr; words.size() < 64; a += 4) {
            const FunctionInfo* g = p.function_containing(a);
            if (!g || g->size == 0) break;
            const uint32_t w = p.word(a);
            if (w == 0x4E800020u) { ok = !words.empty(); break; }
            const Op op = ppc::decode(w);
            if (op == Op::b && !ppc::lk(w) && jumps < 4) { // `b` into the shared helper: follow it
                ++jumps;
                a = p.branch_destination(a, w) - 4;
                continue;
            }
            const bool fp_frame = op == Op::stfd || op == Op::lfd || op == Op::stfs || op == Op::lfs ||
                                  op == Op::psq_st || op == Op::psq_l;
            if (op != Op::lwz && op != Op::stw && op != Op::stwu && op != Op::stmw && op != Op::lmw &&
                op != Op::addi && op != Op::mfspr && op != Op::mtspr && !fp_frame &&
                !(op == Op::or_ && ppc::rd(w) == ppc::rb(w) && !ppc::rc(w))) {
                break;
            }
            if ((op == Op::mtspr || op == Op::mfspr) && ppc::spr(w) != 8) break;
            words.push_back(w);
        }
        if (ok) h[addr] = std::move(words);
    }
    return h;
}
} // namespace

GprSummary analyze_gpr(const Program& program) {
    const size_t nf = program.functions.size();
    GprSummary s;
    s.exports.assign(nf, 0);
    s.written.assign(nf, 0);
    s.nonvol_live_across_call.assign(20, 0);
    std::vector<char> live(nf, 0);
    for (const auto& [addr, entry] : program.entries) if (entry.reachable) live[entry.function] = 1;

    std::vector<std::vector<Fx>> fx(nf);
    std::vector<std::vector<GFx>> gx(nf);
    std::vector<char> falls(nf, 0);
    for (size_t i = 0; i < nf; ++i) {
        if (!live[i]) continue;
        const FunctionInfo& f = program.functions[i];
        for (uint32_t a = f.address; a < f.address + f.size; a += 4) {
            fx[i].push_back(effect(program, f, a));
            GFx g = gpr_fx(program.word(a));
            if (fx[i].back().kind == Kind::End) g.use = 0; // trap/illegal: the generator stores everything written
            if (g.unknown) ++s.unknown_ops[ppc::op_name(ppc::decode(program.word(a)))];
            gx[i].push_back(g);
            s.written[i] |= g.def;
            if (g.def & gbit(1)) ++s.r1_writes;
        }
        falls[i] = f.size >= 4 && program.falls_off_end(f);
        s.need_in[f.address] = 0;
        for (uint32_t e : f.alternate_entries) s.need_in[e] = 0;
    }
    const auto body_of = [&](uint32_t t) -> long {
        const auto it = program.entries.find(t);
        return it == program.entries.end() ? -1 : static_cast<long>(it->second.function);
    };
    const auto helpers = find_helpers(program);
    s.helpers = helpers.size();
    // Registers an entry may hand back changed (value at some exit != value at entry), including what its callees
    // change. Imports and code with no entry: the EABI volatile set.
    std::unordered_map<uint32_t, GMask>& clob = s.clobber;
    for (const auto& [a, m] : s.need_in) clob[a] = 0, (void)m;
    bool eabi_callees = false; // seeds report: callees assumed to follow the EABI
    const auto clob_of = [&](uint32_t t) -> GMask {
        const auto it = clob.find(t);
        // r1/r2/r13 are assumed back to their entry values after any call (EABI; the analysis cannot always prove
        // it through alignment or shared epilogues: those entries are listed in the report as r1 seeds).
        const GMask c = (it == clob.end() ? kGVolatile : it->second) & ~(gbit(1) | gbit(2) | gbit(13));
        return eabi_callees ? c & kGVolatile : c;
    };

    // Liveness state (filled later; the recording forward pass reads it).
    using L = uint64_t;
    std::vector<std::vector<L>> lin(nf);
    std::vector<std::vector<GMask>> ignore(nf); // uses that only save a caller's r14-r31 to the frame
    std::unordered_map<uint32_t, L> nin;
    constexpr L kPolicy = L{kGArgs} << 32;
    const auto need64 = [&](uint32_t t) -> L {
        const auto it = nin.find(t);
        return it == nin.end() ? kPolicy : it->second;
    };
    const auto need = [&](uint32_t t) -> GMask { const L m = need64(t); return static_cast<GMask>(m | (m >> 32)); };
    const auto live_e = [](L m) { return static_cast<GMask>(m); };

    // Forward abstract interpretation of one body, per entry. Without `record` it computes the entries' clobber sets
    // and the save-only uses; with it, the checks and the costs (needs the liveness).
    const auto forward = [&](size_t i, bool record, std::vector<std::pair<uint32_t, GMask>>& clob_out) {
        const auto& e = fx[i];
        const size_t n = e.size();
        const FunctionInfo& f = program.functions[i];
        const uint32_t end = f.address + f.size;
        std::vector<GMask> ign_and(n, ~GMask{0});
        std::vector<char> visited(n, 0);
        std::vector<uint32_t> starts{f.address};
        for (uint32_t a : f.alternate_entries) starts.push_back(a);
        const GMask exp_store = s.exports[i] | kGReturn; // r3/r4 always handed back (natives, indirect callers)
        const GMask wr = s.written[i];
        GprCost body_cost;
        std::vector<GMask> lloc;
        if (record) {
            // Today's cost, local liveness with calls and exits as barriers: what GCC reloads after a call.
            lloc.assign(n, 0);
            for (bool loop = true; loop;) {
                loop = false;
                for (size_t k = n; k-- > 0;) {
                    const Fx& x = e[k];
                    const GMask next = k + 1 < n ? lloc[k + 1] : 0;
                    GMask out = 0;
                    switch (x.kind) {
                    case Kind::None: out = next; break;
                    case Kind::Local: out = lloc[(x.target - f.address) / 4] | (x.cond ? next : 0); break;
                    case Kind::TailIndirect:
                        out = x.cond ? next : 0;
                        for (uint32_t t : f.switch_targets) out |= lloc[(t - f.address) / 4];
                        break;
                    default: out = x.cond ? next : 0; break;
                    }
                    const bool barrier = x.kind == Kind::Call || x.kind == Kind::CallIndirect;
                    const GMask v = barrier ? 0 : gx[i][k].use | (out & ~gx[i][k].def);
                    if (v != lloc[k]) { lloc[k] = v; loop = true; }
                }
            }
        }
        const GMask fall_end_e = falls[i] ? live_e(need64(end)) : 0;
        for (uint32_t start : starts) {
            std::map<uint32_t, AState> at_label;
            std::map<uint32_t, GMask> dirty_label;
            GMask exit_clob = 0;
            bool stable = false;
            for (int pass = 0; pass < 1000; ++pass) {
                bool grew = false;
                const bool rec = stable;
                exit_clob = 0;
                AState cur;
                GMask dirty = 0;
                bool have = false;
                for (size_t k = 0; k < n; ++k) {
                    const uint32_t a = f.address + static_cast<uint32_t>(k * 4);
                    if (a == start) {
                        AState init;
                        init.reached = true;
                        for (int r = 0; r < 32; ++r) init.r[r] = AV{1, r};
                        init.r[1] = AV{2, 0};
                        if (have) merge_into(init, cur);
                        cur = init;
                        have = true;
                    }
                    if (f.labels.count(a)) {
                        AState& Ls = at_label[a];
                        GMask& DL = dirty_label[a];
                        if (have) {
                            if (merge_into(Ls, cur)) grew = true;
                            if ((DL | dirty) != DL) { DL |= dirty; grew = true; }
                        }
                        cur = Ls;
                        dirty = DL;
                        have = Ls.reached;
                    }
                    if (!have) continue;
                    const Fx& x = e[k];
                    const GFx& g = gx[i][k];
                    const uint32_t w = program.word(a);
                    const Op op = ppc::decode(w);
                    const uint32_t rd = ppc::rd(w), ra = ppc::ra(w), rb = ppc::rb(w);
                    const auto entry_of = [&](uint32_t r) { return cur.r[r] == AV{1, static_cast<int32_t>(r)}; };
                    const bool frame_base = ra != 0 && cur.r[ra].k == 2;
                    GMask saved = 0;
                    AState nxt = astep(cur, w, g, saved);
                    if (rec) { ign_and[k] &= saved; visited[k] = 1; }
                    // A saved caller value read back into another register and used: a real read the liveness
                    // cannot see (it went through memory).
                    const bool copy = op == Op::or_ && rd == rb;
                    GMask bad = g.use & cur.may_entry;
                    if (copy) bad &= ~gbit(rd);
                    if (frame_base && (op == Op::stw || op == Op::stmw)) bad = 0; // spilled again: still just a copy
                    if (bad && rec && record) s.reads_caller_nonvol[a] |= bad;
                    (void)rb;
                    const auto diff_of = [](const AState& st) {
                        GMask m = 0;
                        if (st.r[1] != AV{2, 0}) m |= gbit(1);
                        for (uint32_t r = 0; r < 32; ++r) {
                            if (r != 1 && st.r[r] != AV{1, static_cast<int32_t>(r)}) m |= gbit(r);
                        }
                        return m;
                    };
                    const auto diff = [&] { return diff_of(cur); };
                    (void)entry_of;
                    GMask ndirty = dirty | g.def;

                    // Control flow, clobbers and costs.
                    const GMask next_live = k + 1 < n ? live_e(lin[i].empty() ? 0 : lin[i][k + 1]) : fall_end_e;
                    const auto add = [&](const char* kind, GMask base_store, GMask base_reload, GMask diet_store,
                                         GMask diet_store_eabi, GMask diet_store_static, GMask diet_reload) {
                        if (!rec || !record || start != f.address) return; // costs once per body
                        for (GprCost* c : {&s.cost[kind], &body_cost}) {
                            ++c->sites;
                            c->base_store += static_cast<uint64_t>(popcount(base_store));
                            c->base_reload += static_cast<uint64_t>(popcount(base_reload));
                            c->diet_store += static_cast<uint64_t>(popcount(diet_store & ~gbit(1)));
                            c->diet_store_eabi += static_cast<uint64_t>(popcount(diet_store_eabi & ~gbit(1)));
                            c->diet_store_static += static_cast<uint64_t>(popcount(diet_store_static & ~gbit(1)));
                            c->diet_reload += static_cast<uint64_t>(popcount(diet_reload));
                        }
                    };
                    switch (x.kind) {
                    case Kind::Call: case Kind::CallIndirect: {
                        const long h = x.kind == Kind::Call ? body_of(x.target) : -1;
                        const GMask c = x.kind == Kind::Call ? clob_of(x.target) : kGVolatile;
                        const GMask nd = x.kind == Kind::Call ? need(x.target) : kGArgs;
                        const GMask after = next_live & c;
                        if (rec && record) {
                            if (after) s.after_call[a] |= after;
                            if (h < 0 && (next_live & kGVolatile & ~kGReturn)) {
                                (x.kind == Kind::Call ? s.after_import : s.after_indirect)[a] |= next_live & kGVolatile & ~kGReturn;
                            }
                            if (h >= 0 && (next_live & kGVolatile & ~c & ~kGReturn)) ++s.ipa_volatile_sites;
                            if (start == f.address && !x.cond) {
                                const int across = popcount(next_live & ~c);
                                ++s.nonvol_live_across_call[static_cast<size_t>(std::min(across, 19))];
                            }
                        }
                        add(x.kind == Kind::Call ? (h >= 0 ? "call" : "call import") : "call indirect", dirty,
                            record && k + 1 < n ? lloc[k + 1] : 0, dirty & nd, dirty & (nd | kGArgs), wr & (nd | kGArgs), after);
                        if (const auto hp = helpers.find(x.target); x.kind == Kind::Call && hp != helpers.end()) {
                            GMask hs = 0;
                            for (uint32_t hw : hp->second) { GMask sv = 0; nxt = astep(nxt, hw, gpr_fx(hw), sv); hs |= sv; }
                            if (rec) ign_and[k] &= hs | ~kGNonVolatile;
                            if (!x.cond) ndirty = 0;
                            break;
                        }
                        if (rec) ign_and[k] &= ~kGNonVolatile;
                        for (uint32_t r = 0; r < 32; ++r) if (c & gbit(r)) nxt.r[r] = AV{};
                        nxt.may_entry &= ~c;
                        if (!x.cond) ndirty = 0;
                        break;
                    }
                    case Kind::Tail:
                        if (const auto hp = helpers.find(x.target); hp != helpers.end()) {
                            AState st = nxt;
                            GMask hs = 0;
                            for (uint32_t hw : hp->second) { GMask sv = 0; st = astep(st, hw, gpr_fx(hw), sv); hs |= sv; }
                            if (rec) ign_and[k] &= hs | ~kGNonVolatile;
                            exit_clob |= diff_of(st);
                        } else {
                            if (rec) ign_and[k] &= ~kGNonVolatile;
                            exit_clob |= diff() | clob_of(x.target);
                        }
                        add("tail", dirty, 0, dirty & need(x.target), dirty & (need(x.target) | kGArgs),
                            wr & (need(x.target) | kGArgs), 0);
                        if (!x.cond) have = false;
                        break;
                    case Kind::TailIndirect:
                        if (f.switch_targets.empty()) {
                            exit_clob |= diff() | kGVolatile;
                            add("tail indirect", dirty, 0, dirty & kGArgs, dirty & kGArgs, wr & kGArgs, 0);
                            if (rec && record && (s.exports[i] & ~kGReturn)) s.indirect_tail_export[a] = s.exports[i] & ~kGReturn;
                        }
                        for (uint32_t t : f.switch_targets) {
                            if (merge_into(at_label[t], nxt)) grew = true;
                            GMask& DL = dirty_label[t];
                            if ((DL | ndirty) != DL) { DL |= ndirty; grew = true; }
                        }
                        if (!x.cond) have = false;
                        break;
                    case Kind::Return:
                        exit_clob |= diff();
                        add("return", dirty, 0, dirty & exp_store, dirty & exp_store, wr & exp_store, 0);
                        if (rec && record) {
                            const GMask ret = cur.may_entry & exp_store;
                            if (ret) s.reads_caller_nonvol[a] |= ret;
                        }
                        if (!x.cond) have = false;
                        break;
                    case Kind::Local: {
                        if (merge_into(at_label[x.target], nxt)) grew = true;
                        GMask& DL = dirty_label[x.target];
                        if ((DL | ndirty) != DL) { DL |= ndirty; grew = true; }
                        if (!x.cond) have = false;
                        break;
                    }
                    case Kind::End: have = false; break;
                    case Kind::None: break;
                    }
                    cur = nxt;
                    dirty = ndirty;
                }
                // Falling off the end right after an unconditional call: the callee does not return (GHS puts
                // nothing after a call to abort/assert). Not an exit.
                const bool noreturn_fall = n > 0 && e[n - 1].kind == Kind::Call && !e[n - 1].cond;
                if (have && falls[i] && !noreturn_fall) {
                    AState st = cur;
                    if (const auto hp = helpers.find(end); hp != helpers.end()) {
                        for (uint32_t hw : hp->second) { GMask sv = 0; st = astep(st, hw, gpr_fx(hw), sv); }
                    } else {
                        exit_clob |= clob_of(end);
                    }
                    for (uint32_t r = 0; r < 32; ++r) {
                        if (r == 1 ? st.r[1] != AV{2, 0} : st.r[r] != AV{1, static_cast<int32_t>(r)}) exit_clob |= gbit(r);
                    }
                    if (rec && record && start == f.address) {
                        for (GprCost* c : {&s.cost["tail"], &body_cost}) {
                            ++c->sites;
                            c->base_store += static_cast<uint64_t>(popcount(dirty));
                            c->diet_store += static_cast<uint64_t>(popcount(dirty & need(end) & ~gbit(1)));
                            c->diet_store_eabi += static_cast<uint64_t>(popcount(dirty & (need(end) | kGArgs) & ~gbit(1)));
                            c->diet_store_static += static_cast<uint64_t>(popcount(wr & (need(end) | kGArgs) & ~gbit(1)));
                        }
                    }
                }
                if (stable) break;
                if (!grew) stable = true;
            }
            if (!stable) throw std::runtime_error("reg diet (GPR): no fixed point in body " + std::to_string(f.address));
            clob_out.push_back({start, exit_clob});
        }
        if (!record) {
            ignore[i].assign(n, 0);
            for (size_t k = 0; k < n; ++k) if (visited[k]) ignore[i][k] = ign_and[k];
        } else {
            s.by_body.push_back({f.address, body_cost});
        }
    };

    // 1. Clobber sets: least fixed point over the call graph (worklist; a body is redone when a callee changes).
    std::vector<std::vector<size_t>> callers(nf);
    for (size_t i = 0; i < nf; ++i) {
        for (const Fx& x : fx[i]) {
            if ((x.kind == Kind::Call || x.kind == Kind::Tail) && x.target) {
                if (const long h = body_of(x.target); h >= 0) callers[static_cast<size_t>(h)].push_back(i);
            }
        }
        if (falls[i]) {
            if (const long h = body_of(program.functions[i].address + program.functions[i].size); h >= 0) {
                callers[static_cast<size_t>(h)].push_back(i);
            }
        }
    }
    {
        std::vector<size_t> work;
        std::vector<char> queued(nf, 0);
        for (size_t i = nf; i-- > 0;) if (!fx[i].empty()) work.push_back(i), queued[i] = 1;
        std::vector<std::pair<uint32_t, GMask>> out;
        while (!work.empty()) {
            const size_t i = work.back();
            work.pop_back();
            queued[i] = 0;
            ++s.forward_runs;
            out.clear();
            forward(i, false, out);
            bool changed = false;
            for (const auto& [a, m] : out) {
                GMask& c = clob[a];
                if ((c | m) != c) { c |= m; changed = true; }
            }
            if (changed) {
                for (size_t j : callers[i]) if (!queued[j]) queued[j] = 1, work.push_back(j);
            }
        }
    }

    // 2. Liveness in two halves: low 32 bits = exact reads (E), high = the EABI policy (P): an indirect call or tail
    // call, an import or a veneer to code with no entry reads r3-r10. P is stored before such a call but dies at the
    // previous call and is never exported (after a call the arguments are garbage on the console too unless set
    // again). A call passes through what the callee does not change; what it changes and is read after it comes from
    // the callee (exports).
    constexpr L kVolBoth = (L{kGVolatile} << 32) | kGVolatile;
    for (const auto& [a, m] : s.need_in) nin[a] = m;
    const auto local_liveness = [&](size_t i, GMask exp, std::vector<L>& in) {
        const auto& e = fx[i];
        const size_t n = e.size();
        const FunctionInfo& f = program.functions[i];
        const L fall_end = falls[i] ? need64(f.address + f.size) : 0;
        in.assign(n, 0);
        for (bool loop = true; loop;) {
            loop = false;
            for (size_t k = n; k-- > 0;) {
                const Fx& x = e[k];
                const L next = k + 1 < n ? in[k + 1] : fall_end;
                const GMask ign = ignore[i].empty() ? 0 : ignore[i][k];
                L out = 0;
                switch (x.kind) {
                case Kind::None: out = next; break;
                case Kind::Local: out = in[(x.target - f.address) / 4] | (x.cond ? next : 0); break;
                case Kind::Call: {
                    const L kill = (L{kGVolatile} << 32) | clob_of(x.target);
                    out = (need64(x.target) & ~L{ign}) | (x.cond ? next : next & ~kill);
                    break;
                }
                case Kind::CallIndirect: out = kPolicy | (x.cond ? next : next & ~kVolBoth); break;
                case Kind::Tail: out = (need64(x.target) & ~L{ign}) | (x.cond ? next : 0); break;
                case Kind::TailIndirect:
                    out = (f.switch_targets.empty() ? kPolicy : 0) | (x.cond ? next : 0);
                    for (uint32_t t : f.switch_targets) out |= in[(t - f.address) / 4];
                    break;
                case Kind::Return: out = exp | (x.cond ? next : 0); break;
                case Kind::End: out = 0; break;
                }
                const L def = (L{gx[i][k].def} << 32) | gx[i][k].def;
                const GMask use = gx[i][k].use & ~ign;
                const L v = use | (out & ~def);
                if (v != in[k]) { in[k] = v; loop = true; }
            }
        }
    };
    // Phase 0 keeps every export at 0: its stable pass gives the seeds (call sites reading after the call, by
    // themselves, a volatile beyond r3/r4 that the callee changes).
    for (int phase = 0; phase < 2; ++phase)
    for (bool changed = true; changed;) {
        changed = false;
        ++s.iterations;
        if (phase == 0) s.export_seeds.clear();
        for (size_t i = 0; i < nf; ++i) {
            const size_t n = fx[i].size();
            if (!n) continue;
            const FunctionInfo& f = program.functions[i];
            const uint32_t end = f.address + f.size;
            const GMask exp = s.exports[i];
            auto& in = lin[i];
            local_liveness(i, exp, in);
            const L fall_end = falls[i] ? need64(end) : 0;
            const auto grow64 = [&](L& dst, L m) { if ((dst | m) != dst) { dst |= m; changed = true; } };
            const auto grow = [&](GMask& dst, GMask m) { if ((dst | m) != dst) { dst |= m; changed = true; } };
            const L keep = (L{kGVolatile} << 32) | ~GMask{0};
            grow64(nin[f.address], in[0] & keep);
            for (uint32_t a : f.alternate_entries) grow64(nin[a], in[(a - f.address) / 4] & keep);
            for (size_t k = 0; k < n; ++k) {
                const Fx& x = fx[i][k];
                if (x.kind == Kind::Call) {
                    const GMask m = live_e(k + 1 < n ? in[k + 1] : fall_end) & clob_of(x.target);
                    if (phase == 0 && (m & ~kGReturn)) s.export_seeds[f.address + static_cast<uint32_t>(k * 4)] = m & ~kGReturn;
                    if (const long h = body_of(x.target); phase && h >= 0 && m) grow(s.exports[static_cast<size_t>(h)], m);
                } else if (x.kind == Kind::Tail && exp) {
                    if (const long h = body_of(x.target); h >= 0) grow(s.exports[static_cast<size_t>(h)], exp);
                }
            }
            if (falls[i] && exp) {
                if (const long h = body_of(end); h >= 0) grow(s.exports[static_cast<size_t>(h)], exp);
            }
        }
    }
    for (const auto& [a, m] : nin) s.need_in[a] = static_cast<GMask>(m | (m >> 32));

    // 3. Checks and costs.
    for (size_t i = 0; i < nf; ++i) {
        if (fx[i].empty()) continue;
        if (s.exports[i] & ~kGReturn) s.exports_beyond_return[program.functions[i].address] = s.exports[i] & ~kGReturn;
        std::vector<std::pair<uint32_t, GMask>> out;
        forward(i, true, out);
    }
    for (const auto& [a, c] : clob) {
        if (c & ~kGVolatile) s.exit_not_restored[a] = c & ~kGVolatile;
    }
    // Seeds: entries changing r1/r2/r13/r14-r31 by themselves (every callee assumed to follow the EABI).
    {
        eabi_callees = true;
        const auto saved_ignore = ignore;
        std::vector<std::pair<uint32_t, GMask>> out;
        for (size_t i = 0; i < nf; ++i) {
            if (fx[i].empty()) continue;
            out.clear();
            forward(i, false, out);
            for (const auto& [a, m] : out) if (m & ~kGVolatile) s.clobber_seeds[a] = m & ~kGVolatile;
        }
        ignore = saved_ignore;
        eabi_callees = false;
    }
    // Address-taken entries (relocations other than REL24): an indirect caller stores only r3-r10 and keeps
    // r14-r31 (and r1/r2/r13) in its locals across the call.
    for (const auto& r : program.image.relocations) {
        if (r.type == rpx::kRPpcRel24 || r.symbol >= program.image.symbols.size()) continue;
        const uint32_t t = program.image.symbols[r.symbol].value + static_cast<uint32_t>(r.addend);
        const auto it = s.need_in.find(t);
        if (it == s.need_in.end()) continue;
        const GMask nd = static_cast<GMask>(nin[t]); // exact reads only
        if (nd & ~kGArgs & ~gbit(1) & ~gbit(2) & ~gbit(13)) s.taken_need[t] = nd & ~kGArgs & ~gbit(1) & ~gbit(2) & ~gbit(13);
        if (clob_of(t) & ~kGVolatile) s.taken_clobber[t] = clob_of(t) & ~kGVolatile;
    }

    // Debug: REGDIET_TRACE=<hex address> prints the liveness of the body containing it.
    if (const char* tr = std::getenv("REGDIET_TRACE")) {
        const uint32_t ta = static_cast<uint32_t>(std::strtoul(tr, nullptr, 16));
        for (size_t i = 0; i < nf; ++i) {
            const FunctionInfo& f = program.functions[i];
            if (ta < f.address || ta >= f.address + f.size || lin[i].empty()) continue;
            std::fprintf(stderr, "body %08X exports %08X need_in %08X clobber %08X\n", f.address, s.exports[i],
                         s.need_in[f.address], clob_of(f.address));
            for (size_t k = 0; k < lin[i].size(); ++k) {
                const uint32_t a = f.address + static_cast<uint32_t>(k * 4);
                const bool call = fx[i][k].kind == Kind::Call || fx[i][k].kind == Kind::Tail;
                std::fprintf(stderr, "%08X live %016llX ign %08X kind %d tgt %08X need %08X clob %08X  %s\n", a,
                             static_cast<unsigned long long>(lin[i][k]), ignore[i].empty() ? 0 : ignore[i][k],
                             static_cast<int>(fx[i][k].kind), fx[i][k].target, call ? need(fx[i][k].target) : 0,
                             call ? clob_of(fx[i][k].target) : 0, ppc::disassemble(program.word(a), a).c_str());
            }
        }
    }
    return s;
}

} // namespace cafe::recomp::regdiet
