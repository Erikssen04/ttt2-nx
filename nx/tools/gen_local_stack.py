#!/usr/bin/env python3
"""S2-I (2026-11-23): generates a "local stack" native from the C++ that cafe-recomp emits for a function.

Usage:  python -I nx/tools/gen_local_stack.py <local/gen dir> <FUNC hex> <output dir> [--win BYTES]

What it does (exact by construction; the hotcheck verifies it at run time):
  - Copies the body of sub_<FUNC>_orig and rewrites it over a local copy of the context (`L`).
  - The guest stack below the aligned r1 (the first --win bytes of the frame) moves to a local array `LS`
    of 32-bit words (64-bit ones are split into two big-endian words, as in memory). Each access is
    classified at generation time with an interval analysis of the registers that point into the
    stack; one that cannot be classified with certainty aborts the generation.
  - A word that can be read without having been written earlier in the same call ("surely written" analysis
    over the flow graph) stays in guest memory in all its accesses.
  - Copy loops `lfdu/stfdu/bdnz` with a constant CTR are unrolled.
  - 030F8B28 / 030F8B48 (trampolines to 0913A678 sin / 0913AE60 cos) are replaced by the operation of the
    P9 natives; every other call syncs the whole context (ctx = L; call; L = ctx).
The result is code derived from the game: it is written to the output dir (local/gen), never to git.
"""
import os, re, sys

TRAMPOLINES = {  # trampoline -> (ctr it leaves, expression of the P9 native over L.f[1].ps0)
    '030F8B28': ('0x0913A678u', 'static_cast<double>(std::sin(static_cast<float>(L.f[1].ps0)))'),
    '030F8B48': ('0x0913AE60u', 'static_cast<double>(std::cos(static_cast<float>(L.f[1].ps0)))'),
}
# S3-B/S3-D: direct calls to the runtime's natives of the GHS libm (nx_hot_funcs.cpp, P9 / P12 / P13), inlined
# with the same expression, so the context is not copied around them. Pure FP leaves only write f1 (sqrtf falls
# back to its original, with the context synced, for x < 0 or NaN).
DIRECT = {
    '0913A678': '@L.f[1].ps0 = static_cast<double>(std::sin(static_cast<float>(@L.f[1].ps0)));',
    '0913AE60': '@L.f[1].ps0 = static_cast<double>(std::cos(static_cast<float>(@L.f[1].ps0)));',
    '0913AFA8': '{ const double r_ = static_cast<double>(std::atan2(static_cast<float>(@L.f[1].ps0), static_cast<float>(@L.f[2].ps0))); @L.f[1].ps0 = r_; @L.f[1].ps1 = r_; }',
    '0913B044': '{ const double r_ = static_cast<double>(std::atan(static_cast<float>(@L.f[1].ps0))); @L.f[1].ps0 = r_; @L.f[1].ps1 = r_; }',
    '0913A604': ('{ const float x_ = static_cast<float>(@L.f[1].ps0); '
                 'if (__builtin_expect(x_ > 0.0f, 1)) @L.f[1].ps0 = static_cast<double>(std::sqrt(x_)); '
                 'else if (x_ == 0.0f) @L.f[1].ps0 = 0.0; '
                 'else { sub_0913A604_orig(@L, base); if (__builtin_expect(@L.lr != %s, 0)) cafe_ppc_bad_return(@L, %s); } }'),
}
PURE_INLINE = {'0913A678', '0913AE60', '0913AFA8', '0913B044'}
INF = float('inf')


def die(msg):
    sys.exit('gen_local_stack: ERROR: ' + msg)


def find_body(gen_dir, fn):
    hdr = 'PPC_FUNC(sub_%s_orig) {' % fn
    for name in sorted(os.listdir(gen_dir)):
        if not name.startswith('shard_'):
            continue
        text = open(os.path.join(gen_dir, name), encoding='utf-8').read()
        i = text.find(hdr)
        if i < 0:
            continue
        j = text.find('\n}\n', i)
        return name, text[i + len(hdr):j + 1]
    die('cannot find %s in %s' % (hdr, gen_dir))


# ---------------------------------------------------------------- parsing into instruction blocks
RE_INSN = re.compile(r'^\t// ([0-9A-F]{8}) [0-9A-F]{8}  (.*)$')
RE_LABEL = re.compile(r'^(loc_[0-9A-F]{8}):$')


class Block:
    def __init__(self, addr, asm):
        self.addr, self.asm, self.lines, self.label = addr, asm, [], None
        self.synthetic = None  # unrolled copy loop


def parse(body):
    blocks, pending_label = [], None
    for line in body.split('\n'):
        if not line.strip():
            continue
        m = RE_LABEL.match(line)
        if m:
            pending_label = m.group(1)
            continue
        if line.strip() == 'CAFE_LOOP_BARRIER();':
            continue
        m = RE_INSN.match(line)
        if m:
            b = Block(m.group(1), m.group(2))
            b.label, pending_label = pending_label, None
            blocks.append(b)
            continue
        if not blocks:
            die('code before the first instruction: %r' % line)
        blocks[-1].lines.append(line)
    if pending_label:
        die('label at the end')
    return blocks


# ---------------------------------------------------------------- abstract values of GPRs
# ('S', lo, hi): aligned_r1 + [lo, hi]; ('O',): outside the window (args, data, constants);
# ('C', v): constant; ('A',): unknown; None: not visited yet.
def join(a, b):
    if a is None:
        return b
    if b is None or a == b:
        return a
    if a[0] == 'S' and b[0] == 'S':
        return ('S', min(a[1], b[1]), max(a[2], b[2]))
    if a[0] in 'OC' and b[0] in 'OC':
        return ('O',)
    return ('A',)


def widen(old, new):
    if old is None or new is None or old[0] != 'S' or new[0] != 'S':
        return new
    lo = old[1] if new[1] >= old[1] else -INF
    hi = old[2] if new[2] <= old[2] else INF
    return ('S', lo, hi)


def add_const(v, k):
    if v[0] == 'S':
        return ('S', v[1] + k, v[2] + k)
    if v[0] == 'C':
        return ('C', (v[1] + k) & 0xFFFFFFFF)
    if v[0] == 'O':
        return ('O',) if abs(k) < 0x8000 else ('A',)
    return ('A',)


def add_regs(a, b):
    if a[0] == 'C':
        a, b = b, a
    if b[0] == 'C':
        k = b[1] - (1 << 32) if b[1] >= 0x80000000 else b[1]
        return add_const(a, k)
    if a[0] == 'O' and b[0] in 'OA':
        return ('O',)  # outside pointer + index
    if b[0] == 'O' and a[0] == 'A':
        return ('O',)
    return ('A',)


R = r'ctx\.r\[(\d+)\]'
RE_EA = re.compile(r'const uint32_t ea = ([^;]*);')
RE_RASSIGN = re.compile(r'(?<![\w.])ctx\.r\[(\d+)\] = ([^;]*);')
RE_CONST = re.compile(r'^(0x[0-9A-Fa-f]+|\d+)u?$')


def eval_expr(expr, st, ea_val, loads_are_outside=False):
    expr = expr.strip()
    if expr == 'ea':
        return ea_val
    m = RE_CONST.match(expr)
    if m:
        return ('C', int(m.group(1), 0) & 0xFFFFFFFF)
    m = re.fullmatch(R, expr)
    if m:
        return st[int(m.group(1))] or ('A',)
    m = re.fullmatch(R + r' ([+-]) (0x[0-9A-Fa-f]+u?|\d+u?)', expr)
    if m:
        k = int(m.group(3).rstrip('u'), 0)
        return add_const(st[int(m.group(1))] or ('A',), k if m.group(2) == '+' else -k)
    m = re.fullmatch(R + r' \+ ' + R, expr)
    if m:
        return add_regs(st[int(m.group(1))] or ('A',), st[int(m.group(2))] or ('A',))
    if loads_are_outside and (
        expr.startswith('PPC_LOAD_U')
        or expr.startswith('static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(PPC_LOAD_U')
    ):
        return ('O',)
    return ('A',)


# ---------------------------------------------------------------- per-block analysis
RE_MEM = re.compile(r'PPC_(LOAD|STORE)_U(8|16|32|64)\(')
RE_PSQ = re.compile(r'ppc::psq_(load|store)<(false|true)>\(ctx, base, (\d+), ea, ctx\.gqr\[(\d+)\]\)')
RE_MW = re.compile(r'ppc::(stmw|lmw)\(ctx, base, (\d+), ([^)]*)\)')
RE_CALL = re.compile(r'ctx\.lr = (0x[0-9A-F]+u);\n\t(sub_([0-9A-F]{8}))\(ctx, base\); PPC_CHECK_RETURN\(\1\);')


def split_arg(s, i):
    """Returns (arg, end) from s[i] up to the first level-0 ',' or ')'."""
    depth, j = 0, i
    while j < len(s):
        c = s[j]
        if c == '(':
            depth += 1
        elif c == ')':
            if depth == 0:
                return s[i:j], j
            depth -= 1
        elif c == ',' and depth == 0:
            return s[i:j], j
        j += 1
    die('unclosed parenthesis: %r' % s[i:])


class Access:
    def __init__(self, kind, width, val, words=None):
        self.kind, self.width, self.val, self.words = kind, width, val, words


def classify(val, nbytes, win, where):
    """None -> guest memory; list of words -> local window. Aborts when in doubt."""
    if val[0] in 'OC':
        return None
    if val[0] == 'S':
        lo, hi = val[1], val[2]
        if hi + nbytes <= 0 or lo >= win:
            return None
        if lo == hi and 0 <= lo and lo + nbytes <= win:
            if lo % 4 and nbytes >= 4:
                die('%s: misaligned stack access +%d' % (where, lo))
            first = lo // 4
            last = (lo + nbytes - 1) // 4
            return list(range(first, last + 1))
        die('%s: imprecise stack pointer %r (%d B)' % (where, val, nbytes))
    die('%s: unknown address (%r)' % (where, val))


def block_text(b):
    return '\n'.join(b.lines)


def analyse_block(b, st, win, lo_at, record, loads_are_outside=False, escape_flag=None):
    """Applies the block to the state `st` (list of 32 values + ctr). If record, stores the accesses in b."""
    st = list(st)
    text = block_text(b)
    accesses = []
    if b.synthetic:
        n, p, q, f = b.synthetic
        vp, vq = st[p] or ('A',), st[q] or ('A',)
        for i in range(1, n + 1):
            ap, aq = add_const(vp, 8 * i), add_const(vq, 8 * i)
            accesses.append(Access('load', 64, ap, classify(ap, 8, win, b.addr)))
            accesses.append(Access('store', 64, aq, classify(aq, 8, win, b.addr)))
        st[p], st[q] = add_const(vp, 8 * n), add_const(vq, 8 * n)
        st[32] = ('C', 0)
        if record:
            b.accesses = accesses
        return st
    m = RE_EA.search(text)
    ea_val = eval_expr(m.group(1), st, None, loads_are_outside) if m else None
    # memory macros
    for mm in RE_MEM.finditer(text):
        arg, end = split_arg(text, mm.end())
        val = eval_expr(arg, st, ea_val, loads_are_outside)
        nb = int(mm.group(2)) // 8
        if b.asm.startswith('stwu'):   # stack link (stwu / stwux): to the guest; lands on words 0..3
            accesses.append(Access('link', int(mm.group(2)), val, None))
            continue
        if mm.group(1) == 'STORE' and escape_flag is not None:
            varg, _ = split_arg(text, end + 1)
            vval = eval_expr(varg, st, ea_val, loads_are_outside)
            if vval and vval[0] == 'S' and vval[2] >= 0 and vval[1] < win:
                escape_flag[0] = True
        accesses.append(Access(mm.group(1).lower(), int(mm.group(2)), val, classify(val, nb, win, b.addr)))
    for mm in RE_PSQ.finditer(text):
        if mm.group(4) != '0':
            die('%s: psq with GQR != 0' % b.addr)
        w1 = mm.group(2) == 'true'  # S3-A: W=1, ps0 only (4 B; on load, ps1 = 1.0)
        accesses.append(Access('psq_' + mm.group(1), 32 if w1 else 64, ea_val,
                               classify(ea_val, 4 if w1 else 8, win, b.addr)))
    for mm in RE_MW.finditer(text):
        val = eval_expr(mm.group(3), st, ea_val, loads_are_outside)
        nb = (32 - int(mm.group(2))) * 4
        if classify(val, nb, win, b.addr) is not None:
            die('%s: stmw/lmw in the window' % b.addr)
        accesses.append(Access(mm.group(1), 32, val, None))
    if 'ppc::' in text and re.search(r'ppc::\w+\(ctx, base', text) and not (RE_PSQ.search(text) or RE_MW.search(text)):
        die('%s: unsupported helper with (ctx, base): %s' % (b.addr, text))
    # calls clobber volatiles
    mcall = RE_CALL.search(text)
    if mcall:
        b.call_words = None
        callee = mcall.group(3)
        passed_win_ptr = False
        if callee not in TRAMPOLINES and callee not in PURE_INLINE:  # S3-B/S3-D: pure FP leaves inline
            # The callee writes the LR word (+4) in the caller's frame and may read or write whatever its
            # arguments (r3..r10) point to: 64 B per pointer are assumed (covers 4x4 matrices).
            # S3-F: for leaves verified in the shard, only the argument registers actually read are checked.
            arg_regs = {'08C28F94': (3, 5, 6, 7, 8)}.get(callee, range(3, 11))
            cw = {0, 1}
            for r in arg_regs:
                v = st[r]
                if v and v[0] == 'S' and v[2] >= 0 and v[1] < win:
                    if v[1] != v[2]:
                        die('%s: argument r%d points into the stack with an imprecise offset' % (b.addr, r))
                    passed_win_ptr = True
                    cw.update(range(max(v[1], 0) // 4, min(v[1] + 64, win) // 4))
            b.call_words = cw
        r3_in = st[3]
        for r in [0] + list(range(3, 13)):
            st[r] = ('A',)
        # S3-F: known leaf callees verified not to modify r3 (return r3 unchanged).
        if callee in {'08C28F94'}:
            st[3] = r3_in
        # S3-D: if no pointer into the local window was passed to the callee (and none escaped to memory),
        # the callee cannot return a pointer into the local window in r3.
        elif loads_are_outside and not passed_win_ptr and callee not in TRAMPOLINES and callee not in PURE_INLINE and callee != '0913A604':
            st[3] = ('O',)
        st[32] = ('A',)
    elif re.search(r'\bsub_[0-9A-F]{8}\(ctx', text) or 'PPC_CALL_INDIRECT' in text or 'PPC_TAIL_CALL' in text:
        die('%s: unrecognised call: %s' % (b.addr, text))
    # register assignments (in order; `ea` is already evaluated against the pre-state, as the C++ does)
    for am in RE_RASSIGN.finditer(text):
        r = int(am.group(1))
        st[r] = eval_expr(am.group(2), st, ea_val, loads_are_outside)
    for mm in RE_MW.finditer(text):
        if mm.group(1) == 'lmw':
            for r in range(int(mm.group(2)), 32):
                st[r] = ('A',)
    mc = re.search(r'ctx\.ctr = ([^;]*);', text)
    if mc:
        st[32] = eval_expr(mc.group(1), st, ea_val, loads_are_outside)
    if '--ctx.ctr' in text:
        st[32] = ('A',)
    if b.addr == lo_at:
        if not re.search(r'ctx\.r\[1\] = ea;', text):
            die('%s does not write r1' % lo_at)
        st[1] = ('S', 0, 0)
    if record:
        b.accesses = accesses
    return st


# ---------------------------------------------------------------- CFG
RE_GOTO = re.compile(r'goto (loc_[0-9A-F]{8});')


def successors(blocks, idx_of_label, i):
    b = blocks[i]
    text = block_text(b)
    succ = []
    for m in RE_GOTO.finditer(text):
        succ.append(idx_of_label[m.group(1)])
    last = b.lines[-1].strip() if b.lines else ''
    uncond = last.startswith('goto ') or last == 'return;' or (b.synthetic is None and last.startswith('PPC_TAIL_CALL'))
    if not uncond and i + 1 < len(blocks):
        succ.append(i + 1)
    return succ


def unroll_copy_loops(blocks):
    out, i = [], 0
    while i < len(blocks):
        b = blocks[i]
        if (b.label and i + 2 < len(blocks) and b.asm.startswith('lfdu') and blocks[i + 1].asm.startswith('stfdu')
                and blocks[i + 2].asm.startswith('bc 16, 0,')):
            t0, t1, t2 = block_text(b), block_text(blocks[i + 1]), block_text(blocks[i + 2])
            m0 = re.fullmatch(r'\t\{ const uint32_t ea = ctx\.r\[(\d+)\] \+ 8; ctx\.f\[(\d+)\]\.ps0 = ppc::from_bits\(PPC_LOAD_U64\(ea\)\); ctx\.r\[\1\] = ea; \}', t0)
            m1 = re.fullmatch(r'\t\{ const uint32_t ea = ctx\.r\[(\d+)\] \+ 8; PPC_STORE_U64\(ea, ppc::bits\(ctx\.f\[(\d+)\]\.ps0\)\); ctx\.r\[\1\] = ea; \}', t1)
            if not (m0 and m1 and m0.group(2) == m1.group(2)
                    and t2 == '\t--ctx.ctr;\n\tif (ctx.ctr != 0) { goto %s; }' % b.label):
                die('%s: copy loop with an unexpected shape' % b.addr)
            # CTR: the last `ctx.ctr = ctx.r[N];` before, and the constant in r[N], in the same straight run
            n = None
            for k in range(len(out) - 1, -1, -1):
                tk = block_text(out[k])
                mc = re.search(r'ctx\.ctr = ctx\.r\[(\d+)\];', tk)
                if mc and n is None:
                    reg = mc.group(1)
                    for k2 in range(k - 1, -1, -1):
                        mr = re.search(r'ctx\.r\[%s\] = ([^;]*);' % reg, block_text(out[k2]))
                        if mr:
                            n = int(mr.group(1).rstrip('u'), 0)
                            break
                        if out[k2].label:
                            break
                    break
                if out[k].label:
                    break
            if not n or n > 64:
                die('%s: unknown copy loop CTR' % b.addr)
            s = Block(b.addr, 'copia desenrollada x%d' % n)
            s.label = None
            s.synthetic = (n, int(m0.group(1)), int(m1.group(1)), int(m0.group(2)))
            out.append(s)
            i += 3
            continue
        out.append(b)
        i += 1
    for b in out:
        for lab in RE_GOTO.findall(block_text(b)):
            if not any(x.label == lab for x in out):
                die('goto to a label of an unrolled copy loop: %s' % lab)
    return out




def run(gen_dir, fn, out_dir, win):
    shard, body = find_body(gen_dir, fn)
    blocks = parse(body)
    # frame: first insns are `or r11, r1` ; `stwu r1, -N(r1)` ; ... `stwux r11, r1, r12`
    mfr = re.search(r'ctx\.r\[1\] - (\d+); PPC_STORE_U32\(ea, ctx\.r\[1\]\); ctx\.r\[1\] = ea;', block_text(blocks[1]))
    if not mfr:
        die('unexpected prologue (stwu)')
    frame = int(mfr.group(1))
    lo_at = next((b.addr for b in blocks if b.asm.startswith('stwux')), None)
    if not lo_at:
        die('no stwux: the frame is not aligned; unsupported')
    blocks = unroll_copy_loops(blocks)
    idx = {b.label: i for i, b in enumerate(blocks) if b.label}
    nb = len(blocks)
    succ = [successors(blocks, idx, i) for i in range(nb)]
    entry = [('A',)] * 33
    entry[1] = ('S', frame, frame + 15)       # entry sp (aligned r1 = sp - frame - [0, 15])
    for r in (2, 3, 4, 5, 6, 7, 8, 9, 10, 13):
        entry[r] = ('O',)                      # caller's pointers: never below its sp
    # GPR fixpoint: first assume no local-window pointer escapes via stores (so PPC_LOAD_* and callee r3
    # without local-window args are outside the window). If any store writes a local-window pointer, fall back
    # to the strict fixpoint (aborting on any unknown address).
    for loads_are_outside in (True, False):
        escape_flag = [False]
        ins = [None] * nb
        ins[0] = entry
        visits = [0] * nb
        work = [0]
        while work:
            i = work.pop()
            st = analyse_block(blocks[i], ins[i], win, lo_at, False, loads_are_outside, escape_flag)
            for s in succ[i]:
                new = st if ins[s] is None else [join(a, b) for a, b in zip(ins[s], st)]
                if ins[s] is not None and visits[s] > 4:
                    new = [widen(a, b) for a, b in zip(ins[s], new)]
                if new != ins[s]:
                    ins[s] = new
                    visits[s] += 1
                    work.append(s)
        if not (loads_are_outside and escape_flag[0]):
            break
    for i in range(nb):
        if ins[i] is None:
            die('unreachable block %s' % blocks[i].addr)
        analyse_block(blocks[i], ins[i], win, lo_at, True, loads_are_outside)
    # must-written words of the window
    nw = win // 4
    full = frozenset(range(nw))
    mw_in = [None] * nb
    mw_in[0] = frozenset()
    order = list(range(nb))
    changed = True
    while changed:
        changed = False
        for i in order:
            if mw_in[i] is None:
                continue
            cur = set(mw_in[i])
            for a in blocks[i].accesses:
                if a.words and a.kind in ('store', 'psq_store') and a.width >= 32:
                    cur.update(a.words)
            cur -= getattr(blocks[i], 'call_words', None) or set()
            cur = frozenset(cur)
            for s in succ[i]:
                new = cur if mw_in[s] is None else (mw_in[s] & cur)
                if new != mw_in[s]:
                    mw_in[s] = new
                    changed = True
    guest_words = set()
    for b in blocks:
        guest_words.update(getattr(b, 'call_words', None) or set())
    for i in range(nb):
        cur = set(mw_in[i])
        for a in blocks[i].accesses:
            if not a.words:
                continue
            if a.kind in ('load', 'psq_load') or a.width < 32:
                for w in a.words:
                    if w not in cur:
                        guest_words.add(w)
            if a.kind in ('store', 'psq_store') and a.width >= 32:
                cur.update(a.words)
    # a 64-bit access must not straddle local and guest words
    changed = True
    while changed:
        changed = False
        for b in blocks:
            for a in b.accesses:
                if a.words and len(a.words) > 1:
                    g = [w in guest_words for w in a.words]
                    if any(g) and not all(g):
                        guest_words.update(a.words)
                        changed = True
    used = {w for b in blocks for a in b.accesses if a.words for w in a.words}
    if used & guest_words & {0, 1, 2, 3}:
        print('gen_local_stack: warning: words 0..3 in the guest %s (the stack link may land there: correct, '
              'because the guest sees them just as the original does)' % sorted(used & guest_words & {0, 1, 2, 3}))
    local_words = sorted({w for b in blocks for a in b.accesses if a.words for w in a.words} - guest_words)
    emit(fn, shard, blocks, win, frame, lo_at, guest_words, local_words, out_dir)


# ---------------------------------------------------------------- emission
def emit_block(b, guest_words, lines_out):
    if b.synthetic:
        n, p, q, f = b.synthetic
        it = iter(b.accesses)
        for i in range(1, n + 1):
            la, sa = next(it), next(it)
            src = ld64_expr(la, guest_words, 'L.r[%d] + %d' % (p, 8 * i))
            lines_out.append('\tL.f[%d].ps0 = ppc::from_bits(%s);' % (f, src))
            lines_out.append('\t' + st64_stmt(sa, guest_words, 'L.r[%d] + %d' % (q, 8 * i), 'ppc::bits(L.f[%d].ps0)' % f))
        lines_out.append('\tL.r[%d] += %d; L.r[%d] += %d; L.ctr = 0;' % (p, 8 * n, q, 8 * n))
        return
    text = block_text(b)
    # calls
    def call_sub(m):
        lr, name, addr = m.group(1), m.group(2), m.group(3)
        if addr in DIRECT:
            expr = DIRECT[addr]
            nfmt = expr.count('%s')
            return '@L.lr = %s; ' % lr + (expr % ((lr,) * nfmt) if nfmt else expr)
        if addr in TRAMPOLINES:
            ctr, expr = TRAMPOLINES[addr]
            return ('L.lr = %s; L.ctr = %s; L.f[1].ps0 = %s;' % (lr, ctr, expr)).replace('L.', '@L.')
        return ('@L.lr = %s; %s(@L, base); if (__builtin_expect(@L.lr != %s, 0)) cafe_ppc_bad_return(@L, %s);' % (lr, name, lr, lr))
    text = RE_CALL.sub(call_sub, text)
    # memory accesses, in textual order (same order as analyse_block recorded: MEM, then PSQ, then MW)
    accs = list(b.accesses)
    mem_accs = [a for a in accs if a.kind in ('load', 'store', 'link')]
    psq_accs = [a for a in accs if a.kind.startswith('psq')]
    out, pos, k = [], 0, 0
    for mm in RE_MEM.finditer(text):
        a = mem_accs[k]
        k += 1
        arg, end = split_arg(text, mm.end())
        out.append(text[pos:mm.start()])
        if a.words is None or all(w in guest_words for w in a.words):
            out.append(text[mm.start():mm.end()] + arg)
            pos = end
            continue
        w = a.words[0]
        if a.kind == 'load':
            if a.width == 32:
                out.append('(LS[%d]' % w)
            elif a.width == 64:
                out.append('(ls_ld64(LS, %d)' % w)
            elif a.width == 16:
                out.append('(ls_ld16(LS, %d, %d)' % (w, a.val[1] & 2))
            else:
                out.append('(ls_ld8(LS, %d, %d)' % (w, a.val[1] & 3))
            pos = end
        else:
            # PPC_STORE_Uxx(addr, value) -> ls_stxx(LS, w, value)
            if a.width == 32:
                out.append('ls_st32(LS, %d' % w)
            elif a.width == 64:
                out.append('ls_st64(LS, %d' % w)
            elif a.width == 16:
                out.append('ls_st16(LS, %d, %d' % (w, a.val[1] & 2))
            else:
                out.append('ls_st8(LS, %d, %d' % (w, a.val[1] & 3))
            pos = end
    out.append(text[pos:])
    text = ''.join(out)
    out, pos, k = [], 0, 0
    for mm in RE_PSQ.finditer(text):
        a = psq_accs[k]
        k += 1
        out.append(text[pos:mm.start()])
        f = mm.group(3)
        one = '1' if mm.group(2) == 'true' else ''
        if a.words is None or all(w in guest_words for w in a.words):
            out.append('ls_guest_psq_%s%s(@L, base, %s, ea)' % (mm.group(1), one, f))
        else:
            out.append('ls_psq_%s%s(@L, LS, %s, %d)' % (mm.group(1), one, f, a.words[0]))
        pos = mm.end()
    out.append(text[pos:])
    text = ''.join(out)
    text = re.sub(r'ppc::(stmw|lmw)\(ctx, base,', r'ppc::\1(@L, base,', text)
    text = text.replace('ctx.gqr', '@L.gqr')
    # rename the remaining context uses (not the synced `ctx = @L` / `@L = ctx` / callee args)
    text = re.sub(r'(?<![\w@])ctx\.', 'L.', text)
    text = text.replace('@L', 'L')
    text = text.replace('return;', 'goto ls_exit;')
    lines_out.extend(text.split('\n'))


def ld64_expr(a, guest_words, addr):
    if a.words is None or all(w in guest_words for w in a.words):
        return 'PPC_LOAD_U64(%s)' % addr
    return 'ls_ld64(LS, %d)' % a.words[0]


def st64_stmt(a, guest_words, addr, val):
    if a.words is None or all(w in guest_words for w in a.words):
        return 'PPC_STORE_U64(%s, %s);' % (addr, val)
    return 'ls_st64(LS, %d, %s);' % (a.words[0], val)


def emit(fn, shard, blocks, win, frame, lo_at, guest_words, local_words, out_dir):
    nloc = (max(local_words) + 1) if local_words else 1
    lines = []
    lines.append('// GENERATED by nx/tools/gen_local_stack.py from %s (sub_%s_orig). Derived from the game: never in git.' % (shard, fn))
    lines.append('// Frame %d B, aligned at %s; local window %d B (%d words used, %d stay in the guest: %s).'
                 % (frame, lo_at, win, len(local_words), len(guest_words),
                    ' '.join('+%d' % (4 * w) for w in sorted(guest_words)) or '-'))
    lines.append('[[gnu::always_inline]] inline void gen_%s(::cafe::PPCContext& __restrict ctx, uint8_t* __restrict base) {' % fn)
    lines.append('\tnamespace ppc = ::cafe::ppc;')
    lines.append('\t::cafe::PPCContext L = ctx;')
    lines.append('\tuint32_t LS[%d];' % nloc)
    for b in blocks:
        if b.label:
            lines.append('%s:' % b.label)
        lines.append('\t// %s %s' % (b.addr, b.asm))
        emit_block(b, guest_words, lines)
    lines.append('ls_exit:')
    lines.append('\tctx = L;')
    lines.append('}')
    text = '\n'.join(lines) + '\n'
    bad = [l for l in text.split('\n') if re.search(r'(?<![\w])ctx\.', l)]
    if bad:
        die('uses of ctx. remain: %s' % bad[:3])
    path = os.path.join(out_dir, 'nx_gen_%s.inc' % fn)
    open(path, 'w', encoding='utf-8', newline='\n').write(text)
    nlocal_acc = sum(1 for b in blocks for a in b.accesses if a.words and not all(w in guest_words for w in a.words))
    nguest_acc = sum(1 for b in blocks for a in b.accesses if not (a.words and not all(w in guest_words for w in a.words)))
    print('gen_local_stack: %s -> %s (%d blocks; local accesses %d, to the guest %d; words in the guest: %s)'
          % (fn, path, len(blocks), nlocal_acc, nguest_acc, sorted(4 * w for w in guest_words)))


if __name__ == '__main__':
    args = sys.argv[1:]
    win = 2736
    if '--win' in args:
        i = args.index('--win')
        win = int(args[i + 1])
        del args[i:i + 2]
    if len(args) != 3:
        die(__doc__)
    run(args[0], args[1].upper(), args[2], win)
