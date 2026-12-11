#!/usr/bin/env python3
"""Put CAFE_LOOP_BARRIER() at the head of every guest loop in cafe-recomp's shard_*.cpp files.

The Switch build compiles the generated code with CAFE_NO_VOLATILE (plain, not volatile, guest memory accesses), so a
guest loop that polls memory written by another thread could be turned into an endless loop by the compiler. A barrier
at the loop head forces the memory to be read again on every iteration.

A loop head is a label (`loc_XXXXXXXX:`) that a later `goto` in the same function jumps back to. The loop is taken to
run from the label to the last such `goto`; it gets a barrier only if that range touches guest memory or makes an
indirect call. Comment lines are ignored.

Usage: loop_barriers_ttt2.py [--check] [dir ...]   (default dir: local/gen)
Running it again gives the same files: existing barrier lines are dropped and placed again.
"""
import os
import re
import sys

BARRIER_LINE = '\tCAFE_LOOP_BARRIER();'
LABEL_RE = re.compile(r'^(loc_[0-9A-F]{8}):\s*$')
JUMP_RE = re.compile(r'goto (loc_[0-9A-F]{8});')
# What touches guest memory (or may, through a call by address) in the generated code.
MEMORY_RE = re.compile('|'.join([
    r'PPC_LOAD_', r'PPC_STORE_',
    r'ppc::(psq_load|psq_store|lmw|stmw|lsw|stsw|lwarx|stwcx|dcbz)',
    r'\bbase\b',
    r'PPC_CALL_INDIRECT', r'PPC_TAIL_CALL',
]))
SHARD_RE = re.compile(r'^shard_\d+\.cpp$')


def heads_needing_barrier(body):
    """Returns (number of loop heads, set of loop heads whose loop touches guest memory) for one function body."""
    label_at = {}   # label -> index of its line
    back_end = {}   # loop head -> index of the last goto that jumps back to it
    for index, text in enumerate(body):
        label = LABEL_RE.match(text)
        if label:
            label_at[label.group(1)] = index
            continue
        for target in JUMP_RE.findall(text):
            if target in label_at:
                back_end[target] = index
    needing = set()
    for head, end in back_end.items():
        start = label_at[head]
        for text in body[start + 1:end + 1]:
            if text.lstrip().startswith('//'):
                continue
            if MEMORY_RE.search(text):
                needing.add(head)
                break
    return len(back_end), needing


def rewrite(lines):
    """Returns (new lines, loop heads, barriers) for the lines of one shard."""
    source = [text for text in lines if text != BARRIER_LINE]
    result = []
    heads = barriers = 0
    position = 0
    while position < len(source):
        text = source[position]
        if not text.startswith('PPC_FUNC('):
            result.append(text)
            position += 1
            continue
        close = position + 1
        while close < len(source) and source[close] != '}':
            close += 1
        body = source[position + 1:close]
        count, needing = heads_needing_barrier(body)
        heads += count
        barriers += len(needing)
        result.append(text)
        for line in body:
            result.append(line)
            label = LABEL_RE.match(line)
            if label and label.group(1) in needing:
                result.append(BARRIER_LINE)
        position = close
    return result, heads, barriers


def main():
    check_only = '--check' in sys.argv
    dirs = [arg for arg in sys.argv[1:] if not arg.startswith('--')] or ['local/gen']
    heads = barriers = changed = 0
    for directory in dirs:
        for name in sorted(os.listdir(directory)):
            if not SHARD_RE.match(name):
                continue
            path = os.path.join(directory, name)
            with open(path, 'r', encoding='utf-8') as handle:
                lines = handle.read().split('\n')
            new_lines, file_heads, file_barriers = rewrite(lines)
            heads += file_heads
            barriers += file_barriers
            if new_lines != lines:
                changed += 1
                if not check_only:
                    with open(path, 'w', encoding='utf-8', newline='\n') as handle:
                        handle.write('\n'.join(new_lines))
    print(f'loop_barriers_ttt2: {heads} loop headers, {barriers} barriers, {changed} files '
          f'{"to change" if check_only else "changed"}')


if __name__ == '__main__':
    main()
