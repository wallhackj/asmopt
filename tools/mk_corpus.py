#!/usr/bin/env python3
"""Build a deterministic disassembly corpus sample for the parser tests.

Usage: tools/mk_corpus.py <binary> <out.dis>

Covers every distinct mnemonic at least MIN_PER_MNEM times, then fills with a
deterministic stride sample. Not locked: regenerating must be possible. The
OUTPUT is locked, so a regeneration that changes it is visible in the diff.
"""
import re
import subprocess
import sys

MIN_PER_MNEM = 3
FILL = 1500
insn_re = re.compile(r"^\s+([0-9a-f]+):\t(.*)$")


def mnemonic_of(body: str) -> str:
    body = body.split("#")[0].strip()
    parts = body.split(None, 1)
    return parts[0] if parts else ""


def main() -> int:
    binary, out = sys.argv[1], sys.argv[2]
    dis = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", binary],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()

    insns = [(i, m.group(2)) for i, ln in enumerate(dis) if (m := insn_re.match(ln))]

    picked: set[int] = set()
    seen: dict[str, int] = {}
    for i, body in insns:                      # pass 1: mnemonic coverage
        m = mnemonic_of(body)
        if seen.get(m, 0) < MIN_PER_MNEM:
            seen[m] = seen.get(m, 0) + 1
            picked.add(i)
    stride = max(1, len(insns) // FILL)        # pass 2: deterministic fill
    for n, (i, _) in enumerate(insns):
        if n % stride == 0:
            picked.add(i)

    with open(out, "w") as f:
        f.write(f"# corpus: {len(picked)} instruction lines, {len(seen)} distinct mnemonics\n")
        f.write(f"# source: objdump -d --no-show-raw-insn {binary}\n")
        for i in sorted(picked):
            f.write(dis[i].rstrip() + "\n")
    print(f"{out}: {len(picked)} lines, {len(seen)} distinct mnemonics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
