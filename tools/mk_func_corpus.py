#!/usr/bin/env python3
"""Extract CONTIGUOUS disassembly for named functions (CFG test data).

Usage: tools/mk_func_corpus.py <binary> <out.dis> <symbol> [<symbol> ...]

The parser corpus is stride-sampled, so function bodies there are incomplete.
CFG tests need whole functions: every branch target must resolve to an
instruction that is actually present.
"""
import re
import subprocess
import sys

LABEL = re.compile(r"^([0-9a-f]+)\s+<(.+)>:$")


def main() -> int:
    binary, out, wanted = sys.argv[1], sys.argv[2], set(sys.argv[3:])
    dis = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", binary],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()

    kept, keeping, found = [], False, []
    for ln in dis:
        if m := LABEL.match(ln.strip()):
            keeping = m.group(2) in wanted
            if keeping:
                found.append(m.group(2))
        if keeping:
            kept.append(ln.rstrip())

    missing = wanted - set(found)
    if missing:
        print(f"symbols not found: {sorted(missing)}", file=sys.stderr)
        return 1

    with open(out, "w") as f:
        f.write(f"# contiguous disassembly of {len(found)} function(s): {' '.join(found)}\n")
        f.write(f"# source: objdump -d --no-show-raw-insn {binary}\n")
        f.write("\n".join(kept) + "\n")
    print(f"{out}: {len(found)} functions, {len(kept)} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
