#!/usr/bin/env python3
"""How often does each fusion rule fire on real code?

Usage: tools/fuse_report.py <binary|.dis> [--limit N]
"""
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from asmopt.cfg import build_function_list  # noqa: E402
from asmopt.fuse import find_fusions  # noqa: E402
from asmopt.live import Liveness  # noqa: E402
from asmopt.parse import parse_line  # noqa: E402

ADDR = re.compile(r"^\s+[0-9a-f]+:\t")
LBL = re.compile(r"^[0-9a-f]+\s+<")


def main() -> int:
    path = sys.argv[1]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None

    lines = (Path(path).read_text(errors="replace").splitlines()
             if path.endswith((".dis", ".s")) else
             subprocess.run(["objdump", "-d", "--no-show-raw-insn", path],
                            capture_output=True, text=True, check=True).stdout.splitlines())
    nodes = [n for n in (parse_line(l) for l in lines
             if ADDR.match(l) or LBL.match(l)) if n is not None]
    funcs = build_function_list(nodes)
    if limit:
        funcs = funcs[:limit]

    rules, insns, saved, skipped = Counter(), 0, 0, 0
    examples: dict[str, str] = {}
    t0 = time.perf_counter()
    for f in funcs:
        insns += sum(len(b.insns) for b in f.blocks)
        try:
            live = Liveness(f)
        except RuntimeError:
            skipped += 1
            continue
        for b in f.blocks:
            for fu in find_fusions(f, live, b.addr):
                rules[fu.rule] += 1
                saved += fu.saved
                examples.setdefault(fu.rule, f"{f.name} @{fu.index}")
    dt = time.perf_counter() - t0

    print(f"{Path(path).name}: {len(funcs):,} functions, {insns:,} instructions, "
          f"{dt:.1f}s")
    if skipped:
        print(f"  {skipped} functions skipped (liveness did not converge)")
    total = sum(rules.values())
    for rule, n in rules.most_common():
        print(f"  {n:>7}  {rule:20} e.g. {examples[rule]}")
    print(f"  {total:>7}  TOTAL fusions, {saved:,} instructions removed "
          f"({100 * saved / insns:.3f}% of the binary)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
