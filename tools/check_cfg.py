#!/usr/bin/env python3
"""Check CFG invariants over every function in a binary. Sweep tool, not a test."""
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from asmopt.cfg import build_function_list  # noqa: E402
from asmopt.parse import Insn, Target, parse_line  # noqa: E402


def main() -> int:
    bad = 0
    for path in sys.argv[1:]:
        dis = subprocess.run(
            ["objdump", "-d", "--no-show-raw-insn", path],
            capture_output=True, text=True, check=True,
        ).stdout.splitlines()
        nodes = [n for n in (parse_line(l) for l in dis
                 if re.match(r"^\s+[0-9a-f]+:\t", l) or re.match(r"^[0-9a-f]+ <", l))
                 if n is not None]
        funcs = build_function_list(nodes)

        stats = Counter()
        problems = Counter()
        examples: dict[str, str] = {}
        for f in funcs:
            name = f.name
            stats["functions"] += 1
            stats["blocks"] += len(f.blocks)
            stats["insns"] += sum(len(b.insns) for b in f.blocks)
            stats["back_edges"] += len(f.back_edges())
            if f.back_edges():
                stats["functions_with_loops"] += 1
            starts = {b.addr for b in f.blocks}
            for b in f.blocks:
                if not b.insns:
                    problems["empty block"] += 1
                if b.insns and b.addr != b.insns[0].addr:
                    problems["block addr != first insn"] += 1
                for s in b.succs:
                    if s not in starts:
                        problems["succ is not a block start"] += 1
                        examples.setdefault("succ is not a block start", f"{name} {b.addr:x}->{s:x}")
                    if b.addr not in f.preds(s):
                        problems["pred/succ disagree"] += 1
                stats[f"kind:{b.kind}"] += 1
            if [b.addr for b in f.blocks] != sorted(b.addr for b in f.blocks):
                problems["blocks out of order"] += 1
            # single-block self-loops: the first scheduling target
            for src, dst in f.back_edges():
                if src == dst:
                    stats["self_loops"] += 1

        print(f"{Path(path).name}: " + ", ".join(
            f"{k}={v}" for k, v in stats.items() if not k.startswith("kind:")))
        print("    kinds: " + ", ".join(
            f"{k[5:]}={v}" for k, v in sorted(stats.items()) if k.startswith("kind:")))
        if problems:
            bad += sum(problems.values())
            for k, v in problems.most_common():
                print(f"    PROBLEM {v:>7}  {k}   {examples.get(k,'')}")
        else:
            print("    invariants: clean")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
