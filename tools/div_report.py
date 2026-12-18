#!/usr/bin/env python3
"""Count loop-invariant integer divisions — the one asm-level gap GCC leaves.

GCC strength-reduces division only by COMPILE-TIME constants. When the divisor
is a runtime value that happens to be loop-invariant, it emits `div` every
iteration: 18-59 cycles measured on this machine (TABULATE.md) against roughly
5 for a reciprocal multiply-shift. That is the gap libdivide exists to fill.

This counts the opportunity before anything is built. Three tiers, narrowing:

  1. every div/idiv
  2. those inside a loop body
  3. those whose DIVISOR register is never written in that loop body
     -- the ones a hoisted reciprocal would serve

Loop bodies are approximated from back edges in address order, which is exact
for the reducible, address-ordered CFGs a C compiler emits and conservative
otherwise (a wider body can only make a divisor look variant, never invariant).

Usage: tools/div_report.py <binary|.dis> ...
"""
from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from asmopt.cfg import build_function_list  # noqa: E402
from asmopt.effects import effects_of  # noqa: E402
from asmopt.parse import Reg, parse_line  # noqa: E402
from asmopt.regs import is_register, read_slice  # noqa: E402

ADDR = re.compile(r"^\s+[0-9a-f]+:\t")
LBL = re.compile(r"^[0-9a-f]+\s+<")
DIV = {"div", "idiv", "divb", "divw", "divl", "divq",
       "idivb", "idivw", "idivl", "idivq"}


def loop_bodies(func):
    """{back-edge target -> set of block addresses in that loop}."""
    starts = [b.addr for b in func.blocks]
    out = {}
    for b in func.blocks:
        for s in b.succs:
            if s <= b.addr:                       # a backward edge
                body = {a for a in starts if s <= a <= b.addr}
                out.setdefault(s, set()).update(body)
    return out


def main() -> int:
    grand = Counter()
    for path in sys.argv[1:]:
        lines = (Path(path).read_text(errors="replace").splitlines()
                 if path.endswith((".dis", ".s")) else
                 subprocess.run(["objdump", "-d", "--no-show-raw-insn", path],
                                capture_output=True, text=True,
                                check=True).stdout.splitlines())
        nodes = [n for n in (parse_line(l) for l in lines
                 if ADDR.match(l) or LBL.match(l)) if n is not None]

        stats = Counter()
        examples = []
        for f in build_function_list(nodes):
            by_addr = {b.addr: b for b in f.blocks}
            loops = loop_bodies(f)
            for b in f.blocks:
                for insn in b.insns:
                    if insn.mnemonic not in DIV:
                        continue
                    stats["div"] += 1
                    in_loops = [t for t, body in loops.items() if b.addr in body]
                    if not in_loops:
                        continue
                    stats["in_loop"] += 1
                    divisor = next((o for o in insn.operands
                                    if isinstance(o, Reg) and is_register(o.name)),
                                   None)
                    if divisor is None:
                        stats["divisor_in_memory"] += 1
                        continue
                    want = read_slice(divisor.name)
                    variant = False
                    for t in in_loops:
                        for a in loops[t]:
                            for other in by_addr[a].insns:
                                if other is insn:
                                    continue
                                if any(w.overlaps(want)
                                       for w in effects_of(other).writes):
                                    variant = True
                                    break
                            if variant:
                                break
                        if variant:
                            break
                    if variant:
                        stats["divisor_varies"] += 1
                        continue
                    # Hot or cold? GCC's -freorder-blocks-and-partition (which
                    # -fprofile-use turns on) moves profile-rare code into a
                    # `.cold` partition. A division the profile says is rarely
                    # executed is not an opportunity, and on this corpus nearly
                    # all of them are exactly that -- the fallback path left
                    # behind after value profiling specialised the hot one.
                    cold = ".cold" in f.name
                    stats["INVARIANT_cold" if cold else "INVARIANT_hot"] += 1
                    if not cold and len(examples) < 8:
                        examples.append(
                            f"{f.name}@{insn.addr:x} {insn.mnemonic} "
                            f"%{divisor.name}")
        grand.update(stats)
        print(f"{Path(path).name:22} div={stats['div']:<5} "
              f"in_loop={stats['in_loop']:<5} "
              f"divisor_varies={stats['divisor_varies']:<5} "
              f"invariant: HOT={stats['INVARIANT_hot']:<4} "
              f"cold={stats['INVARIANT_cold']}")
        for e in examples:
            print(f"      {e}")
    print(f"\nTOTAL  div={grand['div']}  in_loop={grand['in_loop']}  "
          f"loop-invariant divisor: HOT={grand['INVARIANT_hot']}  "
          f"cold={grand['INVARIANT_cold']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
