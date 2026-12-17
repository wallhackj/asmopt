#!/usr/bin/env python3
"""Differential fuzzer for the fusion rules: run both versions on real silicon.

For each random sequence it builds two functions that are identical except that
one has been through the fusion pass, runs both over many random register
inputs, and compares the live outputs. A rule that fires when its side
condition does not hold shows up as a mismatch.

Two epilogues decide what "live" means, and they are the point of the design:

  flags-dead  mov %rdx,%rax            -- flags die; lea substitution is legal
  flags-live  setb %al; movzbl; add    -- CF is live; it must NOT be legal

So the same body is tested in a context where fusion is allowed and one where
it is forbidden, and a rule that ignores liveness fails the second.

Usage: tools/fuzz_fuse.py [--cases N] [--seed S] [--inputs K]
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from asmopt.cfg import build_functions  # noqa: E402
from asmopt.fuse import fuse_block  # noqa: E402
from asmopt.live import Liveness  # noqa: E402
from asmopt.parse import Imm, Insn, Mem, Reg, parse_line  # noqa: E402

#: Caller-saved only, and %rdi is reserved for the input pointer.
REGS = ("rax", "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11")
SCALES = (1, 2, 4, 8)

#: Tails appended to the body BEFORE fusion runs, so liveness sees them. The
#: flags-live tail reads CF, which must forbid every lea substitution in the
#: body; the flags-dead tail permits them. Both leave the result in %rax.
EPILOGUES = {
    "flags-dead": ["mov    %rdx,%rax"],
    "flags-live": ["setb   %al", "movzbl %al,%eax", "add    %rdx,%rax"],
}


#: Templates the rules can actually match. Purely random instruction soup
#: almost never lines a destination up twice in a row -- 80 random bodies
#: produced 0 fusions -- so the generator plants real patterns and surrounds
#: them with noise, rather than hoping.
def _template(rng: random.Random) -> list[str]:
    a, b, d = rng.sample(REGS, 3)
    k = rng.randint(0, 5)
    c1, c2 = rng.randint(-64, 64), rng.randint(-64, 64)
    return rng.choice([
        [f"mov    %{a},%{d}", f"add    %{b},%{d}"],
        [f"mov    %{a},%{d}", f"mov    %{d},%{b}"],
        [f"add    ${c1:#x},%{d}", f"add    ${c2:#x},%{d}"],
        [f"lea    {c1:#x}(%{a}),%{d}", f"lea    {c2:#x}(%{d}),%{b}"],
        [f"mov    %{a},%{d}", f"shl    ${k:#x},%{d}", f"add    %{b},%{d}"],
        # Near-misses, to exercise the negative paths on real hardware too.
        [f"mov    %{a},%{d}", f"add    %{d},%{d}"],
        [f"mov    %{a},%{d}", f"shl    ${k:#x},%{d}", f"add    %{d},%{d}"],
    ])


def random_body(rng: random.Random, length: int) -> list[str]:
    out = []
    if rng.random() < 0.85:
        out.extend(_template(rng))
    for _ in range(length):
        kind = rng.choice(["mov", "add", "addi", "shl", "lea1", "lea2"])
        x, y, z = (rng.choice(REGS) for _ in range(3))
        if kind == "mov":
            out.append(f"mov    %{x},%{y}")
        elif kind == "add":
            out.append(f"add    %{x},%{y}")
        elif kind == "addi":
            out.append(f"add    ${rng.randint(-64, 64):#x},%{y}")
        elif kind == "shl":
            out.append(f"shl    ${rng.randint(0, 5):#x},%{y}")
        elif kind == "lea1":
            out.append(f"lea    {rng.randint(-64, 64):#x}(%{x}),%{y}")
        else:
            out.append(f"lea    (%{x},%{y},{rng.choice(SCALES)}),%{z}")
    return out


def to_insns(lines: list[str]) -> list[Insn]:
    text = ["0000000000001000 <t>:"] + [
        f"    {0x1000 + i * 4:x}:\t{l}" for i, l in enumerate(lines)
    ]
    return [n for n in map(parse_line, text) if n is not None]


def fuse(lines: list[str]) -> tuple[list[str], int]:
    """Run the real pipeline; return (fused lines, instructions saved)."""
    f = build_functions(to_insns(lines))["t"]
    live = Liveness(f)
    out = fuse_block(f, live, f.blocks[0].addr)
    return [_gas(i) for i in out], len(f.blocks[0].insns) - len(out)


def _operand(op) -> str:
    if isinstance(op, Reg):
        return f"%{op.name}"
    if isinstance(op, Imm):
        return f"${op.value:#x}" if op.fmt == "hex" else f"${op.value}"
    if isinstance(op, Mem):
        text = "" if op.disp is None else f"{op.disp:#x}"
        inner = f"%{op.base}" if op.base else ""
        if op.index:
            inner += f",%{op.index},{op.scale}"
        return text + (f"({inner})" if inner else "")
    raise AssertionError(f"unexpected operand {op!r}")


def _gas(insn: Insn) -> str:
    """Render for the GNU assembler, with an explicit 64-bit suffix."""
    mnem = insn.mnemonic
    if mnem in ("mov", "add", "shl", "lea", "sub", "and", "or", "xor"):
        mnem += "q"
    ops = ",".join(_operand(o) for o in insn.operands)
    return f"{mnem} {ops}" if ops else mnem


def emit(name: str, body: list[str], epilogue: list[str]) -> str:
    """A function that loads 8 registers from (%rdi), runs body, returns %rax."""
    loads = "\n".join(f"\tmovq\t{8 * i}(%rdi), %{r}"
                      for i, r in enumerate(REGS) if r != "rax")
    # %rax last, since it is also the scratch used by the loads' base.
    loads += f"\n\tmovq\t{8 * REGS.index('rax')}(%rdi), %rax"
    lines = "\n".join("\t" + b.replace("    ", "\t", 1) for b in body)
    epi = "\n".join("\t" + e.replace("    ", "\t", 1) for e in epilogue)
    return (f"\t.globl\t{name}\n\t.type\t{name}, @function\n{name}:\n"
            f"{loads}\n\tclc\n{lines}\n{epi}\n\tret\n"
            f"\t.size\t{name}, .-{name}\n")


DRIVER = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
uint64_t orig(const uint64_t *in);
uint64_t opt(const uint64_t *in);
int main(int argc, char **argv) {
    uint64_t s = 0x9e3779b97f4a7c15u, in[8], bad = 0;
    long k = atol(argv[1]);
    for (long t = 0; t < k; t++) {
        for (int i = 0; i < 8; i++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            /* mix in extremes so carries and sign boundaries get hit */
            in[i] = (t % 4 == 0) ? (uint64_t)-1 - (s & 3)
                  : (t % 4 == 1) ? (s & 1)
                  : s;
        }
        if (orig(in) != opt(in)) { bad++; if (bad == 1)
            printf("MISMATCH t=%ld orig=%llu opt=%llu\n", t,
                   (unsigned long long)orig(in), (unsigned long long)opt(in)); }
    }
    printf("%llu\n", (unsigned long long)bad);
    return bad != 0;
}
"""


def run_case(tmp: Path, body: list[str], fused: list[str], epilogue: list[str],
             inputs: int) -> tuple[bool, str]:
    asm = tmp / "pair.s"
    asm.write_text(emit("orig", body, epilogue) + emit("opt", fused, epilogue))
    (tmp / "drv.c").write_text(DRIVER)
    exe = tmp / "pair"
    build = subprocess.run(
        ["gcc", "-O1", "-o", str(exe), str(tmp / "drv.c"), str(asm)],
        capture_output=True, text=True,
    )
    if build.returncode != 0:
        errors = [l for l in build.stderr.splitlines() if "error:" in l]
        return False, "BUILD FAILED: " + (errors[0] if errors else build.stderr[:160])
    run = subprocess.run([str(exe), str(inputs)], capture_output=True, text=True)
    return run.returncode == 0, run.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--inputs", type=int, default=400)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    stats = {"generated": 0, "fused": 0, "checked": 0, "mismatch": 0,
             "build_failed": 0, "saved": 0}
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for _ in range(args.cases):
            body = random_body(rng, rng.randint(1, 4))
            for epi_name, epilogue in EPILOGUES.items():
                stats["generated"] += 1
                # Fuse the body AND its tail together: the tail is what makes
                # flags live or dead, so excluding it from the analysis would
                # make the flags-live arm test nothing at all.
                whole = body + epilogue
                fused, saved = fuse(whole)
                if saved == 0:
                    stats[f"no_fusion_{epi_name}"] = stats.get(
                        f"no_fusion_{epi_name}", 0) + 1
                    continue
                stats["fused"] += 1
                stats["saved"] += saved
                ok, out = run_case(tmp, whole, fused, [], args.inputs)
                if out.startswith("BUILD"):
                    stats["build_failed"] += 1
                    failures.append(f"[{epi_name}] {out}\n  " + " ; ".join(body))
                    continue
                stats["checked"] += 1
                if not ok:
                    stats["mismatch"] += 1
                    failures.append(
                        f"[{epi_name}] {out}\n  orig: " + " ; ".join(body)
                        + "\n  opt : " + " ; ".join(fused))

    for key in sorted(stats):
        print(f"  {key:20} {stats[key]}")
    for f in failures[:10]:
        print("\n" + f)
    return 1 if stats["mismatch"] or stats["build_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
