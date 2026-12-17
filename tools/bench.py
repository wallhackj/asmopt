#!/usr/bin/env python3
"""Establish this machine's measurement resolution, then measure kernels.

Usage:
  tools/bench.py gate  [--core N] [--repeats R]   -- A/A floor, run this first
  tools/bench.py run   [--core N] [--repeats R]   -- per-kernel cycle counts
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from asmopt.measure import aa_gate, measure  # noqa: E402

BUILD = ROOT / "build"
KERNELS = {"k1": ("chain", 4096), "k2": ("ilp", 4096),
           "k3": ("gather", 4096), "k4": ("staged", 4096)}
# Fixed process overhead measured at 456,881 cycles (24% spread). At 2,000
# iterations that is 6.2% of the measurement; at 20,000 it is 0.65%. Longer is
# NOT uniformly better -- spread grows with wall-clock exposure to competing
# work -- but the minimum estimator is insensitive to that.
ITERS = 20000


def build() -> Path:
    BUILD.mkdir(exist_ok=True)
    out = BUILD / "driver"
    subprocess.run(
        ["gcc", "-O2", "-fno-asynchronous-unwind-tables",
         str(ROOT / "bench" / "kernels.c"), str(ROOT / "bench" / "driver.c"),
         "-o", str(out)],
        check=True,
    )
    return out


def expected(binary: Path, kernel: str, n: int) -> str:
    p = subprocess.run([str(binary), kernel, str(n), str(ITERS)],
                       capture_output=True, text=True, check=True)
    return p.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gate", "run"])
    ap.add_argument("--core", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--gate", type=float, default=2.0)
    args = ap.parse_args()

    binary = build()
    pin = f"core {args.core}" if args.core is not None else "unpinned"

    if args.mode == "gate":
        print(f"A/A gate — one binary, two arms, {args.repeats} repeats each, {pin}\n")
        worst = worst_min = 0.0
        for kernel, (label, n) in KERNELS.items():
            exp = expected(binary, kernel, n)
            cmd = [str(binary), kernel, str(n), str(ITERS)]
            r = aa_gate(cmd, exp, args.repeats, args.core, args.gate)
            worst = max(worst, r.resolution_pct)
            worst_min = max(worst_min, r.min_delta_pct)
            print(f"  {kernel} ({label})")
            print(f"    arm A  median {r.a.median_cycles:>14,.0f} cyc   "
                  f"spread {r.a.spread_pct:5.2f}%")
            print(f"    arm B  median {r.b.median_cycles:>14,.0f} cyc   "
                  f"spread {r.b.spread_pct:5.2f}%")
            print(f"    median delta {r.delta_pct:5.2f}%  ->  floor "
                  f"{r.resolution_pct:5.2f}%   "
                  f"{'trustworthy' if r.trustworthy else 'NOT trustworthy'}"
                  f" / machine {'quiet' if r.quiet else 'BUSY'}")
            print(f"    min    delta {r.min_delta_pct:5.2f}%  ->  floor "
                  f"{r.min_delta_pct:5.2f}%   (one-sided interference: "
                  f"minima are the honest estimator)\n")
        print(f"Worst floor, median estimator: {worst:.2f}%")
        print(f"Worst floor, min    estimator: {worst_min:.2f}%")
        print(f"\nOn this machine, in this state, a speedup below "
              f"{worst_min:.2f}% is not measurable.")
        return 0

    print(f"Kernel cycle counts — {args.repeats} repeats, {pin}\n")
    for kernel, (label, n) in KERNELS.items():
        exp = expected(binary, kernel, n)
        r = measure([str(binary), kernel, str(n), str(ITERS)], exp,
                    args.repeats, args.core, name=kernel)
        per_elem = r.min_cycles / (ITERS * n)
        print(f"  {kernel} ({label:7s}) min {r.min_cycles:>14,.0f} cyc  "
              f"{r.median_instructions:>14,.0f} insn  "
              f"{per_elem:6.3f} cyc/element  spread {r.spread_pct:5.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
