#!/usr/bin/env python3
"""Does basic-block / function PLACEMENT have headroom on real omni-lang kernels?

Step 0 of the block-placement plan: before building a CFG-driven layout pass,
find out whether layout moves cycles at all on this machine, using the
project's own kernels rather than synthetic C.

Method
------
Pick kernels AT RANDOM each invocation (so nothing gets tuned to one kernel),
rebuild that kernel's module under several placement-only compiler variants,
check the output checksum is unchanged, and only then measure. Results append
to stats/layout.json, so repeated runs accumulate coverage across the 166
kernels instead of re-measuring one.

Every variant changes only WHERE code is placed -- block order, function
alignment, hot/cold splitting -- never what is computed. A variant whose
checksum differs is rejected, not reported.

Each row records the full CFLAGS and the gcc version: a measured flag is only
valid in the build it was measured in.

Usage: tools/layout_probe.py [--kernels N] [--seed S] [--runs R] [--list]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

DEMO = Path("/home/operator/workspace/omni-lang/demo")
BENCH = DEMO / "bench"
TRUTH = BENCH / "truth" / "truth.json"
STATS = Path(__file__).resolve().parent.parent / "stats" / "layout.json"
CORE = "2"                       # the core the omni bench pins to

BASE = ("-O3 -march=znver1 -fno-math-errno -falign-functions=64 "
        "-fstack-protector-strong -fcf-protection=full "
        "-fno-omit-frame-pointer")

#: Placement-only variants. Each is (name, CFLAGS).
VARIANTS: list[tuple[str, str]] = [
    ("base", BASE),
    ("no-reorder-blocks", BASE + " -fno-reorder-blocks"),
    ("reorder-simple", BASE + " -freorder-blocks-algorithm=simple"),
    ("align-fn-off", BASE.replace("-falign-functions=64", "-fno-align-functions")),
    ("align-fn-4096", BASE.replace("-falign-functions=64", "-falign-functions=4096")),
    ("align-loops-32", BASE + " -falign-loops=32 -falign-jumps=32"),
    ("hot-cold-split", BASE + " -freorder-blocks-and-partition"),
    # Identical to `base`, rebuilt and measured LAST. Any difference between
    # this and `base` is pure noise plus machine drift over the sweep, and it
    # is the floor every other row has to clear. Without it a 1.4x on an 82us
    # kernel is indistinguishable from a lucky round.
]

RESULT = re.compile(r"^RESULT (\S+) (\d+) (\S+) (\S+) (\S+) (\d+) (\S+) (\d+) (\S+)")


def kernels() -> dict[str, str]:
    """kernel name -> module, from the project's own ground-truth store."""
    recs = json.loads(TRUTH.read_text())["records"]
    return {v["kernel"]: v["module"] for v in recs.values()}


def gcc_version() -> str:
    out = subprocess.run(["gcc", "--version"], capture_output=True, text=True)
    return out.stdout.splitlines()[0] if out.stdout else "unknown"


def build(module: str, cflags: str) -> bool:
    """Build one module. Returns False if the build is not COMPARABLE.

    Changing CFLAGS changes omni's build_key, which makes it drop any flags
    `optimize.py` had measured for that module -- it says so on stderr and
    carries on. `clique` carries -funroll-loops, so a CFLAGS-varying sweep was
    silently comparing `base WITH unrolling` against `variant WITHOUT it` and
    reporting the difference as a placement effect. That produced a 0.585x
    'regression' on clique/degrees that is not a placement result at all.
    """
    env = dict(os.environ, OMNI_CFLAGS=cflags)
    r = subprocess.run([sys.executable, "build.py", module], cwd=BENCH,
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        return False
    if "IGNORING applied flags" in (r.stdout + r.stderr):
        print(f"    NOT COMPARABLE: this build drops {module}'s applied flags; "
              f"any difference would be those flags, not placement")
        return False
    return True


def measure(module: str, kernel: str, runs: int):
    """(samples, checksum, n) -- one net-ns sample per process."""
    binary = BENCH / "bin" / module
    if not binary.exists():
        return None
    cmd = ([shutil.which("taskset"), "-c", CORE] if shutil.which("taskset") else []) \
        + [str(binary)]
    env = dict(os.environ, OMNI_ONLY=kernel)
    samples: list[float] = []
    checksum, size = None, None
    for _ in range(runs):
        r = subprocess.run(cmd, capture_output=True, text=True, env=env)
        for line in r.stdout.splitlines():
            m = RESULT.match(line)
            if not m or m.group(1) != kernel:
                continue
            name, n, omni, ref, restore, ok, err, reps, ck = m.groups()
            try:
                net = float(omni) - max(float(restore), 0.0)
            except ValueError:
                continue
            if net <= 0 or net != net or net == float("inf"):
                continue
            if int(ok) != 1:
                return None
            samples.append(net)
            checksum, size = ck, int(n)
    return (samples, checksum, size) if samples else None


def load_stats() -> list[dict]:
    if STATS.exists():
        return json.loads(STATS.read_text())
    return []


def save_stats(rows: list[dict]) -> None:
    STATS.parent.mkdir(parents=True, exist_ok=True)
    STATS.write_text(json.dumps(rows, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None,
                    help="re-verify one named kernel instead of sampling at "
                         "random (use to confirm a candidate, never to find one)")
    ap.add_argument("--floor", type=float, default=1.0,
                    help="max tolerable A/A floor in %% before a kernel is "
                         "declared unmeasurable and skipped")
    args = ap.parse_args()

    inventory = kernels()
    if args.list:
        print(f"{len(inventory)} kernels in {len(set(inventory.values()))} modules")
        return 0

    # Random every invocation unless a seed is given, so nothing is tuned to
    # one kernel. The seed used is recorded with the results.
    seed = args.seed if args.seed is not None else int(time.time() * 1000) % 2**31
    rng = random.Random(seed)
    if args.only:
        if args.only not in inventory:
            print(f"unknown kernel {args.only!r}")
            return 1
        chosen = [args.only]
    else:
        chosen = rng.sample(sorted(inventory), min(args.kernels, len(inventory)))
    print(f"seed {seed} -> kernels: {', '.join(chosen)}\n")

    gccv = gcc_version()
    rows = load_stats()
    fresh: list[dict] = []
    by_kernel: dict[str, dict[str, float]] = defaultdict(dict)
    spreads: dict[str, dict[str, float]] = defaultdict(dict)
    floors: dict[str, float] = {}
    rejected: list[str] = []

    unmeasurable: list[str] = []
    for kernel in chosen:
        module = inventory[kernel]
        baseline_ck = None
        print(f"{kernel} ({module})")

        # Establish the floor BEFORE sweeping anything. Two measurements of
        # the SAME build: whatever they disagree by, plus either one's spread,
        # is the smallest difference this kernel can support. `ger` (77us)
        # came back with a 49.8% floor and produced a 1.398x that was pure
        # noise; measuring it at all was the mistake, not interpreting it.
        if not build(module, BASE):
            print("    base                 BUILD FAILED\n")
            continue
        a = measure(module, kernel, args.runs)
        b = measure(module, kernel, args.runs)
        if a is None or b is None:
            print("    base                 no usable measurement\n")
            continue
        a_ns, b_ns = min(a[0]), min(b[0])
        aa_delta = abs(a_ns - b_ns) / min(a_ns, b_ns) * 100
        a_spread = (max(a[0]) - a_ns) / a_ns * 100
        b_spread = (max(b[0]) - b_ns) / b_ns * 100
        # The floor is the A/A delta between the two MINIMA, not the spread.
        # Interference is one-sided -- it only ever adds time -- so the minimum
        # rejects it and the spread merely measures how much there was. Using
        # spread as the floor rejected bs8, whose minima agree to 0.06%.
        # (Same conclusion as HARNESS.md reached for the cycle harness.)
        floor = aa_delta
        print(f"    {'A/A floor':20} {a_ns:12.1f} ns vs {b_ns:.1f} ns  "
              f"-> floor {floor:5.2f}%  (spread {a_spread:.0f}/{b_spread:.0f}%)")
        if floor > args.floor:
            print(f"    SKIPPED: floor {floor:.1f}% exceeds {args.floor}%; "
                  f"this kernel cannot support a layout claim\n")
            unmeasurable.append(f"{kernel}({floor:.0f}%)")
            continue
        floors[kernel] = floor

        for name, cflags in VARIANTS:
            if not build(module, cflags):
                print(f"    {name:20} BUILD FAILED")
                continue
            got = measure(module, kernel, args.runs)
            if got is None:
                print(f"    {name:20} no usable measurement")
                continue
            samples, ck, n = got
            ns = min(samples)
            spread = (max(samples) - ns) / ns * 100 if ns else 0.0
            if baseline_ck is None:
                baseline_ck = ck
            elif ck != baseline_ck:
                # Placement must not change the answer. If it did, the variant
                # is not a placement variant and must not be reported.
                print(f"    {name:20} REJECTED: checksum {ck} != {baseline_ck}")
                rejected.append(f"{kernel}/{name}")
                continue
            by_kernel[kernel][name] = ns
            spreads[kernel][name] = spread
            fresh.append({"kernel": kernel, "module": module, "variant": name,
                          "n": n, "ns": ns, "samples": samples,
                          "spread_pct": spread, "ck": ck, "cflags": cflags,
                          "gcc": gccv, "core": CORE, "seed": seed,
                          "when": int(time.time())})
            base = by_kernel[kernel].get("base")
            rel = f"{base / ns:6.3f}x" if base and ns else "    -   "
            print(f"    {name:20} {ns:12.1f} ns {rel}  spread {spread:5.1f}%")
        print()

    save_stats(rows + fresh)
    print(f"saved {len(fresh)} rows to {STATS} ({len(rows) + len(fresh)} total)\n")

    # The headline: the biggest placement-only speedup seen.
    print(f"{'kernel':18}{'floor':>8}{'fastest':>20}{'':>8}{'slowest':>20}{'':>8}  verdict")
    best = None
    for kernel, variants in by_kernel.items():
        base = variants.get("base")
        if not base or kernel not in floors:
            continue
        cands = {k: v for k, v in variants.items() if k != "base"}
        if not cands:
            continue
        floor = floors[kernel]
        fastest = min(cands, key=cands.get)
        slowest = max(cands, key=cands.get)
        up, down = base / cands[fastest], base / cands[slowest]
        # Report the worst regression too. Looking only for the fastest variant
        # made `degrees` -- where EVERY variant regresses, the worst by 41% --
        # print "within noise" instead of flagging the loss.
        gain_real = (up - 1) * 100 > floor
        loss_real = (1 - down) * 100 > floor
        verdict = ("gain" if gain_real else "") + ("/" if gain_real and loss_real else "") \
            + ("REGRESSION" if loss_real else "")
        print(f"{kernel:18}{floor:7.2f}%{fastest:>20}{up:8.3f}x"
              f"{slowest:>20}{down:8.3f}x  {verdict or 'within noise'}")
        if gain_real and (best is None or up > best[2]):
            best = (kernel, fastest, up, floor)
    print()
    if best:
        print(f"BEST placement-only win clearing its A/A floor: {best[2]:.3f}x "
              f"on {best[0]} via {best[1]} (floor {best[3]:.1f}%)")
    else:
        print("No variant cleared its A/A floor on these kernels.")
    if rejected:
        print(f"rejected (checksum changed): {', '.join(rejected)}")
    if unmeasurable:
        print(f"unmeasurable on this machine: {', '.join(unmeasurable)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
