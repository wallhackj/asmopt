#!/usr/bin/env python3
"""Per-module verdict on -freorder-blocks-algorithm=simple.

The flag applies per translation unit, so the decision is per MODULE, not per
kernel -- and a module's kernels can disagree (`sat` has 12). For each module
this builds twice, measures every kernel that clears its own A/A floor under
both layouts, and reports a net verdict.

Structure matters for cost: build once per variant per module, then measure all
of that module's kernels from that one build. Rebuilding per kernel would
multiply the build cost by the kernel count for no benefit.

A kernel whose A/A floor exceeds --floor is excluded from the verdict rather
than reported: its number would be noise either way. A kernel whose checksum
differs between layouts aborts the module -- placement must not change answers.

Usage: tools/module_sweep.py [modules...] [--runs R] [--floor P]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout_probe import (BASE, STATS, build, gcc_version, kernels,  # noqa: E402
                          load_stats, measure, save_stats)

SIMPLE = BASE + " -freorder-blocks-algorithm=simple"
VERDICT_FILE = Path(__file__).resolve().parent.parent / "stats" / "module_verdicts.json"


def floor_and_time(module: str, kernel: str, runs: int):
    """(floor %, best ns, checksum) from two measurements of the same build."""
    a = measure(module, kernel, runs)
    b = measure(module, kernel, runs)
    if a is None or b is None:
        return None
    a_ns, b_ns = min(a[0]), min(b[0])
    floor = abs(a_ns - b_ns) / min(a_ns, b_ns) * 100
    return floor, min(a_ns, b_ns), a[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("modules", nargs="*")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--floor", type=float, default=1.0)
    args = ap.parse_args()

    inventory = kernels()
    per_module: dict[str, list[str]] = defaultdict(list)
    for k, m in inventory.items():
        per_module[m].append(k)
    targets = args.modules or sorted(per_module)

    gccv = gcc_version()
    rows = load_stats()
    fresh: list[dict] = []
    verdicts: dict[str, dict] = {}
    if VERDICT_FILE.exists():
        verdicts = json.loads(VERDICT_FILE.read_text())

    for module in targets:
        ks = sorted(per_module[module])
        print(f"\n=== {module} ({len(ks)} kernels) ===", flush=True)

        if not build(module, BASE):
            print("  BUILD FAILED (base)", flush=True)
            continue
        base: dict[str, tuple[float, float, str]] = {}
        for k in ks:
            got = floor_and_time(module, k, args.runs)
            if got is None:
                continue
            floor, ns, ck = got
            if floor > args.floor:
                print(f"  {k:24} floor {floor:5.2f}%  excluded", flush=True)
                continue
            base[k] = (floor, ns, ck)

        if not base:
            print("  no kernel in this module clears the floor; no verdict",
                  flush=True)
            verdicts[module] = {"verdict": "unmeasurable", "kernels": 0,
                                "when": int(time.time())}
            continue

        if not build(module, SIMPLE):
            print("  BUILD FAILED (simple)", flush=True)
            continue

        gains, aborted = [], False
        for k, (floor, base_ns, base_ck) in base.items():
            got = measure(module, k, args.runs)
            if got is None:
                continue
            samples, ck, n = got
            ns = min(samples)
            if ck != base_ck:
                print(f"  {k:24} REJECTED: checksum changed", flush=True)
                aborted = True
                break
            speedup = base_ns / ns
            gain = (speedup - 1) * 100
            mark = "REAL" if abs(gain) > floor else "noise"
            print(f"  {k:24} {base_ns:12.1f} -> {ns:12.1f} ns  "
                  f"{speedup:6.3f}x  floor {floor:4.2f}%  {mark}", flush=True)
            if abs(gain) > floor:
                gains.append(speedup)
            for variant, value in (("base", base_ns), ("reorder-simple", ns)):
                fresh.append({"kernel": k, "module": module, "variant": variant,
                              "n": n, "ns": value, "ck": base_ck,
                              "cflags": BASE if variant == "base" else SIMPLE,
                              "gcc": gccv, "core": "2", "floor_pct": floor,
                              "sweep": "per-module", "when": int(time.time())})

        if aborted:
            verdicts[module] = {"verdict": "rejected-checksum",
                                "when": int(time.time())}
        elif not gains:
            print(f"  verdict: DECLINE (no kernel moved beyond its floor)",
                  flush=True)
            verdicts[module] = {"verdict": "decline", "reason": "no movement",
                                "kernels": len(base), "when": int(time.time())}
        else:
            geo = 1.0
            for g in gains:
                geo *= g
            geo **= 1.0 / len(gains)
            losses = [g for g in gains if g < 1.0]
            adopt = geo > 1.0
            print(f"  verdict: {'ADOPT' if adopt else 'DECLINE'}  "
                  f"geomean {geo:.3f}x over {len(gains)} moved kernel(s), "
                  f"{len(losses)} regression(s)", flush=True)
            verdicts[module] = {
                "verdict": "adopt" if adopt else "decline",
                "geomean": geo, "moved": len(gains), "regressions": len(losses),
                "kernels": len(base), "cflags": SIMPLE, "gcc": gccv,
                "when": int(time.time())}

        save_stats(rows + fresh)
        VERDICT_FILE.write_text(json.dumps(verdicts, indent=1))

    print("\n=== verdicts ===")
    for m in sorted(verdicts):
        v = verdicts[m]
        extra = (f" geomean {v['geomean']:.3f}x over {v['moved']}"
                 if "geomean" in v else "")
        print(f"  {m:10} {v['verdict']:18}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
