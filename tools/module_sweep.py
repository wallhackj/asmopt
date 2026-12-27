#!/usr/bin/env python3
"""Per-module verdict on a variant CFLAGS set.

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

The default variant is block placement (`-freorder-blocks-algorithm=simple`).
--flags swaps in any other extra CFLAGS (e.g. `--flags=-flto`); its rows are
labelled from those flags and its verdicts go to their own file so a custom
sweep cannot overwrite the placement sweep's stats/module_verdicts.json.

A speedup above --max-speedup is recorded with status "implausible" and kept
out of the geomean: a whole-benchmark ratio that large usually means the timed
work was eliminated (e.g. an LTO-inlined pure call hoisted out of the timing
loop), which the checksum cannot see because the answer is unchanged. The raw
ratio, the threshold, and the kernel are all recorded so the judgement is
auditable; a module with only implausible kernels gets verdict "implausible",
never "decline: no movement".

Usage: tools/module_sweep.py [modules...] [--runs R] [--floor P]
                             [--flags=-flto] [--max-speedup X]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout_probe import (BASE, build, gcc_version, kernels,  # noqa: E402
                          load_stats, measure, save_stats)

STATS_DIR = Path(__file__).resolve().parent.parent / "stats"
PLACEMENT_VARIANT = "reorder-simple"
PLACEMENT_FLAGS = BASE + " -freorder-blocks-algorithm=simple"


def variant_for(extra_flags: str | None) -> tuple[str, str]:
    """(variant name, CFLAGS) for the arm under test."""
    extra = (extra_flags or "").strip()
    if not extra:
        return PLACEMENT_VARIANT, PLACEMENT_FLAGS
    return f"flags={extra}", BASE + " " + extra


def verdict_path(extra_flags: str | None, stats_dir: Path = STATS_DIR) -> Path:
    """Placement verdicts keep their historical file; other variants get theirs."""
    extra = (extra_flags or "").strip()
    if not extra:
        return stats_dir / "module_verdicts.json"
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", extra).strip("_-")
    return stats_dir / f"module_verdicts.{slug}.json"


def floor_and_time(module: str, kernel: str, runs: int):
    """(floor %, best ns, checksum) from two measurements of the same build."""
    a = measure(module, kernel, runs)
    b = measure(module, kernel, runs)
    if a is None or b is None:
        return None
    a_ns, b_ns = min(a[0]), min(b[0])
    floor = abs(a_ns - b_ns) / min(a_ns, b_ns) * 100
    return floor, min(a_ns, b_ns), a[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("modules", nargs="*")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--floor", type=float, default=1.0)
    ap.add_argument("--flags", default=None,
                    help="flags to add to the baseline CFLAGS for the variant "
                         "arm, e.g. --flags=-flto")
    ap.add_argument("--max-speedup", type=float, default=2.0,
                    help="a 'speedup' beyond this is recorded as implausible "
                         "(suspect eliminated work) and not counted as a win")
    args = ap.parse_args(argv)

    variant, simple = variant_for(args.flags)
    vfile = verdict_path(args.flags, STATS_DIR)
    if args.flags:
        print(f"variant CFLAGS += {args.flags}")

    inventory = kernels()
    per_module: dict[str, list[str]] = defaultdict(list)
    for k, m in inventory.items():
        per_module[m].append(k)
    targets = args.modules or sorted(per_module)

    gccv = gcc_version()
    rows = load_stats()
    fresh: list[dict] = []
    verdicts: dict[str, dict] = {}
    if vfile.exists():
        verdicts = json.loads(vfile.read_text())

    def write_verdicts() -> None:
        vfile.parent.mkdir(parents=True, exist_ok=True)
        vfile.write_text(json.dumps(verdicts, indent=1))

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
                                "variant": variant, "cflags": simple,
                                "gcc": gccv, "implausible": 0,
                                "max_speedup": args.max_speedup,
                                "when": int(time.time())}
            write_verdicts()
            continue

        if not build(module, simple):
            print("  BUILD FAILED (variant)", flush=True)
            continue

        gains, implausible, aborted = [], [], False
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
            status = "ok"
            if speedup > args.max_speedup:
                status = "implausible"
                implausible.append(k)
                print(f"  {k:24} {base_ns:12.1f} -> {ns:12.1f} ns  "
                      f"{speedup:6.3f}x > max {args.max_speedup:.2f}x  "
                      f"IMPLAUSIBLE -- suspect eliminated work; recorded, "
                      f"not counted", flush=True)
            else:
                mark = "REAL" if abs(gain) > floor else "noise"
                print(f"  {k:24} {base_ns:12.1f} -> {ns:12.1f} ns  "
                      f"{speedup:6.3f}x  floor {floor:4.2f}%  {mark}",
                      flush=True)
                if abs(gain) > floor:
                    gains.append(speedup)
            for vname, value, vcflags, vstatus in (
                    ("base", base_ns, BASE, "ok"),
                    (variant, ns, simple, status)):
                fresh.append({"kernel": k, "module": module, "variant": vname,
                              "n": n, "ns": value, "ck": base_ck,
                              "cflags": vcflags, "gcc": gccv, "core": "2",
                              "floor_pct": floor, "status": vstatus,
                              "speedup": speedup if vname != "base" else 1.0,
                              "max_speedup": args.max_speedup,
                              "sweep": "per-module",
                              "when": int(time.time())})

        meta = {"variant": variant, "cflags": simple, "gcc": gccv,
                "max_speedup": args.max_speedup,
                "implausible": len(implausible), "when": int(time.time())}
        if aborted:
            verdicts[module] = {"verdict": "rejected-checksum", **meta}
        elif gains:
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
                "geomean": geo, "moved": len(gains),
                "regressions": len(losses), "kernels": len(base), **meta}
        elif implausible:
            print(f"  verdict: IMPLAUSIBLE  {len(implausible)} kernel(s) above "
                  f"max_speedup {args.max_speedup:.2f}x; not counted",
                  flush=True)
            verdicts[module] = {
                "verdict": "implausible",
                "reason": f"{len(implausible)} kernel(s) above max_speedup "
                          f"{args.max_speedup}",
                "kernels": len(base), **meta}
        else:
            print("  verdict: DECLINE (no kernel moved beyond its floor)",
                  flush=True)
            verdicts[module] = {"verdict": "decline", "reason": "no movement",
                                "kernels": len(base), **meta}

        save_stats(rows + fresh)
        write_verdicts()

    print("\n=== verdicts ===")
    for m in sorted(verdicts):
        v = verdicts[m]
        extra = (f" geomean {v['geomean']:.3f}x over {v['moved']}"
                 if "geomean" in v else "")
        print(f"  {m:10} {v['verdict']:18}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
