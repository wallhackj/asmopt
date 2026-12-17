#!/usr/bin/env python3
"""Parse+render every instruction in a binary's disassembly; report failures.

Usage: tools/check_roundtrip.py <binary|.dis file> ...

Not a locked test -- a sweep tool. The locked test covers a 2546-line sample;
this covers everything, and is how new instruction forms get found.
"""
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from asmopt.parse import Insn, parse_line, render  # noqa: E402

ADDR = re.compile(r"^\s+[0-9a-f]+:\t")


def lines_of(path: str) -> list[str]:
    if path.endswith(".dis") or path.endswith(".s"):
        return Path(path).read_text(errors="replace").splitlines()
    return subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", path],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()


def main() -> int:
    worst = 0
    for path in sys.argv[1:]:
        total = bad = 0
        reasons: Counter[str] = Counter()
        examples: dict[str, str] = {}
        mnem: set[str] = set()
        for ln in lines_of(path):
            if not ADDR.match(ln):
                continue
            total += 1
            want = " ".join(ADDR.sub("", ln).split("#")[0].split())
            try:
                node = parse_line(ln)
                got = " ".join(render(node).split())
                mnem.add(node.mnemonic if isinstance(node, Insn) else "?")
                if got != want:
                    bad += 1
                    reasons["render-mismatch"] += 1
                    examples.setdefault("render-mismatch", f"{want!r} -> {got!r}")
            except Exception as exc:                       # noqa: BLE001
                bad += 1
                key = str(exc)[:60]
                reasons[key] += 1
                examples.setdefault(key, ln.strip()[:88])
        pct = 100.0 * (total - bad) / total if total else 100.0
        print(f"{Path(path).name}: {total} insns, {len(mnem)} mnemonics, "
              f"{bad} failures ({pct:.4f}% clean)")
        for key, n in reasons.most_common(8):
            print(f"    {n:>7}  {key}\n             e.g. {examples[key]}")
        worst = max(worst, bad)
    return 1 if worst else 0


if __name__ == "__main__":
    sys.exit(main())
