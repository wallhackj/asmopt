#!/usr/bin/env python3
"""Tripwire for locked tests.

Recomputes SHA-256 of every file under tests/locked/ and compares against
tests/LOCKS.sha256. Adding a new test is allowed (it is reported, then recorded
with --record). Changing or deleting a locked test is a failure.

Exit 0 = clean, 1 = a locked test changed or vanished, 2 = unrecorded new tests.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCKED = ROOT / "tests" / "locked"
MANIFEST = ROOT / "tests" / "LOCKS.sha256"


def _ignored(p: Path) -> bool:
    """Build artefacts are not tests. Locking them makes the tripwire cry wolf."""
    return "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def current() -> dict[str, str]:
    return {
        str(p.relative_to(ROOT)): digest(p)
        for p in sorted(LOCKED.rglob("*"))
        if p.is_file() and not _ignored(p)
    }


def recorded() -> dict[str, str]:
    if not MANIFEST.exists():
        return {}
    out = {}
    for line in MANIFEST.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            h, name = line.split("  ", 1)
            out[name] = h
    return out


def main() -> int:
    now, was = current(), recorded()

    changed = [n for n in was if n in now and now[n] != was[n]]
    missing = [n for n in was if n not in now]
    added = [n for n in now if n not in was]

    if "--record" in sys.argv:
        if changed or missing:
            print("refusing to record: locked tests changed or are missing.")
            for n in changed:
                print(f"  CHANGED {n}")
            for n in missing:
                print(f"  MISSING {n}")
            print("to amend a locked test, get approval and write tests/UNLOCKS.md first,")
            print("then re-record with --force.")
            return 1
        MANIFEST.write_text(
            "# sha256 of locked tests. Changing a locked test needs approval + tests/UNLOCKS.md.\n"
            + "".join(f"{h}  {n}\n" for n, h in sorted(now.items()))
        )
        print(f"recorded {len(now)} locked test file(s)" + (f", {len(added)} new" if added else ""))
        return 0

    if "--force" in sys.argv:
        MANIFEST.write_text(
            "# sha256 of locked tests. Changing a locked test needs approval + tests/UNLOCKS.md.\n"
            + "".join(f"{h}  {n}\n" for n, h in sorted(now.items()))
        )
        print(f"FORCE-recorded {len(now)} locked test file(s); {len(changed)} changed, {len(missing)} removed")
        return 0

    for n in changed:
        print(f"CHANGED {n}")
    for n in missing:
        print(f"MISSING {n}")
    for n in added:
        print(f"NEW     {n}  (allowed; run tools/verify_locks.py --record)")

    if changed or missing:
        print(f"\nFAIL: {len(changed)} locked test(s) modified, {len(missing)} removed.")
        return 1
    if added:
        print(f"\nOK with {len(added)} unrecorded new test file(s).")
        return 2
    print(f"OK: {len(now)} locked test file(s) unchanged.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
