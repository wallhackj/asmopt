# Unlock log

Every change or deletion of a file under `tests/locked/` is recorded here,
with approval, before `tools/verify_locks.py --force` is run. See `AGREEMENT.md` §3.

---

## 2026-12-17 — remove `test_tripwire_demo.py`
- **Approved by:** n/a — scaffolding, never a real test.
- **What:** deleted.
- **Why:** it existed only to prove the tripwire fires (it does: it caught an edit,
  refused to self-launder via `--record`, and the pre-commit hook rejected the
  commit). It asserts nothing about asmopt, so leaving it locked would be noise.

## 2026-12-17 — drop `tests/locked/__pycache__/*.pyc` from the manifest
- **Approved by:** n/a — never tests; a defect in `tools/verify_locks.py`.
- **What:** three `.pyc` entries removed from `tests/LOCKS.sha256`; the tool now
  ignores `__pycache__`, `*.pyc`, `*.pyo`.
- **Why:** bytecode is regenerated on every run, so those hashes changed
  constantly and the tripwire would have reported CHANGED on every invocation.
  A tripwire that fires spuriously gets ignored, which defeats it. No test
  assertion was touched.
