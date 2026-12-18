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

## 2026-12-18 — correct the division example in `test_tabulate.py`
- **Approved by:** the user ("fix asmopt"), after I flagged the defect and
  declined to force it.
- **What:** inserted `xor %edx,%edx` into the two `div` examples in
  `TestAcceptance`, and corrected the module docstring's claim of "exactly one
  live-out register" to "at most two".
- **Why the old test was wrong:** it locked

      movzbl %al,%eax ; mov $0x7,%ecx ; div %rcx

  as a pure function of `%al` with 256 entries. `div %rcx` divides **RDX:RAX**
  by RCX, so the block also reads RDX — two inputs, not one — and tabulating it
  on `%al` alone would be a miscompilation. `asmopt.tabulate` was correctly
  rejecting it; the test demanded unsound behaviour. The implementation was not
  changed to make this pass.

  The docstring was wrong for a second reason: `div` writes both the quotient
  (RAX) and the remainder (RDX), both of which the System V exit model counts
  as live, so a one-output restriction can never accept a division block. The
  detector already allows up to `MAX_OUTPUTS = 2` and sizes the table at
  8 bytes per output per domain point.
