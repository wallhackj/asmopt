# Working agreement

Agreed 2026-12-17.

## 1. Suggestions get judged, not rubber-stamped

You propose; I evaluate on merit and answer **yes** or **no** with a reason.
"No" means I think it will cost more than it buys, or that it is wrong — and I
will say which. If you reaffirm a suggestion after I object, it is your call:
I build the full thing and record the objection in the commit message, rather
than arguing it again or quietly building a watered-down version.

What I will not do: agree in order to be agreeable, or hedge a "no" into a
"maybe" to avoid the friction.

## 2. TDD

Failing test first. Then the smallest implementation that passes it. No
implementation code lands without a test that failed before it.

## 3. Locked tests

Tests under `tests/locked/` are fixed. Their SHA-256 hashes live in
`tests/LOCKS.sha256`, enforced by `tools/verify_locks.py` and a `pre-commit`
hook (`git config core.hooksPath .githooks`).

- **Adding** a locked test: always allowed. `tools/verify_locks.py --record`.
- **Changing or deleting** one: needs your explicit approval *and* an entry in
  `tests/UNLOCKS.md` saying what changed, why the old test was wrong, and when.
  Only then `tools/verify_locks.py --force`.

Why an unlock path exists at all: a locked *wrong* test forces the
implementation to be wrong to match it. The lock's job is to stop me from
quietly editing an inconvenient test, not to make the suite unfixable.

### What this lock can and cannot do

It **cannot** physically stop me — I have shell access and could rewrite the
manifest, `chmod`, or `git commit --no-verify`. It **can** guarantee that doing
any of that shows up in the diff and in the verify output. The lock is a
tripwire, not a cage, and it holds exactly as long as you read the diff.

Standing rule, independent of the hook: **a test that fails is a finding to
report, never a test to edit.**
