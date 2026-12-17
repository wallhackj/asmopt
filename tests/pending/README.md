# Pending tests

Written, not yet locked, because the module under test does not exist yet.
They are out of `tests/locked/` so the locked suite stays green — a red locked
suite trains you to ignore it.

- `test_gas.py` — the GAS/.s front-end (`asmopt.gas`). Written during the
  harness work, then deferred: the harness assembles and times `.s` files but
  does not need to parse them. Move back into `tests/locked/` (with
  `kernels.s` into `tests/locked/data/`) when `asmopt.gas` is implemented.
