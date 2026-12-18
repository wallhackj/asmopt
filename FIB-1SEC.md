# How large a Fibonacci number fits in one second

`t.om` computes Fibonacci by fast doubling over Karatsuba multiplication, big
integers in base 2^32 limbs. Measured 2026-12-18, Ryzen 7 PRO 1700, pinned to
core 7, minimum of 9 runs, timing only the `om_fib` call (not allocation or
checksumming). Driver: `bench/t_fib_driver.c`.

## Answer

| build | max index in 1.000 s | the number |
|---|---|---|
| **baseline** | **≈ 4,842,000** | ~3.36 M bits, **~1.01 million decimal digits** |
| PGO | ≈ 4,771,000 | ~1.5% lower |

Measured crossing, minimum seconds:

| index | baseline | PGO (trained at 4.65 M) |
|---|---|---|
| 4,400,000 | 0.8440 | 0.8702 |
| 4,600,000 | 0.9113 | 0.9492 |
| 4,800,000 | **0.9840** | 1.0086 |
| 5,000,000 | 1.0600 | 1.0960 |

**Verified correct at index 4,800,000** against Python's fast doubling: 104,137
limbs, identical low limbs (3138643968, 3069999761, 557647624, 313210109),
3,332,361 bits, ~1,003,141 decimal digits.

## PGO is a LOSS at this scale, and it is not a training artifact

At index 60,000 PGO is **1.147x faster** (T-OM.md). At index 4,650,000 it is
**slower**:

| build | min s | A/A floor | vs baseline |
|---|---|---|---|
| baseline | 0.9047 | 2.99% | 1.0000x |
| PGO trained 20k–800k | 0.9848 | 0.39% | **0.9187x** |
| PGO trained *at* 4.65 M | 0.9722 | 0.11% | **0.9306x** |

Retraining the profile at the measured size recovers only ~1.2 points, so this
is not a mis-trained profile — PGO genuinely hurts this workload once it is
large. The loss is consistent in direction at all four indices above.

The mechanism is working set. At index 60,000 the big integers are ~1,300
limbs (10 KB) and everything lives in cache; at 4.8 M they are 104,137 limbs
(833 KB of main arrays plus 1.6 MB per scratch array), far into L3 and DRAM.
PGO's wins here come from instruction-count reduction — 245 M fewer
instructions at index 60,000 — and instruction count stops being the binding
constraint once the kernel is memory-bound.

**So "apply PGO" is not a property of a program; it is a property of a program
at a working-set size.** omni's PGO gate measures each module at one size and
records a verdict; that verdict does not transfer across a 100x change in input
size. Nothing in the gate records the size it was measured at.

## For scale: CPython does the same computation in 0.9 s

Python's `fib` by the same fast-doubling algorithm, using CPython's built-in
integers (Karatsuba above a threshold, not GMP), computed index 4,800,000 in
**0.9 s** against omni's 0.984 s. So this omni implementation is at rough
parity with CPython's bignum on this workload — consistent with the 36x gap to
GMP's `mpz` recorded separately.

## Measurement notes

- The baseline's A/A floor at this scale is **2.99%** (~30 ms), so the 1-second
  ceiling is resolvable only to about ±100,000 in index. An earlier binary
  search returned 4,896,093 at 0.9952 s and the confirmation run measured
  1.0250 s for the same index — the same 3%.
- The profile must be retrained whenever the driver changes, and gcov keys it
  by the object file's absolute path: instrumenting to one object name and
  using from another reads no profile and only warns. Both builds here use
  identical object names plus `-Werror=missing-profile` (see T-OM.md).
