# End to end on t.om: compile, PGO, then asmopt

`t.om` is a real 821-line omni-lang program — Fibonacci by fast doubling over
Karatsuba multiplication, big integers in base 2^32 limbs. Compiled through
omnic to C, built with the project's own CFLAGS, verified against Python's
Fibonacci at n = 10, 20 and 90 (exact match, MSB-first bit order), then
profiled and then analysed by asmopt.

Measured 2026-12-18, Ryzen 7 PRO 1700, core 7, min estimator, checksum verified
before timing. Workload: index 60000, 20 iterations.

| | baseline | PGO |
|---|---|---|
| **time** | 1.000x | **1.147x faster** |
| cycles (min of 7) | 514,313,952 | 448,409,266 |
| instructions executed | 1,589,974,858 | 1,345,164,767 |
| `.text` | 33,320 B | 34,077 B (+2.3%) |
| A/A floor | 0.366% | 0.111% |
| **asmopt fusions found** | **0** | **0** |
| **asmopt tabulatable blocks** | **0** | **0** |
| static blocks / instructions | 1,230 / 7,416 | 1,143 / 7,888 |
| instructions touching memory | 3,317 (45%) | 3,833 (49%) |

**PGO: 1.147x, real and well clear of the floor. asmopt: nothing.**

PGO's win is almost entirely instruction count — 245 million fewer instructions
executed for a 1.147x speedup — bought with 2.3% more `.text`. That is
precisely "move work from dynamic to static" working as intended.

asmopt finds zero fusions and zero tabulatable blocks in either build. The
reason is visible in the last row: **45% of instructions touch memory.** A
fusion rule needs two adjacent register-only instructions with dead flags; a
table needs a block that is a closed pure function of a narrow argument.
Neither survives in code where almost every other instruction is a load or a
store, because the compiler has already interleaved the arithmetic with the
memory traffic that feeds it.

## The build error this nearly hid

The first PGO build silently read **no profile**:

```
t.c:713:1: warning: profile count data file not found [-Wmissing-profile]
```

gcov keys the profile by the *object file's absolute path*, and the instrument
phase wrote `…t_gen.gcda` while the use phase looked for `…t_pgo.gcda`. That
build was the baseline with extra flags. Measuring it would have produced
"PGO = 1.00x" — a null result that was really a build mistake. Fixed by using
identical object names in both phases and adding `-Werror=missing-profile`,
which `bench/build.py` already does for exactly this reason.

That is the second time in this project a compiler warning carried the whole
result: the first was `IGNORING applied flags` silently dropping `clique`'s
`-funroll-loops` (see LAYOUT.md).

## Verdict on asmopt

Five levers have now been measured at the assembly level on this target:

| lever | result |
|---|---|
| instruction scheduling | subsumed by out-of-order execution |
| register renaming | subsumed by hardware renaming |
| peephole fusion | 3 fusions in 971,088 instructions; **0 here** |
| MLP load staging | 0.998x at a 67 MB working set |
| precomputed tables | 0 qualifying blocks of 16,478; **0 here** |

**asmopt's analysis is correct and has nothing to optimise on GCC output.** Its
machinery — parser, CFG, per-flag and register-slice liveness, fusion rules,
all fuzzer-verified on hardware across 231 locked tests — is sound; the
opportunities are not there, because GCC already took them.

What the project produced that does pay: the measurement discipline
(HARNESS.md), the table cost rule (TABULATE.md), the layout data (LAYOUT.md),
and the PGO gate fix that restored `hard`'s 9.5x. The pass itself is not where
the value was.
