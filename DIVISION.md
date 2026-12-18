# Counting the loop-invariant division opportunity

The one asm-level gap I thought GCC might leave: it strength-reduces division
only by compile-time constants, so a divisor that is a runtime value but
loop-invariant should get a `div` every iteration — 18–59 cycles measured here
(TABULATE.md) against roughly 5 for a reciprocal multiply-shift. That is the gap
libdivide exists to fill. `tools/div_report.py` counts it before anything is
built.

## The count, across all 21 omni binaries

| | |
|---|---|
| `div` / `idiv` instructions | **59** |
| inside a loop body | 51 |
| divisor varies in the loop | 8 |
| **loop-invariant divisor, `.cold` partition** | **37** |
| **loop-invariant divisor, not cold** | **6** |

Of those 6, four are in driver or C-reference functions (`bench_sudoku_prop` x2,
`ref_sudoku_prop`, `bench_permanent_ryser`, `bench_held_karp`). **Exactly one is
in an omni-emitted kernel.**

## Why 37 of 43 are cold: PGO already did this

The cold ones cluster in `hard` (35) — `om_bsgs_probe.cold`,
`om_pollard_rho.cold` — which are precisely the kernels where PGO measured
**9.52x** and **2.68x** by value-profiling the divisor into a constant. GCC's
`-freorder-blocks-and-partition` then moved the generic path into `.cold`.

So the divisions an asm pass would find in this corpus are **the residue of the
optimisation already having happened**: the rarely-taken fallback for when the
profiled value does not match. Optimising them buys nothing, and the hot path
was already handled by a mechanism that is strictly stronger than a reciprocal
multiply — it eliminates the division entirely.

## The one omni-kernel case is not an opportunity either

`cover/sudoku_prop` computes

    var r: int8 = i / 9
    var c: int8 = i % 9

and the binary contains `mov $0x9,%r8d` followed by `idiv %r8` — with no
magic-number multiply anywhere in the function. GCC **materialised the constant
itself** and still chose the division, because it needs the quotient *and* the
remainder and one `idiv` yields both. That is a cost-model decision made with
the constant in plain view, not a missed strength reduction.

It is also not hot: the division runs only when `popcount(cand[i]) == 1`, at
most 81 times per sweep and at most 20 sweeps — under 1,620 executions in a
kernel that measures 399 ns.

## Verdict

**The opportunity is zero.** 59 divisions, 1 in an omni kernel, and that one is
GCC's deliberate choice in cold-ish code. Item 3 of the plan is closed without
writing a pass — which is the entire point of counting first.

The useful part is the mechanism: **PGO's value profiling IS the division
optimisation**, and it is stronger than the asm-level one. Where a reciprocal
multiply would turn 20–40 cycles into 5, value profiling turns it into 0 and
got 9.52x doing so. An asm pass arriving afterwards finds only what that left
behind.
