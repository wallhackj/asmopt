# Block placement — step 0: is there headroom?

Measured 2026-12-17/18 on AMD Ryzen 7 PRO 1700 (Zen 1), pinned to **core 2**
(the core the omni bench uses), against **real omni-lang kernels compiled to
executables** — not synthetic C, not third-party binaries.

Reproduce: `tools/layout_probe.py --kernels N`. Raw rows accumulate in
`stats/layout.json` (116 rows, 14 kernels, 10 modules so far).

## Answer: yes, ~1.18x, and the mechanism is understood

| kernel | variant | speedup | A/A floor | confirmed |
|---|---|---|---|---|
| `subsume_soa` (sat) | `-freorder-blocks-algorithm=simple` | **1.185x** | 0.61% | twice |
| `nn_tour` (tsp) | `-freorder-blocks-algorithm=simple` | **1.184x** | 0.22% | twice |

Two independent kernels, the same variant, both ~18% and both ~30x their own
measurement floor. Every variant is placement-only — block order, function
alignment, hot/cold splitting — and a variant whose output checksum differs
from baseline is rejected, not reported.

### Mechanism

`om_subsume_soa`, GCC's default `stc` algorithm versus `simple`:

| | instructions | bytes | unconditional `jmp` | padding nops |
|---|---|---|---|---|
| `stc` (default) | 37 | 133 | 2 | 3 |
| `simple` | 35 | 117 | **1** | 1 |

The default algorithm placed a block out of fallthrough order inside a tight
hot loop, so it had to emit an extra unconditional jump and more padding.
`simple` got the fallthrough right. That is textbook block placement — and it
means **GCC's own heuristic is beatable on this code**, which is exactly what a
CFG-driven placement pass would exploit.

Both winners are branchy search kernels (clause subsumption, nearest-neighbour
tour). `stc` is a software-trace-cache heuristic; on irregular branchy control
flow it can choose badly. The other 12 kernels swept sit within ~2%.

## How the kernels are chosen

**At random, every invocation**, from the project's own 166-kernel ground-truth
store — so nothing gets tuned to one kernel. The seed is recorded with every
row. `--only` exists to *re-verify* a candidate, never to find one.

## The measurement gate, and two corrections it needed

A kernel is measured twice from the same build before any variant is tried.
The gap between those two minima is the floor; anything below it is not a
result. Kernels whose floor exceeds 1% are **skipped**, not reported.

That gate caught two of my own errors:

1. **A 1.398x that was noise.** `ger` (82 µs) first reported 1.398x from
   `align-loops-32`. Under the gate its A/A floor is **49.8%** — two
   measurements of the *identical binary* differ by 14%. At that duration this
   driver cannot support any layout claim.
2. **A floor that was too strict.** I first defined the floor as the worst of
   the A/A delta *and the run-to-run spread*, which rejected `bs8` — whose two
   minima agree to **0.06%** while its spread is 5.9%. Interference is
   one-sided: it only ever adds time, so the minimum rejects it and the spread
   merely measures how much there was. Same conclusion `HARNESS.md` reached for
   the cycle harness; I had to learn it twice.

Of 14 kernels sampled, 6 were unmeasurable at a 1% floor (82 ns – 1.6 ms,
floors 2–50%). Duration alone does not predict it: `bs8` at 43.9 ms has a
0.06% floor and `area_aos` at 6.2 ms has 5.7%.

## What this does and does not license

**Does:** building a CFG-driven block placement pass. The headroom is real
(~18%), reproducible, and mechanistically explained, and it is the one
asm-level lever not subsumed by out-of-order execution — the core cannot
undo a badly placed branch.

**Does not:** claiming a general win. Two of fourteen kernels, both branchy.
The immediate, zero-code action is cheaper than a pass: test
`-freorder-blocks-algorithm=simple` **per module** in the omni build, the same
way `pgo-gated-per-module` handled PGO, since it is a loss on some kernels
(`subsume_soa`'s sweep shows `no-reorder-blocks` at 1.038x but
`reorder-simple` at 1.185x, while elsewhere `reorder-simple` is 0.938x).

A measured flag is only valid in the build it was measured in, so every row in
`stats/layout.json` records the full CFLAGS and the gcc version.
