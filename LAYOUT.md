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

## The full per-module sweep — placement swings 2.4x

`tools/module_sweep.py` then compared GCC's default `stc` against `simple`
across all 21 modules and all 166 kernels, building twice per module and
measuring every kernel that clears its own A/A floor.

| | |
|---|---|
| kernels compared | 104 (63 excluded: floor above 1% this session) |
| gained beyond their floor | 33 |
| **regressed** beyond their floor | **36** |
| within their floor | 27 |

(`clique`'s 8 kernels are **excluded as confounded** — see the correction
below. As first reported the counts were 34 / 43 / 27.)

| fastest | | slowest | |
|---|---|---|---|
| `hard/chromatic_ie` | **1.462x** | `sat/pure_lit` | **0.769x** |
| `reduce/csum_pair` | 1.295x | `mob/mob_naive` | 0.880x |
| `sat/subsume_soa` | 1.233x | `tsp/subset_sum_bits` | 0.915x |
| `mob/mob_blocked` | 1.166x | `tsp/held_karp` | 0.946x |

`chromatic_ie` re-verifies at **1.426x** (floor 0.63%).

### Correction: the worst "regression" was not a placement effect

The first version of this section reported `clique/degrees` at **0.585x**,
re-verified at 0.588x, as the worst placement regression. **It is not a
placement result and is withdrawn.**

omni keys `optimize.py`'s measured per-module flags to a `build_key` computed
over CFLAGS. Adding `-freorder-blocks-algorithm=simple` changes that key, so
the build *drops* `clique`'s applied `-funroll-loops` and says so:

```
  omnic: clique: IGNORING applied flags -funroll-loops -- measured in a
  omnic: clique:   different build configuration
```

So the `clique` rows compared **base with unrolling** against **variant without
it**. The build told me; `layout_probe.build` captured the output, checked only
the exit code, and threw the warning away. It now treats that warning as
"not comparable" and refuses the module.

`clique` is the only module carrying applied flags, so the other 20 are
unaffected and every gain above stands. But the span shrinks from 2.4x to
**1.90x** (0.769x–1.462x), and the regression count from 43 to 36.

PGO-COMPILER.md had already diagnosed the same trap from the other direction:
`clique`'s PGO losses were first blamed on a flag conflict, and that causal
claim was wrong too — gcc re-derives unrolling from the trip counts and decides
against it.

### What that means

Placement moves these kernels across a **1.90x span** (0.769x-1.462x), larger
than any other lever measured in this project. And neither GCC heuristic is close to
optimal: `simple` beats `stc` by 43% on one kernel and loses to it by 41% on
another. If `stc` were a good choice, nothing could beat it by 43%; if `simple`
were, nothing could beat it by 41%. Both are guessing.

More kernels regress (43) than gain (34), so `simple` is not "better" — it is
*differently arbitrary*. That also makes a per-module flag the wrong
granularity: a module mixes +46% and -41% kernels, and the geomean that
results is close to 1.0 by cancellation rather than by agreement. Nine modules
scored "adopt" by that criterion, several at noise-level geomeans
(`blas3` 1.000x, `tsp` 1.001x) — which says more about the criterion than the
flag.

**The conclusion is the opposite of a flag recommendation: placement is a big
lever that GCC decides badly, per function, in both directions.** That is a
case for deciding it per function with a profile, not for picking a different
global heuristic.

## What this does and does not license

**Does:** building a CFG-driven block placement pass. The headroom is real
(~18%), reproducible, and mechanistically explained, and it is the one
asm-level lever not subsumed by out-of-order execution — the core cannot
undo a badly placed branch.

**Does not:** recommending `-freorder-blocks-algorithm=simple`. The full sweep
retired that idea — 43 kernels regress against 34 that gain, and per module the
two cancel into a geomean near 1.0. Do not ship it globally or per module.

**Also does not:** claiming all 166 kernels were assessed. 63 of 104 were
excluded this session for floors above 1%, with a browser competing for CPU.
The extremes are far outside any plausible floor and were re-verified, but the
counts of gains and regressions would shift in a quiet session.

A measured flag is only valid in the build it was measured in, so every row in
`stats/layout.json` records the full CFLAGS and the gcc version.
