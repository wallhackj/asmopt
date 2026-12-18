# Huge pages on t.om: 25.5x fewer TLB misses, zero speedup

Measured 2026-12-18, Ryzen 7 PRO 1700, core 7, minimum of 5x2 runs, one binary
with the allocator selected by `OMNI_HUGE` so no codegen difference can be
mistaken for the allocator's effect. Every array is pre-touched in both arms, so
page-fault cost sits outside the timed region either way.

## The hypothesis, and why it was wrong

At index 4,800,000 the program touches **62.9 MB across 15,359 pages of 4 KB**,
while Zen 1's L2 TLB holds **2,560 entries** — a 6x over-subscription. I
predicted most limb accesses would pay a page walk.

| | 4 KB pages | 2 MB pages | |
|---|---|---|---|
| dTLB-load-misses | 57,022 | **2,235** | 25.5x fewer |
| cycles | 3,178,030,754 | 3,201,933,020 | **0.75% worse** |

| index | 4 KB | 2 MB | ratio | A/A floor |
|---|---|---|---|---|
| 1,200,000 | 0.0841 s | 0.0885 s | **0.9496x** | 0.861% |
| 4,800,000 | 0.9358 s | 0.9411 s | 0.9944x | 0.541% |

Huge pages worked — 98% of dTLB load misses gone — and bought nothing.

**The arithmetic refutes the hypothesis directly.** 57,022 misses over a 3.18
billion cycle run is at most ~5.7 M cycles at 100 cycles per walk: **0.18% of
the runtime**. The misses were never material.

The reasoning error: **footprint-to-TLB ratio is not TLB pressure.** Karatsuba
walks its limb arrays sequentially, and one 2 MB page covers 262,144 limbs, so a
single TLB miss amortises over thousands of accesses. Over-subscribing TLB
capacity only costs you when the access pattern is random across the whole
footprint. A gather would have been a different story; a streaming bignum
multiply is not.

The 5% regression at index 1,200,000 is an artifact of my rounding, not of huge
pages: each of 36 arrays is rounded up to a 2 MB multiple, so the huge arm
pre-touches 80 MB regardless of size while the 4 KB arm touches only ~15 MB at
that index. Sizing the rounding to the request would remove it.

## The environment had THP disabled, invisibly

The first run reported `anon_huge_kb=0` in BOTH arms. `madvise(MADV_HUGEPAGE)`
returned **success** and did nothing, because:

```
PR_GET_THP_DISABLE = 1
THPeligible:           0
```

This shell inherits a per-process `PR_SET_THP_DISABLE` flag. THP was configured
correctly at every other level — `enabled=madvise`, `hugepages-2048kB=inherit`,
5,491 free order-10 blocks (~21 GB contiguous) — and none of it mattered.
`prctl(PR_SET_THP_DISABLE, 0)` flips `THPeligible` to 1 and the next 64 MB
mapping comes back fully huge-backed.

**Anything measured in this environment runs with transparent huge pages off
unless it clears that flag.** Without the `anon_huge_kb` check this experiment
would have reported "huge pages make no difference" — the right answer, reached
by accident, from a measurement that never tested the thing.
