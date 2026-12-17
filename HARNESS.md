# Measurement harness — findings

Established 2026-12-17 on AMD Ryzen 7 PRO 1700 (Zen 1), 16 threads,
`perf_event_paranoid=2`, pinned to cpu7 (SMT sibling cpu15), with a browser
competing for CPU. Reproduce with `tools/bench.py gate --core 7 --repeats 9`.

## The resolution floor

| estimator | worst floor across k1/k2/k3 |
|---|---|
| median of repeats | **68.23%** |
| minimum of repeats | **0.12%** |

Interference is one-sided — a competing process only ever adds cycles, never
removes them — so the minimum is the estimator and the median is not. k3's
median spread hit 68% on a single slow sample while its two arms' minima agreed
to 0.12%.

**A speedup below ~0.4% is not measurable here** (0.43% was the worst min-based
A/A delta observed across all configurations tested, not just this run).

## Three things that were not obvious

1. **Longer runs are worse, not better.** Raising iterations 2,000 → 20,000 →
   60,000 moved k2's median spread 1.83% → 5.07% → 10.77%. Noise scales with
   wall-clock exposure to competing work, not with fixed startup cost. The
   usual "run it longer to average out noise" advice is wrong on a contended
   machine; take the minimum instead.
2. **Pinning is not uniformly good.** Pinning to cpu7 improved k1's floor
   (1.40% → 0.93%) and made k2's worse (8.42% → 17.25%). A pinned thread cannot
   migrate away from whatever lands on its SMT sibling; an unpinned one can.
3. **Fixed process overhead is 456,881 cycles with 24% spread** — 6.2% of the
   measurement at 2,000 iterations, 0.65% at 20,000. `ITERS` defaults to 20,000
   for that reason.

## Baselines (minimum of 9, cpu7)

| kernel | cyc/element | insn/element | IPC | what it is |
|---|---|---|---|---|
| k1 chain | 4.008 | 5.01 | 1.25 | serial `imul`+load chain |
| k2 ilp | 0.855 | 3.77 | 4.40 | four independent accumulators |
| k3 gather | 1.379 | 5.01 | 3.63 | indexed loads |

k1's 4.008 cyc/element sits right on the architectural latency bound for its
chain (Zen 1 `imul` latency 3, plus the dependent add), which is a useful check
that the harness measures the kernel and not the scaffolding.

## Open recommendation (needs approval — would unlock one test)

`AAResult.trustworthy` and `resolution_pct` are median-based, which is locked by
`tests/locked/test_measure.py`. On the evidence above the primary estimator
should be the minimum. Switching `delta_pct` to minima would contradict
`test_noisy_arm_fails_even_when_the_medians_agree`, which asserts
`delta_pct == 0.0` for medians that agree while one arm swung 10%.

That test is not wrong — it is right about medians, and its intent is still
served by the separate spread check, now exposed as `AAResult.quiet`. So the
min-based statistics were added alongside rather than replacing anything. Ask
before changing the gate's primary estimator.
