# asmopt — prior art survey

Goal of the project: **assembly in → faster, semantically equivalent assembly out.**
Survey date: 2026-12-17. Everything below is cited; numbers are the authors' own
unless marked otherwise.

## 0. The landscape splits into five families

| Family | Input → output | Changes semantics-visible instruction choice? | Example |
|---|---|---|---|
| A. Stochastic / randomized search | asm → asm | yes, freely | STOKE, CryptOpt |
| B. Fixed-instruction constraint solving | asm → asm | no — reschedules/renames only | SLOTHY |
| C. Synthesis superoptimizers on IR | IR → IR | yes | Souper, Minotaur |
| D. Binary / profile optimizers | binary → binary | no — layout & PGO | BOLT, Propeller |
| E. Learned / LLM | asm → asm | yes, unverified by default | AlphaDev, SuperCoder, sail-x86's pipeline |

Only **A, B and E** match the stated interface (asm in, asm out). C operates one
level too high; D operates on whole binaries and does not rewrite instruction
sequences.

---

## 1. Family A — stochastic search over the program space

### STOKE (Stanford, 2013–2023)
- MCMC random search over x86-64 programs; a cost function combines a correctness
  term (Hamming distance of live-out registers on test cases) and a performance
  term. Millions of proposals; accepts/rejects by Metropolis-Hastings.
- Finds non-obvious sequences that beat gcc/icc on straight-line kernels, famously
  the Montgomery multiplication kernel.
- **Status: effectively dormant.** Last repo update 2023-08-14, Apache-2.0,
  <https://github.com/StanfordPL/stoke>. Builds against an old toolchain; its own
  x86 semantics (for the validator) cover a dated instruction subset — no AVX-512.
- Scope limits that matter: loop-free fragments only, fixed register/memory
  footprint declared up front, no calls, no memory aliasing reasoning.

### CryptOpt (PLDI 2023, Adelaide/MIT/Monash)
- The strongest *working* instance of Family A. Randomized search over x86-64 asm
  for finite-field arithmetic, with **repeated real benchmarking on the target CPU**
  as the fitness function (not a model).
- Correctness comes from a *separately formally verified* equivalence checker
  (Coq, within Fiat Cryptography) — the optimizer itself is untrusted. This is the
  right trust architecture: fast untrusted search + small trusted checker.
- Produced then-fastest-known Curve25519 and secp256k1 field arithmetic on i9-12G,
  beating gcc, clang, and in places hand-written asm.
- <https://github.com/0xADE1A1DE/CryptOpt>, paper <https://arxiv.org/abs/2211.10665>.
- Scope limit: straight-line, branch-free, no-memory-aliasing crypto kernels. The
  search is domain-tuned (it knows about mul/adc chains).

### Earlier, for the record
- **GNU Superoptimizer (Massalin 1987 / GSO)** — exhaustive enumeration up to ~5
  instructions, goal-directed by brute force. Historical; informs peephole tables.
- **Bansal & Aiken peephole superoptimizer (2006)** — offline enumeration to build
  a *peephole rule table*, then apply the table at compile time. This is the
  practical compromise: pay search cost once, apply rules cheaply forever.
- **Denali (Joshi/Nelson/Randall 2002)** — goal-directed superoptimization over an
  e-graph with a matcher, Alpha ISA. (User's own `EGRAPHS-MEASURED.md` already
  found EqSat ties but does not beat a good greedy order on a clean algebra.)

---

## 2. Family B — keep the instructions, solve for the schedule

### SLOTHY (TCHES 2023, "Fast and Clean")
**The closest existing thing to "give it asm, it optimizes it".**
- Input: readable assembly. Output: semantically-equivalent assembly using
  *exactly the same instructions and data flow*, but with a solver-chosen
  instruction schedule, register renaming, and software-pipelined/interleaved loop.
- Mechanism: build the data-flow graph, encode valid schedulings + renamings +
  periodic loop interleaving as a CP-SAT (OR-Tools) constraint model, with a
  microarchitectural model (latency, throughput, port pressure) as the objective.
- Correctness is *structural*: because the instruction multiset and data flow are
  preserved, no SMT equivalence proof is needed. Huge practical advantage.
- Models: Cortex-M55/M85 (Armv8.1-M + Helium), Cortex-A55/A72 (AArch64 + Neon).
  Up to **2.35×** on kernels; 11–33% on whole cryptosystems (Kyber/Dilithium NTT,
  FFT, X25519). 2025 follow-up extends to Cortex-M7 for ML-KEM/ML-DSA.
- <https://github.com/slothy-optimizer/slothy>, paper <https://eprint.iacr.org/2022/1303>.
- **Gap: no x86-64 backend.** The architecture model is pluggable; an x86 model
  (ports, µop counts, renaming constraints) is a well-defined piece of work.

### Related ask on LLVM
- [RFC] Assembly Super Optimiser on the LLVM forums
  (<https://discourse.llvm.org/t/rfc-assembly-super-optimiser/71365>) — i.e. the
  LLVM community has discussed but not shipped an asm-level superoptimizer.

---

## 3. Family C — synthesis superoptimizers (IR level, for reference)

- **Souper** — LLVM IR, synthesizes replacement expressions, verified with an SMT
  solver; used mainly to *find missing LLVM peepholes* rather than as a shipping
  optimizer. No vectors, no intrinsics.
- **Minotaur** (OOPSLA 2024, Utah) — SIMD-oriented synthesizing superoptimizer for
  LLVM IR + x86 intrinsics (SSE/AVX/AVX2/AVX-512). Hybrid synthesis: instructions
  enumerated concretely, constants solved for; **Alive2 as the verifier**, extended
  to synthesis and to vector ISAs. Extracts memory ops and multiple basic blocks.
  Several of its findings landed in upstream LLVM.
  <https://users.cs.utah.edu/~regehr/minotaur-oopsla24.pdf>
- **LPO (2025)** — LLMs proposing missed peephole optimizations, verified with
  Alive2. <https://arxiv.org/abs/2508.16125>
- Lesson for us: the *verifier* is the reusable asset; Alive2 is why Minotaur
  exists. At asm level, the Alive2 equivalent is now sail-x86/Isla (§5).

---

## 4. Family D — binary/profile optimizers (adjacent, not the same job)

- **BOLT** (Meta, in LLVM): disassembles, rebuilds CFG from sampled profile,
  relayouts and re-emits. Up to **20.4%** on gcc/clang *on top of* FDO+LTO.
- **Propeller** (Google): profile-guided *relinking* — whole-program layout from a
  linked binary + linker metadata, no source rebuild. Designed for warehouse scale.
- **AOBO** (2025): fast-switching *online* binary optimizer on AArch64.
- **Ddisasm / Egalito / Zipr / ARMore**: the rewriting substrate. Empirically,
  Ddisasm and Zipr handle ≥80% of binaries; Egalito and reopt only ~33%
  (<https://dl.acm.org/doi/fullHtml/10.1145/3546096.3546112>). 2025 ASPLOS work on
  sound reassembly of modern x86-64 shows this is still not solved.
- These optimize *placement and layout*, which the user has already measured
  separately (`CODE-PLACEMENT.md`: page offset, not L1i set). Different axis from
  instruction-sequence optimization — complementary, not competing.

---

## 5. The verification layer (this is where 2026 changed things)

### sail-x86 (Nov 2026) — the big one
<https://arxiv.org/abs/2611.40606>
- Executable formal spec of x86-64 in Sail, **4,043 of 4,218 instructions (96%)**,
  built in ~4 weeks with LLM-assisted translation of Intel's SDM, then validated by
  differential testing against real Intel *and* AMD silicon, and by booting
  unmodified Linux, FreeBSD, Windows 95, and KVM guests.
- Covers x87/MMX, SSE, AVX/AVX2, **AVX-512**, paging, exceptions, SMM, VMX.
- **Symbolic equivalence checking via Isla + SMT**: execute both sequences
  symbolically from the same state, ask the solver for an input where outputs
  differ; unsat = equivalent, sat = counterexample.
- They ran exactly the pipeline this project would want: extracted **6,192
  straight-line blocks from 377,716 lines of handwritten asm** (FFmpeg,
  libjpeg-turbo, dav1d, Linux, OpenSSL, glibc, GMP), had an **LLM propose shorter
  rewrites** for 789 blocks, then verified: **714 proved equivalent, 41 refuted
  with counterexamples, 29 unresolved**.
- Not covered: FP arithmetic (delegated to external C functions), multiprocessor /
  concurrency, SGX/MPX/CET/TSX/Key Locker.
- They also wrote `sail-llvm`, a faster Sail compiler (Linux boot: 33s vs 681s).

### Others
- **K x86-64 semantics** (Dasgupta et al., PLDI 2019) — complete user-level x86-64
  in K; symbolic execution engine derived automatically, equivalence checked with
  Z3. Thorough but slow.
- **CryptOpt's checker** — small, Coq-verified, deliberately a *subset* of SMT
  features. Proof that a tiny trusted checker is enough if the domain is narrow.
- **Verified equivalence checking for vector assembly in Fiat Cryptography**
  (Spears thesis) — extends the above to SIMD.

**Implication:** the single hardest historical obstacle to an asm optimizer —
"how do I know the rewrite is correct on all inputs, including flags, partial
registers, and memory" — now has an off-the-shelf answer for x86-64, modulo FP.

---

## 6. The cost-model layer (the fitness function)

Published accuracy on basic-block throughput (lower error is better):

| Tool | Mean error | Correlation | Speed |
|---|---|---|---|
| **uiCA** | 1.00% | 0.9771 Pearson | ~105 ms/block |
| OSACA | 17.00% | 0.7621 | fast |
| llvm-mca-15 | **25.55%** | 0.6970 | fast |
| Ithemal (LSTM) | ~½ of llvm-mca/IACA error | — | ~10 ms/block |
| Facile (2023) | interpretable, fast | — | very fast |

- This **independently confirms the user's own finding** (`llvm-mca-as-a-cost-model`:
  Spearman 0.609 on its best case, a sign error on a real pair). llvm-mca is not
  good enough to drive a search. uiCA is — **on Intel only; see §6b, this machine
  is Zen 1 and uiCA does not model it.**
- **AnICA** (2022) exists specifically to find inconsistencies between these
  analyzers — i.e. nobody trusts any single one.
- Caveat the user already measured: a static block model cannot see working-set
  effects (4.02 predicted cycles for a loop measuring 4.32–9.26 depending only on
  working set). Any serious search needs **real measurement on the target CPU**, as
  CryptOpt does, with the A/A-spread gate from `llm-harness-measurement-gate`.

---

### 6b. ...but this machine is Zen 1, which voids the uiCA recommendation

Local target: **AMD Ryzen 7 PRO 1700 (Zen 1, znver1), 16 threads.**

- **uiCA is Intel-only.** Supported: SNB, IVB, HSW, BDW, SKL, SKX, KBL, CFL, CLX,
  ICL, TGL, RKL — Sandy Bridge through Rocket Lake. The 1.00%-error figure above is
  an *Intel* result and does not transfer. uops.info has measurement data for
  Zen+/2/3/4, but uiCA's pipeline simulator does not model Zen, because uops.info's
  port-mapping inference relies on Intel's per-port hardware counters, which AMD
  does not expose the same way. A third-party fork adds an opt-in *experimental*
  resource/recurrence-bound analyzer for ZEN4/ZEN5 only — not a pipeline model, not
  hardware-qualified, and not Zen 1.
- **OSACA is the only maintained analyzer that covers this CPU.** It supports Zen 1
  (Naples) through Zen 5 (Turin), plus Intel and ARM, with a port model
  (instruction → ports, reciprocal throughput) *and* critical-path analysis
  including loop-carried dependencies. Throughput is the lower bound, critical path
  the upper bound. <https://github.com/RRZE-HPC/OSACA>
  Published accuracy 17.00% error / 0.7621 correlation — better than llvm-mca,
  far worse than uiCA-on-Intel, and the only option on Zen.
- **Deriving our own Zen 1 port model is a live option**, and there is method for it:
  - *Explainable Port Mapping Inference with Sparse Performance Counters for AMD's
    Zen Architectures* (2024) — <https://arxiv.org/abs/2403.16063>
  - *PMEvo: Portable Inference of Port Mappings for Out-of-Order Processors by
    Evolutionary Optimization* — <https://arxiv.org/pdf/2004.10044>, which infers
    port mappings from throughput measurements alone, no per-port counters.
  A SLOTHY-style model needs exactly two tables: per-instruction latency, and
  per-instruction port/resource usage. Both are measurable locally.

**Consequence for S1:** the microarchitecture model cannot be lifted from uiCA.
It has to come from OSACA's znver1 data, from AGner Fog / uops.info Zen tables, or
from local measurement — and whichever it is, the model's *predictions must be
validated against measured cycles on this machine* before any schedule is trusted.
That validation gate is the first deliverable, not an afterthought.

Local toolchain state: `gcc`, `clang`, `as`, `objdump`, `perf` present;
`perf_event_paranoid=2`, so user-space `cycles:u` / `instructions:u` work without
root. **`llvm-mca` not installed. OR-Tools not installed.** uiCA not installed
(and would not help).

---

## 7. Family E — learned / LLM approaches (2025–2026)

- **AlphaDev** (DeepMind, Nature 2023): asm construction as a single-player game,
  MCTS + learned policy/value. sort3 17 instrs (vs 18), sort5 42 (vs 46), sort4 tie
  at 28. Landed in libc++. **Caveats found later:** a 2023 paper gave counterexamples
  to the "no shorter sort3 exists" claim and a faster C/C++ version; a 2025 ACMSE
  paper reports up to 70% on length-5 but only ~1.7% beyond 250k elements once the
  networks are used as base cases. Narrow, expensive, hard to generalize.
- **SuperCoder** (COLM 2026, <https://arxiv.org/abs/2505.11480>): C program + its
  `gcc -O3` asm → LLM generates improved asm, RL fine-tuned (PPO/GRPO).
  Claude-opus-4 baseline: **51.5% test-pass, 1.43× mean speedup**. Fine-tuned
  Qwen2.5-Coder-7B: **95.0% correct, 1.46×**, more with Best-of-N + iterative
  refinement. Note: "correctness" = tests pass, not proof.
- **QiMeng-NeuComBack** (2026): IR→asm with self-evolving prompts, 1.28× mean /
  3.25× max on x86-64 over 16 programs.
- **AutoPass / agentic optimizers** (2026): LLM agents for flag and pass tuning,
  and per-level agents (incl. an asm-only agent) picking the best per program.
- Pattern across all of them: **LLM proposes, something else verifies.** sail-x86
  is the first to pair proposal with a real ISA-level proof at scale.

---

## 8. What is actually missing

1. **No x86-64 SLOTHY.** The single highest-value, lowest-risk gap: fixed-instruction
   rescheduling + renaming + software pipelining, where correctness is structural
   rather than proof-dependent. SLOTHY's architecture model is pluggable; the x86
   port is a port, not a research project.
2. **No maintained general asm→asm optimizer.** STOKE is dormant; CryptOpt is
   crypto-specific; SLOTHY is Arm-only.
3. **Verification is no longer the bottleneck, but nothing consumes it yet.**
   sail-x86/Isla exists (Nov 2026) and has been used only for one-off LLM rewrite
   experiments — not wired into any optimizer loop.
4. **Cost models are either accurate or fast, never both**, and none sees memory
   behaviour. Everyone who got real wins (CryptOpt, the user's own harness) used
   on-target measurement.
5. **FP is excluded everywhere.** sail-x86 delegates FP; STOKE's FP work was a
   separate "tunable precision" paper. The user's `FP-CONTRACTS.md` finding
   (refusing reassociation costs 13.3× and preserves a *less* accurate answer) says
   the real answer is a declared contract, not bit-exactness.
6. **Nobody checks that the win survives the real build.** The user's own
   `verified-flags-need-a-build-key` result: a measured improvement is only valid in
   the build it was measured in.

---

## 9. Design implications for asmopt (not yet decided)

Three viable shapes, cheapest first:

**S1 — x86-64 SLOTHY.** Parse `.s`, build DFG, CP-SAT model with a uiCA-derived
port/latency model, emit rescheduled + renamed asm. Correct by construction.
Measurable against the user's existing 129-kernel suite in `omni-lang/demo`.

**S2 — Verified rewrite loop.** Extract straight-line blocks → propose rewrites
(peephole table à la Bansal-Aiken, stochastic à la STOKE, and/or LLM) → verify with
Isla/sail-x86 → accept only if measured faster on-target. This is the sail-x86
experiment turned into a tool.

**S3 — Peephole-rule mining.** Run S2 offline, harvest the proved rewrites into a
rule table, ship the cheap table. Matches the user's existing memory note
"superoptimizer rule mining over binary rewriting".

S1 and S2 compose: S1 cannot change the instruction multiset, S2 can; S1 needs no
prover, S2 needs one. Starting with S1 gives a working tool with no trusted-prover
dependency, and its DFG + cost model are exactly what S2 needs later.

## Sources
- STOKE: <https://github.com/StanfordPL/stoke>, <https://dl.acm.org/doi/10.1145/2499368.2451150>
- CryptOpt: <https://arxiv.org/abs/2211.10665>, <https://github.com/0xADE1A1DE/CryptOpt>, <https://adam.chlipala.net/papers/CryptoptPLDI23/>
- SLOTHY: <https://github.com/slothy-optimizer/slothy>, <https://eprint.iacr.org/2022/1303>, <https://eprint.iacr.org/2025/366.pdf>
- Minotaur: <https://dl.acm.org/doi/10.1145/3689766>, <https://arxiv.org/pdf/2306.00229>
- LPO: <https://arxiv.org/abs/2508.16125>
- sail-x86: <https://arxiv.org/abs/2611.40606>
- K x86-64 semantics: <https://fsl.cs.illinois.edu/publications/dasgupta-park-kasampalis-adve-rosu-2019-pldi.pdf>
- Vector asm equivalence (Fiat): <https://adam.chlipala.net/theses/amspears.pdf>
- Binary rewriter comparison: <https://dl.acm.org/doi/fullHtml/10.1145/3546096.3546112>
- AOBO: <https://dl.acm.org/doi/10.1145/3736170>
- Cost models: <https://arxiv.org/pdf/2310.13212> (Facile), <https://arxiv.org/pdf/1808.07412> (Ithemal), <https://arxiv.org/pdf/2209.05994> (AnICA)
- AlphaDev: <https://en.wikipedia.org/wiki/AlphaDev>, <https://arxiv.org/pdf/2307.14503> (critique), <https://arxiv.org/pdf/2503.05934> (follow-up)
- SuperCoder: <https://arxiv.org/abs/2505.11480>
- QiMeng-NeuComBack: <https://arxiv.org/html/2511.01183>
- LLVM RFC: <https://discourse.llvm.org/t/rfc-assembly-super-optimiser/71365>
