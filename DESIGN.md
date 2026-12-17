# asmopt — design (S1: x86-64 fixed-instruction rescheduler)

**Decision (2026-12-17):** shape S1 — a SLOTHY-style optimizer for x86-64.
Input: GAS/AT&T `.s`. Output: `.s` with the **same instruction multiset and the same
data flow**, but a solver-chosen schedule, register assignment, and loop
interleaving. Correctness is structural; no SMT prover in the loop.
Prior art and why this shape: `RESEARCH.md` §2, §8, §9.

## 1. Interface

```
asmopt in.s --region <start_label>:<end_label> [--loop] -o out.s
```
- Operates on one region at a time, named by labels, as SLOTHY does.
- `--loop` enables periodic interleaving (software pipelining) of the region body.
- Refuses, loudly, anything outside the supported subset (§3). A refusal is a
  correct answer; a silent mis-schedule is not.

## 2. Pipeline

1. **Parse** GAS AT&T into instruction records: mnemonic, operands, explicit and
   implicit reads/writes (incl. EFLAGS), memory operand structure.
2. **Data-flow graph** — edges for register RAW/WAR/WAW, flag dependencies, and
   memory ordering (conservative, §3).
3. **CP-SAT model** (OR-Tools): decision variables are issue cycle per instruction
   and register assignment per virtual value; constraints are latency, resource
   (port/throughput), renaming legality (§4), and for `--loop` a modulo-schedule
   with initiation interval II.
4. **Emit** assembly in the solved order with the solved register names, preserving
   everything the region did not own.

## 3. Supported subset for v0 (refuse everything else)

- Straight-line region, or a single counted loop body with one back-edge.
- No calls, no indirect branches, no internal control flow.
- GPR + SSE/AVX arithmetic. No x87, no MMX, no AVX-512 masking in v0.
- Memory: **no aliasing analysis.** Any two memory operations that are not provably
  disjoint by a syntactic base+displacement check keep their relative order. Loads
  may be hoisted past non-aliasing stores only under that check.
- No `rsp` modification inside the region; no red-zone games.

## 4. The five x86 problems AArch64 does not have

This is where the port stops being a port. Each needs an explicit model decision:

1. **Destructive two-operand form.** `addq %rax, %rbx` writes `%rbx`. SLOTHY's free
   register renaming assumes 3-operand ISAs. On x86 a rename is only legal if the
   destination's prior value is dead, or a `mov` is inserted — and inserting a `mov`
   changes the instruction multiset, breaking the structural-correctness argument.
   **v0 decision: renaming allowed only where it needs no extra `mov`.** Anything
   requiring a copy is out of scope (and would belong to S2).
2. **EFLAGS.** Almost every ALU instruction writes flags, creating a dense WAW chain
   that does not exist in AArch64. Modelling flags as one serial resource would
   forbid nearly all reordering. Correct treatment: flags are renamed by the
   hardware, so only **RAW edges from a flag writer to its actual consumer** matter,
   plus WAW edges that would clobber a flag value still live on some path. Requires
   real flag liveness. Getting this wrong is the most likely source of a
   miscompilation.
3. **Folded memory operands.** `addq (%rsi), %rax` is a load *and* an ALU op, using
   an AGU and an ALU port with different latencies. The resource model must charge
   both; the DFG must carry the memory edge on an instruction that also has register
   edges.
4. **Partial registers and implicit zero-extension.** Writes to `%eax` zero bits
   63:32; writes to `%ax`/`%al` do not. Sub-register reads/writes must be tracked at
   byte granularity or conservatively widened.
5. **Fixed-register instructions.** `mul`/`imul` one-operand, `div`, `cqto`, and
   variable shifts by `%cl` pin specific architectural registers. These are rename
   barriers and must be pinned in the model, not renamed around.

## 5. Microarchitecture model: znver1

Target is the local **Ryzen 7 PRO 1700 (Zen 1)**. uiCA cannot be used — it is
Intel-only (`RESEARCH.md` §6b). Sources for the two tables we need (per-instruction
latency; per-instruction port/resource usage):
- OSACA's znver1 data (`RRZE-HPC/OSACA`) — the only maintained analyzer covering
  Zen 1; published 17% mean error.
- Agner Fog / uops.info Zen tables.
- Local measurement, PMEvo-style, if the above disagree on a hot instruction.

## 6. Plan, with verification per step

```
1. Measurement harness: assemble .s, run under perf (cycles:u), report median +
   A/A spread.                → verify: A/A spread on identical binaries is under
                                  the gate from llm-harness-measurement-gate;
                                  a known-slow variant is detected as slower.
2. Parser + DFG for the v0 subset, with a printer that round-trips.
                              → verify: round-trip of N real .s files is
                                 byte-identical modulo whitespace; assembling the
                                 round-trip gives an identical .o.
3. Cost model: znver1 tables + a static cycle estimate for a region.
                              → verify: predicted vs measured cycles on >=20 real
                                 kernels; report Spearman. If it is not clearly
                                 better than counting instructions, the model is
                                 not usable and the search must measure instead.
4. CP-SAT scheduler, straight-line only, no renaming.
                              → verify: every output assembles; outputs are
                                 instruction-multiset-identical to input; a
                                 differential runner shows identical results on the
                                 existing kernel suite.
5. Register renaming under the §4.1 no-extra-mov rule.
                              → verify: as above, plus a checker that re-derives the
                                 DFG of the output and proves it isomorphic to the
                                 input's.
6. Loop interleaving / modulo scheduling.
                              → verify: as above, plus measured speedup on the
                                 129-kernel suite in omni-lang/demo.
```

Step 3 is the go/no-go. If a znver1 static model cannot rank schedules on this
machine, S1 degrades to "CP-SAT proposes, hardware measures", which is slower per
iteration but still sound.

## 7. Dependencies to install

- `ortools` (CP-SAT) — not present.
- `OSACA` — for znver1 instruction data, and as a cross-check.
- Optional: `llvm-mca` (znver1 model) purely as a second opinion; not trusted
  (25.55% error on Intel, `RESEARCH.md` §6).
