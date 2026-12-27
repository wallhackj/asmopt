# asmopt synthesis and superoptimization

See [LAYOUT_OPTIMIZATION.md](LAYOUT_OPTIMIZATION.md) for the coordinated CFG block layout (CBLO),
branch-distance/encoding relaxation (BDEO), strict acceptance and layout
rewrite documentation.

Enumerative instruction synthesis directly on the x86-64 instructions that
`objdump` shows and on the CFG that asmopt already builds from them. There is
no LLVM, GIMPLE, MLIR, or VEX-IR layer: candidates are real x86-64 instruction
sequences, proven equivalent with the in-repo bit-vector verifier before they
are ever considered.

```
objdump -d ─▶ parse.py ─▶ cfg.py ─▶ live.py
                                 │
                                 ▼
                        synth.py (sliding windows + rules)
                                 │   ├─ isa.py     (may we emit this?)
                                 │   ├─ cost.py    (is it strictly better?)
                                 │   └─ verifier.py┐ bv.py (is it equivalent?)
                                 ▼                 ┘
                       SynthesisResult (accepted rewrites, regions, report)
                                 │
                                 ▼
                        rewrite.py (same-length ELF patch + validation)
```

## Modules

| module | role |
| --- | --- |
| `asmopt/isa.py` | Feature configuration: `--simd` level, explicit `--features`, prerequisites (e.g. AVX-512 needs F+VL for ymm/xmm forms), OS state (XSAVE/XCR0), encoding classification and required-feature mapping per instruction. |
| `asmopt/cost.py` | Microarchitecture cost models (`znver1`, `skylake`): per-instruction uops/latency, dependency-aware scheduling of a window, folded memory operands, unknown-cost rejection, strict `<` comparison. |
| `asmopt/bv.py` | Fixed-width bit-vector algebra with canonicalization: arithmetic, logic, comparisons, extracts/concat/updates, extensions, rotations, uninterpreted exact functions for FP/AES/PCLMUL. |
| `asmopt/verifier.py` | Symbolic execution of a window (scalar + SIMD) into `bv` terms and structural proof of equality of all live-out state and the memory-access trace. |
| `asmopt/synth.py` | The search: sliding-window enumeration, candidate rules, the acceptance gates, fixed-point application, stats, and the report. |
| `asmopt/rewrite.py` | Safe in-place binary rewriting of accepted synthesis regions, plus fixed-span validated rewriting for accepted layout plans. |
| `asmopt/layout.py` | CBLO block-layout search, BDEO lowering, structural proof, static cost gates and metrics. |
| `asmopt/branch.py` | Exact branch encodings, condition inversion truth table and iterative `rel32`/`rel8` relaxation. |

## Acceptance policy (independent of rule provenance)

Every candidate — from a hand-written rule or from the generic deletion
rule — must pass the same gates. A failure of any gate rejects it:

1. **Control flow.** Windows containing branches/calls/returns/indirect
   transfers are skipped; candidates may never introduce control flow in the
   basic-block mode.
2. **ISA permission.** The candidate's required CPU features must be a subset
   of the configured feature set (`--simd` + `--features`, with prerequisites
   and OS-enablement checks). AVX2 alone never permits AVX-512 or VAES forms.
3. **Cost.** The modeled cost of the candidate must be *strictly* lower than
   the original window's cost under `--cpu`; equal or unknown cost rejects.
4. **Formal equivalence.** The verifier must *prove* equality of all
   architecturally observable state. "Not proved" always means reject — the
   verifier is sound but structurally incomplete, never a counterexample
   oracle.
5. **Duplicates.** Textually identical candidates and already-tried candidate
   semantics are skipped so the budget is not spent twice.

## What the semantic model covers

* Partial registers (`al`, `ax`, `eax`, `rax`, ymm/zmm upper bits) as bit
  slices of one register file; legacy SSE upper-lane preservation vs VEX/EVEX
  zeroing is modeled explicitly (including the `MOVQ xmm` low-lane form).
* Split EFLAGS (CF/ZF/SF/OF/PF/AF) with correct undefined flags; undefined
  values are *execution-local symbols* — if one execution reads a flag the
  other leaves undefined, equivalence fails.
* Strict floating point: FP ops are uninterpreted exact functions of their
  inputs plus MXCSR, so FMA contraction (`vmulps`+`vaddps` → `vfmadd…`) is
  generated as a *proposal* but always rejected — it is not bit-equivalent.
* Memory: values and the address/size **trace** of every load and store must
  match, so load folding into `add (%rax),%rcx` is allowed only when the
  load address and count are unchanged, and speculative reordering is not.
* Not modeled → rejected, not approximated: AVX-512 masks (`%k1`) on forms
  whose masking semantics are not exactly modeled, shuffles beyond `pshufd`,
  exception/fault behavior, string instructions, `x87`, and anything the
  opcode tables do not classify (required features become `unknown`).

## ISA permission vs. performance model

`--simd` / `--features` answer *can we emit this encoding at all*; `--cpu`
answers *is it faster here*. They never imply each other: `AES` does not
imply `VAES`, `AVX2` does not imply `GFNI` or `AVX512F`, and AVX-512 subsets
must be listed explicitly (`--features AVX512F,AVX512VL` for ymm/xmm
`vpternlogd`). `os_avx`/`os_avx512` model XCR0-enablement.

## Search

Windows slide over each basic block with sizes `[min_window, max_window]`
(default 2..5, enforced); blocks containing control flow, instructions that
the configured ISA would not even permit, or windows with unknown original
cost are skipped. Each rule emits candidate tuples which are normalized,
deduplicated, and run through the gates. Accepted rewrites are applied and
the whole pass repeats until a fixed point (or `--max-candidates` exhaustion,
reported as `budget_exhausted=1`).

Rules currently implemented (all go through the same gates):

```
mov_add_to_lea, mov_add_imm_to_lea, mov_sub_imm_to_lea, imul_to_lea,
mov_constop_fold, scalar_move_chain, scalar_load_fold, imm_combine,
arith_pair_cancel, lea_lea_chain, shift_combine, zero_idiom_fold,
move_roundtrip_drop, dead_instruction_drop,
pshufd_identity, vector_move_chain, vector_move_fold, vector_move_fold_vex,
vector_move_fold_aes, vector_move_fold_aes_vex, vector_move_fold_pclmul,
vector_move_fold_pclmul_vex, fma_contraction_proposal, vpternlog_and_xor
```

`dead_instruction_drop` is deliberately generic: it proposes deleting each
instruction of a window, and liveness + the verifier + cost decide, so safe
deletions are found even when no rule "intended" them. This is what removes
identity instructions (`mov %rax,%rax`, `add $0,%reg`, `and $-1,%reg`)
without a dedicated rule. `arith_pair_cancel` removes a whole net-zero
`add/sub $N` pair in one step (the `_fini` stack round trip), including the
empty-replacement case; a candidate may replace a window with *any* shorter
sequence, including nothing. Rules are mined from the real corpora:
`store_forward` was implemented and **deleted** because it removes a load,
which the memory observation trace rule (correctly) refuses to prove.

## Binary rewriting (`rewrite.py`)

Only same-length, in-place patches of a *copy* of the ELF file are produced:

* raw `objdump -d` bytes give exact instruction lengths; ELF64 `PT_LOAD`
  segments map virtual addresses to file offsets;
* rejected before writing: candidate longer than the original span, any new
  branch/call/indirect operand, RIP-relative operands in either the original
  or the candidate, non-REX prefixes (locks/rep), relocations overlapping the
  span, any existing target/function/block-start address landing inside the
  span, indirect transfers inside the rewritten *function* (computed gotos
  and jumptables stay local; PLT-style indirect jumps elsewhere are allowed
  and covered by the target-set checks), and overlapping regions;
* rewriting is **block-tolerant**: a basic block whose regions fail a safety
  check is skipped with a recorded reason (`rewrite_blocks_skipped`,
  `skip_block @0x...: <reason>`), while the remaining blocks are still
  patched. Binary-wide invariants stay all-or-nothing;
* short candidates are padded with `0x90`, so every address, displacement,
  and byte outside the span — headers, relocations, symbol and unwind
  metadata — is untouched;
* after writing, the patched binary is re-disassembled and validated:
  function entry addresses, basic-block starts, and branch/call target sets
  must be identical, program headers must match, and the patched bytes must
  read back exactly as planned.

Because regions never introduce or destroy addresses, no relocation or
unwind fixup is ever needed; anything that would need one is rejected.

## CLI

```
python3 -m asmopt build/prog main                       # unchanged analysis
python3 -m asmopt build/prog main --synthesize=1
python3 -m asmopt build/prog main --synthesize=1 --simd=avx2 --cpu=skylake \
    --features=FMA,VAES --min-window=2 --max-window=4 \
    --synth-json=report.json --rewrite=build/prog.opt
```

Without `--synthesize=1` the CLI output is byte-for-byte what it was. With
synthesis, lines like the following are appended (existing lines unchanged):

```
synth_accepted=1
synth_instructions=3->2
synth_modeled_cycle_saving=0.250
accepted mov_add_to_lea @0x401000: mov %rdi,%rax ; add %rsi,%rax => lea (%rdi,%rsi,1),%rax
synth_rejections=not_equivalent=2
rewrite_ok=build/prog.opt
patch @0x401000: 4889f84801f0 => 488d04379090
```

## Measured results

Unit coverage (Python stdlib only; `gcc/as/objdump/objcopy` for rewrite tests):

| suite | tests |
| --- | --- |
| `tests/test_isa.py` | 11 |
| `tests/test_cost.py` | 11 |
| `tests/test_verifier.py` | 20 |
| `tests/test_synth.py` | 23 |
| `tests/test_rewrite.py` | 5 |
| `tests/test_branch.py` | 12 |
| `tests/test_layout.py` | 16 |
| `tests/test_layout_rewrite.py` | 10 |

Synthesis examples accepted with formal proofs (from `tests/test_synth.py`):

* `mov %rax,%rcx; add %rdx,%rcx` → `lea (%rax,%rdx,1),%rcx` (flags dead);
  with a following `jne`, the same candidate is rejected because `lea` clears
  flags that the branch reads.
* `sub $0x1,%rax; sub $0x2,%rax` → `sub $0x3,%rax`;
  `shl $0x1,%rax; shl $0x2,%rax` → `shl $3,%rax`; fixed-point windows chain
  three `add`s into one.
* `mov (%rax),%rsi; add %rsi,%rdi` → `add (%rax),%rdi` (load-trace preserved).
* `movaps %xmm0,%xmm1; addps %xmm2,%xmm1` → `vaddps %xmm2,%xmm0,%xmm1` under
  `--simd=AVX`; rejected under SSE2 with `isa_missing:avx`, and rejected when
  the live-out includes the ymm upper lanes (VEX zeroing).
* `vpand; vpxor` → `vpternlogd $0x6a,…` only with `AVX512F`+`AVX512VL`.

Real binaries (znver1 model, default windows 2..5, 1000-candidate budget):

| binary | instructions | accepted | modeled cycles saved | time |
| --- | --- | --- | --- | --- |
| `build/fib_mpz` `main` | 677 → 649 | 28 | 7.0 | 1.1 s |
| `build/bench_builtin` `main` | 64 → 60 | 4 | 1.0 | 0.3 s |

On these particular binaries every accepted rewrite is a provably dead
instruction removal; rejection tallies look like
`unsupported_semantics=383 not_equivalent=309 not_strictly_lower_cost=262
duplicate_semantics=18 duplicate_candidate=12` — most candidates never make
it past a gate, which is the intended behavior.

## Limitations

* **Completeness.** Equivalence is proved by canonicalization, not a real SMT
  solver (none is permitted), so valid rewrites the canonicalizer cannot see
  are rejected, never accepted wrongly.
* **Basic blocks only (v1).** No new control flow; regions cannot cross block
  boundaries; a rewritten function may not contain indirect transfers (its
  own jumptables could target interior addresses we are about to erase).
* **Static AVX-512.** This host has no AVX-512, so AVX-512 synthesis is
  ISA-gated and validated statically; no execution test measures it.
* **Budgets.** `--max-candidates` bounds per-function work; exhaustion stops
  the search and is reported (`budget_exhausted=1`) rather than silently
  claiming a complete pass.
* Cost numbers are *modeled* cycles from `cost.py`, not measurements; the
  model is used only to rank and reject, never as a correctness argument.
