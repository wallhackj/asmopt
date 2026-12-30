# asmopt Audit Report

Date: 2026-12-27  
Repository: `/home/operator/workspace/asmopt`  
Scope: correctness/audit of the Fibonacci benchmark, verifier, synthesis, layout, rewrite path, ISA/cost coverage, palette, and benchmarking methodology.

**Constraint observed:** this audit pass added only this report. No existing source file was edited. The repository already had uncommitted work from the implementation phase; that pre-existing state was not changed by this audit.

## Executive Summary

| Severity | Finding | Primary location | Action |
| --- | --- | --- | --- |
| High | Verifier proves deletion of floating-point instructions whose MXCSR status flags or FP exceptions are observable | `asmopt/verifier.py:73,1348-1415,1650-1707` | Model MXCSR as an observable output/side effect and forbid unsound FP deletion/reordering |
| High | Layout becomes impractical on the benchmark-sized function because each RIP-relative instruction triggers external `as` + `objcopy` subprocesses per candidate | `asmopt/layout.py:1218-1228,2031,2297-2402`; `asmopt/branch.py:516-541` | Cache/batch/in-process encoding and avoid full materialization during candidate scoring |
| High | Repository benchmark binary is stale relative to `bench/fib_mpz_1s.c` and rejects `--index` | `build/fib_mpz_1s`; `bench/fib_mpz_1s.sh:28-31` | Rebuild before use and add a build/stamp workflow |
| Medium | Fixed-index benchmark mode ignores `--seconds` for acceptance and mislabels `max_index`/`ceiling_*` | `bench/fib_mpz_1s.c:338-343,480-491` | Define/enforce fixed-mode limit semantics and fix output labels |
| Medium | Official benchmark build cannot be rewritten by asmopt: layout rejects GOT indirect calls and rewrite rejects the covering unwind FDE | `asmopt/layout.py:838-840`; `asmopt/rewrite.py:717-731,991-1000` | Support GOT calls in layout consistently with rewrite; define an unwind/FDE policy or standardize build flags |
| Medium | Benchmark comparisons use inconsistent build flags and a shared-library GMP workload outside the rewritten `main`; sequential timing order biases results | `bench/fib_mpz_1s.sh:14-25`; measured binaries | Use identical flags and interleaved A/B/B/A runs; target the GMP library/static build if actual Fibonacci speedup is desired |
| Medium | Scalar FP memory operands are modeled as 128-bit reads instead of 32/64-bit scalar reads | `asmopt/verifier.py:1376-1414` with `772-787` | Pass scalar lane width for memory sources and add width regressions |
| Medium | Legacy scalar SSE/SSE2 instructions are classified as `unknown` features, causing synthesis/layout coverage gaps | `asmopt/isa.py:205-237,492-615` | Add scalar FP families to ISA tables and tests |
| Low/Medium | Palette validator fails accessibility gates; palette is intentionally a semantic gradient | `asmopt/palette.py:1-25`; `tools/validate_palette.py:13-18` | Either document the gradient waiver and retain non-colour identity, or retune colours while preserving locked red→blue order |
| Low | Cost model has no rows for some scalar FP instructions (`sqrtss`, `ucomisd`) | `asmopt/cost.py:439-485,660-744` | Add scalar FP cost rows and tests |
| Low | `verify_window(..., relaxed_fp=True)` is an API-level no-op that only changes the proof note | `asmopt/verifier.py:1651-1656,1704-1706` | Remove/reject it explicitly or implement documented relaxation with tests |

## Detailed Findings

### 1. Verifier soundness: MXCSR and FP exception side effects are not observable

**Where:** `asmopt/verifier.py:73` initializes `__mxcsr`; `1348-1356`, `1359-1366`, `1369-1415`, and `1505` pass it as an input to uninterpreted `bv.fop` operations; `verify_window` at `1650-1707` compares only memory events, live-out registers, and live-out integer flags.

**Observed:** with an empty live-out set, the verifier reports `equivalent=True` (`proved`) when the original floating-point operation is replaced by `nop`:

```text
divsd %xmm1,%xmm0 -> nop: True proved
divss %xmm1,%xmm0 -> nop: True proved
divps %xmm1,%xmm0 -> nop: True proved
sqrtps %xmm1,%xmm0 -> nop: True proved
vdivss %xmm1,%xmm2,%xmm0 -> nop: True proved
vdivps %xmm1,%xmm2,%xmm0 -> nop: True proved
```

Reproduction:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
from asmopt.parse import parse_line
from asmopt.verifier import verify_window
from asmopt.live import LiveSet

live = LiveSet(frozenset(), frozenset())
for text in [
    'divsd %xmm1,%xmm0', 'divss %xmm1,%xmm0', 'divps %xmm1,%xmm0',
    'sqrtps %xmm1,%xmm0', 'vdivss %xmm1,%xmm2,%xmm0',
    'vdivps %xmm1,%xmm2,%xmm0',
]:
    orig = [parse_line('  1000:\t' + text)]
    cand = [parse_line('  1000:\tnop')]
    r = verify_window(orig, cand, live)
    print(text, '-> nop:', r.equivalent, r.reason)
PY
```

Synthesis also accepted deleting a dead-looking `divps`:

```text
ACCEPT dead_instruction_drop
  divps %xmm1,%xmm2 ; nop => nop
```

**Why it matters:** MXCSR holds FP exception status flags and control bits. FP arithmetic can set status flags, raise unmasked exceptions/traps, and interact with later `stmxcsr`/`ldmxcsr` users. Because `__mxcsr` is only read as an input to the uninterpreted `fop` and is never written to state or compared in `verify_window`, deleting an instruction that updates it is treated as equivalent whenever destination lanes are dead. This is not exact semantics and can change observable program behaviour. `relaxed_fp` does not fix this: it remains exact by default and only annotates the result.

**What can be done:**

1. Model MXCSR as mutable symbolic state:
   - give each FP operation an explicit `out:mxcsr` expression derived from the input MXCSR and exception conditions;
   - compare MXCSR in `verify_window` (or treat it as always observable when any FP arithmetic is present);
   - handle `ldmxcsr`/`stmxcsr` consistently.
2. Mark potentially trapping FP operations (`div*`, `sqrt*`, `rcp*`, `rsqrt*`, conversions, etc.) as having observable exception/fault side effects. Do not allow `dead_instruction_drop` to erase them unless the verifier proves the operation cannot trap and its status-flag effect is unobservable (or the exact MXCSR effect is preserved).
3. Preserve exception ordering in layout transformations, or reject reordering/duplication of potentially trapping FP instructions.
4. Add regressions in `tests/test_verifier.py` and `tests/test_synth.py` asserting that the six probe cases above are rejected, and that a later `stmxcsr` is not silently changed.

---

### 2. Scalar FP memory operands get the wrong memory width

**Where:** `_eval_scalar_fp` computes the scalar lane width `lw` but uses `vl = _vec_width(insn)` (128 for XMM) when calling `_vec_source` for scalar memory operands at `asmopt/verifier.py:1376-1414`. `_vec_source` records `_read_mem(st, inner, width)` at `772-787`.

**Observed:**

```text
addsd (%rax),%xmm0   widths= [(False, 128)]
addss (%rax),%xmm0   widths= [(False, 128)]
movsd (%rax),%xmm0   widths= [(False, 64)]
vaddsd (%rax),%xmm1,%xmm0  widths= [(False, 128)]
addps (%rax),%xmm0   widths= [(False, 128)]
```

Reproduction:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
from asmopt.parse import parse_line
from asmopt.verifier import _execute

for text in [
    'addsd (%rax),%xmm0', 'addss (%rax),%xmm0',
    'movsd (%rax),%xmm0', 'vaddsd (%rax),%xmm1,%xmm0',
    'addps (%rax),%xmm0',
]:
    st = _execute([parse_line('  1000:\t' + text)], 'probe')
    print(text, 'widths=', [(e.write, e.width) for e in st.mem])
PY
```

**Why it matters:** `addss` reads 32 bits and `addsd` reads 64 bits; the model over-reads 128 bits. This makes the memory trace semantically wrong. It is currently conservative in many cases because a candidate with a smaller-width load will not match the trace and is rejected, but it can still reject valid rewrites, misrepresent page-boundary/fault behaviour, and break future memory-alias/volatile analysis.

**What can be done:**

- In `_eval_scalar_fp`, distinguish register-source width (`vl`, because VEX/legacy upper-lane semantics matter) from memory-source width (`lw`). For a memory source, call `_vec_source(st, op, lw)` or read memory with `lw` and zero-extend/widen only for symbolic lane manipulation.
- Keep packed operations at their full `vl`.
- Add verifier regressions asserting `MemEvent.width` for `addss`, `addsd`, `vaddss`, `vaddsd`, scalar moves, and packed operations, and test a candidate that changes only the memory-operand width.

---

### 3. Legacy scalar SSE/SSE2 instructions are classified as `unknown`

**Where:** `asmopt/isa.py:205-237` lists packed SSE/SSE2 mnemonics, but not the scalar families; `_SCALAR_BASES` at `461-468` lists them for non-vector classification; `required_features` at `492-615` reaches the legacy fallback at `610-615` only after the vector-register path and returns `{"unknown"}` for unlisted vector-form mnemonics.

**Observed:**

```text
addss %xmm1,%xmm0   ['unknown']
addsd %xmm1,%xmm0   ['unknown']
divsd %xmm1,%xmm0   ['unknown']
sqrtss %xmm1,%xmm0  ['unknown']
ucomisd %xmm1,%xmm0 ['unknown']
addps %xmm1,%xmm0   ['sse']
vaddsd %xmm1,%xmm2,%xmm0 ['avx']
```

Reproduction:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
from asmopt.parse import parse_line
from asmopt.isa import required_features

for text in [
    'addss %xmm1,%xmm0', 'addsd %xmm1,%xmm0', 'divsd %xmm1,%xmm0',
    'sqrtss %xmm1,%xmm0', 'ucomisd %xmm1,%xmm0',
    'addps %xmm1,%xmm0', 'vaddsd %xmm1,%xmm2,%xmm0',
]:
    print(text, sorted(required_features(parse_line('  1000:\t' + text))))
PY
```

**Why it matters:** `asmopt/synth.py:329-343` rejects any instruction with `unknown` features as `isa_unknown_instruction`, and the window checks at `asmopt/synth.py:1014-1022` skip an entire window if any original instruction has unknown ISA features. `asmopt/layout.py:569-579` similarly rejects `unknown_feature`. Common scalar FP code (including code present in the locked libcrypto disassembly, e.g. `ucomisd`/`divsd`) therefore loses synthesis/layout coverage. It also currently hides the FP deletion bug above inside windows that contain those instructions.

**What can be done:**

- Add scalar SSE1 families (`addss`, `subss`, `mulss`, `divss`, `sqrtss`, `rcpss`, `rsqrtss`, `maxss`, `minss`, `ucomiss`, `comiss`, conversions, etc.) to `_SSE1_PREFIXES`.
- Add scalar SSE2 families (`addsd`, `subsd`, `mulsd`, `divsd`, `sqrtsd`, `maxsd`, `minsd`, `ucomisd`, `comisd`, conversions, etc.) to `_SSE2_PREFIXES`.
- Ensure legacy and VEX spellings return `sse`/`sse2` and `avx` respectively without `unknown`.
- Add tests in `tests/test_isa.py` for every scalar family and for acceptance/rejection under `SSE2`, `AVX`, and `AVX2`.

---

### 4. Cost model gaps for scalar FP

**Where:** unknown-cost handling is explicit in `asmopt/cost.py:660-744`; the Zen profile begins at `asmopt/cost.py:439-485`.

**Observed** on `znver1`:

```text
addss %xmm1,%xmm0   known= True  cycles= 3.0  unknown= ()
addsd %xmm1,%xmm0   known= True  cycles= 3.0  unknown= ()
sqrtss %xmm1,%xmm0  known= False cycles= inf  unknown= ('sqrtss: no cost row in profile',)
ucomisd %xmm1,%xmm0 known= False cycles= inf  unknown= ('ucomisd: no cost row in profile',)
vaddss %xmm1,%xmm2,%xmm0 known= True cycles= 3.0 unknown= ()
```

Reproduction:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
from asmopt.parse import parse_line
from asmopt.cost import estimate

for text in ['addss %xmm1,%xmm0', 'addsd %xmm1,%xmm0', 'sqrtss %xmm1,%xmm0',
             'ucomisd %xmm1,%xmm0', 'vaddss %xmm1,%xmm2,%xmm0']:
    r = estimate([parse_line('  1000:\t' + text)], 'znver1')
    print(text, 'known=', r.known, 'cycles=', r.cycles, 'unknown=', r.unknown)
PY
```

**Why it matters:** synthesis skips windows whose original cost is unknown (`asmopt/synth.py:1023-1026`) and rejects candidates with unknown cost (`1086-1095`); layout rejects `unknown_cost` (`asmopt/layout.py:2116-2117`). Missing rows reduce optimization coverage and make cost comparisons unavailable for scalar FP-heavy code.

**What can be done:** add rows for `sqrtss`/`sqrtsd` and comparison instructions (`ucomiss`, `ucomisd`, `comiss`, `comisd`), audit other scalar FP forms (`rcpss`, `rsqrtss`, `divss`, `divsd`, `roundss`, `roundsd`), and add tests asserting cost coverage for each profile. Keep unknown instructions explicit rather than fabricating a cost.

---

### 5. Layout materialization has a severe subprocess-performance defect

**Where:** `asmopt/layout.py:1218-1228` calls `assemble_instruction` for every RIP-relative instruction during `_materialize`; `_materialize` is invoked from `_evaluate_order` at `asmopt/layout.py:2031`; `assemble_text` in `asmopt/branch.py:516-541` creates a temporary directory and spawns external `as` (`:527`) and `objcopy` (`:531`) for each call. Layout search defaults are 64 candidates, 8 iterations, and 64 block moves (`asmopt/layout.py:68-70`; `asmopt/cli.py:105-110`).

**Observed:** running layout on the comparison benchmark binary

```bash
PYTHONDONTWRITEBYTECODE=1 timeout 30s python3 -m asmopt \
  /tmp/opencode/exp/clean_1000 main --cfg-layout=1 --simd=sse2
# and --simd=avx2
```

produces no output within 30 seconds. A 3-second `faulthandler` traceback shows repeated calls at:

```text
asmopt/branch.py:527 assemble_text   (subprocess `as`)
asmopt/layout.py:1222 _materialize
asmopt/layout.py:2031 _evaluate_order
asmopt/layout.py:2315 consider
asmopt/layout.py:2366/2391 optimize_layout
```

**Why it matters:** this is not an infinite loop. Every candidate evaluation re-encodes every RIP-relative instruction by launching `as` and `objcopy`, each with a fresh temporary directory. On a function with many RIP-relative operands, a single candidate can launch hundreds of subprocesses; dozens of candidates make layout effectively unusable. The official benchmark binary currently rejects earlier because of indirect GOT calls, which masks this issue until that layout gate is relaxed.

**What can be done:**

1. Avoid materializing full encoded bytes during candidate scoring. Compute sizes and branch relaxation first; only materialize raw bytes for the final selected candidate (or when a size/encoding check genuinely requires it).
2. Cache encoding results keyed by instruction template + resolved RIP target/offset + size, or assemble all changed RIP-relative instructions for one candidate in one batch.
3. Prefer an in-process encoder (or a reusable assembler process) over `as` + `objcopy` per instruction.
4. Add a performance regression test with a function containing many RIP-relative instructions and a hard runtime bound.

---

### 6. Official benchmark build cannot be rewritten by asmopt, and the measured work is outside `main`

**Where:**

- Build script: `bench/fib_mpz_1s.sh:14-25` uses `-fno-plt`, PIE, and default unwind tables; `:28-31` compiles and immediately runs `--seconds 1 --samples 3`.
- Layout gate: `asmopt/layout.py:838-840` rejects any indirect transfer in a block body.
- Rewrite gate: `asmopt/rewrite.py:717-731` rejects any unwind FDE covering the rewritten span; `asmopt/rewrite.py:991-1000` invokes it. By contrast, `asmopt/rewrite.py:251-274` explicitly allows PLT-less GOT `call *slot(%rip)` as an external call.

**Observed on `build/fib_mpz_1s`:**

```text
$ readelf -h build/fib_mpz_1s | grep Type
  Type: DYN (Position-Independent Executable file)
$ readelf --debug-dump=frames build/fib_mpz_1s | grep -A2 2070
  FDE ... pc=0000000000002070..0000000000002fbf
```

Layout:

```text
$ PYTHONDONTWRITEBYTECODE=1 python3 -m asmopt build/fib_mpz_1s main \
    --cfg-layout=1 --simd=avx2
layout_accepted=0
layout_reason=unsupported_semantics:indirect transfer inside body at 0x210d
layout_rejections=unsupported_semantics:indirect transfer inside body at 0x210d=58 \
  unsupported_semantics:indirect transfer inside body at 0x21ab=4 \
  unsupported_semantics:indirect transfer inside body at 0x237b=2
```

The rejecting instructions are GOT indirect calls generated by `-fno-plt`, for example:

```text
210d: call *0x3e35(%rip)   # __errno_location@GLIBC
21ab: call *0x3db7(%rip)   # strcmp@GLIBC
```

Synthesis + rewrite:

```text
$ PYTHONDONTWRITEBYTECODE=1 python3 -m asmopt build/fib_mpz_1s main \
    --synthesize=1 --rewrite=/tmp/opencode/audit_official_opt
synth_accepted=1
synth_instructions=809->808
accepted dead_instruction_drop @0x208a: ...
asmopt: rewrite rejected: unwind FDE covers the rewritten function
rewrite_patches=0
```

**Why it matters:**

1. The official benchmark binary cannot exercise layout at all and cannot rewrite synthesis results because of `.eh_frame`.
2. The comparison run earlier used a separately built binary with different flags (non-PIE and unwind-table suppression), so its ability to rewrite is not evidence that the official build path works.
3. `main` is the benchmark driver. `mpz_fib_ui` and the ~1s big-integer work live in shared `libgmp`, outside the rewritten function. Converting the driver cannot meaningfully speed up Fibonacci computation; it can only affect harness overhead.

**What can be done:**

- Make layout apply the same GOT-call exception as `rewrite._has_forbidden_indirect`: allow `call *disp(%rip)` as an external call (preserving target and bytes), while still rejecting indirect jumps and computed register transfers. Add layout tests for GOT calls.
- Decide the unwind-metadata policy explicitly:
  - for same-length synthesis patches that preserve instruction addresses and stack/unwind behaviour, permit an FDE covering the span after validating unwind state is unchanged; or
  - relocate/regenerate FDEs when layout moves code; or
  - standardize the benchmark build with unwind tables disabled (and document the loss of backtraces/unwind support and any security/ABI tradeoff). If PIE/`-fno-plt` are kept, layout must support GOT calls.
- To obtain real Fibonacci speedup, target the GMP implementation itself (static link GMP or rewrite a GMP library function with appropriate relocation support) and keep the driver/transformation scope explicit.
- Use one canonical build recipe for both clean and optimized binaries. Do not compare an official PIE/`-fno-plt` binary with a custom non-PIE/unwind-free binary.

---

### 7. Benchmark fixed-index semantics and stale binary

**Where:** `bench/fib_mpz_1s.c:338-343` sets `n = fixed_index`, `ceiling = fixed_index`, and `ceiling_time = final_tm.max`; `480-491` prints those fields. The only limit check in `measure` is `bench/fib_mpz_1s.c:148-149`, which updates `best_passing_index` when `max <= global_limit` but does not reject or fail a fixed run. `result_seconds` is timed separately around `mpz_fib2_ui` at `446-448` and printed at `489`.

**Observed:**

```bash
/tmp/opencode/exp/clean_1000 --index 100 --seconds 0.000001 --samples 3
```

exits `0` and reports:

```text
mode=fixed
limit_seconds=0.000001
samples=3
max_index=100
fib_seconds_min=0.000000050
fib_seconds_median=0.000000090
fib_seconds_max=0.000017623
result_seconds=0.000003747
ceiling_index=100
ceiling_seconds=0.000017623
```

The measured `fib_seconds_max` is ~17.6x the requested `--seconds` limit, yet the run succeeds and calls the fixed index `max_index` and `ceiling_index`. Also, `result_seconds` is a separate `mpz_fib2_ui` call used to materialize/verify the number, not the timed `mpz_fib_ui` call whose value was discarded.

**Stale binary:** `build/fib_mpz_1s` is dated `2026-12-27 14:03:25`, older than `bench/fib_mpz_1s.c` (`14:20:37`), and rejects the current option:

```text
$ build/fib_mpz_1s --index 100 --seconds 1 --samples 1
unknown or incomplete option: --index
# exit status 2
```

Running `bench/fib_mpz_1s.sh` would rebuild it, but the checked/available binary is currently stale.

**What can be done:**

- In fixed-index mode, either:
  - reject `--seconds` as incompatible, or
  - enforce `final_tm.max <= limit` with an explicit status/exit code when it fails, and report `within_limit=1/0`.
- Do not label fixed-index output as `max_index`/`ceiling_*` unless it truly found a ceiling. Use mode-specific labels such as `measured_index`, and emit `ceiling_*` only in find mode.
- Rename `result_seconds` to `verification_seconds` or change the timed function to return the computed value so the reported result comes from the measured call.
- Rebuild `build/fib_mpz_1s` before official runs; add a build-only mode or a timestamp/hash check so the benchmark refuses to run a stale binary.
- Keep fixed mode for A/B measurement, but do not mix its output semantics with the 1-second maximum search.

---

### 8. Benchmark methodology cannot demonstrate an asmopt speedup

**Evidence from the comparison runs:**

- Fixed-index synthesis on `clean_1000` accepted only one cold-path instruction drop (`xor %eax,%eax` at `0x40234f`), reducing 920 to 919 instructions; the 1-second workload is in GMP, not in that instruction.
- A 1000-sample fixed-index run at `index=20,000,000` appeared slightly faster for asmopt in sequential order (clean median `0.080992771s`, opt `0.080238159s`), but order/CPU-state bias is possible.
- Interleaved 1000-sample fixed-index runs at `index=2,000,000` showed no speedup:

```text
A1 clean   median 0.005619447s
B1 opt     median 0.005647148s
B2 opt     median 0.005750695s
A2 clean   median 0.005627561s
```

**Why it matters:** sequential clean-then-optimized runs can confound transformation effects with CPU frequency, cache, thermal, or scheduler order. The actual big-integer compute is in shared GMP code, and the accepted rewrite is negligible, so a claimed speedup would not be credible.

**What can be done:**

- Run interleaved A/B/B/A or randomized alternating trials with CPU pinning, fixed affinity, identical environment, and many samples; report distributions and confidence intervals, not one sequential comparison.
- Build clean and optimized binaries from identical source/flags except the transformation under test.
- Measure the benchmark harness separately from `mpz_fib_ui`; if optimizing Fibonacci itself is the goal, target statically linked or separately patched GMP code.
- Treat expected asmopt effect on the current driver as approximately zero unless a hot-path transformation is actually accepted.

---

### 9. Palette validator fails accessibility gates (documented gradient tradeoff)

**Where:** `asmopt/palette.py:1-25` defines a semantic slow-to-fast gradient (`Kind.BRANCH` red to `Kind.MOVE` blue) and intentionally states identity is carried by labels/table view. `tools/validate_palette.py:13-18` enforces categorical thresholds: lightness band, chroma floor, CVD separation (target 8.0, floor 6.0), normal-vision floor 15.0, and contrast warning at 3.0.

**Observed:**

```text
light palette: #e34948,#eb6834,#eda100,#1baf7a,#008300,#00879e,#4a3aa7,#2a78d6
PASS  lightness band L 0.43-0.77  all 8 inside
PASS  chroma floor 0.1  all 8 ok
FAIL  CVD separation (adjacent)  worst #e34948<->#eb6834 dE 5.6 (deutan) - tritan 5.1
FAIL  normal-vision floor 15.0  worst #e34948<->#eb6834 dE 7.1
WARN  contrast vs #fcfcfb >= 3.0  below (needs visible labels): [('#eda100', 2.11), ('#1baf7a', 2.74)]
NOT OK (light, adjacent)

dark palette: #e66767,#d95926,#c98500,#199e70,#2fa34a,#38b6c8,#9085e9,#3987e5
FAIL  lightness band L 0.48-0.67  outside: [('#38b6c8', 0.716)]
PASS  chroma floor 0.1  all 8 ok
FAIL  CVD separation (adjacent)  worst #9085e9<->#3987e5 dE 1.9 (protan) - tritan 0.7
FAIL  normal-vision floor 15.0  worst #199e70<->#2fa34a dE 5.4
PASS  contrast vs #1a1a19 >= 3.0  all ok
NOT OK (dark, adjacent)
```

Locked tests only enforce the red-to-blue semantic ordering, not categorical accessibility; they pass.

**What can be done:** choose one explicit policy:

1. Keep the semantic gradient and make the validator's role explicit: treat `validate_palette.py` as a categorical-palette checker, document the gradient waiver in `palette.py`/viewer, and ensure every swatch has a visible kind label, table view, and non-colour fallback. Do not present the gradient as passing CVD separation.
2. Retune the palette for the categorical thresholds while preserving the locked red→blue order (this requires increasing adjacent lightness/chroma separation and fixing the dark aqua lightness and blue/purple adjacency), then add accessibility tests if that becomes a contract.

In either case, avoid silently ignoring validator failure: make the policy explicit in docs/tests or fix the palette.

---

### 10. `relaxed_fp` is an accepted no-op option

**Where:** `asmopt/verifier.py:1651-1656` documents `relaxed_fp` as accepted but never enabling an unproved transformation; `1704-1707` only changes the returned note from `proved` to `proved under exact semantics`. No callers exist in `asmopt/` or `tests/` in the current tree.

**Why it matters:** given the project goal of eliminating silent options, an API flag that accepts `True` but performs no relaxation is either misleading or dead API surface. A caller cannot tell from the arguments that the mode is unimplemented.

**What can be done:** remove the parameter if unsupported, or reject `relaxed_fp=True` explicitly with a clear error, or implement a documented relaxation with dedicated tests. If retained as a compatibility parameter, emit an explicit diagnostic and document that it is exact-only.

---

## Not Reproduced / Withdrawn

- A previously suspected duplicate `layout_branch_relaxation` output in `asmopt/cli.py`: current `asmopt/cli.py:253-341` prints `layout_branch_relaxation` once at line `260`; no duplicate was reproducible. Not treated as a finding.

## Baseline Verification Status

- Previous full run of `./run_tests.sh` in this audit session: **461 tests pass** and **`OK: 25 locked test file(s) unchanged.`**
- `tests/locked/` was not modified by this audit.
- Only `/home/operator/workspace/asmopt/ASMOPT_AUDIT.md` was created for this audit request.

## Selected Fix Status (2026-12-30)

The approved high-severity fix scope has been implemented with regression coverage in
`tests/test_audit_fixes.py`:

- **Finding 1 (FP MXCSR soundness):** `verifier.py` now models MXCSR as mutable state
  updated by all packed/scalar/FMA FP evaluators, keyed by normalized operation,
  operands, lane width and mask/zeroing state. MXCSR is included in
  `semantic_signature` and always compared in `verify_window`; `stmxcsr`/`ldmxcsr`
  remain explicitly unsupported.
- **Finding 3 (stale benchmark workflow):** `bench/fib_mpz_1s.sh` now rebuilds via a
  source/script content-hash stamp, supports `--build-only` and argument forwarding,
  and refuses to run a stale binary when rebuild fails.
- **Findings 5 and 6 (layout performance and GOT-call alignment):** layout now defers
  RIP-relative re-encoding until the selected plan is finalized, avoiding per-candidate
  `as`/`objcopy` subprocesses, and permits only `call`/`callq *slot(%rip)` matching
  rewrite's GOT exception. Register-indirect calls, RIP-relative indirect jumps, and
  other indirect transfers remain rejected. The unwind/FDE policy was outside this
  fix scope and remains unchanged.
- **Addendum Finding 11 (string effects):** string move mnemonics are conservative
  memory barriers with implicit `rsi`/`rdi` (and `rcx` for `rep*`) effects; sign-extending
  moves remain non-conservative, and fusion cannot cross the barrier.
- **Addendum Finding 12 (shift CF):** SHL/SAL/SHR CF is undefined for counts `>=`
  operand width, while oversized SAR normalizes to sign-fill with CF equal to the sign
  bit.

Verification after these changes: **483 tests pass**, `./run_tests.sh` reports
**`OK: 25 locked test file(s) unchanged.`**, and the benchmark script builds and runs
against the current `bench/fib_mpz_1s.c`. Out-of-scope findings (including fixed-index
reporting semantics, FDE policy, scalar FP memory width/ISA/cost issues, palette, and
`relaxed_fp`) remain open.

## Recommended Priority Order

1. Fix verifier FP soundness (MXCSR and exception side effects) and add regression tests; this is the highest-risk correctness issue.
2. Fix scalar FP memory-width modeling, scalar ISA feature classification, and missing scalar cost rows.
3. Fix fixed-index benchmark semantics, reporting, and stale-binary workflow; standardize benchmark build flags and use interleaved A/B measurement.
4. Fix layout's per-instruction subprocess encoding bottleneck and align layout GOT-indirect handling with rewrite; choose and test an unwind/FDE policy.
5. Resolve the palette validation policy explicitly (gradient waiver with non-colour fallback, or retuned accessible gradient).
6. Remove/reject/implement `relaxed_fp` so no accepted option is a no-op.

---

## Deep-Dive Addendum (Second Pass)

This addendum records a second, read-only audit pass focused on instruction effects,
verifier scalar/shift semantics, CLI mode dispatch, and rewrite/layout composition.
No source or test files were edited; only this report was updated. The full suite was
re-run after the probes: **461 tests pass** and **`OK: 25 locked test file(s) unchanged.`**

### Addendum Summary

| Severity | Finding | Primary location | Action |
| --- | --- | --- | --- |
| High | `movsb`/`movsw`/`movsl` string moves are modeled as non-conservative no-ops/simple moves; `fuse` demonstrably fires a wrong `mov+mov` fusion across `rep movsb` | `asmopt/effects.py:50-60,239-342`; `asmopt/fuse.py:105-121,222-239` | Model implicit string state (RDI/RSI/RCX, REP count, memory, flags) or mark all string forms as conservative barriers; add locked/test regressions |
| High | Verifier assigns concrete CF values for 8/16-bit SHL/SHR counts >= operand size, where x86 defines CF as undefined; it proves unsound equivalences | `asmopt/verifier.py:593-647` | Set CF (and result where undefined) to symbolic undefined for count >= width; add shift-count regressions |
| Medium | Verifier rejects all AT&T size-suffixed arithmetic/shift/bit forms (`addq`, `cmpq`, `shlq`, `incq`, ...) as unmodelled despite `_operand_width`/`_scalar_base_mnemonic` support | `asmopt/verifier.py:240-265,363-476,542-553` | Dispatch scalar semantics on the normalized base mnemonic, not raw `m`; add suffix matrix tests |
| Medium | CLI silently ignores `--synthesize`, `--rewrite`, layout, and JSON modes when no symbol/`--viz`/`--out` is supplied; exits 0 after printing the function list and creates no outputs | `asmopt/cli.py:387-396` | Require an explicit symbol or auto-select a symbol for mode-bearing invocations; never drop mode flags silently |
| Medium | `rewrite_function` returns accepted success with zero patches and writes a byte-identical copy (CLI prints `rewrite_ok` / `rewrite_patches=0`) | `asmopt/rewrite.py:1021-1024,1039-1096`; `asmopt/cli.py:437-443` | Reject or report an explicit no-op without creating a destination; require at least one patch for `accepted=True` |
| Medium | `_eval_scalar` rejects scalar bases it advertises (`bsf`, `bsr`, `popcnt`, `lzcnt`, `tzcnt`, `bswap`, `xchg`) as unmodelled, even unsuffixed | `asmopt/verifier.py:259-265,363-527` | Implement them with flag semantics or remove claims and document the verifier subset; add coverage tests |
| Low/Medium | `--synthesize=1` + layout without `--rewrite` runs layout on the original function, not the synthesized result; the combined-rewrite branch is unreachable because validation rejects it | `asmopt/cli.py:343-356,420-431,504-526` | Compose synthesis into layout input and define rewrite semantics, or reject the combination explicitly and delete the dead branch |

---

### 11. String move effects are unsound and can cause a wrong fusion

**Where:** `asmopt/effects.py`: `_TABLE` at lines `54-55` maps `"movsb"`, `"movsw"`, and `"movsl"` to the pure register-move `("w", NONE, NONE)` row. `_lookup` returns that row before any string handling (`203-221`), and `prefixes` are ignored. `effects_of` only derives effects from explicit operands (`239-342`); it never adds implicit string-operand effects. `asmopt/fuse.py` checks only `effects_of(insn).conservative` (`222-239`) and uses the plain `Liveness` transfer (`70-76`), which also uses `effects_of` directly.

**Observed:**

```text
movsb                  conservative=False reads_mem=False writes_mem=False reads=[] writes=[] flags_read=[] flags_written=[] | classify=rmw memory_access=MemAccess(reads=True, writes=True)
rep movsb              conservative=False reads_mem=False writes_mem=False reads=[] writes=[] flags_read=[] flags_written=[] | classify=rmw memory_access=MemAccess(reads=True, writes=True)
movsw / movsl          conservative=False reads_mem=False writes_mem=False reads=[] writes=[] flags_read=[] flags_written=[]
rep movsb (%rsi),(%rdi) conservative=False reads_mem=True writes_mem=True reads=[rsi, rdi] writes=[] flags_read=[] flags_written=[]
```

Even with explicit memory operands, the implicit updates/reads of `%rdi`, `%rsi`, and (under `rep`) `%rcx` are absent, and the `rep` prefix is ignored. With no explicit operands (or when objdump omits them), the whole string instruction is reported as having no effects at all and is not a barrier. The locked cross-check in `tests/locked/test_effects.py:190-210` only skips conservative instructions and only inspects memory booleans; the libcrypto line at `tests/locked/data/libcrypto.dis:163` carries explicit memory operands, so its memory booleans agree and the missing implicit register model is not detected.

**Concrete consequence — wrong fusion:** the following block causes `find_fusions`/`fuse_block` to replace the two moves, destroying the `%rcx` count set for `rep movsb`:

```text
mov    %rax,%rcx
mov    %rcx,%rdx
rep movsb (%rsi),(%rdi)
ret
```

Observed output:

```text
live_out includes rax, rdx, rbx, rbp, rsp, r12-r15 (NOT rcx, rsi, rdi)
fusions: [('mov+mov->mov', 0, ['mov %rax,%rdx'])]
fused block: ['mov %rax,%rdx', 'rep movsb (%rsi),(%rdi)', 'ret']
```

The original sets `%rcx = %rax` for the `rep` count; the fused block leaves `%rcx` at its incoming value. The ordinary CLI synthesis rewrite path currently rejects string instructions through the verifier (`unmodelled instruction movsb` / `prefix rep`), and `copyprop`/`SafeLiveness` maintain independent `_STRING_MNEMONICS` guards, but `effects_of`, plain `Liveness`, `fuse`, and any future consumer trusting the effect table are wrong. This violates the locked safety contract that unknown/under-modelled instructions must be full barriers.

**What can be done:**

1. Remove the `movsb`/`movsw`/`movsl` register-move aliases from `_TABLE` (sign-extending forms are `movsbw`/`movsbl`/`movsbq`, etc.), or special-case string mnemonics before table lookup.
2. Model string instructions explicitly: implicit reads/writes of `rsi`/`rdi` and (for `rep*`) `rcx`, memory accesses, and flags (e.g., `scas`/`cmps` write flags; `movs`/`stos`/`lods` do not). If that cannot be done completely, return `conservative=True` with `read/write memory` for every string form, including `rep` prefixes.
3. Make `fuse` and any other transformation path use `SafeLiveness`/conservative barriers rather than plain `effects_of` checks; add locked regression tests for a string instruction between a candidate pair and its consumer.

---

### 12. Verifier invents defined CF values for oversized 8/16-bit shifts

**Where:** `asmopt/verifier.py:593-647` (`_eval_shift`). `cnt` is masked to 5 bits for widths below 64 (`600-601`). For `shl`/`sal`, CF is `a[w-cnt]` when `cnt <= w` and `old_cf` otherwise (`605-607`); for `shr`, CF is `a[cnt-1]` when `cnt <= w` and `0` otherwise (`612-614`). For `sar` CF is the sign bit (`619-624`). Intel SDM (SAL/SAR/SHL/SHR, Flags Affected) states that CF is undefined for SHL and SHR when the count is greater than or equal to the operand size (and OF is undefined for counts other than 1; the code uses `_undef` for OF/AF but not for the affected CF cases).

**Observed:**

```text
shl $8,%al     cf=('s', 1, ('v', 64, 'in:rax'), 0)   # defined bit0, but Intel says undefined
shl $9,%al     cf=('v', 1, 'in:flag:cf')             # old_cf, not undefined
shr $9,%al     cf=('c', 1, 0)                        # constant 0, not undefined
shl $17,%ax    cf=old_cf                             # old_cf, not undefined
```

With only CF live, the verifier returns `proved` for unsound equivalences:

```text
'shl $8,%al' vs 'ror $1,%al'      : True proved
'shl $9,%al' vs 'nop'             : True proved
'shr $9,%al' vs 'xor %eax,%eax'   : True proved
```

These are reachable for 8- and 16-bit operands because the immediate count is masked to 5 bits (raw counts `8..31`/`16..31` can equal or exceed the operand width). The destination result is modeled reasonably as zero for logical shifts, but the CF model is a concrete function of the old CF/operand where hardware permits any CF. A synthesis candidate that changes an oversized SHL/SHR while CF is live can therefore be accepted incorrectly.

**What can be done:**

- For SHL and SHR with `cnt >= w`, set `st.flags["cf"] = _undef(st, "cf")` (and mark undefined state as the verifier already does for AF/OF); keep the defined result/ZF/SF/PF where the architecture defines them. Check SAR separately against the architecture (SAR CF is the last bit shifted out; do not reuse the SHL/SHR rule blindly).
- Add width/count tests covering `cnt == 0`, `1`, `w-1`, `w`, `w+1`, and masked-zero counts for 8/16/32/64-bit operands, including live-CF equivalence rejection probes.

---

### 13. Verifier's size-suffix support is incomplete and mostly rejects valid scalar forms

**Where:** `asmopt/verifier.py`: `_SCALAR_BASES` (`259-265`) and `_operand_width` (`240-256`) explicitly recognize `b/w/l/q` suffixes, and `_scalar_base_mnemonic` (`542-553`) strips them. However, `_eval_scalar` uses the raw mnemonic `m` for the arithmetic block (`423`), unary arithmetic (`452`), shifts (`475`), and `imul`/`mul` (`478`). Only the `mov` family (`380`), movzx/movsx (`390`), control-flow names, and a few implicit forms are reached with normalized names. Therefore `movq`/`movl` prove, while equivalent suffixed ALU/shift forms raise `original unsupported: unmodelled instruction <mnemonic>`.

**Observed:**

```text
addq $0x1,(%rax)   -> False original unsupported: unmodelled instruction addq
addl $0x1,(%rax)   -> False original unsupported: unmodelled instruction addl
addq $1,%rax       -> False original unsupported: unmodelled instruction addq
addl $1,%eax       -> False original unsupported: unmodelled instruction addl
cmpq $0,(%rax)     -> False original unsupported: unmodelled instruction cmpq
shlq $1,%rax       -> False original unsupported: unmodelled instruction shlq
imulq $3,%rax,%rbx -> False original unsupported: unmodelled instruction imulq
incq (%rax)        -> False original unsupported: unmodelled instruction incq
andl $0xf,%eax     -> False original unsupported: unmodelled instruction andl
negq %rax          -> False original unsupported: unmodelled instruction negq
notl %eax          -> False original unsupported: unmodelled instruction notl
testq %rax,%rax    -> False original unsupported: unmodelled instruction testq
adcq $1,%rax       -> False original unsupported: unmodelled instruction adcq
subq $1,%rax       -> False original unsupported: unmodelled instruction subq
orq $1,%rax        -> False original unsupported: unmodelled instruction orq
xorq %rax,%rax     -> False original unsupported: unmodelled instruction xorq
movq (%rax),%rbx   -> True proved
```

This is a safe rejection rather than a wrong proof, but it leaves a large fraction of real objdump/AT&T scalar instructions outside synthesis and verifier coverage, and it is internally inconsistent with the existing suffix helpers and ISA/effects/cost tables. It also means a rewrite that introduces a suffixed form can be rejected as `candidate unsupported` even when the unsuffixed form would prove.

**What can be done:**

- Compute `base = _scalar_base_mnemonic(m)` once and use it for arithmetic, unary operations, shifts, `imul`/`mul`, and xchg/bit operations; retain the raw mnemonic only for width inference and special forms. Handle `test`/`cmp` logic forms and immediate/register/memory combinations uniformly.
- Add a parameterized test matrix for every supported scalar operation with `b/w/l/q` suffixes and memory destinations/sources, including negative flag comparisons.

---

### 14. CLI drops all mode flags silently when no symbol/visualization/output is selected

**Where:** `asmopt/cli.py:371-396`. After loading functions and handling `--list` (`387-390`), `main` checks `if requested is None and not args.viz and not args.out:` (`393`), prints the sorted function list, and returns `0` (`394-396`). This happens after `_validate_modes` but before any synthesis, layout, rewrite, or JSON handling (`420-540`).

**Observed:**

```bash
# No symbol, visualization, or --out, but rewrite requested:
$ python3 -m asmopt build/fib_mpz_1s --synthesize=1 \
    --rewrite=/tmp/opencode/should_not_exist.bin
.plt
__cxa_finalize@plt
__do_global_dtors_aux
...
# exit status 0; /tmp/opencode/should_not_exist.bin is not created

# Same for layout + JSON output:
$ python3 -m asmopt build/fib_mpz_1s --synthesize=1 --cfg-layout=1 \
    --layout-json=/tmp/opencode/should_not_exist.layout.json
.plt
...
# exit status 0; JSON file is not created
```

`--list` also returns before processing mode flags. The command reports success while doing none of the requested work, which is a silent behavior bug and gives scripts a false success status.

**What can be done:**

- If any mode/output flag is active (`--synthesize=1`, `--rewrite`, `--synth-json`, any enabled layout/branch flag, `--layout-json`), require an explicit symbol or choose one using the same `_choose_symbol` policy used for `--viz`/`--out`, instead of falling into the listing path.
- If no target can be chosen, fail with exit status `2` and an explicit error. Keep the listing behavior only for a bare invocation that requested no mode work.

---

### 15. `rewrite_function` reports accepted success for zero patches and copies the input unchanged

**Where:** `asmopt/rewrite.py:952-1096`. The only “nothing patched” guard is `if result.regions and not plans:` (`1021-1024`), so an empty `result.regions` passes through. The function still creates a temp copy (`1039-1053`), validates and atomically replaces the destination (`1055-1096`), and returns `RewriteReport(..., True, "rewritten", (), ...)`. `asmopt/cli.py:437-443` prints `rewrite_ok=...` and `rewrite_patches=0` whenever `rw_report.accepted` is true.

**Observed:** on a symbol where synthesis accepted nothing (`__do_global_dtors_aux`, `synth_accepted=0`):

```text
$ python3 -m asmopt build/fib_mpz_1s __do_global_dtors_aux \
    --synthesize=1 --rewrite=/tmp/opencode/zero.bin
...
synth_accepted=0
synth_instructions=16->16
...
rewrite_ok=/tmp/opencode/zero.bin
rewrite_patches=0
EXIT:0
```

`/tmp/opencode/zero.bin` was created and `cmp` reported it byte-identical to the input. Thus a requested rewrite with no accepted changes yields a success exit status and a new output file that is merely a copy, rather than a no-op or rejection.

**What can be done:**

- Before writing any file, reject `not plans` with a clear reason such as `"synthesis accepted no rewrite regions"` (and similarly consider whether an explicit no-op is preferable for `result.regions` empty). Do not create the destination unless there is at least one byte change.
- In the CLI, skip calling `rewrite_function` when `synth_result.accepted`/`regions` is empty, or report an explicit `rewrite_no_change` status without printing `rewrite_ok`; return a distinct non-success code if the caller requested a rewrite. Add a regression test for the zero-accepted case.

---

### 16. Scalar bases advertised by the verifier are not implemented in `_eval_scalar`

**Where:** `asmopt/verifier.py:259-265` includes `bsf`, `bsr`, `popcnt`, `lzcnt`, `tzcnt`, `bswap`, and `xchg` in `_SCALAR_BASES` (and `_scalar_base_mnemonic` will strip suffixes for them), but `_eval_scalar` (`363-527`) has no handling for any of these mnemonics. They fall through to `_eval_insn` line `1586-1588` and raise `unmodelled instruction ...`. One-operand `mul`/`imul` are likewise not handled by the `len(ops) in (2, 3)` branch (`478-503`).

**Observed (all return `False original unsupported: unmodelled instruction ...`):**

```text
bsf %rcx,%rax       bsr %rcx,%rax       popcnt %rcx,%rax
lzcnt %rcx,%rax     tzcnt %rcx,%rax     bswap %rax
xchg %rax,%rbx      bswapl %eax         popcntq %rcx,%rax
xchgq %rax,%rbx     mul %rcx            imul %rcx
div %rcx            idiv %rcx
```

The effects table, ISA classification, and cost tables know at least some of these scalar instructions (`_IMPLICIT` in `effects.py:95-106`, `_ALU_MNEMONICS` in `classify.py:241-248`, scalar cost rows), so the verifier is the piece that silently drops them from transformation coverage. As with the suffix gap this is conservative rejection, not an unsound proof, but it blocks common integer bit-manipulation and exchange instructions.

**What can be done:**

- Implement `xchg` (including memory forms and implicit lock semantics), `bswap`, `bsf`/`bsr` (ZF behavior when source is zero, destination undefined/unchanged rules), `popcnt`, `lzcnt`, `tzcnt` with explicit flag models, and one-operand `mul`/`imul` (plus decide whether `div`/`idiv` are supported or deliberately excluded).
- Keep the declared base list synchronized with verifier support; add tests asserting each declared base either proves an identity or returns a specific documented unsupported reason, and ensure synthesis never advertises an instruction the verifier cannot compare.

---

### 17. Synthesis and layout combination is not composed; the combined-rewrite branch is unreachable

**Where:** `asmopt/cli.py:343-356` rejects `--rewrite` when both `--synthesize=1` and an active layout flag are present. `420-431` runs synthesis on `funcs[symbol]`; `504` then calls `optimize_layout(funcs[symbol], layout_opts)` on the same original function, never using `synth_result.function`. The `elif args.rewrite and args.synthesize:` branch at `518-526` is inside `if layout_active:` but cannot be reached: reaching it requires `args.rewrite and args.synthesize and layout_active`, which `_validate_modes` (`353-356`) already rejects with exit `2`.

**Observed:**

```text
$ python3 -m asmopt build/fib_mpz_1s main --synthesize=1 \
    --cfg-layout=1 --rewrite=/tmp/opencode/x.bin
asmopt: --rewrite cannot be combined with --synthesize=1 and an active
layout/branch flag; choose one rewrite source
EXIT:2
```

Without `--rewrite`, `--synthesize=1 --cfg-layout=1 --layout-json=...` prints both synthesis and layout results, but the layout plan is computed from the original function; synthesized accepted rewrites are not visible to layout’s candidate generation/verification/cost model. The comment at `518-520` claiming layout rewrite takes precedence is therefore dead code and describes an unsupported behavior.

**What can be done:**

- Either reject combining synthesis and layout explicitly (and remove the unreachable branch/comment), or implement a real pipeline: pass the synthesized function (with provenance updated for addresses) into `optimize_layout`, define how synthesized regions interact with layout rewrite validation, and add end-to-end tests for the composed path.
- Until then, document that `--synthesize=1` and layout flags are independent analyses on the original function and cannot be combined for rewriting.
