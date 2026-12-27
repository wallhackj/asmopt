# CFG layout (CBLO) and branch-distance (BDEO) optimization

Two engines extend asmopt without introducing a compiler IR, probabilities or
PGO data:

* **CBLO** (`asmopt/layout.py`) reorders whole basic blocks of a function,
  removes fall-through/redundant jumps, chains jump-only blocks, inverts
  conditionals, merges pairs where legal, and optionally duplicates small
  return-suffix blocks when the global static cost says it pays off.
* **BDEO** (`asmopt/branch.py`, driven by `layout.py`) computes exact final
  instruction addresses and iteratively relaxes direct `rel32` branches to
  `rel8` where the signed displacement fits.

Both operate on the native x86-64 instructions, blocks, addresses and targets
that `parse.py`/`cfg.py` already produce and that the existing verifier,
`cost.py` and `isa.py` gates already constrain.

## Flow

```
objdump -d ─▶ parse.py ─▶ cfg.py (blocks, CFG)
                              │
                              ▼
                   layout.py candidate orders
        original, greedy trace, RPO, loop, bounded permutations,
        iterative local moves (--max-layout-candidates / iterations / moves)
                              │
                              ▼
              lower order to physical instructions
        jump removal/forwarding/chaining, conditional inversion,
        fall-through repair, merge, optional tail duplication
                              │
                              ▼
           branch.py iterative relocation + relaxation
        start near (rel32); monotonically shorten jcc/jmp to rel8 when
        target-displacement fits [-128,127]; calls stay rel32
                              │
                              ▼
     materialize exact addresses/bytes, remap RIP-relative targets
                              │
                              ▼
   structural equivalence proof + ISA gate + static cost gate
        (known CPU profile, strict acceptance policy)
                              │
                              ▼
   best accepted candidate (or explicit rejection report)
                              │
                              ▼
   rewrite.py fixed-span ELF copy + re-disassembly validation
```

## CBLO details

* The function entry block stays first. Protected blocks
  (`protected_blocks`) may not move; an indirect transfer inside the function
  is unsupported and reported (`indirect control transfer inside function`)
  rather than guessed. Direct targets that land inside the function but not on
  a block start are rejected.
* Candidate search is global and bounded:
  * small functions (up to four blocks) enumerate all entry-pinned
    permutations within the candidate budget;
  * larger functions seed greedy trace, RPO and loop orders, then run local
    block moves until `--max-layout-iterations` or `--max-block-moves` is
    exhausted;
  * exhaustion is reported (`budget_exhausted`) instead of claiming a complete
    search.
* Lowering supports:
  * fall-through preservation and removal of jumps whose target is physically
    next;
  * jump-to-jump forwarding/chaining (`shortcuts`);
  * conditional inversion only when the complementary condition is proved
    equivalent: both conditions are evaluated exhaustively over all 32
    combinations of CF/ZF/SF/OF/PF;
  * synthetic jumps/trampolines when a fall-through must be repaired, and
    zero-length emitted blocks merged into their successor;
  * tail duplication restricted to straight-line blocks ending in `ret` with
    no calls, branches, indirect or target operands. The duplicate is inserted
    immediately after its predecessor, aliases the original target in the
    proof mapping, and its non-return body cost is charged to the model.
* Internal RIP-relative references are remapped whenever their target is a
  moved block or instruction; an unmapped interior target is rejected. Calls
  are preserved with their target and operand form checked.
* With `enable_layout=False` (BDEO-only), layout transforms are gated off:
  original block order is kept and no jump removal, inversion, fall-through
  insertion or tail duplication is performed.

## BDEO details

* Branch encodings are exact: `jmp rel8` (`EB cb`), `jcc rel8` (`7x cb`),
  `jmp rel32` (`E9 cd`), `jcc rel32` (`0F 8x cd`), and calls stay `rel32`.
* The assignment starts with every relaxable branch near (`rel32`) and each
  pass shortens eligible branches whose final displacement fits `[-128,127]`.
  Sizes only decrease, so relaxation is monotone and deterministic; it stops
  when a pass changes nothing or raises a bounded-iteration error. The final
  addresses, sizes and displacement bytes are re-verified against the emitted
  bytes.
* The `-128`/`+127` boundaries and one-byte-over cases are exact, including
  forward and backward branches and interacting branches where shortening one
  brings another into range.
* Calls have no `rel8` form; `loop`/`jrcxz` short-only forms, indirect
  branches/calls and prefixed branches are unsupported and rejected with a
  reason. When branch relaxation is disabled, an originally short branch that
  would no longer fit after layout is rejected
  (`branch_relaxation_disabled`) instead of silently widening.

## Proof and acceptance gates

Every materialized candidate must pass all of these before it can be accepted:

1. **Structural equivalence (`verification.status == "proved"`).** Every
   original non-control instruction is preserved (prefixes, mnemonic and
   normalized operands; RIP operands must resolve to the same absolute target,
   with internal targets mapped through the layout), both outcomes of every
   conditional are matched against the physical layout, and all CFG paths,
   calls, returns and exits are preserved. Candidates whose proof fails are
   rejected as `unproven_semantics`.
2. **ISA validity.** Every emitted instruction must be permitted by the
   configured ISA config; missing features reject as `isa_invalid`.
3. **Protected constraints.** Protected blocks may not move
   (`protected_block_moved`); `--max-function-size` bounds candidate code size
   (`function_size_limit`).
4. **Known cost.** An unknown CPU profile, unknown branch cost or unmodelled
   duplicate body yields `unknown_cost`; no oracle is invented.
5. **Strict objective.**
   * `--objective=performance` accepts only `C_candidate < C_original`
     (`strictly_lower_cost`). Equal or higher cost is rejected
     (`not_strictly_lower_cost` / `higher_cost`). If only branch encoding
     shrinks, the result is explicitly `size_only` and performance rejects it.
   * `--objective=size` accepts only strictly smaller encoded size and rejects
     any modeled cycle regression (`performance_regression`); accepted reasons
     are `strictly_smaller_size` or `size_and_cost_improved`.
   * The budget, ISA and equivalence rejections happen before the cost oracle.

### Static cost model (no invented probabilities)

The layout model is deliberately static and profile-free. Data-processing body
instructions cancel between original and candidate; the model charges:

* each direct `jmp`/`jcc` with the CPU profile row from `cost.py`, plus one
  structural redirect unit per branch (each block considered once, never a
  guessed edge probability);
* duplicated non-return body instructions by their modeled cycles.

Decode/fetch/front-end estimates are computed and reported separately, and are
not used to turn a shorter branch encoding alone into a claimed cycle
improvement. The model's confidence is reported as
`static_unweighted_no_profile`.

## Report metrics

CLI output prints `layout_*` lines and `--layout-json=PATH` writes the full
report including:

* original/new block order, moves, removed jumps, new branches, conditional
  inversions, redundant branches removed, fall-through counts, shortcuts,
  merged/duplicated/synthetic blocks;
* branch metrics: original/candidate/final size and span size, original
  `rel32`/`rel8` counts, conversions `rel32→rel8`, remaining `rel32`, call
  `rel32` counts, branch byte savings/additions and removal/shortening split,
  relaxation iterations;
* cost before/after and deltas for cycles, branch issue/redirect/duplicate
  body, front-end/decode/fetch and bytes; model confidence; verification and
  ISA status/features and transformation list;
* rejection reason tallies and (with `--rewrite`) rewrite acceptance/reason,
  span addresses/sizes, padding, validation markers and rejected cases.

## ELF rewriting (`rewrite_layout_function`)

Layout rewriting uses a separate function-span path; the same-length
in-place synthesis path is unchanged. It never writes the source:

* requires an accepted, proved layout result and an ELF64 little-endian
  executable/loadable span with raw `objdump` bytes for every original
  instruction; instructions must be contiguous within the span;
* writes the candidate at its original virtual address and pads the remaining
  span with `0x90`, preserving the original function span length, entry
  address, ELF headers/metadata and every byte outside the span;
* refuses a destination path equal to the source, a candidate larger than the
  original span, and results that do not match the source disassembly;
* conservative safety checks reject: relocations overlapping the span or
  pointing into the interior, unwind (`FDE`) overlap and debug/exception
  sections, interior/overlapping defined symbols, other functions overlapping
  the span, external branches or RIP-relative references into the interior,
  absolute 4/8-byte data pointers into the interior, and indirect/unsupported
  references. Unsupported cases fail closed with an explicit reason;
* writes a temporary file, re-disassembles and rebuilds the CFG, validates
  instruction boundaries, block destinations and external target sets, checks
  ELF metadata and outside-span bytes and that the source did not change, then
  atomically replaces only the separate destination.

A static executable without unwind/relocation metadata and without references
to moved interior blocks rewrites cleanly and runs; typical C binaries with
`.eh_frame` or shared-library relocations are conservatively rejected until
their metadata can be updated.

## CLI

All existing behavior is unchanged when no layout flag is given. New flags:

```
--cfg-layout[=0|1]           enable CBLO
--branch-distance[=0|1]      enable BDEO branch shortening
--branch-relaxation[=0|1]    enable iterative rel32/rel8 relaxation
--max-layout-candidates=N    candidate evaluation budget (default 64)
--max-layout-iterations=N    local-search iteration budget (default 8)
--max-block-moves=N          local-search block-move budget (default 64)
--max-function-size=N        candidate size limit in bytes (0 = unlimited)
--target-cpu=CPU             layout microarchitecture (overrides --cpu)
--objective=performance|size strict acceptance objective
--layout-json=PATH           write full layout/branch report JSON
```

Example:

```
python3 -m asmopt build/prog win --cfg-layout=1 --target-cpu=skylake \
    --objective=performance --max-layout-candidates=100 \
    --layout-json=layout.json --rewrite=build/prog.opt
```

`--rewrite` with layout flags invokes the layout rewrite path; with synthesis
only it keeps the existing same-length patch path. Layout rewrite never
modifies the original executable.

## Coverage and limitations

Tests cover the required CBLO matrix (fall-through, jump removal, conditional
inversion, multiple predecessors/successors, loops/nested loops, jump-only
chaining, indirect rejection/protected blocks, tail duplication cost, global
tradeoffs, RIP remapping, BDEO-only mode, strict acceptance, budgets), the
BDEO matrix (JMP/Jcc shortening, ±127/-128 boundaries, one-byte over,
interacting/iterative relaxation, invalidation/disabled relaxation, layout
enabling several shorts, worse moves, RIP/calls/unsupported forms), and ELF
rewrite safety/CLI tests.

Limitations and explicit blockers:

* Equivalence is a structural native-body proof, not a general SMT prover;
  transformations the proof cannot establish are rejected (`unproven_semantics`).
* Layout rewriting uses a fixed original span and therefore rejects candidates
  larger than the original function (for example tail-duplication growth),
  even if layout analysis can model larger functions.
* Indirect transfers/jump tables inside the function, `.eh_frame`/unwind or
  debug metadata, relocations and interior symbols/data pointers block
  rewriting; they are reported rather than patched.
* No PGO or invented edge probabilities; performance claims are limited to the
  explicit static model and are not measured cycle counts. This host has no
  AVX-512 execution and no custom cycle counters, so ISA-512 paths are checked
  statically only.
