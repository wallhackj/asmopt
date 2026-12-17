# Instruction fusion — results

Five rules that compact 2 or 3 instructions into 1, with side conditions read
off the dependency graph. Built 2026-12-17.

## The rules and their side conditions

| rule | from → to | side condition |
|---|---|---|
| `mov+add->lea` | 2 → 1 | all arithmetic flags dead after the `add` |
| `mov+mov->mov` | 2 → 1 | intermediate register dead |
| `add+add->add` | 2 → 1 | flags dead after **both**; sum fits imm32 |
| `lea+lea->lea` | 2 → 1 | intermediate dead; **no flag condition at all** |
| `mov+shl+add->lea` | 3 → 1 | flags dead; shift count ∈ {0,1,2,3} |

The governing asymmetry: `lea` writes no flags, `add`/`shl` write all of them.
So every rule that replaces arithmetic with `lea` is legal exactly when the
flags it stops writing are already dead — a liveness query, never a syntactic
check. `lea+lea->lea` needs no flag condition, which is the clearest evidence
that modelling flags separately was worth it.

Two rule classes were deliberately **not** written, because Zen 1 makes them
pointless or harmful:

- Anything touching a CMP/TEST + Jcc pair. Zen 1 fuses those in the decoder
  already; rewriting a fusible pair into a non-fusible one loses.
- Anything expecting a latency win from deleting a register-to-register `mov`.
  Zen 1 eliminates those at rename: zero latency, no execution port. What
  fusion buys is decode bandwidth, ROB entries and code size — not latency.

## Verification

- 211 locked tests green, with more negative cases than positive ones.
- `tools/fuzz_fuse.py` builds both versions of each random sequence, runs them
  on real hardware over random register inputs, and compares live outputs. Two
  tails decide liveness: one where flags die (substitution legal) and one where
  `setb` reads CF (substitution forbidden), so each body is tested in a context
  that permits fusion and one that forbids it.
- **815 fused sequences across 8 seeds, ~204,000 input vectors, 0 mismatches.**

### The miscompilation the fuzzer found

Before the fix, this fused wrongly:

    add  $-0x1d,%rsi      -> addq $-0x34,%rsi
    add  $-0x17,%rsi
    ...
    shl  $0x0,%r8
    ...
    setb %al              <-- reads CF; results differed

`shl` was modelled as an unconditional flag writer, so CF looked dead across
`shl $0x0,%r8`. x86 guarantees a shift or rotate **by zero leaves every flag
untouched**. A claimed write that does not happen is the unsound direction: it
kills a value that is still live. A variable count in `%cl` may also be zero at
run time, so it cannot be relied on to kill flags either. Fixed and locked in
`tests/locked/test_effects_shift.py`.

## The negative result

How often the rules fire on real code:

| target | instructions | fusions | removed |
|---|---|---|---|
| `addr.c` at `-O0` | 127 | 2 | 4 (**3.15%**) |
| `addr.c` at `-O1` | 62 | 0 | 0 |
| `addr.c` at `-O2` | 80 | 0 | 0 |
| `kernels.c` at `-O0`..`-O3` | 94–116 | 0 | 0 |
| **libcrypto.so.3 (whole binary)** | **971,088** | **3** | **3 (0.000%)** |

**These five rules are already implemented by production compilers.** GCC's
peephole pass does all of them from `-O1` onward, and libcrypto's hand-written
assembly is tuned too. 3 fusions in 971,088 instructions is not a tool, it is a
rounding error.

The rules are correct — hardware says so — but correctness was never the
question for a pass with nothing to do.

### Where it could still pay

1. **Output that never saw a peephole pass.** The `-O0` row is the proof of
   concept: 3.15% of instructions removed. The live candidate for this project
   is GraalVM `native-image`, whose optimiser is already known to be weak here
   (it does not vectorise and does not optimise FFM MemorySegment). Measuring
   `tools/fuse_report.py` against a native-image binary is the cheap next test
   and needs no new code.
2. **Rules production compilers do not implement.** Anything requiring
   whole-function or cross-block liveness, which GCC's local peephole does not
   have. The graph built here already supports that; the rules do not use it
   yet — all five are intra-block.

What this round does deliver regardless: a verified dependency graph with
register-slice and per-flag liveness, which every later rewrite — fusion or
otherwise — needs as its precondition oracle.

## Cost of the lock discipline, recorded honestly

`mov %X,%D ; add %rsp,%D` could legally fuse to `lea (%rsp,%X,1),%D` — `%rsp`
is illegal as a SIB *index* but fine as a *base*, so swapping the operands is
correct. `tests/locked/test_fuse.py` locks that case to not fire, so the rule
declines instead. The lock cost one rare pattern; lifting it needs an approved
unlock. This is the protocol working, not failing.
