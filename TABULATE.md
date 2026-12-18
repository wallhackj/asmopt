# Form 2: trading instructions for a precomputed table

"Move work from dynamic to static" — enumerate a computation over its whole
input domain at build time, emit the results as data, replace the code with one
load. Measured 2026-12-18 on AMD Ryzen 7 PRO 1700 (Zen 1), core 7, min
estimator, both arms checksum-verified before timing (`bench/table.c`).

## The measured rule

**A table pays iff the computation it replaces costs more than a memory access
at the table's size.** Cycles per element, random index:

| replaced computation | ≤32 KB (L1) | 512 KB (L2) | 8 MB (L3) | 64 MB (DRAM) |
|---|---|---|---|---|
| cheap, 2.2c (`v*3+1`) | **1.15x faster** | 1.47x slower | 5.68x slower | 8.29x slower |
| multiply, 2.8c | **1.45x faster** | 1.18x slower | 4.51x slower | 6.30x slower |
| **division, 18–59c** | **6.7x faster** | **4.9x faster** | **1.6x faster** | 1.08x faster |

Access cost by level, from the same runs: L1 ≈ 1.9–2.0c, L2 ≈ 3.3c, L3 ≈ 13.0c,
DRAM ≈ 21.2c.

So cheap arithmetic is worth tabulating only into L1, and **division is the one
common integer operation worth tabulating from anywhere**.

I predicted before measuring that tables would lose on this machine, because
Zen 1 measured IPC 4.40 on k2 and every earlier negative result here pointed at
memory as the bottleneck. That was right for cheap arithmetic and **wrong for
division by a factor of 6.7**.

Two caveats, both stated rather than buried:

- In the `div` rows the compute arm slows from 18.3c to 59.4c as the table
  grows, because the divisor `v|1` grows with the mask. Each *row* is a valid
  same-mask comparison; the trend across rows mixes two effects.
- The `div` arm's *lookup* figures (2.98–55.1c) run above the cheap and mul
  arms at the same sizes even though `t_lookup` is identical code. That is the
  one-time `t_fill`, which for `f_div` is expensive and is amortised over 6
  iterations instead of 48. The division wins are therefore **understated**.

## Applying it at the assembly level: 0 of 16,478 blocks

`asmopt/tabulate.py` asks the dependency graph which blocks are a pure function
of a small input domain: no memory access, no call, no unmodelled instruction,
one narrow live-in register slice, at most two live-out registers, no live
flags. It works — on hand-written cases it accepts a byte-wide division block
(256 entries, 2 outputs, 26.8c, a 4 KB table) and a byte-wide arithmetic block
(256 entries, 3.6c, 2 KB), and rejects anything that touches memory.

**On real code it finds nothing: 0 tabulatable blocks across 16,478 blocks in
all 21 omni-lang binaries.**

The reason is structural, and it is the same one that closed the three previous
asmopt levers. A compiler keeps values in registers across block boundaries and
interleaves arithmetic with the loads that feed it, so a basic block that is a
closed pure function of one narrow argument does not survive to the assembly.
The *function* may well be pure; the *block* never is.

## Where form 2 should actually live

In `omnic`, not in asmopt. The compiler knows what the language already tells
it and assembly has thrown away: that a function is pure, and that its argument
is a narrow type. The measured rule above is what such a pass needs as its
cost model, and it transfers unchanged:

- tabulate a pure function of a type with ≤2^16 inhabitants;
- only if its body costs more than the access at the resulting table size —
  which for anything cheaper than a division means the table must fit in L1.

omni already has `comptime`; a `comptime` table for a pure function over a
narrow domain is the natural form, and it needs no assembly-level analysis at
all.

## Known defect in this module's locked tests

`tests/locked/test_tabulate.py` locks this sequence as tabulatable with 256
entries:

    movzbl %al,%eax
    mov    $0x7,%ecx
    div    %rcx

**The test is wrong and the detector is right to reject it.** `div %rcx`
divides RDX:RAX by RCX, so the block reads RDX as well as %al — two inputs, not
one — and tabulating it on %al alone would be a miscompilation. The sequence
needs `xor %edx,%edx` before the division, after which the detector accepts it
(256 entries, 2 outputs, 26.8c, 4 KB).

Fixing a locked test needs approval, so the suite currently carries two
failures from this one bad example rather than a silent `--force`.
