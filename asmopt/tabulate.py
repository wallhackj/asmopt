"""Find basic blocks that could be replaced by a precomputed table.

"Move work from dynamic to static": enumerate a block's output over its whole
input domain at build time, emit the results as data, and replace the block
with one load. The binary grows; the instructions go away.

Whether that pays is measured, not assumed (TABULATE.md). A table is faster
than the code it replaces iff the code costs more than a memory access at the
table's size, and on this machine those costs are:

    L1   <= 32 KB    1.9-3.0 cycles        L3    8 MB    13-18 cycles
    L2     512 KB    3.3-4.6 cycles        DRAM  64 MB   21-55 cycles

Consequences: cheap arithmetic is only worth tabulating into L1 (measured
1.15x), and the one operation worth tabulating from anywhere is division
(18-59 cycles; 6.7x from L1, still 1.6x from L3).

Legality is a query over the dependency graph. A block qualifies only if it is
a pure function of a small input domain -- no memory, no call, no unmodelled
instruction, one narrow live-in register, one live-out register, no live
flags. Those are exactly the facts asmopt.live already computes.
"""
from __future__ import annotations

from dataclasses import dataclass

from asmopt.effects import ARITH_FLAGS, effects_of
from asmopt.live import Liveness
from asmopt.regs import RegSlice

#: Measured cycles per element for a random-index load, by table size in
#: entries of 8 bytes. From bench/table.c; see TABULATE.md for the full sweep.
ACCESS_COST: dict[int, float] = {
    1 << 8: 1.9,          # 2 KB     L1   (measured 1.941 / 1.882)
    1 << 12: 2.0,         # 32 KB    L1   (measured 1.960 / 1.955)
    1 << 16: 4.6,         # 512 KB   L2   (measured 3.337 / 3.348)
    1 << 20: 18.0,        # 8 MB     L3   (measured 13.035 / 12.984)
    1 << 23: 55.0,        # 64 MB    DRAM (measured 21.156 / 20.902)
}
# The div arm's lookup figures in TABULATE.md run higher (2.98-55.1) than the
# cheap and mul arms at the same sizes. That is not the load: t_lookup is the
# same code in all three. It is the one-time t_fill, which for f_div is
# expensive and is amortised over 6 iterations instead of 48. So the division
# table wins are UNDERSTATED, and these entries take the cheap/mul figures.

#: Rough per-instruction cycle costs. Only the ordering matters here: the
#: decision is "is this block dominated by something slower than a load", and
#: on Zen 1 division is the only common integer operation that is.
_COST: dict[str, float] = {
    "div": 25.0, "idiv": 25.0,
    "mul": 3.0, "imul": 3.0,
    "popcnt": 1.0, "lzcnt": 1.0, "tzcnt": 1.0, "bsf": 3.0, "bsr": 3.0,
}
_DEFAULT_COST = 0.6       # a dispatched ALU op on a 4-wide-retire core

#: Widest input domain worth enumerating at build time.
MAX_ENTRIES = 1 << 16
#: Most live outputs a single table row may carry.
MAX_OUTPUTS = 2


@dataclass(frozen=True, slots=True)
class Tabulatable:
    block_addr: int
    input_reg: RegSlice
    outputs: tuple[RegSlice, ...]
    entries: int
    cost: float

    @property
    def table_bytes(self) -> int:
        # One 8-byte slot per live output per domain point. `div` leaves both
        # the quotient in RAX and the remainder in RDX, and the System V exit
        # model counts both as live, so a one-slot table cannot replace it.
        return self.entries * 8 * len(self.outputs)


def block_cost(insns) -> float:
    """Estimated cycles for one pass through these instructions."""
    total = 0.0
    for insn in insns:
        base = insn.mnemonic
        for suffix in ("b", "w", "l", "q"):
            if base.endswith(suffix) and base[:-1] in _COST:
                base = base[:-1]
                break
        total += _COST.get(base, _DEFAULT_COST)
    return total


def table_pays(cost: float, entries: int) -> bool:
    """Is a table of `entries` cheaper than re-running `cost` cycles of code?"""
    size = min((s for s in ACCESS_COST if s >= entries), default=None)
    if size is None:
        return False
    return cost > ACCESS_COST[size]


def _domain(slice_: RegSlice) -> int | None:
    width = slice_.hi - slice_.lo + 1
    if width > 16:
        return None
    return 1 << width


def find_tabulatable(func, live: Liveness) -> tuple[Tabulatable, ...]:
    out: list[Tabulatable] = []
    for block in func.blocks:
        body = [i for i in block.insns if i.mnemonic not in
                ("ret", "retq", "jmp", "jmpq") and not i.mnemonic.startswith("j")]
        if not body:
            continue

        effects = [effects_of(i) for i in body]
        if any(e.conservative or e.reads_memory or e.writes_memory
               for e in effects):
            continue

        live_in = live.live_in(block.addr)
        # Registers this block reads before defining: its inputs.
        written: set[RegSlice] = set()
        inputs: set[RegSlice] = set()
        for insn, e in zip(body, effects):
            for r in e.reads:
                if not any(w.covers(r) for w in written):
                    inputs.add(r)
            written |= e.writes
        if len(inputs) != 1:
            continue
        input_reg = next(iter(inputs))
        entries = _domain(input_reg)
        if entries is None or entries > MAX_ENTRIES:
            continue

        # Flags must be dead at the end: a table cannot reproduce them.
        after = live.live_out(block.addr)
        if after.any_flag_live(ARITH_FLAGS):
            continue

        outputs = tuple(sorted(
            (w for w in written if after.reg_live(w)),
            key=lambda s: (s.parent, s.lo)))
        if not outputs or len(outputs) > MAX_OUTPUTS:
            continue

        cost = block_cost(body)
        # Cost is charged against the table's real footprint, so a two-output
        # row is judged at twice the size.
        if not table_pays(cost, entries * len(outputs)):
            continue
        out.append(Tabulatable(block.addr, input_reg, outputs, entries, cost))
    return tuple(out)
