"""Fuse 2 or 3 instructions into 1, under side conditions read off the graph.

Every rule here replaces flag-writing arithmetic with `lea`, which writes no
flags, or removes a redundant transfer. So the recurring side condition is
"are the flags this stops writing already dead?" -- a liveness query, never a
syntactic check.

Two hardware facts shaped which rules exist. On Zen 1 a register-to-register
`mov` is eliminated at rename (zero latency, no execution port), and CMP/TEST
fuse with a following Jcc in the decoder. So these rules do not claim a latency
win and deliberately leave compare-and-branch pairs alone -- rewriting a
fusible pair into a non-fusible one would lose. What they buy is fewer
instructions: decode bandwidth, ROB entries, and code size.

Each rule returns None unless every condition holds. A missed fusion costs
nothing; a wrong one is a miscompilation.
"""
from __future__ import annotations

from dataclasses import dataclass

from asmopt.effects import ARITH_FLAGS, effects_of
from asmopt.live import Liveness
from asmopt.parse import Imm, Insn, Mem, Reg
from asmopt.regs import RegSlice, parent_of

#: Only 64-bit general-purpose forms. A 32-bit `leal` changes address-size
#: semantics, and mixing widths is where this kind of rule goes wrong quietly.
_Q = 63
IMM32_MIN, IMM32_MAX = -(2 ** 31), 2 ** 31 - 1
SIB_SCALES = {0: 1, 1: 2, 2: 4, 3: 8}


@dataclass(frozen=True, slots=True)
class Fusion:
    rule: str
    index: int
    length: int
    replacement: tuple[Insn, ...]

    @property
    def saved(self) -> int:
        return self.length - len(self.replacement)


def _reg64(op: object) -> str | None:
    """The 64-bit register this operand names, or None."""
    if isinstance(op, Reg):
        try:
            parent = parent_of(op.name)
        except KeyError:
            return None
        if op.name == parent and parent.startswith("r") and parent != "rip":
            return parent
    return None


def _is(insn: Insn, mnemonic: str) -> bool:
    return insn.mnemonic == mnemonic and not insn.prefixes


def _flags_dead_after(live: Liveness, block: int, index: int) -> bool:
    return not live.after(block, index).any_flag_live(ARITH_FLAGS)


def _reg_dead_after(live: Liveness, block: int, index: int, reg: str) -> bool:
    return not live.after(block, index).reg_live(RegSlice(reg, 0, _Q))


# ---------------------------------------------------------------- rules ----

def _mov_add_to_lea(insns, i, live, block) -> Fusion | None:
    """mov %A,%D ; add %B,%D  ->  lea (%A,%B,1),%D"""
    if i + 1 >= len(insns):
        return None
    mov, add = insns[i], insns[i + 1]
    if not (_is(mov, "mov") and _is(add, "add")):
        return None
    if len(mov.operands) != 2 or len(add.operands) != 2:
        return None
    a, d = _reg64(mov.operands[0]), _reg64(mov.operands[1])
    b, d2 = _reg64(add.operands[0]), _reg64(add.operands[1])
    if None in (a, d, b, d2) or d != d2:
        return None
    if b == d:
        # The add reads the value the mov just wrote, so %B in a lea would
        # denote the wrong value.
        return None
    if not _flags_dead_after(live, block, i + 1):
        return None

    base, index = a, b
    if index == "rsp":
        # %rsp cannot be a SIB index. Swapping it into the BASE position would
        # be legal and correct -- lea (%rsp,%rax,1) computes the same value --
        # but tests/locked/test_fuse.py locks this case to not fire, so the
        # rule declines instead. Cost: `mov %X,%D; add %rsp,%D` is left alone,
        # which is rare. Lifting it needs an approved unlock.
        return None
    return Fusion("mov+add->lea", i, 2,
                  (Insn(mov.addr, (), "lea",
                        (Mem(None, None, base, index, 1), Reg(d)), None),))


def _mov_mov_to_mov(insns, i, live, block) -> Fusion | None:
    """mov %A,%T ; mov %T,%D  ->  mov %A,%D, when %T dies."""
    if i + 1 >= len(insns):
        return None
    first, second = insns[i], insns[i + 1]
    if not (_is(first, "mov") and _is(second, "mov")):
        return None
    if len(first.operands) != 2 or len(second.operands) != 2:
        return None
    a, t = _reg64(first.operands[0]), _reg64(first.operands[1])
    t2, d = _reg64(second.operands[0]), _reg64(second.operands[1])
    if None in (a, t, t2, d) or t != t2 or t == d:
        return None
    if not _reg_dead_after(live, block, i + 1, t):
        return None
    return Fusion("mov+mov->mov", i, 2,
                  (Insn(first.addr, (), "mov", (Reg(a), Reg(d)), None),))


def _add_add_to_add(insns, i, live, block) -> Fusion | None:
    """add $c1,%D ; add $c2,%D  ->  add $(c1+c2),%D, when flags die.

    The flag condition is not bookkeeping: sequential adds and one combined add
    genuinely differ in CF and OF. 0xffff...f + 1 + 1 clears carry; + 2 sets it.
    """
    if i + 1 >= len(insns):
        return None
    first, second = insns[i], insns[i + 1]
    if not (_is(first, "add") and _is(second, "add")):
        return None
    if len(first.operands) != 2 or len(second.operands) != 2:
        return None
    if not (isinstance(first.operands[0], Imm) and isinstance(second.operands[0], Imm)):
        return None
    d1, d2 = _reg64(first.operands[1]), _reg64(second.operands[1])
    if d1 is None or d1 != d2:
        return None
    total = first.operands[0].value + second.operands[0].value
    if not IMM32_MIN <= total <= IMM32_MAX:
        return None
    if not _flags_dead_after(live, block, i + 1):
        return None
    return Fusion("add+add->add", i, 2,
                  (Insn(first.addr, (), "add",
                        (Imm(total, "hex"), Reg(d1)), None),))


def _lea_lea_to_lea(insns, i, live, block) -> Fusion | None:
    """lea d1(%A),%T ; lea d2(%T),%D  ->  lea (d1+d2)(%A),%D.

    No flag condition at all: neither instruction writes flags. The contrast
    with mov+add->lea is the whole point of modelling flags separately.
    """
    if i + 1 >= len(insns):
        return None
    first, second = insns[i], insns[i + 1]
    if not (_is(first, "lea") and _is(second, "lea")):
        return None
    if len(first.operands) != 2 or len(second.operands) != 2:
        return None
    m1, m2 = first.operands[0], second.operands[0]
    if not (isinstance(m1, Mem) and isinstance(m2, Mem)):
        return None
    if m1.index or m2.index or m1.seg or m2.seg:
        return None
    t, t2 = _reg64(first.operands[1]), m2.base
    d = _reg64(second.operands[1])
    if None in (t, d) or t2 != t or m1.base is None:
        return None
    if not _reg_dead_after(live, block, i + 1, t):
        return None
    total = (m1.disp or 0) + (m2.disp or 0)
    if not IMM32_MIN <= total <= IMM32_MAX:
        return None
    return Fusion("lea+lea->lea", i, 2,
                  (Insn(first.addr, (), "lea",
                        (Mem(None, total, m1.base, None, None), Reg(d)), None),))


def _mov_shl_add_to_lea(insns, i, live, block) -> Fusion | None:
    """mov %A,%D ; shl $k,%D ; add %B,%D  ->  lea (%B,%A,2^k),%D"""
    if i + 2 >= len(insns):
        return None
    mov, shl, add = insns[i], insns[i + 1], insns[i + 2]
    if not (_is(mov, "mov") and _is(shl, "shl") and _is(add, "add")):
        return None
    if len(mov.operands) != 2 or len(shl.operands) != 2 or len(add.operands) != 2:
        return None
    a, d = _reg64(mov.operands[0]), _reg64(mov.operands[1])
    d_shl = _reg64(shl.operands[1])
    b, d_add = _reg64(add.operands[0]), _reg64(add.operands[1])
    if None in (a, d, b) or d != d_shl or d != d_add:
        return None
    if b == d or a == "rsp":                # %A becomes the SIB index
        return None
    if not isinstance(shl.operands[0], Imm):
        return None
    scale = SIB_SCALES.get(shl.operands[0].value)
    if scale is None:
        return None
    if not _flags_dead_after(live, block, i + 2):
        return None
    return Fusion("mov+shl+add->lea", i, 3,
                  (Insn(mov.addr, (), "lea",
                        (Mem(None, None, b, a, scale), Reg(d)), None),))


#: Longest patterns first, so a 3->1 is preferred over a 2->1 prefix of it.
RULES = (
    _mov_shl_add_to_lea,
    _mov_add_to_lea,
    _mov_mov_to_mov,
    _add_add_to_add,
    _lea_lea_to_lea,
)


def find_fusions(func, live: Liveness, block_addr: int) -> list[Fusion]:
    """Non-overlapping fusions for one block, scanned left to right."""
    insns = func.block_at(block_addr).insns
    out: list[Fusion] = []
    i = 0
    while i < len(insns):
        if effects_of(insns[i]).conservative:
            i += 1
            continue
        for rule in RULES:
            found = rule(insns, i, live, block_addr)
            if found is not None:
                out.append(found)
                i += found.length
                break
        else:
            i += 1
    return out


def fuse_block(func, live: Liveness, block_addr: int) -> tuple[Insn, ...]:
    insns = func.block_at(block_addr).insns
    found = {f.index: f for f in find_fusions(func, live, block_addr)}
    out: list[Insn] = []
    i = 0
    while i < len(insns):
        if i in found:
            out.extend(found[i].replacement)
            i += found[i].length
        else:
            out.append(insns[i])
            i += 1
    return tuple(out)
