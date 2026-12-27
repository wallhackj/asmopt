"""Copy propagation, dead-move elimination and coalescing over the CFG.

Every rewrite is a query over the dependency graph:

- A **copy** is a register-to-register `mov %src,%dst` with equal operand
  widths. The copied relation is only the source's read slice: `%eax->%esi`
  establishes `%esi[31:0] == %eax[31:0]` and nothing about the upper bits.
- **Available copies** are a forward must-analysis: intersection at joins,
  empty at the entry and at blocks with no predecessors, and killed by any
  write to either parent register. Rewriting is transitive along the copy
  chain, and only touches read-only register operands and memory address
  registers. Conservative instructions kill availability and are not rewritten.
- **Descending into reads** is legality-checked: a memory index cannot become
  `%rsp`, and a variable shift count must remain `%cl`.
- **Dead moves** are removed to a fixed point: a pure copy whose written slice
  has no live bits after it, plus true self-moves (`mov %rax,%rax`, but not
  `mov %eax,%eax`, which zero-extends).
- **Coalescing** handles the case propagation cannot: when a full-64-bit copy's
  source is dead after the copy, its destination is dead inside the same block,
  and the source is untouched in between, every destination occurrence in that
  live range is renamed to the source and the copy is deleted.

Limitations are deliberately conservative: coalescing is intra-block (a
destination live past the block end refuses), and only explicit operands are
renamed. Missed copies cost speed, never correctness.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from asmopt.cfg import Block, Function
from asmopt.effects import ARITH_FLAGS, SHIFT_ROTATE, effects_of
from asmopt.live import EMPTY, LiveSet, _exit_live, _step
from asmopt.parse import Decorated, Indirect, Insn, Mem, Reg
from asmopt.regs import (GPR_PARENTS, RegSlice, name_for_slice, parent_of,
                         read_slice)

#: Instructions whose first explicit output is not the only modified operand;
#: asmopt.effects is not a full model for them, so leave them untouched.
_OPAQUE_MNEMONICS = ("xchg", "xadd", "cmpxchg")
#: String instructions touch %rsi, %rdi (and %rcx under rep) implicitly.
_STRING_MNEMONICS = frozenset({
    "movs", "movsb", "movsw", "movsl", "movsq",
    "stos", "stosb", "stosw", "stosl", "stosq",
    "lods", "lodsb", "lodsw", "lodsl", "lodsq",
    "scas", "scasb", "scasw", "scasl", "scasq",
    "cmps", "cmpsb", "cmpsw", "cmpsl", "cmpsq",
})
_STACK_MNEMONICS = frozenset({
    "push", "pushq", "pushw", "pop", "popq", "popw",
})
_HIGH_BYTE_REGS = frozenset({"ah", "bh", "ch", "dh"})
_REX_LOW_BYTE_REGS = frozenset({"spl", "bpl", "sil", "dil"})
_LEGACY_GPR_PARENTS = frozenset(
    {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp"})
_ALL_GPR = frozenset(RegSlice(parent, 0, 63) for parent in GPR_PARENTS)


def _operand_reg_names(op: object):
    if isinstance(op, Reg):
        yield op.name
    elif isinstance(op, Mem):
        if op.base:
            yield op.base
        if op.index:
            yield op.index
    elif isinstance(op, (Decorated, Indirect)):
        yield from _operand_reg_names(op.inner)


def _needs_rex(name: str) -> bool:
    if name in _HIGH_BYTE_REGS:
        return False
    try:
        rs = read_slice(name)
    except KeyError:
        return False
    if rs.parent not in GPR_PARENTS:
        return False
    if name in _REX_LOW_BYTE_REGS:
        return True
    if rs.parent not in _LEGACY_GPR_PARENTS:
        return True
    return rs.hi == 63


def _rex_conflict(insn: Insn) -> bool:
    """True if high-byte and REX-requiring registers appear together."""
    names = [name for op in insn.operands
             for name in _operand_reg_names(op)]
    return (any(name in _HIGH_BYTE_REGS for name in names)
            and any(_needs_rex(name) for name in names))


def _unmodelled(insn: Insn) -> bool:
    return (insn.mnemonic.startswith(_OPAQUE_MNEMONICS)
            or insn.mnemonic in _STRING_MNEMONICS)


def _step_safe(live: LiveSet, insn: Insn) -> LiveSet:
    """Like live._step, but conservative/opaque insns read every GPR.

    The shared oracle models a barrier as reading every flag, but only the
    registers named by its explicit operands. That is not enough for copy
    deletion or coalescing: `call` reads argument registers implicitly, and an
    unknown mnemonic may read any register. Keeping all GPR slices live before
    such an instruction is the conservative direction.
    """
    e = effects_of(insn)
    if e.conservative or _unmodelled(insn):
        return LiveSet(live.regs | _ALL_GPR,
                       live.flags | e.flags_read | ARITH_FLAGS)
    return _step(live, insn)


class _SafeLiveness:
    """CFG liveness using `_step_safe`; same interface as live.Liveness."""

    def __init__(self, func: Function, max_iterations: int = 200) -> None:
        self.func = func
        self._in: dict[int, LiveSet] = {b.addr: EMPTY for b in func.blocks}
        self._out: dict[int, LiveSet] = {b.addr: EMPTY for b in func.blocks}
        self.iterations = 0

        for _ in range(max_iterations):
            self.iterations += 1
            changed = False
            for b in reversed(func.blocks):
                out = EMPTY
                if not b.succs or b.exits or b.kind in ("ret", "indirect"):
                    out = _exit_live()
                for s in b.succs:
                    out = out.union(self._in[s])
                live = out
                for insn in reversed(b.insns):
                    live = _step_safe(live, insn)
                if out != self._out[b.addr] or live != self._in[b.addr]:
                    changed = True
                self._out[b.addr] = out
                self._in[b.addr] = live
            if not changed:
                break
        else:
            raise RuntimeError(
                f"liveness did not converge for {func.name} in {max_iterations} rounds")

    def live_out(self, block_addr: int) -> LiveSet:
        return self._out[block_addr]


@dataclass(frozen=True, slots=True)
class Copy:
    dst: str
    src: str
    lo: int
    hi: int


def _is_self_move(insn: Insn) -> bool:
    """A mov R,R that changes no bit. `mov %eax,%eax` is NOT one (zero-extends)."""
    if insn.mnemonic != "mov" or insn.prefixes or len(insn.operands) != 2:
        return False
    a, b = insn.operands
    if not (isinstance(a, Reg) and isinstance(b, Reg)) or a.name != b.name:
        return False
    try:
        parent = parent_of(a.name)
    except KeyError:
        return False
    if parent not in GPR_PARENTS:
        return False
    return read_slice(a.name).hi != 31


def _as_copy(insn: Insn) -> Copy | None:
    if insn.mnemonic != "mov" or insn.prefixes or len(insn.operands) != 2:
        return None
    src, dst = insn.operands
    if not (isinstance(src, Reg) and isinstance(dst, Reg)):
        return None
    try:
        sp, dp = parent_of(src.name), parent_of(dst.name)
    except KeyError:
        return None
    if sp not in GPR_PARENTS or dp not in GPR_PARENTS or sp == dp:
        return None
    rs, rd = read_slice(src.name), read_slice(dst.name)
    if (rs.lo, rs.hi) != (rd.lo, rd.hi):
        return None
    return Copy(dp, sp, rs.lo, rs.hi)


def _step_copies(avail: set[Copy], insn: Insn) -> set[Copy]:
    """Available copies immediately after `insn`."""
    if _is_self_move(insn):
        return avail
    if _unmodelled(insn):
        return set()
    e = effects_of(insn)
    if e.conservative:
        return set()
    written = {w.parent for w in e.writes}
    out = {c for c in avail if c.dst not in written and c.src not in written}
    c = _as_copy(insn)
    if c is not None:
        out.add(c)
    return out


def _transfer(avail: set[Copy], block: Block) -> set[Copy]:
    cur = avail
    for insn in block.insns:
        cur = _step_copies(cur, insn)
    return cur


def _preds(blocks: tuple[Block, ...]) -> dict[int, list[int]]:
    preds: dict[int, list[int]] = {b.addr: [] for b in blocks}
    for b in blocks:
        for s in b.succs:
            if s in preds:
                preds[s].append(b.addr)
    return preds


def available_copies(func: Function) -> dict[int, frozenset[Copy]]:
    """Available copies at the entry of every block (must-analysis)."""
    blocks = func.blocks
    if not blocks:
        return {}
    preds = _preds(blocks)
    entry = blocks[0].addr
    universe = frozenset(
        c for b in blocks for insn in b.insns
        if (c := _as_copy(insn)) is not None
    )
    ins = {b.addr: frozenset() if not preds[b.addr] or b.addr == entry
           else universe for b in blocks}
    outs = {b.addr: universe for b in blocks}
    while True:
        changed = False
        for b in blocks:
            if not preds[b.addr] or b.addr == entry:
                new_in: frozenset[Copy] = frozenset()
            else:
                sets = [outs[p] for p in preds[b.addr]]
                new_in = frozenset.intersection(*sets) if sets else frozenset()
            new_out = frozenset(_transfer(set(new_in), b))
            if new_in != ins[b.addr] or new_out != outs[b.addr]:
                changed = True
            ins[b.addr], outs[b.addr] = new_in, new_out
        if not changed:
            return ins


def _mapped_name(avail: set[Copy], name: str, is_index: bool) -> str | None:
    try:
        rs = read_slice(name)
    except KeyError:
        return None
    if rs.parent not in GPR_PARENTS:
        return None
    parent, lo, hi = rs.parent, rs.lo, rs.hi
    seen = {parent}
    result: str | None = None
    while True:
        cands = sorted(
            (c for c in avail
             if c.dst == parent and c.lo <= lo and hi <= c.hi),
            key=lambda c: (c.src, c.lo, c.hi))
        if not cands:
            break
        c = cands[0]
        if c.src in seen:
            break
        nn = name_for_slice(c.src, lo, hi)
        if nn is None:
            break
        if is_index and c.src == "rsp":
            break
        result = nn
        seen.add(c.src)
        parent = c.src
    return result if result and result != name else None


def _shift_count_blocked(insn: Insn, idx: int, old: str, new: str) -> bool:
    m = insn.mnemonic
    base = m[:-1] if m[:-1] in SHIFT_ROTATE else m
    return base in SHIFT_ROTATE and idx == 0 and old == "cl" and new != "cl"


def _rewrite_operand(op, avail: set[Copy], insn: Insn, idx: int,
                     writes) -> tuple[object, bool]:
    if isinstance(op, Reg):
        try:
            rs = read_slice(op.name)
        except KeyError:
            return op, False
        if any(w.overlaps(rs) for w in writes):
            return op, False
        new = _mapped_name(avail, op.name, is_index=False)
        if new is None or new == op.name:
            return op, False
        if _shift_count_blocked(insn, idx, op.name, new):
            return op, False
        return Reg(new), True
    if isinstance(op, Mem):
        base, index = op.base, op.index
        if base and (nb := _mapped_name(avail, base, is_index=False)):
            base = nb
        if index and (ni := _mapped_name(avail, index, is_index=True)):
            index = ni
        if base == op.base and index == op.index:
            return op, False
        return replace(op, base=base, index=index), True
    if isinstance(op, (Decorated, Indirect)):
        inner, changed = _rewrite_operand(op.inner, avail, insn, -1, writes)
        if not changed:
            return op, False
        return replace(op, inner=inner), True
    return op, False


def _rewrite_insn(insn: Insn, avail: set[Copy]) -> Insn:
    e = effects_of(insn)
    # push/pop compute an implicit stack address; `pop` computes a memory
    # destination's address after %rsp is incremented, so renaming `%rsp`
    # (or introducing it from a copy) would change the address.
    if (e.conservative or _unmodelled(insn)
            or insn.mnemonic in _STACK_MNEMONICS):
        return insn
    ops: list[object] = []
    changed = False
    for idx, op in enumerate(insn.operands):
        new, ch = _rewrite_operand(op, avail, insn, idx, e.writes)
        ops.append(new)
        changed |= ch
    if not changed:
        return insn
    new = replace(insn, operands=tuple(ops))
    return insn if _rex_conflict(new) else new


def _rebuild(func: Function, blocks: list[Block]) -> Function:
    blocks_t = tuple(blocks)
    preds: dict[int, list[int]] = {b.addr: [] for b in blocks_t}
    for b in blocks_t:
        for s in b.succs:
            if s in preds:
                preds[s].append(b.addr)
    return Function(func.name, func.addr, blocks_t,
                    {k: tuple(v) for k, v in preds.items()})


def _propagate(func: Function) -> Function:
    ins = available_copies(func)
    blocks: list[Block] = []
    for b in func.blocks:
        avail = set(ins.get(b.addr, frozenset()))
        out: list[Insn] = []
        for insn in b.insns:
            out.append(_rewrite_insn(insn, avail))
            avail = _step_copies(avail, insn)
        blocks.append(replace(b, insns=tuple(out)))
    return _rebuild(func, blocks)


def _dead_copy_after(after: LiveSet, insn: Insn) -> bool:
    if _as_copy(insn) is None:
        return False
    return all(not after.reg_live(w) for w in effects_of(insn).writes)


def _remove_dead_moves(func: Function) -> Function:
    cur = func
    while True:
        live = _SafeLiveness(cur)
        changed = False
        blocks: list[Block] = []
        for b in cur.blocks:
            # Walk backwards once, recording liveness after each instruction.
            # Calling live.after() per copy would make this quadratic in the
            # block length, which dominated the whole pass on real functions.
            after: list[LiveSet] = [EMPTY] * len(b.insns)
            state = live.live_out(b.addr)
            for idx in range(len(b.insns) - 1, -1, -1):
                after[idx] = state
                state = _step_safe(state, b.insns[idx])
            kept: list[Insn] = []
            for idx, insn in enumerate(b.insns):
                if _is_self_move(insn) or _dead_copy_after(after[idx], insn):
                    changed = True
                    continue
                kept.append(insn)
            blocks.append(replace(b, insns=tuple(kept)))
        cur = _rebuild(cur, blocks)
        if not changed:
            return cur


def _rename_reg(name: str, old_parent: str, new_parent: str, *,
                is_index: bool = False) -> str | None:
    try:
        rs = read_slice(name)
    except KeyError:
        return name
    if rs.parent != old_parent:
        return name
    new = name_for_slice(new_parent, rs.lo, rs.hi)
    if new is None:
        return None
    if is_index and new == "rsp":
        return None
    return new


def _rename_operand(op, old_parent: str, new_parent: str, insn: Insn,
                    idx: int) -> tuple[object, bool] | None:
    if isinstance(op, Reg):
        new = _rename_reg(op.name, old_parent, new_parent)
        if new is None:
            return None
        if new == op.name:
            return op, False
        if _shift_count_blocked(insn, idx, op.name, new):
            return None
        return Reg(new), True
    if isinstance(op, Mem):
        base, index = op.base, op.index
        if base is not None:
            new_base = _rename_reg(base, old_parent, new_parent)
            if new_base is None:
                return None
            base = new_base
        if index is not None:
            new_index = _rename_reg(index, old_parent, new_parent,
                                    is_index=True)
            if new_index is None:
                return None
            index = new_index
        if base == op.base and index == op.index:
            return op, False
        return replace(op, base=base, index=index), True
    if isinstance(op, (Decorated, Indirect)):
        inner = _rename_operand(op.inner, old_parent, new_parent, insn, -1)
        if inner is None:
            return None
        new_inner, changed = inner
        if not changed:
            return op, False
        return replace(op, inner=new_inner), True
    return op, False


def _rename_suffix(insns: tuple[Insn, ...], old_parent: str,
                   new_parent: str) -> tuple[Insn, ...] | None:
    """Rename every occurrence of `old_parent` to `new_parent`, or refuse.

    Refuses if the suffix already touches `new_parent` at all: its old value
    may be overwritten or a new value created there, and merging the two live
    values would be wrong. Also refuses if an instruction still accesses the
    old register implicitly after its explicit operands are renamed (e.g.
    `mul`'s %rax), or if renaming would break a fixed operand form.
    """
    old_slice = RegSlice(old_parent, 0, 63)
    new_slice = RegSlice(new_parent, 0, 63)
    out: list[Insn] = []
    for insn in insns:
        e = effects_of(insn)
        if e.conservative or _unmodelled(insn):
            return None
        if (any(r.overlaps(new_slice) for r in e.reads)
                or any(w.overlaps(new_slice) for w in e.writes)):
            return None
        ops: list[object] = []
        changed = False
        for idx, op in enumerate(insn.operands):
            renamed = _rename_operand(op, old_parent, new_parent, insn, idx)
            if renamed is None:
                return None
            new_op, ch = renamed
            ops.append(new_op)
            changed |= ch
        new_insn = (replace(insn, operands=tuple(ops)) if changed else insn)
        if _rex_conflict(new_insn):
            return None
        e2 = effects_of(new_insn)
        if e2.conservative:
            return None
        if (any(r.overlaps(old_slice) for r in e2.reads)
                or any(w.overlaps(old_slice) for w in e2.writes)):
            return None
        out.append(new_insn)
    return tuple(out)


def _coalesce_once(func: Function) -> Function | None:
    """Perform one legal coalescing, or return None."""
    live = _SafeLiveness(func)
    for b in func.blocks:
        live_out = live.live_out(b.addr)
        after: list[LiveSet] = [EMPTY] * len(b.insns)
        state = live_out
        for idx in range(len(b.insns) - 1, -1, -1):
            after[idx] = state
            state = _step_safe(state, b.insns[idx])
        for idx, insn in enumerate(b.insns):
            c = _as_copy(insn)
            if c is None or c.lo != 0 or c.hi != 63:
                continue
            if c.src == "rsp" or c.dst == "rsp":
                continue
            old_slice = RegSlice(c.dst, 0, 63)
            new_slice = RegSlice(c.src, 0, 63)
            if after[idx].reg_live(new_slice):
                continue
            if live_out.reg_live(old_slice):
                continue
            renamed = _rename_suffix(b.insns[idx + 1:], c.dst, c.src)
            if renamed is None:
                continue
            new_insns = b.insns[:idx] + renamed
            blocks = [
                replace(bb, insns=new_insns) if bb is b else bb
                for bb in func.blocks
            ]
            return _rebuild(func, blocks)
    return None


def copypropagate(func: Function) -> Function:
    """Return a copy-propagated, dead-move-eliminated, coalesced Function."""
    cur = _remove_dead_moves(_propagate(func))
    while True:
        nxt = _coalesce_once(cur)
        if nxt is None:
            return cur
        cur = _remove_dead_moves(_propagate(nxt))
