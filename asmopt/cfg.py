"""Split parsed disassembly into functions and basic blocks.

Conventions fixed here (and locked by tests/locked/test_cfg.py):

- A conditional branch's successors are (taken_target, fallthrough), in that
  order. Downstream code relies on succs[0] being the taken edge.
- A `call` does NOT end a block. DESIGN.md §3 excludes calls from schedulable
  regions, so the callee is recorded in Block.calls and region selection
  refuses; splitting on calls would just produce blocks nothing can use.
- A branch leaving the function (real x86 practice: bn_mul_mont tail-dispatches
  by operand size) is recorded in Block.exits. It is never faked into an
  in-function successor and never dropped.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from asmopt.parse import Indirect, Insn, Label, Target

#: Conditional jumps. objdump spells them without a size suffix.
CONDITIONAL = {
    "ja", "jae", "jb", "jbe", "jc", "je", "jg", "jge", "jl", "jle", "jna",
    "jnae", "jnb", "jnbe", "jnc", "jne", "jng", "jnge", "jnl", "jnle", "jno",
    "jnp", "jns", "jnz", "jo", "jp", "jpe", "jpo", "js", "jz",
    "loop", "loope", "loopne", "loopz", "loopnz", "jrcxz", "jecxz",
}
UNCONDITIONAL = {"jmp", "jmpq"}
RETURNING = {"ret", "retq", "iret", "iretq", "hlt", "ud2", "ud0", "ud1"}
CALLING = {"call", "callq"}


def _terminator_kind(insn: Insn) -> str | None:
    """Kind of control transfer this instruction performs, or None."""
    m = insn.mnemonic
    if m in RETURNING:
        return "ret"
    if m in CONDITIONAL or m in UNCONDITIONAL:
        if any(isinstance(o, Indirect) for o in insn.operands):
            return "indirect"
        return "cond" if m in CONDITIONAL else "jmp"
    return None


@dataclass(slots=True)
class Block:
    addr: int
    insns: tuple[Insn, ...]
    kind: str                              # fallthrough | jmp | cond | ret | indirect
    succs: tuple[int, ...] = ()            # in-function successor block addresses
    exits: tuple[Target, ...] = ()         # control leaving this function
    calls: tuple[Target, ...] = ()         # callees (region selection refuses these)


@dataclass(slots=True)
class Function:
    name: str
    addr: int
    blocks: tuple[Block, ...]
    _preds: dict[int, tuple[int, ...]] = field(default_factory=dict)
    _index: dict[int, Block] = field(default_factory=dict)

    def block_at(self, addr: int) -> Block | None:
        # Built on first use, not at construction: sweeping a whole binary
        # builds 13,231 functions and looks up blocks in almost none of them.
        # Eager indexing measured 37% slower end-to-end for that workload.
        if not self._index:
            self._index = {b.addr: b for b in self.blocks}
        return self._index.get(addr)

    def preds(self, addr: int) -> tuple[int, ...]:
        return self._preds.get(addr, ())

    def back_edges(self) -> tuple[tuple[int, int], ...]:
        """Edges that jump backwards in address order.

        v0 heuristic, deliberately not a dominator-based definition: for the
        single-entry counted loops this project schedules, a backwards edge and
        a true back edge coincide. Irreducible control flow would need the real
        thing, and region selection refuses such regions anyway.
        """
        return tuple(
            (b.addr, s) for b in self.blocks for s in b.succs if s <= b.addr
        )


def _split_into_functions(nodes) -> list[tuple[Label, list[Insn]]]:
    out: list[tuple[Label, list[Insn]]] = []
    for n in nodes:
        if isinstance(n, Label):
            out.append((n, []))
        elif isinstance(n, Insn) and out:
            out[-1][1].append(n)
    return out


def _leaders(insns: list[Insn], lo: int, hi: int) -> set[int]:
    """Addresses that must start a block."""
    leaders = {insns[0].addr}
    for idx, insn in enumerate(insns):
        kind = _terminator_kind(insn)
        if kind is None:
            continue
        if idx + 1 < len(insns):
            leaders.add(insns[idx + 1].addr)        # after any control transfer
        for o in insn.operands:
            if isinstance(o, Target) and lo <= o.addr <= hi:
                leaders.add(o.addr)                 # branch target inside us
    return leaders


def _build_function(label: Label, insns: list[Insn]) -> Function:
    lo, hi = insns[0].addr, insns[-1].addr
    leaders = _leaders(insns, lo, hi)
    addr_set = {i.addr for i in insns}

    groups: list[list[Insn]] = []
    for insn in insns:
        if insn.addr in leaders and (not groups or groups[-1]):
            groups.append([])
        groups[-1].append(insn)

    blocks: list[Block] = []
    for gi, group in enumerate(groups):
        last = group[-1]
        kind = _terminator_kind(last) or "fallthrough"
        succs: list[int] = []
        exits: list[Target] = []

        if kind in ("cond", "jmp"):
            for o in last.operands:
                if isinstance(o, Target):
                    (succs if o.addr in addr_set else exits).append(
                        o.addr if o.addr in addr_set else o
                    )
        if kind in ("cond", "fallthrough") and gi + 1 < len(groups):
            succs.append(groups[gi + 1][0].addr)

        calls = tuple(
            o
            for i in group
            if i.mnemonic in CALLING
            for o in i.operands
            if isinstance(o, Target)
        )
        blocks.append(
            Block(group[0].addr, tuple(group), kind, tuple(succs), tuple(exits), calls)
        )

    preds: dict[int, list[int]] = {b.addr: [] for b in blocks}
    for b in blocks:
        for s in b.succs:
            preds[s].append(b.addr)
    return Function(
        label.name, label.addr, tuple(blocks),
        {k: tuple(v) for k, v in preds.items()},
    )


def build_function_list(nodes) -> list[Function]:
    """Lossless primitive: one Function per label that owns instructions.

    Use this, not build_functions, when every instruction must be accounted
    for. Real binaries contain duplicate symbol names -- 80 of them in
    libcrypto.so.3, static functions of the same name from different
    translation units -- and a name-keyed mapping silently drops all but the
    last. That cost 22,381 of libcrypto's 971,088 instructions before this
    split existed.
    """
    return [
        _build_function(label, insns)
        for label, insns in _split_into_functions(nodes)
        if insns
    ]


def build_functions(nodes) -> dict[str, Function]:
    """Functions keyed by symbol name, for `--region <symbol>` lookup.

    When a name is not unique, EVERY function carrying it is keyed as
    `name@hexaddr` instead, so no entry is overwritten and an ambiguous lookup
    fails loudly rather than returning an arbitrary one of them.
    """
    funcs = build_function_list(nodes)
    counts = Counter(f.name for f in funcs)
    return {
        (f.name if counts[f.name] == 1 else f"{f.name}@{f.addr:x}"): f
        for f in funcs
    }
