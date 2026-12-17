"""Backward liveness over a function's CFG: the side-condition oracle.

A rule may only destroy a value that is already dead, so every rule's
soundness reduces to a query here. Two properties make this safe rather than
merely plausible:

- **A write kills a live slice only if it COVERS it.** Writing %ax leaves bits
  63:16 of %rax live. Treating a partial write as a full kill would report a
  live value as dead, which licenses deleting it.
- **Unknown effects keep everything live.** A conservative instruction
  (`asmopt.effects`) is modelled as reading every flag, so nothing can be
  assumed dead across a call or an unmodelled mnemonic.

Memory is not tracked: it is treated as permanently live. Memory liveness
needs aliasing analysis, and guessing there is how a rewrite deletes a store
someone was relying on.
"""
from __future__ import annotations

from dataclasses import dataclass

from asmopt.cfg import Function
from asmopt.effects import ARITH_FLAGS, effects_of
from asmopt.regs import RegSlice

#: System V AMD64: these survive a call, so they are live at every return.
CALLEE_SAVED = ("rbx", "rbp", "rsp", "r12", "r13", "r14", "r15")
#: Return-value registers, live at a return because the caller may read them.
RETURN_REGS = ("rax", "rdx")


@dataclass(frozen=True, slots=True)
class LiveSet:
    regs: frozenset[RegSlice]
    flags: frozenset[str]

    def reg_live(self, want: RegSlice) -> bool:
        """True if any bit of `want` is live."""
        return any(s.overlaps(want) for s in self.regs)

    def flag_live(self, flag: str) -> bool:
        return flag in self.flags

    def any_flag_live(self, flags) -> bool:
        return bool(self.flags & frozenset(flags))

    def union(self, other: LiveSet) -> LiveSet:
        return LiveSet(self.regs | other.regs, self.flags | other.flags)


EMPTY = LiveSet(frozenset(), frozenset())


def _exit_live() -> LiveSet:
    """What is live where control leaves the function.

    Flags are dead: the System V ABI does not pass arithmetic flags across a
    call boundary. Callee-saved and return registers are live.
    """
    return LiveSet(
        frozenset(RegSlice(r, 0, 63) for r in CALLEE_SAVED + RETURN_REGS),
        frozenset(),
    )


def _step(live: LiveSet, insn) -> LiveSet:
    """Transfer function: liveness before `insn`, given liveness after it."""
    e = effects_of(insn)
    regs = {s for s in live.regs if not any(w.covers(s) for w in e.writes)}
    regs |= e.reads
    flags = (live.flags - e.flags_written) | e.flags_read
    return LiveSet(frozenset(regs), frozenset(flags))


class Liveness:
    """Per-program-point liveness for one function."""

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
                    # No known successor inside this function: control leaves.
                    out = _exit_live()
                for s in b.succs:
                    out = out.union(self._in[s])
                live = out
                for insn in reversed(b.insns):
                    live = _step(live, insn)
                if out != self._out[b.addr] or live != self._in[b.addr]:
                    changed = True
                self._out[b.addr] = out
                self._in[b.addr] = live
            if not changed:
                break
        else:
            raise RuntimeError(
                f"liveness did not converge for {func.name} in {max_iterations} rounds")

    def live_in(self, block_addr: int) -> LiveSet:
        return self._in[block_addr]

    def live_out(self, block_addr: int) -> LiveSet:
        return self._out[block_addr]

    def after(self, block_addr: int, index: int) -> LiveSet:
        """Liveness immediately after instruction `index` of the block."""
        block = self.func.block_at(block_addr)
        live = self._out[block_addr]
        for insn in reversed(block.insns[index + 1:]):
            live = _step(live, insn)
        return live

    def before(self, block_addr: int, index: int) -> LiveSet:
        block = self.func.block_at(block_addr)
        return _step(self.after(block_addr, index), block.insns[index])

    def dead_after(self, block_addr: int, index: int, *,
                   regs=(), flags=()) -> bool:
        """The side condition a rule asks: are these locations dead here?"""
        live = self.after(block_addr, index)
        return (not any(live.reg_live(r) for r in regs)
                and not live.any_flag_live(flags))

    def flags_dead_after(self, block_addr: int, index: int) -> bool:
        return not self.after(block_addr, index).any_flag_live(ARITH_FLAGS)
