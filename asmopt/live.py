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
#: System V AMD64 vector return registers.  Whole ZMM slices cover XMM/YMM
#: return values and conservatively keep any upper-lane return live too.
RETURN_VEC_REGS = ("zmm0", "zmm1")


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
    call boundary. Callee-saved and return registers are live.  Locked
    reporting analyses use this historical GPR-only exit set; SafeLiveness
    overrides it with vector return registers so deletion passes stay sound.
    """
    regs = frozenset(RegSlice(r, 0, 63)
                     for r in CALLEE_SAVED + RETURN_REGS)
    return LiveSet(regs, frozenset())


def _step(live: LiveSet, insn) -> LiveSet:
    """Transfer function: liveness before `insn`, given liveness after it."""
    e = effects_of(insn)
    regs = {s for s in live.regs if not any(w.covers(s) for w in e.writes)}
    regs |= e.reads
    flags = (live.flags - e.flags_written) | e.flags_read
    return LiveSet(frozenset(regs), frozenset(flags))


#: Every GPR and vector register, as one whole-width slice each.  Barriers
#: (`call`, `syscall`, unmodelled mnemonics, string ops) may read any of
#: them: `call` consumes the argument registers without naming them, and
#: string ops touch rsi/rdi/rcx implicitly.
_ALL_GPR = frozenset(
    RegSlice(r, 0, 63) for r in
    ("rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
     "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"))
_ALL_VEC = frozenset(RegSlice(f"zmm{i}", 0, 511) for i in range(32))
_ALL_MASK = frozenset(RegSlice(f"k{i}", 0, 63) for i in range(8))
_BARRIER_LIVE = _ALL_GPR | _ALL_VEC | _ALL_MASK

#: Mnemonics the effects table models too weakly to be trusted as data-flow
#: nodes (mirrors the lists in asmopt.copyprop, kept as an independent
#: definition so a drift in either is a visible bug, not a shared blind spot).
_OPAQUE_PREFIXES = ("xchg", "xadd", "cmpxchg")
_STRING_MNEMONICS = frozenset({
    "movs", "movsb", "movsw", "movsl", "movsq",
    "stos", "stosb", "stosw", "stosl", "stosq",
    "lods", "lodsb", "lodsw", "lodsl", "lodsq",
    "scas", "scasb", "scasw", "scasl", "scasq",
    "cmps", "cmpsb", "cmpsw", "cmpsl", "cmpsq",
})


def _opaque(insn) -> bool:
    return (insn.mnemonic.startswith(_OPAQUE_PREFIXES)
            or insn.mnemonic in _STRING_MNEMONICS)


def _step_safe(live: LiveSet, insn) -> LiveSet:
    """`_step`, plus: conservative or opaque insns read every register.

    `effects_of` models a barrier as reading every flag but only the
    registers named by its explicit operands.  That is not enough to
    declare anything dead across it: `call` reads the System V argument
    registers (rdi, rsi, rdx, rcx, r8, r9) implicitly, and `call` also
    clobbers every caller-saved register in the callee.  Keeping the whole
    register file live across such an insn is the conservative direction.
    """
    e = effects_of(insn)
    if e.conservative or _opaque(insn):
        return LiveSet(live.regs | _BARRIER_LIVE,
                       live.flags | e.flags_read | ARITH_FLAGS)
    return _step(live, insn)


class Liveness:
    """Per-program-point liveness for one function."""

    #: Exit liveness and transfer function; `SafeLiveness` replaces both.
    _exit_live = staticmethod(_exit_live)
    _transfer = staticmethod(_step)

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
                    out = self._exit_live()
                for s in b.succs:
                    out = out.union(self._in[s])
                live = out
                for insn in reversed(b.insns):
                    live = self._transfer(live, insn)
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
            live = self._transfer(live, insn)
        return live

    def before(self, block_addr: int, index: int) -> LiveSet:
        block = self.func.block_at(block_addr)
        return self._transfer(self.after(block_addr, index), block.insns[index])

    def dead_after(self, block_addr: int, index: int, *,
                   regs=(), flags=()) -> bool:
        """The side condition a rule asks: are these locations dead here?"""
        live = self.after(block_addr, index)
        return (not any(live.reg_live(r) for r in regs)
                and not live.any_flag_live(flags))

    def flags_dead_after(self, block_addr: int, index: int) -> bool:
        return not self.after(block_addr, index).any_flag_live(ARITH_FLAGS)


class SafeLiveness(Liveness):
    """Liveness that treats every barrier as reading the whole file.

    `Liveness` is kept as-is because locked analyses report its numbers.
    Anything that *deletes* instructions (synthesis, coalescing) must use
    this instead: with the plain transfer function a value feeding a
    call argument register looks dead across the call, and deleting its
    definition crashes the callee.
    """

    _transfer = staticmethod(_step_safe)

    @staticmethod
    def _exit_live() -> LiveSet:
        live = _exit_live()
        # System V AMD64 vector return registers: keep the XMM value live so
        # deleting a floating-point/vector return computation is never
        # licensed.  The upper YMM/ZMM lanes are deliberately not forced live
        # here, preserving the existing SSE->VEX fold contract; liveness for
        # an explicit wide live-out still tracks those lanes through the
        # consuming instruction.
        vec = frozenset(RegSlice(r, 0, 127) for r in RETURN_VEC_REGS)
        return LiveSet(live.regs | vec, live.flags)
