"""Semantic classification of instructions, and memory-access derivation.

Two uses: grouping/colouring in the viewer, and -- the load-bearing one --
deciding which instructions carry memory-ordering edges in the dependency
graph. DESIGN.md §3 keeps the relative order of any two memory operations that
are not provably disjoint, so a missed access is a missed edge, which is a
miscompilation.

The access is read off the OPERANDS, with mnemonic tables used only where the
access is implicit (stack, string ops, call/ret) or where an apparent memory
operand is not one (lea, nop).
"""
from __future__ import annotations

from dataclasses import dataclass

from asmopt.parse import Decorated, Indirect, Insn, Mem


class Kind:
    """Primary class of an instruction, for grouping and colouring."""

    LOAD = "load"
    STORE = "store"
    RMW = "rmw"                 # reads and writes the same memory location
    MOVE = "move"               # register/immediate to register
    LEA = "lea"                 # address arithmetic, no access
    ALU = "alu"
    CMP = "cmp"                 # writes flags only
    BRANCH = "branch"
    CALL = "call"
    RET = "ret"
    STACK = "stack"             # push/pop: implicit memory + rsp
    NOP = "nop"
    OTHER = "other"

    ALL = frozenset({
        LOAD, STORE, RMW, MOVE, LEA, ALU, CMP, BRANCH, CALL, RET, STACK, NOP,
        OTHER,
    })


@dataclass(frozen=True, slots=True)
class MemAccess:
    reads: bool
    writes: bool


#: Mnemonics whose memory-shaped operand is NOT a memory access. `lea` computes
#: an address; objdump's padding nops carry a decorative operand
#: (`nopw 0x0(%rax,%rax,1)`) that is never dereferenced.
NO_MEMORY_ACCESS = frozenset({
    "lea", "leaq", "leal", "leaw",
    "nop", "nopw", "nopl", "nopq",
})

#: Destination is written but not read: a store, not a read-modify-write.
PURE_WRITE_DEST = frozenset({
    "mov", "movb", "movw", "movl", "movq", "movabs",
    "movups", "movaps", "movupd", "movapd", "movdqa", "movdqu",
    "movss", "movsd", "movnti", "movntq", "movntps", "movntdq", "movntdqa",
    "vmovups", "vmovaps", "vmovupd", "vmovapd", "vmovdqa", "vmovdqu",
    "vmovdqa32", "vmovdqa64", "vmovdqu8", "vmovdqu16", "vmovdqu32", "vmovdqu64",
    "vmovss", "vmovsd", "vmovntps", "vmovntdq",
    "movzbl", "movzwl", "movzbq", "movzwq", "movsbl", "movswl", "movsbq",
    "movswq", "movslq", "movbe",
    "set", "lddqu", "vlddqu",
})

#: Destination is read but not written -- flags are the only output.
READ_ONLY_DEST = frozenset({
    "cmp", "cmpb", "cmpw", "cmpl", "cmpq",
    "test", "testb", "testw", "testl", "testq",
    "ucomiss", "ucomisd", "comiss", "comisd",
    "vucomiss", "vucomisd", "vcomiss", "vcomisd",
    "ptest", "vptest", "bt", "btq", "btl", "btw",
})

STACK_PUSH = frozenset({"push", "pushq", "pushw", "pushf", "pushfq", "pusha"})
STACK_POP = frozenset({"pop", "popq", "popw", "popf", "popfq", "popa"})
CALL_LIKE = frozenset({"call", "callq"})
RET_LIKE = frozenset({"ret", "retq", "retf", "iret", "iretq", "leave"})

#: String operations access memory through implicit rsi/rdi. These must be
#: matched EXACTLY: `movs` as a prefix also matches movslq, movsbl, movsbq and
#: movswq, which are sign-extending register moves that touch no memory at all.
STRING_LOAD = frozenset({
    "lodsb", "lodsw", "lodsl", "lodsq", "movsb", "movsw", "movsl", "movsq",
    "cmpsb", "cmpsw", "cmpsl", "cmpsq", "scasb", "scasw", "scasl", "scasq",
    "outsb", "outsw", "outsl",
})
STRING_STORE = frozenset({
    "stosb", "stosw", "stosl", "stosq", "movsb", "movsw", "movsl", "movsq",
    "insb", "insw", "insl",
})

#: Single-operand forms whose memory operand is a SOURCE. Without this the
#: "last operand is the destination" rule turns `jmp *(%rax)` into a store.
READ_ONLY_OPERAND = frozenset({
    "jmp", "jmpq", "call", "callq", "push", "pushq", "pushw", "bt",
})

CONDITIONAL_PREFIXES = ("j", "loop")

_MOVE_PREFIXES = ("mov", "cmov", "set", "vmov", "kmov")
_VECTOR_REGS = ("xmm", "ymm", "zmm", "mm")
_VECTOR_MNEMONIC_PREFIXES = ("v", "p", "aes", "sha", "pcl", "movup", "movap",
                             "movdq", "movnt", "unpck", "shuf", "cvt", "addp",
                             "mulp", "subp", "divp", "sqrtp", "maxp", "minp",
                             "xorp", "andp", "orp", "cmpp", "blend", "extract",
                             "insert", "pack", "punpck",
                             "adds", "subs", "muls", "divs", "sqrts", "maxs",
                             "mins", "rcps", "rsqrts", "cvts", "rounds")


def _transfers_only(mnemonic: str) -> bool:
    """Does this instruction only move a value, never read its destination?

    Structural rather than a list: PURE_WRITE_DEST was hand-maintained and kept
    missing members (movd, vmovd, movhps, vmovq were all reported as reading
    the memory they store to). Any mnemonic whose name is a `mov` transfers.
    """
    base = mnemonic[1:] if mnemonic.startswith("v") else mnemonic
    return base.startswith("mov") or base in ("lddqu", "movbe")


def _strip_suffix(mnemonic: str) -> str:
    """`movl` -> `mov` for table lookups that ignore operand size."""
    if mnemonic in PURE_WRITE_DEST or mnemonic in READ_ONLY_DEST:
        return mnemonic
    for suffix in ("b", "w", "l", "q"):
        if mnemonic.endswith(suffix) and mnemonic[:-1] in (
            PURE_WRITE_DEST | READ_ONLY_DEST | NO_MEMORY_ACCESS
            | STACK_PUSH | STACK_POP
        ):
            return mnemonic[:-1]
    return mnemonic


def _unwrap(op: object) -> object:
    while isinstance(op, (Decorated, Indirect)):
        op = op.inner
    return op


def _is_string_op(mnemonic: str, names: frozenset[str]) -> bool:
    return mnemonic in names


def memory_access(insn: Insn) -> MemAccess:
    m = insn.mnemonic
    base = _strip_suffix(m)

    if base in NO_MEMORY_ACCESS or m in NO_MEMORY_ACCESS:
        return MemAccess(False, False)

    operands = insn.operands
    mem_positions = [
        i for i, o in enumerate(operands) if isinstance(_unwrap(o), Mem)
    ]
    reads = writes = False

    # Explicit operands. AT&T puts the destination last.
    if mem_positions:
        last = len(operands) - 1
        for pos in mem_positions:
            if pos != last:
                reads = True
                continue
            if base in READ_ONLY_DEST or m in READ_ONLY_OPERAND:
                reads = True
            elif base in PURE_WRITE_DEST or m.startswith("set") or _transfers_only(m):
                writes = True
            else:
                reads = writes = True       # read-modify-write

    # Implicit accesses.
    if base in STACK_PUSH:
        writes = True
    elif base in STACK_POP:
        reads = True
    elif base in CALL_LIKE:
        writes = True
    elif base in RET_LIKE:
        reads = True
    if _is_string_op(m, STRING_LOAD):
        reads = True
    if _is_string_op(m, STRING_STORE):
        writes = True

    return MemAccess(reads, writes)


def is_vector(insn: Insn) -> bool:
    """True if the instruction operates on SIMD registers."""
    for o in insn.operands:
        inner = _unwrap(o)
        name = getattr(inner, "name", None)
        if name and any(name.startswith(r) for r in _VECTOR_REGS):
            return True
    return False


def classify(insn: Insn) -> str:
    m = insn.mnemonic
    base = _strip_suffix(m)

    if base in NO_MEMORY_ACCESS and base.startswith("nop"):
        return Kind.NOP
    if base.startswith("lea"):
        return Kind.LEA
    if base in CALL_LIKE:
        return Kind.CALL
    if base in RET_LIKE:
        return Kind.RET
    if base in STACK_PUSH or base in STACK_POP:
        return Kind.STACK
    if m.startswith(CONDITIONAL_PREFIXES) and m not in ("jmp",) or m == "jmp":
        # jmp/jcc/loop. `j`-prefixed mnemonics are all branches in x86.
        return Kind.BRANCH
    if base in READ_ONLY_DEST:
        return Kind.CMP

    access = memory_access(insn)
    if access.reads and access.writes:
        return Kind.RMW
    if access.writes:
        return Kind.STORE
    if access.reads:
        return Kind.LOAD

    if any(m.startswith(p) for p in _MOVE_PREFIXES):
        # No is_vector guard here: `movq %xmm0,%rax` and `movhlps` are moves.
        # Vector LOADs/STOREs were already classified by the memory check above.
        return Kind.MOVE
    if _is_alu(m):
        return Kind.ALU
    return Kind.OTHER


_ALU_MNEMONICS = frozenset({
    "add", "adc", "sub", "sbb", "and", "or", "xor", "not", "neg", "inc", "dec",
    "mul", "imul", "div", "idiv", "shl", "shr", "sar", "sal", "rol", "ror",
    "rcl", "rcr", "shld", "shrd", "bsf", "bsr", "bswap", "popcnt", "lzcnt",
    "tzcnt", "andn", "bextr", "blsi", "blsmsk", "blsr", "bzhi", "pdep", "pext",
    "mulx", "adcx", "adox", "rorx", "sarx", "shlx", "shrx", "xadd", "cmpxchg",
    "cqto", "cltq", "cltd", "cwtl", "cbtw", "xchg", "btc", "btr", "bts",
})


def _is_alu(mnemonic: str) -> bool:
    if mnemonic in _ALU_MNEMONICS:
        return True
    for suffix in ("b", "w", "l", "q"):
        if mnemonic.endswith(suffix) and mnemonic[:-1] in _ALU_MNEMONICS:
            return True
    return any(mnemonic.startswith(p) for p in _VECTOR_MNEMONIC_PREFIXES)
