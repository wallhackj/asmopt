"""What each instruction reads and writes: registers, flags, memory.

These are the nodes of the dependency graph, and every fusion rule's side
condition is a liveness query folded over them. The table covers the mnemonics
that matter and **everything else becomes a barrier** -- assumed to read and
write every flag and memory, and to read and write its operands. 134 mnemonics
cover 99% of libcrypto, so the table is permanently incomplete; incompleteness
must cost optimisations, never correctness.

Memory access is derived here from its own operand walk rather than calling
asmopt.classify. The duplication is deliberate: tests/locked/test_effects.py
cross-checks the two derivations against the whole corpus, so a drift in either
is caught instead of being agreed upon by a single shared bug.
"""
from __future__ import annotations

from dataclasses import dataclass

from asmopt.parse import Decorated, Imm, Indirect, Insn, Mem, Reg, Target
from asmopt.regs import RegSlice, is_register, parent_of, read_slice, write_slice

ARITH_FLAGS = frozenset({"cf", "pf", "af", "zf", "sf", "of"})

#: Condition suffix -> flags the condition inspects.
COND_FLAGS: dict[str, frozenset[str]] = {
    "o": frozenset({"of"}), "no": frozenset({"of"}),
    "b": frozenset({"cf"}), "c": frozenset({"cf"}), "nae": frozenset({"cf"}),
    "ae": frozenset({"cf"}), "nb": frozenset({"cf"}), "nc": frozenset({"cf"}),
    "e": frozenset({"zf"}), "z": frozenset({"zf"}),
    "ne": frozenset({"zf"}), "nz": frozenset({"zf"}),
    "be": frozenset({"cf", "zf"}), "na": frozenset({"cf", "zf"}),
    "a": frozenset({"cf", "zf"}), "nbe": frozenset({"cf", "zf"}),
    "s": frozenset({"sf"}), "ns": frozenset({"sf"}),
    "p": frozenset({"pf"}), "pe": frozenset({"pf"}),
    "np": frozenset({"pf"}), "po": frozenset({"pf"}),
    "l": frozenset({"sf", "of"}), "nge": frozenset({"sf", "of"}),
    "ge": frozenset({"sf", "of"}), "nl": frozenset({"sf", "of"}),
    "le": frozenset({"zf", "sf", "of"}), "ng": frozenset({"zf", "sf", "of"}),
    "g": frozenset({"zf", "sf", "of"}), "nle": frozenset({"zf", "sf", "of"}),
}

NONE: frozenset[str] = frozenset()
_NO_CF = ARITH_FLAGS - {"cf"}
_CF_OF = frozenset({"cf", "of"})

# mnemonic -> (dest mode, flags written, flags read)
#   "w"    destination is written, not read
#   "rw"   destination is read and written
#   "-"    no register destination (flags only, or no output at all)
_TABLE: dict[str, tuple[str, frozenset[str], frozenset[str]]] = {
    "lea": ("w", NONE, NONE),
    "mov": ("w", NONE, NONE), "movabs": ("w", NONE, NONE),
    "movzb": ("w", NONE, NONE), "movzw": ("w", NONE, NONE),
    "movslq": ("w", NONE, NONE),
    "movzbl": ("w", NONE, NONE), "movzwl": ("w", NONE, NONE),
    "movzbq": ("w", NONE, NONE), "movzwq": ("w", NONE, NONE),
    "movsbl": ("w", NONE, NONE), "movswl": ("w", NONE, NONE),
    "movsbq": ("w", NONE, NONE), "movswq": ("w", NONE, NONE),
    "movbe": ("w", NONE, NONE),
    "add": ("rw", ARITH_FLAGS, NONE), "sub": ("rw", ARITH_FLAGS, NONE),
    "and": ("rw", ARITH_FLAGS, NONE), "or": ("rw", ARITH_FLAGS, NONE),
    "xor": ("rw", ARITH_FLAGS, NONE), "neg": ("rw", ARITH_FLAGS, NONE),
    "adc": ("rw", ARITH_FLAGS, frozenset({"cf"})),
    "sbb": ("rw", ARITH_FLAGS, frozenset({"cf"})),
    "adcx": ("rw", frozenset({"cf"}), frozenset({"cf"})),
    "adox": ("rw", frozenset({"of"}), frozenset({"of"})),
    "not": ("rw", NONE, NONE),                    # the one logic op with no flags
    "inc": ("rw", _NO_CF, NONE),                  # does not write CF
    "dec": ("rw", _NO_CF, NONE),
    "shl": ("rw", ARITH_FLAGS, NONE), "sal": ("rw", ARITH_FLAGS, NONE),
    "shr": ("rw", ARITH_FLAGS, NONE), "sar": ("rw", ARITH_FLAGS, NONE),
    "shld": ("rw", ARITH_FLAGS, NONE), "shrd": ("rw", ARITH_FLAGS, NONE),
    "rol": ("rw", _CF_OF, NONE), "ror": ("rw", _CF_OF, NONE),
    "rcl": ("rw", _CF_OF, frozenset({"cf"})),
    "rcr": ("rw", _CF_OF, frozenset({"cf"})),
    "bswap": ("rw", NONE, NONE),
    "bsf": ("w", ARITH_FLAGS, NONE), "bsr": ("w", ARITH_FLAGS, NONE),
    "popcnt": ("w", ARITH_FLAGS, NONE),
    "lzcnt": ("w", ARITH_FLAGS, NONE), "tzcnt": ("w", ARITH_FLAGS, NONE),
    "bt": ("-", ARITH_FLAGS, NONE),
    "btc": ("rw", ARITH_FLAGS, NONE), "btr": ("rw", ARITH_FLAGS, NONE),
    "bts": ("rw", ARITH_FLAGS, NONE),
    "cmp": ("-", ARITH_FLAGS, NONE), "test": ("-", ARITH_FLAGS, NONE),
    "nop": ("-", NONE, NONE), "nopw": ("-", NONE, NONE),
    "nopl": ("-", NONE, NONE), "nopq": ("-", NONE, NONE),
    "endbr64": ("-", NONE, NONE), "endbr32": ("-", NONE, NONE),
    "jmp": ("-", NONE, NONE),
    "xchg": ("rw", NONE, NONE),
    "xadd": ("rw", ARITH_FLAGS, NONE),
}

#: Instructions with implicit rax/rdx operands, keyed by base mnemonic:
#: (extra reads, extra writes).
_IMPLICIT: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "mul": (("rax",), ("rax", "rdx")),
    "imul1": (("rax",), ("rax", "rdx")),
    "div": (("rax", "rdx"), ("rax", "rdx")),
    "idiv": (("rax", "rdx"), ("rax", "rdx")),
    "cqto": (("rax",), ("rdx",)), "cqo": (("rax",), ("rdx",)),
    "cltd": (("rax",), ("rdx",)), "cdq": (("rax",), ("rdx",)),
    "cltq": (("rax",), ("rax",)), "cdqe": (("rax",), ("rax",)),
    "cwtl": (("rax",), ("rax",)), "cwde": (("rax",), ("rax",)),
    "cbtw": (("rax",), ("rax",)), "cbw": (("rax",), ("rax",)),
    "cwtd": (("rax",), ("rdx",)),
}

#: Vector instructions that DO write EFLAGS. Everything else in the SSE/AVX
#: world leaves flags alone, which is what lets the vector fallback below be
#: both safe and useful.
VECTOR_FLAG_WRITERS = frozenset({
    "comiss", "comisd", "ucomiss", "ucomisd",
    "vcomiss", "vcomisd", "vucomiss", "vucomisd",
    "ptest", "vptest", "vtestps", "vtestpd",
    "ktestb", "ktestw", "ktestd", "ktestq",
    "kortestb", "kortestw", "kortestd", "kortestq",
    "pcmpestri", "pcmpistri", "pcmpestrm", "pcmpistrm",
    "vpcmpestri", "vpcmpistri", "vpcmpestrm", "vpcmpistrm",
})

#: Shifts and rotates write flags ONLY when the count is provably nonzero.
#: x86 guarantees a shift by 0 leaves every flag untouched, so claiming the
#: write would make a live flag look dead -- the unsound direction. A variable
#: count in %cl might be zero at run time, so it cannot be relied on to kill
#: either. Found by tools/fuzz_fuse.py: `shl $0x0,%r8` between two adds and a
#: `setb` let add+add->add fire and produce the wrong carry.
SHIFT_ROTATE = frozenset({
    "shl", "shr", "sar", "sal", "rol", "ror", "rcl", "rcr", "shld", "shrd",
})

_PUSH = frozenset({"push", "pushq", "pushw"})
_POP = frozenset({"pop", "popq", "popw"})
_RET = frozenset({"ret", "retq", "repz ret"})
_SUFFIXES = ("b", "w", "l", "q")

#: String instructions have implicit pointer/count operands and memory
#: effects.  They are conservatively treated as full barriers rather than
#: data-flow nodes.  Sign-extending register moves (movsbl/movslq/...) are
#: ordinary moves and are not in this set.
_STRING_MNEMONICS = frozenset({
    "movs", "movsb", "movsw", "movsl", "movsq",
    "stos", "stosb", "stosw", "stosl", "stosq",
    "lods", "lodsb", "lodsw", "lodsl", "lodsq",
    "scas", "scasb", "scasw", "scasl", "scasq",
    "cmps", "cmpsb", "cmpsw", "cmpsl", "cmpsq",
})
_REP_PREFIXES = frozenset({"rep", "repe", "repz", "repne", "repnz"})


@dataclass(frozen=True, slots=True)
class Effects:
    reads: frozenset[RegSlice]
    writes: frozenset[RegSlice]
    flags_read: frozenset[str]
    flags_written: frozenset[str]
    reads_memory: bool
    writes_memory: bool
    conservative: bool

    def writes_flag(self, flag: str) -> bool:
        return flag in self.flags_written

    def reads_flag(self, flag: str) -> bool:
        return flag in self.flags_read


#: Instructions that produce zero regardless of their input when both operand
#: registers are the same. `sbb %rax,%rax` is NOT one: it reads CF and yields 0
#: or -1.
_ZEROING = frozenset({
    "xor", "xorl", "xorq", "xorb", "xorw", "sub", "subl", "subq", "subb",
    "subw", "pxor", "vpxor", "xorps", "xorpd", "vxorps", "vxorpd",
    "vpxorq", "vpxord",
})


def _zeroes_itself(insn: Insn) -> bool:
    """`xor %eax,%eax` depends on nothing: the old value is genuinely dead.

    Modelling it as a read is safe but imprecise -- it keeps a dead value alive
    and makes a block look like it has an input it does not have, which blocks
    asmopt.tabulate from recognising a pure function of one argument.
    """
    if insn.mnemonic not in _ZEROING:
        return False
    regs = [_unwrap(o) for o in insn.operands]
    if not regs or not all(isinstance(r, Reg) for r in regs):
        return False
    return len({r.name for r in regs}) == 1


def _is_move_like(mnemonic: str) -> bool:
    """Does this instruction merely transfer a value?

    Derived structurally from the name rather than copied from
    asmopt.classify's table, so the locked cross-check between the two
    memory-access derivations keeps its value.
    """
    base = mnemonic[1:] if mnemonic.startswith("v") else mnemonic
    return base.startswith("mov") or base in ("lddqu", "movbe")


def _unwrap(op: object) -> object:
    while isinstance(op, (Decorated, Indirect)):
        op = op.inner
    return op


def _mask_reads(op: object) -> frozenset[RegSlice]:
    """An AVX-512 {%k1} decoration is a real read of the mask register."""
    if isinstance(op, Decorated) and op.mask:
        return frozenset({read_slice(op.mask)}) if is_register(op.mask) else frozenset()
    return frozenset()


def _lookup(mnemonic: str, n_operands: int, vector: bool = False):
    """(dest mode, flags written, flags read, conservative)."""
    m = mnemonic
    if m in _TABLE:
        mode, w, r = _TABLE[m]
        return mode, w, r, False

    # Conditionals BEFORE suffix stripping: `jb` must not become `j`.
    for prefix, mode in (("cmov", "rw"), ("set", "w"), ("j", "-")):
        if m.startswith(prefix) and (cond := m[len(prefix):]) in COND_FLAGS:
            return mode, NONE, COND_FLAGS[cond], False

    if m in _IMPLICIT or (m == "imul" and n_operands == 1):
        return "-", ARITH_FLAGS, NONE, False

    for suffix in _SUFFIXES:
        if m.endswith(suffix) and (base := m[:-1]) in _TABLE:
            mode, w, r = _TABLE[base]
            return mode, w, r, False

    if m in ("imul",):
        return "rw", ARITH_FLAGS, NONE, False

    if vector:
        # SSE/AVX arithmetic writes no EFLAGS. Destination mode is "rw" rather
        # than "w" deliberately: a legacy two-operand form (aesenc, pxor) and a
        # merge-masked VEX form really do read their destination, and claiming
        # an extra read only ever keeps a value live, which blocks an
        # optimisation instead of enabling a wrong one.
        if m in VECTOR_FLAG_WRITERS:
            return "-", ARITH_FLAGS, NONE, False
        return "rw", NONE, NONE, False

    return "rw", ARITH_FLAGS, ARITH_FLAGS, True


def effects_of(insn: Insn) -> Effects:
    m = insn.mnemonic
    ops = insn.operands
    is_vex = m.startswith("v") or any(p.startswith("{") for p in insn.prefixes)
    has_vector = any(
        isinstance(o := _unwrap(raw), Reg) and is_register(o.name)
        and parent_of(o.name).startswith(("zmm", "mm", "k"))
        for raw in ops
    )
    mode, flags_w, flags_r, conservative = _lookup(m, len(ops), has_vector)
    is_string = m in _STRING_MNEMONICS
    has_rep = any(p in _REP_PREFIXES for p in insn.prefixes)
    if is_string or has_rep:
        conservative = True

    reads: set[RegSlice] = set()
    writes: set[RegSlice] = set()
    reads_mem = writes_mem = False

    # Address registers are read by any instruction that forms an address,
    # including `lea`, which reads them without dereferencing anything.
    no_deref = mode == "-" and m.startswith("nop") or m == "lea" or m.startswith("nop")
    last = len(ops) - 1
    for i, raw in enumerate(ops):
        op = _unwrap(raw)
        reads |= _mask_reads(raw)
        if isinstance(op, Mem):
            for part in (op.base, op.index):
                if part and part != "rip" and is_register(part):
                    reads.add(read_slice(part))
            if not no_deref:
                if i != last or mode == "-":
                    reads_mem = True
                elif mode == "w" or _is_move_like(m):
                    # A move to memory is a pure store. The "rw" default exists
                    # for legacy two-operand REGISTER destinations (aesenc,
                    # pxor), and must not invent a load that is not there.
                    writes_mem = True
                else:
                    reads_mem = writes_mem = True
        elif isinstance(op, Reg):
            if not is_register(op.name):
                continue
            if i == last and mode in ("w", "rw") and not isinstance(raw, Indirect):
                writes.add(write_slice(op.name, is_vex))
                if mode == "rw":
                    reads.add(read_slice(op.name))
            else:
                reads.add(read_slice(op.name))
        elif isinstance(op, (Imm, Target)):
            continue

    base = m[:-1] if (m not in _IMPLICIT and m[:-1] in _IMPLICIT) else m
    if base in _IMPLICIT or (m == "imul" and len(ops) == 1):
        key = "imul1" if m == "imul" else base
        extra_r, extra_w = _IMPLICIT[key]
        reads |= {read_slice(r) for r in extra_r}
        writes |= {write_slice(w) for w in extra_w}

    if m in _PUSH:
        reads.add(read_slice("rsp"))
        writes.add(write_slice("rsp"))
        writes_mem = True
        # push/pop have fully defined effects and write no flags; they reached
        # here via the barrier default only because they are not in _TABLE.
        flags_w, flags_r, conservative = NONE, NONE, False
        for raw in ops:                      # the operand is a SOURCE
            op = _unwrap(raw)
            if isinstance(op, Reg) and is_register(op.name):
                writes.discard(write_slice(op.name, is_vex))
                reads.add(read_slice(op.name))
    elif m in _POP:
        reads.add(read_slice("rsp"))
        writes.add(write_slice("rsp"))
        reads_mem = True
        flags_w, flags_r, conservative = NONE, NONE, False
        for raw in ops:                      # the operand is a DESTINATION
            op = _unwrap(raw)
            if isinstance(op, Reg) and is_register(op.name):
                reads.discard(read_slice(op.name))
                writes.add(write_slice(op.name, is_vex))
    elif m in _RET or (m == "ret" and insn.prefixes):
        reads.add(read_slice("rsp"))
        writes.add(write_slice("rsp"))
        reads_mem = True
        flags_w, flags_r, conservative = NONE, NONE, False
    elif m in ("call", "callq", "leave", "(bad)", "ud2", "hlt", "syscall", "int3"):
        conservative = True

    if is_string or has_rep:
        # Even when objdump omits the explicit operands, string instructions
        # read and update the pointer registers (and REP* also consumes and
        # decrements the count).  Keeping these reads explicit makes the
        # plain Liveness transfer safe for fusion/copy analysis too.
        for reg in ("rsi", "rdi"):
            reads.add(read_slice(reg))
            writes.add(write_slice(reg))
        if has_rep:
            reads.add(read_slice("rcx"))
            writes.add(write_slice("rcx"))

    shift_base = m[:-1] if m[:-1] in SHIFT_ROTATE else m
    if shift_base in SHIFT_ROTATE and flags_w:
        count = ops[0] if len(ops) >= 2 else None
        definitely_shifts = (
            count is None                                  # implicit count of 1
            or (isinstance(count, Imm) and count.value % 64 != 0)
        )
        if not definitely_shifts:
            flags_w = NONE

    if _zeroes_itself(insn):
        reads = {r for r in reads
                 if not any(w.covers(r) for w in writes)}

    if conservative:
        return Effects(frozenset(reads), frozenset(writes),
                       ARITH_FLAGS, ARITH_FLAGS, True, True, True)
    return Effects(frozenset(reads), frozenset(writes), flags_r, flags_w,
                   reads_mem, writes_mem, False)
