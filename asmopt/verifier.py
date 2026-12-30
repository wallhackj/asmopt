"""Bit-vector symbolic execution and equivalence verification.

The verifier executes original and candidate instruction sequences over the
same symbolic initial state (registers, flags, memory) and proves equality of
every live-out register slice/flag and of the memory observation trace.

It works directly on native x86-64 instructions and their operand forms.  No
compiler IR is introduced.  Any instruction or detail outside the modelled
subset is rejected as unsupported: an unproved candidate never passes.
"""
from __future__ import annotations

from dataclasses import dataclass

from asmopt import bv
from asmopt.bv import Expr, const, var
from asmopt.effects import COND_FLAGS
from asmopt.isa import encoding_kind
from asmopt.live import LiveSet
from asmopt.parse import Decorated, Imm, Indirect, Insn, Mem, Reg, Target
from asmopt.regs import GPR_PARENTS, read_slice


class UnsupportedSemantics(Exception):
    """The instruction/operand is outside the exact modelled subset."""


@dataclass(frozen=True, slots=True)
class VerifyResult:
    equivalent: bool
    status: str                 # proved | not_proved
    reason: str = ""
    original_unsupported: bool = False
    candidate_unsupported: bool = False

    def __bool__(self) -> bool:
        return self.equivalent


@dataclass(frozen=True, slots=True)
class MemEvent:
    addr: Expr
    width: int
    write: bool
    value: Expr | None
    insn_index: int
    align: int = 0


_FLAG_NAMES = ("cf", "pf", "af", "zf", "sf", "of")


class SymState:
    __slots__ = ("regs", "flags", "mem", "insn_index", "tag", "has_undef",
                 "mem_align")

    def __init__(self, tag: str = "run") -> None:
        self.regs: dict[str, Expr] = {}
        for g in GPR_PARENTS:
            self.regs[g] = var(64, f"in:{g}")
        for i in range(32):
            self.regs[f"zmm{i}"] = var(512, f"in:zmm{i}")
        for i in range(8):
            self.regs[f"k{i}"] = var(64, f"in:k{i}")
            self.regs[f"mm{i}"] = var(64, f"in:mm{i}")
        self.flags: dict[str, Expr] = {
            f: var(1, f"in:flag:{f}") for f in _FLAG_NAMES}
        self.mem: list[MemEvent] = []
        self.insn_index = 0
        self.mem_align = 0
        self.tag = tag
        self.has_undef = False
        self.regs["__mxcsr"] = var(32, "in:mxcsr")

    def reg(self, parent: str) -> Expr:
        if parent not in self.regs:
            if parent.startswith("zmm"):
                self.regs[parent] = var(512, f"in:{parent}")
            elif parent.startswith("k"):
                self.regs[parent] = var(64, f"in:{parent}")
            elif parent.startswith("mm"):
                self.regs[parent] = var(64, f"in:{parent}")
            elif parent in GPR_PARENTS:
                self.regs[parent] = var(64, f"in:{parent}")
            else:
                raise UnsupportedSemantics(f"unknown register parent {parent}")
        return self.regs[parent]

    def flag(self, name: str) -> Expr:
        if name not in self.flags:
            self.flags[name] = var(1, f"in:flag:{name}")
        return self.flags[name]


# ---------------------------------------------------------------- helpers ---

def _unwrap(op):
    while isinstance(op, (Decorated, Indirect)):
        op = op.inner
    return op


def _reg_bits(name: str) -> int:
    rs = read_slice(name)
    return rs.hi - rs.lo + 1


def _reg_width_expr(st: SymState, name: str) -> Expr:
    rs = read_slice(name)
    return bv.slice_(st.reg(rs.parent), rs.lo, rs.hi - rs.lo + 1)


def _undef(st: SymState, tag: str, width: int = 1) -> Expr:
    # A fresh undefined value scoped to one execution.  Original and candidate
    # executions use different tags, so an architecturally undefined value can
    # never prove equivalence unless it is deliberately carried forward inside
    # the same sequence.
    st.has_undef = True
    return var(width, f"undef:{st.tag}:{st.insn_index}:{tag}")


def _write_gpr(st: SymState, name: str, val: Expr) -> None:
    rs = read_slice(name)
    parent = rs.parent
    if parent not in GPR_PARENTS:
        raise UnsupportedSemantics(f"not a GPR: {name}")
    width = rs.hi - rs.lo + 1
    if bv.width(val) != width:
        raise UnsupportedSemantics("register write width mismatch")
    if width == 32 and rs.lo == 0:
        # 32-bit writes zero extend to 64 bits.
        st.regs[parent] = bv.zext(val, 64)
    elif width == 64 and rs.lo == 0:
        st.regs[parent] = val
    else:
        st.regs[parent] = bv.update(st.reg(parent), rs.lo, width, val)


def _write_vec(st: SymState, dst_op, val: Expr, *, vex: bool,
               zero_upper: bool | None = None) -> None:
    """Write a full vector destination with VEX/EVEX upper-bit semantics."""
    op = _unwrap(dst_op)
    if not isinstance(op, Reg):
        raise UnsupportedSemantics("vector destination is not a register")
    rs = read_slice(op.name)
    if not rs.parent.startswith("zmm"):
        raise UnsupportedSemantics("not a vector register")
    vl = rs.hi - rs.lo + 1
    if bv.width(val) != vl:
        raise UnsupportedSemantics("vector write width mismatch")
    if vex or zero_upper:
        # VEX/EVEX destinations zero bits above the encoded vector length.
        st.regs[rs.parent] = bv.zext(val, 512)
    else:
        st.regs[rs.parent] = bv.update(st.reg(rs.parent), rs.lo, vl, val)


def _write_operand(st: SymState, op, width: int, val: Expr,
                   *, vex: bool = False) -> None:
    inner = _unwrap(op)
    if isinstance(inner, Reg):
        name = inner.name
        rs = read_slice(name)
        if rs.parent.startswith("zmm"):
            _write_vec(st, op, val, vex=vex)
        elif rs.parent.startswith("k") or rs.parent.startswith("mm"):
            oldw = 64
            if width == 64:
                st.regs[rs.parent] = val
            else:
                st.regs[rs.parent] = bv.update(st.reg(rs.parent), 0,
                                               width, val)
        else:
            _write_gpr(st, name, val)
        return
    if isinstance(inner, Mem):
        addr = _mem_addr(st, inner)
        st.mem.append(MemEvent(addr, width, True, val, st.insn_index,
                               st.mem_align))
        return
    raise UnsupportedSemantics(f"unsupported destination operand {op!r}")


def _mem_addr(st: SymState, mem: Mem) -> Expr:
    if mem.seg not in (None, "fs", "gs"):
        # Segment bases are not represented in the incoming symbolic state.
        raise UnsupportedSemantics("segment override")
    if mem.seg:
        raise UnsupportedSemantics("segment base not modelled")
    if mem.base == "rip":
        raise UnsupportedSemantics("RIP-relative address")
    disp = mem.disp or 0
    if not -(1 << 31) <= disp <= (1 << 31) - 1:
        raise UnsupportedSemantics("address displacement does not fit disp32")
    if mem.scale is not None and mem.scale not in (1, 2, 4, 8):
        raise UnsupportedSemantics("invalid SIB scale")
    if mem.index == "rsp":
        raise UnsupportedSemantics("rsp cannot be an index register")
    expr = const(64, disp)
    if mem.base:
        if mem.base not in GPR_PARENTS:
            raise UnsupportedSemantics("address base is not a GPR")
        expr = bv.add(expr, st.reg(mem.base))
    if mem.index:
        if mem.index not in GPR_PARENTS:
            raise UnsupportedSemantics("address index is not a GPR")
        idx = st.reg(mem.index)
        scale = mem.scale or 1
        expr = bv.add(expr, bv.mul(idx, const(64, scale)))
    return expr


def _read_mem(st: SymState, mem: Mem, width: int) -> Expr:
    addr = _mem_addr(st, mem)
    idx = len(st.mem)
    st.mem.append(MemEvent(addr, width, False, None, st.insn_index,
                           st.mem_align))
    return bv.fop(width, f"mem_read_{idx}", addr)


def _read_operand(st: SymState, op, width: int, *,
                  signed: bool = False) -> Expr:
    inner = _unwrap(op)
    if isinstance(inner, Reg):
        rs = read_slice(inner.name)
        rw = rs.hi - rs.lo + 1
        v = _reg_width_expr(st, inner.name)
        if rw == width:
            return v
        if rw < width:
            return bv.sext(v, width) if signed else bv.zext(v, width)
        return bv.slice_(v, 0, width)
    if isinstance(inner, Imm):
        return const(width, inner.value)
    if isinstance(inner, Mem):
        return _read_mem(st, inner, width)
    raise UnsupportedSemantics(f"unsupported source operand {op!r}")


def _operand_width(insn: Insn, default: int | None = None) -> int:
    """Infer scalar operation width from operands/mnemonic suffix."""
    m = insn.mnemonic
    # explicit named widths first
    for suffix, w in (("b", 8), ("w", 16), ("l", 32), ("q", 64)):
        if m.endswith(suffix) and m[:-1] in _SCALAR_BASES:
            return w
    for op in reversed(insn.operands):
        inner = _unwrap(op)
        if isinstance(inner, Reg):
            name = inner.name
            if name.startswith(("xmm", "ymm", "zmm", "k", "mm")):
                continue
            return _reg_bits(name)
    if default is not None:
        return default
    raise UnsupportedSemantics("cannot infer scalar operand width")


_SCALAR_BASES = frozenset({
    "mov", "lea", "add", "sub", "and", "or", "xor", "adc", "sbb", "neg",
    "not", "inc", "dec", "cmp", "test", "imul", "mul", "shl", "shr", "sar",
    "sal", "rol", "ror", "push", "pop", "xchg", "bsf", "bsr", "popcnt",
    "lzcnt", "tzcnt", "bswap", "cmov", "set", "movz", "movs", "movsb",
    "movsw", "movsl", "movzb", "movzw",
})


def _flag_expr(st: SymState, name: str) -> Expr:
    return st.flag(name)


def _cond(st: SymState, cc: str) -> Expr:
    flags = COND_FLAGS.get(cc)
    if flags is None:
        raise UnsupportedSemantics(f"condition {cc!r}")
    cf, zf, sf, of, pf = (st.flag("cf"), st.flag("zf"), st.flag("sf"),
                          st.flag("of"), st.flag("pf"))
    t = const(1, 1)
    if cc in ("o",):
        return of
    if cc in ("no",):
        return bv.not_(of)
    if cc in ("b", "c", "nae"):
        return cf
    if cc in ("ae", "nb", "nc"):
        return bv.not_(cf)
    if cc in ("e", "z"):
        return zf
    if cc in ("ne", "nz"):
        return bv.not_(zf)
    if cc in ("be", "na"):
        return bv.or_(cf, zf)
    if cc in ("a", "nbe"):
        return bv.not_(bv.or_(cf, zf))
    if cc == "s":
        return sf
    if cc == "ns":
        return bv.not_(sf)
    if cc in ("p", "pe"):
        return pf
    if cc in ("np", "po"):
        return bv.not_(pf)
    if cc in ("l", "nge"):
        return bv.xor(sf, of)
    if cc in ("ge", "nl"):
        return bv.not_(bv.xor(sf, of))
    if cc in ("le", "ng"):
        return bv.or_(zf, bv.xor(sf, of))
    if cc in ("g", "nle"):
        return bv.not_(bv.or_(zf, bv.xor(sf, of)))
    raise UnsupportedSemantics(f"condition {cc!r}")


def _set_logic_flags(st: SymState, res: Expr) -> None:
    w = bv.width(res)
    st.flags["cf"] = const(1, 0)
    st.flags["of"] = const(1, 0)
    st.flags["af"] = _undef(st, "af")
    st.flags["zf"] = bv.eq(res, const(w, 0))
    st.flags["sf"] = bv.slice_(res, w - 1, 1)
    st.flags["pf"] = bv.parity(bv.slice_(res, 0, 8) if w >= 8
                               else bv.zext(res, 8))


def _arith_flags(st: SymState, a: Expr, b: Expr, cin: Expr, res: Expr,
                 *, sub: bool) -> None:
    w = bv.width(a)
    w1 = w + 1
    pa, pb, pc = bv.zext(a, w1), bv.zext(b, w1), bv.zext(cin, w1)
    if sub:
        # a - b - cin = a + ~b + (1 - cin)
        ext = bv.add(pa, bv.zext(bv.not_(b), w1),
                     bv.zext(bv.not_(cin), w1))
        cf = bv.not_(bv.slice_(ext, w, 1))
        low = bv.add(bv.zext(bv.slice_(a, 0, 4), 5),
                     bv.zext(bv.not_(bv.slice_(b, 0, 4)), 5),
                     bv.zext(bv.not_(cin), 5))
        af = bv.not_(bv.slice_(low, 4, 1))
    else:
        ext = bv.add(pa, pb, pc)
        cf = bv.slice_(ext, w, 1)
        low = bv.add(bv.zext(bv.slice_(a, 0, 4), 5),
                     bv.zext(bv.slice_(b, 0, 4), 5),
                     bv.zext(cin, 5))
        af = bv.slice_(low, 4, 1)
    sa, sb, sr = bv.slice_(a, w - 1, 1), bv.slice_(b, w - 1, 1), \
        bv.slice_(res, w - 1, 1)
    if sub:
        ov = bv.and_(bv.ne(sa, sb), bv.ne(sr, sa))
    else:
        ov = bv.and_(bv.eq(sa, sb), bv.ne(sr, sa))
    st.flags["cf"] = cf
    st.flags["of"] = ov
    st.flags["af"] = af
    st.flags["zf"] = bv.eq(res, const(w, 0))
    st.flags["sf"] = sr
    st.flags["pf"] = bv.parity(bv.slice_(res, 0, 8) if w >= 8
                               else bv.zext(res, 8))


# -------------------------------------------------------- scalar semantics --

def _eval_scalar(st: SymState, insn: Insn, idx: int) -> bool:
    """Evaluate a scalar instruction. Return False if not scalar-handled."""
    m = insn.mnemonic
    ops = insn.operands
    if m in ("nop", "nopw", "nopl", "nopq", "endbr64", "endbr32", "pause"):
        if m.startswith("nop"):
            return True
        if m in ("endbr64", "endbr32", "pause"):
            return True
    # Branch/call/ret and unsupported implicit-state instructions.
    if m in ("call", "callq", "ret", "retq", "jmp", "jmpq", "leave") or \
            m.startswith("j") or m in ("push", "pushq", "pushw", "pop",
                                       "popq", "popw"):
        raise UnsupportedSemantics(f"control-flow/stack instruction {m}")

    base_m = _scalar_base_mnemonic(m)
    # mov family (including movabs and AT&T size-suffixed movb/movw/movl/movq)
    if base_m == "mov" and len(ops) == 2:
        dst, src = ops[1], ops[0]
        w = _mov_width(insn)
        val = _read_operand(st, src, w)
        _write_operand(st, dst, w, val)
        if m.startswith("movabs") and w != 64:
            raise UnsupportedSemantics("movabs width")
        return True

    # movzx / movsx family
    ext = _movx_spec(m)
    if ext is not None and len(ops) == 2:
        src_w, dst_w, signed = ext
        v = _read_operand(st, ops[0], src_w, signed=signed)
        v = bv.sext(v, dst_w) if signed else bv.zext(v, dst_w)
        _write_operand(st, ops[1], dst_w, v)
        return True

    if base_m == "lea" and len(ops) == 2:
        dst, memop = ops[1], _unwrap(ops[0])
        if not isinstance(memop, Mem):
            raise UnsupportedSemantics("lea without memory operand")
        w = _operand_width(insn)
        addr = _mem_addr(st, memop)
        if w < 64:
            addr = bv.slice_(addr, 0, w)
        _write_operand(st, dst, w, addr)
        return True

    base, cc = _split_cc(m)
    if base == "cmov" and len(ops) == 2:
        w = _operand_width(insn)
        old = _read_operand(st, ops[1], w)
        src = _read_operand(st, ops[0], w)
        cond = _cond(st, cc)
        _write_operand(st, ops[1], w, bv.ite(cond, src, old))
        return True
    if base == "set" and len(ops) == 1:
        cond = _cond(st, cc)
        _write_operand(st, ops[0], 8, cond)
        return True

    # arithmetic forms
    if m in ("add", "sub", "adc", "sbb", "and", "or", "xor", "cmp", "test") \
            and len(ops) == 2:
        w = _operand_width(insn)
        if m in ("cmp", "test"):
            a = _read_operand(st, ops[1], w)
            b = _read_operand(st, ops[0], w)
            dst = None
        else:
            a = _read_operand(st, ops[1], w)
            b = _read_operand(st, ops[0], w)
            dst = ops[1]
        if m in ("and", "or", "xor", "test"):
            res = _logic(m, a, b)
            if dst is not None:
                _write_operand(st, dst, w, res)
            _set_logic_flags(st, res)
            return True
        sub = m in ("sub", "sbb", "cmp")
        cin = const(1, 0)
        if m in ("adc", "sbb"):
            cin = st.flag("cf")
        res = bv.sub(a, b) if sub else bv.add(a, b)
        if m in ("adc", "sbb"):
            res = bv.sub(res, cin) if sub else bv.add(res, cin)
        if dst is not None:
            _write_operand(st, dst, w, res)
        _arith_flags(st, a, b, cin, res, sub=sub)
        return True

    if m in ("neg", "not", "inc", "dec") and len(ops) == 1:
        w = _operand_width(insn)
        a = _read_operand(st, ops[0], w)
        if m == "not":
            res = bv.not_(a)
            _write_operand(st, ops[0], w, res)
            return True
        if m == "neg":
            res = bv.sub(const(w, 0), a)
            _write_operand(st, ops[0], w, res)
            _arith_flags(st, const(w, 0), a, const(1, 0), res, sub=True)
            st.flags["cf"] = bv.ne(a, const(w, 0))
            st.flags["of"] = bv.eq(a, const(w, 1 << (w - 1)))
            return True
        one = const(w, 1)
        sub = (m == "dec")
        res = bv.sub(a, one) if sub else bv.add(a, one)
        _write_operand(st, ops[0], w, res)
        old_cf = st.flag("cf")
        _arith_flags(st, a, one, const(1, 0), res, sub=sub)
        st.flags["cf"] = old_cf
        return True

    if m in ("shl", "sal", "shr", "sar", "rol", "ror") and len(ops) == 2:
        return _eval_shift(st, insn, m)

    if m in ("imul", "mul") and len(ops) in (2, 3):
        w = _operand_width(insn)
        if len(ops) == 3:
            if not isinstance(ops[0], Imm):
                raise UnsupportedSemantics("3-operand imul with non-immediate")
            a = _read_operand(st, ops[1], w)
            b = const(w, ops[0].value)
            dst = ops[2]
        else:
            a = _read_operand(st, ops[1], w)
            b = _read_operand(st, ops[0], w)
            dst = ops[1]
        if m == "imul":
            res = bv.mul(a, b)
            _write_operand(st, dst, w, res)
            w2 = w * 2
            full = bv.mul(bv.sext(a, w2), bv.sext(b, w2))
            ov = bv.ne(full, bv.sext(res, w2))
            st.flags["cf"] = ov
            st.flags["of"] = ov
            st.flags["sf"] = _undef(st, "sf")
            st.flags["zf"] = _undef(st, "zf")
            st.flags["af"] = _undef(st, "af")
            st.flags["pf"] = _undef(st, "pf")
            return True
        raise UnsupportedSemantics("one-operand mul implicit rdx:rax")

    if m in ("cqto", "cqo", "cltd", "cdq", "cltq", "cdqe", "cwtl", "cwde"):
        # Implicit sign-extension forms.
        if m in ("cqto", "cqo"):
            a = st.reg("rax")
            st.regs["rdx"] = bv.sar(a, const(64, 63)) if False else \
                bv.ite(bv.slice_(a, 63, 1), const(64, bv.mask(64)),
                       const(64, 0))
            return True
        if m in ("cltd", "cdq"):
            a = _reg_width_expr(st, "eax")
            st.regs["rdx"] = bv.zext(
                bv.ite(bv.slice_(a, 31, 1), const(32, bv.mask(32)),
                       const(32, 0)), 64)
            return True
        if m in ("cltq", "cdqe"):
            a = _reg_width_expr(st, "eax")
            st.regs["rax"] = bv.sext(a, 64)
            return True
        if m in ("cwtl", "cwde"):
            a = _reg_width_expr(st, "ax")
            st.regs["rax"] = bv.zext(bv.sext(a, 32), 64)
            return True
    return False


def _logic(m: str, a: Expr, b: Expr) -> Expr:
    if m == "and":
        return bv.and_(a, b)
    if m == "or":
        return bv.or_(a, b)
    if m == "xor":
        return bv.xor(a, b)
    if m == "test":
        return bv.and_(a, b)
    raise UnsupportedSemantics(m)


def _scalar_base_mnemonic(m: str) -> str:
    """Strip an AT&T operand-size suffix from a scalar mnemonic."""
    if m.startswith("movabs"):
        return "mov"
    if m.endswith(("b", "w", "l", "q")) and len(m) > 1:
        base = m[:-1]
        if base in _SCALAR_BASES or base in ("adc", "sbb", "neg", "not",
                                             "inc", "dec", "cmp", "test",
                                             "lea", "push", "pop", "xchg",
                                             "cmov", "set", "movabs"):
            return base
    return m


def _mov_width(insn: Insn) -> int:
    m = insn.mnemonic
    if m.startswith("movabs"):
        return 64
    suffix = {"movb": 8, "movw": 16, "movl": 32, "movq": 64}.get(m)
    if suffix is not None:
        return suffix
    ops = insn.operands
    for op in (ops[-1], ops[0]):
        inner = _unwrap(op)
        if isinstance(inner, Reg):
            if inner.name.startswith(("xmm", "ymm", "zmm")):
                raise UnsupportedSemantics("vector mov in scalar path")
            return _reg_bits(inner.name)
    # memory + immediate with no suffix cannot determine width
    raise UnsupportedSemantics("cannot infer mov width")


def _movx_spec(m: str):
    table = {
        "movzbl": (8, 32, False), "movzwl": (16, 32, False),
        "movzbq": (8, 64, False), "movzwq": (16, 64, False),
        "movsbl": (8, 32, True), "movswl": (16, 32, True),
        "movsbq": (8, 64, True), "movswq": (16, 64, True),
        "movslq": (32, 64, True),
    }
    return table.get(m)


def _split_cc(m: str):
    if m.startswith("cmov"):
        return "cmov", m[4:]
    if m.startswith("set"):
        return "set", m[3:]
    return None, None


def _eval_shift(st: SymState, insn: Insn, m: str) -> bool:
    ops = insn.operands
    if len(ops) != 2 or not isinstance(ops[0], Imm):
        raise UnsupportedSemantics("variable shift count is not modelled")
    w = _operand_width(insn)
    dst = ops[1]
    a = _read_operand(st, dst, w)
    raw = ops[0].value
    cnt = raw & (63 if w == 64 else 31)
    if cnt == 0:
        return True
    if m in ("shl", "sal"):
        res = bv.shl(a, const(w, cnt))
        # Intel SDM: CF is undefined for SHL/SAL when count >= operand size.
        cf = (bv.slice_(a, w - cnt, 1) if cnt < w
              else _undef(st, "cf"))
        if cnt == 1:
            of = bv.xor(bv.slice_(res, w - 1, 1), cf)
        else:
            of = _undef(st, "of")
    elif m == "shr":
        res = bv.shr(a, const(w, cnt))
        # Likewise CF is undefined for SHR when count >= operand size.
        cf = (bv.slice_(a, cnt - 1, 1) if cnt < w
              else _undef(st, "cf"))
        if cnt == 1:
            of = bv.slice_(a, w - 1, 1)
        else:
            of = _undef(st, "of")
    elif m == "sar":
        if cnt >= w:
            # SAR remains defined: every result bit and CF equal the sign bit.
            sign = bv.slice_(a, w - 1, 1)
            res = bv.ite(sign, const(w, bv.mask(w)), const(w, 0))
            cf = sign
        else:
            res = bv.sar(a, const(w, cnt))
            cf = bv.slice_(a, cnt - 1, 1)
        of = const(1, 0) if cnt == 1 else _undef(st, "of")
    elif m == "rol":
        res = bv.rol(a, const(w, cnt))
        cf = bv.slice_(res, 0, 1)
        of = (bv.xor(bv.slice_(res, w - 1, 1), cf) if cnt == 1
              else _undef(st, "of"))
    elif m == "ror":
        res = bv.ror(a, const(w, cnt))
        cf = bv.slice_(res, w - 1, 1)
        of = (bv.xor(bv.slice_(res, w - 1, 1),
                     bv.slice_(res, w - 2, 1)) if cnt == 1
              else _undef(st, "of"))
    else:
        raise UnsupportedSemantics(m)
    _write_operand(st, dst, w, res)
    st.flags["cf"] = cf
    st.flags["of"] = of
    st.flags["af"] = _undef(st, "af")
    st.flags["zf"] = bv.eq(res, const(w, 0))
    st.flags["sf"] = bv.slice_(res, w - 1, 1)
    st.flags["pf"] = bv.parity(bv.slice_(res, 0, 8) if w >= 8
                               else bv.zext(res, 8))
    return True


# ---------------------------------------------------------- SIMD semantics --

_BITWISE_PACKED = {
    "pxor": "xor", "pand": "and", "por": "or", "pandn": "andn",
    "xorps": "xor", "xorpd": "xor", "andps": "and", "andpd": "and",
    "orps": "or", "orpd": "or", "andnps": "andn", "andnpd": "andn",
    # EVEX packed bitwise forms (d/q suffix selects element width; bitwise
    # result is identical over the vector's bits).
    "pandd": "and", "pandq": "and", "pord": "or", "porq": "or",
    "pxord": "xor", "pxorq": "xor", "pandnd": "andn", "pandnq": "andn",
}

_AES_FUNCS = {
    "aesenc": "aesenc", "aesdec": "aesdec",
    "aesenclast": "aesenclast", "aesdeclast": "aesdeclast",
}

_INT_LANE: dict[str, int] = {}
for _m in ("paddb", "psubb", "paddsb", "psubsb", "paddusb", "psubusb",
           "pcmpeqb", "pcmpgtb", "pminub", "pmaxub", "pminsb", "pmaxsb",
           "pavgb"):
    _INT_LANE[_m] = 8
for _m in ("paddw", "psubw", "paddsw", "psubsw", "paddusw", "psubusw",
           "pcmpeqw", "pcmpgtw", "pmullw", "pmulhw", "pmulhuw",
           "pminuw", "pmaxuw", "pminsw", "pmaxsw", "pavgw"):
    _INT_LANE[_m] = 16
for _m in ("paddd", "psubd", "pcmpeqd", "pcmpgtd", "pmulld", "pminud",
           "pmaxud", "pminsd", "pmaxsd", "pslld", "psrld", "psrad"):
    _INT_LANE[_m] = 32
for _m in ("paddq", "psubq", "pcmpeqq", "pcmpgtq", "pmuludq", "pmuldq",
           "pminuq", "pmaxuq", "pminsq", "pmaxsq"):
    _INT_LANE[_m] = 64

_FP_LANE: dict[str, tuple[int, str]] = {}
for _base in ("addps", "subps", "mulps", "divps", "maxps", "minps",
              "addpd", "subpd", "mulpd", "divpd", "maxpd", "minpd",
              "addss", "subss", "mulss", "divss", "maxss", "minss",
              "addsd", "subsd", "mulsd", "divsd", "maxsd", "minsd"):
    if _base.endswith("pd"):
        _FP_LANE[_base] = (64, "pd")
    elif _base.endswith("sd"):
        _FP_LANE[_base] = (64, "sd")
    elif _base.endswith("ss"):
        _FP_LANE[_base] = (32, "ss")
    else:
        _FP_LANE[_base] = (32, "ps")

_FP_UNARY_PACKED: dict[str, int] = {
    "sqrtps": 32, "sqrtpd": 64, "rcpps": 32, "rsqrtps": 32,
    "roundps": 32, "roundpd": 64,
}
_FP_UNARY_SCALAR: dict[str, int] = {"sqrtss": 32, "sqrtsd": 64}

_FMA_RE = ("vfmadd", "vfmsub", "vfnmadd", "vfnmsub", "vfmaddsub",
           "vfmsubadd")


def _vec_width(insn: Insn) -> int:
    for op in reversed(insn.operands):
        inner = _unwrap(op)
        if isinstance(inner, Reg):
            if inner.name.startswith("zmm"):
                return 512
            if inner.name.startswith("ymm"):
                return 256
            if inner.name.startswith("xmm"):
                return 128
    return 128


def _lane_width(m: str, vl: int) -> int:
    base = m[1:] if m.startswith("v") else m
    if base in _INT_LANE:
        return _INT_LANE[base]
    if base in _FP_LANE:
        return _FP_LANE[base][0]
    if base.endswith(("ps", "ss")):
        return 32
    if base.endswith(("pd", "sd")):
        return 64
    return vl


def _lanes(v: Expr, w: int):
    return [bv.slice_(v, i * w, w) for i in range(bv.width(v) // w)]


def _from_lanes(lanes, w: int) -> Expr:
    return bv.concat(*lanes)


def _masked_dest(insn: Insn):
    for op in insn.operands:
        if isinstance(op, Decorated) and (op.mask or op.zeroing):
            return op
    return None


def _mask_mxcsr_state(st: SymState, insn: Insn):
    """Symbolic mask value and zeroing mode that gate an FP operation."""
    dec = _masked_dest(insn)
    if dec is None:
        return None
    kname = dec.mask
    if not kname:
        raise UnsupportedSemantics("zeroing decoration lacks mask")
    if not kname.startswith("k"):
        raise UnsupportedSemantics("mask operand is not a k register")
    krs = read_slice(kname)
    kmask_expr = bv.slice_(st.reg(krs.parent), krs.lo, krs.hi - krs.lo + 1)
    return kmask_expr, bool(dec.zeroing)


def _mxcsr_effect(st: SymState, opname: str, operands: tuple[Expr, ...],
                  *, lw: int, mask) -> None:
    """Record the uninterpreted architectural FP-operation -> MXCSR step.

    MXCSR is an observable part of x86 floating-point state (status flags and
    exception state).  Every FP operation therefore consumes the old MXCSR and
    produces a fresh state keyed by the normalized operation, its operands,
    lane width, and masking state.  Equivalent legacy/VEX spellings map to the
    same key, while deleting, substituting, masking differently, or reordering
    operations cannot prove equal.
    """
    old = st.reg("__mxcsr")
    args: list[Expr] = [old, const(32, lw),
                        const(1, 1 if mask is not None else 0)]
    if mask is not None:
        mexpr, zeroing = mask
        args.extend((mexpr, const(1, 1 if zeroing else 0)))
    args.extend(operands)
    st.regs["__mxcsr"] = bv.fop(32, "mxcsr:" + opname, *args)


def _apply_mask(st: SymState, insn: Insn, dst_op, computed: Expr,
                old_dst: Expr, lane_w: int) -> Expr:
    dec = _masked_dest(insn)
    if dec is None:
        return computed
    kname = dec.mask
    if not kname:
        # zeroing without explicit mask is not valid; reject.
        raise UnsupportedSemantics("zeroing decoration lacks mask")
    if not kname.startswith("k"):
        raise UnsupportedSemantics("mask operand is not a k register")
    krs = read_slice(kname)
    kmask_expr = bv.slice_(st.reg(krs.parent), krs.lo, krs.hi - krs.lo + 1)
    n = bv.width(computed) // lane_w
    out = []
    for i in range(n):
        bit = bv.slice_(kmask_expr, i, 1)
        lane = bv.slice_(computed, i * lane_w, lane_w)
        old_lane = bv.slice_(old_dst, i * lane_w, lane_w)
        keep = const(lane_w, 0) if dec.zeroing else old_lane
        out.append(bv.ite(bit, lane, keep))
    return _from_lanes(out, lane_w)


def _vec_source(st: SymState, op, width: int, *, lane_w: int | None = None,
                broadcast: bool = False) -> Expr:
    inner = _unwrap(op)
    if isinstance(inner, Mem):
        return _read_mem(st, inner, width)
    if not isinstance(inner, Reg):
        raise UnsupportedSemantics("vector source must be register/memory")
    val = _reg_width_expr(st, inner.name)
    if bv.width(val) < width:
        val = bv.zext(val, width)
    elif bv.width(val) > width:
        val = bv.slice_(val, 0, width)
    if broadcast and lane_w is not None:
        low = bv.slice_(val, 0, lane_w)
        return bv.concat(*[low] * (width // lane_w))
    return val


def _int_binop(kind: str, a: Expr, b: Expr) -> Expr:
    w = bv.width(a)
    if kind == "add":
        return bv.add(a, b)
    if kind == "sub":
        return bv.sub(a, b)
    if kind == "eq":
        return bv.ite(bv.eq(a, b), const(w, bv.mask(w)), const(w, 0))
    if kind == "gt_s":
        return bv.ite(bv.sgt(a, b), const(w, bv.mask(w)), const(w, 0))
    if kind == "min_u":
        return bv.ite(bv.ult(a, b), a, b)
    if kind == "max_u":
        return bv.ite(bv.ugt(a, b), a, b)
    if kind == "min_s":
        return bv.ite(bv.slt(a, b), a, b)
    if kind == "max_s":
        return bv.ite(bv.sgt(a, b), a, b)
    if kind == "mul_low":
        return bv.mul(a, b)
    if kind == "add_sat_s":
        s = bv.add(a, b)
        sa, sb, sr = (bv.slice_(a, w - 1, 1), bv.slice_(b, w - 1, 1),
                      bv.slice_(s, w - 1, 1))
        ov = bv.and_(bv.eq(sa, sb), bv.ne(sr, sa))
        clamp = const(w, 1 << (w - 1)) if False else None
        pos = const(w, (1 << (w - 1)) - 1)
        neg = const(w, 1 << (w - 1))
        return bv.ite(ov, bv.ite(sa, neg, pos), s)
    if kind == "sub_sat_s":
        s = bv.sub(a, b)
        sa, sb, sr = (bv.slice_(a, w - 1, 1), bv.slice_(b, w - 1, 1),
                      bv.slice_(s, w - 1, 1))
        ov = bv.and_(bv.ne(sa, sb), bv.ne(sr, sa))
        pos = const(w, (1 << (w - 1)) - 1)
        neg = const(w, 1 << (w - 1))
        return bv.ite(ov, bv.ite(sa, neg, pos), s)
    if kind == "add_sat_u":
        s5 = bv.add(bv.zext(a, w + 1), bv.zext(b, w + 1))
        ov = bv.slice_(s5, w, 1)
        return bv.ite(ov, const(w, bv.mask(w)), bv.slice_(s5, 0, w))
    if kind == "sub_sat_u":
        return bv.ite(bv.ult(a, b), const(w, 0), bv.sub(a, b))
    raise UnsupportedSemantics(f"integer vector op {kind}")


def _integer_op(m: str):
    """Map packed integer mnemonic to (kind, lane width) or None."""
    base = m[1:] if m.startswith("v") else m
    if base in _INT_LANE:
        lw = _INT_LANE[base]
        if base.startswith("padd"):
            if "us" in base or "ss" in base or base in ("paddsb", "paddsw",
                                                         "paddusb", "paddusw"):
                if base in ("paddsb", "paddsw"):
                    return _int_binop_factory("add_sat_s"), lw
                if base in ("paddusb", "paddusw"):
                    return _int_binop_factory("add_sat_u"), lw
            return _int_binop_factory("add"), lw
        if base.startswith("psub"):
            if base in ("psubsb", "psubsw"):
                return _int_binop_factory("sub_sat_s"), lw
            if base in ("psubusb", "psubusw"):
                return _int_binop_factory("sub_sat_u"), lw
            return _int_binop_factory("sub"), lw
        if base.startswith("pcmpeq"):
            return _int_binop_factory("eq"), lw
        if base.startswith("pcmpgt"):
            return _int_binop_factory("gt_s"), lw
        if base.startswith("pmin"):
            return _int_binop_factory("min_s" if base.endswith(("sb", "sw",
                                                               "sd", "sq"))
                                     else "min_u"), lw
        if base.startswith("pmax"):
            return _int_binop_factory("max_s" if base.endswith(("sb", "sw",
                                                               "sd", "sq"))
                                     else "max_u"), lw
        if base in ("pmullw", "pmulld"):
            return _int_binop_factory("mul_low"), lw
        if base == "pmuludq":
            return _int_binop_factory("mul_u_dq"), lw
        if base == "pmuldq":
            return _int_binop_factory("mul_s_dq"), lw
        if base in ("pslld", "psrld", "psrad"):
            return _int_binop_factory(base), lw
    return None


def _int_binop_factory(kind: str):
    return kind


def _ternary_logic(a: Expr, b: Expr, c: Expr, table: int) -> Expr:
    """Bitwise ternary truth table with index (a<<2)|(b<<1)|c.

    The result is built in algebraic normal form (XOR of AND monomials), the
    canonical form produced by asmopt.bv for xor/and compositions, so exact
    equivalences between vpternlog and and/xor sequences are proved
    structurally.
    """
    w = bv.width(a)
    coeff = [(table >> i) & 1 for i in range(8)]
    # Mobius transform over GF(2): index bit 2 = a, bit 1 = b, bit 0 = c.
    for var in range(3):
        for mask in range(8):
            if mask & (1 << var):
                coeff[mask] ^= coeff[mask ^ (1 << var)]
    vars_ = (a, b, c)
    terms: list[Expr] = []
    for mask in range(8):
        if not coeff[mask]:
            continue
        factors = [vars_[2 - bit] for bit in range(3) if mask & (1 << bit)]
        if not factors:
            terms.append(const(w, 1))
        else:
            prod = factors[0]
            for f in factors[1:]:
                prod = bv.and_(prod, f)
            terms.append(prod)
    if not terms:
        return const(w, 0)
    res = terms[0]
    for t in terms[1:]:
        res = bv.xor(res, t)
    return res


def _bitwise_lane_width(mnemonic: str) -> int:
    base = mnemonic[1:] if mnemonic.startswith("v") else mnemonic
    if base.endswith(("pd", "q")):
        return 64
    if base.endswith(("ps", "d")):
        return 32
    return 32


def _scalar_vector_move_width(base_m: str) -> int:
    if base_m == "movd":
        return 32
    if base_m == "movq":
        return 64
    raise UnsupportedSemantics("not a scalar vector move")


def _eval_gpr_vector_move(st: SymState, insn: Insn, base_m: str,
                          vex: bool) -> bool:
    """Model MOVD/MOVQ between GPRs, memory, and the low vector lane."""
    ops = insn.operands
    data_w = _scalar_vector_move_width(base_m)
    src, dst = ops[0], ops[1]
    si, di = _unwrap(src), _unwrap(dst)
    if isinstance(si, Reg):
        sp = read_slice(si.name).parent
    else:
        sp = None
    if isinstance(di, Reg):
        dp = read_slice(di.name).parent
    else:
        dp = None
    if "mm" in (sp, dp) or (sp or "").startswith("k") or (dp or "").startswith("k"):
        raise UnsupportedSemantics("MMX/k-register MOVD/MOVQ form")

    def vector_width(name: str) -> int:
        rs = read_slice(name)
        return rs.hi - rs.lo + 1

    if isinstance(si, Mem) and isinstance(di, Mem):
        raise UnsupportedSemantics("memory-memory MOVD/MOVQ")
    def write_low_lane(dst_op, low: Expr) -> None:
        vl = vector_width(dst_op.name)
        if vex:
            new = bv.zext(low, vl)
        else:
            # Legacy MOVD/MOVQ zero the remainder of the 128-bit XMM
            # destination (127:32 or 127:64) and leave bits above 128
            # unchanged.  They never preserve stale high bits in XMM.
            if vl != 128:
                raise UnsupportedSemantics(
                    "legacy MOVD/MOVQ destination must be XMM")
            new = bv.zext(low, 128)
        _write_vec(st, dst_op, new, vex=vex)

    if isinstance(si, Mem):
        val = _read_mem(st, si, data_w)
        if dp and dp.startswith("zmm"):
            write_low_lane(di, val)
            return True
        if dp and dp in GPR_PARENTS:
            _write_operand(st, dst, data_w, val)
            return True
        raise UnsupportedSemantics("unsupported MOVD/MOVQ destination")

    if isinstance(si, Reg) and sp in GPR_PARENTS:
        val = _read_operand(st, src, data_w)
        if dp and dp.startswith("zmm"):
            write_low_lane(di, val)
            return True
        if isinstance(di, Mem):
            _write_operand(st, dst, data_w, val)
            return True
        if dp and dp in GPR_PARENTS:
            _write_operand(st, dst, data_w, val)
            return True
        raise UnsupportedSemantics("unsupported MOVD/MOVQ destination")

    if sp and sp.startswith("zmm"):
        src_val = _vec_source(st, src, max(data_w, vector_width(si.name)))
        low = bv.slice_(src_val, 0, data_w)
        if isinstance(di, Mem):
            _write_operand(st, dst, data_w, low)
            return True
        if dp and dp in GPR_PARENTS:
            _write_operand(st, dst, data_w, low)
            return True
        if dp and dp.startswith("zmm"):
            write_low_lane(di, low)
            return True
    raise UnsupportedSemantics("unmodelled MOVD/MOVQ form")


def _eval_simd(st: SymState, insn: Insn) -> bool:
    m = insn.mnemonic
    ops = insn.operands
    kind_enc = encoding_kind(insn)
    vex = kind_enc in ("vex", "evex")
    if m in ("vzeroupper", "vzeroall"):
        if m == "vzeroall":
            for i in range(16):
                st.regs[f"zmm{i}"] = const(512, 0)
        else:
            for i in range(16):
                parent = f"zmm{i}"
                old = st.reg(parent)
                st.regs[parent] = bv.update(old, 128, 384, const(384, 0))
        return True

    # pure vector moves (packed forms).
    base_m = m[1:] if m.startswith("v") else m
    if base_m in ("movaps", "movups", "movapd", "movupd", "movdqa", "movdqu"):
        if len(ops) != 2:
            raise UnsupportedSemantics("vector move operand count")
        if _masked_dest(insn):
            raise UnsupportedSemantics("masked vector move")
        vl = _vec_width(insn)
        src, dst = ops[0], ops[1]
        dst_inner = _unwrap(dst)
        if isinstance(dst_inner, Mem):
            src_val = _vec_source(st, src, vl)
            _write_operand(st, dst, vl, src_val)
            return True
        src_val = _vec_source(st, src, vl)
        _write_vec(st, dst, src_val, vex=vex)
        return True

    # GPR/memory <-> low vector lane moves.
    if base_m in ("movd", "movq") and any(
            isinstance(_unwrap(o), Reg)
            and read_slice(_unwrap(o).name).parent.startswith(
                ("zmm", "mm", "k"))
            for o in ops):
        if len(ops) != 2:
            raise UnsupportedSemantics("vector scalar move operand count")
        if _masked_dest(insn):
            raise UnsupportedSemantics("masked scalar vector move")
        return _eval_gpr_vector_move(st, insn, base_m, vex)

    # scalar inserted moves/extracts are left unsupported unless exact.
    if m in ("movss", "movsd", "vmovss", "vmovsd"):
        return _eval_scalar_sse_move(st, insn, m, vex)

    # bitwise packed/full vector
    if base_m in _BITWISE_PACKED and len(ops) in (2, 3):
        vl = _vec_width(insn)
        a, b, dst = _binop_operands(st, ops, vl, vex)
        if base_m in ("pxor", "pxord", "pxorq", "xorps", "xorpd"):
            res = bv.xor(a, b)
        elif base_m in ("pand", "pandd", "pandq", "andps", "andpd"):
            res = bv.and_(a, b)
        elif base_m in ("por", "pord", "porq", "orps", "orpd"):
            res = bv.or_(a, b)
        elif base_m in ("pandn", "pandnd", "pandnq", "andnps", "andnpd"):
            # AT&T returns the old destination as `a` and the source as `b`.
            # PANDN/ANDNPS destination semantics are ~a & b.
            res = bv.and_(bv.not_(a), b)
        else:
            raise UnsupportedSemantics(m)
        old_dst = _vec_source(st, dst, vl) if _masked_dest(insn) else None
        if old_dst is not None:
            res = _apply_mask(st, insn, dst, res, old_dst,
                              _bitwise_lane_width(base_m))
        _write_vec(st, dst, res, vex=vex)
        return True

    # AES round instructions, modelled as exact uninterpreted 128-bit lanes.
    aes_name = base_m if base_m in _AES_FUNCS else None
    if aes_name is not None:
        vl = _vec_width(insn)
        lw = 128
        if vex:
            if len(ops) != 3:
                raise UnsupportedSemantics("VEX AES operand count")
            key = _vec_source(st, ops[0], vl)
            state = _vec_source(st, ops[1], vl)
            dst = ops[2]
        else:
            if len(ops) != 2:
                raise UnsupportedSemantics("legacy AES operand count")
            key = _vec_source(st, ops[0], vl)
            dst = ops[1]
            state = _vec_source(st, dst, vl)
        out = []
        for x, y in zip(_lanes(state, lw), _lanes(key, lw)):
            out.append(bv.fop(lw, _AES_FUNCS[aes_name], x, y))
        res = _from_lanes(out, lw)
        old_dst = state if _masked_dest(insn) else None
        if old_dst is not None:
            res = _apply_mask(st, insn, dst, res, old_dst, lw)
        _write_vec(st, dst, res, vex=vex)
        return True

    # PCLMULQDQ is an exact carry-less multiply selected by an immediate.
    # It has no implicit state or flags, so an uninterpreted exact function of
    # (imm, source1-word, source2-word) is sound.
    if base_m in ("pclmulqdq", "pclmullqlqdq", "pclmulhqlqdq",
                  "pclmullqhqdq", "pclmulhqhqdq"):
        vl = _vec_width(insn)
        imm_op = ops[0] if ops and isinstance(ops[0], Imm) else None
        if base_m == "pclmulqdq":
            if imm_op is None:
                raise UnsupportedSemantics("pclmulqdq without immediate")
            imm = imm_op.value & 0xff
            rest = ops[1:]
        else:
            imm = {"pclmullqlqdq": 0x00, "pclmulhqlqdq": 0x01,
                   "pclmullqhqdq": 0x10, "pclmulhqhqdq": 0x11}[base_m]
            rest = ops
        if vex:
            if len(rest) != 3:
                raise UnsupportedSemantics("VEX pclmul operand count")
            a = _vec_source(st, rest[1], vl)
            b = _vec_source(st, rest[0], vl)
            dst = rest[2]
        else:
            if len(rest) != 2:
                raise UnsupportedSemantics("legacy pclmul operand count")
            b = _vec_source(st, rest[0], vl)
            dst = rest[1]
            a = _vec_source(st, dst, vl)
        # Select the low/high 64-bit half of each source.  In this model `a`
        # is the legacy destination/VEX src1 and `b` the other source; imm bit
        # 0 selects a's half and bit 4 selects b's half.
        a_lo = (imm >> 0) & 1
        b_lo = (imm >> 4) & 1
        res_lanes = []
        a_blocks = _lanes(a, 128)
        b_blocks = _lanes(b, 128)
        for x, y in zip(a_blocks, b_blocks):
            xh = bv.slice_(x, 0 if a_lo else 64, 64)
            yh = bv.slice_(y, 0 if b_lo else 64, 64)
            res_lanes.append(bv.fop(128, f"pclmul:{imm & 0x11}", xh, yh))
        res = _from_lanes(res_lanes, 128)
        if _masked_dest(insn):
            old_dst = _vec_source(st, dst, vl)
            res = _apply_mask(st, insn, dst, res, old_dst, 128)
        _write_vec(st, dst, res, vex=vex)
        return True

    # VPTERNLOGD/Q exact bitwise truth-table semantics.
    if base_m in ("pternlogd", "pternlogq"):
        if len(ops) != 4 or not isinstance(ops[0], Imm):
            raise UnsupportedSemantics("vpternlog operand form")
        lw = 32 if base_m == "pternlogd" else 64
        vl = _vec_width(insn)
        table = ops[0].value & 0xff
        src2 = _vec_source(st, ops[1], vl)
        src1 = _vec_source(st, ops[2], vl)
        dst = ops[3]
        old = _vec_source(st, dst, vl)
        res = _ternary_logic(old, src1, src2, table)
        if _masked_dest(insn):
            res = _apply_mask(st, insn, dst, res, old, lw)
        _write_vec(st, dst, res, vex=True)
        return True

    # packed integer binary ops
    iop = _integer_op(m)
    if iop is not None and len(ops) in (2, 3):
        kind, lw = iop
        vl = _vec_width(insn)
        if kind in ("pslld", "psrld", "psrad"):
            # AT&T: $imm, src, dst for VEX and $imm, dst for legacy.
            if len(ops) == 2:
                src_op, dst_op = ops[1], ops[1]
            elif len(ops) == 3 and vex:
                src_op, dst_op = ops[1], ops[2]
            else:
                raise UnsupportedSemantics("packed shift operand form")
            if not isinstance(ops[0], Imm):
                raise UnsupportedSemantics("variable packed shift")
            cnt = ops[0].value
            if not (0 <= cnt < lw):
                raise UnsupportedSemantics("packed shift count outside lane")
            src = _vec_source(st, src_op, vl)
            lanes = _lanes(src, lw)
            if kind == "pslld":
                new = [bv.shl(x, const(lw, cnt)) for x in lanes]
            elif kind == "psrld":
                new = [bv.shr(x, const(lw, cnt)) for x in lanes]
            else:
                new = [bv.sar(x, const(lw, cnt)) for x in lanes]
            res = _from_lanes(new, lw)
            if _masked_dest(insn):
                old_dst = _vec_source(st, dst_op, vl)
                res = _apply_mask(st, insn, dst_op, res, old_dst, lw)
            _write_vec(st, dst_op, res, vex=vex)
            return True

        a, b, dst = _binop_operands(st, ops, vl, vex)
        old_dst = _vec_source(st, dst, vl) if _masked_dest(insn) else None
        if kind in ("mul_u_dq", "mul_s_dq"):
            # even 32-bit lanes -> 64-bit product
            lanes_a, lanes_b = _lanes(a, 32), _lanes(b, 32)
            out = []
            for i in range(0, len(lanes_a), 2):
                # pmuludq uses even 32-bit lanes (indices 0,2,...) zero extended
                ea = lanes_a[i]
                eb = lanes_b[i]
                if kind == "mul_u_dq":
                    out.append(bv.mul(bv.zext(ea, 64), bv.zext(eb, 64)))
                else:
                    out.append(bv.mul(bv.sext(ea, 64), bv.sext(eb, 64)))
            res = _from_lanes(out, 64)
        else:
            res = _apply_lane_binop(kind, a, b, lw)
        if old_dst is not None:
            res = _apply_mask(st, insn, dst, res, old_dst, lw)
        # 128-bit legacy pxor with dst xmm keeps upper; write VL bits
        _write_vec(st, dst, res, vex=vex)
        return True

    # packed FP unary operations (sqrt/rcp/rsqrt/round): exactly two operands
    # for sqrt/rcp/rsqrt (legacy or VEX), or imm,src,dst for round.
    base = base_m
    if base in ("sqrtps", "sqrtpd", "rcpps", "rsqrtps"):
        if len(ops) != 2:
            raise UnsupportedSemantics("packed unary FP requires two operands")
        lw = _FP_UNARY_PACKED[base]
        vl = _vec_width(insn)
        src = ops[0]
        dst = ops[1]
        a = _vec_source(st, src, vl)
        mask_state = _mask_mxcsr_state(st, insn)
        res = _apply_fp_unary(st, base, a, lw, mask=mask_state)
        if mask_state is not None:
            old_dst = _vec_source(st, dst, vl)
            res = _apply_mask(st, insn, dst, res, old_dst, lw)
        _write_vec(st, dst, res, vex=vex)
        return True

    if base in ("roundps", "roundpd"):
        if len(ops) != 3 or not isinstance(ops[0], Imm):
            raise UnsupportedSemantics("roundps/pd require imm,src,dst")
        lw = _FP_UNARY_PACKED[base]
        vl = _vec_width(insn)
        imm = ops[0].value & 0xff
        a = _vec_source(st, ops[1], vl)
        dst = ops[2]
        mask_state = _mask_mxcsr_state(st, insn)
        res = _apply_fp_unary(st, base, a, lw, imm, mask=mask_state)
        if mask_state is not None:
            old_dst = _vec_source(st, dst, vl)
            res = _apply_mask(st, insn, dst, res, old_dst, lw)
        _write_vec(st, dst, res, vex=vex)
        return True

    # packed FP arithmetic (non-scalar; scalar handled separately)
    if base in _FP_LANE and not base.endswith(("ss", "sd")) and len(ops) in (2, 3):
        lw, tag = _FP_LANE[base]
        vl = _vec_width(insn)
        a, b, dst = _binop_operands(st, ops, vl, vex)
        mask_state = _mask_mxcsr_state(st, insn)
        res = _apply_fp_lane(st, base, a, b, lw, mask=mask_state)
        old_dst = _vec_source(st, dst, vl) if mask_state is not None else None
        if old_dst is not None:
            res = _apply_mask(st, insn, dst, res, old_dst, lw)
        _write_vec(st, dst, res, vex=vex)
        return True

    # scalar SSE/AVX FP arithmetic
    if base in _FP_LANE and base.endswith(("ss", "sd")):
        return _eval_scalar_fp(st, insn, base, vex)

    # broadcast
    if base_m in ("pbroadcastb", "pbroadcastw", "pbroadcastd", "pbroadcastq"):
        if len(ops) != 2:
            raise UnsupportedSemantics("broadcast operand count")
        if _masked_dest(insn):
            raise UnsupportedSemantics("masked broadcast")
        lw = {"b": 8, "w": 16, "d": 32, "q": 64}[base_m[-1]]
        vl = _vec_width(insn)
        src = ops[0]
        inner = _unwrap(src)
        if isinstance(inner, Reg):
            val = _vec_source(st, src, lw)
        elif isinstance(inner, Mem):
            val = _read_mem(st, inner, lw)
        else:
            raise UnsupportedSemantics("broadcast source")
        res = bv.concat(*[val] * (vl // lw))
        _write_vec(st, ops[1], res, vex=vex)
        return True

    # pshufd/vpshufd immediate shuffle
    if base_m == "pshufd" and len(ops) == 3 and isinstance(ops[0], Imm):
        if _masked_dest(insn):
            raise UnsupportedSemantics("masked pshufd")
        vl = _vec_width(insn)
        src = _vec_source(st, ops[1], vl)
        imm = ops[0].value
        lanes = _lanes(src, 32)
        out = [lanes[(imm >> (2 * i)) & 3] for i in range(vl // 32)]
        res = _from_lanes(out, 32)
        _write_vec(st, ops[2], res, vex=vex)
        return True

    # FMA forms
    if m.startswith(_FMA_RE) and len(ops) == 3:
        return _eval_fma(st, insn, m, vex)

    # extracts / inserts / punpck / pack / pshufb: exact uninterpreted only
    # if same instruction? We leave them unsupported for soundness.
    return False


def _binop_operands(st: SymState, ops, vl: int, vex: bool):
    """Return (lhs, rhs, dst_operand) with AT&T source/destination order."""
    if vex and len(ops) == 3:
        # VEX AT&T: src2, src1, dst -> Intel dst = src1 OP src2
        rhs = _vec_source(st, ops[0], vl)
        lhs = _vec_source(st, ops[1], vl)
        dst = ops[2]
        return lhs, rhs, dst
    if vex and len(ops) == 2:
        # two-operand VEX (e.g. vmov/vbroadcast) handled elsewhere; for
        # bitwise forms VEX always has 3.
        raise UnsupportedSemantics("unexpected 2-operand VEX binary op")
    # legacy AT&T: src, dst; dest is also lhs
    src = _vec_source(st, ops[0], vl)
    dst = ops[1]
    old = _vec_source(st, dst, vl)
    return old, src, dst


def _apply_lane_binop(kind: str, a: Expr, b: Expr, lw: int) -> Expr:
    la, lb = _lanes(a, lw), _lanes(b, lw)
    if len(la) != len(lb):
        raise UnsupportedSemantics("vector lane count mismatch")
    return _from_lanes([_int_binop(kind, x, y) for x, y in zip(la, lb)], lw)


def _apply_fp_lane(st: SymState, name: str, a: Expr, b: Expr,
                   lw: int, *, mask=None) -> Expr:
    if name in _FP_UNARY_PACKED:
        raise UnsupportedSemantics(f"unary FP op {name} used as binary")
    la, lb = _lanes(a, lw), _lanes(b, lw)
    mxcsr = st.reg("__mxcsr")
    out = [bv.fop(lw, "fp:" + name, x, y, mxcsr)
           for x, y in zip(la, lb)]
    _mxcsr_effect(st, name, (a, b), lw=lw, mask=mask)
    return _from_lanes(out, lw)


def _apply_fp_unary(st: SymState, name: str, a: Expr, lw: int,
                    imm: int | None = None, *, mask=None) -> Expr:
    mxcsr = st.reg("__mxcsr")
    opname = "fp:" + name
    keyname = name
    if imm is not None:
        suffix = f":imm{imm & 0xff:02x}"
        opname += suffix
        keyname += suffix
    out = [bv.fop(lw, opname, x, mxcsr) for x in _lanes(a, lw)]
    _mxcsr_effect(st, keyname, (a,), lw=lw, mask=mask)
    return _from_lanes(out, lw)


def _eval_scalar_fp(st: SymState, insn: Insn, base: str, vex: bool) -> bool:
    if _masked_dest(insn):
        raise UnsupportedSemantics("masked scalar FP operation")
    ops = insn.operands
    lw = _FP_UNARY_SCALAR.get(base, _FP_LANE.get(base, (0, None))[0])
    if not lw:
        raise UnsupportedSemantics(f"unmodelled scalar FP op {base}")
    vl = _vec_width(insn)
    mxcsr = st.reg("__mxcsr")
    unary = base in _FP_UNARY_SCALAR
    if vex:
        if len(ops) != 3:
            raise UnsupportedSemantics("VEX scalar FP operand count")
        rhs = _vec_source(st, ops[0], vl)
        lhs_vec = _vec_source(st, ops[1], vl)
        dst = ops[2]
        if unary:
            # AT&T VEX unary scalar: src2 (computed lane), src1 (upper merge),
            # dst.  The first operand supplies the value to sqrt.
            x = bv.slice_(rhs, 0, lw)
            res_scalar = bv.fop(lw, "fp:" + base, x, mxcsr)
            _mxcsr_effect(st, base, (x,), lw=lw, mask=None)
        else:
            x = bv.slice_(lhs_vec, 0, lw)
            y = bv.slice_(rhs, 0, lw)
            res_scalar = bv.fop(lw, "fp:" + base, x, y, mxcsr)
            _mxcsr_effect(st, base, (x, y), lw=lw, mask=None)
        # VEX scalar: bits VL-1:lw come from src1 (AT&T ops[1]), upper zero.
        upper = bv.slice_(lhs_vec, lw, vl - lw)
        res = bv.concat(res_scalar, upper)
        _write_vec(st, dst, res, vex=True)
        return True
    if len(ops) != 2:
        raise UnsupportedSemantics("legacy scalar FP operand count")
    src = _vec_source(st, ops[0], vl)
    dst = ops[1]
    old = _vec_source(st, dst, vl)
    y = bv.slice_(src, 0, lw)
    if unary:
        res_scalar = bv.fop(lw, "fp:" + base, y, mxcsr)
        _mxcsr_effect(st, base, (y,), lw=lw, mask=None)
    else:
        x = bv.slice_(old, 0, lw)
        res_scalar = bv.fop(lw, "fp:" + base, x, y, mxcsr)
        _mxcsr_effect(st, base, (x, y), lw=lw, mask=None)
    # Destination low lane is computed; upper lanes of the destination are
    # preserved for legacy scalar SSE.
    upper = bv.slice_(old, lw, vl - lw)
    res = bv.concat(res_scalar, upper)
    _write_vec(st, dst, res, vex=False)
    return True


def _eval_scalar_sse_move(st: SymState, insn: Insn, m: str,
                          vex: bool) -> bool:
    if _masked_dest(insn):
        raise UnsupportedSemantics("masked scalar SSE move")
    ops = insn.operands
    lw = 64 if m.endswith("sd") else 32
    if m in ("movss", "movsd"):
        if len(ops) != 2:
            raise UnsupportedSemantics("scalar move operand count")
        src, dst = ops[0], ops[1]
        di = _unwrap(dst)
        if isinstance(di, Mem):
            val = _vec_source(st, src, lw)
            _write_operand(st, dst, lw, val)
            return True
        si = _unwrap(src)
        if isinstance(si, Mem):
            val = _read_mem(st, si, lw)
            # legacy memory->xmm clears bits 127:lw
            _write_vec(st, dst, bv.zext(val, 128), vex=False)
            return True
        srcv = _vec_source(st, src, 128)
        old = _vec_source(st, dst, 128)
        # legacy reg-reg scalar move preserves bits 127:lw
        new = bv.update(old, 0, lw, bv.slice_(srcv, 0, lw))
        _write_vec(st, dst, new, vex=False)
        return True
    # VEX vmovss/vmovsd
    if len(ops) == 3:
        src2, src1, dst = ops
        if isinstance(_unwrap(src2), Mem):
            val = _read_mem(st, _unwrap(src2), lw)
            if isinstance(_unwrap(dst), Mem):
                raise UnsupportedSemantics("memory-memory move")
            # vmovss m32,xmm1,xmm2: bits lw-1:0 = mem, bits127:lw = src1
            s1 = _vec_source(st, src1, 128)
            new = bv.concat(val, bv.slice_(s1, lw, 128 - lw))
            _write_vec(st, dst, new, vex=True)
            return True
        s2 = _vec_source(st, src2, 128)
        s1 = _vec_source(st, src1, 128)
        new = bv.concat(bv.slice_(s2, 0, lw), bv.slice_(s1, lw, 128 - lw))
        _write_vec(st, dst, new, vex=True)
        return True
    if len(ops) == 2:
        src, dst = ops
        di = _unwrap(dst)
        if isinstance(di, Mem):
            val = _vec_source(st, src, lw)
            _write_operand(st, dst, lw, val)
            return True
        si = _unwrap(src)
        if isinstance(si, Mem):
            val = _read_mem(st, si, lw)
            _write_vec(st, dst, bv.zext(val, 128), vex=True)
            return True
        srcv = _vec_source(st, src, 128)
        new = bv.zext(bv.slice_(srcv, 0, lw), 128)
        _write_vec(st, dst, new, vex=True)
        return True
    raise UnsupportedSemantics("vmovss/vmovsd operand form")


def _eval_fma(st: SymState, insn: Insn, m: str, vex: bool) -> bool:
    ops = insn.operands
    vl = _vec_width(insn)
    core = m[1:]  # strip v; e.g. fmadd132ps
    # parse 132/213/231 then suffix
    if len(core) < 9 or core[5:8] not in ("132", "213", "231"):
        raise UnsupportedSemantics("FMA mnemonic form")
    order = core[5:8]
    suffix = core[8:]
    if suffix in ("ps",):
        lw = 32
    elif suffix in ("pd",):
        lw = 64
    elif suffix in ("ss", "sd"):
        raise UnsupportedSemantics("scalar FMA")
    else:
        raise UnsupportedSemantics("FMA suffix")
    if len(ops) != 3:
        raise UnsupportedSemantics("FMA operand count")
    old = _vec_source(st, ops[2], vl)
    at0 = _vec_source(st, ops[0], vl)
    at1 = _vec_source(st, ops[1], vl)
    lo, l0, l1 = _lanes(old, lw), _lanes(at0, lw), _lanes(at1, lw)
    out = []
    mxcsr = st.reg("__mxcsr")
    # FMA orders have different operand-to-operation mappings.  Keeping the
    # whole operation uninterpreted by exact order name makes it impossible to
    # silently turn a mul+add into an FMA, while still proving identical FMA
    # rewrites whose operands are canonically equal.
    opname = "fp:fma" + order + suffix
    for d, x, y in zip(lo, l0, l1):
        out.append(bv.fop(lw, opname, d, x, y, mxcsr))
    mask_state = _mask_mxcsr_state(st, insn)
    _mxcsr_effect(st, "fma" + order + suffix, (old, at0, at1),
                  lw=lw, mask=mask_state)
    res = _from_lanes(out, lw)
    if mask_state is not None:
        res = _apply_mask(st, insn, ops[2], res, old, lw)
    _write_vec(st, ops[2], res, vex=vex)
    return True


_ALIGNED_MOVES = frozenset({"movaps", "movapd", "movdqa"})
_SCALAR_SIMD_MEMORY = frozenset({
    "movss", "movsd", "addss", "addsd", "subss", "subsd", "mulss", "mulsd",
    "divss", "divsd", "maxss", "maxsd", "minss", "minsd", "sqrtss", "sqrtsd",
    "rcpss", "rsqrtss", "roundss", "roundsd", "ucomiss", "ucomisd", "comiss",
    "comisd", "cvtsi2ss", "cvtsi2sd", "cvtss2si", "cvtsd2si", "cvttss2si",
    "cvttsd2si", "cvtss2sd", "cvtsd2ss", "movd", "movq",
})


def _has_mem_operand(insn: Insn) -> bool:
    return any(isinstance(_unwrap(o), Mem) for o in insn.operands)


def _has_vector_register(insn: Insn) -> bool:
    for raw in insn.operands:
        op = _unwrap(raw)
        if isinstance(op, Reg) and op.name.startswith(("xmm", "ymm", "zmm")):
            return True
    return False


def _required_alignment(insn: Insn) -> int:
    """Natural alignment required by an instruction's memory operand, or 0.

    Aligned SSE/AVX moves fault on unaligned addresses while unaligned moves
    do not.  Legacy packed SSE memory operands are also alignment-checked.
    Recording this in every MemEvent makes replacing aligned with unaligned
    operations unprovable instead of silently ignoring the fault difference.
    """
    if not _has_mem_operand(insn):
        return 0
    m = insn.mnemonic
    base = m[1:] if m.startswith("v") else m
    if base in _ALIGNED_MOVES:
        if m.startswith("v"):
            return _vec_width(insn) // 8
        return 16
    if base in ("movups", "movupd", "movdqu"):
        return 0
    if not m.startswith("v") and _has_vector_register(insn):
        if base in _SCALAR_SIMD_MEMORY:
            return 0
        return 16
    return 0


def _eval_insn(st: SymState, insn: Insn, idx: int) -> None:
    st.insn_index = idx
    st.mem_align = _required_alignment(insn)
    for p in insn.prefixes:
        if p in ("lock", "rep", "repz", "repnz", "repe", "repne", "data16",
                 "addr32", "bnd", "notrack", "xacquire", "xrelease"):
            raise UnsupportedSemantics(f"prefix {p}")
        if not (p.startswith("rex") or p.startswith("{")):
            raise UnsupportedSemantics(f"prefix {p}")
    if any(isinstance(o, Target) for o in insn.operands):
        raise UnsupportedSemantics("control-flow target operand")
    if encoding_kind(insn) in ("vex", "evex") or any(
            isinstance(o, Reg) and o.name.startswith(("xmm", "ymm", "zmm",
                                                      "mm", "k"))
            for raw in insn.operands
            for o in [_unwrap(raw)]):
        if _eval_simd(st, insn):
            return
        raise UnsupportedSemantics(f"unmodelled SIMD instruction {insn.mnemonic}")
    if _eval_scalar(st, insn, idx):
        return
    raise UnsupportedSemantics(f"unmodelled instruction {insn.mnemonic}")


def semantic_signature(insns, live_out: LiveSet):
    """Canonical symbolic signature over live-outs and memory trace.

    Returns None only when the sequence is genuinely outside the modelled
    subset (or contains undefined execution-local values).  Internal verifier
    bugs are not swallowed and propagate to the caller.
    """
    try:
        st = _execute(tuple(insns), "sig")
    except UnsupportedSemantics:
        return None
    if st.has_undef:
        # Undefined values are execution-local in the verifier.  Signatures are
        # only used to suppress re-verification, so leave undefined-producing
        # sequences unshared and let verify_window decide each one.
        return None
    parts: list = []
    for rs in sorted(live_out.regs, key=lambda s: (s.parent, s.lo, s.hi)):
        w = rs.hi - rs.lo + 1
        try:
            val = bv.slice_(st.reg(rs.parent), rs.lo, w)
        except UnsupportedSemantics:
            return None
        parts.append(("reg", rs.parent, rs.lo, rs.hi, val))
    for flag in sorted(live_out.flags):
        if flag not in _FLAG_NAMES:
            raise UnsupportedSemantics(f"unknown live flag {flag}")
        parts.append(("flag", flag, st.flag(flag)))
    parts.append(("mxcsr", st.reg("__mxcsr")))
    mem = tuple((m.addr, m.width, m.write, m.value, m.insn_index, m.align)
                for m in st.mem)
    return (tuple(parts), mem)


# ----------------------------------------------------------- entry point ---

def _execute(insns: tuple[Insn, ...], tag: str = "run") -> SymState:
    st = SymState(tag)
    for i, insn in enumerate(insns):
        _eval_insn(st, insn, i)
    return st


def _mem_equal(a: list[MemEvent], b: list[MemEvent]) -> tuple[bool, str]:
    if len(a) != len(b):
        return False, f"memory observation count {len(a)} != {len(b)}"
    for i, (x, y) in enumerate(zip(a, b)):
        if x.width != y.width or x.write != y.write:
            return False, f"memory access {i} width/direction differs"
        if x.align != y.align:
            return False, f"memory access {i} alignment requirement differs"
        if x.insn_index != y.insn_index:
            return False, f"memory access {i} moved across an instruction"
        if x.addr != y.addr:
            return False, f"memory access {i} address differs"
        if x.write and x.value != y.value:
            return False, f"store value at access {i} differs"
    return True, ""


def verify_window(original, candidate, live_out: LiveSet, *,
                  relaxed_fp: bool = False) -> VerifyResult:
    """Prove candidate equivalent to original for all inputs on live-out.

    ``relaxed_fp`` is accepted as an explicit mode flag but never enables an
    unproved transformation; it only annotates the reason.  Exact semantics
    remain the default and the only sound acceptance path here.
    """
    original = tuple(original)
    candidate = tuple(candidate)
    try:
        so = _execute(original, "original")
    except UnsupportedSemantics as exc:
        return VerifyResult(False, "not_proved",
                            f"original unsupported: {exc}", True, False)
    except Exception as exc:  # defensive: never accept on verifier failure
        return VerifyResult(False, "not_proved",
                            f"original semantic error: {exc}", True, False)
    try:
        sc = _execute(candidate, "candidate")
    except UnsupportedSemantics as exc:
        return VerifyResult(False, "not_proved",
                            f"candidate unsupported: {exc}", False, True)
    except Exception as exc:
        return VerifyResult(False, "not_proved",
                            f"candidate semantic error: {exc}", False, True)

    ok, why = _mem_equal(so.mem, sc.mem)
    if not ok:
        return VerifyResult(False, "not_proved", why)

    # Live-out register slices, bit-exact over the symbolic input state.
    for rs in sorted(live_out.regs, key=lambda s: (s.parent, s.lo, s.hi)):
        w = rs.hi - rs.lo + 1
        try:
            a = bv.slice_(so.reg(rs.parent), rs.lo, w)
            b = bv.slice_(sc.reg(rs.parent), rs.lo, w)
        except Exception as exc:
            return VerifyResult(False, "not_proved",
                                f"live register {rs.parent}: {exc}")
        if a != b:
            return VerifyResult(
                False, "not_proved",
                f"live register {rs.parent}[{rs.hi}:{rs.lo}] differs "
                f"({a!r} != {b!r})")

    for flag in sorted(live_out.flags):
        if flag not in _FLAG_NAMES:
            return VerifyResult(False, "not_proved",
                                f"unknown live flag {flag}")
        if so.flag(flag) != sc.flag(flag):
            return VerifyResult(False, "not_proved",
                                f"live flag {flag} differs")

    # MXCSR status/exception state is architecturally observable (for example
    # through stmxcsr) and FP operations may trap, so it is always part of the
    # equivalence obligation rather than conditioned on an explicit live flag.
    if so.reg("__mxcsr") != sc.reg("__mxcsr"):
        return VerifyResult(False, "not_proved",
                            "observable MXCSR state differs")

    note = "proved"
    if relaxed_fp:
        note = "proved under exact semantics"
    return VerifyResult(True, "proved", note)


__all__ = ["MemEvent", "SymState", "UnsupportedSemantics", "VerifyResult",
           "semantic_signature", "verify_window"]
