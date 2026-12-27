"""Microarchitecture-aware cost model for candidate instruction sequences.

The model keeps ISA permission (asmopt.isa) and performance data separate.
Only the latter lives here, keyed by a named CPU profile.

For a window the model builds a dependency graph from asmopt.effects and
estimates its execution cost from overlapping bottlenecks, not a sum of
latencies:

* the order-preserving dispatch schedule (front-end issue slots plus data
  dependencies) gives the latency bound of this concrete sequence;
* resource/uop and reciprocal-throughput pressure give the occupancy bound;
* front-end instruction count and code bytes give the decode bound.

The reported modeled cost is ``max(schedule, throughput, front_end)``.  A
candidate is acceptable only when that number is strictly smaller than the
original's (see CostEstimate.strictly_better_than).

Unknown instruction performance is explicit: the estimate is marked
``known=False`` and can never win an acceptance comparison.  This is the
conservative fallback required by the synthesis contract.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from asmopt.cfg import CALLING, CONDITIONAL, RETURNING, UNCONDITIONAL
from asmopt.effects import effects_of
from asmopt.parse import Decorated, Imm, Indirect, Insn, Mem, Reg, Target
from asmopt.regs import RegSlice, read_slice


# --------------------------------------------------------------------------
# Cost records and CPU profiles.
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class InsnCost:
    latency: float
    reciprocal_throughput: float
    uops: float
    resources: tuple[tuple[str, float], ...] = ()
    bytes: int = 4
    certain: bool = True
    source: str = ""

    @property
    def known(self) -> bool:
        return self.certain and math.isfinite(self.latency) and \
            math.isfinite(self.reciprocal_throughput)


@dataclass(frozen=True, slots=True)
class Microarchitecture:
    name: str
    description: str
    issue_width: float
    decode_width: float
    fetch_bytes: float
    resource_capacity: dict[str, float]
    latency: dict[str, InsnCost]
    provenance: str = ""
    hardware_features: frozenset[str] | None = None
    #: Optional CPU-specific data keyed by (mnemonic, width, encoding).
    special: dict[tuple[str, int | None, str], InsnCost] = field(
        default_factory=dict)

    def lookup(self, insn: Insn) -> InsnCost | None:
        key = _cost_key(insn)
        if key is None:
            return None
        # CPU-specific rows are keyed by the full (mnemonic, vector width,
        # encoding) tuple.  Prefer an exact row, then a width-independent row
        # for the same mnemonic/encoding; never substitute an unrelated key.
        for candidate in (key, (key[0], None, key[2])):
            if candidate in self.special:
                return self.special[candidate]
        for table_key in _lookup_keys(insn):
            if table_key in self.latency:
                base = self.latency[table_key]
                # Width/encoding affects uops on narrow 256-bit Zen 1 and
                # EVEX implementations; scale conservatively when the table
                # only has a 128-bit entry.
                width = _vector_width(insn)
                if width == 256 and table_key.startswith("vec:"):
                    u = base.uops * 2
                    return InsnCost(base.latency, max(base.reciprocal_throughput,
                                                      u / 2.0),
                                    u,
                                    tuple((r, n * 2) for r, n in base.resources),
                                    int(base.bytes * 1.5) + 1,
                                    base.certain, base.source)
                if width == 512 and table_key.startswith("vec:"):
                    u = base.uops * 4
                    return InsnCost(base.latency,
                                    max(base.reciprocal_throughput, u / 2.0),
                                    u,
                                    tuple((r, n * 4) for r, n in base.resources),
                                    int(base.bytes * 2) + 2,
                                    base.certain, base.source)
                return base
        return None


# Table keys are deliberately explicit: `vec:<mnemonic>` for vector forms,
# scalar mnemonics without an AT&T size suffix, and a few special memory keys.

def _vector_width(insn: Insn) -> int:
    names: list[str] = []

    def walk(op):
        if isinstance(op, Reg):
            names.append(op.name)
        elif isinstance(op, (Decorated, Indirect)):
            walk(op.inner)
        elif isinstance(op, Mem):
            for p in (op.base, op.index):
                if p:
                    names.append(p)

    for o in insn.operands:
        walk(o)
    if any(n.startswith("zmm") for n in names):
        return 512
    if any(n.startswith("ymm") for n in names):
        return 256
    if any(n.startswith("xmm") for n in names):
        return 128
    if any(n.startswith("mm") for n in names):
        return 64
    return 0


def _encoding(insn: Insn) -> str:
    from asmopt.isa import encoding_kind
    return encoding_kind(insn)


_SCALAR_SUFFIXES = ("b", "w", "l", "q")
_SCALAR_ALIASES = {
    "movabs": "mov",
    "movzbl": "movzx", "movzwl": "movzx", "movzbq": "movzx",
    "movzwq": "movzx", "movslq": "movsxd",
    "movsbl": "movsx", "movswl": "movsx", "movsbq": "movsx",
    "movswq": "movsx",
    "sal": "shl",
    "jmpq": "jmp",
    "callq": "call", "retq": "ret",
    "pushq": "push", "popq": "pop",
}


def _base_mnemonic(mnemonic: str) -> str:
    m = mnemonic
    if m in _SCALAR_ALIASES:
        return _SCALAR_ALIASES[m]
    if m.endswith(_SCALAR_SUFFIXES) and m[:-1] in _KNOWN_SCALAR:
        return m[:-1]
    return m


def _lookup_keys(insn: Insn) -> list[str]:
    m = insn.mnemonic
    width = _vector_width(insn)
    has_mem = any(isinstance(_unwrap(o), Mem) for o in insn.operands)
    keys: list[str] = []
    if width or m.startswith("v") or m in ("pxor", "xorps", "xorpd"):
        keys.append(f"vec:{m}")
        keys.append(f"vec:{_base_mnemonic(m)}")
        if has_mem:
            keys.append(f"vecmem:{m}")
    base = _base_mnemonic(m)
    if has_mem:
        # Direction-specific rows must win over the generic memory row.
        if base in ("mov", "movzx", "movsx", "movsxd"):
            keys.append("mem:load" if _dest_is_reg(insn) else "mem:store")
        keys.append(f"mem:{base}")
    keys.append(base)
    # Scalar forms also use vector-ish key only when vector regs are present.
    return keys


def _dest_is_reg(insn: Insn) -> bool:
    if not insn.operands:
        return False
    return isinstance(_unwrap(insn.operands[-1]), Reg)


def _unwrap(op):
    while isinstance(op, (Decorated, Indirect)):
        op = op.inner
    return op


def _cost_key(insn: Insn) -> tuple[str, int | None, str] | None:
    base = _base_mnemonic(insn.mnemonic)
    if not base:
        return None
    return (base, _vector_width(insn), _encoding(insn))


_KNOWN_SCALAR = frozenset({
    "mov", "lea", "add", "sub", "and", "or", "xor", "adc", "sbb", "neg",
    "not", "inc", "dec", "imul", "mul", "div", "idiv", "shl", "shr", "sar",
    "rol", "ror", "cmp", "test", "nop", "bt", "bts", "btr", "btc", "bsf",
    "bsr", "popcnt", "lzcnt", "tzcnt", "bswap", "xchg", "xadd", "cmpxchg",
    "push", "pop", "call", "jmp", "ret", "leave", "cdq", "cqo", "cltq",
    "set", "cmov", "adcx", "adox", "movbe", "movzx", "movsx", "movsxd",
    "pause", "endbr64", "ud2", "hlt", "syscall", "int3", "prefetchnta",
    "prefetcht0",
})


# --------------------------------------------------------------------------
# Zen 1 (znver1) table.
#
# Values follow published Zen 1 tables (uops.info/Agner Fog as compiled in
# OSACA's znver1 model), with conservative choices where published numbers
# vary by operand form.  `certain=False` rows deliberately force rejection.
# --------------------------------------------------------------------------

def _c(lat: float, rt: float, uops: float, res=(), nbytes: int = 4,
       certain: bool = True, source: str = "Zen1") -> InsnCost:
    return InsnCost(lat, rt, uops, tuple(res), nbytes, certain, source)


_ZEN1_SCALAR: dict[str, InsnCost] = {
    "mov": _c(0.0, 0.25, 0.0, (), 3),          # reg-reg eliminated at rename
    "lea": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "add": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "sub": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "and": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "or": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "xor": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "adc": _c(1.0, 0.50, 1.0, (("alu", 1),), 3),
    "sbb": _c(1.0, 0.50, 1.0, (("alu", 1),), 3),
    "adcx": _c(1.0, 0.50, 1.0, (("alu", 1),), 4),
    "adox": _c(1.0, 0.50, 1.0, (("alu", 1),), 4),
    "not": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "neg": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "inc": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "dec": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "cmp": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "test": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "shl": _c(1.0, 0.50, 1.0, (("shift", 1),), 3),
    "shr": _c(1.0, 0.50, 1.0, (("shift", 1),), 3),
    "sar": _c(1.0, 0.50, 1.0, (("shift", 1),), 3),
    "rol": _c(1.0, 0.50, 1.0, (("shift", 1),), 3),
    "ror": _c(1.0, 0.50, 1.0, (("shift", 1),), 3),
    "imul": _c(3.0, 1.0, 1.0, (("mul", 1),), 4),
    "mul": _c(3.0, 1.0, 2.0, (("mul", 2),), 4),   # implicit rdx:rax
    "div": _c(17.0, 14.0, 2.0, (("div", 2),), 4, False,
              "Zen1 conservative; width-dependent"),
    "idiv": _c(17.0, 14.0, 2.0, (("div", 2),), 4, False,
               "Zen1 conservative; width-dependent"),
    "bsf": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "bsr": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "popcnt": _c(1.0, 0.25, 1.0, (("alu", 1),), 5),
    "lzcnt": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "tzcnt": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "bswap": _c(1.0, 0.25, 1.0, (("alu", 1),), 3),
    "bt": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "bts": _c(1.0, 0.50, 2.0, (("alu", 1),), 4),
    "btr": _c(1.0, 0.50, 2.0, (("alu", 1),), 4),
    "btc": _c(1.0, 0.50, 2.0, (("alu", 1),), 4),
    "xchg": _c(1.0, 0.50, 2.0, (("alu", 2),), 3),
    "xadd": _c(3.0, 1.0, 3.0, (("alu", 2), ("mem", 1)), 4),
    "cmpxchg": _c(5.0, 2.0, 4.0, (("alu", 2),), 4, False,
                  "Zen1 lock/width dependent"),
    "cmov": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "set": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "movzx": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "movsx": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "movsxd": _c(1.0, 0.25, 1.0, (("alu", 1),), 4),
    "movbe": _c(2.0, 1.0, 2.0, (("alu", 1), ("agu", 1)), 5, False,
                "Zen1 generation-dependent"),
    "nop": _c(0.0, 0.25, 1.0, (), 1),
    "push": _c(1.0, 0.50, 1.0, (("agu", 1),), 1),
    "pop": _c(1.0, 0.50, 1.0, (("agu", 1),), 1),
    "leave": _c(1.0, 0.50, 2.0, (("agu", 1),), 1),
    "cdq": _c(1.0, 0.25, 1.0, (("alu", 1),), 1),
    "cqo": _c(1.0, 0.25, 1.0, (("alu", 1),), 2),
    "cltq": _c(1.0, 0.25, 1.0, (("alu", 1),), 2),
    "jmp": _c(1.0, 0.50, 1.0, (("branch", 1),), 2),
    "call": _c(2.0, 1.0, 2.0, (("branch", 1), ("agu", 1)), 5, False,
               "call/ret stack effects are conservative"),
    "ret": _c(2.0, 1.0, 2.0, (("branch", 1), ("agu", 1)), 1, False,
              "call/ret stack effects are conservative"),
    "endbr64": _c(0.0, 0.25, 1.0, (), 4),
    "pause": _c(1.0, 1.0, 1.0, (), 2),
    "prefetchnta": _c(1.0, 0.5, 1.0, (("agu", 1),), 4),
    "prefetcht0": _c(1.0, 0.5, 1.0, (("agu", 1),), 4),
    "ud2": _c(1.0, 1.0, 1.0, (), 2, False, "trapping instruction"),
    "hlt": _c(1.0, 1.0, 1.0, (), 1, False, "trapping instruction"),
    "syscall": _c(1.0, 1.0, 1.0, (), 2, False, "privileged/serializing"),
    "int3": _c(1.0, 1.0, 1.0, (), 1, False, "trapping instruction"),
}

# Conditions (`jcc`, `cmovcc`, `setcc`) all map onto the base rows.
for _cc in tuple(CONDITIONAL):
    _ZEN1_SCALAR.setdefault(_cc, _c(1.0, 0.50, 1.0, (("branch", 1),), 2))
for _cc in ("cmovne", "cmove", "cmovb", "cmova", "cmovl", "cmovg",
            "cmovbe", "cmovae", "cmovs", "cmovns", "cmovo", "cmovno"):
    _ZEN1_SCALAR.setdefault(_cc, _ZEN1_SCALAR["cmov"])
for _cc in ("setne", "sete", "setb", "seta", "setl", "setg", "setbe",
            "setae", "sets", "setns", "seto", "setno"):
    _ZEN1_SCALAR.setdefault(_cc, _ZEN1_SCALAR["set"])

_ZEN1_MEM: dict[str, InsnCost] = {
    "mem:load": _c(4.0, 0.50, 1.0, (("agu", 1),), 6,
                   True, "Zen1 L1 load-use latency 4"),
    "mem:store": _c(1.0, 1.0, 1.0, (("agu", 1), ("store", 1)), 6,
                    True, "Zen1 store-address/data"),
    "mem:mov": _c(4.0, 0.50, 1.0, (("agu", 1),), 6,
                  True, "Zen1 load or store depending on direction"),
}


def _v(lat: float, rt: float, uops: float = 1.0, res=(("fp", 1),),
       nbytes: int = 5, certain: bool = True, source: str = "Zen1") -> InsnCost:
    return InsnCost(lat, rt, uops, tuple(res), nbytes, certain, source)


# 128-bit vector unit rows. 256-bit forms are scaled by Microarchitecture.lookup.
_ZEN1_VEC: dict[str, InsnCost] = {
    "vec:vaddps": _v(3, 0.5, 1, (("fpadd", 1),)),
    "vec:vaddpd": _v(3, 0.5, 1, (("fpadd", 1),)),
    "vec:vsubps": _v(3, 0.5, 1, (("fpadd", 1),)),
    "vec:vsubpd": _v(3, 0.5, 1, (("fpadd", 1),)),
    "vec:vmulps": _v(3, 0.5, 1, (("fpmul", 1),)),
    "vec:vmulpd": _v(3, 0.5, 1, (("fpmul", 1),)),
    "vec:vdivps": _v(10, 5.0, 1, (("fpdiv", 1),), 5, True),
    "vec:vdivpd": _v(10, 5.0, 1, (("fpdiv", 1),), 5, True),
    "vec:vsqrtps": _v(12, 6.0, 1, (("fpdiv", 1),), 5, True),
    "vec:vsqrtpd": _v(12, 6.0, 1, (("fpdiv", 1),), 5, True),
    "vec:vmaxps": _v(3, 0.5, 1, (("fpadd", 1),)),
    "vec:vminps": _v(3, 0.5, 1, (("fpadd", 1),)),
    "vec:vfmadd132ps": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd213ps": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd231ps": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd132pd": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd213pd": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd231pd": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd132ss": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd213ss": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd231ss": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd132sd": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd213sd": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vfmadd231sd": _v(4, 0.5, 1, (("fpmul", 1), ("fpadd", 1))),
    "vec:vpxor": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:pxor": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vxorps": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:xorps": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vxorpd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:xorpd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpand": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:pand": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpor": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:por": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpandn": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:pandn": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vandps": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:andps": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vorps": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:orps": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpaddb": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpaddw": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpaddd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpaddq": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpsubb": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpsubw": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpsubd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpsubq": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:paddd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:paddb": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:paddw": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:paddq": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:psubd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:pcmpeqd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpcmpeqd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpmulld": _v(3, 0.5, 1, (("fpmul", 1),)),
    "vec:pmulld": _v(3, 0.5, 1, (("fpmul", 1),)),
    "vec:vpslld": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpsrld": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpshufd": _v(1, 1.0, 1, (("fpshuf", 1),)),
    "vec:pshufd": _v(1, 1.0, 1, (("fpshuf", 1),)),
    "vec:vpshufb": _v(1, 1.0, 1, (("fpshuf", 1),)),
    "vec:vperm2i128": _v(3, 2.0, 2, (("fpshuf", 2),)),
    "vec:vpbroadcastd": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vpbroadcastq": _v(1, 0.5, 1, (("fpint", 1),)),
    "vec:vmovaps": _v(0, 0.25, 0, (), 4),
    "vec:vmovups": _v(0, 0.25, 0, (), 4),
    "vec:vmovdqa": _v(0, 0.25, 0, (), 4),
    "vec:vmovdqu": _v(0, 0.25, 0, (), 4),
    "vec:vmovd": _v(1, 0.5, 1, (("fpint", 1),), 4),
    "vec:vmovq": _v(1, 0.5, 1, (("fpint", 1),), 4),
    "vec:movaps": _v(0, 0.25, 0, (), 4),
    "vec:movups": _v(0, 0.25, 0, (), 4),
    "vec:movdqa": _v(0, 0.25, 0, (), 4),
    "vec:movdqu": _v(0, 0.25, 0, (), 4),
    "vec:vmovss": _v(1, 0.5, 1, (("fpint", 1),), 5),
    "vec:vmovsd": _v(1, 0.5, 1, (("fpint", 1),), 5),
    "vec:movss": _v(1, 0.5, 1, (("fpint", 1),), 5),
    "vec:movsd": _v(1, 0.5, 1, (("fpint", 1),), 5),
    "vec:vzeroupper": _v(1, 1.0, 1, (("fpint", 1),), 3),
    "vec:vzeroall": _v(1, 1.0, 2, (("fpint", 2),), 3),
    "vec:aesenc": _v(4, 1.0, 2, (("fpmisc", 2),), 5),
    "vec:vaesenc": _v(4, 1.0, 2, (("fpmisc", 2),), 6),
    "vec:pclmulqdq": _v(4, 2.0, 3, (("fpmul", 2), ("fpmisc", 1)), 5),
    "vec:vpclmulqdq": _v(4, 2.0, 3, (("fpmul", 2), ("fpmisc", 1)), 6),
    "vec:vpternlogd": _v(1, 0.5, 1, (("fpint", 1),), 7),
    "vec:vpternlogq": _v(1, 0.5, 1, (("fpint", 1),), 7),
    "vec:vgf2p8affineqb": _v(3, 1.0, 2, (("fpmisc", 2),), 7),
    "vec:vpcmpq": _v(3, 1.0, 1, (("fpint", 1),), 7),
    "vec:vptest": _v(3, 1.0, 2, (("fpint", 2),), 5),
    "vec:ptest": _v(3, 1.0, 2, (("fpint", 2),), 5),
    "vec:comiss": _v(3, 1.0, 2, (("fpadd", 1), ("fpmisc", 1)), 4),
    "vec:ucomiss": _v(3, 1.0, 2, (("fpadd", 1), ("fpmisc", 1)), 4),
    "vec:vcomiss": _v(3, 1.0, 2, (("fpadd", 1), ("fpmisc", 1)), 4),
    "vec:vucomiss": _v(3, 1.0, 2, (("fpadd", 1), ("fpmisc", 1)), 4),
    "vec:vaddss": _v(3, 0.5, 1, (("fpadd", 1),), 5),
    "vec:vaddsd": _v(3, 0.5, 1, (("fpadd", 1),), 5),
    "vec:vsubss": _v(3, 0.5, 1, (("fpadd", 1),), 5),
    "vec:vsubsd": _v(3, 0.5, 1, (("fpadd", 1),), 5),
    "vec:vmulss": _v(3, 0.5, 1, (("fpmul", 1),), 5),
    "vec:vmulsd": _v(3, 0.5, 1, (("fpmul", 1),), 5),
}

_ZEN1_CAPACITY = {
    "alu": 4.0, "agu": 2.0, "shift": 2.0, "mul": 1.0, "div": 1.0,
    "branch": 2.0, "mem": 2.0, "store": 1.0,
    "fpadd": 2.0, "fpmul": 2.0, "fpint": 4.0, "fpshuf": 2.0,
    "fpdiv": 1.0, "fpmisc": 1.0, "fp": 4.0, "fma": 2.0,
}


def _zen1() -> Microarchitecture:
    latency = dict(_ZEN1_SCALAR)
    latency.update(_ZEN1_MEM)
    latency.update(_ZEN1_VEC)
    # packed legacy aliases
    for m, row in list(_ZEN1_VEC.items()):
        if m.startswith("vec:v"):
            legacy = m[5:]
            latency.setdefault(f"vec:{legacy}", row)
    # Common scalar aliases for sizes in AT&T.
    for base, row in list(_ZEN1_SCALAR.items()):
        for suffix in _SCALAR_SUFFIXES:
            latency.setdefault(base + suffix, row)
    return Microarchitecture(
        "znver1",
        "AMD Zen 1 (Ryzen 7 PRO 1700)",
        issue_width=6.0,
        decode_width=4.0,
        fetch_bytes=32.0,
        resource_capacity=dict(_ZEN1_CAPACITY),
        latency=latency,
        provenance=(
            "Zen 1 rows compiled from publicly published uops.info / Agner Fog "
            "measurements (as also used by OSACA). Width/encoding scaling and "
            "rows marked certain=False are conservative, not measured facts."
        ),
        hardware_features=None,
    )


# CPU profiles declare their ISA ceiling explicitly when used together with
# ISAConfig.  Import failures must be visible rather than silently disabling
# the hardware-feature declaration.
from asmopt.isa import LEVELS as _LEVELS

_ZEN1_FEATURES = _LEVELS["avx2"] | frozenset({"fma", "aes", "pclmul"})

_ZEN1 = _zen1()
_ZEN1 = Microarchitecture(
    _ZEN1.name, _ZEN1.description, _ZEN1.issue_width, _ZEN1.decode_width,
    _ZEN1.fetch_bytes, _ZEN1.resource_capacity, _ZEN1.latency,
    _ZEN1.provenance, _ZEN1_FEATURES, _ZEN1.special,
)

# A conservative Skylake-style profile is provided for targets whose exact
# CPU table has not been supplied.  It reuses the structural rows with a
# 4-wide issue/decode machine; only rows explicitly overridden below differ.
def _skylake() -> Microarchitecture:
    latency = dict(_ZEN1.latency)
    overrides = {
        "add": _c(1, 0.25, 1, (("alu", 1),), 3, True, "Skylake"),
        "sub": _c(1, 0.25, 1, (("alu", 1),), 3, True, "Skylake"),
        "and": _c(1, 0.25, 1, (("alu", 1),), 3, True, "Skylake"),
        "or": _c(1, 0.25, 1, (("alu", 1),), 3, True, "Skylake"),
        "xor": _c(1, 0.25, 1, (("alu", 1),), 3, True, "Skylake"),
        "lea": _c(1, 0.5, 1, (("alu", 1),), 4, True, "Skylake"),
        "imul": _c(3, 1.0, 1, (("mul", 1),), 4, True, "Skylake"),
        "vec:vaddps": _v(4, 0.5, 1, (("fpadd", 1),), 5, True, "Skylake"),
        "vec:vaddpd": _v(4, 0.5, 1, (("fpadd", 1),), 5, True, "Skylake"),
        "vec:vmulps": _v(4, 0.5, 1, (("fpmul", 1),), 5, True, "Skylake"),
        "vec:vmulpd": _v(4, 0.5, 1, (("fpmul", 1),), 5, True, "Skylake"),
    }
    for k, row in overrides.items():
        latency[k] = row
    return Microarchitecture(
        "skylake",
        "Intel Skylake-style 4-wide profile (structural fallback)",
        issue_width=4.0,
        decode_width=4.0,
        fetch_bytes=16.0,
        resource_capacity={"alu": 4.0, "agu": 2.0, "shift": 2.0, "mul": 1.0,
                           "div": 1.0, "branch": 2.0, "mem": 2.0,
                           "store": 1.0, "fpadd": 2.0, "fpmul": 2.0,
                           "fpint": 3.0, "fpshuf": 1.0, "fpdiv": 1.0,
                           "fpmisc": 1.0, "fp": 3.0, "fma": 2.0},
        latency=latency,
        provenance=(
            "Skylake fallback: structural rows reuse the conservative table; "
            "only explicitly overridden rows are Skylake-specific."
        ),
        hardware_features=_ZEN1_FEATURES,
    )


_CPUS = {
    "znver1": _ZEN1,
    "zen1": _ZEN1,
    "skylake": _skylake(),
    "generic": _ZEN1,
}


def get_microarchitecture(name: str) -> Microarchitecture:
    key = name.strip().lower()
    if key not in _CPUS:
        raise ValueError(
            f"unknown CPU microarchitecture {name!r}; choose one of "
            f"{', '.join(sorted(_CPUS))}")
    return _CPUS[key]


# --------------------------------------------------------------------------
# Dependency schedule and aggregate cost.
# --------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CostEstimate:
    cycles: float
    critical_path: float
    throughput: float
    front_end: float
    uops: float
    bytes: int
    instruction_count: int
    branch_count: int
    known: bool
    unknown: tuple[str, ...] = ()
    cpu: str = ""

    def strictly_better_than(self, other: "CostEstimate") -> bool:
        if not (self.known and other.known):
            return False
        # Equality (including model-rounding equality) is always rejected.
        return self.cycles < other.cycles - 1e-9

    def summary(self) -> dict[str, object]:
        return {
            "cycles": self.cycles,
            "critical_path": self.critical_path,
            "throughput": self.throughput,
            "front_end": self.front_end,
            "uops": self.uops,
            "bytes": self.bytes,
            "instructions": self.instruction_count,
            "branches": self.branch_count,
            "known": self.known,
            "unknown": self.unknown,
            "cpu": self.cpu,
        }


_BRANCH_MNEMONICS = CONDITIONAL | UNCONDITIONAL | CALLING | RETURNING | {
    "loop", "loope", "loopne", "loopz", "loopnz", "jrcxz", "jecxz",
}


def is_branch(insn: Insn) -> bool:
    m = insn.mnemonic
    return m in _BRANCH_MNEMONICS or (m.startswith("j") and m not in ("jmp",))


def _operand_resource_adjust(cpu: Microarchitecture, insn: Insn,
                             base: InsnCost) -> InsnCost:
    """Charge loads/stores and folded memory operands accurately."""
    has_mem = any(isinstance(_unwrap(o), Mem) for o in insn.operands)
    if not has_mem:
        return base
    base_m = _base_mnemonic(insn.mnemonic)
    # Moves with a memory operand are loads/stores, not zero-latency
    # register-renamed moves.
    if (base_m.startswith("mov") or insn.mnemonic.startswith(("mov", "vmov"))
            or base_m in ("lddqu",)):
        last_is_mem = isinstance(_unwrap(insn.operands[-1]), Mem)
        row = cpu.latency.get("mem:store" if last_is_mem else "mem:load")
        if row is None:
            return base
        return InsnCost(row.latency, row.reciprocal_throughput, row.uops,
                        row.resources, max(base.bytes, row.bytes), row.certain,
                        row.source)
    if base_m in ("lea", "nop"):
        return base
    res = list(base.resources)
    if not any(r == "agu" for r, _ in res):
        res.append(("agu", 1.0))
    u = base.uops + 1.0 if base.uops else base.uops
    lat = max(base.latency, 4.0)
    return InsnCost(lat, max(base.reciprocal_throughput, 0.5), u,
                    tuple(res), max(base.bytes, 5) + 1, base.certain,
                    base.source + " +folded-load(conservative)")


def _instruction_cost(cpu: Microarchitecture, insn: Insn) -> InsnCost | None:
    if insn.mnemonic.startswith("j") and insn.mnemonic not in ("jmp",):
        row = cpu.latency.get("jmp")
        if row is not None:
            return row
    row = cpu.lookup(insn)
    if row is None:
        # cmovcc / setcc fallback; unknown mnemonics stay unknown.
        m = insn.mnemonic
        if m.startswith("cmov"):
            row = cpu.latency.get("cmov")
        elif m.startswith("set"):
            row = cpu.latency.get("set")
    if row is None:
        return None
    if not row.known:
        return row
    return _operand_resource_adjust(cpu, insn, row)


def _dep_edges(insns: tuple[Insn, ...]):
    """Return RAW edges (src_index, dst_index) and memory-order edges."""
    eff = [effects_of(i) for i in insns]
    raw: list[tuple[int, int]] = []
    mem: list[tuple[int, int]] = []
    for j in range(len(insns)):
        for i in range(j + 1, len(insns)):
            a, b = eff[j], eff[i]
            reg_raw = any(w.overlaps(r) for w in a.writes for r in b.reads)
            flag_raw = bool(a.flags_written & b.flags_read)
            if reg_raw or flag_raw:
                raw.append((j, i))
            # Conservative memory ordering: any store conflicts with every
            # later memory access; loads do not serialize against loads.
            if (a.writes_memory and (b.reads_memory or b.writes_memory)) or \
                    (a.reads_memory and b.writes_memory):
                mem.append((j, i))
    return raw, mem


def estimate(insns, cpu: str | Microarchitecture = "znver1") -> CostEstimate:
    """Estimate execution cost for an instruction sequence."""
    insns = tuple(insns)
    micro = get_microarchitecture(cpu) if isinstance(cpu, str) else cpu
    if not insns:
        return CostEstimate(0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, True,
                            cpu=micro.name)

    costs: list[InsnCost] = []
    unknown: list[str] = []
    for insn in insns:
        row = _instruction_cost(micro, insn)
        if row is None or not row.known:
            unknown.append(_describe_unknown(insn, row))
            costs.append(InsnCost(0.0, 0.0, 0.0, (), 0, False,
                                  getattr(row, "source", "")))
        else:
            costs.append(row)

    known = not unknown
    raw, mem = _dep_edges(insns)

    # Order-preserving dispatch schedule.  An instruction cannot start before
    # its front-end slot and its dependencies have completed.
    start = [0.0] * len(insns)
    finish = [0.0] * len(insns)
    byte_cursor = 0.0
    for i, (insn, row) in enumerate(zip(insns, costs)):
        issue_slot = i / micro.decode_width
        fetch_slot = byte_cursor / micro.fetch_bytes
        byte_cursor += row.bytes
        ready = max(issue_slot, fetch_slot)
        for j, k in raw:
            if k == i:
                ready = max(ready, finish[j])
        for j, k in mem:
            if k == i:
                ready = max(ready, finish[j])
        start[i] = ready
        finish[i] = ready + row.latency
    schedule_cycles = max(finish) if finish else 0.0
    critical = _critical_path_latency(costs, raw, mem)

    total_uops = sum(r.uops for r in costs)
    total_rt = sum(r.reciprocal_throughput for r in costs)
    resource_load: dict[str, float] = {}
    for r in costs:
        for res, n in r.resources:
            resource_load[res] = resource_load.get(res, 0.0) + n
    port_cycles = max(
        (load / micro.resource_capacity.get(res, 1.0)
         for res, load in resource_load.items()),
        default=0.0,
    )
    throughput = max(total_uops / micro.issue_width,
                     total_rt / 1.0,
                     port_cycles)

    total_bytes = sum(r.bytes for r in costs)
    front_end = max(len(insns) / micro.decode_width,
                    total_bytes / micro.fetch_bytes)

    modeled = max(schedule_cycles, throughput, front_end)
    if not known:
        modeled = math.inf
    branches = sum(1 for i in insns if is_branch(i))
    return CostEstimate(
        cycles=modeled,
        critical_path=critical,
        throughput=throughput,
        front_end=front_end,
        uops=total_uops,
        bytes=total_bytes,
        instruction_count=len(insns),
        branch_count=branches,
        known=known,
        unknown=tuple(unknown),
        cpu=micro.name,
    )


def _describe_unknown(insn: Insn, row: InsnCost | None) -> str:
    if row is None:
        return f"{insn.mnemonic}: no cost row in profile"
    return f"{insn.mnemonic}: {row.source or 'uncertain cost row'}"


def _critical_path_latency(costs, raw, mem) -> float:
    """Longest latency path, ignoring front-end issue constraints."""
    n = len(costs)
    if not n:
        return 0.0
    ready = [0.0] * n
    for i in range(n):
        deps = [j for j, k in raw if k == i] + [j for j, k in mem if k == i]
        ready[i] = max((ready[j] + costs[j].latency for j in deps),
                       default=0.0)
    return max(ready[i] + costs[i].latency for i in range(n))


def estimate_text(lines, cpu: str = "znver1") -> CostEstimate:
    from asmopt.parse import parse_line
    insns = [n for n in (parse_line(line) for line in lines)
             if isinstance(n, Insn)]
    return estimate(insns, cpu)


__all__ = [
    "CostEstimate", "InsnCost", "Microarchitecture", "estimate",
    "estimate_text", "get_microarchitecture", "is_branch",
]
