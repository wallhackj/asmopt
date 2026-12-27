"""Enumerative synthesis of equivalent, strictly cheaper instruction sequences.

The engine operates directly on parsed native x86-64 instructions (asmopt.parse)
and the existing CFG/liveness analysis.  It enumerates candidate rewrites for
every sliding window of a basic block, filters them through the ISA model
(asmopt.isa), the microarchitecture cost model (asmopt.cost), and the formal
bit-vector verifier (asmopt.verifier).  A candidate is accepted only when:

* it contains no new control flow;
* all of its required features are permitted by the target ISA configuration;
* the formal verifier proves equivalence on the live-out state and memory
  observation trace;
* its modelled cost is *strictly* lower than the original window's cost.

The rule catalogue is data-driven and intentionally extensible.  Rules yield
candidate instruction tuples; the acceptance gate is independent of rule
provenance, so adding a rule can never bypass verification or cost checks.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Iterable, Iterator

from asmopt.cfg import (CALLING, CONDITIONAL, Function, RETURNING,
                        UNCONDITIONAL, Block)
from asmopt.cost import (CostEstimate, estimate, get_microarchitecture,
                         is_branch)
from asmopt.effects import COND_FLAGS
from asmopt.isa import (ISAConfig, encoding_kind, features_for,
                        required_features)
from asmopt.live import LiveSet, SafeLiveness
from asmopt.parse import (Decorated, Imm, Indirect, Insn, Mem, Reg, Target,
                          render)
from asmopt.regs import (GPR_PARENTS, name_for_slice, read_slice)
from asmopt.verifier import VerifyResult, semantic_signature, verify_window


# ---------------------------------------------------------------------------
# Public options / result records
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SynthesisOptions:
    min_window: int = 2
    max_window: int = 5
    cpu: str = "znver1"
    isa: ISAConfig = ISAConfig.resolve(simd="SSE2")
    max_candidates: int = 1000
    max_candidate_instructions: int = 4
    max_passes: int = 6

    def __post_init__(self) -> None:
        if self.min_window < 2:
            raise ValueError("min_window must be >= 2")
        if not 2 <= self.max_window <= 5:
            raise ValueError("max_window must be in [2, 5]")
        if self.max_window < self.min_window:
            raise ValueError("max_window must be >= min_window")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")
        if self.max_candidate_instructions < 1:
            raise ValueError("max_candidate_instructions must be >= 1")
        if self.max_passes < 1:
            raise ValueError("max_passes must be >= 1")
        # Unknown microarchitectures are rejected before search: an unknown
        # cost model must never silently become the acceptance oracle.
        get_microarchitecture(self.cpu)


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    block_addr: int
    window_addrs: tuple[int, ...]
    rule: str
    original: tuple[Insn, ...]
    candidate: tuple[Insn, ...]
    before: CostEstimate
    after: CostEstimate | None
    required_features: tuple[str, ...]
    isa_result: str
    formal_result: str
    formal_reason: str
    accepted: bool
    rejection_reason: str

    def pareto_metrics(self) -> dict[str, object]:
        """Metrics requested by the synthesis contract (JSON friendly)."""
        def _cost(c: CostEstimate | None) -> dict[str, object] | None:
            if c is None:
                return None
            return {
                "instruction_count": c.instruction_count,
                "cycles": (c.cycles if c.known else None),
                "uops": c.uops,
                "critical_path": c.critical_path,
                "throughput": c.throughput,
                "front_end": c.front_end,
                "bytes": c.bytes,
                "branches": c.branch_count,
                "known": c.known,
                "cpu": c.cpu,
            }
        return {
            "before": _cost(self.before),
            "after": _cost(self.after),
            "formal_result": self.formal_result,
            "isa_result": self.isa_result,
            "isa_features": list(self.required_features),
            "rejection_reason": self.rejection_reason,
            "accepted": self.accepted,
        }


@dataclass(frozen=True, slots=True)
class Rewrite:
    block_addr: int
    start_addr: int
    orig_addrs: tuple[int, ...]
    rule: str
    original: tuple[Insn, ...]
    candidate: tuple[Insn, ...]
    before: CostEstimate
    after: CostEstimate
    required_features: tuple[str, ...]
    verification: VerifyResult

    def report(self) -> dict[str, object]:
        return {
            "block_addr": self.block_addr,
            "start_addr": self.start_addr,
            "orig_addrs": list(self.orig_addrs),
            "rule": self.rule,
            "original": [render(i) for i in self.original],
            "candidate": [render(i) for i in self.candidate],
            "before": _cost_dict(self.before),
            "after": _cost_dict(self.after),
            "required_features": list(self.required_features),
            "formal_result": self.verification.status,
            "formal_reason": self.verification.reason,
            "isa_result": "allowed",
            "accepted": True,
            "rejection_reason": "",
        }


@dataclass(frozen=True, slots=True)
class RewriteRegion:
    block_addr: int
    orig_addrs: tuple[int, ...]
    candidate: tuple[Insn, ...]
    rules: tuple[str, ...]


@dataclass
class SynthesisResult:
    function: Function
    original_function: Function
    accepted: tuple[Rewrite, ...]
    regions: tuple[RewriteRegion, ...]
    evaluations: tuple[CandidateEvaluation, ...]
    stats: dict[str, int]
    rejection_reasons: dict[str, int]
    options: SynthesisOptions

    @property
    def original_instructions(self) -> int:
        return sum(len(b.insns) for b in self.original_function.blocks)

    @property
    def rewritten_instructions(self) -> int:
        return sum(len(b.insns) for b in self.function.blocks)

    @property
    def modeled_cycle_saving(self) -> float:
        return sum(r.before.cycles - r.after.cycles for r in self.accepted)

    def report(self) -> dict[str, object]:
        return {
            "cpu": self.options.cpu,
            "isa_features": sorted(self.options.isa.features),
            "windows": {
                "min": self.options.min_window,
                "max": self.options.max_window,
            },
            "instructions_before": self.original_instructions,
            "instructions_after": self.rewritten_instructions,
            "modeled_cycle_saving": self.modeled_cycle_saving,
            "stats": dict(self.stats),
            "rejection_reasons": dict(self.rejection_reasons),
            "accepted": [r.report() for r in self.accepted],
            "pareto": [r.report() for r in self.accepted],
            "evaluations": [
                {
                    "block_addr": e.block_addr,
                    "window_addrs": list(e.window_addrs),
                    "rule": e.rule,
                    "original": [render(i) for i in e.original],
                    "candidate": [render(i) for i in e.candidate],
                    **e.pareto_metrics(),
                }
                for e in self.evaluations
            ],
        }


def _cost_dict(c: CostEstimate) -> dict[str, object]:
    return {
        "instruction_count": c.instruction_count,
        "cycles": c.cycles if c.known else None,
        "uops": c.uops,
        "critical_path": c.critical_path,
        "throughput": c.throughput,
        "front_end": c.front_end,
        "bytes": c.bytes,
        "branches": c.branch_count,
        "known": c.known,
        "unknown": list(c.unknown),
        "cpu": c.cpu,
    }


# ---------------------------------------------------------------------------
# Instruction helpers
# ---------------------------------------------------------------------------

def _unwrap(op):
    while isinstance(op, (Decorated, Indirect)):
        op = op.inner
    return op


def _mk(mnemonic: str, *operands, prefixes=()) -> Insn:
    return Insn(0, tuple(prefixes), mnemonic, tuple(operands), None)


_SCALAR_OPS = frozenset({
    "mov", "lea", "add", "sub", "adc", "sbb", "and", "or", "xor", "cmp",
    "test", "neg", "not", "inc", "dec", "shl", "sal", "shr", "sar", "rol",
    "ror", "imul", "mul", "idiv", "div", "movzx", "movsx", "movsxd",
    "movabs", "cmov", "set", "popcnt", "lzcnt", "tzcnt", "bsf", "bsr",
    "bswap", "bt", "bts", "btr", "btc", "xchg", "xadd",
})


def _scalar_base(m: str) -> str:
    if m.startswith("movabs"):
        return "mov"
    if len(m) > 1 and m[-1] in "bwlq" and m[:-1] in _SCALAR_OPS:
        return m[:-1]
    return m


def _gpr_info(op) -> tuple[str, int, Reg] | None:
    inner = _unwrap(op)
    if not isinstance(inner, Reg):
        return None
    try:
        rs = read_slice(inner.name)
    except KeyError:
        return None
    if rs.parent not in GPR_PARENTS:
        return None
    return rs.parent, rs.hi - rs.lo + 1, inner


def _full_reg_name(parent: str) -> str:
    return name_for_slice(parent, 0, 63) or ""


def _vec_kind(op) -> str | None:
    inner = _unwrap(op)
    if not isinstance(inner, Reg):
        return None
    for k in ("xmm", "ymm", "zmm"):
        if inner.name.startswith(k):
            return k
    return None


def _vec_width_from_kind(kind: str | None) -> int:
    return {"xmm": 128, "ymm": 256, "zmm": 512}.get(kind or "", 0)


def _vec_kind_width(op) -> tuple[str | None, int]:
    k = _vec_kind(op)
    return k, _vec_width_from_kind(k)


def _imm(op) -> int | None:
    inner = _unwrap(op)
    if isinstance(inner, Imm):
        return inner.value
    return None


def _same_reg(op, other) -> bool:
    a, b = _unwrap(op), _unwrap(other)
    return isinstance(a, Reg) and isinstance(b, Reg) and a.name == b.name


_HAS_CONTROL_PREFIXES = frozenset({"rep", "repz", "repnz", "repe", "repne"})
_CONTROL_MNEMONICS = (CONDITIONAL | UNCONDITIONAL | CALLING | RETURNING |
                      {"loop", "loope", "loopne", "loopz", "loopnz",
                       "jrcxz", "jecxz", "syscall", "int", "int3", "iret",
                       "iretq", "ud0", "ud1", "ud2", "hlt",
                       # Landing pads have no register/memory effect, but
                       # deleting one breaks an IBT-enforced indirect jump
                       # to this address: the window verifier cannot see
                       # the incoming edge, so the pad must never be erased.
                       "endbr64", "endbr32"})


def _is_control(insn: Insn) -> bool:
    m = insn.mnemonic
    if m in _CONTROL_MNEMONICS or is_branch(insn):
        return True
    if any(isinstance(_unwrap(o), (Target, Indirect)) for o in insn.operands):
        return True
    if any(p in _HAS_CONTROL_PREFIXES for p in insn.prefixes):
        return True
    return False


def _features(insn: Insn) -> frozenset[str]:
    return required_features(insn)


def _has_unknown_feature(insn: Insn) -> bool:
    req = _features(insn)
    return "unknown" in req or "unsupported" in req


def _features_valid_under(isa: ISAConfig, insn: Insn) -> tuple[bool, tuple[str, ...], str]:
    req = _features(insn)
    if _has_unknown_feature(insn):
        return False, tuple(sorted(req)), "isa_unknown_instruction"
    if not req:
        return True, (), "allowed"
    ok, missing = isa.supports_features(req)
    if ok:
        return True, tuple(sorted(req)), "allowed"
    return False, tuple(sorted(req)), "isa_missing:" + ",".join(sorted(missing))


# --------------------------- scalar/vector helpers -------------------------

def _mem_base_name(reg: Reg) -> str:
    rs = read_slice(reg.name)
    return _full_reg_name(rs.parent)


def _lea_insn(width: int, mem: Mem, dst: Reg) -> Insn:
    return _mk("lea" if width == 64 else "leal", mem, dst)


def _fits_signed32(v: int, width: int) -> bool:
    return -(1 << 31) <= v <= (1 << 31) - 1


def _mem_encodable(mem: Mem) -> bool:
    """True iff a generated x86-64 memory/LEA operand is encodable."""
    if mem.seg is not None:
        return False
    if mem.disp is not None and not -(1 << 31) <= mem.disp <= (1 << 31) - 1:
        return False
    if mem.scale is not None and mem.scale not in (1, 2, 4, 8):
        return False
    if mem.index == "rsp":
        return False
    return True


def _signed_repr(v: int, width: int) -> Imm:
    mask = (1 << width) - 1
    v &= mask
    if v & (1 << (width - 1)):
        sv = v - (1 << width)
        return Imm(sv, "dec")
    return Imm(v, "hex")


def _make_mov_const(width: int, value: int, dst: Reg) -> Insn:
    mnemonic = "movabs" if width == 64 and not (-(1 << 31) <= value < (1 << 31)) \
        else "mov"
    return _mk(mnemonic, Imm(value & ((1 << width) - 1), "hex"), dst)


def _scalar_width_ok(reg_info: tuple[str, int, Reg]) -> int:
    return reg_info[1]


def _eval_const_op(base: str, w: int, val: int, imm: int) -> int | None:
    mask = (1 << w) - 1
    val &= mask
    imm &= mask
    if base == "add":
        return (val + imm) & mask
    if base == "sub":
        return (val - imm) & mask
    if base == "and":
        return val & imm
    if base == "or":
        return val | imm
    if base == "xor":
        return val ^ imm
    if base in ("shl", "sal"):
        k = imm & (63 if w == 64 else 31)
        if k >= w:
            return 0
        return (val << k) & mask
    if base == "shr":
        k = imm & (63 if w == 64 else 31)
        if k >= w:
            return 0
        return val >> k
    if base == "sar":
        k = imm & (63 if w == 64 else 31)
        sv = val - (1 << w) if val & (1 << (w - 1)) else val
        if k >= w:
            k = w - 1
        return (sv >> k) & mask
    if base in ("rol", "ror"):
        k = imm % w
        if k == 0:
            return val
        if base == "rol":
            return ((val << k) | (val >> (w - k))) & mask
        return ((val >> k) | (val << (w - k))) & mask
    return None


# ---------------------------------------------------------------------------
# Candidate rules
# ---------------------------------------------------------------------------

_VEC_MOV_BASES = frozenset({
    "movaps", "movups", "movapd", "movupd", "movdqa", "movdqu",
})
_VEC_BIN_BASES = frozenset({
    "pxor", "pand", "por", "pandn", "xorps", "xorpd", "andps", "andpd",
    "orps", "orpd", "andnps", "andnpd",
    "paddb", "paddw", "paddd", "paddq", "psubb", "psubw", "psubd", "psubq",
    "paddsb", "paddsw", "paddsb", "paddusb", "paddusw", "psubsb", "psubsw",
    "psubusb", "psubusw", "pcmpeqb", "pcmpeqw", "pcmpeqd", "pcmpeqq",
    "pcmpgtb", "pcmpgtw", "pcmpgtd", "pcmpgtq", "pminub", "pmaxub",
    "pminsb", "pmaxsb", "pminuw", "pmaxuw", "pminsw", "pmaxsw", "pminud",
    "pmaxud", "pminsd", "pmaxsd", "pmullw", "pmulld", "pmuludq", "pmuldq",
    "addps", "subps", "mulps", "divps", "maxps", "minps",
    "addpd", "subpd", "mulpd", "divpd", "maxpd", "minpd",
    "addss", "subss", "mulss", "divss", "maxss", "minss",
    "addsd", "subsd", "mulsd", "divsd", "maxsd", "minsd",
})
_AES_NAMES = frozenset({
    "aesenc", "aesdec", "aesenclast", "aesdeclast",
})


def _yield_local_scalar(window: tuple[Insn, ...]):
    """Strength reductions that rewrite one instruction in the window."""
    for i, insn in enumerate(window):
        if insn.prefixes:
            continue
        base = _scalar_base(insn.mnemonic)
        if base == "imul" and len(insn.operands) == 3:
            imm = _imm(insn.operands[0])
            sri = _gpr_info(insn.operands[1])
            dri = _gpr_info(insn.operands[2])
            if imm is not None and sri and dri and sri[1] == dri[1] \
                    and sri[1] in (32, 64) and imm in (2, 3, 5, 9):
                src, dst = sri[2], dri[2]
                scale = {2: 1, 3: 2, 5: 4, 9: 8}[imm]
                base_name = _mem_base_name(src)
                index_name = base_name
                mem = Mem(None, None, base_name, index_name, scale)
                if not _mem_encodable(mem):
                    continue
                cand = _lea_insn(sri[1], mem, dst)
                yield "imul_to_lea", window[:i] + (cand,) + window[i + 1:]


def _yield_local_vector(window: tuple[Insn, ...]):
    for i, insn in enumerate(window):
        if insn.prefixes:
            continue
        m = insn.mnemonic
        if m not in ("pshufd", "vpshufd") or len(insn.operands) != 3:
            continue
        imm = _imm(insn.operands[0])
        src, dst = insn.operands[1], insn.operands[2]
        if imm is None or (imm & 0xff) != 0xe4:
            continue
        sk, sw = _vec_kind_width(src)
        dk, dw = _vec_kind_width(dst)
        if sk is None or dk is None or sw != dw or sw not in (128, 256):
            continue
        candidate_m = "vmovdqa" if m.startswith("v") else "movdqa"
        cand = _mk(candidate_m, src, dst)
        yield "pshufd_identity", window[:i] + (cand,) + window[i + 1:]


def _yield_pair_rules(window: tuple[Insn, ...]):
    for i in range(len(window) - 1):
        a, b = window[i], window[i + 1]
        if a.prefixes or b.prefixes:
            continue
        for rule, cand in _pair_candidates(a, b):
            if cand is None:
                yield rule, window[:i] + window[i + 2:]
            elif isinstance(cand, Insn):
                yield rule, window[:i] + (cand,) + window[i + 2:]
            else:
                yield rule, window[:i] + tuple(cand) + window[i + 2:]


def _pair_candidates(a: Insn, b: Insn) -> Iterator[tuple[str, object]]:
    # ---- scalar move + ALU -> LEA / constant fold -------------------------
    abase = _scalar_base(a.mnemonic)
    bbase = _scalar_base(b.mnemonic)
    a_ops, b_ops = a.operands, b.operands

    # mov source -> tmp ; op other -> tmp
    if abase == "mov" and len(a_ops) == 2 and len(b_ops) == 2:
        dst_info = _gpr_info(a_ops[1])
        if dst_info:
            src = a_ops[0]
            other = b_ops[0]
            bdst = _gpr_info(b_ops[1])
            if bdst and bdst[2].name == dst_info[2].name \
                    and bdst[1] == dst_info[1]:
                width = dst_info[1]
                dst = dst_info[2]
                if bbase in ("add", "sub") and width in (32, 64):
                    # mov reg, tmp ; add imm/reg, tmp -> lea
                    si = _gpr_info(src)
                    oi = _gpr_info(other)
                    oimm = _imm(other)
                    if bbase == "add":
                        if si and oi and si[1] == width == oi[1] \
                                and si[0] and oi[0]:
                            mem = Mem(None, None, _full_reg_name(si[0]),
                                      _full_reg_name(oi[0]), 1)
                            if _mem_encodable(mem):
                                yield ("mov_add_to_lea",
                                       _lea_insn(width, mem, dst))
                        elif si and oimm is not None and si[1] == width \
                                and _fits_signed32(oimm, width):
                            mem = Mem(None, oimm,
                                      _full_reg_name(si[0]), None, None)
                            if _mem_encodable(mem):
                                yield ("mov_add_imm_to_lea",
                                       _lea_insn(width, mem, dst))
                    elif bbase == "sub" and si and oimm is not None \
                            and si[1] == width and _fits_signed32(-oimm, width):
                        mem = Mem(None, -oimm,
                                  _full_reg_name(si[0]), None, None)
                        if _mem_encodable(mem):
                            yield ("mov_sub_imm_to_lea",
                                   _lea_insn(width, mem, dst))
                    elif bbase == "sub" and si and oimm is None \
                            and oi and si[1] == width == oi[1]:
                        # a - b = a + (-b); requires negating b in an index,
                        # which LEA cannot express without another register.
                        pass
                # mov src, tmp ; and/or/xor/... with constant fold
                if bbase in ("add", "sub", "and", "or", "xor",
                             "shl", "sal", "shr", "sar", "rol", "ror") \
                        and b_ops:
                    aimm = _imm(src)
                    bimm = _imm(other)
                    if aimm is not None and bimm is not None:
                        res = _eval_const_op(bbase, width, aimm, bimm)
                        if res is not None:
                            yield "mov_constop_fold", _make_mov_const(width, res, dst)
                    else:
                        si = _gpr_info(src)
                        if bbase in ("and", "or", "xor") and si \
                                and si[1] == width and bimm is not None:
                            # and/or/xor with immediate requires encoding; leave
                            # to the general constant/shift rules.
                            pass
                # mov %r,%r self-move pair? handled by identity later
                # mov tmp -> dst after move
    # ---- scalar move chain ------------------------------------------------
    if abase == "mov" and bbase == "mov" and len(a_ops) == 2 \
            and len(b_ops) == 2:
        mi = _gpr_info(a_ops[1])
        msrc = _gpr_info(b_ops[0])
        if mi and msrc and mi[2].name == msrc[2].name \
                and mi[1] == msrc[1]:
            bdst = b_ops[1]
            if not (isinstance(_unwrap(a_ops[0]), Mem)
                    and isinstance(_unwrap(bdst), Mem)):
                yield "scalar_move_chain", _mk("mov", a_ops[0], bdst)

    # ---- scalar load folding ---------------------------------------------
    if abase == "mov" and len(a_ops) == 2 and isinstance(_unwrap(a_ops[0]), Mem):
        tmp = _gpr_info(a_ops[1])
        if tmp and len(b_ops) == 2:
            bsrc = _gpr_info(b_ops[0])
            bdst = _gpr_info(b_ops[1])
            if bsrc and bdst and bsrc[2].name == tmp[2].name \
                    and bdst[1] == tmp[1] and bbase in (
                        "mov", "add", "sub", "and", "or", "xor", "cmp", "test",
                        "adc", "sbb"):
                cand = _mk(b.mnemonic, a_ops[0], b_ops[1])
                yield "scalar_load_fold", cand

    # ---- lea chain: lea d1(r),t ; lea d2(t),d -> lea d1+d2(r),d ----------
    if (abase == "lea" and bbase == "lea" and len(a_ops) == 2
            and len(b_ops) == 2 and isinstance(_unwrap(a_ops[0]), Mem)
            and isinstance(_unwrap(b_ops[0]), Mem)
            and isinstance(b_ops[1], Reg)):
        m1, m2 = _unwrap(a_ops[0]), _unwrap(b_ops[0])
        t = _gpr_info(a_ops[1])
        d = _gpr_info(b_ops[1])
        if (t and d and t[1] == 64
                and m2.base == t[2].name and m2.index is None
                and m2.seg is None and m2.disp is not None
                and m1.base is not None and m1.base != "rip"
                and m1.seg is None):
            new_disp = (m1.disp or 0) + m2.disp
            combined = Mem(None, new_disp if new_disp else None,
                           m1.base, m1.index, m1.scale)
            if _mem_encodable(combined):
                yield "lea_lea_chain", _mk("lea", combined, b_ops[1])

    # ---- immediate combination on same scalar destination ---------------
    if len(b_ops) == 2 and len(a_ops) == 2:
        adst = _gpr_info(a_ops[1])
        bdst = _gpr_info(b_ops[1])
        aimm, bimm = _imm(a_ops[0]), _imm(b_ops[0])
        if adst and bdst and adst[2].name == bdst[2].name \
                and adst[1] == bdst[1] and aimm is not None \
                and bimm is not None and adst[1] in (8, 16, 32, 64):
            w = adst[1]
            if abase in ("add", "sub", "and", "or", "xor") \
                    and bbase == abase:
                mask = (1 << w) - 1
                a1, b1 = aimm & mask, bimm & mask
                if abase == "add":
                    comb = (a1 + b1) & mask
                elif abase == "sub":
                    comb = (a1 + b1) & mask
                elif abase == "and":
                    comb = a1 & b1
                elif abase == "or":
                    comb = a1 | b1
                else:
                    comb = a1 ^ b1
                sv = comb - (1 << w) if comb & (1 << (w - 1)) else comb
                if _fits_signed32(sv, w):
                    if comb == 0 and abase in ("add", "sub"):
                        # Net-zero add/sub round trip (e.g. the stack adjust
                        # `sub $8,%rsp ; add $8,%rsp`): the pair restores the
                        # register, so removing both is value-preserving;
                        # the flag liveness gate still decides.
                        yield "arith_pair_cancel", None
                    else:
                        cand = _mk(abase, Imm(sv, "dec") if sv < 0 else Imm(comb, "hex"),
                                   b_ops[1])
                        yield "imm_combine", cand
            # add/sub mixed immediate combination
            if abase == "add" and bbase == "sub":
                mask = (1 << w) - 1
                comb = (aimm - bimm) & mask
                sv = comb - (1 << w) if comb & (1 << (w - 1)) else comb
                if _fits_signed32(sv, w):
                    if comb == 0:
                        yield "arith_pair_cancel", None
                    else:
                        yield "imm_combine", _mk(
                            "add", Imm(sv, "dec") if sv < 0 else Imm(comb, "hex"),
                            b_ops[1])
            if abase == "sub" and bbase == "add":
                mask = (1 << w) - 1
                comb = (bimm - aimm) & mask
                sv = comb - (1 << w) if comb & (1 << (w - 1)) else comb
                if _fits_signed32(sv, w):
                    if comb == 0:
                        yield "arith_pair_cancel", None
                    else:
                        yield "imm_combine", _mk(
                            "add", Imm(sv, "dec") if sv < 0 else Imm(comb, "hex"),
                            b_ops[1])
            if abase == bbase and abase in ("shl", "sal", "shr", "sar",
                                            "rol", "ror"):
                count_mask = 63 if w == 64 else 31
                c1 = aimm & count_mask
                c2 = bimm & count_mask
                if abase in ("rol", "ror"):
                    total = (c1 + c2) % w
                    if total != 0:
                        yield "shift_combine", _mk(
                            abase, Imm(total, "dec"), b_ops[1])
                else:
                    total = c1 + c2
                    if c1 and c2 and total < w:
                        yield "shift_combine", _mk(
                            abase, Imm(total, "dec"), b_ops[1])

    # ---- xor/sub zero idiom + immediate/op --------------------------------
    if abase in ("xor", "sub") and len(a_ops) == 2 \
            and _same_reg(a_ops[0], a_ops[1]):
        zi = _gpr_info(a_ops[0])
        bdst = _gpr_info(b_ops[1]) if len(b_ops) == 2 else None
        bimm = _imm(b_ops[0]) if len(b_ops) == 2 else None
        if zi and bdst and bdst[2].name == zi[2].name \
                and bdst[1] == zi[1] and bimm is not None \
                and bbase in ("add", "sub", "and", "or", "xor",
                              "shl", "sal", "shr", "sar", "rol", "ror"):
            res = _eval_const_op(bbase, zi[1], 0, bimm)
            if res is not None:
                yield "zero_idiom_fold", _make_mov_const(zi[1], res, bdst[2])

    # ---- scalar/vector vector move chain ---------------------------------
    avec_base = a.mnemonic[1:] if a.mnemonic.startswith("v") else a.mnemonic
    bvec_base = b.mnemonic[1:] if b.mnemonic.startswith("v") else b.mnemonic
    if avec_base in _VEC_MOV_BASES and bvec_base in _VEC_MOV_BASES \
            and len(a_ops) == 2 and len(b_ops) == 2:
        ask, asw = _vec_kind_width(a_ops[1])
        bsk, bsw = _vec_kind_width(b_ops[0])
        bdk, bdw = _vec_kind_width(b_ops[1])
        if ask and bsk and bdk and asw == bsw == bdw \
                and _same_reg(a_ops[1], b_ops[0]):
            src0, dst0 = a_ops[0], b_ops[1]
            if not (isinstance(_unwrap(src0), Mem)
                    and isinstance(_unwrap(dst0), Mem)):
                # Preserve the destination encoding's upper-lane semantics by
                # using the second move's VEX/legacy form.
                cm = b.mnemonic
                yield "vector_move_chain", _mk(cm, src0, dst0)

    # ---- vector move + binary vector op ----------------------------------
    first_vec_move = (avec_base in _VEC_MOV_BASES and len(a_ops) == 2)
    if first_vec_move:
        ask, asw = _vec_kind_width(a_ops[1])
        ssrc = a_ops[0]
        if ask and asw in (128, 256):
            dst_tmp = a_ops[1]
            # legacy binary form: src, dst(tmp)
            if len(b_ops) == 2 and bvec_base in _VEC_BIN_BASES \
                    and not b.mnemonic.startswith("v"):
                bsk, bsw = _vec_kind_width(dst_tmp)
                src2_k, src2_w = _vec_kind_width(b_ops[0])
                bdst_k, bdst_w = _vec_kind_width(b_ops[1])
                src2_mem = isinstance(_unwrap(b_ops[0]), Mem)
                if bsk and bdst_k and bsw == bdst_w and bdst_w == asw \
                        and _same_reg(b_ops[1], dst_tmp) \
                        and (src2_mem or (src2_k and src2_w == asw)):
                    if isinstance(_unwrap(ssrc), Mem):
                        # memory as src1 is not encodable; put it in src2
                        cand_ops = (ssrc, b_ops[0], dst_tmp)
                    else:
                        cand_ops = (b_ops[0], ssrc, dst_tmp)
                    yield "vector_move_fold", _mk("v" + b.mnemonic, *cand_ops)
            # existing 3-operand VEX binary form: src2, src1, dst
            if len(b_ops) == 3 and b.mnemonic.startswith("v") \
                    and bvec_base in _VEC_BIN_BASES:
                bsk, bsw = _vec_kind_width(b_ops[2])
                if bsk and bsw == asw:
                    new_ops = list(b_ops)
                    changed = False
                    # src2 (index 0) may be replaced by memory or reg
                    if _same_reg(new_ops[0], dst_tmp):
                        if not isinstance(_unwrap(ssrc), Mem):
                            new_ops[0] = ssrc
                            changed = True
                    # src1 (index 1) must be a register
                    if _same_reg(new_ops[1], dst_tmp):
                        if not isinstance(_unwrap(ssrc), Mem):
                            new_ops[1] = ssrc
                            changed = True
                    if changed:
                        yield "vector_move_fold_vex", _mk(
                            b.mnemonic, *new_ops)
            # AES legacy (2 operands) or VEX (3 operands)
            if bvec_base in _AES_NAMES:
                if len(b_ops) == 2 and not b.mnemonic.startswith("v") \
                        and _same_reg(b_ops[1], dst_tmp) \
                        and not isinstance(_unwrap(ssrc), Mem):
                    yield "vector_move_fold_aes", _mk(
                        "v" + b.mnemonic, b_ops[0], ssrc, dst_tmp)
                elif len(b_ops) == 3 and b.mnemonic.startswith("v"):
                    new_ops = list(b_ops)
                    changed = False
                    if _same_reg(new_ops[0], dst_tmp) \
                            and not isinstance(_unwrap(ssrc), Mem):
                        new_ops[0] = ssrc
                        changed = True
                    if _same_reg(new_ops[1], dst_tmp) \
                            and not isinstance(_unwrap(ssrc), Mem):
                        new_ops[1] = ssrc
                        changed = True
                    if changed:
                        yield "vector_move_fold_aes_vex", _mk(b.mnemonic, *new_ops)
            # PCLMUL legacy $imm, src, dst or VEX $imm, src2, src1, dst
            if bvec_base in ("pclmulqdq",) and len(b_ops) in (3, 4) \
                    and _imm(b_ops[0]) is not None:
                if len(b_ops) == 3 and not b.mnemonic.startswith("v") \
                        and _same_reg(b_ops[2], dst_tmp) \
                        and not isinstance(_unwrap(ssrc), Mem):
                    yield "vector_move_fold_pclmul", _mk(
                        "vpclmulqdq", b_ops[0], b_ops[1], ssrc, dst_tmp)
                elif len(b_ops) == 4 and b.mnemonic.startswith("v"):
                    new_ops = list(b_ops)
                    changed = False
                    if _same_reg(new_ops[1], dst_tmp) \
                            and not isinstance(_unwrap(ssrc), Mem):
                        new_ops[1] = ssrc
                        changed = True
                    if _same_reg(new_ops[2], dst_tmp) \
                            and not isinstance(_unwrap(ssrc), Mem):
                        new_ops[2] = ssrc
                        changed = True
                    if changed:
                        yield "vector_move_fold_pclmul_vex", _mk(
                            b.mnemonic, *new_ops)

    # ---- FMA contraction proposal (strict verifier rejects) --------------
    if len(a_ops) == 3 and len(b_ops) == 3 \
            and a.mnemonic.startswith("vmul") and b.mnemonic.startswith("vadd"):
        asuf = a.mnemonic[4:]   # after 'vmul' -> ps/pd/ss/sd
        bsuf = b.mnemonic[4:]
        if asuf == bsuf and asuf in ("ps", "pd"):
            ask, asw = _vec_kind_width(a_ops[2])
            bsk, bsw = _vec_kind_width(b_ops[2])
            if ask == bsk and asw == bsw and _same_reg(a_ops[2], b_ops[1]):
                ch = "vfmadd213" + asuf
                yield "fma_contraction_proposal", _mk(
                    ch, b_ops[0], a_ops[1], b_ops[2])

    # ---- AVX-512 ternary logic synthesis from and+xor --------------------
    if len(a_ops) == 3 and len(b_ops) == 3 \
            and a.mnemonic.startswith("v") and b.mnemonic.startswith("v"):
        abm = a.mnemonic[1:]
        bbm = b.mnemonic[1:]
        if abm in ("pand",) and bbm in ("pxor",):
            # require in-place destination alias patterns:
            # vpand B, A, A ; vpxor C, A, A  => (A&B)^C
            if _same_reg(a_ops[0], a_ops[1]) or _same_reg(a_ops[0], a_ops[2]):
                pass
            if _same_reg(a_ops[1], a_ops[2]) and _same_reg(b_ops[1], b_ops[2]) \
                    and _same_reg(a_ops[2], b_ops[1]):
                ak, aw = _vec_kind_width(a_ops[2])
                bk, bw = _vec_kind_width(b_ops[2])
                if ak and bk and aw == bw and aw in (128, 256, 512):
                    A = a_ops[2]
                    B = a_ops[0]
                    C = b_ops[0]
                    imm = 0x6a  # (A & B) ^ C; index = (A<<2)|(B<<1)|C
                    yield "vpternlog_and_xor", _mk(
                        "vpternlogd", Imm(imm, "hex"), C, B, A)

    # ---- zero idiom / load fold / VEX promotion of simple scalar moves ----
    # dead copy: mov A,B ; mov B,A  -> mov A,B
    if abase == "mov" and bbase == "mov" and len(a_ops) == 2 \
            and len(b_ops) == 2 and _same_reg(a_ops[1], b_ops[0]) \
            and _same_reg(b_ops[1], a_ops[0]) and not isinstance(
                _unwrap(a_ops[0]), Mem):
        yield "move_roundtrip_drop", a


def _memory_access(insn: Insn) -> bool:
    return any(isinstance(_unwrap(o), Mem) for o in insn.operands)


def _yield_deletions(window: tuple[Insn, ...]):
    """Conservatively propose deleting one non-memory instruction.

    Most such candidates destroy a live value or change flags and are rejected
    by the formal verifier; if a write is genuinely dead, the verifier proves
    the shorter sequence equivalent.
    """
    for i, insn in enumerate(window):
        if insn.prefixes or _is_control(insn) or _memory_access(insn):
            continue
        candidate = window[:i] + window[i + 1:]
        if candidate:
            yield "dead_instruction_drop", candidate


def _generate_candidates(window: tuple[Insn, ...],
                         options: SynthesisOptions) -> Iterator[tuple[str, tuple[Insn, ...]]]:
    yield from _yield_local_scalar(window)
    yield from _yield_local_vector(window)
    yield from _yield_pair_rules(window)
    yield from _yield_deletions(window)
    # Extensibility hook: additional rule registries can be appended here.


# ---------------------------------------------------------------------------
# Synthesis engine with provenance-tracking segments
# ---------------------------------------------------------------------------

@dataclass
class _Seg:
    insns: tuple[Insn, ...]
    orig_addrs: tuple[int, ...]
    rewritten: bool
    rules: tuple[str, ...]
    end_ref: int = 0


def _flatten_segs(segs: list[_Seg]) -> tuple[Insn, ...]:
    out: list[Insn] = []
    for s in segs:
        out.extend(s.insns)
    return tuple(out)


def _with_candidate_addrs(candidate: tuple[Insn, ...],
                          start_addr: int,
                          orig_addrs: tuple[int, ...]) -> tuple[Insn, ...]:
    out: list[Insn] = []
    for idx, insn in enumerate(candidate):
        if idx == 0:
            addr = start_addr
        elif idx < len(orig_addrs):
            addr = orig_addrs[idx]
        else:
            addr = start_addr + idx * 4
        out.append(Insn(addr, insn.prefixes, insn.mnemonic, insn.operands,
                        insn.comment))
    return tuple(out)


def _block_from_segs(block: Block, segs: list[_Seg]) -> Block:
    return Block(block.addr, _flatten_segs(segs), block.kind, block.succs,
                 block.exits, block.calls)


def _function_from_segs(original: Function,
                        segs_by_block: dict[int, list[_Seg]]) -> Function:
    blocks = tuple(_block_from_segs(b, segs_by_block[b.addr])
                   for b in original.blocks)
    return Function(original.name, original.addr, blocks, original._preds)


def synthesize_function(func: Function,
                        options: SynthesisOptions | None = None) -> SynthesisResult:
    opts = options or SynthesisOptions()
    original = func
    current = func
    segs_by_block: dict[int, list[_Seg]] = {}
    for b in current.blocks:
        segs_by_block[b.addr] = [
            _Seg((insn,), (insn.addr,), False, (), idx)
            for idx, insn in enumerate(b.insns)
        ]

    stats: Counter[str] = Counter({
        "passes": 0,
        "windows_explored": 0,
        "windows_skipped_control": 0,
        "windows_skipped_original_isa": 0,
        "windows_skipped_original_cost": 0,
        "candidates_generated": 0,
        "candidates_unique": 0,
        "candidates_evaluated": 0,
        "candidates_equivalent": 0,
        "candidates_accepted": 0,
        "duplicate_candidates": 0,
        "duplicate_semantics": 0,
        "budget_exhausted": 0,
    })
    reasons: Counter[str] = Counter()
    evaluations: list[CandidateEvaluation] = []
    accepted: list[Rewrite] = []
    seen_function_text: set[str] = set()

    for pass_no in range(opts.max_passes):
        if stats["budget_exhausted"]:
            break
        # Build the function represented by current segments for liveness.
        current = _function_from_segs(original, segs_by_block)
        liveness = SafeLiveness(current)
        changed = False
        stats["passes"] += 1

        for block in current.blocks:
            segs = segs_by_block[block.addr]
            # Recompute pass-start segment reference indices for liveness
            # lookups on the unmodified pass-start function.
            ref_cursor = 0
            for s in segs:
                ref_cursor += len(s.insns)
                s.end_ref = ref_cursor - 1

            si = 0
            while si < len(segs) and not stats["budget_exhausted"]:
                accepted_here = False
                for wlen in range(opts.min_window, opts.max_window + 1):
                    # Accumulate complete segments covering exactly wlen insns.
                    acc: list[_Seg] = []
                    total = 0
                    sj = si
                    while sj < len(segs) and total < wlen:
                        if total + len(segs[sj].insns) > wlen:
                            break
                        acc.append(segs[sj])
                        total += len(segs[sj].insns)
                        sj += 1
                    if total != wlen or not acc:
                        continue
                    window = _flatten_segs(acc)
                    stats["windows_explored"] += 1
                    if any(_is_control(i) for i in window):
                        stats["windows_skipped_control"] += 1
                        continue
                    # Original instruction ISA legality is also checked: a
                    # target that cannot execute the original does not become
                    # legal merely by replacing part of it.
                    orig_isa_ok = True
                    for insn in window:
                        ok, _req, _why = _features_valid_under(opts.isa, insn)
                        if not ok:
                            orig_isa_ok = False
                            break
                    if not orig_isa_ok:
                        stats["windows_skipped_original_isa"] += 1
                        continue
                    before = estimate(window, opts.cpu)
                    if not before.known:
                        stats["windows_skipped_original_cost"] += 1
                        continue
                    end_ref = acc[-1].end_ref
                    live_out = liveness.after(block.addr, end_ref)
                    window_addrs = tuple(i.addr for i in window)
                    seen_text: set[tuple[str, ...]] = set()
                    seen_semantics: dict[object, VerifyResult] = {}
                    best: tuple[tuple[float, int, int, str], Insn, object, CostEstimate,
                                int] | None = None

                    for rule, cand in _generate_candidates(window, opts):
                        if stats["budget_exhausted"]:
                            break
                        stats["candidates_generated"] += 1
                        if len(cand) > opts.max_candidate_instructions:
                            reasons["candidate_length"] += 1
                            continue
                        cand_text = tuple(render(x) for x in cand)
                        if cand_text in seen_text:
                            stats["duplicate_candidates"] += 1
                            reasons["duplicate_candidate"] += 1
                            continue
                        seen_text.add(cand_text)
                        stats["candidates_unique"] += 1
                        if stats["candidates_evaluated"] >= opts.max_candidates:
                            stats["budget_exhausted"] = 1
                            break
                        after = estimate(cand, opts.cpu)
                        req_features = tuple(sorted(frozenset(
                            f for i in cand for f in _features(i)
                            if f != "unknown")))
                        candidate_control = any(_is_control(i) for i in cand)
                        if candidate_control:
                            ev = CandidateEvaluation(
                                block.addr, window_addrs, rule, window, cand,
                                before, after, req_features, "allowed",
                                "not_run", "new control flow", False,
                                "candidate_control_flow")
                            evaluations.append(ev)
                            reasons["candidate_control_flow"] += 1
                            continue
                        isa_ok = True
                        isa_why = "allowed"
                        isa_result = "allowed"
                        for insn in cand:
                            ok, req, why = _features_valid_under(opts.isa, insn)
                            if not ok:
                                isa_ok = False
                                isa_why = why
                                isa_result = "rejected:" + why
                                break
                        if not isa_ok:
                            ev = CandidateEvaluation(
                                block.addr, window_addrs, rule, window, cand,
                                before, after, req_features, isa_result,
                                "not_run", "ISA gate failed: " + isa_why, False,
                                isa_why)
                            evaluations.append(ev)
                            stats["candidates_evaluated"] += 1
                            reasons[isa_why.split(":")[0]] += 1
                            continue
                        if not after.known:
                            ev = CandidateEvaluation(
                                block.addr, window_addrs, rule, window, cand,
                                before, after, req_features, isa_result,
                                "not_run", "unknown candidate cost", False,
                                "unknown_candidate_cost")
                            evaluations.append(ev)
                            stats["candidates_evaluated"] += 1
                            reasons["unknown_candidate_cost"] += 1
                            continue
                        if not after.strictly_better_than(before):
                            ev = CandidateEvaluation(
                                block.addr, window_addrs, rule, window, cand,
                                before, after, req_features, isa_result,
                                "not_run", "not strictly cheaper", False,
                                "not_strictly_lower_cost")
                            evaluations.append(ev)
                            stats["candidates_evaluated"] += 1
                            reasons["not_strictly_lower_cost"] += 1
                            continue
                        # Duplicate-semantics suppression: identical observed
                        # semantics are verified once per window.
                        sig = semantic_signature(cand, live_out)
                        if sig is not None and sig in seen_semantics:
                            prev = seen_semantics[sig]
                            stats["duplicate_semantics"] += 1
                            reasons["duplicate_semantics"] += 1
                            ev = CandidateEvaluation(
                                block.addr, window_addrs, rule, window, cand,
                                before, after, req_features, isa_result,
                                prev.status, prev.reason, False,
                                "duplicate_semantics")
                            evaluations.append(ev)
                            stats["candidates_evaluated"] += 1
                            continue
                        vr = verify_window(window, cand, live_out)
                        if sig is not None:
                            seen_semantics[sig] = vr
                        if not vr.equivalent:
                            if vr.original_unsupported or vr.candidate_unsupported:
                                why = "unsupported_semantics"
                            else:
                                why = "not_equivalent"
                            ev = CandidateEvaluation(
                                block.addr, window_addrs, rule, window, cand,
                                before, after, req_features, isa_result,
                                vr.status, vr.reason, False, why)
                            evaluations.append(ev)
                            stats["candidates_evaluated"] += 1
                            reasons[why] += 1
                            continue
                        ev = CandidateEvaluation(
                            block.addr, window_addrs, rule, window, cand,
                            before, after, req_features, isa_result,
                            vr.status, vr.reason, False, "")
                        ev_idx = len(evaluations)
                        evaluations.append(ev)
                        stats["candidates_evaluated"] += 1
                        stats["candidates_equivalent"] += 1
                        key = (after.cycles, len(cand), after.bytes,
                               "|".join(cand_text))
                        if best is None or key < best[0]:
                            best = (key, cand, ev_idx, after, sj)

                    if stats["budget_exhausted"] and best is None:
                        break
                    if best is not None:
                        _key, cand, ev_idx, after, sj = best
                        start_addr = window[0].addr
                        orig_addrs = tuple(a for s in acc for a in s.orig_addrs)
                        nrules = tuple(r for s in acc for r in s.rules) + (evaluations[ev_idx].rule,)
                        new_seg = _Seg(
                            _with_candidate_addrs(cand, start_addr, orig_addrs),
                            orig_addrs, True, nrules, acc[-1].end_ref,
                        )
                        segs[si:sj] = [new_seg]
                        # Update liveness reference indices of later segments:
                        # their pass-start end refs remain valid because this
                        # pass replaced a span before them; we keep end_ref as
                        # stored and only new replacement's end_ref matters.
                        evaluations[ev_idx] = replace(
                            evaluations[ev_idx], accepted=True,
                            rejection_reason="")
                        stats["candidates_accepted"] += 1
                        accepted.append(Rewrite(
                            block_addr=block.addr,
                            start_addr=start_addr,
                            orig_addrs=orig_addrs,
                            rule=evaluations[ev_idx].rule,
                            original=window,
                            candidate=new_seg.insns,
                            before=before,
                            after=after,
                            required_features=evaluations[ev_idx].required_features,
                            verification=VerifyResult(
                                True, "proved",
                                "proved by asmopt.verifier"),
                        ))
                        changed = True
                        accepted_here = True
                        si = si + 1
                        break
                if accepted_here:
                    continue
                si += 1

            if stats["budget_exhausted"]:
                break

        if stats["budget_exhausted"] or not changed:
            break
        # Loop guard: if a pass produces the same rendered program, stop.
        sig_text = "\n".join(
            render(i) for b in _function_from_segs(original, segs_by_block).blocks
            for i in b.insns)
        if sig_text in seen_function_text:
            break
        seen_function_text.add(sig_text)

    final_func = _function_from_segs(original, segs_by_block)
    regions: list[RewriteRegion] = []
    for b in final_func.blocks:
        for s in segs_by_block[b.addr]:
            if s.rewritten:
                regions.append(RewriteRegion(
                    b.addr, s.orig_addrs, s.insns, s.rules))
    return SynthesisResult(
        function=final_func,
        original_function=original,
        accepted=tuple(accepted),
        regions=tuple(regions),
        evaluations=tuple(evaluations),
        stats=dict(stats),
        rejection_reasons=dict(reasons),
        options=opts,
    )


__all__ = [
    "CandidateEvaluation", "Rewrite", "RewriteRegion", "SynthesisOptions",
    "SynthesisResult", "synthesize_function",
]
