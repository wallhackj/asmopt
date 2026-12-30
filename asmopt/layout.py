"""CFG block layout optimization (CBLO) with branch distance relaxation.

This module is deliberately built on the existing native x86-64 front end:

``asmopt.parse`` instructions
    -> ``asmopt.cfg`` basic blocks
    -> this module's physical layout candidates
    -> ``asmopt.branch`` exact rel8/rel32 relaxation
    -> structural formal proof + ISA/cost gates
    -> ``asmopt.rewrite`` writes a separate validated ELF copy.

No compiler IR, LLVM, CFG probabilities or PGO data is introduced.  The
performance model is an explicit *static structural* model: each block is
considered once, branch work comes from the existing CPU profile, and a
non-fallthrough control transfer carries one structural redirect charge.  It
does not invent edge probabilities.  Consequently a branch-encoding shortening
that only saves bytes is reported as a size-only improvement and rejected by
the performance objective; it is accepted only under the explicit size
objective (and still may not regress the modelled performance cost).

Formal acceptance is a proof obligation over native instructions:

* every original non-control instruction is preserved byte-for-byte modulo a
  recomputed RIP-relative displacement to the same absolute target;
* every original control-flow path is matched to the lowered physical layout
  for both outcomes of every conditional branch;
* a conditional inversion is proved by exhaustive truth-table evaluation of
  the x86 condition codes over all 32 combinations of CF, ZF, SF, OF and PF;
* all emitted instructions must be permitted by the configured ISA;
* unsupported transformations (indirect transfers, loop/jrcxz short-only
  branches, relocations overlapping the function, interior indirect/symbol
  references) are rejected with an explicit reason rather than approximated.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field, replace
from typing import Iterable, Mapping

from asmopt.branch import (BranchError, RelaxBlock, RelaxBranch, RelaxInsn,
                           SHORT_MAX, SHORT_MIN, assemble_instruction,
                           branch_insn_info, complementary_conditions,
                           invert_conditional, relax_layout)
from asmopt.cfg import (CALLING, CONDITIONAL, RETURNING, UNCONDITIONAL,
                        Block, Function)
from asmopt.cost import (CostEstimate, estimate, get_microarchitecture)
from asmopt.isa import ISAConfig, required_features
from asmopt.parse import (Decorated, Imm, Indirect, Insn, Mem, Reg, Target,
                          render)


class LayoutError(Exception):
    """A layout candidate cannot be lowered, encoded or proved."""


# ---------------------------------------------------------------------------
# Public result records
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class LayoutOptions:
    cpu: str = "znver1"
    isa: ISAConfig = ISAConfig.resolve(simd="SSE2")
    objective: str = "performance"       # performance | size
    enable_layout: bool = True
    enable_branch_distance: bool = True
    enable_branch_relaxation: bool = True
    max_layout_candidates: int = 64
    max_layout_iterations: int = 8
    max_block_moves: int = 64
    max_function_size: int = 0
    protected_blocks: tuple[int, ...] = ()
    instruction_sizes: Mapping[int, int] = field(default_factory=dict)
    original_bytes: Mapping[int, bytes] = field(default_factory=dict)
    allow_tail_duplication: bool = True

    def __post_init__(self) -> None:
        if self.objective not in ("performance", "size"):
            raise ValueError("objective must be 'performance' or 'size'")
        if self.max_layout_candidates < 1:
            raise ValueError("max_layout_candidates must be >= 1")
        if self.max_layout_iterations < 1:
            raise ValueError("max_layout_iterations must be >= 1")
        if self.max_block_moves < 0:
            raise ValueError("max_block_moves must be >= 0")
        if self.max_function_size < 0:
            raise ValueError("max_function_size must be >= 0")
        # Fail before search on an unknown microarchitecture: an unknown cost
        # model can never become an acceptance oracle.
        get_microarchitecture(self.cpu)
        if not isinstance(self.isa, ISAConfig):
            raise ValueError("isa must be an ISAConfig")


@dataclass(frozen=True, slots=True)
class LayoutCost:
    cycles: float
    branch_issue_cycles: float
    redirect_cycles: float
    branch_cycles: float
    duplicate_body_cycles: float
    front_end_cycles: float
    decode_cycles: float
    fetch_cycles: float
    bytes: int
    instructions: int
    branches: int
    taken_transfers: int
    fallthroughs: int
    known: bool
    confidence: str
    cpu: str
    unknown: tuple[str, ...] = ()

    def strictly_better_than(self, other: "LayoutCost") -> bool:
        if not (self.known and other.known):
            return False
        return self.cycles < other.cycles - 1e-9

    def summary(self) -> dict[str, object]:
        return {
            "cycles": self.cycles if self.known else None,
            "branch_issue_cycles": self.branch_issue_cycles,
            "redirect_cycles": self.redirect_cycles,
            "branch_cycles": self.branch_cycles,
            "duplicate_body_cycles": self.duplicate_body_cycles,
            "front_end_cycles": self.front_end_cycles,
            "decode_cycles": self.decode_cycles,
            "fetch_cycles": self.fetch_cycles,
            "bytes": self.bytes,
            "instructions": self.instructions,
            "branches": self.branches,
            "taken_transfers": self.taken_transfers,
            "fallthroughs": self.fallthroughs,
            "known": self.known,
            "confidence": self.confidence,
            "cpu": self.cpu,
            "unknown": list(self.unknown),
        }


@dataclass(frozen=True, slots=True)
class BranchMetrics:
    original_rel32: int
    original_short: int
    converted_to_rel8: int
    remaining_rel32: int
    call_rel32_original: int
    call_rel32_remaining: int
    original_branch_bytes: int
    candidate_branch_bytes: int
    bytes_saved: int
    bytes_added: int
    shortening_bytes_saved: int
    removal_bytes_saved: int
    original_size: int
    candidate_size: int
    final_span_size: int = 0
    relax_iterations: int = 0

    @property
    def final_size(self) -> int:
        return self.final_span_size

    def summary(self) -> dict[str, int]:
        return {
            "rel32_original": self.original_rel32,
            "rel8_original": self.original_short,
            "rel32_converted_to_rel8": self.converted_to_rel8,
            "rel32_remaining": self.remaining_rel32,
            "call_rel32_original": self.call_rel32_original,
            "call_rel32_remaining": self.call_rel32_remaining,
            "original_branch_bytes": self.original_branch_bytes,
            "candidate_branch_bytes": self.candidate_branch_bytes,
            "bytes_saved": self.bytes_saved,
            "bytes_added": self.bytes_added,
            "shortening_bytes_saved": self.shortening_bytes_saved,
            "removal_bytes_saved": self.removal_bytes_saved,
            "original_size": self.original_size,
            "candidate_size": self.candidate_size,
            "final_size": self.final_span_size,
            "final_span_size": self.final_span_size,
            "relax_iterations": self.relax_iterations,
        }


@dataclass(frozen=True, slots=True)
class LayoutInstruction:
    addr: int
    insn: Insn
    size: int
    raw: bytes | None
    origin_addr: int | None
    role: str                 # body | call | jmp | jcc
    short: bool = False
    target_addr: int | None = None
    synthetic: bool = False
    duplicated_from: int | None = None
    inverted_from: str | None = None

    def report(self) -> dict[str, object]:
        return {
            "addr": self.addr,
            "size": self.size,
            "text": render(self.insn),
            "raw": self.raw.hex() if self.raw is not None else None,
            "origin_addr": self.origin_addr,
            "role": self.role,
            "short": self.short,
            "target_addr": self.target_addr,
            "synthetic": self.synthetic,
            "duplicated_from": self.duplicated_from,
            "inverted_from": self.inverted_from,
        }


@dataclass(frozen=True, slots=True)
class LayoutBlock:
    old_addr: int | None
    key: int
    new_addr: int
    size: int
    insns: tuple[LayoutInstruction, ...]
    kind: str
    succs: tuple[int, ...] = ()
    exits: tuple[Target, ...] = ()
    synthetic: bool = False
    emitted_empty: bool = False
    tail_duplicated_from: int | None = None

    def report(self) -> dict[str, object]:
        return {
            "old_addr": self.old_addr,
            "new_addr": self.new_addr,
            "size": self.size,
            "kind": self.kind,
            "synthetic": self.synthetic,
            "emitted_empty": self.emitted_empty,
            "tail_duplicated_from": self.tail_duplicated_from,
            "insns": [i.report() for i in self.insns],
        }


@dataclass(frozen=True, slots=True)
class LayoutVerification:
    equivalent: bool
    status: str
    reason: str
    obligations: tuple[str, ...] = ()

    def summary(self) -> dict[str, object]:
        return {
            "equivalent": self.equivalent,
            "status": self.status,
            "reason": self.reason,
            "obligations": list(self.obligations),
        }


@dataclass(frozen=True, slots=True)
class LayoutPlan:
    function_name: str
    function_addr: int
    original_order: tuple[int, ...]
    new_order: tuple[int, ...]
    blocks: tuple[LayoutBlock, ...]
    block_map: tuple[tuple[int, int], ...]
    branch_metrics: BranchMetrics
    cost_before: LayoutCost
    cost_after: LayoutCost
    verification: LayoutVerification
    isa_result: str
    isa_features: tuple[str, ...]
    transformations: tuple[str, ...]
    moved_blocks: int
    removed_jumps: int
    new_branches: int
    conditional_inversions: int
    redundant_branches_removed: int
    fallthroughs_before: int
    fallthroughs_after: int
    shortcuts: int
    merged_blocks: int
    duplicated_blocks: int
    synthetic_blocks: int
    original_size: int
    candidate_size: int
    strategy: str
    candidate_order_key: tuple[int, ...] = ()

    def mapped(self, old_addr: int) -> int:
        return dict(self.block_map)[old_addr]

    def report(self) -> dict[str, object]:
        def delta(before: float, after: float):
            if before == float("inf") or after == float("inf"):
                return None
            return after - before

        return {
            "function": self.function_name,
            "function_addr": self.function_addr,
            "strategy": self.strategy,
            "original_block_order": list(self.original_order),
            "new_block_order": list(self.new_order),
            "moves": self.moved_blocks,
            "removed_jumps": self.removed_jumps,
            "new_branches": self.new_branches,
            "conditional_inversions": self.conditional_inversions,
            "redundant_branches_removed": self.redundant_branches_removed,
            "fallthroughs_before": self.fallthroughs_before,
            "fallthroughs_after": self.fallthroughs_after,
            "shortcuts": self.shortcuts,
            "merged_blocks": self.merged_blocks,
            "duplicated_blocks": self.duplicated_blocks,
            "synthetic_blocks": self.synthetic_blocks,
            "transformations": list(self.transformations),
            "original_size": self.original_size,
            "candidate_size": self.candidate_size,
            "final_size": self.branch_metrics.final_span_size,
            "branch_metrics": self.branch_metrics.summary(),
            "cost_before": self.cost_before.summary(),
            "cost_after": self.cost_after.summary(),
            "cost_changes": {
                "cycles_delta": delta(self.cost_before.cycles,
                                      self.cost_after.cycles),
                "branch_cost_delta": (
                    self.cost_after.branch_cycles -
                    self.cost_before.branch_cycles),
                "branch_issue_delta": (
                    self.cost_after.branch_issue_cycles -
                    self.cost_before.branch_issue_cycles),
                "redirect_delta": (
                    self.cost_after.redirect_cycles -
                    self.cost_before.redirect_cycles),
                "duplicate_body_delta": (
                    self.cost_after.duplicate_body_cycles -
                    self.cost_before.duplicate_body_cycles),
                "front_end_delta": (
                    self.cost_after.front_end_cycles -
                    self.cost_before.front_end_cycles),
                "decode_delta": (self.cost_after.decode_cycles -
                                 self.cost_before.decode_cycles),
                "fetch_delta": (self.cost_after.fetch_cycles -
                                self.cost_before.fetch_cycles),
                "bytes_delta": (self.cost_after.bytes -
                                self.cost_before.bytes),
            },
            "model_confidence": self.cost_before.confidence,
            "verification": self.verification.summary(),
            "isa_result": self.isa_result,
            "isa_features": list(self.isa_features),
            "blocks": [b.report() for b in self.blocks],
        }

    def encoded_bytes(self) -> bytes:
        chunks: list[bytes] = []
        for block in self.blocks:
            for insn in block.insns:
                if insn.raw is None:
                    raise LayoutError(
                        f"no encoded bytes for instruction at 0x{insn.addr:x}")
                if len(insn.raw) != insn.size:
                    raise LayoutError(
                        f"encoded length mismatch at 0x{insn.addr:x}")
                chunks.append(insn.raw)
        return b"".join(chunks)


@dataclass(frozen=True, slots=True)
class LayoutEvaluation:
    strategy: str
    order: tuple[int, ...]
    accepted: bool
    rejection_reason: str
    verification_status: str
    isa_status: str
    plan: LayoutPlan | None = None


@dataclass(frozen=True, slots=True)
class LayoutResult:
    function: Function
    original_function: Function
    options: LayoutOptions
    accepted: bool
    reason: str
    plan: LayoutPlan | None
    original_plan: LayoutPlan | None
    evaluations: tuple[LayoutEvaluation, ...]
    stats: dict[str, int]
    rejection_reasons: dict[str, int]
    selected_strategy: str
    size_only: bool = False

    def report(self) -> dict[str, object]:
        plan = self.plan.report() if self.plan is not None else None
        return {
            "function": self.function.name,
            "function_addr": self.function.addr,
            "cpu": self.options.cpu,
            "objective": self.options.objective,
            "accepted": self.accepted,
            "reason": self.reason,
            "size_only": self.size_only,
            "selected_strategy": self.selected_strategy,
            "stats": dict(self.stats),
            "rejection_reasons": dict(self.rejection_reasons),
            "original_plan": (self.original_plan.report()
                              if self.original_plan is not None else None),
            "plan": plan,
            "evaluations": [
                {
                    "strategy": e.strategy,
                    "order": list(e.order),
                    "accepted": e.accepted,
                    "rejection_reason": e.rejection_reason,
                    "verification_status": e.verification_status,
                    "isa_status": e.isa_status,
                }
                for e in self.evaluations
            ],
        }


# ---------------------------------------------------------------------------
# Small operand / size helpers
# ---------------------------------------------------------------------------

def _is_direct_branch(insn: Insn) -> bool:
    return (insn.mnemonic in UNCONDITIONAL or insn.mnemonic in CONDITIONAL
            or insn.mnemonic in CALLING) and any(
                isinstance(o, Target) for o in insn.operands) and not any(
                isinstance(o, Indirect) for o in insn.operands)


def _has_indirect(insn: Insn) -> bool:
    return any(isinstance(o, Indirect) for o in insn.operands)


def _is_rip_got_call(insn: Insn) -> bool:
    """True for the PLT-less ``call *slot(%rip)`` form rewrite permits.

    The callee is loaded from a RIP-relative GOT slot and is external to the
    function span, so re-encoding the same-address body preserves semantics.
    Every other indirect transfer (including ``jmp *...(%rip)`` and
    ``call *%reg``) remains forbidden.
    """
    if insn.mnemonic not in ("call", "callq"):
        return False
    return any(
        isinstance(o, Indirect) and isinstance(o.inner, Mem)
        and o.inner.base == "rip"
        for o in insn.operands
    )


def _has_rip_relative(insn: Insn) -> bool:
    def walk(op) -> bool:
        if isinstance(op, (Decorated, Indirect)):
            return walk(op.inner)
        return isinstance(op, Mem) and op.base == "rip"
    return any(walk(o) for o in insn.operands)


def _all_insns(func: Function) -> list[Insn]:
    return [i for b in func.blocks for i in b.insns]


def _internal_absolute_reference(insn: Insn, start: int, end: int) -> int | None:
    """Return an absolute memory/immediate reference into [start, end), if any."""
    def walk(op):
        if isinstance(op, (Decorated, Indirect)):
            return walk(op.inner)
        if isinstance(op, Mem):
            # Absolute addressing has no base and no index (base==index==None);
            # the displacement itself is the complete effective address.
            if op.base is None and op.index is None and op.disp is not None:
                if start <= op.disp < end:
                    return op.disp
            return None
        if isinstance(op, Imm):
            v = op.value
            if start <= v < end:
                return v
            return None
        return None

    for op in insn.operands:
        found = walk(op)
        if found is not None:
            return found
    return None


def _resolved_sizes(func: Function,
                    provided: Mapping[int, int]) -> dict[int, int]:
    """Original instruction sizes: explicit binary sizes then address gaps."""
    insns = sorted(_all_insns(func), key=lambda i: i.addr)
    out: dict[int, int] = {}
    for idx, insn in enumerate(insns):
        if insn.addr in provided:
            size = int(provided[insn.addr])
            if not 1 <= size <= 15:
                raise LayoutError(f"invalid instruction size for 0x{insn.addr:x}")
            out[insn.addr] = size
            continue
        if idx + 1 < len(insns):
            gap = insns[idx + 1].addr - insn.addr
            if 1 <= gap <= 15:
                out[insn.addr] = gap
                continue
        # Synthetic unit/CFG fixtures may not carry raw bytes.  Use the
        # smallest canonical x86 encoding that is consistent with the
        # mnemonic; binary integration always supplies raw sizes.
        if insn.mnemonic in RETURNING:
            out[insn.addr] = 1
        elif insn.mnemonic == "nop":
            out[insn.addr] = 1
        elif insn.mnemonic in UNCONDITIONAL:
            out[insn.addr] = 5
        elif insn.mnemonic in CONDITIONAL:
            out[insn.addr] = 6
        elif insn.mnemonic in CALLING:
            out[insn.addr] = 5
        else:
            out[insn.addr] = 4
    return out


def _branch_signature(insn: Insn, size: int):
    kind, cc, target = branch_insn_info(insn)
    return kind, cc, target, size


def _replace_rip(insn: Insn, old_size: int, new_addr: int,
                 new_size: int, map_target=None) -> Insn:
    def walk(op):
        if isinstance(op, Mem) and op.base == "rip":
            old_disp = op.disp or 0
            old_target = insn.addr + old_size + old_disp
            new_target = (map_target(old_target) if map_target is not None
                          else old_target)
            new_disp = new_target - (new_addr + new_size)
            return replace(op, disp=new_disp)
        if isinstance(op, Decorated):
            return replace(op, inner=walk(op.inner))
        if isinstance(op, Indirect):
            return replace(op, inner=walk(op.inner))
        return op
    ops = tuple(walk(o) for o in insn.operands)
    return replace(insn, addr=new_addr, operands=ops)


def _canonical_operand(op, *, insn_addr: int, insn_size: int,
                       rip_target_map=None):
    if isinstance(op, Mem) and op.base == "rip":
        target = insn_addr + insn_size + (op.disp or 0)
        if rip_target_map is not None:
            target = rip_target_map(target)
        return ("rip_mem", op.seg, target, op.index, op.scale)
    if isinstance(op, Mem):
        return ("mem", op.seg, op.disp, op.base, op.index, op.scale)
    if isinstance(op, Decorated):
        return ("dec", _canonical_operand(op.inner, insn_addr=insn_addr,
                                          insn_size=insn_size,
                                          rip_target_map=rip_target_map),
                op.mask, op.zeroing)
    if isinstance(op, Indirect):
        return ("ind", _canonical_operand(op.inner, insn_addr=insn_addr,
                                          insn_size=insn_size,
                                          rip_target_map=rip_target_map))
    if isinstance(op, Target):
        return ("target", int(op.addr))
    return op


def _canonical_insn(insn: Insn, size: int, rip_target_map=None):
    return (tuple(insn.prefixes), insn.mnemonic,
            tuple(_canonical_operand(o, insn_addr=insn.addr,
                                     insn_size=size,
                                     rip_target_map=rip_target_map)
                  for o in insn.operands))


def _instruction_allowed(insn: Insn, isa: ISAConfig) -> tuple[bool, str]:
    try:
        feats = required_features(insn)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        return False, f"unknown_feature:{insn.mnemonic}:{exc}"
    if "unknown" in feats:
        return False, f"unknown_feature:{insn.mnemonic}"
    missing = sorted(f for f in feats if f not in isa.features)
    if missing:
        return False, "missing_isa:" + ",".join(missing)
    return True, "allowed"


def _branch_insn_features(insns: Iterable[Insn]) -> tuple[str, ...]:
    out: set[str] = set()
    try:
        for insn in insns:
            out.update(required_features(insn))
    except (AttributeError, KeyError, TypeError, ValueError):
        out.add("unknown")
    return tuple(sorted(out))


# ---------------------------------------------------------------------------
# Emission templates and lowering
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class _Ref:
    kind: str                 # 'block' | 'abs'
    value: int                # old block addr for block, absolute for abs


@dataclass
class _Emit:
    uid: int
    template: Insn
    role: str                 # body | call | jmp | jcc
    origin_addr: int | None
    original_size: int | None
    fixed_size: int = 0
    raw: bytes | None = None
    branch: object | None = None   # _Ref for branch/call
    synthetic: bool = False
    duplicated_from: int | None = None
    inverted_from: str | None = None
    duplicate_of_uid: int | None = None


@dataclass
class _EmitBlock:
    key: int
    old_addr: int | None
    emits: list[_Emit]
    synthetic: bool = False
    tags: list[str] = field(default_factory=list)
    tail_duplicated_from: int | None = None


@dataclass
class _Lowered:
    emissions: list[_EmitBlock]
    order: tuple[int, ...]
    old_next: dict[int, int | None]
    old_index: dict[int, Block]
    pure_jump: dict[int, _Ref]
    transformations: list[str]
    removed_jumps: int
    new_branches: int
    conditional_inversions: int
    redundant_removed: int
    shortcuts: int
    synthetic_blocks: int
    duplicated_blocks: int


def _is_pure_jump(block: Block) -> tuple[bool, _Ref | None]:
    if block.kind != "jmp" or len(block.insns) != 1:
        return False, None
    insn = block.insns[0]
    if any(not p.startswith("rex") for p in insn.prefixes):
        return False, None
    targets = [o for o in insn.operands if isinstance(o, Target)]
    if len(targets) != 1 or len(insn.operands) != 1:
        return False, None
    return True, _Ref("abs", int(targets[0].addr))


def _classify_ref(addr: int, block_keys: set[int]) -> _Ref:
    return _Ref("block", addr) if addr in block_keys else _Ref("abs", addr)


def _resolve_forward(ref: _Ref, pure: dict[int, _Ref],
                     block_keys: set[int]) -> tuple[_Ref, int]:
    """Resolve a branch reference through jump-only blocks.

    Returns the resolved reference and the number of jump-only blocks skipped.
    Cycles are left untouched (the original branch still preserves them).
    """
    cur = ref
    seen: set[int] = set()
    skipped = 0
    while cur.kind == "block" and cur.value in pure:
        if cur.value in seen:
            return ref, 0
        seen.add(cur.value)
        nxt = pure[cur.value]
        if nxt.kind == "block":
            nxt = _Ref("block", nxt.value)
        else:
            nxt = _classify_ref(nxt.value, block_keys)
        if nxt == cur:
            break
        # Re-classify an absolute target that fell back inside the function.
        if nxt.kind == "abs" and nxt.value in block_keys:
            nxt = _Ref("block", nxt.value)
        cur = nxt
        skipped += 1
        if skipped > len(pure) + 1:
            return ref, 0
    return cur, skipped


def _tail_duplicate_eligible(block: Block) -> bool:
    """A small, side-effect-preserving block that ends in a return.

    Duplicating a return tail can replace an unconditional jump with a
    fallthrough.  We deliberately restrict eligibility to straight-line
    bodies ending in a returning instruction: no calls, branches, indirect
    operands or absolute target operands.  RIP-relative body references are
    supported because the materialise pass re-encodes them against the new
    instruction address.
    """
    if block.kind != "ret" or not block.insns:
        return False
    if block.insns[-1].mnemonic not in ("ret", "retq"):
        return False
    for insn in block.insns[:-1]:
        if (insn.mnemonic in CALLING or insn.mnemonic in UNCONDITIONAL or
                insn.mnemonic in CONDITIONAL or insn.mnemonic in RETURNING or
                any(isinstance(o, (Target, Indirect)) for o in insn.operands)):
            return False
    return True


def _lower_order(func: Function, order: tuple[int, ...], sizes: Mapping[int, int],
                 raw_bytes: Mapping[int, bytes], *,
                 allow_branch_distance: bool = True,
                 allow_tail_duplication: bool = False,
                 allow_layout_transforms: bool = True) -> _Lowered:
    blocks = func.blocks
    old_index = {b.addr: b for b in blocks}
    if set(order) != set(old_index) or len(order) != len(old_index):
        raise LayoutError("layout order is not a permutation of function blocks")
    # Detect branch/call references into the original function span that do
    # not land on a basic-block boundary (for example a jump into the middle
    # of an instruction or embedded data).  Such an address is not movable
    # and cannot be treated as an external target merely because the
    # rewritten span may become shorter.
    original_insns = _all_insns(func)
    old_span_end = max((i.addr + sizes[i.addr] for i in original_insns),
                       default=func.addr)
    for insn in original_insns:
        for op in insn.operands:
            if not isinstance(op, Target):
                continue
            target = int(op.addr)
            if func.addr <= target < old_span_end and \
                    target not in old_index:
                raise LayoutError(
                    f"branch/call target 0x{target:x} inside function is "
                    "not a block start")
        absolute = _internal_absolute_reference(insn, func.addr, old_span_end)
        if absolute is not None:
            raise LayoutError(
                f"absolute reference 0x{absolute:x} inside function is not "
                "relocatable")
    old_next: dict[int, int | None] = {}
    for i, b in enumerate(blocks):
        old_next[b.addr] = blocks[i + 1].addr if i + 1 < len(blocks) else None
    block_keys = set(old_index)

    pure: dict[int, _Ref] = {}
    for b in blocks:
        ok, ref = _is_pure_jump(b)
        if ok and ref is not None:
            if ref.kind == "abs" and ref.value in block_keys:
                ref = _Ref("block", ref.value)
            pure[b.addr] = ref

    uid_counter = 0

    def next_uid() -> int:
        nonlocal uid_counter
        v = uid_counter
        uid_counter += 1
        return v

    def make_fixed(insn: Insn, *, role: str = "body") -> _Emit:
        size = sizes[insn.addr]
        if role == "call":
            _kind, _cc, target = branch_insn_info(insn)
            ref = _classify_ref(target, block_keys)
            return _Emit(next_uid(), insn, "call", insn.addr, size,
                         branch=ref, raw=raw_bytes.get(insn.addr))
        return _Emit(next_uid(), insn, "body", insn.addr, size,
                     fixed_size=size, raw=raw_bytes.get(insn.addr))

    def make_branch(template: Insn, *, role: str, target_ref: _Ref,
                    origin_addr: int | None, original_size: int | None,
                    synthetic: bool = False) -> _Emit:
        return _Emit(next_uid(), template, role, origin_addr, original_size,
                     branch=target_ref, synthetic=synthetic,
                     raw=None)

    transformations: list[str] = []
    removed_jumps = 0
    new_branches = 0
    inversions = 0
    redundant = 0
    shortcuts = 0
    synthetic_count = 0
    dup_count = 0
    synthetic_keys = 0
    emissions: list[_EmitBlock] = []

    def new_synthetic_key() -> int:
        nonlocal synthetic_keys
        synthetic_keys += 1
        # Negative keys cannot collide with real function addresses.
        return -(synthetic_keys)

    def make_tail_duplicate(target_addr: int) -> _EmitBlock:
        nonlocal dup_count
        target_block = old_index[target_addr]
        copied: list[_Emit] = []
        for insn in target_block.insns:
            emit = make_fixed(insn, role="body")
            emit.duplicated_from = target_addr
            emit.synthetic = True
            copied.append(emit)
        dup_count += 1
        transformations.append("tail_duplication")
        return _EmitBlock(
            new_synthetic_key(), None, copied, synthetic=True,
            tags=["tail_duplicate"], tail_duplicated_from=target_addr)

    for oi, old_addr in enumerate(order):
        b = old_index[old_addr]
        next_phys = order[oi + 1] if oi + 1 < len(order) else None
        eb = _EmitBlock(old_addr, old_addr, [], synthetic=False)
        pending_synth: _EmitBlock | None = None

        if b.kind == "indirect":
            raise LayoutError("indirect control transfer inside function")
        if b.kind in ("jmp", "cond"):
            if not b.insns or not _is_direct_branch(b.insns[-1]):
                raise LayoutError(
                    f"unsupported {b.kind} block terminator at 0x{b.addr:x}")
            body = b.insns[:-1]
            term = b.insns[-1]
        else:
            body = b.insns
            term = None

        for insn in body:
            if _is_direct_branch(insn) and insn.mnemonic in CALLING:
                eb.emits.append(make_fixed(insn, role="call"))
            elif _is_rip_got_call(insn):
                eb.emits.append(make_fixed(insn, role="body"))
            else:
                if _has_indirect(insn):
                    raise LayoutError(
                        f"indirect transfer inside body at 0x{insn.addr:x}")
                if _is_direct_branch(insn):
                    raise LayoutError(
                        f"unexpected direct branch in block body at "
                        f"0x{insn.addr:x}")
                if insn.mnemonic in RETURNING and insn is not body[-1]:
                    raise LayoutError(
                        f"terminator inside block body at 0x{insn.addr:x}")
                eb.emits.append(make_fixed(insn, role="body"))

        if b.kind == "jmp":
            assert term is not None
            _kind, _cc, target = branch_insn_info(term)
            orig_ref = _classify_ref(target, block_keys)
            res_ref, skipped = _resolve_forward(orig_ref, pure, block_keys)
            # Remove the jump when the next physical block is either the
            # original target or the forwarded target.  Falling into a
            # jump-only block is as good as skipping its jump.
            fall = allow_layout_transforms and next_phys is not None and (
                (orig_ref.kind == "block" and next_phys == orig_ref.value) or
                (res_ref.kind == "block" and next_phys == res_ref.value))
            if fall:
                removed_jumps += 1
                eb.tags.append("remove_jump")
                transformations.append("remove_jump")
                shortcuts += skipped
            elif (allow_layout_transforms and allow_tail_duplication and
                  res_ref.kind == "block" and
                  _tail_duplicate_eligible(old_index[res_ref.value])):
                pending_synth = make_tail_duplicate(res_ref.value)
                removed_jumps += 1
                eb.tags.append("tail_duplicate_remove_jump")
                transformations.append("remove_jump")
                shortcuts += skipped
            else:
                emit = make_branch(term, role="jmp", target_ref=res_ref,
                                   origin_addr=term.addr,
                                   original_size=sizes[term.addr])
                eb.emits.append(emit)
                shortcuts += skipped

        elif b.kind == "cond":
            assert term is not None
            _kind, _cc, target = branch_insn_info(term)
            orig_taken = _classify_ref(target, block_keys)
            fall_addr = old_next[old_addr]
            if fall_addr is None:
                raise LayoutError(
                    f"conditional block at 0x{old_addr:x} has no fallthrough")
            orig_fall = _Ref("block", fall_addr)
            res_taken, sk_t = _resolve_forward(orig_taken, pure, block_keys)
            res_fall, sk_f = _resolve_forward(orig_fall, pure, block_keys)
            if allow_layout_transforms and res_taken == res_fall:
                redundant += 1
                transformations.append("redundant_branch")
                shortcuts += min(sk_t, sk_f)
                if res_taken.kind == "block" and next_phys == res_taken.value:
                    eb.tags.append("redundant_fallthrough")
                elif (allow_tail_duplication and res_taken.kind == "block" and
                      _tail_duplicate_eligible(old_index[res_taken.value])):
                    pending_synth = make_tail_duplicate(res_taken.value)
                    eb.tags.append("redundant_tail_duplicate")
                else:
                    jmp_t = Insn(term.addr, term.prefixes, "jmp",
                                 (Target(res_taken.value, None),), None)
                    eb.emits.append(make_branch(
                        jmp_t, role="jmp", target_ref=res_taken,
                        origin_addr=term.addr,
                        original_size=sizes[term.addr]))
            elif allow_layout_transforms and next_phys is not None and \
                    res_taken.kind == "block" and next_phys == res_taken.value:
                inv = invert_conditional(term.mnemonic)
                inv_term = replace(term, mnemonic=inv)
                emit = make_branch(
                    inv_term, role="jcc", target_ref=res_fall,
                    origin_addr=term.addr, original_size=sizes[term.addr])
                emit.inverted_from = term.mnemonic
                inversions += 1
                eb.emits.append(emit)
                eb.tags.append("invert_conditional")
                transformations.append("invert_conditional")
                shortcuts += sk_f
            elif allow_layout_transforms and next_phys is not None and \
                    res_fall.kind == "block" and next_phys == res_fall.value:
                emit = make_branch(
                    term, role="jcc", target_ref=res_taken,
                    origin_addr=term.addr, original_size=sizes[term.addr])
                eb.emits.append(emit)
                shortcuts += sk_t
            elif allow_layout_transforms and next_phys is not None and \
                    orig_taken.kind == "block" and next_phys == orig_taken.value:
                # resolved target differs but the literal next block is the
                # original taken target: invert so it becomes the fallthrough.
                inv = invert_conditional(term.mnemonic)
                inv_term = replace(term, mnemonic=inv)
                emit = make_branch(
                    inv_term, role="jcc", target_ref=orig_fall,
                    origin_addr=term.addr, original_size=sizes[term.addr])
                emit.inverted_from = term.mnemonic
                inversions += 1
                eb.emits.append(emit)
                eb.tags.append("invert_conditional")
                transformations.append("invert_conditional")
            elif allow_layout_transforms and next_phys is not None and \
                    orig_fall.kind == "block" and next_phys == orig_fall.value:
                emit = make_branch(
                    term, role="jcc", target_ref=orig_taken,
                    origin_addr=term.addr, original_size=sizes[term.addr])
                eb.emits.append(emit)
            elif (allow_layout_transforms and allow_tail_duplication and
                  res_fall.kind == "block" and
                  _tail_duplicate_eligible(old_index[res_fall.value])):
                emit = make_branch(
                    term, role="jcc", target_ref=res_taken,
                    origin_addr=term.addr, original_size=sizes[term.addr])
                eb.emits.append(emit)
                pending_synth = make_tail_duplicate(res_fall.value)
                eb.tags.append("tail_duplicate_fallthrough")
                shortcuts += sk_t + sk_f
            elif not allow_layout_transforms:
                emit = make_branch(
                    term, role="jcc", target_ref=orig_taken,
                    origin_addr=term.addr, original_size=sizes[term.addr])
                eb.emits.append(emit)
            else:
                # Neither successor is physically next.  Keep the taken
                # conditional branch in this block and insert an explicit
                # trampoline block (a single jmp to the original fallthrough)
                # immediately after it.
                emit = make_branch(
                    term, role="jcc", target_ref=res_taken,
                    origin_addr=term.addr, original_size=sizes[term.addr])
                eb.emits.append(emit)
                synth_key = new_synthetic_key()
                jmp_t = Insn(term.addr, (), "jmp",
                             (Target(0, None),), None)
                tramp_emit = make_branch(
                    jmp_t, role="jmp", target_ref=res_fall,
                    origin_addr=None, original_size=None,
                    synthetic=True)
                new_branches += 1
                synthetic_count += 1
                pending_synth = _EmitBlock(
                    synth_key, None, [tramp_emit], synthetic=True,
                    tags=["trampoline"])
                transformations.append("synthetic_trampoline")
                shortcuts += sk_t + sk_f

        elif b.kind == "fallthrough":
            succ = old_next[old_addr]
            if succ is None:
                # A function-ending fallthrough block inherits its successor
                # from physical adjacency outside the function.  It may only
                # stay at the physical end of the rewritten span.
                if next_phys is not None:
                    raise LayoutError(
                        "function-ending fallthrough block must stay last")
            if succ is not None:
                orig_ref = _Ref("block", succ)
                res_ref, skipped = _resolve_forward(orig_ref, pure, block_keys)
                if next_phys is not None and (
                        next_phys == orig_ref.value or
                        (res_ref.kind == "block" and
                         next_phys == res_ref.value)):
                    shortcuts += skipped
                elif (not allow_layout_transforms and
                      next_phys == orig_ref.value):
                    shortcuts += skipped
                elif (allow_layout_transforms and allow_tail_duplication and
                      res_ref.kind == "block" and
                      _tail_duplicate_eligible(old_index[res_ref.value])):
                    pending_synth = make_tail_duplicate(res_ref.value)
                    eb.tags.append("tail_duplicate_fallthrough")
                    shortcuts += skipped
                elif not allow_layout_transforms:
                    raise LayoutError(
                        "fallthrough block is not physically adjacent in "
                        "its original order")
                else:
                    jmp_t = Insn((body[-1].addr if body else old_addr), (),
                                 "jmp", (Target(res_ref.value, None),), None)
                    eb.emits.append(make_branch(
                        jmp_t, role="jmp", target_ref=res_ref,
                        origin_addr=None, original_size=None,
                        synthetic=True))
                    new_branches += 1
                    eb.tags.append("new_fallthrough_jump")
                    transformations.append("new_fallthrough_jump")
                    shortcuts += skipped
        elif b.kind == "ret":
            # The returning instruction is part of body and emitted unchanged.
            pass
        else:
            raise LayoutError(f"unsupported block kind {b.kind!r}")

        if not eb.emits:
            eb.tags.append("emitted_empty")
        emissions.append(eb)
        if pending_synth is not None:
            emissions.append(pending_synth)

    return _Lowered(
        emissions=emissions,
        order=order,
        old_next=old_next,
        old_index=old_index,
        pure_jump=pure,
        transformations=transformations,
        removed_jumps=removed_jumps,
        new_branches=new_branches,
        conditional_inversions=inversions,
        redundant_removed=redundant,
        shortcuts=shortcuts,
        synthetic_blocks=synthetic_count,
        duplicated_blocks=dup_count,
    )


# ---------------------------------------------------------------------------
# Materialise physical layout and branch relaxation
# ---------------------------------------------------------------------------

@dataclass
class _Materialized:
    func: Function
    lowered: _Lowered
    relaxation: object
    blocks: tuple[LayoutBlock, ...]
    candidate_function: Function
    block_map: dict[int, int]
    final_addr_to_index: dict[int, int]
    key_to_index: dict[int, int]
    effective_index: dict[int, int | None]
    new_addr_to_old: dict[int, int]
    old_insn_new: dict[int, int]
    old_block_new: dict[int, int]
    old_span_end: int


def _effective_next_indices(blocks: tuple[LayoutBlock, ...]) -> list[int | None]:
    nxt: list[int | None] = [None] * len(blocks)
    following: int | None = None
    for i in range(len(blocks) - 1, -1, -1):
        if blocks[i].insns:
            following = i
        nxt[i] = following
    return nxt


def _block_kind_from_insns(insns: tuple[LayoutInstruction, ...]) -> str:
    if not insns:
        return "empty"
    last = insns[-1]
    if last.role == "jcc":
        return "cond"
    if last.role == "jmp":
        return "jmp"
    if last.insn.mnemonic in RETURNING:
        return "ret"
    return "fallthrough"


def _materialize(func: Function, lowered: _Lowered,
                 sizes: Mapping[int, int], raw_bytes: Mapping[int, bytes],
                 options: LayoutOptions) -> _Materialized:
    dynamic_branch_sizes = bool(
        options.enable_branch_distance and options.enable_branch_relaxation)
    relax_blocks: list[RelaxBlock] = []
    for emission in lowered.emissions:
        r_insns: list[RelaxInsn] = []
        for emit in emission.emits:
            if emit.branch is not None:
                ref = emit.branch
                assert isinstance(ref, _Ref)
                if emit.role == "call":
                    kind, cc = "call", None
                else:
                    kind, cc, _target = branch_insn_info(emit.template)
                target_key = ref.value if ref.kind == "block" else None
                target_abs = ref.value if ref.kind == "abs" else None
                if kind == "call":
                    allow_short = False
                elif dynamic_branch_sizes:
                    allow_short = True
                else:
                    # Preserve the original structural width when dynamic
                    # relaxation is disabled.  An originally-short branch is
                    # allowed to stay short only if it still fits; the check
                    # below rejects the candidate if it no longer does.
                    allow_short = bool(
                        emit.original_size == 2 and emit.role in ("jmp", "jcc"))
                r_insns.append(RelaxInsn(
                    uid=emit.uid,
                    branch=RelaxBranch(kind, cc, target_key, target_abs,
                                       allow_short)))
            else:
                r_insns.append(RelaxInsn(uid=emit.uid, size=emit.fixed_size))
        relax_blocks.append(RelaxBlock(emission.key, tuple(r_insns)))

    try:
        relaxation = relax_layout(relax_blocks, base_addr=func.addr)
    except (BranchError, ValueError) as exc:
        raise LayoutError(f"branch relaxation failed: {exc}") from exc

    rel_insn_addr = dict(relaxation.insn_addresses)
    rel_insn_size = dict(relaxation.insn_sizes)
    rel_branch = dict(relaxation.branches)
    rel_block_addr = dict(relaxation.block_addresses)

    if not dynamic_branch_sizes:
        for emission in lowered.emissions:
            for emit in emission.emits:
                if (emit.branch is not None and
                        emit.role in ("jmp", "jcc") and
                        emit.original_size == 2):
                    if not rel_branch[emit.uid].short:
                        raise LayoutError(
                            "branch_relaxation_disabled: original short "
                            f"branch at 0x{emit.origin_addr or 0:x} no "
                            "longer fits in rel8")

    old_block_new: dict[int, int] = {}
    for emission in lowered.emissions:
        if emission.old_addr is not None:
            old_block_new[emission.old_addr] = rel_block_addr[emission.key]
    old_insn_new: dict[int, int] = {}
    for emission in lowered.emissions:
        for emit in emission.emits:
            if emit.origin_addr is not None and emit.duplicated_from is None:
                old_insn_new.setdefault(emit.origin_addr,
                                        rel_insn_addr[emit.uid])
    original_insns = _all_insns(func)
    old_span_end = max((i.addr + sizes[i.addr] for i in original_insns),
                       default=func.addr)

    def map_rip_target(old_target: int) -> int:
        if func.addr <= old_target < old_span_end:
            if old_target in old_block_new:
                return old_block_new[old_target]
            if old_target in old_insn_new:
                return old_insn_new[old_target]
            raise LayoutError(
                f"unsupported RIP-relative target 0x{old_target:x} "
                "inside the rewritten function")
        return old_target

    blocks: list[LayoutBlock] = []
    for emission in lowered.emissions:
        out_insns: list[LayoutInstruction] = []
        for emit in emission.emits:
            addr = rel_insn_addr[emit.uid]
            size = rel_insn_size[emit.uid]
            if emit.branch is not None:
                ref = emit.branch
                assert isinstance(ref, _Ref)
                rb = rel_branch[emit.uid]
                target_addr = rb.target_addr
                symbol = None
                if ref.kind == "abs" and emit.template.operands:
                    orig_op = emit.template.operands[0]
                    if isinstance(orig_op, Target) and orig_op.addr == ref.value:
                        symbol = orig_op.symbol
                final_insn = Insn(
                    addr, emit.template.prefixes, emit.template.mnemonic,
                    (Target(target_addr, symbol),),
                    emit.template.comment)
                raw = rb.raw
                role = emit.role
                short = rb.short if role in ("jmp", "jcc") else False
                out_insns.append(LayoutInstruction(
                    addr=addr, insn=final_insn, size=size, raw=raw,
                    origin_addr=emit.origin_addr, role=role, short=short,
                    target_addr=target_addr, synthetic=emit.synthetic,
                    duplicated_from=emit.duplicated_from,
                    inverted_from=emit.inverted_from))
            else:
                template = emit.template
                orig_size = emit.original_size or emit.fixed_size
                if _has_rip_relative(template):
                    final_insn = _replace_rip(template, orig_size, addr, size,
                                              map_rip_target)
                    # Exact RIP-relative re-encoding is deferred until one
                    # plan is selected; candidate scoring must not spawn two
                    # assembler subprocesses per instruction per candidate.
                    raw = None
                else:
                    final_insn = replace(template, addr=addr)
                    raw = emit.raw
                out_insns.append(LayoutInstruction(
                    addr=addr, insn=final_insn, size=size, raw=raw,
                    origin_addr=emit.origin_addr, role=emit.role,
                    synthetic=emit.synthetic,
                    duplicated_from=emit.duplicated_from,
                    inverted_from=emit.inverted_from))
        block_insns = tuple(out_insns)
        kind = _block_kind_from_insns(block_insns)
        block_size = sum(i.size for i in block_insns)
        blocks.append(LayoutBlock(
            old_addr=emission.old_addr,
            key=emission.key,
            new_addr=rel_block_addr[emission.key],
            size=block_size,
            insns=block_insns,
            kind=kind,
            synthetic=emission.synthetic,
            emitted_empty=not block_insns,
            tail_duplicated_from=emission.tail_duplicated_from,
        ))

    block_tuple = tuple(blocks)
    key_to_index = {b.key: i for i, b in enumerate(block_tuple)}
    final_addr_to_index: dict[int, int] = {}
    new_addr_to_old: dict[int, int] = {}
    for i, b in enumerate(block_tuple):
        if b.insns and b.new_addr not in final_addr_to_index:
            final_addr_to_index[b.new_addr] = i
            if b.old_addr is not None:
                new_addr_to_old[b.new_addr] = b.old_addr
            elif b.tail_duplicated_from is not None:
                new_addr_to_old[b.new_addr] = b.tail_duplicated_from

    # Effective index of a block key after skipping zero-length emitted
    # blocks (they have the same address as their physical successor).
    effective_index: dict[int, int | None] = {}
    for i, b in enumerate(block_tuple):
        j = i
        while j < len(block_tuple) and not block_tuple[j].insns:
            j += 1
        effective_index[b.key] = j if j < len(block_tuple) else None

    # Fill CFG successors/exits for the materialised physical blocks.
    final_blocks: list[LayoutBlock] = []
    for i, b in enumerate(block_tuple):
        succs: list[int] = []
        exits: list[Target] = []
        insns = b.insns
        if insns:
            last = insns[-1]
            if last.role in ("jmp", "jcc") and last.target_addr is not None:
                if last.target_addr in final_addr_to_index:
                    succs.append(last.target_addr)
                else:
                    exits.append(Target(last.target_addr, None))
            if last.role == "jcc" or b.kind == "fallthrough":
                # Physical fallthrough goes to the next non-empty block.
                nxt = i + 1
                while nxt < len(block_tuple) and not block_tuple[nxt].insns:
                    nxt += 1
                if nxt < len(block_tuple):
                    succs.append(block_tuple[nxt].new_addr)
        final_blocks.append(replace(b, succs=tuple(succs),
                                    exits=tuple(exits)))
    block_tuple = tuple(final_blocks)
    blocks = block_tuple

    block_map = {b.old_addr: b.new_addr for b in blocks
                 if b.old_addr is not None}

    # Candidate Function: executable (non-empty) blocks in physical order.
    cand_blocks: list[Block] = []
    for b in blocks:
        if not b.insns:
            continue
        insn_tuple = tuple(i.insn for i in b.insns)
        if b.kind == "cond":
            succs2: list[int] = []
            exits2: list[Target] = []
            last = b.insns[-1]
            assert last.target_addr is not None
            if last.target_addr in final_addr_to_index:
                succs2.append(last.target_addr)
            else:
                exits2.append(Target(last.target_addr, None))
            succs2.extend(s for s in b.succs if s not in succs2)
            succs_final = tuple(succs2)
            exits_final = tuple(exits2)
        else:
            succs_final = b.succs
            exits_final = b.exits
        calls = tuple(
            op for insn in insn_tuple if insn.mnemonic in CALLING
            for op in insn.operands if isinstance(op, Target))
        cand_blocks.append(Block(
            addr=b.new_addr,
            insns=insn_tuple,
            kind=b.kind,
            succs=succs_final,
            exits=exits_final,
            calls=calls,
        ))
    if not cand_blocks:
        raise LayoutError("layout emits no executable instructions")
    preds: dict[int, list[int]] = {b.addr: [] for b in cand_blocks}
    for cb in cand_blocks:
        for s in cb.succs:
            if s in preds:
                preds[s].append(cb.addr)
    candidate_function = Function(
        func.name, func.addr, tuple(cand_blocks),
        {k: tuple(v) for k, v in preds.items()})
    return _Materialized(
        func=func,
        lowered=lowered,
        relaxation=relaxation,
        blocks=blocks,
        candidate_function=candidate_function,
        block_map=block_map,
        final_addr_to_index=final_addr_to_index,
        key_to_index=key_to_index,
        effective_index=effective_index,
        new_addr_to_old=new_addr_to_old,
        old_insn_new=old_insn_new,
        old_block_new=old_block_new,
        old_span_end=old_span_end,
    )


# ---------------------------------------------------------------------------
# Baseline records, branch metrics and static cost model
# ---------------------------------------------------------------------------

def _baseline_blocks(func: Function, sizes: Mapping[int, int],
                     raw_bytes: Mapping[int, bytes]) -> tuple[LayoutBlock, ...]:
    out: list[LayoutBlock] = []
    for b in func.blocks:
        insns: list[LayoutInstruction] = []
        for insn in b.insns:
            size = sizes[insn.addr]
            direct = _is_direct_branch(insn)
            if direct and insn.mnemonic in UNCONDITIONAL:
                role = "jmp"
            elif direct and insn.mnemonic in CONDITIONAL:
                role = "jcc"
            elif direct and insn.mnemonic in CALLING:
                role = "call"
            else:
                role = "body"
            target = None
            if direct:
                target = next(o.addr for o in insn.operands
                              if isinstance(o, Target))
            short = bool(role in ("jmp", "jcc") and size == 2)
            insns.append(LayoutInstruction(
                addr=insn.addr, insn=insn, size=size,
                raw=raw_bytes.get(insn.addr), origin_addr=insn.addr,
                role=role, short=short, target_addr=target))
        total = sum(i.size for i in insns)
        out.append(LayoutBlock(
            old_addr=b.addr, key=b.addr, new_addr=b.addr, size=total,
            insns=tuple(insns), kind=b.kind, succs=b.succs, exits=b.exits,
            synthetic=False, emitted_empty=not insns))
    return tuple(out)


def _micro_params(cpu: str):
    micro = get_microarchitecture(cpu)
    row = micro.latency.get("jmp")
    redirect = float(row.latency) if row is not None else 1.0
    return micro, redirect


def _layout_cost(blocks: tuple[LayoutBlock, ...], cpu: str) -> LayoutCost:
    """Static, profile-free structural cost.

    The data-processing body is identical between original and candidate and
    therefore cancels.  We charge the actual direct jmp/jcc instructions with
    the CPU profile's own rows, add one structural redirect unit per such
    branch (each basic block is considered once; no edge probability is
    invented), and charge known bodies only for tail-duplicated instructions.
    Front-end fetch/decode is reported separately and is not used to turn a
    shorter encoding alone into a claimed cycle reduction.
    """
    micro, redirect_unit = _micro_params(cpu)
    branch_issue = 0.0
    redirect_cycles = 0.0
    dup_body = 0.0
    unknown: list[str] = []
    branches = 0
    bytes_total = 0
    insn_total = 0
    for block in blocks:
        for item in block.insns:
            bytes_total += item.size
            insn_total += 1
            if item.role in ("jmp", "jcc"):
                est = estimate((item.insn,), cpu)
                if not est.known:
                    unknown.extend(est.unknown or (f"unknown branch {item.insn.mnemonic}",))
                else:
                    branch_issue += est.throughput
                branches += 1
                redirect_cycles += redirect_unit
            elif item.role == "body" and item.duplicated_from is not None:
                if item.insn.mnemonic in RETURNING:
                    # The return is executed on the same path either way; it
                    # is static code duplication, not extra dynamic work.
                    continue
                est = estimate((item.insn,), cpu)
                if not est.known:
                    unknown.extend(est.unknown or (f"unknown duplicate {item.insn.mnemonic}",))
                else:
                    dup_body += est.cycles
    decode = insn_total / micro.decode_width if micro.decode_width else 0.0
    fetch = bytes_total / micro.fetch_bytes if micro.fetch_bytes else 0.0
    front_end = max(decode, fetch)
    known = not unknown
    cycles = branch_issue + redirect_cycles + dup_body if known else float("inf")
    # Count blocks that physically fall through to a following executable
    # block without an unconditional branch.
    fallthroughs = 0
    nonempty = [b for b in blocks if b.insns]
    for i, block in enumerate(nonempty[:-1]):
        if block.kind in ("fallthrough", "cond"):
            fallthroughs += 1
    return LayoutCost(
        cycles=cycles,
        branch_issue_cycles=branch_issue,
        redirect_cycles=redirect_cycles,
        branch_cycles=branch_issue + redirect_cycles,
        duplicate_body_cycles=dup_body,
        front_end_cycles=front_end,
        decode_cycles=decode,
        fetch_cycles=fetch,
        bytes=bytes_total,
        instructions=insn_total,
        branches=branches,
        taken_transfers=branches,
        fallthroughs=fallthroughs,
        known=known,
        confidence="static_unweighted_no_profile",
        cpu=micro.name,
        unknown=tuple(unknown),
    )


def _branch_metrics(baseline: tuple[LayoutBlock, ...],
                    candidate: tuple[LayoutBlock, ...],
                    *, final_span_size: int,
                    relax_iterations: int) -> BranchMetrics:
    orig_sites: dict[int, tuple[str, int]] = {}
    for b in baseline:
        for item in b.insns:
            if item.role in ("jmp", "jcc", "call"):
                orig_sites[item.addr] = (item.role, item.size)
    cand_sites: list[LayoutInstruction] = [
        item for b in candidate for item in b.insns
        if item.role in ("jmp", "jcc", "call")
    ]
    orig_bytes = sum(size for _role, size in orig_sites.values())
    buddy_bytes = sum(item.size for item in cand_sites)
    orig_rel32 = sum(1 for role, size in orig_sites.values()
                     if role in ("jmp", "jcc") and size > 2)
    orig_short = sum(1 for role, size in orig_sites.values()
                     if role in ("jmp", "jcc") and size == 2)
    orig_call_rel32 = sum(1 for role, size in orig_sites.values()
                          if role == "call" and size > 2)
    remaining_rel32 = sum(1 for item in cand_sites
                          if item.role in ("jmp", "jcc") and item.size > 2)
    call_rel32 = sum(1 for item in cand_sites
                     if item.role == "call" and item.size > 2)
    seen_origins: list[int] = []
    per_origin: dict[int, list[LayoutInstruction]] = {}
    for item in cand_sites:
        if item.origin_addr in orig_sites:
            per_origin.setdefault(item.origin_addr, []).append(item)
            seen_origins.append(item.origin_addr)
    converted = 0
    shortening_saved = 0
    bytes_added = 0
    for origin, items in per_origin.items():
        o_role, o_size = orig_sites[origin]
        # A retained origin normally has exactly one emitted branch.  If a
        # transform ever duplicates it, all copies are counted in bytes.
        first = items[0]
        if first.role in ("jmp", "jcc") and first.size == 2 and o_size > 2:
            converted += 1
        shortening_saved += max(0, o_size - first.size)
        bytes_added += max(0, first.size - o_size)
        for extra in items[1:]:
            bytes_added += extra.size
    orig_origins = set(orig_sites)
    cand_origins = set(per_origin)
    removal_saved = sum(orig_sites[a][1] for a in orig_origins - cand_origins)
    for item in cand_sites:
        if item.origin_addr not in orig_origins:
            bytes_added += item.size
    bytes_saved = shortening_saved + removal_saved
    return BranchMetrics(
        original_rel32=orig_rel32,
        original_short=orig_short,
        converted_to_rel8=converted,
        remaining_rel32=remaining_rel32,
        call_rel32_original=orig_call_rel32,
        call_rel32_remaining=call_rel32,
        original_branch_bytes=orig_bytes,
        candidate_branch_bytes=buddy_bytes,
        bytes_saved=bytes_saved,
        bytes_added=bytes_added,
        shortening_bytes_saved=shortening_saved,
        removal_bytes_saved=removal_saved,
        original_size=sum(i.size for b in baseline for i in b.insns),
        candidate_size=sum(i.size for b in candidate for i in b.insns),
        final_span_size=final_span_size,
        relax_iterations=relax_iterations,
    )


# ---------------------------------------------------------------------------
# Structural formal verification
# ---------------------------------------------------------------------------

def _verify_materialized(func: Function, mat: _Materialized,
                         sizes: Mapping[int, int],
                         options: LayoutOptions) -> LayoutVerification:
    try:
        blocks = func.blocks
        old_index = {b.addr: b for b in blocks}
        old_next = {b.addr: (blocks[i + 1].addr if i + 1 < len(blocks) else None)
                    for i, b in enumerate(blocks)}
        pure = mat.lowered.pure_jump
        block_keys = set(old_index)

        def old_to_new_rip(addr: int) -> int:
            if addr in mat.old_block_new:
                return mat.old_block_new[addr]
            if addr in mat.old_insn_new:
                return mat.old_insn_new[addr]
            if func.addr <= addr < mat.old_span_end:
                raise LayoutError(
                    f"RIP-relative target 0x{addr:x} has no layout mapping")
            return addr

        def raw_taken_ref(b: Block) -> _Ref | None:
            if b.kind not in ("jmp", "cond"):
                return None
            term = b.insns[-1]
            try:
                _k, _cc, target = branch_insn_info(term)
            except BranchError:
                return None
            return _classify_ref(target, block_keys)

        # Blocks that have no observable side-effect body and always transfer
        # to one destination can be traversed when normalising a branch target.
        followable_old: set[int] = set(pure)
        changed = True
        while changed:
            changed = False
            for b in blocks:
                if b.addr in followable_old:
                    continue
                if b.kind == "cond" and len(b.insns) == 1:
                    taken = raw_taken_ref(b)
                    fall_addr = old_next[b.addr]
                    if taken is None or fall_addr is None:
                        continue
                    fall = _Ref("block", fall_addr)
                    rt, _ = _resolve_forward(taken, pure, block_keys)
                    rf, _ = _resolve_forward(fall, pure, block_keys)
                    # Resolve through already-known followable blocks too.
                    def peel(r: _Ref):
                        seen: set[int] = set()
                        while r.kind == "block" and r.value in followable_old:
                            if r.value in seen:
                                break
                            seen.add(r.value)
                            old_b = old_index.get(r.value)
                            if old_b is None:
                                break
                            nxt = pure.get(r.value)
                            if nxt is None:
                                tr = raw_taken_ref(old_b)
                                if tr is None:
                                    break
                                nxt = tr
                            r = nxt
                        return r
                    if peel(rt) == peel(rf):
                        followable_old.add(b.addr)
                        changed = True

        def normalize_orig_ref(ref: _Ref, seen=None) -> tuple:
            if seen is None:
                seen = set()
            cur = ref
            while cur.kind == "block" and cur.value in followable_old:
                if cur.value in seen:
                    return ("block", cur.value)
                seen.add(cur.value)
                old_b = old_index.get(cur.value)
                if old_b is None:
                    break
                nxt = pure.get(cur.value)
                if nxt is None:
                    # redundant conditional/fallthrough normalisation
                    if old_b.kind == "cond":
                        nxt = raw_taken_ref(old_b)
                    else:
                        nxt = None
                    if nxt is None:
                        break
                cur = nxt
            if cur.kind == "abs":
                if cur.value in block_keys:
                    return normalize_orig_ref(_Ref("block", cur.value), seen)
                return ("abs", cur.value)
            return ("block", cur.value)

        # Body preservation: exact instruction AST, with RIP-relative and
        # direct-call targets normalised to their absolute/block destination.
        obligations: list[str] = []
        checked_body = 0
        for b in blocks:
            pidx = next((i for i, blk in enumerate(mat.blocks)
                         if blk.old_addr == b.addr and not blk.synthetic), None)
            if pidx is None:
                return LayoutVerification(False, "not_proved",
                                          f"missing lowered block 0x{b.addr:x}")
            cand_primary = mat.blocks[pidx]
            if b.kind in ("jmp", "cond"):
                body = b.insns[:-1]
            else:
                body = b.insns
            body_addrs = [i.addr for i in body]
            cand_body_items = [ci for ci in cand_primary.insns
                               if ci.origin_addr in set(body_addrs)]
            if [ci.origin_addr for ci in cand_body_items] != body_addrs:
                return LayoutVerification(
                    False, "not_proved",
                    f"body instruction sequence changed in block 0x{b.addr:x}")
            for orig, cand in zip(body, cand_body_items):
                orig_size = sizes[orig.addr]
                if orig.mnemonic in CALLING and _is_direct_branch(orig):
                    # A direct call keeps its exact mnemonic, prefixes and
                    # only a Target operand; its destination may be relocated
                    # only to the corresponding original block.
                    if (not _is_direct_branch(cand.insn) or
                            cand.insn.mnemonic != orig.mnemonic or
                            tuple(cand.insn.prefixes) !=
                            tuple(orig.prefixes) or
                            len(cand.insn.operands) != 1 or
                            len(orig.operands) != 1):
                        return LayoutVerification(
                            False, "not_proved",
                            f"call instruction changed at 0x{orig.addr:x}")
                    o_t = next(o.addr for o in orig.operands
                               if isinstance(o, Target))
                    c_t = next((o.addr for o in cand.insn.operands
                                if isinstance(o, Target)), None)
                    if c_t is None:
                        return LayoutVerification(
                            False, "not_proved",
                            f"call target missing at 0x{cand.addr:x}")
                    o_ref = _classify_ref(o_t, block_keys)
                    if c_t in mat.final_addr_to_index:
                        c_old = mat.new_addr_to_old.get(c_t)
                        if c_old is None:
                            return LayoutVerification(
                                False, "not_proved",
                                f"call target 0x{c_t:x} is not an original block")
                        c_ref = _Ref("block", c_old)
                    else:
                        c_ref = _Ref("abs", c_t)
                    if normalize_orig_ref(o_ref) != normalize_orig_ref(c_ref):
                        return LayoutVerification(
                            False, "not_proved",
                            f"call destination changed at 0x{orig.addr:x}")
                else:
                    if _canonical_insn(
                            orig, orig_size,
                            rip_target_map=old_to_new_rip) != _canonical_insn(
                            cand.insn, cand.size):
                        return LayoutVerification(
                            False, "not_proved",
                            f"body instruction changed at 0x{orig.addr:x}")
                checked_body += 1
        obligations.append(f"body_instructions_preserved={checked_body}")

        # A tail-duplicated synthetic block must be instruction-for-instruction
        # equivalent to the original return block it aliases, including any
        # RIP-relative target (re-encoded to the same absolute destination).
        tail_checked = 0
        for blk in mat.blocks:
            if blk.tail_duplicated_from is None:
                continue
            target = old_index.get(blk.tail_duplicated_from)
            if target is None or not _tail_duplicate_eligible(target):
                return LayoutVerification(
                    False, "not_proved",
                    f"ineligible tail duplicate target "
                    f"0x{blk.tail_duplicated_from:x}")
            if len(blk.insns) != len(target.insns):
                return LayoutVerification(
                    False, "not_proved",
                    f"tail duplicate length mismatch for "
                    f"0x{blk.tail_duplicated_from:x}")
            for orig, dup in zip(target.insns, blk.insns):
                if dup.duplicated_from != target.addr:
                    return LayoutVerification(
                        False, "not_proved",
                        "tail duplicate origin marker missing")
                if _canonical_insn(
                        orig, sizes[orig.addr],
                        rip_target_map=old_to_new_rip) != _canonical_insn(
                        dup.insn, dup.size):
                    return LayoutVerification(
                        False, "not_proved",
                        f"tail duplicate instruction changed for "
                        f"0x{target.addr:x}")
            tail_checked += 1
        if tail_checked:
            obligations.append(f"tail_duplicates_proved={tail_checked}")

        # Candidate physical execution helpers.
        n_blocks = len(mat.blocks)
        next_nonempty: list[int | None] = [None] * n_blocks
        nxt: int | None = None
        for i in range(n_blocks - 1, -1, -1):
            if mat.blocks[i].insns:
                nxt = i
            next_nonempty[i] = nxt
        # next_nonempty[i] is i itself if nonempty; helper for strictly after:
        after_nonempty: list[int | None] = [None] * n_blocks
        nxt = None
        for i in range(n_blocks - 1, -1, -1):
            after_nonempty[i] = nxt
            if mat.blocks[i].insns:
                nxt = i

        class _ProofFailure(Exception):
            pass

        path_checks = 0

        def resolve_landing(idx: int | None, orig_cc: str | None,
                            truth: bool, depth: int) -> tuple:
            nonlocal path_checks
            if depth > n_blocks + 8:
                raise _ProofFailure("control-flow proof cycle")
            while idx is not None:
                block = mat.blocks[idx]
                if not block.insns:
                    idx = after_nonempty[idx]
                    continue
                if block.tail_duplicated_from is not None:
                    # The duplicate copy is proven instruction-for-instruction
                    # equivalent to the original target block above.  Treat
                    # landing on it as landing on that original block.
                    return ("block", block.tail_duplicated_from)
                follow = block.synthetic or (
                    block.old_addr is not None and
                    block.old_addr in followable_old)
                if not follow:
                    if block.old_addr is None:
                        raise _ProofFailure("synthetic block is not a jump")
                    return ("block", block.old_addr)
                return execute_block(idx, orig_cc, truth, depth + 1)
            return ("end",)

        def execute_block(idx: int, orig_cc: str | None,
                          truth: bool, depth: int) -> tuple:
            nonlocal path_checks
            if depth > n_blocks + 8:
                raise _ProofFailure("control-flow proof cycle")
            block = mat.blocks[idx]
            if not block.insns:
                raise _ProofFailure("executed empty block")
            last = block.insns[-1]
            path_checks += 1
            if last.role in ("jmp", "jcc"):
                if last.target_addr is None:
                    raise _ProofFailure("branch without target")
                if last.role == "jcc":
                    if orig_cc is None:
                        raise _ProofFailure("conditional branch without source condition")
                    cand_cc = last.insn.mnemonic
                    try:
                        from asmopt.branch import canonical_cc
                        same = canonical_cc(cand_cc) == canonical_cc(orig_cc)
                    except BranchError:
                        raise _ProofFailure(f"unprovable condition {cand_cc}")
                    if same:
                        active = truth
                    elif complementary_conditions(cand_cc, orig_cc):
                        active = not truth
                    else:
                        raise _ProofFailure(
                            f"condition {cand_cc} is not equivalent to {orig_cc}")
                    if active:
                        dest_addr = last.target_addr
                    else:
                        nxt_i = after_nonempty[idx]
                        return resolve_landing(nxt_i, orig_cc, truth, depth + 1)
                else:
                    dest_addr = last.target_addr
                if dest_addr in mat.final_addr_to_index:
                    dest_idx = mat.final_addr_to_index[dest_addr]
                    return resolve_landing(dest_idx, orig_cc, truth, depth + 1)
                # Check whether the address is inside the emitted span.  Any
                # in-function branch target must land on a block start.
                end_addr = func.addr + mat.relaxation.total_size
                if func.addr <= dest_addr < end_addr:
                    raise _ProofFailure(
                        f"branch target 0x{dest_addr:x} is not a block start")
                return ("abs", dest_addr)
            if last.insn.mnemonic in RETURNING:
                return ("ret",)
            # Ordinary fallthrough out of the block.
            nxt_i = after_nonempty[idx]
            return resolve_landing(nxt_i, orig_cc, truth, depth + 1)

        def start_path(old_addr: int, orig_cc: str | None,
                       truth: bool) -> tuple:
            pidx = next((i for i, blk in enumerate(mat.blocks)
                         if blk.old_addr == old_addr and not blk.synthetic),
                        None)
            if pidx is None:
                raise _ProofFailure(f"missing primary block 0x{old_addr:x}")
            if mat.blocks[pidx].insns:
                return execute_block(pidx, orig_cc, truth, 0)
            return resolve_landing(after_nonempty[pidx], orig_cc, truth, 1)

        for b in blocks:
            try:
                if b.kind == "ret":
                    got = start_path(b.addr, None, False)
                    if got != ("ret",):
                        return LayoutVerification(
                            False, "not_proved",
                            f"return path differs in block 0x{b.addr:x}")
                elif b.kind == "jmp":
                    tref = raw_taken_ref(b)
                    if tref is None:
                        return LayoutVerification(
                            False, "not_proved",
                            f"malformed jump in block 0x{b.addr:x}")
                    want = normalize_orig_ref(tref)
                    got = start_path(b.addr, None, False)
                    if got != want:
                        return LayoutVerification(
                            False, "not_proved",
                            f"jump destination differs in block 0x{b.addr:x}: "
                            f"{got!r} != {want!r}")
                elif b.kind == "cond":
                    term = b.insns[-1]
                    _k, cc, target_addr = branch_insn_info(term)
                    fall_addr = old_next[b.addr]
                    if fall_addr is None:
                        return LayoutVerification(
                            False, "not_proved",
                            f"conditional block 0x{b.addr:x} has no fallthrough")
                    tref = _classify_ref(target_addr, block_keys)
                    fref = _Ref("block", fall_addr)
                    for truth in (False, True):
                        want_ref = tref if truth else fref
                        want = normalize_orig_ref(want_ref)
                        got = start_path(b.addr, cc, truth)
                        if got != want:
                            return LayoutVerification(
                                False, "not_proved",
                                f"conditional path {truth} differs in block "
                                f"0x{b.addr:x}: {got!r} != {want!r}")
                elif b.kind == "fallthrough":
                    succ = old_next[b.addr]
                    want = (normalize_orig_ref(_Ref("block", succ))
                            if succ is not None else ("end",))
                    got = start_path(b.addr, None, False)
                    if got != want:
                        return LayoutVerification(
                            False, "not_proved",
                            f"fallthrough path differs in block 0x{b.addr:x}: "
                            f"{got!r} != {want!r}")
                else:
                    return LayoutVerification(
                        False, "not_proved",
                        f"unsupported block kind {b.kind!r} at 0x{b.addr:x}")
            except _ProofFailure as exc:
                return LayoutVerification(False, "not_proved", str(exc))
            except BranchError as exc:
                return LayoutVerification(False, "not_proved", str(exc))

        obligations.append(f"control_paths_proved={path_checks}")
        # Verify all candidate in-function branch targets land on emitted
        # block starts and every synthetic block is safe.
        block_addrs = set(mat.final_addr_to_index)
        end_addr = func.addr + mat.relaxation.total_size
        for block in mat.blocks:
            for item in block.insns:
                if item.role in ("jmp", "jcc", "call") and \
                        item.target_addr is not None:
                    if func.addr <= item.target_addr < end_addr and \
                            item.target_addr not in block_addrs:
                        return LayoutVerification(
                            False, "not_proved",
                            f"target 0x{item.target_addr:x} is not a block start")
                if item.synthetic and item.role not in ("jmp", "jcc"):
                    # Synthetic trampolines may only be direct jumps; a
                    # duplicated tail is marked duplicated_from and proved by
                    # body comparison separately.
                    if item.duplicated_from is None:
                        return LayoutVerification(
                            False, "not_proved",
                            "unsafe synthetic block instruction")
        obligations.append("target_destinations_valid")
        return LayoutVerification(True, "proved",
                                  "proved by structural CFG + native-body proof",
                                  tuple(obligations))
    except (LayoutError, BranchError, KeyError, TypeError, ValueError) as exc:
        # Never accept on malformed/proof machinery failure, but do not
        # swallow programming errors such as AssertionError or RuntimeError.
        return LayoutVerification(False, "not_proved",
                                  f"verification error: {exc}")


# ---------------------------------------------------------------------------
# Candidate evaluation and strict acceptance
# ---------------------------------------------------------------------------

@dataclass
class _Outcome:
    evaluation: LayoutEvaluation
    plan: LayoutPlan | None
    candidate_function: Function | None
    valid: bool
    cost_key: tuple


def _acceptance_reason(cost_before: LayoutCost, cost_after: LayoutCost,
                       metrics: BranchMetrics, options: LayoutOptions
                       ) -> tuple[bool, str, bool]:
    """Return (accepted, reason, size_only)."""
    if not cost_before.known or not cost_after.known:
        return False, "unknown_cost", False
    bytes_smaller = metrics.candidate_size < metrics.original_size
    cycles_better = cost_after.strictly_better_than(cost_before)
    cycles_worse = (cost_after.known and cost_before.known and
                    cost_after.cycles > cost_before.cycles + 1e-9)
    cycles_equal = not cycles_better and not cycles_worse
    if options.objective == "performance":
        if cycles_better:
            return True, "strictly_lower_cost", False
        if bytes_smaller and cycles_equal:
            return False, "size_only", True
        if cycles_worse:
            return False, "higher_cost", False
        return False, "not_strictly_lower_cost", False
    # size objective
    if not bytes_smaller:
        if cycles_worse:
            return False, "performance_regression", False
        return False, "not_strictly_smaller_size", False
    if cycles_worse:
        return False, "performance_regression", False
    return True, ("size_and_cost_improved" if cycles_better
                  else "strictly_smaller_size"), cycles_equal


def _rejected_key(options: LayoutOptions, order: tuple[int, ...]):
    if options.objective == "performance":
        return (float("inf"), float("inf"), 0, order)
    return (float("inf"), float("inf"), order)


def _evaluate_order(func: Function, order: tuple[int, ...], strategy: str,
                    baseline_blocks: tuple[LayoutBlock, ...],
                    baseline_cost: LayoutCost, sizes: Mapping[int, int],
                    raw_bytes: Mapping[int, bytes],
                    options: LayoutOptions,
                    *, allow_tail_duplication: bool | None = None) -> _Outcome:
    original_order = tuple(b.addr for b in func.blocks)
    if not order or order[0] != original_order[0]:
        reason = "entry_block_moved"
        return _Outcome(
            LayoutEvaluation(strategy, order, False, reason,
                             "not_run", "not_run", None),
            None, None, False, _rejected_key(options, order))
    try:
        lowered = _lower_order(
            func, order, sizes, raw_bytes,
            allow_branch_distance=bool(options.enable_branch_distance and
                                       options.enable_branch_relaxation),
            allow_tail_duplication=(
                options.allow_tail_duplication
                if allow_tail_duplication is None else allow_tail_duplication),
            allow_layout_transforms=options.enable_layout)
        mat = _materialize(func, lowered, sizes, raw_bytes, options)
    except (LayoutError, BranchError) as exc:
        reason = f"unsupported_semantics:{exc}"
        return _Outcome(
            LayoutEvaluation(strategy, order, False, reason,
                             "not_run", "not_run", None),
            None, None, False, _rejected_key(options, order))

    candidate_blocks = mat.blocks
    cost_after = _layout_cost(candidate_blocks, options.cpu)
    verification = _verify_materialized(func, mat, sizes, options)
    isa_ok = True
    isa_status = "allowed"
    isa_features = _branch_insn_features(
        i.insn for b in candidate_blocks for i in b.insns)
    for block in candidate_blocks:
        for item in block.insns:
            ok, why = _instruction_allowed(item.insn, options.isa)
            if not ok:
                isa_ok = False
                isa_status = f"rejected:{why}"
                break
        if not isa_ok:
            break
    candidate_size = sum(i.size for b in candidate_blocks for i in b.insns)
    orig_size = sum(i.size for b in baseline_blocks for i in b.insns)
    metrics = _branch_metrics(
        baseline_blocks, candidate_blocks,
        final_span_size=candidate_size,
        relax_iterations=mat.relaxation.iterations,
    )
    moved = sum(1 for i, a in enumerate(order)
                if i >= len(original_order) or original_order[i] != a)
    transformations = tuple(dict.fromkeys(lowered.transformations))
    plan = LayoutPlan(
        function_name=func.name,
        function_addr=func.addr,
        original_order=original_order,
        new_order=order,
        blocks=candidate_blocks,
        block_map=tuple(mat.block_map.items()),
        branch_metrics=metrics,
        cost_before=baseline_cost,
        cost_after=cost_after,
        verification=verification,
        isa_result=isa_status,
        isa_features=isa_features,
        transformations=transformations,
        moved_blocks=moved,
        removed_jumps=lowered.removed_jumps,
        new_branches=lowered.new_branches,
        conditional_inversions=lowered.conditional_inversions,
        redundant_branches_removed=lowered.redundant_removed,
        fallthroughs_before=baseline_cost.fallthroughs,
        fallthroughs_after=cost_after.fallthroughs,
        shortcuts=lowered.shortcuts,
        merged_blocks=sum(1 for b in candidate_blocks
                          if b.old_addr is not None and b.emitted_empty),
        duplicated_blocks=lowered.duplicated_blocks,
        synthetic_blocks=len([b for b in candidate_blocks if b.synthetic]),
        original_size=orig_size,
        candidate_size=candidate_size,
        strategy=strategy,
        candidate_order_key=order,
    )

    def finish(valid: bool, accepted: bool, reason: str) -> _Outcome:
        key = ((cost_after.cycles if cost_after.known else float("inf")),
               candidate_size, -cost_after.fallthroughs, order) \
            if options.objective == "performance" else \
            (candidate_size,
             cost_after.cycles if cost_after.known else float("inf"), order)
        ev = LayoutEvaluation(strategy, order, accepted, reason,
                              verification.status, isa_status, plan)
        return _Outcome(ev, plan, mat.candidate_function, valid, key)

    if not verification.equivalent:
        return finish(False, False, "unproven_semantics")
    if not isa_ok:
        return finish(False, False, "isa_invalid")
    for paddr in options.protected_blocks:
        if paddr in mat.block_map and mat.block_map[paddr] != paddr:
            return finish(False, False, "protected_block_moved")
    if options.max_function_size and candidate_size > options.max_function_size:
        return finish(False, False, "function_size_limit")
    if not baseline_cost.known or not cost_after.known:
        return finish(False, False, "unknown_cost")
    accepted, reason, _size_only = _acceptance_reason(
        baseline_cost, cost_after, metrics, options)
    return finish(True, accepted, reason)


# ---------------------------------------------------------------------------
# Deterministic layout candidate generation
# ---------------------------------------------------------------------------

def _greedy_trace_order(func: Function) -> tuple[int, ...]:
    blocks = func.blocks
    index = {b.addr: b for b in blocks}
    order_addrs = [b.addr for b in blocks]
    original_next = {b.addr: (order_addrs[i + 1]
                              if i + 1 < len(order_addrs) else None)
                     for i, b in enumerate(blocks)}
    entry = order_addrs[0]
    out = [entry]
    placed = {entry}
    while len(out) < len(order_addrs):
        cur = index[out[-1]]
        candidates: list[int] = []
        if cur.kind in ("cond", "fallthrough"):
            nxt = original_next[cur.addr]
            if nxt is not None and nxt not in placed:
                candidates.append(nxt)
        for s in cur.succs:
            if s in index and s not in placed and s not in candidates:
                candidates.append(s)
        chosen = None
        for c in candidates:
            if c not in placed:
                chosen = c
                break
        if chosen is None:
            # Pick an unplaced block with the most already-placed
            # predecessors (structural trace heuristic, no probabilities).
            best = None
            for addr in order_addrs:
                if addr in placed:
                    continue
                score = sum(1 for p in func.preds(addr)
                            if p in placed)
                cand = (score, -order_addrs.index(addr), addr)
                if best is None or cand > best[0]:
                    best = (cand, addr)
            chosen = best[1] if best is not None else next(
                a for a in order_addrs if a not in placed)
        out.append(chosen)
        placed.add(chosen)
    return tuple(out)


def _rpo_order(func: Function) -> tuple[int, ...]:
    entry = func.blocks[0].addr
    index = {b.addr: b for b in func.blocks}
    visited: set[int] = set()
    post: list[int] = []

    def visit(addr: int) -> None:
        if addr in visited or addr not in index:
            return
        visited.add(addr)
        for s in index[addr].succs:
            visit(s)
        post.append(addr)

    visit(entry)
    reachable = list(reversed(post))
    # Unreachable blocks follow the reachable RPO in original order; the
    # entry block always stays first so the function symbol address is
    # preserved without metadata changes.
    rest = [b.addr for b in func.blocks if b.addr not in visited]
    order = [entry] + [a for a in reachable if a != entry] + rest
    return tuple(order)


def _loop_order(func: Function) -> tuple[int, ...]:
    entry = func.blocks[0].addr
    order_addrs = [b.addr for b in func.blocks]
    index = {b.addr: b for b in func.blocks}
    # Natural-loop approximation from back edges in original order.
    loops: list[set[int]] = []
    for b in func.blocks:
        for s in b.succs:
            if s <= b.addr and s in index:
                lo = order_addrs.index(s)
                hi = order_addrs.index(b.addr)
                if lo <= hi:
                    loops.append(set(order_addrs[lo:hi + 1]))
    out: list[int] = [entry]
    placed = {entry}
    for loop in sorted(loops, key=lambda ls: (-len(ls),
                                              min(index[a].addr for a in ls))):
        for addr in order_addrs:
            if addr in loop and addr not in placed:
                out.append(addr)
                placed.add(addr)
    for addr in order_addrs:
        if addr not in placed:
            out.append(addr)
            placed.add(addr)
    return tuple(out)


def _neighbor_orders(func: Function, order: tuple[int, ...]):
    """Yield deterministic single-block moves/swaps, entry pinned."""
    n = len(order)
    if n <= 2:
        return
    # Adjacent swaps (positions 1..n-1).
    for i in range(1, n - 1):
        new = list(order)
        new[i], new[i + 1] = new[i + 1], new[i]
        yield tuple(new)
    # Move one block to a new position (entry stays at zero).
    for i in range(1, n):
        item = order[i]
        for j in range(1, n):
            if j == i:
                continue
            new = list(order)
            new.pop(i)
            new.insert(j, item)
            if tuple(new) != order:
                yield tuple(new)
    # Place a block immediately after one of its predecessors.
    pos = {addr: i for i, addr in enumerate(order)}
    for b in func.blocks:
        if b.addr == order[0]:
            continue
        for pred in func.preds(b.addr):
            if pred not in pos:
                continue
            new = [a for a in order if a != b.addr]
            new.insert(pos[pred] + 1, b.addr)
            t = tuple(new)
            if t != order:
                yield t


def _finalize_plan_encoding(plan: LayoutPlan,
                            original_raw: Mapping[int, bytes]) -> LayoutPlan:
    """Attach exact raw bytes to deferred RIP-relative plan instructions.

    Candidate evaluation has already verified addresses, sizes, semantics and
    ISA legality with the final symbolic instruction AST.  Only the selected
    plan is materialized into machine bytes here, costing at most one
    assembler pass per RIP-relative instruction rather than per candidate.
    """
    changed = False
    blocks: list[LayoutBlock] = []
    for block in plan.blocks:
        items: list[LayoutInstruction] = []
        block_changed = False
        for item in block.insns:
            if (item.raw is None and item.origin_addr is not None
                    and item.origin_addr in original_raw
                    and _has_rip_relative(item.insn)):
                encoded = assemble_instruction(item.insn)
                if len(encoded) != item.size:
                    raise LayoutError(
                        "RIP-relative instruction changed encoded size "
                        f"at 0x{item.origin_addr:x}: {len(encoded)} != "
                        f"{item.size}")
                item = replace(item, raw=encoded)
                block_changed = True
                changed = True
            items.append(item)
        if block_changed:
            blocks.append(replace(block, insns=tuple(items)))
        else:
            blocks.append(block)
    if not changed:
        return plan
    return replace(plan, blocks=tuple(blocks))


def optimize_layout(func: Function,
                    options: LayoutOptions | None = None) -> LayoutResult:
    opts = options or LayoutOptions()
    sizes = _resolved_sizes(func, opts.instruction_sizes)
    raw_bytes = dict(opts.original_bytes)
    original_order = tuple(b.addr for b in func.blocks)
    if not original_order:
        return LayoutResult(
            func, func, opts, False, "empty_function", None, None, (), {},
            {}, "", False)
    baseline_blocks = _baseline_blocks(func, sizes, raw_bytes)
    baseline_cost = _layout_cost(baseline_blocks, opts.cpu)

    stats: Counter[str] = Counter({
        "candidates_generated": 0,
        "candidates_evaluated": 0,
        "candidates_valid": 0,
        "candidates_accepted": 0,
        "duplicate_orders": 0,
        "block_moves_evaluated": 0,
        "iterations": 0,
        "budget_exhausted": 0,
    })
    reasons: Counter[str] = Counter()
    evaluations: list[LayoutEvaluation] = []
    seen_variants: set[tuple[tuple[int, ...], bool]] = set()
    best_valid: _Outcome | None = None
    best_accepted: _Outcome | None = None
    best_any: _Outcome | None = None
    candidates_evaluated = 0
    move_budget = opts.max_block_moves

    tail_enabled = bool(opts.enable_layout and opts.allow_tail_duplication)

    def variant_seen(order: tuple[int, ...]) -> bool:
        modes = (True, False) if tail_enabled else (False,)
        return all((order, mode) in seen_variants for mode in modes)

    def consider(order: tuple[int, ...], strategy: str) -> _Outcome | None:
        nonlocal candidates_evaluated, best_valid, best_accepted, best_any
        stats["candidates_generated"] += 1
        tail_modes = (True, False) if tail_enabled else (False,)
        order_best: _Outcome | None = None
        any_new = False
        for tail_mode in tail_modes:
            variant = (order, tail_mode)
            if variant in seen_variants:
                stats["duplicate_orders"] += 1
                continue
            if candidates_evaluated >= opts.max_layout_candidates:
                stats["budget_exhausted"] = 1
                break
            seen_variants.add(variant)
            any_new = True
            candidates_evaluated += 1
            stats["candidates_evaluated"] += 1
            outcome = _evaluate_order(
                func, order, strategy, baseline_blocks, baseline_cost,
                sizes, raw_bytes, opts,
                allow_tail_duplication=tail_mode)
            evaluations.append(outcome.evaluation)
            reasons[outcome.evaluation.rejection_reason] += 1
            if outcome.plan is None:
                if best_any is None:
                    best_any = outcome
            else:
                if best_any is None or outcome.cost_key < best_any.cost_key:
                    best_any = outcome
                if outcome.valid:
                    stats["candidates_valid"] += 1
                    if outcome.evaluation.accepted:
                        stats["candidates_accepted"] += 1
                        if best_accepted is None or \
                                outcome.cost_key < best_accepted.cost_key:
                            best_accepted = outcome
                    if best_valid is None or outcome.cost_key < best_valid.cost_key:
                        best_valid = outcome
                if order_best is None or (
                        outcome.valid and not order_best.valid) or (
                        outcome.valid == order_best.valid and
                        outcome.cost_key < order_best.cost_key):
                    order_best = outcome
        if not any_new:
            return None
        return order_best

    initial: list[tuple[str, tuple[int, ...]]] = [("original", original_order)]
    if opts.enable_layout and len(original_order) > 1:
        for name, order in (
            ("greedy_trace", _greedy_trace_order(func)),
            ("rpo", _rpo_order(func)),
            ("loop", _loop_order(func)),
        ):
            initial.append((name, order))
        # For small functions, enumerate all entry-pinned permutations within
        # the candidate budget; this is a bounded global search rather than a
        # heuristic guess.
        if len(original_order) <= 4:
            from itertools import permutations
            entry = original_order[0]
            rest = original_order[1:]
            for perm in permutations(rest):
                initial.append(("permutation", (entry,) + perm))
    for name, order in initial:
        if candidates_evaluated >= opts.max_layout_candidates:
            stats["budget_exhausted"] = 1
            break
        consider(order, name)

    if opts.enable_layout and opts.max_layout_iterations > 0 and len(original_order) > 1:
        current = (best_accepted or best_valid or best_any)
        current_order = (current.evaluation.order if current is not None
                         else original_order)
        current_key = (current.cost_key if current is not None
                       else _rejected_key(opts, original_order))
        for iteration in range(opts.max_layout_iterations):
            if candidates_evaluated >= opts.max_layout_candidates or \
                    move_budget <= 0:
                break
            stats["iterations"] += 1
            iter_best: _Outcome | None = None
            for neighbor in _neighbor_orders(func, current_order):
                if candidates_evaluated >= opts.max_layout_candidates:
                    stats["budget_exhausted"] = 1
                    break
                if move_budget <= 0:
                    break
                if variant_seen(neighbor):
                    stats["duplicate_orders"] += 1
                    continue
                move_budget -= 1
                stats["block_moves_evaluated"] += 1
                out = consider(neighbor, f"local_iter{iteration + 1}")
                if out is None:
                    continue
                if out.valid and (iter_best is None or
                                  out.cost_key < iter_best.cost_key):
                    iter_best = out
            if iter_best is None or not (
                    iter_best.cost_key[:-1] < current_key[:-1]):
                break
            current = iter_best
            current_order = iter_best.evaluation.order
            current_key = iter_best.cost_key

    selected = best_accepted or best_valid or best_any
    if selected is None:
        reason = "no_layout_candidate_materialized"
        return LayoutResult(
            func, func, opts, False, reason, None, None, tuple(evaluations),
            dict(stats), dict(reasons), "", False)
    plan = selected.plan
    accepted = bool(selected.valid and selected.evaluation.accepted)
    reason = selected.evaluation.rejection_reason or "not_accepted"
    size_only = False
    if plan is None:
        return LayoutResult(
            func, func, opts, False, reason, None, None,
            tuple(evaluations), dict(stats), dict(reasons),
            selected.evaluation.strategy, False)
    plan = _finalize_plan_encoding(plan, raw_bytes)
    bytes_smaller = plan.branch_metrics.candidate_size < plan.original_size
    cycles_better = plan.cost_after.strictly_better_than(plan.cost_before)
    cycles_worse = bool(
        plan.cost_before.known and plan.cost_after.known and
        plan.cost_after.cycles > plan.cost_before.cycles + 1e-9)
    size_only = bool(bytes_smaller and not cycles_better and
                     not cycles_worse)
    selected_function = (selected.candidate_function
                         if accepted and selected.candidate_function is not None
                         else func)
    return LayoutResult(
        function=selected_function,
        original_function=func,
        options=opts,
        accepted=accepted,
        reason=reason,
        plan=plan,
        original_plan=None,
        evaluations=tuple(evaluations),
        stats=dict(stats),
        rejection_reasons=dict(reasons),
        selected_strategy=plan.strategy if plan is not None else "",
        size_only=size_only,
    )


# Stable synonyms matching the two named engines.
def optimize_cfg_layout(func: Function,
                        options: LayoutOptions | None = None) -> LayoutResult:
    return optimize_layout(func, options)


def optimize_branch_distance(func: Function,
                             options: LayoutOptions | None = None) -> LayoutResult:
    if options is not None:
        from dataclasses import replace as _replace
        options = _replace(options, enable_layout=False)
    else:
        options = LayoutOptions(enable_layout=False)
    return optimize_layout(func, options)


__all__ = [
    "LayoutError", "LayoutOptions", "LayoutCost", "BranchMetrics",
    "LayoutInstruction", "LayoutBlock", "LayoutVerification", "LayoutPlan",
    "LayoutEvaluation", "LayoutResult", "optimize_layout",
    "optimize_cfg_layout", "optimize_branch_distance",
]
