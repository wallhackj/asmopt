"""Branch distance and encoding optimization for native x86-64 code.

Design notes
------------

* The module works on the parsed instructions and CFG already supplied by
  ``asmopt.parse``/``asmopt.cfg``.  It does not introduce an intermediate
  representation: a branch is a real x86 branch instruction and its encoded
  length is the number of bytes the processor will fetch.
* Distances are signed displacements relative to the address *after* the
  particular encoding.  A short ``jmp`` is two bytes (EB rel8), a short
  ``jcc`` is two bytes (7x rel8), near ``jmp`` is five bytes (E9 rel32) and
  near ``jcc`` is six bytes (0F 8x rel32).  The difference between the
  two reference points is why the check is done separately for each form.
* Relaxation is monotone: every candidate starts in its longest legal form and
  a branch is shortened only when the current layout puts the target within
  ``[-128, 127]``.  Shrinking a branch can only reduce the absolute distance
  between any other branch and its target, so no shortened branch ever has to
  grow back.  This is the standard branch-relaxation fixed point and avoids
  oscillation by construction.
* Calls have no rel8 form.  Indirect transfers, loop/jrcxz short-only forms and
  instructions with unsupported prefixes are rejected rather than guessed.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from asmopt.cfg import CALLING, CONDITIONAL, UNCONDITIONAL
from asmopt.parse import Insn, Target, render
from asmopt.isa import ISAConfig, required_features


SHORT_MIN = -128
SHORT_MAX = 127
REL32_MIN = -(1 << 31)
REL32_MAX = (1 << 31) - 1


class BranchError(Exception):
    """A branch cannot be encoded or relaxed safely."""


# Canonical condition names/indices.  Aliases are deliberately maps to the
# same boolean formula; ordering follows the x86 opcode low nibble.
_CC_CANONICAL: dict[str, str] = {
    "o": "o", "no": "no",
    "b": "b", "c": "b", "nae": "b",
    "ae": "ae", "nb": "ae", "nc": "ae",
    "e": "e", "z": "e",
    "ne": "ne", "nz": "ne",
    "be": "be", "na": "be",
    "a": "a", "nbe": "a",
    "s": "s", "ns": "ns",
    "p": "p", "pe": "p",
    "np": "np", "po": "np",
    "l": "l", "nge": "l",
    "ge": "ge", "nl": "ge",
    "le": "le", "ng": "le",
    "g": "g", "nle": "g",
}
_CC_ORDER = ("o", "no", "b", "ae", "e", "ne", "be", "a",
             "s", "ns", "p", "np", "l", "ge", "le", "g")
_CC_INDEX = {name: i for i, name in enumerate(_CC_ORDER)}
_INVERT_CC = {
    "o": "no", "no": "o",
    "b": "ae", "ae": "b",
    "e": "ne", "ne": "e",
    "be": "a", "a": "be",
    "s": "ns", "ns": "s",
    "p": "np", "np": "p",
    "l": "ge", "ge": "l",
    "le": "g", "g": "le",
}

# Prefer the spelling that preserves a caller's alias family where one
# exists (jz -> jnz, jc -> jnc), while still mapping to the canonical opcode.
_INVERT_MNEMONIC: dict[str, str] = {
    "jo": "jno", "jno": "jo",
    "jb": "jae", "jnae": "jae", "jc": "jnc",
    "jae": "jb", "jnb": "jb", "jnc": "jc",
    "je": "jne", "jz": "jnz",
    "jne": "je", "jnz": "jz",
    "jbe": "ja", "jna": "ja",
    "ja": "jbe", "jnbe": "jbe",
    "js": "jns", "jns": "js",
    "jp": "jnp", "jpe": "jpo",
    "jnp": "jp", "jpo": "jpe",
    "jl": "jge", "jnge": "jge",
    "jge": "jl", "jnl": "jl",
    "jle": "jg", "jng": "jg",
    "jg": "jle", "jnle": "jle",
}


def canonical_cc(cc: str) -> str:
    key = cc[1:] if cc.startswith("j") and cc[1:] in _CC_CANONICAL else cc
    try:
        return _CC_CANONICAL[key]
    except KeyError as exc:
        raise BranchError(f"unsupported condition {cc!r}") from exc


def invert_cc(cc: str) -> str:
    return _INVERT_CC[canonical_cc(cc)]


def invert_conditional(mnemonic: str) -> str:
    if mnemonic not in _INVERT_MNEMONIC:
        raise BranchError(f"unsupported conditional mnemonic {mnemonic!r}")
    return _INVERT_MNEMONIC[mnemonic]


def condition_value(cc: str, cf: bool, zf: bool, sf: bool,
                    of: bool, pf: bool) -> bool:
    """Evaluate an x86 condition code over all five arithmetic flags."""
    c = canonical_cc(cc)
    if c == "o":
        return of
    if c == "no":
        return not of
    if c == "b":
        return cf
    if c == "ae":
        return not cf
    if c == "e":
        return zf
    if c == "ne":
        return not zf
    if c == "be":
        return cf or zf
    if c == "a":
        return not cf and not zf
    if c == "s":
        return sf
    if c == "ns":
        return not sf
    if c == "p":
        return pf
    if c == "np":
        return not pf
    if c == "l":
        return sf != of
    if c == "ge":
        return sf == of
    if c == "le":
        return zf or (sf != of)
    if c == "g":
        return not zf and sf == of
    raise BranchError(f"unsupported condition {cc!r}")


def complementary_conditions(a: str, b: str) -> bool:
    """Finite truth-table proof that conditions ``a`` and ``b`` negate.

    There are only 32 combinations of the five arithmetic flags used by
    x86 condition codes, so this exhaustive check is a complete proof for
    every possible flag assignment (including assignments some instructions
    may never produce).
    """
    try:
        ca, cb = canonical_cc(a), canonical_cc(b)
    except BranchError:
        return False
    if ca != invert_cc(cb):
        return False
    for mask in range(32):
        flags = tuple(bool(mask & (1 << i)) for i in range(5))
        if condition_value(a, *flags) == condition_value(b, *flags):
            return False
    return True


def branch_size(kind: str, short: bool) -> int:
    if kind == "jmp":
        return 2 if short else 5
    if kind == "jcc":
        return 2 if short else 6
    if kind == "call":
        if short:
            raise BranchError("calls have no rel8 encoding")
        return 5
    raise BranchError(f"unsupported branch kind {kind!r}")


def _signed_bytes(value: int, width: int) -> bytes:
    lo, hi = (-(1 << (width * 8 - 1)), (1 << (width * 8 - 1)) - 1)
    if not lo <= value <= hi:
        raise BranchError(
            f"displacement {value} does not fit signed {width * 8}-bit")
    return int(value).to_bytes(width, "little", signed=True)


def encode_branch_bytes(kind: str, cc: str | None, disp: int,
                        short: bool) -> bytes:
    if kind == "jmp":
        return b"\xeb" + _signed_bytes(disp, 1) if short else (
            b"\xe9" + _signed_bytes(disp, 4))
    if kind == "jcc":
        if cc is None:
            raise BranchError("conditional branch without a condition")
        idx = _CC_INDEX[canonical_cc(cc)]
        if short:
            return bytes((0x70 + idx,)) + _signed_bytes(disp, 1)
        return b"\x0f" + bytes((0x80 + idx,)) + _signed_bytes(disp, 4)
    if kind == "call":
        if short:
            raise BranchError("calls have no rel8 encoding")
        return b"\xe8" + _signed_bytes(disp, 4)
    raise BranchError(f"unsupported branch kind {kind!r}")


def encode_branch_at(kind: str, cc: str | None, *, pos: int, target: int,
                     short: bool) -> tuple[bytes, int]:
    """Encode one branch at ``pos`` targeting the absolute address ``target``."""
    size = branch_size(kind, short)
    disp = target - (pos + size)
    if short and not SHORT_MIN <= disp <= SHORT_MAX:
        raise BranchError(
            f"short {kind} displacement {disp} outside "
            f"[{SHORT_MIN}, {SHORT_MAX}]")
    if not short and not REL32_MIN <= disp <= REL32_MAX:
        raise BranchError(f"{kind} displacement {disp} does not fit rel32")
    return encode_branch_bytes(kind, cc, disp, short), disp


def branch_insn_info(insn: Insn, *, allow_short: bool = True):
    """Return ``(kind, cc, target)`` for a direct branch instruction.

    Raises BranchError for indirect branches, short-only loop forms, or
    malformed operands.  The caller keeps the original instruction for
    indirect transfers; those can never be re-encoded by this module.
    """
    m = insn.mnemonic
    if insn.prefixes:
        raise BranchError(
            f"branch prefix {insn.prefixes[0]!r} is unsupported")
    if m in UNCONDITIONAL:
        kind, cc = "jmp", None
    elif m in CONDITIONAL:
        if m.startswith(("loop", "jrcxz", "jecxz")):
            raise BranchError(f"short-only branch {m!r} is unsupported")
        kind, cc = "jcc", canonical_cc(m)
    elif m in CALLING:
        kind, cc = "call", None
    else:
        raise BranchError(f"not a direct branch: {m!r}")
    targets = [o for o in insn.operands if isinstance(o, Target)]
    if len(targets) != 1 or len(insn.operands) != 1:
        raise BranchError(f"malformed direct branch {render(insn)!r}")
    return kind, cc, int(targets[0].addr)


# ---------------------------------------------------------------------------
# Monotone layout relaxation
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class RelaxBranch:
    kind: str                         # 'jmp' | 'jcc' | 'call'
    cc: str | None = None
    target_key: int | None = None     # block key, or None for absolute
    target_abs: int | None = None
    allow_short: bool = True

    def __post_init__(self) -> None:
        if (self.target_key is None) == (self.target_abs is None):
            raise ValueError("relax branch needs exactly one target")
        if self.kind not in ("jmp", "jcc", "call"):
            raise ValueError(f"bad branch kind {self.kind!r}")
        if self.kind == "call":
            self_short = False
        else:
            self_short = self.allow_short
        if self.kind == "call" and self.allow_short:
            object.__setattr__(self, "allow_short", False)


@dataclass(frozen=True, slots=True)
class RelaxInsn:
    uid: int
    size: int = 0                     # fixed byte count when branch is None
    branch: RelaxBranch | None = None

    def __post_init__(self) -> None:
        if self.branch is None and self.size < 0:
            raise ValueError("negative fixed instruction size")


@dataclass(frozen=True, slots=True)
class RelaxBlock:
    key: int
    insns: tuple[RelaxInsn, ...]


@dataclass(frozen=True, slots=True)
class RelaxedBranch:
    uid: int
    block_key: int
    pos: int
    kind: str
    cc: str | None
    target_addr: int
    short: bool
    disp: int
    size: int
    raw: bytes


@dataclass(frozen=True, slots=True)
class RelaxationResult:
    base_addr: int
    block_addresses: tuple[tuple[int, int], ...]
    insn_addresses: tuple[tuple[int, int], ...]
    insn_sizes: tuple[tuple[int, int], ...]
    branches: tuple[tuple[int, RelaxedBranch], ...]
    total_size: int
    iterations: int
    conversions: int
    remaining_rel32: int
    short_branches: int
    call_branches: int

    def block_address(self, key: int) -> int:
        return dict(self.block_addresses)[key]

    def insn_address(self, uid: int) -> int:
        return dict(self.insn_addresses)[uid]

    def branch(self, uid: int) -> RelaxedBranch:
        return dict(self.branches)[uid]

    def size_of(self, uid: int) -> int:
        return dict(self.insn_sizes)[uid]


@dataclass(slots=True)
class _ComputedLayout:
    next_off: int
    block_addr: dict[int, int]
    insn_addr: dict[int, int]
    insn_size: dict[int, int]
    branch_pos: dict[int, int]


def relax_layout(blocks: Iterable[RelaxBlock], *, base_addr: int,
                 max_iterations: int | None = None) -> RelaxationResult:
    """Assign exact addresses and choose shortest legal branch encodings.

    All branches start near.  Each pass recomputes every address and shortens
    every eligible branch whose *short-form* displacement now fits.  Since a
    shortening can only make another branch's displacement closer to zero, the
    process is monotone and reaches a fixed point in at most one pass per
    branch plus one verification pass.
    """
    blocks = tuple(blocks)
    seen_keys: set[int] = set()
    seen_uids: set[int] = set()
    branch_specs: list[tuple[int, RelaxBranch]] = []
    for block in blocks:
        if block.key in seen_keys:
            raise BranchError(f"duplicate layout block key {block.key!r}")
        seen_keys.add(block.key)
        for insn in block.insns:
            if insn.uid in seen_uids:
                raise BranchError(f"duplicate instruction uid {insn.uid}")
            seen_uids.add(insn.uid)
            if insn.branch is not None:
                branch_specs.append((insn.uid, insn.branch))
                if insn.branch.target_key is not None and \
                        insn.branch.target_key not in {b.key for b in blocks}:
                    raise BranchError(
                        f"branch target block {insn.branch.target_key!r} "
                        "is not in the layout")

    short_state: dict[int, bool] = {uid: False for uid, _ in branch_specs}
    block_index = {block.key: i for i, block in enumerate(blocks)}
    branch_block: dict[int, int] = {}
    for block in blocks:
        for insn in block.insns:
            if insn.branch is not None:
                branch_block[insn.uid] = block_index[block.key]

    def compute(state: dict[int, bool]) -> _ComputedLayout:
        offset = 0
        block_addr: dict[int, int] = {}
        insn_addr: dict[int, int] = {}
        insn_size: dict[int, int] = {}
        branch_pos: dict[int, int] = {}
        for block in blocks:
            block_addr[block.key] = base_addr + offset
            for insn in block.insns:
                insn_addr[insn.uid] = base_addr + offset
                if insn.branch is not None:
                    size = branch_size(insn.branch.kind,
                                       state.get(insn.uid, False))
                    branch_pos[insn.uid] = offset
                else:
                    size = insn.size
                insn_size[insn.uid] = size
                offset += size
        return _ComputedLayout(base_addr + offset, block_addr, insn_addr,
                               insn_size, branch_pos)

    iterations = 0
    limit = max_iterations if max_iterations is not None else (
        len(branch_specs) + 1)
    if limit < 1:
        raise ValueError("max_iterations must be >= 1")
    while True:
        layout = compute(short_state)
        changed = False
        for uid, spec in branch_specs:
            if not spec.allow_short or short_state[uid] or spec.kind == "call":
                continue
            target = (layout.block_addr[spec.target_key]
                      if spec.target_key is not None else spec.target_abs)
            if target is None:
                raise BranchError(
                    f"branch uid {uid} has neither target block nor address")
            pos = layout.insn_addr[uid]
            short_size = branch_size(spec.kind, True)
            near_size = branch_size(spec.kind, False)
            delta = near_size - short_size
            # If the target block is physically after this branch, shortening
            # this branch shifts the target towards the branch by ``delta``.
            # A forward branch with exact displacement +127 therefore fits in
            # rel8 even though the *near-form* target address is 130 bytes
            # away.  Ignoring this would miss the +127 boundary case.
            if (spec.target_key is not None and
                    block_index[spec.target_key] > branch_block[uid]):
                target -= delta
            short_disp = target - (pos + short_size)
            if SHORT_MIN <= short_disp <= SHORT_MAX:
                short_state[uid] = True
                changed = True
        iterations += 1
        if iterations > limit:
            raise BranchError(
                "branch relaxation did not converge within iteration budget")
        if not changed:
            break

    final = compute(short_state)
    # A final pass verifies every chosen displacement using the exact final
    # addresses; the monotone invariant should make this succeed by
    # construction, and any failure is a hard rejection rather than a silent
    # long branch (which would invalidate a later address).
    relaxed: list[tuple[int, RelaxedBranch]] = []
    conversions = 0
    remaining = 0
    short_count = 0
    call_count = 0
    for block in blocks:
        for insn in block.insns:
            spec = insn.branch
            if spec is None:
                continue
            target = (final.block_addr[spec.target_key]
                      if spec.target_key is not None else spec.target_abs)
            if target is None:
                raise BranchError(
                    f"branch uid {insn.uid} has neither target block nor "
                    "address")
            short = short_state[insn.uid]
            if spec.kind == "call":
                call_count += 1
            elif short:
                short_count += 1
            pos = final.insn_addr[insn.uid]
            raw, disp = encode_branch_at(spec.kind, spec.cc, pos=pos,
                                         target=target, short=short)
            size = len(raw)
            if size != final.insn_size[insn.uid]:
                raise BranchError("relaxed branch size changed unexpectedly")
            if short and spec.kind != "call":
                conversions += 1
            if not short:
                remaining += 1
            relaxed.append((insn.uid, RelaxedBranch(
                uid=insn.uid,
                block_key=block.key,
                pos=pos,
                kind=spec.kind,
                cc=spec.cc,
                target_addr=target,
                short=short,
                disp=disp,
                size=size,
                raw=raw,
            )))

    return RelaxationResult(
        base_addr=base_addr,
        block_addresses=tuple(final.block_addr.items()),
        insn_addresses=tuple(final.insn_addr.items()),
        insn_sizes=tuple(final.insn_size.items()),
        branches=tuple(relaxed),
        total_size=final.next_off - base_addr,
        iterations=iterations,
        conversions=conversions,
        remaining_rel32=remaining,
        short_branches=short_count,
        call_branches=call_count,
    )


# ---------------------------------------------------------------------------
# Small assembler helpers used for RIP-relative re-encoding / exact bytes.
# ---------------------------------------------------------------------------

def assemble_text(text: str) -> bytes:
    """Assemble one or more AT&T instruction lines into raw machine bytes."""
    if shutil.which("as") is None or shutil.which("objcopy") is None:
        raise BranchError("`as` and `objcopy` are required for encoding")
    script = ".section .text\n.globl __asmopt_enc\n__asmopt_enc:\n" + text + "\n"
    with tempfile.TemporaryDirectory(prefix="asmopt-branch-") as td:
        tmp = Path(td)
        src = tmp / "enc.s"
        obj = tmp / "enc.o"
        out = tmp / "enc.bin"
        src.write_text(script)
        proc = subprocess.run(["as", "--64", "-o", str(obj), str(src)],
                              capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not obj.exists():
            raise BranchError(f"assembler failed: {proc.stderr.strip()}")
        proc = subprocess.run(
            ["objcopy", "-O", "binary", "--only-section=.text",
             str(obj), str(out)],
            capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out.exists():
            raise BranchError(f"objcopy failed: {proc.stderr.strip()}")
        return out.read_bytes()


def assemble_instruction(insn: Insn) -> bytes:
    return assemble_text(render(insn))


__all__ = [
    "BranchError", "SHORT_MIN", "SHORT_MAX", "RelaxBranch", "RelaxInsn",
    "RelaxBlock", "RelaxedBranch", "RelaxationResult", "relax_layout",
    "encode_branch_at", "encode_branch_bytes", "branch_size",
    "branch_insn_info", "canonical_cc", "invert_cc", "invert_conditional",
    "condition_value", "complementary_conditions", "assemble_text",
    "assemble_instruction",
]
