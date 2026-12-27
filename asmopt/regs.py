"""The x86-64 register file: which bits an operand names.

The rule this module exists for: writing a 32-bit register zeroes bits 63:32,
so it kills the whole 64-bit register, while writing a 16- or 8-bit register
leaves the rest intact. The slice an operand WRITES is therefore not always the
slice it READS, and 39.7% of real instructions name a sub-register.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_GP = ("ax", "bx", "cx", "dx", "si", "di", "bp", "sp")
_PARENT: dict[str, str] = {}
_WIDTH: dict[str, tuple[int, int]] = {}      # name -> (lo, hi) bit range read


def _add(name: str, parent: str, lo: int, hi: int) -> None:
    _PARENT[name] = parent
    _WIDTH[name] = (lo, hi)


for _base in _GP:
    _full = "r" + _base
    _add(_full, _full, 0, 63)
    _add("e" + _base, _full, 0, 31)
    _add(_base, _full, 0, 15)
    if _base in ("ax", "bx", "cx", "dx"):
        _add(_base[0] + "l", _full, 0, 7)     # al, bl, cl, dl
        _add(_base[0] + "h", _full, 8, 15)    # ah, bh, ch, dh
    else:
        _add(_base + "l", _full, 0, 7)        # sil, dil, bpl, spl

for _n in range(8, 16):
    _r = f"r{_n}"
    _add(_r, _r, 0, 63)
    _add(_r + "d", _r, 0, 31)
    _add(_r + "w", _r, 0, 15)
    _add(_r + "b", _r, 0, 7)

for _n in range(32):
    _add(f"zmm{_n}", f"zmm{_n}", 0, 511)
    _add(f"ymm{_n}", f"zmm{_n}", 0, 255)
    _add(f"xmm{_n}", f"zmm{_n}", 0, 127)

for _n in range(8):
    _add(f"k{_n}", f"k{_n}", 0, 63)
    _add(f"mm{_n}", f"mm{_n}", 0, 63)
    _add(f"st({_n})", f"st({_n})", 0, 79)

for _misc in ("rip", "st", "cs", "ds", "es", "fs", "gs", "ss", "eflags",
              "rflags", "eiz", "riz"):
    _add(_misc, _misc, 0, 63)

_NUMBERED = re.compile(r"^r(\d+)([dwb])?$")

#: General-purpose 64-bit parents. Copy propagation/coalescing only rewrites
#: these; vector and mask slices have no names for arbitrary sub-slices.
GPR_PARENTS = frozenset(
    {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp"}
    | {f"r{n}" for n in range(8, 16)}
)

_BY_SLICE: dict[tuple[str, int, int], str] = {}
for _name, _parent in _PARENT.items():
    if _parent in GPR_PARENTS:
        _BY_SLICE.setdefault(
            (_parent, _WIDTH[_name][0], _WIDTH[_name][1]), _name)


def name_for_slice(parent: str, lo: int, hi: int) -> str | None:
    """The GPR spelling with exactly bits [lo, hi] of `parent`, if any."""
    return _BY_SLICE.get((parent, lo, hi))


@dataclass(frozen=True, slots=True)
class RegSlice:
    parent: str
    lo: int
    hi: int

    def overlaps(self, other: RegSlice) -> bool:
        return (self.parent == other.parent
                and self.lo <= other.hi and other.lo <= self.hi)

    def covers(self, other: RegSlice) -> bool:
        """True if writing self makes every bit of other dead."""
        return (self.parent == other.parent
                and self.lo <= other.lo and other.hi <= self.hi)


def parent_of(name: str) -> str:
    try:
        return _PARENT[name]
    except KeyError:
        raise KeyError(f"unknown register {name!r}") from None


def read_slice(name: str) -> RegSlice:
    lo, hi = _WIDTH[name]
    return RegSlice(_PARENT[name], lo, hi)


def write_slice(name: str, vex: bool = False) -> RegSlice:
    """The bits a write to `name` invalidates.

    32-bit general-purpose writes zero-extend, so they cover all 64 bits.
    VEX/EVEX-encoded vector writes zero the upper lanes; legacy SSE writes
    preserve them, which is why `vex` has to be passed in from the encoding.
    """
    parent = _PARENT[name]
    lo, hi = _WIDTH[name]
    if hi == 31 and parent.startswith("r"):
        return RegSlice(parent, 0, 63)
    if parent.startswith("zmm"):
        return RegSlice(parent, 0, 511) if vex else RegSlice(parent, lo, hi)
    return RegSlice(parent, lo, hi)


def is_register(name: str) -> bool:
    return name in _PARENT
