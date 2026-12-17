"""Parse objdump -d / GAS AT&T instruction text into structured operands.

Design notes that are not obvious from the code:

- `render` rebuilds text from the decoded fields; nothing stores the original
  operand substring. That is what makes the round-trip test meaningful.
- `Imm.fmt` exists because objdump prints the shift-by-one encoding's operand
  as bare `$1` but every other immediate as `$0x...`.
- `Mem.disp` distinguishes absent (None) from present-and-zero (0), because
  objdump writes `(%rsi)` for one and `0x0(,%rdi,8)` for the other.
- A bare hex operand with no `0x` prefix is a branch target; a `0x`-prefixed one
  is an absolute displacement. That is objdump's own convention.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


class ParseError(Exception):
    """Raised for text this parser does not understand.

    Never swallowed: an unparsed operand is a lost dependency, and a lost
    dependency is a miscompilation waiting to happen.
    """


@dataclass(frozen=True)
class Reg:
    name: str                       # without '%', e.g. 'rax', 'r10d', 'ah', 'zmm1'


@dataclass(frozen=True)
class Imm:
    value: int
    fmt: str                        # 'hex' -> $0x1f, 'dec' -> $1


@dataclass(frozen=True)
class Mem:
    seg: str | None                 # 'fs' in %fs:0x28
    disp: int | None                # None = no displacement written
    base: str | None
    index: str | None
    scale: int | None


@dataclass(frozen=True)
class Target:
    addr: int
    symbol: str | None              # text inside <>, e.g. 'aesni_encrypt+0x1b'


@dataclass(frozen=True)
class Indirect:
    inner: object                   # *%rcx, *0x10(%rax)


@dataclass(frozen=True)
class Decorated:
    inner: object
    mask: str | None = None         # AVX-512 {%k1}: a real read dependency
    zeroing: bool = False           # {z}


@dataclass(frozen=True)
class Insn:
    addr: int
    prefixes: tuple[str, ...]
    mnemonic: str
    operands: tuple
    comment: str | None


@dataclass(frozen=True)
class Label:
    addr: int
    name: str


PREFIXES = {
    "lock", "rep", "repz", "repnz", "repe", "repne", "data16", "addr32",
    "cs", "ds", "es", "fs", "gs", "ss", "bnd", "notrack",
    "xacquire", "xrelease",
}

# objdump prints a REX prefix that affects no operand as rex / rex.W / rex.RX /
# rex.WRB ... -- any subset of WRXB, in that order.
_REX_PREFIX = re.compile(r"^rex(\.[WRXB]+)?$")


def _is_prefix(tok: str) -> bool:
    return (
        tok in PREFIXES
        or bool(_REX_PREFIX.match(tok))
        or (tok.startswith("{") and tok.endswith("}"))
    )

_INSN_LINE = re.compile(r"^\s+([0-9a-f]+):\t(.*)$")
_LABEL_LINE = re.compile(r"^([0-9a-f]+)\s+<(.+)>:$")
# x87 stack slots: %st, %st(0)..%st(7). Parsed so corpora read cleanly; DESIGN.md
# §3 excludes x87 from *scheduling*, which region validation enforces separately.
_REG = re.compile(r"^%([a-z0-9]+(?:\([0-7]\))?)$")
_IMM = re.compile(r"^\$(-?)(?:0x([0-9a-f]+)|([0-9]+))$")
_TARGET = re.compile(r"^([0-9a-f]+)(?:\s+<(.+)>)?$")
_ABS = re.compile(r"^(-?)0x([0-9a-f]+)$")
_MEM = re.compile(
    r"^(?:(-?)0x([0-9a-f]+))?"                      # displacement
    r"\((?:%([a-z0-9]+))?"                          # base
    r"(?:,%([a-z0-9]+),([1248]))?\)$"               # index,scale
)
_DECOR = re.compile(r"\{(%?[a-z0-9]+)\}$")


def _signed(neg: str, hexdigits: str) -> int:
    v = int(hexdigits, 16)
    return -v if neg else v


def parse_operand(text: str) -> object:
    t = text.strip()
    if not t:
        raise ParseError("empty operand")

    if t.startswith("*"):
        return Indirect(parse_operand(t[1:]))

    # AVX-512 decorations, innermost last: %xmm0{%k1}{z}
    mask, zeroing = None, False
    while (m := _DECOR.search(t)) and "(" not in m.group(0):
        tok = m.group(1)
        if tok == "z":
            zeroing = True
        elif tok.startswith("%k"):
            mask = tok[1:]
        else:
            break
        t = t[: m.start()]
    if mask is not None or zeroing:
        return Decorated(parse_operand(t), mask=mask, zeroing=zeroing)

    if m := _IMM.match(t):
        neg, hexd, dec = m.groups()
        if hexd is not None:
            return Imm(_signed(neg, hexd), "hex")
        return Imm(-int(dec) if neg else int(dec), "dec")

    seg = None
    if (colon := t.find(":")) != -1 and t.startswith("%"):
        seg = t[1:colon]
        t = t[colon + 1 :]

    if m := _REG.match(t):
        if seg is not None:
            raise ParseError(f"segment override on a register: {text!r}")
        return Reg(m.group(1))

    if m := _MEM.match(t):
        neg, hexd, base, index, scale = m.groups()
        disp = _signed(neg, hexd) if hexd is not None else None
        return Mem(seg, disp, base, index, int(scale) if scale else None)

    if m := _ABS.match(t):
        return Mem(seg, _signed(m.group(1), m.group(2)), None, None, None)

    if seg is None and (m := _TARGET.match(t)):
        return Target(int(m.group(1), 16), m.group(2))

    raise ParseError(f"unrecognised operand: {text!r}")


def _split_operands(text: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def parse_line(line: str) -> Insn | Label | None:
    """Parse one objdump line. Returns None for blank/comment lines."""
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    if m := _LABEL_LINE.match(line.strip()):
        return Label(int(m.group(1), 16), m.group(2))

    m = _INSN_LINE.match(line)
    if not m:
        raise ParseError(f"unrecognised line: {line!r}")
    addr = int(m.group(1), 16)

    body, comment = m.group(2), None
    if (hash_at := body.find("#")) != -1:
        comment = body[hash_at + 1 :].strip()
        body = body[:hash_at]
    body = body.strip()
    if not body:
        raise ParseError(f"no instruction on line: {line!r}")

    prefixes: list[str] = []
    while True:
        parts = body.split(None, 1)
        if len(parts) < 2:
            break
        tok = parts[0]
        if _is_prefix(tok):
            prefixes.append(tok)
            body = parts[1]
            continue
        break

    parts = body.split(None, 1)
    mnemonic = parts[0]
    operands = (
        tuple(parse_operand(o) for o in _split_operands(parts[1]))
        if len(parts) > 1
        else ()
    )
    return Insn(addr, tuple(prefixes), mnemonic, operands, comment)


def render_operand(op: object) -> str:
    if isinstance(op, Reg):
        return f"%{op.name}"
    if isinstance(op, Imm):
        sign = "-" if op.value < 0 else ""
        v = abs(op.value)
        return f"${sign}0x{v:x}" if op.fmt == "hex" else f"${sign}{v}"
    if isinstance(op, Mem):
        out = f"%{op.seg}:" if op.seg else ""
        if op.disp is not None:
            out += ("-" if op.disp < 0 else "") + f"0x{abs(op.disp):x}"
        if op.base or op.index:
            inner = f"%{op.base}" if op.base else ""
            if op.index:
                inner += f",%{op.index},{op.scale}"
            out += f"({inner})"
        return out
    if isinstance(op, Target):
        return f"{op.addr:x}" + (f" <{op.symbol}>" if op.symbol else "")
    if isinstance(op, Indirect):
        return "*" + render_operand(op.inner)
    if isinstance(op, Decorated):
        out = render_operand(op.inner)
        if op.mask:
            out += f"{{%{op.mask}}}"
        if op.zeroing:
            out += "{z}"
        return out
    raise ParseError(f"cannot render operand: {op!r}")


def render(insn: Insn) -> str:
    """Rebuild instruction text from decoded fields (never from stored text)."""
    out = "".join(p + " " for p in insn.prefixes) + insn.mnemonic
    if insn.operands:
        out += " " + ",".join(render_operand(o) for o in insn.operands)
    return out
