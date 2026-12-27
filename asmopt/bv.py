"""Small bit-vector expression algebra used by the equivalence verifier.

Expressions are immutable tuples.  Constructors are pure and perform sound
normalization (constant folding, flattening of associative commutative
operators, cancellation, zero/sign-extension laws, and a canonical linear
normal form for add/sub/mul-by-constant/shift-by-constant).

Two expressions being structurally equal after normalization is a proof of
bit-vector equality.  Failure to prove equality is *not* treated as a
counterexample; callers reject unless equality is proved.
"""
from __future__ import annotations

from typing import Iterable

Expr = tuple


def mask(w: int) -> int:
    return (1 << w) - 1


def width(e: Expr) -> int:
    return e[1]


def const(w: int, v: int) -> Expr:
    return ("c", w, v & mask(w))


def var(w: int, name: str) -> Expr:
    return ("v", w, name)


def is_const(e: Expr) -> bool:
    return e[0] == "c"


def op(w: int, name: str, *args: Expr) -> Expr:
    return ("o", w, name, tuple(args))


def _args(e: Expr) -> tuple:
    return e[3]


def _name(e: Expr) -> str:
    return e[2]


def _opname(e: Expr) -> str | None:
    return e[2] if e[0] == "o" else None


# ---------------------------------------------------------------- slices ----

def slice_(e: Expr, lo: int, w: int) -> Expr:
    if w <= 0:
        raise ValueError("zero-width slice")
    ew = width(e)
    if lo < 0 or lo + w > ew:
        raise ValueError(f"slice [{lo},{lo + w}) out of width {ew}")
    if lo == 0 and w == ew:
        return e
    if is_const(e):
        return const(w, e[2] >> lo)
    if e[0] == "s":                      # ('s', w, x, lo)
        return slice_(e[2], e[3] + lo, w)
    if e[0] == "o":
        nm = _name(e)
        args = _args(e)
        if nm == "cat":
            # Parts are stored low-to-high.  Gather the overlapping part
            # slices when the requested range spans more than one part.
            pieces: list[Expr] = []
            pos = 0
            for part in args:
                pw = width(part)
                a = max(lo, pos)
                b = min(lo + w, pos + pw)
                if a < b:
                    pieces.append(slice_(part, a - pos, b - a))
                pos += pw
            return concat(*pieces)
        elif nm in ("zext", "sext"):
            inner = args[0]
            iw = width(inner)
            if lo + w <= iw:
                return slice_(inner, lo, w)
            if lo >= iw:
                if nm == "zext":
                    return const(w, 0)
                fill = slice_(inner, iw - 1, 1)
                if fill == const(1, 0):
                    return const(w, 0)
                if fill == const(1, 1):
                    return const(w, mask(w))
            if nm == "zext":
                if lo == 0:
                    return zext(inner, w)
                low_w = iw - lo
                return concat(slice_(inner, lo, low_w),
                              const(w - low_w, 0))
        elif nm == "concat":
            pass
    return ("s", w, e, lo)


def concat(*parts: Expr) -> Expr:
    """Concatenate parts low-to-high: cat(a_lo, b_hi) = b << wa | a."""
    flat: list[Expr] = []
    for p in parts:
        if p[0] == "o" and _name(p) == "cat":
            flat.extend(_args(p))
        else:
            flat.append(p)
    if not flat:
        raise ValueError("empty concat")
    if len(flat) == 1:
        return flat[0]
    if all(is_const(p) for p in flat):
        v = 0
        pos = 0
        for p in flat:
            v |= p[2] << pos
            pos += width(p)
        return const(pos, v)
    return ("o", sum(width(p) for p in flat), "cat", tuple(flat))


def zext(e: Expr, wout: int) -> Expr:
    if width(e) == wout:
        return e
    if width(e) > wout:
        return slice_(e, 0, wout)
    if is_const(e):
        return const(wout, e[2])
    if _opname(e) == "zext":
        return zext(_args(e)[0], wout)
    return op(wout, "zext", e)


def sext(e: Expr, wout: int) -> Expr:
    if width(e) == wout:
        return e
    if width(e) > wout:
        return slice_(e, 0, wout)
    if is_const(e):
        v = e[2]
        if v & (1 << (width(e) - 1)):
            v -= 1 << width(e)
        return const(wout, v)
    if _opname(e) == "sext":
        inner = _args(e)[0]
        if width(inner) < width(e):
            # The inner value's sign is already the sign of e.
            return sext(inner, wout)
    return op(wout, "sext", e)


def update(old: Expr, lo: int, w: int, value: Expr) -> Expr:
    """Replace bits [lo, lo+w) of old with value."""
    if width(value) != w:
        raise ValueError("update width mismatch")
    oldw = width(old)
    parts: list[Expr] = []
    if lo > 0:
        parts.append(slice_(old, 0, lo))
    parts.append(value)
    if lo + w < oldw:
        parts.append(slice_(old, lo + w, oldw - lo - w))
    return concat(*parts)


# ---------------------------------------------------------- linear algebra --

def _linear(w: int, e: Expr):
    """Return (constant, {atom: coeff mod 2^w}) or None if non-linear."""
    if is_const(e):
        return e[2], {}
    nm = _opname(e)
    if nm == "add":
        c, terms = 0, {}
        for a in _args(e):
            lf = _linear(w, a)
            if lf is None:
                return None
            cc, tt = lf
            c = (c + cc) & mask(w)
            for k, v in tt.items():
                terms[k] = (terms.get(k, 0) + v) & mask(w)
        return c, {k: v for k, v in terms.items() if v}
    if nm == "mul":
        args = _args(e)
        a, b = args[0], args[1]
        if is_const(a):
            a, b = b, a
        if is_const(b):
            lf = _linear(w, a)
            if lf is None:
                return None
            c, terms = lf
            factor = b[2]
            return (c * factor) & mask(w), {
                k: (v * factor) & mask(w) for k, v in terms.items()
                if (v * factor) & mask(w)}
        return None
    if nm == "shl":
        a, b = _args(e)[0], _args(e)[1]
        if is_const(b):
            if b[2] >= w:
                return 0, {}
            lf = _linear(w, a)
            if lf is None:
                return None
            c, terms = lf
            factor = 1 << b[2]
            return (c * factor) & mask(w), {
                k2: (v * factor) & mask(w) for k2, v in terms.items()
                if (v * factor) & mask(w)}
        return None
    if nm in ("zext", "sext"):
        # Linear after extension only if inner width equals w; extension is
        # deliberately not pushed through without bitwidth awareness.
        return None
    return 0, {e: 1}


def _from_linear(w: int, c: int, terms: dict[Expr, int]) -> Expr:
    aa = [(k, v & mask(w)) for k, v in terms.items() if v & mask(w)]
    if not aa and not (c & mask(w)):
        return const(w, 0)
    pieces: list[Expr] = []
    for atom, coeff in sorted(aa, key=lambda kv: repr(kv[0])):
        if coeff == 1:
            pieces.append(atom)
        else:
            pieces.append(("o", w, "mul", (const(w, coeff), atom)))
    c &= mask(w)
    if c:
        pieces.append(const(w, c))
    if len(pieces) == 1:
        return pieces[0]
    return ("o", w, "add", tuple(pieces))


def add(a: Expr, b: Expr, *rest: Expr) -> Expr:
    w = width(a)
    lfs = [_linear(w, x) for x in (a, b, *rest)]
    if all(lf is not None for lf in lfs):
        c = 0
        terms: dict[Expr, int] = {}
        for cc, tt in lfs:
            c = (c + cc) & mask(w)
            for k, v in tt.items():
                terms[k] = (terms.get(k, 0) + v) & mask(w)
        return _from_linear(w, c, terms)
    flat: list[Expr] = []
    for x in (a, b, *rest):
        if _opname(x) == "add":
            flat.extend(_args(x))
        else:
            flat.append(x)
    return op(w, "add", *flat)


def neg(a: Expr) -> Expr:
    w = width(a)
    return mul(a, const(w, mask(w)))       # -1 mod 2^w


def sub(a: Expr, b: Expr) -> Expr:
    return add(a, neg(b))


def mul(a: Expr, b: Expr) -> Expr:
    w = width(a)
    if is_const(a) and is_const(b):
        return const(w, a[2] * b[2])
    if is_const(a):
        a, b = b, a
    if is_const(b):
        c = b[2] & mask(w)
        if c == 0:
            return const(w, 0)
        if c == 1:
            return a
        lf = _linear(w, a)
        if lf is not None:
            cc, tt = lf
            return _from_linear(w, (cc * c) & mask(w),
                                {k: (v * c) & mask(w) for k, v in tt.items()})
        return op(w, "mul", b, a)
    if a == b:
        return op(w, "mul", a, b)
    x, y = sorted((a, b), key=repr)
    return op(w, "mul", x, y)


def imul(a: Expr, b: Expr) -> Expr:
    return mul(a, b)


def shl(a: Expr, b: Expr) -> Expr:
    w = width(a)
    if is_const(b):
        k = b[2] % w if w else 0
        if b[2] >= w:
            return const(w, 0)
        if k == 0:
            return a
        c = 1 << k
        return mul(a, const(w, c))
    return op(w, "shl", a, b)


def shr(a: Expr, b: Expr) -> Expr:
    w = width(a)
    if is_const(a) and is_const(b):
        return const(w, a[2] >> min(b[2], w))
    if is_const(b) and b[2] >= w:
        return const(w, 0)
    if is_const(b) and b[2] == 0:
        return a
    return op(w, "shr", a, b)


def sar(a: Expr, b: Expr) -> Expr:
    w = width(a)
    if is_const(a) and is_const(b):
        v = a[2]
        if v & (1 << (w - 1)):
            v -= 1 << w
        return const(w, v >> min(b[2], w))
    if is_const(b) and b[2] >= w:
        sg = slice_(a, w - 1, 1)
        return const(w, mask(w)) if sg == const(1, 1) else const(w, 0) \
            if sg == const(1, 0) else op(w, "sar", a, b)
    if is_const(b) and b[2] == 0:
        return a
    return op(w, "sar", a, b)


def rol(a: Expr, b: Expr) -> Expr:
    w = width(a)
    if is_const(b):
        k = b[2] % w
        if k == 0:
            return a
        return concat(slice_(a, w - k, k), slice_(a, 0, w - k))
    return op(w, "rol", a, b)


def ror(a: Expr, b: Expr) -> Expr:
    w = width(a)
    if is_const(b):
        k = b[2] % w
        if k == 0:
            return a
        return concat(slice_(a, k, w - k), slice_(a, 0, k))
    return op(w, "ror", a, b)


def not_(a: Expr) -> Expr:
    w = width(a)
    if is_const(a):
        return const(w, ~a[2])
    return xor(a, const(w, mask(w)))


def xor(a: Expr, b: Expr, *rest: Expr) -> Expr:
    w = width(a)
    atoms: list[Expr] = []
    c = 0
    for x in (a, b, *rest):
        if _opname(x) == "xor":
            parts = _args(x)
        else:
            parts = (x,)
        for p in parts:
            if is_const(p):
                c ^= p[2]
            else:
                atoms.append(p)
    # Cancel pairs (x xor x == 0) and canonicalize order.
    counts: dict[Expr, int] = {}
    for p in atoms:
        counts[p] = counts.get(p, 0) ^ 1
    kept = sorted((p for p, n in counts.items() if n), key=repr)
    if c:
        kept.append(const(w, c))
    if not kept:
        return const(w, 0)
    if len(kept) == 1:
        return kept[0]
    kept.sort(key=repr)
    return op(w, "xor", *kept)


def and_(a: Expr, b: Expr, *rest: Expr) -> Expr:
    w = width(a)
    parts: list[Expr] = []
    c = mask(w)
    for x in (a, b, *rest):
        if _opname(x) == "and":
            for p in _args(x):
                parts.append(p)
        else:
            parts.append(x)
    atoms: dict[Expr, None] = {}
    for p in parts:
        if is_const(p):
            c &= p[2]
        else:
            atoms[p] = None
    if c == 0:
        return const(w, 0)
    kept = sorted(atoms, key=repr)
    if c != mask(w):
        kept.append(const(w, c))
    if not kept:
        return const(w, mask(w))
    if len(kept) == 1:
        return kept[0]
    kept.sort(key=repr)
    return op(w, "and", *kept)


def or_(a: Expr, b: Expr, *rest: Expr) -> Expr:
    w = width(a)
    parts: list[Expr] = []
    for x in (a, b, *rest):
        if _opname(x) == "or":
            parts.extend(_args(x))
        else:
            parts.append(x)
    atoms: dict[Expr, None] = {}
    c = 0
    for p in parts:
        if is_const(p):
            c |= p[2]
        else:
            atoms[p] = None
    if c == mask(w):
        return const(w, mask(w))
    kept = sorted(atoms, key=repr)
    if c:
        kept.append(const(w, c))
    if not kept:
        return const(w, 0)
    if len(kept) == 1:
        return kept[0]
    kept.sort(key=repr)
    return op(w, "or", *kept)


def andn(a: Expr, b: Expr) -> Expr:
    return and_(a, not_(b))


def eq(a: Expr, b: Expr) -> Expr:
    if a == b:
        return const(1, 1)
    if is_const(a) and is_const(b):
        return const(1, int(a[2] == b[2]))
    if is_const(b) and width(a) <= 64 and b[2] not in (0, mask(width(a))):
        # Equality cannot be cancelled just because b is a constant.
        pass
    x, y = sorted((a, b), key=repr)
    return op(1, "eq", x, y)


def ne(a: Expr, b: Expr) -> Expr:
    if a == b:
        return const(1, 0)
    if is_const(a) and is_const(b):
        return const(1, int(a[2] != b[2]))
    return not_(eq(a, b))


def ult(a: Expr, b: Expr) -> Expr:
    if a == b:
        return const(1, 0)
    if is_const(a) and is_const(b):
        return const(1, int(a[2] < b[2]))
    if is_const(b) and b[2] == 0:
        return const(1, 0)
    if is_const(b) and b[2] == mask(width(b)):
        return ne(a, b)
    return op(1, "ult", a, b)


def ule(a: Expr, b: Expr) -> Expr:
    return not_(ult(b, a))


def ugt(a: Expr, b: Expr) -> Expr:
    return ult(b, a)


def uge(a: Expr, b: Expr) -> Expr:
    return not_(ult(a, b))


def slt(a: Expr, b: Expr) -> Expr:
    if a == b:
        return const(1, 0)
    if is_const(a) and is_const(b):
        w = width(a)
        sa = a[2] - (1 << w) if a[2] & (1 << (w - 1)) else a[2]
        sb = b[2] - (1 << w) if b[2] & (1 << (w - 1)) else b[2]
        return const(1, int(sa < sb))
    return op(1, "slt", a, b)


def sle(a: Expr, b: Expr) -> Expr:
    return not_(slt(b, a))


def sgt(a: Expr, b: Expr) -> Expr:
    return slt(b, a)


def sge(a: Expr, b: Expr) -> Expr:
    return not_(slt(a, b))


def ite(c: Expr, a: Expr, b: Expr) -> Expr:
    if is_const(c):
        return a if c[2] else b
    if a == b:
        return a
    return op(width(a), "ite", c, a, b)


def parity(x: Expr) -> Expr:
    """1 if the low byte has even parity, 0 if odd (x86 PF)."""
    if is_const(x):
        return const(1, int(bin(x[2] & 0xff).count("1") % 2 == 0))
    return op(1, "parity", x)


def reduce_xor(x: Expr) -> Expr:
    if is_const(x):
        return const(1, bin(x[2]).count("1") & 1)
    return op(1, "xor_reduce", x)


def fop(width_: int, name: str, *args: Expr) -> Expr:
    """Uninterpreted exact operation for FP/AES/SHA/conversion semantics.

    Keeping such operations uninterpreted is sound: only identical operation
    names and canonically equal arguments can prove equal.  It deliberately
    refuses reassociation/FMA contractions in strict mode.
    """
    return op(width_, "f:" + name, *args)


__all__ = [
    "Expr", "add", "and_", "andn", "const", "concat", "eq", "fop", "imul",
    "is_const", "ite", "mask", "mul", "ne", "neg", "not_", "op", "or_",
    "parity", "reduce_xor", "rol", "ror", "sar", "sext", "sge", "sgt",
    "shl", "shr", "sle", "slt", "slice_", "sub", "uge", "ugt", "ule", "ult",
    "update", "var", "width", "xor", "zext",
]
