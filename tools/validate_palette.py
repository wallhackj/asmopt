#!/usr/bin/env python3
"""Python port of the dataviz skill's palette validator (no node available).

Same math and the same thresholds: OKLab deltaE x100, Machado-Oliveira-Fernandes
(2009) CVD transforms at severity 1.0, WCAG contrast.

Usage: tools/validate_palette.py "#aaa111,#bbb222,..." [light|dark] [adjacent|all]
"""
import math
import sys
from itertools import combinations

BAND = {"light": (0.43, 0.77), "dark": (0.48, 0.67)}
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}
CHROMA_FLOOR = 0.10
CVD_TARGET, CVD_FLOOR = 8.0, 6.0
NORMAL_FLOOR = 15.0
CONTRAST_MIN = 3.0

MACHADO = {
    "protan": ((0.152286, 1.052583, -0.204868),
               (0.114503, 0.786281, 0.099216),
               (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968),
               (0.280085, 0.672501, 0.047413),
               (-0.011820, 0.042940, 0.968881)),
    "tritan": ((1.255528, -0.076749, -0.178779),
               (-0.078411, 0.930809, 0.147602),
               (0.004733, 0.691367, 0.303900)),
}


def _lin(h):
    h = h.strip().lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out


def _oklab(rgb):
    r, g, b = rgb
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def _simulate(h, kind):
    r, g, b = _lin(h)
    M = MACHADO[kind]
    return [min(1.0, max(0.0, M[i][0] * r + M[i][1] * g + M[i][2] * b)) for i in range(3)]


def delta_e(h1, h2, kind=None):
    a = _oklab(_simulate(h1, kind) if kind else _lin(h1))
    b = _oklab(_simulate(h2, kind) if kind else _lin(h2))
    return 100 * math.dist(a, b)


def _oklch(h):
    L, a, b = _oklab(_lin(h))
    return L, math.hypot(a, b)


def contrast(a, b):
    def lum(h):
        r, g, bb = _lin(h)
        return 0.2126 * r + 0.7152 * g + 0.0722 * bb
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def main() -> int:
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        print("usage: validate_palette.py "
              "'#rrggbb,#rrggbb,...' [light|dark] [adjacent|all]",
              file=sys.stderr)
        return 2
    palette = [c.strip() for c in sys.argv[1].split(",") if c.strip()]
    if len(sys.argv) > 4:
        print("validate_palette.py: too many arguments", file=sys.stderr)
        return 2
    mode = sys.argv[2] if len(sys.argv) > 2 else "light"
    pairs = sys.argv[3] if len(sys.argv) > 3 else "adjacent"
    if mode not in SURFACE:
        print(f"validate_palette.py: unknown mode {mode!r} "
              "(expected light or dark)", file=sys.stderr)
        return 2
    if pairs not in ("adjacent", "all"):
        print(f"validate_palette.py: unknown pair mode {pairs!r} "
              "(expected adjacent or all)", file=sys.stderr)
        return 2
    if len(palette) < 2:
        print("validate_palette.py: need at least two colours",
              file=sys.stderr)
        return 2
    try:
        for c in palette:
            h = c.lstrip("#")
            if len(h) != 6 or any(ch not in "0123456789abcdefABCDEF"
                                  for ch in h):
                raise ValueError
    except ValueError:
        print("validate_palette.py: colours must be #rrggbb", file=sys.stderr)
        return 2
    surface = SURFACE[mode]
    lo, hi = BAND[mode]
    ok = True

    off = [(c, round(_oklch(c)[0], 3)) for c in palette if not lo <= _oklch(c)[0] <= hi]
    ok &= not off
    print(f"{'PASS' if not off else 'FAIL'}  lightness band L {lo}-{hi}  " +
          (f"outside: {off}" if off else f"all {len(palette)} inside"))

    lowc = [(c, round(_oklch(c)[1], 3)) for c in palette if _oklch(c)[1] < CHROMA_FLOOR]
    ok &= not lowc
    print(f"{'PASS' if not lowc else 'FAIL'}  chroma floor {CHROMA_FLOOR}  " +
          (f"below (reads gray): {lowc}" if lowc else f"all {len(palette)} ok"))

    idx = (list(combinations(range(len(palette)), 2)) if pairs == "all"
           else [(i, i + 1) for i in range(len(palette) - 1)])
    worst = min(((delta_e(palette[i], palette[j], k), k, palette[i], palette[j])
                 for k in ("protan", "deutan") for i, j in idx), key=lambda t: t[0])
    tri = min(delta_e(palette[i], palette[j], "tritan") for i, j in idx)
    state = "PASS" if worst[0] >= CVD_TARGET else ("FLOOR" if worst[0] >= CVD_FLOOR else "FAIL")
    ok &= state != "FAIL"
    print(f"{state}  CVD separation ({pairs})  worst {worst[2]}<->{worst[3]} "
          f"dE {worst[0]:.1f} ({worst[1]}) - tritan {tri:.1f}")

    wn = min(((delta_e(palette[i], palette[j]), palette[i], palette[j]) for i, j in idx),
             key=lambda t: t[0])
    ok &= wn[0] >= NORMAL_FLOOR
    print(f"{'PASS' if wn[0] >= NORMAL_FLOOR else 'FAIL'}  normal-vision floor "
          f"{NORMAL_FLOOR}  worst {wn[1]}<->{wn[2]} dE {wn[0]:.1f}")

    low = [(c, round(contrast(c, surface), 2)) for c in palette
           if contrast(c, surface) < CONTRAST_MIN]
    print(f"{'PASS' if not low else 'WARN'}  contrast vs {surface} >= {CONTRAST_MIN}  " +
          (f"below (needs visible labels): {low}" if low else "all ok"))
    print(f"\n{'OK' if ok else 'NOT OK'} ({mode}, {pairs})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
