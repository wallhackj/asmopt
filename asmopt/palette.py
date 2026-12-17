"""Colour assignment for instruction kinds.

Hues are the dataviz reference categorical palette, assigned IN ITS DOCUMENTED
SLOT ORDER, and the stacked bar is drawn in that same order. That is not
cosmetic: the palette validates on the *adjacent* pairlist, and reordering it
breaks the guarantee. Measured with tools/validate_palette.py (a port of the
skill's validator, checked against its published figures):

    documented order, adjacent : CVD dE 9.1 light / 8.4 dark, normal 19.6/19.3  PASS
    semantic order,   adjacent : normal-vision dE 12.9 (orange<->magenta)        FAIL
    any 8 hues,       all-pairs: CVD dE 3.2 (orange<->green, protan)             FAIL

The last line is why group nodes are chips in a chain with text labels rather
than free-floating graph nodes in arbitrary colours: with all pairs in play, no
eight-hue assignment is safe. Colour is a secondary cue here; the label carries
identity.

Light-mode aqua, magenta and yellow sit below 3:1 on the light surface, so the
relief rule applies -- every swatch ships a visible label and a table view.
"""
from asmopt.classify import Kind

#: kind -> (light, dark, documented slot). Order of this dict IS the stack order.
KIND_COLOURS: dict[str, tuple[str, str, int]] = {
    Kind.LEA:    ("#2a78d6", "#3987e5", 1),
    Kind.STORE:  ("#eb6834", "#d95926", 2),
    Kind.LOAD:   ("#1baf7a", "#199e70", 3),
    Kind.ALU:    ("#eda100", "#c98500", 4),
    Kind.RMW:    ("#e87ba4", "#d55181", 5),
    Kind.CMP:    ("#008300", "#008300", 6),
    Kind.BRANCH: ("#4a3aa7", "#9085e9", 7),
    Kind.MOVE:   ("#e34948", "#e66767", 8),
}

#: Kinds held in chosen neutrals rather than a categorical hue. Eight hues is
#: the ceiling; these five are the ones a scheduler cares least about.
NEUTRAL_KINDS: dict[str, tuple[str, str]] = {
    Kind.CALL:  ("#6b6a66", "#8d8c84"),
    Kind.RET:   ("#6b6a66", "#8d8c84"),
    Kind.STACK: ("#6b6a66", "#8d8c84"),
    Kind.NOP:   ("#b8b7b0", "#4a4a46"),
    Kind.OTHER: ("#b8b7b0", "#4a4a46"),
}

#: Fixed drawing order for stacked bars: categorical slots first, in slot
#: order, then the neutrals. Identical for every block so blocks compare.
STACK_ORDER: tuple[str, ...] = tuple(KIND_COLOURS) + tuple(NEUTRAL_KINDS)


def colour(kind: str, mode: str = "light") -> str:
    idx = 0 if mode == "light" else 1
    if kind in KIND_COLOURS:
        return KIND_COLOURS[kind][idx]
    return NEUTRAL_KINDS.get(kind, ("#b8b7b0", "#4a4a46"))[idx]


def is_categorical(kind: str) -> bool:
    return kind in KIND_COLOURS
