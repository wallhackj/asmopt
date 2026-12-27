"""Semantic slow-to-fast colour scale for instruction kinds.

Red marks the slowest class (branches such as `jmp`), warm colours mark the
memory and arithmetic classes, and blue marks the cheapest register moves.
The order is semantic rather than the dataviz categorical palette: adjacent
steps are deliberately close as a gradient, so identity is carried by the
printed kind name and the table view, not by hue alone.

Light-mode aqua, magenta and yellow would sit below 3:1 on the light surface;
every swatch still ships a visible label and the table view remains the
non-colour rendering.
"""
from asmopt.classify import Kind

#: kind -> (light, dark, slow-to-fast slot). Order of this dict IS the stack order.
KIND_COLOURS: dict[str, tuple[str, str, int]] = {
    Kind.BRANCH: ("#e34948", "#e66767", 1),
    Kind.RMW:    ("#eb6834", "#d95926", 2),
    Kind.STORE:  ("#eda100", "#c98500", 3),
    Kind.LOAD:   ("#1baf7a", "#199e70", 4),
    Kind.ALU:    ("#008300", "#2fa34a", 5),
    Kind.CMP:    ("#00879e", "#38b6c8", 6),
    Kind.LEA:    ("#4a3aa7", "#9085e9", 7),
    Kind.MOVE:   ("#2a78d6", "#3987e5", 8),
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
