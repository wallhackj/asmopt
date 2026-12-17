"""Collapse an instruction sequence into runs of the same semantic kind.

Two views, deliberately distinct:

- `group_runs` preserves position. A store between two ALU runs stays between
  them, because the order is what a scheduler reasons about.
- `kind_histogram` aggregates. Use it for "how much of this block is stores",
  never to draw a node that claims those stores are adjacent.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

from asmopt.classify import classify
from asmopt.parse import Insn


@dataclass(frozen=True, slots=True)
class Group:
    kind: str
    insns: tuple[Insn, ...]

    @property
    def addr(self) -> int:
        return self.insns[0].addr


def group_runs(insns: Sequence[Insn]) -> tuple[Group, ...]:
    groups: list[Group] = []
    run: list[Insn] = []
    run_kind: str | None = None
    for insn in insns:
        kind = classify(insn)
        if kind != run_kind:
            if run:
                groups.append(Group(run_kind, tuple(run)))
            run, run_kind = [], kind
        run.append(insn)
    if run:
        groups.append(Group(run_kind, tuple(run)))
    return tuple(groups)


def kind_histogram(insns: Iterable[Insn]) -> dict[str, int]:
    return dict(Counter(classify(i) for i in insns))
