"""Per-function asmopt summary used by the CLI and visualizer driver."""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from asmopt.cfg import Function, build_functions
from asmopt.copyprop import copypropagate
from asmopt.fuse import find_fusions
from asmopt.live import Liveness
from asmopt.parse import parse_line
from asmopt.tabulate import find_tabulatable

ADDR = re.compile(r"^\s+[0-9a-f]+:\t")
LBL = re.compile(r"^[0-9a-f]+\s+<")


@dataclass(frozen=True, slots=True)
class FunctionAnalysis:
    name: str
    blocks: int
    instructions: int
    after_copyprop: int
    fusions: int
    tabulatable: int

    @property
    def saved(self) -> int:
        return self.instructions - self.after_copyprop


def load_lines(path: str | Path) -> list[str]:
    p = Path(path)
    if p.suffix in (".dis", ".s"):
        return p.read_text(errors="replace").splitlines()
    return subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", str(p)],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()


def load_functions(path: str | Path) -> dict[str, Function]:
    lines = load_lines(path)
    nodes = [
        n for n in (
            parse_line(line)
            for line in lines
            if ADDR.match(line) or LBL.match(line)
        )
        if n is not None
    ]
    return build_functions(nodes)


def summarize(func: Function) -> FunctionAnalysis:
    instructions = sum(len(b.insns) for b in func.blocks)
    live = Liveness(func)
    fusions = sum(len(find_fusions(func, live, b.addr)) for b in func.blocks)
    tabulatable = len(find_tabulatable(func, live))
    optimized = copypropagate(func)
    after = sum(len(b.insns) for b in optimized.blocks)
    return FunctionAnalysis(
        name=func.name,
        blocks=len(func.blocks),
        instructions=instructions,
        after_copyprop=after,
        fusions=fusions,
        tabulatable=tabulatable,
    )
