"""Locked: copy propagation must not rewrite `push`/`pop` addresses.

`pop r/m` computes a memory destination's effective address after incrementing
%rsp. A copy that says `%rsp == %rax` only equates the *old* value, so replacing
either `%rsp` with `%rax` or `%rax` with `%rsp` in `pop (%reg)` changes the
address by 8. The pass conservatively leaves push/pop operands untouched.
"""
import unittest
from unittest import TestCase

from asmopt.cfg import build_functions
from asmopt.copyprop import copypropagate
from asmopt.parse import parse_line, render


def build(*lines: str):
    text = ["0000000000001000 <t>:"] + [
        f"    {0x1000 + i * 4:x}:\t{l}" for i, l in enumerate(lines)]
    nodes = [n for n in map(parse_line, text) if n]
    return build_functions(nodes)["t"]


def run(*lines: str):
    func = copypropagate(build(*lines))
    return [[render(i) for i in b.insns] for b in func.blocks]


def unchanged(*lines: str):
    func = build(*lines)
    return [[render(i) for i in b.insns] for b in func.blocks]


class TestStackPointerAddress(TestCase):
    def test_copy_to_rsp_does_not_rewrite_pop_base(self):
        lines = ["mov    %rax,%rsp", "pop    (%rsp)", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_copy_from_rsp_does_not_rewrite_pop_base(self):
        lines = ["mov    %rsp,%rax", "pop    (%rax)", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))


if __name__ == "__main__":
    unittest.main()
