"""Locked: register rewrites must not create REX/high-byte encoding conflicts.

`%ah`..`%dh` are encodable only without a REX prefix, while `%sil`..`%dil`
and `%r8b`.. require one. Replacing a legacy low-byte register in an
instruction that also names a high-byte register would therefore be
unassemblable. Refuse that rewrite; ordinary low-byte rewrites still work.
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


class TestRexEncodingConflicts(TestCase):
    def test_copy_propagation_refuses_to_introduce_a_rex_requirement(self):
        lines = ["mov    %sil,%al", "cmp    %al,%bh", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_coalescing_refuses_to_introduce_a_rex_requirement(self):
        # Copy propagation cannot rewrite a read-write destination (`%cl`),
        # so this exercises the coalescing path specifically.
        lines = ["mov    %rsi,%rcx", "xor    %bh,%cl", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_safe_low_byte_propagation_still_works(self):
        got = run("mov    %sil,%cl", "movzbl %cl,%edx", "ret")
        self.assertEqual(got, [["movzbl %sil,%edx", "ret"]])

    def test_safe_low_byte_coalescing_still_works(self):
        got = run("mov    %rsi,%rcx", "add    $1,%cl",
                  "movzbl %cl,%edx", "ret")
        self.assertEqual(got, [[
            "add $1,%sil", "movzbl %sil,%edx", "ret"]])


if __name__ == "__main__":
    unittest.main()
