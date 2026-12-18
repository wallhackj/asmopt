"""Locked: `xor %r,%r` and `sub %r,%r` do not read %r.

Their result is zero whatever the input was, so the old value is genuinely
dead. Treating it as a read is safe but imprecise: it keeps a dead value alive
and makes a basic block look like it takes an input it does not take, which is
what stopped asmopt.tabulate recognising a pure function of one argument.

`sbb %rax,%rax` is deliberately NOT in the set -- it reads CF and yields 0 or
-1, so its result does depend on something.

Own file because appending to test_effects.py would trip the lock tripwire.
"""
import unittest

from asmopt.effects import effects_of
from asmopt.parse import parse_line
from asmopt.regs import RegSlice


def eff(text: str):
    return effects_of(parse_line(text))


class TestZeroingIdiom(unittest.TestCase):
    def test_xor_of_a_register_with_itself_reads_nothing(self):
        e = eff("   f0e63:\txor    %eax,%eax")
        self.assertEqual(e.reads, frozenset())
        self.assertEqual(e.writes, frozenset({RegSlice("rax", 0, 63)}))

    def test_sub_of_a_register_with_itself_reads_nothing(self):
        self.assertEqual(eff("   f0e63:\tsub    %rax,%rax").reads, frozenset())

    def test_vector_zeroing_reads_nothing(self):
        self.assertEqual(eff("   fab50:\tpxor   %xmm0,%xmm0").reads, frozenset())

    def test_xor_of_two_different_registers_still_reads_both(self):
        e = eff("   f0e63:\txor    %rax,%r9")
        self.assertEqual(e.reads, frozenset({RegSlice("rax", 0, 63),
                                             RegSlice("r9", 0, 63)}))

    def test_sbb_of_a_register_with_itself_is_not_a_zeroing_idiom(self):
        # It reads the carry flag and produces 0 or -1.
        self.assertEqual(eff("   f0e63:\tsbb    %rax,%rax").flags_read,
                         frozenset({"cf"}))

    def test_zeroing_still_writes_flags(self):
        from asmopt.effects import ARITH_FLAGS
        self.assertEqual(eff("   f0e63:\txor    %eax,%eax").flags_written,
                         ARITH_FLAGS)


if __name__ == "__main__":
    unittest.main()
