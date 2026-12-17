"""Locked: shifts and rotates by zero preserve every flag.

Regression for a real miscompilation found by tools/fuzz_fuse.py on hardware:

    add  $-0x1d,%rsi        two adds fused into `addq $-0x34,%rsi`
    add  $-0x17,%rsi
    ...
    shl  $0x0,%r8           <-- modelled as writing all flags, so CF looked dead
    ...
    setb %al                <-- but CF is read here, and the result differed

x86 guarantees a shift or rotate by zero leaves the flags untouched. Claiming a
write that does not happen is the unsound direction: it kills a value that is
still live. A variable count in %cl might be zero at run time, so it cannot be
relied on to kill flags either.

Lives in its own file because appending to test_effects.py would trip the lock
tripwire — adding tests is allowed, editing a locked file is not.
"""
import unittest

from asmopt.effects import ARITH_FLAGS, effects_of
from asmopt.parse import parse_line


def eff(text: str):
    return effects_of(parse_line(text))


class TestShiftsByZeroPreserveFlags(unittest.TestCase):
    def test_shift_by_zero_writes_no_flags(self):
        self.assertEqual(eff("   fab40:\tshl    $0x0,%r8").flags_written,
                         frozenset())

    def test_shift_by_a_nonzero_immediate_writes_flags(self):
        self.assertEqual(eff("   fab40:\tshl    $0x3,%r8").flags_written,
                         ARITH_FLAGS)

    def test_shift_by_a_register_count_cannot_be_relied_on_to_write_flags(self):
        self.assertEqual(eff("   fab40:\tshl    %cl,%rax").flags_written,
                         frozenset())

    def test_rotate_by_zero_writes_no_flags(self):
        self.assertEqual(eff("   fab40:\trol    $0x0,%rax").flags_written,
                         frozenset())

    def test_shift_by_a_multiple_of_64_is_also_a_no_op_on_flags(self):
        self.assertEqual(eff("   fab40:\tshl    $0x40,%rax").flags_written,
                         frozenset())

    def test_the_implicit_count_of_one_does_write_flags(self):
        self.assertEqual(eff("   efadf:\tsar    $1,%rsi").flags_written,
                         ARITH_FLAGS)


if __name__ == "__main__":
    unittest.main()
