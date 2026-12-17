"""Locked: the register file model — which bits an operand reads and writes.

39.7% of instructions in libcrypto touch a sub-register, so this is not an edge
case. The asymmetry that matters:

    writing %eax  zeroes bits 63:32, so it kills ALL of %rax
    writing %ax   leaves bits 63:16 intact, so it kills only part of %rax

Therefore the slice an operand WRITES is not the slice it READS, and conflating
them is a miscompilation in either direction: treat an %eax write as partial
and you keep a dead value alive (merely pessimal); treat an %ax write as a full
kill and you delete a live one (wrong code).
"""
import unittest

from asmopt.regs import RegSlice, parent_of, read_slice, write_slice


class TestParents(unittest.TestCase):
    def test_legacy_names(self):
        for name, parent in [("eax", "rax"), ("ax", "rax"), ("al", "rax"),
                             ("ah", "rax"), ("rax", "rax"), ("ebx", "rbx"),
                             ("sil", "rsi"), ("bpl", "rbp"), ("spl", "rsp"),
                             ("di", "rdi"), ("ch", "rcx")]:
            with self.subTest(name=name):
                self.assertEqual(parent_of(name), parent)

    def test_numbered_names(self):
        for name, parent in [("r8", "r8"), ("r8d", "r8"), ("r8w", "r8"),
                             ("r8b", "r8"), ("r15b", "r15")]:
            with self.subTest(name=name):
                self.assertEqual(parent_of(name), parent)

    def test_vector_registers_share_a_parent(self):
        for name in ("xmm3", "ymm3", "zmm3"):
            with self.subTest(name=name):
                self.assertEqual(parent_of(name), "zmm3")

    def test_mask_and_segment_registers_are_their_own_parents(self):
        for name in ("k1", "fs", "rip"):
            with self.subTest(name=name):
                self.assertEqual(parent_of(name), name)

    def test_unknown_register_raises_rather_than_guessing(self):
        with self.assertRaises(KeyError):
            parent_of("not_a_register")


class TestReadSlices(unittest.TestCase):
    def test_full_register(self):
        self.assertEqual(read_slice("rax"), RegSlice("rax", 0, 63))

    def test_32_bit_reads_only_the_low_half(self):
        self.assertEqual(read_slice("eax"), RegSlice("rax", 0, 31))

    def test_16_bit(self):
        self.assertEqual(read_slice("ax"), RegSlice("rax", 0, 15))

    def test_low_byte(self):
        self.assertEqual(read_slice("al"), RegSlice("rax", 0, 7))

    def test_high_byte_is_offset(self):
        self.assertEqual(read_slice("ah"), RegSlice("rax", 8, 15))

    def test_numbered_byte_register_is_low(self):
        self.assertEqual(read_slice("r8b"), RegSlice("r8", 0, 7))


class TestWriteSlices(unittest.TestCase):
    def test_writing_32_bits_kills_the_whole_register(self):
        """The x86-64 zero-extension rule, and the reason for this module."""
        self.assertEqual(write_slice("eax"), RegSlice("rax", 0, 63))
        self.assertEqual(write_slice("r8d"), RegSlice("r8", 0, 63))

    def test_writing_16_bits_does_not(self):
        self.assertEqual(write_slice("ax"), RegSlice("rax", 0, 15))
        self.assertEqual(write_slice("r8w"), RegSlice("r8", 0, 15))

    def test_writing_a_byte_does_not(self):
        self.assertEqual(write_slice("al"), RegSlice("rax", 0, 7))
        self.assertEqual(write_slice("ah"), RegSlice("rax", 8, 15))

    def test_writing_a_full_register_kills_it(self):
        self.assertEqual(write_slice("rax"), RegSlice("rax", 0, 63))

    def test_legacy_sse_write_preserves_the_upper_lanes(self):
        # movaps %xmm1,%xmm0 leaves ymm0[255:128] alone; vmovaps zeroes it.
        self.assertEqual(write_slice("xmm0", vex=False), RegSlice("zmm0", 0, 127))

    def test_vex_encoded_write_zeroes_the_upper_lanes(self):
        self.assertEqual(write_slice("xmm0", vex=True), RegSlice("zmm0", 0, 511))


class TestOverlap(unittest.TestCase):
    def test_slices_of_the_same_parent_overlap_when_bits_intersect(self):
        self.assertTrue(RegSlice("rax", 0, 31).overlaps(RegSlice("rax", 0, 7)))
        self.assertTrue(RegSlice("rax", 0, 63).overlaps(RegSlice("rax", 8, 15)))

    def test_disjoint_bit_ranges_do_not_overlap(self):
        # %al and %ah are genuinely independent bytes of the same register.
        self.assertFalse(RegSlice("rax", 0, 7).overlaps(RegSlice("rax", 8, 15)))

    def test_different_parents_never_overlap(self):
        self.assertFalse(RegSlice("rax", 0, 63).overlaps(RegSlice("rbx", 0, 63)))

    def test_a_write_covers_a_read_only_when_it_contains_every_bit(self):
        self.assertTrue(RegSlice("rax", 0, 63).covers(RegSlice("rax", 0, 31)))
        self.assertFalse(RegSlice("rax", 0, 15).covers(RegSlice("rax", 0, 31)))
        self.assertFalse(RegSlice("rax", 0, 63).covers(RegSlice("rbx", 0, 7)))


if __name__ == "__main__":
    unittest.main()
