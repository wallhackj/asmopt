"""Branch distance/encoding optimization (BDEO) unit tests.

Covers the required branch/relaxation matrix: JMP/Jcc shortening, exact
+127/-128 boundaries, one-byte-over near retention, interacting/iterative
relaxation, deterministic non-oscillation, layouts enabling several short
branches, worse moves, RIP-relative encodings, calls, and unsupported forms.
"""
import unittest
from shutil import which

from asmopt.branch import (
    BranchError, RelaxBlock, RelaxBranch, RelaxInsn, SHORT_MAX, SHORT_MIN,
    assemble_instruction, assemble_text, branch_insn_info, branch_size,
    canonical_cc, complementary_conditions, condition_value,
    encode_branch_at, invert_conditional, relax_layout,
)
from asmopt.parse import parse_line


def _pad(uid: int, size: int) -> RelaxInsn:
    return RelaxInsn(uid=uid, size=size)


def _branch(uid: int, kind: str, cc: str | None, target: int, *, short=True):
    return RelaxInsn(uid=uid, branch=RelaxBranch(
        kind, cc, target_key=target, allow_short=short))


def _layout_fwd(kind, cc, gap):
    # branch at block 0; gap bytes in block 1; target block 2 (one byte).
    return (
        RelaxBlock(0, (_branch(0, kind, cc, 2),)),
        RelaxBlock(1, (_pad(1, gap),)),
        RelaxBlock(2, (_pad(2, 1),)),
    )


def _layout_back(kind, cc, gap):
    # one byte; gap bytes; backward branch in block 2 targeting block 0.
    return (
        RelaxBlock(0, (_pad(0, 1),)),
        RelaxBlock(1, (_pad(1, gap),)),
        RelaxBlock(2, (_branch(2, kind, cc, 0),)),
    )


class TestBranchEncoding(unittest.TestCase):
    def test_01_jmp_shortening_exact_bytes(self):
        raw, disp = encode_branch_at("jmp", None, pos=0x1000,
                                     target=0x1000 + 2 + 127, short=True)
        self.assertEqual((raw, disp), (b"\xeb\x7f", 127))
        raw, disp = encode_branch_at("jmp", None, pos=0x2000,
                                     target=0x2000 + 2 - 128, short=True)
        self.assertEqual((raw, disp), (b"\xeb\x80", -128))
        with self.assertRaises(BranchError):
            encode_branch_at("jmp", None, pos=0x1000,
                             target=0x1083, short=True)

    def test_02_jcc_shortening_and_aliases(self):
        raw, disp = encode_branch_at("jcc", "e", pos=0x1000,
                                     target=0x1000 + 2 + 10, short=True)
        self.assertEqual(raw[:2], b"\x74\x0a")
        # z is an alias for e; ne/nz map to 0x75.
        self.assertEqual(canonical_cc("z"), "e")
        self.assertEqual(canonical_cc("nz"), "ne")
        self.assertEqual(invert_conditional("jz"), "jnz")
        self.assertEqual(invert_conditional("jnz"), "jz")
        self.assertEqual(invert_conditional("jc"), "jnc")
        raw, _ = encode_branch_at("jcc", "z", pos=0x1000,
                                  target=0x1000 + 2 + 10, short=True)
        self.assertEqual(raw[:2], b"\x74\x0a")
        raw_near, d = encode_branch_at("jcc", "ne", pos=0x1000,
                                       target=0x1000 + 6 + 1000, short=False)
        self.assertEqual(raw_near[:2], b"\x0f\x85")
        self.assertEqual(d, 1000)

    def test_03_forward_plus127_and_backward_minus128_boundaries(self):
        for kind, cc in (("jmp", None), ("jcc", "e")):
            r = relax_layout(_layout_fwd(kind, cc, SHORT_MAX), base_addr=0x1000)
            b = r.branch(0)
            self.assertTrue(b.short, (kind, b.disp))
            self.assertEqual(b.disp, 127)
            self.assertEqual(b.raw[1:2], b"\x7f")
            self.assertEqual(b.size, 2)
            r = relax_layout(_layout_back(kind, cc, 125), base_addr=0x1000)
            b = r.branch(2)
            self.assertTrue(b.short, (kind, b.disp))
            self.assertEqual(b.disp, SHORT_MIN)
            self.assertEqual(b.raw[1:2], b"\x80")
            self.assertEqual(b.size, 2)

    def test_04_one_byte_over_stays_near(self):
        for kind, cc, near in (("jmp", None, 5), ("jcc", "e", 6)):
            r = relax_layout(_layout_fwd(kind, cc, 128), base_addr=0x1000)
            b = r.branch(0)
            self.assertFalse(b.short)
            self.assertEqual(b.size, near)
            self.assertEqual(b.disp, 128)
            r = relax_layout(_layout_back(kind, cc, 126), base_addr=0x1000)
            b = r.branch(2)
            self.assertFalse(b.short)
            self.assertEqual(b.size, near)
            self.assertLess(b.disp, -128)

    def test_05_interacting_forward_and_backward_branches(self):
        # Branch 0 jumps forward to 3 while branch 2 jumps back to 0.  The
        # inner backward branch shortens first and pulls branch 0's target
        # into rel8 range on the next pass.
        blocks = (
            RelaxBlock(0, (_branch(0, "jmp", None, 3),)),
            RelaxBlock(1, (_pad(1, 120),)),
            RelaxBlock(2, (_branch(2, "jcc", "ne", 0),)),
            RelaxBlock(3, (_pad(3, 1),)),
        )
        r = relax_layout(blocks, base_addr=0x1000)
        self.assertTrue(r.branch(2).short)
        self.assertTrue(r.branch(0).short)
        self.assertEqual(r.iterations, 2)
        # Deterministic: identical second run and no oscillation.
        r2 = relax_layout(blocks, base_addr=0x1000)
        self.assertEqual(r, r2)
        self.assertEqual(r.total_size, 2 + 120 + 2 + 1)

    def test_06_iterative_chain_bounded_iterations(self):
        blocks = (
            RelaxBlock(0, (_branch(0, "jcc", "e", 3),)),
            RelaxBlock(1, (_branch(1, "jmp", None, 2),)),
            RelaxBlock(2, (_pad(2, 123),)),
            RelaxBlock(3, (_pad(3, 1),)),
        )
        r = relax_layout(blocks, base_addr=0x1000)
        self.assertTrue(r.branch(0).short)
        self.assertTrue(r.branch(1).short)
        self.assertEqual(r.iterations, 3)
        self.assertEqual(r.total_size, 128)
        with self.assertRaises(BranchError):
            relax_layout(blocks, base_addr=0x1000, max_iterations=1)

    def test_07_invalidation_large_distance_and_disabled_shortening(self):
        # Displacement beyond both short bounds stays near, never oscillates.
        blocks = (
            RelaxBlock(0, (_pad(0, 300),)),
            RelaxBlock(1, (_branch(1, "jmp", None, 0),)),
        )
        r = relax_layout(blocks, base_addr=0x1000)
        self.assertFalse(r.branch(1).short)
        self.assertEqual(r.total_size, 305)
        # A branch explicitly forbidden to shorten remains near even at 0.
        blocks = (
            RelaxBlock(0, (RelaxInsn(0, branch=RelaxBranch(
                "jmp", None, target_key=1, allow_short=False)),)),
            RelaxBlock(1, (_pad(1, 1),)),
        )
        r = relax_layout(blocks, base_addr=0x1000)
        self.assertFalse(r.branch(0).short)
        self.assertEqual(r.total_size, 6)

    def test_08_layout_enables_several_short_branches(self):
        blocks = (
            RelaxBlock(0, (_branch(0, "jcc", "e", 1),)),
            RelaxBlock(1, (_branch(1, "jmp", None, 2),)),
            RelaxBlock(2, (_branch(2, "jcc", "ne", 3),)),
            RelaxBlock(3, (_branch(3, "jmp", None, 0),)),
        )
        r = relax_layout(blocks, base_addr=0x1000)
        self.assertEqual([r.branch(i).short for i in range(4)],
                         [True, True, True, True])
        self.assertEqual(r.conversions, 4)
        self.assertEqual(r.remaining_rel32, 0)
        self.assertEqual(r.total_size, 8)

    def test_09_worse_move_keeps_near_and_does_not_overclaim(self):
        # A move/layout that increases distance must not produce invalid rel8.
        blocks = (
            RelaxBlock(0, (_branch(0, "jcc", "l", 2),)),
            RelaxBlock(1, (_pad(1, 300),)),
            RelaxBlock(2, (_branch(2, "jmp", None, 0),)),
            RelaxBlock(3, (_pad(3, 1),)),
        )
        r = relax_layout(blocks, base_addr=0x1000)
        self.assertFalse(r.branch(0).short)
        self.assertFalse(r.branch(2).short)
        self.assertEqual(r.total_size, 6 + 300 + 5 + 1)
        for uid in (0, 2):
            b = r.branch(uid)
            self.assertEqual(b.pos, r.insn_address(uid))
            if b.short:
                self.assertTrue(SHORT_MIN <= b.disp <= SHORT_MAX)
            else:
                self.assertEqual(b.size, branch_size(b.kind, False))

    def test_10_calls_stay_near_and_indirect_unsupported(self):
        blocks = (
            RelaxBlock(0, (RelaxInsn(
                0, branch=RelaxBranch("call", None, target_abs=0x5000,
                                      allow_short=True)),)),
            RelaxBlock(1, (_pad(1, 1),)),
        )
        r = relax_layout(blocks, base_addr=0x1000)
        self.assertFalse(r.branch(0).short)
        self.assertEqual(r.branch(0).size, 5)
        self.assertEqual(r.call_branches, 1)
        self.assertEqual(branch_size("call", False), 5)
        with self.assertRaises(BranchError):
            branch_size("call", True)
        for text in ("jmp *%rax", "call *%rdx"):
            insn = parse_line(f"  1000:\t{text}")
            with self.assertRaises(BranchError):
                branch_insn_info(insn)
        # loop/jrcxz are short-only and not accepted as relaxable forms.
        for mnemonic in ("loop 1000", "jrcxz 1000"):
            insn = parse_line(f"  1000:\t{mnemonic}")
            with self.assertRaises(BranchError):
                branch_insn_info(insn)
        # Unsupported prefix on a direct branch is rejected.
        insn = parse_line("  1000:\tlock jmp 1000")
        with self.assertRaises(BranchError):
            branch_insn_info(insn)

    def test_11_rip_relative_and_assembler_roundtrip(self):
        text = "mov 0x40(%rip),%rax"
        raw = assemble_text(text)
        self.assertEqual(raw, b"\x48\x8b\x05\x40\x00\x00\x00")
        insn = parse_line(f"  1000:\t{text}")
        self.assertEqual(assemble_instruction(insn), raw)
        # lea with a negative displacement also round-trips unchanged.
        text2 = "lea -0x10(%rip),%rcx"
        self.assertEqual(assemble_text(text2),
                         b"\x48\x8d\x0d\xf0\xff\xff\xff")
        with self.assertRaises(BranchError):
            assemble_text("this_is_not_an_instruction %rax")

    def test_12_condition_truth_table_and_inversion_proof(self):
        conditions = ("o", "no", "b", "ae", "e", "ne", "be", "a",
                      "s", "ns", "p", "np", "l", "ge", "le", "g")
        for cc in conditions:
            inv = invert_conditional("j" + cc)[1:]
            self.assertTrue(complementary_conditions(cc, inv), cc)
            for mask in range(32):
                flags = tuple(bool(mask & (1 << i)) for i in range(5))
                self.assertEqual(
                    condition_value(cc, *flags),
                    not condition_value(inv, *flags))
        self.assertFalse(complementary_conditions("e", "l"))


if __name__ == "__main__":
    unittest.main()
