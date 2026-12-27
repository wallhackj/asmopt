"""Formal-equivalence verifier tests over native instruction sequences."""
import unittest

from asmopt.live import LiveSet
from asmopt.parse import parse_line
from asmopt.regs import RegSlice
from asmopt.verifier import VerifyResult, verify_window


def seq(*texts):
    return tuple(parse_line(f"  1000:\t{t}") for t in texts)


def live(*regs, flags=()):
    slices = set()
    for r in regs:
        if isinstance(r, RegSlice):
            slices.add(r)
        else:
            name = r
            from asmopt.regs import read_slice
            tries = ("r" + name, "e" + name[1:] if name.startswith("r") else "",
                     name, "xmm0", "ymm0", "zmm0")
            slices.add(read_slice(name))
    return LiveSet(frozenset(slices), frozenset(flags))


class TestScalarEquivalence(unittest.TestCase):
    def test_mov_add_to_lea_is_equivalent_when_flags_dead(self):
        a = seq("mov %rax,%rcx", "add %rdx,%rcx")
        b = seq("lea (%rax,%rdx,1),%rcx")
        r = verify_window(a, b, live("rcx"))
        self.assertIsInstance(r, VerifyResult)
        self.assertTrue(r.equivalent, r)

    def test_mov_add_to_lea_is_not_equivalent_when_carry_live(self):
        a = seq("mov %rax,%rcx", "add %rdx,%rcx")
        b = seq("lea (%rax,%rdx,1),%rcx")
        r = verify_window(a, b, live("rcx", flags=("cf",)))
        self.assertFalse(r.equivalent)

    def test_add_add_constant_combination(self):
        a = seq("add $0x1,%rax", "add $0x2,%rax")
        b = seq("add $0x3,%rax")
        self.assertTrue(verify_window(a, b, live("rax")).equivalent)
        # CF/OF differ for some inputs, so live flags must reject.
        self.assertFalse(verify_window(a, b, live("rax", flags=("cf",))).equivalent)

    def test_algebraic_imul_vs_lea_chain(self):
        a = seq("imul $0x5,%rax,%rbx")
        b = seq("lea (%rax,%rax,4),%rbx")
        # 5*x == x + 4*x; both are 64-bit modular arithmetic.
        self.assertTrue(verify_window(a, b, live("rbx")).equivalent)

    def test_xor_zero_idiom_flags_are_modelled(self):
        # xor produces ZF=1/PF=1/CF=0 while mov does not write flags; with
        # flags dead the register result is the same zero.
        a = seq("xor %eax,%eax")
        b = seq("mov $0x0,%eax")
        self.assertTrue(verify_window(a, b, live("rax")).equivalent)
        self.assertFalse(verify_window(a, b, live("rax", flags=("zf",))).equivalent)


class TestWidthsAndPartialRegisters(unittest.TestCase):
    def test_32bit_write_zero_extends(self):
        a = seq("mov %eax,%ebx")
        b = seq("mov %rax,%rbx")
        self.assertTrue(verify_window(
            a, b, LiveSet(frozenset({RegSlice("rbx", 0, 31)}), frozenset())).equivalent)
        self.assertFalse(verify_window(a, b, live("rbx")).equivalent)

    def test_8bit_write_preserves_upper_bits(self):
        a = seq("movb %al,%bl")
        b = seq("movl %eax,%ebx")
        self.assertTrue(verify_window(
            a, b, LiveSet(frozenset({RegSlice("rbx", 0, 7)}), frozenset())).equivalent)
        self.assertFalse(verify_window(a, b, live("rbx")).equivalent)

    def test_high_byte_register_maps_to_bits_8_15(self):
        a = seq("movb %ah,%bl")
        b = seq("shrw $8,%ax")
        # Only the low byte of rbx is compared; both produce ah if shift
        # result low byte equals bits 8..15 of ax. This is not a valid
        # substitute for arbitrary rax bits in rbx; verifier should reject.
        self.assertFalse(verify_window(a, b, live("rbx")).equivalent)

    def test_cmp_and_test_do_not_write_register(self):
        a = seq("cmp %rax,%rbx")
        b = seq("test %rbx,%rax")
        # Flags differ; with only rbx live both leave it unchanged.
        self.assertTrue(verify_window(a, b, live("rbx")).equivalent)
        self.assertFalse(verify_window(a, b, live("rbx", flags=("zf",))).equivalent)


class TestSIMDEquivalence(unittest.TestCase):
    def test_vex_zeroes_upper_while_legacy_preserves_it(self):
        a = seq("pxor %xmm0,%xmm0")
        b = seq("vpxor %xmm0,%xmm0,%xmm0")
        xmm = LiveSet(frozenset({RegSlice("zmm0", 0, 127)}), frozenset())
        zmm = LiveSet(frozenset({RegSlice("zmm0", 0, 511)}), frozenset())
        self.assertTrue(verify_window(a, b, xmm).equivalent)
        self.assertFalse(verify_window(a, b, zmm).equivalent)

    def test_sse_vs_avx_packed_add_lower_lane(self):
        a = seq("paddd %xmm1,%xmm0")
        b = seq("vpaddd %xmm1,%xmm0,%xmm0")
        xmm = LiveSet(frozenset({RegSlice("zmm0", 0, 127)}), frozenset())
        self.assertTrue(verify_window(a, b, xmm).equivalent)

    def test_commutative_integer_simd_ops_prove(self):
        a = seq("vpxor %ymm1,%ymm2,%ymm0")
        b = seq("vpxor %ymm2,%ymm1,%ymm0")
        live_ymm = LiveSet(frozenset({RegSlice("zmm0", 0, 511)}), frozenset())
        self.assertTrue(verify_window(a, b, live_ymm).equivalent)

    def test_fp_addition_is_not_treated_as_bit_exact_commutative(self):
        # NaN payload selection can depend on operand order; strict mode does
        # not assume commutativity of floating-point arithmetic.
        a = seq("vaddps %xmm1,%xmm2,%xmm0")
        b = seq("vaddps %xmm2,%xmm1,%xmm0")
        xmm = LiveSet(frozenset({RegSlice("zmm0", 0, 127)}), frozenset())
        self.assertFalse(verify_window(a, b, xmm).equivalent)

    def test_fma_reassociation_is_rejected_in_strict_mode(self):
        a = seq("vmulps %xmm1,%xmm0,%xmm2", "vaddps %xmm3,%xmm2,%xmm2")
        b = seq("vfmadd132ps %xmm1,%xmm3,%xmm0")
        xmm = LiveSet(frozenset({RegSlice("zmm0", 0, 127)}), frozenset())
        self.assertFalse(verify_window(a, b, xmm).equivalent)

    def test_masked_evex_zeroing_changes_unselected_lanes(self):
        a = seq("vaddps %zmm1,%zmm2,%zmm0{%k1}{z}")
        b = seq("vaddps %zmm1,%zmm2,%zmm0{%k1}")
        zmm = LiveSet(frozenset({RegSlice("zmm0", 0, 511),
                                 RegSlice("k1", 0, 63)}), frozenset())
        # Destination differs whenever a mask bit is clear.
        self.assertFalse(verify_window(a, b, zmm).equivalent)


class TestMemoryAndSideEffects(unittest.TestCase):
    def test_dead_register_copy_after_load_can_be_removed(self):
        a = seq("mov (%rax),%rbx", "mov %rbx,%rcx")
        b = seq("mov (%rax),%rcx")
        self.assertTrue(verify_window(a, b, live("rcx")).equivalent)

    def test_writing_live_register_cannot_be_dropped(self):
        a = seq("mov (%rax),%rbx", "mov %rbx,%rcx")
        b = seq("mov (%rax),%rcx")
        self.assertFalse(verify_window(a, b, live("rbx", "rcx")).equivalent)

    def test_store_cannot_be_dropped_even_when_no_register_is_live(self):
        a = seq("mov %rax,(%rbx)")
        b = seq("nop")
        self.assertFalse(verify_window(a, b, LiveSet(frozenset(), frozenset())).equivalent)

    def test_memory_fault_order_is_preserved(self):
        a = seq("mov (%rax),%rbx", "add %rcx,%rbx")
        b = seq("add (%rax),%rcx")
        # Different result and different store/load observation.
        self.assertFalse(verify_window(a, b, live("rbx")).equivalent)

    def test_unknown_instruction_is_rejected_not_assumed(self):
        a = seq("frobnicate %rax,%rbx")
        b = seq("nop")
        r = verify_window(a, b, live("rbx"))
        self.assertFalse(r.equivalent)
        self.assertIn("unsupported", r.reason.lower())



class TestPackedUnaryAndMoveWidths(unittest.TestCase):
    def test_packed_unary_uses_source_operand_not_old_destination(self):
        a = seq("sqrtps %xmm1,%xmm0")
        b = seq("sqrtps %xmm2,%xmm0")
        self.assertFalse(verify_window(a, b, live("xmm0")).equivalent)

    def test_vex_packed_unary_two_operands_lower_lane_equivalence(self):
        a = seq("sqrtps %xmm1,%xmm0")
        b = seq("vsqrtps %xmm1,%xmm0")
        low = LiveSet(frozenset({RegSlice("zmm0", 0, 127)}), frozenset())
        full = LiveSet(frozenset({RegSlice("zmm0", 0, 511)}), frozenset())
        self.assertTrue(verify_window(a, b, low).equivalent)
        self.assertFalse(verify_window(a, b, full).equivalent)

    def test_three_operand_vex_unary_is_rejected(self):
        insn = seq("vsqrtps %xmm1,%xmm2,%xmm0")
        r = verify_window(insn, insn, live("xmm0"))
        self.assertFalse(r.equivalent)
        self.assertTrue(r.original_unsupported)

    def test_legacy_movq_to_xmm_clears_bits_127_64(self):
        a = seq("movq %xmm1,%xmm0")
        b = seq("vmovq %xmm1,%xmm0")
        low = LiveSet(frozenset({RegSlice("zmm0", 0, 127)}), frozenset())
        full = LiveSet(frozenset({RegSlice("zmm0", 0, 511)}), frozenset())
        self.assertTrue(verify_window(a, b, low).equivalent)
        self.assertFalse(verify_window(a, b, full).equivalent)

    def test_legacy_movd_to_xmm_clears_bits_127_32(self):
        a = seq("movd %eax,%xmm0")
        b = seq("vmovd %eax,%xmm0")
        low = LiveSet(frozenset({RegSlice("zmm0", 0, 127)}), frozenset())
        self.assertTrue(verify_window(a, b, low).equivalent)


class TestMaskedGranularityAndEncodability(unittest.TestCase):
    def test_masked_pd_uses_64bit_lane_granularity(self):
        a = seq("vandpd %zmm1,%zmm2,%zmm0{%k1}{z}")
        b = seq("vpandq %zmm1,%zmm2,%zmm0{%k1}{z}")
        live_zmm = LiveSet(frozenset({RegSlice("zmm0", 0, 511),
                                      RegSlice("k1", 0, 63)}), frozenset())
        self.assertTrue(verify_window(a, b, live_zmm).equivalent)

    def test_unencodable_lea_operands_are_rejected(self):
        from dataclasses import replace
        from asmopt.parse import Mem
        scale3 = replace(seq("lea (%rax,%rdx,2),%rbx")[0],
                         operands=(replace(seq(
                             "lea (%rax,%rdx,2),%rbx")[0].operands[0],
                             scale=3), seq("lea (%rax,%rdx,2),%rbx")[0].operands[1]))
        cases = (
            ("disp", seq("lea 0x80000000(%rax),%rbx")),
            ("rsp-index", seq("lea (%rax,%rsp,2),%rbx")),
            ("scale", (scale3,)),
        )
        for label, insn in cases:
            with self.subTest(label=label):
                r = verify_window(insn, insn, live("rbx"))
                self.assertFalse(r.equivalent)
                self.assertTrue(r.original_unsupported)

    def test_alignment_fault_difference_is_not_equivalent(self):
        a = seq("movaps (%rax),%xmm0")
        b = seq("movups (%rax),%xmm0")
        self.assertFalse(verify_window(a, b, live("xmm0")).equivalent)

    def test_mxcsr_control_instruction_is_explicitly_unsupported(self):
        a = seq("stmxcsr (%rax)")
        b = seq("nop")
        r = verify_window(a, b, LiveSet(frozenset(), frozenset()))
        self.assertFalse(r.equivalent)
        self.assertTrue(r.original_unsupported)
        self.assertIn("unsupported", r.reason.lower())

    def test_semantic_signature_does_not_swallow_internal_errors(self):
        from unittest import mock
        from asmopt import verifier
        insn = seq("mov %rax,%rbx")
        with mock.patch.object(verifier, "_execute",
                               side_effect=RuntimeError("internal bug")):
            with self.assertRaisesRegex(RuntimeError, "internal bug"):
                verifier.semantic_signature(insn, live("rbx"))

class TestBitVectorEdgeCases(unittest.TestCase):
    def test_slice_high_bits_of_zext_is_zero(self):
        from asmopt import bv
        e = bv.zext(bv.var(8, "x"), 32)
        self.assertEqual(bv.slice_(e, 31, 1), bv.const(1, 0))

    def test_add_with_nonlinear_mul_does_not_crash(self):
        from asmopt import bv
        nonlinear = bv.mul(bv.var(64, "x"), bv.var(64, "y"))
        result = bv.add(bv.var(64, "z"), nonlinear)
        self.assertEqual(bv.width(result), 64)


if __name__ == "__main__":
    unittest.main()
