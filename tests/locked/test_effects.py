"""Locked: per-instruction read/write effects — the nodes of the dependency graph.

Every fusion rule's side condition is a liveness query, and every liveness
query is a fold over these effects. If this table is wrong, the rules built on
it are wrong, silently.

The cornerstone case is `lea` versus `add`: they compute the same value and
differ only in that `add` writes flags. That single asymmetry is what makes
`mov`+`add` -> `lea` legal when flags are dead and a miscompilation when they
are not.

The safety property, locked below: an UNKNOWN mnemonic becomes a full barrier
— assumed to read and write every flag and memory. 134 mnemonics cover 99% of
libcrypto, so the table will always be incomplete; an incomplete table must
block optimisation, never enable a bad one.
"""
import unittest

from asmopt.effects import ARITH_FLAGS, Effects, effects_of
from asmopt.parse import parse_line
from asmopt.regs import RegSlice


def eff(text: str) -> Effects:
    return effects_of(parse_line(text))


R = RegSlice


class TestTheLeaAddAsymmetry(unittest.TestCase):
    def test_lea_writes_no_flags_and_touches_no_memory(self):
        e = eff("   fab34:\tlea    (%rax,%rcx,1),%rbx")
        self.assertEqual(e.writes, frozenset({R("rbx", 0, 63)}))
        self.assertEqual(e.reads, frozenset({R("rax", 0, 63), R("rcx", 0, 63)}))
        self.assertEqual(e.flags_written, frozenset())
        self.assertFalse(e.reads_memory)
        self.assertFalse(e.writes_memory)

    def test_add_writes_every_arithmetic_flag(self):
        e = eff("  10f0e6:\tadd    %rax,%rbx")
        self.assertEqual(e.writes, frozenset({R("rbx", 0, 63)}))
        self.assertEqual(e.reads, frozenset({R("rax", 0, 63), R("rbx", 0, 63)}))
        self.assertEqual(e.flags_written, ARITH_FLAGS)
        self.assertEqual(e.flags_read, frozenset())

    def test_mov_writes_no_flags(self):
        e = eff("   f0e87:\tmov    %rax,%rbx")
        self.assertEqual(e.flags_written, frozenset())
        self.assertEqual(e.reads, frozenset({R("rax", 0, 63)}))


class TestFlagDetails(unittest.TestCase):
    def test_inc_does_not_write_the_carry_flag(self):
        # The reason inc/dec are not drop-in replacements for add/sub $1.
        e = eff("   fab40:\tinc    %rax")
        self.assertEqual(e.flags_written, ARITH_FLAGS - {"cf"})

    def test_dec_does_not_write_the_carry_flag(self):
        self.assertEqual(eff("   fab40:\tdec    %eax").flags_written,
                         ARITH_FLAGS - {"cf"})

    def test_dec_of_a_32_bit_register_still_kills_all_64_bits(self):
        self.assertEqual(eff("   fab40:\tdec    %eax").writes,
                         frozenset({R("rax", 0, 63)}))

    def test_adc_reads_carry(self):
        self.assertEqual(eff("  10f0e6:\tadc    %rax,%rbx").flags_read,
                         frozenset({"cf"}))

    def test_sbb_reads_carry(self):
        self.assertEqual(eff("  10f0e6:\tsbb    %rax,%rbx").flags_read,
                         frozenset({"cf"}))

    def test_compare_writes_flags_and_no_register(self):
        e = eff("  10d041:\tcmp    %r15,%rbx")
        self.assertEqual(e.writes, frozenset())
        self.assertEqual(e.flags_written, ARITH_FLAGS)

    def test_test_writes_flags_and_no_register(self):
        e = eff("   f0e58:\ttest   %eax,%eax")
        self.assertEqual(e.writes, frozenset())
        self.assertEqual(e.flags_written, ARITH_FLAGS)

    def test_branches_read_only_the_flags_their_condition_needs(self):
        cases = [
            ("jne", {"zf"}), ("je", {"zf"}),
            ("jb", {"cf"}), ("jae", {"cf"}),
            ("ja", {"cf", "zf"}), ("jbe", {"cf", "zf"}),
            ("js", {"sf"}), ("jo", {"of"}), ("jp", {"pf"}),
            ("jl", {"sf", "of"}), ("jge", {"sf", "of"}),
            ("jle", {"zf", "sf", "of"}), ("jg", {"zf", "sf", "of"}),
        ]
        for mnem, want in cases:
            with self.subTest(mnem=mnem):
                e = eff(f"   fab49:\t{mnem}    fab3b <f+0x1b>")
                self.assertEqual(e.flags_read, frozenset(want))
                self.assertEqual(e.flags_written, frozenset())

    def test_unconditional_jump_reads_no_flags(self):
        self.assertEqual(eff("   fab49:\tjmp    fab3b <f+0x1b>").flags_read,
                         frozenset())

    def test_setcc_reads_a_flag_and_writes_one_byte(self):
        e = eff("   f0590:\tsetne  %al")
        self.assertEqual(e.flags_read, frozenset({"zf"}))
        self.assertEqual(e.writes, frozenset({R("rax", 0, 7)}))

    def test_cmov_reads_its_destination_because_it_may_not_write_it(self):
        e = eff("   f0590:\tcmovne %rax,%rbx")
        self.assertEqual(e.flags_read, frozenset({"zf"}))
        self.assertEqual(e.reads, frozenset({R("rax", 0, 63), R("rbx", 0, 63)}))
        self.assertEqual(e.writes, frozenset({R("rbx", 0, 63)}))


class TestMemoryAndImplicitOperands(unittest.TestCase):
    def test_load(self):
        e = eff("   fab27:\tmov    0xf0(%rdx),%eax")
        self.assertTrue(e.reads_memory)
        self.assertFalse(e.writes_memory)
        self.assertIn(R("rdx", 0, 63), e.reads)
        self.assertEqual(e.writes, frozenset({R("rax", 0, 63)}))

    def test_store(self):
        e = eff("   fab58:\tmov    %rax,(%rsi)")
        self.assertTrue(e.writes_memory)
        self.assertEqual(e.reads, frozenset({R("rax", 0, 63), R("rsi", 0, 63)}))
        self.assertEqual(e.writes, frozenset())

    def test_push_touches_the_stack_pointer_and_memory(self):
        e = eff("  171b00:\tpush   %rbp")
        self.assertTrue(e.writes_memory)
        self.assertIn(R("rsp", 0, 63), e.reads)
        self.assertIn(R("rsp", 0, 63), e.writes)
        self.assertIn(R("rbp", 0, 63), e.reads)

    def test_pop_reads_memory_and_writes_the_register(self):
        e = eff("   fab5a:\tpop    %rbp")
        self.assertTrue(e.reads_memory)
        self.assertIn(R("rbp", 0, 63), e.writes)
        self.assertIn(R("rsp", 0, 63), e.writes)

    def test_one_operand_multiply_has_implicit_rax_and_rdx(self):
        e = eff("   fab40:\tmul    %rcx")
        self.assertEqual(e.writes, frozenset({R("rax", 0, 63), R("rdx", 0, 63)}))
        self.assertEqual(e.reads, frozenset({R("rax", 0, 63), R("rcx", 0, 63)}))

    def test_sign_extend_rax_into_rdx(self):
        e = eff("   fab40:\tcqto")
        self.assertEqual(e.writes, frozenset({R("rdx", 0, 63)}))
        self.assertEqual(e.reads, frozenset({R("rax", 0, 63)}))

    def test_variable_shift_reads_cl(self):
        e = eff("   fab40:\tshl    %cl,%rax")
        self.assertIn(R("rcx", 0, 7), e.reads)

    def test_padding_nop_reads_nothing_despite_its_operand(self):
        e = eff("   efa83:\tcs nopw 0x0(%rax,%rax,1)")
        self.assertFalse(e.reads_memory)
        self.assertFalse(e.writes_memory)
        self.assertEqual(e.flags_written, frozenset())
        self.assertEqual(e.writes, frozenset())


class TestConservativeFallback(unittest.TestCase):
    def test_unknown_mnemonic_becomes_a_full_barrier(self):
        e = eff("   ef000:\tfrobnicate %rax,%rbx")
        self.assertTrue(e.conservative)
        self.assertEqual(e.flags_read, ARITH_FLAGS)
        self.assertEqual(e.flags_written, ARITH_FLAGS)
        self.assertTrue(e.reads_memory)
        self.assertTrue(e.writes_memory)

    def test_a_barrier_reads_and_writes_its_operands(self):
        e = eff("   ef000:\tfrobnicate %rax,%rbx")
        self.assertIn(R("rax", 0, 63), e.reads)
        self.assertIn(R("rbx", 0, 63), e.reads)
        self.assertIn(R("rbx", 0, 63), e.writes)

    def test_known_mnemonics_are_not_flagged_conservative(self):
        for text in ["   f0e87:\tmov    %rax,%rbx", "   fab34:\tlea    (%rax),%rbx",
                     "  10f0e6:\tadd    %rax,%rbx", "   fab49:\tjne    fab3b <f>"]:
            with self.subTest(text=text):
                self.assertFalse(eff(text).conservative)

    def test_undecodable_bytes_are_a_barrier(self):
        self.assertTrue(eff("  171b80:\t(bad)").conservative)


class TestConsistencyWithClassify(unittest.TestCase):
    def test_memory_access_agrees_with_the_classifier(self):
        """Two modules derive memory access independently; they must agree."""
        from pathlib import Path

        from asmopt.classify import memory_access
        corpus = Path(__file__).parent / "data" / "libcrypto.dis"
        mismatches = []
        for line in corpus.read_text().splitlines():
            insn = parse_line(line)
            if insn is None:
                continue
            e, a = effects_of(insn), memory_access(insn)
            if e.conservative:
                continue
            if (e.reads_memory, e.writes_memory) != (a.reads, a.writes):
                mismatches.append(
                    (insn.mnemonic, (e.reads_memory, e.writes_memory),
                     (a.reads, a.writes)))
        self.assertEqual(mismatches[:10], [],
                         f"{len(mismatches)} instructions disagree")


if __name__ == "__main__":
    unittest.main()
