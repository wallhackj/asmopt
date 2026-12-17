"""Locked: structural parse expectations, table-driven.

Every input line below is a VERBATIM line from objdump -d on
openssl-3.6.5 libcrypto.so.3 (addresses stripped). None are invented.

What this locks: the shape of the parsed representation, and that `render`
reconstructs the original text FROM THE DECODED FIELDS. An implementation that
stores the raw operand text and echoes it would pass the round-trip assertions
but fail the field assertions here -- that is the point of having both.
"""
import unittest

from asmopt.parse import (
    Decorated, Imm, Indirect, Insn, Label, Mem, ParseError, Reg, Target,
    parse_line, render,
)


class TestNoOperands(unittest.TestCase):
    def test_endbr64(self):
        i = parse_line("   ef000:\tendbr64")
        self.assertEqual(i.addr, 0xEF000)
        self.assertEqual(i.mnemonic, "endbr64")
        self.assertEqual(i.operands, ())
        self.assertEqual(i.prefixes, ())
        self.assertIsNone(i.comment)

    def test_ret(self):
        i = parse_line("   ef01f:\tret")
        self.assertEqual(i.mnemonic, "ret")
        self.assertEqual(i.operands, ())


class TestRegAndImm(unittest.TestCase):
    def test_reg_reg(self):
        i = parse_line("   f0e55:\tsub    %r10,%rbx")
        self.assertEqual(i.mnemonic, "sub")
        self.assertEqual(i.operands, (Reg("r10"), Reg("rbx")))

    def test_imm_reg_hex(self):
        i = parse_line("   ef004:\tsub    $0x8,%rsp")
        self.assertEqual(i.operands, (Imm(8, "hex"), Reg("rsp")))

    def test_implicit_one_shift_is_decimal(self):
        # objdump prints the D1 /7 encoding's operand as bare `$1`, not `$0x1`.
        i = parse_line("   efadf:\tsar    $1,%rsi")
        self.assertEqual(i.operands, (Imm(1, "dec"), Reg("rsi")))

    def test_subregister_names_are_preserved(self):
        i = parse_line("   f0590:\tmovzbl %al,%esi")
        self.assertEqual(i.operands, (Reg("al"), Reg("esi")))

    def test_high_byte_register(self):
        i = parse_line("   f05c2:\tmovzbl %ah,%ebp")
        self.assertEqual(i.operands, (Reg("ah"), Reg("ebp")))


class TestMemory(unittest.TestCase):
    def test_base_only_no_disp(self):
        i = parse_line("   2c39ba:\tvbroadcastf64x2 (%rdi),%zmm6")
        self.assertEqual(i.operands[0], Mem(None, None, "rdi", None, None))

    def test_negative_displacement(self):
        i = parse_line("  1f67ad:\tshll   $1,-0x448(%rbp)")
        self.assertEqual(i.operands[1], Mem(None, -0x448, "rbp", None, None))

    def test_base_index_scale(self):
        i = parse_line("  24fee5:\tlea    (%rsi,%rax,1),%r14")
        self.assertEqual(i.operands[0], Mem(None, None, "rsi", "rax", 1))

    def test_index_scale_without_base_keeps_zero_disp(self):
        # disp=0 present must stay distinguishable from disp absent: objdump
        # writes `0x0(,%rdi,8)`, and re-rendering must not drop the 0x0.
        i = parse_line("  11795a:\tlea    0x0(,%rdi,8),%r8d")
        self.assertEqual(i.operands[0], Mem(None, 0, None, "rdi", 8))

    def test_disp_base_index_scale(self):
        i = parse_line("   efa83:\tcs nopw 0x0(%rax,%rax,1)")
        self.assertEqual(i.prefixes, ("cs",))
        self.assertEqual(i.mnemonic, "nopw")
        self.assertEqual(i.operands, (Mem(None, 0, "rax", "rax", 1),))

    def test_segment_override_absolute(self):
        i = parse_line("   f1b75:\tmov    %fs:0x28,%rax")
        self.assertEqual(i.operands[0], Mem("fs", 0x28, None, None, None))

    def test_segment_override_with_base(self):
        i = parse_line("  171b8c:\toutsl  %fs:(%rsi),(%dx)")
        self.assertEqual(i.operands[0], Mem("fs", None, "rsi", None, None))
        self.assertEqual(i.operands[1], Mem(None, None, "dx", None, None))

    def test_rip_relative_keeps_comment(self):
        i = parse_line(
            "   ef008:\tmov    0x58fed1(%rip),%rax        # 67eee0 <__gmon_start__>"
        )
        self.assertEqual(i.operands[0], Mem(None, 0x58FED1, "rip", None, None))
        self.assertEqual(i.operands[1], Reg("rax"))
        self.assertEqual(i.comment, "67eee0 <__gmon_start__>")


class TestControlTransfer(unittest.TestCase):
    def test_call_with_symbol(self):
        i = parse_line("  10d011:\tcall   231230 <ERR_new>")
        self.assertEqual(i.operands, (Target(0x231230, "ERR_new"),))

    def test_branch_target_with_offset_symbol(self):
        i = parse_line("   fab49:\tjne    fab3b <aesni_encrypt+0x1b>")
        self.assertEqual(i.operands, (Target(0xFAB3B, "aesni_encrypt+0x1b"),))

    def test_indirect_register(self):
        i = parse_line("  1e4c06:\tjmp    *%rcx")
        self.assertEqual(i.operands, (Indirect(Reg("rcx")),))

    def test_indirect_register_call(self):
        i = parse_line("   ef014:\tcall   *%rax")
        self.assertEqual(i.operands, (Indirect(Reg("rax")),))


class TestPrefixesAndDecorations(unittest.TestCase):
    def test_lock_prefix(self):
        i = parse_line("  130efd:\tlock xadd %edx,(%rax)")
        self.assertEqual(i.prefixes, ("lock",))
        self.assertEqual(i.mnemonic, "xadd")

    def test_rep_prefix(self):
        i = parse_line("   f1636:\trep movsq (%rsi),(%rdi)")
        self.assertEqual(i.prefixes, ("rep",))
        self.assertEqual(i.mnemonic, "movsq")

    def test_two_prefixes(self):
        i = parse_line("   efbb5:\tdata16 cs nopw 0x0(%rax,%rax,1)")
        self.assertEqual(i.prefixes, ("data16", "cs"))
        self.assertEqual(i.mnemonic, "nopw")

    def test_braced_vex_prefix(self):
        i = parse_line("  163eaf:\t{vex} vpmadd52luq (%rsi),%ymm1,%ymm3")
        self.assertEqual(i.prefixes, ("{vex}",))
        self.assertEqual(i.mnemonic, "vpmadd52luq")

    def test_avx512_mask_and_zeroing(self):
        # The mask register is a real read dependency; it must not be dropped.
        i = parse_line("   efc07:\tvmovdqu8 (%r11),%xmm0{%k1}{z}")
        self.assertEqual(i.operands[0], Mem(None, None, "r11", None, None))
        self.assertEqual(
            i.operands[1], Decorated(Reg("xmm0"), mask="k1", zeroing=True)
        )

    def test_avx512_mask_without_zeroing(self):
        i = parse_line("  fef82:\tvpternlogq $0x96,%zmm0,%zmm9,%zmm1")
        self.assertEqual(i.operands[0], Imm(0x96, "hex"))
        self.assertEqual(len(i.operands), 4)


class TestNonInstructionLines(unittest.TestCase):
    def test_label(self):
        lab = parse_line("00000000000fab20 <aesni_encrypt>:")
        self.assertIsInstance(lab, Label)
        self.assertEqual(lab.addr, 0xFAB20)
        self.assertEqual(lab.name, "aesni_encrypt")

    def test_blank_line(self):
        self.assertIsNone(parse_line(""))

    def test_comment_line(self):
        self.assertIsNone(parse_line("# corpus: 2546 instruction lines"))

    def test_garbage_raises_rather_than_being_dropped(self):
        # A parser that silently ignores what it does not understand will
        # silently drop a dependency. It must refuse instead.
        with self.assertRaises(ParseError):
            parse_line("   ef000:\tmov    %rax,@@@bogus@@@")


class TestUndecodableBytes(unittest.TestCase):
    def test_bad_is_represented_not_dropped(self):
        # objdump emits `(bad)` where bytes do not decode (data misread as
        # code). It is valid objdump output, so parsing must not raise -- but
        # it must stay visible so region validation can refuse to schedule it.
        i = parse_line("  171b80:\t(bad)")
        self.assertEqual(i.mnemonic, "(bad)")
        self.assertEqual(i.operands, ())
        self.assertEqual(render(i), "(bad)")


class TestRenderIsDerivedFromFields(unittest.TestCase):
    """render() must rebuild text from fields, so these go field -> text."""

    def test_render_mem_forms(self):
        cases = [
            (Insn(0, (), "lea", (Mem(None, 0, None, "rdi", 8), Reg("r8d")), None),
             "lea 0x0(,%rdi,8),%r8d"),
            (Insn(0, (), "mov", (Mem("fs", 0x28, None, None, None), Reg("rax")), None),
             "mov %fs:0x28,%rax"),
            (Insn(0, (), "shll", (Imm(1, "dec"), Mem(None, -0x448, "rbp", None, None)), None),
             "shll $1,-0x448(%rbp)"),
            (Insn(0, ("data16", "cs"), "nopw", (Mem(None, 0, "rax", "rax", 1),), None),
             "data16 cs nopw 0x0(%rax,%rax,1)"),
            (Insn(0, (), "jne", (Target(0xFAB3B, "aesni_encrypt+0x1b"),), None),
             "jne fab3b <aesni_encrypt+0x1b>"),
            (Insn(0, (), "jmp", (Indirect(Reg("rcx")),), None),
             "jmp *%rcx"),
            (Insn(0, (), "vmovdqu8",
                  (Mem(None, None, "r11", None, None),
                   Decorated(Reg("xmm0"), mask="k1", zeroing=True)), None),
             "vmovdqu8 (%r11),%xmm0{%k1}{z}"),
        ]
        for insn, expect in cases:
            with self.subTest(expect=expect):
                self.assertEqual(render(insn), expect)


if __name__ == "__main__":
    unittest.main()
