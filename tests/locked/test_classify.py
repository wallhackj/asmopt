"""Locked: semantic classification and memory-access derivation.

Every input is a verbatim objdump line from openssl-3.6.5 libcrypto.so.3.

Memory access is derived from the OPERANDS, not from a mnemonic table, because
the operand is where the truth is. Two traps make a naive "has a Mem operand"
rule wrong, and both occur constantly in real code:

    lea    0x20(%rdx),%rdx            -- computes an address, touches nothing
    data16 cs nopw 0x0(%rax,%rax,1)   -- padding; the operand is decoration

and three more need the destination position to be read correctly:

    movups %xmm2,(%rsi)               -- writes, does not read
    add    %r12,(%r14)                -- reads AND writes
    cmp    %r15,(%rbx)                -- reads, does not write
"""
import unittest
from pathlib import Path

from asmopt.classify import Kind, classify, is_vector, memory_access
from asmopt.parse import parse_line

CORPUS = Path(__file__).parent / "data" / "libcrypto.dis"


def insn(text: str):
    return parse_line(text)


class TestMemoryAccessDerivation(unittest.TestCase):
    def test_lea_touches_no_memory(self):
        a = memory_access(insn("   fab34:\tlea    0x20(%rdx),%rdx"))
        self.assertEqual((a.reads, a.writes), (False, False))

    def test_padding_nop_touches_no_memory(self):
        a = memory_access(insn("   efa83:\tcs nopw 0x0(%rax,%rax,1)"))
        self.assertEqual((a.reads, a.writes), (False, False))

    def test_load(self):
        a = memory_access(insn("   fab24:\tmovups (%rdi),%xmm2"))
        self.assertEqual((a.reads, a.writes), (True, False))

    def test_store(self):
        a = memory_access(insn("   fab58:\tmovups %xmm2,(%rsi)"))
        self.assertEqual((a.reads, a.writes), (False, True))

    def test_read_modify_write(self):
        a = memory_access(insn("  10f0e6:\tadd    %r12,(%r14)"))
        self.assertEqual((a.reads, a.writes), (True, True))

    def test_shift_in_place_is_read_modify_write(self):
        a = memory_access(insn("  1f67ad:\tshll   $1,-0x448(%rbp)"))
        self.assertEqual((a.reads, a.writes), (True, True))

    def test_compare_reads_its_destination_without_writing_it(self):
        a = memory_access(insn("  10d041:\tcmp    %r15,(%rbx)"))
        self.assertEqual((a.reads, a.writes), (True, False))

    def test_compare_against_rip_relative_constant(self):
        a = memory_access(insn("   efb0e:\tcmpq   $0x0,0x58f432(%rip)"))
        self.assertEqual((a.reads, a.writes), (True, False))

    def test_push_of_a_memory_operand_both_reads_and_writes(self):
        # Reads the operand, writes the stack.
        a = memory_access(insn("   ef020:\tpush   0x58f992(%rip)"))
        self.assertEqual((a.reads, a.writes), (True, True))

    def test_push_of_a_register_writes_the_stack(self):
        a = memory_access(insn("  171b00:\tpush   %rbp"))
        self.assertEqual((a.reads, a.writes), (False, True))

    def test_pop_reads_the_stack(self):
        a = memory_access(insn("   fab5a:\tpop    %rbp"))
        self.assertEqual((a.reads, a.writes), (True, False))

    def test_call_writes_the_return_address(self):
        a = memory_access(insn("  10d011:\tcall   231230 <ERR_new>"))
        self.assertTrue(a.writes)

    def test_ret_reads_the_return_address(self):
        a = memory_access(insn("   fab5f:\trepz ret"))
        self.assertTrue(a.reads)

    def test_string_move_reads_and_writes(self):
        a = memory_access(insn("   f1636:\trep movsq (%rsi),(%rdi)"))
        self.assertEqual((a.reads, a.writes), (True, True))

    def test_register_only_arithmetic_touches_no_memory(self):
        a = memory_access(insn("   f0e63:\txor    %rax,%r9"))
        self.assertEqual((a.reads, a.writes), (False, False))


class TestKinds(unittest.TestCase):
    def test_kinds(self):
        cases = [
            ("   fab24:\tmovups (%rdi),%xmm2", Kind.LOAD),
            ("   fab58:\tmovups %xmm2,(%rsi)", Kind.STORE),
            ("  10f0e6:\tadd    %r12,(%r14)", Kind.RMW),
            ("   fab34:\tlea    0x20(%rdx),%rdx", Kind.LEA),
            ("  10d041:\tcmp    %r15,(%rbx)", Kind.CMP),
            ("   f0e63:\txor    %rax,%r9", Kind.ALU),
            ("   fab27:\tmov    0xf0(%rdx),%eax", Kind.LOAD),
            ("  171b00:\tpush   %rbp", Kind.STACK),
            ("   fab5a:\tpop    %rbp", Kind.STACK),
            ("   fab49:\tjne    fab3b <aesni_encrypt+0x1b>", Kind.BRANCH),
            ("  1e4c06:\tjmp    *%rcx", Kind.BRANCH),
            ("  10d011:\tcall   231230 <ERR_new>", Kind.CALL),
            ("   fab5f:\trepz ret", Kind.RET),
            ("   efa83:\tcs nopw 0x0(%rax,%rax,1)", Kind.NOP),
            ("   ef000:\tendbr64", Kind.OTHER),
            ("   f0590:\tmovzbl %al,%esi", Kind.MOVE),
            ("   fab38:\txorps  %xmm0,%xmm2", Kind.ALU),
        ]
        for text, want in cases:
            with self.subTest(text=text.split("\t")[1]):
                self.assertEqual(classify(insn(text)), want)

    def test_move_between_registers_is_a_move_not_alu(self):
        self.assertEqual(classify(insn("   f0e87:\tmov    %rax,%rbx")), Kind.MOVE)

    def test_unknown_mnemonic_is_other_not_a_crash(self):
        self.assertEqual(classify(insn("   ef000:\tfrobnicate %rax,%rbx")), Kind.OTHER)


class TestVectorFlag(unittest.TestCase):
    def test_vector_ops(self):
        for text in [
            "   fab24:\tmovups (%rdi),%xmm2",
            "   fef82:\tvpternlogq $0x96,%zmm0,%zmm9,%zmm1",
            "   fab3b:\taesenc %xmm1,%xmm2",
        ]:
            with self.subTest(text=text):
                self.assertTrue(is_vector(insn(text)))

    def test_scalar_ops(self):
        for text in ["   f0e63:\txor    %rax,%r9", "   fab34:\tlea    0x20(%rdx),%rdx"]:
            with self.subTest(text=text):
                self.assertFalse(is_vector(insn(text)))


class TestCorpusInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.insns = [
            n for n in (parse_line(ln) for ln in CORPUS.read_text().splitlines())
            if n is not None
        ]

    def test_every_memory_operand_is_accounted_for(self):
        """An instruction with a Mem operand either touches memory, or is on
        the explicit no-access list. Nothing may fall through silently: a
        missed memory access is a missed dependency edge."""
        from asmopt.classify import NO_MEMORY_ACCESS
        from asmopt.parse import Mem

        unexplained = []
        for i in self.insns:
            if not any(isinstance(o, Mem) for o in i.operands):
                continue
            a = memory_access(i)
            if not (a.reads or a.writes) and i.mnemonic not in NO_MEMORY_ACCESS:
                unexplained.append((i.mnemonic, i.operands))
        self.assertEqual(unexplained[:15], [],
                         f"{len(unexplained)} instructions silently ignore a memory operand")

    def test_every_instruction_gets_a_kind(self):
        for i in self.insns:
            with self.subTest(mnemonic=i.mnemonic):
                self.assertIn(classify(i), Kind.ALL)

    def test_classification_is_total_and_deterministic(self):
        first = [classify(i) for i in self.insns]
        second = [classify(i) for i in self.insns]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
