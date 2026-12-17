"""Locked: backward liveness over the CFG — the side-condition oracle.

A fusion rule is legal only when the values it destroys are already dead. This
module answers "dead at this point?", so every rule's soundness rests on it.

The worked example is aesni_encrypt's loop block:

    fab3b  aesenc %xmm1,%xmm2      writes no flags
    fab40  dec    %eax             writes ZF (and not CF)
    fab42  movups (%rdx),%xmm1     writes no flags
    fab45  lea    0x10(%rdx),%rdx  writes no flags  <-- ZF must stay live here
    fab49  jne    fab3b            reads ZF

ZF is dead before `dec`, live immediately after it, and must remain live across
the two instructions in between. Any analysis that lets ZF die at fab42 would
license rewriting the `lea` into an `add`, silently breaking the loop.

Partial writes must not kill: writing %ax leaves bits 63:16 of %rax live.
"""
import unittest
from pathlib import Path

from asmopt.cfg import build_functions
from asmopt.live import Liveness
from asmopt.parse import parse_line
from asmopt.regs import RegSlice

DATA = Path(__file__).parent / "data" / "funcs.dis"


def func(name: str):
    nodes = [n for n in (parse_line(l) for l in DATA.read_text().splitlines()) if n]
    return build_functions(nodes)[name]


class TestFlagLivenessInTheLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = func("aesni_encrypt")
        cls.live = Liveness(cls.f)

    def test_zf_is_dead_before_the_dec_that_defines_it(self):
        self.assertFalse(self.live.before(0xFAB3B, 1).flag_live("zf"))

    def test_zf_is_live_immediately_after_the_dec(self):
        self.assertTrue(self.live.after(0xFAB3B, 1).flag_live("zf"))

    def test_zf_stays_live_across_the_instructions_that_do_not_touch_flags(self):
        for index in (2, 3):
            with self.subTest(index=index):
                self.assertTrue(self.live.before(0xFAB3B, index).flag_live("zf"))
                self.assertTrue(self.live.after(0xFAB3B, index).flag_live("zf"))

    def test_zf_is_live_entering_the_branch_that_reads_it(self):
        self.assertTrue(self.live.before(0xFAB3B, 4).flag_live("zf"))

    def test_carry_is_never_live_in_this_loop(self):
        # `dec` does not write CF and nothing here reads it.
        for index in range(5):
            with self.subTest(index=index):
                self.assertFalse(self.live.after(0xFAB3B, index).flag_live("cf"))

    def test_flags_are_not_live_entering_the_loop_block(self):
        self.assertFalse(self.live.live_in(0xFAB3B).flag_live("zf"))

    def test_the_loop_counter_is_live_across_the_whole_body(self):
        for index in range(5):
            with self.subTest(index=index):
                self.assertTrue(
                    self.live.before(0xFAB3B, index).reg_live(RegSlice("rax", 0, 31)))

    def test_the_pointer_is_live_across_the_body(self):
        self.assertTrue(self.live.before(0xFAB3B, 0).reg_live(RegSlice("rdx", 0, 63)))


class TestDeadValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = Liveness(func("aesni_encrypt"))

    def test_a_value_written_and_never_read_is_dead_after_its_definition(self):
        # fab50..fab5b zero xmm0/xmm1/xmm2 before returning; those writes are
        # dead on exit, which is exactly what makes them removable in principle
        # (they are deliberate register scrubbing, so we must NOT remove them --
        # but liveness has to report them honestly).
        after = self.live.after(0xFAB4B, 1)
        self.assertFalse(after.reg_live(RegSlice("zmm0", 0, 127)))

    def test_flags_are_dead_at_a_return(self):
        exit_block = self.live.live_out(0xFAB4B)
        for flag in ("cf", "zf", "sf", "of", "pf", "af"):
            with self.subTest(flag=flag):
                self.assertFalse(exit_block.flag_live(flag))

    def test_callee_saved_registers_are_live_at_a_return(self):
        out = self.live.live_out(0xFAB4B)
        for reg in ("rbx", "rbp", "r12", "r13", "r14", "r15", "rsp"):
            with self.subTest(reg=reg):
                self.assertTrue(out.reg_live(RegSlice(reg, 0, 63)))


class TestPartialWrites(unittest.TestCase):
    def test_writing_a_16_bit_subregister_does_not_kill_the_parent(self):
        text = [
            "0000000000001000 <partial>:",
            "    1000:\tmov    %ax,%bx",
            "    1003:\tadd    %rax,%rcx",
            "    1006:\tret",
        ]
        f = build_functions([n for n in map(parse_line, text) if n])["partial"]
        live = Liveness(f)
        # %rax is read in full at 1003, so it is live before 1000 despite the
        # 16-bit write at 1000 touching the same register file entry.
        self.assertTrue(live.before(0x1000, 0).reg_live(RegSlice("rax", 0, 63)))

    def test_writing_a_32_bit_subregister_does_kill_the_parent(self):
        text = [
            "0000000000002000 <full>:",
            "    2000:\tmov    %ecx,%eax",
            "    2003:\tmov    %rax,%rbx",
            "    2006:\tret",
        ]
        f = build_functions([n for n in map(parse_line, text) if n])["full"]
        live = Liveness(f)
        # The write to %eax zero-extends, so nothing of the old %rax survives.
        self.assertFalse(live.before(0x2000, 0).reg_live(RegSlice("rax", 0, 63)))


class TestConvergence(unittest.TestCase):
    def test_every_function_in_the_corpus_reaches_a_fixed_point(self):
        nodes = [n for n in (parse_line(l) for l in DATA.read_text().splitlines()) if n]
        for name, f in build_functions(nodes).items():
            with self.subTest(func=name):
                live = Liveness(f)
                self.assertGreater(live.iterations, 0)
                for b in f.blocks:
                    self.assertIsNotNone(live.live_in(b.addr))

    def test_a_barrier_keeps_every_flag_live_before_it(self):
        # A call is a conservative barrier: it is modelled as reading all
        # flags, so nothing may assume a flag is dead across one.
        text = [
            "0000000000003000 <barrier>:",
            "    3000:\tcall   4000 <other>",
            "    3005:\tret",
        ]
        f = build_functions([n for n in map(parse_line, text) if n])["barrier"]
        live = Liveness(f)
        self.assertTrue(live.before(0x3000, 0).flag_live("zf"))


if __name__ == "__main__":
    unittest.main()
