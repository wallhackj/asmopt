"""Locked: instruction fusion — compacting 2 or 3 instructions into 1.

Each rule carries side conditions read off the dependency graph, and the
NEGATIVE tests matter more than the positive ones: a rule that fires when its
condition fails is a miscompilation, while a rule that fails to fire is merely
a missed opportunity.

The governing asymmetry is that `lea` writes no flags and `add`/`shl` write all
of them. So every rule that replaces arithmetic with `lea` is legal exactly
when the flags it stops writing are already dead — which is a liveness query,
not a syntactic one.

Rules:
  mov+add   -> lea                 2 -> 1   flags must be dead
  mov+mov   -> mov                 2 -> 1   intermediate must be dead
  add+add   -> add                 2 -> 1   flags must be dead after BOTH
  lea+lea   -> lea                 2 -> 1   intermediate dead; no flag condition
  mov+shl+add -> lea with scale    3 -> 1   flags must be dead
"""
import unittest

from asmopt.cfg import build_functions
from asmopt.fuse import find_fusions, fuse_block
from asmopt.live import Liveness
from asmopt.parse import parse_line, render


def build(*lines: str):
    text = ["0000000000001000 <t>:"] + [f"    {1000 + i * 4:x}:\t{l}"
                                        for i, l in enumerate(lines)]
    f = build_functions([n for n in map(parse_line, text) if n])["t"]
    return f, Liveness(f)


def fusions(*lines: str):
    f, live = build(*lines)
    return find_fusions(f, live, f.blocks[0].addr)


def fused_text(*lines: str):
    f, live = build(*lines)
    out = fuse_block(f, live, f.blocks[0].addr)
    return [render(i) for i in out]


class TestMovAddToLea(unittest.TestCase):
    def test_fires_when_flags_are_dead(self):
        got = fused_text("mov    %rax,%rdx", "add    %rcx,%rdx", "ret")
        self.assertEqual(got, ["lea (%rax,%rcx,1),%rdx", "ret"])

    def test_reports_one_instruction_saved(self):
        fs = fusions("mov    %rax,%rdx", "add    %rcx,%rdx", "ret")
        self.assertEqual(len(fs), 1)
        self.assertEqual(fs[0].rule, "mov+add->lea")
        self.assertEqual(fs[0].saved, 1)

    def test_does_not_fire_when_a_flag_is_live(self):
        # `jne` reads ZF, which `add` writes and `lea` would not.
        self.assertEqual(
            fusions("mov    %rax,%rdx", "add    %rcx,%rdx",
                    "jne    1000 <t>", "ret"), [])

    def test_does_not_fire_when_only_carry_is_live(self):
        # `jb` reads CF alone; one live flag is enough to block the rule.
        self.assertEqual(
            fusions("mov    %rax,%rdx", "add    %rcx,%rdx",
                    "jb     1000 <t>", "ret"), [])

    def test_does_not_fire_for_32_bit_operands(self):
        # leal with 32-bit operands changes address-size semantics; out of scope.
        self.assertEqual(
            fusions("mov    %eax,%edx", "add    %ecx,%edx", "ret"), [])

    def test_does_not_fire_when_the_added_register_is_the_destination(self):
        # `add %rdx,%rdx` reads the value the mov just wrote, so %rdx in a
        # lea would denote the wrong value. Restriction, documented honestly.
        self.assertEqual(
            fusions("mov    %rax,%rdx", "add    %rdx,%rdx", "ret"), [])

    def test_does_not_fire_when_the_source_is_memory(self):
        self.assertEqual(
            fusions("mov    (%rax),%rdx", "add    %rcx,%rdx", "ret"), [])

    def test_does_not_fire_when_the_addend_is_memory(self):
        self.assertEqual(
            fusions("mov    %rax,%rdx", "add    (%rcx),%rdx", "ret"), [])

    def test_does_not_fire_when_the_stack_pointer_would_be_an_index(self):
        # %rsp cannot be a SIB index register.
        self.assertEqual(
            fusions("mov    %rax,%rdx", "add    %rsp,%rdx", "ret"), [])


class TestMovMovToMov(unittest.TestCase):
    def test_fires_when_the_intermediate_is_dead(self):
        got = fused_text("mov    %rax,%r11", "mov    %r11,%rdx", "ret")
        self.assertEqual(got, ["mov %rax,%rdx", "ret"])

    def test_does_not_fire_when_the_intermediate_is_still_live(self):
        self.assertEqual(
            fusions("mov    %rax,%r11", "mov    %r11,%rdx",
                    "add    %r11,%rbx", "ret"), [])

    def test_needs_no_flag_condition_because_neither_writes_flags(self):
        fs = fusions("mov    %rax,%r11", "mov    %r11,%rdx",
                     "jne    1000 <t>", "ret")
        self.assertEqual([f.rule for f in fs], ["mov+mov->mov"])


class TestAddAddToAdd(unittest.TestCase):
    def test_fires_when_flags_are_dead(self):
        got = fused_text("add    $0x8,%rdx", "add    $0x10,%rdx", "ret")
        self.assertEqual(got, ["add $0x18,%rdx", "ret"])

    def test_does_not_fire_when_flags_are_live(self):
        # Sequential adds and one combined add do NOT produce the same CF/OF:
        # 0xffffffffffffffff + 1 + 1 clears carry, +2 sets it.
        self.assertEqual(
            fusions("add    $0x8,%rdx", "add    $0x10,%rdx",
                    "jb     1000 <t>", "ret"), [])

    def test_does_not_fire_on_different_destinations(self):
        self.assertEqual(
            fusions("add    $0x8,%rdx", "add    $0x10,%rcx", "ret"), [])

    def test_does_not_fire_when_the_sum_overflows_imm32(self):
        self.assertEqual(
            fusions("add    $0x7fffffff,%rdx", "add    $0x7fffffff,%rdx",
                    "ret"), [])


class TestLeaLeaToLea(unittest.TestCase):
    def test_fires_and_needs_no_flag_condition(self):
        got = fused_text("lea    0x8(%rax),%r11", "lea    0x10(%r11),%rdx",
                         "jne    1000 <t>", "ret")
        self.assertEqual(got[0], "lea 0x18(%rax),%rdx")

    def test_does_not_fire_when_the_intermediate_is_live(self):
        self.assertEqual(
            fusions("lea    0x8(%rax),%r11", "lea    0x10(%r11),%rdx",
                    "add    %r11,%rbx", "ret"), [])

    def test_does_not_fire_when_the_second_lea_has_an_index(self):
        self.assertEqual(
            fusions("lea    0x8(%rax),%r11", "lea    0x10(%r11,%rcx,2),%rdx",
                    "ret"), [])


class TestThreeToOne(unittest.TestCase):
    def test_mov_shift_add_becomes_one_lea(self):
        got = fused_text("mov    %rax,%rdx", "shl    $0x3,%rdx",
                         "add    %rcx,%rdx", "ret")
        self.assertEqual(got, ["lea (%rcx,%rax,8),%rdx", "ret"])

    def test_saves_two_instructions(self):
        fs = fusions("mov    %rax,%rdx", "shl    $0x3,%rdx",
                     "add    %rcx,%rdx", "ret")
        self.assertEqual(fs[0].rule, "mov+shl+add->lea")
        self.assertEqual(fs[0].saved, 2)
        self.assertEqual(fs[0].length, 3)

    def test_does_not_fire_when_flags_are_live(self):
        self.assertEqual(
            fusions("mov    %rax,%rdx", "shl    $0x3,%rdx",
                    "add    %rcx,%rdx", "jne    1000 <t>", "ret"), [])

    def test_does_not_fire_for_a_shift_too_large_for_a_sib_scale(self):
        # SIB scales are 1, 2, 4, 8 only.
        self.assertEqual(
            fusions("mov    %rax,%rdx", "shl    $0x4,%rdx",
                    "add    %rcx,%rdx", "ret"), [])

    def test_shift_of_zero_is_still_valid(self):
        got = fused_text("mov    %rax,%rdx", "shl    $0x0,%rdx",
                         "add    %rcx,%rdx", "ret")
        self.assertEqual(got, ["lea (%rcx,%rax,1),%rdx", "ret"])


class TestEngineInvariants(unittest.TestCase):
    def test_fusions_never_overlap(self):
        fs = fusions("mov    %rax,%r11", "mov    %r11,%rdx",
                     "mov    %rdx,%r10", "mov    %r10,%rbx", "ret")
        spans = sorted((f.index, f.index + f.length) for f in fs)
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertLessEqual(end, start)

    def test_a_block_with_nothing_to_fuse_is_returned_unchanged(self):
        lines = ["xor    %eax,%eax", "ret"]
        self.assertEqual(fused_text(*lines), ["xor %eax,%eax", "ret"])

    def test_fusing_never_increases_the_instruction_count(self):
        lines = ["mov    %rax,%rdx", "add    %rcx,%rdx", "mov    %rdx,%r11",
                 "mov    %r11,%rbx", "ret"]
        before = len(lines)
        self.assertLessEqual(len(fused_text(*lines)), before)

    def test_a_conservative_barrier_blocks_fusion_across_it(self):
        self.assertEqual(
            fusions("mov    %rax,%rdx", "frobnicate %rbx",
                    "add    %rcx,%rdx", "ret"), [])


if __name__ == "__main__":
    unittest.main()
