"""Locked: copy propagation, dead-move removal and coalescing over the CFG.

The pass eliminates register-to-register `mov`s by asking the dependency graph
two questions:

- **Copy propagation**: is `dst == src` true on every path to this use?  A
  forward must-analysis (intersection at joins) of available copies answers it.
  Reads of `dst` are rewritten to `src`; when `dst` then becomes dead the copy
  itself is removed.
- **Coalescing**: if a full-64-bit copy's source is dead after the copy and its
  destination's live range stays inside the block, destination occurrences in
  that range are renamed to source and the copy is deleted.

The NEGATIVE cases carry the correctness argument: partial widths, clobbered
sources, joins where only one predecessor has the copy, conservative barriers,
fixed-register shift counts and implicit register operands must all refuse.
"""
import unittest
from unittest import TestCase

from asmopt.cfg import build_functions
from asmopt.copyprop import copypropagate
from asmopt.parse import parse_line, render


def from_text(text: str):
    nodes = [n for n in (parse_line(l) for l in text.strip().splitlines()) if n]
    return build_functions(nodes)["t"]


def simple(*lines: str):
    text = ["0000000000001000 <t>:"] + [
        f"    {0x1000 + i * 4:x}:\t{l}" for i, l in enumerate(lines)]
    return from_text("\n".join(text))


def rendered(func) -> list[list[str]]:
    return [[render(i) for i in b.insns] for b in func.blocks]


def run(*lines: str):
    return rendered(copypropagate(simple(*lines)))


def unchanged(*lines: str):
    return rendered(simple(*lines))


def run_text(text: str):
    return rendered(copypropagate(from_text(text)))


class TestBasicPropagation(TestCase):
    def test_copy_is_propagated_and_dead_mov_removed(self):
        got = run("mov    %rax,%rsi", "mov    (%rsi,%rcx,8),%rdx", "ret")
        self.assertEqual(got, [["mov (%rax,%rcx,8),%rdx", "ret"]])

    def test_memory_base_and_index_are_both_propagated(self):
        got = run("mov    %rax,%r8", "mov    %r9,%r10",
                  "mov    (%r8,%r10,4),%rdx", "ret")
        self.assertEqual(got, [["mov (%rax,%r9,4),%rdx", "ret"]])

    def test_self_move_is_removed_even_when_the_register_is_live(self):
        got = run("mov    %rax,%rax", "ret")
        self.assertEqual(got, [["ret"]])

    def test_32_bit_self_move_is_not_removed_because_it_zero_extends(self):
        lines = ["mov    %eax,%eax", "mov    %rax,%rdx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_chain_propagates_transitively_to_a_live_return_value(self):
        got = run("mov    %rax,%rsi", "mov    %rsi,%rdi",
                  "mov    %rdi,%rdx", "ret")
        self.assertEqual(got, [["mov %rax,%rdx", "ret"]])

    def test_dead_moves_are_removed_iteratively(self):
        got = run("mov    %rax,%rsi", "mov    %rsi,%rdi",
                  "mov    %rdi,%r8", "ret")
        self.assertEqual(got, [["ret"]])

    def test_a_register_copy_of_a_load_is_removed_but_the_load_stays(self):
        got = run("mov    (%rdi),%rsi", "mov    %rsi,%r8",
                  "add    %r8,%rax", "ret")
        self.assertEqual(got, [[
            "mov (%rdi),%rsi", "add %rsi,%rax", "ret"]])

    def test_source_clobber_kills_the_copy(self):
        lines = ["mov    %rax,%rsi", "xor    %eax,%eax",
                 "mov    (%rsi),%rdx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_destination_clobber_kills_the_copy(self):
        got = run("mov    %rax,%rsi", "mov    %rcx,%rsi",
                  "mov    (%rsi),%rdx", "ret")
        self.assertEqual(got, [["mov (%rcx),%rdx", "ret"]])

    def test_a_conservative_barrier_blocks_propagation(self):
        lines = ["mov    %rax,%rsi", "frobnicate %rbx",
                 "mov    (%rsi),%rdx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_copy_feeding_a_call_argument_is_not_removed(self):
        # call's register arguments are implicit; liveness must not declare the
        # copy dead just because the call has no explicit register operands.
        lines = ["mov    %rax,%rdi", "call   2000 <foo>", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_an_unknown_barrier_keeps_a_copy_live(self):
        # frobnicate may read %rsi implicitly even though its only explicit
        # operand is %rbx.
        lines = ["mov    %rax,%rsi", "frobnicate %rbx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_opaque_read_write_mnemonics_are_barriers(self):
        # effects_of models only the last operand of xchg/xadd as written, but
        # both operands are written. Treating %rsi as unchanged would replace
        # the load's base with %rax after %rsi had already been overwritten.
        for mnemonic in ("xchg", "xadd", "cmpxchg"):
            with self.subTest(mnemonic=mnemonic):
                lines = ["mov    %rax,%rsi", f"{mnemonic} %rsi,%rbx",
                         "mov    (%rsi),%rdx", "ret"]
                self.assertEqual(run(*lines), unchanged(*lines))

    def test_read_through_an_indirect_jump_is_propagated(self):
        got = run("mov    %rax,%rcx", "jmp    *%rcx")
        self.assertEqual(got, [["jmp *%rax"]])

    def test_string_move_is_a_barrier_for_implicit_count_and_pointers(self):
        # rep movsb decrements %rcx and advances %rsi/%rdi even though its
        # explicit operands are only memory addresses.
        lines = ["mov    %rax,%rcx", "rep movsb (%rsi),(%rdi)",
                 "mov    %rcx,%rdx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))


class TestPartialWidths(TestCase):
    def test_32_bit_copy_propagates_32_bit_reads(self):
        got = run("mov    %eax,%esi", "mov    %esi,%edx", "ret")
        self.assertEqual(got, [["mov %eax,%edx", "ret"]])

    def test_32_bit_copy_does_not_propagate_64_bit_reads(self):
        # %eax->%esi zero-extends; %rsi's upper 32 bits are zero, %rax's are
        # not necessarily, so using %rax for a 64-bit read is wrong.
        lines = ["mov    %eax,%esi", "mov    %rsi,%rdx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_16_bit_copy_propagates_16_bit_reads_but_not_the_parent(self):
        got = run("mov    %ax,%si", "mov    %si,%dx", "ret")
        self.assertEqual(got, [["mov %ax,%dx", "ret"]])

    def test_16_bit_copy_does_not_propagate_a_64_bit_read(self):
        lines = ["mov    %ax,%si", "mov    %rsi,%rdx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_source_clobber_kills_a_32_bit_copy(self):
        lines = ["mov    %eax,%esi", "mov    %ecx,%eax",
                 "mov    %esi,%edx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))


class TestShiftCountConstraint(TestCase):
    def test_shift_by_cl_is_not_rewritten_to_another_register(self):
        # Only %cl is a legal variable shift count; rewriting it to %al would
        # not even assemble.
        lines = ["mov    %rax,%rcx", "shl    %cl,%rdx", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))


class TestControlFlow(TestCase):
    def test_copy_available_at_a_join_from_both_predecessors_is_propagated(self):
        text = """
0000000000001000 <t>:
  1000:\ttest   %rdi,%rdi
  1004:\tje     1010
  1008:\tmov    %rax,%rsi
  100c:\tjmp    1018
  1010:\tnop
  1014:\tmov    %rax,%rsi
  1018:\tmov    (%rsi),%rdx
  101c:\tret
"""
        self.assertEqual(run_text(text), [
            ["test %rdi,%rdi", "je 1010"],
            ["jmp 1018"],
            ["nop"],
            ["mov (%rax),%rdx", "ret"],
        ])

    def test_copy_present_on_only_one_predecessor_is_not_available_at_join(self):
        text = """
0000000000001000 <t>:
  1000:\ttest   %rdi,%rdi
  1004:\tje     1010
  1008:\tmov    %rax,%rsi
  100c:\tjmp    1014
  1010:\tnop
  1014:\tmov    (%rsi),%rdx
  1018:\tret
"""
        # The load still reads %rsi, so the copy cannot be deleted either.
        self.assertEqual(run_text(text), [
            ["test %rdi,%rdi", "je 1010"],
            ["mov %rax,%rsi", "jmp 1014"],
            ["nop"],
            ["mov (%rsi),%rdx", "ret"],
        ])

    def test_copy_reestablished_around_a_loop_is_propagated_into_it(self):
        text = """
0000000000001000 <t>:
  1000:\tnop
  1004:\tmov    %rax,%rsi
  1008:\tmov    (%rsi),%rdx
  100c:\tadd    $1,%rdi
  1010:\tjne    1004
  1014:\tret
"""
        self.assertEqual(run_text(text), [
            ["nop"],
            ["mov (%rax),%rdx", "add $1,%rdi", "jne 1004"],
            ["ret"],
        ])

    def test_copy_killed_on_a_loop_back_edge_is_not_available_at_header(self):
        text = """
0000000000001000 <t>:
  1000:\tmov    %rax,%rsi
  1004:\tmov    (%rsi),%rdx
  1008:\txor    %eax,%eax
  100c:\tjne    1004
  1010:\tret
"""
        self.assertEqual(run_text(text), [
            ["mov %rax,%rsi"],
            ["mov (%rsi),%rdx", "xor %eax,%eax", "jne 1004"],
            ["ret"],
        ])


class TestCoalescing(TestCase):
    def test_destination_modified_after_copy_is_renamed_to_dead_source(self):
        got = run("mov    %r8,%r9", "add    $1,%r9",
                  "mov    %r9,%rax", "ret")
        self.assertEqual(got, [["add $1,%r8", "mov %r8,%rax", "ret"]])

    def test_every_destination_occurrence_in_the_block_is_renamed(self):
        got = run("mov    %r8,%r9", "add    $1,%r9",
                  "add    %r9,%r10", "mov    %r9,%rax", "ret")
        self.assertEqual(got, [[
            "add $1,%r8", "add %r8,%r10", "mov %r8,%rax", "ret"]])

    def test_memory_base_and_index_are_coalesced(self):
        got = run("mov    %r8,%r9", "add    $1,%r9",
                  "mov    (%r9,%r9,2),%rax", "ret")
        self.assertEqual(got, [[
            "add $1,%r8", "mov (%r8,%r8,2),%rax", "ret"]])

    def test_live_source_blocks_coalescing(self):
        lines = ["mov    %r8,%r9", "add    $1,%r9",
                 "add    %r8,%rax", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_source_written_after_copy_blocks_coalescing(self):
        # Source old value is dead (xor overwrites it), but reusing %r8 for
        # %r9 would let the xor destroy the copied live value.
        lines = ["mov    %r8,%r9", "add    $1,%r9",
                 "xor    %r8d,%r8d", "mov    %r9,%rax", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_destination_live_across_the_block_boundary_blocks_coalescing(self):
        text = """
0000000000001000 <t>:
  1000:\tmov    %r8,%r9
  1004:\tadd    $1,%r9
  1008:\tjne    1010
  100c:\tnop
  1010:\tmov    %r9,%rax
  1014:\tret
"""
        self.assertEqual(run_text(text), [
            ["mov %r8,%r9", "add $1,%r9", "jne 1010"],
            ["nop"],
            ["mov %r9,%rax", "ret"],
        ])

    def test_32_bit_copy_is_not_coalesced(self):
        lines = ["mov    %r8d,%r9d", "add    $1,%r9d",
                 "mov    %r9d,%eax", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_shift_count_cl_is_not_coalesced_into_another_register(self):
        lines = ["mov    %r8,%rcx", "shl    %cl,%rdx",
                 "xor    %ecx,%ecx", "mov    %rcx,%rax", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_implicit_destination_use_blocks_coalescing(self):
        # mul's %rax operand is implicit; renaming only explicit operands
        # cannot turn it into %r8.
        text = """
0000000000001000 <t>:
  1000:\tmov    %r8,%rax
  1004:\tmul    %rcx
  1008:\tjmp    1018
  100c:\tnop
  1010:\tnop
  1014:\tnop
  1018:\txor    %eax,%eax
  101c:\tret
"""
        self.assertEqual(run_text(text), [
            ["mov %r8,%rax", "mul %rcx", "jmp 1018"],
            ["nop", "nop", "nop"],
            ["xor %eax,%eax", "ret"],
        ])

    def test_conservative_barrier_blocks_coalescing(self):
        lines = ["mov    %r8,%r9", "add    $1,%r9",
                 "frobnicate %rbx", "mov    %r9,%rax", "ret"]
        self.assertEqual(run(*lines), unchanged(*lines))

    def test_successor_barrier_keeps_source_live_and_blocks_coalescing(self):
        text = """
0000000000001000 <t>:
  1000:\tmov    %r8,%r9
  1004:\tadd    $1,%r9
  1008:\tjmp    1010
  100c:\tnop
  1010:\tfrobnicate %rbx
  1014:\tret
"""
        self.assertEqual(run_text(text), [
            ["mov %r8,%r9", "add $1,%r9", "jmp 1010"],
            ["nop"],
            ["frobnicate %rbx", "ret"],
        ])


if __name__ == "__main__":
    unittest.main()
