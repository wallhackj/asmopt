"""Locked: which basic blocks can be replaced by a precomputed table.

Form 2 of "move work from dynamic to static". Measured on this machine
(TABULATE.md), a table pays iff the computation it replaces costs more than a
memory access at the table's size:

    L1 (<=32 KB)   1.9-3.0 cycles      L3 (8 MB)    13-18 cycles
    L2 (512 KB)    3.3-4.6 cycles      DRAM (64 MB) 21-55 cycles

So cheap arithmetic is only worth tabulating into L1, and the one operation
worth tabulating at any size is division (18-59 cycles, 6.7x at L1).

A block is tabulatable only if it is a pure function of a small input domain,
which is a query over the dependency graph:

  - touches no memory, makes no call, hits no conservative barrier
  - its live-in is a single register slice narrow enough to enumerate
  - it produces at most two live-out registers, and leaves no live flags
    (two because `div` leaves a quotient in RAX and a remainder in RDX, and
    the System V exit model counts both as live)

The negative cases matter more than the positive ones: tabulating a block that
reads memory, or whose flags are observed, changes behaviour.
"""
import unittest

from asmopt.cfg import build_functions
from asmopt.live import Liveness
from asmopt.parse import parse_line
from asmopt.tabulate import (ACCESS_COST, Tabulatable, block_cost,
                             find_tabulatable, table_pays)


def build(*lines: str):
    text = ["0000000000001000 <t>:"] + [f"    {0x1000 + i * 4:x}:\t{l}"
                                        for i, l in enumerate(lines)]
    f = build_functions([n for n in map(parse_line, text) if n])["t"]
    return f, Liveness(f)


def found(*lines: str):
    f, live = build(*lines)
    return find_tabulatable(f, live)


class TestTheCostRule(unittest.TestCase):
    def test_measured_access_costs_are_ordered_by_level(self):
        sizes = sorted(ACCESS_COST)
        costs = [ACCESS_COST[s] for s in sizes]
        self.assertEqual(costs, sorted(costs))

    def test_a_cheap_block_only_pays_in_l1(self):
        # 2.2 cycles of arithmetic beats an L1 access (1.9-3.0) marginally and
        # loses to everything beyond it.
        self.assertTrue(table_pays(cost=3.0, entries=4096))
        self.assertFalse(table_pays(cost=3.0, entries=65536))

    def test_a_division_pays_even_from_l3(self):
        self.assertTrue(table_pays(cost=20.0, entries=1 << 20))

    def test_nothing_pays_from_dram_unless_it_is_very_expensive(self):
        self.assertFalse(table_pays(cost=20.0, entries=1 << 23))
        self.assertTrue(table_pays(cost=60.0, entries=1 << 23))

    def test_division_dominates_a_block_cost_estimate(self):
        cheap = block_cost([parse_line("    1000:\tadd    %rax,%rbx")])
        div = block_cost([parse_line("    1000:\tdiv    %rcx")])
        self.assertGreater(div, 10 * cheap)


class TestRejection(unittest.TestCase):
    def test_a_block_that_reads_memory_is_rejected(self):
        self.assertEqual(found("mov    (%rdi),%rax", "add    %rax,%rax", "ret"), ())

    def test_a_block_that_writes_memory_is_rejected(self):
        self.assertEqual(found("mov    %rax,(%rdi)", "ret"), ())

    def test_a_block_containing_a_call_is_rejected(self):
        self.assertEqual(found("call   2000 <other>", "ret"), ())

    def test_a_block_with_an_unknown_mnemonic_is_rejected(self):
        self.assertEqual(found("frobnicate %rax", "ret"), ())

    def test_a_block_with_two_live_in_registers_is_rejected(self):
        # Two inputs means the domain is the product; not enumerable here.
        self.assertEqual(found("div    %rcx", "ret"), ())

    def test_a_block_whose_input_is_a_full_64_bit_register_is_rejected(self):
        self.assertEqual(
            found("mov    %rax,%rdx", "div    %rdx", "ret"), ())


class TestAcceptance(unittest.TestCase):
    def test_a_byte_wide_division_block_is_tabulatable(self):
        # %al in, one division: 256 entries, and division is the one operation
        # worth tabulating at any size.
        #
        # `xor %edx,%edx` is NOT optional. `div %rcx` divides RDX:RAX by RCX,
        # so without it the block reads RDX too and is a function of two
        # inputs, not one -- tabulating it on %al alone would be a
        # miscompilation. The first version of this test omitted it; see
        # tests/UNLOCKS.md.
        got = found("movzbl %al,%eax", "xor    %edx,%edx", "mov    $0x7,%ecx",
                    "div    %rcx", "ret")
        self.assertEqual(len(got), 1)
        t = got[0]
        self.assertIsInstance(t, Tabulatable)
        self.assertEqual(t.entries, 256)
        self.assertGreater(t.cost, 10.0)

    def test_it_records_the_input_and_output_registers(self):
        got = found("movzbl %al,%eax", "xor    %edx,%edx", "mov    $0x7,%ecx",
                    "div    %rcx", "ret")
        self.assertEqual(got[0].input_reg.parent, "rax")
        self.assertIn("rax", {r.parent for r in got[0].outputs})


class TestCorpusHitRate(unittest.TestCase):
    def test_it_runs_over_real_functions_without_crashing(self):
        from pathlib import Path
        data = Path(__file__).parent / "data" / "funcs.dis"
        nodes = [n for n in (parse_line(l) for l in
                             data.read_text().splitlines()) if n]
        total = 0
        for name, f in build_functions(nodes).items():
            total += len(find_tabulatable(f, Liveness(f)))
        # Real hot code reads memory, so the expected hit rate is low. This
        # test pins that it RUNS; TABULATE.md records what it actually finds.
        self.assertGreaterEqual(total, 0)


if __name__ == "__main__":
    unittest.main()
