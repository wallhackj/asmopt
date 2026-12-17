"""Locked: grouping instructions by semantic kind.

Expected groups below were derived BY HAND from the aesni_encrypt listing.

Grouping is by CONSECUTIVE RUN, not by gathering every instruction of a kind
wherever it sits. aesni_encrypt's exit block is why:

    fab4b  aesenclast  alu
    fab50  pxor        alu
    fab54  pxor        alu
    fab58  movups      STORE   <- sits between ALU runs
    fab5b  pxor        alu
    fab5f  repz ret    ret

Collapsing "all stores in this block" into one node would move that store out
from between the ALU runs, misrepresenting the order the scheduler must
reason about. kind_histogram gives the aggregate view without lying about
position.
"""
import unittest
from pathlib import Path

from asmopt.cfg import build_functions
from asmopt.classify import Kind
from asmopt.group import Group, group_runs, kind_histogram
from asmopt.parse import parse_line

DATA = Path(__file__).parent / "data" / "funcs.dis"


def aesni():
    nodes = [n for n in (parse_line(l) for l in DATA.read_text().splitlines()) if n]
    return build_functions(nodes)["aesni_encrypt"]


class TestRunGrouping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = aesni()

    def test_entry_block_runs(self):
        g = group_runs(self.f.block_at(0xFAB20).insns)
        self.assertEqual(
            [(x.kind, len(x.insns)) for x in g],
            [(Kind.OTHER, 1), (Kind.LOAD, 4), (Kind.LEA, 1), (Kind.ALU, 1)],
        )

    def test_loop_block_runs(self):
        g = group_runs(self.f.block_at(0xFAB3B).insns)
        self.assertEqual(
            [(x.kind, len(x.insns)) for x in g],
            [(Kind.ALU, 2), (Kind.LOAD, 1), (Kind.LEA, 1), (Kind.BRANCH, 1)],
        )

    def test_exit_block_keeps_the_store_between_the_alu_runs(self):
        g = group_runs(self.f.block_at(0xFAB4B).insns)
        self.assertEqual(
            [(x.kind, len(x.insns)) for x in g],
            [(Kind.ALU, 3), (Kind.STORE, 1), (Kind.ALU, 1), (Kind.RET, 1)],
        )

    def test_group_start_address_is_its_first_instruction(self):
        for g in group_runs(self.f.block_at(0xFAB4B).insns):
            self.assertEqual(g.addr, g.insns[0].addr)

    def test_grouping_loses_no_instructions(self):
        for b in self.f.blocks:
            flat = [i for g in group_runs(b.insns) for i in g.insns]
            self.assertEqual(flat, list(b.insns))

    def test_empty_input_gives_no_groups(self):
        self.assertEqual(group_runs(()), ())


class TestHistogram(unittest.TestCase):
    def test_exit_block_histogram_aggregates_across_runs(self):
        f = aesni()
        self.assertEqual(
            kind_histogram(f.block_at(0xFAB4B).insns),
            {Kind.ALU: 4, Kind.STORE: 1, Kind.RET: 1},
        )

    def test_histogram_totals_match_instruction_count(self):
        f = aesni()
        for b in f.blocks:
            self.assertEqual(sum(kind_histogram(b.insns).values()), len(b.insns))


class TestGroupingOverEveryFunction(unittest.TestCase):
    def test_no_instruction_lost_in_any_function(self):
        nodes = [n for n in (parse_line(l) for l in DATA.read_text().splitlines()) if n]
        for name, f in build_functions(nodes).items():
            for b in f.blocks:
                with self.subTest(func=name, block=hex(b.addr)):
                    flat = [i for g in group_runs(b.insns) for i in g.insns]
                    self.assertEqual(flat, list(b.insns))

    def test_adjacent_groups_never_share_a_kind(self):
        nodes = [n for n in (parse_line(l) for l in DATA.read_text().splitlines()) if n]
        for name, f in build_functions(nodes).items():
            for b in f.blocks:
                groups = group_runs(b.insns)
                for a, c in zip(groups, groups[1:]):
                    with self.subTest(func=name, block=hex(b.addr)):
                        self.assertNotEqual(a.kind, c.kind)


if __name__ == "__main__":
    unittest.main()
