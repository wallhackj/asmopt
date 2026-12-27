"""Locked: the visualization colour scale is a slow-to-fast gradient.

Red is the slowest class (branches such as `jmp`), blue is the fastest
(register moves). The ordering is part of the viewer's contract: the stacked
bars and the legend both read left-to-right from slow to fast.
"""
import unittest

from asmopt.classify import Kind
from asmopt.palette import KIND_COLOURS, STACK_ORDER, colour


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


class TestSlowToFastScale(unittest.TestCase):
    def test_branch_is_red(self):
        r, g, b = rgb(colour(Kind.BRANCH, "light"))
        self.assertGreater(r, g)
        self.assertGreater(r, b)

    def test_move_is_blue(self):
        r, g, b = rgb(colour(Kind.MOVE, "light"))
        self.assertGreater(b, r)
        self.assertGreater(b, g)

    def test_kinds_are_ordered_from_slow_to_fast(self):
        self.assertEqual(list(KIND_COLOURS), [
            Kind.BRANCH, Kind.RMW, Kind.STORE, Kind.LOAD,
            Kind.ALU, Kind.CMP, Kind.LEA, Kind.MOVE,
        ])

    def test_stack_order_starts_slow_and_ends_fast(self):
        categorical = [k for k in STACK_ORDER if k in KIND_COLOURS]
        self.assertEqual(categorical[0], Kind.BRANCH)
        self.assertEqual(categorical[-1], Kind.MOVE)

    def test_every_categorical_kind_has_a_dark_variant(self):
        for kind in KIND_COLOURS:
            with self.subTest(kind=kind):
                self.assertRegex(colour(kind, "light"), r"^#[0-9a-f]{6}$")
                self.assertRegex(colour(kind, "dark"), r"^#[0-9a-f]{6}$")
                self.assertNotEqual(colour(kind, "light"), colour(kind, "dark"))


if __name__ == "__main__":
    unittest.main()
