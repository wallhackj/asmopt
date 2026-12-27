"""Liveness regressions: full vector/mask return and barrier coverage."""
import unittest

from asmopt.cfg import build_functions
from asmopt.live import Liveness, SafeLiveness
from asmopt.parse import parse_line
from asmopt.regs import read_slice


def function(*lines: str):
    text = ["0000000000001000 <t>:"] + [
        f"    {0x1000 + i * 4:x}:\t{line}" for i, line in enumerate(lines)
    ]
    return build_functions([parse_line(line) for line in text])["t"]


class TestLivenessCoverage(unittest.TestCase):
    def test_vector_return_registers_are_live_at_exit(self):
        func = function("ret")
        live = SafeLiveness(func).live_out(func.blocks[0].addr)
        self.assertTrue(live.reg_live(read_slice("xmm0")))
        self.assertTrue(live.reg_live(read_slice("xmm1")))
        self.assertTrue(live.reg_live(read_slice("zmm0")))

    def test_safe_barrier_keeps_upper_zmm_and_mask_registers_live(self):
        func = function("call *%rax")
        block = func.blocks[0]
        live = SafeLiveness(func).live_in(block.addr)
        for name in ("zmm16", "zmm31", "k0", "k7"):
            self.assertTrue(live.reg_live(read_slice(name)), name)


if __name__ == "__main__":
    unittest.main()
