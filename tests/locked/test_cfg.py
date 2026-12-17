"""Locked: control-flow graph construction over real function bodies.

Test data is tests/locked/data/funcs.dis: contiguous objdump output for seven
real functions from openssl-3.6.5 libcrypto.so.3. Expected block boundaries
below were derived BY HAND from the listing, not from the implementation.

`aesni_encrypt` is the worked example. Its 21 instructions divide into exactly
four blocks:

    fab20  endbr64 .. xorps          entry, falls through     (7 insns)
    fab3b  aesenc .. jne fab3b       loop body, self-looping  (5 insns)
    fab4b  aesenclast .. repz ret    exit, returns            (6 insns)
    fab61  nop, nopl, data16 cs nopw padding, unreachable     (3 insns)
"""
import unittest
from pathlib import Path

from asmopt.cfg import Block, Function, build_functions
from asmopt.parse import Insn, Target, parse_line

DATA = Path(__file__).parent / "data" / "funcs.dis"


def load():
    nodes = [parse_line(ln) for ln in DATA.read_text().splitlines()]
    return build_functions([n for n in nodes if n is not None])


class TestFunctionSplitting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.funcs = load()

    def test_all_seven_functions_found(self):
        self.assertEqual(
            set(self.funcs),
            {
                "aesni_cbc_sha1_enc_shaext", "aesni_encrypt", "aesni_decrypt",
                "_aesni_encrypt2", "aesni_ecb_encrypt", "bn_mul_mont",
                "OPENSSL_cleanse",
            },
        )

    def test_function_entry_address(self):
        self.assertEqual(self.funcs["aesni_encrypt"].addr, 0xFAB20)


class TestAesniEncryptBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = load()["aesni_encrypt"]

    def test_block_starts(self):
        self.assertEqual(
            [b.addr for b in self.f.blocks], [0xFAB20, 0xFAB3B, 0xFAB4B, 0xFAB61]
        )

    def test_block_sizes(self):
        self.assertEqual([len(b.insns) for b in self.f.blocks], [7, 5, 6, 3])

    def test_entry_block_falls_through_to_the_loop(self):
        b = self.f.block_at(0xFAB20)
        self.assertEqual(b.kind, "fallthrough")
        self.assertEqual(b.succs, (0xFAB3B,))

    def test_conditional_branch_successors_are_target_then_fallthrough(self):
        # Order is part of the contract: succs[0] is taken, succs[1] is not.
        b = self.f.block_at(0xFAB3B)
        self.assertEqual(b.kind, "cond")
        self.assertEqual(b.succs, (0xFAB3B, 0xFAB4B))

    def test_returning_block_has_no_successors(self):
        b = self.f.block_at(0xFAB4B)
        self.assertEqual(b.kind, "ret")
        self.assertEqual(b.succs, ())

    def test_padding_after_ret_is_unreachable(self):
        self.assertEqual(self.f.preds(0xFAB61), ())

    def test_the_loop_body_is_a_self_back_edge(self):
        self.assertEqual(self.f.back_edges(), ((0xFAB3B, 0xFAB3B),))

    def test_last_instruction_of_the_loop_block_is_the_branch(self):
        b = self.f.block_at(0xFAB3B)
        self.assertEqual(b.insns[-1].mnemonic, "jne")
        self.assertEqual(b.insns[0].mnemonic, "aesenc")


class TestExternalAndCallEdges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.funcs = load()

    def test_cross_function_jumps_are_exits_not_successors(self):
        # bn_mul_mont tail-dispatches by operand size to routines that are not
        # in this text. Those targets must be recorded as leaving the function,
        # never silently dropped and never faked into an in-function successor.
        f = self.funcs["bn_mul_mont"]
        exits = {t.addr for b in f.blocks for t in b.exits}
        self.assertIn(0x171E46, exits)
        self.assertIn(0x1723A3, exits)
        starts = {b.addr for b in f.blocks}
        for b in f.blocks:
            for s in b.succs:
                self.assertIn(s, starts, f"succ {s:x} of block {b.addr:x} is not a block")

    def test_calls_are_recorded_and_do_not_split_blocks(self):
        # DESIGN.md §3 excludes calls from schedulable regions; the CFG records
        # them so region selection can refuse, rather than splitting on them.
        f = self.funcs["aesni_ecb_encrypt"]
        callees = {t.symbol for b in f.blocks for t in b.calls}
        self.assertIn("_aesni_encrypt8", callees)
        blocks_with_calls = [b for b in f.blocks if b.calls]
        self.assertTrue(blocks_with_calls)
        for b in blocks_with_calls:
            self.assertNotEqual(b.insns[-1].mnemonic, "call")


class TestInvariantsOverEveryFunction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.funcs = load()

    def test_blocks_partition_the_instructions_exactly(self):
        """No instruction may be lost, duplicated, or reordered by blocking."""
        nodes = [parse_line(ln) for ln in DATA.read_text().splitlines()]
        per_func, cur = {}, None
        for n in nodes:
            if n is None:
                continue
            if isinstance(n, Insn):
                if cur is not None:
                    per_func[cur].append(n)
            else:
                cur = n.name
                per_func[cur] = []
        for name, f in self.funcs.items():
            with self.subTest(func=name):
                flat = [i for b in f.blocks for i in b.insns]
                self.assertEqual(flat, per_func[name])

    def test_every_block_is_non_empty(self):
        for name, f in self.funcs.items():
            for b in f.blocks:
                with self.subTest(func=name, block=hex(b.addr)):
                    self.assertGreater(len(b.insns), 0)

    def test_block_addr_is_its_first_instruction(self):
        for name, f in self.funcs.items():
            for b in f.blocks:
                with self.subTest(func=name, block=hex(b.addr)):
                    self.assertEqual(b.addr, b.insns[0].addr)

    def test_blocks_are_in_ascending_address_order(self):
        for name, f in self.funcs.items():
            addrs = [b.addr for b in f.blocks]
            with self.subTest(func=name):
                self.assertEqual(addrs, sorted(addrs))

    def test_preds_and_succs_agree(self):
        for name, f in self.funcs.items():
            for b in f.blocks:
                for s in b.succs:
                    with self.subTest(func=name, edge=(hex(b.addr), hex(s))):
                        self.assertIn(b.addr, f.preds(s))

    def test_every_intra_function_branch_target_starts_a_block(self):
        for name, f in self.funcs.items():
            starts = {b.addr for b in f.blocks}
            lo, hi = f.blocks[0].addr, f.blocks[-1].insns[-1].addr
            for b in f.blocks:
                for i in b.insns:
                    for o in i.operands:
                        if isinstance(o, Target) and lo <= o.addr <= hi:
                            if i.mnemonic in ("call", "callq"):
                                continue
                            with self.subTest(func=name, target=hex(o.addr)):
                                self.assertIn(o.addr, starts)

    def test_bn_mul_mont_has_loops(self):
        f = self.funcs["bn_mul_mont"]
        self.assertGreater(len(f.back_edges()), 0)


class TestIndirectBranch(unittest.TestCase):
    def test_indirect_jump_has_no_known_successors(self):
        # Lines are verbatim real forms (`jmp *%rcx` occurs at 1e4c06 in
        # libcrypto); assembled here into a minimal function because none of
        # the seven extracted functions contains an indirect branch.
        text = [
            "00000000001e4c00 <indirect_example>:",
            "  1e4c00:\tmov    (%rdi),%rcx",
            "  1e4c06:\tjmp    *%rcx",
        ]
        f = build_functions([n for n in map(parse_line, text) if n])["indirect_example"]
        b = f.block_at(0x1E4C00)
        self.assertEqual(b.kind, "indirect")
        self.assertEqual(b.succs, ())


if __name__ == "__main__":
    unittest.main()
