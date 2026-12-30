"""Regression tests for the high-severity audit findings.

Covers mutable MXCSR observability, oversized shift carry semantics, string
instruction barriers/fusion, layout GOT-call handling and deferred raw
encoding, and the benchmark build/stamp workflow.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asmopt.cfg import build_functions
from asmopt.effects import effects_of
from asmopt.fuse import find_fusions, fuse_block
from asmopt.layout import LayoutOptions, optimize_layout
from asmopt.live import LiveSet, Liveness
from asmopt.parse import parse_line, render
from asmopt.regs import RegSlice
from asmopt.verifier import semantic_signature, verify_window


DEFS = Path(__file__).resolve().parents[1]


def seq(*texts):
    return tuple(parse_line(f"  1000:\t{t}") for t in texts)


def live(*regs, flags=()):
    slices = set()
    for name in regs:
        slices.add(RegSlice("zmm0", 0, 511) if name == "zmm0"
                   else RegSlice("zmm1", 0, 511) if name == "zmm1"
                   else __import__("asmopt.regs", fromlist=["read_slice"])
                   .read_slice(name))
    return LiveSet(frozenset(slices), frozenset(flags))


def build_block_function(blocks, *, name="t", base=0x1000):
    starts = {}
    addr = base
    rows = []
    for label, insns in blocks:
        starts[label] = addr
        row = []
        for text, size in insns:
            row.append((addr, text, size))
            addr += size
        rows.append(row)
    sizes = {}
    lines = [f"{base:016x} <{name}>:"]
    for row in rows:
        for a, text, size in row:
            concrete = text
            for ref_label, ref_addr in starts.items():
                concrete = concrete.replace(f"@{ref_label}", f"{ref_addr:x}")
            lines.append(f"  {a:x}:\t{concrete}")
            sizes[a] = size
    nodes = [n for n in map(parse_line, lines) if n is not None]
    return build_functions(nodes)[name], sizes, starts


class TestStringEffectsAndFusion(unittest.TestCase):
    def test_rep_string_move_is_a_conservative_barrier(self):
        for text in ("movsb", "rep movsb", "rep movsb (%rsi),(%rdi)"):
            with self.subTest(text=text):
                e = effects_of(parse_line(f"  1000:\t{text}"))
                self.assertTrue(e.conservative)
                self.assertTrue(e.reads_memory)
                self.assertTrue(e.writes_memory)
                self.assertIn(RegSlice("rsi", 0, 63), e.reads)
                self.assertIn(RegSlice("rdi", 0, 63), e.reads)
        rep = effects_of(parse_line("  1000:\trep movsb (%rsi),(%rdi)"))
        self.assertIn(RegSlice("rcx", 0, 63), rep.reads)
        self.assertIn(RegSlice("rcx", 0, 63), rep.writes)

    def test_sign_extending_moves_stay_non_conservative(self):
        for text in ("movslq %ecx,%rcx", "movsbl %dil,%eax",
                     "movsbq (%rax),%rsi"):
            with self.subTest(text=text):
                self.assertFalse(
                    effects_of(parse_line(f"  1000:\t{text}")).conservative)

    def test_fusion_does_not_delete_rep_count_definition(self):
        lines = ("mov %rax,%rcx", "mov %rcx,%rdx",
                 "rep movsb (%rsi),(%rdi)", "ret")
        text = ["0000000000001000 <t>:"] + [
            f"    {0x1000 + i * 8:x}:\t{line}"
            for i, line in enumerate(lines)
        ]
        func = build_functions([n for n in map(parse_line, text) if n])["t"]
        live_obj = Liveness(func)
        block = func.blocks[0]
        self.assertTrue(live_obj.after(block.addr, 1).reg_live(
            RegSlice("rcx", 0, 63)))
        self.assertEqual(find_fusions(func, live_obj, block.addr), [])
        self.assertEqual([render(i) for i in fuse_block(
            func, live_obj, block.addr)], [render(parse_line(f"  1000:\t{l}"))
                                            for l in lines])


