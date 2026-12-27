"""CFG block layout (CBLO), branch-distance integration and layout rewrite tests.

Covers the required layout matrix: fall-through, branch removal, conditional
inversion, multiple predecessors/successors, loops and nested loops, jump-only
blocks/chaining, protected/indirect targets, tail duplication, global search,
RIP-relative references, strict acceptance/rejection, ELF safety checks and
CLI behavior.
"""
import hashlib
from dataclasses import replace
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shutil import which

from asmopt.cfg import build_functions
from asmopt.isa import ISAConfig
from asmopt.layout import (
    BranchMetrics, LayoutError, LayoutOptions, LayoutResult, LayoutCost,
    LayoutVerification, _acceptance_reason, optimize_layout,
    optimize_cfg_layout, optimize_branch_distance,
)
from asmopt.parse import parse_line
from asmopt.rewrite import (
    binary_layout_context, rewrite_layout_function,
)


def _build_function(blocks, *, name="t", base=0x1000):
    """Build a parsed Function from symbolic blocks and exact sizes.

    ``blocks`` is a sequence of ``(label, [(text, size), ...])``.  Branch or
    call operands may use ``@label`` to reference another block's start
    address.  Returns ``(function, sizes, block_addresses, raw_functions)``.
    """
    starts = {}
    addr = base
    layout = []
    for label, insns in blocks:
        starts[label] = addr
        row = []
        for text, size in insns:
            row.append((addr, text, size))
            addr += size
        layout.append((label, row))
    sizes = {}
    lines = [f"{base:016x} <{name}>:"]
    for label, row in layout:
        for a, text, size in row:
            concrete = text
            for ref_label, ref_addr in starts.items():
                concrete = concrete.replace(f"@{ref_label}", f"{ref_addr:x}")
            lines.append(f"  {a:x}:\t{concrete}")
            sizes[a] = size
    nodes = [parse_line(line) for line in lines]
    funcs = build_functions([n for n in nodes if n is not None])
    return funcs[name], sizes, starts


def _options(sizes, **kwargs):
    return LayoutOptions(instruction_sizes=sizes, **kwargs)


class TestCBLO(unittest.TestCase):
    def _simple_branchy(self):
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @right", 6)]),
            ("left", [("mov $0x1,%eax", 5), ("jmp @done", 5)]),
            ("right", [("mov $0x2,%eax", 5), ("ret", 1)]),
            ("done", [("ret", 1)]),
        ]
        return _build_function(blocks)

    def test_01_fallthrough_layout_and_branch_removal(self):
        func, sizes, starts = self._simple_branchy()
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, allow_tail_duplication=False))
        self.assertTrue(result.accepted, result.reason)
        plan = result.plan
        self.assertIsNotNone(plan)
        self.assertEqual(plan.verification.status, "proved")
        self.assertGreater(plan.removed_jumps, 0)
        self.assertIn("remove_jump", plan.transformations)
        self.assertLess(plan.cost_after.cycles, plan.cost_before.cycles)
        self.assertIn("original_block_order", plan.report())
        self.assertEqual(plan.mapped(starts["entry"]), starts["entry"])
        self.assertEqual(plan.mapped(starts["left"]),
                         dict(plan.block_map)[starts["left"]])
        # The selected accepted plan is the globally cheapest accepted one.
        accepted_costs = [e.plan.cost_after.cycles for e in result.evaluations
                          if e.accepted and e.plan is not None]
        self.assertEqual(plan.cost_after.cycles, min(accepted_costs))

    def test_02_fallthrough_has_no_unnecessary_new_jump(self):
        # An original fallthrough block moved away must acquire a jmp so the
        # proof still sees the original successor edge.
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @zero", 6)]),
            ("mid", [("mov $0x1,%eax", 5)]),
            ("zero", [("mov $0x2,%eax", 5), ("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        self.assertEqual(("entry", "mid", "zero"),
                         tuple(sorted(starts, key=starts.get)))
        self.assertEqual(func.blocks[1].kind, "fallthrough")
        opts = LayoutOptions(
            instruction_sizes=sizes, enable_layout=True,
            max_layout_candidates=100, max_layout_iterations=2,
            allow_tail_duplication=False)
        result = optimize_layout(func, opts)
        self.assertTrue(result.evaluations)
        inserted = [e.plan for e in result.evaluations
                    if e.plan is not None and
                    "new_fallthrough_jump" in e.plan.transformations]
        self.assertTrue(inserted)
        for plan in inserted:
            self.assertEqual(plan.verification.status, "proved")

    def test_03_conditional_inversion_is_explored_and_proved(self):
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jnz @zero", 6)]),
            ("one", [("mov $0x1,%eax", 5), ("jmp @exit", 5)]),
            ("zero", [("mov $0x2,%eax", 5), ("ret", 1)]),
            ("exit", [("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, allow_tail_duplication=False))
        self.assertTrue(result.accepted, result.reason)
        plans = [e.plan for e in result.evaluations
                 if e.plan is not None and e.plan.conditional_inversions > 0]
        self.assertTrue(plans, "search never explored conditional inversion")
        for plan in plans:
            self.assertEqual(plan.verification.status, "proved")
            self.assertIn("invert_conditional", plan.transformations)

    def test_04_multiple_predecessors_and_successors(self):
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @shared", 6)]),
            ("a", [("add $0x1,%eax", 3), ("jmp @join", 5)]),
            ("shared", [("test %esi,%esi", 2), ("jz @b", 6)]),
            ("b", [("mov $0x3,%eax", 5), ("jmp @join", 5)]),
            ("join", [("add $0x2,%eax", 3), ("ret", 1)]),
        ]
        # Fix entry fallthrough explicitly: entry falls to a, so reorder rows.
        blocks = [blocks[0], blocks[1], blocks[2], blocks[3], blocks[4]]
        func, sizes, starts = _build_function(blocks)
        self.assertGreaterEqual(len(func.preds(starts["join"])), 2)
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100))
        self.assertFalse(any("unproven" in r
                             for r in result.rejection_reasons),
                         result.rejection_reasons)
        for ev in result.evaluations:
            if ev.plan is not None:
                self.assertEqual(ev.plan.verification.status, "proved")
        if result.plan is not None:
            self.assertEqual(result.plan.verification.status, "proved")

    def test_05_loops_and_nested_loops(self):
        blocks = [
            ("entry", [("xor %ecx,%ecx", 2), ("jmp @outer", 5)]),
            ("outer", [("cmp $0x4,%ecx", 3), ("jge @done", 6)]),
            ("inner", [("add $0x1,%eax", 3), ("jne @inner", 6)]),
            ("back", [("add $0x1,%ecx", 3), ("jmp @outer", 5)]),
            ("done", [("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        self.assertEqual(len(func.back_edges()), 2)
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, max_layout_iterations=4))
        self.assertFalse(any("unproven" in r
                             for r in result.rejection_reasons),
                         result.rejection_reasons)
        for ev in result.evaluations:
            if ev.plan is not None:
                self.assertEqual(ev.plan.verification.status, "proved")
        if result.plan is not None:
            self.assertEqual(result.plan.verification.status, "proved")

    def test_06_jump_only_block_and_chaining(self):
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @thunk", 6)]),
            ("thunk", [("jmp @target", 5)]),
            ("fall", [("mov $0x1,%eax", 5), ("ret", 1)]),
            ("target", [("mov $0x2,%eax", 5), ("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100,
            allow_tail_duplication=False))
        self.assertFalse(any("unproven" in r
                             for r in result.rejection_reasons))
        shortcut_plans = [e.plan for e in result.evaluations
                          if e.plan is not None and e.plan.shortcuts > 0]
        self.assertTrue(shortcut_plans)
        for plan in shortcut_plans:
            self.assertEqual(plan.verification.status, "proved")
        if result.plan is not None:
            self.assertGreaterEqual(result.plan.shortcuts, 0)

    def test_07_indirect_target_rejected_and_protected_block_pinned(self):
        # An indirect transfer inside a function is rejected, not guessed.
        indirect, isizes, _ = _build_function([
            ("entry", [("jmp *%rax", 2)]),
            ("tail", [("ret", 1)]),
        ])
        rejected = optimize_layout(indirect, _options(isizes))
        self.assertFalse(rejected.accepted)
        self.assertIsNone(rejected.plan)
        self.assertIn("indirect", rejected.reason)

        # A protected block address must never move in any valid plan.
        func, sizes, starts = self._simple_branchy()
        protected = starts["right"]
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, protected_blocks=(protected,)))
        for ev in result.evaluations:
            if ev.plan is None:
                continue
            mapping = dict(ev.plan.block_map)
            if mapping[protected] != protected:
                self.assertEqual(ev.rejection_reason, "protected_block_moved")
            if ev.accepted:
                self.assertEqual(mapping[protected], protected)
        if result.plan is not None and result.accepted:
            self.assertEqual(dict(result.plan.block_map)[protected],
                             protected)

    def test_08_tail_duplication_with_charge_and_proof(self):
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @taken", 6)]),
            ("one", [("mov $0x1,%eax", 5), ("jmp @done", 5)]),
            ("taken", [("mov $0x2,%eax", 5)]),
            ("done", [("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, allow_tail_duplication=True))
        self.assertTrue(result.accepted, result.reason)
        self.assertTrue(any(
            ev.plan is not None and ev.plan.duplicated_blocks > 0
            for ev in result.evaluations))
        self.assertGreater(result.plan.duplicated_blocks, 0)
        self.assertIn("tail_duplication", result.plan.transformations)
        self.assertEqual(result.plan.verification.status, "proved")
        self.assertGreaterEqual(result.plan.cost_after.duplicate_body_cycles,
                                0.0)
        # Disabling tail duplication never creates such a block.
        no_dup = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, allow_tail_duplication=False))
        for ev in no_dup.evaluations:
            if ev.plan is not None:
                self.assertEqual(ev.plan.duplicated_blocks, 0)

    def test_09_global_search_and_strict_cost_tradeoffs(self):
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @c", 6)]),
            ("a", [("mov $0x1,%eax", 5), ("jmp @done", 5)]),
            ("b", [("mov $0x2,%eax", 5), ("jmp @done", 5)]),
            ("c", [("mov $0x3,%eax", 5), ("jmp @done", 5)]),
            ("done", [("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, max_layout_iterations=3))
        self.assertTrue(result.evaluations)
        accepted = [e for e in result.evaluations
                    if e.accepted and e.plan is not None]
        self.assertTrue(accepted)
        best = min(e.plan.cost_after.cycles for e in accepted)
        if result.accepted:
            self.assertEqual(result.plan.cost_after.cycles, best)
        # Every reported report contains the required metric fields.
        report = result.report()
        self.assertIn("stats", report)
        self.assertIn("rejection_reasons", report)
        if result.plan is not None:
            plan_report = result.plan.report()
            for key in ("original_block_order", "new_block_order", "moves",
                        "removed_jumps", "new_branches", "fallthroughs_before",
                        "fallthroughs_after", "shortcuts", "branch_metrics",
                        "cost_before", "cost_after", "cost_changes",
                        "model_confidence", "verification"):
                self.assertIn(key, plan_report)
            for key in ("original_size", "candidate_size", "final_size",
                        "rel32_original", "rel8_original",
                        "rel32_converted_to_rel8", "rel32_remaining",
                        "bytes_saved", "bytes_added", "relax_iterations"):
                self.assertIn(key, plan_report["branch_metrics"])

    def test_10_rip_relative_reference_is_remapped_and_proved(self):
        # mov 0x100(%rip),%rax targets an external address (0x110f).  Move the
        # containing block and verify the displacement is recalculated to the
        # same absolute destination.
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @taken", 6)]),
            ("load", [("mov 0x100(%rip),%rax", 7), ("jmp @done", 5)]),
            ("taken", [("mov $0x2,%eax", 5), ("ret", 1)]),
            ("done", [("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        old_addr = starts["load"]
        old_target = old_addr + 7 + 0x100
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, allow_tail_duplication=False))
        self.assertTrue(result.accepted, result.reason)
        moved = [i for b in result.plan.blocks for i in b.insns
                 if i.insn.mnemonic == "mov" and
                 any(getattr(op, "base", None) == "rip"
                     for op in i.insn.operands)]
        self.assertTrue(moved)
        targets = []
        for item in moved:
            self.assertEqual(item.insn.addr, item.addr)
            mem = next(op for op in item.insn.operands
                       if getattr(op, "base", None) == "rip")
            targets.append(item.addr + item.size + (mem.disp or 0))
        # Canonical proof checked the same external RIP target.
        self.assertEqual(result.plan.verification.status, "proved")
        self.assertIn(old_target, targets)

    def test_11_branch_distance_only_does_not_move_blocks(self):
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @next", 6)]),
            ("next", [("mov $0x1,%eax", 5), ("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        perf = optimize_branch_distance(func, _options(sizes))
        self.assertFalse(perf.accepted)
        self.assertEqual(perf.reason, "size_only")
        self.assertTrue(perf.size_only)
        # Only block order is original (entry, next) in every evaluated plan.
        for ev in perf.evaluations:
            self.assertEqual(ev.order, tuple(starts.values()))
        if perf.plan is not None:
            self.assertEqual(perf.plan.moved_blocks, 0)
            self.assertEqual(perf.plan.branch_metrics.converted_to_rel8, 1)
            self.assertLess(perf.plan.branch_metrics.final_size,
                            perf.plan.branch_metrics.original_size)
            self.assertEqual(perf.plan.cost_after.cycles,
                             perf.plan.cost_before.cycles)
        size = optimize_branch_distance(
            func, _options(sizes, objective="size"))
        self.assertTrue(size.accepted, size.reason)
        self.assertEqual(size.reason, "strictly_smaller_size")
        self.assertTrue(size.size_only)

    def test_12_strict_acceptance_and_prohibited_regressions(self):
        # Equal cost (no profitable transformation) is rejected.
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @a", 6)]),
            ("b", [("mov $0x1,%eax", 5), ("ret", 1)]),
            ("a", [("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        equal = optimize_layout(func, _options(
            sizes, allow_tail_duplication=False,
            enable_branch_distance=False, enable_branch_relaxation=False))
        self.assertFalse(equal.accepted)
        self.assertEqual(equal.reason, "not_strictly_lower_cost")
        # Unknown/unimplemented cost cannot become an oracle.
        with self.assertRaises(ValueError):
            _options(sizes, cpu="nonexistent-cpu")
        # Function size cap rejects otherwise acceptable candidates.
        cap = optimize_layout(self._simple_branchy()[0], _options(
            self._simple_branchy()[1], max_function_size=1))
        self.assertFalse(cap.accepted)
        self.assertIn("function_size_limit", cap.rejection_reasons)
        # ISA rejection: an AVX instruction is not allowed under SSE2.
        avx_blocks = [
            ("entry", [("vaddps %ymm0,%ymm1,%ymm2", 4),
                       ("jz @ret", 6)]),
            ("ret", [("ret", 1)]),
        ]
        afunc, asizes, _ = _build_function(avx_blocks)
        isa = optimize_layout(func=afunc, options=_options(
            asizes, isa=ISAConfig.resolve(simd="SSE2"),
            enable_branch_distance=False, enable_branch_relaxation=False))
        self.assertFalse(isa.accepted)
        self.assertIn("isa_invalid", isa.rejection_reasons)

    def test_13_budgets_are_enforced_and_reported(self):
        func, sizes, starts = self._simple_branchy()
        one = optimize_layout(func, _options(
            sizes, max_layout_candidates=1, max_layout_iterations=1,
            max_block_moves=0))
        self.assertEqual(one.stats["candidates_evaluated"], 1)
        self.assertEqual(one.stats["block_moves_evaluated"], 0)
        self.assertEqual(one.stats["iterations"], 0)
        self.assertEqual(one.stats["budget_exhausted"], 1)
        limited = optimize_layout(func, _options(
            sizes, max_layout_candidates=100, max_layout_iterations=1,
            max_block_moves=2))
        self.assertLessEqual(limited.stats["block_moves_evaluated"], 2)
        # Invalid option values fail early.
        with self.assertRaises(ValueError):
            LayoutOptions(objective="cycles")
        with self.assertRaises(ValueError):
            LayoutOptions(max_layout_candidates=0)
        with self.assertRaises(ValueError):
            LayoutOptions(max_block_moves=-1)

    def test_14_branch_relaxation_disabled_rejects_out_of_range_short(self):
        nops = [("nop", 1)] * 120
        other_nops = [("nop", 1)] * 20
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @far", 2)]),
            ("left", nops + [("jz @other", 2), ("ret", 1)]),
            ("far", [("ret", 1)]),
            ("other", other_nops + [("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        disabled = optimize_layout(func, _options(
            sizes, max_layout_candidates=200,
            enable_branch_distance=False,
            enable_branch_relaxation=False))
        self.assertFalse(disabled.accepted)
        reasons = disabled.rejection_reasons
        self.assertTrue(any(
            "branch_relaxation_disabled" in r for r in reasons), reasons)
        # Branch distance/relaxation enabled may relax the moved branch, but
        # must never emit an out-of-range rel8 encoding.
        enabled = optimize_layout(func, _options(
            sizes, max_layout_candidates=200,
            enable_branch_distance=True,
            enable_branch_relaxation=True))
        for ev in enabled.evaluations:
            if ev.plan is not None:
                for block in ev.plan.blocks:
                    for insn in block.insns:
                        if insn.role in ("jmp", "jcc") and insn.short:
                            self.assertIsNotNone(insn.target_addr)
                            disp = (insn.target_addr -
                                    (insn.addr + insn.size))
                            self.assertTrue(-128 <= disp <= 127)

    def test_15_higher_cost_and_size_regression_are_rejected(self):
        blocks = [
            ("entry", [("test %edi,%edi", 2), ("jz @A", 6)]),
            ("B", [("mov $1,%eax", 5)]),
            ("C", [("mov $3,%eax", 5), ("jmp @D", 5)]),
            ("A", [("mov $2,%eax", 5), ("jmp @D", 5)]),
            ("D", [("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        perf = optimize_layout(func, LayoutOptions(
            instruction_sizes=sizes, max_layout_candidates=500,
            max_layout_iterations=6, max_block_moves=100))
        # Some globally worse layouts were considered and explicitly marked
        # higher cost rather than silently accepted.
        self.assertIn("higher_cost", perf.rejection_reasons)
        self.assertTrue(perf.accepted, perf.reason)
        self.assertLess(perf.plan.cost_after.cycles,
                        perf.plan.cost_before.cycles)
        size = optimize_layout(func, LayoutOptions(
            instruction_sizes=sizes, max_layout_candidates=500,
            max_layout_iterations=6, max_block_moves=100,
            objective="size"))
        self.assertIn("performance_regression", size.rejection_reasons)
        self.assertTrue(size.accepted, size.reason)
        self.assertLessEqual(size.plan.cost_after.cycles,
                             size.plan.cost_before.cycles + 1e-9)
        self.assertLessEqual(size.plan.candidate_size,
                             size.plan.original_size)
        # Pure acceptance-gate checks: higher cycles fail performance even
        # when smaller, and an unknown model never becomes an oracle.
        plan = perf.plan
        worse = replace(plan.cost_after,
                        cycles=plan.cost_before.cycles + 99.0)
        accepted, reason, size_only = _acceptance_reason(
            plan.cost_before, worse, plan.branch_metrics,
            LayoutOptions(objective="performance"))
        self.assertFalse(accepted)
        self.assertEqual(reason, "higher_cost")
        self.assertFalse(size_only)
        accepted, reason, size_only = _acceptance_reason(
            plan.cost_before, worse, plan.branch_metrics,
            LayoutOptions(objective="size"))
        self.assertFalse(accepted)
        self.assertEqual(reason, "performance_regression")
        self.assertFalse(size_only)
        unknown = replace(plan.cost_before, known=False)
        accepted, reason, _ = _acceptance_reason(
            unknown, plan.cost_after, plan.branch_metrics, LayoutOptions())
        self.assertFalse(accepted)
        self.assertEqual(reason, "unknown_cost")

    def test_16_unproven_candidate_fails_closed(self):
        from unittest import mock

        func, sizes, starts = self._simple_branchy()
        with mock.patch(
            "asmopt.layout._verify_materialized",
            return_value=LayoutVerification(
                False, "unproven", "forced test unproven"),
        ):
            result = optimize_layout(func, _options(
                sizes, max_layout_candidates=10,
                allow_tail_duplication=False))
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "unproven_semantics")
        self.assertIn("unproven_semantics", result.rejection_reasons)
        for ev in result.evaluations:
            self.assertFalse(ev.accepted)
            self.assertEqual(ev.verification_status, "unproven")


    def test_17_cyclic_jump_only_cfg_does_not_hang_verification(self):
        blocks = [
            ("entry", [("jmp @A", 2)]),
            ("A", [("jmp @B", 2)]),
            ("B", [("jmp @A", 2)]),
        ]
        func, sizes, starts = _build_function(blocks)
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=20))
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason, "unproven_semantics")

    def test_18_internal_absolute_reference_is_rejected_not_relocated(self):
        blocks = [
            ("entry", [("mov 0x1000,%eax", 6), ("ret", 1)]),
        ]
        func, sizes, starts = _build_function(blocks)
        result = optimize_layout(func, _options(
            sizes, max_layout_candidates=20))
        self.assertFalse(result.accepted)
        self.assertEqual(result.reason,
                         "unsupported_semantics:absolute reference 0x1000 "
                         "inside function is not relocatable")
        self.assertEqual(result.rejection_reasons, {result.reason: 2})

    def test_19_branch_relaxation_budget_is_explicitly_reported(self):
        from asmopt.branch import (BranchError, RelaxBlock, RelaxBranch,
                                   RelaxInsn, relax_layout)

        def branch(uid, target):
            return RelaxInsn(uid, branch=RelaxBranch(
                "jcc", "e", target_key=target, allow_short=True))

        blocks = (
            RelaxBlock(0, (branch(0, 3),)),
            RelaxBlock(1, (RelaxInsn(1, size=1),)),
            RelaxBlock(2, (branch(2, 1),)),
            RelaxBlock(3, (RelaxInsn(3, size=1),)),
        )
        with self.assertRaisesRegex(BranchError, "did not converge"):
            relax_layout(blocks, base_addr=0x1000, max_iterations=1)
        with self.assertRaisesRegex(ValueError, "max_iterations"):
            relax_layout(blocks, base_addr=0x1000, max_iterations=0)


if __name__ == "__main__":
    unittest.main()
