"""End-to-end tests for the enumerative x86-64 synthesis engine.

Each accepted rewrite must pass the same three independent gates:
ISA permission, formal bit-vector equivalence, and strict cost improvement.
"""
import unittest

from asmopt.cfg import build_functions
from asmopt.isa import ISAConfig
from asmopt.parse import Mem, Reg, Target, parse_line, render
from asmopt.synth import SynthesisOptions, synthesize_function


def function(*lines: str):
    text = ["0000000000001000 <t>:"] + [
        f"    {0x1000 + i * 4:x}:\t{line}" for i, line in enumerate(lines)
    ]
    return build_functions([parse_line(line) for line in text])["t"]


def text(result):
    return [render(insn)
            for block in result.function.blocks
            for insn in block.insns]


def options(**kwargs):
    kwargs.setdefault("isa", ISAConfig.from_simd("SSE2"))
    return SynthesisOptions(**kwargs)


def run(*lines, **kwargs):
    return synthesize_function(function(*lines), options=kwargs.pop("options",
                                                                      None)
                               or options(**kwargs))


def has_control(candidates):
    for candidate in candidates:
        for insn in candidate.candidate:
            if insn.mnemonic.startswith("j") or any(
                    isinstance(op, Target) for op in insn.operands):
                return True
    return False


class TestScalarSynthesis(unittest.TestCase):
    def test_mov_plus_add_becomes_lea_when_flags_are_dead(self):
        result = run("mov %rax,%rcx", "add %rdx,%rcx", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["lea (%rax,%rdx,1),%rcx", "ret"])
        self.assertNotIn("not_equivalent", result.rejection_reasons)
        self.assertEqual(result.accepted[0].rule, "mov_add_to_lea")
        self.assertTrue(result.modeled_cycle_saving > 0)

    def test_live_branch_flags_reject_the_flag_clearing_candidate(self):
        result = run("mov %rax,%rcx", "add %rdx,%rcx", "jne 1018", "ret")
        self.assertEqual(text(result),
                         ["mov %rax,%rcx", "add %rdx,%rcx", "jne 1018",
                          "ret"])
        self.assertEqual(len(result.accepted), 0)
        self.assertIn("mov_add_to_lea",
                      {e.rule for e in result.evaluations})
        self.assertTrue(all(e.rejection_reason for e in result.evaluations))

    def test_two_immediate_adds_combine(self):
        result = run("add $0x1,%rax", "add $0x2,%rax", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["add $0x3,%rax", "ret"])

    def test_two_immediate_subs_combine(self):
        result = run("sub $0x1,%rax", "sub $0x2,%rax", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["sub $0x3,%rax", "ret"])

    def test_shift_immediates_combine(self):
        result = run("shl $0x1,%rax", "shl $0x2,%rax", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["shl $3,%rax", "ret"])

    def test_imul_power_chain_becomes_lea(self):
        result = run("imul $0x5,%rax,%rbx", "add %rcx,%rdx", "ret",
                     min_window=2, max_window=2)
        self.assertIn("lea (%rax,%rax,4),%rbx", text(result)[0])
        self.assertTrue(any(e.rule == "imul_to_lea"
                            for e in result.evaluations))

    def test_larger_windows_apply_a_fixed_point(self):
        result = run("add $0x1,%rax", "add $0x2,%rax", "add $0x3,%rax",
                     "ret", max_window=5)
        self.assertEqual(text(result), ["add $0x6,%rax", "ret"])
        self.assertEqual(len(result.accepted), 2)
        self.assertEqual(result.stats["candidates_accepted"], 2)

    def test_dead_instruction_can_be_dropped(self):
        result = run("mov %rax,%rdi", "mov %rcx,%rdx", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["mov %rcx,%rdx", "ret"])

    def test_stack_pointer_roundtrip_pair_is_cancelled(self):
        # The _fini pattern from the real binaries: sub/add of the same
        # immediate restores %rsp, so both instructions disappear (2 -> 0).
        result = run("sub $0x8,%rsp", "add $0x8,%rsp", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["ret"])
        self.assertEqual(result.accepted[0].rule, "arith_pair_cancel")

    def test_endbr_landing_pads_are_never_erased(self):
        # endbr64 has no architectural writes, but it is the IBT landing
        # pad for indirect entries and must survive the roundtrip cancel.
        result = run("endbr64", "sub $0x8,%rsp", "add $0x8,%rsp", "ret")
        self.assertEqual(text(result), ["endbr64", "ret"])
        self.assertEqual([a.rule for a in result.accepted],
                         ["arith_pair_cancel"])

    def test_pair_cancellation_respects_live_flags(self):
        result = run("sub $0x8,%rsp", "add $0x8,%rsp", "jne 1018", "ret")
        self.assertEqual(text(result),
                         ["sub $0x8,%rsp", "add $0x8,%rsp", "jne 1018",
                          "ret"])
        self.assertEqual(len(result.accepted), 0)

    def test_lea_chain_collapses_when_temp_is_dead(self):
        result = run("lea 0x8(%rdi),%rsi", "lea 0x10(%rsi),%rcx", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["lea 0x18(%rdi),%rcx", "ret"])
        self.assertEqual(result.accepted[0].rule, "lea_lea_chain")

    def test_lea_chain_keeps_live_temps(self):
        # %rax is a return register: the temporary is live, so the chain
        # may not collapse (and neither lea can be dropped either).
        result = run("lea 0x8(%rdi),%rax", "lea 0x10(%rax),%rcx",
                     "mov %rcx,%rdx", "ret")
        self.assertEqual(text(result),
                         ["lea 0x8(%rdi),%rax", "lea 0x10(%rax),%rcx",
                          "mov %rcx,%rdx", "ret"])
        self.assertEqual(len(result.accepted), 0)

    def test_load_folding_keeps_the_memory_observation_trace(self):
        result = run("mov (%rax),%rsi", "add %rsi,%rdi", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["add (%rax),%rdi", "ret"])
        load_event = result.accepted[0]
        self.assertEqual([render(i) for i in load_event.original],
                         ["mov (%rax),%rsi", "add %rsi,%rdi"])


class TestSIMDAndISASynthesis(unittest.TestCase):
    def test_sse_move_and_binop_folds_to_vex_when_avx_is_allowed(self):
        result = run("movaps %xmm0,%xmm1", "addps %xmm2,%xmm1",
                     "movdqa %xmm1,(%rax)", "ret",
                     isa=ISAConfig.from_simd("AVX"))
        self.assertEqual(text(result),
                         ["vaddps %xmm2,%xmm0,%xmm1",
                          "movdqa %xmm1,(%rax)", "ret"])
        self.assertEqual(result.evaluations[0].isa_result, "allowed")

    def test_avx_candidate_is_rejected_on_an_sse2_target(self):
        result = run("movaps %xmm0,%xmm1", "addps %xmm2,%xmm1",
                     "movdqa %xmm1,(%rax)", "ret",
                     isa=ISAConfig.from_simd("SSE2"))
        self.assertEqual(len(result.accepted), 0)
        self.assertIn("isa_missing", result.rejection_reasons)
        self.assertTrue(any("isa_missing:avx" in e.rejection_reason
                            for e in result.evaluations))

    def test_vex_upper_zeroing_is_checked_against_live_ymm_bits(self):
        result = run("movaps %xmm0,%xmm1", "addps %xmm2,%xmm1",
                     "movdqa %ymm1,(%rax)", "ret",
                     isa=ISAConfig.from_simd("AVX"))
        self.assertEqual(text(result),
                         ["movaps %xmm0,%xmm1", "addps %xmm2,%xmm1",
                          "movdqa %ymm1,(%rax)", "ret"])
        self.assertIn("not_equivalent", result.rejection_reasons)

    def test_legacy_aes_fold_needs_vaes_not_only_aes(self):
        legacy_only = ISAConfig.resolve(simd="AVX2", features=("AES",))
        result = run("movdqa %xmm0,%xmm1", "aesenc %xmm2,%xmm1",
                     "movdqa %xmm1,(%rax)", "ret", isa=legacy_only)
        self.assertEqual(len(result.accepted), 0)
        self.assertTrue(any("isa_missing:vaes" in e.rejection_reason
                            for e in result.evaluations))

    def test_aes_fold_is_allowed_when_vaes_is_explicitly_enabled(self):
        cfg = ISAConfig.resolve(simd="AVX2", features=("AES", "VAES"))
        result = run("movdqa %xmm0,%xmm1", "aesenc %xmm2,%xmm1",
                     "movdqa %xmm1,(%rax)", "ret", isa=cfg)
        self.assertEqual(text(result),
                         ["vaesenc %xmm2,%xmm0,%xmm1",
                          "movdqa %xmm1,(%rax)", "ret"])
        self.assertTrue(any(e.rule == "vector_move_fold_aes"
                            for e in result.evaluations if e.accepted))

    def test_fma_contraction_is_proposed_but_strictly_rejected(self):
        cfg = ISAConfig.resolve(simd="AVX2", features=("FMA",))
        result = run("vmulps %xmm1,%xmm0,%xmm2", "vaddps %xmm3,%xmm2,%xmm2",
                     "vmovaps %xmm2,(%rax)", "ret", isa=cfg)
        self.assertEqual(text(result),
                         ["vmulps %xmm1,%xmm0,%xmm2",
                          "vaddps %xmm3,%xmm2,%xmm2",
                          "vmovaps %xmm2,(%rax)", "ret"])
        self.assertEqual(len(result.accepted), 0)
        self.assertIn("not_equivalent", result.rejection_reasons)

    def test_avx512_ternlog_requires_explicit_avx512_subsets(self):
        avx2 = ISAConfig.from_simd("AVX2")
        rejected = run("vpand %ymm1,%ymm0,%ymm0", "vpxor %ymm2,%ymm0,%ymm0",
                       "vmovaps %ymm0,(%rax)", "ret", isa=avx2)
        self.assertTrue(any(e.rejection_reason.startswith("isa_missing:avx512")
                            for e in rejected.evaluations))

        cfg = ISAConfig.resolve(simd="AVX2",
                                features=("AVX512F", "AVX512VL"))
        accepted = run("vpand %ymm1,%ymm0,%ymm0", "vpxor %ymm2,%ymm0,%ymm0",
                       "vmovaps %ymm0,(%rax)", "ret", isa=cfg)
        self.assertEqual(
            text(accepted),
            ["vpternlogd $0x6a,%ymm2,%ymm1,%ymm0",
             "vmovaps %ymm0,(%rax)", "ret"])
        self.assertTrue(accepted.accepted[0].verification.equivalent)


    def test_call_argument_registers_are_never_dead(self):
        # Regression: `mov %rax,%rdi` looks dead to operand-only liveness
        # across a call, but the callee reads rdi/rsi as arguments.
        result = run("mov %rax,%rdi", "mov $5,%esi", "callq 1030", "ret")
        self.assertEqual(text(result),
                         ["mov %rax,%rdi", "mov $5,%esi", "callq 1030",
                          "ret"])
        self.assertEqual(len(result.accepted), 0)

    def test_call_clobbers_every_caller_saved_register(self):
        result = run("mov %rax,%r10", "mov %rbx,%r11", "callq 1030", "ret")
        self.assertEqual(text(result),
                         ["mov %rax,%r10", "mov %rbx,%r11", "callq 1030",
                          "ret"])
        self.assertEqual(len(result.accepted), 0)


class TestSafetyGates(unittest.TestCase):
    def test_call_control_flow_windows_are_never_replaced(self):
        result = run("add %rax,%rbx", "callq 1030", "add $0x1,%rbx", "ret")
        self.assertEqual(text(result),
                         ["add %rax,%rbx", "callq 1030", "add $0x1,%rbx",
                          "ret"])
        self.assertGreater(result.stats["windows_skipped_control"], 0)
        self.assertFalse(has_control(result.evaluations))

    def test_search_budget_stops_after_requested_evaluations(self):
        result = run("add $0x1,%rax", "add $0x2,%rax", "add $0x3,%rax",
                     "ret", max_candidates=1)
        self.assertEqual(result.stats["candidates_evaluated"], 1)
        self.assertEqual(result.stats["budget_exhausted"], 1)

    def test_duplicate_textual_candidates_are_counted_once_evaluated(self):
        result = run("nop", "nop", "add $0x1,%rax", "ret",
                     min_window=2, max_window=2)
        self.assertEqual(text(result), ["add $0x1,%rax", "ret"])
        self.assertGreaterEqual(result.stats["duplicate_candidates"], 1)
        self.assertLessEqual(result.stats["candidates_unique"],
                             result.stats["candidates_generated"])

    def test_unknown_microarchitecture_is_rejected(self):
        with self.assertRaises(ValueError):
            SynthesisOptions(cpu="not-a-real-cpu")

    def test_window_limits_are_enforced(self):
        with self.assertRaises(ValueError):
            SynthesisOptions(min_window=1)
        with self.assertRaises(ValueError):
            SynthesisOptions(max_window=6)
        with self.assertRaises(ValueError):
            SynthesisOptions(min_window=4, max_window=3)

    def test_pareto_record_includes_formal_and_isa_results(self):
        result = run("mov %rax,%rcx", "add %rdx,%rcx", "ret",
                     min_window=2, max_window=2)
        record = result.report()["pareto"][0]
        self.assertEqual(record["formal_result"], "proved")
        self.assertEqual(record["isa_result"], "allowed")
        self.assertEqual(record["rejection_reason"], "")
        self.assertTrue(record["accepted"])
        self.assertLess(record["after"]["cycles"], record["before"]["cycles"])

    def test_report_separates_candidate_generation_from_acceptance(self):
        result = run("mov %rax,%rcx", "add %rdx,%rcx", "ret",
                     min_window=2, max_window=2)
        stats = result.report()["stats"]
        self.assertGreaterEqual(stats["windows_explored"], 1)
        self.assertGreaterEqual(stats["candidates_generated"], 1)
        self.assertGreaterEqual(stats["candidates_evaluated"], 1)
        self.assertEqual(stats["candidates_accepted"], 1)



class TestEncodableCandidates(unittest.TestCase):
    def test_unary_vector_move_fold_never_emits_three_operand_vex_unary(self):
        result = run("movaps %xmm0,%xmm1", "sqrtps %xmm2,%xmm1",
                     "movdqa %xmm1,(%rax)", "ret",
                     isa=ISAConfig.from_simd("AVX"))
        for ev in result.evaluations:
            for insn in ev.candidate:
                if "sqrt" in insn.mnemonic:
                    self.assertLessEqual(
                        len(insn.operands), 2,
                        f"invalid unary candidate {render(insn)}")

    def test_lea_generation_skips_rsp_index_and_wide_displacements(self):
        cases = (
            ("imul $0x5,%rsp,%rbx",),
            ("mov %rax,%rcx", "add %rsp,%rcx", "ret"),
            ("mov $0x80000000,%eax", "add $0x80000000,%eax", "ret"),
        )
        for lines in cases:
            with self.subTest(lines=lines):
                result = run(*lines, min_window=2, max_window=2)
                for ev in result.evaluations:
                    for insn in ev.candidate:
                        if not insn.mnemonic.startswith("lea"):
                            continue
                        mem = insn.operands[0]
                        self.assertNotEqual(getattr(mem, "index", None), "rsp")
                        disp = getattr(mem, "disp", None)
                        if disp is not None:
                            self.assertTrue(
                                -(1 << 31) <= disp <= (1 << 31) - 1,
                                f"unencodable disp {disp}")

if __name__ == "__main__":
    unittest.main()
