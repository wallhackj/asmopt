"""Cost model tests: dependencies, overlap, strict acceptance, unknown data."""
from dataclasses import replace
import unittest

from asmopt.cost import (CostEstimate, InsnCost, _cost_key,
                         _instruction_cost, _lookup_keys, estimate,
                         estimate_text, get_microarchitecture)
from asmopt.parse import Insn, parse_line


def I(text: str) -> Insn:
    return parse_line(f"  1000:\t{text}")


class TestDependencyAndOverlap(unittest.TestCase):
    def test_independent_adds_have_shorter_critical_path_than_dependent_chain(self):
        indep = estimate([I("add %rax,%rbx"), I("add %rcx,%rdx")])
        dep = estimate([I("add %rax,%rbx"), I("add %rbx,%rdx")])
        self.assertLess(indep.critical_path, dep.critical_path)

    def test_throughput_bound_uses_uops_and_ports_not_latency_sum(self):
        # Four independent adds issue on Zen 1's four ALU pipes; the
        # order-preserving front-end schedule dominates at 1.75 cycles, far
        # below a naive 4-cycle latency sum.
        four = estimate([I("add %rax,%rbx"), I("add %rax,%rcx"),
                         I("add %rax,%rdx"), I("add %rax,%rsi")])
        self.assertLessEqual(four.cycles, 2.0)
        self.assertLess(four.cycles, 4.0)

    def test_folded_memory_operand_pays_load_latency_and_agu(self):
        reg = estimate([I("add %rcx,%rbx")])
        mem = estimate([I("add (%rcx),%rbx")])
        self.assertGreaterEqual(mem.critical_path, 4.0)
        self.assertGreater(mem.uops, reg.uops)


class TestStrictAcceptance(unittest.TestCase):
    def test_equal_cost_is_never_better(self):
        a = CostEstimate(4.0, 4.0, 1.0, 1.0, 2.0, 4, 2, 0, True)
        b = CostEstimate(4.0, 4.0, 1.0, 1.0, 2.0, 4, 2, 0, True)
        self.assertFalse(a.strictly_better_than(b))

    def test_strictly_lower_cost_is_better(self):
        a = CostEstimate(3.9, 3.9, 1.0, 1.0, 2.0, 4, 2, 0, True)
        b = CostEstimate(4.0, 4.0, 1.0, 1.0, 2.0, 4, 2, 0, True)
        self.assertTrue(a.strictly_better_than(b))

    def test_mov_add_to_lea_has_strictly_lower_modeled_cost(self):
        before = estimate([I("mov %rax,%rcx"), I("add %rdx,%rcx")])
        after = estimate([I("lea (%rax,%rdx,1),%rcx")])
        self.assertTrue(after.strictly_better_than(before))

    def test_unknown_performance_data_cannot_win(self):
        unknown = estimate([I("frobnicate %rax,%rbx")])
        known = estimate([I("add %rax,%rbx")])
        self.assertFalse(unknown.known)
        self.assertFalse(known.strictly_better_than(unknown))
        self.assertFalse(unknown.strictly_better_than(known))
        self.assertIn("frobnicate", unknown.unknown[0])

    def test_uncertain_row_is_not_claimed_as_improvement(self):
        # div/idiv width-dependent rows are deliberately marked uncertain.
        before = estimate([I("div %rcx")])
        after = estimate([I("nop")])
        self.assertFalse(before.known)
        self.assertFalse(after.strictly_better_than(before))


class TestProfiles(unittest.TestCase):
    def test_cpu_profiles_are_selectable_and_keep_isa_separate(self):
        zen = get_microarchitecture("znver1")
        sky = get_microarchitecture("skylake")
        self.assertEqual(zen.name, "znver1")
        self.assertEqual(sky.name, "skylake")
        self.assertTrue(zen.provenance)
        # Performance profiles do not silently mean ISA permission.
        self.assertNotIn("simd", zen.__dataclass_fields__)

    def test_unknown_cpu_is_an_error(self):
        with self.assertRaises(ValueError):
            get_microarchitecture("mystery-cpu")

    def test_avx2_integer_vector_is_known(self):
        e = estimate([I("vpxor %ymm0,%ymm0,%ymm0")])
        self.assertTrue(e.known)
        self.assertEqual(e.branch_count, 0)

    def test_profile_declares_hardware_features_without_silent_fallback(self):
        zen = get_microarchitecture("znver1")
        self.assertIsNotNone(zen.hardware_features)
        self.assertTrue({"avx2", "fma", "aes", "pclmul"}
                        <= zen.hardware_features)

    def test_directional_memory_rows_win_over_generic_mem_row(self):
        load = I("mov (%rax),%rbx")
        store = I("mov %rbx,(%rax)")
        self.assertEqual(_lookup_keys(load)[0], "mem:load")
        self.assertEqual(_lookup_keys(store)[0], "mem:store")
        zen = get_microarchitecture("zen1")
        load_row = _instruction_cost(zen, load)
        store_row = _instruction_cost(zen, store)
        self.assertEqual(load_row.latency, 4.0)
        self.assertEqual(store_row.latency, 1.0)
        self.assertNotEqual(load_row, store_row)

    def test_cpu_specific_rows_match_full_key_and_width_fallback(self):
        zen = get_microarchitecture("zen1")
        exact_row = InsnCost(7.0, 2.0, 3.0, (("alu", 1),), 4,
                             True, "special exact")
        wide_row = InsnCost(9.0, 3.0, 4.0, (("fp", 1),), 5,
                            True, "special width fallback")
        scalar = I("add %rax,%rbx")
        vector = I("vaddps %ymm0,%ymm1,%ymm2")
        custom = replace(zen, special={
            _cost_key(scalar): exact_row,
            ("vaddps", None, "vex"): wide_row,
        })
        self.assertEqual(custom.lookup(scalar), exact_row)
        self.assertEqual(custom.lookup(vector), wide_row)


if __name__ == "__main__":
    unittest.main()
