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


class TestMxcsrSoundness(unittest.TestCase):
    def test_fp_instruction_deletion_is_rejected_with_dead_destination(self):
        empty = LiveSet(frozenset(), frozenset())
        for text in (
            "divsd %xmm1,%xmm0", "divss %xmm1,%xmm0",
            "divps %xmm1,%xmm0", "sqrtps %xmm1,%xmm0",
            "vdivss %xmm1,%xmm2,%xmm0", "vdivps %xmm1,%xmm2,%xmm0",
        ):
            with self.subTest(text=text):
                r = verify_window(seq(text), seq("nop"), empty)
                self.assertFalse(r.equivalent, f"{text} deletion proved")

    def test_fp_substitution_is_rejected_even_when_results_are_dead(self):
        empty = LiveSet(frozenset(), frozenset())
        r = verify_window(seq("divsd %xmm1,%xmm0"),
                          seq("mulsd %xmm1,%xmm0"), empty)
        self.assertFalse(r.equivalent)

    def test_identical_fp_operation_still_proves(self):
        a = seq("divsd %xmm1,%xmm0")
        r = verify_window(a, a, live("xmm0"))
        self.assertTrue(r.equivalent, r)

    def test_fp_reordering_is_rejected_via_mxcsr_state(self):
        a = seq("divsd %xmm1,%xmm0", "addsd %xmm3,%xmm2")
        b = seq("addsd %xmm3,%xmm2", "divsd %xmm1,%xmm0")
        r = verify_window(a, b, LiveSet(frozenset(), frozenset()))
        self.assertFalse(r.equivalent)

    def test_masked_fp_uses_mask_state_in_mxcsr_update(self):
        a = seq("vaddps %zmm1,%zmm2,%zmm0{%k1}")
        b = seq("vaddps %zmm1,%zmm2,%zmm0{%k2}")
        r = verify_window(a, b, LiveSet(frozenset(), frozenset()))
        self.assertFalse(r.equivalent)

    def test_semantic_signature_observes_fp_mxcsr_effect(self):
        empty = LiveSet(frozenset(), frozenset())
        sig_div = semantic_signature(seq("divsd %xmm1,%xmm0"), empty)
        sig_nop = semantic_signature(seq("nop"), empty)
        self.assertIsNotNone(sig_div)
        self.assertIsNotNone(sig_nop)
        self.assertNotEqual(sig_div, sig_nop)


class TestShiftCarryUndefined(unittest.TestCase):
    def setUp(self):
        self.cf = LiveSet(frozenset(), frozenset({"cf"}))

    def test_oversized_shl_does_not_prove_against_rotate(self):
        self.assertFalse(verify_window(
            seq("shl $8,%al"), seq("ror $1,%al"), self.cf).equivalent)

    def test_oversized_shl_does_not_prove_against_nop(self):
        self.assertFalse(verify_window(
            seq("shl $9,%al"), seq("nop"), self.cf).equivalent)

    def test_oversized_shr_does_not_prove_against_zeroing(self):
        self.assertFalse(verify_window(
            seq("shr $9,%al"), seq("xor %eax,%eax"), self.cf).equivalent)

    def test_oversized_shr_by_exact_width_is_undefined_cf(self):
        self.assertFalse(verify_window(
            seq("shr $8,%al"), seq("xor %eax,%eax"), self.cf).equivalent)

    def test_defined_shift_below_width_still_proves(self):
        a = seq("shl $7,%al")
        self.assertTrue(verify_window(a, a, self.cf).equivalent)

    def test_oversized_sar_still_uses_sign_bit(self):
        a = seq("sar $9,%al")
        b = seq("sar $8,%al")
        self.assertTrue(verify_window(
            a, b, LiveSet(frozenset({RegSlice("rax", 0, 7)}),
                          frozenset({"cf"}))).equivalent)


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


class TestLayoutGotAndEncoding(unittest.TestCase):
    def _got_branchy(self):
        return build_block_function([
            ("entry", [("call *0x100(%rip)", 6), ("test %edi,%edi", 2),
                       ("jz @right", 6)]),
            ("left", [("mov $1,%eax", 5), ("jmp @done", 5)]),
            ("right", [("mov $2,%eax", 5), ("ret", 1)]),
            ("done", [("ret", 1)]),
        ])

    def test_layout_accepts_rip_got_call_like_rewrite(self):
        func, sizes, _starts = self._got_branchy()
        result = optimize_layout(func, LayoutOptions(
            instruction_sizes=sizes, max_layout_candidates=100,
            allow_tail_duplication=False))
        self.assertTrue(result.accepted, result.reason)
        self.assertNotIn("indirect", result.reason)
        calls = [i for b in result.plan.blocks for i in b.insns
                 if i.insn.mnemonic == "call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(render(calls[0].insn), "call *0x100(%rip)")

    def test_layout_still_rejects_register_indirect_call_and_rip_jump(self):
        for text in ("call *%rax", "jmp *0x100(%rip)"):
            with self.subTest(text=text):
                func, sizes, _ = build_block_function([
                    ("entry", [(text, 2), ("ret", 1)]),
                ])
                result = optimize_layout(func, LayoutOptions(
                    instruction_sizes=sizes, max_layout_candidates=10))
                self.assertFalse(result.accepted)
                self.assertIn("indirect", result.reason)

    def test_candidate_scoring_defers_rip_reencoding_to_selected_plan(self):
        rip_count = 20
        body = [(f"mov 0x{0x2000 + i * 8:x}(%rip),%eax", 6)
                for i in range(rip_count)]
        func, sizes, _ = build_block_function([
            ("entry", [("test %edi,%edi", 2), ("jz @right", 6)] + body),
            ("left", [("mov $1,%eax", 5), ("jmp @done", 5)]),
            ("right", [("mov $2,%eax", 5), ("ret", 1)]),
            ("done", [("ret", 1)]),
        ])
        raw = {addr: b"\x90" * size for addr, size in sizes.items()}
        calls = []

        def fake_assemble(insn):
            calls.append(render(insn))
            # Re-encoding happens after layout assigns final addresses, so
            # key size off the mnemonic/operand form rather than old addr.
            return b"\x90" * 6

        with mock.patch("asmopt.layout.assemble_instruction",
                        side_effect=fake_assemble):
            result = optimize_layout(func, LayoutOptions(
                instruction_sizes=sizes, original_bytes=raw,
                max_layout_candidates=8, max_layout_iterations=1,
                max_block_moves=0, allow_tail_duplication=False))
        self.assertTrue(result.accepted, result.reason)
        self.assertLessEqual(len(calls), rip_count)
        self.assertEqual(result.plan.encoded_bytes(),
                         b"".join(i.raw for b in result.plan.blocks
                                  for i in b.insns))


class TestBenchmarkWorkflow(unittest.TestCase):
    def _workspace(self):
        td = tempfile.TemporaryDirectory()
        root = Path(td.name)
        bench = root / "bench"
        bench.mkdir()
        shutil.copy2(DEFS / "bench" / "fib_mpz_1s.sh",
                     bench / "fib_mpz_1s.sh")
        (bench / "fib_mpz_1s.c").write_text("int main(void){return 0;}\n")
        fakebin = root / "fakebin"
        fakebin.mkdir()
        log = root / "nix.log"
        fake = fakebin / "nix-shell"
        fake.write_text(f"""#!/usr/bin/env bash
set -euo pipefail
echo invoked >> '{log}'
if [ "${{FAKE_NIX_FAIL:-0}}" = 1 ]; then exit 1; fi
run=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run) shift; run="$1" ;;
  esac
  shift || true
done
out=$(printf '%s\\n' "$run" | sed -n "s/.*-o '\\([^']*\\)'.*/\\1/p")
cat > "$out" <<'EOF'
#!/bin/sh
echo "RUN $*"
exit ${{FAKE_RUN_EXIT:-0}}
EOF
chmod +x "$out"
""")
        fake.chmod(0o755)
        env = dict(os.environ)
        env["PATH"] = str(fakebin) + os.pathsep + env.get("PATH", "")
        env["FAKE_LOG"] = str(log)
        return td, root, log, env

    def test_build_only_builds_without_running_and_passes_binary_args(self):
        td, root, log, env = self._workspace()
        try:
            script = root / "bench" / "fib_mpz_1s.sh"
            rc = subprocess.run(["bash", str(script), "--build-only"],
                                env=env, capture_output=True, text=True)
            self.assertEqual(rc.returncode, 0, rc.stderr)
            self.assertNotIn("RUN ", rc.stdout)
            binary = root / "build" / "fib_mpz_1s"
            self.assertTrue(binary.exists())
            self.assertEqual(log.read_text().count("invoked"), 1)
            rc2 = subprocess.run(
                ["bash", str(script), "--index", "5", "--seconds", "0.5",
                 "--samples", "1"], env=env, capture_output=True, text=True)
            self.assertEqual(rc2.returncode, 0, rc2.stderr)
            self.assertIn("RUN --index 5 --seconds 0.5 --samples 1",
                          rc2.stdout)
        finally:
            td.cleanup()

    def test_fresh_stamp_skips_rebuild(self):
        td, root, log, env = self._workspace()
        try:
            script = root / "bench" / "fib_mpz_1s.sh"
            first = subprocess.run(["bash", str(script), "--build-only"],
                                   env=env, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            before = log.read_text().count("invoked")
            env2 = dict(env, FAKE_NIX_FAIL="1")
            second = subprocess.run(["bash", str(script), "--samples", "1"],
                                    env=env2, capture_output=True, text=True)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertIn("RUN --samples 1", second.stdout)
            self.assertEqual(log.read_text().count("invoked"), before)
        finally:
            td.cleanup()

    def test_changed_source_rebuilds_even_with_old_mtime(self):
        td, root, log, env = self._workspace()
        try:
            script = root / "bench" / "fib_mpz_1s.sh"
            first = subprocess.run(["bash", str(script), "--build-only"],
                                   env=env, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            src = root / "bench" / "fib_mpz_1s.c"
            src.write_text("int main(void){return 1;}\n")
            os.utime(src, (1_000_000_000, 1_000_000_000))
            before = log.read_text().count("invoked")
            second = subprocess.run(["bash", str(script), "--samples", "1"],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(log.read_text().count("invoked"), before + 1)
            self.assertIn("RUN --samples 1", second.stdout)
        finally:
            td.cleanup()

    def test_stale_binary_is_not_run_when_rebuild_fails(self):
        td, root, log, env = self._workspace()
        try:
            script = root / "bench" / "fib_mpz_1s.sh"
            first = subprocess.run(["bash", str(script), "--build-only"],
                                   env=env, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            src = root / "bench" / "fib_mpz_1s.c"
            src.write_text("int main(void){return 2;}\n")
            env2 = dict(env, FAKE_NIX_FAIL="1")
            second = subprocess.run(["bash", str(script), "--samples", "1"],
                                    env=env2, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertNotIn("RUN ", second.stdout)
        finally:
            td.cleanup()


if __name__ == "__main__":
    unittest.main()
