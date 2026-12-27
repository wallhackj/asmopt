"""ELF layout rewrite safety, metadata, and CLI integration tests.

These tests compile small static/shared fixtures and verify that an accepted
CBLO plan can only be written into a separate copy after re-disassembly,
metadata, relocation, pointer and external-reference checks.  The original
file must remain byte-for-byte untouched.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shutil import which

from asmopt.analyze import load_functions
from asmopt.layout import LayoutOptions, optimize_layout
from asmopt.rewrite import binary_layout_context, rewrite_layout_function

ROOT = Path(__file__).resolve().parents[1]


def _tools() -> bool:
    return all(which(t) for t in ("gcc", "as", "objdump", "objcopy"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


ACCEPTED_ASM = """\
.text
.globl win
.type win,@function
win:
    test %rdi,%rdi
    jz .Lzero
    mov $1,%eax
    jmp .Ldone
.Lzero:
    mov $2,%eax
.Ldone:
    ret

.globl _start
_start:
    xor %edi,%edi
    call win
    cmp $2,%eax
    jne .Lfail
    mov $1,%edi
    call win
    cmp $1,%eax
    jne .Lfail
    xor %edi,%edi
    jmp .Lexit
.Lfail:
    mov $1,%edi
.Lexit:
    mov $60,%rax
    syscall
"""


@unittest.skipUnless(_tools(), "gcc/as/objdump/objcopy are unavailable")
class TestLayoutRewrite(unittest.TestCase):
    def build(self, tmp: Path, asm: str, *, name: str = "a",
              shared: bool = False) -> Path:
        src = tmp / f"{name}.s"
        binary = tmp / name
        src.write_text(asm)
        if shared:
            cmd = ["gcc", "-shared", "-nostdlib", "-fPIC",
                   "-Wl,--emit-relocs", str(src), "-o", str(binary)]
        else:
            cmd = ["gcc", "-nostdlib", "-static", "-no-pie",
                   str(src), "-o", str(binary)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return binary

    def layout(self, source: Path, symbol: str = "win", **kwargs):
        func = load_functions(source)[symbol]
        sizes, raw = binary_layout_context(source, func)
        options = LayoutOptions(
            instruction_sizes=sizes, original_bytes=raw,
            max_layout_candidates=200, **kwargs)
        return optimize_layout(func, options)

    def test_accepted_rewrite_preserves_source_metadata_and_behavior(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build(tmp, ACCEPTED_ASM)
            original_data = original.read_bytes()
            original_hash = _sha(original)
            result = self.layout(original)
            self.assertTrue(result.accepted, result.reason)
            plan = result.plan
            self.assertIsNotNone(plan)
            self.assertGreater(plan.removed_jumps, 0)
            self.assertGreaterEqual(plan.duplicated_blocks, 0)

            dst = tmp / "a.opt"
            report = rewrite_layout_function(original, dst, result)
            self.assertTrue(report.accepted, report.reason)
            self.assertEqual(report.reason, "layout_rewritten")
            self.assertEqual(_sha(original), original_hash)
            self.assertEqual(original.read_bytes(), original_data)
            self.assertTrue(dst.exists())
            self.assertEqual(report.original_size, plan.original_size)
            self.assertEqual(report.candidate_size, plan.candidate_size)
            self.assertEqual(report.padding_bytes,
                             report.original_size - report.candidate_size)
            self.assertGreater(report.padding_bytes, 0)
            self.assertTrue(report.patched_bytes.endswith(
                b"\x90" * report.padding_bytes))
            for marker in (
                "elf_metadata_preserved",
                "outside_span_unchanged",
                "reparsed_instruction_boundaries_match",
                "reparsed_cfg_destinations_valid",
                "original_file_unmodified",
                "separate_destination_written",
            ):
                self.assertIn(marker, report.validation)
            # Bytes outside the rewritten span are identical.
            old = original.read_bytes()
            new = dst.read_bytes()
            self.assertEqual(len(old), len(new))
            off = report.file_offset
            span = report.original_size
            self.assertEqual(old[:off], new[:off])
            self.assertEqual(old[off + span:], new[off + span:])
            # The rewritten copy runs and preserves both branch outcomes.
            dst.chmod(dst.stat().st_mode | 0o111)
            run = subprocess.run([str(dst)], capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            dump = subprocess.run(
                ["objdump", "-d", "--no-show-raw-insn", str(dst)],
                capture_output=True, text=True, check=True).stdout
            self.assertIn("<win>:", dump)

    def test_reject_destination_equals_source(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build(tmp, ACCEPTED_ASM)
            before = original.read_bytes()
            result = self.layout(original)
            self.assertTrue(result.accepted, result.reason)
            report = rewrite_layout_function(original, original, result)
            self.assertFalse(report.accepted)
            self.assertIn("destination must differ", report.reason)
            self.assertEqual(original.read_bytes(), before)

    def test_reject_unaccepted_layout_result(self):
        asm = """\
.text
.globl win
win:
    test %rdi,%rdi
    jnz .Lzero
    mov $1,%eax
    ret
.Lzero:
    mov $2,%eax
    ret
.globl _start
_start:
    xor %edi,%edi
    call win
    mov %rax,%rdi
    mov $60,%rax
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build(tmp, asm)
            result = self.layout(original)
            self.assertFalse(result.accepted)
            dst = tmp / "out"
            report = rewrite_layout_function(original, dst, result)
            self.assertFalse(report.accepted)
            self.assertIn("not accepted", report.reason)
            self.assertFalse(dst.exists())

    def test_reject_unwind_fde_overlap(self):
        asm = ACCEPTED_ASM.replace(
            "win:\n", "win:\n    .cfi_startproc\n"
        ).replace(
            ".Ldone:\n    ret\n",
            ".Ldone:\n    ret\n    .cfi_endproc\n", 1)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build(tmp, asm)
            result = self.layout(original)
            self.assertTrue(result.accepted, result.reason)
            dst = tmp / "out"
            report = rewrite_layout_function(original, dst, result)
            self.assertFalse(report.accepted)
            self.assertIn("FDE", report.reason)
            self.assertFalse(dst.exists())

    def test_reject_absolute_data_pointers_into_interior(self):
        template = """\
.data
ptrs: {directive}
.text
.globl win
win:
    test %rdi,%rdi
    jnz .Lblock
    mov $2,%eax
    jmp .Ldone
.Lblock:
    mov $1,%eax
.Ldone:
    ret
.globl _start
_start:
    xor %edi,%edi
    call win
    mov %rax,%rdi
    mov $60,%rax
    syscall
"""
        for directive, needle in (
            (".quad .Lblock", "absolute pointer"),
            (".long .Lblock", "32-bit pointer"),
        ):
            with self.subTest(directive=directive), \
                    tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                original = self.build(
                    tmp, template.format(directive=directive))
                result = self.layout(original)
                self.assertTrue(result.accepted, result.reason)
                dst = tmp / "out"
                report = rewrite_layout_function(original, dst, result)
                self.assertFalse(report.accepted)
                self.assertIn(needle, report.reason)
                self.assertFalse(dst.exists())

    def test_reject_external_direct_and_rip_references_into_interior(self):
        direct_asm = ACCEPTED_ASM + """\
.globl caller
caller:
    jmp .Lzero
"""
        rip_asm = ACCEPTED_ASM + """\
.globl caller
caller:
    lea win+5(%rip),%rax
    ret
"""
        for asm, needle in (
            (direct_asm, "external branch target"),
            (rip_asm, "external RIP-relative reference"),
        ):
            with self.subTest(needle=needle), \
                    tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                original = self.build(tmp, asm)
                result = self.layout(original)
                self.assertTrue(result.accepted, result.reason)
                dst = tmp / "out"
                report = rewrite_layout_function(original, dst, result)
                self.assertFalse(report.accepted)
                self.assertIn(needle, report.reason)
                self.assertFalse(dst.exists())

    def test_reject_relocations_overlapping_span(self):
        asm = """\
.text
.globl win
.type win,@function
win:
    test %rdi,%rdi
    jnz .Lc
    call extfn
    jmp .Ld
.Lc:
    mov $1,%eax
.Ld:
    ret
"""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build(tmp, asm, shared=True)
            result = self.layout(original)
            self.assertTrue(result.accepted, result.reason)
            dst = tmp / "out.so"
            report = rewrite_layout_function(original, dst, result)
            self.assertFalse(report.accepted)
            self.assertIn("relocation", report.reason)
            self.assertFalse(dst.exists())

    def test_reject_oversize_candidate(self):
        asm = """\
.text
.globl win
win:
    nop
.Ltail:
    movabs $0x1122334455667788,%rax
    ret
.LB:
    jmp .Ltail
.globl _start
_start:
    call win
    mov $60,%rax
    xor %edi,%edi
    syscall
"""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build(tmp, asm)
            result = self.layout(original)
            self.assertTrue(result.accepted, result.reason)
            self.assertGreater(result.plan.candidate_size,
                               result.plan.original_size)
            dst = tmp / "out"
            report = rewrite_layout_function(original, dst, result)
            self.assertFalse(report.accepted)
            self.assertIn("original span", report.reason)
            self.assertFalse(dst.exists())

    def test_cli_layout_flags_metrics_json_and_rewrite(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build(tmp, ACCEPTED_ASM)
            before = _sha(original)
            dst = tmp / "out.opt"
            json_path = tmp / "layout.json"
            proc = subprocess.run(
                [sys.executable, "-m", "asmopt", str(original), "win",
                 "--cfg-layout=1", "--branch-distance=1",
                 "--branch-relaxation=1",
                 "--max-layout-candidates=100",
                 "--max-layout-iterations=4",
                 "--max-block-moves=4", "--max-function-size=0",
                 "--target-cpu=skylake", "--objective=performance",
                 f"--layout-json={json_path}", f"--rewrite={dst}"],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = proc.stdout
            for prefix in (
                "layout_cpu=skylake", "layout_objective=performance",
                "layout_enabled=1", "layout_branch_distance=1",
                "layout_branch_relaxation=1", "layout_accepted=1",
                "layout_reason=strictly_lower_cost",
                "layout_original_block_order=",
                "layout_new_block_order=", "layout_moves=",
                "layout_removed_jumps=", "layout_new_branches=",
                "layout_fallthroughs_before=",
                "layout_fallthroughs_after=", "layout_shortcuts=",
                "layout_original_size=", "layout_candidate_size=",
                "layout_final_size=", "layout_rel32_original=",
                "layout_rel8_original=",
                "layout_rel32_converted_to_rel8=",
                "layout_rel32_remaining=", "layout_bytes_saved=",
                "layout_bytes_added=", "layout_cost_before=",
                "layout_cost_after=", "layout_cost_delta=",
                "layout_model_confidence=", "layout_rewrite_ok=",
            ):
                self.assertIn(prefix, out, prefix)
            self.assertIn("layout_json=", out)
            payload = json.loads(json_path.read_text())
            self.assertTrue(payload["accepted"])
            self.assertEqual(payload["reason"], "strictly_lower_cost")
            self.assertIn("plan", payload)
            plan = payload["plan"]
            for key in ("original_block_order", "new_block_order", "moves",
                        "removed_jumps", "new_branches",
                        "fallthroughs_before", "fallthroughs_after",
                        "shortcuts", "branch_metrics", "cost_before",
                        "cost_after", "cost_changes", "model_confidence",
                        "verification"):
                self.assertIn(key, plan, key)
            self.assertTrue(payload["rewrite"]["accepted"])
            self.assertEqual(_sha(original), before)
            dst.chmod(dst.stat().st_mode | 0o111)
            run = subprocess.run([str(dst)], capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_cli_unknown_target_cpu_rejects_before_search(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build(tmp, ACCEPTED_ASM)
            proc = subprocess.run(
                [sys.executable, "-m", "asmopt", str(original), "win",
                 "--cfg-layout=1", "--target-cpu=not-a-real-cpu"],
                cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertIn("layout failed", proc.stderr)


if __name__ == "__main__":
    unittest.main()
