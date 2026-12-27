"""ELF integrity tests for safe, same-length binary rewrites."""
import contextlib
import hashlib
import io
import stat
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from shutil import which
from unittest import mock

from asmopt.analyze import load_functions
from asmopt.cfg import Block, Function
from asmopt.parse import Insn, parse_line
from asmopt.rewrite import (_ElfFile, _RewriteError, _check_metadata_safe,
                            _norm_insn, rewrite_function,
                            synthesize_result_for_function)
from asmopt.synth import RewriteRegion, SynthesisOptions, SynthesisResult


def _tools():
    return all(which(tool) for tool in ("gcc", "as", "objdump", "objcopy"))


WIN_ASM = """\
.globl win
win:
    mov %rdi,%rax
    add %rsi,%rax
    ret

.globl _start
_start:
    mov $5,%rdi
    mov $7,%rsi
    call win
    mov %rax,%rdi
    mov $60,%rax
    syscall
"""

RIP_ASM = """\
.globl ripfn
ripfn:
    mov 0x0(%rip),%rax
    ret

.globl win
win:
    mov %rdi,%rax
    add %rsi,%rax
    ret

.globl _start
_start:
    mov $5,%rdi
    mov $7,%rsi
    call win
    mov %rax,%rdi
    mov $60,%rax
    syscall
"""

INDIRECT_ASM = """\
.globl win
win:
    mov %rdi,%rax
    add %rsi,%rax
    ret

.globl _start
_start:
    lea 1f(%rip),%rax
    jmp *%rax
1:
    mov $5,%rdi
    mov $7,%rsi
    call win
    mov %rax,%rdi
    mov $60,%rax
    syscall
"""

INDIRECT_INSIDE_ASM = """\
.globl win
win:
    mov %rdi,%rax
    add %rsi,%rax
    jmp *%rax

.globl _start
_start:
    mov $5,%rdi
    mov $7,%rsi
    mov $60,%rax
    syscall
"""

TWOBLOCK_ASM = """\
.globl win
win:
    mov %rdi,%r9
    mov %r9,%r8
    test %rdi,%rdi
    jz .L2
    mov %r8,%rax
    ret
.L2:
    mov $0x9,%rax
    ret

.globl _start
_start:
    mov $12,%rdi
    xor %esi,%esi
    call win
    mov %rax,%rdi
    mov $60,%rax
    syscall
"""

GOT_CALL_ASM = """\
.globl win
win:
    call *funcptr(%rip)
    mov %rdi,%rax
    add %rsi,%rax
    ret

.section .data
funcptr:
    .quad helper

.text
helper:
    mov $6,%rax
    ret

.globl _start
_start:
    mov $5,%rdi
    mov $7,%rsi
    call win
    mov %rax,%rdi
    mov $60,%rax
    syscall
"""

CALL_REG_ASM = """\
.globl win
win:
    mov %rdi,%rax
    add %rsi,%rax
    call *%rax
    ret

.globl _start
_start:
    mov $5,%rdi
    mov $7,%rsi
    call win
    mov %rax,%rdi
    mov $60,%rax
    syscall
"""


@unittest.skipUnless(_tools(), "gcc/as/objdump/objcopy are unavailable")
class TestBinaryRewrite(unittest.TestCase):
    def build_binary(self, directory: Path, asm_text: str, name: str = "tiny"):
        src = directory / f"{name}.s"
        binary = directory / name
        src.write_text(asm_text)
        proc = subprocess.run(
            ["gcc", "-nostdlib", "-static", "-O0", str(src), "-o", str(binary)],
            capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return binary

    def dummy_result(self, func: Function, regions):
        options = SynthesisOptions()
        return SynthesisResult(
            function=func, original_function=func, accepted=(),
            regions=regions, evaluations=(), stats={}, rejection_reasons={},
            options=options,
        )

    def test_accepted_rewrite_preserves_size_addresses_and_behavior(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build_binary(tmp, WIN_ASM)
            funcs = load_functions(original)
            self.assertIn("win", funcs)
            win = funcs["win"]
            synthesized = synthesize_result_for_function(win)
            self.assertEqual(len(synthesized.regions), 1)

            patched = tmp / "patched"
            report = rewrite_function(original, patched, win, synthesized)
            self.assertTrue(report.accepted, report.reason)
            self.assertEqual(len(report.patches), 1)
            patch = report.patches[0]
            self.assertEqual(len(patch.patched_bytes),
                             len(patch.original_bytes))
            self.assertGreaterEqual(patch.padding_bytes, 0)
            self.assertEqual(patched.stat().st_size,
                             original.stat().st_size)

            old_data = original.read_bytes()
            new_data = patched.read_bytes()
            self.assertEqual(len(old_data), len(new_data))
            self.assertEqual(new_data[patch.file_offset:
                                      patch.file_offset +
                                      len(patch.original_bytes)],
                             patch.patched_bytes)
            self.assertNotEqual(new_data[patch.file_offset:
                                         patch.file_offset +
                                         len(patch.original_bytes)],
                                patch.original_bytes)
            # The ELF header and program headers are still identical.
            self.assertEqual(old_data[:64], new_data[:64])

            # Independent objdump check that the fold landed in the binary.
            proc = subprocess.run(["objdump", "-d", "--no-show-raw-insn",
                                   str(patched)],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("lea", proc.stdout)

            for executable in (original, patched):
                proc = subprocess.run([str(executable)], capture_output=True)
                self.assertEqual(proc.returncode, 12,
                                 f"{executable} changed behavior")

    def test_candidate_longer_than_original_span_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, WIN_ASM)
            funcs = load_functions(binary)
            win = funcs["win"]
            block = win.blocks[0]
            addr = block.insns[0].addr
            region = RewriteRegion(
                block_addr=block.addr,
                orig_addrs=(addr,),
                candidate=tuple(parse_line("  1000:\tnop") for _ in range(12)),
                rules=("test-too-long",),
            )
            result = self.dummy_result(win, (region,))
            report = rewrite_function(binary, tmp / "out", win, result)
            self.assertFalse(report.accepted)
            self.assertIn("candidate is", report.reason)

    def test_rip_relative_original_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, RIP_ASM, name="rip")
            funcs = load_functions(binary)
            ripfn = funcs["ripfn"]
            block = ripfn.blocks[0]
            addr = block.insns[0].addr
            region = RewriteRegion(
                block_addr=block.addr,
                orig_addrs=(addr,),
                candidate=(parse_line("  1000:\txor %eax,%eax"),),
                rules=("test-rip",),
            )
            result = self.dummy_result(ripfn, (region,))
            report = rewrite_function(binary, tmp / "out", ripfn, result)
            self.assertFalse(report.accepted)
            self.assertIn("RIP-relative", report.reason)

    def test_indirect_inside_rewritten_function_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, INDIRECT_INSIDE_ASM,
                                       name="indirect_inside")
            funcs = load_functions(binary)
            win = funcs["win"]
            synthesized = synthesize_result_for_function(win)
            report = rewrite_function(binary, tmp / "out", win, synthesized)
            self.assertFalse(report.accepted)
            self.assertIn("indirect", report.reason)

    def test_indirect_in_other_function_does_not_block_rewriting(self):
        # PLT-style indirect jumps outside the rewritten function are fine:
        # they target symbol entries, and same-length patches change no
        # addresses.  The whole binary is still validated afterwards.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, INDIRECT_ASM, name="indirect")
            funcs = load_functions(binary)
            win = funcs["win"]
            synthesized = synthesize_result_for_function(win)
            patched = tmp / "patched"
            report = rewrite_function(binary, patched, win, synthesized)
            self.assertTrue(report.accepted, report.reason)
            for executable in (binary, patched):
                proc = subprocess.run([str(executable)], capture_output=True)
                self.assertEqual(proc.returncode, 12,
                                 f"{executable} changed behavior")

    def test_noop_candidate_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, WIN_ASM)
            funcs = load_functions(binary)
            win = funcs["win"]
            block = win.blocks[0]
            addr = block.insns[0].addr
            region = RewriteRegion(
                block_addr=block.addr,
                orig_addrs=(addr,),
                candidate=(parse_line("  1000:\tmov %rdi,%rax"),),
                rules=("test-noop",),
            )
            result = self.dummy_result(win, (region,))
            dst = tmp / "out"
            report = rewrite_function(binary, dst, win, result)
            self.assertFalse(report.accepted)
            self.assertIn("no byte change", report.reason)
            self.assertFalse(dst.exists())

    def test_got_indirect_call_inside_function_is_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, GOT_CALL_ASM, name="got_call")
            funcs = load_functions(binary)
            win = funcs["win"]
            synthesized = synthesize_result_for_function(win)
            self.assertGreaterEqual(len(synthesized.regions), 1)
            patched = tmp / "patched"
            report = rewrite_function(binary, patched, win, synthesized)
            self.assertTrue(report.accepted, report.reason)
            self.assertEqual(len(report.patches), 1)
            for executable in (binary, patched):
                proc = subprocess.run([str(executable)], capture_output=True)
                self.assertEqual(proc.returncode, 12,
                                 f"{executable} changed behavior")

    def test_register_indirect_call_inside_function_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, CALL_REG_ASM, name="call_reg")
            funcs = load_functions(binary)
            win = funcs["win"]
            synthesized = synthesize_result_for_function(win)
            report = rewrite_function(binary, tmp / "out", win, synthesized)
            self.assertFalse(report.accepted)
            self.assertIn("indirect", report.reason)

    def test_cli_reports_zero_patches_and_no_rewrite_ok_when_rejected(self):
        from asmopt.cli import main
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, INDIRECT_INSIDE_ASM,
                                       name="indirect_cli")
            dst = tmp / "out"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                rc = main([str(binary), "win", "--synthesize=1",
                           f"--rewrite={dst}"])
            self.assertEqual(rc, 1)
            self.assertIn("rewrite_patches=0", stdout.getvalue())
            self.assertNotIn("rewrite_ok=", stdout.getvalue())
            self.assertFalse(dst.exists())

    def test_interior_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, WIN_ASM)
            funcs = load_functions(binary)
            win = funcs["win"]
            synthesized = synthesize_result_for_function(win)
            block = win.blocks[0]
            interior = block.insns[1].addr

            from asmopt import rewrite as rewrite_module
            real_branch_targets = rewrite_module._branch_targets

            def targets_with_interior(functions):
                return real_branch_targets(functions) | {interior}

            with mock.patch.object(rewrite_module, "_branch_targets",
                                   side_effect=targets_with_interior):
                report = rewrite_function(binary, tmp / "out", win,
                                          synthesized)
            self.assertFalse(report.accepted)
            self.assertIn("inside the rewrite", report.reason)


    def test_unsafe_block_is_skipped_but_other_blocks_are_still_patched(self):
        # Block-tolerant rewriting: a broken region only disqualifies its
        # own basic block; the other block keeps its safe patch.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            binary = self.build_binary(tmp, TWOBLOCK_ASM, name="twoblock")
            funcs = load_functions(binary)
            win = funcs["win"]
            synthesized = synthesize_result_for_function(win)
            self.assertEqual(len(synthesized.regions), 1)
            safe_block_addr = synthesized.regions[0].block_addr

            # Inject a deliberately impossible region into the other block.
            other = next(b for b in win.blocks if b.addr != safe_block_addr)
            bogus = RewriteRegion(
                block_addr=other.addr,
                orig_addrs=tuple(i.addr for i in other.insns),
                candidate=tuple(parse_line("  1000:\tnop") for _ in range(16)),
                rules=("test-too-long",),
            )
            from dataclasses import replace
            combined = replace(synthesized,
                               regions=synthesized.regions + (bogus,))

            patched = tmp / "patched"
            report = rewrite_function(binary, patched, win, combined)
            self.assertTrue(report.accepted, report.reason)
            self.assertEqual(len(report.patches), 1)
            self.assertEqual(len(report.skipped), 1)
            self.assertEqual(report.skipped[0][0], other.addr)
            self.assertIn("candidate is", report.skipped[0][1])
            self.assertEqual(report.stats["blocks_patched"], 1)
            self.assertEqual(report.stats["blocks_skipped"], 1)
            for executable in (binary, patched):
                proc = subprocess.run([str(executable)], capture_output=True)
                self.assertEqual(proc.returncode, 12,
                                 f"{executable} changed behavior")


    def test_reject_destination_equals_source(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build_binary(tmp, WIN_ASM)
            before = original.read_bytes()
            win = load_functions(original)["win"]
            synthesized = synthesize_result_for_function(win)
            report = rewrite_function(original, original, win, synthesized)
            self.assertFalse(report.accepted)
            self.assertIn("destination must differ", report.reason)
            self.assertEqual(original.read_bytes(), before)

    def test_metadata_check_covers_full_function_span(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build_binary(tmp, WIN_ASM)
            win = load_functions(original)["win"]
            synthesized = synthesize_result_for_function(win)
            dst = tmp / "out"

            def reject(*args, **kwargs):
                raise _RewriteError("metadata sentinel")

            with mock.patch("asmopt.rewrite._check_metadata_safe",
                            side_effect=reject):
                report = rewrite_function(original, dst, win, synthesized)
            self.assertFalse(report.accepted)
            self.assertIn("metadata sentinel", report.reason)
            self.assertFalse(dst.exists())

    def test_failed_validation_preserves_existing_destination_atomically(self):
        from asmopt import rewrite as rewrite_module
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build_binary(tmp, WIN_ASM)
            win = load_functions(original)["win"]
            synthesized = synthesize_result_for_function(win)
            dst = tmp / "out"
            dst.write_bytes(b"sentinel")
            real_all = rewrite_module._all_instructions
            calls = {"count": 0}

            def fail_second(path):
                calls["count"] += 1
                if calls["count"] == 2:
                    raise _RewriteError("injected validation failure")
                return real_all(path)

            with mock.patch.object(rewrite_module, "_all_instructions",
                                   side_effect=fail_second):
                report = rewrite_function(original, dst, win, synthesized)
            self.assertFalse(report.accepted)
            self.assertIn("injected validation failure", report.reason)
            self.assertEqual(dst.read_bytes(), b"sentinel")
            leftovers = [p for p in tmp.iterdir()
                         if p.name.startswith(".asmopt-rewrite-")]
            self.assertEqual(leftovers, [])

    def test_rewrite_preserves_source_and_destination_mode(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            original = self.build_binary(tmp, WIN_ASM)
            before = hashlib.sha256(original.read_bytes()).hexdigest()
            mode = stat.S_IMODE(original.stat().st_mode)
            win = load_functions(original)["win"]
            synthesized = synthesize_result_for_function(win)
            dst = tmp / "patched"
            report = rewrite_function(original, dst, win, synthesized)
            self.assertTrue(report.accepted, report.reason)
            self.assertEqual(stat.S_IMODE(dst.stat().st_mode), mode)
            self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(),
                             before)


def _elf_with_section(section_type: int, data: bytes, *,
                      section_offset: int = 192,
                      section_size: int | None = None,
                      entsize: int) -> bytes:
    if section_size is None:
        section_size = len(data)
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[4] = 2
    header[5] = 1
    header[6] = 1
    struct.pack_into("<QQQ", header, 24, 0, 0, 64)
    struct.pack_into("<HHHH", header, 54, 56, 0, 64, 2)
    struct.pack_into("<H", header, 62, 0)
    section = struct.pack("<IIQQQQIIQQ", 0, section_type, 0, 0,
                          section_offset, section_size, 0, 0, 8, entsize)
    body = bytearray(192)
    body[:64] = header
    body[64 + 64:64 + 128] = section
    body.extend(data)
    return bytes(body)


class TestElfRelocationParsing(unittest.TestCase):
    def _read(self, data: bytes):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "fixture"
            path.write_bytes(data)
            return _ElfFile.read(path)

    def test_rela_fields_decode_full_width_and_addend(self):
        r_offset = 0x123456789abcdef0
        sym_index = 0x12345678
        rel_type = 0xdeadbeef
        addend = -5
        data = struct.pack("<QQq", r_offset, (sym_index << 32) | rel_type,
                           addend)
        elf = self._read(_elf_with_section(4, data, entsize=24))
        self.assertEqual(len(elf.relocs), 1)
        rel = elf.relocs[0]
        self.assertEqual(rel.offset, r_offset)
        self.assertEqual(rel.sym_index, sym_index)
        self.assertEqual(rel.rel_type, rel_type)
        self.assertEqual(rel.addend, addend)

    def test_malformed_relocation_tables_are_rejected(self):
        cases = (
            (4, b"\x00" * 24, 24, 0, "entry size is zero"),
            (4, b"\x00" * 32, 32, 16, "smaller than 24"),
            (4, b"\x00" * 25, 25, 24, "not a multiple"),
            (9, b"\x00" * 16, 16, 8, "smaller than 16"),
            (4, b"\x00" * 10, 24, 24, "truncated ELF relocation"),
        )
        for sh_type, body, size, entsize, needle in cases:
            with self.subTest(needle=needle, entsize=entsize):
                data = _elf_with_section(
                    sh_type, body, section_size=size, entsize=entsize)
                with self.assertRaisesRegex(_RewriteError, needle):
                    self._read(data)


class TestRewriteSafetyHelpers(unittest.TestCase):
    def test_malformed_direct_branch_is_not_silently_ignored(self):
        from asmopt.branch import BranchError
        malformed = Insn(0x1000, (), "jmp", (), None)
        with self.assertRaises(BranchError):
            _norm_insn(malformed)

    def test_executable_segment_absolute_pointer_is_rejected(self):
        from asmopt.rewrite import _ElfSegment
        function = Function(
            "t", 0x1000,
            (Block(0x1000,
                   (Insn(0x1000, (), "nop", (), None),
                    Insn(0x1004, (), "nop", (), None)),
                   "fall"),),
        )
        pointer = (0x1004).to_bytes(8, "little")
        segment = _ElfSegment(1, 5, 0, 0x1000,
                              len(pointer), len(pointer))
        elf = _ElfFile(Path("fixture"), (segment,), ())
        with self.assertRaisesRegex(_RewriteError,
                                    "data contains an absolute pointer"):
            _check_metadata_safe(elf, pointer, 0x1000, 0x1008, function)

if __name__ == "__main__":
    unittest.main()
