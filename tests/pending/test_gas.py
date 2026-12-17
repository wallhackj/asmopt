"""Locked: the GAS/.s front-end -- asmopt's actual rewrite path.

objdump output is a corpus; .s is what we read and write for real, because it
is the only form that can be assembled back into a working binary
(RESEARCH.md §4: objdump resolves relocations and discards symbols).

GAS differs from objdump in five ways, all of them load-bearing:

    \timulq\t%rdx, %rax          tab framing, ", " between operands
    \tje\t.L4                    branch target is a SYMBOL, not a hex address
    \tmovl\t$1, %eax             immediates are DECIMAL, not 0x-prefixed
    \t.size\tk1_chain, .-k1_chain  directives, which must stay opaque text
    .L3:                          label definitions, no address

The decisive test is not text round-trip, it is `test_reassembles_identically`:
parse, re-render, assemble, and compare object bytes with the original. If that
holds, the representation has lost nothing the assembler cares about.

Test data is tests/locked/data/kernels.s, emitted by gcc 15.3.0 -O2 -S from
bench/kernels.c.
"""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from asmopt.gas import Directive, LabelDef, parse_gas, parse_gas_line, render_gas
from asmopt.parse import Imm, Insn, Mem, Reg, Sym

DATA = Path(__file__).parent / "data" / "kernels.s"
HAVE_AS = shutil.which("as") is not None


class TestLineKinds(unittest.TestCase):
    def test_instruction(self):
        i = parse_gas_line("\timulq\t%rdx, %rax")
        self.assertIsInstance(i, Insn)
        self.assertEqual(i.mnemonic, "imulq")
        self.assertEqual(i.operands, (Reg("rdx"), Reg("rax")))
        self.assertIsNone(i.addr)

    def test_label_definition(self):
        n = parse_gas_line(".L3:")
        self.assertIsInstance(n, LabelDef)
        self.assertEqual(n.name, ".L3")

    def test_global_symbol_label(self):
        self.assertEqual(parse_gas_line("k1_chain:"), LabelDef("k1_chain"))

    def test_directive_is_kept_as_opaque_text(self):
        n = parse_gas_line("\t.size\tk1_chain, .-k1_chain")
        self.assertIsInstance(n, Directive)
        self.assertEqual(n.text, ".size\tk1_chain, .-k1_chain")

    def test_directive_with_quotes_and_commas(self):
        n = parse_gas_line('\t.section\t.note.GNU-stack,"",@progbits')
        self.assertEqual(n.text, '.section\t.note.GNU-stack,"",@progbits')

    def test_p2align_with_empty_field(self):
        self.assertEqual(parse_gas_line("\t.p2align 4,,10"), Directive("p2align 4,,10"))

    def test_blank_line(self):
        self.assertIsNone(parse_gas_line(""))


class TestOperands(unittest.TestCase):
    def test_branch_target_is_a_symbol(self):
        i = parse_gas_line("\tje\t.L4")
        self.assertEqual(i.operands, (Sym(".L4"),))

    def test_call_target_is_a_symbol(self):
        i = parse_gas_line("\tcall\tk1_chain")
        self.assertEqual(i.operands, (Sym("k1_chain"),))

    def test_decimal_immediate(self):
        i = parse_gas_line("\tmovl\t$1, %eax")
        self.assertEqual(i.operands, (Imm(1, "dec"), Reg("eax")))

    def test_large_decimal_immediate(self):
        i = parse_gas_line("\tmovabsq\t$6364136223846793005, %rdx")
        self.assertEqual(i.operands[0], Imm(6364136223846793005, "dec"))

    def test_negative_displacement(self):
        i = parse_gas_line("\taddq\t-8(%rdi), %rax")
        self.assertEqual(i.operands[0], Mem(None, -8, "rdi", None, None))

    def test_base_index_scale(self):
        i = parse_gas_line("\tleaq\t(%rdi,%rsi,8), %rcx")
        self.assertEqual(i.operands[0], Mem(None, None, "rdi", "rsi", 8))

    def test_rip_relative_symbol_reference(self):
        i = parse_gas_line("\tmovq\tk1_chain@GOTPCREL(%rip), %rax")
        self.assertEqual(i.operands[0], Mem(None, None, "rip", None, None, "k1_chain@GOTPCREL"))


class TestWholeFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = DATA.read_text()
        cls.nodes = parse_gas(cls.text)

    def test_nothing_is_dropped(self):
        non_empty = [l for l in self.text.splitlines() if l.strip()]
        self.assertEqual(len(self.nodes), len(non_empty))

    def test_counts_match_the_file(self):
        kinds = {"insn": 0, "label": 0, "directive": 0}
        for n in self.nodes:
            kinds["insn" if isinstance(n, Insn) else
                  "label" if isinstance(n, LabelDef) else "directive"] += 1
        self.assertEqual(kinds, {"insn": 90, "label": 9, "directive": 31})

    def test_text_round_trip(self):
        want = [" ".join(l.split()) for l in self.text.splitlines() if l.strip()]
        got = [" ".join(l.split()) for l in render_gas(self.nodes).splitlines() if l.strip()]
        self.assertEqual(got, want)

    @unittest.skipUnless(HAVE_AS, "the GNU assembler is required")
    def test_reassembles_identically(self):
        """The real contract: object bytes must be unchanged."""
        with tempfile.TemporaryDirectory() as d:
            orig, rebuilt = Path(d) / "a.o", Path(d) / "b.o"
            src = Path(d) / "b.s"
            src.write_text(render_gas(self.nodes))
            subprocess.run(["as", "-o", str(orig), str(DATA)], check=True)
            subprocess.run(["as", "-o", str(rebuilt), str(src)], check=True)
            self.assertEqual(rebuilt.read_bytes(), orig.read_bytes())


if __name__ == "__main__":
    unittest.main()
