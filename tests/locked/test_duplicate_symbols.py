"""Locked: duplicate symbol names must not cost us functions.

Real binaries contain several static functions with the same name, one per
translation unit. libcrypto.so.3 has 80 such names. Keying functions by name
alone silently dropped all but the last, losing 22,381 of libcrypto's 971,088
instructions -- a loss that 55 green tests did not notice and only a
whole-binary count reconciliation exposed.

Test data: contiguous disassembly of every `bio_core_new` and `bio_core_free`
in libcrypto.so.3 (two of each).
"""
import unittest
from pathlib import Path

from asmopt.cfg import build_function_list, build_functions
from asmopt.parse import Insn, parse_line

DATA = Path(__file__).parent / "data" / "dupnames.dis"


def nodes():
    return [n for n in (parse_line(l) for l in DATA.read_text().splitlines()) if n]


class TestDuplicateSymbolNames(unittest.TestCase):
    def test_the_corpus_really_does_contain_repeated_names(self):
        names = [f.name for f in build_function_list(nodes())]
        self.assertEqual(len(names), 4)
        self.assertEqual(sorted(names), ["bio_core_free", "bio_core_free",
                                         "bio_core_new", "bio_core_new"])

    def test_list_form_keeps_every_function(self):
        funcs = build_function_list(nodes())
        self.assertEqual(len({f.addr for f in funcs}), 4)

    def test_no_instruction_is_lost(self):
        total = sum(1 for n in nodes() if isinstance(n, Insn))
        accounted = sum(len(b.insns) for f in build_function_list(nodes())
                        for b in f.blocks)
        self.assertEqual(accounted, total)

    def test_name_keyed_mapping_keeps_all_four_by_qualifying(self):
        d = build_functions(nodes())
        self.assertEqual(len(d), 4, f"entries were overwritten: {sorted(d)}")

    def test_ambiguous_plain_name_is_not_resolvable(self):
        # Returning an arbitrary one of two different functions is worse than
        # failing: it would schedule the wrong code.
        d = build_functions(nodes())
        self.assertNotIn("bio_core_new", d)


if __name__ == "__main__":
    unittest.main()
