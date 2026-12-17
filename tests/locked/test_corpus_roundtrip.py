"""Locked: every line of the real disassembly corpus must survive parse+render.

The corpus (tests/locked/data/libcrypto.dis) is 2546 verbatim objdump lines from
openssl-3.6.5 libcrypto.so.3, selected to cover every distinct mnemonic in that
binary at least three times. It is locked alongside this test: trimming an
inconvenient line out of the corpus is as much a test edit as changing an
assertion.

The property: for every instruction line, whitespace-normalised
`render(parse_line(line))` equals the whitespace-normalised original with the
address prefix and objdump's trailing `# ...` annotation removed.

Failure count must be ZERO. A parser that cannot round-trip a real instruction
does not understand it, and a scheduler built on a representation that loses
information produces wrong code.
"""
import re
import unittest
from pathlib import Path

from asmopt.parse import Insn, parse_line, render

CORPUS = Path(__file__).parent / "data" / "libcrypto.dis"
ADDR = re.compile(r"^\s+[0-9a-f]+:\t")


def strip_frame(line: str) -> str:
    """objdump line -> just the instruction text."""
    body = ADDR.sub("", line)
    return body.split("#")[0].strip()


def norm(text: str) -> str:
    return " ".join(text.split())


class TestCorpusRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = [
            ln for ln in CORPUS.read_text().splitlines()
            if ADDR.match(ln)
        ]

    def test_corpus_is_present_and_substantial(self):
        self.assertGreaterEqual(len(self.lines), 2500)

    def test_every_line_parses_as_an_instruction(self):
        failures = []
        for ln in self.lines:
            try:
                node = parse_line(ln)
            except Exception as exc:                      # noqa: BLE001
                failures.append((ln.strip(), f"{type(exc).__name__}: {exc}"))
                continue
            if not isinstance(node, Insn):
                failures.append((ln.strip(), f"parsed as {type(node).__name__}"))
        self.assertEqual(
            failures[:20], [], f"{len(failures)}/{len(self.lines)} lines failed to parse"
        )

    def test_every_line_round_trips(self):
        failures = []
        for ln in self.lines:
            want = strip_frame(ln)
            try:
                got = render(parse_line(ln))
            except Exception as exc:                      # noqa: BLE001
                failures.append((want, f"{type(exc).__name__}: {exc}"))
                continue
            if norm(got) != norm(want):
                failures.append((want, got))
        self.assertEqual(
            failures[:20], [],
            f"{len(failures)}/{len(self.lines)} lines did not round-trip",
        )

    def test_mnemonic_coverage_is_wide(self):
        mnemonics = set()
        for ln in self.lines:
            node = parse_line(ln)
            if isinstance(node, Insn):
                mnemonics.add(node.mnemonic)
        self.assertGreaterEqual(len(mnemonics), 300)


if __name__ == "__main__":
    unittest.main()
