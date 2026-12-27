"""Locked: the asmopt analysis CLI and its localhost visualization server.

The CLI is how the Fibonacci driver is run through asmopt with `viz=1`:
analysis reports copy-propagation/fusion/table opportunities for a compiled
symbol, and `viz=1` serves the control-flow page on port 8585.

The server tests bind an ephemeral port and fetch the page over HTTP, so they
prove the thing a browser needs without depending on the fixed deployment port.
"""
import contextlib
import io
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from asmopt.analyze import load_functions, summarize
from asmopt.cli import make_server, parse_args
from asmopt.parse import parse_line
from asmopt.cfg import build_functions


def synthetic(*lines: str):
    text = ["0000000000001000 <t>:"] + [
        f"    {0x1000 + i * 4:x}:\t{l}" for i, l in enumerate(lines)]
    nodes = [parse_line(l) for l in text]
    return build_functions([n for n in nodes if n is not None])["t"]


class TestBareVizOption(unittest.TestCase):
    def test_bare_viz_equals_one_is_accepted(self):
        a = parse_args(["build/fib_mpz", "main", "viz=1"])
        self.assertEqual(a.path, "build/fib_mpz")
        self.assertEqual(a.symbol, "main")
        self.assertEqual(a.viz, 1)
        self.assertEqual(a.port, 8585)

    def test_dashed_viz_and_port_are_accepted(self):
        a = parse_args(["build/fib_mpz", "viz=1", "port=9001"])
        self.assertEqual((a.path, a.viz, a.port), ("build/fib_mpz", 1, 9001))

    def test_viz_defaults_off(self):
        a = parse_args(["build/fib_mpz", "main"])
        self.assertEqual(a.viz, 0)


class TestSummarize(unittest.TestCase):
    def test_copyprop_savings_are_reported(self):
        f = synthetic("mov    %rax,%rsi", "mov    (%rsi),%rdx", "ret")
        s = summarize(f)
        self.assertEqual((s.blocks, s.instructions, s.after_copyprop),
                         (1, 3, 2))
        self.assertEqual(s.saved, 1)
        self.assertGreaterEqual(s.fusions, 0)
        self.assertGreaterEqual(s.tabulatable, 0)

    def test_real_corpus_function_is_analyzed(self):
        funcs = load_functions("tests/locked/data/funcs.dis")
        s = summarize(funcs["aesni_encrypt"])
        self.assertEqual(s.instructions, 21)
        self.assertEqual(s.blocks, 4)


class TestVisualizationServer(unittest.TestCase):
    def test_serves_the_page_over_http(self):
        page = "<!doctype html><title>asmopt test</title><h1>hello</h1>"
        server = make_server(page, "127.0.0.1", 0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/html", resp.headers["Content-Type"])
                self.assertEqual(resp.read().decode(), page)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_missing_path_is_404_not_the_page(self):
        server = make_server("<h1>page</h1>", "127.0.0.1", 0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/missing", timeout=5)
            self.assertEqual(cm.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


class TestCliOutput(unittest.TestCase):
    def test_writes_visualization_without_serving(self):
        from asmopt.cli import main
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "page.html"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = main(["tests/locked/data/funcs.dis", "aesni_encrypt",
                           "--viz=0", "--out", str(out)])
            self.assertEqual(rc, 0)
            self.assertTrue(out.exists())
            self.assertIn("aesni_encrypt", out.read_text())
            self.assertIn("copyprop_saved", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
