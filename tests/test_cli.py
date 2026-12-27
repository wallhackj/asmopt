"""CLI contract tests: explicit failures, safe defaults, no ignored options."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asmopt.cli import (_choose_symbol, _is_elf_path, main, parse_args,
                        serve_page)


def run_main(argv):
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), \
            contextlib.redirect_stderr(stderr):
        rc = main(argv)
    return rc, stdout.getvalue(), stderr.getvalue()


class TestCliDefaultsAndFailures(unittest.TestCase):
    def test_visualization_defaults_to_localhost_only(self):
        args = parse_args(["missing", "main", "--viz=1"])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8585)

    def test_empty_function_map_is_explicit_value_error(self):
        with self.assertRaisesRegex(ValueError, "no functions"):
            _choose_symbol({}, None)

    def test_elf_probe_propagates_oserror(self):
        with self.assertRaises(OSError):
            _is_elf_path("/nonexistent/asmopt-input")

    def test_serve_page_reports_keyboard_interrupt_and_closes(self):
        closed = []

        class FakeServer:
            def __init__(self):
                self.server_address = ("127.0.0.1", 12345)

            def serve_forever(self):
                raise KeyboardInterrupt

            def server_close(self):
                closed.append(True)

        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch("asmopt.cli.make_server", return_value=FakeServer()):
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                serve_page("<html></html>", "127.0.0.1", 12345)
        self.assertEqual(closed, [True])
        self.assertIn("serving asmopt visualization", stdout.getvalue())
        self.assertIn("interrupted", stderr.getvalue())

    def test_rewrite_without_transform_is_rejected(self):
        rc, out, err = run_main(["/nonexistent", "main",
                                 "--rewrite=/tmp/out"])
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("--rewrite requires --synthesize=1", err)

    def test_rewrite_conflicting_transforms_is_rejected(self):
        rc, out, err = run_main(["/nonexistent", "main", "--synthesize=1",
                                 "--cfg-layout=1", "--rewrite=/tmp/out"])
        self.assertEqual(rc, 2)
        self.assertIn("cannot be combined", err)

    def test_rewrite_with_disabled_layout_flag_is_rejected(self):
        rc, out, err = run_main(["/nonexistent", "main",
                                 "--cfg-layout=0", "--rewrite=/tmp/out"])
        self.assertEqual(rc, 2)
        self.assertIn("--rewrite requires --synthesize=1", err)

    def test_json_outputs_require_their_producer(self):
        rc, _, err = run_main(["/nonexistent", "main",
                               "--synth-json=/tmp/s.json"])
        self.assertEqual(rc, 2)
        self.assertIn("--synth-json requires --synthesize=1", err)
        rc, _, err = run_main(["/nonexistent", "main",
                               "--layout-json=/tmp/l.json"])
        self.assertEqual(rc, 2)
        self.assertIn("--layout-json requires an enabled", err)

    def test_empty_rewrite_path_is_rejected(self):
        rc, _, err = run_main(["/nonexistent", "main", "--synthesize=1",
                               "--rewrite="])
        self.assertEqual(rc, 2)
        self.assertIn("non-empty output path", err)

    def test_empty_input_reports_no_functions(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "empty.dis"
            path.write_text("")
            rc, out, err = run_main([str(path), "main"])
        self.assertEqual(rc, 2)
        self.assertIn("no functions found", err)


if __name__ == "__main__":
    unittest.main()
