"""Locked: the flag-vs-baseline module sweep (tools/module_sweep.py).

The sweep builds one module under baseline CFLAGS and under a variant, measures
every kernel in both, and records a per-module verdict. Six defects in the
custom-flags extension are pinned here:

  1. rows from --flags were saved with the hardcoded variant name
     "reorder-simple" even though the CFLAGS were different;
  2. custom flags overwrote stats/module_verdicts.json, the placement
     sweep's result file, and unmeasurable/rejected verdicts omitted cflags;
  3. a module whose kernels all tripped --max-speedup was recorded as
     "decline: no movement" even though the guard had fired;
  4. guarded rows were dropped instead of saved;
  5. the max-speedup threshold was not recorded, so the judgement could not
     be audited;
  6. the variant lived in a module global mutated across invocations.

The benchmark driver is mocked: the real builds are slow and hardware-bound,
and what is under test is the sweep's bookkeeping and verdict logic.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import module_sweep as ms


class FakeBench:
    """Mock build/measure: base A/A returns base_ns twice; variant returns var_ns."""

    def __init__(self, kernels, base_ns, var_ns, base_ck=None, var_ck=None,
                 base_aa=None):
        self.kernels = dict(kernels)
        self.base_ns = dict(base_ns)
        self.var_ns = dict(var_ns)
        self.base_ck = base_ck or {k: f"ck-{k}" for k in kernels}
        self.var_ck = var_ck or dict(self.base_ck)
        self.base_aa = base_aa or {}
        self.arm = "base"
        self.calls = {}
        self.built = []

    def build(self, module, cflags):
        self.built.append((module, cflags))
        self.arm = "base" if cflags == ms.BASE else "variant"
        return True

    def measure(self, module, kernel, runs):
        key = (self.arm, kernel)
        self.calls[key] = self.calls.get(key, 0) + 1
        i = self.calls[key] - 1
        if self.arm == "base":
            if kernel in self.base_aa:
                seq = self.base_aa[kernel]
                ns = seq[min(i, len(seq) - 1)]
            else:
                ns = self.base_ns[kernel]
            return ([ns] * runs, self.base_ck[kernel], 1)
        return ([self.var_ns[kernel]] * runs, self.var_ck[kernel], 1)


def run_sweep(tmp: Path, bench: FakeBench, argv):
    saved = []
    with mock.patch.object(ms, "STATS_DIR", tmp), \
         mock.patch.object(ms, "kernels", side_effect=lambda: dict(bench.kernels)), \
         mock.patch.object(ms, "build", side_effect=bench.build), \
         mock.patch.object(ms, "measure", side_effect=bench.measure), \
         mock.patch.object(ms, "load_stats", return_value=[]), \
         mock.patch.object(ms, "save_stats", side_effect=lambda rows: saved.append(rows)), \
         mock.patch.object(ms, "gcc_version", return_value="gcc test"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = ms.main(argv)
    return rc, saved, out.getvalue()


def read_verdicts(path: Path):
    return json.loads(path.read_text())


class TestVariantLabelsAndFiles(unittest.TestCase):
    def test_custom_flags_label_rows_and_use_their_own_verdict_file(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 80.0})
            rc, saved, _ = run_sweep(tmp, bench, ["--flags=-flto"])
            self.assertEqual(rc, 0)
            self.assertTrue(saved)
            rows = saved[-1]
            variants = {r["variant"] for r in rows}
            self.assertEqual(variants, {"base", "flags=-flto"})
            self.assertNotIn("reorder-simple", variants)
            var_rows = [r for r in rows if r["variant"] != "base"]
            self.assertTrue(all(r["cflags"].endswith("-flto") for r in var_rows))
            v = read_verdicts(tmp / "module_verdicts.flto.json")
            self.assertEqual(v["m"]["verdict"], "adopt")
            self.assertEqual(v["m"]["variant"], "flags=-flto")
            self.assertTrue(v["m"]["cflags"].endswith("-flto"))
            self.assertFalse((tmp / "module_verdicts.json").exists())

    def test_default_run_keeps_placement_name_and_verdict_file(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 80.0})
            rc, saved, _ = run_sweep(tmp, bench, [])
            self.assertEqual(rc, 0)
            rows = saved[-1]
            self.assertIn("reorder-simple", {r["variant"] for r in rows})
            v = read_verdicts(tmp / "module_verdicts.json")
            self.assertEqual(v["m"]["verdict"], "adopt")
            self.assertEqual(v["m"]["variant"], "reorder-simple")
            self.assertTrue(v["m"]["cflags"].endswith(
                "-freorder-blocks-algorithm=simple"))

    def test_custom_flags_do_not_touch_placement_verdict_file(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            placement = tmp / "module_verdicts.json"
            sentinel = {"m": {"verdict": "decline", "sentinel": True}}
            placement.write_text(json.dumps(sentinel))
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 80.0})
            run_sweep(tmp, bench, ["--flags=-flto"])
            self.assertEqual(json.loads(placement.read_text()), sentinel)
            self.assertTrue((tmp / "module_verdicts.flto.json").exists())

    def test_no_variant_state_leaks_between_invocations(self):
        with tempfile.TemporaryDirectory() as d1, \
                tempfile.TemporaryDirectory() as d2:
            b1 = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 80.0})
            run_sweep(Path(d1), b1, ["--flags=-flto"])
            b2 = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 80.0})
            rc, saved, _ = run_sweep(Path(d2), b2, [])
            self.assertEqual(rc, 0)
            self.assertIn("reorder-simple", {r["variant"] for r in saved[-1]})
            self.assertFalse((Path(d2) / "module_verdicts.flto.json").exists())


class TestImplausibleSpeedup(unittest.TestCase):
    def test_implausible_kernel_is_recorded_and_not_called_no_movement(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 10.0})
            rc, saved, out = run_sweep(tmp, bench, [])
            self.assertEqual(rc, 0)
            rows = saved[-1]
            by_variant = {r["variant"]: r for r in rows}
            self.assertEqual(by_variant["base"]["status"], "ok")
            var = by_variant["reorder-simple"]
            self.assertEqual(var["status"], "implausible")
            self.assertAlmostEqual(var["speedup"], 10.0)
            v = read_verdicts(tmp / "module_verdicts.json")["m"]
            self.assertEqual(v["verdict"], "implausible")
            self.assertNotEqual(v.get("reason"), "no movement")
            self.assertEqual(v["implausible"], 1)
            self.assertIn("IMPLAUSIBLE", out)

    def test_implausible_kernel_does_not_mask_a_real_adopt(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bench = FakeBench({"ok": "m", "gone": "m"},
                              {"ok": 100.0, "gone": 100.0},
                              {"ok": 80.0, "gone": 10.0})
            rc, saved, _ = run_sweep(tmp, bench, [])
            self.assertEqual(rc, 0)
            rows = saved[-1]
            status = {r["kernel"]: r["status"] for r in rows
                      if r["variant"] != "base"}
            self.assertEqual(status, {"ok": "ok", "gone": "implausible"})
            v = read_verdicts(tmp / "module_verdicts.json")["m"]
            self.assertEqual(v["verdict"], "adopt")
            self.assertEqual(v["moved"], 1)
            self.assertEqual(v["implausible"], 1)
            self.assertAlmostEqual(v["geomean"], 1.25)

    def test_max_speedup_threshold_is_recorded_in_rows_and_verdict(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 10.0})
            _, saved, _ = run_sweep(tmp, bench, ["--flags=-flto"])
            self.assertTrue(all(r["max_speedup"] == 2.0 for r in saved[-1]))
            v = read_verdicts(tmp / "module_verdicts.flto.json")["m"]
            self.assertEqual(v["max_speedup"], 2.0)

    def test_max_speedup_flag_is_honoured(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 25.0})
            _, saved, _ = run_sweep(tmp, bench, ["--flags=-flto", "--max-speedup=5"])
            var = {r["variant"]: r for r in saved[-1]}["flags=-flto"]
            self.assertEqual(var["status"], "ok")
            v = read_verdicts(tmp / "module_verdicts.flto.json")["m"]
            self.assertEqual(v["verdict"], "adopt")
            self.assertEqual(v["implausible"], 0)
            self.assertEqual(v["max_speedup"], 5.0)


class TestVerdictRecords(unittest.TestCase):
    def test_unmeasurable_verdict_is_persisted_with_variant_and_cflags(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            # A/A minima differ by 5% > the 1% floor -> no verdict on layout.
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 80.0},
                              base_aa={"k": (100.0, 105.0)})
            rc, saved, _ = run_sweep(tmp, bench, ["--flags=-flto"])
            self.assertEqual(rc, 0)
            self.assertFalse(saved)
            v = read_verdicts(tmp / "module_verdicts.flto.json")["m"]
            self.assertEqual(v["verdict"], "unmeasurable")
            self.assertEqual(v["variant"], "flags=-flto")
            self.assertTrue(v["cflags"].endswith("-flto"))

    def test_rejected_checksum_verdict_records_variant_and_cflags(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 80.0},
                              var_ck={"k": "other"})
            rc, saved, _ = run_sweep(tmp, bench, ["--flags=-flto"])
            self.assertEqual(rc, 0)
            v = read_verdicts(tmp / "module_verdicts.flto.json")["m"]
            self.assertEqual(v["verdict"], "rejected-checksum")
            self.assertEqual(v["variant"], "flags=-flto")
            self.assertTrue(v["cflags"].endswith("-flto"))

    def test_decline_no_movement_verdict_records_variant_and_cflags(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            bench = FakeBench({"k": "m"}, {"k": 100.0}, {"k": 100.0})
            rc, saved, _ = run_sweep(tmp, bench, ["--flags=-flto"])
            self.assertEqual(rc, 0)
            rows = saved[-1]
            var = {r["variant"]: r for r in rows}["flags=-flto"]
            self.assertEqual(var["status"], "ok")
            v = read_verdicts(tmp / "module_verdicts.flto.json")["m"]
            self.assertEqual(v["verdict"], "decline")
            self.assertEqual(v["reason"], "no movement")
            self.assertEqual(v["implausible"], 0)
            self.assertEqual(v["variant"], "flags=-flto")
            self.assertTrue(v["cflags"].endswith("-flto"))


if __name__ == "__main__":
    unittest.main()
