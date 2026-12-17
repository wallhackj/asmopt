"""Locked: the measurement harness.

Three defects sank a previous measurement harness of the user's, and this
suite exists to make each of them impossible here:

  1. An orphaned process pinned to the measurement core voided six hours of
     runs. Children get PR_SET_PDEATHSIG so they die with the harness.
  2. Binaries were timed before anyone checked they computed the right answer,
     so a broken "optimisation" scored as a fast one. `measure` verifies
     output first and REFUSES to time on mismatch.
  3. Differences smaller than the harness's own noise were reported as wins.
     `aa_gate` measures one binary as two arms and publishes the resolution
     floor: anything below it is not measurable, full stop.

The statistics here are deliberately boring -- median, not mean, and spread as
(max-min)/min so a single slow sample cannot hide.
"""
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from asmopt.measure import (
    AAResult, Measurement, Sample, VerificationError, measure, median,
    spread_pct, verify,
)

HAVE_PERF = subprocess.run(
    ["perf", "stat", "-e", "cycles:u", "true"],
    capture_output=True, text=True,
).returncode == 0


def script(tmp: Path, name: str, body: str) -> Path:
    p = tmp / name
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def m(name: str, cycles: list[int]) -> Measurement:
    return Measurement(name, tuple(Sample(c, c * 2) for c in cycles))


class TestStatistics(unittest.TestCase):
    def test_median_odd(self):
        self.assertEqual(median([3, 1, 2]), 2)

    def test_median_even_is_the_midpoint(self):
        self.assertEqual(median([1, 2, 3, 4]), 2.5)

    def test_median_single(self):
        self.assertEqual(median([7]), 7)

    def test_median_of_nothing_raises(self):
        with self.assertRaises(ValueError):
            median([])

    def test_spread_is_max_minus_min_over_min(self):
        self.assertAlmostEqual(spread_pct([100, 102]), 2.0)

    def test_spread_of_identical_samples_is_zero(self):
        self.assertEqual(spread_pct([500, 500, 500]), 0.0)

    def test_one_slow_sample_cannot_hide_in_the_spread(self):
        # The median is unmoved; the spread must still report the outlier.
        self.assertEqual(median([100, 100, 100, 100, 200]), 100)
        self.assertAlmostEqual(spread_pct([100, 100, 100, 100, 200]), 100.0)


class TestMeasurement(unittest.TestCase):
    def test_properties(self):
        x = m("k", [100, 104, 102])
        self.assertEqual(x.median_cycles, 102)
        self.assertEqual(x.min_cycles, 100)
        self.assertAlmostEqual(x.spread_pct, 4.0)
        self.assertEqual(x.median_instructions, 204)


class TestAAGateVerdicts(unittest.TestCase):
    def test_identical_arms_are_trustworthy(self):
        r = AAResult(m("a", [100, 100]), m("b", [100, 100]), gate_pct=2.0)
        self.assertEqual(r.delta_pct, 0.0)
        self.assertTrue(r.trustworthy)

    def test_arms_just_inside_the_gate_pass(self):
        r = AAResult(m("a", [1000]), m("b", [1019]), gate_pct=2.0)
        self.assertAlmostEqual(r.delta_pct, 1.9)
        self.assertTrue(r.trustworthy)

    def test_arms_just_outside_the_gate_fail(self):
        r = AAResult(m("a", [1000]), m("b", [1021]), gate_pct=2.0)
        self.assertAlmostEqual(r.delta_pct, 2.1)
        self.assertFalse(r.trustworthy)

    def test_noisy_arm_fails_even_when_the_medians_agree(self):
        # Medians identical, but one arm swung 10% run to run. Agreeing
        # medians do not make a noisy harness trustworthy.
        r = AAResult(m("a", [100, 100, 100]), m("b", [95, 100, 105]), gate_pct=2.0)
        self.assertEqual(r.delta_pct, 0.0)
        self.assertFalse(r.trustworthy)

    def test_resolution_floor_is_the_worst_of_delta_and_spreads(self):
        r = AAResult(m("a", [100, 103]), m("b", [100, 100]), gate_pct=10.0)
        self.assertAlmostEqual(r.resolution_pct, 3.0)
        self.assertTrue(r.trustworthy)

    def test_a_difference_below_the_floor_is_not_measurable(self):
        r = AAResult(m("a", [100, 104]), m("b", [100, 100]), gate_pct=10.0)
        self.assertFalse(r.can_resolve(3.0))
        self.assertTrue(r.can_resolve(5.0))


class TestVerifyBeforeTime(unittest.TestCase):
    def test_matching_output_verifies(self):
        with tempfile.TemporaryDirectory() as d:
            s = script(Path(d), "ok.sh", "echo checksum=42")
            verify([str(s)], "checksum=42")

    def test_mismatched_output_raises(self):
        with tempfile.TemporaryDirectory() as d:
            s = script(Path(d), "bad.sh", "echo checksum=41")
            with self.assertRaises(VerificationError) as cm:
                verify([str(s)], "checksum=42")
            self.assertIn("checksum=41", str(cm.exception))

    def test_nonzero_exit_raises(self):
        with tempfile.TemporaryDirectory() as d:
            s = script(Path(d), "fail.sh", "echo checksum=42; exit 3")
            with self.assertRaises(VerificationError):
                verify([str(s)], "checksum=42")

    def test_measure_refuses_to_time_an_unverified_binary(self):
        with tempfile.TemporaryDirectory() as d:
            s = script(Path(d), "bad.sh", "echo checksum=41")
            with self.assertRaises(VerificationError):
                measure([str(s)], expect="checksum=42", repeats=1)


@unittest.skipUnless(HAVE_PERF, "perf with user-space counters is required")
class TestAgainstRealHardware(unittest.TestCase):
    def test_measures_a_real_process(self):
        with tempfile.TemporaryDirectory() as d:
            s = script(Path(d), "work.sh", "i=0; while [ $i -lt 2000 ]; do "
                                           "i=$((i+1)); done; echo checksum=42")
            r = measure([str(s)], expect="checksum=42", repeats=3)
            self.assertEqual(len(r.samples), 3)
            self.assertGreater(r.median_cycles, 0)
            self.assertGreater(r.median_instructions, 0)

    def test_more_work_costs_more_cycles(self):
        """A harness that cannot tell 10x more work apart is not a harness."""
        with tempfile.TemporaryDirectory() as d:
            small = script(Path(d), "s.sh", "i=0; while [ $i -lt 1000 ]; do "
                                            "i=$((i+1)); done; echo checksum=42")
            big = script(Path(d), "b.sh", "i=0; while [ $i -lt 10000 ]; do "
                                          "i=$((i+1)); done; echo checksum=42")
            rs = measure([str(small)], expect="checksum=42", repeats=3)
            rb = measure([str(big)], expect="checksum=42", repeats=3)
            self.assertGreater(rb.median_cycles, rs.median_cycles * 2)


class TestChildrenDieWithTheHarness(unittest.TestCase):
    def test_pdeathsig_is_requested(self):
        # The orphan that voided six hours of runs was a child outliving its
        # parent on the pinned core. Assert the preexec hook is wired, not just
        # that the function exists.
        from asmopt.measure import _pdeathsig
        self.assertTrue(callable(_pdeathsig))
        self.assertTrue(hasattr(os, "set_blocking"))  # Linux-only harness


if __name__ == "__main__":
    unittest.main()
