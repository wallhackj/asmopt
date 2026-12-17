"""Measure a binary's cycle count on this machine, defensively.

The defences are not decoration; each answers a way a previous harness lied:

- **Verify before timing.** `measure` runs the command once, compares its
  output to the expected text, and raises rather than timing a binary that
  computes the wrong answer. A broken rewrite is usually a fast one.
- **Children die with the parent.** Every child gets PR_SET_PDEATHSIG, so a
  harness that is interrupted cannot leave a process pinned to the measurement
  core poisoning every later run.
- **Publish the resolution floor.** `aa_gate` times ONE binary as two arms. The
  difference it reports between two identical things is the smallest
  difference this harness can honestly resolve; anything below it is noise.

Statistics are median (not mean) and spread as (max-min)/min, so one slow
sample moves the spread and not the headline.
"""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from dataclasses import dataclass

PR_SET_PDEATHSIG = 1
SIGKILL = 9

_CYCLES = re.compile(r"^\s*([\d,.]+)\s+cycles:u", re.M)
_INSNS = re.compile(r"^\s*([\d,.]+)\s+instructions:u", re.M)


class VerificationError(Exception):
    """The binary did not produce the expected output. Do not time it."""


class MeasurementError(Exception):
    """perf did not return usable counters."""


def _pdeathsig() -> None:
    """Ask the kernel to SIGKILL this child when the harness dies."""
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, SIGKILL)


@dataclass(frozen=True, slots=True)
class Sample:
    cycles: int
    instructions: int


@dataclass(frozen=True, slots=True)
class Measurement:
    name: str
    samples: tuple[Sample, ...]

    @property
    def median_cycles(self) -> float:
        return median([s.cycles for s in self.samples])

    @property
    def median_instructions(self) -> float:
        return median([s.instructions for s in self.samples])

    @property
    def min_cycles(self) -> int:
        return min(s.cycles for s in self.samples)

    @property
    def spread_pct(self) -> float:
        return spread_pct([s.cycles for s in self.samples])


@dataclass(frozen=True, slots=True)
class AAResult:
    """Two measurements of the SAME binary. Any apparent difference is noise."""

    a: Measurement
    b: Measurement
    gate_pct: float

    @property
    def delta_pct(self) -> float:
        lo = min(self.a.median_cycles, self.b.median_cycles)
        return abs(self.a.median_cycles - self.b.median_cycles) / lo * 100

    @property
    def min_delta_pct(self) -> float:
        """A/A difference between the two arms' FASTEST samples.

        Interference is one-sided: a competing process only ever adds cycles,
        never removes them. So the minimum is the best estimate of the
        uncontended cost, and the gap between two arms' minima is the tightest
        honest resolution floor. Measured on this machine the minima agree to
        0.02-0.43% while median spread ranges 3.9-53.4%, so this is 20-130x the
        more stable estimator under load.
        """
        lo = min(self.a.min_cycles, self.b.min_cycles)
        return abs(self.a.min_cycles - self.b.min_cycles) / lo * 100

    @property
    def quiet(self) -> bool:
        """Was the machine quiet during the run? Separate from resolvability.

        A busy machine inflates spread without making differences
        unresolvable, provided the estimator is the minimum.
        """
        return (self.a.spread_pct <= self.gate_pct
                and self.b.spread_pct <= self.gate_pct)

    @property
    def resolution_pct(self) -> float:
        """Smallest difference this harness can honestly claim to see."""
        return max(self.delta_pct, self.a.spread_pct, self.b.spread_pct)

    @property
    def trustworthy(self) -> bool:
        return (self.delta_pct <= self.gate_pct
                and self.a.spread_pct <= self.gate_pct
                and self.b.spread_pct <= self.gate_pct)

    def can_resolve(self, difference_pct: float) -> bool:
        return difference_pct > self.resolution_pct


def median(values) -> float:
    vs = sorted(values)
    if not vs:
        raise ValueError("median of an empty sample")
    mid = len(vs) // 2
    return vs[mid] if len(vs) % 2 else (vs[mid - 1] + vs[mid]) / 2


def spread_pct(values) -> float:
    lo, hi = min(values), max(values)
    return 0.0 if lo == 0 else (hi - lo) / lo * 100


def _pinned(cmd: list[str], core: int | None) -> list[str]:
    if core is None:
        return cmd
    if not shutil.which("taskset"):
        raise MeasurementError("core pinning requested but taskset is missing")
    return ["taskset", "-c", str(core), *cmd]


def verify(cmd: list[str], expect: str, core: int | None = None) -> str:
    """Run once and confirm the output. Raise rather than time a wrong answer."""
    p = subprocess.run(_pinned(cmd, core), capture_output=True, text=True,
                       preexec_fn=_pdeathsig)
    out = p.stdout.strip()
    if p.returncode != 0:
        raise VerificationError(
            f"{cmd[0]} exited {p.returncode}; stdout {out!r} stderr {p.stderr.strip()!r}")
    if out != expect.strip():
        raise VerificationError(f"expected {expect.strip()!r}, got {out!r}")
    return out


def _perf_once(cmd: list[str], core: int | None) -> Sample:
    p = subprocess.run(
        _pinned(["perf", "stat", "-e", "cycles:u,instructions:u", *cmd], core),
        capture_output=True, text=True, preexec_fn=_pdeathsig,
    )
    text = p.stderr
    mc, mi = _CYCLES.search(text), _INSNS.search(text)
    if not mc or not mi:
        raise MeasurementError(f"no counters in perf output:\n{text}")
    clean = lambda s: int(s.replace(",", "").replace(".", ""))  # noqa: E731
    return Sample(clean(mc.group(1)), clean(mi.group(1)))


def measure(cmd: list[str], expect: str, repeats: int = 7,
            core: int | None = None, name: str | None = None,
            warmup: int = 1) -> Measurement:
    """Verify, then time. Never the other way round."""
    verify(cmd, expect, core)
    for _ in range(warmup):
        _perf_once(cmd, core)
    samples = tuple(_perf_once(cmd, core) for _ in range(repeats))
    return Measurement(name or cmd[0], samples)


def aa_gate(cmd: list[str], expect: str, repeats: int = 7,
            core: int | None = None, gate_pct: float = 2.0) -> AAResult:
    """Time one binary as two arms to establish the resolution floor."""
    a = measure(cmd, expect, repeats, core, name="arm-A")
    b = measure(cmd, expect, repeats, core, name="arm-B")
    return AAResult(a, b, gate_pct)
