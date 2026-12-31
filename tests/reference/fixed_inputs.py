"""R2: shared pieces of the fixed-input numerics tests.

Each engine has one test module, ``tests/reference/test_<engine>.py``, with a
``compute()`` that evaluates the production path on fixed parameters and synthetic
data and returns ``{name: values}``. The committed values are
``tests/data/reference/numerics_<engine>.json``, together with the versions and the
machine that made them. Regenerate them, after a reviewed change of the numbers::

    python -m tests.reference.fixed_inputs --write noise gb sobbh mbh emri_orbit emri

Tolerance: 1e-12 relative on the machine and versions of the record, looser elsewhere
(``RTOL_ELSEWHERE``; all packages compile with ``-march=native``, so another processor
rounds differently). No second machine has run these tests yet.

The strict tolerance also catches a change of rounding: computing the same time or phase
in another order moves the GB and SOBBH numbers by up to 1e-6. Such a failure is a reason to
look, not proof of a mistake.
"""

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "tests", "data", "reference")
ENGINES = ("noise", "gb", "sobbh", "mbh", "emri_orbit", "emri")

RTOL_SAME_MACHINE = 1e-12
#: Set from how far a change of rounding alone moves each record. Parameters changed in
#: their last digit: GB 2e-7, SOBBH 3e-8, MBH 8e-11. The GB control points moved by a
#: millisecond: 1e-6, in the source at 1.3 mHz. The phases are differences of numbers near
#: 1e7 rad, and at low frequency the quiet X + Y + Z combination magnifies what is left.
RTOL_ELSEWHERE = {"noise": 1e-9, "gb": 1e-5, "sobbh": 1e-6, "mbh": 1e-7,
                  "emri_orbit": 1e-8, "emri": 1e-8}

#: What the stock builders import, as in the R1 records.
NEEDS = ("eryn", "gbgpu", "bbhx", "few", "phentax", "mpi4py", "mojito")

#: The outside packages that can move the last digits. phentax does not carry its commit in
#: the version, so that is read separately.
_OUTSIDE = ("numpy", "scipy", "numba", "jax", "jaxlib", "phentax", "astropy")
#: Our own compiled packages: recorded, but another version does not loosen the tolerance.
_OURS = ("gbgpu", "bbhx", "gpubackendtools", "eryn", "fastemriwaveforms")


def _processor():
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        with open("/proc/cpuinfo") as fh:
            return next(line.split(":", 1)[1].strip() for line in fh if "model name" in line)
    except Exception:
        return platform.processor() or "unknown"


def machine():
    """The versions and the platform that a record depends on."""
    out = {"platform": f"{platform.system()}-{platform.machine()}", "processor": _processor(),
           "python": platform.python_version()}
    for name in _OUTSIDE + _OURS:
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
            continue
        out[name] = dist.version
        if name == "phentax":
            source = json.loads(dist.read_text("direct_url.json") or "{}")
            out["phentax_commit"] = source.get("vcs_info", {}).get("commit_id")
    return out


def scaled(values, scale):
    """Values compared against ``scale`` instead of their own size.

    For numbers that can pass through zero, such as ``<d|h>``: the rounding error of
    an inner product is relative to the norms of the two signals.
    """
    return {"values": np.asarray(values, dtype=float),
            "scale": np.broadcast_to(np.asarray(scale, dtype=float), np.shape(values))}


def elsewhere(values, rtol):
    """Values, or the result of :func:`scaled`, with a tolerance of their own on another machine.

    ``None``: not compared there. For what depends on the steps of an adaptive integrator. The
    steps react to rounding, so another processor takes other ones, along the same orbit.
    """
    entry = values if isinstance(values, dict) else scaled(values, np.abs(values))
    return {**entry, "elsewhere": rtol}


def norms(array, axis=-1):
    """Root sum of squares along ``axis``: a short summary that keeps the dynamic range."""
    return np.sqrt(np.sum(np.abs(np.asarray(array)) ** 2, axis=axis))


# ---- inputs

#: Start of the data on the mission clock, 26 days into the packaged modulation table.
DATA_T0 = 1.0e8

#: ``[Soms_d, Sa_a]`` and ``amp, fk, alpha, f_1, f_2`` of the 9-month run.
PSD_LEVELS = (1.5e-11, 3.0e-15)
GALFOR_LEVELS = (3.26651613e-44, 0.00209278117, 1.18300266, 0.00114556409, 0.000338095297)


def production(branch):
    """The branch settings the 9-month launcher resolves to (the R1 record)."""
    with open(os.path.join(DATA, "resolved_9mo.json")) as fh:
        fields = json.load(fh)["settings"]["branches"][branch]
    # the record keeps floats as text, to hold every digit
    return SimpleNamespace(**{
        k: float(v) if isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d*)?(e[-+]?\d+)?", v) else v
        for k, v in fields.items() if k != "object"})


def wdm_grid(Nf, Nt, dt, edge, t0=0.0, backend="cpu"):
    """A WDM grid with the production band and an edge crop of ``edge`` pixels."""
    from lisatools.domains import WDMSettings

    return WDMSettings(Nf, Nt, dt, t0=t0, min_freq=2.5e-4, max_freq=2.5e-2,
                       min_time=edge * Nf * dt, max_time=(Nt - edge) * Nf * dt,
                       force_backend=backend)


def orbits(Tobs, before=0.0, backend="cpu"):
    """ESA orbits on the usual 50 s grid, but only around the data.

    The default grid covers the whole 8.8-year file and takes 2 GB for each copy. ``before``:
    seconds of signal ahead of the data, for a source that starts at an earlier epoch.
    """
    from lisatools.detector import ESAOrbits

    t = DATA_T0 + np.arange(-86400.0 - before, Tobs + 86400.0, 50.0)
    out = ESAOrbits(t_arr=t, linear_interp_setup=False, force_backend=backend)
    out.t       # configures now: the engines replace the grid of orbits not yet configured
    return out


def noise_backend(wdm):
    """The production noise model on ``wdm``: unequal arms, modulated foreground.

    The six light travel times (s) have a yearly change and a Sagnac split, every 1000 s.
    """
    from lisatools.globalfit.stock.erebor.noise import noise_sensitivity_init_kwargs
    from lisatools.sensitivity import (
        CompositeSensitivityBackend,
        LinkDelayTable,
        UnequalArmInstrumentNoise,
        packaged_galfor_modulation_path,
    )

    t = DATA_T0 + np.arange(0.0, wdm.Tobs + 1000.0, 1000.0)
    base = 8.339 * np.array([1.004, 0.993, 1.002, 1.002, 0.993, 1.004])
    split = 8.339e-5 * np.array([3.1, 0.7, -1.9, 1.9, -0.7, -3.1])
    phase = 2 * np.pi * (t[:, None] / 31558149.76 + np.array([0, 1, 2, 2, 1, 0]) / 3.0)
    delays = LinkDelayTable(t, base + split + 0.05 * np.sin(phase), data_t0=DATA_T0)
    psd = SimpleNamespace(
        instrument_component_cls=UnequalArmInstrumentNoise,
        instrument_component_kwargs=dict(ltts=delays, wdm_psd_method="layer_calibrated"))
    return CompositeSensitivityBackend(wdm, **noise_sensitivity_init_kwargs(
        None, tdi_generation=2, psd=psd,
        galfor_modulation_path=packaged_galfor_modulation_path(), galfor_modulation_t0=DATA_T0))


def draw_noise(covariance, seed):
    """WDM coefficients ``(3, Nf, Nt)`` drawn from a ``(3, 3, Nf, Nt)`` covariance."""
    root = np.linalg.cholesky(np.moveaxis(covariance.real, (0, 1), (-2, -1)))
    z = np.random.default_rng(seed).standard_normal(root.shape[:-1] + (1,))
    return np.moveaxis((root @ z)[..., 0], -1, 0)


def residual(wdm, covariance, tones, seed):
    """Noise from ``covariance`` plus tones ``(amplitude, f0, fdot)``, as a ``WDMSignal``.

    The tones are made in the time domain, so a likelihood is not tested against its own
    template. The three channels are equal and a third of a cycle apart, which leaves
    nothing in the quiet X + Y + Z combination.
    """
    from lisatools.domains import TDSettings, TDSignal, WDMSignal

    rng = np.random.default_rng(seed)
    t = np.arange(wdm.N) * wdm.data_dt
    x = np.zeros((3, wdm.N))
    for amplitude, f0, fdot in tones:
        start = rng.uniform(0, 2 * np.pi) + 2 * np.pi / 3 * np.arange(3)[:, None]
        x += amplitude * np.cos(2 * np.pi * (f0 * t + 0.5 * fdot * t**2) + start)
    signal = TDSignal(x, TDSettings(wdm.N, wdm.data_dt, force_backend="cpu")).wdmtransform(wdm)
    return WDMSignal(signal.arr + draw_noise(covariance, seed + 1000), wdm)


def narrowband_mismatches(a, b, covariance, wdm, f0):
    """``(mm5, mm2)`` of two templates ``(3, Nf_active, Nt_active)`` around ``f0``.

    The bands are those of docs/conventions.md: ``[f0 - 3, f0 + 2]`` layers, and the two
    layers that hold the carrier.
    """
    from lisatools.diagnostic import inner_product
    from lisatools.domains import WDMSettings, WDMSignal
    from lisatools.sensitivity import SensitivityMatrix

    df = wdm.layer_df
    m = int(f0 / df)
    out = []
    for lo, hi in ((f0 - 3 * df, f0 + 2 * df), ((m - 0.5) * df, (m + 1.5) * df)):
        box = WDMSettings(*wdm.args, **{**wdm.kwargs, "min_freq": max(lo, wdm.min_freq),
                                        "max_freq": min(hi, wdm.max_freq)})
        rows = slice(box.ind_min_f - wdm.ind_min_f, box.ind_max_f - wdm.ind_min_f + 1)
        overlap = inner_product(
            WDMSignal(a[:, rows].copy(), box), WDMSignal(b[:, rows].copy(), box),
            psd=SensitivityMatrix(box, covariance[:, :, rows].copy()), normalize=True)
        out.append(1.0 - float(overlap))
    return tuple(out)


def build_lookup_table(folder, time_layers=64):
    """A GB lookup table in ``folder``: the production recipe with a shorter build record.

    Production uses 128 layers, which takes twice as long to build; the record length
    only sets the accuracy of the table.
    """
    from lisatools import wdm_lookup_store as store

    recipe = dict(store.GB_TABLE_RECIPE, time_layers=time_layers)
    nf, dt = store.GB_TABLE_GRID
    path = store.lookup_table_path(None, folder, nf, dt, recipe=recipe)
    return store.build_lookup_table(path, Nf=nf, dt=dt, recipe=recipe)


# ---- records

def record_path(engine):
    return os.path.join(DATA, f"numerics_{engine}.json")


def load(engine):
    with open(record_path(engine)) as fh:
        return json.load(fh)


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return np.asarray(value).tolist()


def write(engine):
    values = importlib.import_module(f"tests.reference.test_{engine}").compute()
    for name, value in values.items():
        numbers = value["values"] if isinstance(value, dict) else value
        if not np.isfinite(numbers).all():
            raise ValueError(f"{engine}: {name} is not finite, nothing written")
    record = {"machine": machine(), "values": {k: _plain(v) for k, v in values.items()}}
    lines = []
    for part, content in record.items():
        inner = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in content.items())
        lines.append(f" {json.dumps(part)}: {{\n{inner}\n }}")
    os.makedirs(DATA, exist_ok=True)
    with open(record_path(engine), "w") as fh:
        fh.write("{\n" + ",\n".join(lines) + "\n}\n")
    print("wrote", os.path.relpath(record_path(engine), ROOT))


# ---- comparison

def differences(old, new, rtol, own_rtol=False):
    """One line per entry of ``old`` that ``new`` does not reproduce.

    ``own_rtol``: an entry that has a tolerance for another machine uses it (:func:`elsewhere`).
    """
    out = [f"{k}: not recorded" for k in new if k not in old]
    for name, want in old.items():
        if name not in new:
            out.append(f"{name}: no longer computed")
            continue
        got, scale, limit = new[name], None, rtol
        if own_rtol and isinstance(got, dict) and "elsewhere" in got:
            limit = got["elsewhere"]
            if limit is None:
                continue
        if isinstance(want, dict):
            scale = np.abs(np.asarray(want["scale"], dtype=float))
            want, got = want["values"], got["values"]
        want, got = np.asarray(want), np.asarray(got)
        if want.shape != got.shape:
            out.append(f"{name}: shape {want.shape} -> {got.shape}")
            continue
        if want.dtype.kind in "biu" and got.dtype.kind in "biu":
            bad, error = want != got, None
        else:
            scale = np.abs(want) if scale is None else scale
            error = np.abs(got - want)
            # ``not <=`` so that a NaN counts as a difference
            bad = ~(error <= limit * scale)
        if bad.any():
            i = tuple(int(j[0]) for j in np.nonzero(bad)) if want.ndim else ()
            size = ""
            if error is not None:
                change = error[bad] / np.maximum(scale[bad], 1e-300)
                size = f", largest relative change {change.max():.3g}"
            out.append(f"{name}: {int(bad.sum())} of {want.size} differ{size}; first at "
                       f"{list(i)}: {want[i]!r} -> {got[i]!r}")
    return out


class ReferenceTest(unittest.TestCase):
    """Compare one engine's ``compute()`` with its record."""

    @classmethod
    def setUpClass(cls):
        missing = [name for name in NEEDS if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest(f"needs {', '.join(missing)}")

    def assert_matches_record(self, engine, values):
        record = load(engine)
        here = machine()
        changed = [f"{k}: {v} -> {here.get(k)}" for k, v in record["machine"].items()
                   if here.get(k) != v]
        loosen = any(not c.startswith(_OURS + ("python",)) for c in changed)
        rtol = RTOL_ELSEWHERE[engine] if loosen else RTOL_SAME_MACHINE
        found = differences(record["values"], {k: _plain(v) for k, v in values.items()}, rtol,
                            own_rtol=loosen)
        if found:
            self.fail(f"{engine}: {len(found)} of {len(record['values'])} entries differ from "
                      f"the record (tolerance {rtol:g})\n  " + "\n  ".join(found[:40])
                      + ("\nmade with other versions or another machine:\n  "
                         + "\n  ".join(changed) if changed else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", nargs="+", choices=ENGINES, metavar="ENGINE",
                        help="regenerate these records: " + " ".join(ENGINES))
    options = parser.parse_args()
    for engine in options.write or ():
        write(engine)
    if not options.write:
        parser.print_help()
