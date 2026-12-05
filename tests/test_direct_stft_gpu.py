"""Box gate: ``lisatools.direct_stft`` on CuPy equals it on NumPy (every test skipped without CuPy
and a CUDA device).

First, on its own, the call most likely to differ between the two libraries: ``cupyx.scatter_add``
as ``stft._add_at`` makes it, with complex128 values and a tuple of broadcast index arrays
(``_accumulate``), with float64 values (``_full_cadence``) and with a scalar value
(``direct_stft``'s count of cells per (row, segment)). Then on the synthetic fixtures and the
three grids of ``tests/_direct_stft_synthetic.py``: ``dense_stft``, ``transform_cells`` on the
hand-made table of ``test_direct_stft_executor`` that mixes full-cadence and decimated cells of two
FFT lengths with crossfades, and ``direct_stft`` at 1e-4, each equal to the NumPy result to 1e-12
(relative L2 per (row, segment)); a row alone and inside a batch, in both orders, equal on the
device to 1e-13 (atomic adds have no fixed order on a GPU: equal to rounding, not bitwise).

Never run on a GPU. Dry-run once with NumPy standing in for CuPy: all 7 pass in 45 s, 2.8 GB of
host memory with both sides on the host (on the box the CuPy side is on the device).

    python -m pytest tests/test_direct_stft_gpu.py -q
"""

from __future__ import annotations

import unittest
from dataclasses import fields

import numpy as np

from lisatools.direct_stft import (
    CellTable,
    CubicTracks,
    cubic_tracks,
    dense_stft,
    direct_stft,
    knot_summary,
    margins,
    stft,
    transform_cells,
)
from lisatools.utils.utility import asnumpy

try:
    from tests._direct_stft_synthetic import DAY, grids, merger_tracks
    from tests.test_direct_stft_executor import CUTS, TOL, _cuts_cells, _select
except ImportError:  # direct invocation from inside tests/
    from _direct_stft_synthetic import DAY, grids, merger_tracks
    from test_direct_stft_executor import CUTS, TOL, _cuts_cells, _select


def _device():
    """CuPy when it imports and a CUDA device answers, else None."""
    try:
        import cupy

        if cupy.cuda.runtime.getDeviceCount() < 1:
            return None
        cupy.zeros(1).sum().item()  # a context and a kernel launch
        return cupy
    except Exception:  # noqa: BLE001  (no CuPy, no driver, no device)
        return None


cp = _device()
needs_device = unittest.skipUnless(cp is not None, "needs CuPy and a CUDA device")

#: Three rows of different duration (the longest in the middle) and the tolerance of the direct
#: path, as in the core tests.
T_MERGE, T_START = (5.3 * DAY, 6.1 * DAY, 4.2 * DAY), (1.5 * DAY, 0.4 * DAY, 3.1 * DAY)
DIRECT_TOL = 1e-4
#: A (row, segment) is compared against the larger of its own NumPy norm and this fraction of its
#: row's largest: segments with nothing but the last ringing of a spline do not count.
FLOOR = 1e-13


def _fixtures():
    return {
        "hard start, 3 rows": merger_tracks(T_MERGE, T_START),
        "onset and null": merger_tracks(T_MERGE, T_START, onset=0.2 * DAY, null=3 * DAY),
    }


def _fit(nodes, xp):
    """The same host fit on either module (the coefficients are bitwise the same)."""
    return cubic_tracks(nodes.knots, nodes.envelope, nodes.phase, nodes.row, nodes.family, xp=xp)


def _to_device(value):
    """Host tracks or cell table -> the same on CuPy."""
    if isinstance(value, CellTable):
        return CellTable(*(cp.asarray(getattr(value, f.name)) for f in fields(CellTable)))
    return CubicTracks(
        knots=cp.asarray(value.knots),
        envelope=tuple(cp.asarray(a) for a in value.envelope),
        phase=tuple(cp.asarray(a) for a in value.phase),
        row=cp.asarray(value.row),
        family=cp.asarray(value.family),
        num_rows=value.num_rows,
    )


def _worst_relative(got, want):
    """Largest relative L2 difference over the (row, segment) pairs of two templates (either
    module)."""
    got, want = asnumpy(got), asnumpy(want)
    err = np.sqrt(np.sum(np.abs(got - want) ** 2, axis=(1, 3)))
    norm = np.sqrt(np.sum(np.abs(want) ** 2, axis=(1, 3)))
    scale = np.maximum(norm, FLOOR * norm.max(axis=1, keepdims=True))
    return float(np.max(np.where(scale > 0, err / np.where(scale > 0, scale, 1.0), err)))


@needs_device
class AddAtOnDeviceTest(unittest.TestCase):
    """``stft._add_at`` (``cupyx.scatter_add``) against ``np.add.at``, repeated indices included,
    in the layouts of the executor. Run first: the core's other paths all rely on it."""

    def setUp(self):
        self.rng = np.random.default_rng(8)

    def check(self, out, index, values, exact=False):
        """``_add_at`` on host copies against device copies; ``index`` a tuple of arrays or one
        array, ``values`` an array or a Python scalar (passed as it is)."""
        want = out.copy()
        stft._add_at(want, index, values)
        got = cp.asarray(out)
        if isinstance(index, tuple):
            device_index = tuple(cp.asarray(i) for i in index)
        else:
            device_index = cp.asarray(index)
        device_values = values if np.isscalar(values) else cp.asarray(values)
        stft._add_at(got, device_index, device_values)
        if exact:
            np.testing.assert_array_equal(cp.asnumpy(got), want)
        else:
            np.testing.assert_allclose(cp.asnumpy(got), want, rtol=0, atol=1e-13 * abs(want).max())

    def test_complex128_values_tuple_of_broadcast_indices(self):
        """``_accumulate``: ``out[row, channel, segment, bins] += values`` with (C, 1, 1),
        (1, nch, 1), (C, 1, 1), (C, 1, M) indices and (C, nch, M) complex values; several cells
        of one (row, segment) and bins repeated within a cell."""
        C, nch, M = 60, 3, 32
        out = self.rng.normal(size=(4, nch, 6, 50)) * (1 + 0j)
        index = (
            self.rng.integers(0, 4, (C, 1, 1)),
            np.arange(nch)[None, :, None],
            self.rng.integers(0, 6, (C, 1, 1)),
            self.rng.integers(0, 50, (C, 1, M)),
        )
        values = self.rng.normal(size=(C, nch, M)) + 1j * self.rng.normal(size=(C, nch, M))
        self.check(out, index, values)

    def test_float64_values(self):
        """``_full_cadence``: ``buffer[pair, channel, n] += values``, (P, 1), (nch,), (P, 1)."""
        P, nch = 500, 3
        index = (
            self.rng.integers(0, 7, (P, 1)),
            np.arange(nch),
            self.rng.integers(0, 64, (P, 1)),
        )
        self.check(np.zeros((7, nch, 64)), index, self.rng.normal(size=(P, nch)))

    def test_scalar_value(self):
        """``direct_stft``: ``number[pair] += 1.0``, the count of cells per pair (exact)."""
        pair = self.rng.integers(0, 20, 300)
        self.check(np.zeros(21), (pair,), 1.0, exact=True)
        self.check(np.zeros(21), pair, 1.0, exact=True)  # a bare array, as direct_stft passes it


@needs_device
class CoreOnDeviceTest(unittest.TestCase):
    """The core on CuPy against the core on NumPy, on the synthetic fixtures and three grids."""

    RTOL = 1e-12

    @classmethod
    def setUpClass(cls):
        cls.grids = grids()
        cls.fixtures = _fixtures()

    def cases(self):
        for name, nodes in self.fixtures.items():
            host, device = _fit(nodes, np), _fit(nodes, cp)
            for key, grid in self.grids.items():
                yield f"{name}, {key}", host, device, grid

    def test_dense_stft(self):
        for label, host, device, grid in self.cases():
            with self.subTest(label):
                worst = _worst_relative(dense_stft(device, grid), dense_stft(host, grid))
                self.assertLessEqual(worst, self.RTOL, f"{label}: worst segment {worst:.1e}")

    def test_transform_cells_on_a_mixed_table(self):
        """Full-cadence cells and decimated cells of two FFT lengths per segment, crossfaded
        (``test_direct_stft_executor``'s ``_cuts_cells``); also the per-cell energies the check
        reads."""
        table = margins.design_crossfade(TOL)[1]
        for label, host, device, grid in self.cases():
            with self.subTest(label):
                summary = knot_summary(host)
                cells = _cuts_cells(summary, grid, CUTS, decimate=True)
                self.assertTrue(np.any(cells.D > 1) and np.any(cells.D == 1))
                want, want_info = transform_cells(host, summary, grid, cells, table)
                got, got_info = transform_cells(
                    device, knot_summary(device), grid, _to_device(cells), cp.asarray(table)
                )
                worst = _worst_relative(got, want)
                self.assertLessEqual(worst, self.RTOL, f"{label}: worst segment {worst:.1e}")
                for key in ("energy", "band_energy"):
                    np.testing.assert_allclose(
                        cp.asnumpy(got_info[key]), want_info[key], rtol=self.RTOL, atol=0,
                        err_msg=f"{label}: {key}",
                    )  # fmt: skip

    def test_direct_stft(self):
        """At 1e-4. The plan is discrete: when the counters differ, a decision near its
        threshold went the other way (an energy or a band rounded differently), which the
        message says before any comparison of templates."""
        keys = ("cells", "redone", "check_rounds", "evaluations", "full_buffers")
        for label, host, device, grid in self.cases():
            with self.subTest(label):
                host_stats, device_stats = {}, {}
                want = direct_stft(host, grid, DIRECT_TOL, stats=host_stats)
                got = direct_stft(device, grid, DIRECT_TOL, stats=device_stats)
                plans = [tuple(stats[k] for k in keys) for stats in (host_stats, device_stats)]
                self.assertEqual(plans[1], plans[0], f"{label}: the plans differ, {keys}")
                worst = _worst_relative(got, want)
                self.assertLessEqual(worst, self.RTOL, f"{label}: worst segment {worst:.1e}")


@needs_device
class BatchOnDeviceTest(unittest.TestCase):
    """A row alone and inside a batch (both orders), on the device: equal to 1e-13."""

    RTOL = 1e-13

    def test_rows_alone_and_in_both_orders(self):
        host = _fit(merger_tracks(T_MERGE, T_START), np)
        runs = {f"row {r} alone": [r] for r in range(3)}
        runs["reversed"] = [2, 1, 0]
        all_grids = grids()
        for key in ("tukey", "hann_hop4"):
            grid = all_grids[key]
            batch = {
                "dense": dense_stft(_to_device(host), grid),
                "direct": direct_stft(_to_device(host), grid, DIRECT_TOL),
            }
            for name, rows in runs.items():
                part = _to_device(_select(host, rows))
                mine = {
                    "dense": dense_stft(part, grid),
                    "direct": direct_stft(part, grid, DIRECT_TOL),
                }
                for path in ("dense", "direct"):
                    for i, r in enumerate(rows):
                        with self.subTest(grid=key, run=name, path=path, row=r):
                            worst = _worst_relative(mine[path][i : i + 1], batch[path][r : r + 1])
                            self.assertLessEqual(worst, self.RTOL, f"worst segment {worst:.1e}")


if __name__ == "__main__":
    unittest.main()
