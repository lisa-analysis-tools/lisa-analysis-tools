"""Small host tests for the Run 2 catalogue driver. No generators or data bricks."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
import emri_run2_sweep as sweep

sys.path.pop(0)


@pytest.mark.parametrize("index", range(8))
def test_proposals_cover_s1_in_physical_coordinates(index):
    theta = tuple(np.linspace(2, 4, len(sweep.ms.EMRI_NAMES)))
    src = SimpleNamespace(theta=theta, index=index)
    pilot, steps = sweep.proposals(src, "pilot")
    remaining, other = sweep.proposals(src, "remaining")
    assert steps == other
    assert pilot[0] == remaining[0] == ("reference", 0, list(theta))
    actual = {(s, d): row for d, s, row in pilot[1:] + remaining[1:]}
    assert len(pilot) == 3 and len(actual) == 30
    rng = np.random.default_rng(steps["seed"])
    names = list(sweep.h.EMRI_SCAN)
    ix = [sweep.ms.EMRI_NAMES.index(k) for k in names]
    sigmas = np.array([steps["printed_steps"][k] for k in names])
    rng.normal(size=len(ix))
    for scale in [1, 10]:
        for j, k in enumerate(names):
            expected = np.array(theta)
            expected[ix[j]] += scale * sigmas[j]
            np.testing.assert_array_equal(actual[scale, k], expected)
        for k in range(3):
            expected = np.array(theta)
            expected[ix] += scale * sigmas * rng.normal(size=len(ix)) / np.sqrt(len(ix))
            np.testing.assert_array_equal(actual[scale, f"random {k}"], expected)


def test_fields_require_raw_segment_labels_and_snapshot():
    grid = SimpleNamespace(bin_lo=9, duration=86400, start=[0, 4], num_freqs=3, t0=17.0)
    pix = np.zeros((2, 3, 2, 3), complex)
    f = np.full(2, 9.0 / 86400)
    t = np.full(2, grid.t0)
    snap = sweep.fields((pix, f, t), grid)
    sweep.fields((pix, np.full(2, 9 * (1.0 / 86400)), t), grid)
    for args in [(pix[:, :, :1], f, t), (pix, f, t + 0.1), (pix, f + 1 / 86400, t), (pix, f[0], t)]:
        with pytest.raises(ValueError, match="Unaligned"):
            sweep.fields(args, grid)
    pix[0] = 4
    t[0] = 0
    assert not snap[0].any() and np.all(snap[2] == 17.0)
    with pytest.raises(ValueError, match="Nonfinite"):
        sweep.fields((pix * np.nan, f, snap[2]), grid)


def test_batch_compares_in_both_orders_and_exposes_a_bad_row():
    grid = SimpleNamespace(bin_lo=9, duration=86400, start=[0], num_freqs=2, t0=17.0)

    def gen(x):
        x = np.atleast_1d(x)
        gen.last_reason = np.where(x == 1, "heterodyned", "drift")
        return (
            np.broadcast_to(x[:, None, None, None], (len(x), 3, 1, 2)),
            np.full(len(x), 9 / 86400),
            np.full(len(x), grid.t0),
        )

    rows = [("reference", 0, [0]), ("x", 1, [1]), ("y", 1, [2])]
    single = {i: sweep.fields(gen(i), grid) for i in [1, 2]}
    records = []
    sweep.check_batch(
        gen,
        grid,
        rows,
        single,
        lambda result=None: None,
        {},
        "p",
        records.append,
        {1: "heterodyned", 2: "drift"},
    )
    assert [r["identical"] for r in records] == [[True, True]] * 2
    assert all(r["route_equal"] for r in records)
    single[2][0][0, 1, 0, 0] = 0
    records.clear()
    sweep.check_batch(gen, grid, rows, single, lambda result=None: None, {}, "p", records.append)
    assert [r["identical"] for r in records] == [[True, False], [False, True]]


def test_table_bytes_minimum_one_segment_can_exceed_budget():
    table = np.empty((1, 3, 3, 3, 7), np.complex64)
    corr = SimpleNamespace(
        segment_mode=np.array([0, 1, 2]),
        tables=table,
        nodes=[1, 2, 3],
        max_elements=64,
        _step=1,
        max_width=192,
    )
    grid = SimpleNamespace(nperseg=16, duration=64)
    het = SimpleNamespace(_reference=(np.empty((1, 3, 3, 7), complex),))
    got = sweep.table_metadata(corr, het, grid, 3, 10)
    assert got["segment_counts"] == [1, 1, 1] and got["tail_has_exact"]
    assert got["table_bytes"] == got["array_bytes"]["tables"] == table.nbytes
    assert got["min_block_exceeds_target"] and got["elements_per_day"] == 144
    assert got["bandwidth_hz"] == 7 / 64


def test_counts_copies_device_modes_explicitly():
    class DeviceModes:
        def __array__(self, *args, **kwargs):
            raise TypeError("CuPy disallows implicit conversion")

        def get(self):
            return np.array([[1, 0, 2], [2, 1, 2]], dtype=np.int8)

    assert sweep.counts(DeviceModes()) == [1, 2, 3]


def test_legacy_factory_allows_array_only_and_current_factory_receives_selector():
    def legacy(wf):
        return wf

    def current(wf, correction_backend="auto"):
        return wf

    assert sweep.correction_options(legacy, "array") == {}
    assert sweep.correction_options(legacy, "auto") == {}
    for backend in ("native", "jax"):
        with pytest.raises(ValueError, match="legacy"):
            sweep.correction_options(legacy, backend)
    for backend in ("array", "auto", "jax", "native"):
        assert sweep.correction_options(current, backend) == {"correction_backend": backend}


def test_evaluate_fences_the_actual_output_before_host_snapshot():
    grid = SimpleNamespace(bin_lo=9, duration=86400, start=[0], num_freqs=2, t0=17.0)
    fields = np.zeros((1, 3, 1, 2)), np.array([9 / 86400]), np.array([17.0])
    calls = []

    def fence(result=None):
        calls.append(result)
        if result is not None:
            result[0][:] = 4

    out, _ = sweep.evaluate(lambda: fields, (), grid, fence)
    assert len(calls) == 2 and calls[0] is None and calls[1] is fields
    assert np.all(out[0] == 4)


def test_scratch_direct_reference_preserves_saved_pixels_and_existing_file(tmp_path):
    pixels = np.arange(18, dtype=np.complex128).reshape(3, 2, 3) * (1 + 1j)
    path = tmp_path / "direct3-reference.npy"
    sweep.save_direct_reference(path, pixels)
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), pixels)
    with pytest.raises(FileExistsError):
        sweep.save_direct_reference(path, np.zeros_like(pixels))
