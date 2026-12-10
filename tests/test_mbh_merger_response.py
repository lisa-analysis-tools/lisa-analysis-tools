"""Finite response support, batch placement and exact merger-segment correction contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from lisatools.sources.bbh import merger_response as mr
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform
from tests.test_mbh_native_heterodyne import Waveform, exact


def test_partial_support_and_outside_window():
    wf = SimpleNamespace(
        dt=5.0,
        data_t0=100.25,
        waveform_t0=100.25,
        buffer_time=15000.0,
        tdi_buffer_time=600.0,
        domain_settings=SimpleNamespace(N=10),
        detector_frame_delay=lambda *a: np.array([0.0]),
    )
    theta = tuple(np.array([1.0e5]) for _ in range(10)) + (np.array([0.0]),)
    # Force entirely disjoint detector support. The local receiver must never be reached.
    assert mr.project_merger(wf, theta, None, None, [150.25, 300.25], None, None) is None
    assert mr.project_merger(wf, theta, None, None, [40.25, 95.25], None, None) is None
    # True output support starts inside the observation and ends after the observation.
    t = wf.data_t0 + 5 * np.arange(10)
    xyz = np.broadcast_to(np.arange(10.0), (1, 3, 10))
    wf._merger_receiver = SimpleNamespace(_apply_response=lambda *a, **k: (t[None], xyz))
    out = SimpleNamespace(
        x=np.array([[80.0, 180.0]]), eval_tdi=lambda ts, **k: np.zeros((2, 3, len(ts)))
    )
    with (
        patch.object(mr, "_uniform_labels", return_value=np.arange(4.0)),
        patch.object(mr, "_polarizations", return_value=(0.0, 0.0)),
    ):
        result = mr.project_merger(
            wf, theta, None, SimpleNamespace(output=out), [120.25, 200.25], None, None
        )
    assert (result.first, result.stop) == (4, 10)
    np.testing.assert_array_equal(result.xyz, xyz[0, :, 4:])


def test_partial_segment_extension_and_reordered_singletons():
    wf = SimpleNamespace(data_t0=100.25, dt=5.0, nperseg=4)
    t = wf.data_t0 + wf.dt * np.arange(4)
    a = (t, np.ones((3, 4)), mr.MergerSamples(3, np.full((3, 3), 7.0)))
    b = (t + 40.0, np.ones((3, 4)) * 2, None)
    got = mr.assemble_rows(wf, [b, a, b])
    for i, row in enumerate((b, a, b)):
        clock, xyz = mr.assemble_rows(wf, [row])
        np.testing.assert_array_equal(got[0][i, : clock.size], clock[0])
        np.testing.assert_array_equal(got[1][i, :, : clock.size], xyz[0])
        assert not got[1][i, :, clock.size :].any()
    np.testing.assert_array_equal(got[1][1, 0], [1, 1, 1, 7, 7, 7, 0, 0])


def test_scalar_and_vector_clock_overrides():
    args = (5.0,) * 6
    kw = dict(
        inclination=1.0,
        psi=1.0,
        ra=1.0,
        dec=1.0,
        merger_time=np.array([4.0, 1.0, 4.0]),
        t_min=np.array([-3.0, -1.0, -3.0]),
        T=65.0,
    )
    rows = list(mr.source_rows(args, kw))
    assert [(a[-1].item(), k["t_min"].item(), k["T"]) for a, k in rows] == [
        (4, -3, 65),
        (1, -1, 65),
        (4, -3, 65),
    ]


class FakeMerger(Waveform):
    merger_response = "production"
    buffer_time = 15000.0

    def _production_tracks(self, theta, runtime):
        x = theta[0].item()
        tr = super().build_tdi_tracks(x, merger_time=theta[-1].item())
        pos = int(27 + x * 20)
        return tr, mr.MergerSamples(pos, np.full((3, 24), 2 + x))

    def __call__(self, *args, **kwargs):
        from lisatools.reftemplate import segment_grid

        theta, runtime = next(mr.source_rows(args, kwargs))
        tr, m = self._production_tracks(theta, runtime)
        t = self.get_dense_times(tr.eval_times[:1])[0]
        live = (t >= tr.output.x[0, 0]) & (t <= tr.output.x[0, -1])
        signal = np.zeros((3, t.size))
        if live.any():
            signal[:, live] = tr.output.eval_tdi(t[live]).sum(axis=0)
        first = round((t[0] - self.data_t0) / self.dt)
        m.write(first, signal)
        return (
            segment_grid(self).transform(signal.reshape(3, -1, self.nperseg))[None],
            np.array([self.freq_min]),
            t[:1],
        )


def test_bounded_native_identity_moving_patch_and_exact_fallback():
    wf = FakeMerger()

    def args(x):
        return (np.asarray(x),) + (np.array(0.0),) * 10

    tpl = mbh_heterodyned_template(wf, method="native_hermite", correction_backend="array")
    tpl.set_reference(*args(0.0))
    h0 = tpl(*args(0.0))
    for got, want in zip(h0, exact(wf, *args(0.0)), strict=True):
        np.testing.assert_array_equal(got, want)
    expected = tpl(*args(0.5))
    assert tpl.last_heterodyned.tolist() == [True]
    np.testing.assert_allclose(
        expected[0][:, :, :2], exact(wf, *args(0.5))[0][:, :, :2], rtol=1e-12, atol=1e-12
    )
    duplicate = tpl(*args([0.5, 0, 0.5]))
    for field, (mixed, zero) in enumerate(zip(expected, h0, strict=True)):
        np.testing.assert_array_equal(duplicate[field], np.concatenate([mixed, zero, mixed]))
    # A proposal on a wholly disjoint mode span takes the corrected full waveform.
    moved = (*args(0.5)[:-1], np.asarray(30.0))
    result = tpl(*moved)
    assert tpl.last_reason.tolist() == ["span"]
    for got, want in zip(result, tpl.fallback(*moved), strict=True):
        np.testing.assert_array_equal(got, want)


def test_empty_reference_can_route_a_later_in_window_proposal():
    wf = FakeMerger()
    tpl = mbh_heterodyned_template(wf, method="native_hermite", correction_backend="array")
    params = (np.array(0.0),) * 10
    tpl.set_reference(*params, np.array(1000.0))
    empty = tpl.fallback(*params, np.array(1000.0))
    assert not empty[0].any()
    got = tpl(*params, np.array(0.0))
    assert tpl.last_reason.tolist() == ["span"]
    for field, want in zip(got, exact(wf, *params, np.array(0.0)), strict=True):
        np.testing.assert_array_equal(field, want)


def test_incompatible_track_consumers_fail_explicitly():
    wf = FakeMerger()
    for options in (
        {},
        dict(method="native_hermite", response_grid=lambda *a: None),
        dict(method="native_hermite", correction_backend="jax"),
    ):
        with pytest.raises(ValueError, match="full-knot native_hermite"):
            mbh_heterodyned_template(wf, **options)
    with pytest.raises(ValueError, match="summed XYZ"):
        PhenomTHMTDIOnFlyWaveform.build_tdi_tracks(wf)
    wf.node_grid = lambda times, *args: times[::4]
    with pytest.raises(ValueError, match="full-knot native_hermite"):
        mbh_heterodyned_template(wf, method="native_hermite")
