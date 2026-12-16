"""Finite response support, batch placement and exact merger-segment correction contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from lisatools.sources.bbh import merger_response as mr
from lisatools.reftemplate import NativeKnotGrid, segment_grid
from lisatools.sources.bbh.native_heterodyne import NativeHermiteTemplate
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
        patch.object(mr, "_uniform_labels", return_value=(np.arange(4.0), 0)),
        patch.object(mr, "_polarizations", return_value=(0.0, 0.0)),
    ):
        result = mr.project_merger(
            wf, theta, None, SimpleNamespace(output=out), [120.25, 200.25], None, np.array(20)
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


@pytest.mark.parametrize("offset_s", [2.5, 7.5])
def test_cropped_merger_keeps_full_detector_endpoint(offset_s):
    """Reconstructing a late grid label can cross a half-tick at the Run 2 epoch."""
    import jax.numpy as jnp
    from phentax.utils.coarse_graining import generate_uniform_grid
    from phentax.waveform import mass_to_second
    from lisatools.sources.waveformbase import TDPyResponseWaveformBase

    dt, epoch, tc = 5.0, 97729089.327664, 3379830.7405456495
    mass, last = jnp.array([9193841.479431827]), jnp.array([159723])
    mass_s = mass.item() * mr.MTSUN_SI
    params = SimpleNamespace(Mt_end=jnp.array([500.0]), Mdelta_t=dt / (mass * mr.MTSUN_SI),
                             total_mass=mass)
    units, mask = generate_uniform_grid(params.Mt_end - last * params.Mdelta_t - 0.1,
                                        params.Mt_end, params.Mdelta_t, max_steps=last.item() + 1)
    uniform = np.asarray(mass_to_second(units, mass))[np.asarray(mask)]
    data_t0 = uniform[0] + tc + epoch + offset_s

    class IdentityReceiver:
        def get_projections(self, strain, **kwargs):
            self.strain = strain
            self.shift = kwargs["t0_shift_to_data"].item()

        def get_tdi_delays(self, **kwargs):
            return [self.strain.real] * 3

    kernel = IdentityReceiver()
    kernel.dt = dt
    wf = SimpleNamespace(xp=np, dt=dt, waveform_t0=epoch, data_t0=data_t0, buffer_time=15000.0,
                         run_async=False, analysis_domain="TD", tdi_buffer_time=600.0,
                         domain_settings=SimpleNamespace(N=200000), response=kernel,
                         detector_frame_delay=lambda *a: np.array([0.0]))
    wf._apply_response = TDPyResponseWaveformBase._apply_response.__get__(wf)
    wf._merger_receiver = wf
    theta = (np.array([mass.item() / 2]),) * 2 + (np.zeros(1),) * 8 + (np.array([tc]),)

    def polarizations(t):
        return (2 + np.sin(t * 0.02))[None], np.zeros((1, len(t)))

    clock, full = wf._apply_response(uniform, *polarizations(uniform), *theta[-3:])
    full_shift = kernel.shift
    live = np.flatnonzero(full[0, 0])
    support = clock[0, live[[0, -1]]]
    out = SimpleNamespace(x=np.array([[epoch + tc - 1, epoch + tc + 1]]),
                          eval_tdi=lambda ts, **k: np.zeros((1, 3, len(ts))))
    with patch.object(mr, "_polarizations", side_effect=lambda *args: polarizations(args[-1])):
        result = mr.project_merger(wf, theta, None, SimpleNamespace(output=out), support,
                                   params, last)
    ticks = data_t0 + dt * np.arange(result.first, result.stop)
    assert ticks[-1] == pytest.approx(support[-1], abs=1e-7, rel=0)
    assert kernel.shift == pytest.approx(full_shift, abs=1e-7, rel=0)
    indices = np.rint((ticks - clock[0, 0]) / dt).astype(int)
    weight = 0.5 * (1 + np.cos(np.pi * np.clip((abs(ticks - (epoch + tc)) / mass_s - 256) / 256, 0, 1)))
    np.testing.assert_allclose(result.xyz, full[0][:, indices] * weight, rtol=0, atol=1e-10)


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
    rows = list(mr.source_rows(SimpleNamespace(use_reference_time=True), args, kw))
    assert [(a[-1].item(), k["t_min"].item(), k["T"]) for a, k in rows] == [
        (4, -3, 65),
        (1, -1, 65),
        (4, -3, 65),
    ]


class FakeMerger(Waveform, PhenomTHMTDIOnFlyWaveform):
    merger_response = "production"
    buffer_time = 15000.0
    mode_m = None
    tdi_config = SimpleNamespace(nchannels=3)

    def _production_tracks(self, theta, runtime):
        x = theta[0].item()
        freq = runtime.get("ref_freq") if not self.use_reference_time else None
        tr = super().build_tdi_tracks(
            x, merger_time=theta[-1].item(), start_freq=0.0 if freq is None else freq.item()
        )
        tr.parts = None
        pos = int(27 + x * 20 + theta[-1].item() / self.dt)
        if pos >= self.domain_settings.N or pos + 24 <= 0:
            return tr, None
        return tr, mr.MergerSamples(pos, np.full((3, 24), 2 + x))

    def __call__(self, *args, **kwargs):
        t, signal = self.compute_tdi_channels(*args, **kwargs)
        return (
            segment_grid(self).transform(signal.reshape(len(t), 3, -1, self.nperseg)),
            np.full(len(t), self.freq_min),
            t[:, 0],
        )


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("use_reference_time", [False, True])
def test_reference_frequency_cardinality_matches_fallback(configured, use_reference_time):
    wf = FakeMerger()
    wf.use_reference_time = use_reference_time
    params = (np.array(0.0),) * 11
    tpl = mbh_heterodyned_template(wf, method="native_hermite", correction_backend="array")
    tpl.set_reference(*params, ref_freq=np.array(0.001))
    freqs = np.array([0.001, 0.002])
    wf.ref_freq = freqs if configured else None
    options = {} if configured else {"ref_freq": freqs}
    expected_freqs = freqs[:1] if use_reference_time else freqs
    for generate in (wf, tpl, tpl.fallback):
        batch = generate(*params, **options)
        singles = [generate(*params, ref_freq=f[None]) for f in expected_freqs]
        for field, single_field in zip(batch, zip(*singles), strict=True):
            np.testing.assert_array_equal(field, np.concatenate(single_field))
        if not use_reference_time:
            assert np.any(batch[0][0] != batch[0][1])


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


@pytest.mark.parametrize("backend", ["array", "jax"])
def test_bounded_intermediate_changes_use_full_reference_and_fallback(backend):
    wf = FakeMerger()
    policy = NativeKnotGrid(3)
    # This fixture supplies spline fits and patch samples directly.
    with patch("lisatools.jax.reftemplate.mbh.response_waveform", lambda wf: wf):
        tpl = mbh_heterodyned_template(wf, method="native_hermite", response_grid=policy,
                                      correction_backend=backend)
    thin = FakeMerger()
    thin.node_grid = policy

    def args(x):
        return (np.asarray(x),) + (np.array(0.0),) * 10

    tpl.set_reference(*args(0))
    gold = exact(wf, *args(0))
    np.testing.assert_array_equal(tpl(*args(0))[0], gold[0])
    prop = args(0.5)
    got = tpl(*prop)
    assert tpl.last_heterodyned.tolist() == [True]
    np.testing.assert_array_equal(tpl.fallback(*prop)[0], exact(wf, *prop)[0])
    thin0, thin1 = exact(thin, *args(0))[0], exact(thin, *prop)[0]
    assert np.max(abs(gold[0] - thin0)) > 1e-5
    # Both patches touch day 1; independent thin waveforms include the blended XYZ.
    np.testing.assert_allclose(got[0][:, :, 1], (gold[0] + (thin1 - thin0))[:, :, 1],
                               atol=2e-12, rtol=2e-12)
    batch = tpl(*args([0.5, 0, 0.5]))
    for field in range(3):
        np.testing.assert_array_equal(batch[field], np.concatenate((got[field], gold[field], got[field])))

    # Move the first fitted proposal sample into a segment touched by the old
    # merger. On vacated samples the correction must remove the full reference.
    moved = (*prop[:-1], np.array(8.0))
    clock = wf.data_t0 + wf.dt * np.arange(wf.nperseg)

    def first_segment(model, params):
        labels, xyz = model.compute_tdi_channels(*params)
        loc = np.rint((clock - labels[0, 0]) / wf.dt).astype(int)
        out = np.zeros((3, clock.size))
        keep = (loc >= 0) & (loc < xyz.shape[-1])
        out[:, keep] = xyz[0][:, loc[keep]]
        return out

    full0, small0 = (first_segment(m, args(0)) for m in (wf, thin))
    shifted = first_segment(thin, moved)
    tr, patch_samples = thin._production_tracks(tuple(np.atleast_1d(x) for x in moved), {})
    assert patch_samples.first >= clock.size
    vacant = clock < tr.output.x[0, 0]
    assert vacant.any() and np.max(np.abs(full0[:, vacant] - small0[:, vacant])) > 1e-5
    target = np.where(vacant, shifted, full0 + shifted - small0)
    np.testing.assert_allclose(tpl(*moved)[0][0, :, 0], segment_grid(wf).transform(target),
                               atol=2e-12, rtol=2e-12)


def test_incompatible_track_consumers_fail_explicitly():
    wf = FakeMerger()
    # The default method is native_hermite: it builds on the bounded merger with full knots.
    assert isinstance(mbh_heterodyned_template(wf), NativeHermiteTemplate)
    for options in (
        dict(method="sparse"),
        dict(method="native_hermite", response_grid=lambda *a: None),
    ):
        with pytest.raises(ValueError, match="full-knot"):
            mbh_heterodyned_template(wf, **options)
    with pytest.raises(ValueError, match="summed XYZ"):
        PhenomTHMTDIOnFlyWaveform.build_tdi_tracks(wf)
    wf.node_grid = lambda times, *args: times[::4]
    with pytest.raises(ValueError, match="full-knot"):
        mbh_heterodyned_template(wf, method="native_hermite")
