"""Small fixed-shape corrections on synthetic FEW/PhenomTHM data."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from lisatools.jax.reftemplate import mbh_heterodyned_template
from lisatools.jax.reftemplate.corrections import JaxDenseTracks, JaxSegmentTables
from lisatools.reftemplate import NativeKnotGrid, SegmentGrid
from lisatools.reftemplate.dense_tracks import DenseTracks
from lisatools.reftemplate.segment_tables import SegmentTables
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template as cpu_mbh
from lisatools.utils.utility import asnumpy
from tests._reftemplate_synthetic import ChirpTracks


def _chirps(offsets):
    return ChirpTracks(
        offsets, t_end=67.0, f0=(0.125, 0.13, 0), fdot=(0.0003, 0, 0), amp=(1.0, 0.7, 0.0)
    )


def _check_tracks(kind, precision, xp):
    grid = SegmentGrid(0.0, 1.0, np.arange(0, 97, 16), 32, np.hanning(32), 1, 9)
    ref = _chirps([0, 0, 0])
    rows = np.array([[0.01, 0.0001, 0.003], [0, 0, 0], [0.05, 0.01, -0.01]])
    if kind == "emri":
        base, impl = SegmentTables, JaxSegmentTables
        args, opts = (grid,), dict(n_side=4, tail=5, max_elements=650)
    else:
        base, impl = DenseTracks, JaxDenseTracks
        args = (lambda _: np.arange(-3, 72.0), lambda _: np.linspace(0, 67, 8), lambda t, h: h)
        opts = dict(edge_margin=1.0)
    oracle = base(*args, precision=precision, **opts)
    het = impl(*args, precision=precision, xp=xp, **opts)
    for obj in (oracle, het):
        obj.set_reference(ref, lambda nodes: ref)
    if kind == "emri":
        np.testing.assert_array_equal(oracle.segment_mode, het.segment_mode)
        assert set(het.segment_mode) == {0, 1, 2}
        assert het.tables.dtype == (np.complex64 if precision == "single" else np.complex128)
    else:
        assert het.frozen[-1].all() and het.usable[0].all()

    def evaluate(obj, offsets):
        tracks = _chirps(offsets)
        values = obj.relative_envelope(tracks)
        assert values.dz.dtype == np.complex128 and values.dpsi.dtype == np.float64
        return obj.drift(values), asnumpy(obj.delta(values, tracks, np.arange(tracks.num_rows)))

    drift, result = evaluate(het, rows)
    d, expected = evaluate(oracle, rows)
    np.testing.assert_allclose(drift, d, rtol=3e-13, atol=1e-14)
    single = precision == "single"
    np.testing.assert_allclose(
        result, expected, rtol=2e-6 if single else 2e-13, atol=5e-8 if single else 1e-14
    )
    assert result.dtype == (
        np.complex128 if kind == "emri" else np.float32 if single else np.float64
    )
    np.testing.assert_array_equal(result[1], 0.0)
    np.testing.assert_array_equal(result[::-1], evaluate(het, rows[::-1])[1])
    for i, row in enumerate(rows):
        np.testing.assert_array_equal(result[i : i + 1], evaluate(het, row)[1])


@pytest.mark.parametrize("kind", ["emri", "mbh"])
@pytest.mark.parametrize("precision", ["single", "double"])
def test_track_corrections(kind, precision):
    _check_tracks(kind, precision, np)


def _check_native(xp, thin):
    from tests.test_mbh_native_device_dispatch import ArrayWaveform

    wf = ArrayWaveform(xp)
    opts = dict(method="native_hermite", response_grid=NativeKnotGrid(2, 0.0) if thin else None)
    a = cpu_mbh(ArrayWaveform(np), correction_backend="array", **opts)
    b = mbh_heterodyned_template(wf, **opts)
    mass = np.array([0.0, 0.1, 0.2, 0.03])
    kw = dict(ra=np.array([0.0, 1.0, 0.14, 0.11]), merger_time=np.array([0.0, 0.0, 2.25, 38.0]))
    for obj in (a, b):
        obj.set_reference(0.0)
    expected = a(mass, **kw)
    result = tuple(asnumpy(v) for v in b(mass, **kw))
    np.testing.assert_array_equal(b.last_reason, ["heterodyned"] * 3 + ["span"])
    np.testing.assert_array_equal(b.last_reason, a.last_reason)
    np.testing.assert_allclose(b.last_drift, a.last_drift, rtol=4e-13, atol=5e-13)
    np.testing.assert_array_equal(b.last_exact_phase_samples, a.last_exact_phase_samples)
    assert b.last_exact_phase_samples[1] > 0
    np.testing.assert_allclose(result[0], expected[0], rtol=4e-13, atol=2e-13)
    np.testing.assert_array_equal(result[0][:1], asnumpy(b.fallback(0.0)[0]))
    for i in range(len(mass)):
        fields = b(mass[i], **{k: v[i] for k, v in kw.items()})
        for f, r in zip(fields, result):
            np.testing.assert_array_equal(asnumpy(f), r[i : i + 1])
    for f, r in zip(b(mass[::-1], **{k: v[::-1] for k, v in kw.items()}), result):
        np.testing.assert_array_equal(asnumpy(f), r[::-1])


@pytest.mark.parametrize("thin", [False, True])
def test_native_adapter(thin):
    _check_native(np, thin)


def test_phase_ties():
    import math
    from lisatools.jax.response.amp_phase_extract import _ieee_remainder, unwrap_phase

    phase = np.pi * np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])
    np.testing.assert_array_equal(
        _ieee_remainder(phase, 2 * np.pi), [math.remainder(v, 2 * np.pi) for v in phase]
    )
    for v in phase:
        np.testing.assert_array_equal(
            unwrap_phase(np.array([0.0, v])), [0.0, np.copysign(np.pi, v)]
        )


def test_polarization_sum_and_stops():
    from lisatools.jax.reftemplate.emri import polarizations_from_item
    from tests.test_emri_mode_sum_kernel import reference, synthetic_item

    item = synthetic_item([(0, 0, 0), (-3, 2, 5), (3, -2, -5)], K=5)
    knots = item[0][0]
    t = np.r_[knots, knots[:-1] + np.diff(knots) / 2, knots[-1] + 1, knots[0] - 1, np.nan][::-1]
    expected = reference(item, t, t_end=knots[-2], amp_factor=0.5)
    got = polarizations_from_item(item, t, t_end=knots[-2], amp_factor=0.5)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=2e-12)


def test_padded_mbh_response_at_detector_nodes():
    from lisatools.jax.reftemplate._arrays import bucket, device
    from lisatools.jax.reftemplate.mbh import response_rows
    from tests.test_jax_tdi_on_the_fly import _cpu_reference, _jax_handles, _INC, _PSI, _LAM, _BETA

    orb, config = _jax_handles(generation="1st generation")
    sky = device(np.stack((_INC, _PSI, _LAM, _BETA), axis=-1))
    sizes = []
    for nx, nt in ((7, 10), (6, 9)):
        x = np.broadcast_to(np.linspace(2000.0, 5000.0, nx), (3, nx))
        amp = 1.2 + np.sin(x / 2000.0)
        phase = 0.01 * x + 0.000001 * x**2
        t = np.broadcast_to(np.linspace(3000, 3900, nt), (3, nt))
        _, ref = _cpu_reference(t, generation="1st generation", nodes=(x, amp, phase))
        a, p, phi = jax.block_until_ready(
            response_rows(
                *(bucket(v, np) for v in (x, amp, phase)), nx, sky, bucket(t, np), nt, orb, config
            )
        )
        np.testing.assert_allclose(a[..., :nt], ref.tdi_amp, rtol=5e-14, atol=2e-12)
        np.testing.assert_allclose(phi[..., :nt], ref.phase_ref, rtol=5e-14, atol=2e-12)
        np.testing.assert_allclose(p[..., :nt], ref.tdi_phase, rtol=5e-14, atol=2e-12)
        sizes.append(response_rows._cache_size())
    assert sizes[0] == sizes[1]


def test_emri_delayed_response_and_carrier():
    from types import SimpleNamespace
    from lisatools.jax.reftemplate.emri import _SparseResponse
    from lisatools.jax.reftemplate.tracks import JaxEMRICarrierTracks
    from lisatools.response.tdiconfig import TDIConfig
    from lisatools.sources.emri.reftemplate import EMRICarrierTracks
    from lisatools.sources.emri.sparse_tracks import EMRISparseResponse, EMRITrackSource
    from tests.test_emri_mode_sum_kernel import synthetic_item
    from tests.test_jax_tdi_on_the_fly import _orbits

    # Shorten the integrator clock, preserving a chirp and its complex mode amplitudes.
    (tk, c, modes, ar, ai), sky = synthetic_item([(2, 0, 1), (-2, 0, -1)], K=6)
    tk = (tk - tk[0]) / 1000.0
    item = ((tk, c / 1000.0, modes, ar * 1000.0 ** np.arange(4), ai * 1000.0 ** np.arange(4)), sky)
    t0 = 2000.0
    response = EMRISparseResponse(
        None,
        orbits=_orbits(),
        tdi_config=TDIConfig("1st generation", force_backend="cpu"),
        t_start=t0,
        t_window=(t0 + 1000, t0 + 8000),
        data_dt=10.0,
        sparse_dt=2000.0,
    )
    impl = _SparseResponse(response)
    times = t0 + np.array([-1100.0, -300.0, 2000.0, 2010.0, tk[-1] - 380.0, tk[-1] + 1000.0])
    for summed in (True, False):
        expected = response.td_channels(item, times, sum_subs=summed, stop_taper=600.0)
        actual = impl.td_channels(item, times, sum_subs=summed, stop_taper=600.0)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=8e-13)
        np.testing.assert_array_equal(actual[..., [0, -1]], 0.0)

    holder = SimpleNamespace(t_arr=tk)
    baseline = EMRICarrierTracks(EMRITrackSource(response, [item], [holder]))
    port = JaxEMRICarrierTracks(EMRITrackSource(impl, [item], [holder]))
    nodes = np.r_[t0 - 2000.0, np.linspace(t0 + 1500.0, t0 + 6000.0, 9), t0 + tk[-1] + 2000.0]
    np.testing.assert_allclose(
        port.envelope(nodes), baseline.envelope(nodes), rtol=3e-12, atol=1e-12
    )
    np.testing.assert_allclose(port.carrier(nodes), baseline.carrier(nodes), rtol=3e-13, atol=1e-12)
    np.testing.assert_array_equal(port.envelope(nodes)[..., [0, -1]], 0.0)


def test_exact_polarization_window():
    from lisatools.jax.reftemplate.emri import _WindowResponse, polarizations_from_item
    from tests.test_emri_mode_sum_kernel import reference, synthetic_item
    from tests.test_jax_direct_response import _frontend

    n = 2048
    item = synthetic_item([(2, 0, 1), (-2, 0, -1)], K=5)
    times = item[0][0][0] + np.arange(n) * 10.0
    args = dict(
        lam=np.array([0.4]),
        beta=np.array([-0.2]),
        t0=times[:1],
        t0_shift_to_data=np.array([1.25]),
        t_buffer=8000.0,
    )

    def project(response, strain):
        hp, hc = strain
        response.get_projections(hp + 1j * hc, **args)
        return np.asarray(response.get_tdi_delays())

    frontend = _frontend("cpu", n, tdi="1st generation", order=5)
    expected = project(frontend, reference(item, times, amp_factor=0.5))
    actual = project(
        _WindowResponse(frontend, np), polarizations_from_item(item, times, amp_factor=0.5)
    )
    scale = np.abs(expected).max()
    assert scale > 0
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=3e-12 * scale)


def test_cuda_corrections():
    """Requires an actual CUDA JAX device for the box gate (tiny inputs)."""
    cp = pytest.importorskip("cupy")
    if jax.default_backend() != "gpu" or cp.cuda.runtime.is_hip:
        pytest.skip("CUDA JAX required")
    from lisatools.jax.reftemplate._arrays import device

    assert device(cp.ones(1, dtype=cp.float64)).device.platform == "gpu"
    for precision in ("double", "single"):
        for kind in ("emri", "mbh"):
            _check_tracks(kind, precision, cp)
    for thin in (False, True):
        _check_native(cp, thin)
    test_polarization_sum_and_stops()
    test_emri_delayed_response_and_carrier()
    test_exact_polarization_window()
    test_padded_mbh_response_at_detector_nodes()
    cp.cuda.runtime.deviceSynchronize()
