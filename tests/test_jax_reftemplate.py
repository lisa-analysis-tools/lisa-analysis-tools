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


def test_sparse_rejects_moving_frozen_and_nonfinite_rows():
    ref = _chirps([0, 0, 0])
    args = (lambda _: np.arange(-3, 72.0), lambda _: np.linspace(0, 67, 8), lambda t, h: h)
    tracks = _chirps(np.zeros((3, 3)))
    values = tracks.envelope

    def changed(t):
        result = values(t)
        result[1, -1, 0] = 1.0
        result[2, 0, 0] = np.nan
        return result

    tracks.envelope = changed
    for cls in (DenseTracks, JaxDenseTracks):
        obj = cls(*args, precision="double", edge_margin=1.0)
        obj.set_reference(ref, lambda _: ref)
        got = obj.relative_envelope(tracks)
        np.testing.assert_array_equal(got.reason, ["", "limit", "not finite"])
        np.testing.assert_array_equal(got.dz[1:], 0.0)
        np.testing.assert_array_equal(obj.drift(got)[1:], np.inf)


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


def test_exact_fft_row_identity():
    from lisatools.jax.reftemplate.corrections import transform

    # The source-0 failure used a 5 s cadence and a one-day segment.
    n = 17280
    data = np.random.default_rng(42).standard_normal((3, n))
    window = np.hanning(n)
    lo, nf = 9, n // 2 - 9

    def spectrum(rows):
        return np.asarray(transform(rows.copy(), window, 5.0, lo, nf))

    single = np.stack([spectrum(x) for x in data])
    oracle = 5.0 * np.fft.rfft(data * window)[..., lo : lo + nf]
    np.testing.assert_allclose(single, oracle, atol=1e-12, rtol=2e-14)
    for order in ([2, 0, 1], [1, 0, 1], [0, 1, 2]):
        np.testing.assert_array_equal(spectrum(data[order, None])[:, 0], single[order])


_GUARD_CASES = (
    (0.4095766879425095, -1, False),
    (0.40957668794250957, 0, False),
    (0.4095766879425096, 1, True),
    (None, 0, False),
)


@pytest.mark.parametrize("slope, bound_ulps, direct", _GUARD_CASES)
def test_native_guard_at_rounded_threshold(slope, bound_ulps, direct):
    import jax.numpy as jnp
    from lisatools.jax.reftemplate.native import _Fit, native_delta
    from lisatools.sources.bbh.native_heterodyne import _CELL_PHASE_LIMIT, _phase_bound

    # A primary rate change of 0.48 rad/s across a 1.25 s cell places the
    # computed binary64 bound one spacing from the strict 0.6 rad guard.
    ref = np.array(
        [241.23784046280684, -0.07042331205749038, 0.009740448000464893, 0.005362490579415683]
    )
    if slope is None:
        # Only the middle Bézier control reaches 0.6 on this cubic.
        ref = np.zeros(4)
        prop = np.array([0.0, -0.5396680880934858, 0.48944068228487314, -0.08701167685064412])
    else:
        prop = ref.copy()
        prop[1] = slope

    def rate(c, dx):
        return c[1] + 2 * c[2] * dx + 3 * c[3] * dx**2

    rate0, rate1 = (rate(prop, x) - rate(ref, x) for x in (1.25, 2.5))
    expected = _phase_bound(1.25, rate0, rate1, prop[3] - ref[3])
    assert expected == _CELL_PHASE_LIMIT + bound_ulps * np.spacing(_CELL_PHASE_LIMIT)

    def fit(c):
        env = tuple(jnp.full((1, 1, 2), float(i == 0), dtype=jnp.complex128) for i in range(4))
        phase = tuple(jnp.full((1, 2), v) for v in c)
        return _Fit(jnp.array([0.0, 5.0]), 2, jnp.array([1.875]), 0, 1, env, phase)

    r, p = fit(ref), fit(prop)
    cache = jnp.exp(-1j * jnp.array([[np.polynomial.polynomial.polyval(1.875, ref)]]))
    pixels, bound, count, valid = native_delta(
        r, p, r, cache, jnp.zeros((1, 1, 1)), jnp.array([0]), jnp.ones(1), 1.0, 0, 1, False
    )
    assert bool(valid)
    assert float(bound) == expected
    assert int(count) == int(direct)
    if direct:
        sample = np.cos(np.polynomial.polynomial.polyval(1.875, prop)) - cache.real.item()
    else:
        # Unit envelope: interpolate the two relative rotations and their
        # analytic derivatives at the exact midpoint of the quarter-cell.
        rot = np.exp(-1j * np.polynomial.polynomial.polyval([1.25, 2.5], prop - ref))
        deriv = -1j * np.array([rate0, rate1]) * rot
        rel = (rot.mean() - 1) + 1.25 * (deriv[0] - deriv[1]) / 8
        sample = (rel * cache.item()).real
    np.testing.assert_allclose(pixels.item(), sample, atol=1e-13, rtol=1e-13)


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
    fractions = np.array([0.1731, 0.4913, 0.7301, 0.9126])
    interior = knots[:-1, None] + np.diff(knots)[:, None] * fractions
    t = np.r_[knots, interior.ravel(), knots[-1] + 1, knots[0] - 1, np.nan][::-1]
    expected = reference(item, t, t_end=knots[-2], amp_factor=0.5)
    got = polarizations_from_item(item, t, t_end=knots[-2], amp_factor=0.5)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=2e-12)


def test_polarization_phase_derivative():
    import jax.numpy as jnp
    from lisatools.jax.reftemplate.emri import polarization_samples

    t = jnp.array([0.25, 0.875])
    knots, modes = jnp.array([0.0, 1.0]), jnp.array([[2, 0, -1]])
    coeff = jnp.zeros((3, 8, 1)).at[0, 1, 0].set(0.7)
    amp = jnp.array([[[1.0 + 0.2j], [0.0], [0.0], [0.0]]])

    def sample(phase):
        fields = coeff.at[0, 0, 0].set(phase)
        hp, _ = polarization_samples(t, knots, 2, fields, modes, amp, 1.0, -0.7 + 0.3j, 0.5j)
        return hp.sum()

    phase, eps = 0.43, 1.0e-5
    numerical = (sample(phase + eps) - sample(phase - eps)) / (2 * eps)
    gradient = jax.jit(jax.grad(sample))(phase)
    assert abs(float(gradient)) > 0.1
    np.testing.assert_allclose(gradient, numerical, rtol=2e-10)


def _check_ragged_response(xp, backend):
    from types import SimpleNamespace
    from lisatools.jax.reftemplate.mbh import response_rows, response_waveform
    from lisatools.response.tdiconfig import TDIConfig
    from tests.test_jax_tdi_on_the_fly import _cpu_reference, _orbits, _INC, _PSI, _LAM, _BETA

    sky = tuple(xp.asarray(v) for v in (_INC, _PSI, _LAM, _BETA))
    wf = SimpleNamespace(
        xp=xp,
        orbits=_orbits(),
        tdi_config=TDIConfig("1st generation", force_backend=backend),
        force_backend=backend,
        _response_at_nodes=None,
    )
    port = response_waveform(wf)
    sizes, groups, singles = [], [], []
    for nx, nt in ((7, 10), (6, 9)):
        x = np.broadcast_to(np.linspace(2000.0, 5000.0, nx), (3, nx))
        amp = 1.2 + np.sin(x / 2000.0)
        phase = 0.01 * x + 0.000001 * x**2
        t = np.broadcast_to(np.linspace(3000, 3900, nt), (3, nt))
        _, ref = _cpu_reference(t, generation="1st generation", nodes=(x, amp, phase))
        group = (*(xp.asarray(v) for v in (t, x, amp, phase)), sky)
        fields = port._response_at_nodes(*group, False)
        for key in ("tdi_amp", "tdi_phase", "phase_ref"):
            np.testing.assert_allclose(
                asnumpy(getattr(fields, key)), getattr(ref, key), rtol=5e-14, atol=2e-12
            )
        sizes.append(response_rows._cache_size())
        groups.append(group)
        singles.append(fields)
    assert sizes[0] == sizes[1]
    mixed = port._batch_responses(port, groups, False)
    reverse = port._batch_responses(port, groups[::-1], False)
    for single, together, reordered in zip(singles, mixed, reversed(reverse), strict=True):
        for key in ("x", "tdi_amp", "tdi_phase", "phase_ref"):
            xp.testing.assert_array_equal(getattr(single, key), getattr(together, key))
            xp.testing.assert_array_equal(getattr(single, key), getattr(reordered, key))


def test_padded_mbh_response_at_detector_nodes():
    _check_ragged_response(np, "cpu")


def test_emission_before_orbit_table():
    from lisatools.jax.orbits import OrbitsWrapJAX
    from lisatools.jax.response.projection import get_tdi_Xf_single, get_sky_vectors
    from lisatools.jax.response.tdi_config import TDIConfigWrapJAX
    from lisatools.jax.reftemplate.emri import _Carrier

    links = np.array([12, 23, 31, 13, 32, 21])
    positions = np.tile([[0.0, 2.0, 0.0], [0.0, 2.0, 2.0], [0.0, 1.0, 1.0]], (5, 1, 1))
    orbit = OrbitsWrapJAX(
        0.0,
        5.0,
        5,
        0.0,
        5.0,
        5,
        np.zeros((5, 6, 3)),
        np.full((5, 6), 8.0),
        positions,
        links,
        links // 10,
        links % 10,
        1.0,
    )
    config = TDIConfigWrapJAX([0], [1], [12], [-11], [1], [0], 1, 1)
    sky = np.zeros(4)
    signal = get_tdi_Xf_single(
        np.array([0.0]),
        sky,
        _Carrier,
        orbit,
        config,
        *get_sky_vectors(sky, _Carrier),
        strain_difference=lambda em, rec: em - rec,
    )
    # Native Orbits::get_pos returns the zero vector at the emission time -8.
    # The arm points along +y. Extrapolating the last emitter position flips the sign.
    np.testing.assert_array_equal(signal, [[8.0]])
    delayed = TDIConfigWrapJAX([0], [1], [12], [12], [1], [0], 1, 1)
    outside = get_tdi_Xf_single(
        np.array([26.0]),
        sky,
        _Carrier,
        orbit,
        delayed,
        *get_sky_vectors(sky, _Carrier),
        strain_difference=lambda em, rec: em - rec,
    )
    np.testing.assert_array_equal(outside, [[0.0]])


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

    n = 2043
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
    from lisatools.jax.array_exchange import device

    assert device(cp.ones(1, dtype=cp.float64)).device.platform == "gpu"
    for precision in ("double", "single"):
        for kind in ("emri", "mbh"):
            _check_tracks(kind, precision, cp)
    for thin in (False, True):
        _check_native(cp, thin)
    test_exact_fft_row_identity()
    for args in _GUARD_CASES:
        test_native_guard_at_rounded_threshold(*args)
    test_polarization_sum_and_stops()
    test_emission_before_orbit_table()
    test_emri_delayed_response_and_carrier()
    test_exact_polarization_window()
    from tests.test_emri_mode_sum_kernel import _gpu_backend

    backend = _gpu_backend()
    assert backend, "the CUDA lisatools extension must match the JAX device"
    _check_ragged_response(cp, backend)
    cp.cuda.runtime.deviceSynchronize()
