"""Small GBT spline fits on a detector-time lattice and an opt-in genuine Mojito binary."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from lisatools.reftemplate import HeterodynedTemplate, segment_grid
from lisatools.response.tdionfly import TDTDIOutput
from lisatools.sources.bbh.native_heterodyne import _phase_bound
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase


class Waveform:
    analysis_domain = "STFT"
    xp = np
    dt, data_t0, nperseg = 0.25, 1000.5, 32
    domain_settings = SimpleNamespace(N=256)
    tukey_alpha, freq_min, freq_max = 0.5, 0.125, 1.5
    use_reference_time = True
    get_dense_times = TDTDIOnFlyWaveformBase.get_dense_times

    def __init__(self):
        # Both modes have the same m. A changed ell must still invalidate the reference.
        self.waveform = SimpleNamespace(ells=np.array([2, 3]), negative_ls=[])
        self.mode_m = [2, 2]
        self.exact_calls = []
        self.bad_anchors = self.bad_coefficients = False

    def build_tdi_tracks(
        self,
        intrinsic,
        *,
        ra=0.0,
        merger_time=0.0,
        start_freq=0.0,
        ref_freq=None,
        evaluation_times=None,
        fill_splines=True,
    ):
        assert evaluation_times is None and fill_splines
        base = np.array([-4.0, 1.2, 4.1 + float(intrinsic), 13.0, 19.9, 22.75])
        if getattr(self, "node_grid", None) is not None:
            base = self.node_grid(base, None, None)
        knots = (
            self.data_t0 + float(merger_time) + np.r_[base[0] - self.dt, base, base[-1] + self.dt]
        )
        x = np.tile(knots, (2, 1))
        t = knots - knots[0]
        ch = np.arange(1, 4)[None, :, None]
        mode = np.array([1.0, -1.0])[:, None, None]
        amp = (1 + intrinsic + ra * ch + start_freq) * ch * mode * np.cos(t / 7.3)
        amp[..., [0, -1]] = 0.0
        phase = ch * mode * t / 19.0
        phi = 20 + mode[:, 0] * (0.7 + 0.1 * intrinsic) * t + (0.003 + 0.0007 * ra) * t**2
        out = TDTDIOutput(x, amp, phase, phi, fill_splines=True, force_backend="cpu")
        if self.bad_anchors:
            out.x = x + 0.01
        if self.bad_coefficients:
            out.tdi_envelope_spl.c3.flat[0] = np.nan
        return SimpleNamespace(num_binaries=1, num_modes=2, eval_times=x[:, 1:-1], output=out)

    def __call__(self, intrinsic, **kwargs):
        self.exact_calls.append(float(intrinsic))
        tracks = self.build_tdi_tracks(intrinsic, **kwargs)
        times = self.get_dense_times(tracks.eval_times[:1])[0]
        xyz = np.zeros((3, len(times)))
        inside = (times >= tracks.output.x[0, 0]) & (times <= tracks.output.x[0, -1])
        xyz[:, inside] = tracks.output.eval_tdi(times[inside]).sum(axis=0)
        grid = segment_grid(self)
        local = grid.transform(xyz.reshape(3, -1, self.nperseg))
        return local[None], np.array([self.freq_min]), times[:1]


def exact(wf, *args, **kwargs):
    local, freq, t = wf(*args, **kwargs)
    return segment_grid(wf).place(local, t), freq, np.array([wf.data_t0])


def assert_fields(got, expected):
    for a, b in zip(got, expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_opt_in_and_matching_fallback():
    wf = Waveform()
    assert isinstance(mbh_heterodyned_template(wf), HeterodynedTemplate)
    assert isinstance(mbh_heterodyned_template(wf, method="sparse"), HeterodynedTemplate)
    with pytest.raises(ValueError, match="method"):
        mbh_heterodyned_template(wf, method="typo")
    with pytest.raises(ValueError, match="same waveform"):
        mbh_heterodyned_template(wf, method="native_hermite", fallback=Waveform())
    het = mbh_heterodyned_template(wf, method="native_hermite", fallback=wf)
    assert_fields(het.fallback(0.0), exact(wf, 0.0))
    with pytest.raises(RuntimeError, match="set_reference"):
        het(0.0)
    wf.xp = object()
    with pytest.raises(ValueError, match="NumPy or CUDA CuPy"):
        mbh_heterodyned_template(wf, method="native_hermite")


def test_response_grid_only_changes_correction_tracks():
    from lisatools.reftemplate import NativeKnotGrid

    wf = Waveform()
    policy = NativeKnotGrid(4)
    with pytest.raises(ValueError, match="native_hermite"):
        mbh_heterodyned_template(wf, response_grid=policy)
    het = mbh_heterodyned_template(wf, method="native_hermite", response_grid=policy)
    het.set_reference(0.0)
    assert het._reference[0].x.size == 6  # four TDI evaluations and two zero anchors
    assert_fields(het(0.0), exact(wf, 0.0))
    assert_fields(het.fallback(0.07), exact(wf, 0.07))
    assert getattr(wf, "node_grid", None) is None


def test_reference_mixed_moves_and_shifted_support():
    wf = Waveform()
    het = mbh_heterodyned_template(wf, method="native_hermite")
    het.set_reference(0.0)
    h0 = exact(wf, 0.0)
    assert_fields(het(0.0), h0)
    assert het.last_reason.tolist() == ["heterodyned"]

    args = dict(ra=0.11, merger_time=2.25, start_freq=0.05)
    gold = exact(wf, 0.14, **args)
    wf.exact_calls.clear()
    h, f, t = het(0.14, **args)
    assert not wf.exact_calls
    assert h.dtype == np.complex128
    # A finite four-cell interpolation error for a changing relative carrier.
    relative = np.linalg.norm(h - gold[0]) / np.linalg.norm(gold[0] - h0[0])
    # Independently measured with the four-subdivision research oracle on this fixture.
    assert relative == pytest.approx(7.61340726e-6, rel=1e-5)
    assert het.last_exact_phase_samples.tolist() == [0]
    assert_fields((f, t), gold[1:])
    # All samples of this segment follow the reference's last anchor.
    np.testing.assert_allclose(h[:, :, 3], gold[0][:, :, 3], rtol=2e-13, atol=1e-13)
    np.testing.assert_array_equal(h[:, :, 4:], 0.0)


def test_broadcast_and_reorder_with_exact_fallback():
    wf = Waveform()
    het = mbh_heterodyned_template(wf, method="native_hermite")
    het.set_reference(0.0)
    mass = np.array([0.0, 0.14, 0.3, -0.12])
    shift = np.array([0.0, 2.25, 38.0, 1.0])
    starts = np.array([0.0, 0.05, 0.06, 0.01])
    single = [het(m, ra=0.1, merger_time=t, start_freq=f) for m, t, f in zip(mass, shift, starts)]
    assert_fields(single[2], exact(wf, mass[2], ra=0.1, merger_time=shift[2], start_freq=starts[2]))
    for order in (np.arange(4), np.array([2, 3, 1, 0])):
        wf.exact_calls.clear()
        out = het(mass[order], ra=0.1, merger_time=shift[order], start_freq=starts[order])
        assert wf.exact_calls == [mass[2]]
        np.testing.assert_array_equal(het.last_reason, np.where(order == 2, "span", "heterodyned"))
        assert_fields(out, tuple(np.concatenate([single[i][k] for i in order]) for k in range(3)))
    split = het(0.1, ra=[0.13, 0.14], merger_time=0.0, ref_freq=[0.1, 0.2])
    for i, ra in enumerate((0.13, 0.14)):
        assert_fields(tuple(a[i : i + 1] for a in split), het(0.1, ra=ra))
    assert het(0.1, ref_freq=[0.1, 0.2])[0].shape[0] == 1


def test_unequal_clocks_use_both_native_samples():
    class ShiftedClock(Waveform):
        def get_dense_times(self, nodes):
            times = super().get_dense_times(nodes)
            if nodes[0, 2] > self.data_t0 + 4.2:
                return np.nextafter(times, np.inf)
            return times

    wf = ShiftedClock()
    het = mbh_heterodyned_template(wf, method="native_hermite")
    het.set_reference(0.0)
    full = exact(wf, 0.2)[0]
    wf.exact_calls.clear()
    np.testing.assert_allclose(het(0.2)[0], full, atol=2e-14)
    assert not wf.exact_calls and het.last_reason.tolist() == ["heterodyned"]
    assert het.last_drift.tolist() == [0.0]  # no samples share a detector clock


def test_phase_turn_inside_occupied_cell_evaluates_native_samples():
    class TurningPhase(Waveform):
        def build_tdi_tracks(self, intrinsic, *, ra=0.0, **kw):
            tracks = super().build_tdi_tracks(intrinsic, **kw)
            out = tracks.output
            # First quarter of the [1.2, 4.1] interval. The change between ends
            # vanishes, but the excursion at the midpoint exceeds 5 radians.
            mid = self.data_t0 + 1.2 + (4.1 - 1.2) / 8
            phi = out.phase_ref.copy()
            phi[0] += ra * 40 * (out.x[0] - mid) ** 2
            out.phase_ref = phi
            return tracks

    wf = TurningPhase()
    het = mbh_heterodyned_template(wf, method="native_hermite")
    het.set_reference(0.0)
    full = exact(wf, 0.0, ra=1.0)[0]
    wf.exact_calls.clear()
    got = het(0.0, ra=[0.0, 1.0])[0]
    # Every occupied subcell of the changed mode triggers, and the other mode
    # stays on Hermite. This directly compares against GBT eval_tdi on the grid.
    assert het.last_exact_phase_samples.tolist() == [0, 93]  # 0..23 s inclusive at 0.25 s
    assert het.last_drift[0] == 0 and het.last_drift[1] > 5
    assert het.last_reason.tolist() == ["heterodyned"] * 2 and not wf.exact_calls
    np.testing.assert_allclose(got[1], full[0], rtol=2e-12, atol=2e-12)


def test_phase_bound_includes_interior_rate_extremum():
    # For delta phi = 3u² - 2u³ on [0,1] both endpoint rates vanish.
    u = np.linspace(0, 1, 21)
    bound = _phase_bound(1.0, 0.0, 0.0, -2.0)
    assert bound == 3.0 and np.max(6 * u * (1 - u)) == 1.5


def test_mode_identity_and_invalid_reference_lifecycle():
    wf = Waveform()
    het = mbh_heterodyned_template(wf, method="native_hermite")
    het.set_reference(0.0)
    wf.waveform.ells[:] = [3, 2]
    assert_fields(het(0.1), exact(wf, 0.1))
    assert het.last_reason.tolist() == ["components"]
    wf.waveform.ells[:] = [2, 3]
    assert_fields(het(0.1, merger_time=100.0), exact(wf, 0.1, merger_time=100.0))
    assert het.last_reason.tolist() == ["span"]
    wf.bad_coefficients = True
    with pytest.raises(ValueError, match="not finite"):
        het.set_reference(0.1)
    with pytest.raises(RuntimeError, match="set_reference"):
        het(0.0)
    wf.bad_coefficients = False
    wf.bad_anchors = True
    with pytest.raises(ValueError, match="tracks"):
        het.set_reference(0.0)
    wf.bad_anchors = False
    with pytest.raises(ValueError, match="one template"):
        het.set_reference([0.0, 0.1])
    with pytest.raises(ValueError, match="support"):
        het.set_reference(0.0, merger_time=100.0)
    het.set_reference(0.1)
    assert_fields(het(0.1), exact(wf, 0.1))


@pytest.mark.skipif(
    not os.environ.get("LISATOOLS_TEST_MOJITO_NATIVE"), reason="opt-in Mojito data and heavy slot"
)
def test_mojito_s4_binary_18():
    """Genuine Run 2 fixture. Set LISATOOLS_TEST_MOJITO_NATIVE to the data directory."""
    from scripts.validation import heterodyned_templates as validation
    from scripts.validation import mojito_sources as ms

    path = os.environ["LISATOOLS_TEST_MOJITO_NATIVE"]
    src = ms.load_source(path, "mbh", 18)
    orbit = ms.orbits(path, src.orbit_span(2e-4))
    wf = ms.mbh_waveform(
        src,
        orbit,
        start_freq=2e-4,
        sampling_dt=5.0,
        waveform_kwargs={**ms.MBH_PHENTAX, "coarse_graining_scale_factor": 12},
    )
    theta = tuple(map(float, src.theta))
    het = mbh_heterodyned_template(wf, method="native_hermite")
    het.set_reference(*theta)
    ref, _, _ = het._reference
    expected = ((2, 2), (2, 1), (3, 3), (4, 4), (2, -2), (2, -1), (3, -3), (4, -4))
    assert ref.mode_ids == expected
    np.testing.assert_array_equal(wf.waveform.modes_list, expected)
    assert ref.env[0].shape == (8, 6, ref.x.size)
    assert ref.phase[0].shape == (8, ref.x.size)
    grid = segment_grid(wf)
    np.testing.assert_array_equal(het(*theta)[0][0], validation.on_grid(wf(*theta), grid))
    assert het.last_reason.tolist() == ["heterodyned"] and het.last_drift[0] == 0.0
    proposal = list(theta)
    proposal[validation.MBH_NAMES.index("dec")] += 0.01212  # archived 10x step, radians
    delta = het(*proposal)[0][0] - validation.on_grid(wf(*proposal), grid)
    assert het.last_reason.tolist() == ["heterodyned"]
    noise = SimpleNamespace(noise="backend", galfor=None)
    weights, _ = validation.noise_weights(noise, "mbh", grid, orbit)
    power = validation.make_inner(weights)(delta, delta)
    assert 0 <= power <= 0.1**2
    print(
        f"S4 MBHB 18: {ref.mode_ids}, envelope {ref.env[0].shape}, phase {ref.phase[0].shape}, "
        f"error {np.sqrt(power):.6g}, max phase bound {het.last_drift[0]:.6g} rad, "
        f"guarded mode-samples {het.last_exact_phase_samples[0]}"
    )
