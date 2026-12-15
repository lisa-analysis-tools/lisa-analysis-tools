"""The MBHB on-the-fly defaults: the bounded merger at the data cadence and the merger-day clock.

``PhenomTHMTDIOnFlyWaveform`` defaults to ``merger_response="production"`` (order 20, at the
data ``dt``) and ``response_epoch="merger_day"``. Each default changes the template, a rebuild
from ``kwargs`` is bit-identical, and a row gives its single result in a batch whose rows have
two response origins.

Heavy (phentax and JAX):
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python -m pytest tests/test_mbh_onfly_defaults.py -q
"""

import numpy as np
import pytest

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.reftemplate.grid import segment_grid
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform, phentax_available

pytestmark = pytest.mark.skipif(not phentax_available, reason="phentax not available")

EPOCH, DT = 1_000_000.25, 5.0
PARAMS = (4e5, 3e5, 0.1, -0.2, 30000., 0.2, 0.7, 0.31, 1.2, -0.1, 6002.5)
ORIGIN = 1036800.0            # rint((EPOCH + 6002.5) / 86400) = 12 days: after the whole 10240 s window
STRADDLE = 987597.25          # STRADDLE + 6002.75 = 993600 s = 11.5 days
SETTINGS = ("response_epoch", "merger_response", "merger_backend", "merger_order", "buffer_time")


def onfly(t0=EPOCH, dt=DT, **changes):
    settings = dict(
        waveform_kwargs=dict(coarse_grain=True, higher_modes=[33]), Tobs=20000., start_freq=1e-3,
        waveform_t0=t0, data_td_settings=TDSettings(round(10240 / dt), dt, t0=t0, force_backend="cpu"),
        orbits=EqualArmlengthOrbits(force_backend="cpu", linear_interp_setup=False, dt=3600.),
        tdi_generation="2nd generation", stft_dt=640., force_backend="cpu", buffer_time=4500.)
    return PhenomTHMTDIOnFlyWaveform(**{**settings, **changes})


def placed(wf, *params):      # the template on the data grid: comparable alone and in a batch
    template, freqs, starts = wf(*params)
    return segment_grid(wf).place(template, starts), freqs


def test_constructor_defaults():
    wf = onfly()
    assert wf.merger_response == "production"
    assert wf.response_epoch == "merger_day"
    assert wf.merger_order == 20
    assert wf.merger_backend == "array"
    assert wf._merger_receiver.response.order == 20
    expected = dict(response_epoch="merger_day", merger_response="production",
                    merger_backend="array", merger_order=20, buffer_time=4500.)
    assert {key: wf.kwargs[key] for key in expected} == expected
    assert wf._response_origins(np.array([6002.5]), 1).tolist() == [ORIGIN]


def test_each_default_changes_the_output():
    gold = placed(onfly(), *PARAMS)[0]
    scale = np.abs(gold).max()
    assert scale > 0
    for changes in (dict(response_epoch=None), dict(merger_response="onfly"), dict(merger_order=10)):
        difference = np.abs(placed(onfly(**changes), *PARAMS)[0] - gold).max()
        print(f"{changes}: max |template - default| / max |default| = {difference / scale:.3e}")
        assert difference > 0, changes
    np.testing.assert_array_equal(placed(onfly(response_epoch=ORIGIN), *PARAMS)[0], gold)


def test_rebuild_from_kwargs_is_bit_identical():
    for changes in ({}, dict(response_epoch=None, merger_response="onfly"),
                    dict(response_epoch=ORIGIN, merger_order=10)):
        wf = onfly(**changes)
        twin = type(wf)(**wf.kwargs)
        for field, rebuilt in zip(wf(*PARAMS), twin(*PARAMS), strict=True):
            np.testing.assert_array_equal(rebuilt, field)
        for key in SETTINGS:
            assert twin.kwargs[key] == wf.kwargs[key], (changes, key)
        assert twin.waveform.coarse_graining_scale_factor == wf.waveform.coarse_graining_scale_factor


def test_batch_rows_equal_their_single_result_across_two_origins():
    merger_times = (6002.0, 6002.5, 6003.0)
    origins = onfly(t0=STRADDLE)._response_origins(np.array(merger_times), 3)
    assert origins.tolist() == [950400.0, 950400.0, 1036800.0]
    batch_params = (*(np.full(3, v) for v in PARAMS[:-1]), np.array(merger_times))
    for changes in ({}, dict(merger_response="onfly")):
        wf = onfly(t0=STRADDLE, **changes)
        batch, batch_freqs = placed(wf, *batch_params)
        for row, merger_time in enumerate(merger_times):
            alone, freqs = placed(wf, *PARAMS[:-1], merger_time)
            np.testing.assert_array_equal(batch[row], alone[0], err_msg=f"{changes} row {row}")
            np.testing.assert_array_equal(batch_freqs[row], freqs[0], err_msg=f"{changes} row {row}")


def test_default_template_runs_on_the_reference_day():
    """The default template (native Hermite, full knots) on real waveforms, with a proposal whose
    own merger day is not the reference's: (i) its fallback equals bit for bit the fallback of
    the waveform pinned to the reference's day (and is not bit-equal to its own-day output);
    (ii) it is heterodyned, equal bit for bit to the heterodyned template of the pinned waveform,
    and within 1e-12 of the exact template on the reference's day; (iii) in a heterodyned batch
    each row equals its single result bit for bit."""
    from lisatools.sources.bbh.native_heterodyne import NativeHermiteTemplate
    from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template

    wf = onfly(t0=STRADDLE)
    het = mbh_heterodyned_template(wf)
    assert isinstance(het, NativeHermiteTemplate)
    reference, proposal = (*PARAMS[:-1], 6002.0), (*PARAMS[:-1], 6003.0)
    origins = wf._response_origins(np.array([6002.0, 6003.0]), 2).tolist()
    assert origins == [950400.0, 1036800.0]
    pinned = wf.with_response_epoch(origins[0])
    expected = mbh_heterodyned_template(pinned).fallback(*proposal)
    np.testing.assert_array_equal(expected[0], placed(pinned, *proposal)[0])
    own_day = mbh_heterodyned_template(wf).fallback(*proposal)  # no reference: the row's own day

    het.set_reference(*reference)
    # (i) The fallback runs on the reference's day, which really differs from the proposal's.
    # On this compact configuration the own-day and reference-day outputs differ only at
    # rounding level (measured max 1.518e-33, 8.4e-17 of the template maximum), so the bit-exact
    # equality with the pinned output is the discriminating assertion.
    for got, want in zip(het.fallback(*proposal), expected, strict=True):
        np.testing.assert_array_equal(got, want)
    difference = np.abs(own_day[0] - expected[0]).max()
    print(f"max |own day - reference day| = {difference:.3e} (max |template| "
          f"{np.abs(expected[0]).max():.3e})")
    # The own-day vs reference-day difference is rounding-level on this compact configuration:
    # a failure here means the test needs a configuration where the origin matters, not that
    # the code broke.
    assert difference > 0

    # (ii) The heterodyned proposal against the exact template on the reference's day.
    h0 = het.fallback(*reference)[0]
    out = het(*proposal)
    reasons = het.last_reason.tolist()
    error = np.linalg.norm(out[0] - expected[0]) / np.linalg.norm(expected[0] - h0)
    print(f"route {reasons}, ||het - exact|| / ||exact - reference|| = {error:.3e}, "
          f"max |het - exact| / max |exact| = "
          f"{np.abs(out[0] - expected[0]).max() / np.abs(expected[0]).max():.3e}")
    assert reasons == ["heterodyned"]
    # Bound of tests/test_mbh_merger_response.py::
    # test_bounded_native_identity_moving_patch_and_exact_fallback (same route: bounded merger,
    # native Hermite, full knots, vs exact), rtol=atol=1e-12 at unit amplitude; atol scaled to
    # the strain amplitude here. Measured 7.666e-15 norm-relative, 1.180e-15 max-relative.
    np.testing.assert_allclose(out[0], expected[0], rtol=1e-12,
                               atol=1e-12 * np.abs(expected[0]).max())
    # The heterodyned path itself runs on the reference's day: bit for bit the heterodyned
    # template of the waveform pinned to it.
    het_pinned = mbh_heterodyned_template(pinned)
    het_pinned.set_reference(*reference)
    pinned_out = het_pinned(*proposal)
    assert het_pinned.last_reason.tolist() == ["heterodyned"]
    for got, want in zip(out, pinned_out, strict=True):
        np.testing.assert_array_equal(got, want)

    # (iii) A row gives its single result in a batch.
    merger_times = (6002.5, 6003.0)
    batch = het(*(np.full(2, v) for v in PARAMS[:-1]), np.array(merger_times))
    assert het.last_reason.tolist() == ["heterodyned", "heterodyned"]
    for row, merger_time in enumerate(merger_times):
        alone = het(*PARAMS[:-1], merger_time)
        for got, want in zip(batch, alone, strict=True):
            np.testing.assert_array_equal(got[row], want[0], err_msg=f"row {row}")


def test_second_cadence_builds_the_bounded_merger():
    template = placed(onfly(dt=2.5), *PARAMS)[0]  # used to raise "requires dt=5 s"
    assert np.all(np.isfinite(template)) and np.abs(template).max() > 0
    ordinary = placed(onfly(dt=2.5, merger_response="onfly"), *PARAMS)[0]
    assert np.abs(ordinary - template).max() > 0
