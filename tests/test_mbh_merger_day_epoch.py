"""The merger-day response origin: one origin per parameter row, one response call per origin.

Each row's origin is the day boundary nearest its own merger, so a row gives the same tracks
alone or in a batch, whatever origins its companions have.
"""
from unittest import mock

import numpy as np
import pytest

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.sources.waveformbase import TDTDIOnFlyWaveformBase
from tests.test_tdionfly_wrapper_conditioning import T0, _Modes

TC = 32510.672336                       # T0 + TC = 97761600 s = 1131.5 days: a half-day boundary
BEFORE, AFTER = 97718400.0, 97804800.0  # 1131 and 1132 days
SKY = (0.3, 0.4, 1.3, -0.35)            # inclination, psi, ra, dec
FIELDS = ("x", "tdi_amp", "tdi_phase", "phase_ref")


def _settings():
    # 8000 samples at 5 s from T0: holds mergers near T0 + TC
    return dict(
        waveform_t0=T0,
        data_td_settings=TDSettings(8000, 5.0, t0=T0, force_backend="cpu"),
        orbits=EqualArmlengthOrbits(force_backend="cpu"),
        force_backend="cpu",
    )


ADAPTERS = ("single", "native", "jax")


def wave(setting, adapter="single", cls=_Modes):
    wf = cls(**_settings(), response_epoch=setting)
    if adapter == "single":
        return wf
    if adapter == "native":
        from lisatools.response.ragged_tdi import with_ragged_response

        port = with_ragged_response(wf)
    elif adapter == "jax":
        pytest.importorskip("jax")
        from lisatools.jax.reftemplate.mbh import response_waveform

        port = response_waveform(wf)
    else:
        raise ValueError(f"unknown adapter {adapter!r}")
    assert callable(getattr(port, "_batch_responses", None))  # the adapter is in use
    return port


def params(*merger_times):              # start = 0 for every row: one layout
    n = len(merger_times)
    return np.zeros(n, int), *(np.full(n, v) for v in SKY), np.array(merger_times)


def channels(wf, *merger_times):
    return wf.evaluate_tdi_tracks(wf.build_tdi_tracks(*params(*merger_times)))[1]


def test_base_default_is_the_ordinary_clock():
    assert wave(None).response_epoch is None
    assert _Modes(**_settings()).response_epoch is None
    assert wave("merger_day").response_epoch == "merger_day"
    fixed = wave(5.0)
    assert fixed.with_response_epoch("merger_day").response_epoch == "merger_day"
    assert fixed.response_epoch == 5.0
    assert type(wave(None)).response_epoch.fset is None


def test_origins_from_scalar_and_zero_dimensional_merger_times():
    wf = wave("merger_day")
    assert wf._response_origins(TC - 60.0, 1).tolist() == [BEFORE]
    assert wf._response_origins(np.array(TC + 60.0), 1).tolist() == [AFTER]
    origins = wf._response_origins(np.array([TC - 60.0, TC - 30.0, TC + 60.0]), 3)
    assert origins.tolist() == [BEFORE, BEFORE, AFTER]
    assert wave(7.0)._response_origins(np.zeros(2), 2).tolist() == [7.0, 7.0]
    assert wave(None)._response_origins(np.zeros(2), 2) is None


def _response_calls(setting, *merger_times):
    original = TDTDIOnFlyWaveformBase._response_at_nodes
    wf = wave(setting)
    with mock.patch.object(
        TDTDIOnFlyWaveformBase, "_response_at_nodes", autospec=True, side_effect=original
    ) as spy:
        wf.build_tdi_tracks(*params(*merger_times))
    return spy.call_args_list


def test_one_response_call_per_distinct_origin():
    calls = _response_calls("merger_day", TC - 60.0, TC - 30.0, TC + 60.0)
    assert len(calls) == 2
    assert {c.kwargs["epoch"] for c in calls} == {BEFORE, AFTER}

    calls = _response_calls(None, TC - 60.0, TC - 30.0, TC + 60.0)
    assert len(calls) == 1
    assert "epoch" not in calls[0].kwargs

    calls = _response_calls("merger_day", TC - 60.0, TC - 30.0)
    assert len(calls) == 1
    assert calls[0].kwargs["epoch"] == BEFORE


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("order", [1, -1])
def test_each_row_equals_its_single_result_across_two_origins(order, adapter):
    wf = wave("merger_day", adapter)
    merger_times = (TC - 60.0, TC - 30.0, TC + 60.0)[::order]
    batch = wf.build_tdi_tracks(*params(*merger_times))
    times, dense = wf.evaluate_tdi_tracks(batch)
    for b, merger_time in enumerate(merger_times):
        single = wf.build_tdi_tracks(*params(merger_time))
        (t1,), (x1,) = wf.evaluate_tdi_tracks(single)
        rows = slice(2 * b, 2 * b + 2)
        for field in FIELDS:
            np.testing.assert_array_equal(
                getattr(batch.output, field)[rows], getattr(single.output, field)
            )
        # the batch grid holds the longest row: a row is its single result, then zero
        np.testing.assert_array_equal(times[b, : t1.size], t1)
        np.testing.assert_array_equal(dense[b, :, : t1.size], x1)
        np.testing.assert_array_equal(dense[b, :, t1.size :], 0.0)


def test_mode_equals_the_fixed_origin():
    tracks = [wave(s).build_tdi_tracks(*params(TC - 60.0)) for s in ("merger_day", BEFORE)]
    for field in ("tdi_amp", "tdi_phase", "phase_ref"):
        np.testing.assert_array_equal(*(getattr(t.output, field) for t in tracks))
    np.testing.assert_array_equal(channels(wave("merger_day"), TC - 60.0),
                                  channels(wave(BEFORE), TC - 60.0))


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_origin_after_and_before_the_whole_window(adapter):
    # Origin after the whole window (every shifted time negative), before it (every shifted time
    # positive), and on the merger day.
    after = channels(wave(T0 + 10 * 86400.0, adapter), TC - 60.0)
    before = channels(wave(T0 - 10 * 86400.0, adapter), TC - 60.0)
    day = channels(wave("merger_day", adapter), TC - 60.0)
    scale = np.abs(day).max()
    assert scale > 0
    # Primary guard (negative-time indexing): the local clocks agree with one another. Measured
    # ("single"): after == before bit for bit, both within 5.3e-10 * max|day| of the merger-day
    # origin; an off-by-one table index would be orders of magnitude above the bound. Measured
    # ("native"): the same, 5.316758492023986e-10 as "single"; ("jax"): after == before bit for
    # bit, 5.316744160048315e-10 from the merger-day origin.
    for a, b in ((after, before), (after, day), (before, day)):
        assert np.abs(a - b).max() <= 2e-9 * scale

    ordinary = channels(wave(None, adapter), TC - 60.0)
    assert np.abs(ordinary).max() > 0
    # Secondary check against the ordinary clock. Measured ("single"): 3.7421555216421864e-08 for
    # both origins. That is the ordinary clock's own rounding error at ~9.8e7 s absolute times (the
    # error the local clock removes): a 1e-8 bound failed identically on the unchanged code.
    # Measured ("native"): 3.7421555216421864e-08, as "single"; ("jax"): 3.7421553385113855e-08,
    # both origins.
    for local in (after, before):
        assert np.abs(local - ordinary).max() <= 1e-7 * np.abs(ordinary).max()


def test_jax_adapter_traces_once_per_origin():
    pytest.importorskip("jax")
    from lisatools.jax.reftemplate.mbh import response_rows

    wf = wave("merger_day", "jax")
    response_rows.clear_cache()  # earlier tests of this process may have traced these origins
    wf.build_tdi_tracks(*params(TC - 60.0))
    size = response_rows._cache_size()
    wf.build_tdi_tracks(*params(TC - 30.0))  # same origin
    assert response_rows._cache_size() == size
    wf.build_tdi_tracks(*params(TC + 60.0))  # new origin
    assert response_rows._cache_size() > size


def test_jax_origin_orbits_share_the_tables():
    jax = pytest.importorskip("jax")
    from lisatools.jax.orbits import OrbitsWrapJAX
    from lisatools.response.local_clock import orbit_arguments
    from lisatools.response.tdionfly import _get_configured_orbits

    orbits = EqualArmlengthOrbits(dt=3600.0, linear_interp_setup=False, force_backend="cpu")
    args = _get_configured_orbits(orbits).pycppdetector_args
    base = OrbitsWrapJAX(*args)
    origins = (base.sc_t0, base.ltt_t0)
    for epoch in (BEFORE, AFTER):
        sc_t0, _, _, ltt_t0, *_ = orbit_arguments(args, epoch)
        derived = base.with_table_origins(sc_t0, ltt_t0)
        reference = OrbitsWrapJAX(*orbit_arguments(args, epoch))
        assert derived.n is base.n and derived.ltt is base.ltt and derived.x is base.x
        assert (derived.sc_t0, derived.ltt_t0) == (reference.sc_t0, reference.ltt_t0)
        # the same static data: the same trace as an object built on the translated arguments
        assert jax.tree_util.tree_structure(derived) == jax.tree_util.tree_structure(reference)
    assert (base.sc_t0, base.ltt_t0) == origins


def test_jax_adapter_shares_one_table_copy_across_origins():
    pytest.importorskip("jax")
    from lisatools.jax.reftemplate import mbh

    port = wave("merger_day", "jax")
    with mock.patch.object(mbh, "response_rows", wraps=mbh.response_rows) as spy:
        port.build_tdi_tracks(*params(TC - 60.0, TC + 60.0))  # two origins, one batch
        port.with_response_epoch(None).build_tdi_tracks(*params(TC - 60.0))  # the ordinary clock
    used = [call.args[-2] for call in spy.call_args_list]
    assert len({(o.sc_t0, o.ltt_t0) for o in used}) == 3
    for o in used:
        assert o.n is used[0].n and o.ltt is used[0].ltt and o.x is used[0].x


class _OldHook(_Modes):
    """A subclass with the hook signature that predates the response origin."""

    def _build_rows(self, samples, delay, buffer_time, sky, num_modes, evaluation_times,
                    fill_splines, nodes=None):
        return super()._build_rows(samples, delay, buffer_time, sky, num_modes,
                                   evaluation_times, fill_splines, nodes)


def test_old_hook_signature_still_works_on_the_ordinary_clock():
    merger_times = (TC - 60.0, TC + 60.0)
    old, plain = wave(None, cls=_OldHook), wave(None)
    tracks = [wf.build_tdi_tracks(*params(*merger_times)) for wf in (old, plain)]
    for field in FIELDS:
        np.testing.assert_array_equal(*(getattr(t.output, field) for t in tracks))
    for a, b in zip(old.evaluate_tdi_tracks(tracks[0]), plain.evaluate_tdi_tracks(tracks[1])):
        np.testing.assert_array_equal(a, b)
