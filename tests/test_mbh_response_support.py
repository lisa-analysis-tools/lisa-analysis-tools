"""Configured pyResponse detector support is independent of the sparse input fit."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from lisatools.response.tdionfly import TDTDIOutput
from lisatools.sources.bbh.reftemplate import _node_tracks, mbh_heterodyned_template
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform
from lisatools.sources.waveformbase import OnFlyTracks, TDTDIOnFlyWaveformBase
from tests.test_mbh_native_support import LocalFeature, exact


def test_uniform_support_matches_independently_sampled_clock(monkeypatch):
    # Unit mass seconds, deliberately off-grid first inputs, cap imposed by T,
    # an exact half-sample snap and a row entirely removed by the buffer.
    from lisatools.sources.bbh import waveform as bbh

    monkeypatch.setattr(bbh.phentax.waveform, "mass_to_second", lambda t, mass: t)
    def clock(first, end, *, delta_t, T, t_min):
        assert float(t_min) == -1000.
        assert T == delta_t == 5
        return (SimpleNamespace(Mt_end=jnp.asarray(end), Mt_min=jnp.asarray(first),
                                Mdelta_t=5., total_mass=jnp.ones(1)),)

    def convert(array):
        assert isinstance(array, np.ndarray)
        return jnp.asarray(array)

    wf = SimpleNamespace(xp=np, dt=5., data_t0=100.25, waveform_t0=100.25,
                         sampling_frequency=.2, buffer_time=11.2, waveform=SimpleNamespace(T=26.),
                         _uniform_clock=SimpleNamespace(initial_processing=clock),
                         _from_jax=np.asarray, _to_jax=convert,
                         get_reference_quantities=lambda *args: {})
    mins = np.array([-100., -9., 7., -18.1])
    ends = np.array([3., 12., 11., 6.])
    tc = np.array([9.5, 1.5, 5., 25.])
    bounds = []
    for lo, hi, epoch in zip(mins, ends, tc, strict=True):
        t = hi - 5 * np.arange(6)
        t = t[t >= lo][::-1] + epoch
        first = round(t[0] / 5)
        bounds.append(wf.data_t0 + 5 * np.array([max(0, first + 2), first + len(t) - 1]))
    for order in [[0, 1, 2, 3], [3, 0, 2, 0], [1]]:
        actual = PhenomTHMTDIOnFlyWaveform._production_support(
            wf, (mins[order], ends[order]), tc[order], len(order), t_min=np.float32(-1000)
        )
        np.testing.assert_array_equal(actual, np.array(bounds)[order])


def test_fractional_segment_clock_keeps_edge_sample():
    wf = SimpleNamespace(xp=np, dt=.1, data_t0=9.33, nperseg=32,
                         analysis_domain="STFT", _canonical_sample_clock=True)
    t = TDTDIOnFlyWaveformBase.get_dense_times(wf, np.array([[14., 18.], [30., 34.]]))
    indices = np.rint((t - wf.data_t0) / wf.dt).astype(int)
    np.testing.assert_array_equal(t, wf.data_t0 + indices * wf.dt)


def part(n):
    x = np.tile(np.arange(8.), (n, 1))
    amp = np.ones((n, 3, 8))
    out = TDTDIOutput(x, amp, np.zeros_like(amp), x * .2,
                      fill_splines=True, force_backend="cpu")
    return OnFlyTracks(out, n // 2, 2, x, x, np.ones_like(x), np.ones_like(x, dtype=bool))


def test_ragged_caller_and_dense_tracks_share_inclusive_detector_edges():
    whole = part(4)
    whole.parts = [(np.array([2, 3]), part(2)), (np.array([0, 1]), part(2))]
    support = np.repeat([[2., 4.], [5., 5.]], 2, axis=0)
    whole.set_sample_support(support)
    nodes = np.arange(8.)
    for rows, sub in whole.parts:
        keep = (nodes >= support[rows, :1]) & (nodes <= support[rows, 1:])
        np.testing.assert_array_equal(sub.inside, keep)
        expected = np.where(keep, np.cos(.2 * nodes), 0.)
        np.testing.assert_allclose(sub.output.eval_tdi(nodes), np.broadcast_to(expected[:, None], (2, 3, 8)))
    sampled = _node_tracks(whole, nodes)
    lower, upper = sampled.signal_span()
    np.testing.assert_array_equal(lower, [2., 5.])
    np.testing.assert_array_equal(upper, [4., 5.])
    np.testing.assert_array_equal(np.abs(sampled.envelope(nodes)[:, 0, 0]), whole.inside[::2])


class MovingGate(LocalFeature):
    def build_tdi_tracks(self, intrinsic, **kwargs):
        start_offset = float(np.asarray(kwargs.pop("t_min", 0.)).item())
        tracks = super().build_tdi_tracks(intrinsic, **kwargs)
        # Shared underlying spline at all proposals, moving response gate only.
        tracks.output.sample_support = np.tile(
            self.data_t0 + np.array([2. + start_offset + 8. * intrinsic, 18. + 4. * intrinsic]), (2, 1)
        )
        return tracks


@pytest.mark.parametrize("backend", ["array", "native", "jax"])
def test_full_reference_and_hermite_use_own_output_gates(backend):
    from lisatools import get_backend

    wf = MovingGate()
    wf.backend = get_backend("cpu")
    template = mbh_heterodyned_template(wf, method="native_hermite", correction_backend=backend)
    template.set_reference(0.)
    prop = exact(wf, 1.)
    result = template(1.)
    assert template.last_reason.tolist() == ["heterodyned"]
    np.testing.assert_allclose(result[0], prop[0], rtol=2e-13, atol=2e-13)
    for got, want in zip(result[1:], prop[1:], strict=True):
        np.testing.assert_array_equal(got, want)


def test_sparse_proposal_with_moving_gate_uses_its_configured_fallback():
    from tests._reftemplate_synthetic import stub_waveform

    wf = stub_waveform(32, .25, 16, freq_min=0., freq_max=1.)
    wf.xp, wf.buffer_time = np, 2.
    wf.get_dense_times = lambda nodes: np.tile(.25 * np.arange(32), (2, 1))

    def build(offset, evaluation_times=None, **kw):
        tracks = part(2)
        if evaluation_times is not None:
            nodes = np.tile(evaluation_times, (2, 1))
            amp = np.ones((2, 3, nodes.shape[-1]))
            tracks.output = TDTDIOutput(nodes, amp, 0 * amp, .2 * nodes,
                                        fill_splines=False, force_backend="cpu")
            tracks.eval_times = nodes
            tracks.inside = np.ones_like(nodes, dtype=bool)
        tracks.set_sample_support(np.tile([1. + float(np.asarray(offset).item()), 6.], (2, 1)))
        return tracks

    wf.build_tdi_tracks = build
    def fallback(offset):
        field = np.full((1, 3, 2, 5), float(np.asarray(offset).item()), dtype=complex)
        return field, np.array([0.]), np.array([0.])

    het = mbh_heterodyned_template(wf, method="sparse", fallback=fallback,
                                   correction_backend="array", refine=None)
    het.correction.node_grid = lambda ref: np.linspace(1., 6., 6)
    het.set_reference(0.)
    result = het(.25)
    assert het.last_reason.tolist() == ["span"]
    np.testing.assert_array_equal(result[0], fallback(.25)[0])


def test_native_template_routes_vector_start_times_in_batch_order():
    wf = MovingGate()
    wf.buffer_time = 2.
    template = mbh_heterodyned_template(wf, method="native_hermite", correction_backend="array")
    template.set_reference(0., t_min=0.)
    singles = [template(0., t_min=v) for v in (0., .5)]
    order = [1, 0, 1]
    result = template(0., t_min=np.array([.5, 0., .5]))
    for field, joined in enumerate(result):
        np.testing.assert_array_equal(joined, np.concatenate([singles[i][field] for i in order]))
