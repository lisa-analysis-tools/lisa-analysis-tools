"""Moving support with a full reference and a thinned MBHB correction grid."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import BSpline

from lisatools.reftemplate import NativeKnotGrid
from lisatools.response.tdionfly import TDTDIOutput
from lisatools.sources.bbh.reftemplate import mbh_heterodyned_template
from tests.test_mbh_native_heterodyne import Waveform, exact


class LocalFeature(Waveform):
    """GBT reproduces the quadratic and the compact cubic on the full knot grid."""

    def __init__(self):
        super().__init__()
        self.grids_built = []  # shared with the factory's shallow correction-waveform copy

    def build_tdi_tracks(self, intrinsic, *, ra=0.0, merger_time=0.0, **kw):
        base = np.arange(33.0)
        grid = getattr(self, "node_grid", None)
        self.grids_built.append(grid)
        if grid is not None:
            base = grid(base, None, None)
        t = np.r_[-self.dt, base, 32.0 + self.dt]
        x = self.data_t0 + float(merger_time) + np.tile(t, (2, 1))
        smooth = (t + self.dt) * (32.0 + self.dt - t) / 256
        # Stride 16 drops every interior knot of this cubic bump. It straddles the
        # boundary at 8 s, so both a vacant and a partially occupied segment can leak.
        bump = np.nan_to_num(BSpline.basis_element(np.arange(6.0, 11.0), extrapolate=False)(t))
        env = (1 + ra) * smooth + (1 - intrinsic) * bump
        amp = np.arange(1.0, 7.0).reshape(2, 3, 1) * env
        out = TDTDIOutput(
            x, amp, np.zeros_like(amp), np.zeros_like(x), fill_splines=True, force_backend="cpu"
        )
        return SimpleNamespace(num_binaries=1, num_modes=2, eval_times=x[:, 1:-1], output=out)


def thinned_template(wf):
    return mbh_heterodyned_template(wf, method="native_hermite", response_grid=NativeKnotGrid(16))


def thinned_waveform(waveform_type=LocalFeature):
    waveform = waveform_type()
    waveform.node_grid = NativeKnotGrid(16)
    return waveform


def test_thinned_reference_support_matches_full_proposal():
    wf = LocalFeature()
    template = thinned_template(wf)
    template.set_reference(0.0)
    prop = dict(merger_time=12.0)
    gold = exact(wf, 1.0, **prop)[0]
    wf.exact_calls.clear()
    result = template(1.0, **prop)[0]
    assert template.last_reason.tolist() == ["heterodyned"] and not wf.exact_calls
    np.testing.assert_array_equal(gold[:, :, 0], 0.0)
    np.testing.assert_array_equal(result[:, :, 0], gold[:, :, 0])
    assert gold[:, :, 1].any()  # only the second half of this segment has proposal samples
    np.testing.assert_allclose(result, gold, rtol=2e-13, atol=2e-13)


def test_shared_samples_retain_full_reference_structure():
    # Same carrier and same bump, a change in the smooth part only. Subtracting
    # the full reference on shared samples would erase the bump from the result.
    wf = LocalFeature()
    template = thinned_template(wf)
    template.set_reference(0.0)
    gold = exact(wf, 0.0, ra=0.11)[0]
    thin = exact(thinned_waveform(), 0.0, ra=0.11)[0]
    assert abs(gold - thin).max() > 0.1
    wf.exact_calls.clear()
    result = template(0.0, ra=0.11)[0]
    assert not wf.exact_calls and template.last_reason.tolist() == ["heterodyned"]
    np.testing.assert_allclose(result, gold, rtol=2e-13, atol=2e-13)


def test_proposal_only_samples_use_configured_grid():
    wf = LocalFeature()
    template = thinned_template(wf)
    template.set_reference(0.0, merger_time=12.0)
    thin = exact(thinned_waveform(), 0.0)[0][:, :, 0]
    full = exact(wf, 0.0)[0][:, :, 0]
    assert abs(full - thin).max() > 0.1
    wf.exact_calls.clear()
    result = template(0.0)[0]
    assert not wf.exact_calls and template.last_reason.tolist() == ["heterodyned"]
    np.testing.assert_allclose(result[:, :, 0], thin, rtol=2e-13, atol=2e-13)


def test_common_clock_keeps_the_same_hermite_correction_for_a_changing_carrier():
    policy = NativeKnotGrid(4)
    wf, thin = Waveform(), Waveform()
    thin.node_grid = policy
    het = mbh_heterodyned_template(wf, method="native_hermite", response_grid=policy)
    thin_het = mbh_heterodyned_template(thin, method="native_hermite")
    for template in (het, thin_het):
        template.set_reference(0.0)
    delta = het(0.14, ra=0.11)[0] - exact(wf, 0.0)[0]
    thin_delta = thin_het(0.14, ra=0.11)[0] - exact(thin, 0.0)[0]
    assert 0 < het.last_drift[0] == thin_het.last_drift[0] < 0.6
    np.testing.assert_allclose(delta, thin_delta, rtol=2e-13, atol=2e-13)


def test_unequal_clocks_subtract_full_reference_at_its_own_samples():
    class ProposalClock(LocalFeature):
        def get_dense_times(self, nodes):
            times = super().get_dense_times(nodes)
            return np.nextafter(times, np.inf) if nodes[0, 0] > self.data_t0 else times

    wf = ProposalClock()
    template = thinned_template(wf)
    template.set_reference(0.0)
    prop = dict(merger_time=0.25)
    thin = exact(thinned_waveform(ProposalClock), 0.0, **prop)[0]
    full = exact(wf, 0.0, **prop)[0]
    assert abs(full - thin).max() > 0.1
    wf.exact_calls.clear()
    result = template(0.0, **prop)[0]
    assert not wf.exact_calls and template.last_reason.tolist() == ["heterodyned"]
    assert template.last_drift.tolist() == [0.0]
    np.testing.assert_allclose(result, thin, rtol=2e-13, atol=2e-13)
    np.testing.assert_array_equal(template.fallback(0.0, **prop)[0], full)


def test_disjoint_proposal_uses_original_waveform():
    wf = LocalFeature()
    template = thinned_template(wf)
    template.set_reference(0.0)
    prop = dict(merger_time=40.0)
    full = exact(wf, 0.0, **prop)[0]
    wf.exact_calls.clear()
    np.testing.assert_array_equal(template(0.0, **prop)[0], full)
    assert wf.exact_calls == [0.0] and template.last_reason.tolist() == ["span"]


@pytest.mark.parametrize("policy", [None, NativeKnotGrid(16)])
def test_extra_full_fit_only_at_separate_grid_reference_setup(policy):
    wf = LocalFeature()
    template = mbh_heterodyned_template(wf, method="native_hermite", response_grid=policy)
    template.set_reference(0.0)
    assert wf.grids_built == ([None, None] if policy is None else [policy, None, None])
    wf.grids_built.clear()
    template([0.0, 1.0], merger_time=[0.0, 12.0])
    assert template.last_reason.tolist() == ["heterodyned", "heterodyned"]
    assert wf.grids_built == [policy, policy]
