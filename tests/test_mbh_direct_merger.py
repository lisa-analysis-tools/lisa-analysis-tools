"""Bounded summed samples through public, cached and overlapping direct STFT windows."""

from dataclasses import replace
from importlib.util import find_spec
import os
from types import SimpleNamespace

from unittest.mock import patch

import numpy as np
import pytest

from lisatools.direct_stft import dense_stft, direct_stft
from lisatools.response.tdionfly import TDTDIOutput
from lisatools.sources.bbh.direct_stft import MBHDirectSTFT
from lisatools.sources.bbh import merger_response as mr
from lisatools.sources.bbh.merger_response import MergerSamples


class Binary:
    analysis_domain, xp, merger_response = "STFT", np, "production"
    data_t0, dt, nperseg = 100.25, 5.0, 256
    domain_settings = SimpleNamespace(N=1200)
    tukey_alpha, freq_min, freq_max = 0.1, 0.0, 0.1
    waveform = SimpleNamespace(ells=[2], mms=[2], negative_ls=[2], negative_mms=[-2])
    use_reference_time = True

    def _production_tracks(self, theta, runtime):
        position = int(theta[-1].item())
        x = self.data_t0 + self.dt * np.linspace(13, 864, 80)
        x = np.broadcast_to(x, (2, x.size)).copy()
        a = np.broadcast_to(np.array([1.0, 0.3])[:, None, None], (2, 3, x.shape[1])).copy()
        a[..., [0, -1]] = 0
        out = TDTDIOutput(x, a, np.zeros_like(a), 0.035 * x, fill_splines=True, force_backend="cpu")
        out.sample_support = np.tile(self.data_t0 + self.dt * np.array([21, 1000]), (2, 1))
        fit = SimpleNamespace(num_modes=2, num_binaries=1, parts=None, output=out)
        lo, hi = max(21, position), min(1001, position + 120)
        if lo >= hi:
            return fit, None
        values = np.cos(np.arange(lo, hi)[None] * np.array([[0.2], [0.11], [0.38]]))
        return fit, MergerSamples(lo, values)


def params(position):
    return (np.asarray(0.0),) * 10 + (np.asarray(position),)


@pytest.mark.parametrize("tol", [0.0, 1e-4])
def test_shared_samples_moving_support_and_reorder(tol):
    wf = Binary()
    adapter = MBHDirectSTFT(wf, tol=tol, overlap=4, max_pairs=512)
    grid = adapter.grid
    ticks = np.arange(wf.domain_settings.N)
    take = grid.start[:, None] + np.arange(grid.nperseg)
    positions = [50, 900, -20, 1300]  # interior, beyond last knot, clipped, wholly outside
    singles = []
    for pos in positions:
        result = adapter(*params(pos))
        fit, patch = wf._production_tracks(params(pos), {})
        times = wf.data_t0 + ticks * wf.dt
        samples = fit.output.eval_tdi(times, error_out_of_bounds=False).sum(axis=0)
        if patch is not None:
            samples[:, patch.first:patch.stop] = patch.xyz
        want = grid.transform(samples[:, take])
        cached = adapter.tracks(*params(pos))
        full = dense_stft(cached, grid)
        np.testing.assert_allclose(full[0], want, rtol=2e-13, atol=1e-11)
        touched = cached.replacements.segments(grid)[1][0]
        np.testing.assert_allclose(result[0][0][:, touched], want[:, touched], rtol=2e-13, atol=1e-11)
        np.testing.assert_array_equal(result[0], direct_stft(cached, grid, tol, max_pairs=512))
        if not tol:
            np.testing.assert_array_equal(result[0], full)
        singles.append(result)

    order = [1, 2, 0, 1, 3]
    batch = adapter(*params([positions[i] for i in order]), ref_freq=np.array([0.001, 0.002]))
    for j in range(3):
        assert batch[j].tobytes() == np.concatenate([singles[i][j] for i in order]).tobytes()


def test_subset_clock_and_empty_cubic_support():
    wf = Binary()
    adapter = MBHDirectSTFT(wf, overlap=4)
    tracks = adapter.tracks(*params(900))
    grid = adapter.grid
    sub = replace(grid, t0=grid.t0 + 64 * grid.dt, start=grid.start[1:] - 64)
    whole = dense_stft(tracks, grid)
    np.testing.assert_array_equal(dense_stft(tracks, sub), whole[:, :, 1:])
    for off in (replace(sub, t0=sub.t0 + 0.01), replace(sub, dt=2.5)):
        with pytest.raises(ValueError, match="original detector clock"):
            direct_stft(tracks, off)


def test_overlapping_windows_sample_the_exterior_once():
    from lisatools.direct_stft import stft

    adapter = MBHDirectSTFT(Binary(), overlap=4)
    tracks = adapter.tracks(*params(210))
    grid = replace(adapter.grid, start=np.array([64, 128, 192, 256]))
    with patch.object(stft, "_family_track", wraps=stft._family_track) as evaluate:
        dense_stft(tracks, grid, max_pairs=64)
    # One family of two modes. All four windows share one span [64,512).
    queried = np.concatenate([call.args[3] for call in evaluate.call_args_list])
    ticks = np.r_[64:210, 330:512]
    np.testing.assert_array_equal(queried, grid.t0 + ticks * grid.dt)


@pytest.mark.parametrize("backend", ["native", "jax"])
def test_cpu_family_sampler_reordered_bounded_singletons(backend):
    wf = Binary()
    adapter = MBHDirectSTFT(wf, tol=1e-4, overlap=2, family_backend=backend, stats=True)
    singles = [adapter(*params(i)) for i in (0, 900)]
    order = [1, 0, 1]
    batch = adapter(*params([900, 0, 900]))
    assert adapter.last_stats["replacement_segments"] > 0
    for j in range(3):
        assert batch[j].tobytes() == np.concatenate([singles[i][j] for i in order]).tobytes()
    cached = adapter.tracks(*params([900, 0, 900]))
    np.testing.assert_allclose(dense_stft(cached, adapter.grid, family_backend=backend),
                               dense_stft(cached, adapter.grid), rtol=2e-13, atol=1e-11)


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


@pytest.mark.skipif(find_spec("cupy") is None and os.getenv("LISATOOLS_REQUIRE_CUDA") != "1",
                    reason="CUDA box check; set LISATOOLS_REQUIRE_CUDA=1 for strict execution")
@pytest.mark.parametrize("backend", ["array", "native", "jax"])
def test_cuda_shared_samples_before_overlapping_ffts(backend):
    import cupy as cp
    from lisatools.direct_stft import stft

    # Independent reference: overwrite a single dense CPU timeline, then take window views.
    wf = Binary()
    adapter = MBHDirectSTFT(wf, overlap=4)
    grid = replace(adapter.grid, start=np.array([64, 128, 192, 256]))
    fit, patch_block = wf._production_tracks(params(210), {})
    ticks = np.arange(wf.domain_settings.N)
    signal = fit.output.eval_tdi(wf.data_t0 + ticks * wf.dt, error_out_of_bounds=False).sum(axis=0)
    signal[:, patch_block.first:patch_block.stop] = patch_block.xyz
    expected = grid.transform(signal[:, grid.start[:, None] + np.arange(grid.nperseg)])
    tracks = adapter.tracks(*params(210))
    with cp.cuda.Stream(non_blocking=True):
        gpu = replace(tracks, knots=cp.asarray(tracks.knots),
                      envelope=tuple(map(cp.asarray, tracks.envelope)), phase=tuple(map(cp.asarray, tracks.phase)),
                      row=cp.asarray(tracks.row), family=cp.asarray(tracks.family),
                      sample_support=cp.asarray(tracks.sample_support),
                      replacements=replace(tracks.replacements,
                                           rows=((patch_block.first, cp.asarray(patch_block.xyz)),)))
        with patch.object(stft, "_family_track", wraps=stft._family_track) as evaluate:
            result = direct_stft(gpu, grid, 1e-4, max_pairs=128, family_backend=backend)
        assert isinstance(result, cp.ndarray)
        np.testing.assert_allclose(result[0].get(), expected, rtol=2e-12, atol=1e-10)
        # One family, four windows: every exterior detector tick evaluated exactly once.
        queried = cp.concatenate([call.args[3] for call in evaluate.call_args_list])
        np.testing.assert_array_equal(queried.get(), wf.data_t0 + wf.dt * np.r_[64:210, 330:512])
