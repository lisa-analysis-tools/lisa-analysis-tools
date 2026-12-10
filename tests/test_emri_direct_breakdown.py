"""Sample signed chirps and folded frequencies on a known finite data window."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "validation"))
from emri_direct_breakdown import sampled

sys.path.pop(0)


def test_real_midpoint_and_fitted_harmonics_include_folded_image_and_nyquist():
    n, dt, start = 16, 0.5, 125.25
    win = np.hanning(n)
    grid = SimpleNamespace(
        dt=dt,
        duration=n * dt,
        nperseg=n,
        num_freqs=n // 2 + 1,
        transform=lambda x, xp: dt * xp.fft.rfft(x * win),
    )
    a = np.array([-0.8, 0.6])[:, None] * np.array([1.0, 0.5, -0.4])
    a[0, 0] = 0.0
    slope = np.array([0.03, -0.02])[:, None] * np.array([1.0, -0.7, 0.25])
    p = np.array([0.25, -0.6])[:, None] + np.array([0.1, 0.0, -0.1])
    f = np.broadcast_to(np.array([1.25, -0.3125])[:, None], a.shape)
    df = np.full(a.shape, 0.01)
    u = dt * np.arange(n) - grid.duration / 2

    def fitted(t):
        x = t - start - grid.duration / 2
        car = 2 * np.pi * f[:, 0, None] * x
        res = p[..., None] + np.pi * df[..., None] * x**2 + 0.005 * x**3
        return a[..., None] + slope[..., None] * x, res, car

    source = SimpleNamespace(
        xp=np,
        eval_envelope=fitted,
        eval_tracks=lambda t: tuple(v[..., None] for v in (a, p, f, df)),
    )
    spectra, info = sampled(source, grid, np.array([start]), 3)
    assert info["above_nyquist_centres"] == 3
    z = p[..., None] + 2 * np.pi * f[..., None] * u + np.pi * df[..., None] * u * u
    q = a[..., None] * np.cos(z)
    amp = a[..., None] + slope[..., None] * u
    for name, series in [
        ("midpoint", q.sum(axis=0)),
        ("midpoint_without_super_nyquist_centres", q[1]),
        ("linear_amp_midpoint_phase", (amp * np.cos(z)).sum(axis=0)),
        ("fitted_amp_midpoint_phase", (amp * np.cos(z)).sum(axis=0)),
        ("fitted", (amp * np.cos(z + 0.005 * u**3)).sum(axis=0)),
    ]:
        expected = dt * np.fft.fft(series * win)[:, : n // 2 + 1]
        np.testing.assert_allclose(spectra[name][:, 0], expected, atol=1e-14)
