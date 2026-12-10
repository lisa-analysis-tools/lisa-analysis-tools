"""The positive-frequency signed-amplitude integral, including a zero crossing."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from numpy.polynomial.legendre import leggauss

from lisatools.stft_tracks import STFTTrackAccumulator, stft_templates_from_tracks


def quadrature(amp, derivative, phase, f, fdot, bins, duration, span, alpha):
    """Integrate (A + A' u) exp(i phi) w(t) exp(-2 pi i k t) with midpoint u."""
    if f < 0:
        f, phase, fdot = -f, -phase, -fdot
    ramp = alpha * span / 2
    edges = [0, ramp, span - ramp, span] if alpha else [0, span]
    nodes, weights = leggauss(80)
    result = np.zeros(len(bins), complex)
    for start, end in zip(edges, edges[1:]):
        t = (end - start) * nodes / 2 + (end + start) / 2
        u = t - duration / 2
        w = (
            0.5 - 0.5 * np.cos(np.pi * np.minimum(np.minimum(t, span - t) / ramp, 1))
            if alpha
            else np.ones_like(t)
        )
        arg = 2 * np.pi * (f * u - bins[:, None] * t) + np.pi * fdot * u**2
        result += ((end - start) / 2) * np.exp(1j * arg) @ (weights * w * (amp + derivative * u))
    return np.exp(1j * phase) * result


class SignedMomentTest(unittest.TestCase):
    def check_backend(self, implementation, backend="cpu"):
        duration, nf = 1024.0, 7
        bins = np.arange(8, 8 + nf) / duration
        # Include the exactly centred, symmetric, essentially unchirped null and
        # a negative-frequency partner with a negative midpoint amplitude.
        amp = np.array([0.0, -1.5, 1e-300])[:, None, None]
        deriv = np.array([0.003, 0.002, -0.0015])[:, None, None]
        phase = np.array([0.4, 0.6, -0.2])[:, None, None]
        f = np.array([10.0, -11.2, 12.35])[:, None, None] / duration
        d = np.array([0.0, 0.87, -0.37])[:, None, None] / duration**2
        for alpha, samples in [(0.0, None), (0.2315, None), (0.2315, 256)]:
            with self.subTest(alpha=alpha, samples=samples):
                acc = STFTTrackAccumulator(
                    duration,
                    bins[0],
                    nf,
                    alpha,
                    window_samples=samples,
                    linear_envelope=True,
                    implementation=implementation,
                    force_backend=backend,
                )
                span = duration if samples is None else duration * (samples - 1) / samples
                expected = np.stack(
                    [
                        quadrature(
                            a.item(),
                            v.item(),
                            p.item(),
                            fr.item(),
                            rate.item(),
                            bins,
                            duration,
                            span,
                            alpha,
                        )
                        for a, v, p, fr, rate in zip(amp, deriv, phase, f, d)
                    ]
                )

                def run(indices, rows):
                    fields = [v[indices] for v in (amp, phase, f, d)]
                    out = acc(
                        *fields,
                        component_row=rows,
                        scale=1,
                        n_side=nf,
                        amp_derivative=deriv[indices],
                    )[:, 0, 0]
                    return out.get() if hasattr(out, "get") else out

                singles = [run([i], [0])[0] for i in range(3)]
                np.testing.assert_allclose(singles, expected, rtol=2e-7, atol=2e-6)
                np.testing.assert_array_equal(
                    run([1, 0, 2], [1, 0, 0]), [singles[0] + singles[2], singles[1]]
                )

    def test_native_quadrature_and_batch(self):
        self.check_backend("native")

    def test_jax_quadrature_and_batch(self):
        self.check_backend("jax")

    def test_cuda_quadrature_and_batch(self):
        from tests.test_stft_track_sum import _gpu_backend

        backend = _gpu_backend()
        if backend is None:
            self.skipTest("CUDA backend required")
        for implementation in ("native", "jax"):
            self.check_backend(implementation, backend)

    def test_derivative_flags_and_exact_routing(self):
        x = np.zeros((1, 1, 3))
        derivative = np.array([[[1.0, np.nan, -1.0]]])
        acc = STFTTrackAccumulator(32.0, 0.0, 8, linear_envelope=True)
        with self.assertRaisesRegex(ValueError, "only one"):
            acc(x, x, x, x, slope=x, amp_derivative=x)

        def tracks(t, *, with_amp_derivative=False):
            fields = (x, x, x + 3 / 32, x)
            return (*fields, derivative) if with_amp_derivative else fields

        def span():
            return np.array([0.0]), np.array([96.0])

        source = SimpleNamespace(
            num_rows=1,
            component_row=np.array([0]),
            eval_tracks=tracks,
            signal_span=span,
            track_span=span,
            td_channels=lambda row, t: np.zeros((1, len(t))),
        )
        seg = np.arange(3) * 32.0
        pixels, info = stft_templates_from_tracks(
            source, acc, seg, 1.0, with_amp_derivative=True, return_info=True
        )
        np.testing.assert_array_equal(info["mode"], [[1, 2, 1]])
        self.assertGreater(np.abs(pixels[0, 0, 0]).max(), 0.0)
        np.testing.assert_array_equal(pixels[0, 0, 1], 0.0)
        np.testing.assert_array_equal(pixels[0, 0, 2], -pixels[0, 0, 0])

    def test_symmetric_nearly_monochromatic_first_moment(self):
        length = 4096.0
        # The pure first moment vanishes at exact resonance on a symmetric
        # interval. An infinitesimal detuning instead gives a small nonzero
        # imaginary moment, including when its endpoints straddle the Fresnel seam.
        detuned = float.fromhex("0x1.8e10d3a69204cp-37")
        for impl in ("native", "jax"):
            acc = STFTTrackAccumulator(length, 0.0, 1, linear_envelope=True, implementation=impl)
            for f in (0.0, detuned):
                for d in (-1e-22, 0.0, 1e-22):
                    with self.subTest(backend=impl, f=f, d=d):
                        z = np.zeros((1, 1, 1))
                        value = acc(z, z, z + f, z + d, amp_derivative=z + 1, scale=1).item()
                        expected = quadrature(
                            0.0, 1.0, 0.0, f, d, np.array([0.0]), length, length, 0.0
                        )[0]
                        self.assertLess(abs(value - expected), 3e-15 * length**2)

    @unittest.skipUnless(
        os.environ.get("RUN_EMRI_MOMENT_PHYSICAL") == "1", "Run 2 source brick and FEW required"
    )
    def test_run2_day17_signed_spline_and_projection(self):
        args = SimpleNamespace(
            phase="compare",
            coverage="pilot",
            backend="cpu",
            index=3,
            mojito=os.environ["MOJITO_DATA_PATH"],
        )
        validation = Path(__file__).resolve().parents[1] / "scripts" / "validation"
        with patch.object(sys, "path", [str(validation), *sys.path]):
            import emri_run2_sweep as sweep

            _, wf, grid, rows, kw, _, _ = sweep.prepare(args)
        wf.linear_envelope = True
        source, _, _ = wf._track_source(*rows[0][2], **kw)
        t = grid.t0 + grid.start[17:18] * grid.dt + grid.duration / 2
        amp, phase, f, fdot, derivative = source.eval_tracks(t, with_amp_derivative=True)
        stencil = (source.eval_envelope(t + 5)[0] - source.eval_envelope(t - 5)[0]) / 10
        scale = np.abs(derivative).max()
        self.assertGreater(scale, 0)
        slope_error = np.abs(derivative - stencil).max() / scale
        self.assertLess(slope_error, 2e-6)

        # Test bins around the strongest derivative, with the physical segment duration,
        # endpoint convention and Tukey fraction. Quadrature integrates the signed cosine's
        # positive-frequency branch as projected by the accumulator.
        index = np.unravel_index(np.abs(derivative).argmax(), derivative.shape)
        fields = [v[index] for v in (amp, phase, f, fdot)]
        bins = (np.rint(fields[2] * grid.duration) + np.arange(-3, 4)) / grid.duration
        span = (grid.nperseg - 1) * wf.dt
        ref = quadrature(
            fields[0], derivative[index], *fields[1:], bins, grid.duration, span, wf.tukey_alpha
        )
        errors = {}
        for impl in ("native", "jax"):
            acc = STFTTrackAccumulator(
                grid.duration,
                bins[0],
                bins.size,
                wf.tukey_alpha,
                window_samples=grid.nperseg,
                linear_envelope=True,
                implementation=impl,
            )
            arrays = [np.full((1, 1, 1), v) for v in fields]
            got = acc(
                *arrays,
                amp_derivative=np.full_like(arrays[0], derivative[index]),
                scale=1,
                n_side=7,
            ).ravel()
            errors[impl] = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            self.assertLess(errors[impl], 3e-7)
        print(
            f"Run 2 source 3, day 17, {amp.shape[0]} harmonics, derivative residual {slope_error:.6g}, "
            f"quadrature residuals native {errors['native']:.6g} JAX {errors['jax']:.6g}"
        )
