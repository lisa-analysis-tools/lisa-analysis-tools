"""Half-sample alignment of the production response with heterogeneous left padding."""

import numpy as np
import pytest


def check_padded_rows(wf):
    dt = wf.dt
    data_t0 = wf.data_t0
    lengths = (1023, 1024, 1021)
    # Both nearest-even directions occur on rows with an odd number of leading pads.
    offsets = (10.5, 15.0, 11.5)
    times = [np.arange(n) * dt for n in lengths]
    waves = [1e-21 * np.exp(1j * (0.008 + i * 0.001) * t) for i, t in enumerate(times)]
    mergers = data_t0 + dt * np.array(offsets)
    ra, dec = np.array([0.3, 1.2, 0.7]), np.array([-0.1, 0.3, 0.2])
    singletons = []
    for i, t in enumerate(times):
        labels, channels = wf._apply_response(
            t, waves[i].real, waves[i].imag, float(ra[i]), float(dec[i]), float(mergers[i])
        )
        expected = data_t0 + dt * np.rint(offsets[i]) + t
        np.testing.assert_array_equal(labels, expected)
        singletons.append(np.asarray(channels))
        assert np.any(singletons[-1])

    for order in ([0], [1], [2], [0, 1, 2], [2, 0, 1]):
        width = max(lengths[i] for i in order)
        pad = np.array([width - lengths[i] for i in order])
        batch_times = dt * (np.arange(width) - pad[:, None])
        strain = np.stack([np.pad(waves[i], (p, 0)) for i, p in zip(order, pad, strict=True)])
        labels, channels = wf._apply_response(
            batch_times, strain.real, strain.imag, ra[order], dec[order], mergers[order], num_pad=pad
        )
        for b, i in enumerate(order):
            p = pad[b]
            expected = data_t0 + dt * np.rint(offsets[i]) + times[i]
            np.testing.assert_array_equal(labels[b, p:], expected)
            np.testing.assert_array_equal(channels[b, :, :p], 0)
            if len(order) == 1:
                np.testing.assert_array_equal(channels[b], singletons[i])
            else:
                # The delayed projection sums floating-point interpolants at different
                # array indices in the padded and unpadded kernels.
                np.testing.assert_allclose(channels[b, :, p:], singletons[i], atol=1e-31, rtol=0)


@pytest.mark.parametrize("backend", ["cpu", "jax"])
def test_production_response_half_sample_batch_alignment(backend):
    if backend == "jax":
        pytest.importorskip("jax")
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import TDSettings
    from lisatools.sources.waveformbase import TDPyResponseWaveformBase

    orbits = EqualArmlengthOrbits(force_backend="cpu", linear_interp_setup=False, dt=3600.0)
    orbits._ensure_configured()
    wf = TDPyResponseWaveformBase(
        waveform_t0=0.0,
        data_td_settings=TDSettings(N=8192, dt=5.0, t0=1_000_000.25),
        sampling_frequency=0.2,
        tdi_generation="1st generation",
        tdi_channels="XYZ",
        orbits=orbits,
        order=15,
        buffer_time=4000.0,
        force_backend=backend,
    )
    check_padded_rows(wf)
