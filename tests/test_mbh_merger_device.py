"""Finite-cadence projection against a full, uncropped production receiver.

Strict CUDA box run (requires CuPy, native CUDA LAT/GBT and CUDA JAX):
LISATOOLS_REQUIRE_CUDA=1 python -m pytest -q tests/test_mbh_merger_device.py -k cuda
"""

from importlib.util import find_spec
import os
from types import SimpleNamespace

import numpy as np
import pytest

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings
from lisatools.response.tdionfly import waveform_stream
from lisatools.sources.bbh.merger_response import assemble_rows, project_merger, source_rows
from lisatools.sources.bbh.waveform import PhenomTHMTDIOnFlyWaveform
from lisatools.utils.constants import MTSUN_SI


EPOCH = 1_000_000.25
DT = 5.0
PARAMS = (4e5, 3e5, 0.1, -0.2, 30000., 0.2, 0.7, 0.31, 1.2, -0.1, 6002.5)


def waveform(owner, projection):
    return PhenomTHMTDIOnFlyWaveform(
        waveform_kwargs=dict(coarse_grain=True, higher_modes=[33]),
        Tobs=20000., start_freq=1e-3,
        waveform_t0=EPOCH, data_td_settings=TDSettings(2048, DT, t0=EPOCH, force_backend=owner),
        orbits=EqualArmlengthOrbits(force_backend=owner, linear_interp_setup=False, dt=3600.),
        tdi_generation="2nd generation", stft_dt=640., force_backend=owner,
        buffer_time=4500., merger_response="production", merger_backend=projection,
    )


def mode_samples(xp, t):
    amp = xp.stack((1.1 + 1e-6 * t, 0.4 - 2e-6 * t))
    phase = xp.stack((0.031 * t, -0.013 * t + 0.4))
    return amp, phase


def full_reference(wf, theta, uniform):
    # Incident polarizations independently known at *all* source samples.
    a, phi = mode_samples(np, uniform)
    h = (a * np.exp(-1j * phi)).sum(axis=0) * np.exp(2j * PARAMS[7])
    time, xyz = wf._merger_receiver._apply_response(uniform, h.real, h.imag, *theta[-3:])
    return time[0], xyz[0]


def check_projection(owner, projection):
    import jax
    import jax.numpy as jnp
    from phentax.waveform import mass_to_second

    cpu = waveform("cpu", "array")
    wf = cpu if (owner, projection) == ("cpu", "array") else waveform(owner, projection)
    xp = wf.xp
    assert (xp.__name__ == "cupy") == (owner == "cuda")
    assert wf._merger_device.platform == ("gpu" if owner == "cuda" else "cpu")
    receiver = wf._merger_receiver
    assert receiver.response.is_jax == (projection == "jax")
    assert receiver.response.order == 20
    assert wf.kwargs["merger_backend"] == projection
    assert wf.start_freq.devices() == {wf._merger_device}

    theta, _ = next(source_rows(wf, tuple(xp.asarray(v) for v in PARAMS), {}))
    theta_cpu = tuple(np.array([v]) for v in PARAMS)
    total = sum(PARAMS[:2])
    last = 3000
    with jax.default_device(wf._merger_device):
        mass = jnp.array([total])
        params = SimpleNamespace(total_mass=mass, Mt_end=jnp.array([600.]),
                                 Mdelta_t=DT / (mass * MTSUN_SI))
        uniform = np.asarray(mass_to_second(
            params.Mt_end - jnp.arange(last, -1, -1) * params.Mdelta_t, mass
        ))
        clock, reference = full_reference(cpu, theta_cpu, uniform)
        support = xp.asarray([clock[0], clock[-1]])
        # Give the two fitted positive/negative-frequency modes ample prehistory.
        knots = xp.arange(-15000., 3100., 20.)
        a, phi = mode_samples(xp, knots)
        modes = knots[None], a[None], phi[None]
        level = 0.003
        out = SimpleNamespace(x=xp.asarray([[clock[0], clock[-1]]]),
                              eval_tdi=lambda ts, **k: xp.full((1, 3, ts.size), level))
        with waveform_stream(xp):
            patch = project_merger(wf, theta, modes, SimpleNamespace(output=out),
                                   support, params, jnp.asarray(last))
    assert patch is not None and isinstance(patch.xyz, xp.ndarray)
    # Inspect the actual buffers produced by the six-link kernel, before the blend.
    links = receiver.response.y_gw_flat
    if projection == "jax":
        assert isinstance(links, jax.Array)
        assert links.devices() == {wf._merger_device}
        assert links.dtype == jnp.float64
    else:
        assert isinstance(links, xp.ndarray)
        assert receiver.response.backend.name == wf.backend_name
    if owner == "cuda":
        assert patch.xyz.device.id == xp.cuda.Device().id
    peak = EPOCH + PARAMS[-1] + cpu.detector_frame_delay(*theta_cpu[-3:]).item()
    detector = EPOCH + np.arange(wf.domain_settings.N) * DT
    keep = ((abs(detector - peak) <= 512 * total * MTSUN_SI) &
            (detector >= clock[0]) & (detector <= clock[-1]))
    indices = np.flatnonzero(keep)
    assert (patch.first, patch.stop) == (indices[0], indices[-1] + 1)
    t = detector[keep]
    take = np.rint((t - clock[0]) / DT).astype(int)
    weight = 0.5 * (1 + np.cos(np.pi * np.clip((abs(t - peak) / (total * MTSUN_SI) - 256) / 256, 0, 1)))
    expected = level + weight * (reference[:, take] - level)
    assert np.max(abs(expected)) > 1e-3 and np.any((weight > 0) & (weight < 1))
    host = np.asarray if xp is np else xp.asnumpy
    np.testing.assert_allclose(host(patch.xyz), expected, atol=2e-10, rtol=2e-10)

    # Reordering and extending a partial row must preserve the owner's bits.
    start = int(indices[0] // wf.nperseg) * wf.nperseg
    first_segment = xp.asarray(detector[start:start + wf.nperseg])
    rows = [(first_segment, xp.zeros((3, wf.nperseg)), patch),
            (first_segment + 3 * DT, xp.ones((3, wf.nperseg)), None)]
    singles = [assemble_rows(wf, [r]) for r in rows]
    mixed = assemble_rows(wf, rows[::-1])
    for i, (labels, xyz) in enumerate(reversed(singles)):
        np.testing.assert_array_equal(host(mixed[0][i, :labels.size]), host(labels[0]))
        np.testing.assert_array_equal(host(mixed[1][i, :, :labels.size]), host(xyz[0]))
    offset = patch.first - start
    np.testing.assert_array_equal(host(singles[0][1][0, :, offset:offset+t.size]), host(patch.xyz))


@pytest.mark.parametrize("projection", ["array", "jax"])
def test_cpu_full_receiver(projection):
    check_projection("cpu", projection)


cuda = pytest.mark.skipif(
    find_spec("cupy") is None and os.getenv("LISATOOLS_REQUIRE_CUDA") != "1",
    reason="CUDA box check; set LISATOOLS_REQUIRE_CUDA=1 for strict execution",
)


@cuda
@pytest.mark.parametrize("projection", ["array", "jax"])
def test_cuda_full_receiver(projection):
    import cupy
    assert cupy.cuda.runtime.getDeviceCount() > 0
    with cupy.cuda.Stream(non_blocking=True):
        check_projection("cuda", projection)

def check_public(owner):
    """Call the installed Phentax generator, the track builder, patch and STFT."""
    native = waveform(owner, "array")
    jax_wf = waveform(owner, "jax")
    xp = native.xp
    params = tuple(xp.asarray([v]) for v in PARAMS)
    gold = tuple(v.copy() for v in native(*params))
    test = jax_wf(*params)
    assert native._merger_receiver.response.y_gw_flat is not None
    assert jax_wf._merger_receiver.response.y_gw_flat.devices() == {jax_wf._merger_device}
    assert native.xp is jax_wf.xp and (xp.__name__ == "cupy") == (owner == "cuda")
    for a, b in zip(test, gold, strict=True):
        assert isinstance(a, xp.ndarray) and a.shape == b.shape
    assert xp.array_equal(test[1], gold[1]) and xp.array_equal(test[2], gold[2])
    scale = float(abs(gold[0]).max())
    assert scale > 0 and float(abs(test[0] - gold[0]).max()) < 2e-8 * scale


def test_cpu_public_phentax():
    check_public("cpu")


@cuda
def test_cuda_public_phentax():
    import cupy
    assert cupy.cuda.runtime.getDeviceCount() > 0
    with cupy.cuda.Stream(non_blocking=True):
        check_public("cuda")
