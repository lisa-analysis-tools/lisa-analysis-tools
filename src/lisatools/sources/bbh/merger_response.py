"""Finite-cadence merger projection for MBHB mode splines."""

import numpy as np

from ...utils.constants import C_SI, MTSUN_SI
from ..waveformbase import TDPyResponseWaveformBase

MERGER_ORDER = 30


def minimum_receiver_buffer(orbits, dt):
    """Minimum history in samples required by pyResponseTDI.get_projections."""
    x = orbits.x_base
    radius = float((np.sum(x * x, axis=-1) ** 0.5).max())
    return int(radius / C_SI) + 12 * MERGER_ORDER + 2 * int(100.0 / dt)


def project_merger(wave, times, xyz, generator, params, delay, epoch, support):
    """Blend a bounded six-link projection into summed XYZ on the detector grid.

    The incident clock is the uniform Phentax clock, including its fractional
    offset from the detector grid. Reuse the local-time input splines so no
    additional waveform generation or full-duration polarizations are needed.
    """
    xp, dt = wave.xp, wave.dt
    psi, ra, dec, merger = params[-4:]
    mass = float((params[0][0] + params[1][0]) * MTSUN_SI)
    peak = float(merger[0] + wave.waveform_t0 + delay[0])
    start, stop, incident_start = map(float, support)
    origin = float(times[0])
    lo = max(0, int(np.ceil((max(start, peak - 512 * mass) - origin) / dt)))
    hi = min(times.size, int(np.floor((min(stop, peak + 512 * mass) - origin) / dt)) + 1)
    if lo >= hi:
        return

    # Keep the receiver's full input history on each side of the crop.
    margin = wave.buffer_time + wave.tdi_buffer_time + abs(float(delay[0]))
    first = max(0, int(np.floor((origin + lo * dt - margin - incident_start) / dt)))
    last = min(
        int(np.rint((stop - incident_start) / dt)),
        int(np.ceil((origin + hi * dt + margin - incident_start) / dt)),
    )
    incident = incident_start + dt * xp.arange(first, last + 1)
    query = incident - epoch
    knots = generator.amp.x[0]
    valid = (query >= knots[0]) & (query <= knots[-1])
    q = xp.broadcast_to(xp.clip(query, knots[0], knots[-1]), (generator.num_sub, query.size))
    strain = (-2 * generator.amp(q) * xp.exp(1j * generator.phase(q))).sum(axis=0)
    strain = xp.where(valid, strain * xp.exp(2j * psi[0]), 0.0)

    settings = wave.wrapper_kwargs
    settings.pop("zero_inclination")
    receiver = TDPyResponseWaveformBase(
        **settings, order=MERGER_ORDER, buffer_time=wave.buffer_time
    )
    clock, projected = receiver._apply_response(
        incident - wave.waveform_t0 - merger[0], strain.real, strain.imag, ra, dec, merger
    )
    if not clock.size:
        raise ValueError("Empty merger response within the waveform support")
    offset = int(xp.rint((times[lo] - clock[0, 0]) / dt))
    if (
        offset < 0
        or offset + hi - lo > clock.shape[1]
        or abs(float(clock[0, offset] - times[lo])) > 1e-7
    ):
        raise ValueError("Merger response does not span the detector interval")
    # Keep a flat central region, then smoothly release the correction.
    distance = xp.abs(times[lo:hi] - peak) / mass
    weight = 0.5 * (1 + xp.cos(xp.pi * xp.clip((distance - 256) / 256, 0, 1)))
    section = xyz[:, lo:hi]
    section += weight * (projected[0, :, offset : offset + hi - lo] - section)
