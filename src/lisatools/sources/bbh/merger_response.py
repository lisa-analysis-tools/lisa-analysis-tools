"""Finite-cadence merger projection for MBHB mode splines."""

from typing import NamedTuple

import numpy as np

from ...utils.constants import C_SI, MTSUN_SI
from ..waveformbase import TDPyResponseWaveformBase


def minimum_receiver_buffer(orbits, dt, order):
    """Minimum history in samples required by pyResponseTDI.get_projections."""
    x = orbits.x_base
    radius = float((np.sum(x * x, axis=-1) ** 0.5).max())
    return int(radius / C_SI) + 12 * order + 2 * int(100.0 / dt)


def _receiver(wave):
    """Reuse the receiver only while its orbit tables and settings are current."""
    device = None if wave.xp is np else wave.xp.cuda.runtime.getDevice()
    key = (
        device,
        wave.force_backend,
        wave.waveform_t0,
        wave.dt,
        wave.sampling_frequency,
        wave.tdi_generation,
        wave.tdi_channels,
        wave.buffer_time,
        wave.order,
        wave.run_async,
        id(wave.domain_settings),
    )
    # Reconfiguring an orbit replaces its argument list, even if the Python
    # orbit object itself survives. Keep the list alive for identity checks.
    tables = wave.orbits.pycppdetector_args
    cache = getattr(wave, "_merger_receiver", None)
    if cache is None or cache[0] != key or cache[1] is not tables:
        settings = wave.wrapper_kwargs
        settings.pop("zero_inclination")
        receiver = TDPyResponseWaveformBase(
            **settings, order=wave.order, run_async=wave.run_async, buffer_time=wave.buffer_time
        )
        wave._merger_receiver = cache = (key, tables, receiver)
    return cache[2]


class _Crop(NamedTuple):
    index: int
    lo: int
    hi: int
    mass: float
    peak: float
    origin: float
    incident_start: float
    first: int
    size: int


def _crops(wave, rows):
    """Read back all scalar bounds together, before starting the direct receiver."""
    xp, dt = wave.xp, wave.dt
    metadata = xp.stack(
        [
            xp.stack(
                (
                    r.params[0][0],
                    r.params[1][0],
                    r.params[-1][0],
                    r.delay[0],
                    r.dense[0],
                    *r.support,
                )
            )
            for r in rows
        ]
    )
    if xp is not np:
        metadata = metadata.get()
    for i, (m1, m2, merger, delay, origin, start, stop, incident_start) in enumerate(metadata):
        mass = (m1 + m2) * MTSUN_SI
        peak = merger + wave.waveform_t0 + delay
        lo = max(0, int(np.ceil((max(start, peak - 512 * mass) - origin) / dt)))
        hi = min(
            rows[i].dense.size, int(np.floor((min(stop, peak + 512 * mass) - origin) / dt)) + 1
        )
        if lo >= hi:
            continue
        margin = wave.buffer_time + wave.tdi_buffer_time + abs(delay)
        first = max(0, int(np.floor((origin + lo * dt - margin - incident_start) / dt)))
        last = min(
            int(np.rint((stop - incident_start) / dt)),
            int(np.ceil((origin + hi * dt + margin - incident_start) / dt)),
        )
        yield _Crop(i, lo, hi, mass, peak, origin, incident_start, first, last + 1 - first)


def _groups(wave, crops):
    """Keep padding below one crop length and inside the orbit tables."""
    sc, ds, ns, lt, dl, nl = wave.orbits.pycppdetector_args[:6]
    end = min(sc + ds * (ns - 1), lt + dl * (nl - 1))
    group = []
    for crop in sorted(crops, key=lambda c: -c.size):
        if group:
            width = group[0].size
            padded_end = crop.incident_start + (crop.first + width) * wave.dt + wave.buffer_time
            if width > 2 * crop.size or padded_end > end:
                yield group
                group = []
        group.append(crop)
    if group:
        yield group


def _project_group(wave, receiver, rows, crops, xyz):
    """Reconstruct only the merger polarizations and project the group together."""
    xp, dt = wave.xp, wave.dt
    width = crops[0].size
    strain = xp.zeros((len(crops), width), dtype=xp.complex128)
    times = xp.empty((len(crops), width))
    ticks = xp.arange(width)
    for i, crop in enumerate(crops):
        row = rows[crop.index]
        gen = row.generator
        # Preserve the fractional offset of the uniform Phentax clock.
        incident = crop.incident_start + dt * (ticks + crop.first)
        times[i] = incident - wave.waveform_t0 - row.params[-1][0]
        query = incident[: crop.size] - row.epoch
        knots = gen.amp.x[0]
        valid = (query >= knots[0]) & (query <= knots[-1])
        q = xp.broadcast_to(xp.clip(query, knots[0], knots[-1]), (gen.num_sub, query.size))
        h = (-2 * gen.amp(q) * xp.exp(1j * gen.phase(q))).sum(axis=0)
        strain[i, : crop.size] = xp.where(valid, h * xp.exp(2j * row.params[-4][0]), 0.0)

    ra, dec, merger = (
        xp.concatenate([rows[c.index].params[k] for c in crops]) for k in (-3, -2, -1)
    )
    clock, projected = receiver._apply_response(
        times, strain.real, strain.imag, ra, dec, merger, need_grid_hint=False
    )
    if not clock.size:
        raise ValueError("Empty merger response within the waveform support")
    # One read per group verifies the actual receiver alignment after its common trim.
    origins = clock[:, 0] if xp is np else clock[:, 0].get()
    for i, crop in enumerate(crops):
        lo, hi = crop.lo, crop.hi
        delta = crop.origin + lo * dt - origins[i]
        offset = int(np.rint(delta / dt))
        if offset < 0 or offset + hi - lo > clock.shape[1] or abs(delta - offset * dt) > 1e-7:
            raise ValueError("Merger response does not span the detector interval")
        distance = xp.abs(rows[crop.index].dense[lo:hi] - crop.peak) / crop.mass
        weight = 0.5 * (1 + xp.cos(xp.pi * xp.clip((distance - 256) / 256, 0, 1)))
        section = xyz[crop.index, :, lo:hi]
        section += weight * (projected[i, :, offset : offset + hi - lo] - section)


def project_mergers(wave, rows, xyz):
    """Blend the bounded six-link projections into the summed detector channels."""
    for group in _groups(wave, _crops(wave, rows)):
        _project_group(wave, _receiver(wave), rows, group, xyz)
