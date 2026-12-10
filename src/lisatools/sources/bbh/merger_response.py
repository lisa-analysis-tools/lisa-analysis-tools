"""Finite-cadence merger response on a source's own uniform Phentax clock (CPU)."""

from dataclasses import dataclass

import numpy as np

from ...utils.constants import MTSUN_SI


def source_rows(waveform, args, kwargs):
    """Broadcast only the physical parameters and frequency/time options used by each fit."""
    options = dict(kwargs)
    for key in ("start_freq", "ref_freq"):
        default = getattr(waveform, key, None)
        if options.get(key) is None and np.ndim(default) > 0:
            options[key] = default
    if waveform.use_reference_time:
        # Phentax uses f_ref=f_min in this convention, independent of ref_freq.
        options.pop("ref_freq", None)
    sky = ("inclination", "psi", "ra", "dec", "merger_time")
    for key in sky:
        if options.get(key) is None:
            options.pop(key, None)
    if len(args) == 6:
        try:
            args = (*args, *(options.pop(name) for name in sky))
        except KeyError as e:
            raise TypeError(f"Missing MBHB parameter {e.args[0]}") from e
    if len(args) != 11 or any(k in options for k in sky):
        raise TypeError("Pass eleven MBHB parameters or six plus the five sky/orientation keywords")
    keys = [k for k in ("ref_freq", "start_freq", "t_min") if options.get(k) is not None]
    cols = np.broadcast_arrays(*(np.atleast_1d(v) for v in (*args, *(options[k] for k in keys))))
    if cols[0].ndim != 1 or not cols[0].size:
        raise ValueError("Expected scalar or one-dimensional binary parameters")
    for i in range(cols[0].size):
        row = tuple(v[i : i + 1] for v in cols)
        yield row[:11], {**options, **dict(zip(keys, row[11:]))}


@dataclass(frozen=True)
class MergerSamples:
    """Corrected summed XYZ on consecutive integer observation indices."""

    first: int
    xyz: np.ndarray

    @property
    def stop(self):
        return self.first + self.xyz.shape[-1]

    def overlaps(self, first, stop):
        return self.stop > first and self.first < stop

    def write(self, first, target):
        lo, hi = max(first, self.first), min(first + target.shape[-1], self.stop)
        if lo < hi:
            target[:, lo - first : hi - first] = self.xyz[:, lo - self.first : hi - self.first]


def _uniform_labels(params, last, bounds, dt):
    from phentax.waveform import mass_to_second
    import jax.numpy as jnp

    last = int(last.item())
    end, step = jnp.atleast_1d(params.Mt_end), jnp.atleast_1d(params.Mdelta_t)

    def labels(lags):
        times = end[:, None] - jnp.asarray(lags)[None, :] * step[:, None]
        return np.asarray(mass_to_second(times, params.total_mass))[0]

    first = labels([last]).item()
    # Keep the guard points and original even crop used in the physical controls.
    # The receiver aligns by the returned integer offset from the full source.
    lo = max(0, int(np.floor((bounds[0] - first) / dt)) - 2)
    lo -= lo % 2
    hi = min(last + 1, int(np.ceil((bounds[1] - first) / dt)) + 3)
    return labels(last - np.arange(lo, hi)), lo


def _polarizations(wf, theta, modes, delay, query):
    from gpubackendtools.interpolate import CubicSplineInterpolant

    times, amp, phase = modes
    tc = theta[-1].item()
    knots = np.repeat(times + tc + wf.waveform_t0, amp.shape[1], axis=0)
    amp, phase = wf.process_amp_phase(amp, phase)
    knots, amps, phases = wf.pad(knots, amp[0], phase[0], wf.tdi_buffer_time + abs(delay))
    afit = CubicSplineInterpolant(knots.copy(), amps, force_backend="cpu")
    pfit = CubicSplineInterpolant(knots.copy(), phases, force_backend="cpu")
    rotation = np.exp(2j * theta[7].item())
    strain = np.zeros(query.size, dtype=np.complex128)
    query = query + tc + wf.waveform_t0
    # All modes of this binary share knots. The incident strain is zero outside
    # the padded fit; avoid asking GBT to search a wholly exterior query chunk.
    lo, hi = np.searchsorted(query, knots[0, 0]), np.searchsorted(query, knots[0, -1], "right")
    for begin in range(lo, hi, 16384):
        part = slice(begin, min(begin + 16384, hi))
        t = np.tile(query[part], (len(knots), 1))
        a, phi = afit(t), pfit(t)
        strain[part] = (-2 * a * np.exp(1j * phi)).sum(axis=0) * rotation
    return strain.real[None], strain.imag[None]


def project_merger(wf, theta, modes, tracks, support, params, last):
    """Evaluate the physical local six-link response, then taper its difference from the fit."""
    dt, t0 = wf.dt, wf.data_t0
    mass = (theta[0] + theta[1]).item() * MTSUN_SI
    epoch = wf.waveform_t0 + theta[-1].item()
    delay = wf.detector_frame_delay(*theta[-3:]).item()
    peak = epoch + delay
    lo = max(0, int(np.rint((support[0] - t0) / dt)), int(np.ceil((peak - 512 * mass - t0) / dt)))
    hi = min(
        wf.domain_settings.N,
        int(np.rint((support[1] - t0) / dt)) + 1,
        int(np.floor((peak + 512 * mass - t0) / dt)) + 1,
    )
    if lo >= hi:
        return None
    t = t0 + np.arange(lo, hi) * dt
    margin = wf.buffer_time + wf.tdi_buffer_time + abs(delay)
    incident, offset = _uniform_labels(
        params, last, (t[0] - epoch - margin, t[-1] - epoch + margin), dt
    )
    if incident.size < 2:
        raise ValueError("Live production samples have insufficient incident strain history")
    plus, cross = _polarizations(wf, theta, modes, delay, incident)
    # support[1] labels the full source's final input sample, even when it is
    # outside the observation. Anchor the crop to that same snapped grid.
    full_last_index = int(np.rint((support[1] - t0) / dt))
    clock, xyz = wf._merger_receiver._apply_response(
        incident[None], plus, cross, *theta[-3:], num_pad=np.zeros(1, dtype=int),
        first_sample_index=full_last_index - int(last.item()) + offset,
    )
    if not clock.size:
        raise ValueError("Local response emitted no labels inside the production support")
    take = np.rint((t - clock[0, 0]) / dt).astype(np.intp)
    if (
        take[0] < 0
        or take[-1] >= clock.shape[-1]
        or not np.allclose(clock[0, take], t, rtol=0, atol=1e-7)
    ):
        raise ValueError("Local response does not cover the expected detector clock")
    out = tracks.output
    base = np.zeros((xyz.shape[1], t.size))
    live = (t >= out.x[0, 0]) & (t <= out.x[0, -1])
    if live.any():
        base[:, live] = out.eval_tdi(t[live], error_out_of_bounds=False).sum(axis=0)
    weight = 0.5 * (1 + np.cos(np.pi * np.clip((abs(t - peak) / mass - 256) / 256, 0, 1)))
    return MergerSamples(lo, base + weight * (xyz[0][:, take] - base))


def assemble_rows(wf, rows):
    """Keep row-local detector origins, extending to any newly occupied patch segment."""
    origins, lengths = [], []
    block = wf.nperseg or 1
    for times, _, patch in rows:
        first = int(np.rint((times[0] - wf.data_t0) / wf.dt))
        lo, hi = first, first + times.size
        if patch is not None:
            lo = min(lo, patch.first // block * block)
            hi = max(hi, -(-patch.stop // block) * block)
        origins.append(lo)
        lengths.append(hi - lo)
    offsets = np.arange(max(lengths))
    clocks = wf.data_t0 + (np.array(origins)[:, None] + offsets) * wf.dt
    result = np.zeros((len(rows), rows[0][1].shape[0], offsets.size))
    for (times, xyz, patch), lo, row in zip(rows, origins, result):
        first = int(np.rint((times[0] - wf.data_t0) / wf.dt)) - lo
        row[:, first : first + times.size] = xyz
        if patch is not None:
            patch.write(lo, row)
    return clocks, result
