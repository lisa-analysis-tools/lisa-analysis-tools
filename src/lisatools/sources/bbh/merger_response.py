"""Finite-cadence merger response on a source's own uniform Phentax clock."""

from dataclasses import dataclass

import numpy as np

from ...response.directresponse import C_inv
from ...utils.constants import MTSUN_SI
from ...utils.typing import NDArrayLike


def minimum_receiver_buffer(orbits, dt: float, order: int) -> float:
    """Smallest ``buffer_time`` [s] the order-``order`` pyResponse receiver accepts at ``dt``.

    The receiver's own call-time condition (:meth:`pyResponseTDI.get_projections`):
    ``int(t_buffer / dt) - 2 * (int(100 * fs) + 4 * order) >= int(R_max * C_inv) + 4 * order``,
    with ``R_max`` the largest spacecraft radius of ``orbits.x_base``, computed as it does.
    """
    x_base = orbits.x_base
    radius_max = float((np.sum(x_base * x_base, axis=-1) ** (1 / 2)).max())
    return (int(radius_max * C_inv) + 12 * order + 2 * int(100.0 * (1.0 / dt))) * dt


def source_rows(waveform, args, kwargs):
    """Broadcast only the physical parameters and frequency/time options used by each fit."""
    xp = getattr(waveform, "xp", np)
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
    cols = xp.broadcast_arrays(*(xp.atleast_1d(xp.asarray(v)) for v in (*args, *(options[k] for k in keys))))
    if cols[0].ndim != 1 or not cols[0].size:
        raise ValueError("Expected scalar or one-dimensional binary parameters")
    for i in range(cols[0].size):
        row = tuple(v[i : i + 1] for v in cols)
        yield row[:11], {**options, **dict(zip(keys, row[11:]))}


@dataclass(frozen=True)
class MergerSamples:
    """Corrected summed XYZ on consecutive integer observation indices."""

    first: int
    xyz: NDArrayLike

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
        return mass_to_second(times, params.total_mass)[0]

    first = labels([last]).item()
    # Keep the guard points and original even crop used in the physical controls.
    # The receiver aligns by the returned integer offset from the full source.
    lo = max(0, int(np.floor((bounds[0] - first) / dt)) - 2)
    lo -= lo % 2
    hi = min(last + 1, int(np.ceil((bounds[1] - first) / dt)) + 3)
    return labels(last - jnp.arange(lo, hi)), lo


def merger_device(xp):
    """Select the local Phentax/JAX device corresponding to the waveform owner."""
    import jax

    if xp is np:
        return jax.local_devices(backend="cpu")[0]
    if xp.__name__ != "cupy":
        raise ValueError("The bounded response needs a NumPy or CuPy waveform owner")
    index = xp.cuda.Device().id
    try:
        devices = jax.local_devices(backend="gpu")
    except RuntimeError as exc:
        raise RuntimeError(f"CuPy device {index} requires a CUDA-enabled JAX installation") from exc
    for device in devices:
        if device.local_hardware_id == index:
            return device
    raise RuntimeError(f"CuPy device {index} is missing from JAX's local GPU devices")


def _polarizations(wf, theta, modes, delay, query):
    """Evaluate the incident strain on the receiver device in bounded query chunks."""
    xp = wf.xp
    times, amp, phase = modes
    tc = theta[-1].item()
    knots = xp.repeat(times + tc + wf.waveform_t0, amp.shape[1], axis=0)
    amp, phase = wf.process_amp_phase(amp, phase)
    knots, amps, phases = wf.pad(knots, amp[0], phase[0], wf.tdi_buffer_time + abs(delay))
    if wf.merger_backend == "jax":
        from ...jax.response.spline import CubicSplineJAX

        xp = wf._merger_receiver.xp
        knots = wf._to_jax(knots)
        afit = CubicSplineJAX(knots, wf._to_jax(amps))
        pfit = CubicSplineJAX(knots, wf._to_jax(phases))
    else:
        from gpubackendtools.interpolate import CubicSplineInterpolant

        afit = CubicSplineInterpolant(knots.copy(), amps, force_backend=wf.force_backend)
        pfit = CubicSplineInterpolant(knots.copy(), phases, force_backend=wf.force_backend)

    rotation = xp.exp(2j * theta[7].item())
    query = query + tc + wf.waveform_t0
    # All modes of this binary share knots. No extrapolation of incident strain.
    lo = int(xp.searchsorted(query, knots[0, 0]))
    hi = int(xp.searchsorted(query, knots[0, -1], "right"))
    chunks = [xp.zeros(lo, dtype=xp.complex128)]
    for begin in range(lo, hi, 16384):
        t = xp.tile(query[begin : min(begin + 16384, hi)], (len(knots), 1))
        chunks.append((-2 * afit(t) * xp.exp(1j * pfit(t))).sum(axis=0) * rotation)
    chunks.append(xp.zeros(query.size - hi, dtype=xp.complex128))
    strain = xp.concatenate(chunks)
    return strain.real[None], strain.imag[None]


def project_merger(wf, theta, modes, tracks, support, params, last):
    """Evaluate the physical local six-link response, then taper its difference from the fit."""
    owner = getattr(wf, "xp", np)
    dt, t0 = wf.dt, wf.data_t0
    first_index, last_index = (int(np.rint((float(edge) - t0) / dt)) for edge in support)
    mass = (theta[0] + theta[1]).item() * MTSUN_SI
    epoch = wf.waveform_t0 + theta[-1].item()
    delay = wf.detector_frame_delay(*theta[-3:]).item()
    peak = epoch + delay
    lo = max(0, first_index, int(np.ceil((peak - 512 * mass - t0) / dt)))
    hi = min(
        wf.domain_settings.N,
        last_index + 1,
        int(np.floor((peak + 512 * mass - t0) / dt)) + 1,
    )
    if lo >= hi:
        return None
    t = t0 + owner.arange(lo, hi) * dt
    margin = wf.buffer_time + wf.tdi_buffer_time + abs(delay)
    incident, offset = _uniform_labels(
        params, last, (float(t[0]) - epoch - margin, float(t[-1]) - epoch + margin), dt
    )
    if incident.size < 2:
        raise ValueError("Live production samples have insufficient incident strain history")
    receiver = wf._merger_receiver
    xp = getattr(receiver, "xp", owner)
    jax_receiver = getattr(wf, "merger_backend", "array") == "jax"
    if jax_receiver:
        sky = tuple(wf._to_jax(v) for v in theta[-3:])
    else:
        incident = owner.asarray(incident) if owner is np else wf._from_jax(incident)
        sky = theta[-3:]
    plus, cross = _polarizations(wf, theta, modes, delay, incident)
    # support[1] labels the full source's final input sample, even when it is
    # outside the observation. Anchor the crop to that same snapped grid.
    clock, xyz = receiver._apply_response(
        incident[None], plus, cross, *sky, num_pad=xp.zeros(1, dtype=int),
        first_sample_index=last_index - int(last.item()) + offset,
    )
    if not clock.size:
        raise ValueError("Local response emitted no labels inside the production support")
    detector = wf._to_jax(t) if jax_receiver else t
    take = xp.rint((detector - clock[0, 0]) / dt).astype(xp.int64)
    if (
        take[0] < 0
        or take[-1] >= clock.shape[-1]
        or not xp.allclose(clock[0, take], detector, rtol=0, atol=1e-7)
    ):
        raise ValueError("Local response does not cover the expected detector clock")
    out = tracks.output
    base = owner.zeros((xyz.shape[1], t.size))
    live = (t >= out.x[0, 0]) & (t <= out.x[0, -1])
    if live.any():
        base[:, live] = out.eval_tdi(t[live], error_out_of_bounds=False).sum(axis=0)
    if jax_receiver:
        base = wf._to_jax(base)
    weight = 0.5 * (1 + xp.cos(xp.pi * xp.clip((abs(detector - peak) / mass - 256) / 256, 0, 1)))
    corrected = base + weight * (xyz[0][:, take] - base)
    return MergerSamples(lo, wf._from_jax(corrected) if jax_receiver else corrected)


def assemble_rows(wf, rows):
    """Keep row-local detector origins, extending to any newly occupied patch segment."""
    xp = getattr(wf, "xp", np)
    origins, lengths, starts = [], [], []
    block = wf.nperseg or 1
    for times, _, patch in rows:
        first = int(np.rint((float(times[0]) - wf.data_t0) / wf.dt))
        lo, hi = first, first + times.size
        if patch is not None:
            lo = min(lo, patch.first // block * block)
            hi = max(hi, -(-patch.stop // block) * block)
        starts.append(first - lo)
        origins.append(lo)
        lengths.append(hi - lo)
    offsets = xp.arange(max(lengths))
    clocks = wf.data_t0 + (xp.asarray(origins)[:, None] + offsets) * wf.dt
    result = xp.zeros((len(rows), rows[0][1].shape[0], offsets.size))
    for (times, xyz, patch), lo, first, row in zip(rows, origins, starts, result):
        row[:, first : first + times.size] = xyz
        if patch is not None:
            patch.write(lo, row)
    return clocks, result
