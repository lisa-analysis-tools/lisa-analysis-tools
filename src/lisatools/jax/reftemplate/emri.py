"""FEW mode samples, delayed EMRI response and exact window polarizations."""

from copy import copy
from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from ...response.directresponse import pyResponseTDI
from ...response.tdionfly import TDTDIOutput, _get_configured_orbits
from ...sources.emri.emritdionfly import EMRITDIonFly
from ...sources.emri.sparse_tracks import ExactPhaseTDIOutput, _polarization_weights, _signal_stop
from ...utils.utility import asnumpy
from ..orbits import OrbitsWrapJAX
from ..response.amp_phase_extract import extract_amplitude_and_phase, unwrap_phase
from ..response.projection import get_phase_ref, get_sky_vectors, get_tdi_Xf_single
from ..response.tdi_config import TDIConfigWrapJAX
from ._phase import fundamental_phases, locate
from ..array_exchange import device, owner
from ._arrays import bucket


def _item_arrays(item, epoch, xp):
    (tk, coeff, mkn, re, im), _ = item
    knots = xp.asarray(tk, dtype=xp.float64) + epoch
    return (
        bucket(knots, xp, np.inf),
        len(knots),
        bucket(xp.asarray(coeff).transpose(1, 2, 0), xp),
        device(mkn),
        bucket((xp.asarray(re) + 1j * xp.asarray(im)).transpose(0, 2, 1), xp),
    )


def _cubic(c, k, dx):
    y, a, b, d = c[:, k]
    return y + dx * (a + dx * (b + dx * d))


@jax.jit
def polarization_samples(t, knots, n, coeff, mkn, amplitudes, stop, ap, ac):
    """Sum modes at FEW-clock times. Exponentiate each fundamental before integer powers."""
    k, dx, s = locate(t, knots, n)
    fundamental = jnp.exp(-1j * fundamental_phases(coeff, k, s))

    def mode(z, data):
        indices, amplitude = data
        rotation = jnp.prod(fundamental ** indices[:, None], axis=0)
        return z + _cubic(amplitude, k, dx) * rotation, None

    z, _ = jax.lax.scan(mode, jnp.zeros_like(t, dtype=jnp.complex128), (mkn, amplitudes))
    z = jnp.where((t >= knots[0]) & (t <= stop) & (n >= 2), z, 0j)
    return (ap * z).real, (ac * z).real


def polarizations_from_item(item, t, *, xp=np, t_end=None, amp_factor=None, backend=None):
    """Owner-array adapter for the production window code, including its endpoint slack."""
    (tk, _, _, _, _), (psi, _, _) = item
    stop = _signal_stop(item.t_last if hasattr(item, "t_last") else float(tk[-1]), t_end)
    ap, ac = _polarization_weights(psi, amp_factor)
    times = xp.asarray(t, dtype=xp.float64)
    if times.size == 0 or len(tk) < 2:
        return xp.zeros_like(times), xp.zeros_like(times)
    arrays = _item_arrays(item, 0.0, xp)
    flat = times.ravel()
    parts = []
    for i in range(0, flat.size, 4096):
        part = flat[i : i + 4096]
        hp, hc = polarization_samples(bucket(part, xp), *arrays, stop, ap, ac)
        parts.append((owner(hp[: part.size], xp), owner(hc[: part.size], xp)))
    return tuple(xp.concatenate(v).reshape(times.shape) for v in zip(*parts))


class _Carrier:
    """Reference phase at spacecraft one, with a held phase beyond each end."""

    def __init__(self, knots, n, coeff, indices):
        self.knots, self.n, self.coeff, self.indices = knots, n, coeff, indices

    @staticmethod
    def get_sky_indices():
        return 0, 1, 2, 3

    def phase(self, tau, params):
        tau = jnp.clip(tau, self.knots[0], self.knots[self.n - 1])
        k, _, s = locate(tau, self.knots, self.n)
        return self.indices @ fundamental_phases(self.coeff, k, s)


@partial(jax.jit, static_argnames=("config", "output"))
def response_samples(t, nt, knots, n, coeff, mkn, amplitudes, sky, orbits, config, taper, output):
    """Delayed FEW response, returned as summed channels, individual channels or sparse tracks."""
    times = jnp.where(jnp.arange(t.size) < nt, t, t[nt - 1])
    end = knots[n - 1]
    k, u, v = get_sky_vectors(sky, _Carrier)

    def inputs(tau):
        i, dx, s = locate(tau, knots, n)
        frac = jnp.clip((end - tau) / jnp.where(taper > 0, taper, 1.0), 0.0, 1.0)
        w = jnp.where(taper > 0, jnp.sin(jnp.pi / 2 * frac) ** 2, 1.0)
        return (
            i,
            dx,
            fundamental_phases(coeff, i, s),
            jnp.where((tau >= knots[0]) & (tau <= end), w, 0.0),
        )

    def strain(mode, amplitude, args):
        i, dx, phases, w = args
        z = EMRITDIonFly.AMP_FACTOR * _cubic(amplitude, i, dx) * jnp.exp(-1j * (mode @ phases))
        return jnp.where(w == 0.0, 0j, w * z)

    def channels(source, difference):
        return get_tdi_Xf_single(
            times, sky, source, orbits, config, k, u, v, strain_difference=difference
        ).T

    if output == "sum":

        def difference(em, rec):
            e, r = inputs(em), inputs(rec)

            def add(total, pair):
                mode, amplitude = pair
                return total + (strain(mode, amplitude, e) - strain(mode, amplitude, r)), None

            return jax.lax.scan(add, jnp.zeros_like(em, dtype=jnp.complex128), (mkn, amplitudes))[0]

        return channels(_Carrier, difference).real

    def harmonic(pair):
        mode, amplitude = pair
        source = _Carrier(knots, n, coeff, mode)
        ch = channels(
            source,
            lambda e, r: strain(mode, amplitude, inputs(e)) - strain(mode, amplitude, inputs(r)),
        )
        if output == "channels":
            return ch.real
        phi = get_phase_ref(times, sky, source, orbits)

        def extract(channel):
            a, p = extract_amplitude_and_phase(channel, phi, length=nt)
            return a, unwrap_phase(p)

        amp, residual = jax.vmap(extract)(ch)
        return amp, residual, phi

    return jax.lax.map(harmonic, (mkn, amplitudes))


class _SparseResponse:
    """The original FEW frontend supplies items and grids. JAX supplies the detector response."""

    def __init__(self, response):
        self._source = response
        self._orbits = OrbitsWrapJAX(*_get_configured_orbits(response.orbits).pycppdetector_args)
        self._config = TDIConfigWrapJAX(*(asnumpy(a) for a in response.tdi_config.pytdiconfig_args))

    def __getattr__(self, name):
        return getattr(self._source, name)

    def tracks_by_grid_length(self, items, grids):
        groups = []
        for i, (item, grid) in enumerate(zip(items, grids, strict=True)):
            tk, coeff, mkn, _, _ = item[0]
            t = self.xp.asarray(self.t_start + grid)
            args = _item_arrays(item, self.t_start, self.xp)
            fields = response_samples(
                bucket(t, self.xp),
                t.size,
                *args,
                device((0.0, *item[1])),
                self._orbits,
                self._config,
                0.0,
                "tracks",
            )
            x = self.xp.broadcast_to(t, (len(mkn), t.size))
            out = TDTDIOutput(
                x,
                *(owner(v[..., : t.size], self.xp) for v in fields),
                fill_splines=False,
                force_backend=self.force_backend,
            )
            anchored = ExactPhaseTDIOutput(
                out, [tk + self.t_start], [coeff], mkn, np.zeros(len(mkn), np.int64)
            )
            groups.append(([i], anchored))
        return groups

    def td_channels(self, item, ts, sum_subs=False, stop_taper=0.0):
        xp = self.xp
        t = xp.asarray(ts)
        args = _item_arrays(item, self.t_start, xp)
        shape = (self._config.num_channels, t.size)
        if not sum_subs:
            shape = (item[0][2].shape[0], *shape)
        out = xp.empty(shape, dtype=xp.float64)
        for i in range(0, t.size, 4096):
            part = t[i : i + 4096]
            ch = response_samples(
                bucket(part, xp),
                part.size,
                *args,
                device((0.0, *item[1])),
                self._orbits,
                self._config,
                stop_taper,
                "sum" if sum_subs else "channels",
            )
            out[..., i : i + part.size] = owner(ch[..., : part.size], xp)
        return out


class _WindowKernels:
    """Run the production Lagrange kernels on bucketed storage with their true right margins."""

    def __init__(self, response):
        self.response = response

    @staticmethod
    def _apply(kernel, data, args, times, margin, kwargs):
        n = times.size
        # The front end has already applied the orbital range check to the physical
        # times. Extra storage repeats the last time and never becomes a valid sample.
        width = (1 << (n - 1).bit_length()) - n
        if width == 0:
            return kernel(data, *args, times, **kwargs)
        padded = jnp.pad(data, [(0, 0)] * (data.ndim - 1) + [(0, width)])
        times = jnp.pad(times, (0, width), mode="edge")
        result = kernel(padded, *args, times, **kwargs)
        return jnp.where(jnp.arange(n) < n - margin, result[..., :n], 0.0)

    def get_response(self, strain, lam, beta, t0, shift, times, **kwargs):
        if times.size <= 2 * kwargs["projections_start_ind"]:
            return jnp.zeros((strain.shape[0], 6, times.size), dtype=jnp.float64)
        return self._apply(
            self.response.get_response,
            strain,
            (lam, beta, t0, shift),
            times,
            kwargs["projections_start_ind"],
            kwargs,
        )

    def get_tdi_delays(self, links, t0, times, **kwargs):
        if times.size <= 2 * kwargs["tdi_start_ind"]:
            return jnp.zeros(
                (links.shape[0], self.response.tdi_config.num_channels, times.size),
                dtype=jnp.float64,
            )
        return self._apply(
            self.response.get_tdi_delays, links, (t0,), times, kwargs["tdi_start_ind"], kwargs
        )


class _WindowResponse(pyResponseTDI):
    """Use the production sampling/trim rules around the JAX links and TDI delays."""

    def __init__(self, original, xp):
        self._owner = xp
        super().__init__(
            original.sampling_frequency,
            original.num_pts,
            order=original.order,
            tdi=original.tdi.tdi_combinations,
            orbits=original.response_orbits,
            tdi_orbits=original.tdi_orbits,
            tdi_chan=original.tdi_chan,
            use_spline=original.use_spline,
            force_backend="jax",
        )

        self.cpp_response = _WindowKernels(self.cpp_response)

    def get_projections(self, strain, *, lam, beta, t0, t0_shift_to_data, **kwargs):
        return super().get_projections(
            device(strain),
            lam=device(lam),
            beta=device(beta),
            t0=device(t0),
            t0_shift_to_data=device(t0_shift_to_data),
            **kwargs,
        )

    def get_tdi_delays(self, **kwargs):
        return tuple(owner(v, self._owner) for v in super().get_tdi_delays(**kwargs))


def response_waveform(waveform):
    """Build the correction's private response objects and reuse the owner's FEW generator."""
    wf = copy(waveform)
    response, wf._accumulator = waveform._sparse_setup()
    wf._sparse_response = _SparseResponse(response)
    if wf.fallback_via_polarizations:
        # The owner's window geometry accepts Lagrangian projection only.
        if not waveform.response.use_spline:
            wf.response = _WindowResponse(waveform.response, waveform.xp)
        wf._fallback_channels = partial(wf._fallback_channels, mode_sum=polarizations_from_item)
    return wf
