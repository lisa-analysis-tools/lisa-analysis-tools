"""Delayed MBHB response from PhenomTHM's own ragged mode samples."""

from copy import copy
from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from ...response.tdionfly import TDTDIOutput, _get_configured_orbits
from ...utils.utility import asnumpy
from ..orbits import OrbitsWrapJAX
from ..response.amp_phase_extract import extract_amplitude_and_phase, unwrap_phase
from ..response.projection import get_phase_ref, get_sky_vectors, get_tdi_Xf_single
from ..response.spline import fit_cubic_spline
from ..response.tdi_config import TDIConfigWrapJAX
from ..response.tdi_on_the_fly import TDSplineSource
from ._arrays import bucket, device, owner


@partial(jax.jit, static_argnames=("config",))
def response_rows(x, a, p, n, sky, t, nt, orbits, config):
    """Fixed-capacity input/output axes. The boundary conditions use each row's true length."""

    def one(row):
        knots, amp, phase, params, times = row
        # The final polynomial extends through the final knot. Trailing storage
        # cannot introduce an interval into the valid spline.
        search_grid = jnp.where(jnp.arange(knots.size) < n - 1, knots, jnp.inf)

        def fit(y):
            return search_grid, y, *fit_cubic_spline(knots, y, length=n)

        source = TDSplineSource(fit(amp), fit(phase))
        times = jnp.where(jnp.arange(times.size) < nt, times, times[nt - 1])
        k, u, v = get_sky_vectors(params, source)
        channels = get_tdi_Xf_single(times, params, source, orbits, config, k, u, v).T
        phi = get_phase_ref(times, params, source, orbits)

        def extract(ch):
            amplitude, residual = extract_amplitude_and_phase(ch, phi, length=nt)
            return amplitude, unwrap_phase(residual)

        amplitude, residual = jax.vmap(extract)(channels)
        return amplitude, residual, phi

    return jax.lax.map(one, (x, a, p, sky, t))


def response_waveform(waveform):
    """Keep the original generator for h0/fallback and reuse its layout, sky shifts and anchors."""
    if not hasattr(waveform, "_response_at_nodes"):
        # Track providers may already supply response data directly.
        return waveform
    wf = copy(waveform)
    orb = OrbitsWrapJAX(*_get_configured_orbits(wf.orbits).pycppdetector_args)
    config = TDIConfigWrapJAX(*(asnumpy(a) for a in wf.tdi_config.pytdiconfig_args))

    def at_nodes(t, x, amp, phase, sky, fill_splines):
        xp = wf.xp
        a, p, phi = response_rows(
            bucket(x, xp),
            bucket(amp, xp),
            bucket(phase, xp),
            x.shape[-1],
            device(xp.stack(sky, axis=-1)),
            bucket(t, xp),
            t.shape[-1],
            orb,
            config,
        )
        fields = (owner(v[..., : t.shape[-1]], xp) for v in (a, p, phi))
        return TDTDIOutput(t, *fields, fill_splines=fill_splines, force_backend=wf.force_backend)

    wf._response_at_nodes = at_nodes
    return wf
