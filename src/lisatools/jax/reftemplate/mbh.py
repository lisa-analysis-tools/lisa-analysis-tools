"""Delayed MBHB response from PhenomTHM's own ragged mode samples."""

from copy import copy
from functools import partial

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from ...response.local_clock import at_epoch, fixed_epoch, orbit_arguments
from ...response.tdionfly import TDTDIOutput, _get_configured_orbits, waveform_stream
from ...utils.utility import asnumpy
from ..orbits import OrbitsWrapJAX
from ..response.amp_phase_extract import extract_amplitude_and_phase, unwrap_phase
from ..response.projection import get_phase_ref, get_sky_vectors, get_tdi_Xf_single
from ..response.spline import fit_cubic_spline
from ..response.tdi_config import TDIConfigWrapJAX
from ..response.tdi_on_the_fly import TDSplineSource
from ..array_exchange import device, owner
from ._arrays import bucket


@partial(jax.jit, static_argnames=("config",))
def response_rows(x, a, p, n, sky, t, nt, orbits, config):
    """Fixed-capacity input/output axes. The boundary conditions use each row's true length."""

    def one(row):
        knots, amp, phase, n, params, times, nt = row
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

    counts = jnp.broadcast_to(n, (x.shape[0],))
    queries = jnp.broadcast_to(nt, (t.shape[0],))
    return jax.lax.map(one, (x, a, p, counts, sky, t, queries))


def response_waveform(waveform):
    """Keep the original generator for h0/fallback and reuse its layout, sky shifts and anchors."""
    if not hasattr(waveform, "_response_at_nodes"):
        # Track providers may already supply response data directly.
        return waveform
    wf = copy(waveform)
    args = _get_configured_orbits(wf.orbits).pycppdetector_args
    # One orbit object per response origin; ``None`` (the ordinary clock) is the base object, and
    # every other origin's object shares its device tables. The table origins are static in the
    # trace: one trace per origin and shape.
    orbits = {}

    def orbits_at(epoch):
        if None not in orbits:
            orbits[None] = OrbitsWrapJAX(*args)
        if epoch not in orbits:
            sc_t0, _, _, ltt_t0, *_ = orbit_arguments(args, epoch)
            orbits[epoch] = orbits[None].with_table_origins(sc_t0, ltt_t0)
        return orbits[epoch]

    config = TDIConfigWrapJAX(*(asnumpy(a) for a in wf.tdi_config.pytdiconfig_args))

    def batch_responses(wf, inputs, fill_splines, epochs=None):
        """``epochs``: each input group's response origin in absolute seconds (``None`` entries:
        the ordinary clock); ``None``: all on the ordinary clock. Outputs in input order."""
        xp = wf.xp
        if epochs is None:
            epochs = [None] * len(inputs)
        # Each origin and pair of capacities has one fit and projection shape, even when
        # the physical input and detector clocks of its rows have different lengths.
        groups = {}
        for i, ((t, x, *_), epoch) in enumerate(zip(inputs, epochs, strict=True)):
            capacities = ((x.shape[-1] - 1).bit_length(), (t.shape[-1] - 1).bit_length())
            groups.setdefault((fixed_epoch(epoch), *capacities), []).append(i)
        origin_orbits = {epoch: orbits_at(epoch) for epoch, *_ in groups}
        outputs = [None] * len(inputs)
        with waveform_stream(xp):
            for (epoch, *_), members in groups.items():
                packed = []
                for i in members:
                    t, x, amp, phase, sky = inputs[i]
                    rows, n = x.shape
                    packed.append(
                        (
                            bucket(at_epoch(x, epoch), xp),
                            bucket(amp, xp),
                            bucket(phase, xp),
                            jnp.full((rows,), n),
                            device(xp.stack(sky, axis=-1)),
                            bucket(at_epoch(t, epoch), xp),
                            jnp.full((rows,), t.shape[-1]),
                        )
                    )
                fields = response_rows(*(jnp.concatenate(v) for v in zip(*packed)),
                                       origin_orbits[epoch], config)
                start = 0
                for i in members:
                    t = inputs[i][0]
                    stop = start + t.shape[0]
                    values = (owner(v[start:stop, ..., : t.shape[-1]], xp) for v in fields)
                    outputs[i] = TDTDIOutput(
                        t, *values, fill_splines=fill_splines, force_backend=wf.force_backend
                    )
                    start = stop
        return outputs

    def at_nodes(t, x, amp, phase, sky, fill_splines, epoch=None):
        return batch_responses(wf, [(t, x, amp, phase, sky)], fill_splines, [epoch])[0]

    wf._response_at_nodes = at_nodes
    wf._batch_responses = batch_responses
    return wf
