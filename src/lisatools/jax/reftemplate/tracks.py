"""Evaluate FEW dense-output phases and PhenomTHM response-node tracks."""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from ...reftemplate import NodeTracks
from ...sources.emri.reftemplate import EMRICarrierTracks
from ...utils.utility import get_array_module
from ._phase import fundamental_phases, locate
from ..array_exchange import device, owner
from ._arrays import bucket


@jax.jit
def _emri_values(t, grid, n, amplitude, residual, knots, nk, coeff, mkn):
    """One template's Clenshaw-like DOP853 dense output and GBT response cubics."""
    t = jnp.clip(t, grid[0], grid[n - 1])
    i = jnp.clip(jnp.searchsorted(grid, t, side="right") - 1, 0, n - 2)
    dx = t - grid[i]

    def cubic(fields):
        y, a, b, c = (v[..., i] for v in fields)
        return y + a * dx + b * dx**2 + c * dx**3

    tau = jnp.clip(t, knots[0], knots[nk - 1])
    k, _, s = locate(tau, knots, nk)
    return cubic(amplitude), cubic(residual), mkn @ fundamental_phases(coeff, k, s)


class JaxEMRICarrierTracks(EMRICarrierTracks):
    """Prepare a separate response and trajectory bucket for each tracked FEW row."""

    def __init__(self, source, expected_mkn=None):
        self._fits = []
        xp = source.xp
        for row in np.unique(source.component_row):
            comps = np.flatnonzero(source.component_row == row)
            out = source._outs[source._group[comps[0]]]
            sub = source._sub[comps]
            b = out._temp[sub[0]]
            grid, knots = out.x[sub[0]], out._tk[b]

            def fields(spline):
                return tuple(
                    bucket(getattr(spline, key).reshape(out.num_sub, out.nch, -1)[sub], xp)
                    for key in ("y_flat", "c1_flat", "c2_flat", "c3_flat")
                )

            self._fits.append(
                (
                    bucket(grid, xp, np.inf),
                    grid.size,
                    fields(out._amp_spl),
                    fields(out._res_spl),
                    bucket(knots, xp, np.inf),
                    knots.size,
                    bucket(out._C[b].transpose(1, 2, 0), xp),
                    device(out._mkn[sub]),
                )
            )
        super().__init__(source, expected_mkn)

    def _evaluate(self, t):
        if self._last[0] is not t:
            results = [_emri_values(device(t), *fit) for fit in self._fits]
            if results:
                values = tuple(owner(jnp.concatenate(col), self.source.xp) for col in zip(*results))
            else:
                nch = self.source.response.tdi_config.nchannels
                values = tuple(
                    self.source.xp.empty(shape)
                    for shape in ((0, nch, len(t)), (0, nch, len(t)), (0, len(t)))
                )
            self._last = t, values
        return self._last[1]


@jax.jit
def _mbh_values(amplitude, residual, phase, inside):
    c = amplitude.astype(jnp.float64) * jnp.exp(-1j * residual.astype(jnp.float64))
    sign = jnp.where(phase[..., -1:] >= phase[..., :1], 1.0, -1.0)
    env = jnp.where(sign[:, None] > 0, c.conj(), c)
    return jnp.where(inside[:, None], env, 0j), sign * phase


def mbh_node_tracks(tracks, nodes):
    from ...sources.bbh.reftemplate import _response_span

    out = tracks.output
    xp = get_array_module(out.tdi_amp)
    env, phase = _mbh_values(
        *(device(a) for a in (out.tdi_amp, out.tdi_phase, out.phase_ref, tracks.inside))
    )
    rows, modes = tracks.num_binaries, tracks.num_modes
    span = _response_span(tracks, tracks.mode_times)
    return NodeTracks(
        nodes,
        owner(env.reshape(rows, modes, *env.shape[1:]), xp),
        owner(phase.reshape(rows, modes, 1, -1), xp),
        span,
        span,
    )
