"""JAX port of ``LISATDIonTheFly::get_tdi_Xf_single`` and friends.

The projection of a source given as amplitude(t) and phase(t) onto the TDI channels, mirroring
``get_sky_vectors``, ``xi_projections``, ``get_hp_hc``, ``get_tdi_Xf_single`` and
``get_phase_ref`` of ``lisatools/cutils/lat_tdi_on_the_fly.cu``.

The functions take a :class:`OrbitsWrapJAX`, a :class:`TDIConfigWrapJAX`, and a source object
inheriting from :class:`JaxAmpPhaseSource`. Per the backend hierarchy rule the layout is
JAX-native: one array expression over the time samples per TDI unit, and the units of the
combination as a padded table under ``jax.lax.scan`` (the table comes from
:func:`lisatools.jax.response.direct.tdi_unit_table`). Unrolling the units in Python at trace
time, as an earlier version did, took one to two minutes to compile for the 48 units of the
2nd generation.
"""
from __future__ import annotations

from typing import Tuple

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from .base import JaxAmpPhaseSource
from lisatools.jax.orbits import OrbitsWrapJAX
from .direct import _dot3, tdi_unit_table
from .tdi_config import TDIConfigWrapJAX

# Mirrors ``C_inv = 3.3356409519815204e-09`` in TDIonTheFly.cu (the
# reciprocal of the speed of light in s/m).
C_INV = 3.3356409519815204e-09


# --------------------------------------------------------------------
# Geometry helpers (TDIonTheFly.cu:3605-3635)
# --------------------------------------------------------------------
def get_sky_vectors(params: jnp.ndarray, source: JaxAmpPhaseSource
                    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute (k, u, v) sky basis from (lam, beta) in ``params``.

    Identical to ``LISATDIonTheFly::get_sky_vectors``
    (``TDIonTheFly.cu:3605-3625``).
    """
    inc_i, psi_i, lam_i, beta_i = source.get_sky_indices()
    beta = params[beta_i]
    lam = params[lam_i]
    cb, sb = jnp.cos(beta), jnp.sin(beta)
    cl, sl = jnp.cos(lam), jnp.sin(lam)
    v = jnp.array([-sb * cl, -sb * sl, cb])
    u = jnp.array([sl, -cl, 0.0])
    k = jnp.array([-cb * cl, -cb * sl, -sb])
    return k, u, v


def xi_projections(u: jnp.ndarray, v: jnp.ndarray, n: jnp.ndarray
                   ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """``(xi_p, xi_c)`` for arm normal ``n``.

    Mirrors ``LISATDIonTheFly::xi_projections``
    (``TDIonTheFly.cu:3628-3635``).
    """
    u_dot_n = jnp.sum(u * n, axis=-1)
    v_dot_n = jnp.sum(v * n, axis=-1)
    xi_p = 0.5 * (u_dot_n * u_dot_n - v_dot_n * v_dot_n)
    xi_c = u_dot_n * v_dot_n
    return xi_p, xi_c


# --------------------------------------------------------------------
# get_hp_hc  (TDIonTheFly.cu:3886-3910)
# --------------------------------------------------------------------
def get_hp_hc(t: jnp.ndarray, params: jnp.ndarray,
              source: JaxAmpPhaseSource, phase_change: float
              ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Polarization tensor projection at time(s) ``t``.

    Matches the C++ ``LISATDIonTheFly::get_hp_hc``: the un-projected
    source polarizations are
        hSp = -cos(phase + phase_change) * amp * (1 + cos^2(iota))
        hSc = -sin(phase + phase_change) * 2 * amp * cos(iota)
    and the rotation by ``psi`` gives
        hp = hSp * cos(2psi) - hSc * sin(2psi)
        hc = hSp * sin(2psi) + hSc * cos(2psi)
    """
    inc_i, psi_i, _, _ = source.get_sky_indices()
    amp = source.amplitude(t, params)
    phase = source.phase(t, params)
    psi = params[psi_i]
    inc = params[inc_i]

    cos2psi = jnp.cos(2.0 * psi)
    sin2psi = jnp.sin(2.0 * psi)
    cosi = jnp.cos(inc)

    hSp = -jnp.cos(phase + phase_change) * amp * (1.0 + cosi * cosi)
    hSc = -jnp.sin(phase + phase_change) * 2.0 * amp * cosi

    hp = hSp * cos2psi - hSc * sin2psi
    hc = hSp * sin2psi + hSc * cos2psi
    return hp, hc


# --------------------------------------------------------------------
# TDI projection (LISATDIonTheFly::get_tdi_Xf_single)
# --------------------------------------------------------------------
def get_tdi_Xf_single(t: jnp.ndarray, params: jnp.ndarray,
                      source: JaxAmpPhaseSource,
                      orbits: OrbitsWrapJAX,
                      tdi_config: TDIConfigWrapJAX,
                      k: jnp.ndarray, u: jnp.ndarray, v: jnp.ndarray, *, strain_difference=None
                      ) -> jnp.ndarray:
    """Project the source onto LISA arms and form the TDI variables at ``t``.

    For each unit of the combination: the reception time is ``t`` minus the sum of the unit's
    delay-link light travel times (each read at ``t``, not chained); the emission time follows
    from the base link's light travel time; the arm vector comes from the interpolated
    positions; and the unit adds ``sign / (1 - k.n)`` times the emitter-minus-receiver
    difference of the polarizations projected on the arm, as a complex number (real part at
    phase offset 0, imaginary part at ``pi / 2``).

    As in the C++: a unit whose arm is parallel to the propagation direction
    (``|1 - k.n| < 1e-12``) is skipped, and a sample for which any unit's reception time falls
    outside the orbit tables gives zero in every channel.

    Args:
        t: Time(s) [s], any shape ``S``.
        params: 1-D source parameters.
        source: The amplitude / phase source.
        orbits: The JAX orbits.
        tdi_config: The JAX TDI configuration.
        k: Sky vector from :func:`get_sky_vectors`.
        u: Sky vector from :func:`get_sky_vectors`.
        v: Sky vector from :func:`get_sky_vectors`.
        strain_difference: Optional complex analytic strain difference at emission and
            reception, including intrinsic amplitudes and the harmonic sum if requested.

    Returns:
        complex128 array of shape ``S + (num_channels,)``.
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    links, mask, base, signs, channels = tdi_unit_table(orbits, tdi_config)
    rec_inds = jnp.asarray(np.asarray(orbits.sc_r) - 1)
    em_inds = jnp.asarray(np.asarray(orbits.sc_e) - 1)

    inc_i, psi_i, _, _ = source.get_sky_indices()
    cos2psi = jnp.cos(2.0 * params[psi_i])
    sin2psi = jnp.sin(2.0 * params[psi_i])
    cosi = jnp.cos(params[inc_i])

    def polarizations(time):
        """(hp, hc) at phase offset 0 and at pi / 2, as in ``get_hp_hc``."""
        amp = source.amplitude(time, params)
        phase = source.phase(time, params)

        def rotated(phase_change):
            hSp = -jnp.cos(phase + phase_change) * amp * (1.0 + cosi * cosi)
            hSc = -jnp.sin(phase + phase_change) * 2.0 * amp * cosi
            return hSp * cos2psi - hSc * sin2psi, hSp * sin2psi + hSc * cos2psi

        return rotated(0.0), rotated(jnp.pi / 2.0)

    # Light travel time of every link at t, (6,) + S.
    ltt = jnp.moveaxis(jnp.where(orbits.in_ltt_table(t)[..., None], orbits.get_ltt_all(t), 0.0), -1, 0)

    def add_unit(carry, unit):
        acc, ok = carry
        unit_links, unit_mask, unit_base, unit_sign, unit_channel = unit

        total_delay = jnp.zeros_like(t)
        for slot in range(links.shape[1]):
            total_delay = total_delay + unit_mask[slot] * ltt[unit_links[slot]]
        time_rec = t - total_delay
        ok = ok & orbits.in_ltt_table(time_rec) & orbits.in_sc_table(time_rec)

        L = orbits.interp_ltt(time_rec, unit_base)
        time_em = time_rec - L
        x_rec = orbits.interp_pos(time_rec, rec_inds[unit_base])
        x_em = jnp.where(orbits.in_sc_table(time_em)[..., None],
                         orbits.interp_pos(time_em, em_inds[unit_base]), 0.0)
        n = x_rec - x_em
        n = n / jnp.sqrt(_dot3(n, n))[..., None]

        denom = 1.0 - _dot3(k, n)
        singular = jnp.abs(denom) < 1.0e-12
        pre_factor = 1.0 / jnp.where(singular, 1.0, denom)

        delay_rec = time_rec - _dot3(k, x_rec) * C_INV
        delay_em = time_em - _dot3(k, x_em) * C_INV
        xi_p, xi_c = xi_projections(u, v, n)

        if strain_difference is None:
            (hp_rec_r, hc_rec_r), (hp_rec_i, hc_rec_i) = polarizations(delay_rec)
            (hp_em_r, hc_em_r), (hp_em_i, hc_em_i) = polarizations(delay_em)
            large_real = (hp_em_r - hp_rec_r) * xi_p + (hc_em_r - hc_rec_r) * xi_c
            large_imag = (hp_em_i - hp_rec_i) * xi_p + (hc_em_i - hc_rec_i) * xi_c
            contrib = (unit_sign * pre_factor) * (large_real + 1j * large_imag)
        else:
            ap = -(1 + cosi * cosi) * cos2psi + 2j * cosi * sin2psi
            ac = -(1 + cosi * cosi) * sin2psi - 2j * cosi * cos2psi
            gain = (unit_sign * pre_factor) * (xi_p * ap + xi_c * ac)
            contrib = gain * strain_difference(delay_em, delay_rec)
        contrib = jnp.where(singular, 0.0, contrib)
        return (acc.at[unit_channel].add(contrib), ok), None

    acc0 = jnp.zeros((int(tdi_config.num_channels),) + t.shape, dtype=jnp.complex128)
    ok0 = jnp.ones(t.shape, dtype=bool)
    table = tuple(jnp.asarray(a) for a in (links, mask, base, signs, channels))
    (acc, ok), _ = jax.lax.scan(add_unit, (acc0, ok0), table)
    return jnp.moveaxis(jnp.where(ok, acc, 0.0), 0, -1)


# --------------------------------------------------------------------
# get_phase_ref (LISATDIonTheFly::get_phase_ref)
# --------------------------------------------------------------------
def get_phase_ref(t: jnp.ndarray, params: jnp.ndarray,
                  source: JaxAmpPhaseSource,
                  orbits: OrbitsWrapJAX) -> jnp.ndarray:
    """Reference-phase at spacecraft 1.

    Mirrors ``LISATDIonTheFly::get_phase_ref``: the source phase at the time shifted by the
    projection of spacecraft 1 on the propagation direction, ``t - k . x_1(t) * C_inv``.
    Outside the position table the C++ reads a zero position, so the shift is zero there.
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    k, _, _ = get_sky_vectors(params, source)
    x_rec = orbits.get_pos(t, 1)  # spacecraft 1
    k_dot_x_rec = jnp.where(orbits.in_sc_table(t), _dot3(k, x_rec), 0.0)
    t_sc = t - k_dot_x_rec * C_INV
    return source.phase(t_sc, params)
