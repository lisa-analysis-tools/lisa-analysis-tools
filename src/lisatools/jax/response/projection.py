"""JAX port of ``LISATDIonTheFly::get_tdi_Xf_single`` and friends.

The same formulas as the C++ methods ``get_sky_vectors``, ``xi_projections``,
``get_polarization_weights``, ``get_strain``, ``get_tdi_Xf_single`` and
``get_phase_ref`` in ``lisatools/cutils/lat_tdi_on_the_fly.cu``, written for
JAX: all TDI terms are computed together, as one axis of the arrays. That makes
a small program that compiles fast, and the source is evaluated once for all
terms. Everything that depends on the time only (delays, positions) is computed
once for a batch of sources under ``jax.vmap``.

The functions take a :class:`~lisatools.jax.orbits.OrbitsWrapJAX`, a
:class:`~lisatools.jax.response.tdi_config.TDIConfigWrapJAX`, and a source
object inheriting from :class:`~lisatools.jax.response.base.JaxAmpPhaseSource`.
The TDI configuration is numpy and is fixed in the compiled function.
``C_INV`` is ``1 / c`` [s/m] from :mod:`lisatools.utils.constants`.

Consumers: :mod:`lisatools.jax.response.tdi_on_the_fly`,
:mod:`lisatools.jax.wdm.chunked_het` and ``gbgpu.jax``, with the sources
``gbgpu.jax.sources.ucb.JaxUCBSource`` and ``bbhx.jax.sources.sobbh.JaxSOBBHSource``.
"""
from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ..configure import configure_jax
from .base import JaxAmpPhaseSource
from lisatools.jax.orbits import OrbitsWrapJAX
from .tdi_config import TDIConfigWrapJAX

from lisatools.utils.constants import C_SI as _C_SI

# Mirrors ``C_inv`` in LISAResponse.hh (the reciprocal of the speed of light
# in s/m, lisaconstants' SPEED_OF_LIGHT).
C_INV = 1.0 / _C_SI


def get_sky_vectors(params: jnp.ndarray, source: JaxAmpPhaseSource
                    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute the (k, u, v) sky basis from (lam, beta) in ``params``.

    Identical to ``LISATDIonTheFly::get_sky_vectors``. ``k`` is the
    propagation direction (minus the unit vector to the source); ``u`` and
    ``v`` span the transverse plane. ``lam`` / ``beta`` are the sky longitude
    / latitude in the orbits' frame.

    Args:
        params: 1-D source parameters; the sky entries are read at
            ``source.get_sky_indices()``.
        source: The source (only its index layout is used).

    Returns:
        tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]: ``(k, u, v)``, each ``(3,)``.
    """
    configure_jax()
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
    """Return the antenna projections ``(xi_p, xi_c)`` for arm unit vector ``n``.

    ``xi_p = ((u.n)^2 - (v.n)^2) / 2`` and ``xi_c = (u.n)(v.n)``; mirrors
    ``LISATDIonTheFly::xi_projections``.

    Args:
        u: Sky basis vector ``(3,)``.
        v: Sky basis vector ``(3,)``.
        n: Arm unit vector(s), ``(..., 3)``.

    Returns:
        tuple[jnp.ndarray, jnp.ndarray]: ``(xi_p, xi_c)``, shape ``n.shape[:-1]``.
    """
    u_dot_n = jnp.sum(u * n, axis=-1)
    v_dot_n = jnp.sum(v * n, axis=-1)
    xi_p = 0.5 * (u_dot_n * u_dot_n - v_dot_n * v_dot_n)
    xi_c = u_dot_n * v_dot_n
    return xi_p, xi_c


def get_hp_hc(t: jnp.ndarray, params: jnp.ndarray,
              source: JaxAmpPhaseSource, phase_change: float
              ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return the source-frame polarizations rotated by ``psi`` at time(s) ``t``.

    Matches the C++ ``LISATDIonTheFly::get_hp_hc``: the un-projected
    source polarizations are::

        hSp = -cos(phase + phase_change) * amp * (1 + cos^2(iota))
        hSc = -sin(phase + phase_change) * 2 * amp * cos(iota)

    and the rotation by ``psi`` gives::

        hp = hSp * cos(2psi) - hSc * sin(2psi)
        hc = hSp * sin(2psi) + hSc * cos(2psi)

    :func:`get_tdi_Xf_single` does not call this: it has the same in two
    factors, :func:`get_polarization_weights` and :func:`get_strain`.

    Args:
        t: Time(s) [s] at which the source amplitude and phase are evaluated.
        params: 1-D source parameters.
        source: The amplitude / phase source.
        phase_change: Phase offset [rad]; ``0`` gives the real part of the
            projection, ``pi / 2`` the imaginary part.

    Returns:
        tuple[jnp.ndarray, jnp.ndarray]: ``(hp, hc)``, broadcasting with ``t``.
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


def get_polarization_weights(params: jnp.ndarray, source: JaxAmpPhaseSource
                             ) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return the two factors of a channel that depend on inclination and ``psi`` only.

    With them ``hp(phase_change=0) + 1j * hp(phase_change=pi/2)`` of
    :func:`get_hp_hc` is ``weight_p`` times :func:`get_strain`, and the same for
    ``hc`` and ``weight_c``. Matches ``LISATDIonTheFly::get_polarization_weights``.

    Returns:
        tuple[jnp.ndarray, jnp.ndarray]: ``(weight_p, weight_c)``, complex scalars.
    """
    inc_i, psi_i, _, _ = source.get_sky_indices()
    cosi = jnp.cos(params[inc_i])
    cos2psi = jnp.cos(2.0 * params[psi_i])
    sin2psi = jnp.sin(2.0 * params[psi_i])
    plus = -(1.0 + cosi * cosi)
    cross = 2.0 * cosi
    return (jax.lax.complex(plus * cos2psi, cross * sin2psi),
            jax.lax.complex(plus * sin2psi, -cross * cos2psi))


def get_strain(t: jnp.ndarray, params: jnp.ndarray, source: JaxAmpPhaseSource) -> jnp.ndarray:
    """Return ``A(t) exp(-1j phase(t))`` of the source (``LISATDIonTheFly::get_strain``)."""
    amp = source.amplitude(t, params)
    phase = source.phase(t, params)
    return jax.lax.complex(amp * jnp.cos(phase), -amp * jnp.sin(phase))


def get_tdi_Xf_single(t: jnp.ndarray, params: jnp.ndarray,
                      source: JaxAmpPhaseSource,
                      orbits: OrbitsWrapJAX,
                      tdi_config: TDIConfigWrapJAX,
                      k: jnp.ndarray, u: jnp.ndarray, v: jnp.ndarray
                      ) -> jnp.ndarray:
    """Project the source onto LISA arms and form the TDI variables at ``t``.

    For each TDI unit: the delayed reception time is ``t`` minus the sum of
    the unit's delay-link light travel times (each evaluated at ``t``, not
    chained); the base link's emission time follows from its LTT; the arm
    vector comes from the interpolated spacecraft positions; and the unit
    adds ``sign / (1 - k.n)`` times the emitter-minus-receiver difference of
    :func:`get_strain`, projected with :func:`xi_projections`. A sample
    at a time outside of the orbit tables is zero. A term in which the signal
    travels along the arm (``k.n = 1``) is left out, as in the C++ code.

    Args:
        t: Time(s) [s].
        params: 1-D source parameters.
        source: The amplitude / phase source.
        orbits: The JAX orbits.
        tdi_config: The JAX TDI configuration.
        k: Sky vector from :func:`get_sky_vectors`.
        u: Sky vector from :func:`get_sky_vectors`.
        v: Sky vector from :func:`get_sky_vectors`.

    Returns:
        jnp.ndarray: complex128, shape ``t.shape + (num_channels,)``
        (typically ``(N, 3)`` for one binary).
    """
    configure_jax()
    t = jnp.asarray(t)

    # One entry per TDI unit, fixed in the compiled function.
    base = np.array([orbits.get_link_ind(link) for link in tdi_config.tdi_base_links])
    sc_rec, sc_em = orbits.sc_r[base] - 1, orbits.sc_e[base] - 1
    signs = np.zeros((tdi_config.num_units, tdi_config.num_channels))
    signs[np.arange(tdi_config.num_units), tdi_config.channels] = tdi_config.tdi_signs

    # The geometry, with the units as last axis. It does not depend on the source.
    ltt = orbits.get_light_travel_time_of(t[..., None], np.arange(len(orbits.links)))
    time_rec = t[..., None] - jnp.sum(ltt[..., None, :] * tdi_config.delay_counts(orbits), axis=-1)
    time_em = time_rec - orbits.get_light_travel_time_of(time_rec, base)
    x_rec = orbits.get_pos_of(time_rec, sc_rec)
    x_em = orbits.get_pos_of(time_em, sc_em)
    n = x_rec - x_em
    n = n / jnp.sqrt(jnp.sum(n * n, axis=-1, keepdims=True))

    along_arm = 1.0 - jnp.sum(k * n, axis=-1)
    regular = jnp.abs(along_arm) >= 1e-12
    pre_factor = jnp.where(regular, 1.0 / jnp.where(regular, along_arm, 1.0), 0.0)
    xi_p, xi_c = xi_projections(u, v, n)

    # The source, once for all units and both ends of the arms.
    delay_em = time_em - jnp.sum(k * x_em, axis=-1) * C_INV
    delay_rec = time_rec - jnp.sum(k * x_rec, axis=-1) * C_INV
    strain = get_strain(jnp.stack([delay_em, delay_rec]), params, source)
    term = pre_factor * (strain[0] - strain[1])

    weight_p, weight_c = get_polarization_weights(params, source)
    channels = (weight_p * ((xi_p * term) @ signs) + weight_c * ((xi_c * term) @ signs))
    return jnp.where(orbits.has(t)[..., None], channels, 0.0)


def get_phase_ref(t: jnp.ndarray, params: jnp.ndarray,
                  source: JaxAmpPhaseSource,
                  orbits: OrbitsWrapJAX) -> jnp.ndarray:
    """Return the reference phase at spacecraft 1.

    Mirrors ``LISATDIonTheFly::get_phase_ref`` exactly: evaluate the
    source phase at the SSB-shifted time
    ``t - k . x_rec(t, sc=1) * C_inv``.

    Args:
        t: Time(s) [s].
        params: 1-D source parameters.
        source: The amplitude / phase source.
        orbits: The JAX orbits.

    Returns:
        jnp.ndarray: Phase [rad], broadcasting with ``t``.
    """
    k, _, _ = get_sky_vectors(params, source)
    x_rec = orbits.get_pos(t, 1)  # spacecraft 1
    k_dot_x_rec = jnp.sum(k * x_rec, axis=-1)
    t_sc = t - k_dot_x_rec * C_INV
    return source.phase(t_sc, params)
