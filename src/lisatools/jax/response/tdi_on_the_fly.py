"""JAX TDI on the fly: the source-agnostic driver and the spline-fed sources.

JAX counterpart of ``LISATDIonTheFly::get_tdi`` / ``run_wave_tdi``
(``lisatools/cutils/lat_tdi_on_the_fly.cu``) and of the spline-fed subclasses
``TDSplineTDIWaveform`` / ``FDSplineTDIWaveform`` (``lat_spline_tdi_waveform.cu``), the kernels
behind :class:`lisatools.response.tdionfly.TDTDIonTheFly` and ``FDTDIonTheFly``.

Everything here is a pure function of arrays (``jax.jit`` / ``jax.vmap`` / ``jax.grad``). The
spline-fed entry points fit their cubic splines in JAX
(:mod:`lisatools.jax.response.spline`), so derivatives with respect to the amplitude, phase or
frequency samples pass through the fit.
"""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

from ..orbits import OrbitsWrapJAX
from .amp_phase_extract import extract_and_unwrap
from .base import JaxAmpPhaseSource
from .projection import get_phase_ref, get_sky_vectors, get_tdi_Xf_single
from .spline import eval_cubic_spline, fit_cubic_spline
from .tdi_config import TDIConfigWrapJAX

TDIArrays = Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]


def run_single_source(
    params: jnp.ndarray,
    t_arr: jnp.ndarray,
    source: JaxAmpPhaseSource,
    orbits: OrbitsWrapJAX,
    tdi_config: TDIConfigWrapJAX,
) -> TDIArrays:
    """TDI on the fly for one source (``LISATDIonTheFly::get_tdi``).

    Args:
        params: Source parameters, shape ``(source.n_params,)``.
        t_arr: Evaluation times [s], shape ``(n,)``.
        source: The amplitude / phase source.
        orbits: The JAX orbits.
        tdi_config: The JAX TDI configuration.

    Returns:
        ``(channels, tdi_amp, tdi_phase, phase_ref)``: the complex TDI samples
        ``(num_channels, n)``; their signed amplitude and unwrapped phase, both
        ``(num_channels, n)``; and the reference phase at spacecraft 1, ``(n,)``. They are
        related by ``channels = tdi_amp * exp(-1j * (tdi_phase + phase_ref))``, and the TDI of
        the real waveform is the real part.
    """
    k, u, v = get_sky_vectors(params, source)
    channels = jnp.moveaxis(
        get_tdi_Xf_single(t_arr, params, source, orbits, tdi_config, k, u, v), -1, 0
    )
    phase_ref = get_phase_ref(t_arr, params, source, orbits)
    tdi_amp, tdi_phase = extract_and_unwrap(channels, phase_ref)
    return channels, tdi_amp, tdi_phase, phase_ref


def run_wave_tdi(
    params: jnp.ndarray,
    t_arr: jnp.ndarray,
    source: JaxAmpPhaseSource,
    orbits: OrbitsWrapJAX,
    tdi_config: TDIConfigWrapJAX,
) -> TDIArrays:
    """TDI on the fly for a batch of sources sharing one source object (``run_wave_tdi``).

    Args:
        params: ``(num_bin, source.n_params)``.
        t_arr: ``(num_bin, n)``.
        source: The amplitude / phase source (the per-source data is in ``params``).
        orbits: The JAX orbits.
        tdi_config: The JAX TDI configuration.

    Returns:
        As :func:`run_single_source`, with a leading ``num_bin`` axis on every array.
    """
    return jax.vmap(lambda p, t: run_single_source(p, t, source, orbits, tdi_config))(params, t_arr)


class _SplineSource(JaxAmpPhaseSource):
    """Sources read from cubic splines. ``params`` is ``(inc, psi, lam, beta)``."""

    n_params = 4
    param_names = ("inc", "psi", "lam", "beta")
    inc_index, psi_index, lam_index, beta_index = 0, 1, 2, 3


class TDSplineSource(_SplineSource):
    """Amplitude and phase against time, each a cubic spline (C++ ``TDSplineTDIWaveform``).

    Args:
        amp_spline: ``(x, y, c1, c2, c3)`` of the amplitude spline.
        phase_spline: ``(x, y, c1, c2, c3)`` of the phase spline [rad].
    """

    def __init__(self, amp_spline, phase_spline):
        self.amp_spline = tuple(amp_spline)
        self.phase_spline = tuple(phase_spline)

    def amplitude(self, t, params):
        return eval_cubic_spline(*self.amp_spline, t)

    def phase(self, t, params):
        return eval_cubic_spline(*self.phase_spline, t)


class FDSplineSource(_SplineSource):
    """Unit amplitude and phase ``2 pi f(t) t`` with ``f`` a spline (C++ ``FDSplineTDIWaveform``).

    Args:
        freq_spline: ``(x, y, c1, c2, c3)`` of the frequency spline [Hz] against time.
    """

    def __init__(self, freq_spline):
        self.freq_spline = tuple(freq_spline)

    def amplitude(self, t, params):
        return jnp.ones_like(t)

    def phase(self, t, params):
        return 2.0 * jnp.pi * eval_cubic_spline(*self.freq_spline, t) * t


def _fitted(x: jnp.ndarray, y: jnp.ndarray):
    return (x, y) + tuple(fit_cubic_spline(x, y))


def td_spline_tdi(
    t_nodes: jnp.ndarray,
    amp_nodes: jnp.ndarray,
    phase_nodes: jnp.ndarray,
    inc,
    psi,
    lam,
    beta,
    t_eval: jnp.ndarray,
    *,
    orbits: OrbitsWrapJAX,
    tdi_config: TDIConfigWrapJAX,
) -> TDIArrays:
    """TDI on the fly for one source given by samples of its amplitude and phase.

    Args:
        t_nodes: Times of the samples [s], increasing, shape ``(m,)``. They must cover
            ``t_eval`` and the delays before it (a few hundred seconds).
        amp_nodes: Amplitude samples, shape ``(m,)``.
        phase_nodes: Phase samples [rad], shape ``(m,)``.
        inc: Inclination [rad].
        psi: Polarization angle [rad].
        lam: Sky longitude [rad], in the frame of the orbits.
        beta: Sky latitude [rad].
        t_eval: Times at which the TDI channels are evaluated [s], shape ``(n,)``.
        orbits: The JAX orbits.
        tdi_config: The JAX TDI configuration.

    Returns:
        ``(channels, tdi_amp, tdi_phase, phase_ref)``, see :func:`run_single_source`.
    """
    source = TDSplineSource(_fitted(t_nodes, amp_nodes), _fitted(t_nodes, phase_nodes))
    params = jnp.stack([jnp.asarray(p, dtype=jnp.float64) for p in (inc, psi, lam, beta)])
    return run_single_source(params, t_eval, source, orbits, tdi_config)


def fd_spline_tdi(
    t_nodes: jnp.ndarray,
    amp_nodes: jnp.ndarray,
    freq_nodes: jnp.ndarray,
    inc,
    psi,
    lam,
    beta,
    t_eval: jnp.ndarray,
    *,
    orbits: OrbitsWrapJAX,
    tdi_config: TDIConfigWrapJAX,
    apply_amplitude: bool = False,
) -> TDIArrays:
    """TDI on the fly for one source given by samples of its amplitude and frequency.

    The response is built for a unit-amplitude wave of phase ``2 pi f(t) t``.

    ``apply_amplitude`` decides whether the amplitude spline then scales ``tdi_amp`` and the
    complex samples. The C++ defines that scaling (``FDSplineTDIWaveform::get_tdi``) but does
    not run it: ``get_tdi`` is not virtual and ``LISATDIonTheFly::run_wave_tdi`` calls the base
    one, so the C++ ``FDTDIonTheFly`` returns the unit-amplitude response. The default
    (``False``) matches what the C++ returns; ``True`` is what its source describes.

    Args:
        t_nodes: Times of the samples [s], increasing, shape ``(m,)``.
        amp_nodes: Amplitude samples, shape ``(m,)``.
        freq_nodes: Frequency samples [Hz], shape ``(m,)``.
        inc: Inclination [rad].
        psi: Polarization angle [rad].
        lam: Sky longitude [rad], in the frame of the orbits.
        beta: Sky latitude [rad].
        t_eval: Times at which the TDI channels are evaluated [s], shape ``(n,)``.
        orbits: The JAX orbits.
        tdi_config: The JAX TDI configuration.
        apply_amplitude: Scale the output by the amplitude spline. Default ``False``.

    Returns:
        ``(channels, tdi_amp, tdi_phase, phase_ref)``, see :func:`run_single_source`.
    """
    source = FDSplineSource(_fitted(t_nodes, freq_nodes))
    params = jnp.stack([jnp.asarray(p, dtype=jnp.float64) for p in (inc, psi, lam, beta)])
    channels, tdi_amp, tdi_phase, phase_ref = run_single_source(
        params, t_eval, source, orbits, tdi_config
    )
    if not apply_amplitude:
        return channels, tdi_amp, tdi_phase, phase_ref
    amp = eval_cubic_spline(*_fitted(t_nodes, amp_nodes), t_eval)
    return channels * amp, tdi_amp * amp, tdi_phase, phase_ref
