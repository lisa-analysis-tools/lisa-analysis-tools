"""JAX direct response: link projections of ``h_+ + i h_x`` and TDI from the projections.

JAX counterpart of the C++ kernels ``response`` and ``TDI_delay`` in
``lisatools/cutils/LISAResponse.cu`` (the kernels behind
:class:`lisatools.response.directresponse.pyResponseTDI`). The two functions here are pure:
arrays in, arrays out, one source per call. They work under ``jax.jit``, ``jax.vmap`` (use it
for a batch of sources) and ``jax.grad`` with respect to the waveform samples, the sky angles,
the start time and the sub-sample shift.

Per the backend hierarchy rule the layout differs from the CUDA kernel (no shared-memory
window, no per-thread loop): every step is one array expression over the time samples, the
six links are a ``vmap`` and the TDI units a ``lax.scan``. The arithmetic of each sample
follows the C++ operation by operation, so the two agree up to the rounding of the delay
expressed in samples (a number as large as the sample index).

Static at trace time: the number of samples, the interpolation order, the start index and the
TDI combination. Traced: everything else.

``orbits`` is a pytree of its tables. When you jit one of these functions yourself, make the
orbits an argument of the jitted function (``jax.jit(lambda orbits, h, ...: ...)``); a table that
is closed over is compiled in as a constant, and the stock tables have 3 million rows.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from lisatools.utils.constants import C_SI as _C_SI

from ..orbits import NLINKS, OrbitsWrapJAX
from .tdi_config import TDIConfigWrapJAX

# Mirrors ``C_inv`` in LISAResponse.hh.
C_INV = 1.0 / _C_SI

# Sentinel of the C++ TDIConfig for "no delay in this slot".
_NO_DELAY = -11


def lagrange_coefficients(order: int) -> Tuple[int, np.ndarray]:
    """Half point count and the ``E`` coefficients of the Lagrange fractional-delay filter.

    Same numbers as ``pyResponseTDI._fill_A_E`` (``E_in``), built with the same operations.

    Args:
        order: Order of the Lagrangian interpolation (``order + 1`` points).

    Returns:
        ``(half, coeffs)``: ``half = (order + 1) // 2`` and the ``half - 1`` coefficients.
    """
    half = int((order + 1) / 2)
    factorials = [float(math.factorial(n)) for n in range(2 * half + 1)]
    coeffs = np.zeros(max(half - 1, 0))
    for j in range(1, half):
        first_term = factorials[half - 1] / factorials[half - 1 - j]
        second_term = factorials[half] / factorials[half + j]
        coeffs[j - 1] = first_term * second_term * (-1.0) ** j
    return half, coeffs


def delay_to_index(delay: jnp.ndarray, sampling_frequency) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Split a delay [s] measured from the first sample into a sample index and a fraction.

    Mirrors ``integer_delay = ceil(delay * fs) - 1`` and
    ``fraction = 1 + integer_delay - delay * fs`` of the C++ kernels.

    Returns:
        ``(index, fraction)``: the index of the sample above the delayed time minus one, as an
        integer array, and the fraction in ``(0, 1]`` (zero gradient through the index).
    """
    scaled = delay * sampling_frequency
    below = jnp.ceil(scaled) - 1.0
    # ``scaled`` is as large as the sample index, so its rounding is worth one spacing of
    # doubles at that index, in samples. Whether a compiler fuses the product into the
    # subtraction (one rounding, as nvcc and clang on arm64 do by default) or not (two) then
    # changes the fraction, and with it the output by 1e-11 or more on long inputs: jitted and
    # eager JAX differed by that much. Take the rounding error of the product out explicitly,
    # which gives the fused result whatever the compiler does. ``1 + below - scaled`` is exact
    # (two multiples of the spacing of ``scaled`` less than 1 apart).
    fraction = (1.0 + below - scaled) - _product_error(delay, sampling_frequency, scaled)
    return below.astype(jnp.int32), fraction


def _split(a):
    """Veltkamp split of a double into two halves of at most 26 significant bits each."""
    c = 134217729.0 * a  # 2**27 + 1
    high = c - (c - a)
    return high, a - high


def _product_error(a, b, product):
    """``a * b - product`` exactly, for ``product = a * b`` rounded (Dekker's two-product)."""
    a_high, a_low = _split(a)
    b_high, b_low = _split(b)
    return ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low


def lagrange_interp(
    samples: jnp.ndarray, index: jnp.ndarray, fraction: jnp.ndarray, half: int, coeffs
) -> jnp.ndarray:
    """Evaluate ``samples`` between ``index`` and ``index + 1`` with the Lagrange filter.

    Mirrors ``interp`` / ``interp_single`` in LISAResponse.cu, with the exact prefactor
    (``lagrange_prefactor``).

    Args:
        samples: Real samples on the uniform grid, shape ``(..., n)``.
        index: Integer sample index from :func:`delay_to_index`, any shape ``S``.
        fraction: Fraction from :func:`delay_to_index`, shape ``S``.
        half: Half point count from :func:`lagrange_coefficients`.
        coeffs: Coefficients from :func:`lagrange_coefficients`.

    Returns:
        Interpolated values, shape ``samples.shape[:-1] + S``.
    """

    def take(offset: int) -> jnp.ndarray:
        # The frontends keep every index inside the array (start-index buffers); clip instead
        # of the default NaN fill so a stray index cannot poison a gradient.
        return jnp.take(samples, index + offset, axis=-1, mode="clip")

    e = fraction
    prefactor = 1.0
    for i in range(1, half):
        prefactor = prefactor * (((i + e) * (i + 1 - e)) / (float(i) * float(i + 1)))

    total = 0.0
    for j in range(1, half):
        total = total + float(coeffs[j - 1]) * (take(1 + j) / (j + e) + take(-j) / (j + (1 - e)))

    return prefactor * ((1.0 - e) * take(1) + e * take(0) + (e * (1.0 - e)) * total)


def get_sky_basis(lam, beta) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Propagation vector ``k`` and the transverse vectors ``u``, ``v`` for a sky position.

    Same convention as ``pyResponseTDI.get_projections`` (angles in the frame of the orbits).
    """
    cb, sb = jnp.cos(beta), jnp.sin(beta)
    cl, sl = jnp.cos(lam), jnp.sin(lam)
    k = jnp.stack([-cb * cl, -cb * sl, -sb])
    u = jnp.stack([sl, -cl, jnp.zeros_like(sl)])
    v = jnp.stack([-sb * cl, -sb * sl, cb])
    return k, u, v


def _dot3(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Dot product over a trailing axis of 3, summed in the order of ``dot_product_1d``."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _relative_times(n: int, dt, t_rel: Optional[jnp.ndarray], start_ind: int) -> jnp.ndarray:
    """The times of the samples ``start_ind .. n - start_ind`` measured from the first sample."""
    if n - 2 * start_ind <= 0:
        raise ValueError(
            f"No sample left: {n} samples with a start index of {start_ind} on each side."
        )
    if t_rel is None:
        return jnp.arange(start_ind, n - start_ind, dtype=jnp.float64) * dt
    return jnp.asarray(t_rel)[start_ind : n - start_ind]


def get_projections(
    h: jnp.ndarray,
    lam,
    beta,
    t0,
    t0_shift,
    *,
    orbits: OrbitsWrapJAX,
    dt: float,
    order: int,
    start_ind: int,
    sampling_frequency: Optional[float] = None,
    t_rel: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Project one source onto the six links.

    Args:
        h: Complex ``h_+ + i h_x`` on a uniform grid that starts at ``t0``, shape ``(n,)``.
        lam: Sky longitude [rad], in the frame of the orbits.
        beta: Sky latitude [rad].
        t0: Time of the first waveform sample [s].
        t0_shift: Sub-sample shift [s] of the output grid: the projections are evaluated at
            ``t_rel + t0 + t0_shift`` while the waveform samples stay at ``t_rel + t0``.
        orbits: The JAX orbits.
        dt: Sample step [s].
        order: Order of the Lagrangian interpolation.
        start_ind: Number of samples left at zero on each side (``projections_start_ind``).
        sampling_frequency: ``1 / dt`` when not given. Pass it when ``dt`` was itself derived
            from a sampling frequency, to use exactly the same two numbers as the C++.
        t_rel: Times of the samples measured from the first one, shape ``(n,)``. Default
            ``arange(n) * dt``.

    Returns:
        Real array ``(6, n)``, links in the order of ``orbits.links``.
    """
    h = jnp.asarray(h)
    n = h.shape[-1]
    fs = 1.0 / dt if sampling_frequency is None else sampling_frequency
    half, coeffs = lagrange_coefficients(order)

    t = _relative_times(n, dt, t_rel, start_ind) + t0 + t0_shift
    k, u, v = get_sky_basis(lam, beta)
    polarizations = jnp.stack([jnp.real(h), jnp.imag(h)])

    def one_link(link_ind, rec_ind, em_ind):
        ltt = orbits.interp_ltt(t, link_ind)
        t_em = t - ltt
        x_rec = orbits.interp_pos(t, rec_ind)
        x_em = orbits.interp_pos(t_em, em_ind)

        arm = x_rec - x_em
        arm = arm / jnp.sqrt(_dot3(arm, arm))[..., None]

        u_dot_n = _dot3(arm, u)
        v_dot_n = _dot3(arm, v)
        xi_p = 0.5 * ((u_dot_n * u_dot_n) - (v_dot_n * v_dot_n))
        xi_c = u_dot_n * v_dot_n
        k_dot_n = _dot3(arm, k)

        # Delays measured from the first waveform sample (t0, without the shift).
        delay_rec = (t - _dot3(x_rec, k) * C_INV) - t0
        delay_em = (t_em - _dot3(x_em, k) * C_INV) - t0

        h_rec = lagrange_interp(polarizations, *delay_to_index(delay_rec, fs), half, coeffs)
        h_em = lagrange_interp(polarizations, *delay_to_index(delay_em, fs), half, coeffs)

        large_factor = (h_em[0] - h_rec[0]) * xi_p + (h_em[1] - h_rec[1]) * xi_c
        return (1.0 / (1.0 - k_dot_n)) * large_factor

    link_inds = jnp.arange(NLINKS)
    rec_inds = jnp.asarray(np.asarray(orbits.sc_r) - 1)
    em_inds = jnp.asarray(np.asarray(orbits.sc_e) - 1)
    y_gw = jax.vmap(one_link)(link_inds, rec_inds, em_inds)
    return jnp.pad(y_gw, ((0, 0), (start_ind, start_ind)))


def tdi_unit_table(orbits: OrbitsWrapJAX, tdi_config: TDIConfigWrapJAX):
    """The TDI combination as fixed-shape arrays, one row per unit.

    Each unit's list of delay links is padded to the longest one; ``mask`` is 0 on the padding
    (and on the C++ "no delay" sentinel), so those slots subtract exactly zero.
    """
    num_units = int(tdi_config.num_units)
    lengths = [int(v) for v in tdi_config.unit_lengths[:num_units]]
    width = max(max(lengths, default=0), 1)
    links = np.zeros((num_units, width), dtype=np.int32)
    mask = np.zeros((num_units, width), dtype=np.float64)
    for unit, length in enumerate(lengths):
        start = int(tdi_config.unit_starts[unit])
        for slot in range(length):
            code = int(tdi_config.tdi_link_combinations[start + slot])
            if code != _NO_DELAY:
                links[unit, slot] = orbits.get_link_ind(code)
                mask[unit, slot] = 1.0
    base = np.asarray(
        [orbits.get_link_ind(int(c)) for c in tdi_config.tdi_base_links[:num_units]],
        dtype=np.int32,
    )
    signs = np.asarray(tdi_config.tdi_signs[:num_units], dtype=np.float64)
    channels = np.asarray(tdi_config.channels[:num_units], dtype=np.int32)
    return links, mask, base, signs, channels


def get_tdi_delays(
    y_gw: jnp.ndarray,
    t0,
    *,
    orbits: OrbitsWrapJAX,
    tdi_config: TDIConfigWrapJAX,
    dt: float,
    order: int,
    start_ind: int,
    sampling_frequency: Optional[float] = None,
    t_rel: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Combine the link projections of one source into the TDI channels.

    Each unit of the combination delays one link projection by the sum of the light travel
    times of its delay links, all read at the output time (not chained), as in ``TDI_delay``.

    Args:
        y_gw: Link projections ``(6, n)`` on a uniform grid.
        t0: Time of the first sample of ``y_gw`` [s]. For projections made with a sub-sample
            shift this is ``t0 + t0_shift``.
        orbits: The JAX orbits used for the delays.
        tdi_config: The JAX TDI configuration.
        dt: Sample step [s].
        order: Order of the Lagrangian interpolation.
        start_ind: Number of samples left at zero on each side (``tdi_start_ind``).
        sampling_frequency: ``1 / dt`` when not given (see :func:`get_projections`).
        t_rel: Times of the samples measured from the first one, shape ``(n,)``. Default
            ``arange(n) * dt``.

    Returns:
        Real array ``(num_channels, n)`` (X, Y, Z for the stock combinations).
    """
    y_gw = jnp.asarray(y_gw)
    n = y_gw.shape[-1]
    fs = 1.0 / dt if sampling_frequency is None else sampling_frequency
    half, coeffs = lagrange_coefficients(order)
    links, mask, base, signs, channels = tdi_unit_table(orbits, tdi_config)

    t = _relative_times(n, dt, t_rel, start_ind) + t0
    # Light travel time of every link at the output times, (6, m).
    ltt = jnp.moveaxis(orbits.get_ltt_all(t), -1, 0)

    def add_unit(acc, unit):
        unit_links, unit_mask, unit_base, unit_sign, unit_channel = unit
        delay = t
        for slot in range(links.shape[1]):
            delay = delay - unit_mask[slot] * ltt[unit_links[slot]]
        index, fraction = delay_to_index(delay - t0, fs)
        delayed = lagrange_interp(y_gw[unit_base], index, fraction, half, coeffs)
        return acc.at[unit_channel].add(unit_sign * delayed), None

    acc0 = jnp.zeros((int(tdi_config.num_channels), t.shape[0]), dtype=y_gw.dtype)
    table = tuple(jnp.asarray(a) for a in (links, mask, base, signs, channels))
    out, _ = jax.lax.scan(add_unit, acc0, table)
    return jnp.pad(out, ((0, 0), (start_ind, start_ind)))
