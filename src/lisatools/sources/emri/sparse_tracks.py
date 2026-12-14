"""Sparse EMRI harmonic tracks: FEW sparse holder -> sparse TDI response -> per-harmonic tracks.

The domain-independent front half of the sparse EMRI template. Nothing here knows about the
output domain (WDM, STFT, ...): it ends at per-(harmonic, channel) ``(amp, phase, f, fdot)``
evaluated at arbitrary times (:meth:`SplinedTDIOutput.eval_tracer`) and at the exact channel time
series for the stretches a slowly-chirping model cannot represent
(:meth:`EMRISparseResponse.td_channels`).

1. ONE FEW call per template on the integrator's own knots gives the kept modes and the sparse
   holder (``return_sparse_holder=True``, FEW ``gpu_backend``); the trajectory's DOPR853 dense
   output gives exact harmonic phases (:func:`dense_inputs_from_holder`).
2. :class:`~lisatools.response.tdionfly.TDDenseTDIonTheFly` evaluates the TDI response on a SPARSE
   time grid (:func:`sparse_response_grid`: the knots plus a point every ``sparse_dt``).
3. :class:`ExactPhaseTDIOutput` keeps the carrier exact and splines only the amplitude and the
   slow residual phase.

Provenance: the helper functions and the two output classes are lifted from
``dev:src/lisatools/sources/emri/wdm_direct.py`` (e25ff72f), where they live next to the
WDM-specific lookup assembly, verbatim but for
:func:`~lisatools.response.tdionfly.signed_amplitude_through_nulls` (the response nulls, applied
where the splines are built) and for the mode-amplitude splines (:func:`amplitude_cubics`:
gpubackendtools' spline on the response's array module, where dev fits scipy's on the host);
:class:`EMRISparseResponse` re-packages the domain-independent methods of ``EMRIDirectWDM``
(``_few_knots``, ``_sparse_grid``, ``_dense_kernel``, ``_dense_response``, ``_dense_td``).
Docstrings of the lifted code still say "pixel" for an evaluation time.

Where the data lives: the trajectory is integrated on the host, so the knots, the dense-output
phase coefficients and the mode indices are host arrays; the mode amplitudes and the spherical
harmonics stay on FEW's array module (the GPU on a GPU run) from the holder to the response
kernel and the mode sum (:func:`holder_view`, :func:`dense_inputs_from_holder`).

Harmonic tracks follow FEW's own conventions (few/waveform/base.py and
few/summation/directmodesum.py):

* ``xI0 < 0`` is first mapped to ``(a, xI0) = (-a, +1)`` as FEW does; then for ``a > 0``
  the azimuthal phase is multiplied by ``sign(xI0)`` (a no-op after that mapping);
* for ``integrate_backwards`` the knot-end offset ``Phi[-1] + Phi[0]`` is added;
* the ``+m`` harmonic is ``Y_lm A e^{-i Phi}``; its ``-m`` partner (holder built with
  ``include_minus_mkn=True``, ``ylms`` of length ``2 * nmodes``) is
  ``(-1)^l Y_{l,-m} conj(A) e^{+i Phi}``, i.e. a track with ``amp = (-1)^l Y_{l,-m}
  conj(A)`` and ``phase, f, fdot, fddot`` all negated.

Frequencies and their derivatives come ANALYTICALLY from the integrator's derivative
spline (orders 1, 2, 3), never from differencing an unwrapped phase.

Environment knobs read here: ``EMRI_TRACER`` (``analytic``), ``EMRI_TRACER_H_FDOT`` (300 s),
``EMRI_TRACER_MAX_ELEMS`` (6e7), ``EMRI_DIRECT_TAIL_BLOCK_ELEMS`` (2e7).
"""

from __future__ import annotations

import dataclasses
import logging
import os

import numpy as np

from ...response.tdionfly import signed_amplitude_through_nulls
from ...utils.constants import YRSID_SI

logger = logging.getLogger(__name__)


def _host(a):
    """``a`` on the host: a device array is copied, anything else goes through ``np.asarray``."""
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _on_module(xp, a):
    """``a`` as an array of ``xp``. An array of ``xp`` is returned as it is and a host array is
    uploaded to a device module; a device array wanted on the host (a GPU FEW generator feeding
    a CPU response) is copied there, which ``np.asarray`` refuses to do implicitly."""
    if xp is np and hasattr(a, "__cuda_array_interface__"):
        return a.get()
    return xp.asarray(a)


def _resolve_backend(backend, like=None):
    """A lisatools backend from an object or a name; ``None``: the one of the array ``like``
    (``"cpu"`` for a host array, the first CUDA backend available for a device array)."""
    from ... import get_backend

    if backend is None:
        backend = "cuda" if hasattr(like, "__cuda_array_interface__") else "cpu"
    return get_backend(backend) if isinstance(backend, str) else backend


def amplitude_cubics(t_k, amps, backend=None):
    """Cubic splines of the mode amplitudes over the trajectory knots, as monomial coefficients.

    Not-a-knot splines (the default of scipy's ``CubicSpline``, which they reproduce to
    rounding) of the real and the imaginary part of every column of ``amps``, fitted by
    gpubackendtools' ``CubicSplineInterpolant`` on the backend's array module: amplitudes that
    FEW left on a GPU are fitted there and never copied to the host.

    With three knots the spline is the parabola through them and with two the line, as scipy
    chooses too. They are written out here: the gpubackendtools fit needs four knots (three give
    wrong values, two NaN, and on a GPU its solver ends the process: :data:`MIN_RESPONSE_POINTS`).

    Args:
        t_k: Knot times ``(K,)``, increasing.
        amps: Complex amplitudes at the knots, ``(K, n)``, on the host or on the backend's
            array module.
        backend (optional): lisatools backend (an object or a name) whose array module holds
            the result. ``None``: ``"cpu"`` for host ``amps``, the first CUDA backend otherwise.

    Returns:
        tuple: ``(c_re, c_im)``, each ``(n, K - 1, 4)`` float64 on the backend's array module:
        on knot interval ``g`` the amplitude is ``sum_k (c_re + 1j c_im)[:, g, k] (t - t_k[g])**k``.

    Raises:
        ValueError: fewer than two knots.
    """
    backend = _resolve_backend(backend, amps)
    xp = backend.xp
    amps = _on_module(xp, amps)
    K, n = int(amps.shape[0]), int(amps.shape[1])
    if K < 2:
        raise ValueError(f"amplitude_cubics needs at least 2 knots, got {K}.")
    t = xp.asarray(np.asarray(_host(t_k), dtype=float).reshape(-1))
    y = xp.ascontiguousarray(xp.concatenate([amps.real.T, amps.imag.T]), dtype=xp.float64)    # (2 n, K)
    co = xp.zeros((2 * n, K - 1, 4))
    if n == 0:
        return co[:n], co[n:]
    if K >= 4:
        from gpubackendtools.interpolate import CubicSplineInterpolant

        x = xp.ascontiguousarray(xp.tile(t, (2 * n, 1)))
        # the fit classifies its knot spacing with a log10 of the knots, and FEW's first is t = 0
        with np.errstate(divide="ignore", invalid="ignore"):
            spl = CubicSplineInterpolant(x, y, force_backend=backend.name.split("_")[-1])
        for k, name in enumerate(("y", "c1", "c2", "c3")):
            co[:, :, k] = getattr(spl, name)[:, :K - 1]
    else:
        h = xp.diff(t)
        d = xp.diff(y, axis=1) / h                       # first divided differences, (2 n, K - 1)
        co[:, :, 0] = y[:, :K - 1]
        if K == 2:
            co[:, :, 1] = d
        else:
            # y0 + d0 (t - t0) + c (t - t0)(t - t1), expanded about t0 and about t1
            c = (d[:, 1] - d[:, 0]) / (h[0] + h[1])
            co[:, 0, 1] = d[:, 0] - c * h[0]
            co[:, 1, 1] = d[:, 0] + c * h[0]
            co[:, :, 2] = c[:, None]
    return co[:n], co[n:]


# ======================================================================
# Lifted verbatim from dev:src/lisatools/sources/emri/wdm_direct.py
# ======================================================================

@dataclasses.dataclass
class HarmonicTrack:
    """One harmonic at pixel-centre times: h = amp * exp(-1j * phase).

    Attributes:
        lmkn (tuple): ``(l, m, k, n)`` mode indices (negated ``m, k, n`` for a -m partner).
        t (np.ndarray): Times [s], FEW clock, ``(P,)``.
        amp (np.ndarray): Complex amplitude ``Y_lm A`` (or the -m partner's), ``(P,)``.
        phase (np.ndarray): ``m Phi_phi + k Phi_theta + n Phi_r`` [rad], ``(P,)``.
        f (np.ndarray | None): Source-frame harmonic frequency [Hz] (``None`` with
            ``phase_only``).
        fdot (np.ndarray | None): Its first time derivative [Hz/s].
        fddot (np.ndarray | None): Its second time derivative [Hz/s^2].
    """

    lmkn: tuple
    t: np.ndarray
    amp: np.ndarray
    phase: np.ndarray
    f: np.ndarray
    fdot: np.ndarray
    fddot: np.ndarray


def _phase_columns(integrator, t, order):
    """The three fundamental phases ``(Phi_phi, Phi_theta, Phi_r)`` (``order = 0``) or their
    ``order``-th time derivative at times ``t`` from the integrator splines: ``(len(t), 3)``."""
    if order == 0:
        cols = np.asarray(integrator.eval_integrator_spline(t))[:, 3:6]
    else:
        cols = np.asarray(integrator.eval_integrator_derivative_spline(t, order=order))[:, 3:6]
    return np.array(cols, dtype=float, copy=True)


def harmonic_tracks_from_holder(holder, integrator, t_pixels, *, a, xI0, phase_only=False):
    """Per-harmonic tracks at ``t_pixels`` [s, trajectory clock] from a FEW sparse holder.

    Vectorised over modes (one matrix product per derivative order). The amplitudes are cubic
    splines of the holder's Teukolsky amplitudes at its knots times ``Y_lm``; phases and their
    derivatives come from the integrator (the conventions in the module docstring).

    Args:
        holder: FEW ``SparseInfoHolder`` (``return_sparse_holder=True``). This is host code:
            arrays the holder keeps on a device are copied to the host.
        integrator: the trajectory integrator (``...inspiral_generator.inspiral_generator``)
            exposing ``eval_integrator_spline`` / ``eval_integrator_derivative_spline``; it
            must still hold ``holder``'s trajectory.
        t_pixels (np.ndarray): evaluation times, same clock as ``holder.t_arr``.
        a (float): spin (retrograde convention: ``xI0 < 0`` maps to ``(-a, +1)``).
        xI0 (float): inclination cosine.
        phase_only (bool, optional): skip the frequency derivatives (``f``, ``fdot``,
            ``fddot`` are None): the response feed needs amplitude and phase only.

    Returns:
        list[HarmonicTrack]: The ``m >= 0`` modes in holder order, then the -m partners of the
        ``m != 0`` modes (when the holder carries ``2 * nmodes`` Ylms).
    """
    t_pixels = np.asarray(t_pixels, dtype=float)
    if xI0 < 0:   # FEW's internal convention first (few/waveform/base.py:208-212)
        a, xI0 = -a, -xI0
    orders = (0,) if phase_only else (0, 1, 2, 3)
    P = [_phase_columns(integrator, t_pixels, k) for k in orders]
    if a > 0:
        for arr in P:
            arr[:, 0] *= np.sign(xI0)
    t_k = np.asarray(_host(holder.t_arr), dtype=float)
    if holder.integrate_backwards:
        knots = _phase_columns(integrator, t_k, 0)
        if a > 0:
            knots[:, 0] *= np.sign(xI0)
        P[0] = P[0] + (knots[-1] + knots[0])[None, :]

    # the amplitude splines of dense_inputs_from_holder, evaluated (end cubics outside the knots)
    cr, ci = amplitude_cubics(t_k, _host(holder.teuk_modes), "cpu")
    nm = cr.shape[0]
    seg = np.clip(np.searchsorted(t_k, t_pixels, side="right") - 1, 0, t_k.size - 2)
    dx = t_pixels - t_k[seg]

    def at_pixels(c):                                               # (nm, K - 1, 4) -> (T, nm)
        v = c[:, seg, 3]
        for k in (2, 1, 0):
            v = c[:, seg, k] + dx * v
        return v.T

    A = at_pixels(cr) + 1j * at_pixels(ci)
    ylms = _host(holder.ylms)
    with_minus = ylms.shape[0] == 2 * nm
    ls, ms, ks, ns = (_host(x) for x in (holder.ls, holder.ms, holder.ks, holder.ns))
    Wm = np.stack([ms, ks, ns]).astype(float)                       # (3, nm)
    D = [Pk @ Wm for Pk in P]                                       # each (T, nm)
    ph = D[0]
    f, fd, fdd = ((D[k] / (2 * np.pi)) for k in (1, 2, 3)) if not phase_only else (None, None, None)
    amp = A * ylms[None, :nm]
    tracks = []
    for j in range(nm):
        lmkn = (int(ls[j]), int(ms[j]), int(ks[j]), int(ns[j]))
        tracks.append(HarmonicTrack(lmkn, t_pixels, amp[:, j], ph[:, j],
                                    None if f is None else f[:, j], None if fd is None else fd[:, j],
                                    None if fdd is None else fdd[:, j]))
    minus = []
    if with_minus:
        jm = np.flatnonzero(ms != 0)
        amp_m = ((-1.0) ** ls[jm])[None, :] * ylms[None, nm + jm] * np.conj(A[:, jm])
        for c, j in enumerate(jm):
            minus.append(HarmonicTrack((int(ls[j]), -int(ms[j]), -int(ks[j]), -int(ns[j])), t_pixels,
                                       amp_m[:, c], -ph[:, j], None if f is None else -f[:, j],
                                       None if fd is None else -fd[:, j], None if fdd is None else -fdd[:, j]))
    return tracks + minus
# ----------------------------------------------------------------------
# Per-channel tracer from the TDI-on-the-fly output, and the full assembly
# ----------------------------------------------------------------------

def _spline_vals(out, t, subs):
    """``out.eval_spline_vals(t)`` (``(amp, tdi_phase, phase_ref)``), for the subset ``subs``
    when given."""
    if subs is None:
        return out.eval_spline_vals(t)
    return out.eval_spline_vals(t, subs=subs)


def _total_phase(out, t, subs=None):
    """Channel phase ``(S, nch, len(t))`` of a response output at times ``t``."""
    if hasattr(out, "eval_phase"):
        return out.eval_phase(t) if subs is None else out.eval_phase(t, subs=subs)
    _, tph, pref = _spline_vals(out, t, subs)
    xp = getattr(out, "xp", np)
    return xp.asarray(tph) + xp.asarray(pref)[:, None, :]


def tracer_from_tof_output(out, t_pixels, h=30.0, h_fdot=None, max_elems=None, subs=None, method=None):
    """Per-sub, per-channel ``(amp, phase, f, fdot)`` at ``t_pixels`` [absolute s].

    The channel signal is ``Re[amp exp(-i phase)]`` with ``phase = tdi_phase + phase_ref``
    (``TDTDIOutput.eval_tdi``; an :class:`ExactPhaseTDIOutput` adds its exact carrier instead).
    ``f`` and ``fdot`` are the first two derivatives of that CONTINUOUS phase over 2 pi, so they
    carry the Doppler shift of the channel (the source-frame f is off by ~1e-4 f, a ~1% pixel
    error). ``method``: ``"analytic"`` (default for an output with ``eval_tracer``, i.e.
    :class:`SplinedTDIOutput` / :class:`ExactPhaseTDIOutput`; env ``EMRI_TRACER``) differentiates
    the splines and the dense-output carrier exactly, one evaluation per pixel; ``"stencil"``
    takes central differences (steps ``h``, ``h_fdot``) of the phase (any output). A
    negative-frequency sub (a -m partner) is mirrored to positive frequency: cos is even, so
    ``phase -> -phase``, ``f -> -f``, ``fdot -> -fdot``.

    ``subs`` (host integer array, optional): only these harmonics (rows of the output), for a
    mode-batched caller (needs an output with subset evaluation, :class:`SplinedTDIOutput`).

    Memory: evaluated in blocks of pixels so no temporary exceeds ``max_elems`` (env
    ``EMRI_TRACER_MAX_ELEMS``, default 6e7) elements per ``(S, nch, block)`` array, and the
    amplitude is read at the pixel centres only.

    Args:
        out: Response output (:class:`SplinedTDIOutput`, :class:`ExactPhaseTDIOutput` or a
            ``TDTDIOutput`` with splines).
        t_pixels: Pixel-centre times [s, absolute], ``(P,)``.
        h (float, optional): Stencil step [s] for ``f``. Default ``30.0``.
        h_fdot (float, optional): Stencil step [s] for ``fdot``; ``None`` reads
            ``EMRI_TRACER_H_FDOT`` (300).
        max_elems (float, optional): Block budget; ``None`` reads ``EMRI_TRACER_MAX_ELEMS``.
        subs (np.ndarray, optional): Rows (harmonics) to evaluate; ``None`` = all.
        method (str, optional): ``"analytic"`` or ``"stencil"``; ``None`` reads
            ``EMRI_TRACER`` (``"analytic"``).

    Returns:
        tuple: ``(amp, phase, f, fdot)``, each ``(num_sub, nch, P)`` on ``out.xp``.

    Raises:
        ValueError: For an unknown ``method``.
    """
    xp = getattr(out, "xp", np)
    t = xp.asarray(t_pixels, dtype=float)
    hd = float(os.environ.get("EMRI_TRACER_H_FDOT", "300")) if h_fdot is None else float(h_fdot)
    P = int(t.size)
    try:
        S = int(np.size(subs)) if subs is not None else int(np.shape(out.x)[0])
        nch = int(getattr(out, "nch", 0) or np.shape(out.tdi_amp)[1])
    except AttributeError:                                  # a minimal output: one pass
        S = nch = 1
    budget = float(os.environ.get("EMRI_TRACER_MAX_ELEMS", 6e7)) if max_elems is None else float(max_elems)
    block = max(1, int(budget // max(1, S * nch)))
    if method is None:
        method = os.environ.get("EMRI_TRACER", "analytic")
    if method not in ("analytic", "stencil"):
        raise ValueError("tracer method must be 'analytic' or 'stencil'")
    analytic = method == "analytic" and hasattr(out, "eval_tracer")
    parts = []
    for p0 in range(0, P, block):
        tb = t[p0:p0 + block]
        if analytic:
            parts.append(out.eval_tracer(tb, subs=subs))
            continue
        amp, tph, pref = _spline_vals(out, tb, subs)
        amp = xp.asarray(amp)
        ph0 = xp.asarray(tph) + xp.asarray(pref)[:, None, :]
        del tph, pref
        f = (_total_phase(out, tb + h, subs) - _total_phase(out, tb - h, subs)) / (2 * h) / (2 * np.pi)
        fdot = (_total_phase(out, tb + hd, subs) - 2 * ph0 + _total_phase(out, tb - hd, subs)) / hd ** 2 / (2 * np.pi)
        #                                     phase ~1e5 rad: a short step turns roundoff into fdot noise
        neg = f < 0
        parts.append((amp, xp.where(neg, -ph0, ph0), xp.where(neg, -f, f), xp.where(neg, -fdot, fdot)))
        del ph0, f, fdot, neg
    if len(parts) == 1:
        return parts[0]
    return tuple(xp.concatenate([p[k] for p in parts], axis=-1) for k in range(4))


def dense_inputs_from_holder(holder, integrator, *, a, xI0, backend=None):
    """Inputs of :class:`lisatools.response.tdionfly.TDDenseTDIonTheFly` for one template.

    Returns ``(t_k (K,), phase_coeffs (K-1, 3, 8), mkn (S, 3), amp_re (S, K-1, 4),
    amp_im (S, K-1, 4))`` with the harmonics in :func:`harmonic_tracks_from_holder`'s order
    (m >= 0 modes, then the -m partners). The DOPR853 dense-output coefficients carry every
    convention of ``harmonic_tracks_from_holder`` (massratio scaling, the integrator's backwards
    adjustment, sign(xI0) on Phi_phi for a > 0, the holder's backwards offset), so the dense
    polynomial IS the track phase; the amplitude splines are the tracks'
    (:func:`amplitude_cubics` over the knots, monomial coefficients in ``t - t_knot``).

    ``t_k``, ``phase_coeffs`` and ``mkn`` are host arrays (the trajectory is the host's).
    ``amp_re`` and ``amp_im`` are on the backend's array module: the holder's amplitudes and
    harmonics are used where they are, so on a GPU run nothing but the knots and the mode
    indices is read back.

    Args:
        holder: FEW sparse holder of the template (knots feed), as FEW returns it or as
            :func:`holder_view` / ``host_holder`` repackage it.
        integrator: The trajectory integrator, still holding ``holder``'s trajectory.
        a (float): Spin.
        xI0 (float): Inclination cosine (``< 0`` maps to ``(-a, +1)``).
        backend (optional): lisatools backend (an object or a name) of the amplitude arrays.
            ``None``: ``"cpu"`` when the holder's amplitudes are on the host, the first CUDA
            backend otherwise.

    Returns:
        tuple: ``(t_k, phase_coeffs, mkn, amp_re, amp_im)``; ``t_k`` on the FEW clock.
    """
    if xI0 < 0:
        a, xI0 = -a, -xI0
    t_int = np.asarray(integrator.integrator_t_cache, dtype=float).copy()
    t_k = np.array(_host(holder.t_arr), dtype=float)       # amplitude knots (FEW cuts the last at T)
    C = np.array(integrator.integrator_spline_coeff, dtype=float)[:, 3:6, :] / integrator.massratio
    if integrator.integrate_backwards:              # eval_integrator_spline's adjustment
        traj = np.asarray(integrator.trajectory)
        C[:, :, 0] += (traj[0, 4:7] + traj[-1, 4:7])[None, :]
    if a > 0:
        C[:, 0, :] *= np.sign(xI0)
    if holder.integrate_backwards:                  # base.py:361-364 (as harmonic_tracks_from_holder)
        knots = _phase_columns(integrator, t_k, 0)
        if a > 0:
            knots[:, 0] *= np.sign(xI0)
        C[:, :, 0] += (knots[-1] + knots[0])[None, :]
    C = _dense_on_grid(t_int, C, t_k)                        # phases re-expressed on the amplitude knots
    backend = _resolve_backend(backend, holder.teuk_modes)
    xp = backend.xp
    cr, ci = amplitude_cubics(t_k, holder.teuk_modes, backend)        # (nm, K - 1, 4), a0..a3
    nm = int(cr.shape[0])
    ylms = _on_module(xp, holder.ylms)
    ls, ms, ks, ns = (_host(x) for x in (holder.ls, holder.ms, holder.ks, holder.ns))
    yr, yi = ylms[:nm].real[:, None, None], ylms[:nm].imag[:, None, None]          # A * Ylm
    are, aim = yr * cr - yi * ci, yr * ci + yi * cr
    mkn = np.stack([ms, ks, ns], axis=1).astype(np.int32)
    jm = np.flatnonzero(ms != 0)
    if ylms.shape[0] == 2 * nm and jm.size:                  # (-1)^l Y_{l,-m} conj(A), phase -Phi
        j = xp.asarray(jm)
        y = xp.asarray((-1.0) ** ls[jm]) * ylms[nm + j]
        yr, yi = y.real[:, None, None], y.imag[:, None, None]
        are = xp.concatenate([are, yr * cr[j] + yi * ci[j]])
        aim = xp.concatenate([aim, -yr * ci[j] + yi * cr[j]])
        mkn = np.concatenate([mkn, -mkn[jm]])
    return t_k, C, mkn, xp.ascontiguousarray(are), xp.ascontiguousarray(aim)


def _dense_basis(s):
    """The DOPR853 nested dense-output basis at s (n,) -> (n, 8): the polynomial is basis @ r."""
    s1 = 1.0 - s
    return np.stack([np.ones_like(s), s, s * s1, s ** 2 * s1, s ** 2 * s1 ** 2, s ** 3 * s1 ** 2,
                     s ** 3 * s1 ** 3, s ** 4 * s1 ** 3], axis=-1)


def _dense_on_grid(t_int, C, t_new):
    """DOPR853 coefficients ``C`` (n_int - 1, P, 8) on knots ``t_int`` re-expressed on knots
    ``t_new`` (a subset of ``t_int`` plus a cut inside a segment, e.g. FEW's final point at T).

    Segments shared by both grids keep their coefficients; any other is refit EXACTLY (the 8
    nested basis functions span all degree-7 polynomials) from 16 Chebyshev points of the
    original polynomial."""
    t_new = np.asarray(t_new, dtype=float)
    out = np.empty((t_new.size - 1,) + C.shape[1:])
    j = np.clip(np.searchsorted(t_int, t_new[:-1], side="right") - 1, 0, t_int.size - 2)
    same = (np.abs(t_int[j] - t_new[:-1]) <= 1e-9 * np.abs(t_new[:-1]).max()) & \
           (np.abs(t_int[j + 1] - t_new[1:]) <= 1e-9 * np.abs(t_new[1:]).max())
    out[same] = C[j[same]]
    x = 0.5 * (1 - np.cos(np.pi * (np.arange(16) + 0.5) / 16))
    B = _dense_basis(x)
    for q in np.flatnonzero(~same):
        ts = t_new[q] + x * (t_new[q + 1] - t_new[q])
        vals = dense_phase_eval(t_int, C, ts)                # (16, P)
        out[q] = np.linalg.lstsq(B, vals, rcond=None)[0].T
    return out


def dense_eval_derivs(c, s):
    """The nested DOPR853 polynomial and its first two ``s``-derivatives.

    ``c`` (..., 8) coefficients, ``s`` broadcastable to ``c[..., 0]``. Horner with forward-mode
    derivatives through ``r1 + s(r2 + s1(r3 + s(r4 + s1(r5 + s(r6 + s1(r7 + s r8))))))``,
    ``s1 = 1 - s``: a step ``q = c + s p`` gives ``q' = p + s p'``, ``q'' = 2 p' + s p''``; a step
    ``q = c + s1 p`` gives ``q' = -p + s1 p'``, ``q'' = -2 p' + s1 p''``. Returns ``(P, dP/ds,
    d2P/ds2)``; divide by ``h`` and ``h**2`` for time derivatives. The C++ lookup-sum kernel runs
    the same recursion (cutils/wdm_lookup_kernels.hh: wdm_dense_phase_derivs)."""
    s1 = 1.0 - s
    v = c[..., 7]
    d1 = 0.0 * v
    d2 = 0.0 * v
    for j, use_s in ((6, True), (5, False), (4, True), (3, False), (2, True), (1, False), (0, True)):
        if use_s:
            d2, d1, v = 2.0 * d1 + s * d2, v + s * d1, c[..., j] + s * v
        else:
            d2, d1, v = -2.0 * d1 + s1 * d2, -v + s1 * d1, c[..., j] + s1 * v
    return v, d1, d2


def dense_phase_eval(t_k, C, t):
    """Evaluate DOPR853 dense-output coefficients ``C`` (K-1, P, 8) on knots ``t_k`` at ``t``.

    Returns ``(len(t), P)``; times outside the knots use the end segments. Used by
    :func:`_dense_on_grid` and as the reference in tests.
    """
    t = np.asarray(t, dtype=float)
    seg = np.clip(np.searchsorted(t_k, t, side="right") - 1, 0, t_k.size - 2)
    s = ((t - t_k[seg]) / np.diff(t_k)[seg])[:, None]
    s1 = 1.0 - s
    c = C[seg]
    return c[..., 0] + s * (c[..., 1] + s1 * (c[..., 2] + s * (c[..., 3] + s1 * (c[..., 4] + s * (c[..., 5] + s1 * (c[..., 6] + s * c[..., 7]))))))


#: Fewest points a template's response grid may have (:meth:`EMRIDirectWDM._dense_response`
#: refuses fewer, as a domain error). The response splines are fitted on the run's backend;
#: on the GPU that is GBT's ``CubicSplineInterpolant`` -> cuSPARSE ``gtsv2StridedBatch``,
#: which rejects a system of fewer than 3 points, and GBT then calls ``exit(-1)``: no
#: traceback, the MPI job torn down (9mo jobs 795, 798 and 808, 2026-10-20/22, a hot-rung row
#: whose trajectory ended within the delay margins of its start, so
#: :func:`sparse_response_grid` returned its 2-point fallback).
MIN_RESPONSE_POINTS = 4


def sparse_response_grid(knots, a, b, sparse_dt, margin):
    """Sparse response times over ``[a, b]``, kept where the response is COMPLETE.

    The knots inside, plus a point every ``sparse_dt`` at most, restricted to ``[knots[0] +
    margin, knots[-1] - margin]``: at a time within ``margin`` (the TDI delay margin) of a
    trajectory end some delayed source times fall outside the trajectory and the channel
    amplitude drops to zero there. A cubic spline over half-day intervals across that drop
    rings back into the interior (2 % in amplitude, 0.3 rad in phase two intervals in), so the
    sparse grid must never contain such a point; an in-window plunge is resolved by the plunge
    chunk's exact dense time series instead.

    Args:
        knots (np.ndarray): Trajectory knot times [s, FEW clock].
        a (float): Window start [s, FEW clock].
        b (float): Window end [s, FEW clock].
        sparse_dt (float): Largest spacing [s].
        margin (float): TDI delay margin [s].

    Returns:
        np.ndarray: Sorted grid times; ``[lo, lo + 1]`` when the restricted window is empty
        (a trajectory shorter than about two margins: too few points for the response
        splines, refused by :meth:`EMRIDirectWDM._dense_response`).
    """
    knots = np.asarray(knots, dtype=float)
    lo = max(float(a), float(knots[0]) + margin)
    hi = min(float(b), float(knots[-1]) - margin)
    if hi <= lo:
        return np.array([lo, lo + 1.0])
    inner = knots[(knots > lo) & (knots < hi)]
    return np.union1d(np.append(np.arange(lo, hi, sparse_dt), hi), inner)


def pad_grid(g, N):
    """``g`` grown to ``N`` points by halving its longest intervals (stays inside ``g``'s span:
    a template's grid is padded to the batch's common length without leaving the region where
    its response is complete). Returns an ``np.ndarray`` (sorted when grown; the input as a
    float array when it already has ``>= N`` points)."""
    g = np.asarray(g, dtype=float)
    while g.size < N:
        d = np.diff(g)
        k = min(N - g.size, d.size)
        widest = np.argsort(d)[::-1][:k]
        g = np.sort(np.concatenate([g, g[widest] + 0.5 * d[widest]]))
    return g


def _cubic_at(spl, idx, dx, orders=(0,)):
    """Values and derivatives of a gpubackendtools ``CubicSplineInterpolant``, from its coefficients.

    The expressions of ``CubicSplineInterpolant.__call__``, without its per-call search, checks
    and host synchronisations: the caller has located the knot intervals.

    Args:
        spl: The spline (its coefficient arrays ``y_flat``, ``c1_flat``, ``c2_flat``,
            ``c3_flat``: rows of ``spl.length`` values).
        idx: Flat positions ``row * spl.length + interval`` of the intervals, on the spline's
            array module, any shape.
        dx: Offsets of the times from the intervals' first knots, broadcastable to ``idx``.
        orders (tuple, optional): Derivative orders, each 0, 1 or 2. Default ``(0,)``.

    Returns:
        tuple: One array per order, of the broadcast shape of ``idx`` and ``dx``.

    Raises:
        ValueError: An order other than 0, 1 or 2.
    """
    c1, c2, c3 = (getattr(spl, k)[idx] for k in ("c1_flat", "c2_flat", "c3_flat"))
    vals = []
    for d in orders:
        if d == 0:
            vals.append(spl.y_flat[idx] + c1 * dx + c2 * dx**2 + c3 * dx**3)
        elif d == 1:
            vals.append(c1 + 2 * c2 * dx + 3 * c3 * dx**2)
        elif d == 2:
            vals.append(2 * c2 + 6 * c3 * dx)
        else:
            raise ValueError(f"derivative order {d!r} is not 0, 1 or 2")
    return tuple(vals)


class SplinedTDIOutput:
    """A dense TDI response's amplitude and phase splined over its output grid, evaluable for
    any SUBSET of harmonics (a mode-batched caller keeps every temporary at a block's size).

    The channel signal of harmonic ``s`` is ``amp(t) exp(-i (carrier_s(t) + r(t)))``; here the
    carrier is the kernel's ``phase_ref`` and ``r`` its ``tdi_phase``, both splined (the
    original construction: the grid must resolve the whole phase). Duck-types what
    :func:`tracer_from_tof_output` and the plunge tail read from a ``TDTDIOutput``: ``x``,
    ``xp``, ``nch``, ``eval_spline_vals(t, subs=None)`` (``(amp, r, carrier)``),
    ``eval_phase(t, subs=None)`` and ``eval_tdi(t)``. Used with ``response_grid="pixels"``.

    The splines are evaluated from their coefficients (:func:`_cubic_at`): the harmonics of a
    template share its response grid, so each call searches the grid once per template
    (:meth:`_locate`) for every harmonic, channel and spline. A time outside a template's grid
    raises ``ValueError`` (the splines are not extrapolated).

    Args:
        out (TDTDIOutput): Raw dense-kernel output (``return_spline=False``): ``x``
            ``(num_sub, N)``, ``tdi_amp`` / ``tdi_phase`` ``(num_sub, nch, N)``, ``phase_ref``
            ``(num_sub, N)``, ``build_spline``.
        sub_mkn (np.ndarray): ``(num_sub, 3)`` harmonic ``(m, k, n)``.
        sub_temp (np.ndarray): ``(num_sub,)`` template index of each harmonic.

    Attributes:
        x: Response times ``(num_sub, N)`` [s, absolute].
        nch (int): Channels.
        num_sub (int): Harmonics (all templates).
    """

    def __init__(self, out, sub_mkn, sub_temp):
        self.xp = out.xp
        self.x = out.x
        self.nch = int(out.tdi_amp.shape[1])
        self.num_sub = int(out.tdi_amp.shape[0])
        self._temp = np.asarray(sub_temp, dtype=np.int64).reshape(-1)
        self._mkn_host = np.asarray(sub_mkn, dtype=float).reshape(-1, 3)
        # a null of the response is a sign change of the amplitude, not a step of pi in the phase.
        # The kernel decides from three samples of the modulus, assuming them evenly spaced
        # (LISATDIonTheFly::new_extract_amplitude_and_phase), and on the uneven response grid of an
        # EMRI it leaves many nulls as steps of pi. tdi_phase is the phase to decide on: the kernel's
        # reference phase is the carrier at the retarded time of spacecraft 1, so the Doppler drift
        # is not in it and it moves by much less than pi / 2 between response times wherever the
        # amplitude is not negligible (the residual that ExactPhaseTDIOutput splines is taken
        # against the carrier without that delay and drifts by radians per step near a plunge).
        # Not in dev's wdm_direct.py, which has the same splines.
        amp, tdi_phase = signed_amplitude_through_nulls(out.tdi_amp, out.tdi_phase, xp=self.xp)
        self._amp_spl = out.build_spline(out.x, amp)
        self._res_spl = out.build_spline(out.x, self._residual(out, tdi_phase))
        self._car_spl = self._carrier_spline(out)

    def _residual(self, out, tdi_phase):
        """The splined channel phase: ``tdi_phase`` here (the whole phase minus the carrier)."""
        return tdi_phase

    def _carrier_spline(self, out):
        """Spline of the kernel's ``phase_ref`` (the carrier)."""
        return out.build_spline(out.x, out.phase_ref)

    def _subs(self, subs):
        """``subs`` as a flat int64 host array (all harmonics for ``None``)."""
        return np.arange(self.num_sub) if subs is None else np.asarray(subs, dtype=np.int64).reshape(-1)

    def _locate(self, t, row):
        """The knot interval of harmonic ``row``'s response grid holding each time ``t`` and the
        offset into it, ``(seg, dx)``, each ``(len(t),)``: ``searchsorted(x, t, side="right") -
        1`` on the template's own grid, the grid's last point in the last interval.

        gpubackendtools' ``CubicSplineInterpolant.__call__`` states the same rule but searches
        all rows of a call at once, row ``k`` shifted by ``k (span + 1)``: a time within about
        half an ulp of that shift below a grid point (a few microseconds for 594 rows over a
        year, up to thousands of ulp of the time) rounds onto the point there and takes the
        interval after it. Here it takes the one it lies in. The two cubics agree there to
        rounding in value and first derivative (5e-16 of the largest) and in the second
        derivative to the spline's continuity at the knot (measured at that size: up to 6e-9 of
        the largest ``fdot`` with the parent's carrier spline of ~1e7 rad, 8e-13 with the exact
        carrier). At a grid point, at any other time and on a call's first row the two agree
        bit for bit.

        Raises:
            ValueError: A time outside the grid (or NaN).
        """
        xp = self.xp
        x = self.x[int(row)]
        # the one value read back to the host per template and call
        if not bool(xp.all((t >= x[0]) & (t <= x[-1]))):
            raise ValueError("times outside the response grid of the harmonics' template: the "
                             "splines are not extrapolated")
        seg = xp.minimum(xp.searchsorted(x, t, side="right") - 1, int(x.shape[0]) - 2)
        return seg, t - x[seg]

    def _by_template(self, t, subs, fn):
        """``fn(b, rows, seg, dx)`` for every template ``b`` among the harmonics ``subs``,
        assembled in ``subs`` order.

        ``rows`` are ``b``'s harmonics (in ``subs`` order) and ``seg``, ``dx`` the times'
        intervals of its response grid (:meth:`_locate`), shared by everything ``fn``
        evaluates. ``fn`` returns a tuple of arrays whose first axis runs over ``rows``.

        Raises:
            ValueError: No harmonic, or a time outside a template's grid.
        """
        xp = self.xp
        if subs.size == 0:
            raise ValueError("no harmonic to evaluate")
        temp = self._temp[subs]
        templates = np.unique(temp)
        if templates.size == 1:                  # the rows are subs, in order: nothing to assemble
            return fn(int(templates[0]), subs, *self._locate(t, subs[0]))
        outs = None
        for b in templates:
            pos = np.flatnonzero(temp == b)
            vals = fn(int(b), subs[pos], *self._locate(t, subs[pos[0]]))
            if outs is None:
                outs = tuple(xp.empty((subs.size,) + v.shape[1:]) for v in vals)
            dst = xp.asarray(pos)
            for o, v in zip(outs, vals):
                o[dst] = v
        return outs

    def _chan_index(self, rows, seg):
        """Flat positions in a channel spline's coefficients (row ``s * nch + ch``) of the
        harmonics ``rows`` at the intervals ``seg``: ``(len(rows), nch, len(seg))``."""
        start = (rows[:, None] * self.nch + np.arange(self.nch)[None, :]) * int(self.x.shape[-1])
        return self.xp.asarray(start)[:, :, None] + seg[None, None, :]

    def _carrier_at(self, b, t, rows, seg, dx, derivs=False):
        """Carrier of template ``b``'s harmonics ``rows`` at the times ``t`` (intervals ``seg``,
        offsets ``dx`` of the response grid): ``(carrier,)``, with ``derivs`` also its first two
        time derivatives, each ``(len(rows), len(t))``. Here the carrier spline (row ``s``)."""
        idx = self.xp.asarray(rows * int(self.x.shape[-1]))[:, None] + seg[None, :]
        return _cubic_at(self._car_spl, idx, dx, (0, 1, 2) if derivs else (0,))

    def _eval_chan(self, spl, t, subs, derivative=0):
        """A per-(harmonic, channel) spline at the shared times ``t``: ``(len(subs), nch, M)``."""
        t = self.xp.asarray(t, dtype=float)
        return self._by_template(t, subs, lambda b, rows, seg, dx: _cubic_at(
            spl, self._chan_index(rows, seg), dx, (derivative,)))[0]

    def carrier(self, t, subs=None):
        """Carrier phase ``(len(subs), len(t))``."""
        subs = self._subs(subs)
        t = self.xp.asarray(t, dtype=float)
        return self._by_template(t, subs, lambda b, rows, seg, dx: self._carrier_at(b, t, rows, seg, dx))[0]

    def carrier_derivs(self, t, subs=None):
        """Carrier phase and its first two time derivatives, each ``(len(subs), len(t))``."""
        subs = self._subs(subs)
        t = self.xp.asarray(t, dtype=float)
        return self._by_template(
            t, subs, lambda b, rows, seg, dx: self._carrier_at(b, t, rows, seg, dx, derivs=True))

    def eval_tracer(self, t, subs=None, *, with_amp_derivative=False):
        """``(amp, phase, f, fdot)`` at times ``t`` with ANALYTIC derivatives, one evaluation
        per time: ``f = (carrier' + r') / 2 pi`` and ``fdot = (carrier'' + r'') / 2 pi`` (the
        residual spline's own derivatives, the carrier's exact ones). A negative-frequency sub
        (a -m partner) is mirrored as in :func:`tracer_from_tof_output`. Each ``(len(subs),
        nch, len(t))``. ``subs`` may hold harmonics of several templates. With
        ``with_amp_derivative``, append the signed channel-amplitude spline derivative."""
        xp = self.xp
        subs = self._subs(subs)
        t = xp.asarray(t, dtype=float)

        def tracer(b, rows, seg, dx):
            idx = self._chan_index(rows, seg)
            amplitude = _cubic_at(self._amp_spl, idx, dx, (0, 1) if with_amp_derivative else (0,))
            r, r1, r2 = _cubic_at(self._res_spl, idx, dx, (0, 1, 2))
            car, car1, car2 = self._carrier_at(b, t, rows, seg, dx, derivs=True)
            ph = r + car[:, None, :]
            f = (r1 + car1[:, None, :]) / (2 * np.pi)
            fdot = (r2 + car2[:, None, :]) / (2 * np.pi)
            neg = f < 0
            return (amplitude[0], xp.where(neg, -ph, ph), xp.where(neg, -f, f),
                    xp.where(neg, -fdot, fdot), *amplitude[1:])

        return self._by_template(t, subs, tracer)

    def eval_spline_vals(self, t, subs=None):
        """``(amp, r, carrier)`` at the shared times ``t``: ``(S, nch, M)``, ``(S, nch, M)``,
        ``(S, M)`` for ``S = len(subs)``."""
        subs = self._subs(subs)
        t = self.xp.asarray(t, dtype=float)

        def vals(b, rows, seg, dx):
            idx = self._chan_index(rows, seg)
            return (_cubic_at(self._amp_spl, idx, dx)[0], _cubic_at(self._res_spl, idx, dx)[0],
                    self._carrier_at(b, t, rows, seg, dx)[0])

        return self._by_template(t, subs, vals)

    def eval_phase(self, t, subs=None):
        """Channel phase ``r + carrier`` only (no amplitude): ``(len(subs), nch, len(t))``."""
        subs = self._subs(subs)
        t = self.xp.asarray(t, dtype=float)

        def phase(b, rows, seg, dx):
            r, = _cubic_at(self._res_spl, self._chan_index(rows, seg), dx)
            return (r + self._carrier_at(b, t, rows, seg, dx)[0][:, None, :],)

        return self._by_template(t, subs, phase)[0]

    def eval_tdi(self, t, subs=None):
        """Channel time series ``Re[amp exp(-i (r + carrier))]``, ``(len(subs), nch, len(t))``."""
        amp, res, car = self.eval_spline_vals(t, subs)
        return self.xp.real(amp * self.xp.exp(-1j * (res + car[:, None, :])))

    def kernel_inputs(self):
        """Arrays of the fused lookup-sum kernel (:func:`lookup_sum_kernel`): the amplitude and
        phase splines as GBT CubicSplineInterpolant flats (ninterps ``num_sub * nch``, row
        ``s * nch + ch``) and the carrier. Here the carrier spline is folded into the phase
        spline (a cubic spline is linear in its data on fixed knots: the spline of
        ``tdi_phase + phase_ref`` has the summed coefficients) and the kernel runs without one."""
        xp = self.xp
        S, nch = self.num_sub, self.nch
        res = []
        for name in ("y_flat", "c1_flat", "c2_flat", "c3_flat"):
            r = getattr(self._res_spl, name).reshape(S, nch, -1)
            c = getattr(self._car_spl, name).reshape(S, 1, -1)
            res.append(xp.ascontiguousarray(r + c).reshape(-1))
        return self._kernel_common(dict(carrier=0, res=res))

    def _kernel_common(self, d):
        """Add the amplitude spline flats and the sizes (``N``, ``nch``, ``num_sub``, ``x``) to
        the kernel-input dict ``d`` and return it."""
        xp = self.xp
        a = self._amp_spl
        d.update(N=int(a.length), nch=self.nch, num_sub=self.num_sub,
                 x=xp.ascontiguousarray(a.x_flat, dtype=xp.float64),
                 amp=[xp.ascontiguousarray(getattr(a, k), dtype=xp.float64) for k in ("y_flat", "c1_flat", "c2_flat", "c3_flat")])
        return d


class ExactPhaseTDIOutput(SplinedTDIOutput):
    """A dense TDI response computed on a SPARSE time grid, evaluated anywhere with the
    harmonic's EXACT carrier phase.

    The channel signal of harmonic ``s`` is ``amp(t) exp(-i (Phi_s(t) + r(t)))``. ``Phi_s =
    m Phi_phi + k Phi_theta + n Phi_r`` is the DOPR853 dense-output carrier, exact at any time
    from the same coefficients the kernel uses (held at the trajectory end outside it, as the
    kernel holds its reference phase). Everything else is slow -- the TDI amplitude and the
    residual ``r = tdi_phase + phase_ref - Phi_s`` (the Doppler delay to spacecraft 1, the
    polarisation and transfer-function phase, the mode amplitude's own phase) -- so only
    ``amp`` and ``r`` are splined over the response grid. The response therefore needs only
    the trajectory's own knots plus a spacing cap, not one sample per pixel. The carrier is
    evaluated on the output's array module (the GPU on a GPU run), per template. This is the
    production response output (``response="dense"``, ``response_grid="sparse"``).

    Args:
        out (TDTDIOutput): Raw dense-kernel output on the sparse grid (see
            :class:`SplinedTDIOutput`).
        t_knots (list[np.ndarray]): Per template, the absolute knot times [s] of its DOPR853
            dense output.
        coeffs (list[np.ndarray]): Per template, the dense-output coefficients
            ``(K - 1, 3, 8)``.
        sub_mkn (np.ndarray): ``(num_sub, 3)`` harmonic ``(m, k, n)``.
        sub_temp (np.ndarray): ``(num_sub,)`` template index of each harmonic.
    """

    def __init__(self, out, t_knots, coeffs, sub_mkn, sub_temp):
        xp = out.xp
        self._tk = [xp.asarray(np.asarray(tk, dtype=float)) for tk in t_knots]   # absolute, per template
        self._C = [xp.asarray(np.asarray(c, dtype=float)) for c in coeffs]
        self._mkn = xp.asarray(np.asarray(sub_mkn, dtype=float).reshape(-1, 3))
        super().__init__(out, sub_mkn, sub_temp)

    def _node_kernel_inputs(self):
        """Response cubics and packed true-length trajectories for the native node evaluator."""
        xp = self.xp
        shape = (self.num_sub, self.nch, self.x.shape[-1])
        def cubic(spline):
            return tuple(xp.ascontiguousarray(getattr(spline, name).reshape(shape))
                         for name in ("y_flat", "c1_flat", "c2_flat", "c3_flat"))
        def join(arrays):
            return xp.ascontiguousarray(arrays[0]) if len(arrays) == 1 else xp.concatenate(arrays)
        begin = np.cumsum([0, *(tk.size for tk in self._tk)], dtype=np.int64)
        return (xp.ascontiguousarray(self.x), cubic(self._amp_spl), cubic(self._res_spl),
                xp.asarray(self._temp), xp.asarray(begin), join(self._tk), join(self._C), self._mkn)

    def _residual(self, out, tdi_phase):
        """The slow residual ``tdi_phase + phase_ref - Phi_s`` on the response grid."""
        xp = self.xp
        carrier = xp.empty(out.phase_ref.shape)
        x = out.x
        for b in np.unique(self._temp):
            rows = np.flatnonzero(self._temp == b)
            carrier[xp.asarray(rows)] = self._mkn[xp.asarray(rows)] @ self._P3(int(b), x[int(rows[0])]).T
        return tdi_phase + (out.phase_ref - carrier)[:, None, :]

    def _carrier_spline(self, out):
        """No carrier spline: the carrier is exact (:meth:`carrier`)."""
        return None

    def _carrier_at(self, b, t, rows, seg, dx, derivs=False):
        """The exact carrier of :meth:`carrier` (with ``derivs``: of :meth:`carrier_derivs`) for
        template ``b``'s harmonics ``rows``: from its own knots, so the response grid's ``seg``
        and ``dx`` are not used."""
        mk = self._mkn[self.xp.asarray(rows)]
        return tuple(mk @ P.T for P in (self._P3_derivs(b, t) if derivs else (self._P3(b, t),)))

    def _P3(self, b, t):
        """Template ``b``'s three fundamental phases at the 1-D times ``t``: ``(len(t), 3)``."""
        xp = self.xp
        tk, C = self._tk[b], self._C[b]
        t = xp.clip(xp.asarray(t, dtype=float), tk[0], tk[-1])
        seg = xp.clip(xp.searchsorted(tk, t, side="right") - 1, 0, tk.size - 2)
        s = ((t - tk[seg]) / (tk[seg + 1] - tk[seg]))[:, None]
        s1 = 1.0 - s
        c = C[seg]
        return c[..., 0] + s * (c[..., 1] + s1 * (c[..., 2] + s * (c[..., 3] + s1 * (c[..., 4] + s * (
            c[..., 5] + s1 * (c[..., 6] + s * c[..., 7]))))))

    def _P3_derivs(self, b, t):
        """``_P3`` and its first two time derivatives, each ``(len(t), 3)``; outside the
        trajectory the phase is held at the nearest end, so both derivatives are zero there."""
        xp = self.xp
        tk, C = self._tk[b], self._C[b]
        t_in = xp.asarray(t, dtype=float)
        t = xp.clip(t_in, tk[0], tk[-1])
        held = ((t_in < tk[0]) | (t_in > tk[-1]))[:, None]
        seg = xp.clip(xp.searchsorted(tk, t, side="right") - 1, 0, tk.size - 2)
        h = (tk[seg + 1] - tk[seg])[:, None]
        v, d1, d2 = dense_eval_derivs(C[seg], ((t - tk[seg]) / (tk[seg + 1] - tk[seg]))[:, None])
        return v, xp.where(held, 0.0, d1 / h), xp.where(held, 0.0, d2 / h ** 2)

    def carrier_derivs(self, t, subs=None):
        """Exact carrier ``Phi_s`` and its first two time derivatives at ``t``, each
        ``(len(subs), len(t))`` (zero derivatives outside the trajectory)."""
        xp = self.xp
        subs = self._subs(subs)
        t = xp.asarray(t, dtype=float)
        outs = [xp.empty((subs.size, t.size)) for _ in range(3)]
        temp = self._temp[subs]
        for b in np.unique(temp):
            pos = np.flatnonzero(temp == b)
            mk = self._mkn[xp.asarray(subs[pos])]
            for o, P in zip(outs, self._P3_derivs(int(b), t)):
                o[xp.asarray(pos)] = mk @ P.T
        return tuple(outs)

    def kernel_inputs(self):
        """Kernel arrays (see :meth:`SplinedTDIOutput.kernel_inputs`) with the EXACT carrier: the
        templates' knots padded to a common stride ``K`` (``(n_temp, K)``, the last knot
        repeated), ``n_knots``, the DOPR853 coefficients ``(n_temp, K - 1, 3, 8)``, ``sub_temp``
        and ``sub_mkn``; the phase spline is the residual."""
        xp = self.xp
        n_temp = len(self._tk)
        K = max(int(tk.size) for tk in self._tk)
        t_knots = xp.empty((n_temp, K))
        C = xp.zeros((n_temp, K - 1, 3, 8))
        for b, (tk, Cb) in enumerate(zip(self._tk, self._C)):
            t_knots[b, :tk.size] = tk
            t_knots[b, tk.size:] = tk[-1]
            C[b, :tk.size - 1] = Cb
        r = self._res_spl
        return self._kernel_common(dict(
            carrier=1, n_temp=n_temp, K=K, t_knots=t_knots.reshape(-1), C=C.reshape(-1),
            n_knots=xp.asarray(np.array([int(tk.size) for tk in self._tk], dtype=np.int32)),
            sub_temp=xp.asarray(self._temp.astype(np.int32)),
            sub_mkn=xp.asarray(np.rint(self._mkn_host).astype(np.int32).reshape(-1)),
            res=[xp.ascontiguousarray(getattr(r, k), dtype=xp.float64) for k in ("y_flat", "c1_flat", "c2_flat", "c3_flat")]))

    def carrier(self, t, subs=None):
        """``Phi_s(t)`` for harmonics ``subs`` at the shared times ``t``: ``(len(subs), len(t))``."""
        xp = self.xp
        subs = self._subs(subs)
        t = xp.asarray(t, dtype=float)
        out = xp.empty((subs.size, t.size))
        temp = self._temp[subs]
        for b in np.unique(temp):
            pos = np.flatnonzero(temp == b)
            out[xp.asarray(pos)] = self._mkn[xp.asarray(subs[pos])] @ self._P3(int(b), t).T
        return out


def feed_from_tracks(tracks, amp_factor):
    """Per-sub (amp, phase) with h = sum amp exp(-i phase) from harmonic tracks on the feed grid.

    A track term is ``track.amp * exp(-i track.phase)`` (FEW's mode sum, -m partners included),
    so ``amp = |track.amp| * amp_factor`` and ``phase = track.phase - unwrap(arg(track.amp))``.
    Returns two ``(num_sub, n)`` ``np.ndarray`` (the spline-response knots feed)."""
    amp = np.stack([np.abs(tr.amp) for tr in tracks]) * amp_factor
    phase = np.stack([tr.phase - np.unwrap(np.angle(tr.amp)) for tr in tracks])
    return amp, phase


def slice_holder(H, idx):
    """The host holder restricted to modes ``idx`` (m >= 0 rows; the -m partners' Ylm follow).

    Returns a ``types.SimpleNamespace`` with the holder fields (``t_arr``, ``phases`` and
    ``freqs`` shared, not copied). Used for the mode batches of :meth:`EMRIDirectWDM.__call__`.
    """
    import types

    idx = np.asarray(idx)
    nm = len(H.ls)
    ylms = np.asarray(H.ylms)
    yl = np.concatenate([ylms[idx], ylms[nm + idx]]) if ylms.shape[0] == 2 * nm else ylms[idx]
    return types.SimpleNamespace(t_arr=H.t_arr, teuk_modes=np.asarray(H.teuk_modes)[:, idx], phases=H.phases,
                                 freqs=H.freqs, ylms=yl, ls=np.asarray(H.ls)[idx], ms=np.asarray(H.ms)[idx],
                                 ks=np.asarray(H.ks)[idx], ns=np.asarray(H.ns)[idx],
                                 integrate_backwards=H.integrate_backwards)


def track_rows(H, idx):
    """Rows of ``harmonic_tracks_from_holder(H, ...)`` for modes ``idx``, in the order the same
    function (and ``EMRITDIonFly.mode_amp_phase``) gives for ``slice_holder(H, idx)``: the m >= 0
    modes, then the -m partners of those with m != 0."""
    ms = np.asarray(H.ms)
    nm = ms.size
    with_minus = np.asarray(H.ylms).shape[0] == 2 * nm
    minus_row = np.full(nm, -1)
    minus_row[ms != 0] = nm + np.arange(int(np.sum(ms != 0)))
    rows = list(np.asarray(idx))
    if with_minus:
        rows += [int(minus_row[i]) for i in idx if ms[i] != 0]
    return rows


def subset_track(tr, pos):
    """A HarmonicTrack restricted to sample positions ``pos`` (needs ``f``, ``fdot``, ``fddot``)."""
    return HarmonicTrack(tr.lmkn, tr.t[pos], tr.amp[pos], tr.phase[pos], tr.f[pos], tr.fdot[pos], tr.fddot[pos])



# ======================================================================
# Domain-independent driver (re-packaged from dev's EMRIDirectWDM)
# ======================================================================

def holder_view(H):
    """A FEW ``SparseInfoHolder`` with its bookkeeping on the host and its data where FEW left it.

    The knot times and the mode indices become host arrays: the response grid, the signal spans
    and the mode list are host bookkeeping (on a GPU generator, five small copies).
    ``teuk_modes``, ``ylms``, ``phases`` and ``freqs`` are FEW's own arrays, on its array module:
    the amplitude splines are fitted there (:func:`amplitude_cubics`) and nothing reads
    ``phases`` or ``freqs``. :func:`.emritdionfly.host_holder` copies every array to the host
    instead.

    Args:
        H: FEW ``SparseInfoHolder`` (``return_sparse_holder=True`` output).

    Returns:
        types.SimpleNamespace: the holder's fields, ``integrate_backwards`` as a bool.
    """
    import types

    return types.SimpleNamespace(
        t_arr=np.asarray(_host(H.t_arr), dtype=float), teuk_modes=H.teuk_modes,
        phases=getattr(H, "phases", None), freqs=getattr(H, "freqs", None), ylms=H.ylms,
        ls=_host(H.ls), ms=_host(H.ms), ks=_host(H.ks), ns=_host(H.ns),
        integrate_backwards=bool(getattr(H, "integrate_backwards", False)),
    )


def _fresh_stepper(inspiral):
    """Start FEW's next trajectory as a fresh module would. DOPR853 keeps its step-size
    controller memory (``errOldTemp``, ``previousRejectTemp``) from one trajectory to the next,
    which FEW documents can change a trajectory at the integrator's tolerance: it is cleared by
    ``few.trajectory.pool.reset_stepper``, or directly on a FEW without that module. Nothing to
    do for a generator without a DOPR853 stepper.

    Args:
        inspiral: The generator's ``inspiral_generator`` (or FEW's ``TrajectoryCache`` over it).
    """
    dopr = getattr(getattr(inspiral, "inspiral_generator", None), "dopr", None)
    if dopr is None:
        return
    try:
        from few.trajectory.pool import reset_stepper
    except ImportError:  # FEW before its pool module: the same memory, cleared here
        for name in ("errOldTemp", "previousRejectTemp"):
            vars(dopr).pop(name, None)
        return
    reset_stepper(inspiral)


class EMRISparseResponse:
    """FEW sparse holder -> sparse dense-kernel TDI response, for any output domain.

    Args:
        few_gen: FEW waveform generator accepting ``return_sparse_holder=True`` (the inner
            ``FastKerrEccentricEquatorialFlux`` of FEW ``gpu_backend``, NOT
            ``GenerateEMRIWaveform``, which divides the output by the distance). Its
            ``inspiral_kwargs`` are restored after every call.
        orbits (Orbits): response orbits; the sky handed to :meth:`template_inputs` must be in
            their frame.
        tdi_config (TDIConfig): TDI configuration (``nchannels`` output channels).
        t_start (float): FEW reference epoch [s, absolute]: FEW's clock is ``t - t_start``.
        t_window (tuple): ``(t_lo, t_hi)`` absolute times the templates must cover.
        data_dt (float): data cadence [s] (FEW's ``dt`` argument; no dense series is built).
        sparse_dt (float, optional): largest spacing of the response grid [s]. Default 43200.
        traj_pad (float, optional): trajectory span past ``t_hi`` [s]. Default 2000.
        force_backend (str, optional): ``lisatools`` backend of the response. Default ``"cpu"``.

    A template "item" is ``(dense inputs, (psi, lam, beta))`` as built by
    :meth:`template_inputs`; items are what :meth:`tracks` and :meth:`td_channels` consume.
    """

    #: TDI delay margin [s]: the response grid stays this far inside the trajectory and the
    #: orbit tables (the kernel zeroes a channel whose delayed times leave either).
    DELAY_MARGIN = 600.0

    def __init__(self, few_gen, *, orbits, tdi_config, t_start, t_window, data_dt,
                 sparse_dt=43200.0, traj_pad=2000.0, force_backend="cpu"):
        from ... import get_backend

        self.few_gen = few_gen
        self.orbits, self.tdi_config = orbits, tdi_config
        self.t_start = float(t_start)
        self.t_lo, self.t_hi = float(t_window[0]), float(t_window[1])
        if not self.t_hi > self.t_lo:
            raise ValueError("t_window must be (t_lo, t_hi) with t_hi > t_lo")
        self.data_dt = float(data_dt)
        self.sparse_dt = float(sparse_dt)
        self.traj_pad = float(traj_pad)
        self.force_backend = force_backend
        self.backend = get_backend(force_backend)
        self.xp = self.backend.xp
        self._orbit_span_cache = None

    # ------------------------------------------------------------------
    # FEW
    # ------------------------------------------------------------------
    def few_holder(self, few_args, mode_selection=None, **few_kwargs):
        """ONE FEW call on the integrator's own knots -> sparse holder (:func:`holder_view`: knots
        and mode indices on the host, amplitudes and harmonics on FEW's array module).

        Args:
            few_args: ``(m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Phi_phi0,
                Phi_theta0, Phi_r0)`` with FEW's (ecliptic) sky / spin angles.
            mode_selection (optional): explicit ``(l, m, k, n)`` list; otherwise the call's
                ``mode_selection_threshold``.
            **few_kwargs: forwarded to FEW (``inspiral_kwargs`` is ignored).

        Raises:
            WaveformDomainError: parameters outside FEW's domain of validity.
        """
        from few.utils.utility import get_viewing_angles

        from .domain import few_domain_guard

        m1, m2, a, p0, e0, x0, dist, qS, phiS, qK, phiK, Pp, Pt, Pr = few_args[:14]
        th, ph = get_viewing_angles(qS, phiS, qK, phiK)
        kw = {k: v for k, v in few_kwargs.items() if k != "inspiral_kwargs"}
        if mode_selection is not None:
            kw.pop("mode_selection_threshold", None)
            kw["mode_selection"] = [tuple(int(v) for v in md) for md in mode_selection]
        T = (self.t_hi - self.t_start + self.traj_pad) / YRSID_SI
        saved = dict(self.few_gen.inspiral_kwargs)
        # a template must not depend on the FEW calls made before it, alone or inside a batch
        _fresh_stepper(self.few_gen.inspiral_generator)
        try:
            with few_domain_guard():
                H = self.few_gen(m1, m2, a, p0, e0, x0, th, ph, dist=dist, Phi_phi0=Pp,
                                 Phi_theta0=Pt, Phi_r0=Pr, T=T, dt=self.data_dt,
                                 return_sparse_holder=True, include_minus_mkn=True, **kw)
        finally:
            self.few_gen.inspiral_kwargs.clear()
            self.few_gen.inspiral_kwargs.update(saved)
        return holder_view(H)

    def template_inputs(self, few_args, lam, beta, mode_selection=None, **few_kwargs):
        """FEW call + dense-kernel inputs of one template.

        The dense inputs are read from the integrator right after the FEW call (the next FEW
        call overwrites its trajectory), so the two steps are one method.

        Args:
            few_args: as :meth:`few_holder`.
            lam (float): sky longitude in the ORBITS' frame [rad] (RA for ``frame="icrs"``).
            beta (float): sky latitude in the orbits' frame [rad] (Dec for ``frame="icrs"``).

        Returns:
            tuple: ``(item, H)``: the template item ``(dense inputs, (psi, lam, beta))`` and the
            holder (:meth:`few_holder`). The item's amplitude arrays are on this response's
            array module, its knots, phase coefficients and mode list on the host
            (:func:`dense_inputs_from_holder`).
            ``psi`` is FEW's polarization angle of the (ecliptic) ``few_args``
            angles: with ICRS orbits and ``(lam, beta)`` the catalogue's own (RA, Dec) this is
            the mixed-frame recipe validated against mojito (the same as the dense
            ``EMRITDIWaveform`` path, without an ecliptic -> ICRS round trip of the sky).
        """
        from few.utils.utility import get_polarization_angle

        H = self.few_holder(few_args, mode_selection=mode_selection, **few_kwargs)
        integ = self.few_gen.inspiral_generator.inspiral_generator
        dense_in = dense_inputs_from_holder(H, integ, a=few_args[2], xI0=few_args[5], backend=self.backend)
        psi = get_polarization_angle(few_args[7], few_args[8], few_args[9], few_args[10])
        return (dense_in, (float(psi), float(lam), float(beta))), H

    def ends_before_window(self, H):
        """True when the inspiral ends before the window (minus the delay margin): no sample of
        the window sees it, the template is exactly zero and the response grid would be empty."""
        return float(np.asarray(H.t_arr)[-1]) < self.t_lo - self.t_start - self.DELAY_MARGIN

    # ------------------------------------------------------------------
    # Sparse response grid
    # ------------------------------------------------------------------
    def _orbit_span(self):
        """Absolute times ``(t_lo, t_hi)`` the orbit tables cover (spacecraft positions AND
        light travel times: the C++ response zeroes any time outside either)."""
        span = self._orbit_span_cache
        if span is None:
            args = getattr(self.orbits, "pycppdetector_args", None) if self.orbits is not None else None
            if args is None:
                span = (-np.inf, np.inf)
            else:
                sc_t0, sc_dt, sc_N, ltt_t0, ltt_dt, ltt_N = (float(v) for v in args[:6])
                span = (max(sc_t0, ltt_t0), min(sc_t0 + (sc_N - 1) * sc_dt, ltt_t0 + (ltt_N - 1) * ltt_dt))
            self._orbit_span_cache = span
        return span

    def sparse_grid(self, H):
        """Response times (FEW clock) of the holder ``H``: its integrator knots over the window
        (plus margins) and every ``sparse_dt`` at most in between, ending a delay margin inside
        the trajectory and inside the orbit tables."""
        lo = self.t_lo - self.t_start
        a = max(0.0, lo - (self.DELAY_MARGIN + 2.0 * self.sparse_dt))
        b = self.t_hi - self.t_start + self.traj_pad            # = the integration span
        o_lo, o_hi = self._orbit_span()
        a = max(a, o_lo - self.t_start + self.DELAY_MARGIN)
        b = min(b, o_hi - self.t_start - self.DELAY_MARGIN)
        return sparse_response_grid(H.t_arr, a, b, self.sparse_dt, self.DELAY_MARGIN)

    # ------------------------------------------------------------------
    # Response
    # ------------------------------------------------------------------
    def _dense_kernel(self, items, t_abs):
        """The TDDenseTDIonTheFly of ``items`` at the absolute times ``t_abs`` ``(n_temp, N)``;
        returns ``(dense, params, sub_mkn, t_knots_abs, coeffs)``."""
        from ...response.tdionfly import TDDenseTDIonTheFly
        from .emritdionfly import EMRITDIonFly

        xp = self.xp
        K = max(it[0][0].size for it in items)
        n_temp = len(items)
        t_k = np.empty((n_temp, K))
        C = np.zeros((n_temp, K - 1, 3, 8))
        n_k = np.zeros(n_temp, dtype=np.int32)
        offs = [0]
        for it in items:
            offs.append(offs[-1] + int(it[0][2].shape[0]))
        # the amplitude cubics, padded to the batch's K knots on the response's array module
        # (they are already there: template_inputs)
        are = xp.zeros((offs[-1], K - 1, 4))
        aim = xp.zeros((offs[-1], K - 1, 4))
        mkn, par, tk_abs, Cs = [], [], [], []
        for b, ((tk, Cb, mk, ar, ai), (psi, lam, beta)) in enumerate(items):
            nk = tk.size
            tk = self.t_start + tk                                 # FEW clock -> absolute (the response's clock)
            t_k[b, :nk], t_k[b, nk:] = tk, tk[-1]
            C[b, :nk - 1] = Cb
            n_k[b] = nk
            mkn.append(mk)
            are[offs[b]:offs[b + 1], :nk - 1] = xp.asarray(ar)
            aim[offs[b]:offs[b + 1], :nk - 1] = xp.asarray(ai)
            par.append((0.0, psi, lam, beta))
            tk_abs.append(tk)
            Cs.append(Cb)
        dense = TDDenseTDIonTheFly(
            t_abs, np.array(offs), np.concatenate(mkn),
            t_k, n_k, C, are, aim, amp_factor=EMRITDIonFly.AMP_FACTOR,
            tdi_config=self.tdi_config, orbits=self.orbits, force_backend=self.force_backend)
        return dense, np.array(par), np.concatenate(mkn), tk_abs, Cs

    def tracks(self, items, t_grid):
        """ONE dense-kernel call for ``items`` on the sparse grid(s) -> :class:`ExactPhaseTDIOutput`.

        A template's padded grid, and with it its splines, depends on the longest grid of the
        call: :meth:`tracks_by_grid_length` keeps every template on its own grid.

        Args:
            items (list): template items (:meth:`template_inputs`).
            t_grid: response times (FEW clock): one array shared by every template, or one
                array per template (:meth:`sparse_grid`; padded to a common length).

        Returns:
            ExactPhaseTDIOutput: ``eval_tracer(t_abs, subs)`` gives ``(amp, phase, f, fdot)``
            per (harmonic, channel) at absolute times; harmonics of template ``b`` are the
            rows ``sub_temp == b``.

        Raises:
            WaveformDomainError: fewer than :data:`MIN_RESPONSE_POINTS` grid points.
        """
        n_temp = len(items)
        if isinstance(t_grid, (list, tuple)):
            N = max(int(np.size(g)) for g in t_grid)
        else:
            N = int(np.size(t_grid))
        if N < MIN_RESPONSE_POINTS:
            from ...utils.exceptions import WaveformDomainError

            raise WaveformDomainError(
                f"EMRI sparse response grid of {N} point(s) (fewer than {MIN_RESPONSE_POINTS}): "
                "the trajectory is too short against the TDI delay margin for the response "
                "splines")
        if isinstance(t_grid, (list, tuple)):
            t_eval = np.stack([pad_grid(g, N) for g in t_grid])
        else:
            t_eval = np.tile(np.asarray(t_grid, dtype=float), (n_temp, 1))
        dense, par, mkn, tk_abs, Cs = self._dense_kernel(items, self.t_start + t_eval)
        # outside the trajectory the kernel holds the reference phase at the trajectory end (no jump)
        out = dense(par, return_spline=False)
        return ExactPhaseTDIOutput(out, tk_abs, Cs, mkn, dense.sub_temp_host)

    def tracks_by_grid_length(self, items, grids):
        """:meth:`tracks` once per length of response grid, every template on its own grid.

        The templates whose grids have the same number of points share one kernel call, so no
        grid is padded and a template's output does not depend on the other templates (on the
        CPU, bit for bit: the kernel and the splines work per template, and a call's padding
        of the knots is exact).

        Args:
            items (list): template items (:meth:`template_inputs`).
            grids (list): one response grid per item (FEW clock, :meth:`sparse_grid`).

        Returns:
            list: ``(members, out)`` per grid length, shortest first: ``members`` the
            positions in ``items`` of the group's templates (host ``int64``, increasing) and
            ``out`` their :class:`ExactPhaseTDIOutput`, whose template ``j`` is
            ``items[members[j]]``.

        Raises:
            ValueError: ``items`` and ``grids`` of different lengths.
            WaveformDomainError: a grid of fewer than :data:`MIN_RESPONSE_POINTS` points.
        """
        if len(items) != len(grids):
            raise ValueError("items and grids must have the same length")
        sizes = np.array([int(np.size(g)) for g in grids], dtype=np.int64)
        groups = []
        for n in np.unique(sizes):
            members = np.flatnonzero(sizes == n)
            groups.append((members, self.tracks([items[i] for i in members], [grids[i] for i in members])))
        return groups

    def td_channels(self, item, ts, sum_subs=False, stop_taper=0.0):
        """EXACT channel time series of one template at the absolute sample times ``ts``.

        The real part of the dense kernel's raw TDI channels: ``(num_sub, nch, ts.size)``, or
        ``(nch, ts.size)`` with ``sum_subs`` (summed inside the kernel). For the stretches an
        amplitude/phase track cannot represent (fast chirp, a signal that stops inside the
        window). ``stop_taper`` [s] > 0 tapers the source over that span of EMISSION time before
        the trajectory's end (``TDDenseTDIonTheFly.channels``). Evaluated in blocks of at most
        ``EMRI_DIRECT_TAIL_BLOCK_ELEMS`` (sub, channel, sample) entries (2e7).
        """
        xp = self.xp
        nch = self.tdi_config.nchannels
        S = 1 if sum_subs else int(item[0][2].shape[0])
        ts = xp.asarray(ts, dtype=float)
        out = xp.empty((S, nch, int(ts.size)))
        blk = max(1, int(float(os.environ.get("EMRI_DIRECT_TAIL_BLOCK_ELEMS", 2e7)) // (S * nch)))
        for b0 in range(0, int(ts.size), blk):
            tb = ts[b0:b0 + blk]
            dense, par = self._dense_kernel([item], tb[None, :])[:2]
            out[:, :, b0:b0 + tb.size] = xp.real(dense.channels(par, sum_subs=sum_subs, stop_taper=stop_taper))
        return out[0] if sum_subs else out


def _phase_powers(phi, u_max, xp):
    """``exp(-i q phi)`` for ``q = -u_max .. u_max`` (row ``q + u_max``), ``(2 u_max + 1, n)``.

    Powers by repeated multiplication (relative error about ``q eps``, below the ``|q phi| eps``
    rounding of the phase itself): one complex exponential per fundamental phase."""
    out = xp.empty((2 * u_max + 1, phi.size), dtype=xp.complex128)
    out[u_max] = 1.0
    if u_max:
        e1 = xp.exp(-1j * phi)
        out[u_max + 1] = e1
        for q in range(2, u_max + 1):
            out[u_max + q] = out[u_max + q - 1] * e1
        out[:u_max] = xp.conj(out[:u_max:-1])            # q < 0: conjugates, reversed
    return out


#: largest overshoot [s] of ``t_end`` past the trajectory's last knot in
#: :func:`polarizations_from_item` (float rounding of a sample time, far below a sample)
T_END_SLACK = 1e-6

#: Largest ``|m|``, ``|k|``, ``|n|`` of the compiled mode sum of a backend module built before it
#: exported its limit (power tables of 128 entries). A current module's limit is the backend's
#: ``emri_mode_sum_max_index`` (``EMRI_MODE_SUM_MAX_INDEX``, cutils/lat_emri_mode_sum.hh).
_UNEXPORTED_MAX_INDEX = 128

#: ``(backend, reason)`` of the kernel fallbacks :func:`polarizations_from_item` already logged.
_FALLBACKS_LOGGED = set()


def _log_fallback_once(backend_name, reason, message):
    """Log a fallback to the reference once per ``(backend_name, reason)`` and process."""
    if (backend_name, reason) in _FALLBACKS_LOGGED:
        return
    _FALLBACKS_LOGGED.add((backend_name, reason))
    logger.warning(
        "polarizations_from_item: %s; using the Python reference (logged once).", message
    )


def _polarization_weights(psi, amp_factor):
    """``(A_p, A_c)`` of :func:`polarizations_from_item`, complex: the kernel's at ``inc = 0``
    (lat_spline_tdi_waveform.cu) times ``amp_factor`` (``None``: ``EMRITDIonFly.AMP_FACTOR``)."""
    if amp_factor is None:
        from .emritdionfly import EMRITDIonFly

        amp_factor = EMRITDIonFly.AMP_FACTOR
    c2p, s2p = np.cos(2.0 * psi), np.sin(2.0 * psi)
    A_p = complex(-2.0 * c2p, 2.0 * s2p) * amp_factor
    A_c = complex(-2.0 * s2p, -2.0 * c2p) * amp_factor
    return A_p, A_c


def _signal_stop(t_last, t_end):
    """Last time with signal of :func:`polarizations_from_item`, ``t_end`` or the last knot
    ``t_last``.

    Raises:
        ValueError: ``t_end`` more than ``T_END_SLACK`` past ``t_last``.
    """
    stop = t_last if t_end is None else float(t_end)
    if not np.isfinite(stop) or stop > t_last + T_END_SLACK:
        raise ValueError(f"t_end {stop!r} is not finite or past the trajectory end {t_last!r}.")
    return stop


class KernelItem(tuple):
    """A template item in the compiled mode sum's layout, from :func:`kernel_item`.

    Unpacks as the item, ``((t_k, C, mkn, amp_re, amp_im), (psi, lam, beta))``, and carries as
    host values what :func:`polarizations_from_item` needs on the host: ``t_last``, the last
    knot [s, FEW clock], and ``max_index``, the largest ``|m|``, ``|k|``, ``|n|`` (0 without
    harmonics). With them a call reads none of the item's arrays back.
    """

    def __new__(cls, arrays, angles, t_last, max_index):
        new = super().__new__(cls, (tuple(arrays), angles))
        new.t_last = float(t_last)
        new.max_index = int(max_index)
        return new

    def __getnewargs__(self):
        return (*self, self.t_last, self.max_index)


def kernel_item(item, xp=np):
    """The template item with its arrays in the compiled mode sum's layout, on ``xp``.

    ``t_k``, the phase coefficients and the amplitudes as C-contiguous float64 arrays, ``mkn`` as
    C-contiguous int32. :func:`polarizations_from_item` hands these to the kernel without a
    conversion or a copy, and takes the last knot and the largest index from the
    :class:`KernelItem`'s host values, so a caller that evaluates one template in several calls
    converts the item, and on a GPU uploads it, once, and reads nothing back per call
    (``EMRISparseSTFTWaveform._fallback_channels``: one call per window). The reference accepts
    it too.

    Args:
        item: As :func:`polarizations_from_item`.
        xp: Array module of the kernel's backend (numpy or cupy).

    Returns:
        :class:`KernelItem`: the item, ``((t_k, C, mkn, amp_re, amp_im), (psi, lam, beta))``.
    """
    (t_k, C, mkn, amp_re, amp_im), angles = item

    def to(a, dtype=xp.float64):
        return xp.ascontiguousarray(xp.asarray(a, dtype=dtype))

    # host values from the item as given (production's knots and mode list are host arrays)
    t_last = np.asarray(_host(t_k[-1:]), dtype=float)[-1]
    mkn_host = np.asarray(_host(mkn))
    max_index = int(np.abs(mkn_host).max()) if mkn_host.size else 0
    arrays = (to(t_k), to(C), to(mkn, xp.int32), to(amp_re), to(amp_im))
    return KernelItem(arrays, angles, t_last, max_index)


def polarizations_from_item(
    item,
    t_few,
    *,
    t_end=None,
    amp_factor=None,
    xp=np,
    chunk=4096,
    implementation="kernel",
    backend=None,
):
    """``(h_plus, h_cross)`` of a template item at FEW-clock times, as production's ``wave_gen``.

    Sums the item's harmonics (the FEW holder's modes, -m partners included) at every sample,
    the way FEW's dense mode sum does, and projects them as :class:`EMRITDIWaveform.wave_gen`
    does (``h_+ = Re h``, ``h_x = -Im h`` of FEW's SSB-frame output). Matches it to about 1e-11
    relative on the same trajectory.

    Mapping: ``TDDenseTDIWaveform`` (lat_spline_tdi_waveform.cu) adds per link
    ``Re[G (Z(t_em) - Z(t_rec))]`` with ``G = sign pre (xi_p A_p + xi_c A_c)``,
    ``Z = amp_factor sum_s c_s exp(-i mkn_s . Phi)`` and, at the item's ``inc = 0``,
    ``A_p = -2 e^{-2 i psi}``, ``A_c = -2 i e^{-2 i psi}``; ``pyResponseTDI`` adds
    ``pre (xi_p dh_+ + xi_x dh_x)`` with the same ``k, u, v``. So ``h_+ = Re(A_p Z)`` and
    ``h_x = Re(A_c Z)``; with ``amp_factor = 1/2`` this is FEW's ``e^{-2 i psi} (-sum_s c_s
    e^{-i Phi_s})`` read as ``h_+ = Re``, ``h_x = -Im``.

    Evaluation follows ``TDDenseTDIWaveform::phases`` / ``strain_term``: DOPR853 dense output of
    the fundamental phases, monomial cubics of the complex amplitudes in ``t - t_k[g]``;
    ``exp(-i mkn . Phi)`` is a product of powers of one complex exponential per fundamental
    phase. ``implementation`` chooses who evaluates it; the two agree to 1e-12 of the largest
    value:

    * ``"kernel"``: ONE call of the compiled mode sum (cutils/lat_emri_mode_sum.{hh,cu}),
      parallel over the samples, on ``backend``. The reference runs instead when a harmonic
      index exceeds the backend's ``emri_mode_sum_max_index`` (a warning per call), when the
      backend module was built without the kernel, or when ``backend`` is ``None`` and the
      backend of ``xp`` is not available (cupy without a lisatools CUDA plugin); these two are
      logged once per backend and reason per process.
    * ``"reference"``: :func:`polarizations_from_item_reference`, in Python.

    Args:
        item: ``((t_k, C, mkn, amp_re, amp_im), (psi, lam, beta))`` from
            :meth:`EMRISparseResponse.template_inputs`, shapes ``(K,)``, ``(K - 1, 3, 8)``,
            ``(S, 3)``, ``(S, K - 1, 4)``, ``(S, K - 1, 4)``; or its :func:`kernel_item`.
        t_few: Sample times [s] since ``waveform_t0`` (FEW's clock), any shape and order.
        t_end (float, optional): Last time with signal [s, FEW clock]; ``None``: ``t_k[-1]``.
            The holder's trajectory runs past the data window, so production's last summed
            sample is passed here (``EMRISparseSTFTWaveform`` does). It may lie up to
            ``T_END_SLACK`` past ``t_k[-1]`` (FEW's sample count ``int(t_end / dt) + 1`` can round
            up onto a sample an ulp past the trajectory end, which FEW's sum still evaluates):
            such samples are evaluated on the last knot segment.
        amp_factor (float, optional): The kernel's amplitude factor;
            default ``EMRITDIonFly.AMP_FACTOR``.
        xp: Array module (numpy or cupy).
        chunk (int): Samples per block of the reference (temporaries of about ``64 S chunk``
            bytes).
        implementation (str): ``"kernel"`` (default) or ``"reference"``.
        backend (optional): The lisatools backend of the kernel, an object or a name for
            ``lisatools.get_backend`` (which raises if it is not available); its array module
            must be ``xp``. ``None``: from ``xp``, numpy ``"cpu"``, cupy ``"cuda"`` (the first
            CUDA backend available).

    Returns:
        tuple: ``(h_plus, h_cross)``, real, shaped like ``t_few``, zero outside
        ``[t_k[0], t_end]``.

    Raises:
        ValueError: ``t_end`` not finite or more than ``T_END_SLACK`` past the trajectory; an
            unknown ``implementation``; with ``"kernel"``, an item whose arrays do not have the
            shapes above; a ``backend`` whose array module is not ``xp``.
    """
    if implementation not in ("kernel", "reference"):
        raise ValueError(f"implementation must be 'kernel' or 'reference', not {implementation!r}.")
    kwargs = dict(t_end=t_end, amp_factor=amp_factor, xp=xp, chunk=chunk)
    if implementation == "reference":
        return polarizations_from_item_reference(item, t_few, **kwargs)
    from gpubackendtools.gpubackendtools import BackendAccessException

    from ... import get_backend

    def host(v):
        return v.get() if hasattr(v, "get") else np.asarray(v)

    (t_k, C, mkn, amp_re, amp_im), (psi, _lam, _beta) = item
    # the arrays go to the kernel as they are; the host needs only the last knot and, below,
    # the largest index: a KernelItem carries both, a plain item has them read back
    carried = isinstance(item, KernelItem)
    t_last = item.t_last if carried else np.asarray(host(t_k[-1:]), dtype=float)[-1]
    stop = _signal_stop(t_last, t_end)
    K, S = t_k.shape[0], mkn.shape[0]
    layout = (tuple(C.shape), tuple(mkn.shape), tuple(amp_re.shape), tuple(amp_im.shape))
    if layout != ((K - 1, 3, 8), (S, 3), (S, K - 1, 4), (S, K - 1, 4)):
        raise ValueError(
            f"item layout: C, mkn, amp_re, amp_im have shapes {layout}, not (K - 1, 3, 8), "
            f"(S, 3), (S, K - 1, 4), (S, K - 1, 4) with K = {K}, S = {S}."
        )
    if backend is None:
        name = "cpu" if xp is np else "cuda"
        try:
            backend = get_backend(name)
        except BackendAccessException:
            _log_fallback_once(name, "unavailable", f"no lisatools {name!r} backend is available")
            return polarizations_from_item_reference(item, t_few, **kwargs)
    elif isinstance(backend, str):
        backend = get_backend(backend)
    if backend.xp is not xp:
        raise ValueError(
            f"the {backend.name} backend works on {backend.xp.__name__} arrays, not "
            f"{xp.__name__}."
        )
    mode_sum = getattr(backend, "emri_mode_sum", None)
    if mode_sum is None:
        why = f"the {backend.name} backend module has no emri_mode_sum (rebuild it)"
        _log_fallback_once(backend.name, "no kernel", why)
        return polarizations_from_item_reference(item, t_few, **kwargs)
    limit = getattr(backend, "emri_mode_sum_max_index", None)
    limit = _UNEXPORTED_MAX_INDEX if limit is None else int(limit)
    if carried:
        largest = item.max_index
    else:
        largest = int(abs(mkn).max()) if mkn.size else 0
    if largest > limit:
        logger.warning(
            "polarizations_from_item: a harmonic index %d exceeds the limit %d of the "
            "%s kernel; using the Python reference.",
            largest,
            limit,
            backend.name,
        )
        return polarizations_from_item_reference(item, t_few, **kwargs)
    A_p, A_c = _polarization_weights(psi, amp_factor)

    def flat(a, dtype=xp.float64):
        return xp.ascontiguousarray(xp.asarray(a, dtype=dtype)).reshape(-1)

    t = xp.asarray(t_few, dtype=xp.float64)
    shape = t.shape
    t = flat(t)
    hp = xp.empty(t.size, dtype=xp.float64)
    hc = xp.empty(t.size, dtype=xp.float64)
    if t.size:
        arrays = (flat(t_k), flat(C), flat(mkn, xp.int32), flat(amp_re), flat(amp_im))
        weights = (A_p.real, A_p.imag, A_c.real, A_c.imag)
        mode_sum(hp, hc, t, float(stop), *arrays, *weights)
    return hp.reshape(shape), hc.reshape(shape)


def polarizations_from_item_reference(
    item, t_few, *, t_end=None, amp_factor=None, xp=np, chunk=4096
):
    """The Python implementation of :func:`polarizations_from_item`, kept as its reference.

    Same arguments, values and errors. The samples are sorted and evaluated one knot segment at
    a time, ``chunk`` samples per block (temporaries of about ``64 S chunk`` bytes).
    """

    def host(v):
        return v.get() if hasattr(v, "get") else np.asarray(v)

    (t_k, C, mkn, amp_re, amp_im), (psi, _lam, _beta) = item
    t_k = np.asarray(host(t_k), dtype=float)
    mkn = np.asarray(host(mkn), dtype=np.int64)                          # (S, 3)
    C = xp.asarray(C, dtype=xp.float64)                                  # (K - 1, 3, 8)
    are = xp.ascontiguousarray(xp.transpose(xp.asarray(amp_re, dtype=xp.float64), (1, 0, 2)))
    aim = xp.ascontiguousarray(xp.transpose(xp.asarray(amp_im, dtype=xp.float64), (1, 0, 2)))
    # power-table rows of every harmonic, for each fundamental phase some harmonic uses
    cols = [(j, int(np.abs(mkn[:, j]).max())) for j in range(3) if np.any(mkn[:, j])]
    rows = [xp.asarray(mkn[:, j] + u_max) for j, u_max in cols]
    A_p, A_c = _polarization_weights(psi, amp_factor)

    t = xp.asarray(t_few, dtype=xp.float64)
    shape = t.shape
    t = t.reshape(-1)
    order = xp.argsort(t)
    ts = t[order]
    # samples of knot segment g: t_k[g] <= t < t_k[g + 1]; the last one also takes its end
    stop = _signal_stop(t_k[-1], t_end)
    bounds = host(xp.searchsorted(ts, xp.asarray(t_k), side="left")).astype(np.int64)
    bounds[-1] = int(host(xp.searchsorted(ts, xp.asarray([stop]), side="right"))[0])
    bounds = np.minimum(bounds, bounds[-1])                              # nothing after stop
    hp = xp.zeros(t.size, dtype=xp.float64)
    hc = xp.zeros(t.size, dtype=xp.float64)
    for g in range(t_k.size - 1):
        if bounds[g] >= bounds[g + 1]:
            continue
        t_g, h_g = t_k[g], t_k[g + 1] - t_k[g]
        c = C[g][:, :, None]                                             # (3, 8, 1)
        for lo in range(int(bounds[g]), int(bounds[g + 1]), chunk):
            hi = min(lo + chunk, int(bounds[g + 1]))
            dx = ts[lo:hi] - t_g
            # fundamental phases (3, n): DOPR853 dense output (TDDenseTDIWaveform::phases)
            s = dx / h_g
            s1 = 1.0 - s
            Phi = c[:, 0] + s * (c[:, 1] + s1 * (c[:, 2] + s * (c[:, 3] + s1 * (
                c[:, 4] + s * (c[:, 5] + s1 * (c[:, 6] + s * c[:, 7]))))))
            E = None                                                     # exp(-i mkn . Phi), (S, n)
            for (j, u_max), r in zip(cols, rows):
                tab = _phase_powers(Phi[j], u_max, xp)[r]
                E = tab if E is None else E * tab
            if E is None:
                E = xp.ones((are.shape[1], hi - lo), dtype=xp.complex128)
            # complex amplitudes c_s(t), (S, n) (TDDenseTDIWaveform::strain_term)
            V = xp.stack([xp.ones_like(dx), dx, dx * dx, dx * dx * dx])
            amp = are[g] @ V + 1j * (aim[g] @ V)
            Z = xp.einsum("sn,sn->n", amp, E)                            # sum_s c_s e^{-i phase_s}
            idx = order[lo:hi]
            hp[idx] = A_p.real * Z.real - A_p.imag * Z.imag              # Re(A_p Z)
            hc[idx] = A_c.real * Z.real - A_c.imag * Z.imag              # Re(A_c Z)
    return hp.reshape(shape), hc.reshape(shape)


class EMRITrackSource:
    """A batch of EMRI templates as a :class:`lisatools.stft_tracks.SparseTrackSource`.

    The components are the harmonics (-m partners included) of every template; a row is a
    template. This is the only EMRI-specific piece between the sparse response and a
    track-accumulated template of any domain (``lisatools.stft_tracks``).

    Args:
        response (EMRISparseResponse): The sparse response.
        items (list): Template items (:meth:`EMRISparseResponse.template_inputs`).
        holders (list): Their host holders, in the same order.
        stop_taper (float, optional): Emission-time taper [s] before the end of a trajectory,
            applied to the exact time series of the dense kernel (:meth:`td_channels` without
            ``channels_fn``). Default 120.
        channels_fn (callable, optional): ``channels_fn(row, t) -> (nch, len(t))``, the exact
            channels of template ``row`` at the absolute times ``t``, used by
            :meth:`td_channels` instead of the dense kernel (``EMRISparseSTFTWaveform`` passes
            the production sum-then-respond path).
        detector_start (float, optional): First valid detector sample [s] after the
            production response buffer. Earlier channels are zero, and a segment crossing
            the edge must use its selected time-domain response. A supplied
            ``channels_fn`` implements its own buffer, as pyResponse does.

    A template whose inspiral ends before the window has no component and an empty signal
    span (its row stays zero). One whose trajectory is too short for the response splines has
    no component either, and its row is evaluated from the exact time series.

    The response of the other templates runs once per length of response grid, each template
    on its own grid (:meth:`EMRISparseResponse.tracks_by_grid_length`), so a row's tracks do not
    depend on the other rows of the batch or on their order. The components are in row order,
    a row's harmonics in their order.
    """

    def __init__(self, response, items, holders, stop_taper=120.0, channels_fn=None,
                 detector_start=None):
        if len(items) != len(holders):
            raise ValueError("items and holders must have the same length")
        self.response = response
        self.items = list(items)
        self.stop_taper = float(stop_taper)
        self.channels_fn = channels_fn
        self.detector_start = detector_start
        self.num_rows = len(self.items)
        xp = response.xp
        t0 = response.t_start
        sig_lo = np.full(self.num_rows, np.inf)
        sig_hi = np.full(self.num_rows, -np.inf)
        tracked, grids = [], []
        for b, H in enumerate(holders):
            if response.ends_before_window(H):
                continue
            t_arr = np.asarray(H.t_arr, dtype=float)
            # the kernel zeroes a channel whose delayed times leave the trajectory
            sig_lo[b], sig_hi[b] = t0 + t_arr[0], t0 + t_arr[-1] + response.DELAY_MARGIN
            g = response.sparse_grid(H)
            if np.size(g) >= MIN_RESPONSE_POINTS:
                tracked.append(b)
                grids.append(g)
        self._signal_span = (sig_lo, sig_hi)
        self._tracked = np.array(tracked, dtype=np.int64)
        self._outs = []
        if tracked:
            groups = response.tracks_by_grid_length([self.items[b] for b in tracked], grids)
            # every harmonic of every group: its group, its row in the group's output and its
            # template (a position in ``tracked``), then sorted by template
            group, sub, temp = [], [], []
            for group_index, (members, out) in enumerate(groups):
                local = np.asarray(out._temp, dtype=np.int64)
                group.append(np.full(local.size, group_index, dtype=np.int64))
                sub.append(np.arange(local.size, dtype=np.int64))
                temp.append(np.asarray(members, dtype=np.int64)[local])
                self._outs.append(out)
            temp = np.concatenate(temp)
            order = np.argsort(temp, kind="stable")
            self._group = np.concatenate(group)[order]
            self._sub = np.concatenate(sub)[order]
            temp = temp[order]
            self.component_row = self._tracked[temp]
            # a harmonic's track spans its template's response grid: the ends of the host grid,
            # shifted as the response shifts them. The output's own times are on the
            # response's device and are not read back for this.
            g_lo = np.array([t0 + np.min(g) for g in grids])
            g_hi = np.array([t0 + np.max(g) for g in grids])
            self._track_span = (g_lo[temp], g_hi[temp])
            self._temp = temp
        else:
            self._group = self._sub = np.zeros(0, dtype=np.int64)
            self.component_row = np.zeros(0, dtype=np.int64)
            self._track_span = (np.zeros(0), np.zeros(0))
            self._temp = np.zeros(0, dtype=np.int64)
        self.xp = xp

    def track_span(self):
        lo, hi = self._track_span
        return (np.maximum(lo, self.detector_start), hi) if self.detector_start is not None else (lo, hi)

    def signal_span(self):
        lo, hi = self._signal_span
        return (np.maximum(lo, self.detector_start), hi) if self.detector_start is not None else (lo, hi)

    def eval_tracks(self, t_anchor, *, with_amp_derivative=False):
        """``(amp, phase, f, fdot)``, each ``(num harmonics, nch, NT)``; anchors outside a
        template's response grid are evaluated at its nearest end (ignored by the caller). Each
        template from the output of its group. Optionally append signed d(amp)/dt."""
        xp = self.xp
        t = xp.asarray(t_anchor, dtype=float)
        nch = self.response.tdi_config.nchannels
        outs = [xp.zeros((self._temp.size, nch, int(t.size))) for _ in range(5 if with_amp_derivative else 4)]
        lo, hi = self._track_span
        for b in np.unique(self._temp):
            comps = np.flatnonzero(self._temp == b)
            out = self._outs[int(self._group[comps[0]])]
            vals = out.eval_tracer(xp.clip(t, float(lo[comps[0]]), float(hi[comps[0]])), self._sub[comps],
                                   with_amp_derivative=with_amp_derivative)
            for o, v in zip(outs, vals):
                o[xp.asarray(comps)] = v
        return tuple(outs)

    def eval_envelope(self, t):
        """``(amp, residual, carrier)``: ``(C, nch, M)``, ``(C, nch, M)`` and ``(C, M)`` at the
        times ``t``. Channel ``X`` of component ``c`` is ``amp cos(carrier + residual)``: the
        signed amplitude and residual phase of the response splines, the exact carrier.

        Times are clipped to each template's track span, as in :meth:`eval_tracks` (the
        output classes raise outside their grid); each template from the output of its group.
        """
        xp = self.xp
        t = xp.asarray(t, dtype=float)
        nch = self.response.tdi_config.nchannels
        num = self._temp.size
        outs = (xp.zeros((num, nch, t.size)), xp.zeros((num, nch, t.size)), xp.zeros((num, t.size)))
        lo, hi = self._track_span
        for b in np.unique(self._temp):
            comps = np.flatnonzero(self._temp == b)
            out = self._outs[int(self._group[comps[0]])]
            t_b = xp.clip(t, float(lo[comps[0]]), float(hi[comps[0]]))
            for o, v in zip(outs, out.eval_spline_vals(t_b, self._sub[comps])):
                o[xp.asarray(comps)] = v
        return outs

    def native_eval_envelope(self, t, *, kernel):
        """Exact response amplitude, residual and carrier in component order, per grid length.

        Clip each query to its own response grid first, then hold the fundamental
        phases at their own trajectory ends. Mode identities and acceptance stay
        with the caller. The plan is local to this proposal's immutable tracks.
        """
        if any(not isinstance(out, ExactPhaseTDIOutput) for out in self._outs):
            return self.eval_envelope(t)
        xp = self.xp
        times = xp.ascontiguousarray(t, dtype=xp.float64)
        if times.ndim != 1:
            raise ValueError("EMRI node times must be one-dimensional")
        if not hasattr(self, "_native_node_plan"):
            plans = []
            for g, out in enumerate(self._outs):
                dest = np.flatnonzero(self._group == g)
                src = self._sub[dest]
                identity = np.array_equal(src, np.arange(out.num_sub))
                plans.append((out._node_kernel_inputs(), out.num_sub,
                              xp.asarray(dest), None if identity else xp.asarray(src)))
            self._native_node_plan = plans
        nch = self.response.tdi_config.nchannels
        fields = 2*nch + 1
        result = xp.empty((self._temp.size, fields, times.size), dtype=xp.float64)
        for args, count, dest, src in self._native_node_plan:
            direct = count == self._temp.size and src is None
            part = result if direct else xp.empty((count, fields, times.size), dtype=xp.float64)
            kernel(part, times, *args)
            if not direct:
                result[dest] = part if src is None else part[src]
        return result[:, :nch], result[:, nch:2*nch], result[:, -1]

    @property
    def component_mkn(self):
        """``(C, 3)`` host int64: the ``(m, k, n)`` of every component, in component order."""
        mkn = np.zeros((self._group.size, 3), dtype=np.int64)
        for g, out in enumerate(self._outs):
            mine = self._group == g
            mkn[mine] = np.rint(out._mkn_host[self._sub[mine]])
        return mkn

    def td_channels(self, row, t):
        """Exact summed channels ``(nch, len(t))`` of template ``row``: from ``channels_fn`` when
        given, else from the dense kernel, tapered at the trajectory's end."""
        if self.channels_fn is not None:
            return self.channels_fn(int(row), t)
        channels = self.response.td_channels(self.items[int(row)], t, sum_subs=True,
                                             stop_taper=self.stop_taper)
        if self.detector_start is not None:
            channels = self.xp.where(self.xp.asarray(t) >= self.detector_start, channels, 0.0)
        return channels

