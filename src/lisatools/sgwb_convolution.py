"""Window-convolved isotropic SGWB with the full finite-arm response, for
:class:`~lisatools.sensitivity.XYZSensitivityBackend` (``sgwb_kwargs=...``).

The SGWB covariance on the backend grid, with the filters and the decimation aliases
exactly as the instrument and galaxy terms of ``PSD.cu`` (``noise_normalization`` on the
direct and alias grids, two-sided value ``conj`` for a negative alias frequency), is::

    C_k(f, t) = sum_j E^j_k(f, t) S_h(f_j),    E^j_k = norm_j(f) R_k(|f_j(f)|, t)

with ``j = 0`` the direct term (``f_0 = f``), ``j = 1..n_alias`` the alias terms, ``R_k``
the response kernel of :class:`~lisatools.sgwb_response.IsotropicSGWBResponse` and ``S_h``
the spectrum of each polarization (a :mod:`lisatools.stochastic` template). Unlike the
galaxy (``R_k(t) G(f)``, one row per walker), ``E`` does not separate in ``f`` and ``t``:
the arm breathing moves the TDI zeros. It is however of low rank in time. Normalised per
``(j, f)`` by ``s_j(f) = max_{t, diagonal} |E^j|`` and decomposed once,

    E^j_c(f, t) = s_j(f) sum_{r < rank} U_{r j c}(f) V_r(t)   (c: 9 real rows, see below)

with the rank chosen so that the measured maximum error is ``<= rank_tol * s_j(f)``
(default ``1e-10``). The window convolution along ``f`` is linear, so per walker::

    conv(C_c)(f, t) = sum_r V_r(t) conv_f( sum_j s_j U_{r j c} S_h(f_j) )

i.e. ``9 rank`` real rows per walker, convolved as the legacy ``_convolve_matrix_components``
(same edge padding and f[0] guard): the real parts, whose two-sided extension is even, on
the galaxy's short circle with the truncated kernel; the imaginary parts of the cross terms,
whose Hermitian extension is odd, on the full length-``N`` circle with the DC / Nyquist
corrections of the legacy path (``N`` is one segment for STFT). Then one GEMM gives the convolved covariance on the full ``(t, f)`` grid, which the fused
likelihood kernel adds to the instrument bases and the galaxy (``extra_cov``,
``cutils/ExtraCovariance.hh``). Rows ``c``: ``00, 11, 22, Re 01, Im 01, Re 02, Im 02, Re 12,
Im 12``.

The decomposition, the plan and the convolution are walker-independent and cached on the
backend (``_wconv_sgwb_setup``, shared by walker copies). FD backends (one time) are rank 1
with the response averaged over the orbit epochs.
"""

from __future__ import annotations

import numpy as np

from . import convolution_helpers as ch
from .sgwb_response import IsotropicSGWBResponse
from .stochastic import check_stochastic

#: order of the 9 real rows per (psd, time) of the convolved SGWB covariance
SGWB_ROWS = ("00", "11", "22", "01r", "01i", "02r", "02i", "12r", "12i")
_IMAG_ROWS = (4, 6, 8)
_REAL_ROWS = (0, 1, 2, 3, 5, 7)

_SGWB_RANK_TOL = 1e-10
_SGWB_ROW_BATCH = 256  # rows per FFT batch (fixed: one cuFFT plan)
_SGWB_PSD_BATCH = 4  # walkers whose full (t, f) convolved covariance is held at once
_SGWB_IMAG_BYTES = 1 << 28  # scratch budget of one full-circle batch of imaginary rows


def _host(x):
    get = getattr(x, "get", None)
    return np.asarray(get() if get is not None else x)


def _nine_rows(R, xp):
    """``(3, 3, NT, NF)`` complex kernel -> ``(9, NT, NF)`` real rows in :data:`SGWB_ROWS` order."""
    return xp.stack([R[0, 0].real, R[1, 1].real, R[2, 2].real,
                     R[0, 1].real, R[0, 1].imag, R[0, 2].real, R[0, 2].imag, R[1, 2].real, R[1, 2].imag])


def _low_rank(A, tol, xp):
    """Truncated SVD of ``A`` ``(m, NT)`` (m >> NT): ``(U * s, V)`` with ``U * s`` ``(m, r)`` and ``V``
    ``(NT, r)``, ``r`` the smallest rank with ``max|A - U s V^T| <= tol`` (bisection on the measured error)."""
    NT = A.shape[1]
    if NT == 1:
        return A.copy(), xp.ones((1, 1)), 0.0
    Q, Rq = xp.linalg.qr(A, mode="reduced")
    u, s, vt = xp.linalg.svd(Rq)
    Us = Q @ (u * s[None])  # (m, NT), columns ordered by singular value

    def err(r):
        return float(xp.max(xp.abs(Us[:, r:] @ vt[r:])))

    lo, hi = 1, NT
    if err(NT - 1) > tol:  # full rank needed
        lo = NT
    while lo < hi:
        mid = (lo + hi) // 2
        if err(mid) <= tol:
            hi = mid
        else:
            lo = mid + 1
    r = lo
    return xp.ascontiguousarray(Us[:, :r]), xp.ascontiguousarray(vt[:r].T), (err(r) if r < NT else 0.0)


def get_sgwb_setup(backend):
    """Walker-independent data of the convolved SGWB (cached on ``backend._wconv_sgwb_setup``).

    ``backend.sgwb_kwargs`` keys: ``stochastic_fn`` (template class or name, required),
    ``stochastic_kwargs`` (keyword arguments of the template, e.g. ``dict(fref=1e-3)`` for
    :class:`~lisatools.stochastic.PowerLawSGWB`), ``rank_tol`` (default ``1e-10``), ``row_batch``, ``psd_batch``, and any
    :class:`IsotropicSGWBResponse` keyword (``n_theta``, ``n_phi``, ``time_step``, ``fd_times``,
    ``n_fd_epochs``, ``f_chunk``).

    Returned dict: ``fn`` (template), ``freqs_host`` ``(n_terms, NF)`` (|f_j|, host),
    ``U`` ``(rank, n_terms, 9, NF)`` (scaled back by ``s_j``), ``V`` ``(NT, rank)``, ``rank``,
    ``rank_err`` (max error relative to ``s_j``), ``guard``, ``plan`` / ``lo`` / ``ksum`` (window
    convolution, as the galaxy), ``row_batch``, ``psd_batch``, ``num_times``.
    """
    st = getattr(backend, "_wconv_sgwb_setup", None)
    if st is not None:
        return st
    cfg = dict(backend.sgwb_kwargs)
    xp = backend.xp
    fn = check_stochastic(cfg.pop("stochastic_fn"))
    fn_kwargs = dict(cfg.pop("stochastic_kwargs", None) or {})
    rank_tol = float(cfg.pop("rank_tol", _SGWB_RANK_TOL))
    row_batch = int(cfg.pop("row_batch", _SGWB_ROW_BATCH))
    psd_batch = int(cfg.pop("psd_batch", _SGWB_PSD_BATCH))
    resp = IsotropicSGWBResponse(backend.orbits, tdi_generation=int(backend.tdi_generation), **cfg)

    NF, NT, n_alias = int(backend.num_freqs), int(backend.num_times), int(backend.n_alias)
    n_terms = 1 + n_alias
    f = xp.asarray(backend.f_arr, dtype=xp.float64)
    signed = [f] + ([xp.asarray(backend._alias_freqs_flat).reshape(n_alias, NF)[a] for a in range(n_alias)]
                    if n_alias else [])
    fj = xp.stack([xp.abs(s) for s in signed])  # (n_terms, NF)
    norm = xp.asarray(backend.noise_normalization, dtype=xp.float64)[: n_terms * NF].reshape(n_terms, NF)

    # kernel R on all |f_j| at once: (3, 3, NT, n_terms * NF)
    if NT > 1:
        R = resp.compute(fj.ravel(), _host(backend.t_arr), xp=xp)
    else:
        R = resp.covariance_kernel_fd(fj.ravel(), xp=xp)[:, :, None]
    E = _nine_rows(R, xp).reshape(9, NT, n_terms, NF)
    del R
    E = E * norm[None, None]
    for a in range(n_alias):  # negative alias frequency: two-sided value conj(S(|f_a|))
        neg = signed[1 + a] < 0
        E[[4, 6, 8], :, 1 + a] = xp.where(neg[None, None], -E[[4, 6, 8], :, 1 + a], E[[4, 6, 8], :, 1 + a])
    E = E.transpose(2, 0, 3, 1)  # (n_terms, 9, NF, NT)
    scale = xp.max(xp.abs(E[:, :3]), axis=(1, 3))  # (n_terms, NF)
    scale = xp.where(scale > 0, scale, 1.0)
    A = (E / scale[:, None, :, None]).reshape(-1, NT)
    del E
    Us, V, rank_err = _low_rank(A, rank_tol, xp)
    del A
    rank = Us.shape[1]
    U = Us.T.reshape(rank, n_terms, 9, NF) * scale[None, :, None, :]

    # window convolution plan: the galaxy's short circle on the full band
    kern = backend.window_kernel
    N = int(kern.shape[0])
    sl = backend.active_slice
    lo = sl.start or 0
    K = ch.window_kernel_halfwidth(backend, ch._GAL_KERNEL_TOL)
    plan = ch._gal_plan(backend, NF, K, lo, NF, N)
    hi = lo + NF
    kdc = backend._window_kernel_dc[lo:hi]
    knyq = None if backend._window_kernel_nyq is None else backend._window_kernel_nyq[lo:hi]
    # legacy f[0] guard: fires whenever the total covariance is non-finite at f_arr[0]
    # (f = 0: the instrument and S_h are NaN there), i.e. for f_arr[0] == 0
    guard = bool(float(f[0]) == 0.0)
    st = dict(
        fn=fn, fn_kwargs=fn_kwargs, freqs_host=_host(fj), U=xp.ascontiguousarray(U), V=V, rank=rank, rank_err=rank_err,
        rank_tol=rank_tol, guard=guard, plan=plan, lo=lo, K=K, N=N, kdc=kdc, knyq=knyq,
        imag_batch=max(1, min(row_batch, _SGWB_IMAG_BYTES // (16 * (N // 2 + 1)))),
        ksum=float(_host(backend._window_kernel_fft_real[:1])[0]),
        row_batch=row_batch, psd_batch=psd_batch, num_times=NT, n_terms=n_terms,
    )
    backend._wconv_sgwb_setup = st
    return st


def sgwb_spectra(st, params, xp):
    """``(num_psds, n_terms, NF)`` spectra ``S_h(|f_j|)`` (templates are numpy-only: host).

    A template may define ``get_Sh_batch(f, params, **kwargs)`` (``f`` 1-D, ``params`` ``(num_psds, ndim)``,
    returns ``(num_psds, len(f))``) to evaluate all walkers in one call; otherwise ``get_Sh`` is called per walker."""
    params = np.atleast_2d(_host(params).astype(np.float64))
    f = st["freqs_host"]
    fn = st["fn"]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if hasattr(fn, "get_Sh_batch"):
            S = np.asarray(fn.get_Sh_batch(f.ravel(), params, **st["fn_kwargs"])).reshape((len(params),) + f.shape)
        else:
            S = np.stack([fn.get_Sh(f.ravel(), *p, **st["fn_kwargs"]).reshape(f.shape) for p in params])
    return xp.asarray(S)


def sgwb_convolved_rows(backend, params, st=None):
    """Window-convolved low-rank rows ``(num_psds, rank, 9, NF)`` for SGWB parameters
    ``params`` ``(num_psds, ndim)`` (the template's arguments)."""
    xp = backend.xp
    st = get_sgwb_setup(backend) if st is None else st
    S = sgwb_spectra(st, params, xp)  # (P, n_terms, NF)
    rows = xp.einsum("rjcf,pjf->prcf", st["U"], S)  # (P, rank, 9, NF)
    P, rank, _, NF = rows.shape
    if st["guard"]:
        rows[..., 0] = rows[..., 1]
    out = xp.empty((P, rank, 9, NF), dtype=xp.float64)
    re = rows[:, :, list(_REAL_ROWS)].reshape(-1, NF)
    out[:, :, list(_REAL_ROWS)] = _convolve_real(backend, st, re).reshape(P, rank, len(_REAL_ROWS), NF)
    im = rows[:, :, list(_IMAG_ROWS)].reshape(-1, NF)
    out[:, :, list(_IMAG_ROWS)] = _convolve_imag(backend, st, im).reshape(P, rank, len(_IMAG_ROWS), NF)
    return out


def _convolve_real(backend, st, rows):
    """Rows with an even two-sided extension (diagonal, real parts): the galaxy's short circle."""
    xp = backend.xp
    plan, B = st["plan"], st["row_batch"]
    n, NF = rows.shape
    out = xp.empty((n, plan["n_gal"]), dtype=xp.float64)
    one = xp.zeros((B, plan["M"] // 2 + 1), dtype=xp.complex128)
    buf = xp.empty((B, NF), dtype=xp.float64)
    for s in range(0, n, B):
        m = min(B, n - s)
        buf[:m] = rows[s : s + m]
        if m < B:
            buf[m:] = rows[s + m - 1]  # pad with a real row: one cuFFT plan for all calls
        out[s : s + m] = ch._gal_convolve(backend, st, plan, buf, one)[:m]
    return out


def _convolve_imag(backend, st, rows):
    """Imaginary parts of the cross terms (odd Hermitian extension), exactly as the legacy
    ``_convolve_matrix_components`` does with a purely imaginary entry: edge padding, full
    length-``N`` circle, ``irfft`` drops Im at DC / Nyquist, which are added back through the
    DC / Nyquist kernel columns."""
    xp = backend.xp
    N, lo, B = st["N"], st["lo"], st["imag_batch"]
    n, NF = rows.shape
    hi = lo + NF
    out = xp.empty((n, NF), dtype=xp.float64)
    full = xp.zeros((B, N // 2 + 1), dtype=xp.complex128)
    kfft = backend._window_kernel_fft_real
    for s in range(0, n, B):
        m = min(B, n - s)
        blk = rows[s : s + m]
        full[:m, lo:hi] = 1j * blk
        full[:m, :lo] = 1j * blk[:, :1]
        full[:m, hi:] = 1j * blk[:, -1:]
        if m < B:
            full[m:] = full[m - 1]
        x = xp.fft.irfft(full, n=N, axis=-1)
        x *= kfft
        res = xp.fft.rfft(x, axis=-1)[:m, lo:hi].imag
        res += blk[:, :1] * st["kdc"]  # Im at DC (= the first value after padding)
        if st["knyq"] is not None:
            res += full[:m, N // 2 : N // 2 + 1].imag * st["knyq"]
        out[s : s + m] = res
    return out


def sgwb_extra_cov(backend, params, st=None):
    """Window-convolved SGWB covariance ``(num_psds, NT, 9, NF)`` for
    :func:`~lisatools.convolution_helpers.fused_log_like` (``extra_cov``)."""
    xp = backend.xp
    st = get_sgwb_setup(backend) if st is None else st
    rows = sgwb_convolved_rows(backend, params, st)  # (P, rank, 9, NF)
    P, rank, _, NF = rows.shape
    cov = xp.matmul(st["V"][None], rows.reshape(P, rank, 9 * NF))  # (P, NT, 9 NF)
    return cov.reshape(P, st["num_times"], 9, NF)


def sgwb_unconvolved_cov(backend, params, times=None):
    """Reference: the SGWB covariance entries ``C_k(f, t)`` on the backend grid WITHOUT the
    window convolution and WITHOUT the low-rank step, ``(num_psds, NT, 9, NF)`` (testing)."""
    xp = backend.xp
    st = get_sgwb_setup(backend)
    cfg = {k: v for k, v in backend.sgwb_kwargs.items() if k not in ("stochastic_fn", "stochastic_kwargs", "rank_tol", "row_batch", "psd_batch")}
    resp = IsotropicSGWBResponse(backend.orbits, tdi_generation=int(backend.tdi_generation), **cfg)
    NF, NT, n_alias = int(backend.num_freqs), int(backend.num_times), int(backend.n_alias)
    f = xp.asarray(backend.f_arr, dtype=xp.float64)
    signed = [f] + ([xp.asarray(backend._alias_freqs_flat).reshape(n_alias, NF)[a] for a in range(n_alias)]
                    if n_alias else [])
    norm = xp.asarray(backend.noise_normalization, dtype=xp.float64)
    S = sgwb_spectra(st, params, xp)
    out = xp.zeros((S.shape[0], NT, 9, NF))
    for j, sj in enumerate(signed):
        R = resp.compute(xp.abs(sj), _host(backend.t_arr), xp=xp) if NT > 1 else \
            resp.covariance_kernel_fd(xp.abs(sj), xp=xp)[:, :, None]
        e = _nine_rows(R, xp) * norm[j * NF : (j + 1) * NF]  # (9, NT, NF)
        if j > 0:
            e[[4, 6, 8]] = xp.where((sj < 0)[None, None], -e[[4, 6, 8]], e[[4, 6, 8]])
        out += e.transpose(1, 0, 2)[None] * S[:, j][:, None, None, :]
    return out
