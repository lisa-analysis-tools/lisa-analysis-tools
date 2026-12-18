"""Full (finite-arm) TDI response to an isotropic, unpolarized stochastic GW background.

No long-wavelength approximation: every link responds to a plane wave from direction ``-k`` as

.. math::

    g^A_{l}(f) = \\frac{\\xi^A_l}{2 (1 - \\hat k \\cdot \\hat n_l)}
                 \\left[e^{2\\pi i f D^{\\rm emi}_l} - e^{2\\pi i f D^{\\rm rec}_l}\\right]
               = -i \\pi f L_l\\, \\xi^A_l\\, e^{2\\pi i f (D^{\\rm rec}_l - L_l u_l / 2)}\\,
                 \\mathrm{sinc}(f L_l u_l),

with :math:`u_l = 1 - \\hat k \\cdot \\hat n_l`, :math:`D^{\\rm rec}_l = -\\hat k \\cdot x_{\\rm rec}(t) / c`,
:math:`\\xi^+ = (\\hat n_l \\cdot \\hat u)^2 - (\\hat n_l \\cdot \\hat v)^2`,
:math:`\\xi^\\times = 2 (\\hat n_l \\cdot \\hat u)(\\hat n_l \\cdot \\hat v)`, spacecraft positions and light travel
times taken from the orbits (the emitter at :math:`t - L_l`). The sinc form is the same expression with the
:math:`0/0` at :math:`\\hat k \\parallel \\hat n_l` removed. The sky integral is a Gauss-Legendre (in
:math:`\\cos\\theta`) times uniform (in :math:`\\phi`) quadrature with weights :math:`d\\Omega / 4\\pi`, and the
links are combined with the TDI 1.5 / 2.0 XYZ matrix with delays frozen at each epoch:

.. math::

    R_{IJ}(f, t) = \\sum_{IJ} M_{Il}(f, t) \\Big[\\sum_p w_p \\sum_A g^A_{l,p} g^{A*}_{l',p}\\Big] M^*_{Jl'}(f, t).

The background covariance is :math:`C_{IJ}(f, t) = R_{IJ}(f, t)\\, S_h(f)`, with :math:`S_h` the one-sided PSD of
*each* polarization, :math:`S_h = 3 H_0^2 \\Omega_{\\rm gw} / (4 \\pi^2 f^3)` -- the convention of the SGWB templates
in :mod:`lisatools.stochastic`. In the long-wavelength limit (equal arms, TDI 2)
:math:`R_{XX} \\to \\frac{6}{5}\\, 16 x^2 \\sin^2 x \\sin^2 2x` and :math:`R_{XY} \\to -R_{XX}/2`, with
:math:`x = 2 \\pi f L / c`.

The physics follows the finite-arm galactic-foreground response of Q. Baghi (``backgrounds`` package); for an
isotropic sky the result depends on the constellation shape only (arm lengths and motion), not on its orientation,
so it varies slowly in time.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import domains
from .detector import Orbits
from .utils.utility import get_array_module

C_SI = 299792458.0


def isotropic_sky_grid(n_theta: int = 16, n_phi: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Directions and weights of an isotropic sky quadrature.

    Gauss-Legendre nodes in :math:`\\cos\\theta` times ``n_phi`` uniform nodes in :math:`\\phi`. Exact for
    spherical harmonics up to degree ``min(2 n_theta - 1, n_phi - 1)``.

    Args:
        n_theta: Number of Gauss-Legendre nodes in :math:`\\cos\\theta`.
        n_phi: Number of uniform nodes in :math:`\\phi`.

    Returns:
        ``(dirs, weights)``: ``(n_theta * n_phi, 3)`` unit vectors and ``(n_theta * n_phi,)`` weights summing to 1.
    """
    z, wz = np.polynomial.legendre.leggauss(n_theta)
    phi = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    st = np.sqrt(1 - z**2)
    dirs = np.stack(
        [
            (st[:, None] * np.cos(phi)[None]).ravel(),
            (st[:, None] * np.sin(phi)[None]).ravel(),
            np.repeat(z, n_phi),
        ],
        axis=-1,
    )
    weights = np.repeat(wz / 2.0, n_phi) / n_phi
    return dirs, weights


class IsotropicSGWBResponse:
    """TDI XYZ response kernel :math:`R_{IJ}(f, t)` to an isotropic, unpolarized SGWB (finite arms).

    The kernel depends only on the orbits, so it is built once and reused for any spectrum
    (see :class:`~lisatools.sensitivity.SGWB`, ``response=``).

    Args:
        orbits: Orbits providing spacecraft positions and light travel times.
        tdi_generation: 1 (TDI 1.5) or 2 (TDI 2.0).
        n_theta, n_phi: Sky quadrature (:func:`isotropic_sky_grid`). The default 16 x 32 is converged to
            ~1e-13 up to 0.1 Hz (12 x 24 already is; 8 x 16 gives 1e-7); increase it above 0.1 Hz.
        time_step: If given [s], the kernel is evaluated on a grid with this spacing covering the requested
            times and linearly interpolated in time (the isotropic response only follows the slow arm-length
            breathing). ``None`` (default) evaluates it at every requested time. Close to the TDI zeros the
            kernel changes quickly, because the zeros move with the arm lengths: with ESA orbits a 7-day step is
            accurate to ~4e-4 of the kernel scale over most of the band but ~1e-2 at the 60 mHz zero (2 days: 1e-3).
        fd_times: Epochs [s] averaged for a frequency-domain (time-independent) kernel. ``None`` uses
            ``n_fd_epochs`` epochs spread over the orbit file.
        n_fd_epochs: Number of epochs used when ``fd_times`` is ``None``.
        f_chunk: Frequencies processed at once (memory ~ ``f_chunk * n_theta * n_phi * 200`` bytes).
    """

    def __init__(
        self,
        orbits: Orbits,
        tdi_generation: int = 2,
        n_theta: int = 16,
        n_phi: int = 32,
        time_step: Optional[float] = None,
        fd_times: Optional[np.ndarray] = None,
        n_fd_epochs: int = 12,
        f_chunk: int = 256,
    ):
        if tdi_generation not in (1, 2):
            raise ValueError(f"tdi_generation must be 1 or 2, got {tdi_generation!r}.")
        self.orbits = orbits
        self.tdi_generation = tdi_generation
        self.dirs, self.weights = isotropic_sky_grid(n_theta, n_phi)
        self.time_step = time_step
        self.fd_times = fd_times
        self.n_fd_epochs = n_fd_epochs
        self.f_chunk = f_chunk
        self.links = list(orbits.LINKS)
        self._cache: dict = {}

    # ------------------------------------------------------------------------------------------ geometry
    def _geometry(self, times: np.ndarray) -> dict:
        """Light travel times, link unit vectors and receiver positions [s] at ``times`` (numpy)."""
        oxp = self.orbits.xp
        to_np = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)
        t = oxp.asarray(np.asarray(times, dtype=np.float64))
        rec = [l // 10 for l in self.links]
        emi = [l % 10 for l in self.links]
        L = np.stack([to_np(self.orbits.get_light_travel_times(t, l)) for l in self.links], axis=1)  # (NT, 6)
        x_sc = np.stack([to_np(self.orbits.get_pos(t, sc)) for sc in (1, 2, 3)], axis=1)  # (NT, 3, 3) [m]
        x_c = x_sc.mean(1)  # constellation centre: a global phase per direction, cancels in g g^dagger
        x_rec = np.stack([x_sc[:, r - 1] for r in rec], axis=1)
        x_emi = np.stack(
            [to_np(self.orbits.get_pos(oxp.asarray(t - oxp.asarray(L[:, k])), e)) for k, e in enumerate(emi)],
            axis=1,
        )
        n = x_rec - x_emi
        return dict(
            L=L,
            n=n / np.linalg.norm(n, axis=-1, keepdims=True),  # emitter -> receiver
            x_rec=(x_rec - x_c[:, None]) / C_SI,
        )

    # ------------------------------------------------------------------------------------------ pieces
    def _tdi_matrix(self, L: np.ndarray, f, xp) -> np.ndarray:
        """``(NF, 3, 6)`` TDI XYZ matrix on the links, delays frozen at the light travel times ``L`` (6,)."""
        D = xp.exp(-2j * np.pi * f[:, None] * xp.asarray(L)[None])  # (NF, 6) delay operators
        Dl = {(l // 10, l % 10): D[:, k] for k, l in enumerate(self.links)}
        idx = {(l // 10, l % 10): k for k, l in enumerate(self.links)}
        one = xp.ones(len(f), dtype=xp.complex128)
        M = xp.zeros((len(f), 3, 6), dtype=xp.complex128)
        # X = (1 - D121)(y13 + D13 y31) - (1 - D131)(y12 + D12 y21); Y, Z by cyclic permutation
        for row, (a, b, c) in enumerate([(1, 2, 3), (2, 3, 1), (3, 1, 2)]):
            loop_b = Dl[(a, b)] * Dl[(b, a)]
            loop_c = Dl[(a, c)] * Dl[(c, a)]
            M[:, row, idx[(a, c)]] += one - loop_b
            M[:, row, idx[(c, a)]] += (one - loop_b) * Dl[(a, c)]
            M[:, row, idx[(a, b)]] -= one - loop_c
            M[:, row, idx[(b, a)]] -= (one - loop_c) * Dl[(a, b)]
            if self.tdi_generation == 2:
                M[:, row] *= (one - loop_b * loop_c)[:, None]
        return M

    def _sky_terms(self, n_l: np.ndarray, x_rec: np.ndarray, xp) -> tuple:
        """Frequency-independent sky factors for one epoch: ``amp`` (2P, 6), ``u`` and ``d_rec`` (P, 6)."""
        nsrc = xp.asarray(self.dirs)
        k = -nsrc  # propagation direction
        lam = xp.arctan2(nsrc[:, 1], nsrc[:, 0])
        sin_d = nsrc[:, 2]
        cos_d = xp.sqrt(xp.clip(1 - sin_d**2, 0.0, None))
        pu = xp.stack([xp.sin(lam), -xp.cos(lam), xp.zeros_like(lam)], axis=-1)
        pv = xp.stack([-sin_d * xp.cos(lam), -sin_d * xp.sin(lam), cos_d], axis=-1)
        n_l = xp.asarray(n_l)
        nu, nv = pu @ n_l.T, pv @ n_l.T  # (P, 6)
        sw = xp.sqrt(xp.asarray(self.weights))[:, None]
        amp = xp.concatenate([(nu**2 - nv**2) * sw, 2 * nu * nv * sw], axis=0)  # (2P, 6)
        u = 1.0 - k @ n_l.T
        d_rec = -k @ xp.asarray(x_rec).T
        return amp, u, d_rec

    def _kernel_one_epoch(self, geom: dict, it: int, freqs, xp) -> np.ndarray:
        """``(NF, 3, 3)`` kernel at epoch ``it`` of ``geom``."""
        L = geom["L"][it]
        amp, u, d_rec = self._sky_terms(geom["n"][it], geom["x_rec"][it], xp)
        L_dev = xp.asarray(L)[None, None]
        out = xp.empty((len(freqs), 3, 3), dtype=xp.complex128)
        for s in range(0, len(freqs), self.f_chunk):
            f = freqs[s : s + self.f_chunk]
            fL_u = f[:, None, None] * L_dev * u[None]  # (nf, P, 6)
            e = xp.exp(2j * np.pi * f[:, None, None] * (d_rec[None] - 0.5 * L_dev * u[None])) * xp.sinc(fL_u)
            e = e * (-1j * np.pi * f[:, None, None] * L_dev)
            g = xp.concatenate([e, e], axis=1) * amp[None]  # (nf, 2P, 6)
            S6 = xp.matmul(g.transpose(0, 2, 1), g.conj())  # (nf, 6, 6) link correlation
            M = self._tdi_matrix(L, f, xp)
            out[s : s + self.f_chunk] = M @ S6 @ M.conj().transpose(0, 2, 1)
        return out

    # ------------------------------------------------------------------------------------------ public
    def compute(self, freqs: np.ndarray, times: np.ndarray, xp=None) -> np.ndarray:
        """Kernel :math:`R_{IJ}(f, t)`, shape ``(3, 3, len(times), len(freqs))`` complex (Hermitian in IJ).

        Args:
            freqs: Frequencies [Hz].
            times: Epochs [s].
            xp: Array module for the computation (default: that of ``freqs``).
        """
        xp = get_array_module(freqs) if xp is None else xp
        freqs = xp.asarray(freqs, dtype=xp.float64)
        times = np.asarray(times.get() if hasattr(times, "get") else times, dtype=np.float64).ravel()
        if self.time_step is not None and len(times) > 2:
            n_nodes = max(2, int(np.ceil((times.max() - times.min()) / self.time_step)) + 1)
            t_nodes = np.linspace(times.min(), times.max(), n_nodes)
        else:
            t_nodes = times
        geom = self._geometry(t_nodes)
        nodes = xp.stack([self._kernel_one_epoch(geom, i, freqs, xp) for i in range(len(t_nodes))])  # (Nn, NF, 3, 3)
        if t_nodes is not times:  # linear interpolation in time
            j = np.clip(np.searchsorted(t_nodes, times, side="right") - 1, 0, len(t_nodes) - 2)
            a = xp.asarray((times - t_nodes[j]) / (t_nodes[j + 1] - t_nodes[j]))[:, None, None, None]
            nodes = (1 - a) * nodes[xp.asarray(j)] + a * nodes[xp.asarray(j + 1)]
        return xp.ascontiguousarray(nodes.transpose(2, 3, 0, 1))

    def covariance_kernel_fd(self, freqs: np.ndarray, xp=None) -> np.ndarray:
        """Time-independent kernel ``(3, 3, len(freqs))``: averaged over ``fd_times`` (or ``n_fd_epochs``
        epochs spread over the orbit file, away from its edges)."""
        if self.fd_times is not None:
            t = np.asarray(self.fd_times, dtype=np.float64)
        else:
            tb = self.orbits.t_base
            tb = tb.get() if hasattr(tb, "get") else np.asarray(tb)
            # keep clear of the file edges, where the emitter time t - L would fall outside
            t = np.linspace(tb.min(), tb.max(), self.n_fd_epochs + 2)[1:-1]
        return self.compute(freqs, t, xp=xp).mean(axis=2)

    def covariance_kernel(self, settings: domains.DomainSettingsBase) -> np.ndarray:
        """Kernel on a domain basis, ``(3, 3, *settings.basis_shape_active)``; cached per settings object.

        STFT: one epoch per segment (``settings.t_arr``). FD: averaged over ``fd_times`` (or ``n_fd_epochs``
        epochs over the orbit file). Other domains are not supported yet.
        """
        key = id(settings)
        if key in self._cache:
            return self._cache[key]
        xp = settings.xp
        if isinstance(settings, domains.STFTSettings):
            R = self.compute(settings.f_arr, settings.t_arr, xp=xp)
        elif isinstance(settings, domains.FDSettings):
            R = self.covariance_kernel_fd(settings.f_arr, xp=xp)
        else:
            raise NotImplementedError(
                f"IsotropicSGWBResponse supports FD and STFT settings, not {type(settings).__name__}."
            )
        self._cache[key] = R
        return R
