"""Prior distributions and density helpers for LISA sampling."""

import numpy as np
from eryn.moves.multipletry import logsumexp
from scipy import stats

from ..sensitivity import get_sensitivity
from ..utils.constants import *
from ..utils.utility import asnumpy

try:
    from ..cutils.psd_gpu import compute_logpdf

except (ModuleNotFoundError, ImportError) as e:
    pass

import sys
from typing import List, Optional, Tuple, Union

sys.path.append("/data/mkatz/LISAanalysistools/lisaflow/flow/experiments/rvs/gf_search/")
# from galaxy_ffdot import GalaxyFFdot
# from galaxy import Galaxy

try:
    import cupy as cp

except (ModuleNotFoundError, ImportError) as e:
    pass


class AmplitudeFrequencySNRPrior:
    """Joint prior on GB amplitude and frequency expressed via SNR.

    Internally the amplitude prior is the SNR prior of :class:`SNRPrior`
    transformed to amplitude using :class:`AmplitudeFromSNR` (which depends
    on the frequency through the LISA noise PSD). The frequency prior is
    user-supplied.

    Args:
        rho_star: Characteristic SNR scale used by :class:`SNRPrior`.
        frequency_prior: Prior on the frequency parameter (in mHz). Must
            expose ``logpdf`` and ``rvs`` and accept a ``use_cupy`` flag.
        L: LISA arm length in meters; passed to :class:`AmplitudeFromSNR`.
        Tobs: Observation time in seconds; passed to
            :class:`AmplitudeFromSNR`.
        use_cupy: If ``True``, use ``cupy`` arrays internally.
        **noise_kwargs: Default keyword arguments for
            :func:`get_sensitivity` when evaluating the LISA noise PSD.
    """

    def __init__(self, rho_star, frequency_prior, L, Tobs, use_cupy=False, **noise_kwargs):
        self.rho_star = rho_star
        self.frequency_prior = frequency_prior

        self.transform = AmplitudeFromSNR(L, Tobs, use_cupy=use_cupy, **noise_kwargs)
        self.snr_prior = SNRPrior(rho_star, use_cupy=use_cupy)

        # must be after transform and snr_prior due to setter
        self.use_cupy = use_cupy

    @property
    def use_cupy(self):
        return self._use_cupy

    @use_cupy.setter
    def use_cupy(self, use_cupy):
        self._use_cupy = use_cupy
        self.transform.use_cupy = use_cupy
        self.snr_prior.use_cupy = use_cupy
        self.frequency_prior.use_cupy = use_cupy

    def pdf(self, *args, **noise_kwargs):
        """Return the joint amplitude-frequency PDF, ``exp(logpdf(...))``."""
        return np.exp(self.logpdf(*args, **noise_kwargs))

    def logpdf(self, amp, f0_ms, **noise_kwargs):
        """Evaluate the joint log-PDF on amplitude and frequency.

        Args:
            amp: GB amplitude(s).
            f0_ms: GB frequency(ies) in mHz.
            **noise_kwargs: Forwarded to the SNR / PSD calculation.

        Returns:
            Log-probability density evaluated at the input points.
        """

        xp = np if not self.use_cupy else cp

        f0 = f0_ms / 1e3
        rho, f0 = self.transform.forward(amp, f0, **noise_kwargs)

        rho_pdf = self.snr_prior.pdf(rho)

        Jac = xp.abs(rho / amp)

        logpdf_amp = np.log(np.abs(Jac * rho_pdf))

        # TODO: fix this?
        logpdf_f = xp.asarray(self.frequency_prior.logpdf(f0_ms))
        return logpdf_amp + logpdf_f

    def rvs(self, size=1, f0_input=None, **noise_kwargs):
        """Draw samples ``(amp, f0_ms)`` from the joint prior.

        Args:
            size: Sample shape; an integer is interpreted as a 1-tuple.
            f0_input: Optional pre-drawn frequency samples (in mHz) used
                in place of drawing from ``self.frequency_prior``.
            **noise_kwargs: Forwarded to the SNR-to-amplitude transform.

        Returns:
            Tuple ``(amp, f0_ms)`` with shape ``size`` each.
        """
        if isinstance(size, int):
            size = (size,)

        xp = np if not self.use_cupy else cp

        if f0_input is None:
            f0_ms = self.frequency_prior.rvs(size=size)
        else:
            f0_ms = f0_input
            assert f0_input.shape[:-1] == size

        f0 = f0_ms / 1e3

        rho = self.snr_prior.rvs(size=size)

        amp, _ = self.transform(rho, f0, **noise_kwargs)

        return (amp, f0_ms)


class SNRPrior:
    """Prior on signal-to-noise ratio with characteristic scale :math:`\\rho_*`.

    Implements the analytic SNR prior

    .. math::

        p(\\rho) = \\frac{3 \\rho}{4 \\rho_*^2 (1 + \\rho / (4 \\rho_*))^5} \\quad \\rho > 0,

    along with its CDF and an inverse-CDF sampler.

    Args:
        rho_star: Characteristic SNR scale :math:`\\rho_*`.
        use_cupy: If ``True``, evaluate using ``cupy`` arrays.
    """

    def __init__(self, rho_star, use_cupy=False):
        self.rho_star = rho_star
        self.use_cupy = use_cupy

    @property
    def use_cupy(self):
        return self._use_cupy

    @use_cupy.setter
    def use_cupy(self, use_cupy):
        self._use_cupy = use_cupy

    def pdf(self, rho):
        """Evaluate the SNR PDF, returning zero for non-positive SNR."""

        xp = np if not self.use_cupy else cp

        p = xp.zeros_like(rho)
        good = rho > 0.0
        p[good] = (
            3 * rho[good] / (4 * self.rho_star**2 * (1 + rho[good] / (4 * self.rho_star)) ** 5)
        )
        return p

    def logpdf(self, rho):
        """Return ``log(pdf(rho))``."""
        xp = np if not self.use_cupy else cp
        return xp.log(self.pdf(rho))

    def cdf(self, rho):
        """Evaluate the analytic CDF of the SNR prior."""
        xp = np if not self.use_cupy else cp
        c = xp.zeros_like(rho)
        good = rho > 0.0
        c[good] = (
            768
            * self.rho_star**3
            * (
                1 / (768.0 * self.rho_star**3)
                - (rho[good] + self.rho_star) / (3.0 * (rho[good] + 4 * self.rho_star) ** 4)
            )
        )
        return c

    def rvs(self, size=1):
        """Draw SNR samples via inverse-CDF sampling.

        Args:
            size: Output shape; an integer is interpreted as a 1-tuple.

        Returns:
            Array of SNR samples with shape ``size``.
        """
        if isinstance(size, int):
            size = (size,)

        xp = np if not self.use_cupy else cp

        u = xp.random.rand(*size)

        rho = (
            -4 * self.rho_star
            + xp.sqrt(
                -32 * self.rho_star**2
                - (32 * (-self.rho_star**2 + u * self.rho_star**2)) / (1 - u)
                + (
                    3072
                    * 2**0.3333333333333333
                    * xp.cbrt(-1 + 3 * u - 3 * u**2 + u**3)
                    * (self.rho_star**4 - u * self.rho_star**4)
                )
                / (
                    (-1 + u) ** 2
                    * xp.cbrt(
                        -1769472 * self.rho_star**6
                        + 1769472 * u * self.rho_star**6
                        - xp.sqrt(
                            3131031158784 * u * self.rho_star**12
                            - 6262062317568 * u**2 * self.rho_star**12
                            + 3131031158784 * u**3 * self.rho_star**12
                        )
                    )
                )
                + xp.cbrt(
                    -1769472 * self.rho_star**6
                    + 1769472 * u * self.rho_star**6
                    - xp.sqrt(
                        3131031158784 * u * self.rho_star**12
                        - 6262062317568 * u**2 * self.rho_star**12
                        + 3131031158784 * u**3 * self.rho_star**12
                    )
                )
                / (3.0 * 2**0.3333333333333333 * xp.cbrt(-1 + 3 * u - 3 * u**2 + u**3))
            )
            / 2.0
            + xp.sqrt(
                32 * self.rho_star**2
                + (32 * (-self.rho_star**2 + u * self.rho_star**2)) / (1 - u)
                - (
                    3072
                    * 2**0.3333333333333333
                    * xp.cbrt(-1 + 3 * u - 3 * u**2 + u**3)
                    * (self.rho_star**4 - u * self.rho_star**4)
                )
                / (
                    (-1 + u) ** 2
                    * xp.cbrt(
                        -1769472 * self.rho_star**6
                        + 1769472 * u * self.rho_star**6
                        - xp.sqrt(
                            3131031158784 * u * self.rho_star**12
                            - 6262062317568 * u**2 * self.rho_star**12
                            + 3131031158784 * u**3 * self.rho_star**12
                        )
                    )
                )
                - xp.cbrt(
                    -1769472 * self.rho_star**6
                    + 1769472 * u * self.rho_star**6
                    - xp.sqrt(
                        3131031158784 * u * self.rho_star**12
                        - 6262062317568 * u**2 * self.rho_star**12
                        + 3131031158784 * u**3 * self.rho_star**12
                    )
                )
                / (3.0 * 2**0.3333333333333333 * xp.cbrt(-1 + 3 * u - 3 * u**2 + u**3))
                + (2048 * self.rho_star**3 - (2048 * u * self.rho_star**3) / (-1 + u))
                / (
                    4.0
                    * xp.sqrt(
                        -32 * self.rho_star**2
                        - (32 * (-self.rho_star**2 + u * self.rho_star**2)) / (1 - u)
                        + (
                            3072
                            * 2**0.3333333333333333
                            * xp.cbrt(-1 + 3 * u - 3 * u**2 + u**3)
                            * (self.rho_star**4 - u * self.rho_star**4)
                        )
                        / (
                            (-1 + u) ** 2
                            * xp.cbrt(
                                -1769472 * self.rho_star**6
                                + 1769472 * u * self.rho_star**6
                                - xp.sqrt(
                                    3131031158784 * u * self.rho_star**12
                                    - 6262062317568 * u**2 * self.rho_star**12
                                    + 3131031158784 * u**3 * self.rho_star**12
                                )
                            )
                        )
                        + xp.cbrt(
                            -1769472 * self.rho_star**6
                            + 1769472 * u * self.rho_star**6
                            - xp.sqrt(
                                3131031158784 * u * self.rho_star**12
                                - 6262062317568 * u**2 * self.rho_star**12
                                + 3131031158784 * u**3 * self.rho_star**12
                            )
                        )
                        / (3.0 * 2**0.3333333333333333 * xp.cbrt(-1 + 3 * u - 3 * u**2 + u**3))
                    )
                )
            )
            / 2.0
        )

        return rho


class AmplitudeFromSNR:
    """Convert between GB amplitude and optimal SNR for a given LISA noise model.

    The amplitude / SNR relation used here is

    .. math::

        \\rho = \\frac{1}{2} \\, A \\, \\sqrt{\\frac{T_\\text{obs} \\, \\sin^2(f / f_*)}{S_n(f)}},

    where :math:`f_* = c / (2\\pi L)` is the LISA transfer frequency. Either
    direction (amplitude → SNR or SNR → amplitude) can be evaluated, and the
    PSD :math:`S_n(f)` can be supplied directly, interpolated from a sampled
    PSD, or computed from :func:`get_sensitivity`.

    Args:
        L: LISA arm length in meters.
        Tobs: Observation time in seconds.
        fd: Optional frequency grid (Hz) used to interpolate sampled PSDs in
            :meth:`interp_psd`.
        use_cupy: If ``True``, store ``fd`` and operate on ``cupy`` arrays.
        **noise_kwargs: Default kwargs passed to :func:`get_sensitivity` when
            no PSD is supplied at call time.
    """

    def __init__(self, L, Tobs, fd=None, use_cupy=False, **noise_kwargs):
        self.f_star = 1 / (2.0 * np.pi * L) * C_SI
        self.Tobs = Tobs
        self.noise_kwargs = noise_kwargs

        xp = np if not use_cupy else cp
        if fd is not None:
            self.fd = xp.asarray(fd)
        else:
            self.fd = fd

        # got to be after fd
        self.use_cupy = use_cupy

    @property
    def use_cupy(self):
        return self._use_cupy

    @use_cupy.setter
    def use_cupy(self, use_cupy):
        self._use_cupy = use_cupy
        if use_cupy and not isinstance(self.fd, cp.ndarray):
            self.fd = cp.asarray(self.fd)
        elif not use_cupy and isinstance(self.fd, cp.ndarray):
            self.fd = asnumpy(self.fd)

    def interp_psd(self, f0, psds, walker_inds=None):
        """Linearly interpolate sampled PSDs at frequencies ``f0``.

        Args:
            f0: Target frequencies (Hz) at which to evaluate the PSD.
            psds: Array of shape ``(nwalkers, len(self.fd))`` (or
                broadcastable to that) holding the sampled PSDs.
            walker_inds: Per-frequency walker indices selecting which row of
                ``psds`` to use. If ``None``, walker index 0 is used for all.

        Returns:
            Array of interpolated PSD values at ``f0``.
        """
        assert self.fd is not None
        xp = np if not self.use_cupy else cp
        psds = xp.atleast_2d(psds)

        if xp == cp and not isinstance(self.fd, cp.ndarray):
            self.fd = xp.asarray(self.fd)
        try:
            inds_fd = xp.searchsorted(self.fd, f0, side="right") - 1
        except:
            breakpoint()
        if walker_inds is None:
            walker_inds = xp.zeros_like(f0, dtype=int)

        new_psds = (psds[(walker_inds, inds_fd + 1)] - psds[(walker_inds, inds_fd)]) / (
            self.fd[inds_fd + 1] - self.fd[inds_fd]
        ) * (f0 - self.fd[inds_fd]) + psds[(walker_inds, inds_fd)]
        return new_psds

    def __call__(self, rho, f0, **noise_kwargs):
        """Convert SNR to amplitude at the given frequency.

        Args:
            rho: SNR value(s).
            f0: Frequency value(s) in Hz.
            **noise_kwargs: Forwarded to :meth:`get_Sn_f`.

        Returns:
            Tuple ``(amp, f0)``.
        """

        xp = np if not self.use_cupy else cp

        if noise_kwargs == {}:
            noise_kwargs = self.noise_kwargs

        Sn_f = self.get_Sn_f(f0, **noise_kwargs)

        factor = 1.0 / 2.0 * np.sqrt((self.Tobs * np.sin(f0 / self.f_star) ** 2) / Sn_f)
        amp = rho / factor
        return (amp, f0)

    def get_Sn_f(self, f0, psds=None, walker_inds=None, Sn_f=None, **noise_kwargs):
        """Resolve the noise PSD at frequencies ``f0``.

        The PSD is, in priority order: a user-supplied ``Sn_f`` (matched to
        ``f0`` and converted between numpy/cupy as needed), an interpolation
        of a sampled ``psds`` array, or a fresh evaluation of
        :func:`get_sensitivity` with ``noise_kwargs``.

        Args:
            f0: Frequencies (Hz) at which to obtain the PSD.
            psds: Optional sampled PSD array; see :meth:`interp_psd`.
            walker_inds: Walker indices used by :meth:`interp_psd`.
            Sn_f: Optional precomputed PSD values, same length as ``f0``.
            **noise_kwargs: Forwarded to :func:`get_sensitivity` when
                neither ``Sn_f`` nor ``psds`` is given.

        Returns:
            PSD values at ``f0``.
        """
        if Sn_f is not None:
            assert len(f0) == len(Sn_f)
            if not isinstance(f0, type(Sn_f)):
                if isinstance(f0, np.ndarray):
                    assert isinstance(Sn_f, cp.ndarray)
                    Sn_f = asnumpy(Sn_f)
                else:
                    assert isinstance(Sn_f, np.ndarray)
                    f0 = cp.asarray(f0)

        elif psds is not None:
            Sn_f = self.interp_psd(f0, psds, walker_inds=walker_inds)
        else:
            Sn_f = get_sensitivity(f0, **noise_kwargs)

        return Sn_f

    def forward(self, amp, f0, **noise_kwargs):
        """Convert amplitude to SNR at the given frequency.

        Args:
            amp: GB amplitude(s).
            f0: Frequency value(s) in Hz.
            **noise_kwargs: Forwarded to :meth:`get_Sn_f`.

        Returns:
            Tuple ``(rho, f0)``.
        """

        if noise_kwargs == {}:
            noise_kwargs = self.noise_kwargs

        Sn_f = self.get_Sn_f(f0, **noise_kwargs)

        factor = 1.0 / 2.0 * np.sqrt((self.Tobs * np.sin(f0 / self.f_star) ** 2) / Sn_f)
        rho = amp * factor
        return (rho, f0)


class GBPriorWrap:
    """Wrap a GB parameter prior so amplitude is sampled jointly with frequency.

    Re-routes the amplitude / frequency components through an
    :class:`AmplitudeFrequencySNRPrior` (stored under key ``(0, 1)`` of the
    underlying ``priors_in`` mapping) while delegating the remaining
    parameters to ``full_prior_container``.

    Args:
        ndim: Total parameter dimensionality of the GB model.
        full_prior_container: ``eryn``-style prior container exposing
            ``priors_in``, ``logpdf``, and ``rvs``, with the joint
            amplitude-frequency prior stored at key ``(0, 1)``.
        gen_frequency_alone: If ``True``, draw frequency from
            ``full_prior_container`` and reuse it when sampling amplitude;
            otherwise the joint amplitude-frequency prior generates both.
    """

    # TODO/DOCS: ``keys_sep`` is the list of indices not handled by the joint
    # amplitude-frequency prior; precise eryn semantics of these keys are not
    # documented here.
    def __init__(self, ndim, full_prior_container, gen_frequency_alone=False):
        self.base_prior = full_prior_container
        self.use_cupy = full_prior_container.use_cupy
        self.ndim = ndim
        self.gen_frequency_alone = gen_frequency_alone

        if gen_frequency_alone:
            self.keys_sep = [1, 2, 3, 4, 5, 6, 7]
        else:
            self.keys_sep = [2, 3, 4, 5, 6, 7]

    @property
    def priors_in(self):
        return self.base_prior.priors_in

    def logpdf(self, x, **noise_kwargs):
        """Evaluate the log-prior, summing the joint A-f piece and the rest.

        Args:
            x: Parameter array of shape ``(n, ndim)``.
            **noise_kwargs: Forwarded to the joint amplitude-frequency prior.

        Returns:
            Log-prior values of shape ``(n,)``.
        """
        xp = np if not self.use_cupy else cp
        assert x.shape[1] == self.ndim and x.ndim == 2

        logpdf_everything_else = xp.asarray(self.base_prior.logpdf(x, keys=self.keys_sep))

        f0 = xp.asarray(x[:, 1])
        amp = xp.asarray(x[:, 0])
        logpdf_A_f = self.base_prior.priors_in[(0, 1)].logpdf(amp, f0, **noise_kwargs)

        return logpdf_A_f + logpdf_everything_else

    def rvs(self, size=1, ignore_amp=False, **kwargs):
        """Draw samples from the wrapped prior.

        Args:
            size: Sample shape; an integer is interpreted as a 1-tuple.
            ignore_amp: If ``True``, leave the amplitude (and frequency, if
                ``gen_frequency_alone``) entries at zero rather than drawing
                from the joint amplitude-frequency prior.
            **kwargs: Forwarded to the joint amplitude-frequency ``rvs``.

        Returns:
            Array of shape ``size + (self.ndim,)``.
        """
        xp = np if not self.use_cupy else cp
        if isinstance(size, int):
            size = (size,)

        arr = xp.zeros(size + (self.ndim,)).reshape(-1, self.ndim)

        diff = self.ndim - len(self.keys_sep)
        assert diff >= 0

        arr[:, :] = self.base_prior.rvs(size, keys=self.keys_sep).reshape(-1, self.ndim)

        if not ignore_amp:
            f0_input = arr[:, 1] if self.gen_frequency_alone else None
            arr[:, :diff] = (
                xp.asarray(self.base_prior.priors_in[(0, 1)].rvs(size, f0_input=f0_input, **kwargs))
                .reshape(diff, -1)
                .T
            )

        arr = arr.reshape(size + (self.ndim,))
        return arr


from ..utils.parallelbase import LISAToolsParallelModule


class FullGaussianMixtureModel(LISAToolsParallelModule):
    """Concatenated Gaussian mixture distribution over many sub-domains.

    Each input list provides the parameters of an independently-fit GMM in
    its own ``(mins, maxs)``-bounded box (typically one per GB frequency
    band). The component lists are concatenated into a single flat mixture
    with weights re-normalized so the global PDF integrates to one. ``logpdf``
    is evaluated via a backend C/CUDA kernel that only sums components whose
    bounding box covers the query point.

    Args:
        weights: List of per-mixture weight arrays (one entry per
            sub-domain).
        means: List of per-mixture mean arrays.
        covs: List of per-mixture covariance arrays.
        invcovs: List of per-mixture inverse-covariance arrays.
        dets: List of per-mixture covariance-determinant arrays.
        mins: List of per-sub-domain coordinate lower bounds.
        maxs: List of per-sub-domain coordinate upper bounds.
        limit: Mapped-coordinate distance (in the unit-cube basis) beyond
            which a component contribution is dropped from ``logpdf``.
        use_cupy: If ``True``, store data on GPU and use the GPU backend.
        periodic: Optional map from column to period. The draws of a
            periodic column are taken modulo its period into ``[0, period)``,
            and ``logpdf`` is the density of those draws: each component
            summed over the period images of the point. The fit must have put
            the column's samples into a window of one period
            (``vec_fit_gmm_min_bic(..., periodic=...)``). The f0 column (1),
            which the culling reads, cannot be periodic. ``None`` keeps the
            compiled 6-column kernel and the xp mirror as they are.
    """

    # * Each component of a periodic density sums the images within this many of its own conditional standard
    # * deviations of the nearest one; a term left out lies below exp(-8^2 / 2) of the component's peak.
    PERIODIC_K_SIGMA = 8.0
    # * A component adds only to points within this many of its own f0 standard deviations (and inside its
    # * sub-domain's culling window); a term left out lies below exp(-8^2 / 2) of its peak.
    PERIODIC_F0_K_SIGMA = 8.0
    # * Points per block of the image sum: sorted by f0, a block meets only the components near it. Larger blocks mean
    # * fewer passes but more terms that the f0 windows mask out; on a GPU the passes cost more (A100 timing,
    # * 2026-12-15: 64 best on the CPU, 1024 on the card).
    PERIODIC_BLOCK_ROWS = 64
    PERIODIC_BLOCK_ROWS_GPU = 1024
    # * Bound of a block's work arrays: its components go in groups of (components x points) arrays, and its image
    # * terms in chunks of (terms x points) arrays, each below this many bytes.
    PERIODIC_BLOCK_BYTES = 2**28
    # * Upper estimate of the doubles alive at once per (component, point) pair of a group, temporaries included
    # * (about 45 for 8 columns).
    PERIODIC_PAIR_DOUBLES = 48

    def __init__(
        self,
        weights,
        means,
        covs,
        invcovs,
        dets,
        mins,
        maxs,
        limit=10.0,
        use_cupy=False,
        periodic=None,
    ):

        force_backend = "gpu" if use_cupy else "cpu"
        LISAToolsParallelModule.__init__(self, force_backend=force_backend)
        self.use_cupy = use_cupy
        if use_cupy:
            xp = cp
        else:
            xp = np

        indexing = []
        for i, weight in enumerate(weights):
            index_base = np.full_like(weight, i, dtype=int)
            indexing.append(index_base)

        self.indexing = xp.asarray(np.concatenate(indexing))
        # invidivual weights / total number of components to uniformly choose from them
        self.weights = xp.asarray(np.concatenate(weights, axis=0) * 1 / len(weights))

        assert xp.allclose(self.weights.sum(), 1.0)
        self.means = xp.asarray(np.concatenate(means, axis=0))
        self.covs = xp.asarray(np.concatenate(covs, axis=0))
        self.invcovs = xp.asarray(np.concatenate(invcovs, axis=0))
        self.dets = xp.asarray(np.concatenate(dets, axis=0))
        # Cholesky factors for rvs: draws are ``mean + L z`` with
        # ``L L^T = cov`` -- multiplying by the covariance itself (the old
        # code) produces draws with covariance cov^2, silently inconsistent
        # with logpdf (and therefore with RJ detailed balance).
        self.chols = xp.linalg.cholesky(self.covs)
        self.ndim = self.means.shape[1]

        self.mins = xp.asarray(np.vstack(mins))
        self.maxs = xp.asarray(np.vstack(maxs))

        self.mins_in_pdf = self.mins[self.indexing].T.flatten().copy()
        self.maxs_in_pdf = self.maxs[self.indexing].T.flatten().copy()
        self.means_in_pdf = self.means.T.flatten().copy()
        self.invcovs_in_pdf = self.invcovs.transpose(1, 2, 0).flatten().copy()

        self.cumulative_weights = xp.concatenate([xp.array([0.0]), xp.cumsum(self.weights)])

        self.min_limit_f = self.map_back_frequency(
            -1.0 * limit, self.mins[self.indexing, 1], self.maxs[self.indexing, 1]
        )
        self.max_limit_f = self.map_back_frequency(
            +1.0 * limit, self.mins[self.indexing, 1], self.maxs[self.indexing, 1]
        )

        # compute the jacobian
        self.log_det_J = (self.ndim * np.log(2) - xp.sum(xp.log(self.maxs - self.mins), axis=-1))[
            self.indexing
        ].copy()

        self.periodic = None
        if periodic:
            self.periodic = {int(column): float(period) for column, period in dict(periodic).items()}
            if 1 in self.periodic:
                raise ValueError("the f0 column (1) culls the components, so it cannot be periodic")
            self._prepare_periodic_density(limit)

        """self.inds_sort_min_limit_f = xp.argsort(self.min_limit_f)
        self.inds_sort_max_limit_f = xp.argsort(self.max_limit_f)
        self.sorted_min_limit_f = self.min_limit_f[self.inds_sort_min_limit_f]
        self.sorted_max_limit_f = self.max_limit_f[self.inds_sort_max_limit_f]
        """

    @property
    def compute_logpdf(self) -> callable:
        """Backend C/CUDA kernel that fills the per-point log-PDF buffer."""
        return self.backend.compute_logpdf

    def logpdf(self, x):
        """Evaluate the log-PDF at the input points.

        Args:
            x: Array of shape ``(n, ndim)``.

        Returns:
            Log-density values of shape ``(n,)``. Points falling outside
            every sub-domain box are returned as ``-inf``.
        """

        if self.use_cupy:
            xp = cp
        else:
            xp = np

        assert len(x.shape) == 2
        assert x.shape[1] == self.ndim

        if self.periodic is not None:
            return self._logpdf_periodic(x)

        k = self.ndim

        if k != 6:
            # The compiled kernel is PDF_NDIM == 6 (the 6 non-phase columns
            # of the GB refit basis) and hard-rejects any other dimension;
            # other bases (e.g. the 4-D F-stat intrinsic proposal) evaluate
            # through the xp mirror of the same math instead.
            return self._logpdf_xp(x)

        inds_sort = xp.argsort(x[:, 1])
        f_sort = x[:, 1][inds_sort]
        points_sorted = x[inds_sort]

        ind_min_limit = xp.searchsorted(f_sort, self.min_limit_f, side="left")
        ind_max_limit = xp.searchsorted(f_sort, self.max_limit_f, side="right")

        diff = ind_max_limit - ind_min_limit
        cs = xp.concatenate([xp.array([0]), xp.cumsum(diff)])
        tmp = xp.arange(cs[-1])
        keep_component_map = xp.searchsorted(cs, tmp, side="right") - 1
        keep_point_map = tmp - cs[keep_component_map] + ind_min_limit[keep_component_map]
        max_components = diff.max().item()

        int_check = int(1e6)
        assert int_check > self.min_limit_f.shape[0]
        special_point_component_map = int_check * keep_point_map + keep_component_map

        sorted_special = xp.sort(special_point_component_map)

        points_keep_in = (sorted_special / float(int_check)).astype(int)
        components_keep_in = sorted_special - points_keep_in * int_check

        unique_points, unique_starts = xp.unique(points_keep_in, return_index=True)
        start_index_in_pdf = xp.concatenate(
            [unique_starts, xp.array([len(points_keep_in)])]
        ).astype(xp.int32)
        assert xp.all(xp.diff(unique_starts) > 0)

        points_sorted_in = points_sorted[unique_points]

        logpdf_out_tmp = xp.zeros(points_sorted_in.shape[0])

        try:
            self.compute_logpdf(
                logpdf_out_tmp,
                components_keep_in.astype(xp.int32),
                points_sorted_in,
                self.weights,
                self.mins_in_pdf,
                self.maxs_in_pdf,
                self.means_in_pdf,
                self.invcovs_in_pdf,
                self.dets,
                self.log_det_J,
                points_sorted_in.shape[0],
                start_index_in_pdf,
                self.weights.shape[0],
                x.shape[1],
            )
        except ValueError:
            # CPU binaries built before the binding_detector.cxx length-check
            # fix reject the variable-length component_index / per-point
            # start_index (CUDA builds compile the checks out, so the GPU
            # path never threw). The xp mirror is the exact same math --
            # fall back until the CPU backend is rebuilt.
            if not getattr(self, "_warned_stale_logpdf_binding", False):
                self._warned_stale_logpdf_binding = True
                import warnings

                warnings.warn(
                    "compute_logpdf CPU binding rejected its inputs (stale "
                    "pre-fix binary); using the xp logpdf mirror. Rebuild "
                    "lisatools to restore the compiled path.",
                    RuntimeWarning,
                )
            return self._logpdf_xp(x)

        # need to reverse the sort
        logpdf_out = xp.full(x.shape[0], -xp.inf)
        logpdf_out[xp.sort(inds_sort[unique_points])] = logpdf_out_tmp[
            xp.argsort(inds_sort[unique_points])
        ]
        return logpdf_out
        """# breakpoint()

        # map to reduced domain
        x_mapped = (self.map_input(points_sorted[:, None, :], self.mins[None, :, :], self.maxs[None, :, :]))[:, self.indexing]
        
        diff = x_mapped - self.means[None, :, :]
        log_main_part = -1./2. * xp.einsum("...k,...k", diff, xp.einsum("...jk,...k->...j", self.invcovs, diff))
        log_norm_factor = (k / 2) * xp.log(2 * np.pi) + (1 / 2) * xp.log(self.dets)
        log_weighted_pdf = (xp.log(self.weights) + log_norm_factor)[None, :] + log_main_part
        
        logpdf_full_dist_tmp = logsumexp(log_weighted_pdf, axis=-1, xp=xp)
        logpdf_full_dist = logpdf_full_dist_tmp[xp.argsort(inds_sort)]

        breakpoint()
        assert xp.allclose(logpdf_full_dist, logpdf_out)

        return logpdf_full_dist"""

    def _logpdf_xp(self, x, batch_size: int = 4096):
        """xp mirror of the compiled ``compute_logpdf`` kernel.

        Same math per (point, component): map into the component's box,
        Gaussian in mapped coordinates, ``+ log_det_J`` jacobian, with the
        same column-1 ``limit`` window culling; log-sum-exp over the kept
        components (``-inf`` when none). Vectorized in single array ops per
        point batch (numpy or cupy) -- used for every ``ndim != 6`` mixture,
        where the compiled kernel (``PDF_NDIM == 6``) cannot run.
        """
        xp = cp if self.use_cupy else np
        x = xp.asarray(x)
        n, k = x.shape
        mins_c = self.mins[self.indexing]      # (C, d)
        maxs_c = self.maxs[self.indexing]
        out = xp.full(n, -np.inf)
        log_w = xp.log(self.weights)
        log_norm = -0.5 * k * np.log(2.0 * np.pi) - 0.5 * xp.log(self.dets)
        for s in range(0, n, int(batch_size)):
            e = min(s + int(batch_size), n)
            xb = x[s:e]
            keep = ((xb[:, None, 1] >= self.min_limit_f[None, :])
                    & (xb[:, None, 1] <= self.max_limit_f[None, :]))
            xm = ((xb[:, None, :] - mins_c[None]) / (maxs_c - mins_c)[None]
                  * 2.0 - 1.0)
            diff = xm - self.means[None]
            maha = xp.einsum("bcd,cde,bce->bc", diff, self.invcovs, diff)
            lw = (log_w[None] + log_norm[None] - 0.5 * maha
                  + self.log_det_J[None])
            lw = xp.where(keep, lw, -np.inf)
            m = xp.max(lw, axis=1)
            m_safe = xp.where(xp.isfinite(m), m, 0.0)
            with np.errstate(divide="ignore"):
                val = (xp.log(xp.sum(xp.exp(lw - m_safe[:, None]), axis=1))
                       + m_safe)
            out[s:e] = xp.where(xp.isfinite(m), val, -np.inf)
        return out

    def _prepare_periodic_density(self, limit):
        """Per component, in its sub-domain's mapped basis: its Gaussian split into the non-periodic columns and the
        periodic ones given them, its own ring of period images, and its f0 window.

        The ring holds the images within PERIODIC_K_SIGMA of the component's own conditional widths. Whitening is
        linear, so each image's whitened offset is computed here once; at a point, an image then costs one dot product.
        The f0 window is the component's mean f0 plus or minus PERIODIC_F0_K_SIGMA of its own f0 standard deviation,
        inside its sub-domain's culling window. Components of all sub-domains are evaluated together.
        """
        xp = cp if self.use_cupy else np
        periodic = sorted(self.periodic)
        others = [column for column in range(self.ndim) if column not in self.periodic]
        periods = np.array([self.periodic[column] for column in periodic])
        indexing = asnumpy(self.indexing)
        weights, means, covs, log_det_J = (
            asnumpy(value) for value in (self.weights, self.means, self.covs, self.log_det_J)
        )
        # * each component carries its sub-domain's box
        mins, maxs = asnumpy(self.mins)[indexing], asnumpy(self.maxs)[indexing]
        scale = 2.0 / (maxs - mins)
        # one period of each periodic column in the mapped basis
        steps = scale[:, periodic] * periods

        cov_others = covs[:, others][:, :, others]
        cov_cross = covs[:, periodic][:, :, others]
        regression = np.linalg.solve(cov_others, cov_cross.transpose(0, 2, 1)).transpose(0, 2, 1)
        conditional = covs[:, periodic][:, :, periodic] - regression @ cov_cross.transpose(0, 2, 1)
        chol_others = np.linalg.cholesky(cov_others)
        chol_conditional = np.linalg.cholesky(conditional)
        whiten_others = np.linalg.inv(chol_others)
        whiten_periodic = np.linalg.inv(chol_conditional)
        log_det = 2.0 * (
            np.log(np.diagonal(chol_others, axis1=1, axis2=2)).sum(axis=1)
            + np.log(np.diagonal(chol_conditional, axis1=1, axis2=2)).sum(axis=1)
        )
        constants = np.log(weights) - 0.5 * self.ndim * np.log(2.0 * np.pi) - 0.5 * log_det + log_det_J

        # * images within PERIODIC_K_SIGMA conditional standard deviations, plus the rounding to the nearest; the
        # * components that share a reach share the ring's integer offsets
        conditional_widths = np.sqrt(np.diagonal(conditional, axis1=1, axis2=2))
        reach = np.ceil(self.PERIODIC_K_SIGMA * conditional_widths / steps + 0.5).astype(int)
        white_rings = [None] * len(weights)
        for reach_row in np.unique(reach, axis=0):
            members = np.flatnonzero(np.all(reach == reach_row, axis=1))
            grids = np.meshgrid(*[np.arange(-per_side, per_side + 1) for per_side in reach_row], indexing="ij")
            ring = np.stack([grid.ravel() for grid in grids], axis=1).astype(float)
            shifts = ring[None] * steps[members, None, :]
            for member, white_ring in zip(members, shifts @ whiten_periodic[members].transpose(0, 2, 1)):
                white_rings[member] = white_ring
        term_counts = np.array([len(white_ring) for white_ring in white_rings])
        term_offsets = np.concatenate(white_rings)

        centre = mins[:, 1] + (means[:, 1] + 1.0) / scale[:, 1]
        width = np.sqrt(covs[:, 1, 1]) / scale[:, 1]
        f0_low = np.maximum(centre - self.PERIODIC_F0_K_SIGMA * width,
                            self.map_back_frequency(-limit, mins[:, 1], maxs[:, 1]))
        f0_high = np.minimum(centre + self.PERIODIC_F0_K_SIGMA * width,
                             self.map_back_frequency(+limit, mins[:, 1], maxs[:, 1]))

        self._periodic_columns = xp.asarray(periodic)
        self._other_columns = xp.asarray(others)
        self._periodic_parts = {
            name: xp.asarray(value)
            for name, value in dict(
                mins=mins, scale=scale, means=means, steps=steps, whiten_others=whiten_others,
                regression=regression, whiten_periodic=whiten_periodic, constants=constants, f0_low=f0_low,
                f0_high=f0_high, term_offsets=term_offsets, term_offsets_squared=np.sum(term_offsets**2, axis=1),
            ).items()
        }
        # * the block selection runs on the host
        self._periodic_term_start = np.concatenate([[0], np.cumsum(term_counts)])
        self._periodic_f0_low_host, self._periodic_f0_high_host = f0_low, f0_high

    def _logpdf_periodic(self, x):
        """The density of the wrapped draws: the points sorted by f0, in blocks of PERIODIC_BLOCK_ROWS points
        (PERIODIC_BLOCK_ROWS_GPU on a GPU), each summed over the components whose f0 window it meets, in groups whose
        work arrays stay below PERIODIC_BLOCK_BYTES. A point outside every component's window gets -inf."""
        xp = cp if self.use_cupy else np
        points = xp.asarray(x)
        out = xp.full(points.shape[0], -xp.inf)
        order = xp.argsort(points[:, 1])
        f0_sorted = asnumpy(points[order, 1])
        block_rows = self.PERIODIC_BLOCK_ROWS_GPU if self.use_cupy else self.PERIODIC_BLOCK_ROWS
        # ! argsort puts NaN last; those rows stay -inf and must not widen a block's f0 range
        num_finite = int(np.sum(np.isfinite(f0_sorted)))
        for start in range(0, num_finite, block_rows):
            stop = min(start + block_rows, num_finite)
            components = np.flatnonzero(
                (self._periodic_f0_low_host <= f0_sorted[stop - 1]) & (self._periodic_f0_high_host >= f0_sorted[start])
            )
            if len(components) == 0:
                continue
            rows = order[start:stop]
            group_size = int(max(1, self.PERIODIC_BLOCK_BYTES // (8 * self.PERIODIC_PAIR_DOUBLES * (stop - start))))
            values = self._periodic_block_logpdf(points[rows], components[:group_size], xp)
            for first in range(group_size, len(components), group_size):
                group = components[first : first + group_size]
                values = xp.logaddexp(values, self._periodic_block_logpdf(points[rows], group, xp))
            out[rows] = values
        return out

    def _periodic_block_logpdf(self, points, components, xp):
        """ln q at ``points`` from ``components`` (host indices): per component the Gaussian of the non-periodic
        columns times the conditional Gaussian of the periodic ones, the latter summed over the component's ring of
        images around the lattice point nearest to the point's conditional mean."""
        parts = self._periodic_parts
        index = xp.asarray(components)
        delta = (points[None] - parts["mins"][index, None]) * parts["scale"][index, None] - 1.0
        delta = delta - parts["means"][index, None]
        delta_others = delta[..., self._other_columns]
        white_others = xp.matmul(delta_others, parts["whiten_others"][index].transpose(0, 2, 1))
        residual = delta[..., self._periodic_columns] - xp.matmul(
            delta_others, parts["regression"][index].transpose(0, 2, 1)
        )
        steps = parts["steps"][index, None]
        residual = residual + xp.rint(-residual / steps) * steps
        white_nearest = xp.matmul(residual, parts["whiten_periodic"][index].transpose(0, 2, 1))
        base = parts["constants"][index, None] - 0.5 * (
            xp.sum(white_others**2, axis=-1) + xp.sum(white_nearest**2, axis=-1)
        )
        inside = (points[None, :, 1] >= parts["f0_low"][index, None]) & (
            points[None, :, 1] <= parts["f0_high"][index, None]
        )
        base = xp.where(inside, base, -xp.inf)
        # * only white_nearest and base enter the image terms; the rest goes back to the pool before the chunks
        del delta, delta_others, white_others, residual, steps, inside

        # * an image's whitened residual is white_nearest + offset: |.|^2 = |white_nearest|^2 + 2 white_nearest.offset
        # * + |offset|^2, of which the first part is in base
        starts = self._periodic_term_start[components]
        counts = self._periodic_term_start[components + 1] - starts
        owner = np.repeat(np.arange(len(components)), counts)
        terms = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(int(counts.sum()))
        num_points = points.shape[0]
        chunk = int(max(1, self.PERIODIC_BLOCK_BYTES // (8 * num_points * (len(self.periodic) + 3))))
        peak = xp.full(num_points, -xp.inf)
        total = xp.zeros(num_points)
        for first in range(0, len(terms), chunk):
            chunk_owner = xp.asarray(owner[first : first + chunk])
            chunk_terms = xp.asarray(terms[first : first + chunk])
            cross = xp.matmul(white_nearest[chunk_owner], parts["term_offsets"][chunk_terms, :, None])[..., 0]
            values = base[chunk_owner] - cross - 0.5 * parts["term_offsets_squared"][chunk_terms, None]
            # * running log-sum-exp over the chunks
            new_peak = xp.maximum(peak, xp.max(values, axis=0))
            safe_peak = xp.where(xp.isfinite(new_peak), new_peak, 0.0)
            total = total * xp.exp(peak - safe_peak) + xp.sum(xp.exp(values - safe_peak[None]), axis=0)
            peak = new_peak
        with np.errstate(divide="ignore"):
            return xp.where(xp.isfinite(peak), xp.log(total) + peak, -xp.inf)

    def map_input(self, x, mins, maxs):
        """Map physical coordinates into the :math:`[-1, 1]^d` box."""
        return ((x - mins) / (maxs - mins)) * 2.0 - 1.0

    def map_back_frequency(self, x, mins, maxs):
        """Map :math:`[-1, 1]^d` coordinates back into physical units."""
        return (x + 1.0) * 1.0 / 2.0 * (maxs - mins) + mins

    def rvs(self, size=(1,)):
        """Draw samples from the mixture distribution.

        Args:
            size: Sample shape; an integer is interpreted as a 1-tuple.

        Returns:
            Array of shape ``size + (ndim,)`` of samples in physical
            coordinates.
        """

        if isinstance(size, int):
            size = (size,)

        if self.use_cupy:
            xp = cp
        else:
            xp = np

        # choose which component
        draw = xp.random.rand(*size)
        component = (
            xp.searchsorted(self.cumulative_weights, draw.flatten(), side="right") - 1
        ).reshape(draw.shape)

        mean_here = self.means[component]
        chol_here = self.chols[component]

        # mean + L z with L L^T = cov (the covariance matrix itself is NOT a
        # valid mixing matrix -- it would give cov^2 draws, inconsistent with
        # logpdf and hence with RJ detailed balance).
        new_points = mean_here + xp.einsum(
            "...kj,...j->...k",
            chol_here,
            xp.random.randn(*(component.shape + (self.ndim,))),
        )

        index_here = self.indexing[component]
        mins_here = self.mins[index_here]
        maxs_here = self.maxs[index_here]
        new_points_mapped = self.map_back_frequency(new_points, mins_here, maxs_here)

        if self.periodic is not None:
            for column, period in self.periodic.items():
                new_points_mapped[..., column] = xp.mod(new_points_mapped[..., column], period)

        return new_points_mapped


# class FlowDist:
#     def __init__(self, config: dict, model: Union[Galaxy, GalaxyFFdot], fit: str, ndim: int):

#         self.dist = model(config)
#         self.dist.load_fit()

#         param_min, param_max = np.loadtxt(fit)
#         self.dist.set_min(param_min)
#         self.dist.set_max(param_max)

#         self.config = config
#         self.fit = fit
#         self.ndim = ndim

#     def rvs(self, size: Optional[Union[int, tuple]]=(1,)) -> cp.ndarray:
#         if isinstance(size, int):
#             size = (size,)

#         total_samp = int(np.prod(size))
#         samples = self.dist.sample(total_samp).reshape(size + (self.ndim,))
#         return samples

#     def logpdf(self, x: cp.ndarray) -> cp.ndarray:
#         assert x.shape[-1] == self.ndim
#         log_prob = self.dist.log_prob(x.reshape(-1, self.ndim)).reshape(x.shape[:-1])
#         return log_prob

# class GalaxyFlowDist(FlowDist):
#     def __init__(self):
#         config = '/data/mkatz/LISAanalysistools/lisaflow/flow/experiments/configs/gbs/density_galaxy.yaml'
#         model = Galaxy
#         fit = '/data/mkatz/LISAanalysistools/lisaflow/flow/experiments/rvs/minmax_galaxy_sangria.txt'
#         ndim = 3
#         super().__init__(config, model, fit, ndim)

#     def logpdf(self, x: cp.ndarray) -> cp.ndarray:
#         # adjust amplitudes to exp
#         x[:, 0] = np.log(x[:, 0])
#         return super().logpdf(x)

#     def rvs(self, size: Optional[Union[int, tuple]]=(1,)) -> cp.ndarray:
#         if isinstance(size, int):
#             size = (size,)

#         samples = super().rvs(size=size)
#         samples = samples.reshape(-1, samples.shape[-1])
#         samples[:, 0] = np.exp(samples[:, 0])
#         samples = samples.reshape(size + (samples.shape[-1],))
#         return samples

# class FFdotFlowDist(FlowDist):
#     def __init__(self):
#         config = '/data/mkatz/LISAanalysistools/lisaflow/flow/experiments/configs/gbs/density_f.yaml'
#         model = GalaxyFFdot
#         fit = '/data/mkatz/LISAanalysistools/lisaflow/flow/experiments/rvs/minmax_ffdot_sangria.txt'
#         ndim = 2
#         super().__init__(config, model, fit, ndim)
