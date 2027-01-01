r"""Two-group prior of the galactic binaries: detached and mass-transferring systems.

A prior on ``(f0 [mHz], Mc [Msun], r)``, with ``r = fdot_astro_ratio`` and
``fdot = fdot_gr(f0, Mc) (1 + r)``. It replaces the joint ``(f0, Mc)`` prior and
the uniform prior on ``r`` when ``fit.gb.two_group_prior`` is on
(``GB_TWO_GROUP_PRIOR=1``; off by default).

* A *detached* binary is driven by gravitational waves. Its frequency rises and
  ``r`` is zero but for tides: a narrow Gaussian around 0. A measured frequency
  derivative then gives the chirp mass, and with it the distance.
* In a *mass-transferring* binary the transfer widens the orbit and the
  frequency falls (Kremer et al. 2017, arXiv:1707.01104): ``r`` is uniform on
  ``[-M, -1]``. The donor is light, so the chirp mass is small.

The chirp mass is uniform within the range of the group, the frequency has the
frequency part of :data:`~lisatools.sampling.f0_mchirp_prior.HEATMAP_GMM_PARAMS`
in both. The sign of ``fdot`` tells the group, so the groups never overlap.

What a sampler needs besides the density is here as well:

* :meth:`TwoGroupPrior.draw_mc` / :meth:`TwoGroupPrior.logpdf_mc`: the chirp mass
  at a fixed frequency derivative. Births from the F-statistic and from the warm
  start propose ``fdot``; with a free chirp mass nearly none of them would be a
  detached binary.
* :meth:`TwoGroupPrior.step`: a new ``fdot`` and a chirp mass that fits it, at a
  fixed amplitude, mean frequency and mean phase. The one step that changes the
  group of a binary: that changes the sign of ``fdot``, which neither the ridge
  move (fixed ``fdot``) nor a step of the size of ``fdot_gr / 20`` does.
"""

from __future__ import annotations

import numpy as np

from ..utils.utility import get_array_module
from .f0_mchirp_prior import HEATMAP_GMM_PARAMS
from .gb_observable_basis import fdot_gr

__all__ = ["TwoGroupPrior", "two_group_prior", "without_groups"]

_LN10 = float(np.log(10.0))
_LN_SQRT_2PI = 0.5 * float(np.log(2.0 * np.pi))


def _normal(xp):
    """``(cdf, inverse cdf)`` of the standard normal on the array module."""
    if xp is np:
        from scipy.special import ndtr, ndtri
    else:
        from cupyx.scipy.special import ndtr, ndtri
    return ndtr, ndtri


class TwoGroupPrior:
    """Joint prior on ``(f0 [mHz], Mc [Msun], fdot_astro_ratio)`` with two groups.

    An eryn duck-typed distribution (``rvs(size) -> size + (3,)``,
    ``logpdf((n, 3)) -> (n,)``) for the key ``("f0", "Mc", "fdot_astro_ratio")``.
    Normalized to 1 over the box of the run in closed form. ``logpdf`` and the
    functions of the chirp mass run on the array module of their input.

    Args:
        f0_lims_mHz: Frequency box of the run (mHz).
        mc_lims: Chirp-mass box of the run (Msun). The ranges of the groups are cut to it.
        ratio_max: ``M``; the ratio of the transferring group is uniform on ``[-M, -1]``.
        transferring_share: Prior share of the mass-transferring group, in ``(0, 1)``.
        detached_mc_lims: Chirp-mass range of the detached group (Msun).
        transferring_mc_lims: Chirp-mass range of the transferring group (Msun).
        detached_ratio_width: Standard deviation of the ratio of the detached
            group. The Gaussian is cut at ``CUT`` of them.
        seed: Seed of the stream of :meth:`rvs`.

    Attributes:
        mc_lims (tuple[float, float]): From the lowest to the highest chirp mass of the groups.
        use_cupy, return_gpu (bool): Set by eryn's ``ProbDistContainer``.

    Raises:
        ValueError: A box is empty, the share is not between 0 and 1, or a
            ratio of the detached group could reach -1.

    Example:
        >>> from lisatools.sampling.gb_two_groups import TwoGroupPrior
        >>> prior = TwoGroupPrior(f0_lims_mHz=(1.0, 4.0), seed=1)
        >>> draws = prior.rvs(5)
        >>> draws.shape, prior.logpdf(draws).shape
        ((5, 3), (5,))
    """

    ndim = 3
    #: the Gaussian of the detached group ends at this many standard deviations
    CUT = 4.0

    def __init__(self, f0_lims_mHz, mc_lims=(0.001, 1.0), ratio_max=5.0, *, transferring_share=0.5,
                 detached_mc_lims=(0.1, 1.0), transferring_mc_lims=(0.05, 0.35),
                 detached_ratio_width=0.05, seed=None):
        self.f0_lims_mHz = (float(f0_lims_mHz[0]), float(f0_lims_mHz[1]))
        self.ratio_max = float(ratio_max)
        self.transferring_share = float(transferring_share)
        self.detached_ratio_width = float(detached_ratio_width)
        if not 0.0 < self.f0_lims_mHz[0] < self.f0_lims_mHz[1]:
            raise ValueError(f"f0_lims_mHz must satisfy 0 < low < high; got {self.f0_lims_mHz}.")
        if not 0.0 < self.transferring_share < 1.0:
            raise ValueError(f"transferring_share must be between 0 and 1; got {transferring_share}.")
        if not self.ratio_max > 1.0:
            raise ValueError(f"ratio_max must be above 1, or no frequency falls; got {ratio_max}.")
        self.ratio_cut = self.CUT * self.detached_ratio_width
        if not 0.0 < self.ratio_cut < 1.0:
            raise ValueError("detached_ratio_width must be between 0 and "
                             f"{1 / self.CUT}; got {detached_ratio_width}.")
        ranges = []
        for name, (low, high) in (("detached_mc_lims", detached_mc_lims),
                                  ("transferring_mc_lims", transferring_mc_lims)):
            low, high = max(float(low), float(mc_lims[0])), min(float(high), float(mc_lims[-1]))
            if not 0.0 < low < high:
                raise ValueError(f"{name} has no part in the chirp-mass box {tuple(mc_lims)}.")
            ranges.append((low, high))
        self.detached_mc_lims, self.transferring_mc_lims = ranges
        self.mc_lims = (min(r[0] for r in ranges), max(r[1] for r in ranges))

        # the frequency: the marginal of the six Gaussians in log10(f0 / Hz)
        ndtr, _ = _normal(np)
        self._mean = np.asarray(HEATMAP_GMM_PARAMS["means"])[:, 0]
        self._std = np.sqrt(np.asarray(HEATMAP_GMM_PARAMS["covs"])[:, 0, 0])
        ends = np.log10(np.array(self.f0_lims_mHz) * 1e-3)
        self._cdf_low, cdf_high = ndtr((ends[:, None] - self._mean) / self._std)
        self._cdf_width = cdf_high - self._cdf_low
        weight = np.asarray(HEATMAP_GMM_PARAMS["weights"]) * self._cdf_width
        if not weight.sum() > 0.0:
            raise ValueError(f"no prior mass for frequencies in {self.f0_lims_mHz} mHz.")
        self._weight = weight / weight.sum()
        # of the untruncated components, so that the sum over them is 1 in the box
        self._log_component = np.log(np.asarray(HEATMAP_GMM_PARAMS["weights"]) / weight.sum()
                                     / self._std) - _LN_SQRT_2PI

        self._log_detached = (np.log1p(-self.transferring_share)
                              - np.log(ranges[0][1] - ranges[0][0])
                              - np.log(self.detached_ratio_width) - _LN_SQRT_2PI
                              - np.log(2.0 * ndtr(self.CUT) - 1.0))
        self._log_transferring = (np.log(self.transferring_share)
                                  - np.log(ranges[1][1] - ranges[1][0])
                                  - np.log(self.ratio_max - 1.0))
        self._rng = np.random.default_rng(seed)
        self.use_cupy = False
        self.return_gpu = False

    # ------------------------------------------------------------------
    # The distribution
    # ------------------------------------------------------------------
    def rvs(self, size=1):
        """Draw ``(f0 [mHz], Mc, r)``; on the GPU when ``use_cupy`` and ``return_gpu`` are set.

        Args:
            size (int or tuple[int, ...], optional): Shape of the draws. Default 1.

        Returns:
            xp.ndarray: Shape ``size + (3,)``.
        """
        size = (size,) if isinstance(size, (int, np.integer)) else tuple(size)
        u = self._rng.random((int(np.prod(size)), 5))
        part = np.searchsorted(np.cumsum(self._weight)[:-1], u[:, 0], side="right")
        x = _normal(np)[1](self._cdf_low[part] + u[:, 1] * self._cdf_width[part])
        f0 = 10.0 ** (self._mean[part] + self._std[part] * x) * 1e3
        out = np.column_stack([np.clip(f0, *self.f0_lims_mHz), *self.masses_and_ratios(u[:, 2:])])
        out = out.reshape(size + (3,))
        if self.use_cupy and self.return_gpu:
            import cupy

            return cupy.asarray(out)
        return out

    def logpdf(self, x):
        """Log prior of ``(n, 3)`` rows ``(f0 [mHz], Mc, r)``, ``-inf`` outside.

        Args:
            x (xp.ndarray): The rows.

        Returns:
            xp.ndarray: Shape ``(n,)``, on the array module of ``x`` (on the GPU
            too when ``use_cupy`` and ``return_gpu`` are set).
        """
        xp = get_array_module(x)
        x = xp.atleast_2d(xp.asarray(x, dtype=xp.float64))
        f0 = x[:, 0]
        inside = (f0 >= self.f0_lims_mHz[0]) & (f0 <= self.f0_lims_mHz[1])
        safe = xp.where(inside, f0, self.f0_lims_mHz[0])
        z = (xp.log10(safe * 1e-3)[:, None] - xp.asarray(self._mean)) / xp.asarray(self._std)
        terms = xp.asarray(self._log_component) - 0.5 * z * z
        top = terms.max(axis=1)
        log_f0 = top + xp.log(xp.exp(terms - top[:, None]).sum(axis=1)) - xp.log(safe * _LN10)
        out = xp.where(inside, log_f0, -xp.inf) + self.logpdf_mass_ratio(x[:, 1], x[:, 2])
        if xp is np and self.use_cupy and self.return_gpu:
            import cupy

            return cupy.asarray(out)
        return out

    def masses_and_ratios(self, u):
        """Turn ``(n, 3)`` uniform numbers into draws of ``(Mc, r)``.

        Args:
            u (xp.ndarray): Uniform on ``[0, 1)``: the group, the chirp mass, the ratio.

        Returns:
            tuple[xp.ndarray, xp.ndarray]: ``(Mc, r)``, each ``(n,)``.
        """
        xp = get_array_module(u)
        ndtr, ndtri = _normal(xp)
        transferring = u[:, 0] < self.transferring_share
        (a, b), (c, d) = self.detached_mc_lims, self.transferring_mc_lims
        mc = xp.where(transferring, c + u[:, 1] * (d - c), a + u[:, 1] * (b - a))
        low = float(_normal(np)[0](-self.CUT))
        narrow = self.detached_ratio_width * ndtri(low + u[:, 2] * (1.0 - 2.0 * low))
        return mc, xp.where(transferring, -1.0 - u[:, 2] * (self.ratio_max - 1.0), narrow)

    def logpdf_mass_ratio(self, mc, ratio):
        """Log density of ``(Mc, r)``; it does not depend on the frequency.

        Args:
            mc (xp.ndarray): Chirp mass (Msun), ``(n,)``.
            ratio (xp.ndarray): ``fdot_astro_ratio``, ``(n,)``.

        Returns:
            xp.ndarray: Shape ``(n,)``, ``-inf`` outside both groups.
        """
        xp = get_array_module(mc)
        (a, b), (c, d) = self.detached_mc_lims, self.transferring_mc_lims
        detached = (mc >= a) & (mc <= b) & (xp.abs(ratio) <= self.ratio_cut)
        transferring = (mc >= c) & (mc <= d) & (ratio <= -1.0) & (ratio >= -self.ratio_max)
        narrow = self._log_detached - 0.5 * (ratio / self.detached_ratio_width) ** 2
        return xp.where(detached, narrow, xp.where(transferring, self._log_transferring, -xp.inf))

    def information(self):
        """Information of the prior on ``(f0, Mc, r)`` for the step matrix.

        Only the ratio has an entry, the inverse variance of the detached group.
        It is the same for both groups: the matrix is taken at the position of
        the chain and kept for many steps, and a matrix that knew the group would
        distort the shares.

        Returns:
            np.ndarray: Shape ``(3,)``, in ``1 / unit**2``.
        """
        return np.array([0.0, 0.0, self.detached_ratio_width ** -2])

    def record(self):
        """What identifies this prior in a store, as a dictionary of numbers."""
        return {"kind": "two groups", "transferring_share": self.transferring_share,
                "detached_mc_low": self.detached_mc_lims[0],
                "detached_mc_high": self.detached_mc_lims[1],
                "transferring_mc_low": self.transferring_mc_lims[0],
                "transferring_mc_high": self.transferring_mc_lims[1],
                "detached_ratio_width": self.detached_ratio_width, "ratio_max": self.ratio_max}

    # ------------------------------------------------------------------
    # The chirp mass at a fixed frequency derivative
    # ------------------------------------------------------------------
    def draw_mc(self, fdot, f0_hz, u):
        """Draw the chirp mass from the prior at fixed ``f0`` and ``fdot``.

        A frequency derivative that neither group can have gives a chirp mass
        uniform on :attr:`mc_lims`; the prior refuses it.

        Args:
            fdot (xp.ndarray): Frequency derivative (Hz/s), ``(n,)``.
            f0_hz (xp.ndarray): Frequency (Hz), ``(n,)``.
            u (xp.ndarray): Uniform numbers on ``[0, 1)``, ``(n,)``.

        Returns:
            xp.ndarray: Chirp mass (Msun), ``(n,)``.
        """
        xp = get_array_module(fdot)
        rising, unit, p_low, p_width, m_low, m_width, possible = self._at_fixed_fdot(fdot, f0_hz)
        with np.errstate(invalid="ignore"):
            ratio = self.detached_ratio_width * _normal(xp)[1](p_low + u * p_width)
            detached = xp.maximum(unit / (1.0 + ratio), 0.0) ** 0.6
        transferring = (m_low - u * m_width) ** -1.5
        low, high = self.mc_lims
        return xp.where(possible, xp.where(rising, detached, transferring), low + u * (high - low))

    def logpdf_mc(self, mc, fdot, f0_hz):
        """Log density of :meth:`draw_mc` in the chirp mass.

        Args:
            mc (xp.ndarray): Chirp mass (Msun), ``(n,)``.
            fdot, f0_hz (xp.ndarray): As in :meth:`draw_mc`.

        Returns:
            xp.ndarray: Shape ``(n,)``, ``-inf`` where :meth:`draw_mc` gives nothing.
        """
        xp = get_array_module(fdot)
        rising, unit, p_low, p_width, m_low, m_width, possible = self._at_fixed_fdot(fdot, f0_hz)
        ratio = unit / mc ** (5.0 / 3.0) - 1.0
        width = self.detached_ratio_width
        eps = 1e-9      # a draw at an edge must not fall outside by rounding
        (a, b), (c, d) = self.detached_mc_lims, self.transferring_mc_lims
        fits = ((mc >= a * (1 - eps)) & (mc <= b * (1 + eps))
                & (xp.abs(ratio) <= self.ratio_cut * (1 + eps) + eps))
        with np.errstate(divide="ignore", invalid="ignore"):
            detached = xp.where(
                fits, xp.log(5.0 / 3.0 * (1.0 + ratio) / mc) - 0.5 * (ratio / width) ** 2
                - np.log(width) - _LN_SQRT_2PI - xp.log(p_width), -xp.inf)
            v = mc ** (-2.0 / 3.0)
            fits = (v <= m_low * (1 + eps)) & (mc <= d * (1 + eps))
            transferring = xp.where(
                fits, np.log(2.0 / 3.0) - 5.0 / 3.0 * xp.log(mc) - xp.log(m_width), -xp.inf)
        low, high = self.mc_lims
        anywhere = xp.where((mc >= low) & (mc <= high), -np.log(high - low), -xp.inf)
        return xp.where(possible, xp.where(rising, detached, transferring), anywhere)

    def _at_fixed_fdot(self, fdot, f0_hz):
        """The allowed chirp masses at fixed ``fdot`` and ``f0``, as ranges of uniform variables.

        Detached: ``Mc**(5/3) = unit / (1 + r)``, so the range of the chirp mass
        is a range of the Gaussian ratio. Transferring: the prior on
        ``(Mc, fdot)`` is proportional to ``1 / fdot_gr``, that is
        ``Mc**(-5/3)``, which is uniform in ``Mc**(-2/3)``.
        """
        xp = get_array_module(fdot)
        ndtr, _ = _normal(xp)
        rising = fdot > 0.0
        unit = fdot / fdot_gr(f0_hz, 1.0)
        (a, b), (c, d) = ((lim[0] ** (5.0 / 3.0), lim[1] ** (5.0 / 3.0))
                          for lim in (self.detached_mc_lims, self.transferring_mc_lims))
        r_low = xp.maximum(unit / b - 1.0, -self.ratio_cut)
        r_high = xp.minimum(unit / a - 1.0, self.ratio_cut)
        p_low = ndtr(r_low / self.detached_ratio_width)
        p_width = ndtr(r_high / self.detached_ratio_width) - p_low
        m_low = xp.maximum(-unit / (self.ratio_max - 1.0), c) ** -0.4
        m_width = m_low - d ** -0.4
        possible = xp.where(rising, (r_high > r_low) & (p_width > 0.0), m_width > 0.0)
        return rising, unit, p_low, p_width, m_low, m_width, possible

    # ------------------------------------------------------------------
    # The step between the groups
    # ------------------------------------------------------------------
    def step(self, coords, u, tobs, columns=(0, 1, 2, 3, 8)):
        r"""Change frequency derivative, chirp mass and ratio, and keep what the data measure better.

        That is the amplitude, the frequency in the middle of the data and the mean
        phase: distance, ``f0`` and ``phi0`` follow. About the new frequency
        derivative the likelihood decides. Half of the rows take

        * chirp mass and ratio from the prior. This reaches everything where the data
          say little about the frequency derivative;

        the other half

        * a frequency derivative near the present one, on a scale drawn between
          0.001 and 1 times the largest of a detached binary, and the chirp mass from
          the prior at that value (:meth:`draw_mc`). Where the frequency derivative is
          measured, the first kind would nearly always miss.

        With ``g = fdot_gr(f0, Mc)``, ``c = tobs / 2`` and
        ``s = 1 + (11/3) c fdot / f0``, the first kind has the density
        ``p(Mc, r) s / g`` in ``(fdot, Mc)`` at a fixed mean frequency, the second one
        ``p(Mc | fdot)`` times something symmetric. The map to the sampled parameters
        has the determinant ``dist / g``; the phase is only shifted, by
        ``pi (fdot' - fdot) tobs**2 / 6``. So the factor of the proposal is

        .. math::

            \ln\frac{p(M_c, r)}{p(M_c', r')} + \ln\frac{d'}{d} + \ln\frac{s}{s'}
            \qquad\text{or}\qquad
            \ln\frac{p(M_c | \dot f)}{p(M_c' | \dot f')} + \ln\frac{d'}{d} + \ln\frac{g}{g'} .

        Args:
            coords (xp.ndarray): Rows of the sampling basis, ``(n, ndim)``.
            u (xp.ndarray): Uniform numbers on ``[0, 1)``, ``(n, 4)``.
            tobs (float): Observation time (s).
            columns: Columns of distance, ``f0`` (mHz), ``Mc``, ``phi0`` and the ratio.

        Returns:
            tuple[xp.ndarray, xp.ndarray]: The new rows and the log factor of the
            proposal, ``(n,)``.
        """
        xp = get_array_module(coords)
        i_dist, i_f0, i_mc, i_phi0, i_ratio = columns
        dist, f0, mc, ratio = coords[:, i_dist], coords[:, i_f0] * 1e-3, coords[:, i_mc], coords[:, i_ratio]
        c = 0.5 * float(tobs)
        fdot = fdot_gr(f0, mc) * (1.0 + ratio)
        middle = f0 + c * fdot
        anew = u[:, 0] < 0.5

        mc_1, ratio_1 = self.masses_and_ratios(u[:, 1:])
        f0_1 = f0
        for _ in range(8):      # converges by a factor c * fdot / f0, at most 1e-2
            f0_1 = middle - c * fdot_gr(f0_1, mc_1) * (1.0 + ratio_1)

        # the scale depends on the mean frequency, which stays
        scale = fdot_gr(middle, self.detached_mc_lims[1]) * 10.0 ** (-3.0 * u[:, 1])
        fdot_2 = fdot + scale * _normal(xp)[1](xp.clip(u[:, 2], 1e-15, 1.0 - 1e-15))
        f0_2 = middle - c * fdot_2
        mc_2 = self.draw_mc(fdot_2, f0_2, u[:, 3])

        new_f0, new_mc = xp.where(anew, f0_1, f0_2), xp.where(anew, mc_1, mc_2)
        gr, new_gr = fdot_gr(f0, mc), fdot_gr(new_f0, new_mc)
        new_ratio = xp.where(anew, ratio_1, fdot_2 / new_gr - 1.0)
        new_fdot = new_gr * (1.0 + new_ratio)
        stretch = (new_mc / mc) ** (5.0 / 3.0) * (new_f0 / f0) ** (2.0 / 3.0)
        new = coords.copy()
        new[:, i_dist], new[:, i_f0] = dist * stretch, new_f0 * 1e3
        new[:, i_mc], new[:, i_ratio] = new_mc, new_ratio
        new[:, i_phi0] = (new[:, i_phi0] + np.pi / 6.0 * (new_fdot - fdot) * float(tobs) ** 2) % (2.0 * np.pi)

        with np.errstate(divide="ignore", invalid="ignore"):
            shear = (1.0 + 11.0 / 3.0 * c * fdot / f0) / (1.0 + 11.0 / 3.0 * c * new_fdot / new_f0)
            factors = xp.log(stretch) + xp.where(
                anew,
                self.logpdf_mass_ratio(mc, ratio) - self.logpdf_mass_ratio(new_mc, new_ratio)
                + xp.log(shear),
                self.logpdf_mc(mc, fdot, f0) - self.logpdf_mc(new_mc, new_fdot, new_f0)
                + xp.log(gr / new_gr))
        return new, xp.where(xp.isfinite(factors), factors, -1e300)


def two_group_prior(container):
    """The :class:`TwoGroupPrior` of a prior container, or ``None``."""
    return next((part for part in (getattr(container, "priors_in", None) or {}).values()
                 if isinstance(part, TwoGroupPrior)), None)


def without_groups(priors_in, use_cupy=False):
    """Replace a :class:`TwoGroupPrior` by uniform priors over its box.

    For the searches that put uniform priors of their own on ``f0`` and ``Mc``.
    Without such a prior the dictionary comes back as it is.

    Args:
        priors_in (dict): ``priors_in`` of a prior container.
        use_cupy (bool, optional): Passed to the uniform priors. Default False.

    Returns:
        dict: The priors, the ratio last.
    """
    from eryn.priors import UniformDistribution

    out, ratio = {}, {}
    for key, part in priors_in.items():
        if not isinstance(part, TwoGroupPrior):
            out[key] = part
            continue
        out["f0"] = UniformDistribution(*part.f0_lims_mHz, use_cupy=use_cupy)
        out["Mc"] = UniformDistribution(*part.mc_lims, use_cupy=use_cupy)
        ratio["fdot_astro_ratio"] = UniformDistribution(-part.ratio_max, part.ratio_max,
                                                        use_cupy=use_cupy)
    return {**out, **ratio} if ratio else priors_in
