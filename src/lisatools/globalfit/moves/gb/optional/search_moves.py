"""The serial search, the refit and the parallel search of the residual. Not used in the
long runs.
"""

from __future__ import annotations

import json
import os
import time
import logging
from copy import deepcopy
import numpy as np
from .....domains import FDSettings
from .....utils.utility import asnumpy, get_array_module
from ....priors.gbpriors import get_fdot_mojito
from eryn.priors import ProbDistContainer, UniformDistribution
from .....sampling.gb_two_groups import two_group_prior, without_groups
from .....sampling.prior import FullGaussianMixtureModel
from ..bands import _RoutedBandEngine
from lisatools.sampling.gmm import fit_gb_gmm_rj_container
from lisatools.globalfit.hdfbackend import GBHDFBackend, GFHDFBackend
from lisatools.globalfit.state import GBState

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ...common import _gb_host, _to_numpy
from ..common import (
    GB_PARA_SEARCH_OP,
    _gb_fdot_astro_ratio_max,
    _gb_sampling_third_name,
    _gb_use_distance,
)
from ..move import GBSpecialBase, GBSpecialRJPriorMove

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


def para_log_like(
    x,
    gb,
    acs,
    walker_max,
    transform_fn,
    phase_maximize,
    waveform_kwargs,
    fstat=True,
    return_snr=False,
):
    """Vectorized legacy FD GB log-likelihood of the serial F-stat search.

    The scorer of :meth:`GBSpecialRJSerialSearchMCMC.setup` (the stock
    ``rj_fstat_mcmc_search`` / ``rj_fstat_mcmc`` moves): the legacy GBGPU
    FD kernels ``gb.get_fstat_ll`` / ``gb.get_ll`` against one walker's
    residual. FD only: the 9mo / 12mo runs are WDM and never call it (those
    moves are built but never staged).

    Args:
        x (np.ndarray): ``(n, ndim)`` GB rows in the sampling basis; with
            ``fstat`` the amplitude (or distance), ``phi0``, ``cos_iota``
            and ``psi`` columns are overwritten IN PLACE with the F-stat
            maximizers, and with ``phase_maximize`` (``fstat`` False) the
            ``phi0`` column is rotated to the maximizing phase.
        gb: :class:`gbgpu.GBGPU` instance.
        acs: The :class:`AnalysisContainerArray` (FD).
        walker_max (int): Index of the walker whose data the proposals are
            scored against.
        transform_fn: Transform container for GB parameters.
        phase_maximize (bool): If ``True``, maximize over phase.
        waveform_kwargs (dict): Forwarded to ``gb.get_fstat_ll`` /
            ``gb.get_ll``.
        fstat (bool, optional): If ``True``, use the F-statistic
            likelihood (``get_fstat_ll``). Default True.
        return_snr (bool, optional): If ``True`` and ``fstat`` is
            ``False``, also return the optimal SNR per row. Default False.

    Returns:
        xp.ndarray or tuple[xp.ndarray, xp.ndarray]: Per-row log-likelihood
        (on the GB backend's array module), or the ``(ll, snr)`` tuple.

    Raises:
        ValueError: When the ACA's domain settings are not FD.
    """
    xp = gb.backend.xp

    # 2026-08-12 USER RULING: the legacy GBGPU FD computations
    # (get_fstat_ll / get_ll) must never score a non-FD residual -- the
    # default GB RJ stack in BOTH modes is the F-stat grid birth move
    # (GBSpecialRJFStatGridMove, sig-het scorer) + prior RJ, and the
    # serial-MCMC / refit moves that route through here are legacy
    # FD-only surfaces. Fail LOUDLY instead of scoring WDM coefficients
    # through an FD kernel.
    _settings = getattr(acs, "settings", None)
    if _settings is not None and not isinstance(_settings, FDSettings):
        raise ValueError(
            "para_log_like routes through the legacy GBGPU FD computations "
            f"(get_fstat_ll/get_ll), but the run basis is "
            f"{type(_settings).__name__}. These kernels are FD-only and must "
            "not appear in WDM runs (2026-08-12 ruling): use the F-stat grid "
            "birth move (rj_prior / rj_prior_search) + prior RJ instead."
        )

    x_tmp = transform_fn.both_transforms(x, xp=xp)
    # need to get just f, fdot, fddot, alpha, delta
    data_index = xp.full(x.shape[0], walker_max, dtype=xp.int32)
    if fstat:
        x_in = x_tmp[:, xp.array([1, 2, 3, 7, 8])]
        # TODO: fix for N>256?
        ll = gb.get_fstat_ll(
            x_in,
            acs.linear_data_arr,
            acs.linear_psd_arr,
            data_index=data_index,
            noise_index=data_index,
            data_length=acs.end_shape[0],
            data_splits=np.array([gb.gpus[0]]),
            phase_maximize=phase_maximize,
            return_cupy=True,
            N=512,  
            **waveform_kwargs,
        )

        # TODO(gb fstat-dist-birth step 2): examine exactly what this
        # post-get_fstat_ll writeback does and WHY it lives here. It pins the
        # sampling coords to the 4-parameter F-stat maximum -- amplitude
        # (A_max, converted A_max -> distance for the distance basis),
        # phi0_max, iota_max, psi_max -- computed by gbgpu.get_fstat_ll's
        # Jaranowski-Krol inversion (a_i = M^-1 N -> A_plus/A_cross -> A_max;
        # gbgpu.py:1370-1391). The RJ birth path must REUSE this A_max ->
        # distance center (NOT the empirical d_h/h_h residual rescale added in
        # step 1) and then draw the birth distance from a distribution about
        # that center (ln dist ~ N(ln dist*, 1/SNR*), SNR*^2 = 2F), with the
        # proposal density carried into the RJ factor. Decide here whether the
        # deterministic pin of phi0/iota/psi is what we want for the birth
        # proposal or whether those also need a spread for detailed balance.
        #
        # Write the F-stat-maximized (amplitude, phi0, iota, psi) back into
        # the sampling coords. Slot 0 is lnA in the amplitude basis, but the
        # DISTANCE basis samples distance there -- convert A_max -> distance
        # (A propto 1/d: dist = gb_amp_from_dist(f0, Mc, 1) / A_max) or the
        # maximized amplitude lands out of the distance prior box and every
        # birth is rejected.
        if list(getattr(transform_fn, "input_basis", []))[:1] == ["dist"]:
            from ....stock.erebor.transforms import gb_amp_from_dist

            x[:, 0] = gb_amp_from_dist(x[:, 1] * 1e-3, x[:, 2], 1.0) / gb.A_max
        else:
            x[:, 0] = np.log(gb.A_max)
        x[:, 3] = gb.phi0_max % (2 * np.pi)
        x[:, 4] = np.cos(gb.iota_max % (np.pi))
        x[:, 5] = gb.psi_max % (np.pi)

    else:
        x_in = x_tmp[:]
        ll = gb.get_ll(
            x_in,
            acs.linear_data_arr,
            acs.linear_psd_arr,
            data_index=data_index,
            noise_index=data_index,
            data_length=acs.end_shape[0],
            data_splits=np.array([gb.gpus[0]]),
            phase_maximize=phase_maximize,
            return_cupy=True,
            # N=512,
            **waveform_kwargs,
        )

        # params_remove_in = x_in.copy()
        # params_add_in = x_in.copy()

        # params_remove_in[:, 0] *= 1e-50
        # ll_diff_2 = gb.swap_likelihood_difference(
        #     params_remove_in,
        #     params_add_in,
        #     acs.linear_data_arr,
        #     acs.linear_psd_arr,
        #     # start_freq_ind=self.xp.asarray(self.acs.start_freq_ind).astype(np.int32),
        #     data_index=data_index,
        #     noise_index=data_index,
        #     # N=N_vals,
        #     data_length=acs.data_length,
        #     data_splits=np.array([gb.gpus[0]]),
        #     phase_maximize=phase_maximize,
        #     return_cupy=True,
        #     N=256,
        #     **waveform_kwargs,
        # )

        if phase_maximize:
            x[:, 3] = (x[:, 3] - xp.angle(xp.asarray(gb.non_marg_d_h))) % (2 * np.pi)

        if return_snr:
            opt_snr = gb.h_h.real ** (1 / 2)
            return (ll, opt_snr)

    return ll


class PriorTransformFn:
    """Transform between unit-cube prior coordinates and GB :math:`(f, \\dot f)`.

    Used by :meth:`GBSpecialRJSerialSearchMCMC.setup` to draw
    uniform-in-band proposals while keeping the rest of the GB prior
    unchanged: sampling columns 1 (f0) and 2 (the third column: ``fdot``,
    or ``Mc`` on chirp-mass bases) are mapped per band group between the
    unit cube and ``[min, max]``. eryn's ``ParaEnsembleSampler`` (its
    ``prior_transform_fn``) calls :meth:`transform_to_prior_basis` and
    :meth:`adjust_logp` when it evaluates the prior; the move itself calls
    :meth:`transform_from_prior_basis` on the unit-cube start draws.

    Args:
        f_min: Per-band minimum f0, in the units of the sampled f0 column
            (mHz in the stock GB basis; the move passes band edges x 1e3).
            Array, one entry per band group.
        f_max: Per-band maximum f0, same units.
        fdot_min: Per-band minimum of the third column.
        fdot_max: Per-band maximum of the third column.
    """

    def __init__(self, f_min: float, f_max: float, fdot_min: float, fdot_max: float):
        self.f_min, self.f_max, self.fdot_min, self.fdot_max = (
            f_min,
            f_max,
            fdot_min,
            fdot_max,
        )

    def adjust_logp(self, logp, groups_running):
        """Add the (uniform) ``f`` and ``fdot`` log-density to ``logp``.

        Args:
            logp (xp.ndarray): Log-prior with a leading band-group axis,
                updated IN PLACE.
            groups_running (xp.ndarray or None): Band groups being sampled;
                None means all.

        Returns:
            xp.ndarray: ``logp``.
        """
        xp = get_array_module(self.f_min)

        if groups_running is None:
            groups_running = xp.arange(len(self.f_min))

        f_min_here = self.f_min[groups_running]
        f_max_here = self.f_max[groups_running]
        f_logpdf = np.log(1.0 / (f_max_here - f_min_here))

        fdot_min_here = self.fdot_min[groups_running]
        fdot_max_here = self.fdot_max[groups_running]
        fdot_logpdf = np.log(1.0 / (fdot_max_here - fdot_min_here))

        logp[:] += f_logpdf[:, None, None]
        logp[:] += fdot_logpdf[:, None, None]

        return logp

    def transform_to_prior_basis(self, coords, groups_running):
        """Map ``f`` / ``fdot`` columns of ``coords`` to the unit-cube basis.

        Args:
            coords (xp.ndarray): ``(ngroups, ntemps, nwalkers, ndim)``;
                columns 1 and 2 are rewritten IN PLACE.
            groups_running (xp.ndarray or None): Band groups; None means
                all.
        """
        xp = get_array_module(self.f_min)

        if groups_running is None:
            groups_running = xp.arange(len(self.f_min))

        f_min_here = self.f_min[groups_running]
        f_max_here = self.f_max[groups_running]
        coords[:, :, :, 1] = (coords[:, :, :, 1] - f_min_here[:, None, None]) / (
            f_max_here[:, None, None] - f_min_here[:, None, None]
        )

        fdot_min_here = self.fdot_min[groups_running]
        fdot_max_here = self.fdot_max[groups_running]
        coords[:, :, :, 2] = (coords[:, :, :, 2] - fdot_min_here[:, None, None]) / (
            fdot_max_here[:, None, None] - fdot_min_here[:, None, None]
        )

        return

    def transform_from_prior_basis(self, coords, groups_running):
        """Map ``f`` / ``fdot`` columns of ``coords`` from unit cube back to physical.

        Args:
            coords (xp.ndarray): ``(ngroups, ntemps, nwalkers, ndim)``;
                columns 1 and 2 are rewritten IN PLACE.
            groups_running (xp.ndarray): Band groups, one per leading row of
                ``coords`` (asserted). None is not usable here: that branch
                references an undefined ``xp``.
        """
        if groups_running is None:
            groups_running = xp.arange(len(self.f_min))

        assert groups_running.shape[0] == coords.shape[0]
        f_min_here = self.f_min[groups_running]
        f_max_here = self.f_max[groups_running]
        coords[:, :, :, 1] = (
            coords[:, :, :, 1] * (f_max_here[:, None, None] - f_min_here[:, None, None])
        ) + f_min_here[:, None, None]

        fdot_min_here = self.fdot_min[groups_running]
        fdot_max_here = self.fdot_max[groups_running]
        coords[:, :, :, 2] = (
            coords[:, :, :, 2] * (fdot_max_here[:, None, None] - fdot_min_here[:, None, None])
        ) + fdot_min_here[:, None, None]

        return

class GBSpecialRJSerialSearchMCMC(GBSpecialBase):
    """Reversible-jump GB move that runs a serial F-statistic MCMC search per band.

    Each band proposes one new GB at a time using a parallel ensemble
    sampler driven by :func:`para_log_like`, with proposals drawn from a
    band-restricted prior via :class:`PriorTransformFn`. :meth:`setup` runs
    the search and installs a GMM birth container fitted to the found
    samples as ``rj_proposal_distribution``; ``propose`` is the base
    class's.

    LEGACY FD-ONLY. :func:`para_log_like` refuses non-FD settings, the
    search raises :class:`NotImplementedError` under a multi-rank fan-out,
    and the GMM fit needs CuPy. ``recipe.build_gb_moves`` always builds it
    as the stock moves ``rj_fstat_mcmc_search`` (search list) and
    ``rj_fstat_mcmc`` (PE list), but no 9mo / 12mo stage requests either
    (they are built and never staged).

    Adds no constructor arguments: it takes exactly :class:`GBSpecialBase`'s
    (``*args`` / ``**kwargs``), with ``search_kwargs`` required to be a dict
    holding ``nwalkers``, ``ntemps``, ``shutoff_band_iteration``,
    ``shutoff_frequency_threshold``, ``burn_1``, ``nsteps_1``,
    ``snr_threshold``, ``burn_2`` and ``nsteps_2``.

    Attributes:
        comm_info: Class-level placeholder, None.
        found_source_in_band (np.ndarray): Per-call history of which band
            groups found a source (set by :meth:`setup`), used to shut
            bands that found nothing for ``shutoff_band_iteration`` calls.
    """
    comm_info = None

    def _third_col_search_bounds(self, f0_max):
        """(min, max) arrays for the sampling-basis third column vs f0_max.

        Legacy fdot basis: the f-dependent ``get_fdot_mojito`` envelopes.
        Chirp-mass basis: the flat ``m_chirp_lims`` box (the F-stat search
        maximizes over the whole chirp-mass range) -- read off the run's Mc
        prior (GMM ``mc_lims`` or the uniform's bounds). Fixing the third
        column to the RIGHT quantity is the pre-existing chirp-mass search
        bug (fdot bounds were being written into the Mc slot).

        Args:
            f0_max (np.ndarray): Upper band edges (Hz), one per band group.

        Returns:
            tuple[np.ndarray, np.ndarray]: ``(min, max)`` per band group.
        """
        if _gb_sampling_third_name(self) != "Mc":
            return get_fdot_mojito(f0_max, sign="-"), get_fdot_mojito(f0_max, sign="+")
        pr = self.priors[self.branch_name].priors_in
        gmm = pr.get(("f0", "Mc")) or two_group_prior(self.priors[self.branch_name])
        if gmm is not None and getattr(gmm, "mc_lims", None) is not None:
            lo, hi = gmm.mc_lims
        elif "Mc" in pr:
            lo, hi = float(pr["Mc"].minimum), float(pr["Mc"].maximum)
        else:
            lo, hi = 0.001, 1.0
        return np.full_like(f0_max, float(lo)), np.full_like(f0_max, float(hi))

    def _band_restricted_priors_in(self, priors_global):
        """priors_in with the f0 + third columns swapped for unit-cube uniforms.

        Preserves the run's column layout (string-key column = dict
        insertion order): the joint ``("f0", "Mc")`` GMM (or the legacy
        single ``f0``/``fdot`` keys) is replaced IN PLACE by two
        band-restricted unit-cube singles, so ``PriorTransformFn`` maps
        columns 1 and 2 back to physical. Every other prior -- crucially the
        9th ``fdot_astro_ratio`` U[-M, M] -- is carried through unchanged.

        Args:
            priors_global (dict): ``{branch_name: ProbDistContainer}``.

        Returns:
            dict: The new ``priors_in`` mapping.
        """
        third = _gb_sampling_third_name(self)
        uc = self.backend.uses_cupy
        src = without_groups(deepcopy(priors_global)[self.branch_name].priors_in, uc)
        out = {}
        for key, dist in src.items():
            if key in ("f0", "fdot", "Mc", ("f0", "Mc"), ("f0", "fdot")):
                # Emit the two band-restricted singles once, at the position
                # of the first f0/third key (keeps columns 1 and 2).
                if "f0" not in out:
                    out["f0"] = UniformDistribution(0.0, 1.0, use_cupy=uc)
                    out[third] = UniformDistribution(0.0, 1.0, use_cupy=uc)
            else:
                out[key] = dist
        return out

    def setup(self, model, branches):
        """Run the two-stage band search and install its GMM birth container.

        Against the residual of the local max-lnL walker: stage 1 is an
        F-stat ParaEnsemble MCMC per active band group (amplitude, phi0,
        cos_iota, psi and ``fdot_astro_ratio`` held off, the extrinsics
        analytically maximized); groups whose minimum optimal SNR exceeds
        ``snr_threshold`` go to stage 2, a full-likelihood refinement; the
        stage-2 samples are fitted by
        :func:`~lisatools.sampling.gmm.fit_gb_gmm_rj_container` and installed
        as ``rj_proposal_distribution``. After ``shutoff_band_iteration``
        calls, bands that found nothing in that many calls (above
        ``shutoff_frequency_threshold``, when set) are dropped, and when
        every band is dropped the prior becomes the birth distribution.
        Returns early, keeping the previous distribution, when nothing is
        found or the GMM fit is skipped. Sets ``self.gb.d_d`` as a side
        effect.

        Args:
            model: The engine model (its ACA must be FD).
            branches (dict): The state's branches.

        Raises:
            NotImplementedError: Under a multi-rank fan-out.
        """
        if getattr(self, "fanout_active", False):
            raise NotImplementedError(
                f"{type(self).__name__} (FD dev-search path, scalar-walker "
                "ParaEnsembleSampler) is not ported to several compute ranks; "
                "run with one compute rank or GF_LEGACY_RANK_LAYOUT=1"
            )
        assert isinstance(self.search_kwargs, dict)
        nwalkers: int = self.search_kwargs["nwalkers"]
        ntemps: int = self.search_kwargs["ntemps"]
        shutoff_band_iteration: int = self.search_kwargs["shutoff_band_iteration"]
        shutoff_frequency_threshold: float = self.search_kwargs["shutoff_frequency_threshold"]
        burn_1: int = self.search_kwargs["burn_1"]
        nsteps_1: int = self.search_kwargs["nsteps_1"]
        snr_threshold: float = self.search_kwargs["snr_threshold"]
        burn_2: int = self.search_kwargs["burn_2"]
        nsteps_2: int = self.search_kwargs["nsteps_2"]

        # run paraensemble MCMC.
        max_logl_walker = np.argmax(model.analysis_container_arr.likelihood()).item()
        self.gb.d_d = model.analysis_container_arr.inner_product()[max_logl_walker] # 0.0
        ndim = branches[self.branch_name].ndim
        priors_global = self.priors if not self.backend.uses_cuda else self.gpu_priors            

        if self.num_bands == 1:
            f0_max = self.band_edges[1:]
            f0_min = self.band_edges[:-1]
        else:
            f0_max = self.band_edges[2:-1]
            f0_min = self.band_edges[1:-2]

        # logic to shutoff bands #? Think about how this should change when we change SNR_thresh and with changing noise
        if self.num_proposals >= shutoff_band_iteration:
            bands_to_shutoff = np.all(~self.found_source_in_band[-shutoff_band_iteration:, :], axis=0)

            if shutoff_frequency_threshold is not None:
                min_freqs = getattr(f0_min, "get")() if hasattr(f0_min, "get") else f0_min
                freq_mask = min_freqs >= shutoff_frequency_threshold
                bands_to_shutoff = bands_to_shutoff & freq_mask

            if np.all(bands_to_shutoff):
                logger.info(f"No sources found across all bands for {shutoff_band_iteration} iterations, reverting to priors")
                self.rj_proposal_distribution = priors_global
                return

            else:
                shutoff_mask = ~bands_to_shutoff
                f0_max = f0_max[shutoff_mask]
                f0_min = f0_min[shutoff_mask]
                ngroups = np.sum(shutoff_mask)

        else:
            ngroups = max(1, self.num_bands - 2)
            assert f0_max.shape[0] == ngroups
            assert f0_min.shape[0] == ngroups
            bands_to_shutoff = None

        logger.info(f"The current number of active bands is {ngroups}")

        # Band-restricted proposal bounds for the f0 + third columns. The
        # third column is fdot (legacy basis) or Mc (chirp-mass): its
        # PriorTransformFn range must match what it actually holds --
        # f-dependent fdot envelopes vs the flat chirp-mass box (the latter
        # was the pre-existing chirp-mass search bug). The 9th
        # fdot_astro_ratio column keeps its real U[-M, M] prior untouched
        # (drawn from prior, not band-remapped).
        third_min, third_max = self._third_col_search_bounds(f0_max)

        priors_in = self._band_restricted_priors_in(priors_global)
        _band_prior = ProbDistContainer(
            priors_in, return_gpu=True, use_cupy=self.backend.uses_cupy
        )
        if _gb_use_distance(self):
            # The ("dist","alpha","sin_delta") joint grabbed consecutive
            # columns by insertion order; remap by name to the real basis
            # (dist->0, alpha->6, sin_delta->7; f0/Mc singles at 1/2).
            _band_prior.reset_key_order(list(self.transform_fn.input_basis))
        priors = {self.branch_name: _band_prior}
        start_params = priors[self.branch_name].rvs(size=(ngroups, ntemps, nwalkers))
        prior_transform_fn = PriorTransformFn(f0_min * 1e3, f0_max * 1e3, third_min, third_max)
        prior_transform_fn.transform_from_prior_basis(start_params, self.xp.arange(ngroups))

        #? print("phase maximizing here right now (?)")
        ll_args = (
            self.gb,
            model.analysis_container_arr,
            max_logl_walker,
            self.parameter_transforms,
            True,  # self.phase_maximize,
            self.waveform_kwargs,
        )

        ll_args_2 = (
            self.gb,
            model.analysis_container_arr,
            max_logl_walker,
            self.parameter_transforms,
            self.phase_maximize, # False, #
            self.waveform_kwargs,
        )

        # test_ll = para_log_like(
        #     test_params,
        #     *ll_args
        # )

        # Stage 1 (F-stat MCMC): search f0 + intrinsic sky; A/phi0/cos_iota/
        # psi are analytically maximized (off). The fdot_astro_ratio column
        # (if present) is ALSO off -- the F-stat is exactly flat along the
        # (Mc, ratio) split, so it is held at its prior-drawn birth value
        # and refined by stage 2 / the in-model stretch.
        gibbs_sampling_setup = np.ones(ndim, dtype=bool)
        _off = [0, 3, 4, 5]
        if self._fdot_astro_col is not None:
            _off.append(self._fdot_astro_col)
        gibbs_sampling_setup[np.array(_off)] = False
        from eryn.paraensemble import ParaEnsembleSampler

        para_sampler = ParaEnsembleSampler(
            ndim,
            nwalkers,
            ngroups,
            para_log_like,
            priors,
            tempering_kwargs=dict(ntemps=ntemps, Tmax=np.inf),
            args=ll_args,
            # kwargs: dict = {},
            gpu=self.gb.gpus[0],
            periodic=self.periodic,
            # backend: ParaBackend = None,  # add ParaHDFBackend
            # update_fn: Callable = None,
            # update_iterations=-1,
            # stopping_fn: Callable = None,
            # stopping_iterations: int=-1,
            prior_transform_fn=prior_transform_fn,
            name=self.branch_name,
            gibbs_sampling_setup=gibbs_sampling_setup,
            # provide_supplemental=False,
        )

        from eryn.state import ParaState

        state = ParaState({self.branch_name: start_params}, groups_running=self.xp.ones(ngroups, dtype=bool))
        state.log_prior = para_sampler.compute_log_prior(state.branches_coords)
        state.log_like = para_sampler.compute_log_like(state.branches_coords, logp=state.log_prior)

        para_sampler.run_mcmc(state, nsteps_1, burn=burn_1, progress=getattr(self, "progress", False))

        samples = self.xp.asarray(para_sampler.get_chain()[:, :, 0])
        # Diagnostics disabled (stft_tof): computed-but-unused and each costs
        # a full likelihood sweep over all samples.
        # check_ll = para_sampler.get_log_like()[:, :, 0]
        # sample_ll = asnumpy(
        #     para_log_like(samples.reshape(-1, 8), *ll_args).reshape(samples.shape[:-1])
        # )

        # check_real_ll_phase_maximized = asnumpy(
        #     para_log_like(samples.reshape(-1, 8), *ll_args, fstat=False)
        #     .reshape(samples.shape[:-1])
        # )
        check_real_ll, opt_snr = para_log_like(
            samples.reshape(-1, samples.shape[-1]), *ll_args_2, fstat=False, return_snr=True
        )
        check_real_ll = asnumpy(check_real_ll.reshape(samples.shape[:-1]))
        opt_snr = asnumpy(opt_snr.reshape(samples.shape[:-1]))

        # np.save("opt_snr_from_ldc_parasampler_check.npy", opt_snr)
        # np.save("samples_from_ldc_parasampler_check.npy", samples)

        # TODO: make cut adjustable
        groups_running_now = opt_snr.min(axis=(0, 2)) > snr_threshold

        if self.num_proposals == 0:
            self.found_source_in_band = groups_running_now
        else:
            if bands_to_shutoff is None:
                self.found_source_in_band = np.vstack([self.found_source_in_band, groups_running_now])
            else:
                shutoff_temp = np.zeros(self.found_source_in_band.shape[1], dtype=bool)
                shutoff_temp[~bands_to_shutoff] = groups_running_now
                self.found_source_in_band = np.vstack([self.found_source_in_band, shutoff_temp])

        logger.info(f"Found a source in {groups_running_now.sum()} out of {groups_running_now.shape[0]} active bands")
        if not np.any(groups_running_now):
            logger.info("Did not find any new sources.")
            return

        start_params_2 = np.tile(samples[-1][groups_running_now, None], (1, ntemps, 1, 1))
        # Maybe not start from maximized values?
        # Stage 2 (full-likelihood refine): sample all columns INCLUDING
        # fdot_astro_ratio (it explores the degenerate (Mc, ratio) ridge
        # here); only phi0 drops out when phase-maximizing.
        gibbs_sampling_setup_2 = np.ones(ndim, dtype=bool)
        if ll_args_2[4]: # phase_maximization
            gibbs_sampling_setup_2[np.array([3])] = False

        prior_transform_fn_2 = PriorTransformFn(
            f0_min[groups_running_now] * 1e3,
            f0_max[groups_running_now] * 1e3,
            third_min[groups_running_now],
            third_max[groups_running_now],
        )
        ngroups_2 = groups_running_now.sum().item()
        # prior_transform_fn_2.transform_from_prior_basis(start_params_2, self.xp.arange(ngroups_2))

        para_sampler_2 = ParaEnsembleSampler(
            ndim,
            nwalkers,
            ngroups_2,
            para_log_like,
            priors,
            tempering_kwargs=dict(ntemps=ntemps, Tmax=np.inf),
            args=ll_args_2,
            kwargs=dict(fstat=False),
            gpu=self.gb.gpus[0],
            periodic=self.periodic,
            # backend: ParaBackend = None,  # add ParaHDFBackend
            # update_fn: Callable = None,
            # update_iterations=-1,
            # stopping_fn: Callable = None,
            # stopping_iterations: int=-1,
            prior_transform_fn=prior_transform_fn_2,
            name=self.branch_name,
            gibbs_sampling_setup=gibbs_sampling_setup_2,
            # provide_supplemental=False,
        )

        new_state = ParaState(
            {self.branch_name: start_params_2}, groups_running=self.xp.ones(ngroups_2, dtype=bool)
        )
        new_state.log_prior = para_sampler_2.compute_log_prior(new_state.branches_coords)
        new_state.log_like = para_sampler_2.compute_log_like(
            new_state.branches_coords, logp=new_state.log_prior
        )

        n_out = int((~self.xp.isfinite(new_state.log_prior)).sum())
        if n_out:
            raise ValueError(
                f"[{self.name}] serial search, second stage: {n_out} of "
                f"{new_state.log_prior.size} starting points have no finite prior.")

        para_sampler_2.run_mcmc(new_state, nsteps_2, burn=burn_2, progress=getattr(self, "progress", False))

        samples_2 = self.xp.asarray(para_sampler_2.get_chain()[:, :, 0])
        # check_ll_2 = para_sampler_2.get_log_like()[:, :, 0]

        # Diagnostics disabled (stft_tof): computed-but-unused likelihood sweeps.
        # check_real_ll_phase_maximized_2 = asnumpy(
        #     para_log_like(samples_2.reshape(-1, 8), *ll_args, fstat=False)
        #     .reshape(samples_2.shape[:-1])
        # )
        # check_real_ll_2 = asnumpy(
        #     para_log_like(samples_2.reshape(-1, 8), *ll_args_2, fstat=False)
        #     .reshape(samples_2.shape[:-1])
        # )

        samples_2 = samples_2.transpose(1, 0, 2, 3)
        # np.save("/workspace/rrondeel/erebor/testing/highf_gb/search2_samples_check.npy", samples_2)

        st = time.perf_counter()
        samples_2_tmp = samples_2.reshape(samples_2.shape[0], -1, samples_2.shape[-1])[
            :, :, np.array([0, 1, 2, 4, 6, 7])
        ]

        # Standalone samples -> batched-GMM-container entry point (guards +
        # vec_fit_gmm_min_bic + basis-aware container assembly live there).
        try:
            rj_dist = fit_gb_gmm_rj_container(
                samples_2_tmp,
                use_chirp_mass=_gb_sampling_third_name(self) == "Mc",
                use_cupy=True,
                gpu=self.xp.cuda.runtime.getDevice(),
                fdot_astro_ratio_max=_gb_fdot_astro_ratio_max(self),
                use_distance=_gb_use_distance(self),
            )
        except ValueError as e:
            logger.warning(f"GB search GMM fit skipped: {e}")
            return

        logger.info(
            f"Runtime of GPU GMM FIT: {round(time.perf_counter() - st, 3)} seconds"
        )
        self.rj_proposal_distribution = {self.branch_name: rj_dist}


# ===========================================================================
# rj_para_search_pe: the parallel residual search, modernised (user ruling
# 2026-10-16; lisatools.globalfit.warmstart.para_search, docs/gb-para-search.md)
# ===========================================================================
def _para_mc_lims(move):
    """The search box of the third column: the run's chirp-mass box.

    The old move's ``_third_col_search_bounds`` (chirp-mass basis): the joint
    ``("f0", "Mc")`` prior's ``mc_lims``, else the ``Mc`` uniform's bounds,
    else ``(0.001, 1.0)``. Used by :meth:`GBParaSearchRJMove._para_builder`
    (``GB_PARA_SEARCH=1`` only).

    Args:
        move: A GB move (``priors`` and ``branch_name`` are read).

    Returns:
        tuple[float, float]: ``(Mc_min, Mc_max)``.
    """
    pr = move.priors[move.branch_name].priors_in
    gmm = pr.get(("f0", "Mc")) or two_group_prior(move.priors[move.branch_name])
    if gmm is not None and getattr(gmm, "mc_lims", None) is not None:
        lo, hi = gmm.mc_lims
    elif "Mc" in pr:
        lo, hi = float(pr["Mc"].minimum), float(pr["Mc"].maximum)
    else:
        lo, hi = 0.001, 1.0
    return float(lo), float(hi)


def _make_move_para_scorer(move, model, row, mode):
    """A :class:`~lisatools.globalfit.warmstart.para_search.ResidualScorer`
    whose three entry points go through the move's band-engine ROUTERS, so a
    multi-shard ACA (several GPUs on one rank) is scored on the shard that
    owns the row: ``_RoutedBandEngine.route_fstat_ll`` (exact chunked F-stat),
    ``route_sighet_fstat`` (the shared-reference scorer) and the parent
    engine's ``get_ll`` inside ``exact_scoring`` (the chunked full likelihood
    even if a sig-het in-model reference were still built). ``row`` is the
    walker's row of THIS process's ACA. Used by
    :meth:`GBParaSearchRJMove._para_builder` (``GB_PARA_SEARCH=1`` only).

    Args:
        move: The GB move (its comp, likelihood engine and waveform kwargs).
        model: This rank's engine model (its ACA is the scorer's holder).
        row (int): The walker's ACA row.
        mode (str): The scorer mode (``ParaSearchConfig.scorer``).

    Returns:
        ResidualScorer: The routed scorer.
    """
    from lisatools.globalfit.warmstart.para_search import ResidualScorer

    class _Scorer(ResidualScorer):
        """``ResidualScorer`` whose entry points route through the band engine."""

        def fstat_exact(self, P):
            """Exact chunked F-stat of rows ``P`` (routed per shard)."""
            n = int(P.shape[0])
            self.n_fstat += n
            di = self._di(n, self.row)
            return _RoutedBandEngine.route_fstat_ll(
                self.chunked, "get_fstat_ll_wdm", self.holder, P,
                data_index=di, noise_index=di, convert_to_ra_dec=False)

        def _sighet_call(self, f0_lims_hz):
            """The shared-reference sig-het F-stat scorer over ``f0_lims_hz``."""
            return _RoutedBandEngine.route_sighet_fstat(
                self.sighet, self.holder, xp=self.xp, Tobs=self.tobs,
                f0_lims_hz=(float(f0_lims_hz[0]), float(f0_lims_hz[-1])),
                data_index=self.row, noise_index=self.noise_row)

        def full(self, P):
            """``(d_h, h_h)`` of rows ``P`` from the chunked full likelihood."""
            xp = self.xp
            n = int(P.shape[0])
            self.n_full += n
            eng = move._likelihood_engine
            d_h = xp.empty(n)
            h_h = xp.empty(n)
            for s in range(0, n, self.batch):
                e = min(s + self.batch, n)
                di = self._di(e - s, self.row)
                with eng.exact_scoring():
                    eng.get_ll(self.holder, P[s:e], data_index=di, noise_index=di,
                               N_vals=None, waveform_kwargs=move.waveform_kwargs)
                d_h[s:e] = xp.asarray(eng.d_h_out).real
                h_h[s:e] = xp.asarray(eng.h_h_out).real
            return d_h, h_h

    comp = move.gb_wdm_comp
    chunked = getattr(comp, "chunked", comp)
    sig = comp if hasattr(comp, "setup_fstat_references") else None
    return _Scorer(chunked, model.analysis_container_arr, row=int(row),
                   sighet=sig, tobs=move._para_tobs(), mode=mode)


class GBParaSearchRJMove(GBSpecialRJPriorMove):
    """``rj_para_search_pe``: RJ births from the run's own per-walker residual search.

    User ruling 2026-10-16 (Mike, verbatim in docs/gb-para-search.md): one GB
    per sub-band per cold walker, a parallel-tempered fixed-dimension MCMC per
    (walker, band) on the walker's OWN residual to per-band convergence in max
    lnL, the finds above opt SNR 5 turned into GMMs, combined over the four
    walkers into one birth mixture, which this move then samples from. The
    search itself is :mod:`lisatools.globalfit.warmstart.para_search`; this
    class is the WIRING:

    * ``setup()`` (HEAD / single process, every propose): PE stages only
      (any other stage: the move proposes nothing); poll the epoch root and
      adopt the newest COMPLETE epoch FIRST; then, when a build is due (no
      epoch has ever been built, or ``GB_PARA_SEARCH_EVERY_PE`` PE iterations
      since the last build on the journaled clock), BUILD: one
      ``gb_para_search`` fan-out command, every compute rank searching every
      walker row of its own ACA (the head included; single process: the head
      searches all walkers), the head merging the replies and writing
      ``epoch_NNNN/parasearch.npz`` + ``DONE.json``. The epoch built here is
      NOT adopted by this propose (the one-draw lag of the self refit, same
      reason: never draw from a container fitted on the current state); the
      next draw's poll adopts it. With no epoch held the move proposes
      nothing this iteration.
    * the propose payload ships ``"para_search": {"epoch": k}``; each rank
      loads exactly that epoch (``_para_search_apply``), never polling.
    * births and every density come from
      :class:`~lisatools.globalfit.warmstart.para_search.ParaSearchHolder`
      (a ``WarmStartComponents`` of the epoch, observable basis,
      ``circ_images`` > 0 for exact PE densities). Constructed like
      ``rj_warm_pe`` (``use_prior_removal=False``, ``pe_extrinsic_draw=False``,
      the PE overrides), by ``recipe.build_gb_moves`` when ``GB_PARA_SEARCH=1``.

    Refuses the ``GF_GPU_ROUTING=1`` replica layout (several ranks per walker
    block) at ``install_walker_fanout``: v1 searches each walker on the rank
    that owns its whole residual.

    A documented, DEFAULT-OFF option (``gb.para_search`` /
    ``GB_PARA_SEARCH=1``; unset in the 9mo / 12mo launchers, so this move
    is not built there). ``recipe.build_gb_moves`` requires the 9-column GB
    basis, passes ``rj_proposal_distribution=None``, ``is_rj_prop=True``,
    ``name="rj_para_search_pe"`` and the arguments below; the PE draw share
    is ``GB_PE_RJ_PARA_FRACTION``. The search knobs are the
    ``GB_PARA_SEARCH_*`` fields of
    :class:`~lisatools.globalfit.warmstart.para_search.ParaSearchConfig`
    (``GB_PARA_SEARCH_EVERY_PE`` the build cadence in PE iterations, the
    chain counts, SNR floor, convergence window, scorer, ...); see
    ``docs/gb-para-search.md``.

    Args:
        *args: Forwarded to :class:`GBSpecialRJPriorMove` /
            :class:`GBSpecialBase`.
        para_search_cfg (ParaSearchConfig, optional): The search settings;
            None reads ``ParaSearchConfig.from_env()``. Default None.
        para_search_root (str, optional): The epoch root
            (``<run_dir>/warmstart/parasearch`` from the recipe); None makes
            :meth:`setup` propose nothing. Default None.
        para_search_load_kwargs (dict, optional): Forwarded to the
            :class:`~lisatools.globalfit.warmstart.para_search.ParaSearchHolder`
            epoch loads (floor box, ``floor_eps``, ``circ_images``, ...).
            Default None.
        para_search_seed (int, optional): Per-rank build seed (the per-walker
            search seeds and the container seeds derive from it). Default
            None.
        para_search_tag (int, optional): Seed-domain tag of the container
            seeds. Default 0.
        **kwargs: Forwarded to :class:`GBSpecialBase`.
    """

    def __init__(self, *args, para_search_cfg=None, para_search_root=None,
                 para_search_load_kwargs=None, para_search_seed=None,
                 para_search_tag=0, **kwargs):
        from lisatools.globalfit.warmstart.para_search import (
            ParaSearchConfig,
            ParaSearchHolder,
        )

        super().__init__(*args, **kwargs)
        self._para_search_cfg = (ParaSearchConfig.from_env()
                                 if para_search_cfg is None else para_search_cfg)
        self._para_search_root = (None if para_search_root is None
                                  else str(para_search_root))
        self._para_holder = ParaSearchHolder(
            epoch_root=self._para_search_root or "",
            load_kwargs=dict(para_search_load_kwargs or {}),
            build_seed=para_search_seed, tag=int(para_search_tag),
            name=str(getattr(self, "name", "rj_para_search_pe")))
        self._para_build_seed = para_search_seed
        self._para_clock = None
        self._para_last_attempt = None
        self._para_search_directive = None
        self._para_stage_warned = False
        self._para_epochs_built = 0

    # ---- wiring ----------------------------------------------------------
    def install_walker_fanout(self, curr):
        """Bind the fan-out as the base class does, refusing the replica layout.

        Args:
            curr: The built global-fit setup.

        Raises:
            NotImplementedError: Under the ``GF_GPU_ROUTING=1`` replica
                layout (several compute ranks per walker block).
        """
        super().install_walker_fanout(curr)
        if self.fanout_active and self._replica_active():
            raise NotImplementedError(
                f"{self.name}: the GB parallel residual search (GB_PARA_SEARCH=1) "
                "does not support the GF_GPU_ROUTING=1 replica layout (several "
                "compute ranks per walker block) in v1: each walker's residual "
                "is searched on the ONE rank that holds it. Unset GB_PARA_SEARCH "
                "or GF_GPU_ROUTING (docs/gb-para-search.md).")

    def _para_tobs(self) -> float:
        """Observation time (s): the basis settings' ``Tobs``, else ``1 / df``."""
        bs = getattr(self, "_basis_settings", None)
        if bs is not None and getattr(bs, "Tobs", None):
            return float(bs.Tobs)
        return 1.0 / float(self.df)

    def _para_rank(self):
        """This process's rank (0 single-process)."""
        return 0 if self.gf_rank is None else int(self.gf_rank)

    def _para_log_tag(self, w):
        """``"rank R walker W"`` log prefix for walker ``w``."""
        return f"rank {self._para_rank()} walker {int(w)}"

    def _para_search_apply(self, directive):
        """COMPUTE RANK: hold exactly the head's epoch for this propose.

        Overrides the base no-op; called by
        :meth:`GBSpecialBase._gb_serve_run_proposal` before the sorter is
        built. Sets ``rj_proposal_distribution`` to the holder, or None when
        no epoch is held.

        Args:
            directive (dict or None): The payload's ``para_search`` entry
                (``{"epoch": k}``).
        """
        self._para_holder.apply_directive(directive, rank=self._para_rank())
        self.rj_proposal_distribution = (
            None if self._para_holder.epoch is None
            else {self.branch_name: self._para_holder})

    def _para_search_note(self, sp):
        """Credit the propose's RJ split census to the holder.

        Args:
            sp (dict): The RJ split census (from :meth:`run_proposal`).
        """
        self._para_holder.note_census(sp, move_name=self.name,
                                      rank=self._para_rank())

    # ---- the clock -------------------------------------------------------
    def _para_tick(self) -> int:
        """Advance and return the build clock (journaled under the epoch root).

        A :class:`~lisatools.globalfit.warmstart.para_search.ParaSearchClock`
        ticked with this move's ``gf_iteration`` stamp.

        Returns:
            int: The clock value.
        """
        from lisatools.globalfit.warmstart.para_search import ParaSearchClock

        if self._para_clock is None:
            self._para_clock = ParaSearchClock(self._para_search_root)
        return self._para_clock.tick(getattr(self, "gf_iteration", None))

    def _para_last_build_clock(self):
        """``built_at_clock`` of the newest epoch with a manifest (complete or
        a zero-source build), else ``None`` (never built)."""
        from lisatools.globalfit.warmstart.self_refit import (
            MANIFEST,
            epoch_dir,
            list_epochs,
        )

        for k in reversed(list_epochs(self._para_search_root)):
            try:
                with open(os.path.join(epoch_dir(self._para_search_root, k),
                                       MANIFEST)) as fh:
                    man = json.load(fh)
                return float(man.get("built_at_clock", -np.inf))
            except (OSError, ValueError, TypeError):
                continue
        return None

    def _para_build_due(self, clock) -> bool:
        """Is a new epoch build due at ``clock``?

        True on the run's first entry (nothing ever built or attempted);
        otherwise when ``GB_PARA_SEARCH_EVERY_PE`` (``every_pe``, > 0) clock
        ticks have passed since the later of the newest manifest's
        ``built_at_clock`` and this process's last attempt.

        Args:
            clock (int): The current build clock.

        Returns:
            bool: Whether to build.
        """
        every = int(self._para_search_cfg.every_pe)
        last = self._para_last_build_clock()
        if self._para_last_attempt is not None:
            last = (self._para_last_attempt if last is None
                    else max(last, self._para_last_attempt))
        if last is None:
            return True                         # the run's first entry
        if every <= 0:
            return False
        return clock - last >= every

    # ---- setup: poll, maybe build, choose ---------------------------------
    def setup(self, model, branches):
        """Poll, maybe build, and choose this propose's container (HEAD).

        See the class docstring: outside a PE stage (or without an epoch
        root) the move proposes nothing (warned once); otherwise the newest
        complete epoch is adopted first, a due build
        (:meth:`_para_build_due`) runs :meth:`_para_build`, and the held
        epoch (if any) becomes ``rj_proposal_distribution`` with its
        directive stored on ``_para_search_directive`` for the rank
        payload.

        Args:
            model: The head's engine model.
            branches (dict): The state's branches (not read).
        """
        from lisatools.globalfit.warmstart.para_search import para_search_stage_ok

        holder = self._para_holder
        self._para_search_directive = None
        kind = getattr(self, "gf_stage_kind", None)
        stage = getattr(self, "gf_stage_name", None)
        if not self._para_search_root or not para_search_stage_ok(kind, stage):
            if not self._para_stage_warned:
                self._para_stage_warned = True
                logger.warning(
                    "[GB_PARA_SEARCH %s] stage %s (kind %s): PE stages only in v1 "
                    "-- this move proposes nothing here.", self.name, stage, kind)
            self.rj_proposal_distribution = None
            return
        holder.poll(rank=self._para_rank())       # adopt BEFORE any build
        clock = self._para_tick()
        if self._para_build_due(clock):
            self._para_build(model, clock, stage)
        if holder.epoch is None:
            logger.info("[GB_PARA_SEARCH %s] no complete epoch held yet: this "
                        "propose draws nothing (clock %d).", self.name, clock)
            self.rj_proposal_distribution = None
            return
        self.rj_proposal_distribution = {self.branch_name: holder}
        self._para_search_directive = holder.directive()

    # ---- the build ---------------------------------------------------------
    def _para_walker_seeds(self, k, w0, w1):
        """Per-walker search seeds of epoch ``k`` for walkers ``[w0, w1)``.

        Returns:
            list[int]: ``SeedSequence([base, k, w])`` uint32 seeds (base 0
            without a build seed).
        """
        base = 0 if self._para_build_seed is None else int(self._para_build_seed)
        return [int(np.random.SeedSequence([base, int(k), int(w)])
                    .generate_state(1, dtype=np.uint32)[0]) for w in range(w0, w1)]

    def _para_build(self, model, clock, stage):
        """Build the next epoch: search every walker, merge, write ``epoch_NNNN``.

        Under the fan-out one ``gb_para_search`` command
        (:data:`GB_PARA_SEARCH_OP`) has every compute rank search its own
        walker rows (:meth:`_gb_serve_para_search`); single process the head
        searches all walkers. The head merges the finds (``merge_finds``),
        writes the epoch npz and ``DONE.json`` (``write_epoch``), fsyncs the
        npz and prunes old epochs. Never raises: a failed build is logged
        and the held epoch is kept (the next attempt waits ``every_pe``).

        Args:
            model: The head's engine model.
            clock (int): The build clock (stamped as ``built_at_clock``).
            stage (str): The stage name, for the manifest.
        """
        from lisatools.globalfit.warmstart.para_search import (
            merge_finds,
            write_epoch,
        )
        from lisatools.globalfit.warmstart.self_refit import (
            epoch_dir,
            next_epoch_index,
            prune_epochs,
        )

        root = self._para_search_root
        os.makedirs(root, exist_ok=True)
        k = next_epoch_index(root)
        d = epoch_dir(root, k)
        os.makedirs(d, exist_ok=True)
        self._para_last_attempt = float(clock)
        cfg = self._para_search_cfg
        t0 = time.perf_counter()
        nw_total = int(self.nwalkers)
        try:
            if self.fanout_active:
                def _payload(rank, w0, w1):
                    """The ``gb_para_search`` payload of one rank's walker block."""
                    return {"epoch": int(k), "w0": int(w0), "w1": int(w1),
                            "cfg": cfg.as_dict(),
                            "seeds": self._para_walker_seeds(k, w0, w1)}

                replies, _tok = self._fanout_cmd(GB_PARA_SEARCH_OP, _payload, model)
                reps = [replies[r] for r in sorted(replies)]
            else:
                reps = [self._gb_serve_para_search(
                    {"epoch": int(k), "w0": 0, "w1": nw_total,
                     "cfg": cfg.as_dict(),
                     "seeds": self._para_walker_seeds(k, 0, nw_total)},
                    None, model)]
            t_ranks = time.perf_counter() - t0
            walker_finds, errors = [], []
            for rep in reps:
                walker_finds.extend((rep or {}).get("finds") or [])
                errors.extend((rep or {}).get("errors") or [])
            if not walker_finds:
                raise RuntimeError(f"no walker finished its search ({errors})")
            tobs = self._para_tobs()
            sources = merge_finds(walker_finds, tobs=tobs,
                                  radius_bins=float(cfg.split_bins), seed=int(k))
            gpu = None
            if self.backend.uses_cupy:
                try:
                    gpu = int(self.xp.cuda.runtime.getDevice())
                except Exception:                      # noqa: BLE001
                    gpu = None
            man = write_epoch(
                d, sources, walker_finds, tobs=tobs, transform_fn=self.transform_fn,
                gmm_gpu=gpu, seed=int(k) + 7,
                manifest_extra=dict(
                    epoch=int(k), built_at_clock=float(clock), stage=str(stage),
                    built_at_iteration=getattr(self, "gf_iteration", None),
                    knobs=cfg.as_dict(), errors=errors, rank_wall=t_ranks,
                    n_compute=(1 if not self.fanout_active
                               else int(self.fanout.layout.n_compute))))
            if man is not None:
                npz = os.path.join(d, man["npz"])
                with open(npz, "rb") as fh:               # shared-FS barrier
                    os.fsync(fh.fileno())
            n_finds = int(sum(int(r["n_finds"]) for r in walker_finds))
            logger.info(
                "[GB_PARA_SEARCH] epoch %d built: %d walkers, %d finds -> %d "
                "components after de-dup (%d sources; %d rank error(s)), npz %s "
                "in %.1f s (ranks %.1f s, head merge + GMM %.1f s); adopted at "
                "the NEXT draw of %s", k, len(walker_finds), n_finds,
                0 if man is None else int(man["n_components"]), len(sources),
                len(errors), "none (0 sources)" if man is None
                else os.path.join(d, man["npz"]), time.perf_counter() - t0,
                t_ranks, time.perf_counter() - t0 - t_ranks, self.name)
            self._para_epochs_built += 1
            try:
                n_p, n_b = prune_epochs(root)
                if n_p:
                    logger.info("[GB_PARA_SEARCH] pruned %d older epoch(s) "
                                "(%.1f MB)", n_p, n_b / 1e6)
            except Exception:                              # noqa: BLE001
                pass
        except Exception as exc:                           # noqa: BLE001
            logger.error(
                "[GB_PARA_SEARCH] epoch %d build FAILED (%s: %s); keeping epoch "
                "%s, next attempt in %d PE iterations.", k, type(exc).__name__,
                exc, self._para_holder.epoch, int(cfg.every_pe), exc_info=True)

    # ---- the rank body -----------------------------------------------------
    def _para_builder(self, model, row, cfg):
        """The search builder (``warmstart.para_search.ParaSearchBuilder``) for one ACA row.

        Built with the band-restricted search prior, the move's routed
        scorer (:func:`_make_move_para_scorer`), the band edges, the run's
        chirp-mass box (:func:`_para_mc_lims`) and ``fdot_astro_ratio``
        bound, over the interior band span.

        Args:
            model: This rank's engine model.
            row (int): The walker's row in this process's ACA.
            cfg (ParaSearchConfig): The search settings.

        Returns:
            ParaSearchBuilder: Ready to ``run``.
        """
        from lisatools.globalfit.warmstart.para_search import (
            ParaSearchBuilder,
            band_restricted_priors_in,
            build_search_prior,
        )

        uc = bool(self.backend.uses_cupy)
        priors_global = self.priors if not self.backend.uses_cuda else self.gpu_priors
        prior = build_search_prior(
            band_restricted_priors_in(priors_global[self.branch_name].priors_in,
                                      use_cupy=uc),
            input_basis=list(self.transform_fn.input_basis), use_cupy=uc)
        scorer = _make_move_para_scorer(self, model, row, cfg.scorer)
        edges = _to_numpy(self.band_edges)
        lims = (edges[1], edges[-2]) if len(edges) >= 4 else (edges[0], edges[-1])
        gpu = None
        if uc:
            gpu = int(self.xp.cuda.runtime.getDevice())
        return ParaSearchBuilder(
            scorer, band_edges_hz=edges, transform_fn=self.transform_fn,
            prior=prior, mc_lims=_para_mc_lims(self),
            ratio_max=float(_gb_fdot_astro_ratio_max(self) or 1.0), cfg=cfg,
            gpu=gpu, periodic=self.periodic, f0_lims_hz=lims,
            tag=self._para_log_tag(row))

    def _gb_serve_para_search(self, payload, clock, model):
        """``gb_para_search``: search every walker row of this rank's ACA.

        Never raises: a failed walker is reported in ``errors`` and the head
        builds the epoch from the others. Replies host numpy only.

        Args:
            payload (dict): ``epoch``, ``w0``, ``w1``, ``cfg``
                (``ParaSearchConfig`` fields) and ``seeds``.
            clock (dict or None): The fan-out clock (not read).
            model: This rank's engine model.

        Returns:
            dict: ``{"finds": [...], "errors": [...], "rank": int or None}``.
        """
        from lisatools.globalfit.warmstart.para_search import ParaSearchConfig

        self._bind_rank_acs(model)
        cfg = ParaSearchConfig(**dict(payload["cfg"]))
        w0, w1 = int(payload["w0"]), int(payload["w1"])
        seeds = list(payload.get("seeds") or [None] * (w1 - w0))
        finds, errors = [], []
        for row in range(w1 - w0):
            w = w0 + row
            try:
                b = self._para_builder(model, row, cfg)
                b.tag = self._para_log_tag(w)
                rec = b.run(walker=w, seed=seeds[row])
                finds.append(_gb_host(rec))
            except Exception as exc:                       # noqa: BLE001
                logger.error("[GB_PARA_SEARCH] %s: search FAILED (%s: %s)",
                             self._para_log_tag(w), type(exc).__name__, exc,
                             exc_info=True)
                errors.append(f"walker {w}: {type(exc).__name__}: {exc}")
            finally:
                try:
                    self.mempool.free_all_blocks()
                except Exception:                          # noqa: BLE001
                    pass
        return {"finds": finds, "errors": errors,
                "rank": None if self.fanout is None else int(self.fanout.rank)}


class GBSpecialRJRefitMove(GBSpecialBase):
    """Reversible-jump GB move whose births come from a GMM refit of the run's own chains.

    :meth:`setup` reads the run's HDF store (``fp``), gathers the GB samples
    per band group (:func:`~lisatools.globalfit.gathergalaxy.gather_gb_samples`),
    fits GPU Gaussian mixtures to six columns (amplitude or distance, f0,
    fdot or Mc, cos_iota, alpha, sin_delta; ``vec_fit_gmm_min_bic``) and
    installs the result -- with ``phi0`` /
    ``psi`` (and ``fdot_astro_ratio``) uniform -- as the RJ proposal
    distribution. (The old CPU ``gb_refit_func`` worker it once used is
    gone.) Meant to alternate with :class:`GBSpecialRJPriorMove` to sharpen
    accepted GB candidates.

    LEGACY FD-ONLY and single-rank: :meth:`setup` raises under a multi-rank
    fan-out and on a non-FD basis. Built by ``recipe.build_gb_moves`` as
    ``rj_refit`` / ``rj_refit_search`` only when a requested move name
    starts with ``rj_refit`` and ``general.main_file_path`` exists; the 9mo
    / 12mo runs request neither, so it is not built there.

    Args:
        *args: Forwarded to :class:`GBSpecialBase`.
        fp (str): Path of the run's HDF store to refit from; must exist.
        **kwargs: Forwarded to :class:`GBSpecialBase`; its ``search_kwargs``
            must hold ``refit_start_iteration`` (samples kept per leaf) and
            ``nwalkers``.

    Raises:
        AssertionError: When ``fp`` is not an existing path string.
    """
    def __init__(self, *args, fp=None, **kwargs):
        assert fp is not None and isinstance(fp, str)
        assert os.path.exists(fp)
        self.fp = fp
        GBSpecialBase.__init__(self, *args, **kwargs)

    def setup(self, model, branches):
        """Refit the birth GMM from the run's stored GB chains.

        Falls back to the prior (and returns) while the store holds fewer
        than ``2 * refit_start_iteration`` iterations, when no band group
        has enough samples, or when the group sizes give no step range;
        returns WITHOUT replacing the distribution when NaN padding leaks
        into a fit batch.

        Args:
            model: The engine model (its ACA must be FD).
            branches (dict): The state's branches (not read).

        Raises:
            NotImplementedError: Under a multi-rank fan-out, or on a non-FD
                basis.
        """
        if getattr(self, "fanout_active", False):
            raise NotImplementedError(
                f"{type(self).__name__} (FD dev-search path, scalar-walker "
                "ParaEnsembleSampler) is not ported to several compute ranks; "
                "run with one compute rank or GF_LEGACY_RANK_LAYOUT=1"
            )
        samples_keep = self.search_kwargs["refit_start_iteration"]
        nwalkers = self.search_kwargs["nwalkers"]
        num_compare_samples = 1

        max_logl_walker = np.argmax(model.analysis_container_arr.likelihood()).item()
        self.gb.d_d = 0.0  # model.analysis_container_arr.inner_product()[max_logl_walker]
        reader = GFHDFBackend(
            self.fp, sub_state_bases={self.branch_name: GBState}, sub_backend={self.branch_name: GBHDFBackend}
        )

        st = time.perf_counter()
        sens_mat = model.analysis_container_arr[max_logl_walker].sens_mat
        if reader.iteration < 2 * samples_keep:
            logger.info("Not enough samples to perform refitting, reverting to priors.")
            self.rj_proposal_distribution = {self.branch_name: self.priors if not self.backend.uses_cuda else self.gpu_priors}
            return

        num_compare_samples = 1
        nwalkers = 30
        gpu = self.xp.cuda.runtime.getDevice() if self.backend.uses_cupy else -1
        # ``gather_gb_samples`` builds FD waveforms for the GMM refit;
        # the WDM equivalent has not been wired in yet.
        if not isinstance(model.analysis_container_arr.settings, FDSettings):
            raise NotImplementedError(
                "GBSpecialRJRefitMove currently requires the FD basis "
                "(GMM refit fits FD waveforms)."
            )
        from lisatools.globalfit.gathergalaxy import gather_gb_samples

        fd = model.analysis_container_arr.f_arr.copy()
        groups = gather_gb_samples(
            fd,
            self.parameter_transforms,
            self.gb,
            self.waveform_kwargs.copy(),
            self.band_edges,
            self.band_N_vals,
            reader,
            sens_mat,
            gpu,
            num_compare_samples=num_compare_samples,
            samples_keep=samples_keep,
            thin_by=1,
        )

        num_in_groups = np.asarray([len(tmp) for tmp in groups])
        keep = num_in_groups > nwalkers * samples_keep / 2

        logger.info(
            f"Groups passing sample count filter: {keep.sum()} / {len(keep)}. "
            f"num_in_groups: {num_in_groups}"
        )

        if not keep.any():
            logger.warning(
                f"No groups have enough samples (threshold={nwalkers * samples_keep / 2:.0f}). "
                f"Max samples in any group: {num_in_groups.max()}. "
                f"Reverting to priors."
            )
            self.rj_proposal_distribution = {
                self.branch_name: self.priors if not self.backend.uses_cuda else self.gpu_priors
            }
            return

        max_num_source = max([tmp.shape[0] for tmp in groups])
        samples = np.full((len(groups), max_num_source, groups[0].shape[-1]), np.nan)
        for i, group in enumerate(groups):
            samples[i, : len(group)] = group

        samples_fin = samples[keep]
        num_in_groups_fin = num_in_groups[keep]

        if len(num_in_groups_fin) == 0 or num_in_groups_fin.min() == num_in_groups_fin.max():
            logger.warning(
                f"Cannot construct step range from num_in_groups_fin={num_in_groups_fin}. "
                f"Reverting to priors..."
            )
            self.rj_proposal_distribution = {
                self.branch_name: self.priors if not self.backend.uses_cuda else self.gpu_priors
            }
            return

        if self.backend.uses_cupy:
            self.xp.cuda.runtime.setDevice(gpu)
        output_info = []
        step = 5
        steps = np.arange(num_in_groups_fin.min(), num_in_groups_fin.max(), step)
        if steps[-1] < num_in_groups_fin.max().item():
            steps = np.concatenate([steps, np.array([num_in_groups_fin.max().item()])])

        weights_all = []
        means_all = []
        covs_all = []
        invcovs_all = []
        dets_all = []
        mins_all = []
        maxs_all = []
        for start, end in zip(steps[:-1], steps[1:]):
            here = (num_in_groups_fin >= start) & (num_in_groups_fin < end)
            # this randomly throughs away ~step amount of samples to make gmm work
            samples_here = samples_fin[here][:, :start, np.array([0, 1, 2, 4, 6, 7])].copy()

            if np.isnan(samples_here).any():
                nan_groups = np.where(np.isnan(samples_here).any(axis=(1, 2)))[0]
                logger.warning(
                    f"NaN padding leaked into samples_here at start={start}. \
                    Affected groups (local indices): {nan_groups}. \
                    num_in_groups for those groups: {num_in_groups_fin[here][nan_groups]} \
                    Skipping Refit..."
                )
                return
                # raise ValueError(
                #     f"NaN padding leaked into samples_here at start={start}. "
                #     f"Affected groups (local indices): {nan_groups}. "
                #     f"num_in_groups for those groups: {num_in_groups_fin[here][nan_groups]}"
                # )

            ranges = samples_here.max(axis=1) - samples_here.min(axis=1)
            if (ranges == 0).any():
                bad = np.where((ranges == 0))
                logger.warning(
                    f"Degenerate features at start={start}: groups={bad[0]}, features={bad[1]} \
                    Skipping Refit..."
                )
                # raise ValueError(
                #     f"Degenerate features at start={start}: groups={bad[0]}, features={bad[1]}"
                # )

            weights, means, covs, invcovs, dets, mins, maxs = vec_fit_gmm_min_bic(
                cp.asarray(samples_here),
                min_comp=1,
                max_comp=30,
                n_samp_bic_test=5000,
                gpu=gpu,
                verbose=False,
                return_components=True,
            )
            weights_all += weights
            means_all += means
            covs_all += covs
            invcovs_all += invcovs
            dets_all += dets
            mins_all += mins
            maxs_all += maxs
            # logger.info(start, end)

        full_gmm = FullGaussianMixtureModel(
            weights_all,
            means_all,
            covs_all,
            invcovs_all,
            dets_all,
            mins_all,
            maxs_all,
            use_cupy=True,
        )

        logger.info(f"Runtime GMM Refit: {round(time.perf_counter() - st)}")
        # Basis-aware container: column 2 is "fdot" (legacy) or "Mc"
        # (use_chirp_mass runs) -- the refitted chains are in the run's
        # sampling basis, so the container's key map must follow it.
        _third = _gb_sampling_third_name(self)
        # slot 0 is "dist" (distance basis) or "A" (lnA), read off the run basis.
        _first = "dist" if _gb_use_distance(self) else "A"
        _refit_priors = {
            (_first, "f0", _third, "cos_iota", "alpha", "sin_delta"): full_gmm,
            "phi0": UniformDistribution(0.0, 2 * np.pi),
            "psi": UniformDistribution(0.0, np.pi),
        }
        _key_order = [_first, "f0", _third, "phi0", "cos_iota", "psi", "alpha", "sin_delta"]
        _ratio_max = _gb_fdot_astro_ratio_max(self)
        if _ratio_max is not None:
            # 9th column: refit births draw the fdot_astro ratio from its
            # U[-M, M] prior (the GMM fit only the 6 intrinsic columns).
            _refit_priors["fdot_astro_ratio"] = UniformDistribution(
                -_ratio_max, _ratio_max
            )
            _key_order.append("fdot_astro_ratio")
        rj_dist = ProbDistContainer(_refit_priors, use_cupy=True)
        rj_dist.reset_key_order(_key_order)
        self.rj_proposal_distribution = {self.branch_name: rj_dist}


# TODO check: keep/remove/document -- debugging helper; no callers in src, scripts, tests or LATW
def get_param_limits(array): # can be used for debugging of coordinate values
    """Log the per-column min / max of ``array`` (debug helper for GB coordinates); returns None."""
    num_params = array.shape[-1]

    if num_params == 8:
        param_labels = ["A", "f0", "fdot", "phi0", "cos_iota", "psi", "alpha", "sin_delta"]
    elif num_params == 9:
        param_labels = ["A", "f0", "fdot", "fddot", "phi0", "cos_iota", "psi", "alpha", "sin_delta"]
    else:
        param_labels = num_params * [""]
    for i, param_label in enumerate(param_labels):
        param_values = array[..., i]
        min_array_i = param_values.min()
        max_array_i = param_values.max()
        logger.info(f"For parameter {param_label}, the minimun value is {min_array_i}, the maximum value is {max_array_i}")
