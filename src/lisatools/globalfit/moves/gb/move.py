"""The moves themselves: how they are set up, what they share, and the classes for a run.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import os
import logging
import numpy as np
from ....domains import FDSettings, WDMSettings
from ....utils.parallelbase import LISAToolsParallelModule
from ..globalfitmove import GlobalFitMove
from eryn.moves import GroupStretchMove, Move, StretchMove
from eryn.priors import UniformDistribution
from ....sampling.gb_two_groups import TwoGroupPrior
from ....sampling.gb_observable_basis import VGBObservableBasis
from ...state import make_cap_edge_extensions, make_cap_edges
from .bands import make_routed_band_engine

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _NoOpMempool, _to_numpy
from .births import BirthsMixin, _resolve_rj_flip_fraction, _rj_amp_maximize_on
from .diagnostics import DiagnosticsMixin
from .fstat_births import FStatBirthsMixin
from .in_model import (
    InModelMixin,
    _converge_cast_classes,
    _converge_cast_mode,
    _converge_cast_refill,
    _converge_cast_scale,
    _converge_cast_swap_frac,
    _converge_cast_window,
    _inmodel_repeats_mode_defaults,
    _resolve_converge_knob,
    _resolve_inmodel_repeats,
)
from .optional.caps import CapsMixin
from .optional.replace import ReplaceMixin
from .passes import PassesMixin
from .propose import ProposeMixin
from .ranks import RanksMixin
from .search_control import SearchControlMixin
from .steps import (
    InModelStepsMixin,
    _vgb_inmodel_defaults,
    _vgb_inmodel_proposal_kind,
    _vgb_observable_eigen_mode,
)
from .tempering import (
    TemperingMixin,
    _resolve_temper_cell_order,
    _resolve_temper_vertical,
    _vert_all_rungs_on,
)
from .workspace import (
    WorkspaceMixin,
    _resolve_band_unit_dir_per_walker,
    _resolve_band_unit_start_per_walker,
    _resolve_band_unit_stride,
)

if TYPE_CHECKING:
    from types import ModuleType
    from typing import Optional, Union
    import numpy
    from eryn.utils import TransformContainer
    from .bands import BandSorter
    from gbgpu.gbgpu import GBGPU

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


# MHMove needs to be to the left here to overwrite GBBruteRejectionRJ RJ proposal method
class GBSpecialBase(
    WorkspaceMixin,
    DiagnosticsMixin,
    CapsMixin,
    SearchControlMixin,
    TemperingMixin,
    InModelStepsMixin,
    InModelMixin,
    FStatBirthsMixin,
    ReplaceMixin,
    BirthsMixin,
    RanksMixin,
    PassesMixin,
    ProposeMixin,
    GlobalFitMove,
    GroupStretchMove,
    Move,
    LISAToolsParallelModule,
):
    """Base class of every GB / VGB in-model and reversible-jump move of the global fit.

    Combines :class:`~lisatools.globalfit.moves.globalfitmove.GlobalFitMove`,
    :class:`eryn.moves.GroupStretchMove`, :class:`eryn.moves.Move` and
    :class:`~lisatools.utils.parallelbase.LISAToolsParallelModule`. It holds everything the
    concrete moves share: the band-unit sweep (:meth:`run_proposal`,
    :meth:`_run_band_unit`), the RJ step and in-model repeats, the sub-band buffers
    (:class:`~lisatools.globalfit.moves.gbbands.BandSorter`, ``SubBandBuffer``,
    ``BandScheduler``), the vertical and permuted temperature swaps, the per-(walker, band)
    and per-band RJ valves, the level-1 / level-2 in-model convergence rules, the F-stat
    reference-walker selection, the multi-rank fan-out (``propose`` on the head,
    ``gf_serve`` on the compute ranks) and the leaf-cap / cap-cell machinery (off in v9).
    ``GroupStretchMove.__init__`` is NOT chained (the MRO would double-init ``Move``); the
    stretch state it would set (``a``, ``nfriends``) is set here from ``kwargs``.

    The concrete moves are :class:`GBSpecialStretchMove`, :class:`VGBSpecialStretchMove`,
    :class:`GBSpecialRJPriorMove`, :class:`GBSpecialRJFStatGridMove`,
    :class:`GBSpecialRJSerialSearchMCMC`, :class:`GBParaSearchRJMove` and
    :class:`GBSpecialRJRefitMove`; they are built by
    :func:`lisatools.globalfit.recipe.build_gb_moves` / ``build_vgb_moves``, which fill
    most arguments below from the ``GBSettings`` fields and ``GB_*`` env knobs. Many
    behaviours are also switched by env knobs read here, at construction: see the
    ``Args`` entries and the module docstring.

    ``sequential_parity_repeats`` (class flag, default ``False``): when
    ``True``, :meth:`_run_in_model_repeats` runs each repeat as TWO
    sequential half-sweeps split by walker parity — eryn's
    :class:`~eryn.moves.RedBlueMove` split structure, with the complement
    always at its CURRENT state — so every half-sweep is an invariant
    kernel and ``num_repeat_proposals`` is a cost knob, not a bias knob.
    ``False`` keeps the single full-batch sweep per repeat, which is
    correct for the group-stretch / info-matrix proposals whose complement
    structures (friend table, Cholesky) are block-start snapshots by
    design. Set ``True`` only on moves whose ``in_model_proposal`` reads
    its complement from ``band_sorter.coords``
    (:class:`VGBSpecialStretchMove`).

    Args:
        gb: The :class:`gbgpu.gbgpu.GBGPU` waveform generator.
        priors (dict): Branch-keyed priors (``ProbDistContainer`` / ``GBPriorWrap``)
            for the GB parameters.
        start_freq_ind (int): Inclusive starting index of the parent window into the
            global ``f_arr`` (FD path: the parent engine's per-row start and the
            cold-chain bounds checks); not meaningful on the WDM path.
        data_length (int): Length of the data array per channel. Stored only; the
            run-time engines read the length from the ACA.
        acs (AnalysisContainerArray): Used for SETUP ONLY: the
            basis-domain settings on ``acs.settings`` drive every
            domain-dependent choice (FD vs WDM) and the initial parent
            binding. It is not stored -- at run time everything reads
            from / fills into the ACA that arrives with the model in
            :meth:`propose` (re-binding if it changed).
        band_edges (array-like): ``(num_bands + 1,)`` sub-band edges in Hz.
        band_N_vals (array-like): ``(num_bands,)`` per-band waveform sample counts.
        gpu_priors (dict): Branch-keyed device-side priors (``logpdf`` of proposed
            points in the RJ gates).
        *args: Forwarded positionally to :class:`eryn.moves.Move`.
        waveform_kwargs (dict): Forwarded to every template fill; its
            ``tdi_channel_setup`` entry also picks the FD comp's TDI type.
            Default ``{}``.
        parameter_transforms: Sampling -> physical transform; its ``input_basis``
            fixes the column roles (``f0``, ``fdot`` / ``Mc``, ``phi0``, ``dist``,
            ``fdot_astro_ratio``), and per-leaf fills (VGB) are honoured. ``None``
            assumes the legacy layout (f0 at 1, fdot at 2, phi0 at 3).
        snr_lim (float): Stored only (legacy; not read). Default ``1e-10``.
        opt_snr_rej_samp_limit (float, optional): GB SNR PRIOR BOUNDARY (user policy,
            default 5.0; applies in SEARCH AND PE -- it is a boundary in
            the high-dimensional prior): any proposed GB state -- RJ
            birth, replacement NEW side, or IN-MODEL update -- whose
            optimal SNR ``sqrt(h_h)`` falls below this limit is
            force-rejected (delta lnL -> -1e300) before the accept step;
            moving OUT of the violating region remains allowed
            (new-point test only). ONE limit shared with the optional
            detected test below. ``None`` resolves from ``GB_OPT_SNR_LIMIT``
            (default 5.0); the stock recipe passes 8.0 to search-cycle moves
            (``GB_OPT_SNR_LIMIT_SEARCH``) and 5.0 to PE-cycle moves
            (``GB_OPT_SNR_LIMIT_PE``), and the v9 stage profiles reset it per
            search stage (8 in ``gb_search_1``, 5 in ``gb_search_2``).
        snr_rej_detected (bool, optional): Also test the DETECTED SNR
            ``d_h/sqrt(h_h)`` against the same limit. Default OFF (user
            2026-08-02: the observed-SNR gate is adjustable but not wanted by
            default -- it fluctuates with the noise realization near threshold).
            ``None`` resolves from env ``GB_SNR_REJ_DETECTED``.
            Threaded through the BandSorter into the SubBandBuffer (single
            source of truth; the buffer's own default matches). NOT the
            same knob as ``snr_lim`` above.
        rj_proposal_distribution: Distribution (or branch-keyed dict of them)
            that RJ births are drawn from: the F-stat grid container, the prior,
            or the warm-start mixture. Default ``None``.
        is_rj_prop (bool): Marks this move as a reversible-jump proposal; also
            implied by a non-None ``rj_proposal_distribution``. Default False.
        num_repeat_proposals (int): In-model repeats per pass (pure in-model
            moves) / per pick round. Default ``100``; the recipe passes
            ``GBSettings.num_repeat_proposals`` (``GB_NUM_REPEAT_PROPOSALS``, the
            launchers export 25); at the ``gb_search_2`` entry
            ``recipe.apply_inmodel_budget`` applies ``GB_SEARCH_2_NUM_REPEAT_PROPOSALS``
            (launchers: 30) to the pure in-model moves, and at ``full_pe``
            ``recipe.apply_inmodel_repeats`` applies ``PE_INMODEL_REPEATS`` (launchers: 25).
        name (str, optional): Move name (logging, bookkeeping, and the
            search / PE scoping of several gates, e.g. ``"search" in name``).
        branch_name (str): Eryn branch this move operates on. Default ``"gb"``;
            the VGB move passes ``"vgb"``. All state / prior / periodic
            dict keys and the ``{BRANCH}_*`` env knobs go through this, except
            the ``_STRETCH_PROBABILITY`` / ``_JUMP_FACTOR`` overrides, which are
            read with the ``GB_`` prefix for every branch (see those entries).
        use_info_mat_proposal (bool): When ``False``, the in-model repeats never
            build the information-matrix Cholesky proposal (pure stretch).
            Default ``True`` (GB behavior).
        swap_on_in_model (bool): Run the band-temperature swap stage even when
            this move is not an RJ proposal. Default ``False`` (GB reference
            recipe runs swaps on its RJ moves); the fixed-dimensional VGB
            move sets ``True`` since it has no RJ move to carry the swaps.
        preserve_leaf_identity (bool, optional): Write accepted coordinates back
            to each source's ORIGINAL leaf index instead of re-indexing leaves
            densely in frequency order. ``None`` (default) auto-resolves to
            ``True`` when ``f0`` is a per-leaf transform fill (leaf i is a
            specific physical source, e.g. VGBs) and ``False`` otherwise.
        use_prior_removal (bool): Build the move's band sorter ALIVE-ONLY
            (``keep_all_inds`` False, as for ``rj_replace``): no dead-slot birth
            candidates, so the move is not a birth engine (an all-empty block is
            neutral). That is its only effect here. Default False; every move the
            stock recipe builds passes False (pruning is done by
            ``rj_prior_removal`` through ``rj_removal_only``).
        rj_removal_only (bool): Search-mode pruning heuristic (2026-08-01). When
            ``True`` every BIRTH row of the RJ step is force-rejected
            (``curr_logp = -inf`` routes it through the existing ``keep``
            machinery, so it never reaches the likelihood kernel); DEATH
            rows run unchanged, with the death factors evaluated on THIS
            instance's ``rj_proposal_distribution`` logpdf as always. A
            death-only kernel is not self-reversible, so this is NOT a
            valid MH move on its own -- the USER has explicitly waived
            detailed-balance concerns for search mode. Pair it with a
            birth-capable RJ move in the same stage cycle; never use in PE.
        rj_replace: Fixed-dimension REPLACEMENT proposal (2026-08-24
            exact-MH redesign; the 2026-08-01 phase-max heuristic was
            root-caused as the rj_replace ll-drift source -- the
            maximized value is not attainable at any actual phi0). The
            dimension NEVER changes: each picked ALIVE leaf gets a fresh
            CONCRETE draw -- intrinsics from ``rj_proposal_distribution``
            (the F-stat grid container in search), extrinsics recentered
            on the F-stat CENTER TABLE at the drawn f0 (stored phi0 /
            iota / psi maxima + the truncated-lognormal slot-0 draw, the
            RJ birth code path) -- and the move scores the EXACT
            ``add(new) - add(old)`` of those parameters against the
            old-source-exposed cell residual through
            :meth:`SubBandBuffer.get_replace_ll` (never
            phase-maximized). MH factors carry the forward and reverse
            proposal densities from the SAME container + table, so this
            is exact detailed-balance MH (see
            :meth:`GBSpecialBase._run_replace_step` for the derivation).
            On accept the standard swap (subtract old's template, add
            new's) is applied and ``inds`` is untouched; dead slots are
            never drawn for. Mutually exclusive with
            ``rj_removal_only`` (``ValueError``). The stock fits build none
            by default (``GB_SEARCH_RJ_REPLACE`` / ``GB_PE_RJ_REPLACE``, default 0).
        phase_maximize (bool): Phase-maximized RJ births (two-quadrature analytic
            maximization in the band engines; the accepted phi0 is rotated to
            the maximum). A search heuristic: the recipe seeds it from
            ``GB_RJ_PHASE_MAXIMIZE`` (v9: 1) and the v9 stage profiles keep it on
            in ``gb_search_seed`` / ``gb_search_1`` only. Default False.
        pe_extrinsic_draw (bool): PE-mode extrinsic DRAW (user design ruling
            2026-08-25). STAGE SPLIT of the F-stat distance-birth path's
            extrinsic handling: SEARCH stages (rj_fstat_search /
            rj_prior_removal / rj_replace, and pe-named moves running a
            GB_MODE=search campaign) keep this ``False`` — phi0 /
            cos_iota / psi PINNED at the F-stat maximizers and charged
            as uniform constants, bit-identically to the historical
            convention. The strict-PE flavored moves (rj_fstat_pe /
            rj_prior_pe) receive ``GBSettings.pe_extrinsic_draw``
            (GB_PE_EXTRINSIC_DRAW, default ON): births DRAW each
            extrinsic from a genuine distribution centered on its
            maximizer (von Mises phi0 / doubled-angle von Mises psi /
            truncated-Gaussian cos iota, eps-floor-mixed, the
            (phi0 + pi, psi + pi/2) identity summed over) and charge the
            real forward density in the RJ factors; deaths charge the
            mirror reverse density about the dead row's OWN maximizers —
            exact detailed balance. PE-drawn births are scored at the
            CONCRETE drawn phi0 (no phase-max, no write-back). See
            :meth:`_pe_or_pin_extrinsics` / :meth:`_pe_death_extr_corr`
            and ``lisatools.sampling.fstat_proposal.pe_extrinsic_rvs``.
            Inert unless the F-stat distance birth (``GB_RJ_FSTAT_DIST_BIRTH``,
            off by default; v9: 0) or a replace move is active.
        gpus (list[int]): Stored only; the per-device buffer budget reads the
            devices of ``gb`` instead. Default ``[]``.
        band_units (int): Band-unit stride for the concurrent sub-band
            scheduling (env ``{BRANCH}_BAND_UNIT_STRIDE`` wins). Stride k
            partitions bands into k units by ``band_index % k``; a unit's
            bands are opened/scored CONCURRENTLY, so same-unit bands keep
            ``k - 1`` closed bands between them. Default 2 = the legacy
            odd/even parity, bit-identical. Honored by run_proposal AND
            run_tempering. PHYSICS RULING (user, verified premise): FD
            inner product ~0 implies WDM inner product ~0 even within one
            wavelet layer, so the concurrency constraint is ORTHOGONALITY
            (frequency separation), measured in FD-SUPPORT terms: the
            gap between same-unit bands vs the edge-source half-supports
            ``get_N(f_edge)/Tobs`` (``check_band_support_separation``).
            Hard enforcement lives at band-grid build time (the get_n
            builder, whose 2*get_N width rule guarantees stride 2); the
            ctor logs the verdict + minimum safe stride on WDM grids.
            Resolved by :func:`_resolve_band_unit_stride` (v9: 9).
        band_unit_start_per_walker (bool, optional): Per-walker start class of
            the sweep (env ``{BRANCH}_BAND_UNIT_START_PER_WALKER`` wins; v9: 1).
            ``None`` = off.
        band_unit_dir_per_walker (bool, optional): Per-walker rotation direction
            (env ``{BRANCH}_BAND_UNIT_DIR_PER_WALKER`` wins; v9: 1). ``None`` = off.
        num_band_preload (int): Staged-buffer slots PER RUN DEVICE
            (``GB_N_SUBBANDS``, ``GBSettings.n_subbands``, stock 1024, v9 4096;
            total residency = this x n_gpus). Default ``20000``; the
            ``n_subbands`` kwarg is an alias and wins when given.
        wdm_band_slab_layers (int, optional): Per-band WDM slab extent in
            layers: ``None`` = the full active band, ``0`` = auto-size, ``N > 0``
            explicit (v9: ``GB_WDM_BAND_SLAB_LAYERS=5``). Forwarded to every
            BandSorter / SubBandBuffer.
        wdm_slab_guard_layers (int): Guard layers used by the auto-size. Default 1.
        psd_shared_mirror (bool, optional): Shared PSD mirror in the sub-band
            buffers (``GB_PSD_SHARED_MIRROR``, v9: 1). ``None`` = wherever the
            kernels support it. Default False.
        psd_mirror_parity_proposes (int): Proposes on which the mirror parity
            gate runs (debug; v9: 0). Default 0.
        psd_mirror_parity_rows (int): Rows the parity gate checks. Default 64.
        run_swaps (bool): Run the permuted ("fancy") band-temperature swaps
            (:meth:`run_tempering`). Forced False for every move of the branch by
            ``{BRANCH}_RUN_FANCY_TEMPERING=0`` (v9 GB: 0, so only ``vgb_pe`` runs
            them). Default True.
        temper_every_proposes (int): Tempering cadence in branch proposes
            (``GB_TEMPER_EVERY_PROPOSES``, v9: 1); values below 1 act as 1.
        max_data_store_size (int): Forwarded to every BandSorter. Default 6000.
        force_backend (str, optional): Backend for
            :class:`~lisatools.utils.parallelbase.LISAToolsParallelModule`
            (``"cpu"``, ``"cuda12x"``, ...).
        gb_wdm_comp: Optional :class:`gbgpu.gbcomps.GBWDMComputations`
            instance (or its sig-het wrapper, ``GBSignalHetComputations``, under
            ``GB_SIGHET_INMODEL=1``). Required when ``acs.settings`` is a
            :class:`~lisatools.domains.WDMSettings`; ignored otherwise.
        gb_fd_comp: Optional FD comp (``GBFDComputations``). ``None`` builds one
            from the ACA's :class:`~lisatools.domains.FDSettings` (FD basis only).
        orbits: Orbits for the FD comp build (default: those of ``gb``).
        tdi_config: TDI configuration; required for the FD comp build.
        t_ref (float): Phase reference time of the FD comp (s). Default 0.0.
        search_kwargs (dict, optional): Per-band serial-search configuration,
            read by :class:`GBSpecialRJSerialSearchMCMC` /
            :class:`GBSpecialRJRefitMove` setup.
        stretch_probability (float): Probability that an in-model repeat round
            draws the band-aware group stretch instead of the info-matrix jump.
            Default 0.0 (off for GB since 2026-08-18; VGB passes 0.0 except under
            ``VGB_INMODEL_PROPOSAL=stretch``). Env ``GB_STRETCH_PROBABILITY``
            overrides it (see the ctor note: the GB prefix is read for every
            branch).
        jump_factor (float): Scale of the info-matrix Gaussian jump. Default 0.005;
            env ``GB_JUMP_FACTOR`` overrides it (v9: 1.2; GB prefix for every
            branch, as above). The observable proposal scales its own step with
            ``GB_`` / ``VGB_INMODEL_OBSERVABLE_JUMP``.
        leaf_cap_start (int, optional): Arms the per-band / per-cap-cell progressive
            leaf cap at this starting cap (search mode). ``None`` = off; the v9
            launchers export ``GB_LEAF_CAP_START`` empty, so caps are off there.
        leaf_cap_ll_improve (bool): lnL-improvement cap gate (the default rule).
        leaf_cap_ndim (float): ``D`` of the ``D/2`` improvement threshold; also the
            default of the in-model convergence / group thresholds. Default 8.0.
        leaf_cap_min_iters (int): Cap patience in iterations. Default 50 (the
            recipe passes ``GB_LEAF_CAP_MIN_ITERS``, default 3).
        leaf_cap_ll_nsigma (float): Legacy nsigma-spread gate. Default 3.0.
        leaf_cap_require_occupancy (bool): Legacy occupancy gate. Default True.
        leaf_cap_iter_only (bool): Iteration-only cap advancement. Default False.
        leaf_cap_update (bool): Marks the ONE designated GB move per iteration
            that advances the cap state; it also designates the per-band barren
            valve (:meth:`_band_shutoff_enabled`). Default True (the recipe sets
            it on one move only).
        leaf_cap_per_walker (bool): Per-walker leaf caps
            (``GB_LEAF_CAP_PER_WALKER``). Default False.
        search_stage_per_walker (bool): Per-(walker, band) search stage
            (``GB_SEARCH_STAGE_PER_WALKER``, v9: 0). Default False.
        search_stage_min_iters (int, optional): Stage patience; ``None`` reads
            ``GB_SEARCH_STAGE_MIN_ITERS`` (default 20).
        opt_snr_limit_search_coarse (float, optional): COARSE-stage floor;
            ``None`` reads ``GB_OPT_SNR_LIMIT_SEARCH_COARSE``, else the resolved
            ``opt_snr_rej_samp_limit``.
        opt_snr_limit_search_fine (float, optional): FINE-stage floor; ``None``
            reads ``GB_OPT_SNR_LIMIT_SEARCH_FINE`` (default 5.0).
        search_shutoff_per_walker (bool): The per-(walker, band) RJ valve
            (``GB_SEARCH_BAND_SHUTOFF_PER_WALKER``, v9: 1; see :class:`_ColdBandLnL`).
            Default False.
        search_shutoff_conv_iter (int, optional): Valve patience in judges;
            ``None`` reads ``GB_SEARCH_BAND_SHUTOFF_CONV_ITER`` (5 if unset; the stock setting is 3).
        search_mode (bool): The recipe's mode (``gb.mode == "search"``; v9: True).
            Default False.
        cap_divisor (int, optional): Cap cells per sub-band (``GB_CAP_DIVISOR``,
            stock 8, v9 1). ``None`` = 1.
        cap_stagger (bool, optional): Staggered (midpoint-to-midpoint) cap grid
            (``GB_CAP_STAGGER``, v9: 1). ``None`` = False.
        cap_overlap_frac (float, optional): Cap-cell overlap fraction in
            ``[0, 0.5)`` (``GB_CAP_OVERLAP_FRAC``, v9: 0). ``None`` = 0.
        sighet_refresh_every (int): Mid-block sig-het reference refresh period in
            repeats; 0 = never. Default 0 (v9: ``GB_SIGHET_REFRESH_EVERY=25``).
        sighet_refresh_dphase (float): Refresh drift threshold (rad). Default 0.5
            (v9: 0, i.e. every source refreshes).
        sighet_refresh_min_beta (float): Rungs below this beta never refresh.
            Default 0.1 (v9: 0).
        sighet_trust_dlna (float): Sig-het trust-region amplitude gate (e-folds);
            0 disables. Default 1.5.
        sighet_trust_dphase (float): Trust-region carrier-phase gate (rad).
            Default 0.5.
        sighet_trust_snr_c (float): SNR scaling ``C`` of the amplitude gate.
            Default 30.0.
        sighet_trust_dlna_min (float): Lower clip of the scaled amplitude gate.
            Default 0.3.
        sighet_trust_phase_c (float): SNR scaling of the phase gate; 0 = uniform.
            Default 0.0 (v9: ``GB_SIGHET_TRUST_PHASE_C=49``).
        sighet_trust_dphase_max (float): Upper clip of the scaled phase gate.
            Default 20.0.
        sighet_gate_center (str): Where the centre of the trust region lies.
            ``"random"`` (default): drawn anew for every block, uniform in the
            region around the source; the region has the size
            ``sighet_trust_dphase_max`` and ``sighet_trust_dlna`` for every
            source. ``"start"``: at the source, with the sizes scaled by its
            SNR; this makes the posteriors too narrow. See
            :meth:`_sighet_gate_around`.
        sighet_anchor_check (bool): Debug anchor-offset check. Default False.
        sighet_drift_check (bool): Log the end-of-block drift metric. Default
            False (v9: 1).
        infomat_per_block (bool, optional): Build the information matrices for the
            sources of each in-model block, and not one shared cold-chain table
            per proposal. Default None: ``GB_INFOMAT_PER_BLOCK``.
        chol_cache (bool, optional): Keep each source's proposal factor from block
            to block (:mod:`.gb_chol_cache`). Default None: ``GB_CHOL_CACHE``.
        debug_seq_pick (str): ``GB_DEBUG`` sequence-figure source pick
            (``"first"``, ``"loudest"``, or an f0 in mHz). Default ``"first"``.
        debug (bool): ``GB_DEBUG`` verification hooks (off in v9). Default False.
        debug_plot_dir (str): ``GB_DEBUG`` figure directory.
        debug_plot_walker (int): ``GB_DEBUG`` plotted walker. Default 0.
        debug_plot_band (int, optional): ``GB_DEBUG`` plotted band; ``None`` = the
            central band.
        **kwargs: Read here: ``a`` (stretch scale, 2.0), ``nfriends`` (32),
            ``infomat_table_batch`` (2048), ``share_proposal_tables`` (must stay
            False), ``n_subbands``, ``rj_flip_fraction`` /
            ``rj_flip_fraction_default`` (:func:`_resolve_rj_flip_fraction`),
            ``inmodel_repeats_newborn`` / ``_survivor`` and their ``*_default``
            (:func:`_resolve_inmodel_repeats`), the ``inmodel_converge*`` and
            ``inmodel_group*`` families with their ``*_default`` partners
            (:func:`_resolve_converge_knob`), ``temper_vertical``
            (:func:`_resolve_temper_vertical`) and ``temper_cell_order``
            (:func:`_resolve_temper_cell_order`). All of ``kwargs`` is also
            forwarded to :class:`eryn.moves.Move` (``temperature_control``,
            ``periodic``, ``skip_supp_names_update``, ``random_seed``, ...).

    Raises:
        ValueError: When ``rj_removal_only`` and ``rj_replace`` are both set, on an
            out-of-range cap overlap fraction, on invalid per-walker stage /
            valve patience settings, when ``f0`` is neither a sampled column nor
            a per-leaf fill, or on any invalid value caught by the
            ``_resolve_*`` / ``_converge_cast_*`` helpers.

    Note:
        Built by the recipe; not meant to be constructed by hand. The
        ``GB_INMODEL_CONVERGE*`` / ``GB_INMODEL_GROUP*`` / ``GB_TEMPER_*``
        knobs are resolved once here; per-stage changes (stage profiles, PE
        declarations) are applied to the built objects by the recipe and shipped
        to the compute ranks through :data:`GB_RANK_LIVE_ATTRS`.
    """

    # See the class docstring; True only on VGBSpecialStretchMove.
    sequential_parity_repeats = False

    #: Propose and swap in the first and the last band too (see
    #: :func:`~.gbbands.open_band_range`). True only on VGBSpecialStretchMove.
    edge_bands_open = False

    # OVERLAPPING CAP CELLS (user design 2026-08-23). Class-level defaults so
    # test shims built via ``__new__`` (and any pre-overlap pickled move)
    # keep the exact partition semantics without setting these; the ctor
    # overrides per instance. ``cap_overlap_frac`` = the fraction of a cap
    # cell's own WIDTH shared with EACH neighbour (0 = today's exact
    # partition, bit-identically; 0.25 = the 1/4-overlap / 1/2-alone / 1/4-
    # overlap layout). ``_cap_edge_ext`` is the per-EDGE half-extension
    # array (length ``num_cap_cells + 1``; 0 at both ends), built in the
    # ctor when the fraction is non-zero.
    cap_overlap_frac = 0.0

    @property
    def xp(self) -> Union[ModuleType, numpy , cupy]:
        """Active array module (NumPy or CuPy) for this move."""
        return self.backend.xp

    def __getstate__(self):
        """Pickle / deepcopy state without the per-device ``_device_copy_cache``."""
        # the per-device copies of the cap-cell tables (_cap_table) never
        # pickle: a copy restored on another device would sit under the
        # wrong device key
        state = self.__dict__.copy()
        state.pop("_device_copy_cache", None)
        return state

    _told_phase_c = False

    def __init__(
        self,
        gb: GBGPU,
        priors,
        start_freq_ind,
        data_length,
        acs,
        band_edges,
        band_N_vals,
        gpu_priors,
        *args,
        waveform_kwargs={},
        parameter_transforms: Optional[TransformContainer] = None,
        snr_lim=1e-10,
        opt_snr_rej_samp_limit=None,
        snr_rej_detected=None,
        rj_proposal_distribution=None,
        is_rj_prop=False,
        num_repeat_proposals=100,
        name=None,
        branch_name="gb",
        use_info_mat_proposal=True,
        swap_on_in_model=False,
        preserve_leaf_identity=None,
        use_prior_removal=False,
        rj_removal_only=False,
        rj_replace=False,
        phase_maximize=False,
        pe_extrinsic_draw=False,
        gpus=[],
        num_band_preload=20000,
        wdm_band_slab_layers=None,
        wdm_slab_guard_layers=1,
        psd_shared_mirror=False,
        psd_mirror_parity_proposes=0,
        psd_mirror_parity_rows=64,
        run_swaps=True,
        temper_every_proposes=1,
        max_data_store_size=6000,
        force_backend=None,
        gb_wdm_comp=None,
        gb_fd_comp=None,
        orbits=None,
        tdi_config=None,
        t_ref=0.0,
        search_kwargs=None,
        stretch_probability=0.0,
        band_units=2,
        band_unit_start_per_walker=None,
        band_unit_dir_per_walker=None,
        jump_factor=0.005,
        leaf_cap_start=None,
        leaf_cap_ll_improve=True,
        leaf_cap_ndim=8.0,
        leaf_cap_min_iters=50,
        leaf_cap_ll_nsigma=3.0,
        leaf_cap_require_occupancy=True,
        leaf_cap_iter_only=False,
        leaf_cap_update=True,
        leaf_cap_per_walker=False,
        search_stage_per_walker=False,
        search_stage_min_iters=None,
        opt_snr_limit_search_coarse=None,
        opt_snr_limit_search_fine=None,
        search_shutoff_per_walker=False,
        search_shutoff_conv_iter=None,
        search_mode=False,
        cap_divisor=None,
        cap_stagger=None,
        cap_overlap_frac=None,
        sighet_refresh_every=0,
        sighet_refresh_dphase=0.5,
        sighet_refresh_min_beta=0.1,
        sighet_trust_dlna=1.5,
        sighet_trust_dphase=0.5,
        sighet_trust_snr_c=30.0,
        sighet_trust_dlna_min=0.3,
        sighet_trust_phase_c=0.0,
        sighet_trust_dphase_max=20.0,
        sighet_gate_center="random",
        sighet_anchor_check=False,
        sighet_drift_check=False,
        infomat_per_block=None,
        chol_cache=None,
        debug_seq_pick="first",
        debug=False,
        debug_plot_dir="./gf_output/gb_debug/",
        debug_plot_walker=0,
        debug_plot_band=None,
        **kwargs,
    ):
        # return_gpu is a kwarg for the stretch move
        LISAToolsParallelModule.__init__(self, force_backend=force_backend)
        GlobalFitMove.__init__(self, name=name)
        Move.__init__(self, *args, return_gpu=True, **kwargs)

        # Stretch-move state. GroupStretchMove.__init__ is not chained (the
        # MRO would double-init Move), so the pieces its get_proposal /
        # get_new_points read are set explicitly here.
        self.a = float(kwargs.get("a", 2.0))
        self.nfriends = int(kwargs.get("nfriends", 32))
        # Cold-chain info-matrix Cholesky table: rebuilt between this move's RJ
        # step and its in-model sequence, then every source (any temp / walker)
        # borrows the nearest-in-frequency entry for the whole in-model
        # sequence.
        # Sources per batched information-matrix call when the table is built.
        self.infomat_table_batch = int(kwargs.get("infomat_table_batch", 2048))
        # NOT IMPLEMENTED -- reusing one table across proposals instead of
        # rebuilding per RJ proposal. See the TODO in _ensure_proposal_tables.
        self.share_proposal_tables = bool(kwargs.get("share_proposal_tables", False))
        self.return_gpu = True
        self.use_gpu = self.backend.uses_cupy

        self.force_backend = force_backend
        self.gpus = gpus
        self.gpu_priors = gpu_priors
        self.num_repeat_proposals = num_repeat_proposals
        # ``n_subbands`` is the user-facing alias for the number of
        # (temp, walker, band) cells held in the sub-band buffer at once.
        if kwargs.get("n_subbands") is not None:
            num_band_preload = int(kwargs["n_subbands"])
        self.num_band_preload = self.n_subbands = num_band_preload
        # Task-b: narrow per-band WDM slab extent (layers). None = full active
        # band (bit-identical to pre-task-b); 0 = auto-size (band span +
        # 2*(leakage+guard)); N>0 = explicit. ``wdm_slab_guard_layers`` is the
        # adjustable guard used by the auto-size. Forwarded to every
        # BandSorter -> SubBandBuffer.
        self.wdm_band_slab_layers = wdm_band_slab_layers
        self.wdm_slab_guard_layers = wdm_slab_guard_layers
        # Shared-psd mirror (GB_PSD_SHARED_MIRROR) + parity gate
        # knobs: forwarded to every BandSorter -> SubBandBuffer exactly like
        # the slab knobs above. See SubBandBuffer.__init__.
        self.psd_shared_mirror = psd_shared_mirror
        self.psd_mirror_parity_proposes = int(psd_mirror_parity_proposes)
        self.psd_mirror_parity_rows = int(psd_mirror_parity_rows)
        self.band_preload_size = self.max_data_store_size = max_data_store_size
        self.use_prior_removal = use_prior_removal
        # Search-mode RJ variants (see the class docstring): removal-only
        # prunes (births force-rejected in _run_rj_step); replace swaps an
        # alive leaf's parameters at fixed dimension (_run_replace_step).
        self.rj_removal_only = bool(rj_removal_only)
        self.rj_replace = bool(rj_replace)
        if self.rj_removal_only and self.rj_replace:
            raise ValueError(
                "rj_removal_only and rj_replace are mutually exclusive "
                "(build one move instance per mode)."
            )
        # Second candidate source for the multi-pass replace (user ruling
        # 2026-09-24): the WARM-START mixture, shared by reference from
        # ``rj_warm_search`` so there is exactly one container in the process.
        # ``None`` -> single-pass replace, exactly as before. See
        # :meth:`_replace_passes`.
        self.replace_warm_distribution = None
        self._replace_pass_source = None
        self.has_setup_group = False

        # GB-sampler verification instrumentation. When ``debug`` is on, the
        # ``_debug_*`` hooks below run band residual round-trip / get_ll
        # consistency checks and dump begin/middle/end band plots at the real
        # operation sites in ``run_proposal``. Off by default -> the hooks
        # early-return, so the production path is untouched.
        self.debug = bool(debug)
        # GB_JUMP_TRACE=1: per-propose census of the in-model f0 JUMP SIZE
        # against acceptance. Nothing else logs this. [GB_ACCEPT] gives the
        # acceptance rate but not the displacement behind it, and the two
        # only mean something together: 0.38 acceptance is produced both by
        # well-scaled steps that explore and by microscopic steps that are
        # accepted precisely because they change nothing. Accumulated
        # entirely on device (bincounts keyed on the temperature rung) and
        # pulled to host ONCE per propose, so it costs no per-repeat sync.
        self._jt = None
        self.debug_plot_dir = debug_plot_dir
        # Plot selection: only the chosen (walker, band) cell is plotted --
        # ONE figure per plotted step with a panel per temperature -- instead
        # of a PNG for every (temp, walker, band) the proposal touches.
        # ``debug_plot_band=None`` resolves to the central band at plot time.
        self.debug_plot_walker = int(debug_plot_walker)
        self.debug_plot_band = (None if debug_plot_band is None
                                else int(debug_plot_band))
        # Which of the traced cell's sources the sequence figures follow:
        # "first" = whatever the first pick round selects (default);
        # "loudest" = wait for the round that picks the cell's max-amplitude
        # source; a number (mHz) = wait for the source nearest that f0.
        self.debug_seq_pick = str(debug_seq_pick).lower()
        self._dbg_plot_counter = 0

        # for key in priors:
        #     if not isinstance(priors[key], ProbDistContainer) and not isinstance(priors[key], GBPriorWrap):
        #         raise ValueError(
        #             "Priors need to be eryn.priors.ProbDistContainer object."
        #         )

        # Per-band progressive leaf cap (search mode). ``leaf_cap_start``
        # arms the machinery: fresh states get ``band_leaf_cap[:] =
        # leaf_cap_start`` and RJ births into a band already holding
        # ``cap[b]`` alive leaves are prior-forbidden (curr_logp = -inf) at
        # EVERY temperature -- the cap is a truncation of the prior on the
        # per-band leaf count, so it must be temperature-uniform for the
        # per-band tempering swaps to exchange states of a common support.
        # Convergence is judged on the COLD chain only (see
        # ``_update_band_leaf_caps``); ``leaf_cap_update`` marks the single
        # RJ move per iteration that advances the cap state.
        self.leaf_cap_start = leaf_cap_start
        # lnL-improvement cap gate -- THE DEFAULT (2026-08-12; takes
        # precedence over ``leaf_cap_iter_only``, so builders wiring the
        # fixed schedule must pass ``leaf_cap_ll_improve=False``): hold a
        # band's cap while its cold chain keeps finding a max ll better
        # than the stored best by >= leaf_cap_ndim/2 (D/2 = 4.0 for GBs).
        # ``False`` restores the legacy nsigma-spread + occupancy gate.
        self.leaf_cap_ll_improve = bool(leaf_cap_ll_improve)
        self.leaf_cap_ndim = float(leaf_cap_ndim)
        self._leaf_cap_enabled = leaf_cap_start is not None
        self.leaf_cap_min_iters = int(leaf_cap_min_iters)
        self.leaf_cap_ll_nsigma = float(leaf_cap_ll_nsigma)
        self.leaf_cap_require_occupancy = bool(leaf_cap_require_occupancy)
        # Iteration-only cap advancement (2026-08-01): when True the cap
        # increment gate in ``_update_band_leaf_caps`` is ONLY
        # ``iters >= leaf_cap_min_iters`` -- the lnL-plateau and occupancy
        # tests are skipped (the ``cap < nleaves_max`` guard stays). A
        # fixed-schedule annealing knob for search runs.
        self.leaf_cap_iter_only = bool(leaf_cap_iter_only)
        self.leaf_cap_update = bool(leaf_cap_update)
        # PER-WALKER CAPS (user request 2026-09-22, GB_LEAF_CAP_PER_WALKER,
        # default OFF). The cap family gains a walker axis: every walker
        # earns its own per-cell allowance from its OWN lnL plateau and its
        # OWN occupancy, and every enforcement gate scores a row against
        # ``cap[its walker, its cell]``.
        #
        # WHY. The gate collapses the walker axis the moment it runs
        # (``cur_max = lls.max(axis=0)``), so the LEADING walker's evidence
        # ramps the allowance for everyone -- including laggards that never
        # filled the cap they already had. On the 6-month production run
        # that shows up as a 400-1000 leaf spread across four cold walkers
        # and (snapshot 19) a set of increments whose occupancy-at-cap
        # condition holds for almost none of them under any reduction.
        #
        # This does NOT reverse the 2026-09-19 ruling that MAX is the right
        # reduction for the occupancy demand signal. That ruling was about a
        # SHARED allowance, where one walker pressed against its cap is
        # evidence the cell needs room for all. With per-walker allowances
        # the same principle is relocated, not abandoned: each walker's own
        # demand drives its own cap.
        self.leaf_cap_per_walker = bool(leaf_cap_per_walker)
        self._band_leaf_cap = None
        self._cap_pw_warned_all_walkers = False

        # Sig-het reference policy (ALL in-model proposals): the heterodyne
        # reference is built ONCE per repeat block, against the source-free
        # residual, and held FIXED for the whole block --
        # ``sighet_refresh_every=0`` (the default) disables the legacy
        # mid-block drift refresh entirely. The block's addback cross-check
        # keeps the STORED ll exact regardless; the fixed reference only
        # bounds the per-repeat MH deltas by the heterodyne linearization
        # over one block's walk. Set ``sighet_drift_check=True``
        # (GB_SIGHET_DRIFT_CHECK=1) to LOG the end-of-block drift metric
        # (accumulated carrier-phase drift + amplitude ratio vs the
        # expansion point) without changing the sampling -- the audit knob
        # for that approximation.
        #
        # ``sighet_refresh_every=N > 0`` re-enables the legacy per-source
        # mid-block refresh (drift test every N repeats, only offenders
        # rebuilt, ll_ref re-based; beta-gated below). Diagnostic /
        # comparison use. Inert when the engine's setup hook is a no-op
        # (chunked-het / FD).
        self.sighet_refresh_every = int(sighet_refresh_every)
        self.sighet_refresh_dphase = float(sighet_refresh_dphase)
        self.sighet_drift_check = bool(sighet_drift_check)
        # Refresh only where the scoring error matters: below this beta a
        # stale reference's ll error is beta-suppressed in the acceptance
        # exponent, while every refresh costs a full reference rebuild --
        # the dominant sig-het expense (~seconds/setup on production
        # grids; hot junk sources otherwise trip the drift test at nearly
        # every checkpoint).
        self.sighet_refresh_min_beta = float(sighet_refresh_min_beta)
        # Sig-het TRUST REGION (prior = -inf outside): in-model candidates
        # whose PHYSICAL-amplitude ratio vs the block's heterodyne anchor
        # exceeds ``sighet_trust_dlna`` e-folds (or whose carrier-phase
        # drift exceeds ``sighet_trust_dphase`` rad) are rejected before
        # scoring. The expansion is only trusted near its reference
        # (measured: exact to ~3e-6 through |dlnA| ~ 8 on a clean source,
        # but in-run weak-source offenders corrupt at large excursions),
        # and a detectable source's posterior never comes near the gate
        # (lnA width ~ 1/SNR). 0 disables. Inert on chunked-het / FD (no
        # sig-het reference active).
        #
        # Until 2026-12-31 the region was centred on the source at the start
        # of the block, and its size followed the SNR there. That is not
        # exact: such a block samples the posterior times the probability
        # inside the region, which favours the middle. The fdot of a binary
        # came out 8 to 11 % too narrow. See _sighet_gate_around.
        self.sighet_trust_dlna = float(sighet_trust_dlna)
        self.sighet_trust_dphase = float(sighet_trust_dphase)
        # PER-SOURCE SNR SCALING of the amplitude gate. The sig-het
        # truncation error is RELATIVE to the source's own template power,
        # so the ABSOLUTE lnL error a walker can accrue at the gate
        # boundary scales with h_h ~ SNR^2: a uniform gate lets an SNR-80
        # source carry an O(1) absolute error at |dlnA| = 1.5 while an
        # SNR-3 source's error there is negligible. Scaling the gate as
        #
        #     dlnA_max(i) = clip(C / snr_ref(i), dlna_min, sighet_trust_dlna)
        #
        # makes the absolute error ceiling roughly uniform across the
        # catalogue. snr_ref = sqrt(h_h) at the block anchor -- free from
        # the ll_ref evaluation. Statistically the scaled gate never binds
        # for detectable sources: their lnA posterior width is ~1/SNR, so
        # C = 30 sits ~30 sigma out; weak sources keep the global cap,
        # where their absolute error is small. C = 0 reverts to the
        # uniform gate (back-compat); the whole gate still disables via
        # sighet_trust_dlna = 0. Refresh re-anchors snr_ref along with
        # the reference.
        self.sighet_trust_snr_c = float(sighet_trust_snr_c)
        self.sighet_trust_dlna_min = float(sighet_trust_dlna_min)
        # SNR scaling of the PHASE gate, mirroring the amplitude one above.
        # ``C = 0`` (default) keeps the uniform ``sighet_trust_dphase``, i.e.
        # exactly today's behaviour.
        #
        # Why a uniform phase gate is the wrong shape. The tiered-accuracy
        # spec places gates at a constant TRUE-lnL displacement T, not at a
        # constant parameter offset. For a GB the posterior width in f0 obeys
        # ``sigma_bins * SNR = 0.55`` (measured, flat across every SNR bin of
        # the [GB_JUMP] census), so the posterior width in carrier phase is
        # ``2*pi*0.55/SNR = 3.456/SNR`` rad and the displacement reaching a
        # given T is ``dphase_T = 3.456*sqrt(2T)/SNR``. A FIXED gate therefore
        # sits at ``T = 0.5*(dphase*SNR/3.456)**2`` -- which for the 0.5 rad
        # default is T ~ 0.7 at SNR 8, 21 at SNR 45 and 138 at SNR 115. The
        # spec says accuracy is not required until T ~ 1000, so a uniform
        # gate is ~3 decades too tight for faint sources while being merely
        # tight for loud ones, and it strangles exactly the population whose
        # recovery is in question.
        #
        # ``C_phase = 3.456 * sqrt(2 * T_gate)``: 49 for T=100, 155 for
        # T=1000. Clipped BELOW by ``sighet_trust_dphase`` so arming this can
        # never make the gate tighter than it is today, and above by
        # ``sighet_trust_dphase_max``. Calibrate with GB_SIGHET_TIER_SCAN
        # (see _sighet_tier_scan) rather than by guessing.
        self.sighet_trust_phase_c = float(sighet_trust_phase_c)
        self.sighet_trust_dphase_max = float(sighet_trust_dphase_max)
        if sighet_gate_center not in ("random", "start"):
            raise ValueError(
                f"sighet_gate_center must be 'random' or 'start'; got {sighet_gate_center!r}.")
        self.sighet_gate_center = str(sighet_gate_center)
        if (self.sighet_gate_center == "random" and self.sighet_trust_phase_c > 0
                and not GBSpecialBase._told_phase_c):
            GBSpecialBase._told_phase_c = True      # one line for all moves
            logger.info(
                "Trust gate of the signal heterodyne: %g rad for every source, around a random "
                "centre. GB_SIGHET_TRUST_PHASE_C=%g belongs to the old centre and is not used.",
                self.sighet_trust_dphase_max, self.sighet_trust_phase_c)
        # ANCHOR CHECK (debug, GB_SIGHET_ANCHOR_CHECK=1): at block start,
        # after the reference build and ll_ref evaluation, score the SAME
        # anchor coordinates through the exact engine and compare. At the
        # anchor the heterodyne ratio is exactly 1, so any discrepancy is
        # an ANCHOR-LEVEL offset in the reference/coefficients for that
        # source (window/slab truncation, geometry) — cleanly separated
        # from candidate-displacement error, which the end-of-block audit
        # measures. Found via the 2026-07-30 CPU offender log: a source at
        # |dll| = 7.6 with dlnA = 3e-3 can only be an anchor offset.
        # Costs one exact batched call + one reference rebuild per block.
        self.sighet_anchor_check = bool(sighet_anchor_check)
        if infomat_per_block is not None:
            self.infomat_per_block = bool(infomat_per_block)
        if chol_cache is not None:
            self.chol_cache = bool(chol_cache)

        self.priors = priors
        self.gb = gb
        # Optional WDM-domain likelihood object. Constructed once by the
        # user (typically a gbgpu.gbcomps.GBWDMComputations) and threaded
        # through to BandSorter -> Buffer -> WDMBandLikelihoodEngine when
        # the analysis container's DomainSettingsBase is a WDMSettings.
        # Stays None on the FD path; the FD engine path doesn't touch it.
        self.gb_wdm_comp = gb_wdm_comp
        self.stop_here = True
        # PERMUTED ("fancy") BAND-TEMPERATURE SWAPS -- the whole of
        # ``run_tempering``. ``{BRANCH}_RUN_FANCY_TEMPERING=0`` forces it off for
        # every move of the branch at once (user ruling 2026-09-24: "make
        # sure the run_tempering is entirely turned off because we have no
        # fancy swaps").
        #
        # ⚠ THIS IS THE ONLY RELIABLE OFF SWITCH. ``temper_every_proposes``
        # (GB_TEMPER_EVERY_PROPOSES) only THROTTLES -- see
        # ``_temper_cadence_fire``, where ``n <= 1`` returns True
        # unconditionally, so 0 means "fire always", the exact opposite of
        # off. And per-move ``run_swaps=`` is set from several different
        # expressions in the recipe (``_temper_all_moves or not
        # _temper_on_removal``, hard False on some moves), so there is no
        # single recipe-level value to flip either.
        #
        # ⚠ It does NOT touch the per-repeat VERTICAL rung swaps
        # (GB_TEMPER_VERTICAL). Those live inside the in-model loop, are
        # ADDITIVE to the permuted swaps rather than part of them, and are
        # the transport the convergence work depends on -- turning the
        # fancy swaps off must not silently take them with it.
        #
        # Default: unset -> the caller's value -> today's behaviour exactly.
        _rt = os.environ.get(f"{str(branch_name).upper()}_RUN_FANCY_TEMPERING")
        if _rt is not None and _rt.strip().lower() in ("0", "false"):
            if run_swaps and not getattr(
                    type(self), "_fancy_tempering_off_logged", False):
                type(self)._fancy_tempering_off_logged = True
                logger.info(
                    "[GB_TEMPER] %s_RUN_FANCY_TEMPERING=0: permuted band-temperature "
                    "swaps (run_tempering) are OFF for every %s move. The "
                    "per-repeat VERTICAL rung swaps are unaffected "
                    "(%s_TEMPER_VERTICAL=%s).",
                    str(branch_name).upper(), branch_name,
                    str(branch_name).upper(),
                    os.environ.get(
                        f"{str(branch_name).upper()}_TEMPER_VERTICAL", "0"),
                )
            run_swaps = False
        self.run_swaps = run_swaps
        # Tempering cadence (user design 2026-08-14): a swap-enabled move
        # runs the band-swap stage only when at least this many TOTAL
        # branch proposes (every GBSpecial* propose() in the process,
        # shared census) have elapsed since the branch last tempered.
        # 1 = every eligible propose (legacy). Wired per-move by the
        # recipe: PE stacks carry several swap-enabled moves, so the
        # cadence turns tempering into a per-branch budget (e.g. every 3
        # gb proposes) instead of a per-move duty.
        self.temper_every_proposes = max(1, int(temper_every_proposes))

        if self.backend.uses_cupy:
            self.mempool = self.xp.get_default_memory_pool()
        else:
            # TODO: add a NoOpMempool setup to the backend itself
            self.mempool = _NoOpMempool()

        self.band_edges = band_edges
        self.num_bands = len(band_edges) - 1
        self.start_freq_ind = start_freq_ind
        self.data_length = data_length
        self.waveform_kwargs = waveform_kwargs
        self.parameter_transforms = parameter_transforms
        # NOTE: the constructor ACA (``acs``) is used for SETUP ONLY (domain
        # dispatch, shapes, initial parent binding). It is NOT stored: every
        # run-time fill / likelihood targets the ACA that arrives with the
        # model in :meth:`propose`, which re-binds the parent engine whenever
        # that ACA differs from the one currently bound.

        self._configure_domain(acs)
        self.phase_maximize = phase_maximize

        # Analytic amplitude maximisation of RJ births (search heuristic).
        # The template is linear in amplitude, so a birth's add-delta
        # ``s*d_h - 0.5*s^2*h_h`` is maximised at the ML scale
        # ``s* = d_h/h_h``; rescaling the sampled amplitude/distance to s*
        # lets a well-placed intrinsic draw reach ``delta ~ 0.5*SNR^2``
        # instead of being rejected on a random prior-drawn amplitude. Like
        # phase-max it relaxes strict reversibility, so it is a search
        # heuristic only.
        #
        # INDEPENDENT of phase_maximize (user ruling 2026-09-02: "they
        # should be separate knobs"). It used to DEFAULT-FOLLOW
        # phase_maximize, which is the silent-coupling anti-pattern that
        # already bit twice this campaign (centering-off stripped birth
        # maximization entirely; arming phase max would have silently armed
        # amp max). GB_RJ_AMP_MAXIMIZE=1 is now the ONLY way to arm it.
        self.rj_amp_maximize = _rj_amp_maximize_on()

        # F-stat distance-birth proposal (step 2, supersedes the d_h/h_h pin
        # above). Centers the birth on the F-statistic's 4-parameter maximized
        # amplitude ``A_max`` (Jaranowski-Krol inversion of ``a = M^-1 N``),
        # converts A_max -> distance via (f0, Mc), and DRAWS the birth distance
        # from a lognormal about that center with width set by the F-stat SNR
        # (``ln dist ~ N(ln dist*, 1/SNR)``); phi0/iota/psi are centered on
        # their F-stat maxima. It is a real proposal (density enters the RJ
        # factor), so unlike the pin it is detailed-balance-valid.
        #
        # A_max comes from the NEW domain-native F-stat comps
        # (``GBFDComputations.get_fstat_ll_fd`` / ``GBWDMComputations.
        # get_fstat_ll_wdm`` -> per-binary (N, M)); the Jaranowski-Krol
        # maximization is a SINGLE shared routine
        # (``fstat_maximized_extrinsics``) applied identically to either
        # domain's (N, M). Never the legacy SharedMemoryGBGPU
        # ``gb.get_fstat_ll`` (FD-only; floods a WDM buffer). Defaults to
        # follow ``rj_amp_maximize`` (GB_RJ_AMP_MAXIMIZE, default OFF since
        # 2026-09-02, so this is OFF by default too); when on it
        # replaces the d_h/h_h pin. ``GB_RJ_FSTAT_DIST_BIRTH=0`` falls back to
        # that pin. NOTE: the (N,M)->F path is validated (the proposal grid
        # finds the real source), but the A_max inversion on those pieces is
        # new -- verify births land at sane distances on the first GPU run.
        # TODO (user ruling 2026-10-07, LATER NOT NOW): the distance-birth
        # path is not used and will not be ("we are not using the
        # RJ_FSTAT_DIST_BIRTH and we will not be in the future"; every v8/v9
        # production launcher exports GB_RJ_FSTAT_DIST_BIRTH=0). Consider
        # REMOVING it together with every ``rj_fstat_dist_birth`` gate in this
        # file (grep the attribute; ~11 sites incl. the per-round centers
        # block) and the knob. Nothing load-bearing may sit behind the flag
        # in the meantime (ruling 2026-09-26: "anything important should not
        # be behind that flag" -- it once silently disabled the band-shutoff
        # valve).
        _fdb_env = os.environ.get("GB_RJ_FSTAT_DIST_BIRTH")
        self.rj_fstat_dist_birth = (
            bool(int(_fdb_env)) if _fdb_env is not None
            else bool(self.rj_amp_maximize)
        )
        self._log_dist_range_cache = None

        # PE-mode extrinsic DRAW (user design ruling 2026-08-25). STAGE
        # SPLIT: search RJ stages PIN phi0/cos_iota/psi at the F-stat
        # maximizers and charge them as uniform constants (the historical
        # convention, kept bit-identically — this flag defaults False and
        # the recipe never sets it on a search-named move); the PE stages
        # (rj_fstat_pe / rj_prior_pe) set it from ``GBSettings.
        # pe_extrinsic_draw`` (env GB_PE_EXTRINSIC_DRAW, default ON) so
        # their F-stat distance-birth path DRAWS each extrinsic from a
        # genuine distribution centered on its maximizer — von Mises for
        # phi0, von Mises on the doubled angle for psi, truncated Gaussian
        # in cos iota, each eps-floor-mixed with its uniform law — and
        # charges the real forward/reverse densities in the RJ factors
        # (exact detailed balance). See ``lisatools.sampling.
        # fstat_proposal.pe_extrinsic_rvs`` / ``pe_extrinsic_logpdf`` and
        # :meth:`_pe_extr_active`. False restores the pin + uniform-wash
        # behavior bit-identically.
        self.pe_extrinsic_draw = bool(pe_extrinsic_draw)

        self.snr_lim = snr_lim
        # None (the default) resolves via GB_OPT_SNR_LIMIT (default 5.0).
        # This ctor is the TRUE source of the floor — it hands the value
        # explicitly to every sorter/buffer, so an env sentinel placed
        # only in gbbands never fires (2026-08-26: the probe pin at 8 was
        # silently inert, log still read 5.00). Explicit kwarg (e.g. the
        # VGB move's 0.0) still wins over the env.
        if opt_snr_rej_samp_limit is None:
            opt_snr_rej_samp_limit = float(
                os.environ.get("GB_OPT_SNR_LIMIT", "5.0"))
        # THE RESOLVED FLOOR, kept in a LOCAL as well as on self. The
        # per-(walker, band) stage block below needs this value for its
        # COARSE default, and reading it back off ``self`` made the two
        # blocks silently order-dependent: an earlier arrangement had the
        # stage block ABOVE this line and every default construction raised
        # AttributeError before the first proposal (caught in review, 09-24,
        # after it reached dev). A local cannot be read before it is bound,
        # so the dependency is now a NameError at worst and visible at best.
        _resolved_snr_floor = float(opt_snr_rej_samp_limit)
        self.opt_snr_rej_samp_limit = _resolved_snr_floor
        if snr_rej_detected is None:
            snr_rej_detected = (
                os.environ.get("GB_SNR_REJ_DETECTED", "0") == "1")
        self.snr_rej_detected = bool(snr_rej_detected)
        logger.info(
            "%s: GB SNR prior boundary opt_snr_rej_samp_limit = %.2f "
            "(optimal SNR; search AND pe; births + replacement new-side "
            "+ in-model updates; detected-SNR test %s).",
            name, self.opt_snr_rej_samp_limit,
            "ON" if self.snr_rej_detected else "OFF",
        )

        # ------------------------------------------------------------------
        # PER-(WALKER, BAND) SEARCH STAGE (user request 2026-09-23,
        # GB_SEARCH_STAGE_PER_WALKER, default OFF).
        # ------------------------------------------------------------------
        # The search runs ONE opt-SNR floor for every walker and every band
        # for the whole run, and that is the wrong shape. A band where a
        # walker has already assembled its sources wants a LOWER floor (dig
        # into the faint tail); a band still finding bright sources wants the
        # HIGH floor (do not poison the model with noise births). Those two
        # states coexist at the same iteration, in different bands, and in
        # the SAME band on different walkers.
        #
        # So the floor becomes a function of a (walker, band) STAGE: 0 =
        # COARSE (``opt_snr_limit_search_coarse``), 1 = FINE
        # (``opt_snr_limit_search_fine``). A band promotes once that
        # walker's cold-chain SOURCE COUNT there has stopped changing --
        # see :meth:`_update_search_stages`.
        #
        # OFF is a hard no-op: ``_snr_lim_table`` stays ``None``, the floor
        # stays the scalar float it has always been, and not one array is
        # allocated or persisted.
        self.search_stage_per_walker = bool(search_stage_per_walker)
        self.search_stage_min_iters = int(
            search_stage_min_iters
            if search_stage_min_iters is not None
            else os.environ.get("GB_SEARCH_STAGE_MIN_ITERS", "20")
        )
        # COARSE defaults to whatever this move's floor already resolved to,
        # so arming the feature with no other knob set reproduces today's
        # behaviour until the first promotion. FINE defaults to the PE floor
        # (5.0), which is the relaxed end of the same standing pair.
        _coarse_env = os.environ.get("GB_OPT_SNR_LIMIT_SEARCH_COARSE")
        # ``_resolved_snr_floor`` (the LOCAL bound just above), never
        # ``self.opt_snr_rej_samp_limit``: this default is "whatever this
        # move's floor already resolved to", which is only true while this
        # block runs AFTER that resolution. Reading it off ``self`` is what
        # made that a silent ordering contract, and it was wrong -- see the
        # comment at the assignment.
        self.opt_snr_limit_search_coarse = float(
            opt_snr_limit_search_coarse
            if opt_snr_limit_search_coarse is not None
            else (_coarse_env if _coarse_env is not None
                  else _resolved_snr_floor)
        )
        self.opt_snr_limit_search_fine = float(
            opt_snr_limit_search_fine
            if opt_snr_limit_search_fine is not None
            else os.environ.get("GB_OPT_SNR_LIMIT_SEARCH_FINE", "5.0")
        )
        #: the live ``(nwalkers, num_bands)`` floor table, or ``None`` while
        #: the feature is off. Rebuilt from the stage record once per
        #: proposal and shipped to the sorter/buffer in place of the scalar.
        self._snr_lim_table = None
        self._stage_warned_accept_kernel = False
        self._stage_armed_logged = False
        if self.search_stage_per_walker:
            if self.opt_snr_limit_search_fine > self.opt_snr_limit_search_coarse:
                # Refuse rather than run it backwards. The latch is ONE-WAY
                # on the premise that FINE is a strictly LARGER prior
                # support; inverted, a promotion would TIGHTEN the floor
                # under an assembled model and start rejecting sources that
                # model already holds -- and the in-model gate enforces on
                # every update, not only on birth, so those sources would be
                # frozen out rather than merely un-birthable.
                raise ValueError(
                    f"{name}: GB_SEARCH_STAGE_PER_WALKER needs the FINE "
                    f"opt-SNR floor to be <= the COARSE one, but got "
                    f"fine={self.opt_snr_limit_search_fine} > "
                    f"coarse={self.opt_snr_limit_search_coarse}. The stage "
                    f"latch is one-way because FINE is assumed to be the "
                    f"LARGER prior support; inverted, promoting a band "
                    f"would tighten its floor under an already-assembled "
                    f"model and the in-model SNR gate would freeze out "
                    f"sources the model already holds."
                )
            if self.search_stage_min_iters < 1:
                raise ValueError(
                    f"{name}: GB_SEARCH_STAGE_MIN_ITERS must be >= 1, got "
                    f"{self.search_stage_min_iters}. A patience of 0 would "
                    f"promote every occupied band on its first update, "
                    f"before any equilibrium could have been observed."
                )

        # ------------------------------------------------------------------
        # PER-(WALKER, BAND) RJ SHUTOFF (user request 2026-09-24,
        # GB_SEARCH_BAND_SHUTOFF_PER_WALKER, on in the stock settings). SEARCH ONLY.
        # ------------------------------------------------------------------
        # ADDITIONAL to the existing per-band valve (``_rj_band_shutoff``),
        # which is untouched: the two compose with OR, so a row is frozen if
        # EITHER says so.
        #
        # The criterion is the per-(walker, band) form of the one the recipe
        # already uses to end an RJ stage
        # (``RJRecipeStep.stopping_function``): the cold-chain source count
        # has stopped GROWING over a ``search_shutoff_conv_iter`` window
        # WITHIN THE CURRENT RECIPE STEP. Where the recipe asks that of the
        # whole branch to advance the stage, this asks it of one
        # (walker, band) to stop spending proposals there.
        #
        # SCOPED TO THE STEP, and released when the next one begins: the
        # next step changes the moves, the caps and the floors, so a band
        # that had nothing left to find under the old configuration may have
        # plenty under the new one. A valve that outlived its step would
        # silently freeze exactly the bands the new step was meant to
        # reopen.
        self.search_mode = bool(search_mode)
        self.search_shutoff_per_walker = bool(search_shutoff_per_walker)
        self.search_shutoff_conv_iter = int(
            search_shutoff_conv_iter
            if search_shutoff_conv_iter is not None
            else os.environ.get("GB_SEARCH_BAND_SHUTOFF_CONV_ITER", "5")
        )
        if self.search_shutoff_per_walker and self.search_shutoff_conv_iter < 1:
            raise ValueError(
                f"{name}: GB_SEARCH_BAND_SHUTOFF_CONV_ITER must be >= 1, "
                f"got {self.search_shutoff_conv_iter}. A zero-length "
                f"patience window would freeze every occupied band on "
                f"its first update, before any lnL plateau could have "
                f"been observed."
            )
        #: live reference into ``band_info['band_rj_shutoff_w']``, or None.
        self._rj_band_shutoff_w = None
        #: ⚠ NO ARRAYS ARE HELD HERE (user ruling 2026-09-27: the
        #: tracker "should not be held by a specific move"). The
        #: cold-band-lnL record lives in the GB SUB-STATE's ``band_info``
        #: and is reached through :func:`cold_band_lnl`; this move keeps
        #: only a per-propose VIEW (``_cold_lnl_view``, set in propose and
        #: meaningless outside it) and the dict handle below.
        #:
        #: The reason is structural: the two PURE in-model moves have the
        #: valve disarmed (``is_rj_prop=False``) yet run ~2,800 s of the
        #: iteration's refinement, so a move-owned tracker could never see
        #: the largest part of what it is supposed to measure.
        self._cold_lnl_view = None
        #: WHICH band_info dict the record lives in -- a handle, not the
        #: data. Class-level default below covers moves that never bind.
        self._shutoff_band_info = None
        self._stage_band_lls = None
        #: the per-walker valve's statistic, the band GAIN (user ruling
        #: 2026-10-10), stashed with ``_stage_band_lls`` under one stamp
        self._stage_band_gain = None
        self._stage_band_lls_stamp = None
        self._shutoff_w_warned_lls = False
        #: the recipe-step serial this move is running under. ``None`` until
        #: a recipe step announces itself through :meth:`begin_recipe_step`.
        self._recipe_step_serial = None
        self._shutoff_w_warned_mode = False
        #: stage-convergence counter (occupied (walker, band) pairs not yet
        #: shut). ``None`` = never computed, which is how
        #: ``band_shutoff_w_pending_total`` tells "feature off / no update
        #: yet" apart from a genuine 0. See _publish_shutoff_w_pending.
        self._shutoff_w_pending = None
        self._shutoff_w_shut = 0
        self._shutoff_w_total = 0

        # ------------------------------------------------------------------
        # LEAF-CAP CELL GRID (user design 2026-08-15)
        # ------------------------------------------------------------------
        # Sub-band widths are set by what the likelihood engine can run
        # CONCURRENTLY, which is far wider than the scale at which two GB
        # sources actually get confused (the posterior width). So the leaf
        # caps move off the band grid onto a finer "cap cell" grid: each
        # sub-band is split into ``cap_divisor`` equal pieces and the caps
        # are enforced per piece. NOTHING ELSE MOVES -- scheduling, units,
        # buffers, tempering, band shutoff and the cell-ll credit all stay
        # on the band grid; every cap cell is contained in exactly one band,
        # which is what keeps that separation cheap.
        #
        # ``cap_divisor == 1`` reproduces the pre-2026-08-15 per-band caps
        # BIT-IDENTICALLY (the cap grid IS the band grid and every helper
        # below short-circuits to the band arrays).
        # The knob lives on GBSettings (``gb.cap_divisor`` / GB_CAP_DIVISOR,
        # default 8) and is passed down by the recipe; the move's own
        # default is 1 so any other banded branch (VGB, tests, scripts)
        # keeps the per-band behaviour unless it opts in explicitly.
        self.cap_divisor = max(1, int(cap_divisor or 1))
        # Staggered cap grid (user design 2026-08-20, GB_CAP_STAGGER / the
        # v5 grid): interior cap edges shifted half a cell so NO cap edge
        # coincides with a band edge. Band b still OWNS cells b*K..b*K+K-1
        # (all index arithmetic / reshapes / array sizes unchanged), but
        # cell b*K physically straddles the band-(b-1)/b seam.
        #
        # K == 1 + STAGGER is the MIDPOINT-TO-MIDPOINT grid (user design
        # 2026-08-29): one cap cell per sub-band, running from the midpoint
        # of one sub-band to the midpoint of the next, so every interior
        # cell straddles exactly ONE seam with the seam at its centre and
        # a reach of +/- half a sub-band either side. It used to be forced
        # OFF here ("meaningless at K == 1"), which made the grid the user
        # actually wants inexpressible and pushed the 2026-08-29 v7 restart
        # onto K == 2 -- half-width cells (half the straddle reach), 2x the
        # cells, +39% F-stat candidate rows, and a band owning TWO cells,
        # which is what let a birth into a full straddling cell slip past
        # the old band-saturation gate.
        self.cap_stagger = bool(cap_stagger)
        # IN-MODEL CAP DRIFT GATE (user design 2026-08-20). Root-caused on
        # the confined high-f probe: births respect the per-cell cap gate,
        # but in-model repeats walked leaves ACROSS cell boundaries with no
        # cap re-check (the marked 2026-08-15 TODO), piling 29 leaves into
        # a cap-1 cell. The gate closes the hole: a repeat proposal whose
        # f0 lands in a FOREIGN at-cap cell is vetoed (allowed state space
        # = occupancy <= cap, exactly the birth gate's constraint);
        # within-cell moves and moves that DRAIN over-full cells stay
        # allowed, so legacy piles empty rather than freeze.
        # GB_CAP_DRIFT_GATE=0 disables.
        self.cap_drift_gate = (
            os.environ.get("GB_CAP_DRIFT_GATE", "1") == "1"
        )
        # EDGE-LEAK POLICING (GB_CAP_DRIFT_GATE_EDGE_LEAK, default OFF =
        # today's behavior). _cap_drift_gate_setup short-circuits to None
        # at cap_divisor == 1 WITHOUT overlap on the premise that "cell
        # identity cannot change with f0 (in-model stays in its band
        # window)". THAT PREMISE IS FALSE: the in-model window is the
        # sub-band widened by N/4 bins per side (gbspecialstretch
        # ``new_bin < lo_s - n4_s`` / ``> hi_s + n4_s``), and on
        # RJ-provenance buffers frequency_lims is ITSELF pre-widened by
        # another N/4 (gbbands ``# allow to move over band edge when
        # proposing in-model``). So an in-model move CAN carry a leaf up
        # to N/4 (N/2 on RJ buffers) bins into the neighbouring band --
        # where, with the gate short-circuited, NOTHING checks that
        # band's cap. Arming this keeps the drift gate live in the
        # cells == bands configuration so cross-edge moves are bounded by
        # cap + GB_CAP_INMODEL_HEADROOM instead of being unbounded.
        self.cap_drift_gate_edge_leak = (
            os.environ.get("GB_CAP_DRIFT_GATE_EDGE_LEAK", "0") == "1"
        )
        _be_host = _to_numpy(self.band_edges)
        _cap_edges_host = make_cap_edges(_be_host, self.cap_divisor,
                                         stagger=self.cap_stagger)
        self.cap_edges = self.xp.asarray(_cap_edges_host)
        self.num_cap_cells = self.num_bands * self.cap_divisor
        # per-band lower edge + cap-cell width, for the cell lookup
        self._cap_band_lo = self.xp.asarray(_be_host[:-1])
        self._cap_band_step = self.xp.asarray(
            (_be_host[1:] - _be_host[:-1]) / self.cap_divisor
        )
        # OVERLAPPING CAP CELLS (user design 2026-08-23,
        # GBSettings.cap_overlap_frac / GB_CAP_OVERLAP_FRAC). The stored
        # edge grid NEVER changes -- same edge array, same count, same
        # stride, same stagger, so resume guards and every stored cap
        # array keep their shapes bit-identically. What changes is each
        # cell's SPAN: cell i widens symmetrically to
        # [e_i - x_i, e_{i+1} + x_{i+1}] so that adjacent cells SHARE a
        # fraction ``p = cap_overlap_frac`` of the cell's own width w with
        # each neighbour (p = 0.25 -> the 1/4-overlap / 1/2-alone /
        # 1/4-overlap layout). With stride s (= band_width / K):
        #     w = s / (1 - p),      x = (w - s) / 2 = s * p / (2 * (1 - p))
        # (p = 0.25: w = 4s/3, x = s/6; shared zone 2x = w/4; exclusive
        # core s - 2x = w/2). A leaf is a MEMBER of every widened span
        # containing its f0: exactly 1 in a core, exactly 2 in an overlap
        # zone (p < 0.5 keeps the zones disjoint, enforced below). Every
        # cap census / gate then counts multi-membership and treats a
        # location as AT CAP when ANY covering cell is at its cap
        # (AND-headroom for births and entries).
        #
        # WHY: prevents FORMATION of split sources at cap-cell edges (the
        # flagship 20.38 mHz double-count straddled the cell 4567/4568
        # edge -- each fragment lived under its own cell's cap while the
        # pair shared one posterior mode). Caps only run while armed
        # (search stages; full_pe disarms), so this acts in search only.
        #
        # p = 0 (default) is BIT-IDENTICAL to the exact partition: every
        # overlap branch below is guarded by ``cap_overlap_frac > 0``.
        _p_overlap = float(cap_overlap_frac or 0.0)
        if not (0.0 <= _p_overlap < 0.5):
            raise ValueError(
                f"{name}: cap_overlap_frac (GB_CAP_OVERLAP_FRAC) must be in "
                f"[0, 0.5) -- at 0.5 the exclusive core vanishes and a leaf "
                f"could cover 3+ cells; got {_p_overlap}."
            )
        # Overlap is meaningful at K == 1 too (user config 2026-08-26:
        # cap cells LINED UP with the sub-bands, spans widened by p across
        # the seams) -- the cap grid IS the band grid but every cell
        # polices p into each neighbour, so seam formation control and the
        # drift gate stay active. Only cap_stagger is K>1-only.
        self.cap_overlap_frac = _p_overlap
        self._cap_edge_ext = None
        if self.cap_overlap_frac > 0.0:
            # Per-EDGE half-extension x_i (see make_cap_edge_extensions:
            # derived from the cap-cell step of the band containing edge i;
            # end edges 0 so membership indices stay in range).
            self._cap_edge_ext = self.xp.asarray(
                make_cap_edge_extensions(
                    _be_host, _cap_edges_host, self.cap_divisor,
                    self.cap_overlap_frac,
                )
            )
        #: live reference into ``band_info`` (per CAP CELL); see ``propose``
        self._cap_leaf_cap = None

        self.band_edges = self.xp.asarray(self.band_edges)

        self.rj_proposal_distribution = rj_proposal_distribution
        self.is_rj_prop = is_rj_prop or (self.rj_proposal_distribution is not None)

        # if self.is_rj_prop:
        #     if (self.num_repeat_proposals != 1):
        #         print("Adjusting repeat proposals to 1 for RJ.")

        #     self.num_repeat_proposals = 1

        # setup N vals for bands
        self.band_N_vals = self.xp.asarray(band_N_vals)

        self.num_proposals = 0
        self.search_kwargs = search_kwargs
        # In-model proposal mix: probability of drawing the band-aware group
        # stretch instead of the info-matrix Cholesky jump per repeat round.
        # The default in_model_proposal() is the overridable hook consuming
        # this; subclass it for other proposal components.
        #
        # Env override (knob = capitalized field, branch-prefixed), same
        # idiom as {BRANCH}_JUMP_FACTOR below.
        #
        # ############################################################
        # # TODO -- RE-EXAMINE THE GB GROUP STRETCH'S EFFICACY.       #
        # ############################################################
        # The GB default is 0.0 as of 2026-08-18 (user ruling), i.e. the
        # group stretch is OFF and every in-model repeat draws the
        # info-matrix Cholesky jump. It went 0.5 -> 0.2 -> 0 over two days
        # on measurement, not preference:
        #
        #     [GB_ACCEPT rj_fstat_search] in-model by proposal type --
        #       infomat: cold 600/1928 (0.3112)
        #       stretch: cold   2/472  (0.0042)
        #
        # TWO accepts out of 472 cold attempts. On the SAME run the VGB
        # move's stretch scored 0.4485, so this is the GB *group* stretch
        # specifically -- not stretch as a proposal, and not a broken
        # accept test. Both numbers were taken AFTER the information-matrix
        # basis fix, so the info-matrix branch it is being compared against
        # is the correct one.
        #
        # WHY THIS IS A TODO AND NOT A DELETION. The group stretch is the
        # only in-model component that can move a source a LONG way in one
        # step (it draws a partner from the frequency-window friend table),
        # so it is the natural escape from a local mode -- exactly what the
        # info-matrix Gaussian, which is local by construction, cannot do.
        # Losing it may cost multimodal exploration in a way the acceptance
        # rate does not show. Hypotheses worth testing before writing it
        # off for good:
        #   * the friend table is cold-chain ONLY (build_friend_table masks
        #     ``inds & temp_inds == 0``), so a hot-rung source stretches
        #     toward a COLD partner -- a mismatch that grows with beta;
        #   * partners are drawn by frequency proximity, and a partner at a
        #     very different occupancy fraction / SNR gives a badly-sized
        #     step regardless of where it sits in f0;
        #   * the stretch scale factor is not temperature-aware either.
        # Re-arm with GB_STRETCH_PROBABILITY and read the per-type
        # [GB_ACCEPT] line; anything above ~0.05 cold is worth keeping.
        #
        # Side effects of 0.0, both intended: ``_ensure_proposal_tables``
        # skips the friend-table build entirely, and ``in_model_proposal``
        # never takes its stretch branch.
        #
        # VGB: its ctor (``_vgb_inmodel_defaults``) passes 0.0 under the
        # default VGB_INMODEL_PROPOSAL=observable / eigen and 1.0 only under
        # ``stretch`` (the pre-2026-09-15 pure-stretch configuration).
        #
        # NOTE (as the code stands): the ``branch_name`` attribute is not assigned
        # until further down this ctor, so the ``getattr`` below always
        # resolves to ``"gb"`` and reads GB_STRETCH_PROBABILITY for every
        # move, VGB included. The same holds for the ``_JUMP_FACTOR`` read
        # below (v9 exports GB_JUMP_FACTOR=1.2).
        self.stretch_probability = float(stretch_probability)
        _sp_env = os.environ.get(
            getattr(self, "branch_name", "gb").upper() + "_STRETCH_PROBABILITY")
        if _sp_env:
            self.stretch_probability = float(_sp_env)
        # Band-unit stride (``{BRANCH}_BAND_UNIT_STRIDE`` env wins over the
        # ctor kwarg): stride k partitions bands into k units by
        # ``band_index % k``; same-unit bands run CONCURRENTLY with k - 1
        # closed bands between them. 2 (default) = the legacy odd/even
        # parity scheduling, bit-identical. Honored by BOTH the proposal
        # unit loop (run_proposal) and the tempering unit loop
        # (run_tempering).
        self.band_units = _resolve_band_unit_stride(branch_name, band_units)
        # ---- band-class SCAN SCHEDULE (order + repeats), all default-OFF ----
        # These change only WHEN each residue class is opened, never WHICH
        # bands belong to it: stride and membership are untouched, band b
        # stays in class b % band_units for every walker, band_edges stays
        # one global 1-D array, and band b means the same Hz for everyone.
        #
        # {BRANCH}_BAND_UNIT_START_PER_WALKER -- per-walker start of the
        #   rotation; {BRANCH}_BAND_UNIT_DIR_PER_WALKER -- per-walker +/-1
        #   direction. These apply in BOTH SEARCH AND PE (user ruling
        #   2026-08-29), so their detailed-balance safety is load-bearing,
        #   not a search-stage convenience: both draws are UNIFORM AND
        #   STATE-INDEPENDENT (see _draw_unit_scan_schedule), and that is
        #   the whole argument. It must never be weakened into a heuristic
        #   ("which walker looks stuck", by logL, by occupancy).
        self.band_unit_start_per_walker = _resolve_band_unit_start_per_walker(
            branch_name, band_unit_start_per_walker
        )
        self.band_unit_dir_per_walker = _resolve_band_unit_dir_per_walker(
            branch_name, band_unit_dir_per_walker
        )
        # ORTHOGONALITY concurrency diagnostic (physics ruling; 2026-08-15
        # support-based form -- see check_band_support_separation): the
        # gap between same-unit bands is compared against the sum of the
        # edge-source FD half-supports get_N(f_edge)/Tobs. HARD
        # enforcement lives at band-grid BUILD time (the get_n builder
        # raises; the width rule guarantees stride 2 there); here the
        # ctor only LOGS the verdict + minimum safe stride -- the legacy
        # uniform grids fail this conservative envelope at high f by
        # design (their +-1-layer WDM windows, not the FD support, are
        # the operative bound; measured-safe) and must never be refused.
        # The [GB_ORTHO_LL] runtime monitor (default ON) is the
        # accuracy backstop for every grid. WDM basis only.
        if isinstance(self._basis_settings, WDMSettings):
            from .bands import check_band_support_separation

            try:
                _sep = check_band_support_separation(
                    band_edges,
                    float(self._basis_settings.Tobs),
                    self.band_units,
                    enforce=False,
                    context=f"{name or type(self).__name__} "
                            f"(branch {branch_name})",
                )
                logger.info(
                    "%s: support-based same-unit separation at stride %d: "
                    "passes=%s, min safe stride %s (sep_factor %.3g).",
                    name or type(self).__name__, self.band_units,
                    _sep["passes"], str(_sep["min_safe_stride"]),
                    float(_sep["sep_factor"]),
                )
            except Exception as exc:  # diagnostic only -- never block a move
                logger.warning(
                    "%s: support-separation diagnostic skipped: %r",
                    name or type(self).__name__, exc,
                )
        # Info-matrix jump scale (Gaussian draw through the Cholesky factor).
        self.jump_factor = float(jump_factor)
        # Env override (knob = capitalized field, branch-prefixed). The
        # measured in-model info-mat acceptance at the 0.005 default was
        # 0.95 -- steps ~0.5% of a posterior sigma; the optimal Gaussian
        # jump for a well-scaled Fisher is ~2.38/sqrt(d) with acceptance
        # ~0.23, so this knob is the direct mixing lever.
        _jf_env = os.environ.get(
            getattr(self, "branch_name", "gb").upper() + "_JUMP_FACTOR")
        if _jf_env:
            self.jump_factor = float(_jf_env)
        self._fdot_scale = 1e-16

        # Parent binding: config-only FD comp + move-level engine. A user-
        # supplied gb_fd_comp is honored as-is; otherwise one is built from
        # the ACA's FDSettings -- data holders are passed to it at call
        # time, so ACA changes only rewire the engine (see _bind_parent_acs,
        # re-invoked from propose()).
        self.transform_fn = self.parameter_transforms

        # Branch + sampled-basis roles, derived from the transform container
        # (never hardcoded index literals): the GB reference basis keeps its
        # historical columns (f0@1, fdot@2, phi0@3) because that is what its
        # input_basis says, and a reduced basis (e.g. the 5D VGB basis with
        # f0/sky as per-leaf fills) resolves to its own columns / to None.
        self.branch_name = branch_name
        # Fraction of the RJ-eligible slots that receive a birth/death flip
        # attempt each proposal. The subset is drawn ONCE per proposal at
        # random WITHOUT replacement (see _apply_rj_flip_fraction); rows
        # outside it skip the flip while the in-model repeats still visit
        # them. 1.0 (default) = every slot, the historical behavior.
        # Kwarg ``rj_flip_fraction`` wins; env ``{BRANCH}_RJ_FLIP_FRACTION``
        # next; then the builder's ``rj_flip_fraction_default`` (the stock
        # recipe passes GB_SEARCH_RJ_FLIP_FRACTION for search-cycle RJ moves
        # and GB_PE_RJ_FLIP_FRACTION for PE-cycle ones, each 0.2 when unset;
        # the v9 launchers export 1.0 / 0.1).
        # VGB is fixed-leaf (nleaves_min == nleaves_max, NO RJ), so it gets
        # no RJ knob surface: pinned to 1.0, env/default ignored.
        self.rj_flip_fraction = _resolve_rj_flip_fraction(
            branch_name,
            kwargs.get("rj_flip_fraction", None),
            kwargs.get("rj_flip_fraction_default", 1.0),
        )
        # Per-class in-model repeat budgets (USER RULING 2026-08-15).
        # Survivors pooled for the end-of-unit in-model phase carry their
        # PICK-TIME provenance: "newborn" = the row was DEAD when picked
        # (an accepted birth); "mature" = it was ALIVE (a death-rejected
        # survivor; removal/replace pools are 100% mature by construction).
        # Search-mode defaults polish newborns hard (200) and survivors
        # lightly (25); PE uses the move's plain ``num_repeat_proposals``
        # budget (stock 100) for BOTH classes, which also keeps lite
        # presets (num_repeat_proposals=2) cheap. Resolution mirrors
        # ``rj_flip_fraction``: explicit kwarg > env
        # ``{BRANCH}_INMODEL_REPEATS_{NEWBORN,SURVIVOR}`` > the builder's
        # ``inmodel_repeats_{newborn,survivor}_default`` kwarg > the mode
        # default, with the mode read from ``{BRANCH}_MODE`` (the same env
        # that seeds the stock ``gb.mode`` field; default "pe"). Budgets
        # are FIXED, never adaptive/early-exit (fixed batch shapes are
        # what makes CUDA-graph capture possible later). Consumed by the
        # RJ round machinery only (see run_proposal / the direct-batch
        # in-model phase); pure in-model moves (``is_rj_prop=False``,
        # e.g. the search "in_model" move and VGB) keep
        # ``num_repeat_proposals`` untouched.
        _nb_mode_default, _surv_mode_default = _inmodel_repeats_mode_defaults(
            branch_name, self.num_repeat_proposals
        )
        self.inmodel_repeats_newborn = _resolve_inmodel_repeats(
            branch_name, "newborn",
            kwargs.get("inmodel_repeats_newborn", None),
            kwargs.get("inmodel_repeats_newborn_default", _nb_mode_default),
        )
        self.inmodel_repeats_survivor = _resolve_inmodel_repeats(
            branch_name, "survivor",
            kwargs.get("inmodel_repeats_survivor", None),
            kwargs.get(
                "inmodel_repeats_survivor_default", _surv_mode_default
            ),
        )
        # CONVERGENCE-DRIVEN in-model polish (user design 2026-09-24,
        # GB_INMODEL_CONVERGE, default OFF = a hard no-op). Instead of
        # spending the fixed per-class budget on every source, the
        # in-model phase of a search RJ move runs each
        # (walker, band) COLUMN until its cell likelihood stops improving
        # by D/2 over ``inmodel_converge_iters`` in-model repeats and
        # retires it. On the direct RJ batch path the freed slots are also
        # refilled from the pending pool (``_converge_refill_loop``); the v9
        # launchers run the GROUPED path (GB_RJ_DIRECT_BATCH=0), where the
        # rule applies per class at the grouped flush and there is no refill.
        # See ``_InModelConvergeState`` for the rule (and for why the cap
        # gate's literal form does NOT port to a per-repeat clock) and
        # ``_converge_state_for`` / ``_run_in_model_repeats`` for the driver.
        self.inmodel_converge = _resolve_converge_knob(
            branch_name, "", kwargs.get("inmodel_converge", None),
            kwargs.get("inmodel_converge_default", "off"),
            _converge_cast_mode,
        )
        # W = 100 (user ruling 2026-09-24, raised from the 50 of the
        # ruling earlier the same day). Read (thresh, W) as a RATE: a row
        # is retired once its best improves by less than thresh/W lnL per
        # repeat -- 0.04 at the defaults, which tracks climbs out to
        # ~300 repeats (at W=50 the rule gave up on those at 76).
        #
        # ⚠ AT W=100 THIS MODE IS A SPEND, NOT A SAVING. The FLOOR -- what
        # a row that converged instantly still pays -- is W + 1 = 101,
        # already above the stock newborn budget of 100, so every row
        # costs at least what it costs today and the slow tail costs up to
        # the ceiling (4x). That is the deliberate trade: sources finish
        # climbing instead of being cut off at a fixed 100. The
        # [GB_IMCONV] work ratio reports the price per phase; W=50 (floor
        # 51) is the setting that makes it a saving instead.
        self.inmodel_converge_iters = _resolve_converge_knob(
            branch_name, "iters", kwargs.get("inmodel_converge_iters", None),
            kwargs.get("inmodel_converge_iters_default", 100),
            _converge_cast_window,
        )
        # SURVIVOR window (2026-09-25). 0 = "same as the newborn window",
        # which is the historical behaviour. The window is a FLOOR on block
        # length, survivors are 96.3% of all converging in-model work, and
        # on job 628 their mean block was 276-306 repeats against a floor of
        # 255 -- so the floor, not convergence, was setting the bill.
        # ⚠ The DLL is DERIVED from this so the enforced RATE (thresh/window
        # lnL per repeat) is unchanged; see _converge_state_for.
        self.inmodel_converge_iters_survivor = _resolve_converge_knob(
            branch_name, "iters_survivor",
            kwargs.get("inmodel_converge_iters_survivor", None),
            kwargs.get("inmodel_converge_iters_survivor_default", 0),
            lambda v: int(v),
        )
        # D/2 -- the same threshold, and the same reasoning, as the leaf
        # cap's lnL-improvement gate (_update_band_leaf_caps): the log
        # likelihood a genuinely new D-parameter source has to buy.
        self.inmodel_converge_dll = _resolve_converge_knob(
            branch_name, "dll", kwargs.get("inmodel_converge_dll", None),
            kwargs.get("inmodel_converge_dll_default",
                       0.5 * float(self.leaf_cap_ndim)),
            float,
        )
        # Ceiling on the repeats ONE ROW may accumulate; 0 = 4x the class
        # budget, resolved per class at the call site (400 at the stock
        # newborn 100). This ceiling -- NOT the class budget -- is what
        # bounds a block: "run in-model until each converges ... more than
        # 100 steps, and the steps are unique to each walking source"
        # (user, 2026-09-24). The class budget survives only as the scale
        # the ceiling is derived from, and as the budget the fixed-budget
        # path keeps using when this mode is off.
        self.inmodel_converge_max = _resolve_converge_knob(
            branch_name, "max", kwargs.get("inmodel_converge_max", None),
            kwargs.get("inmodel_converge_max_default", 0), int,
        )
        # SWAP TRIGGER / tail control: end the block once this fraction of
        # its (walker, band) COLUMNS has fully retired -- every gated rung
        # of them frozen. With the refill on this is what "a full band is
        # done, swap it out" means in practice; with it off it just trims
        # the tail, which matters because a repeat is ~99% host-side launch
        # overhead (v7: ~70 ms/step, 0.41 ms of it kernel), so a long tail
        # of a handful of live rows still pays most of a full repeat.
        #
        # DEFAULT 0.5, NOT 1.0. At 1.0 the block runs until EVERY column is
        # done, so they all retire together, nothing carries, and the
        # refill loop degenerates into exactly the fixed chunk loop it
        # replaced -- i.e. 1.0 silently disables the refill. Set it to 1.0
        # deliberately when you want the freeze WITHOUT the swap-out (and
        # then ``..._REFILL=0`` says so more honestly).
        self.inmodel_converge_stop_frac = _resolve_converge_knob(
            branch_name, "stop_frac",
            kwargs.get("inmodel_converge_stop_frac", None),
            kwargs.get("inmodel_converge_stop_frac_default", 0.5),
            _converge_cast_swap_frac,
        )
        # LADDER GATE: the coldest fraction of the ladder is what the block
        # waits on (user ruling 2026-09-24 -- "make sure the upper half of
        # temperatures do not hold us up, so once the lower have converged
        # we can move on"). 1.0 restores "every rung must converge".
        # See _converge_gate_mask / _InModelConvergeState for why a hot
        # rung cannot meaningfully pass this test and why it is still left
        # sampling rather than frozen.
        self.inmodel_converge_gate_frac = _resolve_converge_knob(
            branch_name, "gate_frac",
            kwargs.get("inmodel_converge_gate_frac", None),
            kwargs.get("inmodel_converge_gate_frac_default", 0.5),
            _converge_cast_swap_frac,
        )
        # COLUMN REFILL (user ruling 2026-09-24): when a whole band is
        # done, swap it out for a new one instead of waiting on the
        # others. ON with the mode. ⚠ each generation re-pays one block
        # setup (~73 in-model repeats measured); 0 keeps every column in
        # place for the life of its block, which is strictly cheaper in
        # setups and strictly worse in slot occupancy. A/B it on the
        # [GB_IMCONV] line's generation count and work ratio.
        self.inmodel_converge_refill = _resolve_converge_knob(
            branch_name, "refill",
            kwargs.get("inmodel_converge_refill", None),
            kwargs.get("inmodel_converge_refill_default", True),
            _converge_cast_refill,
        )
        # Which pick-time provenance classes the driver runs. The ask was
        # newborns ("when an rj is birthed"); mature survivors keep their
        # fixed budget unless asked for explicitly.
        self.inmodel_converge_classes = _resolve_converge_knob(
            branch_name, "classes",
            kwargs.get("inmodel_converge_classes", None),
            kwargs.get("inmodel_converge_classes_default", "newborn"),
            _converge_cast_classes,
        )
        # ---- IN-MODEL GROUP CONVERGENCE (user design 2026-09-24) ----------
        # A PURE in-model move ({BRANCH}_INMODEL_GROUP=1, is_rj_prop=False
        # only) repeats its whole pass until every (walker, band) sub-band's
        # COLD-CHAIN logL has converged, shutting each sub-band off as it
        # does. Scoped to ONE proposal -- see _InModelGroupState for the
        # three-scope table and for why the statistic is a sum of accepted
        # deltas rather than a measured sub-band likelihood.
        self.inmodel_group = _resolve_converge_knob(
            branch_name, "", kwargs.get("inmodel_group", None),
            kwargs.get("inmodel_group_default", False), _converge_cast_refill,
            family="INMODEL_GROUP",
        )
        # W in PASSES of the whole move (not repeats). Small by construction:
        # one pass is already num_repeat_proposals repeats per source, so the
        # per-pass gain is a much coarser quantity than the per-repeat one
        # and does not need the 100-repeat window the row rule does.
        self.inmodel_group_iters = _resolve_converge_knob(
            branch_name, "iters",
            kwargs.get("inmodel_group_iters", None),
            kwargs.get("inmodel_group_iters_default", 3),
            _converge_cast_window, family="INMODEL_GROUP",
        )
        self.inmodel_group_dll = _resolve_converge_knob(
            branch_name, "dll", kwargs.get("inmodel_group_dll", None),
            kwargs.get("inmodel_group_dll_default",
                       0.5 * float(self.leaf_cap_ndim)),
            float, family="INMODEL_GROUP",
        )
        # ⚠ Hard bound on the passes. This group is unbounded by
        # construction, so this is a COST knob, not a safety net: one pass
        # is a full sweep of every source at num_repeat_proposals repeats.
        self.inmodel_group_max_passes = _resolve_converge_knob(
            branch_name, "max_passes",
            kwargs.get("inmodel_group_max_passes", None),
            kwargs.get("inmodel_group_max_passes_default", 20), int,
            family="INMODEL_GROUP",
        )
        # USER RULING 2026-09-24: FLAT. "When a source is birthed, it is
        # per-source. During the special in-model only proposals it is
        # per-sub-band. I want flat D/2. This will focus more resources on
        # the sub-bands with more sources."
        #
        # So the occupancy scaling is INTENDED, not a defect: a dense band
        # posts a larger per-pass gain, clears the flat threshold for
        # longer, and therefore gets more passes -- which is where the
        # sources are. "per_source" (divide by the band's live cold count
        # first) is kept as the alternative and is what the row-level rule
        # effectively does at birth; both numbers are logged every pass so
        # the ruling can be revisited against data rather than argument.
        self.inmodel_group_scale = _resolve_converge_knob(
            branch_name, "scale",
            kwargs.get("inmodel_group_scale", None),
            kwargs.get("inmodel_group_scale_default", "flat"),
            _converge_cast_scale, family="INMODEL_GROUP",
        )
        # Per-repeat VERTICAL band-temperature swaps inside the in-model
        # loop (default OFF = today's behavior). Additive to -- never a
        # replacement for -- the permuted swaps in ``run_tempering``. Since
        # 2026-09-24 the ladder also adapts from the vertical census
        # (``_vertical_adapt_ladder``), which is what keeps it moving when
        # {BRANCH}_RUN_FANCY_TEMPERING=0 turns ``run_tempering`` off (v9 GB).
        self.temper_vertical = _resolve_temper_vertical(
            branch_name, kwargs.get("temper_vertical", None)
        )
        self._temper_rng = None
        # Cell -> slot ordering. "band" makes sub-band columns contiguous so
        # vertical swap partners are co-resident; separate knob from
        # ``temper_vertical`` so its packing cost is measurable alone.
        # Default follows the swap: vertical swaps REQUIRE every rung of a
        # (walker, band) column staged together (user requirement
        # 2026-09-10), which is what "band" ordering delivers. The knob was
        # opt-in from 08-18 to 09-10 and no production script set it, so
        # every v8 job ran vertical swaps on "count" order with partners by
        # coincidence only. An explicit knob/kwarg still wins.
        self.temper_cell_order = _resolve_temper_cell_order(
            branch_name, kwargs.get("temper_cell_order", None),
            default=("band" if self.temper_vertical else "count"),
        )
        self.use_info_mat_proposal = bool(use_info_mat_proposal)
        self.swap_on_in_model = bool(swap_on_in_model)
        if self.transform_fn is not None and hasattr(self.transform_fn, "input_basis"):
            _ib = list(self.transform_fn.input_basis)
            self._f0_col = _ib.index("f0") if "f0" in _ib else None
            self._phi0_col = _ib.index("phi0") if "phi0" in _ib else None
            # CONDITIONING column only -- the proposal draws in y = x / s and
            # maps back with * s, so ``s`` cancels analytically and matters
            # ONLY through the eigen-floor in _compute_proposal_cholesky. It
            # exists because a SAMPLED fdot is ~1e-16 in its own units, which
            # alone puts its eigenvalue ~1e32 below the rest of the spectrum.
            # It must therefore match a literal ``fdot`` column and nothing
            # else. Matching ``Mc`` (2026-08-17) applied s = 1e-16 to a
            # column whose natural scale is O(0.1-1): that drove the Mc
            # eigenvalue under the 1e-10 relative floor, so the Mc proposal
            # width came out as 1e-16 / sqrt(1e-10 * lambda_max) -- a number
            # set by the floor, not by curvature. Measured against a direct
            # sampling-basis second-difference matrix, the resulting Mc step
            # was 1.1e-15 x the true posterior width (see
            # tests/test_gb_infomat_basis.py), i.e. Mc never moved.
            self._fdot_col = _ib.index("fdot") if "fdot" in _ib else None
            # 9th column of the fdot_astro ratio basis (None otherwise).
            self._fdot_astro_col = (
                _ib.index("fdot_astro_ratio") if "fdot_astro_ratio" in _ib
                else None
            )
            # Columns the per-eigenaxis proposal needs to build the exact
            # (dist, Mc, r) fiber tangent. Absent in the 8-column / VGB
            # bases, which is why every use below is guarded.
            self._dist_col = _ib.index("dist") if "dist" in _ib else None
            self._mc_col = _ib.index("Mc") if "Mc" in _ib else None
        else:
            # legacy GB layout when no container is supplied
            self._f0_col, self._fdot_col, self._phi0_col = 1, 2, 3
            self._dist_col = self._mc_col = None
            self._fdot_astro_col = None
        # Per-leaf fill metadata (Eryn per-leaf fill_dict): position of f0
        # among the fill keys + the (nleaves, n_fill) value table, for band
        # assignment when f0 is not a sampled column.
        self._per_leaf_fill = getattr(self.transform_fn, "n_leaf_fills", None) is not None
        self._f0_fill_col = None
        if self._per_leaf_fill:
            _fill_keys = list(self.transform_fn.original_fill_dict[0].keys())
            if "f0" in _fill_keys:
                self._f0_fill_col = _fill_keys.index("f0")
        if self._f0_col is None and self._f0_fill_col is None:
            raise ValueError(
                f"{type(self).__name__}: 'f0' must be either a sampled column of the "
                "transform input basis or a per-leaf fill key (band machinery needs it)."
            )
        if preserve_leaf_identity is None:
            preserve_leaf_identity = self._f0_col is None
        self.preserve_leaf_identity = bool(preserve_leaf_identity)
        # Whether propose() builds the cold-chain frequency friend table for
        # the group stretch (subclasses with their own partner scheme skip it).
        self._build_friend_table = True
        # Shared info-matrix Cholesky table (cold-chain, frequency-sorted).
        # Persists ACROSS proposals -- unlike the friend table, rebuilding it
        # costs ~17 waveform evaluations per cold-chain source, so it is
        # refreshed on a cadence rather than every proposal. Not built at all
        # under GB_INFOMAT_PER_BLOCK=1 (the v9 setting: exact per-block
        # matrices, see ``_ensure_proposal_tables``).
        self._infomat_freqs_sorted = None
        self._infomat_chol_sorted = None
        # Set per proposal; guards the once-per-sorter table indexing.
        self._tables_indexed = False
        self._gb_fd_comp_user_supplied = gb_fd_comp is not None
        self.gb_fd_comp = gb_fd_comp
        self._proposal_orbits = orbits
        self._proposal_tdi_config = tdi_config
        self._t_ref = float(t_ref)
        self._bind_parent_acs(acs)


    def _configure_domain(self, acs) -> None:
        """Derive ``self.fd`` / ``self.df`` / ``self._basis_settings`` from an ACA.

        The band-index math uses ``df = 1 / Tobs`` consistently across FD
        and WDM (FD: equals ``acs.df``; WDM: ``acs.df == layer_df`` differs,
        so we recompute). ``self.fd`` is only meaningful in the FD path.
        Called by the constructor and again at every propose.

        Args:
            acs (AnalysisContainerArray): Its ``settings`` must be
                :class:`~lisatools.domains.FDSettings` or
                :class:`~lisatools.domains.WDMSettings`.

        Raises:
            NotImplementedError: For any other domain settings class.
        """

        # TODO: make this more generic
        if isinstance(acs.settings, FDSettings):
            self.fd = acs.f_arr.copy()
            self.df = float(self.fd[1] - self.fd[0])
        elif isinstance(acs.settings, WDMSettings):
            self.fd = None
            self.df = 1.0 / acs.settings.Tobs
        else:
            raise NotImplementedError(
                f"GBSpecialBase does not support basis domain "
                f"{type(acs.settings).__name__}."
            )
        self._basis_settings = acs.settings

    def _bind_parent_acs(self, acs) -> None:
        """(Re)bind the parent-level engine to ``acs``.

        Every run-time fill / likelihood targets the ACA that arrives with
        the model in :meth:`propose`; the constructor ACA only provides the
        initial binding. Post-2026-07 the FD comp is CONFIG-ONLY
        (``GBFDComputations(fd_settings, t_ref, ...)``) -- data holders are
        passed at get_ll/fill_global time, so an ACA change only refreshes
        the engine wiring here, never any C-side data pointers.

        No-op when ``acs`` (and its first linear data array) is the one already
        bound. On the FD basis it (re)builds the move's ``gb_fd_comp`` unless one was
        user-supplied; on both bases it rebuilds the move's ``_likelihood_engine``
        (:func:`~lisatools.globalfit.moves.gbbands.make_routed_band_engine`), used
        for the cold-chain parent-residual fills.

        Args:
            acs (AnalysisContainerArray): The ACA to bind.

        Raises:
            ValueError: On the FD basis with no ``tdi_config`` and no ``gb_fd_comp``.
        """
        token = (id(acs), id(acs.linear_data_arr[0]))
        if getattr(self, "_parent_acs_token", None) == token:
            return

        # The parent is itself a window of the global rfft grid starting at
        # ``start_freq_ind``; the engine's bounds mask uses this when the
        # holder itself can't resolve per-row starts.
        self._parent_start_inds = self.xp.full(
            int(acs.acs_total_entries), int(self.start_freq_ind),
            dtype=self.xp.int32,
        )

        if isinstance(acs.settings, FDSettings):
            if self._gb_fd_comp_user_supplied:
                if getattr(self, "_parent_acs_token", None) is not None:
                    logger.warning(
                        f"{self.name}: parent ACA changed but gb_fd_comp was "
                        "user-supplied; keeping the user's comp."
                    )
            elif (
                self.gb_fd_comp is None
                # Rebuild if the grid config drifted (band re-slice etc.);
                # cheap, no data pointers involved.
                or self.gb_fd_comp.df != float(self._basis_settings.df)
                or self.gb_fd_comp.ind_min != int(self._basis_settings.ind_min)
                or self.gb_fd_comp.ind_max != int(self._basis_settings.ind_max)
            ):
                # TODO: check this a little further
                from gbgpu.gbcomps import GBFDComputations

                if self._proposal_tdi_config is None:
                    raise ValueError(
                        "FD-basis GB moves need tdi_config= (and orbits=) to "
                        "build the GBFDComputations comp, or pass "
                        "gb_fd_comp= directly."
                    )
                orbits_in = (
                    self._proposal_orbits
                    if self._proposal_orbits is not None
                    else getattr(self.gb, "orbits", None)
                )
                self.gb_fd_comp = GBFDComputations(
                    self._basis_settings,
                    self._t_ref,
                    N_sparse=int(self.band_N_vals.max()),
                    orbits=orbits_in, tdi_config=self._proposal_tdi_config,
                    force_backend=self.force_backend,
                    d_d=0.0,
                    tdi_type=self.waveform_kwargs.get(
                        "tdi_channel_setup", "XYZ"),
                    nchannels=acs.nchannels,
                )

        # Move-level engine for parent-residual fills (cold-chain
        # open/close). Same domain dispatch as the sub-band buffer's engine;
        # the parent ACA has no per-slot ``min_freq_inds``, so the FD engine
        # falls back to ``start_freq_inds`` (one shared window start per
        # walker row). Routed: a multi-shard parent ACA partitions each
        # fill by the walker's owning GPU split and runs each shard against
        # its own device-local comp replica.
        self._likelihood_engine = make_routed_band_engine(
            self._basis_settings,
            xp=self.xp,
            gb=self.gb,
            gb_fd_comp=self.gb_fd_comp,
            gb_wdm_comp=self.gb_wdm_comp,
            nchannels=acs.nchannels,
            tdi_channel_setup=self.waveform_kwargs.get("tdi_channel_setup"),
            df=self.df,
            start_freq_inds=self._parent_start_inds,
            data_length=acs.data_length,
        )
        self._parent_acs_token = token

    def setup(self, model, branches):
        """Per-propose setup hook; a no-op here.

        Called at the start of every propose. Overridden by
        :class:`GBSpecialRJFStatGridMove` (advance the F-stat refit clock and run
        the epoch fit) and by :class:`GBSpecialRJSerialSearchMCMC`,
        :class:`GBParaSearchRJMove` and :class:`GBSpecialRJRefitMove`.

        Args:
            model (eryn.model.Model): The sampler model.
            branches (dict): The state's branches.
        """
        return

    @classmethod
    def supported_backends(cls):
        """Backends this module can run on, GPU first.

        Returns:
            list[str]: ``lisatools_<tag>`` for each tag ``GPU_RECOMMENDED`` returns
            (e.g. ``lisatools_cuda13x`` ... ``lisatools_cpu``).
        """
        return ["lisatools_" + _tmp for _tmp in cls.GPU_RECOMMENDED()]

    def adjust_sources_in_residual_buffer(
        self, factor, model, band_sorter: BandSorter, *args, **kwargs
    ) -> None:
        """Add or remove sources from the main residual buffer.

        Domain-agnostic: uses ``self._likelihood_engine.fill_template`` to
        work with both FD and WDM domains. The ``factor`` controls whether
        sources are added (``-1``, reducing the residual) or removed (``+1``,
        restoring them to the residual). Writes into
        ``model.analysis_container_arr`` in place; a selection with no alive
        source is a no-op.

        Args:
            factor (int): ``+1`` or ``-1``.
            model (eryn.model.Model): Carries ``analysis_container_arr``.
            band_sorter (BandSorter): Source table.
            *args: Forwarded to ``band_sorter.get_subset``.
            **kwargs: Forwarded to ``band_sorter.get_subset`` (``units``,
                ``remainder``, ``temp``, ``walker``, ``leaf``, ``band``,
                ``apply_inds``, ``special_band_inds``, ``extra_bool``, ``full_bool``).

        Raises:
            AssertionError: On a ``factor`` other than ``+-1``, or (FD basis) a
                source window outside the parent data range.
        """
        assert isinstance(factor, int) and (factor == -1 or factor == +1)

        subset = band_sorter.get_subset(*args, **kwargs)

        if subset is None or subset.inds.sum().item() == 0:
            return

        params_in = subset.coords_in[subset.inds]
        walkers_in = subset.walker_inds[subset.inds].astype(self.xp.int32)
        N_vals_in = subset.N_vals[subset.inds]

        # FD-specific bounds checks (only meaningful when basis is FD).
        # WDM bounds are checked internally by the engine's layer-indexing.
        if isinstance(self._basis_settings, FDSettings):
            f_bin = (params_in[:, 1] / self.df).astype(int) - int(self.start_freq_ind)
            assert not np.any(
                f_bin + (N_vals_in / 2) > model.analysis_container_arr.data_length
            ), "cold-chain source window exceeds the parent data range"
            assert not np.any(f_bin - (N_vals_in / 2) < 0), (
                "cold-chain source window falls below the parent data range"
            )

        # ``coords_in`` is already in physical units; dispatch via the engine.
        self._likelihood_engine.fill_template(
            model.analysis_container_arr,
            params_in,
            walkers_in,
            N_vals_in,
            factor=factor,
            waveform_kwargs=self.waveform_kwargs,
        )

    def remove_cold_chain_sources_from_residual(self, *args, **kwargs) -> None:
        """:meth:`remove_sources_from_residual` restricted to alive cold-chain rows.

        Forces ``temp`` to 0 and ``apply_inds`` to True. Called at every band-unit open.

        Args:
            *args: ``(model, band_sorter, ...)``, forwarded.
            **kwargs: Forwarded (``temp`` / ``apply_inds`` are overwritten).
        """
        kwargs["temp"] = 0
        kwargs["apply_inds"] = True
        self.remove_sources_from_residual(*args, **kwargs)

    def remove_sources_from_residual(self, *args, **kwargs) -> None:
        """Restore the selected sources' templates to the residual (factor ``+1``).

        Args:
            *args: Forwarded to :meth:`adjust_sources_in_residual_buffer`.
            **kwargs: Forwarded to :meth:`adjust_sources_in_residual_buffer`.
        """
        self.adjust_sources_in_residual_buffer(+1, *args, **kwargs)

    def add_cold_chain_sources_to_residual(self, *args, **kwargs) -> None:
        """:meth:`add_sources_to_residual` restricted to alive cold-chain rows.

        Forces ``temp`` to 0 and ``apply_inds`` to True. Called at every band-unit close.

        Args:
            *args: ``(model, band_sorter, ...)``, forwarded.
            **kwargs: Forwarded (``temp`` / ``apply_inds`` are overwritten).
        """
        kwargs["temp"] = 0
        kwargs["apply_inds"] = True
        self.add_sources_to_residual(*args, **kwargs)

    def add_sources_to_residual(self, *args, **kwargs) -> None:
        """Subtract the selected sources' templates from the residual (factor ``-1``).

        Args:
            *args: Forwarded to :meth:`adjust_sources_in_residual_buffer`.
            **kwargs: Forwarded to :meth:`adjust_sources_in_residual_buffer`.
        """
        self.adjust_sources_in_residual_buffer(-1, *args, **kwargs)

    #: Domain tag of the PE live-residual move's reference-walker stream (see
    #: :meth:`_fstat_fit_ref_from`), so its epoch-k walker is drawn
    #: independently of the GB-free galaxy move's epoch-k walker.
    _FSTAT_PE_RESIDUAL_REF_TAG = 0x5245

    def _fstat_fit_ref_from(self, lls, epoch=None):
        """Index of the walker whose residual an F-stat EPOCH is fitted to.

        The rule is :meth:`_fstat_fit_ref_rule` when ``epoch`` is given, and
        ``"min"`` when it is not:

        - ``"rotate"`` (search default since 2026-10-16): epoch ``k`` fits entry
          ``k`` modulo the pool size of the pool of walkers with a finite lnL,
          in walker order.
        - ``"random"`` (PE default since 2026-10-06): a uniformly random cold
          walker among those with a finite lnL. The draw is seeded by
          ``(GB_FSTAT_PE_REF_SEED, epoch)`` (seed default 0), so it is random
          across epochs but the SAME walker for a given epoch on every
          process and after a restart: the in-flight checkpoint fingerprint
          (``wref=``) and the centre table on a load path both re-derive the
          fit's walker instead of drawing a new one.
        - ``"max"``: the max-lnL walker (non-finite lnLs never win).
        - ``"min"`` (``GB_FSTAT_SEARCH_REF=min``, ``GB_FSTAT_PE_REF=min``, or no
          epoch, e.g. the per-propose distance-birth centre
          :meth:`_fstat_reference_walker`): ``argmin`` -- the MIN-lnL cold
          walker (user ruling 2026-09-21 for search, extended to PE
          2026-09-26; superseded as the default by ``random`` for the PE fit
          and by ``rotate`` for the search fit).

        **Why the min in search (2026-09-21 reasoning).** The search fit no longer opens the
        GB-free window, so it sweeps a walker's residual exactly as it
        stands. The MIN-lnL cold walker is the one with the most signal
        still IN its residual, so its peaks are the ones the search has yet
        to find -- fitting the max-lnL walker there would hand the grid the
        emptiest residual in the ensemble and shrink the peak list fastest
        for the walker that needs it least. With the GB-free window open
        (PE) the argument does not apply: every walker's GBs are restored
        before the sweep, so the residuals agree and the max is kept.

        **PE now takes the min too (2026-09-26).** The argument above was
        originally made for search only, on the grounds that PE opens the
        GB-free window so every walker's GBs are restored and "the
        residuals agree". They agree far less than that reasoning assumed
        -- the walkers carry different MBH/EMRI/SOBBH/noise states, so
        their lnLs still spread -- and where they do differ the same logic
        applies: the min-lnL walker is the one with the most signal left in
        its residual, so its peaks are the ones still worth proposing.
        Taking the max there fitted the grid to the EMPTIEST residual in
        the ensemble. Keeping the two paths on one rule also removes a
        standing trap: ``fstat_search_residual`` now selects ONLY whether
        the GB-free window opens, not who is ranked.

        The F-stat distance-birth proposal CENTER (``_fstat_walker_ref``,
        set once per propose) also routes here through
        :meth:`_fstat_reference_walker`, but without an epoch, so it keeps
        the argmin.

        **Two PE F-stat moves, two streams (2026-10-12).** The GB-free galaxy
        move (``rj_fstat_pe``) keeps the ``(seed, epoch)`` stream bit-for-bit
        (a resumed store re-derives the walker its epochs were fitted to);
        the live-residual move (:attr:`fstat_pe_residual`) draws from
        ``(seed, epoch, _FSTAT_PE_RESIDUAL_REF_TAG)``, so its epoch-k walker
        is independent of the galaxy's epoch-k walker instead of equal to it.

        Args:
            lls (array-like): Per-walker cold lnL, ``(nwalkers,)``.
            epoch (int, optional): The F-stat epoch number; ``None`` forces ``"min"``.

        Returns:
            int: The walker index.
        """
        lls = np.asarray(lls, dtype=float).reshape(-1)
        rule = self._fstat_fit_ref_rule() if epoch is not None else "min"
        if rule == "max":
            finite = np.where(np.isfinite(lls), lls, -np.inf)
            return int(np.argmax(finite))
        if rule == "rotate":
            # Search default since 2026-10-16: cycle through the cold walkers
            # with a finite lnL, in walker order, one per epoch -- epoch k
            # fits walker ``pool[k % len(pool)]``. Deterministic in the epoch
            # (a resume re-derives it), every residual gets a grid every
            # ``nwalkers`` epochs, no walker is skipped or repeated.
            pool = np.flatnonzero(np.isfinite(lls))
            if pool.size == 0:
                pool = np.arange(lls.size)
            return int(pool[int(epoch) % pool.size])
        if rule == "random":
            pool = np.flatnonzero(np.isfinite(lls))
            if pool.size == 0:
                pool = np.arange(lls.size)
            seed = int(os.environ.get("GB_FSTAT_PE_REF_SEED", "0"))
            key = [seed, int(epoch)]
            if getattr(self, "fstat_pe_residual", False):
                key.append(int(GBSpecialBase._FSTAT_PE_RESIDUAL_REF_TAG))
            rng = np.random.default_rng(key)
            return int(pool[rng.integers(pool.size)])
        return int(np.argmin(lls))

    # ============================================================
    # ONE SubBandBuffer cache PER COMP GROUP, shared by EVERY GB move
    # (user ruling 2026-08-14). WHY SHARED: rj_fstat_search,
    # rj_prior_removal, rj_fstat_pe/rj_prior_pe and the in-model moves all
    # build INTERCHANGEABLE buffers -- same computation objects, same slab
    # geometry; the only real construction differences (template twin for
    # tempering, rj-vs-inmodel edge windows) ride in the cache ENTRY key.
    # Per-move caches meant every move held its own multi-GB allocation
    # simultaneously: in job 183 rj_fstat_search's 32k-slot buffer AND
    # rj_prior_removal's 11.5k-slot buffer were both resident (~45 GB of
    # duplicated slabs) when the fill OOM'd. Moves propose SEQUENTIALLY, so
    # sharing is race-free; when consecutive moves need different sizes the
    # single-buffer policy drops+rebuilds (~1-2 s per alternation) instead
    # of holding both. Scope key = id(comp group): VGB moves carry their
    # own comps and therefore their own scope automatically -- GB and VGB
    # never share a buffer.
    # ============================================================
    _shared_buffer_caches: dict = {}
    # Shared per-branch propose census + last-temper marker for the
    # tempering cadence (user design 2026-08-14). Class-level ON PURPOSE:
    # "every N proposes" counts ALL GBSpecial* propose() calls of the
    # branch across every move instance in the process.
    _branch_propose_counts: dict = {}
    # Distinct global-fit ITERATIONS this branch has been proposed in, and
    # the last iteration stamp seen per branch. Separate from the propose
    # census above ON PURPOSE: that one is a per-propose tick the tempering
    # cadence reads, and changing its meaning would silently retune
    # _temper_cadence_fire. Only the F-stat refit clock reads these.
    _branch_iteration_counts: dict = {}
    _branch_iteration_seen: dict = {}
    _branch_last_temper: dict = {}

    # Per-rank RNG seed for the move's OWN Generator streams (multi-rank
    # fan-out; set by the rank block entry). ``None`` = today's behaviour:
    # every Generator is seeded from OS entropy, as it has been since the
    # vertical-swap rng was added. Ranks need a derived seed instead so a
    # run is reproducible from the rank layout rather than from entropy.
    _rank_rng_seed = None

    # Per-RUN seed base for the move's OWN Generator streams, stamped on
    # every GB/VGB move the recipe builds (``recipe.py::
    # _stamp_temper_seed_base``, domain-separated off
    # ``general_info.random_seed``). ``None`` = the run set no
    # ``random_seed``, so the streams stay on OS entropy exactly as they
    # were. It is what makes the SINGLE-rank derivation identical in
    # ``_propose_legacy`` and in the orchestrator (fix round 5). The class
    # default is ``None`` ON PURPOSE (review N-4): every production GB/VGB
    # move is built through ``build_gb_moves`` / ``build_vgb_moves``, which
    # stamp this on their returned lists, so this default is a deliberate
    # FAIL-OPEN for a move built outside those two builders (a hand-rolled
    # script, a legacy settings-file recipe, a test skeleton) -- it silently
    # reverts to entropy rather than raising.
    gf_temper_seed_base = None

    @property
    def _prop_buffer_cache(self):
        """The class-level shared ``SubBandBuffer`` cache entry for this move's scope.

        Setting ``None`` drops the entry; any other value stores it.
        """
        return GBSpecialBase._shared_buffer_caches.get(
            self._buffer_cache_scope)

    @_prop_buffer_cache.setter
    def _prop_buffer_cache(self, value):
        if value is None:
            GBSpecialBase._shared_buffer_caches.pop(
                self._buffer_cache_scope, None)
        else:
            GBSpecialBase._shared_buffer_caches[
                self._buffer_cache_scope] = value

    def _bare_slab_kwargs(self) -> dict:
        """``measure_bare=True`` for the buffer fills of a move whose vertical
        swaps go through rungs without a slot (:func:`_vert_all_rung_cached`)."""
        on = (getattr(self, "temper_vertical", False) and self.ntemps > 1
              and _vert_all_rungs_on())
        return {"measure_bare": True} if on else {}

    # ---- GB_JUMP_TRACE ---------------------------------------------------
    # Jump size vs acceptance, the pairing no existing log line reports.
    # [GB_ACCEPT] gives the rate; the rate alone is ambiguous, because 0.38
    # is produced both by well-scaled steps that explore and by microscopic
    # steps accepted precisely because they change nothing. |df0| is carried
    # in FOURIER BINS, the unit in which the Fisher width (0.551/SNR) and the
    # sig-het trust gate (dphase/2pi = 0.0796 bins) are both naturally
    # expressed, so the report puts all three on one scale.
    _JT_NSNR, _JT_SNR_W = 12, 10.0        # SNR bins of width 10, 0..120

    #: Per-source ``information_matrix`` cost above which the call is
    #: assumed to have fallen through to the chunked delegate. Sits between
    #: the two measured rates (~2.4 ms sig-het, ~46 ms chunked) with an
    #: order of magnitude of headroom either side, so it does not fire on
    #: ordinary slow blocks.
    _INFOMAT_SLOW_MS = 15.0
    #: Rows below which a per-source rate is dominated by fixed per-call
    #: overhead and says nothing about the route. See _infomat_route_check.
    _INFOMAT_MIN_ROWS = 4

    # SNR-truncation boundary floor in standardized units: when the analytic
    # boundary would leave essentially no lognormal mass (ln_dist_max <=
    # ln_center - 6*sigma), alpha clamps here so Phi(alpha) >= ~1e-9 and the
    # -log Phi(alpha) normalization stays finite (~ +20.7). The CLAMPED alpha
    # feeds the draw AND both density sides identically, so the proposal is
    # still an exactly-normalized truncated lognormal — its boundary is just
    # held at the -6 sigma tail — and detailed balance is unaffected. Births
    # from such degenerate rows land in the deepest allowed tail and die at
    # the actual opt_snr clamp exactly as before.
    _SNR_TRUNC_ALPHA_FLOOR = -6.0

    # ------------------------------------------------------------------
    # PE-mode extrinsic draw (user design ruling 2026-08-25)
    # ------------------------------------------------------------------
    # Log volume of the birth container's uniform extrinsic block:
    # phi0 ~ U[0, 2 pi) x cos_iota ~ U[-1, 1] x psi ~ U[0, pi) (both the
    # F-stat birth container and the global prior use exactly these; see
    # make_gb_rj_birth_container). The container's log density for the
    # three columns is the constant -_LOG_EXTR_UNIFORM_VOL, so swapping
    # it for the real proposal density in the RJ factors mirrors the
    # slot-0 +/- _log_range bookkeeping exactly.
    _LOG_EXTR_UNIFORM_VOL = float(
        np.log(2.0 * np.pi) + np.log(2.0) + np.log(np.pi))

    def _temper_cadence_fire(self) -> bool:
        """Tempering cadence gate (user design 2026-08-14).

        Fires when at least ``temper_every_proposes`` TOTAL branch
        proposes (shared census across every move instance) have elapsed
        since the branch last tempered, and records the firing. Called
        LAST in the swap-stage condition chain so it only consumes the
        budget when every other gate already passed. n <= 1 is the
        legacy every-eligible-propose behavior. On a fresh process the
        first eligible propose always fires (ladder adaptation starts
        immediately after any restart). In v9 only ``vgb_pe`` reaches it (the
        gb moves have ``run_swaps`` False), and the recipe passes
        ``temper_every_proposes`` from ``GB_TEMPER_EVERY_PROPOSES=1``, so it
        always fires.

        Returns:
            bool: Whether the swap stage runs on this propose.
        """
        n = getattr(self, "temper_every_proposes", 1)
        if n <= 1:
            return True
        cnt = GBSpecialBase._branch_propose_counts.get(self.branch_name, 0)
        last = GBSpecialBase._branch_last_temper.get(self.branch_name)
        if last is not None and (cnt - last) < n:
            return False
        GBSpecialBase._branch_last_temper[self.branch_name] = cnt
        return True

    # Field names of the per-row F-stat center cache, in the order
    # _fstat_ctr_compute returns them (the lookup-miss fallback appends
    # to every one of these in lockstep with "ids").
    _FSTAT_CTR_FIELDS = ("phi0", "iota", "psi", "ln_center", "sigma", "ln_snr")

    _shared_table_warned = False

    #: Bucket index for rows that took the DIAGONAL fallback (no eigen
    #: table) -- they belong to no axis and must not be attributed to
    #: one. Reported as "diag".
    _OBS_AXIS_DIAG = -1

    #: Opt-in for the GENERIC (no-fiber) eigen-axis table on bases without
    #: the GB dist/Mc/r columns (e.g. VGB's reduced basis). OFF here so a
    #: narrow GB basis keeps its historical fallback to the joint draw.
    eigen_axis_generic_ok = False

    #: Per-block EXACT info-matrix route (skip the cold-chain
    #: nearest-in-frequency table); None reads GB_INFOMAT_PER_BLOCK.
    infomat_per_block = None

    #: The proposal-factor cache (gb_chol_cache); None reads GB_CHOL_CACHE.
    chol_cache = None

    #: Add the information of the uniform priors to every source's matrix
    #: (:meth:`_prior_information`). It changes the shape of the in-model step
    #: only. One value for all moves of a branch: they share the factor cache.
    infomat_add_prior = True
    _n_replicas = 1

    def _prior_information(self, ndim):
        """Information of the branch's uniform priors, per sampled column.

        ``12 / width**2``, the inverse variance of a uniform prior; 0 for a
        column without a uniform prior of its own. For the galactic binaries
        these are ``phi0``, ``cos_iota``, ``psi`` and the ratio of the
        frequency derivative; the joint priors of distance and sky and of
        ``f0`` and chirp mass are not uniform and stay out. Added to the
        information matrix of the likelihood
        (``infomat_add_prior``) it gives the step the width of the posterior,
        not of the likelihood alone. This matters where the data say less than
        the prior: below about 1 mHz the frequency derivative of a faint
        binary is measured to 10 to 1e5 times the width of its prior box, so
        nearly every step that touches it ends outside the box.

        The step scales are fixed for a block of repeats but taken from the
        source's position at its start, so what is added must not depend on
        that position. It does not for the ratio, whose entry in the
        observable basis is ``12 / (width * fdot_gr)**2`` with ``f0`` and
        ``Mc`` that the step leaves alone, nor for the angles. It would for
        the distance: the step is in ``ln A``, where the entry is proportional
        to ``dist**2``. A binary without information then gave a distance
        4 % of the box too large, so the distance is left out.

        Args:
            ndim (int): Sampled dimension.

        Returns:
            xp.ndarray: ``(ndim,)``, in ``1 / unit**2`` of the sampling basis.
        """
        info = np.zeros(int(ndim))
        # ``priors``, not ``priors_in``: its columns follow reset_key_order,
        # and the GB priors are keyed by name
        for cols, dist in self.gpu_priors[self.branch_name].priors:
            if len(cols) == 1 and isinstance(dist, UniformDistribution):
                info[int(cols[0])] = 12.0 / (float(dist.maximum) - float(dist.minimum)) ** 2
            elif isinstance(dist, TwoGroupPrior):
                info[np.asarray(cols)] = dist.information()
        if self._dist_col is not None:
            info[self._dist_col] = 0.0
        return self.xp.asarray(info)

    #: GB_SIGHET_SWEEP spec aliases -> for_band_engine kwarg names.
    _SWEEP_KEYS = {
        "nt": "nt_layer", "nt_layer": "nt_layer",
        "v3": "v3_n_nodes", "v3_n_nodes": "v3_n_nodes",
        "v4": "v4_knots", "v4_knots": "v4_knots",
        "band": "v4_band", "v4_band": "v4_band",
        "v5": "v5",
        "mhalf": "m_active_half_width", "m_half": "m_active_half_width",
        "nspfd": "n_sparse_fd", "n_sparse_fd": "n_sparse_fd",
        "ncp": "n_cp_build", "n_cp_build": "n_cp_build",
        "maxr": "max_r", "max_r": "max_r",
    }

    def _warn_untried_pairs(self, wanted, proposed) -> None:
        """Say so when a pair of neighbouring rungs was never tried in a propose.

        No state crosses such a pair. The rungs above it are cut off from the
        cold chain, while the acceptance of all other pairs looks healthy: that
        went unnoticed for three months. One warning per stage and move.

        Args:
            wanted (array-like or None): ``(ntemps - 1,)``, in how many ladders
                a pair had something to swap (:meth:`_vertical_note_wanted`),
                summed over the ranks; ``None`` when no block ran with vertical
                swaps.
            proposed (array-like): ``(num_bands, ntemps - 1)`` proposed swaps
                of the propose, vertical and permuted ones.
        """
        if wanted is None:
            return
        wanted, tried = _to_numpy(wanted), _to_numpy(proposed).sum(axis=0)
        missing = np.flatnonzero((wanted > 0) & (tried == 0))
        stage = getattr(self, "gf_stage_name", None)
        warned = self.__dict__.setdefault("_untried_pairs_warned", set())
        if missing.size == 0 or stage in warned:
            return
        warned.add(stage)
        logger.warning(
            "[GB_TEMPER %s] stage %s: no swap was tried in this propose between "
            "the temperatures %s, although there were sources to swap in %s "
            "ladders. Nothing gets from the hotter side of such a pair to the "
            "cold chain. (Said once per stage.)", self.name, stage,
            ", ".join(f"{t}-{t + 1}" for t in missing),
            "/".join(str(int(wanted[t])) for t in missing))

    #: Whether this move's :meth:`in_model_proposal` reads the sorter's
    #: CELL LABEL arrays (``temp_inds`` / ``walker_inds`` /
    #: ``special_band_inds``). ``None`` means INFER, and the inference is
    #: deliberately pessimistic: any override of ``in_model_proposal`` is
    #: assumed to read them. Set it explicitly on a subclass that knows.
    inmodel_proposal_reads_labels = None

    @property
    def _inmodel_labels_deferrable(self) -> bool:
        """Whether the in-model repeat block may defer its cell relabels.

        The deferred window spans the WHOLE block, so nothing called
        between two vertical sweeps may read the sorter's label arrays.
        That holds for the base :meth:`in_model_proposal`, which reaches
        the sorter only through row ids (``coords``, ``draw_friends``).
        It does NOT hold for
        :meth:`VGBSpecialStretchMove.in_model_proposal`, which reads
        ``band_sorter.temp_inds`` / ``walker_inds`` by ``source_ids`` to
        rebuild the red-blue split -- with a window open those would be
        pre-swap labels. That class sets
        ``inmodel_proposal_reads_labels = True``.

        Without an explicit flag, ANY override disables the window and
        keeps the immediate relabel: a future override opts out until
        someone checks it, rather than silently reading stale labels.

        Read by :meth:`_run_in_model_repeats` (vertical swaps on) to decide
        whether to open the block-wide cell-label window; the sorter's
        deferral itself follows ``GB_CELL_LABEL_DEFERRED`` (read in
        :mod:`.gbbands`, default 1; the 9mo / 12mo launchers export 1). True
        for the GB moves, False for VGB.

        Returns:
            bool: True when the block may defer its relabels.
        """
        flag = getattr(self, "inmodel_proposal_reads_labels", None)
        if flag is not None:
            return not bool(flag)
        return type(self).in_model_proposal is GBSpecialBase.in_model_proposal

    #: proposals with swaps so far, per band, of the ladder in use; set from
    #: the state at the start of every propose (see :meth:`_adapt_band_temps`)
    _ladder_clock = 0

    # ==================================================================
    # Multi-rank walker-block fan-out -- the RANK side (Plan 4 / WP5).
    #
    # ``propose`` is the head orchestrator. Everything below runs on EVERY
    # compute rank (the head included) over that rank's walker block
    # ``[w0, w1)`` against that rank's own B-row ACA: one per-propose
    # :class:`GBRankSession` carried across the three session
    # :data:`GB_OPS` commands (``gb_sync``, the one-walker replica mode's
    # fourth, runs after the teardown and holds no session). The bodies are
    # the SAME fragments ``propose`` runs, so the one-compute-rank path
    # stays the single-process path.
    #
    # A rank NEVER runs the head's once-per-propose work: no ``setup()`` /
    # ``_run_fstat_fit`` (no ``DONE.json``, no eigen sidecar), no
    # ``_adapt_band_temps`` (the band ladder has no walker axis), no
    # ``_update_band_shutoff`` (a MAX over all N walkers), no cap arming,
    # no ``_update_band_leaf_caps``, no ``_temper_cadence_fire`` (it mutates
    # the shared class census, so it must fire exactly once per propose),
    # and no ``self.time += 1``.
    # ==================================================================

    #: the run's :class:`~lisatools.globalfit.communication.fanout.WalkerFanout`
    #: (``None`` single-process)
    fanout = None
    #: this process's rank in the run (``None`` single-process)
    gf_rank = None
    #: ``(epoch, w_global, owner_rank, local_index)`` of THIS epoch's fit,
    #: published by ``_run_fstat_fit`` so ``_install_ctr_table``'s fallback
    #: scores the centres against the reference the manifest names instead
    #: of gathering a second, independently derived argmax. Class attribute
    #: so the ``getattr`` on a move that never fitted cannot raise.
    _fstat_epoch_reference = None
    _gb_free_n_live = -1
    _gb_free_opened = False

    def _needs_even_walker_block(self) -> bool:
        """Does this move's in-model draw need an even walker block?

        Only the VGB stretch kind does: ``GBSpecialBase`` proposals never
        take a red-blue complement, and the VGB ``observable`` / ``eigen``
        kinds take the composite / one-axis draw instead. ``_inmodel_kind``
        is the single resolver for ``VGB_INMODEL_PROPOSAL`` (see
        ``_vgb_inmodel_defaults``). False in the 9mo / 12mo runs
        (``VGB_INMODEL_PROPOSAL=observable``).

        Returns:
            bool: True only for a VGB move whose in-model kind is
            ``stretch``.
        """
        if not isinstance(self, VGBSpecialStretchMove):
            return False
        return self._inmodel_kind() == "stretch"

    #: every attribute ``_enter_rank_block`` overwrites and
    #: ``_exit_rank_block`` puts back. ``self.nwalkers`` is the load-bearing
    #: one: it feeds every flat (temp, walker, band) index, so any head-side
    #: code running between two fan-outs while it still held B would compute
    #: the wrong cells. A ``try/finally`` around every command is the only
    #: safe shape.
    _RANK_BLOCK_SAVED = (
        "nwalkers", "ntemps", "time", "num_proposals", "_reseed_firing",
        "temper_vertical", "_cap_leaf_cap", "_band_leaf_cap",
        "_rj_band_shutoff", "_rank_rng_seed",
        # the per-(walker, band) search-stage floor table and the
        # per-walker RJ valve: both are head-owned, rank-read-only,
        # and both are SLICED to the block, so a command that left
        # them installed would leak one block's rows into the next.
        "_snr_lim_table", "_stage_table", "_rj_band_shutoff_w",
        "_owned_band_range", "_replica_index", "_n_replicas",
    )

    #: epoch artifacts the head fsyncs before the ranks open them; the two
    #: npz names are resolved lazily (fstat_gridfit owns the basenames)
    _EPOCH_MANIFEST = "DONE.json"

    # ==================================================================
    # Multi-rank walker-block fan-out -- the HEAD side (Plan 4 / WP5).
    #
    # ``_propose_orchestrated`` is the head; the rank bodies it drives are
    # the ``gf_serve`` commands above. ``_propose_legacy`` below is today's
    # single-process ``propose``, kept BYTE-IDENTICAL: it is the parity
    # reference and the only path a single-process run takes.
    # ==================================================================

    #: ZERO-PEAK F-stat skip (user ruling 2026-10-10). The epoch an F-stat
    #: birth move adopted with zero peaks
    #: (:meth:`GBSpecialRJFStatGridMove._adopt_epoch_container`); None on
    #: every other move and epoch. Class-level so a move that never fits a
    #: grid -- or a skeleton built without ``__init__`` -- reads None.
    _fstat_zero_peak_epoch = None
    #: Set by a zero-peak skip for ``GFCombineMove._propose_leg``, which skips
    #: the in-model partner that follows this move in the leg and clears it.
    #: Reset at every ``propose`` entry, so it never outlives the propose
    #: that armed it by more than the leg it was armed for.
    gf_skip_partner_once = False

    def check_ll_inject(self, model, band_sorter, verbose=False):
        """Rebuild the residual from the non-GB snapshot plus the sorter's cold sources.

        Zeroes the ACA data, restores this propose's non-GB residual snapshot
        (``reset_non_gb_linear_data_arr``, taken at sorter build), subtracts
        every alive cold-chain source of ``band_sorter`` and returns the
        resulting likelihood. Used at propose start on a mismatch, after a
        drift of at least 1e-4, and for the final ``log_like`` of every
        propose (legacy and rank bodies, ``gb_sync``).

        Args:
            model: The engine model whose ACA is rebuilt IN PLACE.
            band_sorter (BandSorter): The source table to subtract.
            verbose (bool, optional): Unused. Default False.

        Returns:
            np.ndarray: The ACA's per-walker likelihood after the rebuild
            (:meth:`~lisatools.analysiscontainer.AnalysisContainerArray.likelihood`).
        """
        init_like = model.analysis_container_arr.likelihood()
        model.analysis_container_arr.zero_out_data_arr()
        # Restore the non-GB residual snapshot per-shard inside each owning
        # device context. Matches the snapshot loop in propose().
        self._restore_linear_data_arr(
            model.analysis_container_arr, self.reset_non_gb_linear_data_arr
        )
        self.add_cold_chain_sources_to_residual(model, band_sorter, apply_inds=True)
        final_like = model.analysis_container_arr.likelihood()
        return final_like

    @staticmethod
    def _snapshot_linear_data_arr(aca):
        """Thin alias for :meth:`AnalysisContainerArray.snapshot_linear_data_arr`."""
        return aca.snapshot_linear_data_arr()

    @staticmethod
    def _restore_linear_data_arr(aca, snapshot):
        """Thin alias for :meth:`AnalysisContainerArray.restore_linear_data_arr`."""
        aca.restore_linear_data_arr(snapshot)


class GBSpecialStretchMove(GBSpecialBase):
    """The pure in-model GB move (fixed dimension; no births or deaths).

    All machinery lives in :class:`GBSpecialBase`; this subclass adds no
    constructor arguments, attributes or overrides, so it takes exactly
    :class:`GBSpecialBase`'s arguments (``*args`` / ``**kwargs``). What makes
    it a pure in-model move is how it is built: ``is_rj_prop=False`` and
    ``rj_proposal_distribution=None``, so each band unit runs only the
    in-model repeats (:meth:`GBSpecialBase._run_in_model_repeats`). The
    in-model draw is the base class's: the observable composite step under
    ``GB_INMODEL_PROPOSAL=observable`` (the default and the 9mo / 12mo
    setting, with ``GB_INMODEL_OBSERVABLE_EIGEN=axis``), else the legacy
    information-matrix / group-stretch mix (the group-stretch friend table
    is built per block only when ``stretch_probability > 0``; it is 0 for
    GB in production).

    BUILT AS (``recipe.build_gb_moves``, search mode with
    ``gb.search_in_model`` / ``GB_SEARCH_IN_MODEL=1``): four instances,
    the stock slots ``in_model``, ``in_model_fstat``, ``in_model_replace``
    and ``in_model_removal``, each with ``is_rj_prop=False``,
    ``phase_maximize=False``, ``run_swaps=False``, ``gpus=[]`` and
    ``leaf_cap_update=False`` on top of the shared GB move arguments. In
    the 9mo / 12mo search stages each runs right after its RJ partner
    (``rj_warm_search``, ``rj_fstat_search``, ``rj_prior_removal``) as the
    end of a search leg; ``in_model_replace`` is built but not staged
    (``GB_SEARCH_IN_MODEL_REPLACE=0``, no replace move). The in-model
    budget per stage comes from the stage profile
    (``recipe.apply_inmodel_budget``; ``gb_search_2`` in the launchers: 30
    repeats per pass, a 1-pass group window) and the group convergence
    (``GB_INMODEL_GROUP=1``) adapts the number of passes. It is built by
    the recipe, not by hand.
    """


class VGBSpecialStretchMove(GBSpecialBase):
    """In-model move for known (verification) galactic binaries.

    Fixed-dimensional (``nleaves_min == nleaves_max``, leaf i = one specific
    physical source at every walker/temperature), NO RJ. Three proposal
    components, selected by ``VGB_INMODEL_PROPOSAL`` (default
    ``observable`` since 2026-09-15; ``eigen`` and ``stretch`` are the
    escapes):

    * **observable** (DEFAULT) — the SAME composite step the GB branch
      runs, through the SAME code path, with the reduced
      :class:`~lisatools.sampling.gb_observable_basis.VGBObservableBasis`
      map swapped in: a symmetric draw in
      ``z = [lnA, fdot, phi0, cos_iota, psi]`` (per-leaf pinned ``f0`` /
      sky / ``Mc``, no ``f_mid`` because a pinned ``f0`` has no shear, no
      fiber because ``(dist, r) -> (A, fdot)`` is 2->2), composed with the
      whitened information-matrix eigen table in ``z`` under
      ``VGB_INMODEL_OBSERVABLE_EIGEN`` (off / axis / full, GB semantics
      verbatim). ``factors`` are the map's log-Jacobian difference. In an
      estimation stage each source keeps its matrix through the stage
      (:meth:`_kept_matrices`); a search stage takes it at every block. This is
      also the FIX for the dead ``fdot_astro_ratio`` column: ``fdot`` is a
      raw coordinate in ``z``, and
      :meth:`GBSpecialBase._infomat_phys_inds` asks the engine for the
      physical ``fdot`` slot instead of the identically-zero ``fddot`` one.
    * **eigen** — the inherited GB info-matrix machinery computes an
      EXACT information matrix for every vgb source, kept or per block as
      above (the cold-chain borrow table is skipped: every leaf is a DIFFERENT
      physical source, so nearest-in-frequency borrowing would hand one
      source another's covariance) and the draw steps along ONE generic
      eigen-axis (no GB fiber/ridge — the reduced basis pins f0/sky per
      leaf, so the f0-shear disease those exist for is absent). Any
      failure to build the factor degrades to stretch with one warning.
      NOTE this draw is in the SAMPLING basis, where the
      ``fdot_astro_ratio`` axis was prior-box-wide rather than
      curvature-set until :meth:`GBSpecialBase._infomat_phys_inds`
      repaired the scored physical slot -- so it is a meaningful escape
      now rather than a blind jump in that one direction.
    * **stretch** — a plain Goodman-Weare affine-invariant stretch over
      the sampled columns: each picked source is stretched against a
      random OTHER walker of the SAME physical source (same leaf, same
      temperature). No friend table, no phase maximization.

    The move stores nothing that feeds the proposal: it hands the CURRENT
    ensemble to stock :meth:`eryn.moves.StretchMove.get_proposal`, which does
    the affine-invariant sampling itself (picks each mover's complement,
    draws the stretch factor ``z``, and returns the ``(ndim - 1) * log(z)``
    detailed-balance factors — the coords are natively the reduced sampled
    basis, so nothing to adjust). ``sequential_parity_repeats = True`` makes
    the base repeat block run each repeat as eryn's red-blue split: even-
    parity walkers move against the current odd half, then odd against the
    UPDATED even half, with ``band_sorter.coords`` synced before each half.
    Every half-sweep is an invariant kernel, so ``num_repeat_proposals``
    (``VGB_NUM_REPEAT_PROPOSALS``) is a cost knob, not a bias knob.

    The fixed per-leaf parameters (f0, sky) live in the transform
    container's per-leaf ``fill_dict`` (Eryn per-leaf fills, selected by
    ``leaf_inds``).

    BUILT AS the stock move ``vgb_pe`` by ``recipe.build_vgb_moves``
    (``branch_name="vgb"``, ``run_swaps=True``, ``opt_snr_rej_samp_limit``
    from ``VGB_OPT_SNR_LIMIT``, default 0.0 = off, ``num_repeat_proposals``
    from the VGB settings, ``VGB_NUM_REPEAT_PROPOSALS``, and the same
    ``GB_SIGHET_*`` reference / trust-region knobs as the GB moves). The
    9mo / 12mo driver (``run_combined_staged.py``) samples it from the
    first stage onward, in the search and the PE stages. The ``{BRANCH}_*``
    knobs of :class:`GBSpecialBase` resolve with the ``VGB_`` prefix (e.g.
    ``VGB_RUN_FANCY_TEMPERING``, unset in the launchers, so the permuted
    band-temperature swaps run here), except
    the stretch-probability and jump-factor overrides, which read
    ``GB_STRETCH_PROBABILITY`` / ``GB_JUMP_FACTOR`` (see the note in
    :class:`GBSpecialBase`). VGB-specific env knobs:
    ``VGB_INMODEL_PROPOSAL`` (default ``observable``; launchers
    ``observable``), ``VGB_INMODEL_OBSERVABLE_EIGEN`` (default ``axis``;
    launchers ``axis``) and ``VGB_INMODEL_OBSERVABLE_JUMP`` (default 1.0;
    launchers 1.0).

    Args:
        *args: Forwarded to :class:`GBSpecialBase` (the same positional
            arguments as the GB moves).
        **kwargs: Forwarded to :class:`GBSpecialBase`. Defaults set here
            when absent: ``branch_name="vgb"``, ``swap_on_in_model=True``
            (no RJ move carries this branch's band-temperature swaps) and,
            through :func:`_vgb_inmodel_defaults`, ``use_info_mat_proposal``
            / ``stretch_probability`` (True / 0.0 for ``observable`` and
            ``eigen``, False / 1.0 for ``stretch``). The group-stretch
            friend table is never built (``_build_friend_table = False``).

    Raises:
        ValueError: When ``rj_proposal_distribution`` is given, ``is_rj_prop``
            is truthy (the move is in-model only), or ``phase_maximize`` is
            truthy.
    """

    # This move IS eryn's plain stretch. GBSpecialBase's MRO inherits
    # GroupStretchMove(GroupMove, StretchMove), and GroupMove overrides
    # choose_c_vals with a friend-table variant of a DIFFERENT signature --
    # re-point the pieces StretchMove.get_proposal dispatches through so the
    # stock proposal runs the textbook affine-invariant sweep. (The VGB flow
    # never builds a friend table: _build_friend_table = False below.)
    choose_c_vals = StretchMove.choose_c_vals
    get_new_points = StretchMove.get_new_points

    # in_model_proposal below reads band_sorter.temp_inds / walker_inds by
    # source_ids on EVERY repeat step, so the in-model repeat block must NOT
    # defer its cell relabels across the block (GB_CELL_LABEL_DEFERRED) --
    # a window spanning the block would hand this method pre-swap labels.
    # Stated here rather than left to inference: this is where the hazard is.
    inmodel_proposal_reads_labels = True

    # Base repeat block runs eryn's red-blue split per repeat (see
    # GBSpecialBase._run_in_model_repeats): repeats compose invariant
    # kernels, so the repeat count is free.
    sequential_parity_repeats = True

    # Every band is open, the first and the last too: f0 is fixed per leaf, so
    # a source can sit in an edge band (the grid starts at the data floor,
    # which can lie less than one band below the lowest binary) and it can
    # never leave it. With the edge bands closed, as for the GB moves, such a
    # source is never proposed at any temperature.
    edge_bands_open = True

    # Generic (no-fiber) eigen axes. The reason is F0, not the presence of
    # the fiber columns -- stated precisely because the 6-column chirp basis
    # (VGB_CHIRP_MASS_BASIS=1, user ruling 2026-09-16) DOES sample
    # dist/Mc/fdot_astro_ratio, so the old "the reduced VGB basis has no
    # dist/Mc/r columns" reading is no longer true of every VGB run. What is
    # true on EVERY vgb basis: f0 is a per-leaf FILL, so ``_f0_col`` is None
    # and the GB fiber+shear-ridge construction (``eigen_axis_set``, which
    # needs f0 to build the f0-shear axis the ridge exists for) cannot be
    # built -- ``_eigen_axis_ready`` returns False on the f0 column alone,
    # and ``_eigen_axis_min_dim = 9`` excludes a 6-column basis anyway. The
    # plain whitened eigenbasis of each source's own matrix can be built,
    # and is what this opt-in selects.
    #
    # The (Mc, r, dist) fiber the chirp basis DOES carry is not lost: it is
    # resampled in closed form by the ``vgb_ridge_gibbs`` move
    # (``recipe.build_vgb_moves``, gated on the same three column names),
    # exactly as ``gb_ridge_gibbs`` does for the GB branch.
    eigen_axis_generic_ok = True

    # Per-block EXACT info matrices always: every vgb leaf is a DIFFERENT
    # physical source, so the cold-chain nearest-in-frequency borrow table
    # would hand one source another's covariance. In the estimation stages
    # each source keeps its own (:meth:`_kept_matrices`).
    infomat_per_block = True

    # ---- the observable composite, reduced (user ruling 2026-09-15) ----
    # The GB machinery is PARAMETERIZED by these three, not duplicated:
    # the map class, the sampling columns it needs, and which env knobs
    # select it. Everything else -- _observable_proposal,
    # _observable_stash_gamma_z, _observable_eigen_prepare,
    # _observable_step_scales, the eigen draw branch -- is the GB code
    # running against a narrower INTERNAL_BASIS.
    _observable_map_class = VGBObservableBasis

    #: f0 and Mc are per-leaf FILLS here, so ``_f0_col`` / ``_mc_col`` are
    #: legitimately ``None``; requiring them (the GB list) would reject the
    #: exact basis the reduced map exists for.
    _observable_required_cols = ("_dist_col", "_fdot_astro_col")

    def _inmodel_kind(self) -> str:
        """``VGB_INMODEL_PROPOSAL``: observable (default) | eigen | stretch."""
        return _vgb_inmodel_proposal_kind()

    def _obs_eigen_mode(self) -> str:
        """``VGB_INMODEL_OBSERVABLE_EIGEN``: axis (default) | full | off.

        The 9mo / 12mo launchers export ``axis``.
        """
        return _vgb_observable_eigen_mode()

    def _obs_jump_knob(self) -> str:
        """``VGB_INMODEL_OBSERVABLE_JUMP``: the VGB half of the step scale.

        Same split, and the same reason, as :meth:`_obs_eigen_mode` above:
        the two branches are tuned against different information matrices
        -- VGB pins f0, sky and Mc, so its observable basis is 5 columns
        against GB's 8 -- and they do not want the same step. Measured on
        the 2026-09-19 6-month run under ``axis``, in the SAME propose:
        GB over-accepting at 0.71 (steps too small) while VGB sat at a
        healthy 0.26-0.43. Default 1.0 matches GB's, so an unset knob is
        exactly the pre-split shared behaviour.
        """
        return "VGB_INMODEL_OBSERVABLE_JUMP"

    def _cold_source_freqs_hz(self, work):
        """f0 (Hz) of every alive cold-row leaf, from the per-leaf transform fill.

        VGB's f0 is a per-leaf FILL (never a sampled column), so it cannot be
        read off ``work`` coordinates the way GB's sampled f0 can -- this
        mirrors :meth:`BandSorter._source_freqs_hz` (gbbands.py) against the
        branch's own transform container instead. ``work.inds`` is
        ``(ntemps, nwalkers, nleaves_max)``; rung 0 is the cold chain and the
        leaf axis is unioned over EVERY walker of the block, matching the
        base's :meth:`GBSpecialBase._cold_source_freqs_hz`. With
        ``preserve_leaf_identity`` every walker carries the same catalogue,
        so the union is the per-walker set and the resulting weights are the
        same split either way -- the union is what stays correct if that
        ever stops holding.

        :meth:`GBSpecialBase._replica_band_weights` does the binning; only
        the frequency SOURCE differs between GB and VGB. Replica mode only
        (the opt-in ``NGPUS=8 GF_GPU_ROUTING=1`` launcher line).

        Args:
            work (eryn.state.Branch): The block's working VGB branch.

        Returns:
            np.ndarray: f0 in Hz of every leaf alive on the cold row of any
            walker.
        """
        tf = self.transform_fn
        alive = np.asarray(_to_numpy(work.inds[0]), dtype=bool)
        leaves = np.nonzero(alive.any(axis=0))[0]
        fill_keys = list(tf.original_fill_dict[0].keys())
        f0_fill_mhz = np.asarray(tf.fill_dict["fill_values"])[:, fill_keys.index("f0")]
        return f0_fill_mhz[leaves] / 1e3

    # ---- the matrix of an estimation stage is kept ----
    #
    # A step whose width is taken where the chain is at that moment is wider in
    # one place than in the other, and the way back is drawn with another width
    # than the way there: the acceptance rule knows nothing of it, and the
    # posterior comes out shifted. The likelihood of these binaries is flat and
    # bent (distance against inclination), so the shift is not small, and the
    # information of the priors does not cure it. A matrix that does not follow
    # the chain has no such error, wherever it was taken.

    #: Steps of one binary, at one temperature and in one walker, after which
    #: its kept matrix is taken a second and last time. A binary can begin a
    #: stage far from its posterior, and the matrix found there can be a bad
    #: one, ten times slower and more. After a thousand steps nearly all have
    #: arrived. The number is fixed: a decision that looks at the chain would
    #: bring back the error that the kept matrix removes.
    kept_matrix_renew_after = 1000

    def _kept_matrices(self, band_sorter):
        """The matrices kept in this estimation stage.

        One matrix per binary, temperature and walker, taken at the position of
        the binary when the stage begins, renewed once
        (``kept_matrix_renew_after``) and kept until the stage ends. It belongs
        to the temperature: a swap exchanges the binaries, not the matrices.

        Nothing of it is stored. A run that starts again takes new matrices,
        which counts as one more renewal; with some hundred iterations between
        two starts the shift that this leaves is below 0.01 posterior widths.

        The search stages keep the matrix of the block
        (:meth:`GBSpecialBase._compute_proposal_cholesky` at every block): there
        the matrix has to follow the chain quickly.

        Not done: the mean over the matrices of several walkers would spare the
        occasional binary with an unlucky matrix (half the usual speed). The
        walkers of one binary are not all on one rank.

        Args:
            band_sorter (BandSorter): The block's source table; its
                ``nleaves_max`` sizes the store.

        Returns:
            dict: ``stage``, ``taken`` (0, 1 or 2 matrices taken), ``steps``,
            and the arrays ``chol``, ``rho`` and ``table``, all with one entry
            per (temperature, walker, leaf).
        """
        stage = getattr(self, "gf_stage_name", None)
        n = int(self.ntemps) * int(self.nwalkers) * int(band_sorter.nleaves_max)
        kept = getattr(self, "_kept", None)
        if kept is None or kept["stage"] != stage or int(kept["taken"].shape[0]) != n:
            xp = self.xp
            kept = self._kept = {
                "stage": stage, "taken": xp.zeros(n, dtype=xp.int64),
                "steps": xp.zeros(n, dtype=xp.int64),
                "rho": xp.full(n, xp.nan), "chol": None, "table": None,
            }
        return kept

    def _kept_cells(self, band_sorter, ids):
        """Index of each row of ``ids`` in the store: its labels at this moment."""
        t, w, l = (self.xp.asarray(getattr(band_sorter, name))[ids]
                   for name in ("temp_inds", "walker_inds", "leaf_inds"))
        return (t * int(self.nwalkers) + w) * int(band_sorter.nleaves_max) + l

    def _kept_put(self, key, cells, values):
        """Write ``values`` into the store's array ``key``, made on first use."""
        kept = self._kept
        if kept[key] is None:
            kept[key] = self.xp.full(
                (int(kept["taken"].shape[0]),) + tuple(values.shape[1:]), self.xp.nan)
        kept[key][cells] = values

    def _observable_rho_snapshot(self, buffer_obj, ids, n_src):
        """The base's snapshot of the SNR; in an estimation stage the kept one."""
        super()._observable_rho_snapshot(buffer_obj, ids, n_src)
        block = getattr(self, "_kept_block", None)
        rho = getattr(self, "_obs_rho", None)
        if block is not None and rho is not None:
            cells, new = block
            self._kept["rho"][cells[new]] = rho[ids[new]]
            rho[ids] = self._kept["rho"][cells]

    def _observable_eigen_prepare(self, chol, ids, n_src):
        """The base's table of steps; in an estimation stage the kept one."""
        block = getattr(self, "_kept_block", None)
        if block is None:
            return super()._observable_eigen_prepare(chol, ids, n_src)
        cells, new = block
        if int(new.shape[0]):
            super()._observable_eigen_prepare(chol[new], ids[new], n_src)
            if getattr(self, "_obs_eigen_table", None) is not None:
                self._kept_put("table", cells[new], self._obs_eigen_table[ids[new]])
        if self._kept["table"] is not None:
            self._obs_eigen_table[ids] = self._kept["table"][cells]

    def _proposal_cholesky(self, model, band_sorter, ids, slots=None,
                           buffer_obj=None):
        """The block's factors: kept in an estimation stage, else taken here.

        See :meth:`_kept_matrices`. In an estimation stage only the binaries
        without a matrix, or due for the one renewal, are computed; their SNR
        and table of steps follow in :meth:`_observable_rho_snapshot` and
        :meth:`_observable_eigen_prepare`, later in the same block.

        The vgb flow shares the GB engine machinery, but its reduced basis
        and comp wiring are exercised far less; a failure here must cost
        the eigen draw for the block — never the run. Warns once.

        Args:
            model: The engine model.
            band_sorter (BandSorter): The block's source table.
            ids (xp.ndarray): Sorter rows of the block's sources.
            slots (optional): Forwarded to
                :meth:`GBSpecialBase._proposal_cholesky`. Default None.
            buffer_obj (optional): Forwarded likewise. Default None.

        Returns:
            xp.ndarray or None: The base's per-source factor table, or None
            on any failure (the draw then degrades).
        """
        self._kept_block = None
        try:
            if getattr(self, "gf_stage_kind", None) != "pe":
                self._kept = None
                return GBSpecialBase._proposal_cholesky(
                    self, model, band_sorter, ids, slots=slots,
                    buffer_obj=buffer_obj)
            xp = self.xp
            kept = self._kept_matrices(band_sorter)
            cells = self._kept_cells(band_sorter, ids)
            taken, steps = kept["taken"][cells], kept["steps"][cells]
            new = xp.where((taken == 0) | (
                (taken == 1) & (steps >= int(self.kept_matrix_renew_after))))[0]
            if int(new.shape[0]):
                chol = GBSpecialBase._proposal_cholesky(
                    self, model, band_sorter, ids[new], slots=slots[new],
                    buffer_obj=buffer_obj)
                # one that is not finite does not count: it is taken again at
                # the next block, and until then an earlier one stays in use
                good = xp.isfinite(chol).all(axis=(1, 2))
                use = good | (taken[new] == 0)
                new = new[use]
                self._kept_put("chol", cells[new], chol[use])
                kept["taken"][cells[new]] += good[use]
            kept["steps"][cells] += int(self._block_repeats)
            self._kept_block = (cells, new)
            return kept["chol"][cells]
        except Exception as exc:
            if not getattr(self, "_vgb_chol_warned", False):
                logger.warning(
                    "%s: info-matrix factor unavailable for the vgb basis "
                    "(%r); falling back to the stretch proposal",
                    self.name, exc)
                self._vgb_chol_warned = True
            return None

    # TODO check: keep/remove/document -- VGB_INMODEL_PROPOSAL=eigen escape, or fallback when the observable map is not ready; observable (default + launchers) takes the draw
    def _vgb_use_eigen_draw(self, chol):
        """Eigen one-axis draw iff armed, a table exists, and the
        per-repeat stretch mix does not claim this round."""
        if not self.use_info_mat_proposal or chol is None:
            return False
        if self.stretch_probability >= 1.0:
            return False
        if self.stretch_probability <= 0.0:
            return True
        return bool(np.random.rand() >= self.stretch_probability)

    # TODO check: keep/remove/document -- VGB_INMODEL_PROPOSAL=eigen escape, or fallback when the observable map is not ready; observable (default + launchers) takes the draw
    def _vgb_eigen_axis_draw(self, coords, chol):
        """One-axis symmetric step: column ``k`` of ``chol`` is
        ``sigma_k * a_k`` (built once per block, frozen across the
        repeats), so one column times one normal IS the 1-D jump and the
        detailed-balance factors are exactly zero."""
        xp = self.xp
        n = coords.shape[0]
        naxes = chol.shape[-1]
        pick = xp.asarray(np.random.randint(0, naxes, size=n))
        _z = xp.random.randn(n)
        dy = chol[xp.arange(n), :, pick] * _z[:, None]
        self._last_axis_pick = pick
        self._last_im_kind = "eigen_axis"
        new_coords = (coords
                      + self.jump_factor * dy
                      * self._proposal_param_scales[None, :])
        return new_coords, xp.zeros(coords.shape[0])

    def __init__(self, *args, **kwargs):
        if kwargs.get("rj_proposal_distribution") is not None or kwargs.get(
            "is_rj_prop"
        ):
            raise ValueError("VGBSpecialStretchMove is in-model only (no RJ).")
        if kwargs.get("phase_maximize"):
            raise ValueError("Phase maximization is not used for VGBs.")
        kwargs.setdefault("branch_name", "vgb")
        # VGB_INMODEL_PROPOSAL: observable (default) and eigen arm
        # use_info_mat_proposal; stretch restores the legacy pure-stretch config.
        _vgb_inmodel_defaults(kwargs)
        # No RJ move carries the band-temperature swaps for this branch.
        kwargs.setdefault("swap_on_in_model", True)
        super().__init__(*args, **kwargs)
        # Eryn's stretch picks the complement itself; no friend table needed.
        self._build_friend_table = False

    def in_model_proposal(self, coords, chol, band_sorter, source_ids, model):
        """The VGB in-model draw: observable step, else eigen axis, else a stretch half.

        Tried in order: the observable composite
        (:meth:`GBSpecialBase._maybe_observable_proposal`, the 9mo / 12mo
        path), the sampling-basis eigen-axis draw
        (:meth:`_vgb_eigen_axis_draw`, when :meth:`_vgb_use_eigen_draw`),
        and one parity HALF of a Goodman-Weare red-blue sweep via eryn's
        stretch, described next.

        The base repeat block (``sequential_parity_repeats = True``) calls
        this once per parity half per repeat -- even-parity movers first,
        then odd -- and syncs ``band_sorter.coords`` to the tracked
        coordinates before each call, so the complement read here is the
        CURRENT opposite half (for the second half, including this repeat's
        accepted moves). That is eryn's :class:`~eryn.moves.RedBlueMove`
        split structure; each half-sweep is an invariant kernel.

        The proposal itself is stock
        :meth:`eryn.moves.StretchMove.get_proposal` -- complement draw,
        affine stretch, ``(ndim - 1) * log(z)`` factors -- with each mover
        entering as its own single-walker row and its opposite-parity
        walkers of the SAME ``(temperature, leaf)`` as the complement pool.
        The class-level ``choose_c_vals`` / ``get_new_points`` aliases keep
        ``get_proposal``'s internal dispatch on the plain stretch rather
        than GroupMove's friend-table overrides.

        Under ``VGB_INMODEL_PROPOSAL=observable`` (the DEFAULT) the
        composite observable step takes the whole draw -- the same
        structure the GB base uses, where the observable path likewise
        supersedes the legacy components entirely rather than mixing with
        them (``stretch_probability`` is 0.0 under that default anyway).
        It does not require ``chol``: without an information matrix the
        extrinsic widths fall back to a prior-box fraction and the step is
        still a real move, which a stretch draw off a zero-spread
        ensemble is not. Under ``=eigen`` the SAMPLING-basis one-axis draw
        runs whenever the per-block table was built (see
        :meth:`_vgb_eigen_axis_draw`); the stretch below remains the
        mix-in / fallback component.

        Args:
            coords (xp.ndarray): ``(n, ndim)`` current coordinates of the
                movers.
            chol (xp.ndarray or None): Per-source factor table from
                :meth:`_proposal_cholesky`.
            band_sorter (BandSorter): The block's source table (its
                ``coords`` hold the current ensemble).
            source_ids (xp.ndarray): Sorter rows of the movers.
            model: The engine model (its RNG feeds the stretch on CPU).

        Returns:
            tuple: ``(new_coords, factors)``, ``(n, ndim)`` and ``(n,)``.
        """
        if getattr(self, "_kept_block", None) is not None and self.temper_vertical:
            # a swap inside the block has moved binaries to other temperatures:
            # each takes the matrix of the temperature that it has now
            cells = self._kept_cells(band_sorter, source_ids)
            chol = self._kept["chol"][cells]
            for key, name in (("rho", "_obs_rho"), ("table", "_obs_eigen_table")):
                if self._kept[key] is not None and getattr(self, name, None) is not None:
                    getattr(self, name)[source_ids] = self._kept[key][cells]
        obs = self._maybe_observable_proposal(coords, chol, band_sorter,
                                              source_ids)
        if obs is not None:
            return obs
        if self._vgb_use_eigen_draw(chol):
            return self._vgb_eigen_axis_draw(coords, chol)
        self._last_im_kind = "stretch"
        xp = self.xp
        nw = self.nwalkers
        # TODO(multi-rank): the red/blue complement is this rank's walker
        # block (design spec, "Cross-rank swaps: assessment")
        assert nw >= 2 and nw % 2 == 0, (
            "the VGB red-blue stretch needs an even walker count >= 2 "
            "(this rank's walker block, under fan-out)"
        )
        t_i = band_sorter.temp_inds[source_ids]
        w_i = band_sorter.walker_inds[source_ids]
        l_i = band_sorter.leaf_inds[source_ids]
        ndim = coords.shape[-1]

        # CURRENT ensemble as (ntemps, nwalkers, nleaves, ndim) -- the base
        # repeat block wrote ``curr`` back just before this call. Valid
        # because VGB is fixed-dimensional: every leaf is alive at every
        # (temp, walker), so the flattened sorter coords reshape to the grid.
        ens4 = band_sorter.coords.reshape(
            self.ntemps, nw, band_sorter.nleaves_max, ndim
        )
        # complement pool per mover: the walkers of its (temp, leaf) in the
        # OPPOSITE parity (the other half of the red-blue split).
        walker_axis = xp.arange(nw)
        even_ws = walker_axis[walker_axis % 2 == 0]
        odd_ws = walker_axis[walker_axis % 2 == 1]
        # (n_src, nw/2) opposite-parity walker indices for each mover
        opp_ws = xp.where((w_i % 2 == 0)[:, None], odd_ws[None, :], even_ws[None, :])
        comp = ens4[t_i[:, None], opp_ws, l_i[:, None], :]        # (n_src, nw/2, ndim)

        # Stock eryn stretch: each mover is its own single-walker row on the
        # leading axis with its own complement pool.
        rng = model.random if not self.use_gpu else self.xp.random
        newpos, factors = StretchMove.get_proposal(
            self,
            {self.branch_name: coords[:, None, None, :]},        # (n, 1, 1, ndim)
            {self.branch_name: [comp[:, :, None, :]]},           # (n, nc, 1, ndim)
            rng,
        )
        return newpos[self.branch_name][:, 0, 0, :], factors.reshape(-1)


class GBSpecialRJPriorMove(GBSpecialBase):
    """Reversible-jump GB move whose births are drawn from its ``rj_proposal_distribution``.

    Adds no constructor arguments, attributes or overrides: it takes exactly
    :class:`GBSpecialBase`'s arguments. Passing an
    ``rj_proposal_distribution`` (``{branch_name: container}``) makes it an
    RJ move (``is_rj_prop`` becomes True), and that container is the birth
    law, so the name is historical: the same class carries prior births,
    warm-start births and the self-refit mixer. It is also the base class
    of :class:`GBSpecialRJFStatGridMove` and :class:`GBParaSearchRJMove`.

    BUILT AS (``recipe.build_gb_moves``):

    * ``rj_prior_removal`` -- the search-cycle removal move over the prior
      (``gb.search_prior_removal``); ``GB_SEARCH_PRIOR_REMOVAL_ONLY=1`` (the
      9mo / 12mo launchers) builds it death-only (``rj_removal_only``),
      and a search stage profile's ``prior_births`` re-enables births per
      stage;
    * ``rj_warm_search`` / ``rj_warm_pe`` -- births from the warm-start
      mixture (``GB_WARM_START_COMPONENTS``; under ``GB_WARM_SELF=1``, as
      in the 9mo / 12mo runs, a ``WarmSelfMixer`` that alternates the
      parent warm start with the run's own self refit, see
      :meth:`GBSpecialBase._warm_self_begin`);
    * ``rj_prior_pe`` -- PE births from the prior;
    * the F-stat slots (``rj_fstat_search``, ``rj_fstat_pe``,
      ``rj_fstat_pe_residual``, ``rj_replace*``) only when
      ``GB_FSTAT_FIT_IN_MOVE=0``; otherwise (the default and the 9mo / 12mo
      setting) those are :class:`GBSpecialRJFStatGridMove`.
    """
    pass


# The methods in propose.py use these classes by name; that file is loaded first.
from . import propose as _propose  # noqa: E402

_propose.GBSpecialBase = GBSpecialBase
