"""The galactic-binary move: one proposal from the residual to the new state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
import os
import time
import logging
import numpy as np
from ....domains import FDSettings, WDMSettings
from ....utils.parallelbase import LISAToolsParallelModule
from ....utils.device import pin_main_device
from ..globalfitmove import GlobalFitMove
from ...communication.ranks import derive_rank_seed
from ...communication.walkerslice import slice_state
from eryn.moves import GroupStretchMove, Move, StretchMove
from eryn.priors import UniformDistribution
from ....sampling.gb_observable_basis import VGBObservableBasis
from ....utils.utility import get_array_module
from ...state import (
    GFState,
    ensure_cap_cell_fields,
    ensure_leaf_cap_fields,
    make_cap_edge_extensions,
    make_cap_edges,
)
from .bands import (
    BandScheduler,
    BandSorter,
    _RoutedBandEngine,
    make_routed_band_engine,
    open_band_range,
    unpack_special_index,
)

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _NoOpMempool, _to_numpy
from .births import BirthsMixin, _resolve_rj_flip_fraction, _rj_amp_maximize_on
from .diagnostics import DiagnosticsMixin, _ortho_ll_summary
from .fstat_births import FStatBirthsMixin
from .in_model import (
    InModelMixin,
    _column_atomic_newborn,
    _column_chunks,
    _converge_cast_classes,
    _converge_cast_mode,
    _converge_cast_refill,
    _converge_cast_scale,
    _converge_cast_swap_frac,
    _converge_cast_window,
    _converge_stage_allows,
    _grouped_flush_classes,
    _inmodel_repeats_mode_defaults,
    _order_pool_by_column,
    _resolve_converge_knob,
    _resolve_inmodel_repeats,
    _split_by_newborn,
)
from .optional.caps import CapsMixin
from .optional.replace import ReplaceMixin
from .ranks import RanksMixin, gb_rank_live_attrs, replica_band_ranges
from .search_control import SearchControlMixin, cold_band_lnl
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
from .timing import _ProposeTimer, _prop_timer_sync_fn, _tspan
from .workspace import (
    WorkspaceMixin,
    _assert_labels_flushed,
    _assert_unit_scan_partition,
    _draw_unit_scan_schedule,
    _format_unit_scan_schedule,
    _resolve_band_unit_dir_per_walker,
    _resolve_band_unit_start_per_walker,
    _resolve_band_unit_stride,
    _unit_class_label,
    _unit_pass_remainder,
    _unit_residue_mask,
)

if TYPE_CHECKING:
    from types import ModuleType
    from typing import Optional, Union
    import numpy
    from eryn.utils import TransformContainer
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
        # (lnA width ~ 1/SNR). MH-valid as a proposal-support restriction:
        # the anchor is the block-start state (re-anchored on refresh), so
        # the current point always sits inside its own region and the
        # indicator is symmetric in (x, y). 0 disables. Inert on
        # chunked-het / FD (no sig-het reference active).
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

    def run_proposal(self, model, state, band_sorter, band_temps, *,
                     scan_schedule=None):
        """One full pass of per-band proposals.

        Bands are partitioned into ``self.band_units`` units by
        ``band_index % band_units`` (stride-k generalization of the
        historical odd/even parity, which is stride 2; ``GB_BAND_UNIT_STRIDE``,
        stock default 9). A unit's bands run CONCURRENTLY in
        independent buffer cells -- valid because same-unit bands keep
        ``band_units - 1`` closed bands of separation, sized against the
        edge-source FD supports (``check_band_support_separation``; the
        get_n 2*get_N width rule guarantees stride 2), so cross-cell
        template overlaps ``<h_i|h_j>`` are ~0 and likelihood deltas add
        by bilinearity (the orthogonality physics ruling; monitors:
        GB_ORTHO_CHECK / GB_ORTHO_LL_CHECK).

        For each band-parity unit: *open* the parity class (cold-chain
        templates restored into the parent residual so every central-band
        window holds coordinate-independent raw data), load the
        (temp, walker, band) cells into the sub-band buffer, then repeatedly
        pick one not-yet-visited source per active cell (random order,
        without replacement) and run the RJ step plus the in-model repeats
        on it. Finished cells are swapped out for pending ones. *Closing*
        the parity class re-subtracts the cold-chain templates with the
        possibly-updated coordinates -- that is what propagates accepted
        cold-chain changes into the parent residual for the next unit and
        for the tempering stage.

        SCAN SCHEDULE. The classes are visited IN ORDER from a start
        class drawn once per propose. Two default-OFF knobs shape that
        sweep without touching stride or membership:
        ``{BRANCH}_BAND_UNIT_START_PER_WALKER`` gives each walker its own
        start and ``{BRANCH}_BAND_UNIT_DIR_PER_WALKER`` its own +/-1
        rotation direction. Each class is visited exactly ONCE per sweep
        (see TODO(band-unit-repeats) in submit_gf_3mo_v7.sh for why the
        N-consecutive-passes variant was removed). The order draws are uniform
        and state-independent (detailed balance -- see
        :func:`_draw_unit_scan_schedule`); the schedule is logged once
        per propose as ``[GB_UNIT_SCAN]``.

        ``scan_schedule`` (default ``None`` = draw here, today's
        behaviour) accepts a ready ``(unit_starts, unit_dirs)`` pair and
        SKIPS the draw entirely -- no ``model.random`` consumption. Under
        the multi-rank fan-out the head draws the whole N-walker schedule
        once and ships each rank its own walker block, so the sweep order
        is the single-process one no matter how the walkers are split.
        Whatever is used is still checked by
        :func:`_assert_unit_scan_partition` and logged.

        ORTHOGONALITY UNDER A PER-WALKER ORDER. The concurrency argument
        is already a PER-WALKER property and survives unchanged:
        concurrently-scored cells credit their deltas additively into the
        same PARENT ROW, and parent rows are per-walker, so cells of
        different walkers write to disjoint rows and cannot interfere.
        Each walker still keeps ``band_units - 1`` closed bands of
        separation within its own open set. GB_ORTHO_LL_CHECK compares
        credited vs realized lnL per walker and stays valid as is.

        CROSS-WALKER AGGREGATION (checked, not assumed). Nothing inside
        this loop aggregates across walkers: the at-cap census is per
        ``(temp, walker, cap cell)``. The two aggregators that DO pool
        cold walkers per band -- ``_update_band_leaf_caps`` and
        ``_update_band_shutoff`` -- both run once per propose at the END
        of ``propose``, by which time every walker has visited every
        class exactly once, so they see the same fully-refreshed
        population as under the global order. ⚠ If a cross-walker
        aggregation is ever moved INSIDE this loop, a per-walker order
        would hand it a partially-refreshed population within the
        iteration; re-derive it per walker or hoist it back out.

        Called for every GB / VGB move: by ``_gb_serve_run_proposal`` on each
        compute rank (fan-out) and by ``_propose_legacy`` (single process), and
        once per pass by ``_run_group_passes`` under the level-2 group rule.
        Knobs read here include ``GB_ORTHO_LL_CHECK`` (default 1, v9: 1),
        ``GB_ORTHO_CHECK`` (premise check, v9: 0), the band-unit schedule knobs
        above, ``GB_RJ_LIVE_CAP_PICK`` / ``GB_RJ_SKIP_CAPPED`` (leaf caps only;
        off in v9) and the barren-band freeze of
        ``GB_RJ_BAND_SHUTOFF_*`` / per-walker valve.

        Args:
            model (eryn.model.Model): Carries ``analysis_container_arr`` (the
                parent residual, edited in place) and ``random``.
            state (GFState): The working state (this rank's walker block).
            band_sorter (BandSorter): The propose's source table (RJ sorters
                include dead slots).
            band_temps (xp.ndarray): Per-band temperature ladder.
            scan_schedule (tuple, optional): ``(unit_starts, unit_dirs)`` drawn by
                the head; ``None`` draws it here.

        Returns:
            tuple[xp.ndarray, xp.ndarray, xp.ndarray]: ``(ll_change_log,
            prop_counts, acc_counts)``; ``ll_change_log`` is ``(ntemps,
            nwalkers, num_bands)`` accepted lnL change, the count arrays are
            ``(2, ntemps, nwalkers, num_bands)`` with row 0 = RJ proposals and
            row 1 = in-model proposals.
        """
        ll_change_log = cp.zeros((self.ntemps, self.nwalkers, self.num_bands))
        prop_counts = cp.zeros((2, self.ntemps, self.nwalkers, self.num_bands), dtype=int)
        acc_counts = cp.zeros_like(prop_counts)

        # One debug figure per STAGE per run_proposal call (i.e. per sampler
        # step): _debug_plot_band consumes this set. The band-null log fires
        # once per step too.
        self._dbg_plotted_stages = set()
        self._dbg_null_logged = False
        self._dbg_seq_done = False
        self._dbg_rj_done = False

        # Reference walker for the F-stat distance-birth proposal center
        # (computed once per proposal; see _fstat_reference_walker).
        self._fstat_walker_ref = (
            self._fstat_reference_walker(model)
            if self.rj_fstat_dist_birth else 0
        )

        units = self.band_units if self.num_bands > 1 else 1

        # ================= BAND-CLASS SCAN SCHEDULE =================
        # Historically ONE global rotation: start_unit = randint(units),
        # then classes in order for every walker. Two knobs generalize it
        # (both default OFF = the single global start, direction +1, and
        # exactly one randint(units) drawn, so the RNG stream and the
        # whole propose stay bit-identical):
        #
        #   * per-walker START -- walker w begins at its own start_w;
        #   * per-walker DIRECTION -- walker w rotates by d_w in {+1,-1}
        #     (meaningless at units <= 2, where both directions trace the
        #     same cycle, so the draw is skipped there).
        #
        # The classes are still visited IN ORDER: this is the phase and
        # sign of a cyclic rotation, NOT a scrambled permutation. Since
        # gcd(1, units) == 1, every walker still visits every class
        # exactly once per sweep (the partition property), so every
        # source is opened exactly once.
        #
        # ⚠ DETAILED BALANCE: the draw is uniform and reads NO chain
        # state -- see _draw_unit_scan_schedule, which takes no state
        # argument by design. Never pick a start or direction by a
        # heuristic (stuckness, logL, occupancy): that breaks
        # stationarity even though the sweep still looks like a sweep.
        #
        # WHAT THIS IS AND IS NOT. Cheap decorrelation hygiene at zero DB
        # cost. Reordering never makes two classes concurrent (classes
        # are still opened one at a time, per walker, with units - 1
        # closed bands of separation), and it does not change any
        # conditional. Within one sweep the only difference is whether a
        # neighbouring class's contribution is seen pre- or post-update.
        _per_walker_start = bool(self.band_unit_start_per_walker) and units > 1
        _per_walker_dir = bool(self.band_unit_dir_per_walker) and units > 2
        if scan_schedule is None:
            _unit_starts, _unit_dirs = _draw_unit_scan_schedule(
                model.random, self.nwalkers, units,
                _per_walker_start, _per_walker_dir,
            )
        else:  # head-drawn (multi-rank): this rank's block of the N-walker
            # schedule. The draw is the FIRST model.random consumer in this
            # method, so shipping it consumes nothing here and the rest of
            # the rank's stream is untouched.
            _unit_starts, _unit_dirs = scan_schedule
        _unit_per_walker = _per_walker_start or _per_walker_dir
        # Verify the partition rather than trust it. These knobs run in PE
        # as well as search (user ruling 2026-08-29), so a broken schedule
        # would be a POSTERIOR bug, not just slow mixing -- and it would be
        # invisible. units*nwalkers ints per propose.
        _assert_unit_scan_partition(_unit_starts, _unit_dirs, units)

        # (HISTORICAL -- this variant was REMOVED; every class is visited
        # exactly once per sweep, see the docstring. The reasoning is kept
        # for whoever revisits it.)
        # SEARCH-ONLY unit repeats. N consecutive passes over each class
        # before advancing, the WHOLE block (open -> RJ -> in-model
        # repeats -> close) each time.
        #
        # ⚠ COST IS LINEAR IN N: units*N passes instead of units, so N=2
        # roughly doubles the GB sweep work per iteration and N=3 roughly
        # triples it.
        #
        # WHY THE CLASS IS RE-OPENED EVERY PASS rather than held open
        # across the N passes (which would save the open/close residual
        # fills). Two reasons, and the first is the point of the feature:
        #   1. the refreshed residual context IS the mechanism -- closing
        #      re-subtracts the cold-chain templates at their newly
        #      accepted coordinates, so pass k+1 proposes against
        #      neighbours that have actually moved. Holding the class
        #      open would give N passes against one frozen context.
        #   2. several per-pass caches are (re)built at unit open from
        #      the sorter's unit-open census -- the at-cap mask
        #      (_rj_at_cap_mask), the replace census (_replace_cap_census,
        #      whose docstring records that band_sorter.freqs is a
        #      construction-time snapshot), the RJ flip draw. Reusing
        #      them across passes would score later passes against a
        #      stale census.
        # OBSERVABILITY: one greppable line per propose naming the whole
        # schedule (per-walker start/direction pairs + stride + digest).
        logger.info(
            _format_unit_scan_schedule(
                _unit_starts, _unit_dirs, units, name=self.name
            )
        )

        # [GB_ORTHO_LL] bilinearity bookkeeping check
        # (GB_ORTHO_LL_CHECK, default ON, user ruling 2026-08-15 -- the
        # cost is two extra parent-residual likelihood() evals per unit,
        # ~1.5 s/propose, negligible; =0 disables): per concurrent group
        # (one unit's simultaneously-scored cells), compare the sum of
        # per-buffer lnL deltas (the cold rows of ``ll_change_log``,
        # realized per-slab under the default GB_CELL_LL_CREDIT
        # crediting) against the realized delta on the OVERALL parent
        # residual across the unit's open -> proposals -> close.
        # Orthogonality is what makes the two agree (see
        # _ortho_ll_summary); this is the accuracy monitor for the
        # concurrent sub-band scheduling.
        _ortho_ll_on = os.environ.get("GB_ORTHO_LL_CHECK", "1") == "1"

        # one-walker replica mode: this rank's owned-row mask (alive rows
        # of its owned bands + dead rows of its owned bands in its slot
        # partition; None outside replica mode). Computed once for the
        # whole propose -- the owned band range and this replica's slot
        # partition are static per propose, so it does not change per unit.
        _owned = self._owned_rows_mask(band_sorter)

        for unit_i in range(units):
            remainder = _unit_pass_remainder(
                _unit_starts, _unit_dirs, unit_i, units
            )
            if not _unit_per_walker:
                # scalar path: literally the legacy call signature, so
                # the knob-OFF sweep is bit-identical by construction.
                remainder = int(remainder[0])
                _res_mask = None
                _unit_kw = dict(units=units, remainder=remainder)
            else:
                # PER-WALKER path: the residue test moves into the
                # ``extra_bool`` hook get_subset_bool already ANDs in
                # (shape (num_sources,)), so it stays one vectorized
                # expression -- no loop over walkers, and slot packing
                # (special = (temp*nwalkers + walker)*1e6 + band) keeps
                # cells unique across walkers regardless.
                _res_mask = _unit_residue_mask(
                    band_sorter.band_inds, band_sorter.walker_inds,
                    units, remainder,
                )
                _unit_kw = dict(extra_bool=_res_mask)

            # one-walker replica mode: OPEN/CLOSE (below) touch only this
            # rank's owned bands (+ its slot-partitioned dead rows), so the
            # cold-chain residual passes never move sources outside its
            # static band range.
            if _owned is not None:   # compute _owned once before the unit loop: it does not change per unit
                _unit_kw = dict(_unit_kw)
                _unit_kw["extra_bool"] = (_owned if _unit_kw.get("extra_bool") is None
                                          else (_unit_kw["extra_bool"] & _owned))
            _rem_lbl = _unit_class_label(remainder)

            if _ortho_ll_on:
                _oll_direct0 = _to_numpy(
                    model.analysis_container_arr.likelihood()
                ).copy()
                _oll_credit0 = _to_numpy(ll_change_log[0].sum(axis=-1)).copy()

            if self.debug:
                _dbg_ll_unit_start = _to_numpy(
                    model.analysis_container_arr.likelihood()
                ).copy()
                _dbg_change_start = _to_numpy(ll_change_log[0].sum(axis=-1)).copy()

            # one-walker replica mode: snapshot this unit's owned cold-chain
            # rows before OPEN so the CLOSE-time delta (below) can tell
            # which of them moved/were born/died during the unit -- that
            # delta is what gets exchanged with the other replicas so every
            # copy of the residual agrees after every unit.
            if _owned is not None:
                _unit_residue = (
                    _res_mask if _res_mask is not None
                    else (band_sorter.band_inds % units == remainder)
                )
                _ledger_xp = band_sorter.xp
                _ledger_sel = _ledger_xp.where(
                    _owned & (band_sorter.temp_inds == 0) & _unit_residue
                )[0]
                _ledger_before = self._ledger_snapshot(band_sorter, _ledger_sel)

            # Open this parity class in the parent residual.
            with _tspan(getattr(self, "_prop_timer", None), "unit_open_close"):
                self.remove_cold_chain_sources_from_residual(
                    model, band_sorter, **_unit_kw
                )
            self._debug_cold_chain_residual_loaded(model, _rem_lbl)

            # RJ subsets include the dead (freshly-drawn) slots so births
            # can be proposed — EXCEPT removal-only, where _run_rj_step
            # force-rejects every birth: dead slots would only burn pick
            # rounds and scheduler cell counts on guaranteed -inf rows, so
            # the subset is alive-only, exactly like an in-model move (and
            # a cell with no alive sources never enters the scheduler; zero
            # alive anywhere -> get_subset returns None -> unit skipped).
            apply_inds = (not self.is_rj_prop) or self.rj_removal_only


            _first_band, _stop_band = open_band_range(
                self.num_bands, self.edge_bands_open)
            extra_bool = (
                (band_sorter.band_inds < _stop_band) & (band_sorter.band_inds >= _first_band)
            ) if self.num_bands > 1 else None

            # one-walker replica mode: restrict RJ/in-model proposals to
            # this rank's owned bands (+ slot-partitioned dead rows) --
            # None outside replica mode (see _owned_rows_mask).
            if _owned is not None:
                extra_bool = _owned if extra_bool is None else (extra_bool & _owned)

            # Per-walker residue test rides in with the other row gates
            # (the units/remainder kwargs below go None in that mode).
            if _res_mask is not None:
                extra_bool = (
                    _res_mask if extra_bool is None
                    else (extra_bool & _res_mask)
                )

            # AT-CAP RJ pick skip (2026-08-12, GB_RJ_SKIP_CAPPED=0 disables):
            # a birth into a band already holding cap[b] alive sources is
            # prior-forbidden, and _run_rj_step already keeps it away from
            # the likelihood kernel -- but the SCHEDULER still picked the
            # dead slots, burning pick rounds and diluting the acceptance
            # counters (a cap-saturated verify showed rj cold 0.0000 over
            # n=2104 all-impossible proposals). Exclude dead slots of
            # AT-CAP cells from the pick pool up front: deaths (alive
            # slots) stay proposable, so caps can still shed sources, and
            # a cell freed by a death mid-unit simply waits one unit for
            # its birth slots (the -inf enforcement in _run_rj_step remains
            # the correctness backstop either way). Counts are taken at
            # unit open, mirroring _run_rj_step's bincount arithmetic.
            self._rj_at_cap_mask = None
            if self.is_rj_prop and self._cap_leaf_cap is not None:
                xp_s = get_array_module(band_sorter.band_inds)
                # CAP-CELL occupancy (user design 2026-08-15): the census
                # and the caps live on the cap grid; scheduling below still
                # runs entirely on the band grid. Overlap mode (2026-08-23):
                # multi-membership census + any-covering-cell at-cap test.
                _cap_inds, _cap_nb, _cap_hn = self._sorter_cap_members(
                    band_sorter
                )
                _flat, _cell_counts = self._cap_cell_counts(
                    band_sorter, _cap_inds, _cap_nb, _cap_hn
                )
                _cap = xp_s.asarray(self._cap_leaf_cap)
                _at_cap = self._cap_at_cap_mask(
                    band_sorter, _cell_counts, _cap, _flat, _cap_inds,
                    _cap_nb, _cap_hn,
                )
                # Per-source at-cap mask for the grouped in-model pool gate
                # (user rule 2026-08-13): at-cap cells never FREEZE sources
                # into the in-model pool — only below-cap cells add (birth)
                # then pool. Snapshot at unit open, same arithmetic as the
                # pick skip below.
                self._rj_at_cap_mask = _at_cap
                # LIVE-cap regime (user design 2026-08-14, default): at-cap
                # cells' dead rows STAY STAGED so a cell freed by an
                # accepted death can birth in the SAME unit — the live
                # per-round gate in _pick_sources throws them away while
                # the cell is at capacity, and the scheduler's finish
                # budget excludes them at unit open (countable-row init in
                # _run_band_unit) with cap-transition adjustments keeping
                # the budget exact (BandScheduler.add_counts). The
                # GB_RJ_LIVE_CAP_PICK=0 fallback restores the 2026-08-12
                # unit-open exclusion (one-unit wait for freed cells).
                _live_cap_on = (
                    not self.rj_removal_only
                    and not self.rj_replace
                    and os.environ.get("GB_RJ_LIVE_CAP_PICK", "1") == "1"
                )
                if (
                    not self.rj_removal_only
                    and not _live_cap_on
                    and os.environ.get("GB_RJ_SKIP_CAPPED", "1") == "1"
                ):
                    _rj_ok = band_sorter.inds | ~_at_cap
                    # Verification fingerprint (user request 2026-08-12):
                    # only DEAD slots of at-cap cells leave the pool (birth
                    # proposals); every alive slot in those cells stays
                    # proposable (deaths).
                    _dead_excluded = int((~_rj_ok).sum())
                    if _dead_excluded:
                        _capped_cells = int(xp_s.unique(
                            _flat[_at_cap & band_sorter.inds]).size)
                        _alive_at_cap = int((band_sorter.inds & _at_cap).sum())
                        logger.info(
                            f"{self.name}: rj at-cap skip -- {_dead_excluded} dead"
                            " (birth) slots excluded (their sub-band is"
                            " saturated across all"
                            f" {self.cap_divisor} cap cells); {_capped_cells}"
                            f" at-cap cap cells hold {_alive_at_cap} alive"
                            " slots that stay proposable (deaths)."
                        )
                    extra_bool = _rj_ok if extra_bool is None else (extra_bool & _rj_ok)
                elif _live_cap_on:
                    _n_reserve = int((~band_sorter.inds & _at_cap).sum())
                    if _n_reserve:
                        logger.info(
                            f"{self.name}: rj at-cap -- {_n_reserve} dead"
                            " (birth) slots staged as live-gated re-entry"
                            " reserve across"
                            f" {int(xp_s.unique(_flat[_at_cap & band_sorter.inds]).size)}"
                            " at-cap cap cells (births open the round a death"
                            " frees a cell in the sub-band)."
                        )

            # High-f barren-band shutoff enforcement (user design
            # 2026-08-14): dead rows of shut-off bands never enter the
            # subset — no draws consumed, no rounds, no counters.
            #
            # ==================================================================
            # A SHUT-OFF BAND IS FROZEN FOR RJ AT EVERY TEMPERATURE.
            # (user ruling 2026-08-28, REVERSING the earlier births-only
            # rule — read the history below before changing it back)
            # ==================================================================
            # EVERY row of a shut-off band leaves the subset: dead rows
            # (no births) AND alive rows (no deaths). The mask is indexed
            # by BAND ALONE (``_shut_dev[band_sorter.band_inds]`` — no
            # temperature term), so this holds at every temperature, hot
            # chains included. The band is inert for RJ until revived.
            #
            # WHY THIS REVERSED. The original rule kept alive rows
            # proposable so the band would DRAIN: hot chains sample close
            # to the prior and DO populate barren high-f bands with junk
            # leaves, and under a PERMANENT shutoff freezing them would
            # trap that junk forever — the model would carry sources the
            # cold chain had proven were not real, with no way out.
            #
            # Revival removed that objection. The shutoff is no longer
            # permanent: ``_band_shutoff_revive`` clears the set on a new
            # F-stat epoch fit and, failing that, after
            # GB_RJ_BAND_SHUTOFF_RESET_ITERS iterations. So trapped junk
            # is bounded — it is released at the next revival and can be
            # removed then. Given that, spending removal proposals and
            # swap work on a band the cold chain has proven barren is
            # waste, and freezing it outright is the cheaper choice.
            #
            # THE STANDING INVARIANT, therefore:
            #   shut-off band == no RJ of any kind, at any temperature,
            #   and no tempering swaps, until it is revived.
            # ⚠ If revival is ever removed or disabled
            # (GB_RJ_BAND_SHUTOFF_RESET_ITERS=0 AND no refits), this
            # becomes a PERMANENT freeze and the trapped-junk problem
            # above comes back. The two rules are coupled: do not disable
            # revival without restoring the drain.
            # ==================================================================
            _shut = getattr(self, "_rj_band_shutoff", None)
            if (
                _shut is not None and bool(_shut.any())
                and self._band_shutoff_enabled()
            ):
                xp_s2 = get_array_module(band_sorter.band_inds)
                _shut_dev = xp_s2.asarray(_shut)
                # FULL FREEZE, not a drain (user ruling 2026-08-28,
                # REVERSING the earlier births-only rule). Every row of a
                # shut-off band leaves the RJ subset -- alive as well as
                # dead -- so the band takes no births AND no deaths until
                # it is revived.
                _shut_ok = ~_shut_dev[band_sorter.band_inds]
                extra_bool = (
                    _shut_ok if extra_bool is None
                    else (extra_bool & _shut_ok)
                )

            # PER-(WALKER, BAND) VALVE, composed with OR against the
            # per-band one above (a row is frozen if EITHER says so). Same
            # FULL FREEZE semantics -- alive rows leave the subset too, so
            # the pair takes no births AND no deaths -- and the same
            # release rule, except that this valve's release is the start of
            # the next RECIPE STEP rather than a revival counter.
            _shut_w = getattr(self, "_rj_band_shutoff_w", None)
            if _shut_w is not None and bool(_shut_w.any()):
                xp_s3 = get_array_module(band_sorter.band_inds)
                _shut_w_dev = xp_s3.asarray(_shut_w)
                _shut_w_ok = ~_shut_w_dev[
                    band_sorter.walker_inds, band_sorter.band_inds]
                extra_bool = (
                    _shut_w_ok if extra_bool is None
                    else (extra_bool & _shut_w_ok)
                )

            # EARLY RJ FLIP (user design 2026-08-14): apply the flip
            # fraction where the pre-drawn proposal coordinates/logpdf
            # already live — BEFORE the scheduler is built — by excluding
            # the gated DEAD (birth) slots from the pick pool entirely,
            # exactly like the at-cap skip above. The old in-step gate
            # spent a full pick round + scheduler cell count on every row
            # it then discarded, which is why flip < 1 never saved wall
            # (identical pick census at flip 0.2 and 0.3 in production).
            # Excluded here, gated rows cost nothing: rounds shrink by
            # ~the flip fraction and every birth reaching the kernel is a
            # real proposal. ALIVE slots are NOT gated here — a picked
            # alive source must still pool for its in-model repeats even
            # when its death attempt is flip-gated (user rule 2026-08-12);
            # the death gate stays in _run_rj_step.
            if (
                self.is_rj_prop
                and not self.rj_replace
                and not self.rj_removal_only
                and self.rj_flip_fraction < 1.0
            ):
                xp_s = get_array_module(band_sorter.band_inds)
                dead_ids = xp_s.arange(band_sorter.num_sources)[
                    ~band_sorter.inds
                ]
                n_dead = int(len(dead_ids))
                if n_dead:
                    n_keep = max(
                        1, int(round(self.rj_flip_fraction * n_dead))
                    )
                    birth_ok = xp_s.zeros(
                        band_sorter.num_sources, dtype=bool
                    )
                    birth_ok[
                        dead_ids[xp_s.random.permutation(n_dead)[:n_keep]]
                    ] = True
                    _flip_ok = band_sorter.inds | birth_ok
                    extra_bool = (
                        _flip_ok if extra_bool is None
                        else (extra_bool & _flip_ok)
                    )

            subset = band_sorter.get_subset(
                units=None if _unit_per_walker else units,
                remainder=None if _unit_per_walker else remainder,
                apply_inds=apply_inds,
                extra_bool=extra_bool,
            )
            if subset is not None:
                self._run_band_unit(
                    model, band_sorter, subset, band_temps,
                    ll_change_log, prop_counts, acc_counts,
                )
                # [GB_ORTHO] premise check (default OFF, GB_ORTHO_CHECK=1):
                # sample this unit's closest-frequency cross-band boundary
                # pairs and measure their normalized template overlaps
                # through the installed swap-ll kernels.
                self._run_ortho_premise_check(
                    model, band_sorter, units, remainder
                )

            # Close: re-subtract with (possibly updated) cold-chain coords.
            with _tspan(getattr(self, "_prop_timer", None), "unit_open_close"):
                self.add_cold_chain_sources_to_residual(
                    model, band_sorter, **_unit_kw
                )

            if _ortho_ll_on:
                _oll = _ortho_ll_summary(
                    _to_numpy(model.analysis_container_arr.likelihood())
                    - _oll_direct0,
                    _to_numpy(ll_change_log[0].sum(axis=-1)) - _oll_credit0,
                    float(os.environ.get("GB_ORTHO_LL_TOL", "0.05")),
                )
                logger.info(
                    "[GB_ORTHO_LL %s] unit %d (bands %% %d == %s): "
                    "|direct - credited| cold-walker lnL discrepancy mean "
                    "%.3e max %.3e (walker %d).",
                    self.name, unit_i, units, _rem_lbl,
                    _oll["mean_abs"], _oll["max_abs"], _oll["worst_walker"],
                )
                if _oll["flagged"]:
                    logger.warning(
                        "[GB_ORTHO_LL %s] unit %d: max per-walker "
                        "discrepancy %.3e exceeds GB_ORTHO_LL_TOL=%s -- the "
                        "sum of concurrent per-cell lnL deltas and the "
                        "realized parent-residual delta disagree beyond the "
                        "bilinearity/orthogonality allowance (concurrent "
                        "same-unit windows may be interfering).",
                        self.name, unit_i, _oll["max_abs"],
                        os.environ.get("GB_ORTHO_LL_TOL", "0.05"),
                    )

            if self.debug:
                _dbg_ll_unit_end = _to_numpy(
                    model.analysis_container_arr.likelihood()
                )
                _dbg_change_end = _to_numpy(ll_change_log[0].sum(axis=-1))
                _direct = _dbg_ll_unit_end - _dbg_ll_unit_start
                _tracked = _dbg_change_end - _dbg_change_start
                logger.info(
                    "[GB_DEBUG %s] unit %d (remainder %s) parent-ll reconcile: "
                    "direct per-walker %s vs tracked %s (max abs diff %.3e)",
                    self.name, unit_i, _rem_lbl,
                    np.array2string(_direct, precision=3),
                    np.array2string(_tracked, precision=3),
                    float(np.abs(_direct - _tracked).max()),
                )

            # one-walker replica mode: reconcile the replicas' residual
            # copies for this unit -- diff the owned cold-chain rows
            # against the pre-OPEN snapshot, allgather each rank's changed
            # rows (every rank runs the same head-drawn schedule, so this
            # fires exactly once per unit on every rank), and apply the
            # other ranks' changes to this replica's own residual through
            # the same fill_template engine call used above. Placed AFTER
            # the GB_ORTHO_LL/GB_DEBUG per-unit monitors above (both compare
            # this unit's own credited change against the realized residual
            # change) so a remote rank's accepted moves folded in here never
            # look like an orthogonality violation for THIS unit -- neither
            # block mutates the residual, so moving the ledger past them
            # changes nothing they read. The observed lnL delta the apply
            # itself causes is credited into ``ll_change_log`` (temp 0,
            # this walker, band slot 0 -- any owned band slot works, only
            # the per-walker SUM over bands is read downstream) so it rides
            # along with this rank's own credited change into both the
            # NEXT unit's ortho/debug baseline and the propose-end
            # ``new_part.log_like[0] += ll_change_log.sum(axis=-1)[0]``
            # in ``_gb_serve_run_proposal`` -- otherwise this rank's belief
            # about its own cold lnL would silently fall behind its residual
            # the moment any other replica accepts a move.
            if _owned is not None:
                _ledger_change = self._ledger_delta(_ledger_before, band_sorter)
                _ledger_others = self._ledger_exchange(_ledger_change)
                _ledger_ll_pre = _to_numpy(
                    model.analysis_container_arr.likelihood()
                ).copy()
                self._ledger_apply(model, _ledger_others)
                _ledger_dll = _to_numpy(
                    model.analysis_container_arr.likelihood()
                ) - _ledger_ll_pre
                ll_change_log[0, :, 0] += band_sorter.xp.asarray(_ledger_dll)

            with _tspan(getattr(self, "_prop_timer", None), "mempool_free"):
                if self.backend.uses_cupy:
                    # Debug knob for the 2-GPU incremental-ll-drift hunt:
                    # deviceSynchronize() only syncs the CURRENT device, so
                    # kernels launched inside another shard's device context
                    # (cold-chain fills, per-shard scoring) may still be in
                    # flight when a later step reads their output via peer
                    # access. GB_MULTIGPU_SYNC_DEBUG=1 fences EVERY run
                    # device at each unit boundary: drift gone under the
                    # knob = cross-device stream race confirmed.
                    if os.environ.get("GB_MULTIGPU_SYNC_DEBUG", "0") == "1":
                        for _dev in (
                            getattr(model.analysis_container_arr, "gpus", None)
                            or []
                        ):
                            with self.xp.cuda.Device(int(_dev)):
                                self.xp.cuda.runtime.deviceSynchronize()
                    self.xp.cuda.runtime.deviceSynchronize()
                self.mempool.free_all_blocks()

        # Per-propose acceptance summary (rj = counters[0], in-model =
        # counters[1]; cold = temp index 0) -- the metric the in-model A/Bs
        # and flip-fraction tuning were blocked on.
        try:
            def _sum(a):
                """Host ``int`` sum of a counter array."""
                return int(_to_numpy(a).sum())
            rj_p, rj_a = _sum(prop_counts[0]), _sum(acc_counts[0])
            im_p, im_a = _sum(prop_counts[1]), _sum(acc_counts[1])
            rj_pc, rj_ac = _sum(prop_counts[0][0]), _sum(acc_counts[0][0])
            im_pc, im_ac = _sum(prop_counts[1][0]), _sum(acc_counts[1][0])
            logger.info(
                "[GB_ACCEPT %s] rj cold %d/%d (%.4f) all %d/%d (%.4f) | "
                "in-model cold %d/%d (%.4f) all %d/%d (%.4f)",
                self.name, rj_ac, rj_pc, rj_ac / max(rj_pc, 1),
                rj_a, rj_p, rj_a / max(rj_p, 1),
                im_ac, im_pc, im_ac / max(im_pc, 1),
                im_a, im_p, im_a / max(im_p, 1))
            kc = getattr(self, "_im_kind_counts", None)
            if kc:
                parts = "; ".join(
                    f"{k}: cold {r[3]}/{r[2]} ({r[3] / max(r[2], 1):.4f}) "
                    f"all {r[1]}/{r[0]} ({r[1] / max(r[0], 1):.4f})"
                    for k, r in sorted(kc.items()))
                logger.info("[GB_ACCEPT %s] in-model by proposal type -- %s "
                            "(jump_factor=%.4g)", self.name, parts,
                            self.jump_factor)
                self._im_kind_counts = {}
            self._report_axis_acceptance()
            self._report_obs_motion()
            # GB_JUMP_TRACE: emitted next to [GB_ACCEPT] so the rate and the
            # displacement that produced it are read together.
            self._jump_trace_report()
            self._infomat_warned = False        # re-arm the route indicator
            # Denominator split (user request 2026-08-14): the headline is
            # MH acceptance among VIABLE births -- rows the sampler
            # actually compared -- with the auto-reject classes broken
            # out. With the live cap gate on, "capped" should read ~0.
            sp = getattr(self, "_rj_split", None)
            if sp:
                v, vc = sp.get("viable", 0), sp.get("viable_cold", 0)
                ba, bac = sp.get("birth_acc", 0), sp.get("birth_acc_cold", 0)
                logger.info(
                    "[GB_ACCEPT rj-split %s] births %d: viable %d "
                    "(acc %d = %.4f; cold %d/%d = %.4f) | gated: prior %d "
                    "oob %d capped %d | scored-dropped: snr %d kernel %d | "
                    "deaths %d (acc %d)",
                    self.name, sp.get("births", 0), v,
                    ba, ba / max(v, 1), bac, vc, bac / max(vc, 1),
                    sp.get("prior", 0), sp.get("oob", 0),
                    sp.get("capped", 0), sp.get("snr", 0),
                    sp.get("kernel", 0), sp.get("deaths", 0),
                    sp.get("death_acc", 0))
                _sn = float(sp.get("stale_n", 0.0))
                if _sn > 0:
                    # Geometric-mean detected/F-stat SNR ratio of the scored
                    # births plus the tails; see the accumulation site.
                    logger.info(
                        "[GB_BIRTH_STALE %s] scored births %d: detected/"
                        "optimal SNR of the drawn template, geo-mean %.3f; "
                        "ratio < 0.5 (peak gone from the residual): %.1f%%; "
                        "> 1.5: %.1f%%",
                        self.name, int(_sn),
                        float(np.exp(sp.get("stale_lnr_sum", 0.0) / _sn)),
                        100.0 * sp.get("stale_lo", 0.0) / _sn,
                        100.0 * sp.get("stale_hi", 0.0) / _sn)
                if getattr(self, "fanout_active", False):
                    # multi-rank: the census dies here, before gb_finish can
                    # ship it, so keep a host copy for that command's reply
                    self._rj_split_last = dict(sp)
                # warm-start self refit: credit this census to the container
                # this propose drew from ([GB_WARM_SELF <move>] line)
                self._warm_self_note(sp)
                # GB parallel residual search ([GB_PARA_SEARCH <move>] line)
                self._para_search_note(sp)
                self._rj_split = None
            # ---- GB_CAP_DIAG report (read-only) --------------------------
            # THE DECISIVE LINE. into_at_cap > 0 => the birth gate leaked
            # and births ARE the route; == 0 => births are exonerated and
            # the seam doubles arrive some other way. same_flat_repeat > 0
            # => two births into one (temp, walker, cell) inside a single
            # scored batch, which serial-within-band + the residue stride
            # is supposed to make impossible.
            _cd = getattr(self, "_cap_diag_acc", None)
            if _cd:
                logger.info(
                    "[GB_CAP_DIAG %s] accepted births %d over %d scored "
                    "batches: INTO AN AT-CAP CELL %d (%.4f%%), same-cell "
                    "repeats within a batch %d || COLD: births %d, "
                    "into-at-cap %d, same-cell repeats %d",
                    self.name, _cd.get("births", 0), _cd.get("rounds", 0),
                    _cd.get("into_at_cap", 0),
                    100.0 * _cd.get("into_at_cap", 0)
                    / max(_cd.get("births", 0), 1),
                    _cd.get("same_flat_repeat", 0),
                    _cd.get("cold_births", 0),
                    _cd.get("cold_into_at_cap", 0),
                    _cd.get("cold_same_flat_repeat", 0),
                )
                self._cap_diag_acc = None
                self._diag_gate = None
            # rj_replace's own swap census (populated only by
            # _run_replace_step; no-op for every other move).
            self._replace_census_report()
            # The high-f band shutoff tick USED TO SIT HERE and must not
            # come back (defect 2026-08-28, dead since 02324b2b introduced
            # it on 08-15). Two independent reasons:
            #
            #  1. SCOPE. It read ``new_state`` -- a local of ``propose``,
            #     never a name in ``run_proposal``'s scope, whose state
            #     parameter is plain ``state``. Every propose raised
            #     NameError into the guard below, which swallowed it in
            #     silence, so the valve never ran once in a 57-iteration
            #     production run while 640 of 1232 bands sat barren
            #     against a 5-iteration clock.
            #  2. STALENESS. Even spelled correctly it would read the
            #     WRONG occupancy: this propose's births and deaths live
            #     in ``band_sorter`` until ``_write_back_state`` repacks
            #     them into the branch, and that runs after
            #     ``run_proposal`` RETURNS. Occupancy read here is the
            #     PRE-propose value, so a band could be shut off on the
            #     very iteration it caught its first source -- and the
            #     enforcement is a full RJ freeze, so that source would
            #     then be trapped until revival. That is exactly the
            #     trapped-source hazard the ZERO-ONLY ruling exists to
            #     prevent.
            #
            # The tick now lives in ``propose``, immediately after
            # ``_write_back_state``. See _update_band_shutoff.
        except Exception:  # diagnostics must never kill a propose
            # ...but they must never be SILENT either. A bare ``pass``
            # here is what hid the band-shutoff NameError for a whole
            # run: the only evidence the valve could ever produce was a
            # log line it could not reach. Warn ONCE per move (exc_info
            # so the traceback names the offending line) and stay out of
            # the way after that.
            if not getattr(self, "_diag_tail_warned", False):
                self._diag_tail_warned = True
                logger.warning(
                    "%s: propose diagnostics tail raised; acceptance / "
                    "census reporting may be incomplete for this move "
                    "(reported once per move)", self.name, exc_info=True)
        # Per-propose F-stat peak census: how many birth draws each peak
        # received (settings lever: if peaks are drawn many times with no
        # acceptance, futility-based retirement / flip fraction can shrink
        # rj_step without losing coverage).
        try:
            census = self._stacked_for_census()
            if census is not None:
                c = census.pop_draw_counts()
                tot = int(c.sum())
                if tot:
                    logger.info(
                        "[FSTAT_PEAKS %s] %d draws over %d/%d peaks; "
                        "per-peak mean %.1f median %d max %d (peak #%d); "
                        "never-drawn %d",
                        self.name, tot, int((c > 0).sum()), len(c),
                        tot / max(len(c), 1), int(np.median(c)),
                        int(c.max()), int(c.argmax()), int((c == 0).sum()))
        except Exception:
            pass

        return ll_change_log, prop_counts, acc_counts

    def _stacked_for_census(self):
        """Find the StackedFStatProposal4D inside the rj birth container.

        Cached per install (``_install`` resets it); returns None when the
        births come from the prior (no census surface). Searches the
        ``rj_proposal_distribution`` (or its entry for this branch) up to depth
        5 through ``priors_in`` / ``priors`` / ``components`` / ``base`` /
        ``dist`` / ``distribution`` for an object with ``pop_draw_counts``.
        Feeds the ``[FSTAT_PEAKS]`` census at the end of :meth:`run_proposal`.

        Returns:
            object or None: The first object found with ``pop_draw_counts``.
        """
        obj = getattr(self, "_stacked_census_obj", "unset")
        if obj != "unset":
            return obj
        found = None
        seen = set()

        def walk(o, depth=0):
            """Depth-first search for the census surface (sets ``found``)."""
            nonlocal found
            if o is None or depth > 5 or id(o) in seen or found is not None:
                return
            seen.add(id(o))
            if hasattr(o, "pop_draw_counts"):
                found = o
                return
            for a in ("priors_in", "priors", "components", "base", "dist",
                      "distribution"):
                v = getattr(o, a, None)
                if isinstance(v, dict):
                    for vv in v.values():
                        walk(vv, depth + 1)
                elif isinstance(v, (list, tuple)):
                    for vv in v:
                        walk(vv[-1] if isinstance(vv, tuple) else vv,
                             depth + 1)
                elif v is not None:
                    walk(v, depth + 1)

        cont = self.rj_proposal_distribution
        if isinstance(cont, dict):
            cont = cont.get(self.branch_name)
        walk(cont)
        self._stacked_census_obj = found
        return found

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

    def _cell_ll_state_init(self, scheduler, band_temps=None):
        """Per-unit state for buffer before/after cell ll crediting.

        Cell-ll crediting (``GB_CELL_LL_CREDIT``, default on; unset in v9)
        credits each slot's realized slab lnL change into ``ll_change_log``
        when the slot switches out (:meth:`_cell_ll_finalize`).

        Args:
            scheduler (BandScheduler): Supplies ``xp``, ``n_slots`` and
                ``slot_specials`` (dtype of the label column).
            band_temps (xp.ndarray, optional): Per-band ladder, kept for the
                temperature-scaled tolerance at finalize.

        Returns:
            dict: Per-slot baselines (``ll0``, ``led0``, ``rep0``, ``rj0``, ``spec``,
            ``open``) plus report accumulators.
        """
        xp = scheduler.xp
        n = scheduler.n_slots
        spec = scheduler.slot_specials
        return {
            "ll0": xp.zeros(n),
            "led0": xp.zeros(n),
            "rep0": xp.zeros(n, dtype=int),
            # RJ-proposal baseline, for the COLD over-credit breakdown
            # below. Without it "did this cell receive birth proposals
            # during its stay" is unanswerable at finalize time.
            "rj0": xp.zeros(n, dtype=int),
            # sum(actual), sum(sampled), n -- COLD cells only, split by
            # whether the cell saw any RJ proposal during its stay.
            "cold": {"rj": [0.0, 0.0, 0], "norj": [0.0, 0.0, 0]},
            "spec": xp.zeros(n, dtype=spec.dtype),
            "open": xp.zeros(n, dtype=bool),
            "band_temps": band_temps,
            "n_done": 0,
            "sum_abs_mm": 0.0,
            "max_mm": 0.0,
            "max_excess": 0.0,
            "worst": None,
        }

    def _cell_ll_open(self, st, buffer_obj, slots, specials,
                      ll_change_log, prop_counts):
        """Snapshot slab ll + ledger/repeat baselines for freshly filled slots.

        Args:
            st (dict): The :meth:`_cell_ll_state_init` state (edited in place).
            buffer_obj (SubBandBuffer): Supplies the source-only ``band_likelihoods``.
            slots (xp.ndarray): Freshly filled slots; no-op when empty.
            specials (xp.ndarray): Their packed cell labels.
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)`` ledger.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)`` counts.
        """
        if len(slots) == 0:
            return
        lls = buffer_obj.band_likelihoods(source_only=True)
        t_i, w_i, b_i = unpack_special_index(specials, self.nwalkers)
        st["ll0"][slots] = lls[slots]
        st["led0"][slots] = ll_change_log[t_i, w_i, b_i]
        st["rep0"][slots] = prop_counts[1][t_i, w_i, b_i]
        st["rj0"][slots] = prop_counts[0][t_i, w_i, b_i]
        st["spec"][slots] = specials
        st["open"][slots] = True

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

    def _cell_ll_finalize(self, st, buffer_obj, slots, ll_change_log,
                          prop_counts):
        """Credit switched-out cells with the realized slab ll difference.

        The smallest running unit (2026-08-12 user design): a cell's stay in
        the buffer is fill -> ll -> rj -> in-model repeats -> ll. The
        before/after slab difference replaces the cell's ACCUMULATED sampled
        lls in ``ll_change_log``, so the ledger tracks the residual the
        buffer actually holds; the sampled-vs-realized difference is checked
        per in-model repeat right here (and only here).

        Knobs: ``GB_CELL_LL_REP_TOL`` (per-repeat tolerance, default 0.05) and
        ``GB_CELL_LL_TEMP_SCALED`` (default 1: allowance ``tol / beta``); both
        unset in v9.

        Args:
            st (dict): The :meth:`_cell_ll_state_init` state (edited in place).
            buffer_obj (SubBandBuffer): Supplies the source-only ``band_likelihoods``.
            slots (xp.ndarray): Slots switching out; no-op when empty.
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)`` ledger,
                overwritten in place for the credited cells.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)`` counts.
        """
        if len(slots) == 0:
            return
        xp = get_array_module(st["ll0"])
        lls = buffer_obj.band_likelihoods(source_only=True)
        spec = st["spec"][slots]
        t_i, w_i, b_i = unpack_special_index(spec, self.nwalkers)
        actual = lls[slots] - st["ll0"][slots]
        sampled = ll_change_log[t_i, w_i, b_i] - st["led0"][slots]
        nrep = prop_counts[1][t_i, w_i, b_i] - st["rep0"][slots]
        mm = actual - sampled
        ll_change_log[t_i, w_i, b_i] = st["led0"][slots] + actual
        rate = xp.abs(mm) / xp.maximum(nrep, 1)
        # Temperature-scaled allowance (the tiered-accuracy ruling): hot
        # rungs sample displacements where the sig-het error is ALLOWED to
        # grow -- the trust region is the hard gate out there -- so holding
        # every rung to the cold-chain floor buries real cold offenders in
        # hot-rung noise (a 124.5 at temp 23 is expected; the same number
        # at temp 0 is a bug). allowed ~ tol/beta; beta=1 keeps the floor.
        # GB_CELL_LL_TEMP_SCALED=0 restores the uniform floor.
        tol = float(os.environ.get("GB_CELL_LL_REP_TOL", "0.05"))
        bt = st.get("band_temps")
        if (bt is not None
                and os.environ.get("GB_CELL_LL_TEMP_SCALED", "1") == "1"):
            beta = xp.clip(
                xp.asarray(bt)[b_i, t_i].astype(float), 1e-8, 1.0)
            allowed = tol * xp.maximum(1.0, 1.0 / beta)
        else:
            allowed = xp.full(rate.shape, tol)
        excess = rate / allowed
        k = int(excess.argmax())
        e_k = float(excess[k])
        if e_k > st["max_excess"]:
            st["max_excess"] = e_k
            st["worst"] = (
                int(t_i[k]), int(w_i[k]), int(b_i[k]), int(nrep[k]),
                float(mm[k]), float(rate[k]), float(allowed[k]),
            )
        # ---- COLD OVER-CREDIT BREAKDOWN (6mo v9 job 662) -------------
        # The ledger claims ~1600 lnL more gain than the residual shows,
        # per propose, in rj_warm_search; the error is DIFFUSE (~0.067
        # lnL per credited cell, scaling with cells credited) and does
        # NOT correlate with accepted vertical swaps. The discriminating
        # question is whether it lives in cells that received BIRTH
        # PROPOSALS during their stay -- rj_warm_search >> rj_fstat >>
        # in_model matches that shape -- so split the cold cells on it
        # and report sum(actual) vs sum(sampled) for each side. Cheap:
        # two masked sums per finalize, cold rows only.
        try:
            _cold = _to_numpy(t_i) == 0
            if _cold.any():
                _nrj = _to_numpy(
                    prop_counts[0][t_i, w_i, b_i]) - _to_numpy(st["rj0"][slots])
                _ac, _sa = _to_numpy(actual), _to_numpy(sampled)
                for _key, _m in (("rj", _cold & (_nrj > 0)),
                                 ("norj", _cold & (_nrj <= 0))):
                    if _m.any():
                        _c = st["cold"][_key]
                        _c[0] += float(_ac[_m].sum())
                        _c[1] += float(_sa[_m].sum())
                        _c[2] += int(_m.sum())
        except Exception:          # diagnostic only, never fatal
            pass
        st["max_mm"] = max(st["max_mm"], float(xp.abs(mm).max()))
        st["sum_abs_mm"] += float(xp.abs(mm).sum())
        st["n_done"] += int(len(slots))
        st["open"][slots] = False

    def _cell_ll_report(self, st):
        """One line per unit: sampled-vs-realized stats over finished cells.

        Emits ``[GB_CELL_LL <move>]`` (plus the COLD saw-RJ / no-RJ breakdown and
        a warning when the worst per-repeat rate exceeds its allowance).

        Args:
            st (dict): The unit's :meth:`_cell_ll_state_init` state.
        """
        if st["n_done"] == 0 or st["worst"] is None:
            return
        t_i, w_i, b_i, nrep, mm, rate, allowed = st["worst"]
        logger.info(
            f"[GB_CELL_LL {self.name}] unit: {st['n_done']} cells credited"
            f" from the buffer before/after ll; |sampled-actual| mean"
            f" {st['sum_abs_mm'] / st['n_done']:.3e} max {st['max_mm']:.3e};"
            f" worst per-repeat {rate:.3e}/rep vs allowance {allowed:.3e}"
            f" (temp {t_i}, walker {w_i}, band {b_i}, {nrep} reps,"
            f" diff {mm:.3e})."
        )
        # The cold split. ``credited - realized`` POSITIVE means the
        # ledger claimed more gain than the residual delivered, which is
        # the job-662 signature; per-cell is the number to compare
        # across moves (rj_warm_search measured ~0.067 lnL/cell against
        # in_model's ~0.0001).
        _cold = st.get("cold")
        if _cold:
            _parts = []
            for _k, _lab in (("rj", "saw-RJ"), ("norj", "no-RJ")):
                _a, _s, _n = _cold[_k]
                if _n:
                    _parts.append(
                        f"{_lab} n={_n} realized {_a:+.1f} credited {_s:+.1f}"
                        f" over-credit {(_s - _a):+.1f} ({(_s - _a) / _n:+.4f}"
                        f"/cell)")
            if _parts:
                logger.info(
                    f"[GB_CELL_LL {self.name}] COLD breakdown -- "
                    + "; ".join(_parts))
        if rate > allowed:
            logger.warning(
                f"[GB_CELL_LL {self.name}] per-repeat sampled-vs-actual diff"
                f" {rate:.3e} exceeds its temperature-scaled allowance"
                f" {allowed:.3e} (temp {t_i}, walker {w_i}, band {b_i},"
                f" {nrep} repeats): the sampled lls and the realized buffer"
                " residual disagree beyond the expected floor for this rung."
            )

    def _run_band_unit(self, model, band_sorter, subset, band_temps,
                       ll_change_log, prop_counts, acc_counts):
        """Drive one parity unit's cells through the sub-band buffer.

        Builds the unit's :class:`BandScheduler` (shut pairs removed by
        :meth:`_staged_specials`; the at-cap birth reserve is left out of the
        finish budget under the live-cap pick), binds a shared buffer
        (:meth:`_cached_get_buffer`), opens the cell-ll brackets, applies the
        group / per-walker shut masks to the pick eligibility, and then runs
        one of three schedules:

        - DIRECT batch (RJ moves, ``GB_RJ_GROUPED_INMODEL=1`` and
          ``GB_RJ_DIRECT_BATCH=1``, the code default): rigid cell batches, RJ
          rounds until exhausted, then one in-model phase over the pooled
          survivors (with the convergence refill loop when armed).
        - GROUPED (RJ moves, ``GB_RJ_DIRECT_BATCH=0``, the v9 setting): RJ rounds
          accumulate survivors into a pending pool whose cells are frozen,
          flushed through :meth:`_run_in_model_repeats` per provenance class
          (:func:`_grouped_flush_classes`, level-1 convergence per class).
        - PER-ROUND (pure in-model moves, or ``GB_RJ_GROUPED_INMODEL`` set to 0): each
          pick round runs its RJ step (if any) then the in-model repeats.

        RJ steps go to ``_run_rj_step`` (or ``_run_replace_step`` for
        ``rj_replace``). Other knobs read here: ``GB_RJ_LIVE_CAP_PICK``,
        ``GB_FSTAT_NM_MULTIDEV`` (per-unit lane build, only with >1 GPU per
        rank), ``GB_UNIT_POOL_LOG_EVERY`` (default 25), ``GB_CELL_LL_CREDIT``,
        ``GB_MEMPOOL_FREE_EACH_ROUND``, ``GB_RJ_INMODEL_CHUNK``.

        Args:
            model (eryn.model.Model): Carries the parent ACA.
            band_sorter (BandSorter): The propose's main sorter.
            subset (BandSorter): This unit's subset of ``band_sorter``.
            band_temps (xp.ndarray): Per-band temperature ladder.
            ll_change_log (xp.ndarray): ``(ntemps, nwalkers, num_bands)``, updated
                in place.
            prop_counts (xp.ndarray): ``(2, ntemps, nwalkers, num_bands)``, updated
                in place.
            acc_counts (xp.ndarray): Same shape, updated in place.
        """
        tm = getattr(self, "_prop_timer", None)
        _sched_specials = subset.special_band_inds
        _cap_m = getattr(self, "_rj_at_cap_mask", None)
        if (
            _cap_m is not None
            and self.is_rj_prop
            and not self.rj_removal_only
            and not self.rj_replace
            and os.environ.get("GB_RJ_LIVE_CAP_PICK", "1") == "1"
        ):
            # Countable-row scheduler init (cap-transition invariant,
            # user design 2026-08-14): the finish budget counts alive rows
            # plus dead rows of cells BELOW cap at unit open. At-cap
            # cells' staged birth reserve is excluded here and
            # promoted/demoted by BandScheduler.add_counts at live cap
            # transitions (see _run_rj_step), so every cell finishes —
            # and retires — exactly when its live-pickable work is done.
            # Every staged cell keeps >= 1 countable row (at-cap cells
            # hold >= cap alive rows), so the cell set is unchanged.
            _countable = subset.inds | ~_cap_m[subset.inds_main_band_sorter]
            _sched_specials = subset.special_band_inds[_countable]
        _sched_specials = self._staged_specials(
            _sched_specials, band_sorter.nwalkers)
        scheduler = BandScheduler(
            _sched_specials, self.num_band_preload_total, xp=self.xp,
            cell_order=getattr(self, "temper_cell_order", "count"),
            nwalkers=self.nwalkers,
        )
        with _tspan(tm, "buffer_build"):
            buffer_obj = self._cached_get_buffer(
                subset, model.analysis_container_arr,
                scheduler.slot_specials.copy(), **self._bare_slab_kwargs(),
            )
        if tm is not None:
            tm.count("cells", int(scheduler.n_cells))
        # F-stat distance-center HOIST (2026-08-14; job-187 sync autopsy:
        # the per-round center chain cost 735 s/propose = half the rj
        # black box). Computed once per unit over the unit's COUNTABLE
        # rows (2026-08-15: alive + below-cap dead; the at-cap birth
        # reserve is left to the lookup's inline fallback — see
        # _precompute_fstat_centers) and looked up per round;
        # GB_RJ_FSTAT_CTR_HOIST=0 restores the per-round computation.
        # Reset unconditionally so a unit that skips the precompute can
        # never see a previous unit's cache.
        #
        # SUPERSEDED BY DEFAULT (GB_FSTAT_CTR_MODE=epoch, user ruling
        # 2026-08-15): with a live epoch center table the unit precompute is
        # skipped entirely -- rows look the centers up by f0 from the table
        # built once at fit time (_fstat_ctr_table_lookup). This branch is
        # the "unit" escape hatch (and the automatic fallback for a move
        # with no table).
        self._fstat_ctr = None
        # Per-unit F-stat NM lane adapter (2026-08-27 GPU-imbalance fix):
        # arm the all-device fan-out for this unit's reference walker.
        # Reset unconditionally (same discipline as _fstat_ctr); rebuilt
        # per unit because the parent residual changes at unit boundaries
        # and the adapter snapshots the reference walker's rows.
        # GB_FSTAT_NM_MULTIDEV=0 keeps the pinned single-device route;
        # =check adds the pinned shadow compare (on-cluster parity gate).
        self._fstat_nm_lanes = None
        _nm_mode = os.environ.get("GB_FSTAT_NM_MULTIDEV", "1").strip().lower()
        _wref = getattr(self, "_fstat_walker_ref", None)
        if (
            _nm_mode != "0"
            and _wref is not None
            and self.backend.uses_cupy
            and getattr(model.analysis_container_arr, "gpus", None)
            and len(model.analysis_container_arr.gpus) > 1
        ):
            try:
                _comp, _mname = self._fstat_comp_method()
                # fstat_nm_lane_build: the per-unit adapter copies the
                # reference walker's residual + inverse-PSD rows onto EVERY
                # run device (host-routed, forced D2H then H2D). It runs
                # once per parity unit, immediately BEFORE the
                # rj_fstat_centers span, and had no span of its own inside
                # run_proposal. Cheap to name, and it is the setup half of
                # the multi-device scorer whose per-call half
                # (fstat_nm_lanes) is the thing being decomposed.
                with _tspan(tm, "fstat_nm_lane_build"):
                    _call = _RoutedBandEngine.make_fstat_nm_lanes(
                        _comp, _mname, model.analysis_container_arr,
                        int(_wref), check=(_nm_mode == "check"),
                        timer=tm, convert_to_ra_dec=False)
                if _call is not None:
                    self._fstat_nm_lanes = (int(_wref), _call)
            except Exception:
                logger.exception(
                    "[fstat-NM] lane adapter build failed; keeping the "
                    "pinned single-device route for this unit.")
        if self._fstat_ctr_hoist_wanted():
            # Runs when no epoch table is live (historical unit mode) AND
            # when per-row mode will bypass a live table (2026-08-27:
            # without this the per-row path recomputed identical centers
            # every pick round -- 726 s/row measured on job 349).
            with _tspan(tm, "rj_fstat_centers"):
                self._fstat_ctr = self._precompute_fstat_centers(
                    model, band_sorter, subset
                )
        # Intra-propose memory telemetry: a grouped-RJ propose can run for
        # hours across many units with no lifecycle line until exit, which
        # left the 2026-08-13 OOM (pool 11->40 GB inside one propose)
        # unattributable. Device-wide numbers too: the pool only sees the
        # CURRENT device's cupy arrays -- the 96 GB H100 that OOM'd held
        # ~50 GB the pool stats never showed (other device's pool, raw
        # C++/CUDA allocations). GB_UNIT_POOL_LOG_EVERY=0 disables.
        if self.backend.uses_cupy:
            n_units = self._unit_open_count = getattr(
                self, "_unit_open_count", 0) + 1
            _every = int(os.environ.get("GB_UNIT_POOL_LOG_EVERY", "25"))
            if _every > 0 and n_units % _every == 0:
                logger.info(
                    "%s: unit %d open (%d cells): GPU pool used "
                    "%.2f / total %.2f GB; %s", self.name, n_units,
                    int(scheduler.n_cells),
                    self.mempool.used_bytes() / 1e9,
                    self.mempool.total_bytes() / 1e9,
                    self._device_mem_summary())
        self._debug_log_band_null(buffer_obj)

        # Buffer before/after cell ll crediting (2026-08-12 user design):
        # a cell's stay in a buffer slot is the smallest running unit --
        # fill -> ll -> rj -> in-model repeats -> ll -> diff at switch-out.
        # The diff replaces the cell's accumulated sampled lls in
        # ll_change_log (see _cell_ll_finalize). GB_CELL_LL_CREDIT=0
        # restores the pure sampled-ll ledger.
        cell_ll_state = None
        if os.environ.get("GB_CELL_LL_CREDIT", "1") == "1":
            cell_ll_state = self._cell_ll_state_init(
                scheduler, band_temps=band_temps)
            _slots0 = scheduler.xp.arange(scheduler.n_slots)[
                scheduler.slot_active
            ]
            with _tspan(tm, "cell_ll"):
                self._cell_ll_open(
                    cell_ll_state, buffer_obj, _slots0,
                    scheduler.slot_specials[_slots0],
                    ll_change_log, prop_counts,
                )

        # Pick eligibility lives on the MAIN sorter: only sources inside this
        # unit's subset are candidates (for in-model moves the subset already
        # applied ``inds``; for RJ it includes the freshly-drawn dead ones).
        eligible = self.xp.zeros(band_sorter.num_sources, dtype=bool)
        eligible[subset.inds_main_band_sorter] = True
        if getattr(self, "_reseed_firing", False):
            # reseed+replace combined proposal (v9): the hottest rung is owned
            # by the grandfathered reseed, so the replace sweep must not pick
            # (and thus overwrite) its sources. Drop the top temperature from
            # eligibility -- replace runs on temps < hottest only.
            eligible = eligible & (band_sorter.temp_inds != (self.ntemps - 1))
        # IN-MODEL GROUP SHUTOFF (user design 2026-09-24): a (walker, band)
        # sub-band whose cold-chain logL converged earlier in THIS proposal
        # group stops being sampled for the rest of it. Scoped to one
        # proposal and cleared at group entry -- distinct from the per-band
        # ``band_rj_shutoff`` and from the peer session's stage-scoped
        # per-walker valve. All three compose by OR, and this is the single
        # point where this one is applied.
        _grp = getattr(self, "_group_shutoff_wb", None)
        if _grp is not None:
            eligible = eligible & ~_grp[
                band_sorter.walker_inds, band_sorter.band_inds]
        # LEVEL-3 SHUT PAIRS RUN NOTHING (user ruling 2026-09-28,
        # superseding "skip the survivor windows if cheap"). A
        # (walker, band) whose cold-chain lnL has been converged for
        # ``conv_iter`` iterations runs NOTHING until the recipe step
        # releases it: no births, no deaths, no in-model repeats at any
        # rung, and no vertical swaps.
        #
        # ⚠ THIS IS THE CASCADE POINT, which is why it goes here and not
        # in each consumer. Everything per-(walker, band) downstream --
        # the level-1 newborn/survivor windows and their convergence
        # bookkeeping, the level-2 group-rule passes, the cell-ll
        # brackets, the sig-het reference builds and refits, the
        # information-matrix / Cholesky / eigen tables, the cold-band
        # lnL observe -- operates on PICKED ROWS. A pair that is never
        # picked spends no GPU time in any of them.
        #
        # ⚠ NOT GATED ON ``is_rj_prop``. The RJ subset applies this same
        # valve separately (see the _shut_w block in the subset build),
        # and the pure in-model moves log "valve requested but NOT live
        # (is_rj_prop=False)" -- that is about the RJ STEP, not about
        # the pick mask. Those two moves are ~47% of the iteration, so
        # gating the mask on is_rj_prop would leave most of the saving
        # on the table.
        #
        # Measured on job 662: 1680 of 1904 occupied pairs (88%) shut.
        _shut3 = getattr(self, "_rj_band_shutoff_w", None)
        if (_shut3 is not None and getattr(self, "search_mode", False)
                and bool(np.asarray(_to_numpy(_shut3)).any())):
            _xp3 = get_array_module(band_sorter.band_inds)
            eligible = eligible & ~_xp3.asarray(_shut3)[
                band_sorter.walker_inds, band_sorter.band_inds]
        # Unit-scoped eligibility, consumed by _run_rj_step's cap-transition
        # budget adjustment (counting a freed/re-capped cell's UNPICKED
        # staged birth rows requires knowing which main-sorter rows belong
        # to this unit).
        self._unit_eligible = eligible
        # Replace-move cap census (see _replace_cap_state): built lazily at
        # the unit's first replace round from the sorter's unit-open freqs
        # (exact there), then maintained on accepted swaps via the
        # covering-set transition scatter -- reset here so no census ever
        # outlives its unit.
        self._replace_cap_census = None

        def _advance_and_refill(frozen_specials=None):
            """Retire finished cells and refill their slots (with the cell-ll
            credit bracketing the switch-out). Returns the number of slots
            refilled. Cells named in ``frozen_specials`` (grouped RJ pool)
            are never retired: a pending source pins its cell's buffer slot
            until the in-model flush runs."""
            inds_fill, new_specials = scheduler.advance(
                frozen_specials=frozen_specials
            )
            if len(inds_fill):
                # Switch-out: credit the outgoing cells from their slab
                # before/after ll BEFORE the refill overwrites the slots.
                if cell_ll_state is not None:
                    with _tspan(tm, "cell_ll"):
                        self._cell_ll_finalize(
                            cell_ll_state, buffer_obj, inds_fill,
                            ll_change_log, prop_counts,
                        )
                with _tspan(tm, "buffer_build"):
                    subset.get_buffer(
                        model.analysis_container_arr, new_specials,
                        inds_fill=inds_fill, buffer_obj=buffer_obj,
                        timer=tm, **self._bare_slab_kwargs(),
                    )
                self._debug_log_band_null(buffer_obj)
                if cell_ll_state is not None:
                    with _tspan(tm, "cell_ll"):
                        self._cell_ll_open(
                            cell_ll_state, buffer_obj, inds_fill,
                            new_specials, ll_change_log, prop_counts,
                        )
            return int(len(inds_fill))

        def _free_mempool_each_round():
            """Free the cupy pool after a pick round (``GB_MEMPOOL_FREE_EACH_ROUND=1`` only)."""
            # GPU efficiency (parallel-resources plan P1): freeing the WHOLE
            # CuPy pool every pick round forces cudaFree/cudaMalloc churn
            # for every allocation in the next round, so it is now OPT-IN —
            # set GB_MEMPOOL_FREE_EACH_ROUND=1 only when a run is genuinely
            # memory-bound (the per-unit/per-proposal frees remain). The
            # mempool_free stage time quantifies the cost either way.
            if os.environ.get("GB_MEMPOOL_FREE_EACH_ROUND", "0") == "1":
                with _tspan(tm, "mempool_free"):
                    self.mempool.free_all_blocks()

        # GROUPED RJ -> in-model scheduling (2026-08-13 user design,
        # GB_RJ_GROUPED_INMODEL=0 restores the per-round interleave): RJ
        # rounds (one proposal per cell per round, exactly as before) run
        # back-to-back, ACCUMULATING every source that ends the round alive
        # (accepted birth, or survived/skipped death) into a pending pool —
        # its cell is then FROZEN so the pool never holds two same-cell
        # sources. When no unfrozen cell has candidates left, the scheduler
        # first STAGES NEW CELLS into every non-frozen finished slot and the
        # RJ sweep continues (full-width flush rule, 2026-08-14): the pool
        # keeps growing across staging cohorts until nothing more can load,
        # and only then does ONE in-model block — as close to buffer-width
        # as the unit's survivor count allows — evolve the whole pool
        # together; the pool clears, and the
        # sweep continues over the remaining sources. Same proposals, same
        # statistics — the in-model repeat loop just always runs at full
        # batch width instead of on each round's (often tiny) survivor set.
        # At-cap cells: dead slots were excluded from ``eligible`` up front
        # (no birth RJ at all); alive slots still get death proposals but
        # NEVER pool/freeze (user rule 2026-08-13) — only below-cap cells
        # add sources via RJ and then freeze them for the polish flush.
        grouped = (
            self.is_rj_prop
            and os.environ.get("GB_RJ_GROUPED_INMODEL", "1") == "1"
        )
        # The per-round interleave below has NO survivor pool and no
        # provenance split, so _converge_state_for is never consulted on
        # it: every row -- birth, accepted replace, survivor alike -- takes
        # the flat survivor budget. That is the intended legacy behaviour
        # (this path exists as the pre-pooling baseline), but combined with
        # an armed convergence knob it is the silent-no-op shape that has
        # bitten this run four times, so say so once.
        if (
            self.is_rj_prop
            and not grouped
            and getattr(self, "inmodel_converge", "off") != "off"
            and _converge_stage_allows(self)
            and not getattr(self, "_converge_ungrouped_warned", False)
        ):
            self._converge_ungrouped_warned = True
            logger.warning(
                "[GB_IMCONV %s] %s_INMODEL_CONVERGE is armed but "
                "GB_RJ_GROUPED_INMODEL=0 -- the per-round interleave has no "
                "survivor pool and no provenance split, so it runs a FIXED "
                "%d repeats for EVERY row: births, accepted replaces and "
                "survivors alike. Nothing runs to convergence on this path. "
                "Set GB_RJ_GROUPED_INMODEL=1 (the default) to get it.",
                self.name, str(self.branch_name).upper(),
                int(self.inmodel_repeats_survivor),
            )

        round_i = 0
        # DIRECT-BATCH RJ -> in-model (user design 2026-08-14,
        # GB_RJ_DIRECT_BATCH=0 restores the staged-scheduler path): the
        # dynamic scheduler (per-cell retirement, continuous refill, pool
        # freezing, finish budgets) is replaced by RIGID BATCHES — bind
        # the buffer to the next batch of cells, run RJ pick rounds until
        # they exhaust, pool the survivors, move on; when every batch has
        # finished its RJ, ONE in-model phase polishes all the unit's
        # survivors in capacity-width chunks. The fixed, repeating
        # fill -> rounds -> accept shape per batch is what CUDA graph
        # capture needs. Batch termination is simply "_pick_sources
        # returned None": live-cap-filtered rows never pick, a freed
        # cell's rows become pickable in later rounds of the SAME batch
        # (re-entry), and there is no budget bookkeeping to go stale —
        # TODO (user, 2026-08-14): SCRUTINIZE the never-freed tail — if a
        # cell stays at cap for the whole batch, its unvisited (invisible,
        # live-cap-filtered) birth rows are simply never picked and the
        # batch ends without them. That is the intended semantics (same
        # net effect as the old unit-open exclusion, minus the one-unit
        # wait for freed cells), but verify in production that (a) the
        # batch-end round census confirms those rows never leak into
        # picks, (b) cells freed in a LATER batch of the same unit do NOT
        # regain their rows (they were bound in the earlier batch — a
        # cross-batch re-entry gap the scheduler path did not have
        # either), and (c) the [GB_ACCEPT rj-split] "capped" class stays
        # ~0 so no at-cap birth reaches the kernel through this path.
        # no freeze, no advance, no deadlock surface. Survivor slot
        # indices are recomputed at in-model bind time (RJ-time slots are
        # stale after rebinds); ONE pooled survivor per cell (host-side
        # dedup) replaces the freeze as the serial-within-band guarantee.
        direct = grouped and os.environ.get("GB_RJ_DIRECT_BATCH", "1") == "1"
        if direct:
            xp = self.xp

            class _BatchView:
                """Scheduler stand-in: the batch IS the active set.

                No retirement / refill / freezing / finish budgets —
                ``add_counts`` (the live-cap transition budget) is a no-op
                because nothing retires by budget here; cap re-entry works
                through the live pick filter alone.

                The in-model blocks get one too. The buffer is bound to the
                block's own cells then, and the unit's scheduler, which still
                names the cells of the first batch, would send the vertical
                swaps to the slots of other cells.
                """

                def __init__(self, specials):
                    self.active_slot_specials = self.slot_specials = specials
                    self.slot_active = xp.ones(specials.shape, dtype=bool)

                def knows(self, specials):
                    """No cell waits for its turn: births and deaths are done."""
                    return xp.zeros(specials.shape, dtype=bool)

                def add_counts(self, specials, deltas):
                    """No-op (no finish budgets on the direct path)."""
                    return

            pending = []
            _pooled_host = set()
            # FROZEN CELLS, as a device array for the pick gate.
            #
            # ⚠ WHY THIS EXISTS. ``_pooled_host`` alone dedups the POOL, and
            # it does so AFTER ``_run_rj_step`` has already proposed and
            # accepted. That is not the serial-within-band rule: nothing
            # stopped ``_pick_sources`` from picking a DIFFERENT dead slot
            # in a cell that had just birthed (``has_run_rj`` retires each
            # SOURCE, not each cell), so a second birth in the same cell was
            # proposed, accepted, written into the state -- and then dropped
            # by the pool dedup, so it was never polished. It sat at its
            # birth coordinates for the rest of the run.
            #
            # Measured on the job-621 checkpoint: 33 of 96 (rung, walker)
            # cells carried >1 leaf on the SINGLE injected source at
            # 19.66822 mHz, summing to 1.5-3.4x its true amplitude, with the
            # extra leaves at 0.76-0.99x each -- the unpolished signature.
            #
            # The staged-scheduler path (``blocked_specials=pending_specials``
            # at the other call site) always had this. The DIRECT-BATCH path
            # -- GB_RJ_DIRECT_BATCH=1, the code default (then the production
            # setting; the v9 launchers export 0) -- did not, so
            # the freeze was silently absent wherever it actually mattered.
            _pooled_dev = None
            all_cells = scheduler.cell_specials
            n_slots = int(scheduler.n_slots)
            n_cells_total = int(scheduler.n_cells)
            n_batches = max(1, -(-n_cells_total // max(n_slots, 1)))

            def _rebind(specials_new):
                """Finalize the outgoing binding's cell-ll credit, rebind
                THE buffer to the new cell set, open credit brackets."""
                nonlocal buffer_obj
                if cell_ll_state is not None:
                    _open_now = scheduler.xp.arange(scheduler.n_slots)[
                        cell_ll_state["open"]
                    ]
                    with _tspan(tm, "cell_ll"):
                        self._cell_ll_finalize(
                            cell_ll_state, buffer_obj, _open_now,
                            ll_change_log, prop_counts,
                        )
                with _tspan(tm, "buffer_build"):
                    buffer_obj = self._cached_get_buffer(
                        subset, model.analysis_container_arr,
                        specials_new.copy(), **self._bare_slab_kwargs(),
                    )
                if cell_ll_state is not None:
                    with _tspan(tm, "cell_ll"):
                        self._cell_ll_open(
                            cell_ll_state, buffer_obj,
                            xp.arange(int(len(specials_new))),
                            specials_new, ll_change_log, prop_counts,
                        )
                return buffer_obj

            for _b in range(n_batches):
                batch_specials = all_cells[_b * n_slots:(_b + 1) * n_slots]
                if _b > 0:
                    buffer_obj = _rebind(batch_specials)
                bview = _BatchView(batch_specials)
                while True:
                    with _tspan(tm, "pick"):
                        picked = self._pick_sources(
                            band_sorter, buffer_obj, bview, eligible,
                            blocked_specials=_pooled_dev,
                        )
                    if picked is None:
                        break
                    if tm is not None:
                        tm.count(
                            "picked_sources", int(len(picked["specials"])))
                    # Pick-time provenance for the per-class in-model
                    # budgets (user ruling 2026-08-15): a row DEAD here
                    # that is alive after the RJ step is an accepted birth
                    # ("newborn"); a row ALIVE here is a mature survivor.
                    # Captured on the CALLER's pre-flip-gate dict (the RJ
                    # step's own flip-fraction subset never re-aligns with
                    # it). Device-resident -- no host sync.
                    alive_at_pick = band_sorter.inds[picked["ids"]].copy()
                    rj_seq = self._debug_rj_select(buffer_obj, picked)
                    with _tspan(tm, "rj_step"):
                        if self.rj_replace:
                            self._run_replace_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts,
                                acc_counts, round_i, bview,
                            )
                        else:
                            self._run_rj_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts,
                                acc_counts, round_i, bview,
                            )
                    self._debug_plot_rj_pair(buffer_obj, rj_seq)
                    # Survivor pooling (then host-side one-per-cell dedup):
                    # ALIVE sources pool regardless of cap state —
                    # :meth:`_survivor_pool_mask` (user ruling 2026-08-26,
                    # reversing 2026-08-13's at-cap exclusion).
                    alive_now = self._survivor_pool_mask(
                        band_sorter.inds[picked["ids"]], picked
                    )
                    if bool(alive_now.any()):
                        held = {k: v[alive_now] for k, v in picked.items()}
                        # Provenance rides with the pooled rows: True =
                        # accepted birth (dead at pick), False = mature.
                        # Removal-only / replace steps never revive a dead
                        # row, so their pools are 100% mature here by
                        # construction.
                        # Swapped rows count as NEWBORN: same reasoning as
                        # the flag itself -- a replace installs new
                        # parameters, so the row needs a converged climb,
                        # not the mature budget. A REJECTED replace leaves
                        # the source where it was, so it stays mature.
                        _nb = ~alive_at_pick
                        _ra = getattr(self, "_last_replace_accept", None)
                        if _ra is not None:
                            _nb = _nb | _ra
                        held["newborn"] = _nb[alive_now]
                        _sp_h = np.asarray(_to_numpy(held["specials"]))
                        _keep = np.fromiter(
                            (s not in _pooled_host for s in _sp_h.tolist()),
                            dtype=bool, count=len(_sp_h),
                        )
                        if _keep.any():
                            _pooled_host.update(_sp_h[_keep].tolist())
                            # Refresh the pick gate. Rebuilt only when the
                            # set actually grows, so a round that pools
                            # nothing costs no transfer; the array is small
                            # (one entry per frozen cell) next to the
                            # per-round buffer work.
                            _pooled_dev = xp.asarray(
                                sorted(_pooled_host),
                                dtype=band_sorter.special_band_inds.dtype)
                            _km = xp.asarray(_keep)
                            pending.append(
                                {k: v[_km] for k, v in held.items()})
                    round_i += 1
                    _free_mempool_each_round()

            # IN-MODEL PHASE: every batch's RJ is done — polish ALL the
            # unit's survivors in capacity-width chunks (the full-width
            # rule holds by construction: only the final chunk can be
            # narrower, because fewer survivors remain).
            n_chunks = 0
            n_surv = 0
            _cls_census = {"newborn": 0, "mature": 0}
            _cls_reps = {
                "newborn": self.inmodel_repeats_newborn,
                "mature": self.inmodel_repeats_survivor,
            }
            if pending:
                merged = (
                    pending[0] if len(pending) == 1 else {
                        k: xp.concatenate([p[k] for p in pending])
                        for k in pending[0]
                    }
                )
                n_surv = int(len(merged["specials"]))
                # In-model chunk width cap (2026-08-14, job-194 forensics):
                # a progressive leaf-cap rise (1 -> 2) unlocked the removal
                # move's first big survivor pool and the single 7,532-source
                # in-model block that followed built a sig-het in-model
                # reference large enough to push a 96 GB device to ~84%
                # (the sig-het stash is single-device) -- the restart-era
                # OOM signature. Healthy history is blocks <= ~2,300
                # sources; cap the chunk width independently of the buffer
                # capacity so reference size stays bounded as caps rise.
                _im_w = min(
                    n_slots,
                    max(1, int(os.environ.get("GB_RJ_INMODEL_CHUNK", "4096"))),
                )
                # VERTICAL-LADDER STAGING (user requirement 2026-09-10):
                # with the in-model vertical rung swaps on, one (walker,
                # band) column -- every rung that survived RJ -- is
                # polished in ONE chunk: pool ordered (band, walker, temp),
                # the newborn/mature class lifted to whole columns, the
                # chunk width a multiple of ntemps, and chunk cuts only on
                # column boundaries. Before this the pool sat in pick order
                # and was sliced blind, so a column's rungs landed in
                # different chunks and the sweep found partners only by
                # coincidence (job 465: none at T0-T1).
                # The convergence mode needs the SAME column-atomic staging
                # for its own reason -- it retires and refills whole
                # (walker, band) columns, and a column split across chunks
                # could not be retired as a unit -- so it forces the
                # ordering even where ``temper_vertical`` is off.
                _cv_any = (
                    getattr(self, "inmodel_converge", "off") != "off"
                    and _converge_stage_allows(self)
                )
                _vert_stage = (
                    (bool(getattr(self, "temper_vertical", False)) or _cv_any)
                    and self.ntemps > 1
                )
                if _vert_stage:
                    merged = _order_pool_by_column(merged, xp, self.num_bands)
                    merged = _column_atomic_newborn(merged, xp, self.num_bands)
                    _im_w = max(
                        min(int(self.ntemps), n_slots),
                        (_im_w // int(self.ntemps)) * int(self.ntemps),
                    )

                def _chunk_iter(_cls):
                    """Width-capped chunks of one class (column-atomic when vertical)."""
                    if _vert_stage:
                        return _column_chunks(_cls, _im_w, self.num_bands)
                    return (
                        {k: v[_st:_st + _im_w] for k, v in _cls.items()}
                        for _st in range(0, int(len(_cls["specials"])), _im_w)
                    )
                # PER-CLASS chunk sequences (user ruling 2026-08-15):
                # newborns and mature survivors run separate fixed repeat
                # budgets (search 200 / 25, PE 100 / 100 stock), so the
                # pool splits by pick-time provenance first and each class
                # then chunks under the same width cap. The full-width rule
                # relaxes to per-class: only each class's FINAL chunk can
                # be narrower than the cap. Cell disjointness holds across
                # classes (the host-side dedup above is class-blind).
                for _cls_name, _cls in _split_by_newborn(merged, xp):
                    _cls_census[_cls_name] = int(len(_cls["specials"]))
                    # CONVERGENCE-DRIVEN budget for this class, or None to
                    # keep the fixed one. When it is None the loop below is
                    # the historical fixed-budget loop, unchanged.
                    _cv = self._converge_state_for(_cls_name)
                    _cv_reps = (
                        _cls_reps[_cls_name] if _cv is None
                        else max(_cv.max_repeats, _cls_reps[_cls_name])
                    )

                    def _polish(chunk, _cv=_cv, _cv_reps=_cv_reps,
                                _cls_name=_cls_name):
                        """One in-model block over ``chunk``."""
                        nonlocal buffer_obj
                        buffer_obj = _rebind(chunk["specials"])
                        # RJ-time slot indices are stale after the rebind.
                        chunk["slot_index"] = buffer_obj.get_index(
                            chunk["specials"]).astype(xp.int32)
                        with _tspan(tm, "inmodel_repeats"):
                            self._run_in_model_repeats(
                                model, band_sorter, buffer_obj, band_temps,
                                chunk, ll_change_log, prop_counts,
                                acc_counts,
                                num_repeats=(
                                    _cv_reps if _cv is not None and
                                    not _cv.observe
                                    else _cls_reps[_cls_name]
                                ),
                                cell_ll_state=cell_ll_state,
                                scheduler=_BatchView(chunk["specials"]),
                                converge=_cv,
                            )

                    if _cv is not None and _cv.refill and not _cv.observe:
                        n_chunks += self._converge_refill_loop(
                            _cls, _cv, _polish, _im_w, band_sorter, xp)
                    else:
                        for chunk in _chunk_iter(_cls):
                            _polish(chunk)
                            n_chunks += 1
                    if _cv is not None:
                        _cv.report(
                            self.name, _cls_name,
                            {int(i): int(w) * int(self.num_bands) + int(b)
                             for i, w, b in zip(
                                 _to_numpy(_cls["ids"]).tolist(),
                                 _to_numpy(_cls["walker_inds"]).tolist(),
                                 _to_numpy(_cls["band_inds"]).tolist())},
                            [int(i) for i in _to_numpy(_cls["ids"]).tolist()],
                            _cls_reps[_cls_name], observe=_cv.observe,
                        )
            logger.info(
                f"{self.name}: direct batches — {n_batches} rj batch(es), "
                f"{n_surv} survivors polished in {n_chunks} in-model "
                f"chunk(s) ({n_slots} buffer slots; "
                f"newborn {_cls_census['newborn']}@{_cls_reps['newborn']} "
                f"/ mature {_cls_census['mature']}@{_cls_reps['mature']})."
            )
            if tm is not None:
                tm.count("inmodel_flushes", n_chunks)
        elif grouped:
            pending = []
            pending_specials = self.xp.zeros(
                0, dtype=band_sorter.special_band_inds.dtype
            )
            n_flushes = 0
            flush_sum = 0
            while scheduler.any_active():
                with _tspan(tm, "pick"):
                    picked = self._pick_sources(
                        band_sorter, buffer_obj, scheduler, eligible,
                        blocked_specials=pending_specials,
                    )
                if picked is not None:
                    if tm is not None:
                        tm.count("picked_sources", int(len(picked["specials"])))
                    # PICK-TIME PROVENANCE, as on the direct-batch path: a
                    # row DEAD here that is alive after the RJ step is an
                    # accepted birth. Without it the flush below cannot
                    # split newborn from mature and every pooled row would
                    # take the mature budget -- which is how this path came
                    # to run a flat 50 repeats for everything.
                    alive_at_pick = band_sorter.inds[picked["ids"]].copy()
                    rj_seq = self._debug_rj_select(buffer_obj, picked)
                    with _tspan(tm, "rj_step"):
                        if self.rj_replace:
                            self._run_replace_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts,
                                acc_counts, round_i, scheduler,
                            )
                        else:
                            self._run_rj_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts,
                                acc_counts, round_i, scheduler,
                            )
                    self._debug_plot_rj_pair(buffer_obj, rj_seq)
                    scheduler.record_picks(picked["specials"])
                    # Post-RJ alive sources join the pool; their cells
                    # freeze until the flush. AT-CAP cells never pool (user
                    # rule 2026-08-13): only below-cap cells add sources via
                    # RJ and then freeze them for the in-model flush — an
                    # at-cap cell keeps proposing deaths round after round
                    # but its survivors skip the polish block. Newborns
                    # always pool: a birth requires a below-cap cell at unit
                    # open (dead slots of at-cap cells never enter the pick
                    # pool), and the mask is that same unit-open snapshot.
                    alive_now = band_sorter.inds[picked["ids"]]
                    # Pool gate on the PRE-accept mask (user ruling
                    # 2026-08-14): "at-cap cells never pool" is judged at
                    # the cell state WHEN THE ROW WAS PROPOSED — a newborn
                    # (its cell was below cap at proposal) pools for its
                    # in-model repeats even though the accept just put the
                    # cell at cap; a death-rejected survivor of an at-cap
                    # cell does not. Post-accept evaluation would block
                    # every newborn in cap-1 bands and gut the grouped
                    # in-model. Live state comes from the round's
                    # _pick_sources stash; fallback = unit-open snapshot.
                    alive_now = self._survivor_pool_mask(alive_now, picked)
                    if bool(alive_now.any()):
                        held = {k: v[alive_now] for k, v in picked.items()}
                        # Swapped rows count as NEWBORN: same reasoning as
                        # the flag itself -- a replace installs new
                        # parameters, so the row needs a converged climb,
                        # not the mature budget. A REJECTED replace leaves
                        # the source where it was, so it stays mature.
                        _nb = ~alive_at_pick
                        _ra = getattr(self, "_last_replace_accept", None)
                        if _ra is not None:
                            _nb = _nb | _ra
                        held["newborn"] = _nb[alive_now]
                        pending.append(held)
                        pending_specials = self.xp.concatenate(
                            [pending_specials, held["specials"]]
                        )
                    round_i += 1
                    _free_mempool_each_round()
                    continue

                # No pickable cell outside the frozen set. FULL-WIDTH FLUSH
                # RULE (user design 2026-08-14): the in-model block must not
                # run below the buffer width unless fewer sources remain, so
                # FIRST try to stage more cells — frozen cells' slots stay
                # pinned (advance skips them), every other finished slot
                # refills, and the RJ sweep continues pooling into the new
                # cohort. Only when nothing more can stage does the pool
                # flush through ONE in-model block; a narrower-than-buffer
                # flush therefore only happens when the unit genuinely has
                # fewer poolable survivors than slots.
                n_refilled = _advance_and_refill(
                    frozen_specials=(
                        pending_specials if len(pending_specials) else None
                    )
                )
                if n_refilled:
                    _free_mempool_each_round()
                    continue
                n_flushed = 0
                if pending:
                    merged = (
                        pending[0]
                        if len(pending) == 1
                        else {
                            k: self.xp.concatenate([p[k] for p in pending])
                            for k in pending[0]
                        }
                    )
                    n_flushed = int(len(merged["specials"]))
                    if int(self.xp.unique(merged["specials"]).size) != n_flushed:
                        # Serial-within-band invariant: the freeze logic
                        # guarantees one pooled source per cell.
                        raise RuntimeError(
                            f"{self.name}: grouped RJ pool holds duplicate "
                            "(temp, walker, band) cells — same-band sources "
                            "must never share an in-model block."
                        )
                    # FLUSH = RJ ROUND -> IN-MODEL TO CONVERGENCE.
                    #
                    # This used to be ONE flat ``inmodel_repeats_survivor``
                    # block for the whole pool -- "per-class partitioning
                    # lives on the direct-batch path only" -- so newborns
                    # got the mature budget and the convergence rule never
                    # ran here at all. That made this path the one with the
                    # right SCHEDULE and the wrong POLISH, while
                    # direct-batch had the right polish and the wrong
                    # schedule (all RJ rounds, then one in-model).
                    #
                    # User ruling 2026-09-25: "RJ 1 round -> in model
                    # converge -> RJ 1 round -> in model converge (PE should
                    # be the same except not the in-model converge)". The
                    # PE half needs no branch: ``_converge_state_for``
                    # already returns None on a PE-stage move, so PE gets
                    # the same schedule with the fixed budget.
                    #
                    # ⚠ The per-row REFILL loop is deliberately NOT ported.
                    # On this path refill is the SCHEDULER's job -- a cell
                    # whose source converged retires in
                    # ``_advance_and_refill`` and a new cell stages into its
                    # slot -- so running ``_converge_refill_loop`` here as
                    # well would have two owners swapping the same slots.
                    _cls_reps = {
                        "newborn": self.inmodel_repeats_newborn,
                        "mature": self.inmodel_repeats_survivor,
                    }
                    # COLUMN-DISJOINT classes under vertical swaps -- see
                    # _grouped_flush_classes (2026-10-04).
                    _col_atomic = (
                        bool(getattr(self, "temper_vertical", False))
                        and self.ntemps > 1
                    )
                    for _cls_name, _cls in _grouped_flush_classes(
                            merged, self.xp, self.num_bands, _col_atomic):
                        _cv = self._converge_state_for(_cls_name)
                        _reps = (
                            _cls_reps[_cls_name] if _cv is None or _cv.observe
                            else max(_cv.max_repeats, _cls_reps[_cls_name])
                        )
                        with _tspan(tm, "inmodel_repeats"):
                            self._run_in_model_repeats(
                                model, band_sorter, buffer_obj, band_temps,
                                _cls, ll_change_log, prop_counts, acc_counts,
                                num_repeats=_reps,
                                cell_ll_state=cell_ll_state,
                                scheduler=scheduler,
                                converge=_cv,
                            )
                        # THE [GB_IMCONV] REPORT -- it existed only on the
                        # direct-batch path, which production does not take
                        # (GB_RJ_DIRECT_BATCH=0). Job 634 emitted 12
                        # [GB_IMCONV] lines and every one of them was
                        # "armed": the richest diagnostic the convergence
                        # rule has -- rows converged vs ceiling vs released,
                        # columns fully retired, work as a multiple of the
                        # fixed budget, and the window/dll/floor actually in
                        # force for THIS class -- was unreachable in every
                        # production run. Same "knob resolves, consuming
                        # path never runs" shape as the defects it was
                        # supposed to help find, in its diagnostic form.
                        #
                        # It is also the only affirmative evidence that the
                        # per-class survivor window is doing anything: the
                        # armed line says what was CONFIGURED, this says
                        # what the rows actually did.
                        if _cv is not None:
                            _cv.report(
                                self.name, _cls_name,
                                {int(i): int(w) * int(self.num_bands) + int(b)
                                 for i, w, b in zip(
                                     _to_numpy(_cls["ids"]).tolist(),
                                     _to_numpy(_cls["walker_inds"]).tolist(),
                                     _to_numpy(_cls["band_inds"]).tolist())},
                                [int(i) for i in
                                 _to_numpy(_cls["ids"]).tolist()],
                                _cls_reps[_cls_name], observe=_cv.observe,
                            )
                    n_flushes += 1
                    flush_sum += n_flushed
                    pending = []
                    pending_specials = pending_specials[:0]
                n_refilled = _advance_and_refill()
                _free_mempool_each_round()
                if n_flushed == 0 and n_refilled == 0:
                    # Nothing pooled and nothing new to load: every active
                    # cell is exhausted (advance() just deactivated them).
                    break
            if n_flushes:
                logger.info(
                    f"{self.name}: grouped in-model — {n_flushes} flushes, "
                    f"mean batch {flush_sum / n_flushes:.1f} sources "
                    f"({scheduler.n_slots} buffer slots)."
                )
            if tm is not None:
                tm.count("inmodel_flushes", n_flushes)
        else:
            while scheduler.any_active():
                with _tspan(tm, "pick"):
                    picked = self._pick_sources(band_sorter, buffer_obj, scheduler, eligible)
                if picked is None:
                    break
                if tm is not None:
                    # Batch size per repeat round: on GPU, small batches mean
                    # the 100-repeat in-model loop is
                    # kernel-launch-overhead-bound.
                    tm.count("picked_sources", int(len(picked["specials"])))

                if self.is_rj_prop:
                    # RJ before/after trace of the chosen cell: snapshots
                    # bracket the RJ step; figures save only when the cell's
                    # RJ proposal was ACCEPTED (buffer changed).
                    # Chronologically BEFORE the in-model sequence figures.
                    rj_seq = self._debug_rj_select(buffer_obj, picked)
                    with _tspan(tm, "rj_step"):
                        if self.rj_replace:
                            # Fixed-dimension replacement instead of
                            # birth/death.
                            self._run_replace_step(
                                model, band_sorter, buffer_obj, band_temps,
                                picked, ll_change_log, prop_counts, acc_counts,
                                round_i, scheduler,
                            )
                        else:
                            self._run_rj_step(
                                model, band_sorter, buffer_obj, band_temps, picked,
                                ll_change_log, prop_counts, acc_counts, round_i, scheduler,
                            )
                    self._debug_plot_rj_pair(buffer_obj, rj_seq)

                with _tspan(tm, "inmodel_repeats"):
                    # Non-grouped per-round interleave: RJ moves use the
                    # single survivor/mature budget; pure in-model moves
                    # (is_rj_prop=False -- the search "in_model" move,
                    # VGB) keep the plain ``num_repeat_proposals``.
                    # Picks are recorded BEFORE the block: a vertical swap
                    # inside it relabels cells, and the scheduler's per-cell
                    # run/finish counters then follow the model through
                    # ``relabel_slots`` (called at the block end). Recording
                    # afterwards with the pre-swap specials would credit the
                    # pick to the label the model no longer carries.
                    scheduler.record_picks(picked["specials"])
                    self._run_in_model_repeats(
                        model, band_sorter, buffer_obj, band_temps, picked,
                        ll_change_log, prop_counts, acc_counts,
                        num_repeats=(
                            self.inmodel_repeats_survivor
                            if self.is_rj_prop else None
                        ),
                        cell_ll_state=cell_ll_state,
                        scheduler=scheduler,
                    )

                _advance_and_refill()
                round_i += 1
                _free_mempool_each_round()
        if cell_ll_state is not None:
            # Unit end: cells still resident (active or retired-in-place)
            # never hit a refill -- finalize them against the final slab.
            _open_slots = scheduler.xp.arange(scheduler.n_slots)[
                cell_ll_state["open"]
            ]
            with _tspan(tm, "cell_ll"):
                self._cell_ll_finalize(
                    cell_ll_state, buffer_obj, _open_slots,
                    ll_change_log, prop_counts,
                )
            self._cell_ll_report(cell_ll_state)

        if tm is not None:
            tm.count("pick_rounds", round_i)

        logger.info(
            f"{self.name}: band unit complete after {round_i} pick rounds "
            f"({scheduler.n_cells} cells)."
        )

    def _pick_sources(self, band_sorter, buffer_obj, scheduler, eligible,
                      blocked_specials=None):
        """One not-yet-visited source per active cell, without replacement.

        Vectorized on ``self.xp``: candidates are gathered through the
        special-index maps, randomly ranked within each cell, and the first
        per cell wins. ``band_sorter.has_run_rj`` marks consumed sources for
        the remainder of this proposal, so every source is visited exactly
        once per pass.

        ``blocked_specials`` (grouped RJ scheduling) removes whole cells from
        the candidate pool: a cell already holding a pending alive source is
        frozen until the accumulated in-model flush runs, so the pool can
        never collect two same-cell sources (serial-within-band rule).

        LIVE at-cap birth gate (user decision table 2026-08-14,
        ``GB_RJ_LIVE_CAP_PICK=0`` disables): as a row comes up —
        ``inds=False`` and its cell at capacity RIGHT NOW → thrown away
        (never a candidate: no round budget, no counters); ``inds=False``
        below capacity → birth attempt; ``inds=True`` → death attempt
        always. Recomputed from live ``band_sorter.inds`` every round, so
        a cell freed by an accepted death regains its births the next
        round and loses them again if re-capped — any number of
        transitions. The pre-accept per-cell counts are stashed on
        ``self._live_cap_state`` for the same round's transition budget
        adjustment and the in-model pool gate (BOTH must see the
        pre-accept state). The live-cap gate needs leaf caps armed, so it is
        inert in v9 (``GB_LEAF_CAP_START`` exported empty).

        Args:
            band_sorter (BandSorter): The main sorter (``has_run_rj`` is set for
                the picked rows).
            buffer_obj (SubBandBuffer): Resolves each pick's slot (``get_index``).
            scheduler (BandScheduler): Supplies ``active_slot_specials``.
            eligible (xp.ndarray): ``(num_sources,)`` bool unit eligibility.
            blocked_specials (xp.ndarray, optional): Cells frozen by the pending pool.

        Returns:
            dict or None: Per-pick arrays ``ids``, ``specials``, ``slot_index``,
            ``temp_inds``, ``walker_inds``, ``band_inds``, ``cap_inds``, ``N_vals``
            (+ ``cap_nb_inds`` / ``cap_has_nb`` in overlap mode); ``None`` when no
            candidate is left.
        """
        # Reads special_band_inds / temp_inds / walker_inds directly (and
        # snapshots them into ``picked``), so it must never run with a
        # deferred cell-label window mid-flight (GB_CELL_LABEL_DEFERRED).
        _assert_labels_flushed(band_sorter, "_pick_sources")
        xp = self.xp
        cand = (
            eligible
            & (~band_sorter.has_run_rj)
            & band_sorter.get_subset_bool(
                special_band_inds=scheduler.active_slot_specials
            )
        )
        if blocked_specials is not None and len(blocked_specials):
            cand = cand & ~xp.isin(
                band_sorter.special_band_inds, blocked_specials
            )
        self._live_cap_state = None
        if (
            self.is_rj_prop
            and not self.rj_removal_only
            and not self.rj_replace
            and self._cap_leaf_cap is not None
            and os.environ.get("GB_RJ_LIVE_CAP_PICK", "1") == "1"
        ):
            # Live census on the CAP-CELL grid (2026-08-15). Dead rows are
            # gated on whether their whole SUB-BAND is saturated (a birth
            # can land in any of its cells); alive rows on their own cell
            # -- in overlap mode, on EVERY covering cell (2026-08-23).
            _cap_inds_all, _nb_all, _hn_all = self._sorter_cap_members(
                band_sorter
            )
            flat_all, _counts = self._cap_cell_counts(
                band_sorter, _cap_inds_all, _nb_all, _hn_all
            )
            _cap = xp.asarray(self._cap_leaf_cap)
            self._live_cap_state = (_counts, _cap)
            _at_cap_row = self._cap_at_cap_mask(
                band_sorter, _counts, _cap, flat_all, _cap_inds_all,
                _nb_all, _hn_all,
            )
            cand = cand & (band_sorter.inds | ~_at_cap_row)
        cand_ids = xp.arange(band_sorter.num_sources)[cand]
        if len(cand_ids) == 0:
            return None

        # Random rank within each cell: specials are integers spaced >= 1,
        # so adding U[0, 0.5) keeps the cell blocks intact while randomizing
        # the within-cell order (robust to non-stable argsort).
        specials = band_sorter.special_band_inds[cand_ids]
        key = specials.astype(xp.float64) + xp.random.rand(len(specials)) * 0.5
        order = xp.argsort(key)
        ids_sorted = cand_ids[order]
        _, first = xp.unique(specials[order], return_index=True)
        ids = ids_sorted[first]

        band_sorter.has_run_rj[ids] = True

        specials_picked = band_sorter.special_band_inds[ids]
        band_inds = band_sorter.band_inds[ids]
        # Cap cell(s) of the row AS IT STANDS. Meaningful for alive rows
        # (deaths / in-model); a BIRTH's cell is recomputed from the
        # drawn frequency at the prior gate in _run_rj_step. Overlap mode
        # also stashes the second covering cell so every downstream at-cap
        # test can run the any-covering-cell semantics.
        _pk_cells, _pk_nb, _pk_hn = self._cap_cell_members(
            band_inds, band_sorter.freqs[ids]
        )
        out = {
            "ids": ids,
            "specials": specials_picked,
            "slot_index": buffer_obj.get_index(specials_picked).astype(xp.int32),
            "temp_inds": band_sorter.temp_inds[ids],
            "walker_inds": band_sorter.walker_inds[ids],
            "band_inds": band_inds,
            "cap_inds": _pk_cells,
            "N_vals": band_sorter.band_N_vals[band_inds].copy(),
        }
        if _pk_nb is not None:
            # keys present ONLY in overlap mode, so the dict-comprehension
            # subsetting in the pool paths stays shape-consistent
            out["cap_nb_inds"] = _pk_nb
            out["cap_has_nb"] = _pk_hn
        return out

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

    def _write_back_state(self, new_state, band_sorter):
        """Repack the sorter's live sources; return ``(inds_new, alive)``.

        The repack writes into the move's WORK branch of ``new_state``
        (:meth:`_work_branch`: the branch sub-state's tempered ensemble,
        sharing memory with the sub-state arrays; the main state's cold row
        is mirrored afterwards by :meth:`_sync_cold_row`); the return is
        the written ``(temp, walker, leaf)`` index triple plus the sorter's
        alive mask (both branches return it). Note the multi-rank rank body
        does NOT consume that return: it ships its whole branch block back
        to the head (``_gb_serve_finish``), because a ``keep_all_inds``
        sorter also leaves its rejected-birth fill in the DEAD slots of this
        very array and the head has to carry that too.

        Leaves are re-indexed densely per (temp, walker) in frequency order:
        live sources are ranked by the composite key
        ``(temp * nwalkers + walker) * 1e6 + f0`` and numbered ``0..n-1``
        within each (temp, walker) block. ``inds`` is rebuilt from scratch
        (all ``False``, then ``True`` at the repacked leaves), so RJ
        births/deaths and tempering walker reassignments all land here.

        Per-leaf info moves with its source: the GB_CHOL_CACHE source IDs
        (``_write_back_uids``) and the cold-chain ``d_h``/``h_h``
        (``_scatter_leaf_products``, from ``inds_old``). The GB branch carries
        no eryn ``branch_supplemental``.

        With ``preserve_leaf_identity`` (fixed-dimensional branches whose
        leaf i IS a specific physical source, e.g. VGBs), sources go back
        to their ORIGINAL leaf index at their CURRENT (temp, walker) labels
        (tempering only relabels temp/walker; leaves never move), so the
        per-leaf transform fills stay attached to the right source.

        Requires every deferred cell relabel to be flushed (asserted), and
        ends with :meth:`_sync_cold_row`. Called by the rank finish
        (:meth:`_gb_serve_finish`) and by :meth:`_propose_legacy`.

        Args:
            new_state (GFState): The state being written.
            band_sorter (BandSorter): The propose's sorter (final labels and
                coordinates).

        Returns:
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray], xp.ndarray]:
            ``inds_new`` (host temp / walker / leaf index arrays of the
            written leaves) and the sorter's alive mask.
        """
        # The FINAL repack: leaves are placed at the sources' CURRENT
        # (temp, walker), so a deferred relabel still in flight here would
        # write the ensemble back at pre-swap labels. Hard requirement.
        _assert_labels_flushed(band_sorter, "_write_back_state")
        alive = band_sorter.inds
        # the working branch (the sub-state's tempered ensemble; writes land
        # on the sub-state arrays through the shared-memory view)
        work = self._work_branch(new_state)

        if self.preserve_leaf_identity:
            inds_new = (
                _to_numpy(band_sorter.temp_inds[alive]),
                _to_numpy(band_sorter.walker_inds[alive]),
                _to_numpy(band_sorter.leaf_inds[alive]),
            )
            work.coords[inds_new] = _to_numpy(band_sorter.coords[alive])
            work.inds[:] = False
            work.inds[inds_new] = True
            self._write_back_uids(new_state, band_sorter, alive, inds_new)
            # identity preserved: old positions == new positions
            self._scatter_leaf_products(new_state, alive, inds_new, inds_new)
            self._sync_cold_row(new_state)
            return inds_new, alive
        special_indices_finish = (
            band_sorter.temp_inds[alive] * self.nwalkers
            + band_sorter.walker_inds[alive]
        ) * int(1e6) + band_sorter.coords[alive, 1]
        special_inds_temp_walker = (
            band_sorter.temp_inds[alive] * self.nwalkers
            + band_sorter.walker_inds[alive]
        )
        sorted_inds = cp.argsort(special_indices_finish)

        uni, uni_inds, uni_inverse, uni_counts = cp.unique(
            special_inds_temp_walker[sorted_inds],
            return_index=True,
            return_counts=True,
            return_inverse=True,
        )

        leaf_inds_new_tmp = cp.arange(special_indices_finish.shape[0]) - uni_inds[uni_inverse]
        leaf_inds_new = cp.zeros_like(leaf_inds_new_tmp)
        leaf_inds_new[sorted_inds] = leaf_inds_new_tmp

        inds_new = (
            _to_numpy(band_sorter.temp_inds[alive]),
            _to_numpy(band_sorter.walker_inds[alive]),
            _to_numpy(leaf_inds_new),
        )
        inds_old = (
            _to_numpy(band_sorter.orig_temp_inds[alive]),
            _to_numpy(band_sorter.orig_walker_inds[alive]),
            _to_numpy(band_sorter.orig_leaf_inds[alive]),
        )
        work.coords[inds_new] = _to_numpy(band_sorter.coords[alive])
        work.inds[:] = False
        # turn on all the ones that are there
        work.inds[inds_new] = True
        # Per-leaf info follows its source here: the GB_CHOL_CACHE source IDs
        # (the sorter's row column, placed at the row's CURRENT -- post-swap --
        # labels) and the cold-chain d_h/h_h (gathered from ``inds_old``).
        self._write_back_uids(new_state, band_sorter, alive, inds_new)
        self._scatter_leaf_products(new_state, alive, inds_new, inds_old)
        self._sync_cold_row(new_state)
        return inds_new, alive

    def _scatter_leaf_products(self, new_state, alive, inds_new,
                               inds_old=None) -> None:
        """Write the captured cold-chain per-leaf ``<d|h>``/``<h|h>`` into the sub-state.

        The capture lives on the sorter's flat source storage
        (``self._sorter_dh``/``_hh``, filled in ``_run_in_model_repeats``);
        here — after the leaf repack — the alive sources' values land at
        their FINAL (walker, leaf) positions, cold chain only.

        AT-CAP PERSISTENCE (2026-08-26 cap-freeze root-cause fix): a cold
        source with NO fresh capture this iteration (it never entered the
        in-model pool) keeps its PREVIOUS per-leaf values, gathered from
        its OLD position (``inds_old``) before the wipe — instead of being
        NaN-wiped, which starved the cap gate's source-attributed
        statistic to zero for exactly the at-cap cells it exists to
        judge. The carried value is the source's last scoring (its params
        cannot have moved without a capture); the surrounding residual
        may have shifted, so it is "last known", which is what a gate
        heuristic needs. Without ``inds_old`` the old wipe semantics are
        kept.

        Called by :meth:`_write_back_state` (both branches). No-op when the
        move holds no capture or the sub-state carries no ``d_h`` array.

        Args:
            new_state (GFState): The state being written (its branch
                sub-state's ``d_h`` / ``h_h``, shape ``(nwalkers, nleaves_max)``,
                are overwritten).
            alive (xp.ndarray): Sorter alive mask.
            inds_new (tuple): Host ``(temp, walker, leaf)`` arrays of the
                written leaves.
            inds_old (tuple, optional): The same rows' pre-repack positions.
                Default ``None``.
        """
        sub_states = getattr(new_state, "sub_states", None) or {}
        sub = sub_states.get(self.branch_name)
        if (
            getattr(self, "_sorter_dh", None) is None
            or sub is None
            or getattr(sub, "d_h", None) is None
        ):
            return
        t_new, w_new, leaf_new = inds_new
        cold = t_new == 0
        dh_alive = _to_numpy(self._sorter_dh[alive])
        hh_alive = _to_numpy(self._sorter_hh[alive])
        dh_c = dh_alive[cold]
        hh_c = hh_alive[cold]
        if inds_old is not None:
            _, w_old, leaf_old = inds_old
            _prev_dh = np.array(sub.d_h[w_old[cold], leaf_old[cold]])
            _prev_hh = np.array(sub.h_h[w_old[cold], leaf_old[cold]])
            dh_c = np.where(np.isnan(dh_c), _prev_dh, dh_c)
            hh_c = np.where(np.isnan(hh_c), _prev_hh, hh_c)
        sub.d_h[:] = np.nan
        sub.h_h[:] = np.nan
        sub.d_h[w_new[cold], leaf_new[cold]] = dh_c
        sub.h_h[w_new[cold], leaf_new[cold]] = hh_c
        # A source with a fixed f0 is in every propose, so one without a value
        # here was never reached by any in-model step: it does not move.
        if getattr(self, "_f0_col", 0) is None and np.isnan(hh_c).any():
            never = tuple(np.unique(leaf_new[cold][np.isnan(hh_c)]).tolist())
            if never != getattr(self, "_never_scored_warned", ()):
                self._never_scored_warned = never
                logger.warning(
                    "%s: %d fixed source(s) have never been scored, no in-model "
                    "step reaches them and they do not move: leaves %s.",
                    self.name, len(never), list(never))
    _cold_lnl_view = None
    #: BLOCK-LOCAL (B, num_bands) cold-lnL peak for this propose. Every
    #: compute rank -- the head included -- runs its own walker block
    #: through gf_serve, so ``observe`` must accumulate into a block-local
    #: array with block-local walker indices and the head folds the blocks
    #: back at their offsets. Writing straight into the global
    #: (nwalkers, nbands) peak was correct only for a block starting at
    #: w0 == 0, i.e. the head's, and silently reached no other walker.
    _cold_lnl_block_peak = None

    def _harvest_death_capture(self, ids_death, d_h_raw, h_h_raw,
                               n_src) -> None:
        """Fold the death-side RJ scoring into the sorter d_h/h_h capture.

        USER-APPROVED 2026-08-26 ("harvest them for free"): every RJ
        round scores each picked ALIVE leaf at its OWN params with
        ``phase_maximize=False`` (the death proposal's reference
        evaluation) — the same numbers the in-model capture stores, up
        to the exposed-residual convention: the death kernel returns
        ``d_h_raw = <r|h>`` with the leaf still subtracted from ``r``,
        while the capture convention is ``<r + h|h> = d_h_raw + h_h``.
        Harvesting keeps the cap gate's source-attributed statistic
        FRESH for every picked leaf even when it misses the in-model
        pool; the repack persistence in
        :meth:`_scatter_leaf_products` then only covers leaves that
        were never picked this iteration. The in-model capture runs
        AFTER the RJ rounds in a unit, so pooled leaves still end with
        their post-polish values (later write wins).

        Called by :meth:`_run_rj_step` for the death rows of every RJ move.
        Allocates ``_sorter_dh`` / ``_sorter_hh`` (NaN-filled, length
        ``n_src``) on first use.

        Args:
            ids_death (cupy.ndarray): Sorter row index of each death row.
            d_h_raw (cupy.ndarray): ``<r|h>`` per death row, with the leaf
                still subtracted from ``r``.
            h_h_raw (cupy.ndarray): ``<h|h>`` per death row.
            n_src (int): Number of sorter rows.
        """
        if getattr(self, "_sorter_dh", None) is None:
            self._sorter_dh = cp.full(int(n_src), np.nan)
            self._sorter_hh = cp.full(int(n_src), np.nan)
        self._sorter_dh[ids_death] = cp.asarray(d_h_raw) + cp.asarray(h_h_raw)
        self._sorter_hh[ids_death] = cp.asarray(h_h_raw)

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

    def propose(self, model, state):
        """Generate a proposal: orchestrate the walker blocks, or run locally.

        Single process (no fan-out installed, or one compute rank) takes
        :meth:`_propose_legacy`, which is this move's pre-port ``propose``
        unchanged. ``GB_PROPOSE_ORCHESTRATE=1`` forces the orchestrator even
        at one compute rank -- where ``WalkerFanout.run`` is a direct call
        with no communicator and the single block IS the whole ensemble --
        which is the parity lever: the two paths must agree there. The 9mo /
        12mo runs are multi-rank, so every GB / VGB propose there takes
        :meth:`_propose_orchestrated`.

        Before dispatching: clears ``gf_skip_partner_once``, runs the
        warm-start self-refit hook (:meth:`_warm_self_begin`) and, for a
        replace move with more than one candidate source
        (:meth:`_replace_passes`), runs one complete sweep per source
        (:meth:`_propose_replace_passes`) instead of one dispatch.

        Args:
            model (eryn.model.Model): Carrier of sampler information.
            state (GFState): Current state of the sampler.

        Returns:
            tuple[GFState, np.ndarray]: The state after the proposal and the
            bool ``(ntemps, nwalkers)`` accepted mask.
        """
        # only THIS propose's zero-peak skip may ask the leg runner to skip
        # the in-model partner; an earlier one's request is stale
        self.gf_skip_partner_once = False
        # warm-start self refit: adopt a newer epoch + choose this propose's
        # container (ONCE per propose, whatever the pass count)
        self._warm_self_begin()
        passes = self._replace_passes()
        if len(passes) > 1:
            return self._propose_replace_passes(model, state, passes)
        return self._propose_dispatch(model, state)

    def _propose_dispatch(self, model, state):
        """The single-pass propose: orchestrated when fanned out, else local.

        :meth:`_propose_orchestrated` when :attr:`fanout_active`, or when a
        fan-out is bound and ``GB_PROPOSE_ORCHESTRATE=1`` (default 0; unset
        in the 9mo / 12mo launchers); otherwise :meth:`_propose_legacy`.

        Args:
            model (eryn.model.Model): Carrier of sampler information.
            state (GFState): Current state of the sampler.

        Returns:
            tuple[GFState, np.ndarray]: As :meth:`propose`.
        """
        if self.fanout_active or (
            self.fanout is not None
            and os.environ.get("GB_PROPOSE_ORCHESTRATE", "0") == "1"
        ):
            return self._propose_orchestrated(model, state)
        return self._propose_legacy(model, state)

    # ---- zero-peak F-stat epoch: bookkeeping only (ruling 2026-10-10) ------

    def _band_counts_from_state(self, state) -> np.ndarray:
        """``(ntemps, nwalkers, num_bands)`` source census of ``state``.

        What ``BandSorter.get_band_info()["band_counts"]`` reports at the end
        of a normal propose -- alive leaves of the working branch, binned by
        their own f0 (coords column 1, mHz) with the sorter's
        ``searchsorted(..., side="right") - 1`` convention -- for a propose
        that builds no sorter. Leaves outside the band grid are not counted.
        Used only by :meth:`_propose_zero_peak_skip`.

        Args:
            state (GFState): The state to census.

        Returns:
            np.ndarray: int ``(ntemps, nwalkers, num_bands)``.
        """
        work_b = self._work_branch(state)
        inds = np.asarray(_to_numpy(work_b.inds), dtype=bool)
        f0_hz = np.asarray(_to_numpy(work_b.coords[..., 1]), dtype=float) / 1e3
        edges = np.asarray(_to_numpy(self.band_edges), dtype=float)
        nb = int(self.num_bands)
        b = np.searchsorted(edges, f0_hz, side="right") - 1
        valid = inds & (b >= 0) & (b < nb)
        out = np.zeros(inds.shape[:2] + (nb,), dtype=int)
        t_idx, w_idx, _l = np.nonzero(valid)
        np.add.at(out, (t_idx, w_idx, b[valid]), 1)
        return out

    def _propose_zero_peak_skip(self, model, state, engine_ntemps, nwalkers):
        """An F-stat RJ propose on a ZERO-PEAK epoch: bookkeeping only.

        USER RULING 2026-10-10: "when the F-stat literally has zero peaks,
        skip the F-stat RJ proposal and its in-model partner." 9mo job 753,
        gb_search_1: epochs 10-14 found 0 peaks, ``rj_fstat_search`` spent
        ~10 min a cycle proposing PRIOR births that accepted nothing and
        ``in_model_fstat`` then polished nothing new.

        Both propose bodies call this right after ``setup()``, so everything
        before it has run exactly as on a normal propose: the tempering-census
        tick, the leaf-cap arming, the per-walker valve bind
        (``_arm_search_stage``), the early valve adopt, and ``setup()``
        itself -- which ADVANCES THE REFIT CLOCK and FITS when the cadence is
        due (an epoch with peaks clears the skip there, and the same propose
        then runs normally).

        SKIPPED: births and deaths, the in-model repeats, the tempering
        swaps, the residual open/close, every fan-out command -- and, through
        ``gf_skip_partner_once``, the in-model partner that follows this move
        in its leg (``GFCombineMove._propose_leg``).

        KEPT, in the order the normal propose END runs them:

        * the per-band empty-band valve tick (``_update_band_shutoff``, the
          ``[GB_BAND_SHUTOFF status ...]`` line) on the designated move;
        * the designated updater's block (``leaf_cap_update``): the leaf
          caps, the per-(walker, band) search stage, the block-peak fold and
          the per-walker valve JUDGE (``_update_search_band_shutoff``) --
          gb_search_1 ends on that judge's ``_shutoff_w_pending``, so a skip
          that silenced it would hang the stage.

        Nothing changed the GB model, so ``state`` IS the post-propose state:
        it is judged and returned as it is.

        ⚠ FAN-OUT. A normal propose hands the judge the N-walker per-band
        cold lnL its ranks computed in ``gb_finish``; the head alone holds one
        walker block of the residual, so a head-local statistic would be the
        wrong shape (the RuntimeError ``_update_search_band_shutoff`` raises
        for it). No rank runs here, so there is no new measurement and the
        judge is told exactly that -- an all-NaN stash, i.e. this move
        observed nothing -- and judges on the peak the rest of the cycle
        accumulated, its own rule for an unobserved cell. The leaf caps need
        the real statistic, so under the fan-out they are NOT advanced on a
        skipped propose (warned once; caps are off in the v9 launchers).

        The skip itself is armed by
        :meth:`GBSpecialRJFStatGridMove._adopt_epoch_container`
        (``_fstat_zero_peak_epoch``) and gated by
        :meth:`GBSpecialRJFStatGridMove._fstat_zero_peak_skips`.

        Args:
            model: The engine model.
            state (GFState): The incoming state (also the returned one).
            engine_ntemps (int): Rung count of the engine's state.
            nwalkers (int): Walker count.

        Returns:
            tuple[GFState, np.ndarray]: ``state`` and an all-False
            ``(engine_ntemps, nwalkers)`` accepted mask.
        """
        k = getattr(self, "_fstat_zero_peak_epoch", None)
        if getattr(self, "gf_stage_kind", None) == "pe":
            logger.info(
                "[GB_FSTAT %s] epoch %s has 0 peaks: F-stat RJ births/deaths "
                "skipped this propose (bookkeeping only; a PE stage has no "
                "in-model partner to skip)", self.name, k)
        else:
            logger.info(
                "[GB_FSTAT %s] epoch %s has 0 peaks: F-stat RJ births/deaths "
                "and the in_model_fstat partner skipped this cycle "
                "(bookkeeping only)", self.name, k)
        self.gf_skip_partner_once = True
        fanned = bool(self.fanout_active)
        if fanned:
            # setup() may have just written this epoch; keep the head's
            # flush-before-the-ranks-read contract for the next directive
            self._flush_epoch_artifacts(getattr(self, "_fstat_epoch", None))
        try:
            if self._band_shutoff_enabled():
                self._update_band_shutoff(
                    self._band_occupancy_cold_max(state), state)
        except Exception:
            logger.warning(
                "%s: band-shutoff tick failed this propose; the valve is "
                "NOT running (streaks are frozen wherever they stood)",
                self.name, exc_info=True)
        if self.leaf_cap_update:
            band_counts = self._band_counts_from_state(state)
            if self._band_leaf_cap is not None:
                if not fanned:
                    self._update_band_leaf_caps(model, state, band_counts)
                elif not getattr(self, "_zero_peak_caps_warned", False):
                    self._zero_peak_caps_warned = True
                    logger.warning(
                        "[GB_FSTAT %s] zero-peak skip under the multi-rank "
                        "fan-out: the leaf caps are NOT advanced on a skipped "
                        "propose (their statistic needs the ranks' residual "
                        "blocks).", self.name)
            if fanned:
                self._stage_band_lls = np.full(
                    (int(nwalkers), int(self.num_bands)), np.nan)
                self._stage_band_gain = np.array(self._stage_band_lls)
                self._stage_band_lls_stamp = int(
                    getattr(self, "num_proposals", 0))
            self._update_search_stages(state, band_counts)
            self._fold_local_cold_peak(state)
            self._update_search_band_shutoff(model, state, band_counts)
        return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

    def _fanout_cmd(self, op, per_rank_payload, model):
        """Run ONE fan-out command; return ``({rank: reply}, token)``.

        EVERY compute rank -- the head included -- executes
        ``gf_serve(op, payload, clock, model)`` over its own walker block.
        ``merge`` is the identity here: the orchestrator merges the replies
        by hand, because each of the three commands merges differently.

        ``model`` is ``propose``'s own argument, closed over for the head's
        LOCAL body. ``WalkerFanout.run`` hands ``local_body`` its
        ``fanout.model``, which ``run_global_fit`` binds ONCE at setup and
        never refreshes -- the object eryn passes ``propose`` is the only
        one guaranteed to be this iteration's (the whole prologue, and
        ``_bind_parent_acs`` in particular, already works off it).

        The ``finally`` puts ``self.nwalkers`` / ``self.ntemps`` back to the
        head's N. ``gf_serve``'s own ``_exit_rank_block`` already restores
        them (together with ``time``, ``num_proposals``, ``_reseed_firing``,
        ``temper_vertical`` and the cap / shut-off tables), so this is belt
        and braces for the one attribute every flat ``(temp, walker, band)``
        index depends on -- a head-side read at B would silently address the
        wrong cells (site map risk 8). ``_prop_timer`` is restored for a
        different reason: a body BINDS it to its rank session's timer and
        ``_exit_rank_block`` deliberately does not put it back, so without
        this the head's ``[GB_TIMING]`` line (and any later head-side span)
        would land on a closed session's timer instead of the head's own
        whole-propose one.

        ``token`` is ``(seq, call_index)`` of THIS command as the ranks saw
        it: ``WalkerFanout.run`` publishes the command clock on
        ``fanout.clock`` BEFORE any body runs, so the head's read afterwards
        is the same pair the workers were sent. ``call_index`` is counted
        per ``(move, op)``, so only the token captured right after the
        OPENING ``gb_run_proposal`` identifies the session -- it cannot be
        re-derived from a later command's clock.

        Args:
            op (str): The command name (one of :data:`GB_OPS`, or
                :data:`GB_PARA_SEARCH_OP`).
            per_rank_payload (callable): ``fn(rank, w0, w1) -> payload`` for
                each compute rank's walker block.
            model: ``propose``'s model, used by the head's local body.

        Returns:
            tuple[dict, tuple]: ``({rank: reply}, (seq, call_index))``.
        """
        n_walkers = getattr(self, "nwalkers", None)
        n_temps = getattr(self, "ntemps", None)
        prop_timer = getattr(self, "_prop_timer", None)
        try:
            replies = self.fanout.run(
                op,
                move=getattr(self, "gf_move_name", None),
                per_rank_payload=per_rank_payload,
                # ``_m`` is ``fanout.model``; the head's body takes the model
                # ``propose`` was called with (see the docstring)
                local_body=lambda p, _m: self.gf_serve(
                    op, p, self.fanout.clock, model),
                merge=lambda r: r,
            )
        finally:
            self.nwalkers = n_walkers
            self.ntemps = n_temps
            self._prop_timer = prop_timer
        return replies, self._gb_session_token(self.fanout.clock)

    @staticmethod
    def _ro_table(arr):
        """A host COPY of a head-owned table, for shipping read-only.

        Args:
            arr (xp.ndarray or None): The table.

        Returns:
            np.ndarray or None: A numpy copy, or None.
        """
        return None if arr is None else np.array(_to_numpy(arr), copy=True)

    def _propose_orchestrated(self, model, state):
        """Head orchestrator: three commands over the walker blocks (four in
        one-walker replica mode).

        The prologue is ``_propose_legacy``'s, verbatim and head-only: the
        tempering-cadence census tick, the propose timer, the device
        pin/bind, the cold-row consistency check, the three early returns,
        ``self.nwalkers = N``, the reseed on the FULL sub-state, the cap
        arming and the REAL ``setup()`` (the F-stat fit, ``DONE.json`` and
        the eigen sidecar happen once, here). Then:
        ``gb_run_proposal`` -> ``gb_run_tempering`` (only when the head's
        gate fires) -> ``gb_finish``, each served by every compute rank over
        its own block, with the head merging in ``propose``'s own order.

        What stays here and can never move to a rank: the periodic wrap of
        the full branch (before the slices are cut), the scan-schedule and
        ``tmp_start`` draws (ONE stream for the whole ensemble),
        ``_temper_cadence_fire`` (it mutates a shared class census, so it
        fires exactly once), ``_adapt_band_temps`` (ONE ladder, from the
        SUMMED swap counters), ``_update_band_shutoff`` (a MAX over all N walkers),
        ``self.time += 1``, the band-info writes and
        ``_update_band_leaf_caps``.

        NEUTRAL BLOCKS. A block the head marks ``neutral`` runs nothing on
        its rank and replies with zeros; those zeros mean "nothing
        happened", NOT the block's state. Every merge below therefore skips
        a neutral block: its walkers keep the ``log_like`` they came in
        with, their band counts stay zero and their ``inds`` stay all-False
        (which is what "no alive sources" means -- exactly the condition
        that made the block neutral). The ONE exception is ``cap_stats``,
        which a neutral block computes too: those rows are the residual-
        window values the legacy computes for an empty walker, so the cap
        gate's walker-axis concatenation is always N rows and the caps never
        freeze because some block had nothing to do.

        ONE-WALKER REPLICA MODE (Plan 2). With N = 1 there are no walker
        blocks to split: every rank replicates the same walker and owns a
        static BAND range instead, so the finish merge is by owned physical
        SOURCE rather than by walker column (``_replica_merge_finish`` ->
        :func:`merge_owned_sources`; leaf SLOTS are not stable across the
        ranks, because ``_write_back_state`` renumbers them densely in
        frequency order), and a FOURTH command ``gb_sync`` ships the merged
        branch back to every rank for the authoritative residual rebuild that
        ``gb_finish`` skipped. See the merge loop and the ``gb_sync`` block
        below.

        THE PRODUCTION PROPOSE: every GB / VGB move of the multi-rank 9mo /
        12mo runs comes here through :meth:`_propose_dispatch`. After
        ``setup()`` the head also returns early on a zero-peak F-stat epoch
        (:meth:`_propose_zero_peak_skip`) and on an RJ move with no birth
        distribution; it checks the head's ACA width
        (:meth:`_check_block_aca_width`) and flushes the epoch artifacts
        (:meth:`_flush_epoch_artifacts`) before the first command. The
        per-rank payloads carry the epoch directive, the read-only tables
        (per-band and per-walker shut tables, caps, stage tables, sliced per
        block), the scan schedule, the clock values with the live
        per-propose knobs (:func:`gb_rank_live_attrs`), the warm-self /
        para-search / replace-pass choices and ``want_cap_stats``. After the
        merges the head adapts the band ladder once (permuted-swap counts,
        or the pooled vertical-swap census through the vertical-ladder
        adaptation), runs the empty-band valve tick
        (:meth:`_update_band_shutoff`), and on the designated
        ``leaf_cap_update`` move the cap gate (caps armed) or the valve-stash
        hand-over (caps off, the 9mo / 12mo case), the stage latch and the
        per-walker valve judge (:meth:`_update_search_band_shutoff`). Env
        knobs read here: ``GB_PROP_TIMING_SYNC`` (default 0),
        ``GB_BUFFER_PERSIST`` (default 1) and ``GB_COLD_RESEED_EVERY``
        (unset = off).

        Args:
            model (eryn.model.Model): Carrier of sampler information (its
                ACA is the head's own walker block).
            state (GFState): Current state of the sampler (all N walkers).

        Returns:
            tuple[GFState, np.ndarray]: The new state and the bool
            ``(ntemps, nwalkers)`` accepted mask.
        """
        # ---- prologue: ``_propose_legacy``'s, VERBATIM --------------------
        st_all = time.perf_counter()
        # LADDER DEBUG: one [GB_LADDER] line per propose (reset the latch).
        self._ladder_dbg_fired = False

        # Per-propose stage timing (GPU-efficiency diagnosis): one INFO line
        # per propose with the sorted stage breakdown. GB_PROP_TIMING_SYNC=1
        # synchronizes the CURRENT device at every span boundary so device
        # work is attributed to the launching stage; =all drains every run
        # device, which is what a multi-GPU box needs before any sub-stage
        # number can be trusted (see _prop_timer_sync_fn and the
        # _FSTAT_CTR_SUBSTAGES note). =0 (default) adds no sync at all.
        _tm_sync = None
        if self.backend.uses_cupy:
            _tm_sync = _prop_timer_sync_fn(
                self.xp,
                getattr(model.analysis_container_arr, "gpus", None),
                os.environ.get("GB_PROP_TIMING_SYNC", "0"),
            )
        self._prop_timer = tm = _ProposeTimer(sync_fn=_tm_sync)
        # PER-PROPOSE TRANSIENT, not move state. The cold-band-lnL arrays
        # are owned by the GB SUB-STATE (band_info); this is only a view
        # over them, resolved once per propose and dropped at the end,
        # exactly like ``_prop_timer`` above. Stashing it here rather than
        # threading ``state`` through _run_band_unit -> _run_in_model_repeats
        # keeps the plumbing to one line while leaving ownership with the
        # sub-state -- which is what makes the PURE in-model moves able to
        # observe at all (the valve is not live on them, so they have no
        # other route to the arrays).
        self._cold_lnl_view = cold_band_lnl(state, self.branch_name)
        # SINGLE-PROCESS block peak. Under the fan-out every rank (the head
        # included) re-allocates this per session from its own slice, and
        # the head folds the blocks back from the replies; without the
        # fan-out there is no serve and no reply, so the whole ensemble is
        # one block starting at w0 = 0 and the fold below is local.
        # Sized from ``state``, NOT ``self.nwalkers`` -- that attribute is
        # first assigned further down this method and does not exist on a
        # first propose (the 2026-09-27 VGB relaunch crash).
        self._cold_lnl_block_peak = self._alloc_cold_peak_from_state(state)
        # the valve's data term is recomputed once in every propose
        self._valve_dd = None
        # Tempering-cadence census: every propose of this branch ticks the
        # shared counter (see _temper_cadence_fire).
        GBSpecialBase._branch_propose_counts[self.branch_name] = (
            GBSpecialBase._branch_propose_counts.get(self.branch_name, 0) + 1
        )
        # [GB_ACCEPT rj-split] per-propose class counters + the per-band
        # birth-accept tally feeding the high-f barren-band shutoff
        # (user requests 2026-08-14). Both consumed in the propose-end
        # summary block.
        self._rj_split = {} if self.is_rj_prop else None
        # [FSTAT_CTR] per-propose census of lookup-miss fallback rows (the
        # live-cap reserve rows computed per round instead of at unit open);
        # bumped in _fstat_ctr_lookup, reported in the propose-end summary.
        self._fstat_ctr_fallback_rows = 0
        # (Band-shutoff bookkeeping is occupancy-based as of 2026-08-15 —
        # measured at propose end from the cold-chain state; no per-round
        # accumulator needed.)
        # SubBandBuffer cache: one allocation per signature, units rebind in
        # place. GB_BUFFER_PERSIST=1 (default) keeps the cached buffers
        # ACROSS proposals -- construction (thousands of per-cell container
        # builds, ~16 s at full band) happens once per signature per RUN and
        # later proposals only refill/rebind. GB_BUFFER_PERSIST=0 restores
        # the July proposal-scoped contract (drop + pool sweep at every
        # proposal exit) for memory-tight multi-branch runs where the other
        # modules need the buffers' GPU memory between GB proposals.
        if (os.environ.get("GB_BUFFER_PERSIST", "1") != "1"
                or getattr(self, "_prop_buffer_cache", None) is None):
            self._prop_buffer_cache = {}
        self._prop_buffer_builds = 0

        pin_main_device(self.xp, model.analysis_container_arr.gpus)
        # Run-time source of truth is the ACA that arrives with the model:
        # refresh the domain quantities and re-bind the parent engine (FD
        # prototype comp + move-level engine) if this ACA differs from the
        # one currently bound. All fills / likelihoods below go through
        # model.analysis_container_arr.
        self._configure_domain(model.analysis_container_arr)
        self._bind_parent_acs(model.analysis_container_arr)
        self.current_state = state
        # np.random.seed(10)
        # print("start stretch")

        # cold-row agreement between the main state and this branch's
        # sub-state (GF_SUBSTATE_CHECK=0 disables)
        self._check_substate_consistency(state, [self.branch_name])

        # The working ensemble is the SUB-STATE's tempered branch (module
        # ladder); the main state carries only the engine's cold chain, so
        # eryn-facing ``accepted`` arrays use the engine shape.
        work_in = self._work_branch(state)
        ntemps, nwalkers, nleaves_max, ndim = work_in.coords.shape
        engine_ntemps = state.log_like.shape[0]

        if not self.is_rj_prop and not np.any(work_in.inds):
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        # Alive-only RJ variants (replace / removal-only) are no-ops on an
        # empty model -- their alive-only BandSorter cannot be built from
        # zero sources -- so return before constructing it. The gate is
        # rj_removal_only, NOT use_prior_removal: the search BIRTH move
        # carries use_prior_removal=True (prior-judged deaths) but births
        # from dead slots, so it MUST run on the zero-leaf search start.
        # (use_prior_removal in this gate silently no-opped rj_fstat_search
        # forever on GB_MODE=search -- the 3-month run's gb_search completed
        # with 0 sources, found 2026-08-13.)
        if (
            (self.rj_replace or self.rj_removal_only)
            and not np.any(work_in.inds)
        ):
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        self.nwalkers = nwalkers
        self.ntemps = ntemps

        # --- reseed+replace combined proposal (v9 run, GB_COLD_RESEED_EVERY) --
        # Hosted on the SEARCH replace move. When armed it fires only 1-in-N
        # iterations; on the other N-1 the replace move is a COMPLETE no-op.
        # On the firing iteration this move does (see the run_proposal /
        # tempering sites below): multi-pass replace on temps < hottest, a
        # grandfathered cold->hot reseed on the hottest rung, in-model +
        # vertical swaps, then a forced fancy (permuted) swap round. Motivation
        # = the measured #2 sampling trap: a weak source's hot rungs go EMPTY
        # (RJ-killed at high beta) so tempering has nothing to transport down,
        # even though the ladder mixes freely (~83% swaps) and the true mode is
        # the global max. Deterministic injection -> SEARCH-ONLY (search-waiver
        # policy). GB_COLD_RESEED_EVERY<=0 (default) -> _reseed_host_armed False
        # -> this whole block is inert and v8 is bit-identical.
        self._reseed_firing = False
        if self._reseed_host_armed():
            if not self._cold_reseed_fire():
                # non-firing iteration: the replace host proposes nothing.
                return state, np.zeros(
                    (engine_ntemps, nwalkers), dtype=bool)
            self._reseed_firing = True
            # Reseed the hottest rung NOW -- BEFORE new_state=GFState(state,
            # copy=True) below, so ``work`` and ``band_sorter`` (built from
            # that copy) carry the reseed. Grandfathered: a direct clone, no
            # MH test. Replace then runs on temps < hottest only (the eligible
            # mask in run_proposal drops the hottest temp), so the hottest rung
            # keeps exactly this reseed. d_h/h_h are cold-only, so untouched;
            # a cloned cold column already satisfies the per-band caps.
            _sub = (getattr(state, "sub_states", None) or {}).get(
                self.branch_name)
            if _sub is not None and getattr(_sub, "tempered_initialized", False):
                _sub.reseed_cold_into_hottest(
                    perm=np.random.permutation(int(_sub.nwalkers)))
                logger.info(
                    "[GB_COLD_RESEED] %s: FIRING -- reseeded hottest rung "
                    "(%d walkers, permuted); replace passes=%d; every %s iters",
                    self.name, int(_sub.nwalkers),
                    self._cold_reseed_replace_passes(),
                    os.environ.get("GB_COLD_RESEED_EVERY"),
                )

        # Arm the per-band progressive leaf cap (search mode). The cap array
        # lives in ``state.band_info`` (HDF5-persisted); a fresh state
        # carries the -1 sentinel and is armed to ``leaf_cap_start`` here.
        # ``self._band_leaf_cap`` is a live numpy reference: the birth gate
        # in ``_run_rj_step`` reads it and ``_update_band_leaf_caps``
        # mutates it in place.
        self._band_leaf_cap = None
        self._cap_leaf_cap = None
        if self._leaf_cap_enabled and self.is_rj_prop:
            bi = state.sub_states[self.branch_name].band_info
            # The state's cap grid and the move's divisor must agree, or the
            # per-cell arrays and the per-cell indices mean different things.
            # (The resume guard in GBState catches a MISMATCHED STORE; this
            # catches a mis-wired move against a correct state.)
            _stored_cells = len(np.asarray(bi["cap_edges"])) - 1 if (
                "cap_edges" in bi) else self.num_bands
            if int(_stored_cells) != int(self.num_cap_cells):
                raise ValueError(
                    f"{self.name}: cap grid mismatch -- the move is built "
                    f"with cap_divisor={self.cap_divisor} "
                    f"({self.num_cap_cells} cap cells over "
                    f"{self.num_bands} sub-bands) but the state carries "
                    f"{_stored_cells} cap cells. Pass the SAME "
                    f"GBSettings.cap_divisor to the move builder and to "
                    f"GBState.initialize_band_information(cap_edges=...)."
                )
            # Same COUNT does not mean same GRID: a nested and a staggered
            # grid at the same divisor have identical lengths but shifted
            # edge values (GB_CAP_STAGGER). Compare values, not just size.
            # NOTE (overlap, 2026-08-23): cap_overlap_frac widens cell
            # SPANS only -- the stored edge array is identical at any
            # overlap, so resumes across an overlap change pass BY DESIGN
            # (that is the intended rewind workflow), and neither the
            # store nor band_info records a cell width or overlap value
            # that could mismatch. Enforcement semantics change from the
            # next propose on; the stored cap/iters/best arrays keep their
            # per-cell meaning unchanged.
            if "cap_edges" in bi and not np.allclose(
                np.asarray(bi["cap_edges"], dtype=float),
                _to_numpy(self.cap_edges), rtol=0.0, atol=1e-12,
            ):
                raise ValueError(
                    f"{self.name}: cap grid mismatch -- the move's cap "
                    f"edges (cap_stagger={self.cap_stagger}) differ in "
                    f"VALUE from the state's stored cap_edges at the same "
                    f"cell count. Pass the SAME GBSettings.cap_stagger "
                    f"(GB_CAP_STAGGER) to the move builder and to the "
                    f"state initialization; changing it on an existing "
                    f"store requires a fresh store."
                )
            _pw_arm = self._cap_per_walker
            ensure_leaf_cap_fields(bi, self.num_bands, per_walker=_pw_arm)
            ensure_cap_cell_fields(bi, self.num_cap_cells,
                               staggered=self.cap_stagger,
                               per_walker=_pw_arm)
            cap_arr = self._cap_state_arrays(bi)[0]
            if np.all(cap_arr < 0):
                cap_arr[:] = int(self.leaf_cap_start)
                # PER-WALKER: ``band_leaf_cap`` is a mirror at EVERY
                # divisor now (the gate reads the ``_w`` family), so it has
                # to be armed here too -- including on the band grid, where
                # the shared code leaves it to the gate array that no
                # longer exists.
                if _pw_arm or not self._cap_is_band_grid:
                    bi["band_leaf_cap"][:] = int(self.leaf_cap_start)
                # Overlap echo: geometry in FD bins (w = s/(1-p), core =
                # s - 2x; s = the median cap-cell stride -- uniform grids
                # have one stride, get_n grids vary per band).
                _ov_txt = ""
                if self.cap_overlap_frac > 0.0:
                    _p = self.cap_overlap_frac
                    _s_bins = float(np.median(
                        _to_numpy(self._cap_band_step))) / float(self.df)
                    _w_bins = _s_bins / (1.0 - _p)
                    _core_bins = 2.0 * _s_bins - _w_bins
                    _ov_txt = (
                        f", overlap {_p:g}: width {_w_bins:g} bins, "
                        f"core {_core_bins:g}"
                    )
                logger.info(
                    f"{self.name}: armed leaf cap at "
                    f"{int(self.leaf_cap_start)} for "
                    f"{cap_arr.shape[-1]} "
                    + ("cap cells " if (not self._cap_is_band_grid or _pw_arm)
                       else "bands ")
                    + f"(divisor {self.cap_divisor} over "
                    f"{self.num_bands} sub-bands"
                    + (", STAGGERED grid" if self.cap_stagger else "")
                    + (f", PER-WALKER x{cap_arr.shape[0]} walkers"
                       if _pw_arm else "")
                    + _ov_txt
                    + ")."
                )
            self._cap_leaf_cap = cap_arr
            # ``_band_leaf_cap`` stays the ARMED flag + the band-resolution
            # mirror the shutoff rule and the monitor read; every cap
            # decision reads ``_cap_leaf_cap``.
            self._band_leaf_cap = bi["band_leaf_cap"]
            self._mirror_band_leaf_cap(bi)
            self._log_per_walker_arm(cap_arr)
        elif self._leaf_cap_enabled and (
            self._cap_per_walker
            or not self._cap_is_band_grid
            or float(getattr(self, "cap_overlap_frac", 0.0) or 0.0) > 0.0
        ):
            # READ-ONLY cap reference for non-RJ moves: they never arm or
            # advance caps (the RJ branch above owns that), but their
            # in-model repeats move f0 and must respect the same occupancy
            # constraint through the CAP DRIFT GATE. Reference only -- no
            # arming, no mirroring, no counter updates here. At divisor 1
            # (+overlap) the band arrays ARE the cell arrays.
            bi = state.sub_states[self.branch_name].band_info
            if self._cap_per_walker:
                # Non-RJ moves read the SAME per-walker array the RJ move
                # arms; falling back to the 1-D mirror here would let an
                # in-model drift gate admit an entry against the ensemble
                # MAXIMUM allowance instead of the mover's own.
                if bi.get("cap_cell_leaf_cap_w") is not None:
                    self._cap_leaf_cap = bi["cap_cell_leaf_cap_w"]
            elif self._cap_is_band_grid:
                if bi.get("band_leaf_cap") is not None:
                    self._cap_leaf_cap = bi["band_leaf_cap"]
            elif bi.get("cap_cell_leaf_cap") is not None:
                self._cap_leaf_cap = bi["cap_cell_leaf_cap"]

        # Arm the per-(walker, band) search stage. Like the cap above this
        # is a LIVE reference into ``state.band_info`` -- the latch mutates
        # it in place and the store persists it -- plus the derived floor
        # table every enforcement site gathers from. Both are ``None`` with
        # the feature off, which is exactly what keeps the scalar path
        # bit-identical.
        self._arm_search_stage(state)

        # The persisted barren-band valve, adopted BEFORE anything reads it
        # (the RJ subset filter, the head's table ship) and before setup()'s
        # epoch install syncs against it. Designated move only; a no-op
        # after the first propose of the process.
        self._band_shutoff_adopt_early(state)

        # Run any move-specific setup.
        self.setup(model, state.branches)
        self.num_proposals += 1

        # ZERO-PEAK F-stat epoch (user ruling 2026-10-10): bookkeeping only.
        # AFTER setup() (the refit clock has advanced and a due fit has run --
        # one that found peaks clears this) and BEFORE the no-distribution
        # return below, which would silence the valve judge.
        if getattr(self, "_fstat_zero_peak_epoch", None) is not None:
            return self._propose_zero_peak_skip(
                model, state, engine_ntemps, nwalkers)

        # An RJ move without a proposal distribution (e.g. search/refit
        # variants whose setup() has not produced one yet) cannot run. Pure
        # in-model moves don't need one.
        if self.is_rj_prop and self.rj_proposal_distribution is None:
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        # ---- end of the verbatim prologue ---------------------------------
        fanout = self.fanout
        layout = fanout.layout
        branch = self.branch_name
        N = int(nwalkers)
        num_bands = len(self.band_edges) - 1

        if self.fanout_active:
            # the head's ACA must carry exactly its own walker block: every
            # flat (temp, walker, band) index below is computed against N
            # while the fills run against these rows (spec, ACA-width rule)
            self._check_block_aca_width(model.analysis_container_arr)
            # ``setup()`` above may have written a NEW epoch; the ranks open
            # those files from the shared filesystem on the very next message
            self._flush_epoch_artifacts(getattr(self, "_fstat_epoch", None))

        new_state = GFState(state, copy=True)
        assert new_state.log_like is not None

        # the copy's working branch: a view over new_state's sub-state arrays
        work = self._work_branch(new_state)
        band_temps_host = np.array(
            state.sub_states[branch].band_info["band_temps"], copy=True)
        self._ladder_clock = np.array(
            state.sub_states[branch].band_info["band_ladder_clock"], copy=True)

        self.mempool.free_all_blocks()

        # make sure all periodic parameters have been put into their range.
        # The FULL branch, ONCE, and BEFORE the slices are cut -- a rank
        # never wraps (it would wrap only its own block, and the head's
        # merge target would then hold unwrapped coordinates).
        work.coords[:] = self.periodic.wrap(
            {branch: work.coords[:].reshape(ntemps * nwalkers, nleaves_max, ndim)}
        )[branch].reshape(ntemps, nwalkers, nleaves_max, ndim)

        if self.use_prior_removal or self.rj_replace:
            keep_all_inds = False
        else:
            keep_all_inds = True

        # The rank stand-in for ``setup()``: the epoch THIS head just
        # installed (``_install`` sets ``_fstat_epoch``), which every rank
        # loads from the epoch directory -- never a fit.
        directive = {
            "epoch": getattr(self, "_fstat_epoch", None),
            "ctr_table": self._fstat_ctr_table_active() is not None,
        }

        # ONE scan schedule for the whole ensemble, drawn HERE on
        # ``model.random`` with N walkers and shipped per block. The draw is
        # the first ``model.random`` consumer inside ``run_proposal``, so a
        # rank that receives one consumes nothing for it.
        units = self.band_units if self.num_bands > 1 else 1
        _per_walker_start = bool(self.band_unit_start_per_walker) and units > 1
        _per_walker_dir = bool(self.band_unit_dir_per_walker) and units > 2
        _unit_starts, _unit_dirs = _draw_unit_scan_schedule(
            model.random, N, units, _per_walker_start, _per_walker_dir,
        )
        # The FULL N-walker schedule. Every rank ALSO logs its own block's
        # slice from inside ``run_proposal`` (rank-tagged there), so the head
        # prints TWO [GB_UNIT_SCAN] lines per propose -- this ensemble-wide
        # one, which is the one to read, and its own block's. Suppressing the
        # second would mean a new flag through ``run_proposal``'s Task 2
        # signature; the duplicate is the smaller cost.
        logger.info(
            _format_unit_scan_schedule(
                _unit_starts, _unit_dirs, units, name=self.name
            )
        )

        def _sched_block(w0, w1):
            """This block's slice of the ensemble scan schedule ``(starts, dirs)``."""
            starts = (_unit_starts if np.ndim(_unit_starts) == 0
                      else _unit_starts[w0:w1])
            dirs = (_unit_dirs if np.ndim(_unit_dirs) == 0
                    else _unit_dirs[w0:w1])
            return (starts, dirs)

        clock_vals = {
            "time": int(self.time),
            "num_proposals": int(self.num_proposals),
            "reseed_firing": bool(getattr(self, "_reseed_firing", False)),
            "temper_vertical": bool(getattr(self, "temper_vertical", False)),
            "branch_propose_count": int(
                type(self)._branch_propose_counts.get(branch, 0)),
            # The stage combine stamps gf_iteration on the HEAD's move only;
            # ranks never see a combine, so the F-stat refit clock would stop
            # advancing on them without this. Shipped as the raw stamp so a
            # rank's own _fstat_clock does the same change-detection the head
            # does, rather than trusting a pre-counted total.
            "gf_iteration": (None if getattr(self, "gf_iteration", None) is None
                             else int(self.gf_iteration)),
            # The stage profile / PE declarations live on the HEAD's move
            # object only; the ranks run their bodies under these values
            # (see GB_RANK_LIVE_ATTRS -- jobs 675-695 ran stage 3's
            # opt_snr 5 and prior births on one walker in four).
            "live_attrs": gb_rank_live_attrs(self),
        }
        # READ-ONLY copies: the head arms, advances and persists these, and
        # a rank must never see them move under it mid-propose.
        #
        # ``band_leaf_cap`` and ``rj_band_shutoff`` stay PER BAND and so are
        # shared by every rank verbatim. ``cap_leaf_cap`` is per band too --
        # UNTIL the per-walker mode gives it a walker axis, and then it must
        # be SLICED to the rank's block: a rank runs with
        # ``self.nwalkers = B`` and every cap lookup indexes with a
        # BLOCK-LOCAL walker index, so shipping the full N-row table would
        # score block-local walker 0 against global walker 0's allowance on
        # every rank. Silent -- the indices stay in range on every rank --
        # which is why the slice lives with the payload and not in the gate.
        # Same rule, same place, as ``_sched_block`` for the per-walker scan
        # schedule.
        _cap_table_full = self._cap_leaf_cap
        _cap_is_pw = np.ndim(_cap_table_full) == 2
        tables = {
            "band_leaf_cap": self._ro_table(self._band_leaf_cap),
            "rj_band_shutoff": self._ro_table(
                getattr(self, "_rj_band_shutoff", None)),
        }
        if not _cap_is_pw:
            tables["cap_leaf_cap"] = self._ro_table(_cap_table_full)
        _seed_base = int(fanout.clock.get("seed_base") or 0)
        # The head owns the "does this block run at all" decision: a rank
        # can never return early on its own without desynchronizing the
        # command count (and ``_temper_cadence_fire``'s shared census).
        #
        # THE GATE IS THE LEGACY'S OWN ``keep_all_inds`` GATE VARIABLES
        # (``use_prior_removal or rj_replace`` == ``not keep_all_inds``
        # above, verbatim from ``_propose_legacy``), applied per BLOCK.
        # Those moves act on ALIVE leaves only, so their ``BandSorter`` is
        # built ``coords[inds]`` (gbbands) -- a block with no alive source
        # gives a ZERO-SOURCE sorter, with nothing to propose on and nothing
        # to accept, which is exactly what a neutral reply reports (see the
        # NEUTRAL BLOCKS paragraph of this method's docstring).
        #
        # NOT the same set as the legacy's whole-ensemble early return
        # (``rj_replace or rj_removal_only``, see the empty-model early
        # returns above): that gate asks
        # "can this move run at all" and deliberately EXCLUDES
        # ``use_prior_removal``, because the search BIRTH move carries it
        # and must still run on a zero-leaf start (the 2026-08-13 defect).
        # Here the question is the narrower "does this block's alive-only
        # sorter have anything to act on", which is why the two differ.
        neutral = {}
        for _r in layout.compute_ranks:
            _w0, _w1 = layout.block_of(_r)
            neutral[_r] = bool(
                (self.use_prior_removal or self.rj_replace)
                and not np.any(work.inds[:, _w0:_w1]))

        # one-walker replica mode: every rank replicates the SAME walker but
        # statically owns a band range, so the head computes ONE static
        # split (by band count, or by the subclass's per-band weights) and
        # ships each rank its own range plus its replica identity.
        _replica = self._replica_active()
        _band_ranges = None
        if _replica:
            # SOURCE-WEIGHTED only under the opt-in routing knob. The weights
            # are the difference between ~50% and ~100% dispersal efficiency
            # (the galaxy is not uniform in frequency, so an equal-BAND-COUNT
            # split hands the low-f rank most of the load) -- but they also
            # change WHICH rank owns which band, and therefore which stream
            # proposes it. That is the only behaviour on this branch that
            # differs at a shape the legacy layout already accepted, namely
            # one-walker replica mode. Gating it here is what makes a
            # one-walker run bit-identical to ``dev`` with the knob unset.
            # TODO(gpu-routing): drop the conditional and always weight, when
            # GF_GPU_ROUTING's default flips (see ranks.GPU_ROUTING_ENV).
            _weights = (
                self._replica_band_weights(work)
                if bool(getattr(layout, "gpu_routing", False))
                else None
            )
            _band_ranges = replica_band_ranges(
                self.num_bands, layout.n_replicas, weights=_weights
            )
            # The band-range assignment, logged whenever it changes (the
            # source-weighted cut moves with births and deaths): the line
            # that shows the within-walker split is live, and the per-range
            # load it balances -- the G5 imbalance readout.
            if tuple(_band_ranges) != getattr(self, "_replica_ranges_logged", None):
                self._replica_ranges_logged = tuple(_band_ranges)
                _loads = ("" if _weights is None else
                          "; alive cold sources per range " + " / ".join(
                              str(int(np.sum(np.asarray(_weights)[a:b])))
                              for a, b in _band_ranges))
                logger.info(
                    "[GB_REPLICA %s] band split over R=%d replica(s) per walker "
                    "block (%s): %s%s", self.name, int(layout.n_replicas),
                    "source-weighted" if _weights is not None
                    else "equal band count",
                    ", ".join(f"replica {i} -> bands [{a}, {b})"
                              for i, (a, b) in enumerate(_band_ranges)),
                    _loads)

        def _common(rank, w0, w1):
            """Payload keys EVERY command needs (``_enter_rank_block``)."""
            # The shared tables plus THIS block's cap slice (per-walker
            # mode only; shared caps stay in ``tables`` untouched).
            _tab = tables if not _cap_is_pw else {
                **tables,
                "cap_leaf_cap": self._cap_table_for_block(
                    _cap_table_full, w0, w1),
            }
            # The per-(walker, band) stage family: SLICED to this block for
            # the same reason the cap is (see the comment above). Absent
            # keys simply mean the feature is off on this move, and the
            # rank's ``tables.get`` then installs None -- the scalar path.
            for _k, _t in (("snr_lim_table", self._snr_lim_table),
                           ("stage_table", getattr(self, "_stage_table", None)),
                           ("rj_band_shutoff_w",
                            getattr(self, "_rj_band_shutoff_w", None))):
                if _t is not None:
                    if _tab is tables:
                        _tab = dict(tables)
                    _tab[_k] = self._ro_table(
                        self._snr_lim_table_for_block(_t, w0, w1))
            return {
                "ntemps": int(ntemps),
                "nwalkers": int(w1 - w0),
                "keep_all_inds": keep_all_inds,
                "clock_vals": clock_vals,
                "tables": _tab,
                # distinct per rank AND per propose: a constant seed would
                # restart every rank's _temper_rng on the same stream every
                # iteration.
                #
                # ``None`` AT ONE COMPUTE RANK (fix round 5). There is no
                # rank to separate from there, and stamping a derived seed
                # made ``_make_temper_rng`` take a different branch than the
                # one ``_propose_legacy`` takes in the same configuration --
                # a live legacy-vs-orchestrator divergence on every run with
                # ``temper_vertical`` on. ``None`` falls the rank body
                # through to the SHARED ``gf_temper_seed_base`` derivation.
                "rank_seed": (
                    None if layout.is_single()
                    else int(derive_rank_seed(_seed_base, layout, rank))
                    + 1000003 * int(self.num_proposals)
                ),
                # one-walker replica mode: this rank's static band-range
                # ownership and its (index, count) identity; None otherwise.
                "band_range": (
                    None if _band_ranges is None
                    else _band_ranges[layout.replica_index(rank)]
                ),
                "replica": (
                    (layout.replica_index(rank), layout.n_replicas)
                    if _replica else None
                ),
            }

        # ---- command 1: gb_run_proposal (opens the session) ---------------
        def _payload_proposal(rank, w0, w1):
            """The ``gb_run_proposal`` payload of one rank's walker block."""
            payload = _common(rank, w0, w1)
            payload.update({
                "neutral": neutral[rank],
                # shipped for EVERY block, neutral included: the slice is
                # what sizes a neutral reply's d_h/h_h
                "state": slice_state(new_state, w0, w1, sub_states=[branch]),
                "directive": directive,
                "band_temps": band_temps_host,
                "ladder_clock": self._ladder_clock,
                "scan_schedule": _sched_block(w0, w1),
                "engine_ntemps": int(engine_ntemps),
                # Multi-pass replace: which candidate container THIS command
                # draws from. None for every other move and for a
                # single-pass replace, so the payload is unchanged there.
                "replace_pass_source": getattr(
                    self, "_replace_pass_source", None),
                # warm-start self refit: the head's epoch + container choice
                # for THIS propose (None off the warm moves / with it off)
                "warm_self": getattr(self, "_warm_self_directive", None),
                # GB parallel residual search: the head's adopted epoch
                # (None off rj_para_search_pe)
                "para_search": getattr(self, "_para_search_directive", None),
            })
            return payload

        replies_p, session = self._fanout_cmd(
            "gb_run_proposal", _payload_proposal, model)

        prop_counts_sum = np.zeros((2, ntemps, num_bands), dtype=np.int64)
        acc_counts_sum = np.zeros((2, ntemps, num_bands), dtype=np.int64)
        # the COLD rows kept per walker for the [GB_ACCEPT] decomposition:
        # (2, N, num_bands), row 0 = RJ, row 1 = in-model
        cold_prop = np.zeros((2, N, num_bands), dtype=np.int64)
        cold_acc = np.zeros((2, N, num_bands), dtype=np.int64)
        alive_per_temp = np.zeros(ntemps, dtype=np.int64)
        drift_max, at_cap_total = 0.0, 0
        # ``block_of`` IS NO LONGER A PARTITION (2026-09-23). At R > 1 the R
        # replicas of a block return the SAME ``[w0, w1)``, so which of these
        # reductions is correct depends on what the quantity means:
        #
        #   * BAND-DISJOINT per-rank counters (the propose/accept counts, the
        #     per-walker cold rows) must ACCUMULATE -- each replica reports
        #     only its own owned bands, so the sum over a group is the union.
        #     ``=`` would keep whichever rank came last and silently drop the
        #     rest of the band grid.
        #   * PER-WALKER quantities (the cold log-likelihood, the alive
        #     census) must come from ONE representative per block; summing
        #     them over replicas multiplies by R.
        for rank in layout.compute_ranks:
            w0, w1 = layout.block_of(rank)
            rep = replies_p[rank]
            _is_lead = layout.is_block_lead(rank) if hasattr(
                layout, "is_block_lead") else True
            # a neutral block replies with ZERO counters, so the sums and
            # the per-walker cold rows below are correct for it as they are
            prop_counts_sum += np.asarray(rep["prop_counts"], dtype=np.int64)
            acc_counts_sum += np.asarray(rep["acc_counts"], dtype=np.int64)
            _cold = np.asarray(rep["cold_counts"], dtype=np.int64)
            # ``+=``, not ``=``: band-disjoint across a block's replicas.
            # Identical to ``=`` at R == 1, where the array starts zeroed and
            # each slice is written exactly once.
            cold_prop[:, w0:w1] += _cold[0]
            cold_acc[:, w0:w1] += _cold[1]
            if _is_lead:
                # Each replica's sorter still carries the head's stale copies
                # of its group-mates' bands, so every replica reports the
                # WHOLE block's alive count -- summing them inflated this log
                # line by exactly R in one-walker replica mode.
                alive_per_temp += np.asarray(rep["alive_per_temp"], dtype=np.int64)
            drift_max = max(drift_max, float(rep["drift"] or 0.0))
            at_cap_total += int(rep["rj_at_cap"] or 0)
            if neutral[rank] or not _is_lead:
                continue  # zeros are "nothing happened", not this block's ll
            new_state.log_like[0, w0:w1] = np.asarray(rep["log_like_cold"])
        logger.info(
            "Alive sources per temp after run_proposal (all blocks): %s; "
            "max block drift %.3e; rj rows at cap %d",
            alive_per_temp.tolist(), drift_max, at_cap_total,
        )

        # ---- VERTICAL-SWAP LADDER CENSUS, POOLED OVER THE BLOCKS ---------
        # Each rank banked its own (num_bands, ntemps - 1) counts per repeat
        # inside its in-model loop (``_vertical_ladder_bank``) and shipped
        # them in the propose reply. They are summed HERE and nowhere else.
        #
        # ⚠ WHY THE HEAD AND NOT THE RANK. ``band_temps`` has a band axis
        # and NO walker axis -- one ladder per band, shared by every walker.
        # Four ranks each adapting from their own single walker would write
        # four different ladders for the same band and the merge would
        # silently keep one. That is the rule the permuted path already
        # states at its own ``_adapt_band_temps`` call, and it is what the
        # user asked for: "adapt the temperature rungs based on the swaps
        # accepted across the 4 walkers" (2026-09-25).
        #
        # A block that ran no vertical sweep replies None -> treat as zeros.
        _vert_acc = np.zeros((num_bands, ntemps - 1), dtype=np.int64)
        _vert_prop = np.zeros((num_bands, ntemps - 1), dtype=np.int64)
        _vert_wanted = np.zeros(ntemps - 1, dtype=np.int64)
        for rank in layout.compute_ranks:
            rep = replies_p[rank]
            if rep.get("vert_ladder_wanted") is not None:
                _vert_wanted += np.asarray(rep["vert_ladder_wanted"], dtype=np.int64)
            _vp, _va = rep.get("vert_ladder_prop"), rep.get("vert_ladder_acc")
            if _vp is None or _va is None:
                continue
            # Band-disjoint across a block's replicas, walker-summed across
            # blocks: SUM is right in both layouts, exactly as it is for the
            # permuted band_swaps_* counters below.
            _vert_prop += np.asarray(_vp, dtype=np.int64)
            _vert_acc += np.asarray(_va, dtype=np.int64)

        # TEMPERING
        self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
        self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)

        # Zero counters when the gate does not fire: ``accumulate_swaps``
        # still runs below, exactly as it does in ``_propose_legacy``.
        band_swaps_accepted = np.zeros((num_bands, ntemps - 1), dtype=np.int64)
        band_swaps_proposed = np.zeros((num_bands, ntemps - 1), dtype=np.int64)

        # Safety for the temper relocation (user ruling 2026-08-14: swaps
        # run inside rj_prior_removal, not the fstat-birth move): a move
        # designated as the swap carrier whose gate can never fire must
        # SAY so -- a silently frozen temperature ladder is a correctness
        # bug, not a tuning choice.
        if (
            self.run_swaps
            and (self.temperature_control is None or self.ntemps <= 1)
            and not getattr(self, "_run_swaps_skip_warned", False)
        ):
            self._run_swaps_skip_warned = True
            logger.warning(
                "%s: run_swaps=True but tempering cannot run "
                "(temperature_control=%s, ntemps=%d) -- band-temperature "
                "swaps are NOT happening through this move.",
                self.name,
                "set" if self.temperature_control is not None else "None",
                self.ntemps,
            )
        # ---- command 2: gb_run_tempering (head decides, once) -------------
        if (
            self.temperature_control is not None
            and self.ntemps > 1
            and (
                (
                    self.time % 1 == 0
                    and (self.is_rj_prop or self.swap_on_in_model)
                    and self.run_swaps
                    # cadence LAST: only consumes the per-branch budget when
                    # every other gate already passed (see _temper_cadence_fire).
                    and self._temper_cadence_fire()
                )
                # reseed+replace combined proposal (v9): the firing iteration
                # ALWAYS ends on a fancy (permuted) swap round -- "make sure it
                # does this" -- regardless of the move's normal run_swaps /
                # cadence gate. run_swaps False short-circuits before
                # _temper_cadence_fire, so its counter is not touched here.
                or getattr(self, "_reseed_firing", False)
            )
        ):
            st_temp = time.perf_counter()
            # the per-propose start class, drawn on the head so every block
            # sweeps the same band classes in the same order
            _units_t = self.band_units if self.num_bands > 1 else 2
            tmp_start = int(np.random.randint(_units_t))

            def _payload_temper(rank, w0, w1):
                """The ``gb_run_tempering`` payload of one rank's walker block."""
                payload = _common(rank, w0, w1)
                payload.update({
                    "session": session,
                    "band_temps": band_temps_host,
                    "tmp_start": tmp_start,
                })
                return payload

            replies_t, _ = self._fanout_cmd(
                "gb_run_tempering", _payload_temper, model)
            _t_drift = 0.0
            for rank in layout.compute_ranks:
                w0, w1 = layout.block_of(rank)
                rep = replies_t[rank]
                # Band-disjoint across a block's replicas -> SUM is the union
                # (the swap counters have a band axis, not a walker axis).
                band_swaps_accepted += np.asarray(
                    rep["band_swaps_accepted"], dtype=np.int64)
                band_swaps_proposed += np.asarray(
                    rep["band_swaps_proposed"], dtype=np.int64)
                _t_drift = max(_t_drift, float(rep["drift"] or 0.0))
                # ...but the cold lnL is PER WALKER, so take one
                # representative per block rather than letting the last
                # replica win (see the reduction note in the propose merge).
                _is_lead = layout.is_block_lead(rank) if hasattr(
                    layout, "is_block_lead") else True
                if neutral[rank] or not _is_lead:
                    continue
                new_state.log_like[0, w0:w1] = np.asarray(rep["log_like_cold"])
            # TODO(Task 3 fix round): ``census`` is None in every reply today
            # (run_tempering's GB_TEMPER_SKIP_EMPTY census is a local), so
            # the pooled [GB_TEMPER_SKIP] line cannot be built here yet.

            # ONE ladder, adapted ONCE from the POOLED swap counters --
            # exactly the in-process call at the end of ``run_tempering``. A rank
            # never adapts (it passes adapt_band_temps=False): the band ladder
            # has no walker axis, so per-rank adaptation would diverge silently.
            # THE MODULE-LEVEL ``cp``, which is what ``_adapt_band_temps``
            # itself uses (``cp.maximum`` / ``cp.diff`` / ``cp.exp`` on these
            # very arrays): on a cupy box the ladder step must run on the
            # device the legacy ran it on, and mixing a ``self.xp`` (numpy)
            # array into those calls is the module-cp-vs-force_backend trap.
            _band_temps = cp.asarray(band_temps_host)
            self._adapt_band_temps(
                _band_temps,
                cp.asarray(band_swaps_accepted),
                cp.asarray(band_swaps_proposed),
            )
            band_temps_host = np.array(_to_numpy(_band_temps), copy=True)
            _ladder_adapted = True
            logger.info(
                "Runtime of %s tempering is %s seconds (max block drift "
                "%.3e).", self.name,
                round(time.perf_counter() - st_temp, 3), _t_drift,
            )
        else:
            _ladder_adapted = False

        # ---- LADDER ADAPTATION FROM THE VERTICAL SWAPS -------------------
        # THE HOLE THIS CLOSES. ``_adapt_band_temps`` is reachable from
        # exactly one place, the permuted-swap block above, so
        # GB_RUN_FANCY_TEMPERING=0 does not merely stop those swaps -- it
        # FREEZES THE LADDER for the whole run, silently. Measured on the
        # job-621 checkpoint: all 1232 bands still carried one identical
        # 1.2-geometric ladder after a full in-model block, and every
        # band_swaps_* counter was zero.
        #
        # ``_vertical_adapt_ladder`` already existed for this and was wired
        # into ``_propose_legacy`` only -- the same fan-out gap the in-model
        # GROUP rule had. Here it runs on the POOLED counts, so the ladder
        # is steered by the swaps accepted across all four walkers.
        #
        # Only when the permuted path did NOT already adapt this propose:
        # both routes call the same ``_adapt_band_temps`` on the same array,
        # and adapting twice in one propose would take two ladder steps for
        # one measurement.
        self._warn_untried_pairs(_vert_wanted, _vert_prop + band_swaps_proposed)
        if not _ladder_adapted and int(_vert_prop.sum()) > 0:
            self._vert_ladder_prop = _vert_prop
            self._vert_ladder_acc = _vert_acc
            _bt = cp.asarray(band_temps_host)
            if self._vertical_adapt_ladder(_bt):
                band_temps_host = np.array(_to_numpy(_bt), copy=True)
            self._vertical_ladder_reset()

        # ---- command 3: gb_finish (write back, rebuild, close) ------------
        # ⚠ THE PER-WALKER VALVE NEEDS THIS TOO, EVEN WITH CAPS OFF.
        # ``cap_stats`` is the only place a (nwalkers, nbands) cold lnL is
        # assembled on the head -- every block ships its rows and they are
        # concatenated on the walker axis below. The per-(walker, band) RJ
        # shutoff valve consumes exactly that array.
        #
        # Gating the request on ``_band_leaf_cap is not None`` meant that
        # with LEAF CAPS OFF -- this run, GB_LEAF_CAP_START empty -- the
        # ranks were never asked, nothing was stashed, and
        # ``_shutoff_band_lls`` fell through to ``_cap_stats_local`` ON THE
        # HEAD. That routine is rank-LOCAL (its docstring: "compute the
        # block and hand the head the pieces"), so on the head it returns
        # ONE block: a (1, nbands) statistic against a (nwalkers, nbands)
        # valve, which is the shape check that killed the run:
        #
        #   RuntimeError: rj_fstat_search: the per-walker RJ valve received
        #   a (4, 1232) cold census and a (1, 1232) lnL statistic
        #
        # Only reachable once rj_fstat_search -- the single designated
        # ``leaf_cap_update`` move -- completes a propose, which is why it
        # survived several runs that died earlier in the cycle.
        want_cap_stats = bool(
            self.leaf_cap_update
            and (self._band_leaf_cap is not None
                 or self._search_shutoff_per_walker))

        def _payload_finish(rank, w0, w1):
            """The ``gb_finish`` payload of one rank's walker block."""
            payload = _common(rank, w0, w1)
            payload.update({
                "session": session,
                "want_cap_stats": want_cap_stats,
            })
            return payload

        replies_f, _ = self._fanout_cmd("gb_finish", _payload_finish, model)

        sub = new_state.sub_states[branch]
        band_counts = np.zeros((ntemps, N, num_bands), dtype=int)
        # neutral blocks keep the log_like they came in with
        log_like_final = np.array(new_state.log_like[0], copy=True)
        cap_rows, fallback_rows = [], 0
        # Each block's WHOLE branch slice is rewritten from its reply (a
        # block owns its walkers' coords and inds outright -- there is no
        # cross-walker coupling in either array), so the head ends the
        # propose with exactly what ``_propose_legacy`` would hold: the
        # repacked alive leaves AND the sorter's rejected-birth fill in the
        # dead slots (fix round 4; see the copy site in ``_gb_serve_finish``).
        # A NEUTRAL block writes nothing: it ran nothing, so the coords the
        # head sliced for it are already its state and its ``inds`` are
        # all-False -- which is exactly what made it neutral.
        #
        # ONE-WALKER REPLICA MODE. Every rank replicates the SAME walker
        # column, so there are no blocks to concatenate: each rank's reply is
        # authoritative only for the sources in ITS bands, and the four column
        # writes below would have each rank overwrite the others' work with its
        # own stale copy. The branch merge is by owned PHYSICAL SOURCE
        # (``_replica_merge_finish`` after the loop, ``d_h``/``h_h`` carried
        # along with it), ``band_counts`` / ``log_like_final`` come from the
        # ``gb_sync`` round below (the only place the merged branch exists),
        # and ``cap_stats`` takes the HEAD's row alone -- every rank computed
        # that statistic for the same single walker, so concatenating R of them
        # would hand the cap gate R rows for N = 1.
        _peak_cells_folded = 0
        for rank in layout.compute_ranks:
            w0, w1 = layout.block_of(rank)
            rep = replies_f[rank]
            fallback_rows += int(rep.get("fstat_ctr_fallback_rows") or 0)
            # Cap statistics come back for EVERY block, a neutral one
            # included (with no sources its rows are the residual-window
            # values, which is what the legacy computes for an empty
            # walker), so the walker-axis concatenation is always N rows.
            _stats = rep.get("cap_stats")
            # Replica mode: ONE row set per walker BLOCK, from its lead (the
            # R replicas computed the same statistic for the same walkers).
            # ``rank == head_rank`` was the same thing at one block and kept
            # a single block's rows at several -- a (1, nbands) statistic
            # against the per-walker valve's (N, nbands) census.
            if _stats is not None and not (
                    _replica and not self._replica_is_lead(layout, rank)):
                cap_rows.append(_stats)
            if neutral[rank]:
                continue
            if not _replica:
                work.coords[:, w0:w1] = np.asarray(rep["block_coords"])
                work.inds[:, w0:w1] = np.asarray(rep["block_inds"])
                # GB_CHOL_CACHE source IDs ride with the block; a reply
                # without them leaves the block without IDs, never stale ones
                if getattr(sub, "source_uid", None) is not None:
                    _uid = rep.get("block_source_uid")
                    sub.source_uid[:, w0:w1] = (
                        -1 if _uid is None else np.asarray(_uid))
                if getattr(sub, "d_h", None) is not None:
                    sub.d_h[w0:w1] = np.asarray(rep["d_h"])
                    sub.h_h[w0:w1] = np.asarray(rep["h_h"])
                band_counts[:, w0:w1] = np.asarray(rep["band_counts"])
                log_like_final[w0:w1] = np.asarray(rep["log_like_final"])
            if rep.get("band_dof") is not None:
                self._band_dof = rep["band_dof"]
            # ---- fold this block's cold-lnL peak into the global one ----
            # Every compute rank runs its own walker block, so without
            # this only the head's walkers ever reached the peak and the
            # rest fell back to the single mid-cycle cap_stats sample --
            # which is cause 3 of the 9c80faf7 defect, unfixed for them.
            # Folded here, BEFORE _update_search_band_shutoff consumes the
            # peak below. A neutral block ships -inf and the maximum is a
            # no-op, so it needs no special case.
            _rp = rep.get("cold_lnl_peak")
            if _rp is not None:
                _rp = np.asarray(_rp, dtype=np.float64)
                _gv = cold_band_lnl(new_state, self.branch_name)
                if _gv is not None and _rp.shape == (w1 - w0,
                                                     _gv.peak.shape[1]):
                    np.maximum(_gv.peak[w0:w1], _rp, out=_gv.peak[w0:w1])
                    _peak_cells_folded += int(np.isfinite(_rp).sum())
                elif _gv is not None:
                    logger.warning(
                        "[GB_GATE %s] block %d:%d shipped a %s cold-lnL "
                        "peak against a %s global one; NOT folded, so "
                        "those walkers fall back to the single "
                        "per-iteration sample.", self.name, w0, w1,
                        _rp.shape, _gv.peak.shape)
        if _replica:
            self._replica_merge_finish(
                work, sub, replies_f, layout, _band_ranges)
        self._fstat_ctr_fallback_rows = fallback_rows
        # NOTE: ``rj_split`` / ``replace_census`` now ride back in the
        # replies (each rank stashes its census before the report site
        # clears it). Pooling them into one head line is a follow-up; each
        # rank already logs its own.

        # the alive writes above moved the sub-state's cold row; the main
        # (engine) state mirrors it (``_write_back_state`` does this per
        # block on a rank, over its own slice)
        self._sync_cold_row(new_state)

        # ---- command 4: gb_sync (replica mode only) -----------------------
        # The merged branch above exists ONLY here, and no replica's residual
        # reflects it yet (each rank reconciled per unit against what the
        # others told it, and ``gb_finish`` skipped the authoritative
        # rebuild). Ship it back to every rank: each one rebuilds its residual
        # from it and reports the one-walker ``log_like`` / ``band_counts``
        # and a hash of the rebuilt residual. The HEAD's reply is the one the
        # state takes -- every rank computes the same thing from the same
        # branch, and the hashes are the cross-check that says so.
        #
        # A NEUTRAL block is told so and answers without a rebuild: a neutral
        # ``gb_run_proposal`` returns before taking the propose's non-GB
        # residual snapshot, so there is nothing to rebuild against (and
        # nothing ran). The command still goes to EVERY rank (the fan-out
        # addresses all of them); it is skipped only when every block is
        # neutral. Before 2026-10-15 ONE neutral block skipped it for all of
        # them, which at several blocks left the live blocks' log_like and
        # band counts unset.
        if _replica and not all(neutral[r] for r in layout.compute_ranks):
            def _payload_sync(rank, w0, w1):
                """The ``gb_sync`` payload of one rank (the merged block slice)."""
                payload = _common(rank, w0, w1)
                payload.update({
                    "neutral": bool(neutral[rank]),
                    "merged_state": slice_state(
                        new_state, w0, w1, sub_states=[branch]),
                })
                return payload

            replies_s, _ = self._fanout_cmd("gb_sync", _payload_sync, model)
            self._replica_apply_sync(
                replies_s, layout, log_like_final, band_counts, neutral=neutral)

        # The cap gate's statistic is an N-walker max, so it needs a row per
        # walker: concatenate the blocks on the walker axis.
        cap_stats = None
        if cap_rows:
            # ``dof`` / ``band_dof`` / ``is_cells`` describe the band (or cap
            # cell) GRID, not the walkers -- ``_cap_stats_local`` derives them
            # from the residual-window geometry, which is identical on every
            # block -- so taking them from the first row is exact. Checked
            # rather than trusted: a walker-dependent value here would gate
            # every band on ONE block's geometry, silently.
            _ref = cap_rows[0]
            for _s in cap_rows[1:]:
                if (bool(_s["is_cells"]) != bool(_ref["is_cells"])
                        or np.shape(_s["dof"]) != np.shape(_ref["dof"])
                        or np.shape(_s["band_dof"]) != np.shape(
                            _ref["band_dof"])):
                    raise RuntimeError(
                        f"{self.name}: the blocks disagree on the cap "
                        "statistic's grid (is_cells / dof shapes); those "
                        "fields are walker-free by construction, so this is "
                        "a per-rank geometry mismatch, not a merge choice."
                    )
            cap_stats = {
                "band_lls": np.concatenate(
                    [np.asarray(s["band_lls"]) for s in cap_rows], axis=0),
                # the per-walker valve's GAIN (user ruling 2026-10-10): each
                # block formed it from ITS OWN data term and residual, so the
                # rows concatenate like ``band_lls``; one block without it
                # (no data term there) leaves no N-walker gain -> valve inert
                "band_gain": (
                    np.concatenate(
                        [np.asarray(s["band_gain"]) for s in cap_rows], axis=0)
                    if all(s.get("band_gain") is not None for s in cap_rows)
                    else None),
                "lls": np.concatenate(
                    [np.asarray(s["lls"]) for s in cap_rows], axis=0),
                "dof": cap_rows[0]["dof"],
                "band_dof": cap_rows[0]["band_dof"],
                "is_cells": bool(cap_rows[0]["is_cells"]),
            }

        # High-f band shutoff tick — OCCUPANCY-based (user key change
        # 2026-08-15), once per iteration on the designated move.
        #
        # POSITION IS LOAD-BEARING: immediately after the write-back merge,
        # which is the first moment ``new_state``'s branch reflects THIS
        # propose's births and deaths. Ticking any earlier reads the
        # PRE-propose occupancy and can shut off — and, under the full RJ
        # freeze, trap a source in — a band on the very iteration it stopped
        # being barren. The MAX is over ALL N walkers, which is why this is
        # head work and not a per-block reduction.
        #
        # Guarded, because a diagnostic must not kill a propose — but the
        # guard LOGS. A silent one is what made the original defect survive
        # 57 iterations and 26 job launches without a single line of evidence.
        try:
            if self._band_shutoff_enabled():
                self._update_band_shutoff(
                    self._band_occupancy_cold_max(new_state), new_state)
        except Exception:
            logger.warning(
                "%s: band-shutoff tick failed this propose; the valve is "
                "NOT running (streaks are frozen wherever they stood)",
                self.name, exc_info=True)

        et_all = time.perf_counter()
        logger.info(f"Full runtime of {self.name} is {round(et_all - st_all, 3)} seconds.")
        num_active_leaves = work.inds[0].sum(axis=-1)
        logger.info(f"Number of active leaves in cold chain after proposal: {num_active_leaves}")

        self.time += 1

        # prop/acc counts: row 0 = RJ, row 1 = in-model; band_info wants
        # (num_bands, ntemps). The replies are ALREADY summed over each
        # block's walkers, so the head's sum over ranks is the N-walker
        # total and only the transpose is left.
        sub.band_info["band_temps"][:] = band_temps_host
        sub.advance_ladder_clock(_vert_prop + band_swaps_proposed)
        sub.band_info["band_num_binaries"][:] = band_counts
        sub.accumulate_proposals(
            prop_counts_sum[0].T,
            acc_counts_sum[0].T,
            is_rj=True,
        )
        sub.accumulate_proposals(
            prop_counts_sum[1].T,
            acc_counts_sum[1].T,
            is_rj=False,
        )
        # permuted swaps (run_tempering) and vertical ones: the store holds
        # what was tried between two rungs, by whichever move
        sub.accumulate_swaps(
            band_swaps_proposed + _vert_prop, band_swaps_accepted + _vert_acc)

        # the final residual rebuild happened per block inside gb_finish;
        # every engine rung carries the cold-chain value
        new_state.log_like[:] = log_like_final[None, :]

        # Per-band progressive leaf caps advance AFTER the final residual
        # rebuild so the convergence metric sees the accepted state. Only
        # the designated updater move (one RJ move per iteration) advances
        # the counters; every cap-enabled RJ move enforces the gate.
        if self._band_leaf_cap is not None and self.leaf_cap_update:
            # EVERY block ships its cap rows (a neutral one included), so
            # ``cap_stats`` is the full N-walker statistic and the gate runs
            # on every propose -- there is no neutral-block skip any more.
            self._update_band_leaf_caps(
                model, new_state, band_counts, precomputed=cap_stats)
        elif cap_stats is not None and self.leaf_cap_update:
            # CAPS OFF: the gate above is the usual writer of the valve's
            # stash, so with no caps nothing stamps it and the valve would
            # re-derive the statistic head-locally and get one block. Stash
            # the assembled N-walker array here instead. The cap gate
            # itself stays OFF -- this only hands over a number that was
            # already computed and shipped.
            self._stage_band_lls = np.array(cap_stats["band_lls"], copy=True)
            self._stage_band_gain = (
                None if cap_stats["band_gain"] is None
                else np.array(cap_stats["band_gain"], copy=True))
            self._stage_band_lls_stamp = int(
                getattr(self, "num_proposals", 0))

        # The per-(walker, band) search stage rides the SAME ownership rule
        # as the caps (``leaf_cap_update`` = the one designated updater per
        # iteration): a second updater would double-advance the streak and
        # promote every occupied band in half the intended patience.
        if self.leaf_cap_update:
            self._update_search_stages(new_state, band_counts)
            self._fold_local_cold_peak(new_state)
            self._update_search_band_shutoff(model, new_state, band_counts)

        accepted = np.zeros((engine_ntemps, N), dtype=bool)

        num_active_sources = work.inds.sum(axis=-1)[0]
        logger.info(f"Current number of active sources in cold chain is {num_active_sources}")

        # ACCEPTANCE RATES for this propose, split RJ vs in-model, cold chain
        # (temp 0) and all-temperature, from the POOLED counters.
        try:
            _pc, _ac = prop_counts_sum, acc_counts_sum

            def _rate(row, cold_only):
                """``(acceptance rate, proposals)`` of count row 0 (RJ) or 1 (in-model)."""
                pr = _pc[row][0] if cold_only else _pc[row]
                ac = _ac[row][0] if cold_only else _ac[row]
                tot = float(pr.sum())
                return (float(ac.sum()) / tot if tot > 0 else float("nan"), tot)

            (rj_c, rj_cn), (rj_a, rj_an) = _rate(0, True), _rate(0, False)
            (im_c, im_cn), (im_a, im_an) = _rate(1, True), _rate(1, False)
            logger.info(
                "[GB_ACCEPT %s] rj cold %.4f (n=%.0f) all %.4f (n=%.0f) | "
                "in-model cold %.4f (n=%.0f) all %.4f (n=%.0f)",
                self.name, rj_c, rj_cn, rj_a, rj_an, im_c, im_cn, im_a, im_an,
            )
            # PER-WALKER cold in-model decomposition (shard-bug hunt
            # 2026-08-12), now also the walker-BLOCK readout: a rate that
            # collapses on one block's columns convicts that rank.
            with np.errstate(invalid="ignore", divide="ignore"):
                _im_w = cold_acc[1].sum(axis=-1) / cold_prop[1].sum(axis=-1)
            logger.info(
                "[GB_ACCEPT %s] in-model cold PER WALKER: %s",
                self.name, np.array2string(_im_w, precision=3),
            )
        except Exception as exc:  # never break a propose for a log line
            logger.debug("[GB_ACCEPT %s] skipped: %r", self.name, exc)

        # [FSTAT_CTR] propose-end total of lookup-miss fallback rows, summed
        # over the blocks.
        if (self.is_rj_prop and getattr(self, "rj_fstat_dist_birth", False)
                and not self.rj_replace):
            _tbl = self._fstat_ctr_table_active()
            logger.info(
                "[FSTAT_CTR %s] propose total: mode=%s (%s), "
                "fallback-computed rows %d", self.name,
                (("perrow (unit-cache)" if self._perrow_unit_cache()
                  else "perrow (table bypassed, per-round)")
                 if self._rj_birth_perrow()
                 else self._fstat_ctr_mode()),
                f"{int(_tbl['f0_mHz'].shape[0])}-node table"
                if _tbl is not None else "per-unit hoist",
                int(getattr(self, "_fstat_ctr_fallback_rows", 0)),
            )

        # Stage-timing breakdown. The head's line is the PROLOGUE's timer
        # against the head's propose wall clock -- its legacy meaning -- and
        # ``_fanout_cmd`` restores it after every command precisely so this
        # stays true (a body binds ``_prop_timer`` to its rank session's
        # timer). Under fan-out the head's own stage spans therefore live on
        # the session timer and land in the per-rank line below, which
        # leaves ``untracked`` here carrying the worker wait and transport;
        # fanout.py's [FANOUT] line carries the load balance.
        logger.info(
            "[GB_TIMING %s] %s",
            self.name,
            tm.report(time.perf_counter() - st_all),
        )
        for rank in layout.compute_ranks:
            _snap = (replies_f.get(rank) or {}).get("timing") or {}
            _stages = _snap.get("stages") or {}
            if not _stages:
                continue
            _text = " ".join(f"{k}={v:.3f}s" for k, v in
                             sorted(_stages.items(), key=lambda kv: -kv[1]))
            # The HEAD's own block is the only per-rank line the head's log
            # file can carry, and under fan-out it is where the head's real
            # stage breakdown went (the INFO line above degenerates to
            # ``untracked``). Promote it so the [GB_TIMING] parsers keep a
            # meaningful line at default verbosity. The workers' rows stay
            # DEBUG: a worker prints no [GB_TIMING] line of its own (see the
            # note in ``_gb_serve_finish``), so these are the only copies --
            # promoting all of them would multiply the head's line by
            # n_compute every propose for no new head-side signal.
            if self.fanout_active and rank == fanout.rank:
                logger.info("[GB_TIMING %s head r%s] %s",
                            self.name, rank, _text)
            else:
                logger.debug("[GB_TIMING %s r%s] %s", self.name, rank, _text)

        return new_state, accepted

    def _propose_legacy(self, model, state):
        """The single-process propose: the whole ensemble in this process.

        This move's pre-port ``propose``, kept byte-identical as the parity
        reference for :meth:`_propose_orchestrated` (whose prologue is this
        one's). Taken with no fan-out installed or at one compute rank
        (``fit.sample()``, tests, tutorials); the multi-rank 9mo / 12mo runs
        never take it. In order: the per-propose timer and stashes, the
        tempering-cadence tick, the early returns (no sources to act on),
        the cap arming, the per-walker valve bind (:meth:`_arm_search_stage`),
        the early valve adopt, ``setup()`` (the F-stat fit or epoch load), the
        zero-peak skip and the no-distribution return; then the
        :class:`BandSorter` build, :meth:`run_proposal` (plus the in-model
        group passes or the cold-reseed passes), the permuted tempering
        swaps (:meth:`run_tempering`) when the gate fires, the write-back,
        the empty-band valve tick, the residual rebuild, and the propose-end
        bookkeeping (vertical-swap ladder adaptation, cap gate / stage latch
        / per-walker valve judge on the designated move, census lines).

        Args:
            model (eryn.model.Model): Carrier of sampler information.
            state (GFState): Current state of the sampler.

        Returns:
            tuple[GFState, np.ndarray]: The new state and the bool
            ``(ntemps, nwalkers)`` accepted mask.
        """

        st_all = time.perf_counter()
        # LADDER DEBUG: one [GB_LADDER] line per propose (reset the latch).
        self._ladder_dbg_fired = False

        # Per-propose stage timing (GPU-efficiency diagnosis): one INFO line
        # per propose with the sorted stage breakdown. GB_PROP_TIMING_SYNC=1
        # synchronizes the CURRENT device at every span boundary so device
        # work is attributed to the launching stage; =all drains every run
        # device, which is what a multi-GPU box needs before any sub-stage
        # number can be trusted (see _prop_timer_sync_fn and the
        # _FSTAT_CTR_SUBSTAGES note). =0 (default) adds no sync at all.
        _tm_sync = None
        if self.backend.uses_cupy:
            _tm_sync = _prop_timer_sync_fn(
                self.xp,
                getattr(model.analysis_container_arr, "gpus", None),
                os.environ.get("GB_PROP_TIMING_SYNC", "0"),
            )
        self._prop_timer = tm = _ProposeTimer(sync_fn=_tm_sync)
        # PER-PROPOSE TRANSIENT, not move state. The cold-band-lnL arrays
        # are owned by the GB SUB-STATE (band_info); this is only a view
        # over them, resolved once per propose and dropped at the end,
        # exactly like ``_prop_timer`` above. Stashing it here rather than
        # threading ``state`` through _run_band_unit -> _run_in_model_repeats
        # keeps the plumbing to one line while leaving ownership with the
        # sub-state -- which is what makes the PURE in-model moves able to
        # observe at all (the valve is not live on them, so they have no
        # other route to the arrays).
        self._cold_lnl_view = cold_band_lnl(state, self.branch_name)
        # SINGLE-PROCESS block peak. Under the fan-out every rank (the head
        # included) re-allocates this per session from its own slice, and
        # the head folds the blocks back from the replies; without the
        # fan-out there is no serve and no reply, so the whole ensemble is
        # one block starting at w0 = 0 and the fold below is local.
        # Sized from ``state``, NOT ``self.nwalkers`` -- that attribute is
        # first assigned further down this method and does not exist on a
        # first propose (the 2026-09-27 VGB relaunch crash).
        self._cold_lnl_block_peak = self._alloc_cold_peak_from_state(state)
        # the valve's data term is recomputed once in every propose
        self._valve_dd = None
        # Tempering-cadence census: every propose of this branch ticks the
        # shared counter (see _temper_cadence_fire).
        GBSpecialBase._branch_propose_counts[self.branch_name] = (
            GBSpecialBase._branch_propose_counts.get(self.branch_name, 0) + 1
        )
        # [GB_ACCEPT rj-split] per-propose class counters + the per-band
        # birth-accept tally feeding the high-f barren-band shutoff
        # (user requests 2026-08-14). Both consumed in the propose-end
        # summary block.
        self._rj_split = {} if self.is_rj_prop else None
        # [FSTAT_CTR] per-propose census of lookup-miss fallback rows (the
        # live-cap reserve rows computed per round instead of at unit open);
        # bumped in _fstat_ctr_lookup, reported in the propose-end summary.
        self._fstat_ctr_fallback_rows = 0
        # (Band-shutoff bookkeeping is occupancy-based as of 2026-08-15 —
        # measured at propose end from the cold-chain state; no per-round
        # accumulator needed.)
        # SubBandBuffer cache: one allocation per signature, units rebind in
        # place. GB_BUFFER_PERSIST=1 (default) keeps the cached buffers
        # ACROSS proposals -- construction (thousands of per-cell container
        # builds, ~16 s at full band) happens once per signature per RUN and
        # later proposals only refill/rebind. GB_BUFFER_PERSIST=0 restores
        # the July proposal-scoped contract (drop + pool sweep at every
        # proposal exit) for memory-tight multi-branch runs where the other
        # modules need the buffers' GPU memory between GB proposals.
        if (os.environ.get("GB_BUFFER_PERSIST", "1") != "1"
                or getattr(self, "_prop_buffer_cache", None) is None):
            self._prop_buffer_cache = {}
        self._prop_buffer_builds = 0

        pin_main_device(self.xp, model.analysis_container_arr.gpus)
        # Run-time source of truth is the ACA that arrives with the model:
        # refresh the domain quantities and re-bind the parent engine (FD
        # prototype comp + move-level engine) if this ACA differs from the
        # one currently bound. All fills / likelihoods below go through
        # model.analysis_container_arr.
        self._configure_domain(model.analysis_container_arr)
        self._bind_parent_acs(model.analysis_container_arr)
        self.current_state = state
        # np.random.seed(10)
        # print("start stretch")

        # cold-row agreement between the main state and this branch's
        # sub-state (GF_SUBSTATE_CHECK=0 disables)
        self._check_substate_consistency(state, [self.branch_name])

        # The working ensemble is the SUB-STATE's tempered branch (module
        # ladder); the main state carries only the engine's cold chain, so
        # eryn-facing ``accepted`` arrays use the engine shape.
        work_in = self._work_branch(state)
        ntemps, nwalkers, nleaves_max, ndim = work_in.coords.shape
        engine_ntemps = state.log_like.shape[0]

        if not self.is_rj_prop and not np.any(work_in.inds):
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        # Alive-only RJ variants (replace / removal-only) are no-ops on an
        # empty model -- their alive-only BandSorter cannot be built from
        # zero sources -- so return before constructing it. The gate is
        # rj_removal_only, NOT use_prior_removal: the search BIRTH move
        # carries use_prior_removal=True (prior-judged deaths) but births
        # from dead slots, so it MUST run on the zero-leaf search start.
        # (use_prior_removal in this gate silently no-opped rj_fstat_search
        # forever on GB_MODE=search -- the 3-month run's gb_search completed
        # with 0 sources, found 2026-08-13.)
        if (
            (self.rj_replace or self.rj_removal_only)
            and not np.any(work_in.inds)
        ):
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        self.nwalkers = nwalkers
        self.ntemps = ntemps

        # --- reseed+replace combined proposal (v9 run, GB_COLD_RESEED_EVERY) --
        # Hosted on the SEARCH replace move. When armed it fires only 1-in-N
        # iterations; on the other N-1 the replace move is a COMPLETE no-op.
        # On the firing iteration this move does (see the run_proposal /
        # tempering sites below): multi-pass replace on temps < hottest, a
        # grandfathered cold->hot reseed on the hottest rung, in-model +
        # vertical swaps, then a forced fancy (permuted) swap round. Motivation
        # = the measured #2 sampling trap: a weak source's hot rungs go EMPTY
        # (RJ-killed at high beta) so tempering has nothing to transport down,
        # even though the ladder mixes freely (~83% swaps) and the true mode is
        # the global max. Deterministic injection -> SEARCH-ONLY (search-waiver
        # policy). GB_COLD_RESEED_EVERY<=0 (default) -> _reseed_host_armed False
        # -> this whole block is inert and v8 is bit-identical.
        self._reseed_firing = False
        if self._reseed_host_armed():
            if not self._cold_reseed_fire():
                # non-firing iteration: the replace host proposes nothing.
                return state, np.zeros(
                    (engine_ntemps, nwalkers), dtype=bool)
            self._reseed_firing = True
            # Reseed the hottest rung NOW -- BEFORE new_state=GFState(state,
            # copy=True) below, so ``work`` and ``band_sorter`` (built from
            # that copy) carry the reseed. Grandfathered: a direct clone, no
            # MH test. Replace then runs on temps < hottest only (the eligible
            # mask in run_proposal drops the hottest temp), so the hottest rung
            # keeps exactly this reseed. d_h/h_h are cold-only, so untouched;
            # a cloned cold column already satisfies the per-band caps.
            _sub = (getattr(state, "sub_states", None) or {}).get(
                self.branch_name)
            if _sub is not None and getattr(_sub, "tempered_initialized", False):
                _sub.reseed_cold_into_hottest(
                    perm=np.random.permutation(int(_sub.nwalkers)))
                logger.info(
                    "[GB_COLD_RESEED] %s: FIRING -- reseeded hottest rung "
                    "(%d walkers, permuted); replace passes=%d; every %s iters",
                    self.name, int(_sub.nwalkers),
                    self._cold_reseed_replace_passes(),
                    os.environ.get("GB_COLD_RESEED_EVERY"),
                )

        # Arm the per-band progressive leaf cap (search mode). The cap array
        # lives in ``state.band_info`` (HDF5-persisted); a fresh state
        # carries the -1 sentinel and is armed to ``leaf_cap_start`` here.
        # ``self._band_leaf_cap`` is a live numpy reference: the birth gate
        # in ``_run_rj_step`` reads it and ``_update_band_leaf_caps``
        # mutates it in place.
        self._band_leaf_cap = None
        self._cap_leaf_cap = None
        if self._leaf_cap_enabled and self.is_rj_prop:
            bi = state.sub_states[self.branch_name].band_info
            # The state's cap grid and the move's divisor must agree, or the
            # per-cell arrays and the per-cell indices mean different things.
            # (The resume guard in GBState catches a MISMATCHED STORE; this
            # catches a mis-wired move against a correct state.)
            _stored_cells = len(np.asarray(bi["cap_edges"])) - 1 if (
                "cap_edges" in bi) else self.num_bands
            if int(_stored_cells) != int(self.num_cap_cells):
                raise ValueError(
                    f"{self.name}: cap grid mismatch -- the move is built "
                    f"with cap_divisor={self.cap_divisor} "
                    f"({self.num_cap_cells} cap cells over "
                    f"{self.num_bands} sub-bands) but the state carries "
                    f"{_stored_cells} cap cells. Pass the SAME "
                    f"GBSettings.cap_divisor to the move builder and to "
                    f"GBState.initialize_band_information(cap_edges=...)."
                )
            # Same COUNT does not mean same GRID: a nested and a staggered
            # grid at the same divisor have identical lengths but shifted
            # edge values (GB_CAP_STAGGER). Compare values, not just size.
            # NOTE (overlap, 2026-08-23): cap_overlap_frac widens cell
            # SPANS only -- the stored edge array is identical at any
            # overlap, so resumes across an overlap change pass BY DESIGN
            # (that is the intended rewind workflow), and neither the
            # store nor band_info records a cell width or overlap value
            # that could mismatch. Enforcement semantics change from the
            # next propose on; the stored cap/iters/best arrays keep their
            # per-cell meaning unchanged.
            if "cap_edges" in bi and not np.allclose(
                np.asarray(bi["cap_edges"], dtype=float),
                _to_numpy(self.cap_edges), rtol=0.0, atol=1e-12,
            ):
                raise ValueError(
                    f"{self.name}: cap grid mismatch -- the move's cap "
                    f"edges (cap_stagger={self.cap_stagger}) differ in "
                    f"VALUE from the state's stored cap_edges at the same "
                    f"cell count. Pass the SAME GBSettings.cap_stagger "
                    f"(GB_CAP_STAGGER) to the move builder and to the "
                    f"state initialization; changing it on an existing "
                    f"store requires a fresh store."
                )
            _pw_arm = self._cap_per_walker
            ensure_leaf_cap_fields(bi, self.num_bands, per_walker=_pw_arm)
            ensure_cap_cell_fields(bi, self.num_cap_cells,
                               staggered=self.cap_stagger,
                               per_walker=_pw_arm)
            cap_arr = self._cap_state_arrays(bi)[0]
            if np.all(cap_arr < 0):
                cap_arr[:] = int(self.leaf_cap_start)
                # PER-WALKER: ``band_leaf_cap`` is a mirror at EVERY
                # divisor now (the gate reads the ``_w`` family), so it has
                # to be armed here too -- including on the band grid, where
                # the shared code leaves it to the gate array that no
                # longer exists.
                if _pw_arm or not self._cap_is_band_grid:
                    bi["band_leaf_cap"][:] = int(self.leaf_cap_start)
                # Overlap echo: geometry in FD bins (w = s/(1-p), core =
                # s - 2x; s = the median cap-cell stride -- uniform grids
                # have one stride, get_n grids vary per band).
                _ov_txt = ""
                if self.cap_overlap_frac > 0.0:
                    _p = self.cap_overlap_frac
                    _s_bins = float(np.median(
                        _to_numpy(self._cap_band_step))) / float(self.df)
                    _w_bins = _s_bins / (1.0 - _p)
                    _core_bins = 2.0 * _s_bins - _w_bins
                    _ov_txt = (
                        f", overlap {_p:g}: width {_w_bins:g} bins, "
                        f"core {_core_bins:g}"
                    )
                logger.info(
                    f"{self.name}: armed leaf cap at "
                    f"{int(self.leaf_cap_start)} for "
                    f"{cap_arr.shape[-1]} "
                    + ("cap cells " if (not self._cap_is_band_grid or _pw_arm)
                       else "bands ")
                    + f"(divisor {self.cap_divisor} over "
                    f"{self.num_bands} sub-bands"
                    + (", STAGGERED grid" if self.cap_stagger else "")
                    + (f", PER-WALKER x{cap_arr.shape[0]} walkers"
                       if _pw_arm else "")
                    + _ov_txt
                    + ")."
                )
            self._cap_leaf_cap = cap_arr
            # ``_band_leaf_cap`` stays the ARMED flag + the band-resolution
            # mirror the shutoff rule and the monitor read; every cap
            # decision reads ``_cap_leaf_cap``.
            self._band_leaf_cap = bi["band_leaf_cap"]
            self._mirror_band_leaf_cap(bi)
            self._log_per_walker_arm(cap_arr)
        elif self._leaf_cap_enabled and (
            self._cap_per_walker
            or not self._cap_is_band_grid
            or float(getattr(self, "cap_overlap_frac", 0.0) or 0.0) > 0.0
        ):
            # READ-ONLY cap reference for non-RJ moves: they never arm or
            # advance caps (the RJ branch above owns that), but their
            # in-model repeats move f0 and must respect the same occupancy
            # constraint through the CAP DRIFT GATE. Reference only -- no
            # arming, no mirroring, no counter updates here. At divisor 1
            # (+overlap) the band arrays ARE the cell arrays.
            bi = state.sub_states[self.branch_name].band_info
            if self._cap_per_walker:
                # Non-RJ moves read the SAME per-walker array the RJ move
                # arms; falling back to the 1-D mirror here would let an
                # in-model drift gate admit an entry against the ensemble
                # MAXIMUM allowance instead of the mover's own.
                if bi.get("cap_cell_leaf_cap_w") is not None:
                    self._cap_leaf_cap = bi["cap_cell_leaf_cap_w"]
            elif self._cap_is_band_grid:
                if bi.get("band_leaf_cap") is not None:
                    self._cap_leaf_cap = bi["band_leaf_cap"]
            elif bi.get("cap_cell_leaf_cap") is not None:
                self._cap_leaf_cap = bi["cap_cell_leaf_cap"]

        # Arm the per-(walker, band) search stage. Like the cap above this
        # is a LIVE reference into ``state.band_info`` -- the latch mutates
        # it in place and the store persists it -- plus the derived floor
        # table every enforcement site gathers from. Both are ``None`` with
        # the feature off, which is exactly what keeps the scalar path
        # bit-identical.
        self._arm_search_stage(state)

        # The persisted barren-band valve, adopted BEFORE anything reads it
        # (the RJ subset filter, the head's table ship) and before setup()'s
        # epoch install syncs against it. Designated move only; a no-op
        # after the first propose of the process.
        self._band_shutoff_adopt_early(state)

        # Run any move-specific setup.
        self.setup(model, state.branches)
        self.num_proposals += 1

        # ZERO-PEAK F-stat epoch (user ruling 2026-10-10): bookkeeping only.
        # AFTER setup() (the refit clock has advanced and a due fit has run --
        # one that found peaks clears this) and BEFORE the no-distribution
        # return below, which would silence the valve judge.
        if getattr(self, "_fstat_zero_peak_epoch", None) is not None:
            return self._propose_zero_peak_skip(
                model, state, engine_ntemps, nwalkers)

        # An RJ move without a proposal distribution (e.g. search/refit
        # variants whose setup() has not produced one yet) cannot run. Pure
        # in-model moves don't need one.
        if self.is_rj_prop and self.rj_proposal_distribution is None:
            return state, np.zeros((engine_ntemps, nwalkers), dtype=bool)

        new_state = GFState(state, copy=True)
        assert new_state.log_like is not None

        # the copy's working branch: a view over new_state's sub-state arrays
        work = self._work_branch(new_state)

        band_temps = cp.asarray(state.sub_states[self.branch_name].band_info["band_temps"].copy())
        self._ladder_clock = _to_numpy(
            state.sub_states[self.branch_name].band_info["band_ladder_clock"]).copy()

        if self.is_rj_prop:
            orig_store = new_state.log_like[0].copy()

        gb_coords = cp.asarray(work.coords)

        self.mempool.free_all_blocks()

        waveform_kwargs_now = self.waveform_kwargs.copy()
        if "N" in waveform_kwargs_now:
            waveform_kwargs_now.pop("N")

        rj_prop = None if not self.is_rj_prop else self.rj_proposal_distribution[self.branch_name]
        rj_prop = self._replace_pass_container(rj_prop)

        # make sure all periodic parameters have been put into their range
        work.coords[:] = self.periodic.wrap(
            {self.branch_name: work.coords[:].reshape(ntemps * nwalkers, nleaves_max, ndim)}
        )[self.branch_name].reshape(ntemps, nwalkers, nleaves_max, ndim)

        # TODO Ask Michael about this print("is this okay for rj? I do not think so, check with below use of gb_inds_in")
        # rj_replace joins use_prior_removal here: both act only on ALIVE
        # leaves, so the sorter carries just the alive sources (no dead-slot
        # pre-draws; the replacement draw happens per pick in
        # _run_replace_step). The sorter's +logpdf factors then carry the
        # removed/replaced source's death-side proposal term.
        if self.use_prior_removal or self.rj_replace:  # TODO: make this stronger?
            keep_all_inds = False
        else:
            keep_all_inds = True

        with tm.span("sorter_build"):
            self._sorter_dh = None
            self._sorter_hh = None
            band_sorter = BandSorter(
                work,
                self.band_edges,
                self.band_N_vals,
                force_backend=self.force_backend,
                transform_fn=self.parameter_transforms,
                max_data_store_size=self.max_data_store_size,
                gb=self.gb,
                gb_wdm_comp=self.gb_wdm_comp,
                gb_fd_comp=self.gb_fd_comp,
                wdm_band_slab_layers=self.wdm_band_slab_layers,
                wdm_slab_guard_layers=self.wdm_slab_guard_layers,
                psd_shared_mirror=self.psd_shared_mirror,
                psd_mirror_parity_proposes=self.psd_mirror_parity_proposes,
                psd_mirror_parity_rows=self.psd_mirror_parity_rows,
                waveform_kwargs=self.waveform_kwargs,
                rj_prop=rj_prop,
                keep_all_inds=keep_all_inds,
                opt_snr_rej_samp_limit=self._live_snr_lim(),
                snr_rej_detected=self.snr_rej_detected,
                source_uid=self._state_source_uid(new_state),
            )
            self._issue_missing_uids(band_sorter)

        # Cold-chain friend table for the group-stretch half of the in-model
        # mix (rebuilt every proposal; cheap sort of the cold-chain f0s).
        self._infomat_wdm_logged = False
        # The cold-chain friend / info-matrix tables are NOT built here: they
        # are built lazily at the first in-model block of the proposal, which
        # is after that iteration's first RJ step, so they see the post-RJ
        # source population (see _ensure_proposal_tables). This flag makes the
        # per-proposal indexing happen exactly once per sorter.
        self._tables_indexed = False

        do_synchronize = False
        device = self.xp.cuda.runtime.getDevice() if self.backend.uses_cupy else -1

        # get non-gb contribution
        with tm.span("resid_open_close"):
            self.remove_cold_chain_sources_from_residual(model, band_sorter, apply_inds=True)
            # Multi-GPU: snapshot every per-GPU shard of linear_data_arr inside its
            # owning device context so the copies live on the right device. Restored
            # in check_ll_inject() symmetrically.
            self.reset_non_gb_linear_data_arr = self._snapshot_linear_data_arr(
                model.analysis_container_arr
            )
            self.add_cold_chain_sources_to_residual(model, band_sorter, apply_inds=True)
        # NOTE: no explicit source_only here — follow the run-level container
        # default so this baseline stays in the same convention as the
        # incremental checks below and check_ll_inject().
        with tm.span("ll_checks"):
            ll_after = model.analysis_container_arr.likelihood()  #  - cp.sum(cp.log(cp.asarray(psd[:2])), axis=(0, 2))).get()

        # print(np.abs(new_state.log_like - ll_after).max())        
        # store_max_diff = np.abs(new_state.log_like[0] - ll_after).max()
        start_diffs = np.abs(new_state.log_like[0] - ll_after)

        check = ll_after - new_state.log_like[0] - start_diffs

        logger.debug(f"Start check: {start_diffs=}, {check=}")
        above = float((ll_after - new_state.log_like[0]).max())
        if above > 1.0:  # not repaired below, which looks at the other sign only
            logger.warning("%s: the residual's log-likelihood is up to %.3g above the stored one "
                           "at the start of the proposal", self.name, above)
        if not np.abs(check).max() < 1e-4:
            # assert np.abs(check).max() < 1.0
            new_state.log_like[0] = self.check_ll_inject(model, band_sorter)
            #? update start diffs
            start_diffs = np.abs(new_state.log_like[0] - ll_after)
        else:
            self._warn_start_excess(start_diffs)

        # print("CHECKING 0:", store_max_diff, self.is_rj_prop)
        # self.check_ll_inject(new_state, verbose=True)
        # assert np.all(start_diffs < 2.0)
        num_active_leaves = work.inds[0].sum(axis=-1) # cold chain only
        logger.info(f"Number of active leaves before proposal: {num_active_leaves}")
        # TODO: make sure band temps transfers out
        st_prop = time.perf_counter()
        # Drift forensics (2026-08-27): collect this propose's accepted
        # replace swaps so a drift rebuild can name the walkers/bands
        # involved (two rj_replace drifts at 1.5-1.9e3 -- 3 orders above
        # every other move -- prompted this).
        self._replace_accept_forensics = []
        # Per-propose vertical-swap ladder census (see _vertical_adapt_ladder).
        self._vertical_ladder_reset()
        # reseed+replace combined proposal (v9): on the firing iteration go
        # around the alive-source group GB_COLD_RESEED_REPLACE_PASSES times
        # (default 3), and force vertical swaps ON for the in-model phase of
        # every pass. Each extra pass applies its own cold-chain ll delta; the
        # final pass's delta is applied by the existing update just below, so
        # a single pass (_passes==1, the not-firing path) is bit-identical.
        # temper_vertical is saved/restored so the flag change is scoped to
        # this propose only.
        _reseed_firing = getattr(self, "_reseed_firing", False)
        _passes = self._cold_reseed_replace_passes() if _reseed_firing else 1
        _saved_temper_vertical = getattr(self, "temper_vertical", False)
        if _reseed_firing:
            self.temper_vertical = True
        # IN-MODEL GROUP CONVERGENCE (user design 2026-09-24): a pure
        # in-model move repeats its whole pass until every (walker, band)
        # sub-band's cold-chain logL has converged. Rides the SAME
        # multi-pass shape the reseed path established above -- each pass's
        # cold delta is banked into log_like before the next one, and the
        # final pass's is banked by the update after this block -- so the
        # two differ only in how the pass count is decided.
        _grp_state = self._group_state_or_none()
        try:
            with tm.span("run_proposal"):
                ll_change_log, prop_counts, acc_counts = self.run_proposal(
                    model, new_state, band_sorter, band_temps
                )
                if _grp_state is not None:
                    _passes = self._run_group_passes(
                        _grp_state, model, new_state, band_sorter,
                        band_temps, ll_change_log, prop_counts, acc_counts,
                    )
                    ll_change_log, prop_counts, acc_counts = _passes
                else:
                    for _p in range(1, _passes):
                        new_state.log_like[0] += _to_numpy(
                            ll_change_log.sum(axis=-1)[0])
                        ll_change_log, prop_counts, acc_counts = self.run_proposal(
                            model, new_state, band_sorter, band_temps
                        )
        finally:
            self.temper_vertical = _saved_temper_vertical
            self._group_shutoff_wb = None
        et_prop = time.perf_counter()
        # Diagnostic: per-temperature alive source counts after run_proposal
        _alive_per_temp_post_prop = [
            int(band_sorter.inds[band_sorter.temp_inds == _t].sum()) for _t in range(ntemps)
        ]
        logger.info(f"Alive sources per temp after run_proposal: {_alive_per_temp_post_prop}")
        logger.info(f"Runtime of {self.name} proposal is {round(et_prop - st_prop,3)} seconds.")

        # TODO ask michael about this print("NEED TO FIX ANALYSIS CONTAINER extra factor")
        ll_change_sum = ll_change_log.sum(axis=-1)
        new_state.log_like[0] += _to_numpy(ll_change_sum[0])

        self._debug_sync_all_devices(model)
        with tm.span("ll_checks"):
            ll_after = model.analysis_container_arr.likelihood()
        check = ll_after - new_state.log_like[0] - start_diffs

        logger.debug(f"After proposal check: {start_diffs=}, {check=}")
        drift = float(np.abs(check).max())
        if drift >= 1e-4:
            # Incremental per-accept bookkeeping drifted from the true
            # residual likelihood (the narrow-band inner product reads a few
            # layers beyond the central band, whose context differs between
            # the cell buffer and the closed parent). The rebuild below is
            # exact, so the sampler stays correct; the warning tracks how
            # large the incremental drift got.
            logger.warning(
                f"{self.name}: incremental ll drift {drift:.3e} after "
                "proposal; rebuilding log_like from the residual."
            )
            try:
                # FORENSICS (2026-08-27): name the drifting walkers and,
                # for rj_replace, cross-reference this propose's accepted
                # swaps -- the 1.5-1.9e3 replace drifts need attribution
                # (which walker, which bands, does the drift match the
                # accepted-swap dll?). Diagnostics never kill a propose.
                _chk = _to_numpy(check)
                _off = np.argsort(np.abs(_chk))[::-1][:5]
                logger.warning(
                    f"{self.name}: drift by walker (top5): "
                    + ", ".join(f"w{int(i)}: {float(_chk[int(i)]):+.3e}"
                                for i in _off))
                _raf = getattr(self, "_replace_accept_forensics", None)
                if _raf:
                    _t = np.concatenate([x[0] for x in _raf])
                    _w = np.concatenate([x[1] for x in _raf])
                    _b = np.concatenate([x[2] for x in _raf])
                    _d = np.concatenate([x[3] for x in _raf])
                    _c = _t == 0
                    for i in _off[:3]:
                        m = _c & (_w == int(i))
                        logger.warning(
                            f"{self.name}: drift forensics w{int(i)}: "
                            f"{int(m.sum())} cold replace accepts this "
                            f"propose (bands "
                            f"{sorted(set(_b[m].tolist()))[:8]}), "
                            f"sum accepted dll {float(_d[m].sum()):+.1f} "
                            f"vs walker drift {float(_chk[int(i)]):+.3e}")
            except Exception:
                pass
            with tm.span("ll_inject_drift"):
                new_state.log_like[0] = self.check_ll_inject(model, band_sorter)
        # breakpoint()

        # TEMPERING
        self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
        self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)

        # TODO: move this and check if it is needed
        # self.nchannels = model.analysis_container_arr.nchannels

        band_swaps_accepted = cp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)
        band_swaps_proposed = cp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)

        # Safety for the temper relocation (user ruling 2026-08-14: swaps
        # run inside rj_prior_removal, not the fstat-birth move): a move
        # designated as the swap carrier whose gate can never fire must
        # SAY so -- a silently frozen temperature ladder is a correctness
        # bug, not a tuning choice.
        if (
            self.run_swaps
            and (self.temperature_control is None or self.ntemps <= 1)
            and not getattr(self, "_run_swaps_skip_warned", False)
        ):
            self._run_swaps_skip_warned = True
            logger.warning(
                "%s: run_swaps=True but tempering cannot run "
                "(temperature_control=%s, ntemps=%d) -- band-temperature "
                "swaps are NOT happening through this move.",
                self.name,
                "set" if self.temperature_control is not None else "None",
                self.ntemps,
            )
        if (
            self.temperature_control is not None
            and self.ntemps > 1
            and (
                (
                    self.time % 1 == 0
                    and (self.is_rj_prop or self.swap_on_in_model)
                    and self.run_swaps
                    # cadence LAST: only consumes the per-branch budget when
                    # every other gate already passed (see _temper_cadence_fire).
                    and self._temper_cadence_fire()
                )
                # reseed+replace combined proposal (v9): the firing iteration
                # ALWAYS ends on a fancy (permuted) swap round -- "make sure it
                # does this" -- regardless of the move's normal run_swaps /
                # cadence gate. run_swaps False short-circuits before
                # _temper_cadence_fire, so its counter is not touched here.
                or getattr(self, "_reseed_firing", False)
            )
        ):
            st_temp = time.perf_counter()
            with tm.span("ll_checks"):
                ll_before1 = model.analysis_container_arr.likelihood()

            with tm.span("run_tempering"):
                ll_change_sum_temp, band_swaps_accepted, band_swaps_proposed = self.run_tempering(
                    model, new_state, band_sorter, band_temps
                )

            new_state.log_like[0] += _to_numpy(ll_change_sum_temp[0])

            self._debug_sync_all_devices(model)
            with tm.span("ll_checks"):
                ll_after = model.analysis_container_arr.likelihood()
            check = ll_after - new_state.log_like[0] - start_diffs

            logger.debug(f"After tempering check: {start_diffs=}, {check=}")
            drift = float(np.abs(check).max())
            if drift >= 1e-4:
                logger.warning(
                    f"{self.name}: incremental ll drift {drift:.3e} after "
                    "tempering; rebuilding log_like from the residual."
                )
                try:
                    _chk = _to_numpy(check)
                    _off = np.argsort(np.abs(_chk))[::-1][:5]
                    logger.warning(
                        f"{self.name}: tempering drift by walker (top5): "
                        + ", ".join(f"w{int(i)}: {float(_chk[int(i)]):+.3e}"
                                    for i in _off))
                except Exception:
                    pass
                with tm.span("ll_inject_drift"):
                    new_state.log_like[0] = self.check_ll_inject(model, band_sorter)

            with tm.span("mempool_free"):
                self.mempool.free_all_blocks()
            et_temp = time.perf_counter()
            logger.info(f"Runtime of {self.name} tempering is {round(et_temp - st_temp,3)} seconds.")
            # Diagnostic: per-temperature alive source counts after run_tempering
            # _alive_per_temp_post_temp = [
            #     int(band_sorter.inds[band_sorter.temp_inds == _t].sum()) for _t in range(ntemps)
            # ]
            # logger.info(f"Alive sources per temp after run_tempering: {_alive_per_temp_post_temp}")

        # TODO ask michael about this print("make sure this works for rj")
        with tm.span("write_back"):
            self._write_back_state(new_state, band_sorter)

        # High-f band shutoff tick — OCCUPANCY-based (user key change
        # 2026-08-15), once per iteration on the designated move.
        #
        # POSITION IS LOAD-BEARING: immediately after ``_write_back_state``,
        # which is the first moment ``new_state``'s branch reflects THIS
        # propose's births and deaths (until it runs they live only in
        # ``band_sorter``). Ticking any earlier reads the PRE-propose
        # occupancy and can shut off — and, under the full RJ freeze, trap a
        # source in — a band on the very iteration it stopped being barren.
        # It sat at the tail of ``run_proposal`` from 2026-08-15 to
        # 2026-08-28 reading an out-of-scope ``new_state``, raising NameError
        # into a silent guard on every propose; the valve never fired once.
        #
        # Guarded, because a diagnostic must not kill a propose — but the
        # guard LOGS. A silent one is what made the original defect survive
        # 57 iterations and 26 job launches without a single line of evidence.
        try:
            if self._band_shutoff_enabled():
                self._update_band_shutoff(
                    self._band_occupancy_cold_max(new_state), new_state)
        except Exception:
            logger.warning(
                "%s: band-shutoff tick failed this propose; the valve is "
                "NOT running (streaks are frozen wherever they stood)",
                self.name, exc_info=True)

        et_all = time.perf_counter()
        logger.info(f"Full runtime of {self.name} is {round(et_all - st_all, 3)} seconds.")
        num_active_leaves = work.inds[0].sum(axis=-1)
        logger.info(f"Number of active leaves in cold chain after proposal: {num_active_leaves}")

        new_inds = cp.asarray(work.inds)
        del band_sorter
        with tm.span("mempool_free"):
            self.mempool.free_all_blocks()
        with tm.span("sorter_rebuild"):
            new_band_sorter = BandSorter(
                work,
                self.band_edges,
                self.band_N_vals,
                force_backend=self.force_backend,
                transform_fn=self.parameter_transforms,
                max_data_store_size=self.max_data_store_size,
                gb=self.gb,
                gb_wdm_comp=self.gb_wdm_comp,
                gb_fd_comp=self.gb_fd_comp,
                wdm_band_slab_layers=self.wdm_band_slab_layers,
                wdm_slab_guard_layers=self.wdm_slab_guard_layers,
                psd_shared_mirror=self.psd_shared_mirror,
                psd_mirror_parity_proposes=self.psd_mirror_parity_proposes,
                psd_mirror_parity_rows=self.psd_mirror_parity_rows,
                waveform_kwargs=self.waveform_kwargs,
            )

        # in-model inds will not change
        tmp_freqs_find_bands = cp.asarray(work.coords[:, :, :, 1])

        # calculate current band counts
        band_here = (
            cp.searchsorted(self.band_edges, tmp_freqs_find_bands.flatten() / 1e3, side="right") - 1
        ).reshape(tmp_freqs_find_bands.shape)

        group_temp_finder = [
            cp.repeat(cp.arange(ntemps), nwalkers * nleaves_max).reshape(
                ntemps, nwalkers, nleaves_max
            ),
            cp.tile(cp.arange(nwalkers), (ntemps, nleaves_max, 1)).transpose((0, 2, 1)),
            cp.tile(cp.arange(nleaves_max), ((ntemps, nwalkers, 1))),
        ]

        # TEMPERING
        self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
        self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)

        with tm.span("mempool_free"):
            self.mempool.free_all_blocks()

        self.time += 1
        # self.xp.cuda.runtime.deviceSynchronize()

        with tm.span("band_info"):
            band_info = new_band_sorter.get_band_info()

        # prop/acc counts: row 0 = RJ, row 1 = in-model; band_info wants
        # (num_bands, ntemps) summed over walkers. The two families are
        # recorded separately (one propose produces both kinds).
        sub = new_state.sub_states[self.branch_name]
        # LADDER ADAPTATION WHEN THE PERMUTED SWAPS ARE OFF. Must land
        # BEFORE the write-back on the next line, which is what persists
        # band_temps into the state.
        #
        # AUTO by default, and deliberately so: _adapt_band_temps is called
        # from run_tempering and nowhere else, so
        # {BRANCH}_RUN_FANCY_TEMPERING=0 silently FREEZES the ladder for the
        # whole run. Making the operator remember a second knob to avoid
        # that is how a run quietly samples a fixed ladder for 2000
        # iterations. "off"/"on" force it either way.
        _vadapt = os.environ.get(
            f"{str(self.branch_name).upper()}_VERTICAL_ADAPT_LADDER", "auto"
        ).strip().lower()
        if _vadapt == "auto":
            _vadapt_on = (not self.run_swaps) and bool(
                getattr(self, "temper_vertical", False))
        else:
            _vadapt_on = _vadapt in ("1", "true", "on")
        if _vadapt_on:
            self._vertical_adapt_ladder(band_temps)
        _vp = getattr(self, "_vert_ladder_prop", None)
        _tried = _to_numpy(band_swaps_proposed) + (0 if _vp is None else _to_numpy(_vp))
        self._warn_untried_pairs(getattr(self, "_vert_ladder_wanted", None), _tried)
        sub.advance_ladder_clock(_tried)
        sub.band_info["band_temps"][:] = _to_numpy(band_temps)
        sub.band_info["band_num_binaries"][:] = band_info["band_counts"]
        sub.accumulate_proposals(
            _to_numpy(prop_counts[0].sum(axis=1).T),
            _to_numpy(acc_counts[0].sum(axis=1).T),
            is_rj=True,
        )
        sub.accumulate_proposals(
            _to_numpy(prop_counts[1].sum(axis=1).T),
            _to_numpy(acc_counts[1].sum(axis=1).T),
            is_rj=False,
        )
        sub.accumulate_swaps(
            _to_numpy(band_swaps_proposed), _to_numpy(band_swaps_accepted)
        )
        if _vp is not None:        # the vertical ones, see _propose_orchestrated
            sub.accumulate_swaps(
                _to_numpy(_vp), _to_numpy(self._vert_ladder_acc))
        # TODO: check rj numbers

        # new_state.log_like[:] = self.check_ll_inject(new_state)

        with tm.span("mempool_free"):
            self.mempool.free_all_blocks()
        with tm.span("ll_inject_final"):
            new_state.log_like[:] = self.check_ll_inject(model, new_band_sorter)

        # Per-band progressive leaf caps advance AFTER the final residual
        # rebuild so the convergence metric sees the accepted state. Only
        # the designated updater move (one RJ move per iteration) advances
        # the counters; every cap-enabled RJ move enforces the gate.
        if self._band_leaf_cap is not None and self.leaf_cap_update:
            self._update_band_leaf_caps(model, new_state, band_info["band_counts"])

        # Same ownership rule as the caps above -- see the twin call site in
        # the orchestrated propose.
        if self.leaf_cap_update:
            self._update_search_stages(new_state, band_info["band_counts"])
            self._fold_local_cold_peak(new_state)
            self._update_search_band_shutoff(
                model, new_state, band_info["band_counts"])

        # if self.is_rj_prop:
        #     pass  # print(self.name, "2nd count check:", new_state.branches[self.branch_name].inds.sum(axis=-1).mean(axis=-1), "\nll:", new_state.log_like[0] - orig_store, new_state.log_like[0])

        # new_state.log_prior[:] = model.compute_log_prior_fn(new_state.branches_coords, inds=new_state.branches_inds, supps=new_state.supplemental)
        accepted = np.zeros((engine_ntemps, nwalkers), dtype=bool)

        num_active_sources = work.inds.sum(axis=-1)[0]
        logger.info(f"Current number of active sources in cold chain is {num_active_sources}")

        # ACCEPTANCE RATES for this propose, split RJ vs in-model, cold chain
        # (temp 0) and all-temperature. Nothing logged them before, which made
        # every proposal-machinery A/B unjudgeable -- exact-vs-borrowed info
        # matrices, whether the pure in_model move still earns its place, a
        # changed jump scale. Pure logging; counters already exist.
        try:
            _pc, _ac = _to_numpy(prop_counts), _to_numpy(acc_counts)

            def _rate(row, cold_only):
                """``(acceptance rate, proposals)`` of count row 0 (RJ) or 1 (in-model)."""
                pr = _pc[row][0] if cold_only else _pc[row]
                ac = _ac[row][0] if cold_only else _ac[row]
                tot = float(pr.sum())
                return (float(ac.sum()) / tot if tot > 0 else float("nan"), tot)

            (rj_c, rj_cn), (rj_a, rj_an) = _rate(0, True), _rate(0, False)
            (im_c, im_cn), (im_a, im_an) = _rate(1, True), _rate(1, False)
            logger.info(
                "[GB_ACCEPT %s] rj cold %.4f (n=%.0f) all %.4f (n=%.0f) | "
                "in-model cold %.4f (n=%.0f) all %.4f (n=%.0f)",
                self.name, rj_c, rj_cn, rj_a, rj_an, im_c, im_cn, im_a, im_an,
            )
            # PER-WALKER cold in-model decomposition (shard-bug hunt
            # 2026-08-12): on 2 GPUs the aggregate cold rate halves vs
            # 1 GPU. (a, a, ~0, ~0) convicts the WALKER-sharded parent
            # side (shard-1 residual rows); a uniform a/2 convicts the
            # BAND-sharded cell scoring side (device-1 band cells).
            with np.errstate(invalid="ignore", divide="ignore"):
                _im_w = _ac[1][0].sum(axis=-1) / _pc[1][0].sum(axis=-1)
            logger.info(
                "[GB_ACCEPT %s] in-model cold PER WALKER: %s",
                self.name, np.array2string(_im_w, precision=3),
            )
        except Exception as exc:  # never break a propose for a log line
            logger.debug("[GB_ACCEPT %s] skipped: %r", self.name, exc)

        # [FSTAT_CTR] propose-end total of lookup-miss fallback rows (the
        # per-unit precompute lines carry the running count; this is the
        # per-propose sum for the job-195 rj_fstat_centers growth hunt).
        if (self.is_rj_prop and getattr(self, "rj_fstat_dist_birth", False)
                and not self.rj_replace):
            _tbl = self._fstat_ctr_table_active()
            # Report the PER-ROW bypass when active (2026-08-26): this
            # line previously printed the table's mere existence and
            # actively misled a forensics pass into thinking per-row
            # centers never engaged.
            logger.info(
                "[FSTAT_CTR %s] propose total: mode=%s (%s), "
                "fallback-computed rows %d", self.name,
                (("perrow (unit-cache)" if self._perrow_unit_cache()
                  else "perrow (table bypassed, per-round)")
                 if self._rj_birth_perrow()
                 else self._fstat_ctr_mode()),
                f"{int(_tbl['f0_mHz'].shape[0])}-node table"
                if _tbl is not None else "per-unit hoist",
                int(getattr(self, "_fstat_ctr_fallback_rows", 0)),
            )

        # Stage-timing breakdown for this propose (see _ProposeTimer).
        logger.info(
            "[GB_TIMING %s] %s",
            self.name,
            tm.report(time.perf_counter() - st_all),
        )

        self._buffer_cache_teardown()
        # Drop the per-unit F-stat NM lane adapter: its closure pins the
        # reference walker's rows on EVERY device, and the pool sweep in
        # the teardown above can only reclaim them once released.
        self._fstat_nm_lanes = None

        return new_state, accepted

    def _warn_start_excess(self, start_diffs):
        """Warn when a proposal starts with a residual that fits better than stored.

        The check at the start of a proposal rebuilds the residual when its
        log-likelihood is BELOW the stored one by 5e-5 or more (the check doubles
        a negative difference and compares it with 1e-4). A positive difference
        cancels in that check: it goes into ``start_diffs``, which the later
        drift checks subtract. Nothing is changed here, it is only made visible.

        Args:
            start_diffs (np.ndarray): ``(nwalkers,)`` absolute differences of a
                start that was not rebuilt, so all that are not tiny are positive.
        """
        diffs = _to_numpy(start_diffs)
        worst = int(np.argmax(diffs))
        if diffs[worst] >= 5e-5:
            logger.warning(
                "%s%s: at the start of the proposal the log-likelihood of the residual is "
                "above the stored one by up to %.3e (walker %d). The stored value is kept, "
                "and the drift checks of this proposal leave the difference out.",
                self._rank_tag(), self.name, float(diffs[worst]), worst)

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
        # breakpoint()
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
    ``observable``), ``VGB_INMODEL_OBSERVABLE_EIGEN`` (default ``off``;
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
        """``VGB_INMODEL_OBSERVABLE_EIGEN``: off (default) | axis | full.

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
