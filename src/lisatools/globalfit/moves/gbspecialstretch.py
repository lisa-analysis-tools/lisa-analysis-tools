"""Galactic-binary (GB / VGB) in-model and reversible-jump moves of the global fit.

Every GB and VGB move of the production global fit lives here. The moves are built by
:func:`lisatools.globalfit.recipe.build_gb_moves` / ``build_vgb_moves`` and driven once per
iteration by :class:`~lisatools.globalfit.moves.globalfitmove.GFCombineMove`. The 9mo / 12mo
production runs (``erebor.all_sources``) compose them as follows:

- :class:`GBSpecialStretchMove`: ``in_model``, ``in_model_fstat``, ``in_model_removal``
  (pure in-model moves; ``in_model_replace`` is built but never staged).
- :class:`VGBSpecialStretchMove`: ``vgb_pe`` (verification binaries).
- :class:`GBSpecialRJPriorMove`: ``rj_prior_removal``, ``rj_prior_pe``, and the warm-start
  twins ``rj_warm_search`` / ``rj_warm_pe``.
- :class:`GBSpecialRJFStatGridMove`: ``rj_fstat_search``, ``rj_fstat_pe``,
  ``rj_fstat_pe_residual`` (F-stat grid births; owns the F-stat epoch fit, the per-walker
  valve judge and the empty-band valve).
- :class:`GBSpecialRJSerialSearchMCMC` (built, never proposes in production),
  :class:`GBParaSearchRJMove` (``GB_PARA_SEARCH``, off by default), and
  :class:`GBSpecialRJRefitMove` (``rj_refit``; not requested by the production recipe,
  so not built there).

All of them inherit :class:`GBSpecialBase`, which holds the shared machinery. Call chain of
one propose under the multi-rank walker-block fan-out:

- head rank: :meth:`GBSpecialBase.propose` -> ``_propose_dispatch`` ->
  ``_propose_orchestrated`` (draws the band-unit scan schedule, ships ``gb_*`` fan-out
  commands, merges the replies, ticks the valves);
- compute ranks: ``gf_serve`` -> ``_gb_serve_run_proposal`` (a :class:`GBRankSession`) ->
  :meth:`GBSpecialBase.run_proposal` -> :meth:`GBSpecialBase._run_band_unit` ->
  ``_run_rj_step`` (births / deaths) and ``_run_in_model_repeats`` (in-model proposals,
  all-rung vertical swaps);
- single process (``fit.sample`` or one compute rank): ``_propose_legacy``.

Module-level contents, in file order: the propose timer (:class:`_ProposeTimer`,
``[GB_TIMING]`` lines), the band-unit scan schedule
(``GB_BAND_UNIT_STRIDE``, ``GB_BAND_UNIT_START_PER_WALKER``, ``GB_BAND_UNIT_DIR_PER_WALKER``),
leaf-cap / cap-cell helpers (``GB_CAP_*``, off in production), F-stat per-walker band-skip
and fingerprint readers, the in-model proposal selectors (``GB_INMODEL_PROPOSAL``,
``GB_INMODEL_OBSERVABLE_*``), the GB eigen-axis shims (``GB_INMODEL_EIGEN_AXIS``, off), the
level-1 / level-2 in-model convergence knobs and states (``GB_INMODEL_CONVERGE*``,
:class:`_InModelConvergeState`; ``GB_INMODEL_GROUP*``, :class:`_InModelGroupState`), the
per-(walker, band) valve statistic (:class:`_ColdBandLnL`,
``GB_SEARCH_BAND_SHUTOFF_PER_WALKER`` / ``_ALL_WALKERS`` / ``_CONV_ITER`` / ``_LL_TOL``), the
vertical-tempering readers and all-rung swap helpers (``GB_TEMPER_*``, ``GB_VERT_*``), the
replica-mode merge (:func:`merge_owned_sources`, ``GF_GPU_ROUTING=1`` only) and the per-rank
session (:class:`GBRankSession`).

Band-level infrastructure (:class:`~lisatools.globalfit.moves.gbbands.BandSorter`,
``SubBandBuffer``, ``BandScheduler``, the routed band engine) lives in
:mod:`lisatools.globalfit.moves.gbbands` and is re-exported here. The production values
of the knobs are set in the launchers (``scripts/fstat_proposal/submit_gf_9mo_v9.sh``,
``scripts/flagship/submit_gf_12mo.sh``); ``docs/global-fit-navigation.md`` describes
where knobs are read and how to find them.
"""

from __future__ import annotations

import collections
import functools
import glob
import itertools
import hashlib
import json
import os
import sys
import time
import logging
import warnings
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from inspect import Attribute
from types import ModuleType
from typing import TYPE_CHECKING, Optional, Union, Tuple

import numpy as np
import numpy

from eryn.state import BranchSupplemental
from scipy import stats
from scipy.special import gammaln

from ... import sensitivity
from ...detector import sangria
from ...utils.constants import *
from ...analysiscontainer import (
    AnalysisContainer,
    AnalysisContainerArray,
    BandView,
    band_gpu_assignment,
    shard_lookup_maps,
)
# DataResidualArray is deprecated; AnalysisContainer now accepts DomainBase children
# directly (FDSignal / WDMSignal / TDSignal / STFTSignal).
from ...domains import DomainSettingsBase, FDSettings, WDMSettings
from ...sensitivity import SensitivityMatrixBase
from ...utils.deprecation import deprecated
from ...utils.parallelbase import LISAToolsParallelModule
from ...utils.device import device_context, pin_main_device, to_current_device_cached
from ...utils.stagetimer import StageTimer
from ...utils.utility import asnumpy
from .gb_chol_cache import (
    chol_cache_enabled,
    get_chol_cache,
    infomat_engine_env,
    new_source_uids,
    source_uid_enabled,
)
from .globalfitmove import GFCombineMove, GlobalFitMove
from ..communication.fanout import residual_hash
from ..communication.ranks import derive_rank_seed
from ..communication.walkerslice import slice_state
from ..priors.gbpriors import get_fdot_mojito

if TYPE_CHECKING:
    from gbgpu.gbgpu import GBGPU

# -*- coding: utf-8 -*-


try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from eryn.moves import GroupStretchMove, Move, StretchMove
# The generic eigen-axis primitives were extracted to eryn (2026-09-05);
# this module is their historical home, so they are re-exported here under
# their original names (tests and wiring import them from this module).
# Only the GB-specific injections (gb_fiber_tangent, gb_shear_ridge_axis,
# gb_lnfdot_gradient, gb_ridge_axis) and the old-signature eigen_axis_set
# shim below stay local.
from eryn.moves.eigenaxis import (
    axis_prior_bounds,
    draw_axis_step,
    eigen_axis_set as _eigen_axis_set_generic,
    prior_box_scales as gb_prior_box_scales,
    project_out_direction,
)
from eryn.moves.multipletry import get_mt_computations, logsumexp
from eryn.priors import ProbDistContainer, UniformDistribution
from eryn.utils import PeriodicContainer
from eryn.utils.utility import groups_from_inds

from ...diagnostic import inner_product
from ...sampling.gb_two_groups import TwoGroupPrior, two_group_prior, without_groups
from ...sampling.prior import FullGaussianMixtureModel, GBPriorWrap
from ...sampling.gb_observable_basis import (
    OBSERVABLE_CD_FLOORS,
    OBSERVABLE_CD_FLOOR_DEFAULT,
    GBObservableFiberBasis,
    VGBObservableBasis,
    fdot_gr,
    gb_observable_step_scales,
)
from ...utils.utility import get_array_module, get_groups_from_band_structure, searchsorted2d_vec
from ..state import (
    GFState,
    BAND_SHUTOFF_EPOCH_UNSET,
    CAP_CELL_PER_WALKER_FIELDS,
    SEARCH_STAGE_COARSE,
    SEARCH_STAGE_FINE,
    VALVE_WINDOW_RULE,
    VALVE_WINDOW_RULE_FIELD,
    ensure_valve_window_rule,
    ensure_band_shutoff_fields,
    ensure_cap_cell_fields,
    ensure_leaf_cap_fields,
    ensure_search_stage_fields,
    make_cap_edge_extensions,
    make_cap_edges,
)


# The MPI worker entry points (gb_search_func / fit_each_leaf /
# gb_refit_func) that fanned CPU distribution fitting out to spare ranks
# were removed with the move->rank dispatch (parallel-resources plan P3);
# GPU GMM fitting (vec_fit_gmm_min_bic) replaced them.


from dataclasses import dataclass

from eryn.state import Branch
from eryn.utils import TransformContainer


# Band-level infrastructure now lives in gbbands.py; re-exported here so
# existing ``from ...gbspecialstretch import Buffer / BandSorter`` imports
# keep working.
from .gbbands import (
    BandScheduler,
    BandSorter,
    Buffer,
    SubBandBuffer,
    _RoutedBandEngine,
    make_routed_band_engine,
    open_band_range,
    pack_special_index,
    return_x,
    unpack_special_index,
)



from lisatools.sampling.gmm import fit_gb_gmm_rj_container


# GBSpecialRJSearchMove (the MPI multi-GPU search delegate) was removed
# with the move->rank dispatch (parallel-resources plan P3); the serial
# single-GPU search (GBSpecialRJSerialSearchMCMC + GPU GMM fitting) is
# the live search path.


from lisatools.globalfit.hdfbackend import GBHDFBackend, GFHDFBackend, MBHHDFBackend
from lisatools.globalfit.state import GBState

# The code itself, one file per part. tools/split_gb_moves.py has put it there.
from . import common as _common, gb as _gb
from .common import (
    _NoOpMempool,
    _bcast_dtype,
    _compact_index_ranges,
    _env_flag,
    _env_int,
    _gb_host,
    _to_numpy,
)
from .gb.common import (
    FStatFitSlot,
    GB_OPS,
    GB_PARA_SEARCH_OP,
    GB_RANK_LIVE_ATTRS,
    _CONVERGE_POLL_EVERY,
    _FORCED_FSTAT_EPOCH,
    _FSTAT_CTR_TABLE_REGISTRY,
    _FSTAT_ENV_FORCED_ROOTS,
    _FSTAT_GRID_REGISTRY,
    _FSTAT_OP_REQUIRES,
    _INMODEL_PROPOSAL_DEFAULT,
    _INMODEL_PROPOSAL_KINDS,
    _OBS_MAP_INELIGIBLE,
    _OBS_PRIOR_STEP_FRAC,
    _OBS_RHO_FALLBACK,
    _VGB_INMODEL_PROPOSAL_DEFAULT,
    _VGB_INMODEL_PROPOSAL_KINDS,
    _gb_fdot_astro_ratio_max,
    _gb_sampling_third_name,
    _gb_use_distance,
)
from .gb.timing import _FSTAT_CTR_SUBSTAGES, _ProposeTimer, _tmark_end, _tmark_start, _tspan
from .gb.workspace import (
    WorkspaceMixin,
    _assert_labels_flushed,
    _assert_unit_scan_partition,
    _buffer_fixed_capacity_active,
    _draw_unit_scan_schedule,
    _format_unit_scan_schedule,
    _resolve_band_unit_dir_per_walker,
    _resolve_band_unit_start_per_walker,
    _resolve_band_unit_stride,
    _unit_class_label,
    _unit_pass_remainder,
    _unit_residue_mask,
)
from .gb.diagnostics import (
    DiagnosticsMixin,
    _inmodel_trace_knobs_active,
    _ortho_boundary_pairs,
    _ortho_ll_summary,
)
from .gb.optional.caps import (
    CapsMixin,
    _cap_dest_band,
    _cap_diag_on,
    _cap_headroom_short_mask,
    _cap_with_inmodel_headroom,
    _inmodel_cap_headroom,
    cap_diag_birth_violations,
    tempering_swap_cap_ok,
)
from .gb.search_control import (
    SearchControlMixin,
    _ColdBandLnL,
    _InModelGroupState,
    _drop_shut_specials,
    _rj_band_shutoff_live_for,
    _valve_data_array,
    apply_shutoff_floor,
    cold_band_lnl,
    cold_band_lnl_from_band_info,
    fstat_band_min_F_for,
    relearn_valve_window,
    wdm_window_layers,
)
from .gb.tempering import (
    TemperingMixin,
    _FreePlaces,
    _SPLIT_COLUMNS_REPORTED,
    _ar_freeze_rows,
    _ar_move_cell_ll,
    _ar_rebase_slot_labels,
    _ar_slot_of_rung,
    _assert_active_slot_labels_unique,
    _ln_factorial_of_the_free,
    _resolve_temper_cell_order,
    _resolve_temper_vertical,
    _sources_in,
    _temper_batch_perms_on,
    _temper_census_hoist_on,
    _temper_compact_rows_on,
    _temper_skip_shutoff_bands_on,
    _tempering_open_remainder,
    _vert_all_rung_L,
    _vert_all_rung_cached,
    _vert_all_rung_tables,
    _vert_all_rungs_on,
    _vert_at_refit_on,
    _vert_exact_price_on,
    _vert_ladder_pass,
)
from .gb.steps import (
    InModelStepsMixin,
    _SharedProposalTables,
    _eigen_axis_on,
    _eigen_mode_from_env,
    _inmodel_proposal_kind,
    _obs_axis_accum_for,
    _obs_axis_mult_for,
    _observable_eigen_mode,
    _observable_knob,
    _proposal_kind_from_env,
    _shared_proposal_tables,
    _vgb_inmodel_defaults,
    _vgb_inmodel_proposal_kind,
    _vgb_observable_eigen_mode,
    eigen_axis_set,
    gb_fiber_tangent,
    gb_lnfdot_gradient,
    gb_ridge_axis,
    gb_shear_ridge_axis,
)
from .gb.in_model import (
    InModelMixin,
    _InModelConvergeState,
    _column_atomic_newborn,
    _column_chunks,
    _converge_cast_classes,
    _converge_cast_mode,
    _converge_cast_refill,
    _converge_cast_scale,
    _converge_cast_swap_frac,
    _converge_cast_window,
    _converge_column_spans,
    _converge_gate_mask,
    _converge_refill,
    _converge_stage_allows,
    _converge_take,
    _grouped_flush_classes,
    _inmodel_accept_kernel_on,
    _inmodel_repeats_mode_defaults,
    _order_pool_by_column,
    _picked_batches,
    _pool_column_key,
    _resolve_converge_knob,
    _resolve_inmodel_repeats,
    _scale_dll_with_window,
    _split_by_newborn,
)
from .gb.fstat_births import (
    FStatBirthsMixin,
    _claim_env_forced_refit,
    _evict_fstat_epochs,
    fstat_band_skip_for,
    fstat_fit_plan,
    fstat_plan_is_collective,
    fstat_stage_fingerprint_for,
)
from .gb.optional.replace import ReplaceMixin
from .gb.births import BirthsMixin, _resolve_rj_flip_fraction, _rj_amp_maximize_on
from .gb.ranks import (
    GBRankSession,
    RanksMixin,
    gb_rank_live_attrs,
    merge_owned_sources,
    replica_band_ranges,
)
from .gb.passes import PassesMixin
from .gb.propose import ProposeMixin
from .gb.move import (
    GBSpecialBase,
    GBSpecialRJPriorMove,
    GBSpecialStretchMove,
    VGBSpecialStretchMove,
)
from .gb.fstat_move import GBSpecialRJFStatGridMove
from .gb.optional.search_moves import (
    GBParaSearchRJMove,
    GBSpecialRJRefitMove,
    GBSpecialRJSerialSearchMCMC,
    PriorTransformFn,
    _make_move_para_scorer,
    _para_mc_lims,
    get_param_limits,
    para_log_like,
)

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")

__all__ = ["GBSpecialStretchMove"]

_PARTS = (
    _common,
    _gb.common,
    _gb.timing,
    _gb.workspace,
    _gb.diagnostics,
    _gb.optional.caps,
    _gb.search_control,
    _gb.tempering,
    _gb.steps,
    _gb.in_model,
    _gb.fstat_births,
    _gb.optional.replace,
    _gb.births,
    _gb.ranks,
    _gb.passes,
    _gb.propose,
    _gb.move,
    _gb.fstat_move,
    _gb.optional.search_moves,
)


class _OldPath(ModuleType):
    """This module: a name that is set here is set in every part that uses it.

    The code has moved to the files above, and each of them looks a name up in
    its own module. Tests and scripts replace names at this path
    (``mock.patch.object(gbspecialstretch, "cp", ...)``); without this class such
    a replacement would no longer reach the code.
    """

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if not name.startswith("__"):
            for part in _PARTS:
                if name in vars(part):
                    setattr(part, name, value)


sys.modules[__name__].__class__ = _OldPath
