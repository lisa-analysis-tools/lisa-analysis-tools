"""Move that swaps individual sources in/out of the residual data array."""

from __future__ import annotations

import logging
import os
import time
from copy import deepcopy
from typing import Any, Callable, TYPE_CHECKING

try:
    import cupy as xp
    _xp_is_cupy = True
except (ImportError, ModuleNotFoundError):
    # CPU-only fallback so the moves package imports cleanly when cupy is
    # unavailable (e.g. on a Mac development host).
    import numpy as xp
    _xp_is_cupy = False
import numpy as np


def _free_pool() -> None:
    """No-op stand-in for ``cupy.get_default_memory_pool().free_all_blocks()`` on CPU."""
    if _xp_is_cupy:
        xp.get_default_memory_pool().free_all_blocks()

try:
    from eryn.moves import ConditionalFlowMove
    flow_move_available = True
except ImportError:
    flow_move_available = False

    class ConditionalFlowMove:  # placeholder so isinstance checks are simply False
        pass

from eryn.moves import CombineMove, Move, StretchMove, TemperatureControl, RedBlueMove
from eryn.prior import ProbDistContainer
from eryn.utils.transform import TransformContainer


def _is_flow(move) -> bool:
    return flow_move_available and isinstance(move, ConditionalFlowMove)

from tqdm import tqdm

from ...analysiscontainer import AnalysisContainerArray
from ...domaincomputation import DomainComputationGroupArray
from ...domains import DomainBase, DomainBaseArray
from ...utils.utility import asnumpy
from .flowstats import FlowStats, fit_summary_lines
from .globalfitmove import GlobalFitMove
from .multigpumove import MultiGPUMoveBase

logger = logging.getLogger(__name__)
DEBUG_MODE = False

if TYPE_CHECKING:
    from ...sources.waveformbase import TDWaveformBase
    from ...domaincomputation import DomainComputationGroupArray
    
class ResidualAddOneRemoveOneMove(GlobalFitMove, StretchMove, Move):
    """
    Move that handles adding and removing sources to and from the residuals stored in the analysis container array.
    This is done by first removing the contribution of the current sources in the cold chain from the residual,
    then proposing new sources for this leaf, and then adding back in the contribution of the new sources to the residual.
    This way we can make sure that the likelihoods are computed correctly for each proposed source and that the likelihoods are consistent with the current state of the residuals in the analysis container array.

    Args:
        branch_name: name of the branch that this move will operate on.
        coords_shape: shape of the coordinates of the sources in the branch that this move will operate on.
        waveform_gen: function that generates the waveforms for the sources given their coordinates.
        waveform_gen_kwargs: keyword arguments for the waveform generator function.
        waveform_like_kwargs: keyword arguments for the likelihood computation function.
        acs: analysis container array that contains the residuals and other information needed for the likelihood computation.
        num_repeats: number of times to repeat the proposal step for each leaf.
        transform_fn: transform container that contains the transforms to be applied to the coordinates before generating waveforms and computing likelihoods.
        priors: prior distribution container that contains the prior distributions for the sources in the branch.
        inner_moves: list of moves and their corresponding weights to be used for proposing new sources for the leaf.
            Each repeat draws one entry by weight. A :class:`eryn.moves.CombineMove` entry runs its sub-moves in
            order, each with its own accept/reject (deterministic-scan Gibbs within the repeat).
            Every inner move proposes on all parameters of the leaf, so none may set a
            ``gibbs_sampling_setup``. To split parameters between proposals, do it inside one move,
            e.g. :class:`eryn.moves.FlowGaussianMove` (a flow on some columns, a Gaussian walk on the rest;
            it is given the full ring-buffer rows and trains its flow on its own columns).
        Tmax: maximum temperature for the temperature control.
        betas_all: array of betas for all leaves and temperatures. Shape is (nleaves_max, ntemps). If None, betas will be initialized as in TemperatureControl.
        permute_every: gate for the walker-permuting (fancy) temperature swap: if bool, True enables, False disables. Fired once per leaf visit, on the final repeat. If int, > 0 is the cadence (in repeats) for the swap, <= 0 disables. Env override for a running config: ``{BRANCH_NAME}_PERMUTE_EVERY``.
        pad_out_of_prior: whether to pad proposed sources that are out of the prior bounds to avoid JIT compilation issues. If True, proposed sources that are out of the prior bounds will be replaced with the first in-prior point.
        flow_buffer_thin: keep only every ``flow_buffer_thin``-th repeat's cold-chain snapshot
            (plus the final one) in the ring buffer submitted to the flow trainer. Appending
            every repeat feeds the trainer runs of near-duplicate rows (at ~0.3 acceptance,
            ~70% of consecutive snapshots are identical) — thin walker-track "worms" that a
            flexible flow memorizes, collapsing its density onto sub-posterior-scale filaments
            and killing the flow-move acceptance. Thinning to roughly the walker decorrelation
            scale (~5 repeats) keeps the submitted rows semi-independent. 1 restores the old
            append-every-repeat behaviour.
        flow_burnin: number of sampler iterations (calls to ``propose``) before flow proposals are used. Until
            then, inner moves that are or contain a flow move are left out of the draw (the other weights are
            renormalised), while the flow trainer is already fed, so the flow is trained when it is switched on.
            At least one inner move without a flow is required when ``flow_burnin > 0``.
        **kwargs: additional keyword arguments for the Move class.
    """

    def __init__(
        self,
        branch_name: str,
        coords_shape: tuple,
        waveform_gen: Callable,
        waveform_gen_kwargs: dict,
        waveform_like_kwargs: dict,
        acs: AnalysisContainerArray,
        num_repeats: int,
        transform_fn: TransformContainer,
        priors: dict[str, ProbDistContainer | list[ProbDistContainer]],
        inner_moves: list,
        Tmax: float = np.inf,
        betas_all: np.ndarray = None,
        permute_every: int | bool = 20,
        pad_out_of_prior: bool = False,
        flow_buffer_thin: int = 5,
        flow_burnin: int = 20,
        **kwargs,
    ):

        # Move.__init__(self, **kwargs)
        StretchMove.__init__(self, **kwargs)

        self.ntemps, self.nwalkers, self.nleaves_max, self.ndim = coords_shape

        self.branch_name = branch_name
        self.acs = acs
        self.waveform_gen = waveform_gen
        self.num_repeats = num_repeats
        self.transform_fn = transform_fn
        self._validate_prior(priors)
        self.priors = priors
        self.waveform_gen_kwargs = waveform_gen_kwargs
        self.waveform_like_kwargs = waveform_like_kwargs
        moves_tmp = [move[0] if isinstance(move, tuple) else move for move in inner_moves]
        move_weights = [move[1] if isinstance(move, tuple) else 1.0 for move in inner_moves]
        self.moves = moves_tmp
        self.move_weights = move_weights / np.sum(move_weights)

        # `propose` is never called on the inner moves -- this move drives them
        # through `get_proposal` directly -- so nothing else initialises their
        # acceptance counters. Do it here so `sub_moves` can promise that
        # `acceptance_fraction` is valid on every child.
        for inner_move in self._proposing_moves:
            inner_move.accepted = np.zeros((self.ntemps, self.nwalkers))
            inner_move.num_proposals = 0
            self._check_no_gibbs_setup(inner_move)

        self.temperature_controls = [None for _ in range(self.nleaves_max)]
        for i in range(self.nleaves_max):
            if betas_all is not None:
                assert betas_all.shape == (self.nleaves_max, self.ntemps)
                betas_in = betas_all[i]
            else:
                betas_in = None

            self.temperature_controls[i] = TemperatureControl(
                self.ndim,
                self.nwalkers,
                betas=betas_in,
                permute=False,
                ntemps=self.ntemps,
                Tmax=Tmax,
                skip_swap_branches=None,  # will fill in after first run through move
            )
        
        # ``permute_every`` is a pure gate, not a cadence: > 0 fires the
        # walker-permuting swap once per leaf visit (on the final repeat),
        # <= 0 disables it. Env override for a running config.
        _p = self.branch_name.upper()
        env_permute_every = os.environ.get(f"{_p}_PERMUTE_EVERY", None)
        if env_permute_every is not None:
            if env_permute_every.lower() in ("true", "1"):
                permute_every = True
            elif env_permute_every.lower() in ("false", "0"):
                permute_every = False
        
        assert isinstance(permute_every, (int, bool)), f"{_p}_PERMUTE_EVERY must be int or bool, got {type(permute_every)}"
        
        self.permute_every = permute_every

        # Expose-invariant check (``_verify_entry_vs_acs``): "1" warn (default),
        # "strict" raise, "0" off. ``_CHECK_LL_EVERY`` thins its cost.
        self.check_ll_mode = (
            os.environ.get(f"{_p}_CHECK_LL")
            or os.environ.get("ADDREMOVE_CHECK_LL", "1")
        ).lower()
        self.check_ll_every = max(
            1, int(os.environ.get(f"{_p}_CHECK_LL_EVERY", "1"))
        )
        self._dbg_step = 0

        self.pad_out_of_prior = pad_out_of_prior
        self.flow_buffer_thin = max(1, int(flow_buffer_thin))
        
        # make sure to propagate the periodic information to the inner moves if it is included in kwargs
        if 'periodic' in kwargs:
            self.periodic = kwargs['periodic']

        self.flow_burnin = int(flow_burnin)
        self._iterations = 0  # calls to propose, for flow_burnin
        self._flow_stats = FlowStats(self.ntemps)  # this iteration's flow-move counts per source, for the log
        self._flow_fit_logged = {}  # id(flow move) -> loaded version whose fit summary was logged
        self._has_flow = np.array([self._contains_flow(move) for move in self.moves])
        if self.flow_burnin > 0 and self._has_flow.all():
            raise ValueError(
                f"flow_burnin = {self.flow_burnin} needs an inner move without a flow to use until then."
            )

    @property
    def periodic(self):
        """Periodicity dictionary propagated to all inner moves."""
        return self._periodic

    @periodic.setter
    def periodic(self, periodic):
        self._periodic = periodic
        if periodic is not None:
            for tmp_move in self._proposing_moves:
                if tmp_move.periodic is None:
                    tmp_move.periodic = periodic

    @property
    def _proposing_moves(self):
        """The inner moves that propose: each ``CombineMove`` is replaced by its sub-moves."""
        out = []
        for move in self.moves:
            out.extend(move.sub_moves if isinstance(move, CombineMove) else [move])
        return out

    @property
    def _moves_names(self):
        """Names of the inner moves that propose. If two moves have the same name, the first is used and the rest are suffixed with ``_1``, ``_2``, etc."""
        out = []
        for move in self._proposing_moves:
            name = type(move).__name__
            if name in out:
                i = 1
                while f"{name}_{i}" in out:
                    i += 1
                name = f"{name}_{i}"
            out.append(name)
        return out

    @staticmethod
    def _contains_flow(move) -> bool:
        """Whether ``move`` is a flow move or a ``CombineMove`` with one inside."""
        if isinstance(move, CombineMove):
            return any(_is_flow(sub) for sub in move.sub_moves)
        return _is_flow(move)

    def _draw_weights(self) -> np.ndarray:
        """Inner-move weights for this iteration: during ``flow_burnin``, the moves without a flow, renormalised."""
        if self._iterations >= self.flow_burnin or not self._has_flow.any():
            return self.move_weights
        weights = np.where(self._has_flow, 0.0, self.move_weights)
        return weights / weights.sum()

    # --- what the flow moves do, for the log --- #
    #: Folder where every iteration's rows handed to the flow trainer are saved as
    #: ``<branch>_buffer_<iteration>.npy``, shape ``(nleaves, n_snapshots, nwalkers, ndim)``; ``None``: not saved.
    #: Settable from a stage's ``attributes``.
    flow_buffer_dump_dir = None

    def _dump_flow_buffer(self, ring_buffer: dict) -> None:
        """Save the rows handed to the flow trainer in this iteration, if :attr:`flow_buffer_dump_dir` is set."""
        if self.flow_buffer_dump_dir is None or not ring_buffer:
            return
        os.makedirs(self.flow_buffer_dump_dir, exist_ok=True)
        path = os.path.join(self.flow_buffer_dump_dir, f"{self.branch_name}_buffer_{self._iterations:05d}.npy")
        np.save(path, np.stack([ring_buffer[leaf] for leaf in sorted(ring_buffer)]))

    def _log_flow_fit(self, move) -> None:
        """Log the fit summary of ``move``'s data transform, once per loaded flow version (if it has one)."""
        summary = getattr(move.flow.data_transform, "fit_summary", None)
        version = move._loaded_version
        if not summary or self._flow_fit_logged.get(id(move)) == version:
            return
        self._flow_fit_logged[id(move)] = version
        for line in fit_summary_lines(self.branch_name, version, summary):
            logger.info(line)

    # --- inner autocorrelation time (the recipe's RepeatController sets the repeats from it) --- #
    record_inner_chain = False  # keep every repeat's cold-chain coordinates of the leaf being updated
    inner_window = 20  # calls to propose whose chain is kept
    _inner_chains = None  # leaf -> deque of its last visits' cold chains, each [num_repeats, nwalkers, ndim]
    _inner_calls = 0  # calls to propose since reset_inner_act

    def reset_inner_act(self, keep_chain: bool = False) -> None:
        """Start counting the calls again; unless ``keep_chain``, forget the recorded chain too."""
        self._inner_calls = 0
        if not keep_chain:
            self._inner_chains = {}

    def _add_inner_visit(self, leaf: int, chain: np.ndarray) -> None:
        """Add one visit of ``leaf``, its cold chain ``[num_repeats, nwalkers, ndim]``, to the leaf's chain."""
        from collections import deque

        if self._inner_chains is None:
            self._inner_chains = {}
        visits = self._inner_chains.get(leaf)
        if visits is None or visits.maxlen != self.inner_window:
            visits = self._inner_chains[leaf] = deque(visits or (), maxlen=self.inner_window)
        visits.append(chain)

    def inner_act(self) -> tuple[float, int]:
        """``(tau, ncalls)``: the integrated ACT of the cold chain in units of proposal repeats, and the calls to
        ``propose`` since :meth:`reset_inner_act`. The largest over the leaves and their parameters.

        Each leaf's chain is its last :attr:`inner_window` visits put end to end, so the ACT does not have to fit
        in one call; between two visits the other blocks move, as they do in the stored chain. NaN when that
        chain is too short to resolve the ACT of some leaf (under about five ACTs).

        The walker-permuting swap needs no special handling: it only randomises which walkers are paired across
        the rungs, so what a cold slot gets from it is a proper transition.
        """
        from lisatools.sampling.utility import branch_periods, variogram, variogram_act

        if not self._inner_chains:
            return np.nan, self._inner_calls
        periods = branch_periods(getattr(self, "_periodic", None), self.branch_name)
        taus = [variogram_act(variogram(np.concatenate(list(v)), periods)) for v in self._inner_chains.values()]
        return (np.nan if np.isnan(taus).any() else float(max(taus))), self._inner_calls

    def apply_settings(self, num_repeats: int | None = None, weights=None) -> None:
        """Change the proposals per leaf visit and the inner-move weights (e.g. at a recipe step).

        ``weights`` follows ``self.moves`` (unnormalised, >= 0, positive sum); ``None`` keeps the current value.
        A zero weight switches a move off; during ``flow_burnin`` some move without a flow must keep a weight.
        """
        if num_repeats is not None:
            if isinstance(num_repeats, bool) or int(num_repeats) != num_repeats or num_repeats < 1:
                raise ValueError(f"{self.branch_name}: num_repeats must be a positive integer, not {num_repeats!r}.")
            self.num_repeats = int(num_repeats)
        if weights is None:
            return
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(self.moves),):
            raise ValueError(f"{self.branch_name}: {len(self.moves)} inner moves, got weights {weights.tolist()}.")
        if (weights < 0).any() or not np.isfinite(weights).all() or weights.sum() <= 0:
            raise ValueError(f"{self.branch_name}: weights must be finite, >= 0 and not all 0; got {weights.tolist()}.")
        if self._iterations < self.flow_burnin and self._has_flow.any() and weights[~self._has_flow].sum() <= 0:
            raise ValueError(
                f"{self.branch_name}: during flow_burnin ({self.flow_burnin} iterations) a move without a flow "
                f"needs a weight; got {weights.tolist()}."
            )
        self.move_weights = weights / weights.sum()

    @staticmethod
    def _check_no_gibbs_setup(move):
        """Inner moves propose on every parameter of the leaf: reject a ``gibbs_sampling_setup``."""
        if getattr(move, "gibbs_sampling_setup", None) is not None:
            raise ValueError(
                f"{type(move).__name__}: inner moves of the add/remove move propose on every parameter and"
                " cannot take a gibbs_sampling_setup; split the parameters inside one move instead"
                " (e.g. eryn.moves.FlowGaussianMove)."
            )

    def _validate_prior(self, prior: ProbDistContainer | list[ProbDistContainer]):
        """Check that the prior is compatible with the branch's coordinates.

        Args:
            prior: Prior distribution container for the branch.

        Raises:
            ValueError: If the prior is not compatible with the branch's coordinates.
        """
        if isinstance(prior[self.branch_name], list):
            if len(prior[self.branch_name]) != self.nleaves_max:
                raise ValueError(
                    f"Prior list length {len(prior[self.branch_name])} does not match nleaves_max {self.nleaves_max}."
                )
            for i, p in enumerate(prior[self.branch_name]):
                if p.ndim != self.ndim:
                    raise ValueError(
                        f"Prior at index {i} has ndim {p.ndim} which does not match branch ndim {self.ndim}."
                    )
        else:
            if prior[self.branch_name].ndim != self.ndim:
                raise ValueError(
                    f"Prior has ndim {prior[self.branch_name].ndim} which does not match branch ndim {self.ndim}."
                )

    def get_prior_for_leaf(self, leaf_index: int) -> ProbDistContainer:
        """Get the prior distribution for a specific leaf.

        Args:
            leaf_index: Index of the leaf.
        
        Returns:
            Prior distribution container for the specified leaf.
        Raises:
            IndexError: If the leaf_index is out of bounds.
        """
        prior_branch = self.priors[self.branch_name]

        if isinstance(prior_branch, list):
            if leaf_index < 0 or leaf_index >= len(prior_branch):
                raise IndexError(
                    f"Leaf index {leaf_index} is out of bounds for prior list of length {len(prior_branch)}."
                )
            return prior_branch[leaf_index]
        else:
            return prior_branch
    
    @property
    def sub_moves(self):
        """Inner moves driven by this move; each keeps its own acceptance counters.

        Returns a fresh list (mirroring :class:`eryn.moves.CombineMove.sub_moves`)
        so a caller mutating the returned list cannot corrupt ``self.moves``.
        """
        return list(self.moves)

    def _record_inner_acceptance(self, inner_move, accepted):
        """Fold one repeat's result into ``inner_move``'s standard counters.

        Args:
            inner_move (:class:`eryn.moves.Move`): The move that was drawn.
            accepted (np.ndarray): Boolean acceptance for this repeat, shape
                ``(ntemps_full, nwalkers)``. Only the temperatures this move
                uses are ever set, so the tail is dropped.

        An inner move instance can also be shared with an ``EnsembleSampler``
        (e.g. via ``mbh_info["pe_info"]["inner_moves"]``), which unconditionally
        overwrites ``move.accepted`` with a freshly zeroed ``(ntemps, nwalkers)``
        buffer of its own on every run; if that buffer's shape does not match
        ours we re-seed it here instead of raising inside ``propose`` and
        taking down a multi-hour run.
        """
        # the counter array is float: `bool += bool` saturates at 1 and would
        # cap every per-move count at a single accept per walker
        expected = (self.ntemps, self.nwalkers)
        current = getattr(inner_move, "_accepted", None)
        if current is None or current.shape != expected:
            inner_move.accepted = np.zeros(expected)
            inner_move.num_proposals = 0
        inner_move.accepted += accepted[: self.ntemps]
        inner_move.num_proposals += 1

    def free_gpu_memory(self):
        if self.xp is not np:
            self.xp.get_default_memory_pool().free_all_blocks()

    def check_add_skip_swap_info(self, state):
        """Populate ``skip_swap_branches`` on each per-leaf temperature control.

        Branches other than :attr:`branch_name` are skipped during temperature
        swapping so this move does not corrupt unrelated branches.
        """

        if self.temperature_controls[0].skip_swap_branches is not None:
            return

        if len(state.branches) > 1:
            skip_swap_branches = [key for key in state.branches.keys()]
            skip_swap_branches.remove(self.branch_name)

        else:
            skip_swap_branches = []

        for i in range(self.nleaves_max):
            self.temperature_controls[i].skip_swap_branches = skip_swap_branches

    def _apply_cold_chain_sources(self, coords, sign):
        """One-at-a-time waveform generation + apply to keep peak RAM flat.

        The ``sign`` is the sign of the template in the *residual*:
        ``sign=+1`` adds it back (``add_back_in_cold_chain_sources``, the
        EXPOSE step, ``r = d - h -> d``) and ``sign=-1`` subtracts it
        (``remove_cold_chain_sources``, the FOLD-BACK step, ``r = d -> d - h``).
        The method names describe what happens to the *fit*, the sign what
        happens to the residual -- they read as opposites on purpose. Getting
        this pairing backwards exposes ``d - 2h`` instead of ``d`` and silently
        corrupts every proposal (see ``_verify_entry_vs_acs``).

        Matches the previous batched path semantically but never holds more
        than a single source's waveform in memory.
        """
        _free_pool()
        import gc
        for i in range(coords.shape[0]):
            sig = self.get_waveform_here(coords[i])
            self.acs.signal_operation(sign, [sig], data_index=np.array([i]))
            del sig
            gc.collect()
            _free_pool()

    def add_back_in_cold_chain_sources(self, coords):
        """Add current cold-chain sources back into the residual (one walker at a time)."""
        self._apply_cold_chain_sources(coords, sign=+1)

    def remove_cold_chain_sources(self, coords):
        """Subtract current cold-chain sources from the residual (one walker at a time)."""
        self._apply_cold_chain_sources(coords, sign=-1)

        # ll_tmp3 = self.acs.likelihood(
        #     source_only=True
        # )  #  - xp.sum(xp.log(xp.asarray(psd[:2])), axis=(0, 2))).get()

    def get_waveform_here(self, coords: np.ndarray) -> DomainBase:
        """Get the waveforms for a single given source coordinates.

         It calls ``waveform_gen`` and returns a :class:`~lisatools.domains.DomainBase`
        (e.g. :class:`~lisatools.domains.STFTSignal` or
        :class:`~lisatools.domains.FDSignal`).

        Args:
            coords: Source coordinates, shape ``(ndim)``.

        Returns:
            :class:`~lisatools.domains.DomainBase`.

        """
        return self.waveform_gen(*coords, **self.waveform_gen_kwargs)

    def get_waveforms_here(self, coords: np.ndarray) -> DomainBaseArray | list[DomainBase]:
        """Get the waveforms for the given source coordinates.

        Each call to ``waveform_gen`` returns a :class:`~lisatools.domains.DomainBase`
        (e.g. :class:`~lisatools.domains.STFTSignal` or
        :class:`~lisatools.domains.FDSignal`).  The results are collected into a
        :class:`~lisatools.domains.DomainBaseArray`, which batches them for
        vectorized downstream operations when all signals share the same
        domain settings.

        Args:
            coords: Source coordinates, shape ``(n_sources, ndim)``.

        Returns:
            :class:`~lisatools.domains.DomainBaseArray` of length ``n_sources``.

        """
        _free_pool()

        waveforms = []
        for i in range(coords.shape[0]):
            waveforms.append(self.get_waveform_here(coords[i]))

        return DomainBaseArray(waveforms)

    def setup_likelihood_here(self, coords):
        """Hook for subclasses to set up state before computing the likelihood."""
        pass

    def compute_acs_like(self, coords_in, data_index, signal_gen, **kwargs):
        """
        Compute the likelihood for the given coordinates and data index using the analysis container array.

        Args:
            coords_in: coordinates of the sources for which we want to compute the likelihood. Shape is (n_sources, ndim).
            data_index: index of the data for which we want to compute the likelihood. Shape is (n_sources,).
            signal_gen: waveform generator function to use for computing the likelihood. This is needed because in some cases we need to compute the likelihood with a different waveform generator than the one used for proposing new sources, for example when using heterodyned likelihoods.
            kwargs: additional keyword arguments for the likelihood computation function.

        Returns:
            ll: likelihood for the given coordinates and data index. Shape is (n_sources,).
        """
        # TODO: we should probably move the prior in here even though
        # in general with current setup it should only be points in the prior
        # that make it here
        data_index_np = asnumpy(data_index)
        ll = np.full_like(data_index_np, -1e300, dtype=float)
        source_only = kwargs.pop("source_only", False)

        # batched generation: one waveform call for all sources (stft_tof)
        all_templates = signal_gen(*coords_in.T, **self.waveform_gen_kwargs)

        for i in range(coords_in.shape[0]):
            template = all_templates[i]
            if isinstance(template, np.ndarray) or (
                xp is not np and isinstance(template, xp.ndarray)
            ):
                # raw-array batch output: tag it with the data's settings so
                # template_likelihood receives a DomainBase (DataResidualArray
                # is deprecated -- domains are communicated by settings class).
                settings = self.acs[int(data_index_np[i])].data.settings
                template = settings.associated_class(template, settings)
            ll[i] = self.acs[int(data_index_np[i])].template_likelihood(
                template,
                include_psd_info=not source_only,
                **kwargs,
            )

        return ll

    def compute_like(self, coords_in, data_index):
        """
        Compute the likelihood for the given coordinates and data index.

        Args:
            coords_in: coordinates of the sources for which we want to compute the likelihood. Shape is (n_sources, ndim).
            data_index: index of the data for which we want to compute the likelihood. Shape is (n_sources,).

        Returns:
            ll: likelihood for the given coordinates and data index. Shape is (n_sources,).
        """
        return self.compute_acs_like(
            coords_in, data_index, signal_gen=self.waveform_gen, **self.waveform_like_kwargs
        )

    def _fancy_swap_now(self, repeat):
        """Whether the walker-permuting (fancy) temperature swap fires now.

        if ``permute_every`` is a boolean, the swap fires on the final in-model repeat.
        If ``permute_every`` is an integer, the swap fires every ``permute_every`` repeats.
        It fires exactly ONCE per leaf visit:
        the in-model stretch repeats run undisturbed, then the ensemble
        permutes across the ladder before the updated sources fold back.

        Args:
            repeat: index of the current in-model repeat.

        Returns:
            ``True`` if the swap should permute walkers on this repeat.
        """
        if isinstance(self.permute_every, bool):
            return self.permute_every and repeat == self.num_repeats - 1
        
        return self.permute_every > 0 and repeat > 0 and (repeat % self.permute_every == 0 or repeat == self.num_repeats - 1)

    def _verify_entry_vs_acs(self, prev_logl, cold_ref, leaf):
        """The expose invariant: the cold-chain ``prev_logl`` scored against the
        freshly EXPOSED residual must reproduce the full ACS likelihoods from
        just before the expose.

        Algebraically ``r_exposed - h_current == r_full``, so
        ``template_likelihood(h)`` on the exposed residual and
        ``acs.likelihood()`` on the pre-expose residual are the same number.
        A large per-walker SPREAD in the difference means the expose/fold
        choreography (or the scoring path) is inconsistent with the residual
        state -- this is the check that catches the ``d - 2h`` expose-sign
        class of bug. A constant offset with ~zero spread is a benign
        normalization convention.

        Warns by default; ``{BRANCH}_CHECK_LL=strict`` raises, ``=0`` disables.

        Args:
            prev_logl: likelihoods at the current coords scored against the
                exposed residual. Shape ``(ntemps, nwalkers)``; row 0 is cold.
            cold_ref: ``acs.likelihood()`` captured before the expose.
            leaf: leaf index, for the message.
        """
        if cold_ref is None:
            return

        cold = np.asarray(asnumpy(prev_logl[0]), dtype=float)
        ref = np.asarray(asnumpy(cold_ref), dtype=float).reshape(-1)
        if ref.size != cold.size:
            # e.g. the ACS array holds more containers than this move's
            # walkers -- nothing to compare against, so stay quiet.
            return
        ref = ref.reshape(cold.shape)

        both = (
            np.isfinite(cold) & np.isfinite(ref)
            & (cold > -1e299) & (ref > -1e299)
        )
        if not np.any(both):
            return

        diff = cold[both] - ref[both]
        spread = float(diff.max() - diff.min())
        med = float(np.median(diff))
        if spread <= 1 and abs(med) <= 5.0:
            return

        msg = (
            f"{self.branch_name} leaf {leaf}: EXPOSE INVARIANT VIOLATED -- "
            f"cold prev_logl vs pre-expose ACS lnL: median offset "
            f"{med:.6e}, spread {spread:.6e} over {int(both.sum())} walkers. "
            "Large spread/offset means the exposed residual or scoring path "
            "is wrong (e.g. template subtracted instead of added at expose)."
        )
        if self.check_ll_mode == "strict":
            raise ValueError(msg)
        logger.warning(msg)
        if DEBUG_MODE:
            breakpoint()

    def setup(self, model, state):
        """Per-iteration setup hook."""
        
        # run the inner moves setup if they have a setup method
        for move in self._proposing_moves:
            if hasattr(move, "setup"):
                move.setup(state.branches_coords)

            if _is_flow(move):
                logger.info(f"Flow move version: {move._loaded_version}")
                self._log_flow_fit(move)



    def log_like_for_fancy_swaping(self, x, supps=None, branch_supps=None, **kwargs):
        """
        Compute the log likelihood for the given coordinates and data index for use in fancy swapping.
        This is needed because when permuting the coordinates during tempering, we need to recompute the likelihood against the new set of residuals and covariance matrix.

        Args:
            x: Dictionary of coordinates of the sources for which we want to compute the likelihood.
                The coordinates are expected to be in the shape (ntemps, nwalkers, nleaves_max, ndim).
            supps: supplimental information for the likelihood computation. #todo add
            branch_supps: Branch supplimental. #todo add

        Returns:
            ll: likelihood for the given coordinates and data index. Shape is (ntemps, nwalkers).
            blobs: blobs for the given coordinates and data index. Default is None.
        """
        assert x[self.branch_name].ndim == 4 and x[self.branch_name].shape[1] == self.nwalkers
        # shape is (nwalkers, 1 (nleaves_max), ndim)
        ntemps = x[self.branch_name].shape[0]

        coords = x[self.branch_name].reshape(-1, x[self.branch_name].shape[-1])
        data_index_in = np.tile(np.arange(self.nwalkers), (ntemps, 1)).flatten().astype(np.int32)

        coords_in = self.transform_fn.both_transforms(coords)

        # TODO: need to be careful here when heterodyning about if it is "close"
        output = (
            self.compute_like(
                coords_in,
                data_index=data_index_in,
            )
            .reshape((ntemps, self.nwalkers))
            .real
        )
        return output, None  # AS: match psd? I'm not sure

    def get_split_inds(self):
        all_inds = np.tile(np.arange(self.nwalkers), (self.ntemps, 1))
        inds = all_inds % self.nsplits
        if self.randomize_split:
            [np.random.shuffle(x) for x in inds]

        return inds

    def _propose_step(
        self, move, model, new_state, leaf, prior_here, temperature_control_here,
        prev_logl, prev_logp, prev_logP, temp_inds_base, walker_inds_base, ntemps_full,
    ):
        """One inner move over every walker split of ``leaf``: propose, score, accept.

        The leaf's coords in ``new_state`` and ``prev_logl`` / ``prev_logp`` / ``prev_logP`` are updated in
        place for the accepted walkers. Returns the accepted walkers, shape ``(ntemps_full, nwalkers)``.
        """
        ndim = new_state.branches[self.branch_name].coords.shape[-1]
        move_name = move.__class__.__name__
        accepted = np.zeros((ntemps_full, self.nwalkers), dtype=bool)

        if _is_flow(move):
            move.active_condition = leaf
            # Temperature-scaled base (see ConditionalFlowMove.active_betas):
            # refresh every repeat from this leaf's live beta ladder, the
            # same object the acceptance step below reads via
            # temperature_control_here.betas.
            move.active_betas = temperature_control_here.betas

        # Split the ensemble in half and iterate over these two halves.
        inds = self.get_split_inds()

        for split in range(self.nsplits):
            # get split information
            S1 = inds == split
            num_total_here = np.sum(inds == split)
            nwalkers_here = np.sum(S1[0])

            temp_inds_here = temp_inds_base[inds == split]
            walker_inds_here = walker_inds_base[inds == split]

            # prepare the sets for each model
            # goes into the proposal as (ntemps * (nwalkers / subset size), nleaves_max, ndim)
            sets = [
                new_state.branches[self.branch_name]
                .coords[: self.ntemps][inds == j][:, leaf]
                .reshape(self.ntemps, -1, 1, ndim)
                for j in range(self.nsplits)
            ]

            old_points = sets[split].reshape((self.ntemps, nwalkers_here, ndim))

            # setup s and c based on splits
            s = {self.branch_name: sets[split]}
            c = {self.branch_name: sets[:split] + sets[split + 1 :]}

            # Get the move-specific proposal (on every parameter of the leaf)
            if isinstance(move, RedBlueMove):
                q, factors = move.get_proposal(s, c, model.random)
            else:
                q, factors = move.get_proposal(s, model.random)

            new_points = q[self.branch_name].reshape((self.ntemps, nwalkers_here, ndim))

            # Compute prior of the proposed position
            # new_inds_prior is adjusted if product-space is used
            logp = prior_here.logpdf(new_points.reshape(-1, ndim))
            in_prior = ~np.isinf(logp)
            logl = np.full_like(logp, -1e300)

            if np.any(in_prior):
                if self.pad_out_of_prior and np.any(~in_prior):
                    padded = new_points.reshape(-1, ndim).copy()
                    padded[~in_prior] = new_points.reshape(-1, ndim)[in_prior][0]
                    new_points_in = self.transform_fn.both_transforms(padded)

                    data_index = np.asarray(walker_inds_here.astype(np.int32))

                    all_logl = self.compute_like(new_points_in, data_index=data_index)
                    logl = np.where(in_prior, all_logl, -1e300)

                else:
                    new_points_in = self.transform_fn.both_transforms(
                        new_points.reshape(-1, ndim)[in_prior]
                    )

                    # Compute the lnprobs of the proposed position.
                    data_index = np.asarray(walker_inds_here[in_prior].astype(np.int32))
        
                    logl[in_prior] = self.compute_like(
                            new_points_in,
                            data_index=data_index,
                        )

            if DEBUG_MODE:
                logger.debug(f"average proposed logl: {logl[in_prior].mean()}.")

            if np.any(logl[in_prior] < -1e10) or np.any(logl[in_prior] > 1e30):
                logger.warning(f"Suspicious likelihood encountered in propose: min = {logl[~np.isinf(logp)].min()}, max = {logl[~np.isinf(logp)].max()}. This could be a sign of numerical issues.")
                if DEBUG_MODE:
                    breakpoint()
            # print(f"new logl: {logl}. elapsed: {time.time() - tic}")

            logl = logl.reshape(self.ntemps, nwalkers_here)

            logp = logp.reshape(self.ntemps, nwalkers_here)
            prev_logp_here = prev_logp[inds == split].reshape(self.ntemps, nwalkers_here)

            prev_logl_here = prev_logl[inds == split].reshape(self.ntemps, nwalkers_here)

            prev_logP_here = temperature_control_here.compute_log_posterior_tempered(
                prev_logl_here, prev_logp_here
            )
            logP = temperature_control_here.compute_log_posterior_tempered(logl, logp)

            lnpdiff = factors + logP - prev_logP_here

            keep = lnpdiff > np.log(model.random.rand(self.ntemps, nwalkers_here))
            if _is_flow(move):
                self._flow_stats.add(leaf, factors, keep)

            temp_inds_update = temp_inds_here[keep.flatten()]
            walker_inds_update = walker_inds_here[keep.flatten()]

            accepted[: self.ntemps][(temp_inds_update, walker_inds_update)] = True

            # update state information
            new_state.branches[self.branch_name].coords[
                (
                    temp_inds_update,
                    walker_inds_update,
                    np.full_like(walker_inds_update, leaf),
                )
            ] = new_points[keep].reshape(len(temp_inds_update), ndim)

            prev_logl[(temp_inds_update, walker_inds_update)] = logl[keep].flatten()
            prev_logp[(temp_inds_update, walker_inds_update)] = logp[keep].flatten()
            prev_logP[(temp_inds_update, walker_inds_update)] = logP[keep].flatten()

            # if _is_flow(move):
                # log debug information for flow move
                # logger.debug(f"Flow move {move_name} accepted {np.sum(keep)} out of {len(keep.flatten())} proposals for leaf {leaf}.")

                # logger.debug(f"MH factors: {factors.flatten()}")
                # logger.debug(f"prev_logP: {prev_logP_here.flatten()}")
                # logger.debug(f"logP: {logP.flatten()}")
                # logger.debug(f"lnpdiff: {lnpdiff.flatten()}")

        return accepted

    def propose(self, model, state):
        """Generate proposals by removing, updating, and re-adding each leaf.

        # TODO/DOCS: detailed acceptance/swap accounting; see code for the per-leaf
        loop and the ``compute_like`` calls used to score proposals.

        Args:
            model: ``eryn`` model object containing ``analysis_container_arr``,
                ``random``, etc.
            state: Current sampler state.

        Returns:
            Tuple ``(new_state, accepted)``.
        """
        self.setup(model, state)
        tic = time.time()
        self._dbg_step += 1
        draw_weights = self._draw_weights()  # flow moves are left out during flow_burnin
        self._iterations += 1
        self._flow_stats.reset()

        # snapshot the cold-chain counters so the end-of-step log reports this
        # step's acceptance rather than the cumulative fraction since launch
        acc_start = {
            id(m): (np.array(m.accepted[0], copy=True), m.num_proposals) for m in self._proposing_moves
        }
        self_acc_start = (np.array(self.accepted[0], copy=True), self.num_proposals)

        if not np.any(state.branches[self.branch_name].inds):
            ntemps, nwalkers = state.branches[self.branch_name].shape[:2]
            _accepted = np.zeros((ntemps, nwalkers), dtype=bool)
            return state, _accepted

        new_state = deepcopy(state)

        # self.acs = model.analysis_container_arr
        self.check_add_skip_swap_info(state)

        # mapping information
        temp_inds_base = np.repeat(np.arange(self.ntemps)[:, None], self.nwalkers, axis=-1)
        walker_inds_base = np.tile(np.arange(self.nwalkers), (self.ntemps, 1))

        # randomize order
        leaves_random_order = np.random.permutation(np.arange(self.nleaves_max))

        ring_buffer = dict() # prepare a ring buffer to store the proposed points to be submitted to an eventual flow proposal.

        if self.record_inner_chain:
            self._inner_calls += 1

        for leaf in leaves_random_order:

            leaf_buffer = []
            inner_chain = []  # the cold chain of every repeat (record_inner_chain)
            # guard against leaves with False
            assert np.all(
                state.branches[self.branch_name].inds[0, 0, leaf]
                == state.branches[self.branch_name].inds[:, :, leaf]
            )
            if not state.branches[self.branch_name].inds[0, 0, leaf]:
                continue
            # second step of randomizing order (making sure it does not run over)

            # fill this temperature control with temperatures from current state
            temperature_control_here = self.temperature_controls[leaf]

            temperature_control_here.betas[:] = new_state.sub_states[self.branch_name].betas_all[
                leaf
            ][
                : self.ntemps
            ]  # as: make sure only local ntemps are used

            prior_here = self.get_prior_for_leaf(leaf)
            # ntemps_full = new_state.sub_states[self.branch_name].betas_all[leaf].shape[0]

            ntemps_full, _, _, ndim = new_state.branches[self.branch_name].coords.shape

            # Cold-chain ACS reference BEFORE the expose, consumed by the
            # expose invariant: scoring the current coords against the exposed
            # residual must reproduce these values.
            _cold_ref = None
            if (
                self.check_ll_mode != "0"
                and self._dbg_step % self.check_ll_every == 0
            ):
                _cold_ref = asnumpy(self.acs.likelihood(source_only=True))

            # remove the cold chain sources FROM THE FIT: add their templates
            # back into the residual (r = d - h  ->  r = d), exposing this leaf.
            removal_coords = new_state.branches[self.branch_name].coords[0, :, leaf]
            removal_coords_in = self.transform_fn.both_transforms(removal_coords)
            self.add_back_in_cold_chain_sources(removal_coords_in)

            self.setup_likelihood_here(removal_coords_in)

            old_coords = (
                new_state.branches[self.branch_name]
                .coords[: self.ntemps, :, leaf]
                .reshape(-1, ndim)
            )
            old_coords_in = self.transform_fn.both_transforms(old_coords)

            data_index_in = (
                np.tile(np.arange(self.nwalkers), (self.ntemps, 1)).flatten().astype(np.int32)
            )
            # TODO: fix this
            # prev_logl = self.waveform_gen.get_direct_ll(fd, data_residuals.flatten(), psd.flatten(), self.df, *old_coords_in.T, noise_index=noise_index, data_index=data_index, **self.waveform_kwargs).reshape((ntemps, nwalkers)).real.get()
            # TODO: check if psd term is included properly here at each step
            # TODO: and check data index here
            prev_logl = (
                self.compute_like(
                    old_coords_in,
                    data_index=data_index_in,
                )
                .reshape((self.ntemps, self.nwalkers))
                .real
            )

            # if hasattr(self, "waveform_gen_method"):
            #     signal_gen = getattr(self.waveform_gen, self.waveform_gen_method)
            # else:
            #     signal_gen = self.waveform_gen
            
            # acs_like_here = self.compute_acs_like(old_coords_in, data_index=data_index_in, signal_gen=signal_gen, source_only=True).reshape((self.ntemps, self.nwalkers)).real
            # diff = prev_logl - acs_like_here

            # if np.any(np.abs(diff) > 1e-1):
            #         logger.warning(f"acs likelihood: {acs_like_here.flatten()}. proposed likelihood: {prev_logl.flatten()}. This could be a sign of numerical issues.")
            #         if DEBUG_MODE:
            #             breakpoint()
            #         else:
            #             raise ValueError(f"Large difference in log likelihood encountered: {np.abs(diff).max()}. This could be a sign of numerical issues.")

            if (
                self.check_ll_mode != "0"
                and self._dbg_step % self.check_ll_every == 0
            ):
                self._verify_entry_vs_acs(prev_logl, _cold_ref, leaf)

            if np.any(prev_logl < -1e10) or np.any(prev_logl > 1e30):
                logger.warning(f"Very low log likelihood encountered in propose: min = {prev_logl.min()}, max = {prev_logl.max()}. This could be a sign of numerical issues.")
                if DEBUG_MODE:
                    breakpoint()

            prev_logp = (
                prior_here
                .logpdf(old_coords)
                .reshape((self.ntemps, self.nwalkers))
            )

            prev_logP = temperature_control_here.compute_log_posterior_tempered(
                prev_logl, prev_logp
            )

            # fix this need to compute prev_logl for all walkers
            _free_pool()
            for repeat in tqdm(range(self.num_repeats), desc=f"{self.branch_name} update, leaf {leaf}"):

                # pick move; a CombineMove runs its sub-moves in order, each with its own accept/reject
                move_here = self.moves[
                    model.random.choice(np.arange(len(self.moves)), p=draw_weights)
                ]
                steps = move_here.sub_moves if isinstance(move_here, CombineMove) else [move_here]

                accepted = np.zeros((ntemps_full, self.nwalkers), dtype=bool)
                for step in steps:
                    step_accepted = self._propose_step(
                        step, model, new_state, leaf, prior_here, temperature_control_here,
                        prev_logl, prev_logp, prev_logP, temp_inds_base, walker_inds_base, ntemps_full,
                    )
                    self._record_inner_acceptance(step, step_accepted)
                    accepted |= step_accepted

                # acceptance tracking (a combined repeat counts as accepted if any of its steps was)
                self.accepted += accepted
                # print(self.accepted[0])
                self.num_proposals += 1

                # TODO: include PSD likelihood in swaps?
                # temperature swaps
                # make swaps
                coords_for_swap = {
                    self.branch_name: new_state.branches_coords[self.branch_name][
                        :, :, leaf
                    ].copy()[:, :, None]
                }

                fancy_swap = self._fancy_swap_now(repeat)
                if fancy_swap:
                    logger.debug(
                        "%s leaf %d repeat %d: fancy (walker-permuting) "
                        "temperature swap",
                        self.branch_name, leaf, repeat,
                    )
                compute_log_like = self.log_like_for_fancy_swaping

                # TODO: check permute make sure it is okay
                (
                    coords_for_swap,
                    prev_logP,
                    prev_logl,
                    prev_logp,
                    inds,
                    blobs,
                    supps,
                    branch_supps,
                ) = temperature_control_here.temperature_swaps(
                    coords_for_swap,
                    prev_logP.copy(),
                    prev_logl.copy(),
                    prev_logp.copy(),
                    branch_supps={self.branch_name: None},  # TODO: adjust this to be flexible
                    fancy_swap=fancy_swap,
                    compute_log_like=compute_log_like,
                    permute_here=fancy_swap,
                )

                temperature_control_here.adapt_temps()

                new_state.branches_coords[self.branch_name][:, :, leaf] = coords_for_swap[
                    self.branch_name
                ][:, :, 0]

                if self.record_inner_chain:
                    inner_chain.append(new_state.branches_coords[self.branch_name][0, :, leaf].copy())

                # Thin the flow-trainer feed: only every flow_buffer_thin-th
                # snapshot (and always the last) is kept, so the submitted
                # rows are semi-independent instead of near-duplicate runs
                # (see flow_buffer_thin in the class docstring).
                if (
                    (repeat + 1) % self.flow_buffer_thin == 0
                    or repeat == self.num_repeats - 1
                ):
                    leaf_buffer.append(
                        new_state.branches_coords[self.branch_name][0, :, leaf].copy()
                    )

            # ll_tmp1 = -1/2 * 4 * self.df * xp.sum(data_residuals[:2].conj() * data_residuals[:2] / psd[:2], axis=(0, 2)).get()
            # (n_snapshots, nwalkers, ndim): the walker axis lets a FlowGaussianMove estimate within-mode spreads
            ring_buffer[leaf] = np.array(leaf_buffer)
            if inner_chain:
                self._add_inner_visit(int(leaf), np.array(inner_chain))
            # add back cold chain sources
            _free_pool()

            add_coords = new_state.branches[self.branch_name].coords[0, :, leaf]
            add_coords_in = self.transform_fn.both_transforms(add_coords)
            # fold the (updated) cold-chain sources back INTO the fit:
            # subtract their templates from the residual (r = d -> d - h_new).
            self.remove_cold_chain_sources(add_coords_in)

            # read out all betas from temperature controls
            new_state.sub_states[self.branch_name].betas_all[leaf][
                : self.ntemps
            ] = temperature_control_here.betas
            # print(leaf)

            # ll_tmp2 = -1/2 * 4 * self.df * xp.sum(data_residuals[:2].conj() * data_residuals[:2] / psd[:2], axis=(0, 2)).get()

            logger.info(f"{self.branch_name} leaf {leaf} complete ({time.time() - tic:.1f}s)")

        # udpate at the end
        logger.info(f"{self.branch_name} proposal complete - all leaves processed ({time.time() - tic:.1f}s total)")
        for line in self._flow_stats.lines(self.branch_name):
            logger.info(line)

        # the trainer is fed from the first iteration, so the flow is trained by the end of flow_burnin
        if flow_move_available:
            self._dump_flow_buffer(ring_buffer)
            for move in self._proposing_moves:
                if _is_flow(move):
                    # full rows per walker: the flow move flattens them for its trainer, and a
                    # FlowGaussianMove slices its flow columns and adapts its Gaussian itself
                    move.submit_by_leaf(ring_buffer)
                    logger.info("Current repeats submitted to flow move")
        # new_state.log_like[(temp_inds_update, walker_inds_update)] = logl.flatten()
        # new_state.log_prior[(temp_inds_update, walker_inds_update)] = logp.flatten()
        # print("before computing current likelihood. elapsed: ", time.time() - tic)
        current_ll = (
            self.acs.likelihood()
        )  #  - xp.sum(xp.log(xp.asarray(psd[:2])), axis=(0, 2))).get()
        # print("after computing current likelihood. elapsed: ", time.time() - tic)
        if np.any(current_ll < 0.0):
            logger.warning(f"The ACS likelihood should always be positive given the psd contribution, but got {current_ll.min()}")
            logger.warning(f"The minimum proposed likelihood was {prev_logl.min()}.")
            if DEBUG_MODE:
                breakpoint()

        _free_pool()
        # TODO: add check with last used logl

        current_lp = (
            prior_here
            .logpdf(new_state.branches[self.branch_name].coords[0, :, :].reshape(-1, ndim))
            .reshape(new_state.branches[self.branch_name].shape[1:-1])
            .sum(axis=-1)
        )

        new_state.log_like[0] = current_ll
        # new_state.log_prior[0] = current_lp
        _free_pool()
        if not hasattr(self, "best_last_ll"):
            self.best_last_ll = current_ll.max()
            self.low_last_ll = current_ll.min()
        # print(self.branch_name, self.best_last_ll, current_ll.max(), current_ll.max() - self.best_last_ll)
        # print(current_ll.max(), self.best_last_ll, current_ll.min(), self.low_last_ll)
        self.best_last_ll = current_ll.max()
        self.low_last_ll = current_ll.min()

        if self.temperature_control is None:
            # this really does not matter
            self.temperature_control = self.temperature_controls[0]

        self.temperature_control.swaps_accepted = self.temperature_controls[0].swaps_accepted

        # new_state.log_prior[:] = model.compute_log_prior_fn(new_state.branches_coords, inds=new_state.branches_inds, supps=new_state.supplimental)
        # breakpoint()
        new_state.log_like[:] = (
            current_ll #self.acs.likelihood()
        )  #  - xp.sum(xp.log(xp.asarray(psd[:2])), axis=(0, 2))).get()

        self.free_gpu_memory()

        def _step_fraction(accepted, num_proposals, start):
            acc0, n0 = start
            if num_proposals < n0 or np.shape(acc0) != np.shape(accepted[0]):  # re-seeded mid-step
                acc0, n0 = 0.0, 0
            n = num_proposals - n0
            return float(np.mean((accepted[0] - acc0) / n)) if n > 0 else -1.0

        step_fractions = dict(zip(self._moves_names, [_step_fraction(m.accepted, m.num_proposals, acc_start[id(m)]) for m in self._proposing_moves]))
        logger.info(
            f"{self.branch_name} inner moves acceptance fractions (this step, cold chain): "
            f"{step_fractions}. elapsed: {time.time() - tic:.1f}s"
        )

        # logger.info(
        #     f"{self.branch_name} mean accepted fraction (this step, cold chain): "
        #     f"{_step_fraction(self.accepted, self.num_proposals, self_acc_start):.4f}"
        # )

        logger.debug(
            "Cumulative inner moves acceptance fractions: "
            f"{dict(zip(self._moves_names, [float(np.mean(m.acceptance_fraction[0])) if m.num_proposals else -1.0 for m in self._proposing_moves]))}. "
            f"elapsed: {time.time() - tic}"
        )



        return new_state, accepted

    def replace_residuals(self, old_state, new_state):
        """Swap the cold-chain contribution from ``old_state`` to ``new_state``.

        Domain-agnostic: the waveform generator returns a
        :class:`~lisatools.domains.DomainBase` (FD, STFT, WDM, ...) and the
        :class:`AnalysisContainerArray` dispatches the actual residual
        update by basis. The old FD-only implementation hand-assembled
        per-channel arrays from ``self.acs.fd``; that path is now
        unnecessary because :meth:`add_signal_to_residual` /
        :meth:`remove_signal_from_residual` work on any domain.
        """
        for leaf in range(old_state.branches[self.branch_name].shape[-2]):
            removal_coords = old_state.branches[self.branch_name].coords[0, :, leaf]
            removal_coords_in = self.transform_fn.both_transforms(removal_coords)
            self._apply_cold_chain_sources(removal_coords_in, sign=+1)

            add_coords = new_state.branches[self.branch_name].coords[0, :, leaf]
            add_coords_in = self.transform_fn.both_transforms(add_coords)
            self._apply_cold_chain_sources(add_coords_in, sign=-1)

        _free_pool()


# stft_tof addition: multi-GPU variant of the general add/remove move with
# per-device waveform-generator replicas. Kept through the merge; its
# interaction with the dev-side ACA sharding is reviewed in the dedicated
# multi-GPU pass.
def batched_templates(generator, like_method: str, like_kwargs: dict, coords_split: np.ndarray) -> tuple:
    """One split's rows as the likelihood kernel's arguments, from a single batched call of ``generator``.

    One array per parameter on the current device (each its own buffer, as JAX needs), then
    ``generator.<like_method>(*arrays, **like_kwargs)``, which returns
    ``(template_vals, start_freqs[, start_times])``.

    This is the default of :attr:`MultiGPUResidualAddRemoveMove.templates_for_split`. A move whose generator
    cannot take a batch supplies a function with the same signature (the EMRI move's per-source loop).
    """
    array = generator.xp.array
    args = tuple(array(coords_split[:, i]) for i in range(coords_split.shape[1]))
    return getattr(generator, like_method)(*args, **like_kwargs)


def _worker_likelihood(
    ctx, generator_name, snapshot_name, templates, like_method, like_kwargs, coords_split, data_index,
    noise_index, run_async,
) -> np.ndarray:
    """One split's templates and likelihoods, in its worker process (``parallel="workers"``).

    What the two per-split fan-outs of the threaded path do for one split, in one call: the templates from
    the worker's own generator (``templates``, see :func:`batched_templates`), then the batched kernel
    against the worker's snapshot of the residuals. Returns host likelihoods, one per row.
    """
    generator = ctx.objects[generator_name]
    group = ctx.objects[snapshot_name].group
    likelihood_args = templates(generator, like_method, like_kwargs, coords_split)
    index = group.xp.asarray
    out = group.compute_signal_likelihood(
        index(data_index, dtype=group.xp.int32),
        index(noise_index, dtype=group.xp.int32),
        *likelihood_args,
        run_async=run_async,
    )
    return np.asarray(asnumpy(out), dtype=np.float64)


def _worker_residual_templates(ctx, generator_name, segment_name, method, method_kwargs, rows) -> tuple:
    """One split's residual-side templates, generated in its worker and left in shared memory.

    For ``parallel="workers"``: the main process holds no generator on this card, so the templates of the
    sources it adds to or takes out of its residuals come from the worker. Each template is the generator's
    domain signal for one source; its array goes through the worker's :class:`WorkerSegment` and its
    settings travel as a :class:`~lisatools.utils.cardworkers.Rebuild` (class and recorded arguments),
    because some settings classes hold device arrays.

    Memory: the worker holds all of the split's templates on its card until they are written (the threaded
    path holds one at a time), next to its snapshot, and the segment keeps them in host memory until the
    branch's snapshot is released.

    Returns:
        ``(segment name, entries, settings)`` with one entry and one settings recipe per row.
    """
    from ...utils.cardsnapshot import WorkerSegment
    from ...utils.cardworkers import as_recipe

    generator = ctx.objects[generator_name]
    wave_gen = getattr(generator, method)
    arrays, settings = [], []
    for row in rows:
        signal = wave_gen(*row, **method_kwargs)
        if not isinstance(signal, DomainBase):
            raise TypeError(
                f"{type(generator).__name__}.{method} returned a {type(signal).__name__}; the workers "
                "can only hand a single domain signal per source to the main process."
            )
        arrays.append(signal.arr)
        settings.append(as_recipe(signal.settings))
        del signal
    segment = ctx.objects.get(segment_name)
    if segment is None:
        segment = ctx.objects[segment_name] = WorkerSegment()
    name, entries = segment.write(arrays)
    return name, entries, settings


class MultiGPUResidualAddRemoveMove(ResidualAddOneRemoveOneMove, MultiGPUMoveBase):
    """
    Wrapper around ResidualAddOneRemoveOneMove that runs the waveform generation and likelihood computation on multiple GPUs.

    Args:
    dcga: the C++ likelihood coordinator carrying the per-split strategies and per-split GPU assignment. Accepts an AnalysisContainerArray (resolved via ``dcga.acs``) or a deprecated DomainComputationGroupArray shim wrapping one.
    waveform_gen: waveform generator class that generates the waveforms for the sources given their coordinates.
    branch_name: name of the branch that this move will operate on.
    coords_shape: shape of the coordinates of the sources in the branch that this move will operate on.
    waveform_gen_method: name of the method of the waveform generator class to use for generating the waveforms for residual operations.
    waveform_gen_kwargs: keyword arguments for the waveform generator method.
    waveform_like_kwargs: keyword arguments for the likelihood computation function.
    num_repeats: number of times to repeat the proposal step for each leaf.
    transform_fn: transform container that contains the transforms to be applied to the coordinates before generating waveforms and computing likelihoods.
    priors: prior distribution container that contains the prior distributions for the sources in the branch.
    inner_moves: list of moves and their corresponding weights to be used for proposing new sources for each leaf.
    Tmax: maximum temperature for the temperature control.
    betas_all: array of betas for all leaves and temperatures. Shape is (nleaves_max, ntemps). If None, betas will be initialized as in TemperatureControl.
    permute_every:  gate for the walker-permuting (fancy) temperature swap: if bool, True enables, False disables. Fired once per leaf visit, on the final repeat. If int, > 0 is the cadence (in repeats) for the swap, <= 0 disables. Env override for a running config: ``{BRANCH_NAME}_PERMUTE_EVERY``.
    pad_out_of_prior: whether to pad proposed sources that are out of the prior bounds to avoid JIT compilation issues. If True, proposed sources that are out of the prior bounds will be replaced with the first in-prior point. 
    run_async: whether to run the waveform generation and likelihood computation asynchronously for each GPU. If True, the synchronization will happen on the python side after the kernel calls. 
    run_threaded: whether to run the waveform generation and likelihood computation in separate threads for each GPU.
    parallel: ``"serial"``, ``"threads"`` or ``"workers"``; replaces ``run_threaded`` (``None``: threads if ``run_threaded`` else serial). With ``"workers"`` the proposals' likelihoods, and the templates of the sources added to or taken out of the residuals, are computed by one worker process per GPU (``dcga.worker_pool``, shared by all blocks), which reads the main process's residuals and noise on its GPU in place (CUDA IPC). Only moves with ``SUPPORTS_WORKERS`` accept it (EMRISpecialMove, TDMBHSpecialMove). Cost measured on three GPUs for one block, when the workers still copied the residuals and noise: about 8-10 GiB more per GPU, of which those copies (about 1.1 GiB per walker on the GPU at the run's grid) are gone now, and 5-7 GiB of host memory per worker while the block proposes.
    waveform_like_method: name of the method of the waveform generator class to use for generating the waveforms for likelihood computation. If None, will use the same method as waveform_gen_method.
    """
    def __init__(
        self, 
        dcga: AnalysisContainerArray | DomainComputationGroupArray,
        waveform_gen: Any | list[Any],
        branch_name: str,
        coords_shape: tuple,
        waveform_gen_method: str,
        waveform_gen_kwargs: dict,
        waveform_like_kwargs: dict,
        num_repeats: int,
        transform_fn: TransformContainer,
        priors: ProbDistContainer,
        inner_moves: list,
        Tmax: float = np.inf,
        betas_all: np.ndarray = None,
        permute_every: int | bool = 20,
        pad_out_of_prior: bool = False,
        run_async: bool = False,
        run_threaded: bool = False,
        waveform_like_method: str = None,
        batch_size_per_gpu: int = None,
        parallel: str | None = None,
        **kwargs
    ):
        ResidualAddOneRemoveOneMove.__init__(
            self,
            branch_name=branch_name,
            coords_shape=coords_shape,
            waveform_gen=getattr(waveform_gen, waveform_gen_method),
            waveform_gen_kwargs=waveform_gen_kwargs,
            waveform_like_kwargs=waveform_like_kwargs,
            acs=dcga.acs,
            num_repeats=num_repeats,
            transform_fn=transform_fn,
            priors=priors,
            inner_moves=inner_moves,
            Tmax=Tmax,
            betas_all=betas_all,
            permute_every=permute_every,
            pad_out_of_prior=pad_out_of_prior,
            **kwargs
        )

        acs = dcga.acs if (hasattr(dcga, "acs") and isinstance(dcga.acs, AnalysisContainerArray)) else dcga
        acs._ensure_cpp_splits()        

        MultiGPUMoveBase.__init__(
            self,
            acs=acs,
            run_async=run_async,
            run_threaded=run_threaded,
            batch_size_per_gpu=batch_size_per_gpu,
            parallel=parallel,
        )

        self.waveform_gen_method = waveform_gen_method
        self.waveform_like_method = waveform_like_method or waveform_gen_method

        if self.parallel == "workers":
            self._check_workers_supported()  # before anything is built

        self.ensure_waveform_gen_replicas(waveform_gen)

        if self.parallel == "workers":
            self._start_workers()

    #: Whether this move may run with ``parallel="workers"``. The machinery is here in the base class; a
    #: move opts in once its generator has been checked in a worker (rebuilt from its recorded arguments,
    #: same output). A move that needs more than templates + the shared kernel overrides the workers path.
    SUPPORTS_WORKERS = False
    #: The function that turns one split's rows into the likelihood kernel's arguments with the split's
    #: generator, in the threads and in the workers alike. Module level: the workers get it by name. The
    #: default makes one batched call per split; the EMRI move generates the sources one at a time.
    templates_for_split = staticmethod(batched_templates)
    #: Whether the threaded path empties every card's memory pool after each chunk of rows
    #: (``batch_size_per_gpu``), to return the templates' memory to the card.
    EMPTY_POOL_PER_CHUNK = True
    #: this branch's residuals and noise in the workers; ``None`` unless ``parallel="workers"``
    _snapshot = None

    @property
    def worker_pool(self):
        """The container's worker pool (``parallel="workers"``)."""
        return self.acs.worker_pool

    @property
    def worker_generator_name(self) -> str:
        """Key of this branch's waveform generator in each worker's ``ctx.objects``."""
        return f"{self.branch_name}/generator"

    def _check_workers_supported(self) -> None:
        if not self.SUPPORTS_WORKERS:
            raise NotImplementedError(f"{type(self).__name__} does not support parallel='workers'.")

    def _start_workers(self) -> None:
        """Give every worker its own waveform generator and prepare this branch's snapshots.

        The generator is built in the worker from the class and recorded arguments of the main process's
        replica, as :meth:`create_waveform_gen_replicas` builds one per device: device objects cannot cross
        a process boundary. The workers' generators serve the proposals' likelihoods and the templates of
        the sources the main process adds to or takes out of its residuals
        (:meth:`_apply_cold_chain_sources`); the main process keeps the one replica on its main device.
        """
        from ...utils.cardsnapshot import CardSnapshot
        from ...utils.cardworkers import as_recipe, build_from_recipe

        self._check_workers_supported()
        pool = self.worker_pool
        replica = self._waveform_generators[0]
        recipe = (type(replica), as_recipe(dict(replica.kwargs)))
        pool.build(self.worker_generator_name, build_from_recipe, [recipe] * pool.num_workers)
        self._snapshot = CardSnapshot(pool, self.acs, name=self.branch_name)

    def _compute_like_chunk_in_workers(self, coords_in: np.ndarray, data_index: np.ndarray) -> np.ndarray:
        """:meth:`_compute_like_chunk` with ``parallel="workers"``: likelihoods in the order of the rows.

        Every worker gets its split's rows (host values) and intra-split indices and answers with host
        likelihoods computed against the snapshot of the current leaf (:meth:`setup_likelihood_here`).
        """
        self._snapshot.require_current()
        positions_per_split, data_intra_index_per_split, _ = self.acs.unpack_indices(data_index)
        coords_per_split = self.acs.unpack_coords(positions_per_split, coords_in, keep_tuple=False)
        args = []
        for i in range(self.acs.num_splits):
            intra = np.asarray(asnumpy(data_intra_index_per_split[i]), dtype=np.int32)
            args.append(
                (
                    self.worker_generator_name,
                    self._snapshot.name,
                    self.templates_for_split,
                    self.waveform_like_method,
                    self.waveform_like_kwargs,
                    coords_per_split[i],
                    intra,
                    intra,  # every container holds its own noise row
                    self.run_async,
                )
            )
        per_split = self.worker_pool.run(_worker_likelihood, args, positions_per_split=positions_per_split)
        likelihoods = np.full(sum(len(p) for p in positions_per_split), -1e300, dtype=np.float64)
        for positions, values in zip(positions_per_split, per_split):
            if len(positions) > 0:
                likelihoods[positions] = values
        return self._finite_or_floor(likelihoods)

    @staticmethod
    def _finite_or_floor(likelihoods: np.ndarray) -> np.ndarray:
        """``likelihoods`` with non-finite entries (warned about) replaced by the floor ``-1e300``."""
        if np.any(~np.isfinite(likelihoods)):
            logger.warning(
                f"Non-finite likelihoods encountered: {likelihoods}. This could be a sign of numerical issues."
            )
            if DEBUG_MODE:
                breakpoint()
        return np.where(np.isfinite(likelihoods), likelihoods, -1e300)

    def propose(self, model, state):
        if self.parallel != "workers":
            return super().propose(model, state)
        # the noise does not change while this branch proposes; the residuals are sent before each leaf
        self._snapshot.load_noise()
        try:
            return super().propose(model, state)
        finally:
            self._snapshot.release()

    def ensure_waveform_gen_replicas(self, waveform_gen: Any | list[Any]):
        """
        Ensure that the waveform generator replicas are created for each GPU.

        Args:
            waveform_gen: waveform generator class that generates the waveforms for the sources given their coordinates. 
                            If a list is provided, assume that the entries are already the correct replicas for each GPU and do not create new ones. If a single waveform generator is provided, create replicas for each GPU.
        """

        if isinstance(waveform_gen, list):
            if len(waveform_gen) != self.acs.num_splits:
                raise ValueError(f"Number of waveform generator replicas ({len(waveform_gen)}) does not match number of splits ({self.acs.num_splits}).")
            self._waveform_generators = waveform_gen
            self.waveform_gen = waveform_gen[0]
        else:
            self.waveform_gen = waveform_gen
            self.create_waveform_gen_replicas()
        

    def create_waveform_gen_replicas(self, ):
        """
        Create replicas of the waveform generator for each GPU.

        With ``parallel="workers"`` only the main device gets one: the per-device generators live in the
        worker processes (:meth:`_start_workers`).
        """

        self._waveform_generators = []
        devices = self.acs.gpus if self.acs.gpus is not None else [None] * self.acs.num_splits
        if self.parallel == "workers":
            # the workers hold the per-device generators (proposals and bookkeeping templates); the main
            # process keeps the one on its main device, for what is built outside the move
            devices = devices[:1]
        for i, device in enumerate(devices):
            if not hasattr(self.waveform_gen, "kwargs"):
                raise ValueError("Waveform generator must have a 'kwargs' attribute that contains the keyword arguments to initialize the waveform generator.")    
            
            with self.acs.device_context(device):
                init_kwargs = self.waveform_gen.kwargs.copy()
                if "orbits" in init_kwargs:
                    init_kwargs["orbits"] = self.acs.cpp_split(i).orbits

                self._waveform_generators.append(
                    self.waveform_gen.__class__(**init_kwargs)
                )

    def release_original_waveform_gen(self):
        """Let go of the waveform the replicas were made from: the move keeps the replica of the first split in
        its place. The proposals use the replicas only, so nothing they compute changes; the original would
        otherwise stay on the main device next to that device's replica."""
        replica = self._waveform_generators[0]
        self.waveform_gen = replica
        return replica

    def free_gpu_memory(self):
        self.acs.free_gpu_memory()

    @property
    def waveform_generators(self) -> list:
        return self._waveform_generators
    
    def make_args_tuple(self, coords) -> tuple:
        """
        Make a tuple of arguments for the waveform generator from the given coordinates.
        """
        # unpack the coordinates into separate arguments for the waveform generator
        return tuple(xp.array(coords[:, i]) for i in range(coords.shape[1])) # had to do in this way to give JAX the right memory addresses

    def prepare_inputs(self, coords, data_index):
        """
        Prepare the inputs for the waveform generator from the given coordinates and data index.
        """

        positions_per_split, data_intra_index_per_split, _ = self.acs.unpack_indices(data_index)
        coords_per_split = self.acs.unpack_coords(positions_per_split, coords, keep_tuple=True)

        data_intra_index_per_split, coords_per_split = self.acs.place_on_device(
            items=(data_intra_index_per_split, coords_per_split)
        )

        waveform_args_per_split = self.acs._loop_operation(
            operation=[self.make_args_tuple for _ in self.acs.cpp_splits],
            operation_args_per_split=coords_per_split,
        )

        return positions_per_split, data_intra_index_per_split, waveform_args_per_split
    
    def aggregate_waveforms(self, waveforms_per_split: list[DomainBaseArray | list[DomainBase]]) -> list[DomainBase]:
        """
        Aggregate the waveforms from each split into a single list of DomainBase objects.
        """
        waveforms = []
        for waveforms_split in waveforms_per_split:
            waveforms.extend(waveforms_split)
        return waveforms
    
    def get_waveform_here(self, coords: np.ndarray) -> DomainBase:
        """Get the waveform for the given source coordinates. Generate it on the first GPU.

        """
        wave_gen = getattr(
            self.waveform_generators[0],
            self.waveform_gen_method
        )
        return wave_gen(*coords, **self.waveform_gen_kwargs)

    def _apply_cold_chain_sources(self, coords: np.ndarray, sign: int) -> None:
        """Split-parallel residual bookkeeping (add-back / subtract).

        The single-device base implementation generates every cold-chain
        template one-at-a-time on split 0's replica — the other GPUs idle
        through the whole phase and the templates of walkers owned by other
        devices are then host-routed across — with a full ``gc.collect()``
        after each source. Here each split's thread generates its own
        walkers' templates on the device that owns their residuals and
        applies them immediately: ``signal_operation`` with a single-row
        ``data_index`` only touches that split's residual buffer, so
        concurrent application across splits is safe. Peak memory per device
        stays at one template + generation transients, as in the base
        implementation.

        With ``parallel="workers"`` the templates are generated by the workers instead
        (:meth:`_templates_from_workers`) and applied here in the same way.
        """
        on_gpu = self.acs.gpus is not None
        if on_gpu:
            self.acs.free_gpu_memory()

        if self.parallel == "workers":
            self._snapshot.mark_stale()  # the workers' data terms no longer match: reloaded in setup_likelihood_here

        data_index = np.arange(coords.shape[0])
        positions_per_split, _, _ = self.acs.unpack_indices(data_index)

        if self.parallel == "workers":
            _generate_and_apply = self._templates_from_workers(coords, sign, positions_per_split)
        else:

            def _generate_and_apply(positions: np.ndarray, split_idx: int):
                wave_gen = getattr(
                    self.waveform_generators[split_idx], self.waveform_gen_method
                )
                for pos in positions:
                    sig = wave_gen(*coords[int(pos)], **self.waveform_gen_kwargs)
                    self.acs.signal_operation(
                        sign, [sig], data_index=np.array([int(pos)])
                    )
                    del sig

        self.acs._loop_operation(
            operation=_generate_and_apply,
            operation_args_per_split=[
                (positions_per_split[i], i) for i in range(self.acs.num_splits)
            ],
            positions_per_split=positions_per_split,
            run_threaded=self.run_threaded,
        )

        if on_gpu:
            self.acs.synchronize()
            self.acs.free_gpu_memory()
            if self.parallel == "workers":
                # the pinned host memory the templates were uploaded through, as large as a template
                self.acs.xp.get_default_pinned_memory_pool().free_all_blocks()

    def _templates_from_workers(self, coords: np.ndarray, sign: int, positions_per_split):
        """The per-split operation of :meth:`_apply_cold_chain_sources` for ``parallel="workers"``.

        Every worker generates its split's templates at once and leaves them in shared memory
        (:func:`_worker_residual_templates`). The returned operation, run in the split's device context
        like the threaded one, rebuilds each signal on the card that owns the walker's residual and
        applies it with the same ``signal_operation`` call. The residuals stay the main process's.
        """
        from ...utils.cardsnapshot import attached_segment, read_entry, templates_segment_name

        replies = self.worker_pool.run(
            _worker_residual_templates,
            [
                (
                    self.worker_generator_name,
                    templates_segment_name(self._snapshot.name),
                    self.waveform_gen_method,
                    self.waveform_gen_kwargs,
                    coords[positions_per_split[i]],
                )
                for i in range(self.acs.num_splits)
            ],
            positions_per_split=positions_per_split,
        )

        def _apply(positions: np.ndarray, split_idx: int):
            name, entries, settings = replies[split_idx]
            with attached_segment(name) as buffer:
                for pos, entry, recipe in zip(positions, entries, settings):
                    own = recipe.build()
                    sig = own.associated_class(read_entry(buffer, entry, self.acs.xp), own)
                    self.acs.signal_operation(sign, [sig], data_index=np.array([int(pos)]))
                    del sig

        return _apply

    def get_waveforms_here(self, coords: np.ndarray) -> list[DomainBase]:
        """Get the waveforms for the given source coordinates.

        """
        self.free_gpu_memory()

        data_index = np.arange(coords.shape[0], dtype=np.int32)

        _, _, waveform_args_per_split = self.prepare_inputs(coords, data_index)

        operations = [getattr(waveform_gen, self.waveform_gen_method) for waveform_gen in self.waveform_generators]

        waveforms_out = self.acs._loop_operation(
            operation=operations,
            operation_args_per_split=waveform_args_per_split,
            operation_kwargs=self.waveform_gen_kwargs,
            aggregate_fn=self.aggregate_waveforms,
            run_threaded=self.run_threaded,
        )

        self.acs.synchronize()

        return waveforms_out

    def setup_likelihood_here(self, coords: np.ndarray) -> None:
        """
        Set up the likelihood computation. In the general case, this means computing the :math:\\langle d | d \\rangle term.

        With ``parallel="workers"`` the residuals, which now hold everything but the leaf being updated and
        stay as they are until its repeats are done, are also handed to the workers with those terms (on a GPU
        they read the main process's arrays in place).
        """

        self.acs.compute_d_d_terms()
        if self.parallel == "workers":
            self._snapshot.load_residuals()

    def compute_like(self, coords_in: np.ndarray, data_index: np.ndarray) -> np.ndarray:
        """
        Compute the likelihood for the given coordinates and data index.

        When :attr:`batch_size_per_gpu` is set, the rows are processed in
        per-GPU sub-batches (at most ``batch_size_per_gpu`` waveforms generated
        on each device at a time) to bound peak GPU memory; ``None`` keeps the
        all-at-once behaviour. See :meth:`MultiGPUMoveBase.run_in_gpu_batches`.

        Args:
            coords_in: coordinates of the sources for which we want to compute the likelihood. Shape is (n_sources, ndim).
            data_index: index of the data for which we want to compute the likelihood. Shape is (n_sources,).

        Returns:
            ll: likelihood for the given coordinates and data index. Shape is (n_sources,).
        """
        return self.run_in_gpu_batches(
            data_index,
            lambda sub: self._compute_like_chunk(coords_in[sub], data_index[sub]),
            n_out=coords_in.shape[0],
        )

    def _compute_like_chunk(self, coords_in: np.ndarray, data_index: np.ndarray) -> np.ndarray:
        """Single-pass likelihood for one (already-sized) batch of rows.

        Every split turns its rows (host values) into templates with :attr:`templates_for_split` on its own
        generator replica, the splits concurrently with ``run_threaded``; then the batched kernel scores them
        against the split's residuals. :meth:`compute_like` calls it once per per-GPU sub-batch.

        With ``parallel="workers"`` the worker processes run the same templates function
        (:meth:`_compute_like_chunk_in_workers`).
        """
        if self.parallel == "workers":
            return self._compute_like_chunk_in_workers(coords_in, data_index)

        positions_per_split, data_intra_index_per_split, _ = self.acs.unpack_indices(data_index)
        coords_per_split = self.acs.unpack_coords(positions_per_split, coords_in, keep_tuple=False)
        # the kernel reads the routing index on the split's device; the rows go to the generators as they are
        (data_intra_index_per_split,) = self.acs.place_on_device(items=(data_intra_index_per_split,))

        def templates(coords_split: np.ndarray, split: int):
            return self.templates_for_split(
                self.waveform_generators[split], self.waveform_like_method, self.waveform_like_kwargs, coords_split
            )

        likelihood_args_per_split = self.acs._loop_operation(
            operation=templates,
            operation_args_per_split=[(coords_per_split[i], i) for i in range(self.acs.num_splits)],
            positions_per_split=positions_per_split,
            run_threaded=self.run_threaded,
        )

        if not self.run_async:
            self.acs.synchronize()

        likelihoods = self.acs.cpp_signal_likelihood(
            positions_per_split=positions_per_split,
            data_intra_per_split=data_intra_index_per_split,
            noise_intra_per_split=data_intra_index_per_split,
            likelihood_args_per_split=likelihood_args_per_split,
            likelihood_kwargs={'run_async': self.run_async},
            run_threaded=self.run_threaded,
        )

        # the templates' blocks go back to the pool, for the next chunk or (EMPTY_POOL_PER_CHUNK) to the card
        del likelihood_args_per_split, data_intra_index_per_split
        if self.EMPTY_POOL_PER_CHUNK:
            self.free_gpu_memory()

        return self._finite_or_floor(likelihoods)
