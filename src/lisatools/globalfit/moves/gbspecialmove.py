"""Galactic-binary specialized stretch / RJ moves and supporting infrastructure."""

from __future__ import annotations

import glob
import json
import os
import time
import logging
import warnings
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from inspect import Attribute
from types import ModuleType
from typing import TYPE_CHECKING, Any, Optional, Sequence, Tuple, Union

import numpy as np
import numpy

from eryn.state import BranchSupplemental, State
from gbgpu.gbgpu import GBGPU
from gbgpu.utils.utility import get_N, get_fdot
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
)

from ...domains import DomainSettingsBase, FDSettings, STFTSettings, WDMSettings
from ...sensitivity import SensitivityMatrixBase
from ...utils.parallelbase import LISAToolsParallelModule
from ...utils.utility import asnumpy
from ..galaxyglobal import fit_each_leaf, make_gmm, run_gb_bulk_search
from .globalfitmove import GFCombineMove, GlobalFitMove

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from eryn.ensemble import EnsembleSampler
from eryn.moves import GroupStretchMove, Move, StretchMove
from eryn.moves.multipletry import get_mt_computations, logsumexp
from eryn.prior import ProbDistContainer, uniform_dist
from eryn.utils import PeriodicContainer
from eryn.utils.utility import groups_from_inds

from ...diagnostic import inner_product
from ...sampling.prior import FullGaussianMixtureModel, GBPriorWrap
from ...utils.utility import get_array_module, get_groups_from_band_structure, searchsorted2d_vec
from ..state import GFState, ensure_leaf_cap_fields

from .gbdebug import (
    CoordinateMapCPU,
    GBDebugSettings,
    GBSamplerDebugger,
    InModelSequenceDict,
    PickedSourcesDict,
    ProposalStage,
    RJSequenceDict,
    SeqPickStrategy,
    UnitSnapshot,
)
from .gbbands import (
    BandScheduler,
    BandSorter,
    FriendTables,
    StoreWindowTrackCounter,
    SubBandBuffer,
    estimate_buffer_preload_limits,
)
from ...utils.typing import NDArrayLike

if TYPE_CHECKING:
    from eryn.model import Model
else:
    Model = Any

__all__ = [
    "GBSpecialStretchMove",
    "GBDebugSettings",
    "GBSamplerDebugger",
    "PickedSourcesDict",
    "InModelSequenceDict",
    "RJSequenceDict",
    "UnitSnapshot",
    "CoordinateMapCPU",
    "ProposalStage",
    "SeqPickStrategy",
    "GBSigHetSettings",
    "GBLeafCapSettings",
    "GBResolvabilitySettings",
    "GBResolvability",
    "GBFStatRJMove",
    "GBFStatSettings",
]

logger = logging.getLogger(__name__)

class _NoOpMempool:
    """CPU stand-in for ``cupy.get_default_memory_pool()`` — calls become no-ops."""

    def free_all_blocks(self):
        return


from dataclasses import asdict, dataclass

from eryn.state import Branch
from eryn.utils import TransformContainer

from .gbbands import (
    BandScheduler,
    BandSorter,
    Buffer,
    SubBandBuffer,
    free_bytes_per_device,
    free_device_bytes,
    split_rows_by_budget,
    stft_batch_budget_bytes,
    _RoutedBandEngine,
    make_routed_band_engine,
    pack_special_index,
    return_x,
    unpack_special_index,
)
from .gbbandstructure import stft_band_width_hz, worst_case_fdot_hz_per_s
from .gbmemprobe import make_probe
from ...utils.devicereplicas import gb_comp_replicas, release_gb_comp_groups



class _ProposeTimer:
    """Accumulating wall-clock stage timer for one GB ``propose()`` call.

    Localizes where a proposal spends its time (GPU-efficiency diagnosis):
    stages are accumulated with :meth:`span` and reported as a single
    sorted INFO line at the end of the propose. Overhead is a pair of
    ``perf_counter`` calls per span, so it stays on by default.

    On a CuPy backend the numbers are HOST wall time per stage. Because
    kernel launches are asynchronous, device work is attributed to the
    stage that *forces* the sync (the next ``asnumpy`` / ``.item()`` /
    explicit synchronize). Set ``GBDebugSettings.prop_timing_sync`` to synchronize the
    device at every span boundary instead — slightly slower overall, but
    each stage then carries exactly its own kernel time. Either view is
    diagnostic: if host time dominates in stages with tiny kernels
    (``inmodel_repeats`` with few cells), the run is launch-overhead-bound
    (too few sub-bands/cells per launch to keep the GPU busy).
    """

    __slots__ = ("stages", "counts", "_sync", "_probe")

    def __init__(self, sync_fn=None, probe=None):
        self.stages: dict = {}
        self.counts: dict = {}
        self._sync = sync_fn
        self._probe = probe

    @contextmanager
    def span(self, name: str):
        # * The memory probe wraps the timed region, so its pool queries are not timed.
        with (self._probe.span(name) if self._probe is not None else nullcontext()):
            if self._sync is not None:
                self._sync()
            t0 = time.perf_counter()
            try:
                yield
            finally:
                if self._sync is not None:
                    self._sync()
                self.stages[name] = self.stages.get(name, 0.0) + (
                    time.perf_counter() - t0
                )

    def count(self, name: str, n: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + int(n)

    def report(self, total: float) -> str:
        top = (
            "sorter_build", "friend_index", "resid_open_close", "ll_checks",
            "run_proposal", "run_tempering", "write_back", "sorter_rebuild",
            "band_info", "ll_inject_final", "ll_inject_drift", "mempool_free",
        )
        items = sorted(self.stages.items(), key=lambda kv: -kv[1])
        tracked = sum(v for k, v in self.stages.items() if k in top)
        parts = [f"{k}={v:.3f}s" for k, v in items]
        cparts = [f"{k}={v}" for k, v in sorted(self.counts.items())]
        return (
            f"total={total:.3f}s tracked={tracked:.3f}s "
            f"untracked={max(total - tracked, 0.0):.3f}s | "
            + " ".join(parts)
            + (" | " + " ".join(cparts) if cparts else "")
        )


def _tspan(tm, name: str):
    """Timer span or no-op when the propose-level timer is absent."""
    return tm.span(name) if tm is not None else nullcontext()


class _CardRecord:
    """Memory and cells of each card over one GB propose, for its ``[GB_CARDS]`` log line.

    The used memory is read after every buffer build and at the end of a pass's first round, before the pool frees
    its blocks: its largest value is a lower bound on the card's peak. Cells count every cell loaded into a slot of
    a proposal pass, by width class.
    """

    def __init__(self, xp, devices):
        self.xp = xp
        self.devices = [int(device) for device in devices]
        self.free_start = {}
        self.total = {}
        self.most_used = {device: 0 for device in self.devices}
        # Width class -> {card: count}.
        self.cells = {}
        self.most_slots = {}
        self.budgets = []

    def record_start(self) -> None:
        """Free memory of each card when the proposal passes start."""
        self.free_start = dict(zip(self.devices, free_bytes_per_device(self.xp, self.devices)))
        self.read_used()

    def read_used(self) -> None:
        """Used memory of each card now, without waiting for the card."""
        for device in self.devices:
            with self.xp.cuda.Device(device):
                free, total = self.xp.cuda.runtime.memGetInfo()
            self.total[device] = int(total)
            self.most_used[device] = max(self.most_used[device], int(total) - int(free))

    def record_cells(self, buffer, slots=None) -> None:
        """Cells loaded per card: every slot of a new buffer, or the refilled ``slots``."""
        width = int(buffer._stft_cell_width) if getattr(buffer, "_stft_cell_width", None) else 0
        cards = np.asarray(buffer.gpu_map)
        if slots is not None:
            cards = cards[np.asarray(asnumpy(slots), dtype=np.int64)]
        devices, counts = np.unique(cards, return_counts=True)
        cells = self.cells.setdefault(width, {})
        for device, count in zip(devices.tolist(), counts.tolist()):
            cells[device] = cells.get(device, 0) + count
        if slots is None:
            most_slots = self.most_slots.setdefault(width, {})
            for device, count in zip(devices.tolist(), counts.tolist()):
                most_slots[device] = max(most_slots.get(device, 0), count)

    def report(self) -> str:
        gib = 2**30
        parts = []
        for device in self.devices:
            widths = sorted(self.cells)
            cells = " ".join(f"{width}:{self.cells[width].get(device, 0)}" for width in widths)
            slots = " ".join(f"{width}:{self.most_slots.get(width, {}).get(device, 0)}" for width in widths)
            parts.append(
                f"card {device}: free at start {self.free_start.get(device, 0) / gib:.2f} GiB, most used "
                f"{self.most_used[device] / gib:.2f} of {self.total.get(device, 0) / gib:.2f} GiB, cells {{{cells}}}, "
                f"most slots {{{slots}}}"
            )
        budgets = (
            f"{min(self.budgets) / gib:.2f}-{max(self.budgets) / gib:.2f} GiB per card" if self.budgets else "none"
        )
        return "; ".join(parts) + f"; budgets {budgets}"


# * Currently only using uniform priors for which the variance is w^2 / 12 for width w
PRIOR_PRECISION_FACTOR = 12.0

# * Step of the numerical Jacobian of the transform container: 1e-6 of |x| with a floor of 1e-3 in
# * |x|. It is exact for the linear f0 and fdot transforms, also for fdot sampled as fdot x Tobs^2.
JACOBIAN_STEP_RELATIVE = 1e-6
JACOBIAN_STEP_FLOOR = 1e-3

# * Side bins of the STFT Fisher matrix of the in-model proposal. At 12 the matrix is 4e-4 smaller than at 16
# * and keeps its shape, and a pass of the DFFR Fisher kernel fits one round of its threads (529 against 750 us
# * per source on an A100). The likelihood keeps the settings' side bins.
FISHER_N_SIDE_BINS = 12

# * Cached Fisher Information matrices in the gb branch supplemental, per leaf slot:
# * FIM in the sampling basis, the prior widths, the blocks served, and whether the slot holds one.
_FIM_STORE_KEYS = ("fim_matrix", "fim_widths", "fim_age", "fim_valid")


def fisher_proposal_factor(info_sampling, prior_widths, beta, xp=np):
    """Factor L with L L^T = (beta F + P)^-1 per source, P = diag(12 / w^2), in correlation form.

    ``info_sampling`` (n_src, ndim, ndim) is the Fisher matrix F in the sampling basis,
    ``prior_widths`` (n_src, ndim) or (ndim,) the widths w of the uniform prior box in the same
    units and ``beta`` a scalar or (n_src,) inverse temperatures. The sum is whitened by its own
    diagonal d: C = (beta F + P) / (d d^T) = V diag(lam) V^T and L = V diag(lam^-1/2) / d. No
    eigenvalue floor is needed, since P holds every direction the data leave open. A source whose
    matrix is not finite or not positive definite gets the prior factor diag(w / sqrt(12)).

    Returns ``(factor, diagnostics)``. ``diagnostics`` holds per source ``fallback`` (the prior
    factor was used), ``condition`` (largest over smallest eigenvalue of C, NaN for a fallback) and
    ``prior_dominated`` (an eigenvector of C whose eigenvalue is more than half prior).
    """
    info = xp.asarray(info_sampling, dtype=xp.float64)
    n_src, ndim = info.shape[0], info.shape[-1]
    widths = xp.broadcast_to(xp.asarray(prior_widths, dtype=xp.float64), (n_src, ndim))
    betas = xp.broadcast_to(xp.asarray(beta, dtype=xp.float64).reshape(-1), (n_src,))
    precision = PRIOR_PRECISION_FACTOR / widths ** 2
    identity = xp.eye(ndim)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        total = betas[:, None, None] * info + precision[:, :, None] * identity[None]
        scale = xp.sqrt(xp.diagonal(total, axis1=1, axis2=2))
        finite = xp.all(xp.isfinite(total), axis=(1, 2)) & xp.all(scale > 0.0, axis=1)
        safe_scale = xp.where(finite[:, None], scale, 1.0)
        # ! one non-finite matrix would make the batched eigh fail (numpy) or return NaN (cupy) for
        # ! the whole batch, so it is replaced by the identity here and gets the prior factor below
        corr = xp.where(
            finite[:, None, None],
            total / safe_scale[:, :, None] / safe_scale[:, None, :],
            identity[None],
        )
        evals, evecs = xp.linalg.eigh(corr)
        usable = finite & xp.all(evals > 0.0, axis=1)
        safe_evals = xp.where(usable[:, None], evals, 1.0)
        factor = evecs / xp.sqrt(safe_evals)[:, None, :] / safe_scale[:, :, None]
        prior_factor = (widths / np.sqrt(PRIOR_PRECISION_FACTOR))[:, :, None] * identity[None]
        factor = xp.where(usable[:, None, None], factor, prior_factor)
        # * prior share of eigenvector v: v^T (d^-1 P d^-1) v / lam, between 0 and 1
        prior_share = xp.einsum("nik,ni->nk", evecs ** 2, precision / safe_scale ** 2) / safe_evals
        diagnostics = {
            "fallback": ~usable,
            "condition": xp.where(usable, safe_evals.max(axis=1) / safe_evals.min(axis=1), xp.nan),
            # more than half of the eigenvalue from the prior
            "prior_dominated": usable & xp.any(prior_share > 0.5, axis=1),
        }

    return factor, diagnostics



@dataclass
class GBSigHetSettings:
    """Settings for signal-heterodyne trust region and reference drift refreshes.

    Controls mid-block drift refresh thresholds, trust region excursion bounds,
    and anchor and drift diagnostic checks for signal heterodyne likelihood evaluation.
    """

    refresh_every: int = 20
    refresh_dphase: float = 0.5
    refresh_min_beta: float = 0.1
    trust_dlna: float = 1.5
    trust_dphase: float = 0.5
    trust_snr_c: float = 30.0
    trust_dlna_min: float = 0.3
    anchor_check: bool = False
    drift_check: bool = False


@dataclass
class GBLeafCapSettings:
    """Settings for per-band progressive leaf capacity limits during search mode.

    Truncates the prior on the number of active leaves per frequency band to
    encourage progressive convergence before adding more leaves.
    """

    start: Optional[int] = None
    min_iters: int = 50
    ll_nsigma: float = 3.0
    require_occupancy: bool = True
    update: bool = True

    # * Helper property to determine if the leaf cap is active
    @property
    def enabled(self) -> bool:
        return self.start is not None


@dataclass
class GBResolvabilitySettings:
    """Settings of the resolvability prior of the GB moves.

    The source prior becomes pi_0(theta) w(rho) / Z(C): the Hill weight w = rho^k / (rho^k + rho_50^k) of the optimal
    SNR rho at the walker's noise C, normalised by Z(C), the mean of w under pi_0 over the full prior. The moves add
    its terms to their acceptance ratios only; the Eryn prior and the stored log prior leave it out.
    """

    enabled: bool = False
    # Optimal SNR where the weight is 1/2
    snr_50: float = 3.5
    # Hill slope k: the weight goes from 0.1 to 0.9 between rho_50 / 9^(1/k) and rho_50 9^(1/k)
    slope: float = 10.0
    # ln Z in births, deaths, splits, merges and swaps; False leaves it out, which multiplies the prior on the number
    # of sources by Z^n
    normalise: bool = True
    # Fixed prior draws for Z, shared over the bands by Neyman allocation: a pilot of z_pilot_draws_per_band draws per
    # band, scored at walker 0's noise at the first propose, gives each band's spread s_c of w; then band c takes
    # n_c ~ p_c s_c of the z_num_draws draws, at least z_min_draws_per_band (2 at least, for the band's variance)
    z_pilot_draws_per_band: int = 50
    z_num_draws: int = 20000
    z_min_draws_per_band: int = 2
    # Seed of the draws (the pilot's; the kept draws take z_seed + 1), so that a restart rebuilds the same draws
    z_seed: int = 20261214
    # File of the counts per band; a restart reads it and so keeps the draws. The recipe builders fill it in the run's
    # artifacts; None keeps the counts in memory, and a restart then makes a new pilot.
    z_allocation_file: Optional[str] = None

    def __post_init__(self):
        for name in ("enabled", "normalise"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"resolvability_settings: {name} must be True or False, not {getattr(self, name)!r}")
        for name in ("snr_50", "slope"):
            value = getattr(self, name)
            if isinstance(value, bool) or not float(value) > 0.0 or not np.isfinite(float(value)):
                raise ValueError(f"resolvability_settings: {name} must be a positive number, not {value!r}")
        for name, smallest in (("z_pilot_draws_per_band", 2), ("z_num_draws", 2), ("z_min_draws_per_band", 2),
                               ("z_seed", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < smallest:
                raise ValueError(f"resolvability_settings: {name} must be an integer >= {smallest}, not {value!r}")


def log_resolvability(h_h, settings: GBResolvabilitySettings, xp=np):
    """ln w of sources with squared optimal SNR ``h_h`` (numpy or cupy, any shape).

    ln w = -ln(1 + (rho_50 / rho)^k), formed with logaddexp so that it stays finite for any h_h >= 0: a faint source
    gets a large but finite penalty, a bright one a value near 0.
    """
    # ? h_h of a template the kernel dropped is 0: the floor keeps its ln w finite, and the move rejects it anyway
    log_snr = 0.5 * xp.log(xp.maximum(h_h, 1e-300))
    return -xp.logaddexp(0.0, -settings.slope * (log_snr - np.log(settings.snr_50)))


def resolvability_amplitude_mean(log_unit_snr2, settings: GBResolvabilitySettings, log_amp_min, log_amp_max):
    """Mean of w over ln A, uniform on [log_amp_min, log_amp_max], for sources whose unit-amplitude SNR is rho_1.

    ``log_unit_snr2`` is ln rho_1^2 (numpy, any shape). Since rho = A rho_1, the integral has the closed form
    [softplus(k (ln A_max + x)) - softplus(k (ln A_min + x))] / (k (ln A_max - ln A_min)), x = ln(rho_1 / rho_50).
    The mean of this over the draws of a band is that band's Z_c; Z = sum_c p_c Z_c over the prior mass p_c of each band.
    """
    log_ratio = 0.5 * np.asarray(log_unit_snr2, dtype=np.float64) - np.log(settings.snr_50)
    upper = np.logaddexp(0.0, settings.slope * (log_amp_max + log_ratio))
    lower = np.logaddexp(0.0, settings.slope * (log_amp_min + log_ratio))
    return (upper - lower) / (settings.slope * (log_amp_max - log_amp_min))


class GBResolvability:
    """The resolvability prior of a run: its settings and ln Z per walker, one object shared by the run's GB moves.

    Z(C_w) = sum_c p_c Z_c(C_w) is the mean of w under the full source prior at the noise C_w of walker w. p_c is the
    prior mass of band c (the prior is uniform in f0) and Z_c the mean, over the band's draws, of the closed form of
    :func:`resolvability_amplitude_mean` at each draw's unit-amplitude SNR. The draws are fixed at the first update, so
    ln Z is a smooth function of the noise.

    The first update shares ``z_num_draws`` draws over the bands by Neyman allocation (:meth:`allocate`): a pilot at
    walker 0's noise gives each band's spread of w, and band c takes n_c ~ p_c s_c draws. The counts go to
    ``z_allocation_file``, so that a restart rebuilds the same draws. :meth:`update` runs at the start of every propose:
    h_h of every draw at each walker's noise, from the move's engine on the run's container (each walker on its own
    card), then ln Z and its Monte Carlo standard error per walker.
    """

    # Rows of one engine call: a block of draws times the walkers scored
    ROWS_PER_CALL = 1 << 17
    # Settings that the allocation file echoes; a file made with other values is refused
    ALLOCATION_SETTINGS = ("z_pilot_draws_per_band", "z_num_draws", "z_min_draws_per_band", "z_seed")

    def __init__(self, settings: GBResolvabilitySettings):
        if not isinstance(settings, GBResolvabilitySettings):
            raise TypeError(f"GBResolvability takes GBResolvabilitySettings, not {type(settings).__name__}")
        self.settings = settings
        # Bands with prior mass (indices into the band edges) and that mass p_c, normalised over the bands
        self.used_bands = None
        self.band_shares = None
        # Draws, filled by build_draws: physical rows at the reference amplitude (numpy), in band order, with the
        # band of each draw, the draws per used band and the first draw of each, and the bounds and reference of ln A
        self.draws_phys = None
        self.draw_bands = None
        self.band_counts = None
        self.band_starts = None
        self.log_amp_bounds = None
        self.log_amp_ref = None
        # Where the counts came from (the pilot or the file), for the log
        self.allocation_source = None
        # ln Z and its Monte Carlo standard error per walker (numpy), and ln rho_1^2 of the draws per walker
        self.log_z = None
        self.log_z_error = None
        self.log_unit_snr2 = None
        # Timing of the updates (s), the first one with the allocation
        self.num_updates = 0
        self.seconds_total = 0.0
        self.seconds_last = 0.0
        self.seconds_allocation = 0.0

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    @staticmethod
    def _uniform_column_bounds(prior, column, name):
        """(minimum, maximum) of the one-column prior of ``column``, after checking that its density is flat."""
        bounds = FStatSearchBase.one_column_bounds(prior, column)
        if bounds is None:
            raise ValueError(f"the resolvability prior needs a one-column prior on {name}")
        dist = next(dist for columns, dist in prior.priors if np.asarray(columns).reshape(-1).tolist() == [column])
        probe_logpdf = np.asarray(asnumpy(dist.logpdf(np.linspace(*bounds, 5)[1:-1])), dtype=float)
        if not np.allclose(probe_logpdf, probe_logpdf[0], rtol=0.0, atol=1e-12):
            raise ValueError(f"the resolvability prior needs a prior uniform in {name}")
        return float(bounds[0]), float(bounds[1])

    def _band_layout(self, prior, band_edges_hz):
        """The bands with prior mass, their mass p_c, the f0 bounds of each, the joint (f0, fdot) prior and ln A."""
        joints = [dist for _columns, dist in prior.priors if hasattr(dist, "get_fdot_bounds")]
        joint = FStatSearchBase.joint_f0_fdot_prior(prior) if joints else None
        # ! The closed form over ln A and the band masses p_c hold for priors uniform in ln A and in f0 only.
        log_amp_bounds = self._uniform_column_bounds(prior, FStatSearchBase.COL_LN_AMP, "ln A")
        if joint is None:
            f0_min, f0_max = self._uniform_column_bounds(prior, FStatSearchBase.COL_F0, "f0")
        else:
            f0_min, f0_max = float(joint.f0_min), float(joint.f0_max)
        edges_mhz = 1e3 * np.asarray(asnumpy(band_edges_hz), dtype=np.float64)
        shares = GBSplitMergeCellsMixin.band_shares(edges_mhz, f0_min, f0_max)
        used_bands = np.flatnonzero(shares > 0.0)
        covered = float(shares.sum())
        # ? Sources live in the bands only, so the prior is taken over the part of its f0 range that they cover.
        if abs(covered - 1.0) > 1e-6:
            logger.warning(f"resolvability: the bands cover {covered:.6f} of the prior's f0 range")
        self.used_bands = used_bands
        self.band_shares = shares[used_bands] / covered
        self.log_amp_bounds = log_amp_bounds
        self.log_amp_ref = 0.5 * (log_amp_bounds[0] + log_amp_bounds[1])
        low_mhz = np.maximum(edges_mhz[used_bands], f0_min)
        high_mhz = np.minimum(edges_mhz[used_bands + 1], f0_max)
        return joint, low_mhz, high_mhz

    def build_draws(self, prior, transform, band_edges_hz, counts=None, seed=None):
        """Fix the draws: ``counts[c]`` in the c-th band with prior mass (default ``z_pilot_draws_per_band`` each),
        from the run prior restricted to the band.

        As :meth:`FStatSearchBase.band_start`: every column from ``prior``, then f0 uniform in the band and, with a
        joint (f0, fdot) prior, fdot uniform between its bounds at that f0 (otherwise fdot keeps its own prior draw).
        ln A is set to the middle of its range; the closed form takes the integral over ln A. NumPy's global generator
        runs on ``seed`` (default ``z_seed``) and is restored afterwards, so the run's own random stream does not
        change.
        """
        settings = self.settings
        joint, low_mhz, high_mhz = self._band_layout(prior, band_edges_hz)
        if counts is None:
            counts = np.full(self.used_bands.size, settings.z_pilot_draws_per_band, dtype=np.int64)
        counts = np.asarray(counts, dtype=np.int64)
        if counts.shape != self.used_bands.shape or counts.min() < 2:
            raise ValueError(f"resolvability: {counts.size} band counts (2 or more each) for {self.used_bands.size} "
                             "bands with prior mass")
        band_rows = np.repeat(np.arange(self.used_bands.size), counts)
        saved_state = np.random.get_state()
        try:
            np.random.seed(settings.z_seed if seed is None else seed)
            draws = np.array(asnumpy(prior.rvs(size=band_rows.size)), dtype=np.float64).reshape(band_rows.size, -1)
            draws[:, FStatSearchBase.COL_F0] = np.random.uniform(low_mhz[band_rows], high_mhz[band_rows])
            if joint is not None:
                fdot_low, fdot_high = joint.get_fdot_bounds(draws[:, FStatSearchBase.COL_F0])
                draws[:, FStatSearchBase.COL_FDOT] = np.random.uniform(asnumpy(fdot_low), asnumpy(fdot_high))
        finally:
            np.random.set_state(saved_state)
        draws[:, FStatSearchBase.COL_LN_AMP] = self.log_amp_ref
        self.draws_phys = np.ascontiguousarray(np.asarray(asnumpy(transform.both_transforms(draws)), dtype=np.float64))
        self.draw_bands = self.used_bands[band_rows]
        self.band_counts = counts
        self.band_starts = np.concatenate([[0], np.cumsum(counts)[:-1]])

    def band_statistics(self, values):
        """Mean and unbiased variance of ``values`` (rows, draws) over the draws of each band: two (rows, bands)."""
        means = np.add.reduceat(values, self.band_starts, axis=1) / self.band_counts
        deviations = values - np.repeat(means, self.band_counts, axis=1)
        variances = np.add.reduceat(deviations**2, self.band_starts, axis=1) / (self.band_counts - 1)
        return means, variances

    def neyman_counts(self, band_spread):
        """Draws per band with prior mass for the spreads ``band_spread`` of w: n_c ~ p_c s_c of ``z_num_draws``, at
        least ``z_min_draws_per_band``. Equal to the masses where no band has a spread."""
        settings = self.settings
        weights = self.band_shares * np.asarray(band_spread, dtype=np.float64)
        if not weights.sum() > 0.0:
            weights = self.band_shares
        counts = np.rint(settings.z_num_draws * weights / weights.sum()).astype(np.int64)
        return np.maximum(counts, settings.z_min_draws_per_band)

    def _score(self, move, model, walkers):
        """ln rho_1^2 of every draw at the noise of each of ``walkers``, (walkers, draws) numpy, and the number of
        rows that the engine could not score (they count as h_h = 0, so w = 0)."""
        holder = model.analysis_container_arr
        engine, xp = move._likelihood_engine, move.xp
        walkers = np.asarray(walkers, dtype=np.int32)
        num_draws = self.draws_phys.shape[0]
        log_unit_snr2 = np.empty((walkers.size, num_draws))
        dropped = 0
        block = max(1, self.ROWS_PER_CALL // walkers.size)
        for start in range(0, num_draws, block):
            stop = min(start + block, num_draws)
            # * Rows walker-major: each call holds every walker, so every card of the container takes part.
            params = xp.asarray(np.tile(self.draws_phys[start:stop], (walkers.size, 1)))
            rows = xp.asarray(np.repeat(walkers, stop - start))
            engine.get_ll(holder, params, data_index=rows, noise_index=rows, N_vals=None,
                          waveform_kwargs=move.waveform_kwargs)
            h_h = np.asarray(asnumpy(engine.h_h_out.real), dtype=np.float64).reshape(walkers.size, stop - start)
            kept = getattr(engine, "kept_out", None)
            if kept is not None:
                kept = np.asarray(asnumpy(kept), dtype=bool).reshape(walkers.size, stop - start)
                dropped += int((~kept).sum())
                h_h = np.where(kept, h_h, 0.0)
            log_unit_snr2[:, start:stop] = np.log(np.maximum(h_h, 1e-300)) - 2.0 * self.log_amp_ref
            del params, rows
        return log_unit_snr2, dropped

    def allocate(self, move, model):
        """Fix the draws of the run: the counts per band from ``z_allocation_file`` when it exists, otherwise from a
        pilot of ``z_pilot_draws_per_band`` per band at walker 0's noise (written to the file). The kept draws take
        ``z_seed + 1``, so that they are independent of the pilot that placed them."""
        settings = self.settings
        prior, transform, band_edges = move.priors["gb"], move.parameter_transforms, move.band_edges
        path = settings.z_allocation_file
        if path is not None and os.path.exists(path):
            self._band_layout(prior, band_edges)
            with np.load(path) as stored:
                stored = {name: stored[name] for name in stored.files}
            echoed = {name: int(stored[name]) for name in self.ALLOCATION_SETTINGS}
            expected = {name: int(getattr(settings, name)) for name in self.ALLOCATION_SETTINGS}
            if (echoed != expected or not np.array_equal(stored["used_bands"], self.used_bands)
                    or not np.allclose(stored["band_shares"], self.band_shares, rtol=1e-12, atol=0.0)):
                raise ValueError(
                    f"resolvability: the allocation file {path} was made for other bands or settings ({echoed}); "
                    "remove it to make a new pilot")
            counts = stored["band_counts"]
            self.allocation_source = f"read from {path}"
        else:
            self.build_draws(prior, transform, band_edges)
            pilot_snr2, _ = self._score(move, model, [0])
            _, pilot_variances = self.band_statistics(
                resolvability_amplitude_mean(pilot_snr2, settings, *self.log_amp_bounds))
            counts = self.neyman_counts(np.sqrt(pilot_variances[0]))
            self.allocation_source = f"pilot of {settings.z_pilot_draws_per_band} per band at walker 0's noise"
            if path is not None:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                # * Written whole, then renamed, so that a crash leaves no half file for the restart to read.
                with open(path + ".tmp", "wb") as handle:
                    np.savez(handle, band_counts=counts, used_bands=self.used_bands, band_shares=self.band_shares,
                             **{name: getattr(settings, name) for name in self.ALLOCATION_SETTINGS})
                os.replace(path + ".tmp", path)
                self.allocation_source += f", written to {path}"
        self.build_draws(prior, transform, band_edges, counts=counts, seed=settings.z_seed + 1)
        logger.info(
            f"resolvability: {int(counts.sum())} fixed draws for Z in {counts.size} bands, {int(counts.min())} to "
            f"{int(counts.max())} per band (Neyman allocation, {self.allocation_source})"
        )

    def update(self, move, model):
        """ln Z and its Monte Carlo standard error per walker at the walkers' current noise.

        Every walker scores the same draws with ``move._likelihood_engine`` on ``model.analysis_container_arr``; only
        h_h is used. A draw the engine cannot score (outside the grid) counts as w = 0, with a warning.
        """
        time_start = time.perf_counter()
        if self.draws_phys is None:
            self.allocate(move, model)
            self.seconds_allocation = time.perf_counter() - time_start
        settings = self.settings
        num_walkers = int(move.nwalkers)
        log_unit_snr2, dropped = self._score(move, model, np.arange(num_walkers))
        if dropped:
            logger.warning(f"{move.name}: resolvability: the engine could not score {dropped} draw rows; they count as w = 0")

        # * Stratified mean: Z = sum_c p_c mean_c, with variance sum_c p_c^2 var_c / n_c per walker.
        band_means, band_variances = self.band_statistics(
            resolvability_amplitude_mean(log_unit_snr2, settings, *self.log_amp_bounds))
        normalisation = band_means @ self.band_shares
        variance = (band_variances / self.band_counts) @ self.band_shares**2
        self.log_unit_snr2 = log_unit_snr2
        self.log_z = np.log(normalisation)
        self.log_z_error = np.sqrt(variance) / normalisation

        self.seconds_last = time.perf_counter() - time_start
        self.seconds_total += self.seconds_last
        self.num_updates += 1
        logger.info(
            f"{move.name}: resolvability ln Z over {num_walkers} walkers: {self.log_z.min():.5f} to "
            f"{self.log_z.max():.5f}, Monte Carlo error up to {self.log_z_error.max():.1e}; "
            f"{self.draws_phys.shape[0]} draws, {self.seconds_last:.2f} s"
            + (f" (with the allocation, {self.seconds_allocation:.2f} s)" if self.num_updates == 1 else "")
            + f" (mean {self.seconds_total / self.num_updates:.2f} s over {self.num_updates})"
        )
        return self.log_z


def resolvability_active(move) -> bool:
    """True when ``move`` carries an enabled resolvability prior. Read with getattr: harnesses borrow GB methods onto
    stand-ins without the attribute."""
    resolvability = getattr(move, "resolvability", None)
    return resolvability is not None and resolvability.enabled


def sweep_tempering_rows(values, betas, log_uniforms, bands, walkers, source_counts,
                         walker_totals, nleaves_max, log_factorial, res_prior_values=None):
    """Swap decisions of the tempering loop, made on the host from each grid row's value table.

    Row ``r`` holds one cell of band ``bands[r]`` per temperature: column ``t`` is walker
    ``walkers[r, t]``, whose cell holds ``source_counts[r, t]`` sources. ``values[r, t, j]`` is the
    ln L of column ``t`` holding the template of column ``j``, up to a term of column ``t`` alone.
    The decisions go band after band (ascending), pair after pair from the top, the rows of a band
    together: the order of the swap loop, whose chunks never mix bands. The rows of one band touch
    distinct walker totals, so their decisions do not interact.

    The rule is the swap loop's. For the pair ``(t, t - 1)``, ``betas[r, t]`` and ``betas[r, t - 1]``
    weight the ln L changes of the two columns; the change of ln k! of both walkers is added, with
    ``walker_totals[t, w]`` the sources of walker ``w`` at temperature ``t`` over all bands (updated
    in place on acceptance); a swap that gives a walker more than ``nleaves_max`` sources is refused;
    ``log_uniforms[r, t - 1]`` is the log of the uniform draw. A template keeps moving down the
    ladder when the next pair accepts it again.

    ``res_prior_values[r, t, j]`` (optional, the resolvability prior) is the sum of ln w - ln Z of the
    sources of column ``j`` at the noise of column ``t``; it enters untempered. A template of column
    ``j`` reaches the columns ``t <= j + 1`` only, so only those entries are read.

    Returns:
        ``template_column[r, t]``, the column whose template ends at column ``t``, and
        ``accepted[r, t - 1]``, whether the swap of the pair ``(t, t - 1)`` was accepted.
    """
    num_rows, num_temps = betas.shape
    template_column = np.tile(np.arange(num_temps), (num_rows, 1))
    accepted = np.zeros((num_rows, num_temps - 1), dtype=bool)
    for band in np.unique(bands):
        rows = np.flatnonzero(bands == band)
        for hot in range(num_temps - 1, 0, -1):
            cold = hot - 1
            from_hot = template_column[rows, hot]
            from_cold = template_column[rows, cold]
            paccept = (
                betas[rows, hot] * (values[rows, hot, from_cold] - values[rows, hot, from_hot])
                + betas[rows, cold] * (values[rows, cold, from_hot] - values[rows, cold, from_cold])
            )
            if res_prior_values is not None:
                paccept = paccept + (
                    res_prior_values[rows, hot, from_cold] - res_prior_values[rows, hot, from_hot]
                    + res_prior_values[rows, cold, from_hot] - res_prior_values[rows, cold, from_cold]
                )
            hot_walkers = walkers[rows, hot]
            cold_walkers = walkers[rows, cold]
            sources_hot = source_counts[rows, from_hot]
            sources_cold = source_counts[rows, from_cold]
            k_hot = walker_totals[hot, hot_walkers]
            k_cold = walker_totals[cold, cold_walkers]
            k_hot_new = k_hot - sources_hot + sources_cold
            k_cold_new = k_cold - sources_cold + sources_hot
            fits = (k_hot_new <= nleaves_max) & (k_cold_new <= nleaves_max)
            log_weight_change = (
                log_factorial[np.minimum(k_hot_new, nleaves_max)]
                + log_factorial[np.minimum(k_cold_new, nleaves_max)]
                - log_factorial[k_hot]
                - log_factorial[k_cold]
            )
            take = fits & (paccept + log_weight_change > log_uniforms[rows, cold])
            walker_totals[hot, hot_walkers[take]] = k_hot_new[take]
            walker_totals[cold, cold_walkers[take]] = k_cold_new[take]
            template_column[rows[take], hot] = from_cold[take]
            template_column[rows[take], cold] = from_hot[take]
            accepted[rows, cold] = take
    return template_column, accepted


# MHMove needs to be to the left here to overwrite GBBruteRejectionRJ RJ proposal method
def align_time_node_limit(comp, band_edges, class_widths=None, name: str = "gb") -> None:
    """Put the f0 limit of the comp's time nodes ("auto") on a band edge of the run: the highest edge at or below it.

    Below the limit a source takes its time-node layout, from the limit on the direct response. A band across the
    limit gives the calls of its unit two classes, and every class of a call is a launch of its own.

    The run calls this where it builds the comp, before anything evaluates a template, so that the subtraction of the
    start state, the moves and the search share one limit. A move calls it again with the width classes of its cells
    (``class_widths``, per band), which it checks against the limit. A second call changes nothing.
    """
    if (band_edges is None or getattr(comp, "time_node_degree", None) != "auto"
            or not hasattr(comp, "set_time_node_f0_limit")):
        return
    edges = np.asarray(asnumpy(band_edges), dtype=np.float64)
    standard = float(comp.time_node_f0_limit)
    at_or_below = edges[edges <= standard]
    # ? A limit outside the bands splits no band: it stays as it is.
    if at_or_below.size in (0, edges.size):
        return
    limit = float(at_or_below.max())
    if limit != standard:
        for holder in (comp, *gb_comp_replicas(comp)):
            holder.set_time_node_f0_limit(limit)
        logger.info(
            f"{name}: time nodes below the band edge at {1e3 * limit:.4f} mHz, the direct response from there on "
            f"(limit of the comp: {1e3 * standard:.4f} mHz)."
        )
    # ! The limit must also separate the width classes: a class with bands on both sides launches twice per call.
    if class_widths is not None and len(class_widths) == edges.size - 1:
        # * The first and the last band hold no cells.
        interior = np.arange(1, edges.size - 2)
        below = edges[interior] < limit
        split = np.intersect1d(np.asarray(class_widths)[interior][below], np.asarray(class_widths)[interior][~below])
        if split.size:
            logger.warning(
                f"{name}: the width classes of {split.tolist()} bins hold bands on both sides of the time-node "
                f"limit at {1e3 * limit:.4f} mHz; their calls launch once per side."
            )


class GBSpecialBase(GlobalFitMove, GroupStretchMove, Move, LISAToolsParallelModule):
    """Base class for GB-specific stretch / reversible-jump moves.

    Combines :class:`GlobalFitMove`, :class:`eryn.moves.GroupStretchMove`,
    :class:`Move`, and :class:`LISAToolsParallelModule` so each GB move can
    use try-force rejection, optional phase maximization, and GPU-resident
    band-aware buffers (:class:`Buffer`, :class:`BandSorter`).

    # TODO/DOCS: full argument list: many constructor kwargs are passed
    through unmodified to ``GroupStretchMove``. Intended use is via the
    concrete subclasses :class:`GBSpecialStretchMove`,
    :class:`GBSpecialRJPriorMove`, :class:`GBSpecialRJSearchMove`,
    :class:`GBSpecialRJSerialSearchMCMC`, and
    :class:`GBSpecialRJRefitMove`.

    Args:
        gb: :class:`gbgpu.GBGPU` instance.
        priors: :class:`ProbDistContainer` for in-model GB parameters.
        start_freq_ind: Inclusive starting index into the global ``f_arr``
            (FD path); ignored on the WDM path.
        data_length: Length of the data array per channel (FD path); the
            WDM path sizes its per-band buffers from
            ``WDMSettings.Nf_active`` / ``Nt_active`` instead.
        acs: :class:`AnalysisContainerArray` used for SETUP ONLY: the
            basis-domain settings on ``acs.settings`` drive every
            domain-dependent choice (FD vs WDM) and the initial parent
            binding. It is not stored -- at run time everything reads
            from / fills into the ACA that arrives with the model in
            :meth:`propose` (re-binding if it changed).
        band_edges: Frequency-band edges.
        band_N_vals: Per-band waveform sample counts.
        gpu_priors: Branch-keyed GPU-resident priors.
        waveform_kwargs: Forwarded to ``gb`` waveform calls.
        parameter_transforms: :class:`TransformContainer` for GBs.
        snr_lim: Optional SNR cut.
        rj_proposal_distribution: Distribution used to draw RJ proposals.
        is_rj_prop: Marks this move as a reversible-jump proposal.
        num_repeat_proposals: Inner repeat count per call.
        name: Move name (used for logging and bookkeeping).
        use_prior_removal: If ``True``, draw RJ proposals from the prior.
        phase_maximize: If ``True``, marginalize over phase in the
            likelihood.
        ranks_needed / gpus: MPI / GPU resource requests.
        num_band_preload: Number of bands preloaded per call.
        run_swaps: Whether to run band-temperature swaps.
        max_data_store_size: Cap on the per-iteration data store size.
        force_backend: Optional backend override.
        gb_wdm_comp: Optional :class:`gbgpu.gbcomps.GBWDMComputations`
            instance. Required when ``acs.settings`` is a
            :class:`~lisatools.domains.WDMSettings`; ignored otherwise.
        gb_stft_comp: Optional :class:`gbgpu.gbcomps.STFTGBComputations`
            instance. Required when ``mgh.settings`` is an
            :class:`~lisatools.domains.STFTSettings`; ignored otherwise.
        num_stationary_fim_steps: Blocks of in-model repeats a source's Fisher
            matrix serves before it is recomputed at the source's position. 1
            recomputes it at every block.
    """

    # * STFT tempering decides its swaps from the cross terms of each grid row; False runs the swap
    # * loop.
    TEMPERING_CROSS_TERMS = True
    # Sum the DFFR cross terms over each band's store window (True) or over the whole cell. TDI on
    # the fly always takes the whole cell: its carrier can spike out of the window near antenna nulls.
    TEMPERING_BAND_WINDOW = True
    # * DFFR proposal cells take the width of their band's class (a power of two) instead of the
    # * widest window, and the classes of a band unit run one after another.
    STFT_WIDTH_CLASSES = True
    # * The same for the tempering cells of DFFR rows. A switch of its own, so that the classes of
    # * the two phases can be measured apart.
    TEMPERING_WIDTH_CLASSES = True
    # * Empty the pool just before a proposal phase. Its band sorter subsets live for the whole propose: in a
    # * free block they pin it, 1.6 GiB of a 2.6 GiB block from the second propose on.
    EMPTY_POOL_BEFORE_PROPOSAL = True
    # * True keeps the parent closed during a pass: a cell adds back only its own band's cold sources, and the
    # * other bands of its class stay subtracted at their values from the start of the pass. The cells of a
    # * class still run in parallel. False first adds the class back to the parent, as before.
    PARALLEL_GIBBS = True
    # * True runs each width class of an RJ move as two passes: an RJ pass over every leaf, then an in-model pass
    # * over the leaves that are alive after it. False runs both updates of a leaf in one pick round. The method,
    # * its tests and the timing behind the default (three GB moves 37 % faster) are in ``docs/gb/update_order``.
    RJ_SWEEP_FIRST = True
    # Smallest cell width (STFT bins) that takes the two passes; 0 is every class. A move with one cell width
    # follows RJ_SWEEP_FIRST alone.
    RJ_SWEEP_FIRST_MIN_WIDTH = 0
    # * On several cards, STFT cells sit on the card of their walker's parent row and read its noise in place, so
    # * no card holds a copy of the other walkers' noise rows. False stripes the cells over the cards and copies
    # * every walker's noise rows onto every card at each propose.
    CELLS_ON_WALKER_CARD = True

    @property
    def xp(self) -> Union[ModuleType, numpy , cupy]:
        """Active array module (NumPy or CuPy) for this move."""
        return self.backend.xp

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
        rj_proposal_distribution=None,
        is_rj_prop=False,
        num_repeat_proposals=100,
        name=None,
        use_prior_removal=False,
        phase_maximize=False,
        ranks_needed=0,
        num_band_preload=None,
        num_bands_preload_temp=None,
        run_swaps=True,
        max_data_store_size=6000,
        force_backend=None,
        gb_wdm_comp=None,
        gb_fd_comp=None,
        gb_stft_comp=None,
        orbits=None,
        tdi_config=None,
        t_ref=0.0,
        search_kwargs=None,
        stretch_probability=0.5,
        band_units=2,
        gamma_base=0.84, # = 2.38 / sqrt(D) where D=8
        num_stationary_fim_steps: int = 1,
        debug_settings: Optional[GBDebugSettings] = None,
        sighet_settings: Optional[GBSigHetSettings] = None,
        leaf_cap_settings: Optional[GBLeafCapSettings] = None,
        stft_store_windows=None,
        resolvability: Optional[GBResolvability] = None,
        **kwargs,
    ):
        LISAToolsParallelModule.__init__(self, force_backend=force_backend)
        GlobalFitMove.__init__(self, name=name)
        Move.__init__(self, *args, return_gpu=True, **kwargs)

        self.a = float(kwargs.get("a", 2.0))
        self.nfriends = int(kwargs.get("nfriends", 32))
        self.lift_scale = float(kwargs.get("lift_scale", 2.0))
        self.lift_kmax = int(kwargs.get("lift_kmax", 2))
        self._lift = None
        self._inds_run = {}
        self._last_log_norm = None
        self._turns = self.xp.arange(-self.lift_kmax, self.lift_kmax + 1)
        self._periodic_cache = {}
        self.return_gpu = True
        self.use_gpu = self.backend.uses_cupy

        self.force_backend = force_backend
        self.ranks_needed = ranks_needed
        self.gpu_priors = gpu_priors
        self.num_repeat_proposals = num_repeat_proposals

        # Buffer preload sizing: use estimate_buffer_preload_limits if not explicitly set
        est_preload, est_preload_temp = estimate_buffer_preload_limits(
            basis_settings=getattr(acs, "settings", None),
            nchannels=getattr(acs, "nchannels", 3),
            tdi_setup=getattr(acs, "tdi_channel_setup", "XYZ"),
            max_data_store_size=max_data_store_size,
            ntemps=int(kwargs.get("ntemps", 4) or 4),
            xp=self.xp,
            gpus=kwargs.get("gpus", None),
        )

        # * With store windows, a setting left at None is sized from the memory free at each build,
        # * where the cell width is known. A given setting runs as it is; the estimate serves the rest.
        self._size_proposal_batches = num_band_preload is None and stft_store_windows is not None
        self._size_tempering_batches = num_bands_preload_temp is None and stft_store_windows is not None
        if stft_store_windows is not None:
            self._stft_bytes_per_bin = int(getattr(acs, "nchannels", 3)) * int(acs.settings.NT) * 16
            if not SubBandBuffer.READ_PARENT_NOISE_ROWS:
                # A cell then owns its noise window, and a new twin holds one until it is built.
                self._stft_bytes_per_bin += (
                    int(np.prod(acs.shape_sens)) * int(acs.settings.NT) * np.dtype(acs.noise_dtype).itemsize
                )

        # Both arrive from GBSettings through recipe.py; the estimate is the fallback.
        if num_band_preload is None:
            num_band_preload = est_preload
        if num_bands_preload_temp is None:
            num_bands_preload_temp = est_preload_temp

        self.num_band_preload = int(num_band_preload)
        self.num_bands_preload_temp = int(num_bands_preload_temp)
        self.band_preload_size = self.max_data_store_size = max_data_store_size
        self.use_prior_removal = use_prior_removal
        self.has_setup_group = False

        # * Initialize grouped settings dataclasses and debugger
        self.debugger = GBSamplerDebugger(self, debug_settings=debug_settings)
        self.debug_settings = self.debugger.settings

        self.leaf_cap_settings = (
            deepcopy(leaf_cap_settings)
            if leaf_cap_settings is not None
            else GBLeafCapSettings()
        )
        self._band_leaf_cap = None

        self.sighet_settings = (
            deepcopy(sighet_settings)
            if sighet_settings is not None
            else GBSigHetSettings()
        )

        # * One object per run, shared by its GB moves (not copied): it holds the draws and ln Z of every propose.
        if resolvability is not None and not isinstance(resolvability, GBResolvability):
            raise TypeError(f"resolvability must be a GBResolvability, not {type(resolvability).__name__}")
        self.resolvability = resolvability

        self.priors = priors
        self.gb = gb
        self.gb_wdm_comp = gb_wdm_comp
        self.gb_stft_comp = gb_stft_comp
        # * Per-band STFT store windows; None keeps full-grid cells.
        self.stft_store_windows = stft_store_windows
        self._track_counter = None
        self.run_swaps = run_swaps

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

        self._configure_domain(acs)
        self.phase_maximize = phase_maximize

        self.snr_lim = snr_lim

        self.band_edges = self.xp.asarray(self.band_edges)
        self._align_time_node_limit()

        self.rj_proposal_distribution = rj_proposal_distribution
        self.is_rj_prop = is_rj_prop or (self.rj_proposal_distribution is not None)

        # if self.is_rj_prop:
        #     if (self.num_repeat_proposals != 1):
        #         print("Adjusting repeat proposals to 1 for RJ.")

        #     self.num_repeat_proposals = 1

        # setup N vals for bands
        self.band_N_vals = self.xp.asarray(band_N_vals) if band_N_vals is not None else None

        self.num_proposals = 0
        self.search_kwargs = search_kwargs
        self.stretch_probability = float(stretch_probability)
        self.band_units = max(1, int(band_units))
        self.jump_scales = float(gamma_base) * self.xp.array([0.2, 1.0, 2.5])
        self.jump_scales_probs = self.xp.array([0.2, 0.6, 0.2])
        self._jump_scale_cdf = self.jump_scales_probs.cumsum()
        self._jump_scale_cdf /= self._jump_scale_cdf[-1]
        fim_interval = num_stationary_fim_steps
        if int(fim_interval) != fim_interval or fim_interval < 1:
            raise ValueError(
                f"num_stationary_fim_steps must be a positive integer, got {fim_interval}"
            )
        self.num_stationary_fim_steps = int(num_stationary_fim_steps)
        self._held_fim_rows = None

        # Parent binding: config-only FD comp + move-level engine. A user-
        # supplied gb_fd_comp is honored as-is; otherwise one is built from
        # the ACA's FDSettings -- data holders are passed to it at call
        # time, so ACA changes only rewire the engine (see _bind_parent_acs,
        # re-invoked from propose()).
        self.transform_fn = self.parameter_transforms
        self._gb_fd_comp_user_supplied = gb_fd_comp is not None
        self.gb_fd_comp = gb_fd_comp
        self._proposal_orbits = orbits
        self._proposal_tdi_config = tdi_config
        self._t_ref = float(t_ref)
        self._bind_parent_acs(acs)


    def _align_time_node_limit(self) -> None:
        """The comp's time-node limit on a band edge of this move (:func:`align_time_node_limit`), with the check of
        the width classes of its cells."""
        align_time_node_limit(self.gb_stft_comp, self.band_edges,
                              class_widths=getattr(self.stft_store_windows, "class_width", None), name=self.name)

    def _configure_domain(self, acs) -> None:
        """Derive ``self.fd`` / ``self.df`` / ``self._basis_settings`` from an ACA.

        The band-index math uses ``df = 1 / Tobs`` consistently across FD
        and WDM (FD: equals ``acs.df``; WDM: ``acs.df == layer_df`` differs,
        so we recompute). ``self.fd`` is only meaningful in the FD path.
        """

        # TODO: make this more generic
        if isinstance(acs.settings, FDSettings):
            self.fd = acs.f_arr.copy()
            self.df = float(self.fd[1] - self.fd[0])
        elif isinstance(acs.settings, WDMSettings):
            self.fd = None
            self.df = 1.0 / acs.settings.Tobs
        elif isinstance(acs.settings, STFTSettings):
            # STFT's .df IS the FD bin width (1 / Tobs), so the band-index
            # math matches the FD/WDM convention directly.
            self.fd = None
            self.df = float(acs.settings.df)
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
        """
        self._parent_acs = acs

        token = (id(acs), id(acs.linear_data_arr[0]))
        if getattr(self, "_parent_acs_token", None) == token:
            return

        # The parent is itself a window of the global rfft grid starting at
        # ``start_freq_ind``; the engine's bounds mask uses this when the
        # holder itself can't resolve per-row starts. Only relevant for FD.
        if isinstance(acs.settings, FDSettings) and self.start_freq_ind is not None:
            self._parent_start_inds = self.xp.full(
                int(acs.acs_total_entries), int(self.start_freq_ind),
                dtype=self.xp.int32,
            )
        else:
            self._parent_start_inds = None

        if isinstance(acs.settings, FDSettings):
            assert isinstance(self._basis_settings, FDSettings)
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
        # walker row).
        self._likelihood_engine = make_routed_band_engine(
            self._basis_settings,
            xp=self.xp,
            gb=self.gb,
            gb_fd_comp=self.gb_fd_comp,
            gb_wdm_comp=self.gb_wdm_comp,
            gb_stft_comp=self.gb_stft_comp,
            nchannels=acs.nchannels,
            tdi_channel_setup=self.waveform_kwargs.get("tdi_channel_setup"),
            df=self.df,
            start_freq_inds=self._parent_start_inds,
            data_length=acs.data_length,
        )
        self._parent_acs_token = token

    def setup(self, model, branches):
        return

    @classmethod
    def supported_backends(cls):
        return ["lisatools_" + _tmp for _tmp in cls.GPU_RECOMMENDED()]

    def find_friends(self, name, s, s_inds=None, branch_supps=None):
        """Complement points for the band-aware group stretch.

        The friends were drawn (one per proposed source) by
        :meth:`BandSorter.draw_friends` immediately before the
        ``GroupStretchMove.get_proposal`` call in :meth:`in_model_proposal`;
        this override just reshapes them to match ``s``
        ``(1, n_sources, 1, ndim)``.
        """
        friends = self._friends_for_stretch
        assert friends.shape[0] == s.shape[1]
        return friends[None, :, None, :]

    def adjust_sources_in_residual_buffer(
        self, factor, model, band_sorter: BandSorter, *args, **kwargs
    ) -> None:
        """Add or remove sources from the main residual buffer.

        Domain-agnostic: uses ``self._likelihood_engine.fill_template`` to
        work with both FD and WDM domains. The ``factor`` controls whether
        sources are added (``-1``, reducing the residual) or removed (``+1``,
        restoring them to the residual).
        """
        assert isinstance(factor, int) and (factor == -1 or factor == +1)

        subset = band_sorter.get_subset(*args, **kwargs)

        if subset is None or subset.inds.sum().item() == 0:
            return

        params_in = subset.coords_in[subset.inds]
        walkers_in = subset.walker_inds[subset.inds].astype(self.xp.int32)
        N_vals_in = subset.N_vals[subset.inds] if subset.N_vals is not None else None

        # FD-specific bounds checks (only meaningful when basis is FD).
        # WDM and STFT bounds are checked internally by the engine / kernel.
        if isinstance(self._basis_settings, FDSettings):
            assert N_vals_in is not None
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
        kwargs["temp"] = 0
        kwargs["apply_inds"] = True
        if self.PARALLEL_GIBBS and ("remainder" in kwargs or "extra_bool" in kwargs):
            # Nothing goes into the parent. The cells and the close read the class as it is now.
            band_sorter = args[1]
            band_sorter.cold_class_at_open = band_sorter.get_subset(**kwargs)
            return
        self.remove_sources_from_residual(*args, **kwargs)

    def remove_sources_from_residual(self, *args, **kwargs) -> None:
        self.adjust_sources_in_residual_buffer(+1, *args, **kwargs)

    def add_cold_chain_sources_to_residual(self, *args, **kwargs) -> None:
        kwargs["temp"] = 0
        kwargs["apply_inds"] = True
        if self.PARALLEL_GIBBS and ("remainder" in kwargs or "extra_bool" in kwargs):
            # The parent still holds the class as it was at the open: those sources go back, the new ones come off below.
            model, band_sorter = args
            cold_class = band_sorter.cold_class_at_open
            band_sorter.cold_class_at_open = None
            if cold_class is not None:
                self._likelihood_engine.fill_template(
                    model.analysis_container_arr,
                    cold_class.coords_in,
                    cold_class.walker_inds.astype(self.xp.int32),
                    cold_class.N_vals,
                    factor=+1,
                    waveform_kwargs=self.waveform_kwargs,
                )
        self.add_sources_to_residual(*args, **kwargs)

    def add_sources_to_residual(self, *args, **kwargs) -> None:
        self.adjust_sources_in_residual_buffer(-1, *args, **kwargs)

    # * ================= GB-sampler verification (debug mode) =================
    # * Delegated to GBSamplerDebugger (see gbdebug.py). Backward-compatible shims
    # * forward calls and properties to self.debugger.

    @property
    def _debug_tiles(self) -> bool:
        return self.debugger.tiles_active

    @property
    def _dbg_plotted_stages(self):
        return self.debugger.plotted_stages

    @_dbg_plotted_stages.setter
    def _dbg_plotted_stages(self, value):
        self.debugger.plotted_stages = value

    @property
    def _dbg_null_logged(self):
        return self.debugger.null_logged

    @_dbg_null_logged.setter
    def _dbg_null_logged(self, value):
        self.debugger.null_logged = value

    @property
    def _dbg_seq_done(self):
        return self.debugger.seq_done

    @_dbg_seq_done.setter
    def _dbg_seq_done(self, value):
        self.debugger.seq_done = value

    @property
    def _dbg_rj_done(self):
        return self.debugger.rj_done

    @_dbg_rj_done.setter
    def _dbg_rj_done(self, value):
        self.debugger.rj_done = value

    @property
    def _dbg_plot_counter(self):
        return self.debugger.plot_counter

    @_dbg_plot_counter.setter
    def _dbg_plot_counter(self, value):
        self.debugger.plot_counter = value

    @property
    def _dbg_rj_seq(self):
        return self.debugger.rj_seq

    @_dbg_rj_seq.setter
    def _dbg_rj_seq(self, value):
        self.debugger.rj_seq = value

    def _debug_cold_chain_residual_loaded(
        self,
        model: Model,
        remainder: int,
    ) -> None:
        self.debugger.cold_chain_residual_loaded(model, remainder)

    def _debug_verify_rj_step(
        self,
        buffer_obj: SubBandBuffer,
        params: NDArrayLike,
        alive: NDArrayLike,
        slots: NDArrayLike,
        N_vals: NDArrayLike,
        delta_ll: NDArrayLike,
        keep: NDArrayLike,
        picked: PickedSourcesDict,
        round_idx: int,
        scheduler: Optional[BandScheduler] = None,
    ) -> None:
        self.debugger.verify_rj_step(
            buffer_obj,
            params,
            alive,
            slots,
            N_vals,
            delta_ll,
            keep,
            picked,
            round_idx,
            scheduler=scheduler,
        )

    def _debug_verify_in_model(
        self,
        buffer_obj: SubBandBuffer,
        curr: NDArrayLike,
        new: NDArrayLike,
        slots: NDArrayLike,
        N_vals: NDArrayLike,
        delta_ll: NDArrayLike,
        keep: NDArrayLike,
        map_cpu: CoordinateMapCPU,
        move_idx: int,
    ) -> None:
        self.debugger.verify_in_model(
            buffer_obj,
            curr,
            new,
            slots,
            N_vals,
            delta_ll,
            keep,
            map_cpu,
            move_idx,
        )

    def _debug_residual_round_trip(
        self,
        buffer_obj: SubBandBuffer,
        params_add: NDArrayLike,
        data_index: NDArrayLike,
        swap_N_vals: NDArrayLike,
        d_h_arr: NDArrayLike,
        h_h_arr: NDArrayLike,
    ) -> None:
        self.debugger.residual_round_trip(
            buffer_obj,
            params_add,
            data_index,
            swap_N_vals,
            d_h_arr,
            h_h_arr,
        )

    def _debug_seq_select(
        self,
        buffer_obj: SubBandBuffer,
        band_sorter: BandSorter,
        ids: NDArrayLike,
        temp_inds: NDArrayLike,
        walker_inds: NDArrayLike,
        band_inds: NDArrayLike,
        slots: NDArrayLike,
        curr: NDArrayLike,
    ) -> Optional[InModelSequenceDict]:
        return self.debugger.seq_select(
            buffer_obj,
            band_sorter,
            ids,
            temp_inds,
            walker_inds,
            band_inds,
            slots,
            curr,
        )

    def _debug_slab_snapshot(
        self,
        buffer_obj: SubBandBuffer,
        slot_idx: int,
    ) -> np.ndarray:
        return self.debugger.slab_snapshot(buffer_obj, slot_idx)

    def _debug_cell_total_template(
        self,
        buffer_obj: SubBandBuffer,
        band_sorter: BandSorter,
        seq: InModelSequenceDict,
    ) -> Optional[np.ndarray]:
        return self.debugger.cell_total_template(buffer_obj, band_sorter, seq)

    def _debug_walker_true_data(
        self,
        acs: AnalysisContainerArray,
        walker: int,
        buffer_obj: Optional[SubBandBuffer] = None,
        slot_idx: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        return self.debugger.walker_true_data(acs, walker, buffer_obj, slot_idx)

    def _debug_band_source_only_ll(
        self,
        buffer_obj: SubBandBuffer,
        arr: np.ndarray,
        slot_idx: Optional[int],
        band_idx: Optional[int],
    ) -> float:
        return self.debugger.band_source_only_ll(buffer_obj, arr, slot_idx, band_idx)

    def _debug_plot_band_sequence(
        self,
        buffer_obj: SubBandBuffer,
        seq: InModelSequenceDict,
    ) -> None:
        self.debugger.plot_band_sequence(buffer_obj, seq)

    def _debug_rj_select(
        self,
        buffer_obj: SubBandBuffer,
        picked: PickedSourcesDict,
    ) -> Optional[RJSequenceDict]:
        return self.debugger.rj_select(buffer_obj, picked)

    def _debug_plot_rj_pair(
        self,
        buffer_obj: SubBandBuffer,
        rj_seq: Optional[RJSequenceDict],
    ) -> None:
        self.debugger.plot_rj_pair(buffer_obj, rj_seq)

    def _debug_log_band_null(
        self,
        buffer_obj: SubBandBuffer,
    ) -> None:
        self.debugger.log_band_null(buffer_obj)

    def _debug_plot_band(
        self,
        buffer_obj: SubBandBuffer,
        params_add: NDArrayLike,
        data_index: NDArrayLike,
        swap_N_vals: NDArrayLike,
        ll_diff_kept: NDArrayLike,
        map_to_update_cpu: CoordinateMapCPU,
        keep_mask: NDArrayLike,
        move_idx: int,
        stage: ProposalStage = "in-model",
    ) -> None:
        self.debugger.plot_band(
            buffer_obj,
            params_add,
            data_index,
            swap_N_vals,
            ll_diff_kept,
            map_to_update_cpu,
            keep_mask,
            move_idx,
            stage=stage,
        )

    # * ========================================================================
    # * The main proposal loop: per-band RJ + in-model repeats.
    # * ========================================================================
    
    def run_proposal(self, model, state, band_sorter, band_temps):
        """The proposal step for the GBs is done according to the following steps:
        
        A 'cell' is a combination of a temperature (t), a walker (w), and a band (b).
        Each cell is associated with a (t, w, b) combo and contains N_cell alive sources.
        
        
        run_proposal:
            -> select band unit (parity class)
            for each band unit:
                -> add cold-chain sources of unit to residual (t=0, b in unit)
                _run_band_unit:
                    -> build bandbuffer:
                        -> Create data for each cell (t, w, b)
                        -> subtract all sources in active cells from data
                        -> now we have residuals for each (t, w, b) combination build 
                           from cold chain residual.
                           
                    -> all cells are active and are processed in descending order of N_cell
                    while a cell is still active:
                        -> pick a source in currently considered cell out of nleaves_max
                        _run_rj_step:
                            if source is alive:
                                -> propose death (against full cell residual)
                                -> compute delta_ll = - < r| h > - 0.5 < h | h >
                            if source is dead:
                                -> propose birth from pre-drawn coords
                                if source within band-freq-limits:
                                    -> with phase_maximization = True
                                    -> compute delta_ll = - < r| h > - 0.5 < h | h > 
                                else (outside freq limits):
                                    -> curr_logp = -inf (fast rejection)
                            -> compute acceptance ratio (the picks of one walker in turn):
                               accept = beta * delta_ll + delta_logp + factors + k_term >= log(rand)
                            if accept:
                                kill/birth source and update residual
                            else (rejected):
                                nothing
                        if source alive:
                            _run_inmodel_repeats:
                                -> add source back into cell residual d_c = r_c + h_0
                                -> pre-compute information cholesky
                                for step in num_repeat_steps:
                                    in_model_proposal:
                                        if rand < stretch_probability:
                                            -> get friends for stretch
                                            -> get_stretch_proposal
                                        else:
                                            -> informaton cholesky jump
                                    -> compute delta_ll of new source (current is w.r.t. starting params)
                                    -> compute acceptance ratio
                                       accept = beta * delta_ll + delta_logp + factors >= log(rand)
                                    -> refresh ll_ref is necessary (sighet method)
                                -> clean bandbuffer attributes (sighet method)
                                -> subtract source from cell residual
                        else (source dead):
                            nothing...
                        -> record that source has been run
                        -> pick new cell if all sources have been run
                -> subtract cold-chain sources of unit from residual (t=0, b in unit)

        With ``RJ_SWEEP_FIRST`` an RJ move runs _run_band_unit as two passes, each with its own
        bandbuffer and its own loop over the cells:
            RJ pass:       every leaf of every cell once, _run_rj_step only; the split and merge
                           move skips the leaves that are not members of their cell at their turn
            in-model pass: every leaf that is alive after the RJ pass once, _run_inmodel_repeats only
        The kernels and the cold-chain open and close are those above; ``docs/gb/update_order``
        gives the reason and shows why the target distribution is kept.

        Returns ``(ll_change_log, prop_counts, acc_counts)``; the count
        arrays have shape ``(2, ntemps, nwalkers, num_bands)`` with row 0 =
        RJ proposals and row 1 = in-model proposals.
        """
        ll_change_log = self.xp.zeros((self.ntemps, self.nwalkers, self.num_bands))
        prop_counts = self.xp.zeros((2, self.ntemps, self.nwalkers, self.num_bands), dtype=int)
        acc_counts = self.xp.zeros_like(prop_counts)

        self._jump_scale_counts = self.xp.zeros((2, len(self.jump_scales), self.ntemps), dtype=int)

        # * Alive sources per (temp, walker) for the k prior term; _run_rj_step keeps it current
        # * (it is the only step that flips ``inds`` in this pass).
        if self.is_rj_prop:
            walker_cell_all = band_sorter.temp_inds * self.nwalkers + band_sorter.walker_inds
            alive_cells = walker_cell_all[band_sorter.inds]
            # ! CuPy's bincount raises on an empty array (zero-leaf start)
            self._k_walker = (
                self.xp.bincount(alive_cells, minlength=self.ntemps * self.nwalkers)
                if alive_cells.shape[0] > 0
                else self.xp.zeros(self.ntemps * self.nwalkers, dtype=self.xp.int64)
            )

        # Reset per-step debug state
        self.debugger.start_proposal_step()

        if self.is_rj_prop and getattr(self, "RJ_SWEEP_FIRST", False):
            logger.info(
                f"{self.name}: an RJ pass and then an in-model pass per band unit, for cells of "
                f"{int(getattr(self, 'RJ_SWEEP_FIRST_MIN_WIDTH', 0))} bins and wider."
            )

        units = self.band_units if self.num_bands > 1 else 1
        start_unit = model.random.randint(units)

        for unit_i in range(units):
            remainder = (start_unit + unit_i) % units

            _dbg_snapshot = self.debugger.snapshot_unit_start(model, ll_change_log)

            # Open this parity class in the parent residual.
            with _tspan(getattr(self, "_prop_timer", None), "unit_open_close"):
                self.remove_cold_chain_sources_from_residual(
                    model, band_sorter, units=units, remainder=remainder
                )
            self._debug_cold_chain_residual_loaded(model, remainder)

            apply_inds = not self.is_rj_prop
            
            # TODO Do we still need this for STFT?
            extra_bool = (
                (band_sorter.band_inds < self.num_bands - 1) & (band_sorter.band_inds > 0)
            ) if self.num_bands > 1 else None

            subset = band_sorter.get_subset(
                units=units,
                remainder=remainder,
                apply_inds=apply_inds,
                extra_bool=extra_bool,
            )
            # Read with getattr: run_proposal also runs on stand-in moves without these attributes.
            class_widths = getattr(self, "_stft_band_class_widths", lambda switched_on: None)(
                getattr(self, "STFT_WIDTH_CLASSES", False)
            )
            if subset is not None and class_widths is not None:
                self._run_width_classes(
                    model, band_sorter, subset, band_temps, ll_change_log, prop_counts, acc_counts,
                    class_widths, dict(units=units, remainder=remainder, apply_inds=apply_inds,
                                       extra_bool=extra_bool),
                )
            elif subset is not None:
                self._run_band_unit(
                    model, band_sorter, subset, band_temps,
                    ll_change_log, prop_counts, acc_counts,
                    **({"num_slots": self._proposal_num_slots()}
                       if getattr(self, "_size_proposal_batches", False) else {}),
                )

            # Close: re-subtract with (possibly updated) cold-chain coords.
            with _tspan(getattr(self, "_prop_timer", None), "unit_open_close"):
                self.add_cold_chain_sources_to_residual(
                    model, band_sorter, units=units, remainder=remainder
                )

            self.debugger.reconcile_unit_end(
                model, ll_change_log, _dbg_snapshot, unit_i, remainder
            )

            with _tspan(getattr(self, "_prop_timer", None), "mempool_free"):
                if self.backend.uses_cupy:
                    self.xp.cuda.runtime.deviceSynchronize()
                self.mempool.free_all_blocks()

        return ll_change_log, prop_counts, acc_counts

    def _stft_band_class_widths(self, switched_on: bool):
        """Cell width of each band's class when the caller's phase uses classes, else None (one width).

        DFFR only: a TDI-on-the-fly carrier can spike out of the store window, and a class cell
        leaves it a smaller margin than the widest window does.
        """
        store_windows = getattr(self, "stft_store_windows", None)
        if (not switched_on or store_windows is None
                or getattr(getattr(self, "gb_stft_comp", None), "response", None) != "dffr"):
            return None
        return store_windows.class_width

    def _class_num_slots(self, setting: int, cell_width: int) -> int:
        """Cells of a class buffer for a batch setting, which counts cells of the widest window.

        The buffer then takes the bytes the setting means with one width.
        """
        return max(1, int(setting) * int(self.stft_store_windows.buffer_width) // int(cell_width))

    def _batch_budget_bytes(self) -> tuple:
        """Bytes one device may give to buffers now, and the number of devices."""
        gpus = getattr(self.gb, "gpus", None) if self.backend.uses_cupy else None
        return stft_batch_budget_bytes(free_device_bytes(self.xp, gpus)), len(gpus) if gpus else 1

    def _proposal_num_slots(self, cell_width=None) -> int:
        """Cells of a proposal buffer: from the free memory, or from the setting when it is given.

        ``None`` is the one width. A buffer shares its cells evenly between the devices.
        """
        if not self._size_proposal_batches:
            if cell_width is None:
                return self.num_band_preload
            return self._class_num_slots(self.num_band_preload, cell_width)
        width = int(self.stft_store_windows.buffer_width) if cell_width is None else int(cell_width)
        budget_bytes, num_devices = self._batch_budget_bytes()
        if getattr(self, "_card_record", None) is not None:
            self._card_record.budgets.append(budget_bytes)
        num_slots = max(1, num_devices * budget_bytes // (self._stft_bytes_per_bin * width))
        logger.info(
            f"{self.name}: {num_slots} proposal cells of {width} bins, from a budget of "
            f"{budget_bytes / 1024**3:.2f} GiB per device."
        )
        return num_slots

    def _sized_tempering_rows(self, class_widths, num_splits: int) -> dict:
        """Rows per chunk over all splits for each tempering buffer, from the free memory.

        Keyed by cell width, or by ``None`` alone for one width, which also serves when one row of
        every class does not fit: a class buffer stays for the whole propose.
        """
        budget_bytes, _ = self._batch_budget_bytes()
        if getattr(self, "_card_record", None) is not None:
            self._card_record.budgets.append(budget_bytes)
        # A row is one cell and its twin per temperature.
        budget_bins = budget_bytes // (2 * int(self.ntemps) * self._stft_bytes_per_bin)
        if class_widths is not None:
            bands = np.arange(1) if self.num_bands == 1 else np.arange(1, self.num_bands - 1)
            widths, band_counts = np.unique(class_widths[bands], return_counts=True)
            if int(widths.sum()) <= budget_bins:
                rows = split_rows_by_budget(
                    band_counts * int(self.nwalkers) // num_splits, widths, budget_bins
                )
                logger.info(
                    f"{self.name}: tempering rows per chunk {dict(zip(widths.tolist(), rows.tolist()))} "
                    f"by class width, from a budget of {budget_bytes / 1024**3:.2f} GiB per device."
                )
                return {width: row * num_splits for width, row in zip(widths.tolist(), rows.tolist())}
            logger.warning(
                f"{self.name}: one tempering row of every class needs {int(widths.sum())} bins, the "
                f"budget holds {budget_bins}; tempering runs at one width."
            )
        rows = max(1, budget_bins // int(self.stft_store_windows.buffer_width))
        logger.info(
            f"{self.name}: {rows} tempering rows per chunk at one width, from a budget of "
            f"{budget_bytes / 1024**3:.2f} GiB per device."
        )
        return {None: rows * num_splits}

    def _run_width_classes(self, model, band_sorter, subset, band_temps, ll_change_log, prop_counts,
                           acc_counts, class_widths, unit_selection):
        """Drive one parity unit's cells class by class, each with its own scheduler and buffer."""
        xp = self.xp
        # ! Cut from the main sorter: a subset of a subset deep-copies the main sorter it points at.
        source_widths = xp.asarray(class_widths)[xp.clip(band_sorter.band_inds, 0, self.num_bands - 1)]
        unit_widths = np.unique(class_widths[np.unique(asnumpy(subset.band_inds))])
        extra_bool = unit_selection.pop("extra_bool")
        for cell_width in unit_widths.tolist():
            class_bool = source_widths == cell_width
            class_subset = band_sorter.get_subset(
                **unit_selection,
                extra_bool=class_bool if extra_bool is None else class_bool & extra_bool,
            )
            if class_subset is not None:
                self._run_band_unit(
                    model, band_sorter, class_subset, band_temps, ll_change_log, prop_counts,
                    acc_counts, cell_width=int(cell_width),
                    num_slots=self._proposal_num_slots(cell_width),
                )
                # The next build's first small allocation would split this class's freed block, and
                # its own block would then take new device memory.
                with _tspan(getattr(self, "_prop_timer", None), "mempool_free"):
                    if self.backend.uses_cupy:
                        self.xp.cuda.runtime.deviceSynchronize()
                    self.mempool.free_all_blocks()

    def _runs_rj_sweep_first(self, cell_width=None) -> bool:
        """Whether the cells of width ``cell_width`` (None: the one width) take an RJ pass and then an in-model pass."""
        if not (self.is_rj_prop and getattr(self, "RJ_SWEEP_FIRST", False)):
            return False
        return cell_width is None or int(cell_width) >= int(getattr(self, "RJ_SWEEP_FIRST_MIN_WIDTH", 0))

    def _run_band_unit(self, model, band_sorter, subset, band_temps,
                       ll_change_log, prop_counts, acc_counts, cell_width=None, num_slots=None):
        """Drive one parity unit's cells through the sub-band buffer, in the order that ``RJ_SWEEP_FIRST`` sets.

        ``cell_width`` and ``num_slots`` size the buffer of one width class; by default it takes the
        widest window and ``num_band_preload`` cells. With the two passes each pass builds its own buffer: a cell
        is filled from the parent and the main sorter's rows, so the second build holds the outcome of the RJ pass.
        """
        unit = (model, band_sorter, subset, band_temps, ll_change_log, prop_counts, acc_counts)
        sizes = dict(cell_width=cell_width, num_slots=num_slots)
        if not self._runs_rj_sweep_first(cell_width):
            self._run_band_unit_pass(*unit, phase="joint", **sizes)
            return
        self._run_band_unit_pass(*unit, phase="rj", **sizes)
        # ! The in-model buffer needs the RJ buffer's memory back on every device, and takes its slots from the
        # ! free memory as a new class does: a block that is still held then costs slots, not an allocation fault.
        with _tspan(getattr(self, "_prop_timer", None), "mempool_free"):
            self._free_device_pools()
        if num_slots is not None:
            sizes["num_slots"] = self._proposal_num_slots(cell_width)
        self._run_band_unit_pass(*unit, phase="in_model", **sizes)

    def _free_device_pools(self, collect: bool = True) -> None:
        """Give the free pool blocks of every device of the move back to it; nothing to do on the CPU.

        ``mempool.free_all_blocks`` acts on the current device alone, which leaves the blocks of a finished buffer
        in the pools of the other devices. ``collect=False`` skips the garbage collection that also frees the arrays
        of reference cycles, for the calls inside the pick rounds.
        """
        if not self.backend.uses_cupy:
            return
        gpus = getattr(self.gb, "gpus", None)
        if collect:
            free_device_bytes(self.xp, gpus)
            return
        for gpu in gpus if gpus else [self.xp.cuda.runtime.getDevice()]:
            with self.xp.cuda.Device(int(gpu)):
                self.mempool.free_all_blocks()

    def _cells_on_walker_cards(self, acs) -> bool:
        """Whether the STFT cells of this move sit on their walkers' cards (``CELLS_ON_WALKER_CARD``).

        Only when the parent's walkers span several cards; the GB computations must then use the same cards in the
        same order, since a cell's split is its walker's card.
        """
        if not (getattr(self, "CELLS_ON_WALKER_CARD", False) and self.backend.uses_cupy):
            return False
        if not (isinstance(acs.settings, STFTSettings) and SubBandBuffer.READ_PARENT_NOISE_ROWS):
            return False
        gpus = getattr(self.gb, "gpus", None)
        if not gpus or len(gpus) < 2 or acs.gpus is None or len(acs.gpu_splits) < 2:
            return False
        if [int(gpu) for gpu in gpus] != [int(gpu) for gpu in acs.gpus]:
            raise ValueError(
                f"{self.name}: cells on their walkers' cards need the GB cards {list(gpus)} to equal the parent's "
                f"walker cards {list(acs.gpus)}."
            )
        return True

    def _run_band_unit_pass(self, model, band_sorter, subset, band_temps,
                            ll_change_log, prop_counts, acc_counts, phase="joint", cell_width=None, num_slots=None):
        """One pass over the cells of a unit: every leaf once, one leaf per active cell and pick round.

        ``phase`` names what a round does: ``"joint"`` the RJ step and then the in-model repeats (a pure in-model
        move runs the repeats alone), ``"rj"`` the RJ step alone, ``"in_model"`` the repeats alone, on the leaves
        that are alive when the pass starts.
        """
        tm = getattr(self, "_prop_timer", None)
        rows, specials = subset.inds_main_band_sorter, subset.special_band_inds
        if phase == "in_model":
            # ! The leaves of this pass are fixed here and visited once each: no in-model repeat changes the
            # ! alive set, so the pass is a fixed list of kernels given that set.
            alive = band_sorter.inds[rows]
            rows, specials = rows[alive], specials[alive]
            if len(rows) == 0:
                logger.info(f"{self.name}: no alive leaf for the in-model pass of this band unit.")
                return
            # The RJ pass marked every leaf of the unit as visited; the alive ones get their second visit.
            band_sorter.has_run_rj[rows] = False
        # * Timer counters of the pass: the joint pass keeps the names it had.
        counter_suffix = {"joint": "", "rj": "_rj", "in_model": "_inmodel"}[phase]
        acs = model.analysis_container_arr
        # * One queue per card: a slot only ever holds cells of the walkers whose parent rows sit on its card.
        walker_cards = (
            dict(group_of_walker=np.asarray(acs.split_map), nwalkers=band_sorter.nwalkers)
            if self._cells_on_walker_cards(acs) else {}
        )
        scheduler = BandScheduler(
            specials,
            self.num_band_preload if num_slots is None else num_slots,
            xp=self.xp,
            **walker_cards,
        )
        probe = getattr(self, "_mem_probe", None)
        if probe is not None:
            probe.check_released("inmodel_buffer")
        with _tspan(tm, "buffer_build"):
            buffer_obj = subset.get_buffer(
                acs, scheduler.slot_specials.copy(),
                track_counter=self._track_counter,
                **({} if cell_width is None else {"stft_cell_width": cell_width}),
                **({"slot_devices": np.asarray(acs.gpus)[scheduler.slot_group]} if walker_cards else {}),
            )
        if tm is not None:
            tm.count("cells" + counter_suffix, int(scheduler.n_cells))
        card_record = getattr(self, "_card_record", None)
        if card_record is not None:
            card_record.record_cells(buffer_obj)
            card_record.read_used()
        self._debug_log_band_null(buffer_obj)

        # Pick eligibility lives on the MAIN sorter: only sources inside this
        # unit's subset are candidates (for in-model moves the subset already
        # applied ``inds``; for RJ it includes the freshly-drawn dead ones;
        # the in-model pass keeps the alive ones).
        eligible = self.xp.zeros(band_sorter.num_sources, dtype=bool)
        eligible[rows] = True
        pick = self._pass_picker(phase)

        round_i = 0
        while scheduler.any_active():
            with _tspan(tm, "pick"):
                picked = pick(band_sorter, buffer_obj, scheduler, eligible)
            if picked is None:
                break
            if tm is not None:
                # Batch size per repeat round: on GPU, small batches mean the
                # 100-repeat in-model loop is kernel-launch-overhead-bound.
                tm.count("picked_sources" + counter_suffix, int(len(picked["specials"])))

            #? Why rj_prop before in_model repeats? eryn/ensemble.py does the reverse
            # * A round of a picker that skips rows may only end cells, with no pick to propose at.
            if self.is_rj_prop and phase != "in_model" and len(picked["ids"]):
                # RJ before/after trace of the chosen cell: snapshots
                # bracket the RJ step; figures save only when the cell's RJ
                # proposal was ACCEPTED (buffer changed). Chronologically
                # BEFORE the in-model sequence figures.
                rj_seq = self._debug_rj_select(buffer_obj, picked)
                with _tspan(tm, "rj_step"):
                    self._run_rj_step(
                        model, band_sorter, buffer_obj, band_temps, picked,
                        ll_change_log, prop_counts, acc_counts, round_i, scheduler,
                    )
                self._debug_plot_rj_pair(buffer_obj, rj_seq)

            if phase != "rj":
                with _tspan(tm, "inmodel_repeats"):
                    self._run_in_model_repeats(
                        model, band_sorter, buffer_obj, band_temps, picked,
                        ll_change_log, prop_counts, acc_counts,
                    )

            # A picker that skips rows names the rows each cell used up; one per pick otherwise.
            scheduler.record_picks(picked.get("consumed_specials", picked["specials"]), picked.get("consumed_counts"))
            inds_fill, new_specials = scheduler.advance()
            if len(inds_fill):
                with _tspan(tm, "buffer_build"):
                    subset.get_buffer(
                        model.analysis_container_arr, new_specials,
                        inds_fill=inds_fill, buffer_obj=buffer_obj,
                    )
                if card_record is not None:
                    card_record.record_cells(buffer_obj, inds_fill)
                self._debug_log_band_null(buffer_obj)
            if card_record is not None and round_i == 0:
                # * Before the pool frees the round's blocks, so their peak counts.
                card_record.read_used()
            round_i += 1
            # NOTE (GPU efficiency): freeing the WHOLE CuPy pool every pick
            # round forces cudaFree/cudaMalloc churn for every allocation in
            # the next round. The mempool_free stage time quantifies it.
            with _tspan(tm, "mempool_free"):
                self.mempool.free_all_blocks()
        if tm is not None:
            tm.count("pick_rounds" + counter_suffix, round_i)
        if probe is not None:
            probe.watch("inmodel_buffer", buffer_obj, span_name="buffer_build")

        self._release_stft_comp_groups()

        pass_name = {"joint": "", "rj": " RJ", "in_model": " in-model"}[phase]
        logger.info(
            f"{self.name}: band unit complete after {round_i}{pass_name} pick rounds "
            f"({scheduler.n_cells} cells)."
        )

    def _release_stft_comp_groups(self) -> None:
        """Point the shared STFT comp back at the parent's groups.

        A finished buffer stays reachable through the comp otherwise, so its arrays are still
        allocated while the next buffer is built. The binding is restored rather than cleared
        because ``SubBandBuffer._build_band_ac_list`` reads it to find the parent group.
        """
        parent_acs = getattr(self, "_parent_acs", None)
        if self.gb_stft_comp is not None and parent_acs is not None:
            release_gb_comp_groups(self.gb_stft_comp, parent_acs)

    def _pass_picker(self, phase):
        """The method that picks the rows of a round in a pass of ``phase``: :meth:`_pick_sources` in every pass here.

        A move overrides it when some rows make no proposal at their turn, as the split and merge move does in the RJ
        pass (:meth:`GBSplitMergeCellsMixin._pick_members`).
        """
        return self._pick_sources

    def _pick_sources(self, band_sorter, buffer_obj, scheduler, eligible):
        """One not-yet-visited source per active cell, without replacement.

        Vectorized on ``self.xp``: candidates are gathered through the
        special-index maps, randomly ranked within each cell, and the first
        per cell wins. ``band_sorter.has_run_rj`` marks consumed sources for
        the remainder of this proposal, so every source is visited exactly
        once per pass. With ``RJ_SWEEP_FIRST`` the in-model pass clears the
        marks of its leaves first (:meth:`_run_band_unit_pass`).
        """
        xp = self.xp
        cand = (
            eligible
            & (~band_sorter.has_run_rj)
            & band_sorter.get_subset_bool(
                special_band_inds=scheduler.active_slot_specials
            )
        )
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
        return self._picked_dict(band_sorter, buffer_obj, ids)

    def _picked_dict(self, band_sorter, buffer_obj, ids):
        """The picks of a round as the RJ step and the in-model repeats read them: the rows ``ids``, one per cell, and
        their cell, slot, temperature, walker and band."""
        xp = self.xp
        specials_picked = band_sorter.special_band_inds[ids]
        band_inds = band_sorter.band_inds[ids]
        return {
            "ids": ids,
            "specials": specials_picked,
            "slot_index": buffer_obj.get_index(specials_picked).astype(xp.int32),
            "temp_inds": band_sorter.temp_inds[ids],
            "walker_inds": band_sorter.walker_inds[ids],
            "band_inds": band_inds,
            "N_vals": (
                band_sorter.band_N_vals[band_inds].copy()
                if band_sorter.band_N_vals is not None
                else None
            ),
        }

    def _resolvability_log_terms(self, h_h, walker_inds, normalise=True):
        """ln w - ln Z of sources with squared optimal SNR ``h_h`` in cells of the walkers ``walker_inds`` (xp arrays).

        ln Z is that of the walker's noise at the start of this propose; ``normalise=False`` or the setting
        ``normalise`` off leaves it out (an in-model move, where it cancels).
        """
        xp = self.xp
        settings = self.resolvability.settings
        log_res_terms = log_resolvability(h_h, settings, xp)
        if normalise and settings.normalise:
            log_res_terms = log_res_terms - xp.asarray(self.resolvability.log_z)[walker_inds]
        return log_res_terms

    def _run_rj_step(self, model, band_sorter, buffer_obj, band_temps, picked,
                     ll_change_log, prop_counts, acc_counts, round_i, scheduler):
        """Birth/death proposal for each picked source (vectorized over cells).

        Births (``inds == False``; coordinates pre-drawn from the RJ proposal
        distribution in the BandSorter) score the add delta
        ``<r|h> - 0.5<h|h>``; deaths (``inds == True``) score the removal
        delta ``-<r|h> - 0.5<h|h>`` (see
        :meth:`SubBandBuffer.get_removal_ll`). Detailed-balance factors are
        the pre-computed ±logpdf of the RJ proposal distribution. On accept,
        ``inds`` flips and the cell residual is updated through
        ``fill_template`` with the appropriate sign.

        The prior on the number of sources k of a walker is uniform on
        [0, N], N = nleaves_max. The slot flip alone (one birth proposal per
        dead slot, one death per source) would weigh k by C(N, k), so a birth
        adds ln((k + 1) / (N - k)) and a death ln((N - k + 1) / k), with k the
        walker's count just before the flip. A round holds picks in several
        bands of one walker, so those are decided in turn (random order) with
        k updated after each accepted flip; the likelihood terms stay
        vectorized, since a band's delta does not depend on flips in the other
        bands of the unit.
        """
        xp = self.xp
        ids = picked["ids"]
        slots = picked["slot_index"]
        N_vals = picked["N_vals"]
        alive = band_sorter.inds[ids].copy()   # True -> death proposal
        temp_idx, walker_idx, band_idx = picked["temp_inds"], picked["walker_inds"], picked["band_inds"]

        params = band_sorter.coords[ids].copy()
        params[:] = self.periodic.wrap({"gb": params[:, None, :]}, xp=xp)["gb"][:, 0]

        logp = self.xp.asarray(self.gpu_priors["gb"].logpdf(params))
        prev_logp = self.xp.zeros_like(logp)
        curr_logp = self.xp.zeros_like(logp)
        prev_logp[alive] = logp[alive]
        curr_logp[~alive] = logp[~alive]

        # Births outside this cell's frequency window are unphysical.
        f_hz = params[:, 1] / 1e3
        out_of_band = (
            (f_hz < buffer_obj.frequency_lims[0][slots])
            | (f_hz > buffer_obj.frequency_lims[1][slots])
        )
        curr_logp[(~alive) & out_of_band] = -np.inf

        # Per-band progressive leaf cap (search mode): a birth into a band
        # already holding ``cap[b]`` alive sources is prior-forbidden --
        # a truncation of the prior on the per-band leaf count. The cap is
        # judged on the cold chain (``_update_band_leaf_caps``) but enforced
        # at EVERY temperature so tempering swaps stay within a common prior
        # support. Setting -inf here routes the birth through the existing
        # ``keep`` machinery: it never reaches the likelihood kernel and the
        # bad-accept guard force-rejects it at beta > 0.
        if self._band_leaf_cap is not None:
            num_bands = self.num_bands
            cap_xp = xp.asarray(self._band_leaf_cap)
            flat_all = (
                (band_sorter.temp_inds.astype(xp.int64) * self.nwalkers
                 + band_sorter.walker_inds) * num_bands
                + band_sorter.band_inds
            )
            # Guard empty input: numpy.bincount([]) returns zeros, but
            # CuPy's bincount computes max(x) first and raises on a
            # zero-size array (the zero-leaf search start hits this on GPU).
            _alive_cells = flat_all[band_sorter.inds]
            _nbins = self.ntemps * self.nwalkers * num_bands
            if _alive_cells.shape[0] == 0:
                cell_counts = xp.zeros(_nbins, dtype=xp.int64)
            else:
                cell_counts = xp.bincount(_alive_cells, minlength=_nbins)
            cell_flat = (
                (picked["temp_inds"].astype(xp.int64) * self.nwalkers
                 + picked["walker_inds"]) * num_bands
                + picked["band_inds"]
            )
            over_cap = (
                cell_counts[cell_flat] >= cap_xp[picked["band_inds"]]
            )
            curr_logp[(~alive) & over_cap] = -np.inf

        delta_ll = self.xp.full_like(logp, -1e300)
        d_h = self.xp.zeros_like(logp)
        h_h = self.xp.zeros_like(logp)
        keep = ~self.xp.isinf(curr_logp)

        if bool(keep.any()):
            k_ids = xp.arange(len(ids))[keep]
            birth_k = k_ids[~alive[keep]]
            death_k = k_ids[alive[keep]]

            def _eval(rows, phase_maximize):
                buffer_obj.get_ll(
                    params[rows], slots[rows], slots[rows],
                    N_vals[rows] if N_vals is not None else None,
                    phase_maximize=phase_maximize,
                )
                # use d_h and h_h to determine birth and death logls by trick with 
                # phase -> -phase
                d_h[rows] = buffer_obj.d_h_out.real
                h_h[rows] = buffer_obj.h_h_out.real
                bad_rows = rows[~buffer_obj.kept_out]
                return bad_rows

            oob_rows = xp.zeros(0, dtype=int)
            if self.phase_maximize and len(birth_k):
                # Maximise the birth phase; deaths keep the true phase.
                oob_rows = _eval(birth_k, True)
                if buffer_obj.phase_angle is not None:
                    params[birth_k, 3] = params[birth_k, 3] - buffer_obj.phase_angle
                if len(death_k):
                    oob_rows = xp.concatenate([oob_rows, _eval(death_k, False)])
            else:
                oob_rows = _eval(k_ids, False)

            delta_all = xp.where(alive, -d_h - 0.5 * h_h, d_h - 0.5 * h_h)
            delta_ll[keep] = delta_all[keep]
            delta_ll[oob_rows] = -1e300

            # SNR rejection-sampling clamp on births.
            opt_snr = xp.sqrt(xp.maximum(h_h, 0.0))
            reject = (~alive) & keep & (opt_snr < buffer_obj.opt_snr_rej_samp_limit)
            delta_ll[reject] = -1e300

            self._debug_verify_rj_step(
                buffer_obj, params, alive, slots, N_vals, delta_ll, keep,
                picked, round_i, scheduler,
            )

        # * Resolvability prior: the source prior is pi_0 w / Z, so a birth adds ln w - ln Z to its prior value and a
        # * death takes it away. A birth outside the prior keeps -inf.
        if resolvability_active(self):
            # ! The weight replaces the hard clamp; both on would cut the faint sources twice.
            if buffer_obj.opt_snr_rej_samp_limit > 0.0:
                raise ValueError(f"{self.name}: the resolvability prior and the SNR clamp of the births are both on")
            log_res_terms = self._resolvability_log_terms(h_h, walker_idx)
            curr_logp = xp.where(alive, curr_logp, curr_logp + log_res_terms)
            prev_logp = xp.where(alive, prev_logp + log_res_terms, prev_logp)

        beta = band_temps[picked["band_inds"], picked["temp_inds"]]
        factors = band_sorter.factors[ids]
        lnpdiff = beta * delta_ll + (curr_logp - prev_logp) + factors
        log_u = xp.log(xp.random.rand(*lnpdiff.shape))

        # Coordinates outside the prior can only be accepted at beta == 0;
        # everything else is a bug -> warn and reject.
        bad_mask = (delta_ll <= -1e299) | (curr_logp <= -1e229)

        # * Uniform prior on k: each flip carries C(N, k) / C(N, k +- 1) at the walker's current k, so the
        # * picks of one walker are decided in turn (rank = position within the walker, random order).
        n_slots = band_sorter.nleaves_max
        walker_cell = temp_idx * self.nwalkers + walker_idx
        order = xp.lexsort(xp.stack([xp.random.rand(len(ids)), walker_cell]))
        _, first, group = xp.unique(walker_cell[order], return_index=True, return_inverse=True)
        rank = xp.empty(len(ids), dtype=xp.int64)
        rank[order] = xp.arange(len(ids)) - first[group]
        accept = xp.zeros(len(ids), dtype=bool)
        for position in range(int(rank.max()) + 1):
            rows = xp.flatnonzero(rank == position)
            k_now = self._k_walker[walker_cell[rows]].astype(xp.float64)
            # a birth has N - k >= 1 and a death k >= 1; the clamps only touch the unused branch
            lnpdiff[rows] += xp.where(
                alive[rows],
                xp.log((n_slots - k_now + 1) / xp.maximum(k_now, 1)),
                xp.log((k_now + 1) / xp.maximum(n_slots - k_now, 1)),
            )
            accept[rows] = lnpdiff[rows] >= log_u[rows]
            flips = rows[accept[rows] & ~bad_mask[rows]]
            self._k_walker[walker_cell[flips]] += xp.where(alive[flips], -1, 1)

        bad_accepts = accept & bad_mask
        if bool(xp.any(bad_accepts)):
            if bool(xp.any(beta[bad_accepts] != 0.0)) and not (
                "fstat" in self.name or "refit" in self.name
            ):
                logger.warning(
                    f"{self.name}: accepted an out-of-prior RJ coordinate at beta > 0."
                )
            accept[bad_accepts] = False

        rj_seq = self.debugger.rj_seq
        if rj_seq is not None:
            rj_seq["accepted"] = bool(accept[rj_seq["idx"]])

        t_i, w_i, b_i = picked["temp_inds"], picked["walker_inds"], picked["band_inds"]
        prop_counts[0][t_i, w_i, b_i] += 1

        if getattr(self.debug_settings, "rj_trace", False):
            # Trace every cold-chain DEATH proposal (accepted or not) plus
            # every accepted cold-chain move. The death delta is
            # -<r|h> - 0.5<h|h>: for a well-fit bright source it must sit
            # near -0.5*SNR^2 and essentially never be accepted at beta=1,
            # so a cold-chain leaf loss means either h_h came back ~0 from
            # the kernel (template dropped: band-edge layer gating /
            # sub-band slab window / stale device index arrays) or the
            # accept bookkeeping raced the residual update. d_h/h_h at
            # proposal time distinguish the two -- compare GPU vs CPU runs
            # of the same seed/config.
            for _k in range(len(ids)):
                if t_i[_k] != 0:
                    continue
                _acc = bool(accept[_k])
                if not (_acc or bool(alive[_k])):
                    continue
                logger.warning(
                    "RJTRACE %s t=%d w=%d b=%d slot=%d f0=%.9e mHz N=%s "
                    "d_h=%.6e h_h=%.6e delta=%.6e beta=%.3e lnp=%.6e "
                    "factors=%.4e curr_lp=%.4e prev_lp=%.4e accept=%d",
                    "DEATH" if alive[_k] else "BIRTH",
                    int(t_i[_k]), int(w_i[_k]), int(b_i[_k]), int(slots[_k]),
                    float(params[_k, 1]),
                    str(int(N_vals[_k])) if N_vals is not None else "None",
                    float(d_h[_k]), float(h_h[_k]), float(delta_ll[_k]),
                    float(beta[_k]), float(lnpdiff[_k]), float(factors[_k]),
                    float(curr_logp[_k]), float(prev_logp[_k]), int(_acc),
                )

        if bool(accept.any()):
            acc_ids = ids[accept]
            band_sorter.inds[acc_ids] = ~band_sorter.inds[acc_ids]

            # a born source has no Fisher matrix yet and a dead one loses its own
            rows = getattr(self, "_held_fim_rows", None)
            if rows is not None:
                row_ids = asnumpy(acc_ids)
                rows["fim_valid"][row_ids] = False
                rows["fim_age"][row_ids] = 0

            # Phase-maximised births carry the rotated phi0 forward.
            band_sorter.coords[acc_ids] = self.periodic.wrap(
                {"gb": params[accept][:, None, :]}, xp=xp
            )["gb"][:, 0]

            ll_change_log[t_i[accept], w_i[accept], b_i[accept]] += delta_ll[accept]
            acc_counts[0][t_i[accept], w_i[accept], b_i[accept]] += 1

            birth_acc = accept & (~alive)
            death_acc = accept & alive
            if bool(birth_acc.any()):
                buffer_obj.add_sources_to_band_buffer(
                    band_sorter.coords[ids[birth_acc]],
                    slots[birth_acc],
                    N_vals[birth_acc] if N_vals is not None else None,
                )
            if bool(death_acc.any()):
                buffer_obj.remove_sources_from_band_buffer(
                    band_sorter.coords[ids[death_acc]],
                    slots[death_acc],
                    N_vals[death_acc] if N_vals is not None else None,
                )

    def _prior_box(self, coords, cell_f0_lims):
        """Uniform prior box (lower, upper) of every source, sampling basis, each (n_src, ndim).

        A one-column prior gives its ``minimum`` and ``maximum``. A joint (f0, fdot) prior gives f0
        its ``f0_min`` and ``f0_max`` and fdot its bounds at each source's f0 (``get_fdot_bounds``,
        as in LAT's ``MojitoF0mHzFdotPrior`` and erebor-priors' ``F0FdotPrior``). f0 is narrowed to
        the cell's frequency range, which the in-model gate enforces: ``cell_f0_lims`` holds the
        physical limits per source, mapped into the sampling basis through the transform container.
        Periodic columns span their period, [0, period), the range the periodic container wraps
        into.
        """
        xp = self.xp
        coords = xp.asarray(coords)
        n_src, ndim = coords.shape
        lower = xp.full((n_src, ndim), xp.nan)
        upper = xp.full((n_src, ndim), xp.nan)
        prior_entries = getattr(self.gpu_priors["gb"], "priors", None)
        if not isinstance(prior_entries, list):
            raise TypeError(
                "the prior box needs a ProbDistContainer, whose priors are "
                "[columns, distribution] pairs"
            )
        for columns, dist in prior_entries:
            columns = [int(column) for column in np.asarray(columns).reshape(-1)]
            if len(columns) == 1 and hasattr(dist, "minimum") and hasattr(dist, "maximum"):
                minimum, maximum = float(dist.minimum), float(dist.maximum)
                if not (np.isfinite(minimum) and np.isfinite(maximum) and maximum > minimum):
                    raise ValueError(
                        f"the prior of column {columns[0]} ({type(dist).__name__}) has the range "
                        f"[{minimum}, {maximum}]; the prior box needs finite bounds")
                lower[:, columns[0]], upper[:, columns[0]] = minimum, maximum
            elif len(columns) == 2 and hasattr(dist, "get_fdot_bounds"):
                # * joint (f0, fdot) prior: f0 uniform, fdot uniform between f0-dependent bounds
                f0_column, fdot_column = columns
                lower[:, f0_column], upper[:, f0_column] = float(dist.f0_min), float(dist.f0_max)
                fdot_low, fdot_high = dist.get_fdot_bounds(coords[:, f0_column])
                lower[:, fdot_column] = xp.asarray(fdot_low)
                upper[:, fdot_column] = xp.asarray(fdot_high)
            else:
                raise TypeError(
                    f"the prior box cannot read {type(dist).__name__} over columns {columns}: "
                    "it needs a one-column prior with minimum and maximum, or a joint (f0, fdot) "
                    "prior with f0_min, f0_max and get_fdot_bounds(f0)")

        # * f0: the cell's physical limits mapped through the local slope of the transform
        input_basis = list(getattr(self.transform_fn, "input_basis", []))
        if "f0" not in input_basis:
            raise ValueError("the prior box needs a sampling column named 'f0' for the cell limits")
        f0_column = input_basis.index("f0")
        f0_output = int(np.asarray(self.parameter_transforms.fill_dict["test_inds"])[f0_column])
        step = JACOBIAN_STEP_RELATIVE * xp.maximum(
            xp.abs(coords[:, f0_column]), JACOBIAN_STEP_FLOOR
        )
        shifted_up, shifted_down = coords.copy(), coords.copy()
        shifted_up[:, f0_column] += step
        shifted_down[:, f0_column] -= step
        f0_here = self.transform_fn.both_transforms(coords, xp=xp)[:, f0_output]
        f0_up = self.transform_fn.both_transforms(shifted_up, xp=xp)[:, f0_output]
        f0_down = self.transform_fn.both_transforms(shifted_down, xp=xp)[:, f0_output]
        slope = (f0_up - f0_down) / (2.0 * step)
        cell_low = coords[:, f0_column] + (xp.asarray(cell_f0_lims[0]) - f0_here) / slope
        cell_high = coords[:, f0_column] + (xp.asarray(cell_f0_lims[1]) - f0_here) / slope
        lower[:, f0_column] = xp.maximum(lower[:, f0_column], xp.minimum(cell_low, cell_high))
        upper[:, f0_column] = xp.minimum(upper[:, f0_column], xp.maximum(cell_low, cell_high))

        periodic = getattr(self, "periodic", None)
        if periodic is not None and "gb" in periodic.inds_periodic:
            for column, period in zip(periodic.inds_periodic["gb"], periodic.periods["gb"]):
                lower[:, int(column)] = 0.0
                upper[:, int(column)] = float(period)
        return lower, upper

    def _sampling_jacobian(self, coords, lower, upper):
        """Diagonal Jacobian d phys_i / d x_i of the transform container, and where it is taken.

        Central differences with steps h = 1e-6 max(|x|, 1e-3). Within 2h of a prior edge the step
        could leave the domain of arccos or arcsin (cos iota and sin delta reach +-1 in doubles),
        so each column is clipped into [lower + 2h, upper - 2h] where the box is wider than 4h;
        periodic columns are not clipped. The Fisher matrix is evaluated at the same point: a
        Fisher matrix at the edge and a Jacobian 2h inside it would not belong together, since
        dh/diota vanishes at iota = 0 while diota/dcos(iota) diverges there.

        Returns ``(jacobian, point, clipped)``, clipped (n_src,) bool.
        """
        xp = self.xp
        coords = xp.asarray(coords)
        n_src, ndim = coords.shape
        test_inds = np.asarray(self.parameter_transforms.fill_dict["test_inds"])
        steps = JACOBIAN_STEP_RELATIVE * xp.maximum(xp.abs(coords), JACOBIAN_STEP_FLOOR)
        inner_low, inner_high = lower + 2.0 * steps, upper - 2.0 * steps
        clip_columns = inner_low < inner_high
        periodic = getattr(self, "periodic", None)
        if periodic is not None and "gb" in periodic.inds_periodic:
            clip_columns[:, xp.asarray(periodic.inds_periodic["gb"])] = False
        point = xp.where(clip_columns, xp.clip(coords, inner_low, inner_high), coords)
        clipped = xp.any(point != coords, axis=1)

        steps = JACOBIAN_STEP_RELATIVE * xp.maximum(xp.abs(point), JACOBIAN_STEP_FLOOR)
        jacobian = xp.zeros((n_src, ndim))
        for column in range(ndim):
            shifted_up, shifted_down = point.copy(), point.copy()
            shifted_up[:, column] += steps[:, column]
            shifted_down[:, column] -= steps[:, column]
            output = int(test_inds[column])
            phys_up = self.transform_fn.both_transforms(shifted_up, xp=xp)[:, output]
            phys_down = self.transform_fn.both_transforms(shifted_down, xp=xp)[:, output]
            jacobian[:, column] = (phys_up - phys_down) / (2.0 * steps[:, column])
        return jacobian, point, clipped

    def _information_matrix_phys(self, model, params_phys, walker_inds):
        """Fisher matrix (n_src, ndim, ndim) in the physical basis from the domain's computation.

        FD -> GBFDComputations, WDM -> GBWDMComputations, STFT -> STFTGBComputations, against the
        parent inverse-covariance rows keyed by walker. The parent container is sharded across GPUs
        on a multi-GPU run while every information_matrix is single-shard, so
        route_information_matrix partitions the sources by the shard of their walker.
        """
        xp = self.xp
        side_bins = {}  # * only the STFT comp takes side bins
        if isinstance(self._basis_settings, STFTSettings):
            info_comp = self.gb_stft_comp
            # ! Never more side bins than the likelihood's.
            side_bins = {"n_side_bins": min(FISHER_N_SIDE_BINS, int(info_comp.n_side_bins))}
        elif isinstance(self._basis_settings, FDSettings):
            info_comp = self.gb_fd_comp
        else:
            info_comp = self.gb_wdm_comp
        test_inds = np.asarray(self.parameter_transforms.fill_dict["test_inds"])
        return _RoutedBandEngine.route_information_matrix(
            info_comp, model.analysis_container_arr, params_phys,
            inds=test_inds, noise_index=xp.asarray(walker_inds).astype(xp.int32), **side_bins,
        )

    def _compute_fisher_sampling(self, model, band_sorter, ids, cell_f0_lims):
        """Fisher matrix in the sampling basis and the prior widths for the sources ``ids``.

        F is the Fisher matrix of the domain's computation object at the point of
        _sampling_jacobian, mapped to the sampling basis with that Jacobian. The widths are those of
        each source's prior box (_prior_box, with the cell limits ``cell_f0_lims``). Both are
        independent of the cell's temperature, so a held pair can be turned into a factor at any
        beta with fisher_proposal_factor.

        Returns ``(info_sampling, prior_widths, clipped)``: (n_src, ndim, ndim), (n_src, ndim) and
        (n_src,) bool for sources evaluated at a clipped point.
        """
        xp = self.xp
        coords = band_sorter.coords[ids]
        n_src = coords.shape[0]
        timer = getattr(self, "_prop_timer", None)
        if timer is not None:
            timer.count("fisher_sources", int(n_src))

        with _tspan(timer, "fisher_jacobian"):
            lower, upper = self._prior_box(coords, cell_f0_lims)
            jacobian, point, clipped = self._sampling_jacobian(coords, lower, upper)
        with _tspan(timer, "fisher_matrix"):
            info_phys = asnumpy(self._information_matrix_phys(
                model,
                self.transform_fn.both_transforms(point, xp=xp),
                band_sorter.walker_inds[ids],
            ))
        with _tspan(timer, "fisher_mempool"):
            self._free_device_pools(collect=False)
        info_sampling = xp.asarray(info_phys) * jacobian[:, :, None] * jacobian[:, None, :]
        return info_sampling, upper - lower, clipped

    def _ensure_fim_store(self, branch):
        """The held Fisher matrices of the gb ``branch``, created empty when missing.

        Four host arrays over the leaf slots (ntemps, nwalkers, nleaves_max) in the branch
        supplemental: the matrix in the sampling basis (..., ndim, ndim), the prior widths
        (..., ndim), the blocks served and a flag for a held matrix. The HDF5 backends do not save
        branch supplementals, so after a restart the store starts empty and every source gets a
        matrix at its next block. A supplemental with other keys gets the four keys added.
        """
        ntemps, nwalkers, nleaves_max, ndim = branch.shape
        base_shape = (ntemps, nwalkers, nleaves_max)
        supplemental = branch.branch_supplemental
        if supplemental is not None and all(key in supplemental for key in _FIM_STORE_KEYS):
            return supplemental
        empty = {
            "fim_matrix": np.zeros(base_shape + (ndim, ndim)),
            "fim_widths": np.zeros(base_shape + (ndim,)),
            "fim_age": np.zeros(base_shape, dtype=np.int64),
            "fim_valid": np.zeros(base_shape, dtype=bool),
        }
        if supplemental is None:
            branch.branch_supplemental = BranchSupplemental(empty, base_shape=base_shape)
        else:
            supplemental.add_objects(
                {key: value for key, value in empty.items() if key not in supplemental}
            )
        return branch.branch_supplemental

    def _load_fim_rows(self, branch, band_sorter):
        """Held Fisher matrices of the sorter rows, copied from the rows' slots at the start.

        Accepted tempering swaps exchange the (temperature, walker) labels of the rows, so the
        per-row copy follows them; _write_back_state puts the rows back at their new slots.
        """
        store = self._ensure_fim_store(branch)
        start_slots = (
            band_sorter.orig_temp_inds, band_sorter.orig_walker_inds, band_sorter.orig_leaf_inds
        )
        slots = tuple(asnumpy(index) for index in start_slots)
        rows = {key: store.holder[key][slots] for key in _FIM_STORE_KEYS}
        # a dead slot holds no matrix, so a birth always starts without one
        rows["fim_valid"] &= asnumpy(band_sorter.inds)
        return rows

    def _compute_proposal_cholesky(self, model, band_sorter, ids, beta, cell_f0_lims):
        """Factor of the proposal covariance (beta F + P)^-1 for the sources ``ids`` (sorter rows).

        Each source holds its Fisher matrix in the sampling basis and its prior widths for
        ``num_stationary_fim_steps`` blocks: a source without a held pair, or whose pair has served
        that many blocks, gets a new pair from _compute_fisher_sampling at its current position.
        The factor is rebuilt every block from the held pair with the cell's current ``beta``, so a
        source that changed temperature keeps its matrix and takes the new beta. Between refreshes
        the factor does not depend on the current position, so the proposal is symmetric.
        """
        xp = self.xp
        rows = self._held_fim_rows
        if rows is None:
            raise RuntimeError("the held Fisher matrices are loaded by propose (_load_fim_rows)")
        row_ids = asnumpy(ids)
        due = ~rows["fim_valid"][row_ids] | (
            rows["fim_age"][row_ids] >= self.num_stationary_fim_steps
        )
        clipped_count = 0
        if due.any():
            due_device = xp.asarray(due)
            info_sampling, prior_widths, clipped = self._compute_fisher_sampling(
                model, band_sorter, ids[due_device],
                (cell_f0_lims[0][due_device], cell_f0_lims[1][due_device]),
            )
            due_rows = row_ids[due]
            rows["fim_matrix"][due_rows] = asnumpy(info_sampling)
            rows["fim_widths"][due_rows] = asnumpy(prior_widths)
            rows["fim_age"][due_rows] = 0
            rows["fim_valid"][due_rows] = True
            clipped_count = int(clipped.sum())
        timer = getattr(self, "_prop_timer", None)
        with _tspan(timer, "fisher_eigh"):
            chol, diagnostics = fisher_proposal_factor(
                xp.asarray(rows["fim_matrix"][row_ids]), xp.asarray(rows["fim_widths"][row_ids]),
                beta, xp=xp,
            )
        rows["fim_age"][row_ids] += 1

        debugging = getattr(getattr(self, "debug_settings", None), "enabled", False)
        if debugging and logger.isEnabledFor(logging.DEBUG):
            n_src = len(row_ids)
            condition = diagnostics["condition"]
            largest = (
                float(xp.max(xp.where(xp.isfinite(condition), condition, 0.0)))
                if n_src else float("nan")
            )
            logger.debug(
                "%s: Fisher factor of %d sources (%d new matrices, %d at a clipped point): %d with "
                "a prior-dominated direction, largest condition number of C %.3e, %d given the "
                "prior factor.",
                self.name, n_src, int(due.sum()), clipped_count,
                int(diagnostics["prior_dominated"].sum()), largest,
                int(diagnostics["fallback"].sum()),
            )
        return chol

    def in_model_proposal(self, coords, chol, band_sorter, source_ids, model):
        """Default in-model proposal: group-stretch / info-matrix mix.

        Overridable hook: subclasses provide other proposal components with
        the same ``(new_coords, factors)`` contract (``factors`` are the
        detailed-balance log-factors, zero for symmetric proposals).

        Group stretch is only allowed once the move has completed at least
        one full pass (``self.time >= 1``) and the cold-chain friend table
        exists; it is then drawn with probability ``stretch_probability``
        per repeat round (the info-matrix Cholesky jump otherwise).

        Inside a walker-parity half of :meth:`_run_in_model_halves` the friend
        comes from the other parity's tables (``self._friend_tables``) at the
        source's current f0, and the factor is -inf where the friend lies
        outside the window placed at the proposed f0 (the reverse check), so
        the forward and the reverse move draw it with the same probability.
        """
        xp = self.xp
        friend_tables = getattr(self, "_friend_tables", None)
        friend_index, friend_ready = None, False
        if friend_tables is not None:
            friend_block = self._friend_block
            if friend_block is None:
                # The tables and the block's temperatures are fixed within a block, so its table indices are found once.
                index = friend_tables.table_index(band_sorter.temp_inds[source_ids])
                friend_block = self._friend_block = (index, bool((index >= 0).all()))
            friend_index, friend_ready = friend_block
        use_stretch = (
            self.stretch_probability > 0.0
            and self.time >= 1
            and (
                friend_ready if friend_tables is not None
                else getattr(band_sorter, "friend_start_inds", None) is not None
            )
            and bool(np.random.rand() < self.stretch_probability)
        )

        if use_stretch and friend_tables is not None:
            deviation = xp.random.randint(0, friend_tables.window, size=len(source_ids))
            ranks, self._friends_for_stretch = friend_tables.draw(friend_index, coords[:, 1], deviation)
            q, factors = self.get_proposal(
                {"gb": coords[None, :, None, :]},
                model.random,
                s_inds_all={"gb": xp.ones((1, coords.shape[0], 1), dtype=bool)},
            )
            new_coords = q["gb"][0, :, 0, :]
            outside = ~friend_tables.in_window(friend_index, ranks, new_coords[:, 1])
            factors = xp.where(outside, -xp.inf, factors.reshape(-1))
        elif use_stretch:
            # Friends drawn per source; Eryn's GroupStretchMove supplies the
            # stretch math + (ndim-1)*log(zz) factors through find_friends.
            self._friends_for_stretch = band_sorter.draw_friends(source_ids)
            q, factors = self.get_proposal(
                {"gb": coords[None, :, None, :]},
                model.random,
                s_inds_all={"gb": xp.ones((1, coords.shape[0], 1), dtype=bool)},
            )
            new_coords = q["gb"][0, :, 0, :]
            factors = factors.reshape(-1)
        else:
            scale_inds = self._jump_scale_cdf.searchsorted(
                xp.random.random_sample(coords.shape[0]), side="right"
            )
            self._last_jump_scale_inds = scale_inds
            _rand = xp.random.randn(*coords.shape)
            dx = xp.einsum("...ij,...j->...i", chol, _rand)
            new_coords = coords + self.jump_scales[scale_inds][:, None] * dx
            factors = xp.zeros(coords.shape[0])   # symmetric draw

        return new_coords, factors

    def _sighet_drift_metrics(self, curr, ref_track):
        """Per-source drift vs the heterodyne expansion point, PHYSICAL basis.

        Returns ``(drift, damp)``: accumulated carrier-phase drift
        ``2*pi*|df0|*Tobs + pi*|dfdot|*Tobs**2`` (rad) and the amplitude
        ratio ``|ln(A/A_ref)|``. Computed by transforming BOTH coordinate
        sets to physical parameters, so it is branch-agnostic: reduced
        sampling bases get exactly-zero contributions from the fixed
        parameters. Reading sampling columns directly (the old form) would
        silently misread a reduced basis whose column 1 is not f0.

        Callers must be inside a ``sighet_active`` branch -- ``Tobs``
        exists only on the time-domain / WDM settings, and sig-het is only
        ever active on the WDM arm (see :meth:`_run_in_model_repeats`).
        """
        xp = self.xp
        pc = self.transform_fn.both_transforms(curr, xp=xp)
        pr = self.transform_fn.both_transforms(ref_track, xp=xp)
        Tobs = float(self._basis_settings.Tobs)
        drift = (2.0 * np.pi * xp.abs(pc[:, 1] - pr[:, 1]) * Tobs
                 + np.pi * xp.abs(pc[:, 2] - pr[:, 2]) * Tobs**2)
        damp = xp.abs(xp.log(xp.abs(pc[:, 0]) / xp.abs(pr[:, 0])))
        return drift, damp

    def _sighet_trust_dlna_vec(self, buffer_obj, num_sources):
        """Per-source amplitude gate ``clip(C/snr_ref, dlna_min, dlna_cap)``.

        Reads the reference template power ``h_h_out`` stashed on the
        buffer by the most recent ``get_ll``/``get_add_ll`` call (for example the
        block's ``ll_ref`` evaluation, or a refresh re-basing call for
        the refreshed subset). ``C = 0`` returns the uniform cap."""
        xp = self.xp
        trust_snr_c = self.sighet_settings.trust_snr_c
        trust_dlna = self.sighet_settings.trust_dlna
        trust_dlna_min = self.sighet_settings.trust_dlna_min

        if trust_snr_c <= 0.0:
            return xp.full(num_sources, trust_dlna)
        power_template = xp.asarray(buffer_obj.h_h_out).real
        snr_ref = xp.sqrt(xp.clip(power_template, 0.0, None))
        return xp.clip(
            trust_snr_c / xp.maximum(snr_ref, 1e-30),
            trust_dlna_min,
            trust_dlna,
        )

    def _sighet_anchor_phys(self, ref_track):
        """Anchor-side physical quantities for the trust-region gate.

        Returns ``(|A|, f0, fdot)`` of the heterodyne expansion points so
        the per-repeat gate only transforms the CANDIDATES (the anchor side
        is fixed for the block, modulo mid-block refresh)."""
        xp = self.xp
        pr = self.transform_fn.both_transforms(ref_track, xp=xp)
        return xp.abs(pr[:, 0]), pr[:, 1].copy(), pr[:, 2].copy()

    def _run_in_model_halves(self, model, band_sorter, buffer_obj, band_temps,
                             picked, ll_change_log, prop_counts, acc_counts):
        """In-model repeats of the exact group stretch: the even walkers' sources first, then the odd walkers'.

        Before each half the friend tables are built from the live rows of the other parity as they are then, so no
        friend moves while a half runs. The window holds ``nfriends // 2`` ranks, the copies of a source in one parity
        when ``nfriends`` is the walker count, as the recipe sets it.
        """
        periodic = getattr(self, "periodic", None)
        # ! The reverse check reads the proposed f0 before the repeat loop wraps the periodic columns.
        if periodic is not None and 1 in [int(column) for column in periodic.inds_periodic.get("gb", [])]:
            raise ValueError("the exact stretch needs a non-periodic f0 in sampling column 1")
        n_picked = len(picked["ids"])
        parity = picked["walker_inds"] % 2
        try:
            for half in (0, 1):
                members = parity == half
                if not bool(members.any()):
                    continue
                subset = {
                    key: value[members] if getattr(value, "ndim", 0) >= 1 and value.shape[0] == n_picked else value
                    for key, value in picked.items()
                }
                with _tspan(getattr(self, "_prop_timer", None), "friend_tables"):
                    self._friend_tables = FriendTables(
                        band_sorter.coords, band_sorter.inds, band_sorter.temp_inds, band_sorter.walker_inds,
                        1 - half, self.ntemps, self.nfriends // 2, self.xp,
                    )
                self._friend_block = None
                self._run_in_model_repeats(model, band_sorter, buffer_obj, band_temps, subset,
                                           ll_change_log, prop_counts, acc_counts)
        finally:
            self._friend_tables = None

    def _run_in_model_repeats(self, model, band_sorter, buffer_obj, band_temps,
                              picked, ll_change_log, prop_counts, acc_counts):
        """``num_repeat_proposals`` in-model rounds on the picked live sources.

        The picked source is first taken OUT of its cell residual, so every
        repeat scores through a plain ``get_add_ll`` against the
        source-free residual (the buffer is not touched between repeats --
        only the tracked coordinates and counters move). After the repeats,
        the final coordinates are written back into the residual and into
        the BandSorter.

        At ``stretch_probability > 0`` the block runs once per walker parity
        (:meth:`_run_in_model_halves`), each half through this method.
        """
        if self.stretch_probability > 0.0 and getattr(self, "_friend_tables", None) is None:
            self._run_in_model_halves(model, band_sorter, buffer_obj, band_temps, picked,
                                      ll_change_log, prop_counts, acc_counts)
            return
        xp = self.xp
        # Read ``inds`` from the MAIN sorter AFTER the RJ step: _run_rj_step
        # flips band_sorter.inds on accepted births/deaths, so this mask
        # includes freshly-born sources (they get the repeat block) and drops
        # freshly-killed ones (their template is already out of the residual).
        alive = band_sorter.inds[picked["ids"]]
        if not bool(alive.any()):
            return

        ids = picked["ids"][alive]
        slots = picked["slot_index"][alive]
        N_vals = picked["N_vals"][alive] if picked["N_vals"] is not None else None
        t_i = picked["temp_inds"][alive]
        w_i = picked["walker_inds"][alive]
        b_i = picked["band_inds"][alive]
        beta = band_temps[b_i, t_i]

        curr = band_sorter.coords[ids].copy()
        curr[:] = self.periodic.wrap({"gb": curr[:, None, :]}, xp=xp)["gb"][:, 0]

        # Debug 3x3 sequence figures (channels x template/data/residual) at
        # the four buffer moments of this repeat block, for the chosen
        # (walker, band) cell only, once per sampler step.
        seq = self._debug_seq_select(
            buffer_obj, band_sorter, ids, t_i, w_i, b_i, slots, curr)
        if seq is not None:
            seq["snaps"]["before_removal"] = self._debug_slab_snapshot(
                buffer_obj, seq["slot"])
            # Cell TOTAL DATA (constant across the block): residual +
            # sum of ALL modeled templates of the cell. The figures show
            # total template = data_const - residual, so removing the one
            # picked source appears as +1 signal in the residual and a
            # small dent in the total template.
            _t_tot = self._debug_cell_total_template(
                buffer_obj, band_sorter, seq)
            seq["t_tot"] = _t_tot
            seq["data_const"] = (
                None if _t_tot is None
                else seq["snaps"]["before_removal"] + _t_tot
            )
            # TRUE data guard: prefer the injection-data slab (minus
            # non-GB models) over the residual+templates reconstruction --
            # the two coincide unless GB sources are modeled OUTSIDE the
            # traced band (the reconstruction cannot undo those
            # subtractions; the snapshot slice can).
            _true = self._debug_walker_true_data(
                model.analysis_container_arr, seq["walker"], buffer_obj, seq["slot"])
            if _true is not None:
                seq["data_const"] = _true

        # Take the source out of the cell residual for the whole repeat block.
        with _tspan(getattr(self, "_prop_timer", None), "inmodel_resid"):
            buffer_obj.remove_sources_from_band_buffer(curr, slots, N_vals)

        if seq is not None:
            seq["snaps"]["after_removal"] = self._debug_slab_snapshot(
                buffer_obj, seq["slot"])

        with _tspan(getattr(self, "_prop_timer", None), "inmodel_fisher"):
            # * the cell's beta and f0 range enter the proposal factor
            chol = self._compute_proposal_cholesky(
                model, band_sorter, ids, beta,
                (buffer_obj.frequency_lims[0][slots], buffer_obj.frequency_lims[1][slots]),
            )
        # Per-source likelihood setup for the repeat block (same stage as
        # the proposal cholesky / friend table). Chunked-het / FD engines
        # no-op; a sig-het computation builds its heterodyne reference
        # against the source-free residual HERE and holds it CONSTANT for
        # the whole repeat block, so ll_ref below and every repeat's
        # get_add_ll score through the same likelihood.
        sighet_active = bool(
            buffer_obj.setup_in_model_likelihood(curr, slots, N_vals)
        )
        # Drift-refresh anchor: the sampling-basis coords each source's
        # sig-het reference was built at (see the refresh block below).
        ref_track = curr.copy() if sighet_active else None

        # Trust-region setup (runs only when sighet is active). Bounds the
        # candidate displacement |dlnA| and carrier-phase drift against the
        # block anchor where the reference was linearized.
        anchor_phys = None
        trust_dlna = None
        if sighet_active:
            anchor_phys = self._sighet_anchor_phys(curr)
            trust_dlna = self._sighet_trust_dlna_vec(buffer_obj, len(ids))
            trust_Tobs = (
                getattr(self._basis_settings, "Tobs", None)
                or getattr(self._basis_settings, "T", None)
                or getattr(self.gb_wdm_comp, "T_full", 0.0)
            )

        # Baseline ll: evaluate the proposed source(s) against the residual
        # from which they were just removed.
        ll_ref = buffer_obj.get_add_ll(curr, slots, slots, N_vals)
        curr_prior = self.xp.asarray(self.gpu_priors["gb"].logpdf(curr))
        # * Resolvability prior: ln w rides with each source's prior value (ln Z cancels in an in-model move).
        res_prior_on = resolvability_active(self)
        if res_prior_on:
            curr_prior = curr_prior + self._resolvability_log_terms(buffer_obj.h_h_out.real, None, normalise=False)

        # Exact-ll anchor cross-check: when GB_SIGHET_ANCHOR_CHECK=1,
        # evaluate the reference point under the exact likelihood to measure
        # the expansion error right at the linearization anchor (where it
        # should be near 0).
        if sighet_active and self.sighet_settings.anchor_check:
            _ll_ex0 = buffer_obj.get_add_ll(curr, slots, slots, N_vals)
            buffer_obj.setup_in_model_likelihood(curr, slots, N_vals)
            _e0 = self.xp.abs(ll_ref - _ll_ex0)
            _i0 = int(self.xp.argmax(_e0))
            _f0_0 = float(asnumpy(
                self.transform_fn.both_transforms(
                    curr[_i0:_i0 + 1], xp=self.xp)[0, 1]))
            logger.info(
                f"{self.name}: sig-het ANCHOR check ({len(ids)} sources): "
                f"|dll@anchor| max={float(_e0.max()):.3e} "
                f"median={float(self.xp.median(_e0)):.3e}; worst: "
                f"temp={int(t_i[_i0])} walker={int(w_i[_i0])} "
                f"band={int(b_i[_i0])} f0={_f0_0:.6e} Hz "
                f"ll_het={float(ll_ref[_i0]):.3e} "
                f"ll_exact={float(_ll_ex0[_i0]):.3e}"
            )

        if isinstance(self._basis_settings, FDSettings) and N_vals is not None:
            n4 = (N_vals / 4).astype(int)
            lo_bin = (buffer_obj.frequency_lims[0][slots] / self.df).astype(int)
            hi_bin = (buffer_obj.frequency_lims[1][slots] / self.df).astype(int)

        map_cpu = (asnumpy(t_i), asnumpy(w_i), asnumpy(b_i))
        out_of_prior_accepts = self.xp.zeros((), dtype=self.xp.int64)

        for move_i in range(self.num_repeat_proposals):
            # * a Fisher jump records its scale indices here; a stretch jump leaves None
            self._last_jump_scale_inds = None
            new, factors = self.in_model_proposal(curr, chol, band_sorter, ids, model)
            new[:] = self.periodic.wrap({"gb": new[:, None, :]}, xp=xp)["gb"][:, 0]

            new_logp = self.xp.asarray(self.gpu_priors["gb"].logpdf(new))
            if isinstance(self._basis_settings, FDSettings) and N_vals is not None:
                # In-model steps stay within +- N/4 bins of the current source
                # and inside the band window (widened by N/4).
                new_bin = self.xp.abs(new[:, 1] / 1e3 / self.df).astype(int)
                outside_window = (
                    ((self.xp.abs(new[:, 1] / 1e3 - curr[:, 1] / 1e3) / self.df).astype(int) > n4)
                    | (new_bin < lo_bin - n4)
                    | (new_bin > hi_bin + n4)
                )
                new_logp = self.xp.where(outside_window, -np.inf, new_logp)
            else:
                # Non-FD domains (STFT / WDM) do not use N_vals windowing:
                # bound candidates directly by the cell frequency limits.
                new_f_hz = new[:, 1] / 1e3
                outside_cell = (
                    (new_f_hz < buffer_obj.frequency_lims[0][slots])
                    | (new_f_hz > buffer_obj.frequency_lims[1][slots])
                )
                new_logp = self.xp.where(outside_cell, -np.inf, new_logp)

            # Sig-het TRUST REGION: reject candidates outside the
            # expansion's validity region around the block anchor
            # (physical |dlnA| / carrier-phase gates; see the ctor
            # comment for thresholds + MH-validity). Gated rows drop out
            # of ``keep`` below, so they also skip the ll kernel.
            if anchor_phys is not None:
                _pc = self.transform_fn.both_transforms(new, xp=self.xp)
                _damp_n = self.xp.abs(self.xp.log(
                    self.xp.abs(_pc[:, 0]) / anchor_phys[0]))
                _drift_n = (
                    2.0 * np.pi * self.xp.abs(_pc[:, 1] - anchor_phys[1])
                    * trust_Tobs
                    + np.pi * self.xp.abs(_pc[:, 2] - anchor_phys[2])
                    * trust_Tobs**2
                )
                new_logp[
                    (_damp_n > trust_dlna)
                    | (_drift_n > self.sighet_settings.trust_dphase)
                ] = -np.inf

            keep = ~self.xp.isinf(new_logp) & self.xp.isfinite(factors)
            keep_rows = self.xp.flatnonzero(keep)
            new_ll = self.xp.full(len(ids), -1e300)
            if keep_rows.size:
                with _tspan(getattr(self, "_prop_timer", None), "inmodel_add_ll"):
                    new_ll[keep_rows] = buffer_obj.get_add_ll(
                        new[keep_rows], slots[keep_rows], slots[keep_rows],
                        N_vals[keep_rows] if N_vals is not None else None,
                        phase_maximize=self.phase_maximize,
                    )
                if res_prior_on:
                    new_logp[keep_rows] += self._resolvability_log_terms(
                        buffer_obj.h_h_out.real, None, normalise=False)
                if self.phase_maximize and buffer_obj.phase_angle is not None:
                    new[keep_rows, 3] = new[keep_rows, 3] - buffer_obj.phase_angle
                    new[keep_rows] = self.periodic.wrap(
                        {"gb": new[keep_rows][:, None, :]}, xp=xp
                    )["gb"][:, 0]

            delta_ll = new_ll - ll_ref
            lnpdiff = beta * delta_ll + (new_logp - curr_prior) + factors
            accept = lnpdiff >= self.xp.log(self.xp.random.rand(*lnpdiff.shape))

            bad_mask = (new_ll <= -1e299) | (new_logp <= -1e229)
            out_of_prior_accepts += self.xp.count_nonzero(accept & bad_mask & (beta != 0.0))
            accept &= ~bad_mask

            prop_counts[1][t_i, w_i, b_i] += 1
            curr[:] = self.xp.where(accept[:, None], new, curr)
            ll_ref[:] = self.xp.where(accept, new_ll, ll_ref)
            curr_prior[:] = self.xp.where(accept, new_logp, curr_prior)
            ll_change_log[t_i, w_i, b_i] += self.xp.where(accept, delta_ll, 0.0)
            acc_counts[1][t_i, w_i, b_i] += accept

            # * To log Fisher jumps proposed and accepted per (scale, temperature)
            scale_inds = getattr(self, "_last_jump_scale_inds", None)
            scale_counts = getattr(self, "_jump_scale_counts", None)
            if scale_inds is not None and scale_counts is not None:
                xp.add.at(scale_counts[0], (scale_inds, t_i), 1)
                xp.add.at(scale_counts[1], (scale_inds, t_i), accept.astype(scale_counts.dtype))

            self._debug_verify_in_model(
                buffer_obj, curr, new, slots, N_vals, delta_ll, keep, map_cpu, move_i,
            )

            # Sig-het drift refresh: every ``sighet_refresh_every``
            # repeats, re-anchor the references of the sources that
            # walked too far from their expansion point. The test is
            # pure parameter arithmetic (no kernel call): accumulated
            # carrier-phase drift 2*pi*|df0|*Tobs + pi*|dfdot|*Tobs^2
            # plus an amplitude-ratio guard. Refreshed sources get their
            # reference PATCHED in place (only those coefficient blocks
            # rebuild) and their ll_ref re-based against the new
            # reference so the MH deltas never mix references.
            if (
                sighet_active
                and self.sighet_settings.refresh_every > 0
                and (move_i + 1) % self.sighet_settings.refresh_every == 0
                and move_i + 1 < self.num_repeat_proposals
            ):
                drift, damp = self._sighet_drift_metrics(curr, ref_track)
                far = (drift > self.sighet_settings.refresh_dphase) | (damp > np.log(2.0))
                # Hot cells keep their stale reference: the ll error is
                # beta-suppressed and each refresh is a full setup.
                far = far & (beta >= self.sighet_settings.refresh_min_beta)
                if bool(far.any()):
                    buffer_obj.setup_in_model_likelihood(
                        curr[far], slots[far], N_vals[far] if N_vals is not None else None
                    )
                    ll_ref[far] = buffer_obj.get_add_ll(
                        curr[far], slots[far], slots[far], N_vals[far] if N_vals is not None else None
                    )
                    # * The new reference's h_h, so that the current ln w and the proposals' share one likelihood.
                    if res_prior_on:
                        curr_prior[far] = self.xp.asarray(self.gpu_priors["gb"].logpdf(curr[far])) + (
                            self._resolvability_log_terms(buffer_obj.h_h_out.real, None, normalise=False))
                    ref_track[far] = curr[far]
                    # Re-anchor the trust-region cache with the refreshed
                    # references (refresh is rare; full recompute is cheap).
                    # The re-basing get_add_ll above stashed h_h for the
                    # refreshed subset, so the SNR-scaled gate re-anchors
                    # from the same call.
                    if anchor_phys is not None:
                        anchor_phys = self._sighet_anchor_phys(ref_track)
                        trust_dlna[far] = self._sighet_trust_dlna_vec(
                            buffer_obj, int(far.sum()))
                    logger.debug(
                        f"{self.name}: sig-het reference refresh for "
                        f"{int(far.sum())}/{len(ids)} sources at repeat "
                        f"{move_i + 1}."
                    )

        num_out_of_prior = int(out_of_prior_accepts)
        if num_out_of_prior:
            logger.warning(
                f"{self.name}: accepted {num_out_of_prior} out-of-prior in-model "
                "coordinates at beta > 0 in this block (rejected)."
            )

        # End-of-block sig-het DRIFT audit (debug knob): report exactly
        # how far each source walked from its heterodyne expansion point
        # over the block -- same parameter-space metric the refresh gates
        # on -- WITHOUT changing the sampling. Pure arithmetic, no kernel.
        _audit = sighet_active and self.sighet_settings.drift_check
        if _audit:
            drift, damp = self._sighet_drift_metrics(curr, ref_track)
            n_over = int((drift > self.sighet_settings.refresh_dphase).sum())
            _gate = (
                f" gate=[{float(trust_dlna.min()):.2f}"
                f"..{float(trust_dlna.max()):.2f}]"
                if trust_dlna is not None else ""
            )
            logger.info(
                f"{self.name}: sig-het end-of-block drift ({len(ids)} sources, "
                f"{self.num_repeat_proposals} repeats): phase max="
                f"{float(drift.max()):.3e} median="
                f"{float(self.xp.median(drift)):.3e} rad, "
                f"{n_over} over dphase={self.sighet_settings.refresh_dphase}; "
                f"|dlnA| max={float(damp.max()):.3e}.{_gate}"
            )
            # The sig-het delta the CHAIN actually used at the final coords
            # (tracked ll_ref), captured before the engine reverts.
            _ll_het_final = ll_ref.copy()

        # Repeat block over: deactivate the per-source likelihood setup so
        # everything outside the block (RJ, removal, fills) scores through
        # the standard engine path again.
        buffer_obj.clear_in_model_likelihood()

        # End-of-block LIKELIHOOD accuracy AUDIT (same knob as the drift
        # audit): re-score the block's FINAL coordinates through the EXACT
        # engine -- after clear_in_model the buffer routes to the chunked
        # delegate natively -- and compare against the sig-het value the MH
        # chain used. This is the accuracy tracker for the fixed-reference
        # policy at the chain's actual operating points: |dll| is directly
        # comparable to the het budget (dlnL ~ SNR^2 * mm), reported for all
        # temps and for the COLD chain separately (hot walkers legitimately
        # roam where the linearization is worst and beta suppresses the
        # error's effect there). Costs ONE exact batched call per block.
        if _audit:
            tm = getattr(self, "_prop_timer", None)
            with _tspan(tm, "inmodel_accuracy_check"):
                _ll_exact = buffer_obj.get_add_ll(
                    curr, slots, slots, N_vals,
                    phase_maximize=self.phase_maximize)
            _err = self.xp.abs(_ll_het_final - _ll_exact)
            _cold = beta > 0.999
            _n_c = int(_cold.sum())
            _cmax = float(_err[_cold].max()) if _n_c else float("nan")
            _cmed = float(self.xp.median(_err[_cold])) if _n_c else float("nan")
            logger.info(
                f"{self.name}: sig-het end-of-block ll AUDIT vs exact "
                f"({len(ids)} sources): |dll| max={float(_err.max()):.3e} "
                f"median={float(self.xp.median(_err)):.3e}; COLD ({_n_c}): "
                f"max={_cmax:.3e} median={_cmed:.3e}."
            )

        # Final coordinates back into the residual and the sorter.
        band_sorter.coords[ids] = curr
        if seq is not None:
            seq["snaps"]["before_addback"] = self._debug_slab_snapshot(
                buffer_obj, seq["slot"])
            # Final get_ll value for the traced source (post-repeats), for
            # the addback delta-ll cross-check in the sequence figures.
            seq["ll_ref_final"] = float(asnumpy(ll_ref)[seq["idx"]])
        buffer_obj.add_sources_to_band_buffer(curr, slots, N_vals)
        if seq is not None:
            seq["snaps"]["after_addback"] = self._debug_slab_snapshot(
                buffer_obj, seq["slot"])
            seq["f0_new"] = float(asnumpy(
                self.transform_fn.both_transforms(
                    curr[seq["idx"]:seq["idx"] + 1], xp=self.xp)[0, 1]))
            self._debug_plot_band_sequence(buffer_obj, seq)

    def _tempering_swap_grid(self, band_sorter, start):
        """Permuted (band, walker, temp) cell grid for one tempering parity.

        Interior bands only (the edge bands host no swaps), every
        temperature, and an independent random walker permutation per
        (band, temp) -- adjacent temperature columns of a grid row are the
        cells whose templates may exchange. Only the ``start``-parity
        interior bands are kept.

        Returns ``(band_index, temp_index, walkers_permuted, special_index,
        num_bands_unit)``; the first four are shaped
        ``(bands_this_parity, nwalkers, ntemps)``.
        """
        if self.num_bands == 1:
            num_bands_tempered = 1
            band_index_arr = self.xp.arange(1)
        else:
            num_bands_tempered = self.num_bands - 2
            band_index_arr = self.xp.arange(1, self.num_bands - 1)

        num_bands_unit = np.arange(num_bands_tempered)[start::2].shape[0]

        walkers_permuted = (
            self.xp.asarray(
                [
                    self.xp.random.permutation(self.xp.arange(self.nwalkers))
                    for _ in range(self.ntemps * num_bands_tempered)
                ]
            )
            .reshape(num_bands_tempered, self.ntemps, self.nwalkers)
            .transpose(0, 2, 1)[start::2]
        )
        temp_index = (
            self.xp.repeat(self.xp.arange(self.ntemps), num_bands_tempered * self.nwalkers)
            .reshape(self.ntemps, num_bands_tempered, self.nwalkers)
            .transpose(1, 2, 0)[start::2]
        )
        band_index = (
            self.xp.repeat(band_index_arr, self.ntemps * self.nwalkers)
            .reshape(num_bands_tempered, self.ntemps, self.nwalkers)
            .transpose(0, 2, 1)[start::2]
        )
        special_index = band_sorter.get_special_band_index(
            temp_index, walkers_permuted, band_index
        )
        return band_index, temp_index, walkers_permuted, special_index, num_bands_unit

    def _tempering_cross_term_grid(self, start, walker_groups):
        """Grid rows of one tempering parity pass and their uniforms, drawn with NumPy.

        The bands are those of :meth:`_tempering_swap_grid`. For every band, temperature and walker
        group, the group's walkers are permuted by sorting uniform numbers, and row ``k`` of a band
        and group holds the ``k``-th walker of each temperature's permutation; swaps therefore pair
        walkers of one group. Then one uniform per row and temperature pair. The draws depend on
        the global seed and the groups only, not on the chunks or the devices.

        Returns:
            ``(bands, walkers, log_uniforms)`` of shapes ``(rows,)``, ``(rows, ntemps)`` and
            ``(rows, ntemps - 1)``, rows ordered by band, then group, then ``k``. Column ``p`` of
            ``log_uniforms`` serves the pair ``(p + 1, p)``.
        """
        band_ids = np.arange(1) if self.num_bands == 1 else np.arange(1, self.num_bands - 1)
        band_ids = band_ids[start::2]
        rows_per_group = []
        for group in walker_groups:
            keys = np.random.random((band_ids.size, self.ntemps, group.size))
            permuted = group[np.argsort(keys, axis=-1, kind="stable")]
            rows_per_group.append(permuted.transpose(0, 2, 1))
        walkers = np.concatenate(rows_per_group, axis=1).reshape(-1, self.ntemps)
        bands = np.repeat(band_ids, walkers.shape[0] // max(band_ids.size, 1))
        log_uniforms = np.log(np.random.random((walkers.shape[0], self.ntemps - 1)))
        return bands, walkers, log_uniforms

    def _adapt_band_temps(self, band_temps, band_swaps_accepted, band_swaps_proposed):
        """Per-band temperature-ladder adaptation, in place on ``band_temps``.

        Hyperbolic-decay adjustment of the inverse-temperature ladder from
        the just-collected swap acceptance ratios (hottest and coldest
        chains pinned) -- the standard eryn/ptemcee adaptation applied
        band-by-band. No-op on the first proposal (``self.time == 0``).

        TODO: change temperature adaptation.
        """
        if self.time <= 0:
            return
        # Edge bands never receive swap proposals (interior-bands-only grid),
        # so guard the 0/0: an unproposed (band, pair) adapts with ratio 0
        # instead of propagating NaN into the ladder (at ntemps > 2 a NaN
        # here corrupts band_temps for the edge bands' middle temps, which
        # then NaN-poisons every acceptance in those bands).
        _prop_safe = self.xp.maximum(band_swaps_proposed, 1)
        ratios = (band_swaps_accepted / _prop_safe).T
        betas0 = band_temps.copy().T
        betas1 = betas0.copy()

        # Modulate temperature adjustments with a hyperbolic decay.
        decay = self.temperature_control.adaptation_lag / (
            self.time + self.temperature_control.adaptation_lag
        )
        kappa = decay / self.temperature_control.adaptation_time

        # Construct temperature adjustments.
        dSs = kappa * (ratios[:-1] - ratios[1:])

        # Compute new ladder (hottest and coldest chains don't move).
        deltaTs = self.xp.diff(1 / betas1[:-1], axis=0)

        deltaTs *= self.xp.exp(dSs)
        betas1[1:-1] = 1 / (self.xp.cumsum(deltaTs, axis=0) + 1 / betas1[0])

        dbetas = betas1 - betas0
        band_temps += self.xp.asarray(dbetas.T)

    def run_tempering(self, model, state, band_sorter, band_temps):
        """Band-wise swaps between adjacent temperatures.

        A swap exchanges the sources of one band between a walker at
        temperature t and one at t - 1, so the number of sources k of both
        walkers changes. Under the uniform prior on k a walker with k sources
        carries the weight k! against its set of sources (the write-back
        repacks the leaves, so the slot labels carry no information), so a
        swap adds the change of ln k! of both walkers, and a swap that would
        give a walker more than nleaves_max sources is rejected. The bands of
        a chunk are decided in turn, so that the totals stay current.
        """
        # Read with getattr: harnesses borrow this method onto stand-ins without the new attributes.
        if getattr(self, "TEMPERING_CROSS_TERMS", False) and isinstance(
            getattr(self, "_basis_settings", None), STFTSettings
        ):
            return self._run_tempering_cross_terms(model, state, band_sorter, band_temps)
        # ! The swap terms of the resolvability prior exist in the cross-term swaps only.
        if resolvability_active(self):
            raise NotImplementedError(
                f"{self.name}: the resolvability prior needs the cross-term swaps (STFT, TEMPERING_CROSS_TERMS)")
        ll_change_log_temp = self.xp.zeros((self.ntemps, self.nwalkers, self.num_bands))

        band_swaps_accepted = self.xp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)
        band_swaps_proposed = self.xp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)

        # * Alive sources per (temp, walker, band) cell and per walker, kept current through the swaps.
        # * Sources outside the band range count for their walker but sit in no cell.
        n_slots = band_sorter.nleaves_max
        num_walker_cells = self.ntemps * self.nwalkers
        walker_cell_all = band_sorter.temp_inds * self.nwalkers + band_sorter.walker_inds
        in_band = (
            band_sorter.inds & (band_sorter.band_inds >= 0) & (band_sorter.band_inds < self.num_bands)
        )
        band_cell_all = walker_cell_all * self.num_bands + band_sorter.band_inds
        # ! CuPy's bincount raises on an empty array
        cell_alive = (
            self.xp.bincount(band_cell_all[in_band], minlength=num_walker_cells * self.num_bands)
            if bool(in_band.any())
            else self.xp.zeros(num_walker_cells * self.num_bands, dtype=self.xp.int64)
        ).reshape(self.ntemps, self.nwalkers, self.num_bands)
        walker_alive = (
            self.xp.bincount(walker_cell_all[band_sorter.inds], minlength=num_walker_cells)
            if bool(band_sorter.inds.any())
            else self.xp.zeros(num_walker_cells, dtype=self.xp.int64)
        ).reshape(self.ntemps, self.nwalkers)
        log_factorial = self.xp.asarray(gammaln(np.arange(n_slots + 1) + 1.0))   # ln k!

        units = 2
        tmp_start = np.random.randint(units)
        for tmp in range(units):
            remainder = (tmp_start + tmp) % units
            start = remainder
            # start == 0 pairs with bool_remainder 1 because tempering
            # begins at band 1 (the interior bands).
            bool_remainder = 1 if start == 0 else 0

            with _tspan(getattr(self, "_prop_timer", None), "temper_open_close"):
                self.remove_cold_chain_sources_from_residual(
                    model,
                    band_sorter,
                    extra_bool=(band_sorter.band_inds % 2 == bool_remainder),
                )

            (band_index, temp_index, walkers_permuted, special_index,
             num_bands_unit) = self._tempering_swap_grid(band_sorter, start)

            num_bands_preload_temp = self.num_bands_preload_temp
            num_bands_run = 0
            while num_bands_run < self.nwalkers * num_bands_unit:
                start_ind = num_bands_run
                end_ind = start_ind + num_bands_preload_temp

                band_inds_now = band_index.reshape(-1, self.ntemps)[start_ind:end_ind].copy()
                walker_inds_now = walkers_permuted.reshape(-1, self.ntemps)[
                    start_ind:end_ind
                ].copy()
                special_inds_now = special_index.reshape(-1, self.ntemps)[start_ind:end_ind].copy()
                special_inds_now_flat = special_inds_now.flatten()

                probe = getattr(self, "_mem_probe", None)
                if probe is not None:
                    probe.check_released("temper_buffer")
                with _tspan(getattr(self, "_prop_timer", None), "temper_buffer"):
                    buffer_obj = band_sorter.get_buffer(
                        model.analysis_container_arr,
                        special_inds_now_flat,
                        use_template_arr=True,
                        track_counter=self._track_counter,
                    )

                with _tspan(getattr(self, "_prop_timer", None), "temper_swap_score"):
                    current_lls = buffer_obj.band_likelihoods(source_only=True).reshape(-1, self.ntemps)
                current_lls_orig = current_lls.copy()
                for t in range(self.ntemps)[1:][::-1]:
                    i1 = t
                    i2 = t - 1

                    # Buffer slots interleave temperatures: column t of a
                    # grid row is slot (row * ntemps + t).
                    buffer_i1 = self.xp.arange(buffer_obj.num_bands_now)[i1 :: self.ntemps]
                    buffer_i2 = self.xp.arange(buffer_obj.num_bands_now)[i2 :: self.ntemps]

                    buffer_obj.swap_template_slots(buffer_i1, buffer_i2)

                    # TODO: C-side vectorized temperature-pair swap kernel
                    # (batch the template exchange + per-cell likelihoods).
                    # * Only columns i2 and i1 hold swapped templates, so only their cells are rescored.
                    pair_cells = np.arange(buffer_obj.num_bands_now).reshape(-1, self.ntemps)[:, i2 : i1 + 1].T
                    with _tspan(getattr(self, "_prop_timer", None), "temper_swap_score"):
                        new_lls = buffer_obj.band_likelihoods(source_only=True, cells=pair_cells).T
                    old_lls = current_lls[:, i2 : i1 + 1]

                    beta1 = band_temps[(band_inds_now[:, 0], i1)]
                    beta2 = band_temps[(band_inds_now[:, 0], i2)]

                    paccept = beta1 * (new_lls[:, 1] - old_lls[:, 1]) + beta2 * (
                        new_lls[:, 0] - old_lls[:, 0]
                    ) # ! this is changed because it think this was wrong, below is the previous paccept (comparing with paccept in paper, it should now be good)
                    # paccept = bi * (band_here_i1->swapped_like - band_here_i->current_like) + bi1 * (band_here_i->swapped_like - band_here_i1->current_like);

                    raccept = self.xp.log(self.xp.random.uniform(size=paccept.shape))

                    # * Uniform prior on k: add the change of ln k! of both walkers, reject swaps past
                    # * nleaves_max. Rows of one band pair distinct walkers; bands go in turn.
                    hot_walkers, cold_walkers = walker_inds_now[:, i1], walker_inds_now[:, i2]
                    row_bands = band_inds_now[:, i1]
                    n_hot = cell_alive[i1, hot_walkers, row_bands]
                    n_cold = cell_alive[i2, cold_walkers, row_bands]
                    sel = self.xp.zeros(paccept.shape, dtype=bool)
                    for band in self.xp.unique(row_bands).tolist():
                        rows = self.xp.flatnonzero(row_bands == band)
                        k_hot = walker_alive[i1, hot_walkers[rows]]
                        k_cold = walker_alive[i2, cold_walkers[rows]]
                        k_hot_new = k_hot - n_hot[rows] + n_cold[rows]
                        k_cold_new = k_cold - n_cold[rows] + n_hot[rows]
                        fits = (k_hot_new <= n_slots) & (k_cold_new <= n_slots)
                        log_weight_change = (
                            log_factorial[self.xp.minimum(k_hot_new, n_slots)]
                            + log_factorial[self.xp.minimum(k_cold_new, n_slots)]
                            - log_factorial[k_hot]
                            - log_factorial[k_cold]
                        )
                        sel[rows] = fits & (paccept[rows] + log_weight_change > raccept[rows])
                        taken = rows[sel[rows]]
                        walker_alive[i1, hot_walkers[taken]] = k_hot_new[sel[rows]]
                        walker_alive[i2, cold_walkers[taken]] = k_cold_new[sel[rows]]
                    # * the accepted cells now hold each other's sources
                    cell_alive[i1, hot_walkers[sel], row_bands[sel]] = n_cold[sel]
                    cell_alive[i2, cold_walkers[sel], row_bands[sel]] = n_hot[sel]

                    current_lls[sel, i2 : i1 + 1] = new_lls[sel]

                    # Reverse the swaps that were not accepted.
                    buffer_obj.swap_template_slots(buffer_i1[~sel], buffer_i2[~sel])

                    # bincount accumulation: several grid rows share a band
                    # (one per walker), and fancy-index ``+=`` collapses
                    # duplicate indices (arr[[1,1,1]] += 1 increments ONCE).
                    # The counters must add one per row, not one per band.
                    # NOTE: guard empty inputs — numpy.bincount([]) returns
                    # zeros, but CuPy's bincount computes max(x) first and
                    # raises on a zero-size array (no accepted swaps in a
                    # chunk is the common case).
                    _nb_tot = band_swaps_accepted.shape[0]
                    _acc_bands = band_inds_now[sel, 0]
                    if _acc_bands.size:
                        band_swaps_accepted[:, i2] += self.xp.bincount(
                            _acc_bands, minlength=_nb_tot
                        ).astype(band_swaps_accepted.dtype)
                    if band_inds_now.size:
                        band_swaps_proposed[:, i2] += self.xp.bincount(
                            band_inds_now[:, 0], minlength=_nb_tot
                        ).astype(band_swaps_proposed.dtype)

                    # Accepted cells trade their (temp, walker) labels in the
                    # sorter so the sources follow their templates.
                    specials_i1 = band_sorter.get_special_band_index(
                        i1, walker_inds_now[sel, i1], band_inds_now[sel, i1]
                    )
                    specials_i2 = band_sorter.get_special_band_index(
                        i2, walker_inds_now[sel, i2], band_inds_now[sel, i2]
                    )
                    band_sorter.exchange_cell_labels(
                        specials_i1, i1, walker_inds_now[sel, i1],
                        specials_i2, i2, walker_inds_now[sel, i2],
                        bands=band_inds_now[sel, i2],
                    )

                diffs = current_lls - current_lls_orig
                # ``=`` (not ``+=``): each (temp, walker, band) cell is
                # visited exactly once per tempering pass.
                ll_change_log_temp[
                    (
                        buffer_obj.unique_band_combos[:, 0],
                        buffer_obj.unique_band_combos[:, 1],
                        buffer_obj.unique_band_combos[:, 2],
                    )
                ] = diffs.flatten()
                num_bands_run += num_bands_preload_temp
                if probe is not None:
                    probe.watch("temper_buffer", buffer_obj, span_name="temper_buffer")
                
                self._release_stft_comp_groups()
                del buffer_obj

            # ll_before3 = model.analysis_container_arr.likelihood()
            with _tspan(getattr(self, "_prop_timer", None), "temper_open_close"):
                self.add_cold_chain_sources_to_residual(
                    model,
                    band_sorter,
                    extra_bool=(band_sorter.band_inds % 2 == bool_remainder),
                )
            # ll_after3 = model.analysis_container_arr.likelihood()

        self._adapt_band_temps(band_temps, band_swaps_accepted, band_swaps_proposed)

        # TODO Ask michael what this is about print("NEED TO FIX ANALYSIS CONTAINER extra factor")
        ll_change_sum_temp = ll_change_log_temp.sum(axis=-1)

        return ll_change_sum_temp, band_swaps_accepted, band_swaps_proposed

    # Rows of one get_ll call in the resolvability terms of the swaps: (source, destination column) pairs
    RES_PRIOR_PAIRS_PER_CALL = 1 << 17

    def _tempering_res_prior_table(self, band_sorter, buffer_obj, chunk_slots, chunk_specials, chunk_walkers):
        """Resolvability terms of a chunk of grid rows for the swap sweep: ``table[r, t, j]`` is the sum over the live
        sources of column ``j`` of ln w at the noise of column ``t``, minus their number times ln Z of column ``t``'s
        walker (numpy).

        A template of column ``j`` reaches the columns ``t <= j + 1`` only (:func:`sweep_tempering_rows`), so only those
        entries are computed; the others are NaN. h_h of a source at column ``t`` comes from ``buffer_obj.get_ll`` with
        that column's slot as the noise: the cells of a row share their band, so their grid window and card.
        """
        xp = self.xp
        settings = self.resolvability.settings
        num_rows, ntemps = chunk_slots.shape
        cells_flat = xp.asarray(chunk_specials.reshape(-1))
        # * The live sources of the chunk's cells, and the cell (row * ntemps + column) of each.
        source_ids = xp.flatnonzero(band_sorter.inds & xp.isin(band_sorter.special_band_inds, cells_flat))
        sums = xp.zeros(num_rows * ntemps * ntemps)
        counts = xp.zeros(num_rows * ntemps)
        if source_ids.size:
            order = xp.argsort(cells_flat)
            cell_of_source = order[xp.searchsorted(cells_flat[order], band_sorter.special_band_inds[source_ids])]
            column_of_source = cell_of_source % ntemps
            # * Every (source, destination column t <= j + 1) pair. CuPy's repeat takes no array of counts, so the
            # * pairs come from the running count instead.
            reach = xp.minimum(column_of_source + 2, ntemps)
            reach_ends = xp.cumsum(reach)
            pair_index = xp.arange(int(reach_ends[-1]))
            pair_source = xp.searchsorted(reach_ends, pair_index, side="right")
            pair_column = pair_index - (reach_ends - reach)[pair_source]
            pair_row = cell_of_source[pair_source] // ntemps
            pair_slots = xp.asarray(chunk_slots)[pair_row, pair_column]
            pair_params = band_sorter.coords[source_ids][pair_source]
            pair_N_vals = (
                band_sorter.band_N_vals[band_sorter.band_inds[source_ids][pair_source]]
                if band_sorter.band_N_vals is not None else None
            )
            log_res_pairs = xp.empty(pair_source.size)
            for start in range(0, int(pair_source.size), self.RES_PRIOR_PAIRS_PER_CALL):
                part = slice(start, start + self.RES_PRIOR_PAIRS_PER_CALL)
                buffer_obj.get_ll(pair_params[part], pair_slots[part], pair_slots[part],
                                  None if pair_N_vals is None else pair_N_vals[part])
                log_res_pairs[part] = log_resolvability(buffer_obj.h_h_out.real, settings, xp)
            flat = (pair_row * ntemps + pair_column) * ntemps + column_of_source[pair_source]
            sums = xp.bincount(flat, weights=log_res_pairs, minlength=sums.size).astype(xp.float64)
            counts = xp.bincount(cell_of_source, minlength=counts.size).astype(xp.float64)
        table = sums.reshape(num_rows, ntemps, ntemps)
        if settings.normalise:
            log_z = xp.asarray(self.resolvability.log_z)[xp.asarray(chunk_walkers)]
            table = table - log_z[:, :, None] * counts.reshape(num_rows, 1, ntemps)
        columns = np.arange(ntemps)
        reachable = xp.asarray(columns[:, None] <= columns[None, :] + 1)
        return asnumpy(xp.where(reachable[None], table, np.nan))

    def _run_tempering_cross_terms(self, model, state, band_sorter, band_temps):
        """The swaps of :meth:`run_tempering`, decided from the cross terms of each grid row (STFT).

        Per parity pass, every grid row (the cells of one band, one per temperature) gets the table
        ``values[t, j] = (r_t|t_j) - (t_j|t_j) / 2`` from :meth:`SubBandBuffer.cross_terms`: column
        ``t`` taking the template of column ``j`` changes its ln L by ``values[t, j] - values[t, t]``.
        No ln L depends on a decision (each cell sits in one row and the residuals stay fixed), so
        every row of the pass is scored first and :func:`sweep_tempering_rows` then makes the swap
        loop's decisions on the host; the sources move once per pass. One buffer with its template
        twin serves the whole propose and is refilled per chunk of rows. The draws come from NumPy at
        the start of each pass and swaps pair walkers of one parent split, so the results repeat with
        the seed for any chunk size. DFFR rows sum over their band's store window and TDI-on-the-fly
        rows over the whole cell (``TEMPERING_BAND_WINDOW``).
        """
        acs = model.analysis_container_arr
        xp = self.xp
        ntemps, nwalkers, num_bands = self.ntemps, self.nwalkers, self.num_bands
        timer = getattr(self, "_prop_timer", None)
        probe = getattr(self, "_mem_probe", None)
        temps_range = np.arange(ntemps)

        ll_change_log_temp = np.zeros((ntemps, nwalkers, num_bands))
        band_swaps_accepted = np.zeros((len(self.band_edges) - 1, ntemps - 1), dtype=int)
        band_swaps_proposed = np.zeros((len(self.band_edges) - 1, ntemps - 1), dtype=int)

        # * Alive sources per (temp, walker, band) cell and per walker, as in the swap loop. A pass
        # * moves sources between cells of its own bands only, so the other pass's counts stay valid.
        nleaves_max = int(band_sorter.nleaves_max)
        temp_all = asnumpy(band_sorter.temp_inds).astype(np.int64)
        walker_all = asnumpy(band_sorter.walker_inds).astype(np.int64)
        band_all = asnumpy(band_sorter.band_inds).astype(np.int64)
        alive_all = asnumpy(band_sorter.inds).astype(bool)
        walker_cell_all = temp_all * nwalkers + walker_all
        in_band = alive_all & (band_all >= 0) & (band_all < num_bands)
        cell_alive = np.bincount(
            (walker_cell_all * num_bands + band_all)[in_band],
            minlength=ntemps * nwalkers * num_bands,
        ).reshape(ntemps, nwalkers, num_bands)
        walker_alive = np.bincount(
            walker_cell_all[alive_all], minlength=ntemps * nwalkers
        ).reshape(ntemps, nwalkers)
        log_factorial = gammaln(np.arange(nleaves_max + 1) + 1.0)
        betas_all = asnumpy(band_temps)
        # * Resolvability prior: its swap terms, and per cold walker the sum of ln w - ln Z of its sources (log line).
        res_prior_on = resolvability_active(self)
        res_prior_cold = np.zeros(nwalkers) if res_prior_on else None

        # Swaps pair walkers of one parent split (one group on one device). A buffer with one split
        # takes every group's rows; one with a split per group takes each group's rows on its device.
        walker_groups = [np.asarray(asnumpy(walkers), dtype=np.int64) for walkers in acs.gpu_splits]
        group_of_walker = np.empty(nwalkers, dtype=np.int64)
        for group, walkers in enumerate(walker_groups):
            group_of_walker[walkers] = group
        buffer_gpus = getattr(self.gb, "gpus", None) if self.backend.uses_cupy else None
        num_buffer_splits = len(buffer_gpus) if buffer_gpus else 1
        if num_buffer_splits > 1 and (
            num_buffer_splits != len(walker_groups) or list(buffer_gpus) != list(acs.gpus)
        ):
            raise ValueError(
                f"tempering buffer devices {list(buffer_gpus)} must equal the parent's walker "
                f"splits on {acs.gpus}."
            )
        # * With CELLS_ON_WALKER_CARD each split reads its card's parent noise rows in place: a row of a split holds
        # * walkers of that split's card only.
        on_walker_cards = num_buffer_splits > 1 and getattr(
            self, "_cells_on_walker_cards", lambda parent: False
        )(acs)
        # Verify runs measure what a band-window sum would drop.
        window_totals = None
        if (getattr(getattr(self, "debug_settings", None), "verify_buffer", False)
                and getattr(self, "stft_store_windows", None) is not None):
            window_totals = dict(rows=0, rows_outside=0, max_energy=0.0, max_swap_change=0.0)
        store_windows = getattr(self, "stft_store_windows", None)
        # Only DFFR places its pixels around the kinematic carrier, which the store windows bound.
        band_window = (
            getattr(self, "TEMPERING_BAND_WINDOW", False) and store_windows is not None
            and getattr(getattr(self, "gb_stft_comp", None), "response", None) == "dffr"
        )

        # One buffer and chunk size per width class, kept for the whole propose; None is the one width.
        # Read with getattr: run_tempering also runs on stand-in moves without this method.
        class_widths = getattr(self, "_stft_band_class_widths", lambda switched_on: None)(
            getattr(self, "TEMPERING_WIDTH_CLASSES", False)
        )
        # Sized once per propose, because the class buffers stay for all of it.
        sized_rows = None
        if getattr(self, "_size_tempering_batches", False):
            sized_rows = self._sized_tempering_rows(class_widths, num_buffer_splits)
            if None in sized_rows:
                class_widths = None
        class_buffers = {}
        class_rows_per_split = {}
        buffer_obj = None
        units = 2
        tmp_start = np.random.randint(units)
        for tmp in range(units):
            start = (tmp_start + tmp) % units
            # start == 0 pairs with bool_remainder 1 because tempering begins at band 1.
            bool_remainder = 1 if start == 0 else 0
            in_pass_bands = band_sorter.band_inds % 2 == bool_remainder

            with _tspan(timer, "temper_open_close"):
                self.remove_cold_chain_sources_from_residual(
                    model, band_sorter, extra_bool=in_pass_bands
                )

            row_bands, row_walkers, log_uniforms = self._tempering_cross_term_grid(
                start, walker_groups
            )
            num_rows = row_bands.size
            row_specials = band_sorter.get_special_band_index(
                temps_range[None, :], row_walkers, row_bands[:, None]
            )
            if num_buffer_splits == 1:
                queues = [np.arange(num_rows)]
            else:
                row_group = group_of_walker[row_walkers[:, 0]]
                queues = [np.flatnonzero(row_group == split) for split in range(num_buffer_splits)]
            values = np.empty((num_rows, ntemps, ntemps))
            res_prior_values = np.full((num_rows, ntemps, ntemps), np.nan) if res_prior_on else None
            # * The rows of a pass are all scored before the sweep, so their order does not matter.
            cell_widths = [None] if class_widths is None else np.unique(class_widths[row_bands]).tolist()
            for cell_width in cell_widths:
                class_queues = queues if cell_width is None else [
                    queue[class_widths[row_bands[queue]] == cell_width] for queue in queues
                ]
                if cell_width not in class_rows_per_split and num_rows > 0:
                    # * The first chunk must fill every split, so the contiguous blocks hold whole rows.
                    rows_setting = (
                        sized_rows[cell_width] if sized_rows is not None
                        else self.num_bands_preload_temp if cell_width is None
                        else self._class_num_slots(self.num_bands_preload_temp, cell_width)
                    )
                    class_rows_per_split[cell_width] = max(1, min(
                        rows_setting // num_buffer_splits,
                        min(queue.size for queue in class_queues),
                    ))
                rows_per_split = class_rows_per_split.get(cell_width)
                buffer_obj = class_buffers.get(cell_width)

                positions = [0] * len(class_queues)
                while any(position < queue.size for position, queue in zip(positions, class_queues)):
                    chunk_rows, chunk_row_slots = [], []
                    for split, queue in enumerate(class_queues):
                        taken = queue[positions[split]:positions[split] + rows_per_split]
                        positions[split] += taken.size
                        chunk_rows.append(taken)
                        chunk_row_slots.append(split * rows_per_split + np.arange(taken.size))
                    chunk_rows = np.concatenate(chunk_rows)
                    # Row k of split s owns the ntemps slots from (s * rows_per_split + k) * ntemps.
                    chunk_slots = (
                        np.concatenate(chunk_row_slots)[:, None] * ntemps + temps_range[None, :]
                    )
                    chunk_specials = xp.asarray(row_specials[chunk_rows].reshape(-1))

                    with _tspan(timer, "temper_buffer"):
                        if buffer_obj is None:
                            if probe is not None:
                                probe.check_released("temper_buffer")
                            if cell_width is not None:
                                # ! A new buffer reads its parent group from the comp, which still
                                # ! points at the group of the class scored last.
                                self._release_stft_comp_groups()
                            # The first chunk fills every slot, in slot order.
                            split_of_slot = np.repeat(
                                np.arange(len(chunk_row_slots)),
                                [row_slots.size * ntemps for row_slots in chunk_row_slots],
                            )
                            buffer_obj = band_sorter.get_buffer(
                                acs, chunk_specials, use_template_arr=True,
                                track_counter=self._track_counter, contiguous_splits=True,
                                **({} if cell_width is None else {"stft_cell_width": cell_width}),
                                **({"slot_devices": np.asarray(acs.gpus)[split_of_slot]} if on_walker_cards else {}),
                            )
                            class_buffers[cell_width] = buffer_obj
                            if getattr(self, "_card_record", None) is not None:
                                self._card_record.read_used()
                        else:
                            band_sorter.get_buffer(
                                acs, chunk_specials, inds_fill=xp.asarray(chunk_slots.reshape(-1)),
                                buffer_obj=buffer_obj,
                            )

                    starts = buffer_obj._stft_start_inds_host[chunk_slots[:, 0]].astype(np.int64)
                    if band_window:
                        window_lo = store_windows.j_lo[row_bands[chunk_rows]]
                        window_hi = store_windows.j_hi[row_bands[chunk_rows]] + 1
                    else:
                        window_lo = starts
                        window_hi = starts + int(buffer_obj._stft_cell_width)
                    with _tspan(timer, "temper_swap_score"):
                        cross, template, _ = buffer_obj.cross_terms(chunk_slots, window_lo, window_hi)
                    values[chunk_rows] = cross - 0.5 * template
                    if res_prior_on:
                        with _tspan(timer, "temper_resolvability"):
                            res_prior_values[chunk_rows] = self._tempering_res_prior_table(
                                band_sorter, buffer_obj, chunk_slots, row_specials[chunk_rows],
                                row_walkers[chunk_rows],
                            )
                    if window_totals is not None:
                        with _tspan(timer, "temper_verify_window"):
                            self._check_tempering_band_window(
                                buffer_obj, chunk_slots, starts, row_bands[chunk_rows], store_windows,
                                window_totals,
                            )

            with _tspan(timer, "temper_sweep"):
                source_counts = cell_alive[temps_range[None, :], row_walkers, row_bands[:, None]]
                template_column, accepted = sweep_tempering_rows(
                    values, betas_all[row_bands], log_uniforms, row_bands, row_walkers,
                    source_counts, walker_alive, nleaves_max, log_factorial,
                    res_prior_values=res_prior_values,
                )
                if res_prior_on and num_rows:
                    # * Column 0 at its own noise: the cold cells as they were before the swaps.
                    np.add.at(res_prior_cold, row_walkers[:, 0], res_prior_values[:, 0, 0])
                # Every row proposes each temperature pair once.
                np.add.at(band_swaps_proposed, row_bands, 1)
                np.add.at(band_swaps_accepted, row_bands, accepted.astype(int))
                row_ids = np.arange(num_rows)[:, None]
                ll_change_log_temp[temps_range[None, :], row_walkers, row_bands[:, None]] = (
                    values[row_ids, temps_range[None, :], template_column]
                    - values[row_ids, temps_range[None, :], temps_range[None, :]]
                )

            with _tspan(timer, "temper_relabel"):
                # * The sources of the cell whose template ends at column t take column t's label.
                moved_rows, moved_columns = np.nonzero(template_column != temps_range[None, :])
                if moved_rows.size:
                    band_sorter.move_cell_labels(
                        row_specials[moved_rows, template_column[moved_rows, moved_columns]],
                        moved_columns,
                        row_walkers[moved_rows, moved_columns],
                        row_specials[moved_rows, moved_columns],
                    )

            with _tspan(timer, "temper_open_close"):
                self.add_cold_chain_sources_to_residual(
                    model, band_sorter, extra_bool=in_pass_bands
                )

        if class_buffers:
            if probe is not None:
                # The tag holds one buffer; with width classes that is the class built last.
                probe.watch("temper_buffer", buffer_obj, span_name="temper_buffer")
            del buffer_obj
            class_buffers.clear()
            self._release_stft_comp_groups()
            if probe is not None:
                probe.check_released("temper_buffer")

        if window_totals is not None:
            logger.info(
                "[VERIFY_TEMPER_WINDOW] scores summed over %s. %d rows: %d with template signal "
                "outside the band window (largest (t|t) outside %.3e); largest change of a swap "
                "value between the whole cell and the band window %.3e",
                "the band windows" if band_window else "the whole cells",
                window_totals["rows"], window_totals["rows_outside"], window_totals["max_energy"],
                window_totals["max_swap_change"],
            )

        if res_prior_on:
            logger.info(
                f"{self.name}: resolvability sum of ln w - ln Z over the cold chain's sources, per walker: "
                f"{res_prior_cold.min():.3f} to {res_prior_cold.max():.3f} (median {np.median(res_prior_cold):.3f})"
            )

        band_swaps_accepted = xp.asarray(band_swaps_accepted)
        band_swaps_proposed = xp.asarray(band_swaps_proposed)
        self._adapt_band_temps(band_temps, band_swaps_accepted, band_swaps_proposed)
        ll_change_sum_temp = xp.asarray(ll_change_log_temp.sum(axis=-1))
        return ll_change_sum_temp, band_swaps_accepted, band_swaps_proposed

    def _check_tempering_band_window(self, buffer_obj, chunk_slots, starts, bands, store_windows,
                                     totals):
        """What a band-window sum drops from the whole cell, for one chunk of rows (verify runs).

        Two cross-term calls over the cell bins left and right of each band's store window give
        exactly the template signal outside the window, as ``(t_j|t_j)`` under the noise of the
        template's own column, and the part of every swap value that the band window leaves out.
        ``totals`` accumulates over the propose.
        """
        band_lo = store_windows.j_lo[bands]
        band_hi = store_windows.j_hi[bands] + 1
        cell_hi = starts + int(buffer_obj._stft_cell_width)
        outside_values = 0.0
        outside_energy = 0.0
        for window_lo, window_hi in ((starts, band_lo), (band_hi, cell_hi)):
            cross, template, _ = buffer_obj.cross_terms(chunk_slots, window_lo, window_hi)
            outside_values = outside_values + cross - 0.5 * template
            outside_energy = outside_energy + np.einsum("rjj->rj", template)
        swap_change = outside_values - np.einsum("rii->ri", outside_values)[:, :, None]
        totals["rows"] += int(chunk_slots.shape[0])
        totals["rows_outside"] += int((outside_energy > 0.0).any(axis=1).sum())
        totals["max_energy"] = max(totals["max_energy"], float(outside_energy.max(initial=0.0)))
        totals["max_swap_change"] = max(
            totals["max_swap_change"], float(np.abs(swap_change).max(initial=0.0))
        )

    def _write_back_state(self, new_state, band_sorter) -> None:
        """Repack the sorter's live sources into ``new_state.branches['gb']``.

        Leaves are re-indexed densely per (temp, walker) in frequency order:
        live sources are ranked by the composite key
        ``(temp * nwalkers + walker) * 1e6 + f0`` and numbered ``0..n-1``
        within each (temp, walker) block. ``inds`` is rebuilt from scratch
        (all ``False``, then ``True`` at the repacked leaves), so RJ
        births/deaths and tempering walker reassignments all land here.

        The held Fisher matrices of the live rows (``_held_fim_rows``) move to
        the same new slots of the gb branch supplemental; every other slot ends
        without one.
        """
        alive = band_sorter.inds
        special_indices_finish = (
            band_sorter.temp_inds[alive] * self.nwalkers
            + band_sorter.walker_inds[alive]
        ) * int(1e6) + band_sorter.coords[alive, 1]
        special_inds_temp_walker = (
            band_sorter.temp_inds[alive] * self.nwalkers
            + band_sorter.walker_inds[alive]
        )
        sorted_inds = self.xp.argsort(special_indices_finish)

        uni, uni_inds, uni_inverse, uni_counts = self.xp.unique(
            special_inds_temp_walker[sorted_inds],
            return_index=True,
            return_counts=True,
            return_inverse=True,
        )

        leaf_inds_new_tmp = self.xp.arange(special_indices_finish.shape[0]) - uni_inds[uni_inverse]
        leaf_inds_new = self.xp.zeros_like(leaf_inds_new_tmp)
        leaf_inds_new[sorted_inds] = leaf_inds_new_tmp

        inds_new = (
            asnumpy(band_sorter.temp_inds[alive]),
            asnumpy(band_sorter.walker_inds[alive]),
            asnumpy(leaf_inds_new),
        )
        inds_old = (
            asnumpy(band_sorter.orig_temp_inds[alive]),
            asnumpy(band_sorter.orig_walker_inds[alive]),
            asnumpy(band_sorter.orig_leaf_inds[alive]),
        )
        new_state.branches["gb"].coords[inds_new] = asnumpy(band_sorter.coords[alive])
        new_state.branches["gb"].inds[:] = False
        # turn on all the ones that are there
        new_state.branches["gb"].inds[inds_new] = True
        # * held Fisher matrices: an empty store, then the live rows at their new slots
        rows = getattr(self, "_held_fim_rows", None)
        if rows is not None:
            store = self._ensure_fim_store(new_state.branches["gb"]).holder
            alive_rows = asnumpy(alive)
            for key in _FIM_STORE_KEYS:
                store[key][...] = 0
                store[key][inds_new] = rows[key][alive_rows]
            self._held_fim_rows = None

    def _band_residual_lls(self, acs):
        """Per-band cold-walker residual ll ``-1/2 <r|r>`` from the parent ACA.

        Returns a host ``(nwalkers, num_bands)`` array. The parent ACA holds
        one AC per COLD-chain walker, so this is exactly the per-band null
        the leaf-cap convergence test needs. Shard-aware: each per-GPU (or
        per-CPU-split) slab is reduced on its owning device via a per-bin ll
        followed by a cumulative-sum band reduction (no per-band kernel
        loop). Also stores ``self._band_dof`` -- the real-dof count per band
        used to scale the convergence tolerance.
        """
        xp = self.xp
        bs = self._basis_settings
        be = asnumpy(self.band_edges)
        num_bands = self.num_bands
        norm = 4.0 * float(bs.differential_component)
        is_wdm = isinstance(bs, WDMSettings)
        is_stft = isinstance(bs, STFTSettings)
        nchannels = int(acs.nchannels)
        # XYZ runs carry the full cross-channel inverse covariance
        # (shape_sens == (nc, nc)); AET/AE runs a per-channel diagonal.
        is_xyz = len(acs.shape_sens) == 2

        if is_wdm:
            layer_df = float(bs.layer_df)
            ind_min_f = int(bs.ind_min_f)
            Nf = int(bs.Nf_active)
            Nt = int(bs.Nt_active)
            k0 = np.clip(
                np.ceil(be[:-1] / layer_df - 1e-9).astype(int) - ind_min_f, 0, Nf
            )
            k1 = np.clip(
                np.floor(be[1:] / layer_df + 1e-9).astype(int) + 1 - ind_min_f,
                0, Nf,
            )
            # real WDM coefficients: 1 dof per (channel, layer, time) pixel
            dof_per_bin = nchannels * Nt
        elif is_stft:
            df = float(bs.df)
            ind_min = int(bs.ind_min)
            Nf = int(bs.NF_active)
            Nt = int(bs.NT)
            k0 = np.clip(
                np.ceil(be[:-1] / df - 1e-9).astype(int) - ind_min, 0, Nf
            )
            k1 = np.clip(
                np.floor(be[1:] / df + 1e-9).astype(int) + 1 - ind_min,
                0, Nf,
            )
            # complex STFT coefficients: 2 real dof per (channel, frequency, time) pixel
            dof_per_bin = 2 * nchannels * Nt
        else:
            df = float(bs.df)
            start_bin = int(acs.start_freq_ind[0])
            Nf = int(acs.data_length)
            k0 = np.clip(np.rint(be[:-1] / df).astype(int) - start_bin, 0, Nf)
            k1 = np.clip(np.rint(be[1:] / df).astype(int) - start_bin, 0, Nf)
            # complex FD bins: 2 real dof per (channel, bin)
            dof_per_bin = 2 * nchannels
        k1 = np.maximum(k1, k0)
        self._band_dof = (k1 - k0) * dof_per_bin

        def _shard_band_lls(r, ic):
            # r: (nw, nc, Nf[, Nt]); ic: (nw, nc[, nc], Nf[, Nt]) -> (nw, Nf)
            # STFT: r: (nw, nc, Nt, Nf); ic: (nw, nc[, nc], Nt, Nf) -> (nw, Nf)
            if is_xyz:
                if is_wdm:
                    per_bin = xp.einsum("wifk,wijfk,wjfk->wf", r, ic.real, r)
                elif is_stft:
                    per_bin = xp.einsum("witf,wijtf,wjtf->wf", r.conj(), ic, r).real
                else:
                    per_bin = xp.einsum(
                        "wif,wijf,wjf->wf", r.conj(), ic, r
                    ).real
            else:
                if is_wdm:
                    per_bin = xp.einsum("wifk,wifk,wifk->wf", r, ic.real, r)
                elif is_stft:
                    per_bin = xp.einsum("witf,witf,witf->wf", r.conj(), ic, r).real
                else:
                    per_bin = ((r.conj() * r).real * ic.real).sum(axis=1)
            cs = xp.zeros((per_bin.shape[0], Nf + 1))
            cs[:, 1:] = xp.cumsum(per_bin, axis=1)
            k0_xp, k1_xp = xp.asarray(k0), xp.asarray(k1)
            return -0.5 * norm * (cs[:, k1_xp] - cs[:, k0_xp])

        out = np.zeros((int(acs.acs_total_entries), num_bands))
        data_shaped, psd_shaped = acs.data_shaped, acs.psd_shaped
        for i, split in enumerate(acs.gpu_splits):
            if acs.gpus is not None:
                with xp.cuda.Device(acs.gpus[i]):
                    out[np.asarray(split)] = asnumpy(
                        _shard_band_lls(data_shaped[i], psd_shaped[i])
                    )
            else:
                out[np.asarray(split)] = asnumpy(
                    _shard_band_lls(data_shaped[i], psd_shaped[i])
                )
        return out

    def _update_band_leaf_caps(self, model, new_state, band_counts) -> None:
        """Advance the per-band progressive leaf caps (once per iteration).

        Runs at the very end of ``propose`` (after the final
        ``check_ll_inject`` rebuild, so the parent residual reflects the
        accepted state). Per band ``b``, the cap increments when ALL of:

        1. ``band_cap_iters[b] >= leaf_cap_settings.min_iters`` at the current cap;
        2. every cold walker's band residual ll sits within
           ``leaf_cap_settings.ll_nsigma * sqrt(N_b / 2)`` of the running best
           (``N_b`` = real dof in the band -- for a whitened residual
           ``-1/2<r|r>`` fluctuates with sigma ~ sqrt(N_b/2), so this is the
           "converged up to statistical change" test);
        3. (optional, ``leaf_cap_settings.require_occupancy``) at least one cold
           walker actually holds ``cap[b]`` leaves in the band -- an
           exhausted band with free headroom keeps its cap.

        Bands increment independently; nothing waits on other bands. On
        increment the iteration counter and running best reset, so the next
        level must re-converge on its own evidence.
        """
        bi = new_state.sub_states["gb"].band_info
        cap = bi["band_leaf_cap"]
        iters = bi["band_cap_iters"]
        best = bi["band_best_ll"]

        lls = self._band_residual_lls(model.analysis_container_arr)
        best[:] = np.maximum(best, lls.max(axis=0))
        iters += 1

        ll_nsigma = self.leaf_cap_settings.ll_nsigma
        min_iters = self.leaf_cap_settings.min_iters
        require_occupancy = self.leaf_cap_settings.require_occupancy

        tolerance = ll_nsigma * np.sqrt(self._band_dof / 2.0)
        converged = (iters >= min_iters) & (
            (best - lls.min(axis=0)) <= tolerance
        )
        if require_occupancy:
            cold_counts = asnumpy(band_counts[0])  # (nwalkers, num_bands)
            converged &= cold_counts.max(axis=0) >= cap
        nleaves_max = new_state.branches["gb"].shape[2]
        converged &= cap < nleaves_max

        if np.any(converged):
            inc_bands = np.where(converged)[0]
            cap[converged] += 1
            iters[converged] = 0
            best[converged] = -np.inf
            logger.info(
                f"{self.name}: leaf cap incremented for bands "
                f"{inc_bands.tolist()} -> {cap[inc_bands].tolist()}."
            )
        logger.info(
            f"{self.name}: leaf caps min/max = {int(cap.min())}/{int(cap.max())}; "
            f"bands at min-iters gate: {int((iters < min_iters).sum())}."
        )

    def propose(self, model, state):
        """Use the move to generate a proposal and compute the acceptance

        Args:
            model (:class:`eryn.model.Model`): Carrier of sampler information.
            state (:class:`GFState`): Current state of the sampler.

        Returns:
            :class:`GFState`: GFState of sampler after proposal is complete.

        """

        st_all = time.perf_counter()

        # Per-propose stage timing (GPU-efficiency diagnosis): one INFO line
        # per propose with the sorted stage breakdown. debug_settings.prop_timing_sync
        # synchronizes the device at every span boundary so device work is
        # attributed to the launching stage (see _ProposeTimer docstring).
        _tm_sync = None
        if self.backend.uses_cupy and getattr(self.debug_settings, "prop_timing_sync", False):
            _tm_sync = self.xp.cuda.runtime.deviceSynchronize
        self._mem_probe = make_probe(
            self.xp,
            self.name,
            context=dict(
                num_proposals=int(self.num_proposals),
                num_band_preload="sized" if self._size_proposal_batches else int(self.num_band_preload),
                num_bands_preload_temp=(
                    "sized" if self._size_tempering_batches else int(self.num_bands_preload_temp)
                ),
            ),
            settings=self.debug_settings,
        )
        self._prop_timer = tm = _ProposeTimer(sync_fn=_tm_sync, probe=self._mem_probe)
        self._track_counter = (
            StoreWindowTrackCounter() if self.stft_store_windows is not None else None
        )

        if self.backend.uses_cupy:
            self.xp.cuda.runtime.setDevice(model.analysis_container_arr.gpus[0])
            # * The level every propose should start from: a fall over the run shows that a move
            # * kept arrays on a card after its propose.
            logger.info(
                "[GB_MEMORY %s] device memory free at the start of the propose: %.2f GiB",
                self.name,
                free_device_bytes(self.xp, model.analysis_container_arr.gpus) / 2**30,
            )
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

        # Check that the dimensions are compatible.
        ntemps, nwalkers, nleaves_max, ndim = state.branches_coords["gb"].shape

        if not self.is_rj_prop and not np.any(state.branches["gb"].inds):
            return state, np.zeros((ntemps, nwalkers), dtype=bool)

        self.nwalkers = nwalkers
        self.ntemps = ntemps

        # Arm the per-band progressive leaf cap (search mode). The cap array
        # lives in ``state.band_info`` (HDF5-persisted); a fresh state
        # carries the -1 sentinel and is armed to ``leaf_cap_settings.start`` here.
        # ``self._band_leaf_cap`` is a live numpy reference: the birth gate
        # in ``_run_rj_step`` reads it and ``_update_band_leaf_caps``
        # mutates it in place.
        self._band_leaf_cap = None
        if self.leaf_cap_settings.enabled and self.is_rj_prop:
            bi = state.sub_states["gb"].band_info
            ensure_leaf_cap_fields(bi, self.num_bands)
            if np.all(bi["band_leaf_cap"] < 0):
                bi["band_leaf_cap"][:] = int(self.leaf_cap_settings.start)
                logger.info(
                    f"{self.name}: armed per-band leaf cap at "
                    f"{int(self.leaf_cap_settings.start)} for {self.num_bands} bands."
                )
            self._band_leaf_cap = bi["band_leaf_cap"]

        # Run any move-specific setup.
        self.setup(model, state.branches)
        self.num_proposals += 1

        # An RJ move without a proposal distribution (e.g. search/refit
        # variants whose setup() has not produced one yet) cannot run. Pure
        # in-model moves don't need one.
        if self.is_rj_prop and self.rj_proposal_distribution is None:
            return state, np.zeros((ntemps, nwalkers), dtype=bool)

        new_state = GFState(state, copy=True)
        assert new_state.log_like is not None

        band_temps = self.xp.asarray(state.sub_states["gb"].band_info["band_temps"].copy())

        self.mempool.free_all_blocks()

        rj_prop = None if not self.is_rj_prop else self.rj_proposal_distribution["gb"]

        # make sure all periodic parameters have been put into their range
        new_state.branches["gb"].coords[:] = self.periodic.wrap(
            {"gb": new_state.branches["gb"].coords[:].reshape(ntemps * nwalkers, nleaves_max, ndim)}
        )["gb"].reshape(ntemps, nwalkers, nleaves_max, ndim)

        # TODO Ask Michael about this print("is this okay for rj? I do not think so, check with below use of gb_inds_in")
        if self.use_prior_removal:  # TODO: make this stronger?
            keep_all_inds = False
        else:
            keep_all_inds = True

        with tm.span("sorter_build"):
            band_sorter = BandSorter(
                new_state.branches["gb"],
                self.band_edges,
                self.band_N_vals,
                force_backend=self.force_backend,
                transform_fn=self.parameter_transforms,
                max_data_store_size=self.max_data_store_size,
                gb=self.gb,
                gb_wdm_comp=self.gb_wdm_comp,
                gb_fd_comp=self.gb_fd_comp,
                gb_stft_comp=self.gb_stft_comp,
                waveform_kwargs=self.waveform_kwargs,
                rj_prop=rj_prop,
                keep_all_inds=keep_all_inds,
                stft_store_windows=self.stft_store_windows,
                verify_buffer=self.debug_settings.verify_buffer,
            )
        # * held Fisher matrices of the sorter rows, read at each row's start-of-propose slot
        self._held_fim_rows = self._load_fim_rows(new_state.branches["gb"], band_sorter)

        # Cold-chain friend table for the group-stretch half of the in-model
        # mix (rebuilt every proposal; cheap sort of the cold-chain f0s).
        if self.stretch_probability > 0.0:
            with tm.span("friend_index"):
                band_sorter.build_friend_index(self.nfriends)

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
            ll_after = model.analysis_container_arr.likelihood()  #  - self.xp.sum(self.xp.log(self.xp.asarray(psd[:2])), axis=(0, 2))).get()

        # print(np.abs(new_state.log_like - ll_after).max())        
        # store_max_diff = np.abs(new_state.log_like[0] - ll_after).max()
        start_diffs = np.abs(new_state.log_like[0] - ll_after)

        check = ll_after - new_state.log_like[0] - start_diffs

        logger.debug(f"Start check: {start_diffs=}, {check=}")
        if not np.abs(check).max() < 1e-4:
            # assert np.abs(check).max() < 1.0
            new_state.log_like[0] = self.check_ll_inject(model, band_sorter)
            #? update start diffs
            start_diffs = np.abs(new_state.log_like[0] - ll_after)

        # print("CHECKING 0:", store_max_diff, self.is_rj_prop)
        # self.check_ll_inject(new_state, verbose=True)
        # assert np.all(start_diffs < 2.0)
        num_active_leaves = new_state.branches["gb"].inds[0].sum(axis=-1) # cold chain only
        logger.info(f"Number of active leaves before proposal: {num_active_leaves}")

        # * ln Z of the resolvability prior at each walker's noise, fixed for this propose. Before the pool flush
        # * below, which frees the step's arrays before the buffers are sized.
        if self.resolvability is not None and self.resolvability.enabled:
            with tm.span("resolvability_z"):
                self.resolvability.update(self, model)

        # ! Every budget of this propose must see the copies of the parent noise rows that the
        # ! buffers read on several devices, so they are made before the first budget reading.
        with tm.span("parent_noise_copies"):
            # * The swap tempering still pairs walkers across cards, so it keeps the copies.
            band_sorter.make_parent_noise_copies(
                model.analysis_container_arr,
                cells_on_walker_cards=(
                    self._cells_on_walker_cards(model.analysis_container_arr) and self.TEMPERING_CROSS_TERMS
                ),
            )

        if self.EMPTY_POOL_BEFORE_PROPOSAL:
            with tm.span("mempool_free"):
                if self.backend.uses_cupy:
                    self.xp.cuda.runtime.deviceSynchronize()
                self.mempool.free_all_blocks()

        card_gpus = getattr(self.gb, "gpus", None) if self.backend.uses_cupy else None
        self._card_record = _CardRecord(self.xp, card_gpus) if card_gpus else None
        if self._card_record is not None:
            with tm.span("card_record"):
                self._card_record.record_start()

        st_prop = time.perf_counter()
        with tm.span("run_proposal"):
            ll_change_log, prop_counts, acc_counts = self.run_proposal(
                model, new_state, band_sorter, band_temps
            )
        et_prop = time.perf_counter()
        
        # Diagnostic: per-temperature alive source counts after run_proposal
        _alive_per_temp_post_prop = [
            int(band_sorter.inds[band_sorter.temp_inds == _t].sum()) for _t in range(ntemps)
        ]
        logger.info(f"Alive sources per temp after run_proposal: {_alive_per_temp_post_prop}")
        logger.info(f"Runtime of {self.name} proposal is {round(et_prop - st_prop,3)} seconds.")

        ll_change_sum = ll_change_log.sum(axis=-1)
        new_state.log_like[0] += asnumpy(ll_change_sum[0])

        # ! THIS HAS CHANGED, WHY and should we be more thourough with checking (domain dependent)?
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
                f"proposal; rebuilding log_like from the residual.{self._track_note()}"
            )
            with tm.span("ll_inject_drift"):
                new_state.log_like[0] = self.check_ll_inject(model, band_sorter)

        # TEMPERING
        self.temperature_control.swaps_accepted = np.zeros(ntemps - 1)
        self.temperature_control.swaps_proposed = np.zeros(ntemps - 1)

        band_swaps_accepted = self.xp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)
        band_swaps_proposed = self.xp.zeros((len(self.band_edges) - 1, self.ntemps - 1), dtype=int)

        if (
            self.temperature_control is not None
            and self.time % 1 == 0
            and self.ntemps > 1
            and self.is_rj_prop
            and self.run_swaps
            # and False
        ):
            st_temp = time.perf_counter()
            # with tm.span("ll_checks"):
            #     ll_before1 = model.analysis_container_arr.likelihood()

            with tm.span("run_tempering"):
                ll_change_sum_temp, band_swaps_accepted, band_swaps_proposed = self.run_tempering(
                    model, new_state, band_sorter, band_temps
                )

            new_state.log_like[0] += asnumpy(ll_change_sum_temp[0])

            with tm.span("ll_checks"):
                ll_after = model.analysis_container_arr.likelihood()
            check = ll_after - new_state.log_like[0] - start_diffs

            logger.debug(f"After tempering check: {start_diffs=}, {check=}")
            drift = float(np.abs(check).max())
            if drift >= 1e-4:
                logger.warning(
                    f"{self.name}: incremental ll drift {drift:.3e} after "
                    f"tempering; rebuilding log_like from the residual.{self._track_note()}"
                )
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

        with tm.span("write_back"):
            self._write_back_state(new_state, band_sorter)

        et_all = time.perf_counter()
        logger.info(f"Full runtime of {self.name} is {round(et_all - st_all, 3)} seconds.")
        num_active_leaves = new_state.branches["gb"].inds[0].sum(axis=-1)
        logger.info(f"Number of active leaves in cold chain after proposal: {num_active_leaves}")

        new_inds = self.xp.asarray(new_state.branches_inds["gb"])
        # ! The copies of the parent noise rows leave the devices with this propose, even if
        # ! something still holds the sorter.
        band_sorter.parent_noise_copies.clear()
        del band_sorter
        with tm.span("mempool_free"):
            self.mempool.free_all_blocks()
        with tm.span("sorter_rebuild"):
            new_band_sorter = BandSorter(
                new_state.branches["gb"],
                self.band_edges,
                self.band_N_vals,
                force_backend=self.force_backend,
                transform_fn=self.parameter_transforms,
                max_data_store_size=self.max_data_store_size,
                gb=self.gb,
                gb_wdm_comp=self.gb_wdm_comp,
                gb_fd_comp=self.gb_fd_comp,
                gb_stft_comp=self.gb_stft_comp,
                waveform_kwargs=self.waveform_kwargs,
                stft_store_windows=self.stft_store_windows,
                verify_buffer=self.debug_settings.verify_buffer,
            )

        # in-model inds will not change
        tmp_freqs_find_bands = self.xp.asarray(new_state.branches_coords["gb"][:, :, :, 1])

        # calculate current band counts
        band_here = (
            self.xp.searchsorted(self.band_edges, tmp_freqs_find_bands.flatten() / 1e3, side="right") - 1
        ).reshape(tmp_freqs_find_bands.shape)

        group_temp_finder = [
            self.xp.repeat(self.xp.arange(ntemps), nwalkers * nleaves_max).reshape(
                ntemps, nwalkers, nleaves_max
            ),
            self.xp.tile(self.xp.arange(nwalkers), (ntemps, nleaves_max, 1)).transpose((0, 2, 1)),
            self.xp.tile(self.xp.arange(nleaves_max), ((ntemps, nwalkers, 1))),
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
        sub = new_state.sub_states["gb"]
        sub.band_info["band_temps"][:] = asnumpy(band_temps)
        sub.band_info["band_num_binaries"][:] = band_info["band_counts"]
        sub.accumulate_proposals(
            asnumpy(prop_counts[0].sum(axis=1).T),
            asnumpy(acc_counts[0].sum(axis=1).T),
            is_rj=True,
        )
        sub.accumulate_proposals(
            asnumpy(prop_counts[1].sum(axis=1).T),
            asnumpy(acc_counts[1].sum(axis=1).T),
            is_rj=False,
        )
        sub.accumulate_swaps(
            asnumpy(band_swaps_proposed), asnumpy(band_swaps_accepted)
        )
        # TODO: check rj numbers

        # new_state.log_like[:] = self.check_ll_inject(new_state)

        with tm.span("mempool_free"):
            self.mempool.free_all_blocks()
        with tm.span("ll_inject_final"):
            new_state.log_like[:] = self.check_ll_inject(model, new_band_sorter)
        # * The rebuild above is the last reader of the data copy; kept, it would take a card's
        # * share of the walkers' data from every other GB move until this move's next propose.
        self.reset_non_gb_linear_data_arr = None

        # Per-band progressive leaf caps advance AFTER the final residual
        # rebuild so the convergence metric sees the accepted state. Only
        # the designated updater move (one RJ move per iteration) advances
        # the counters; every cap-enabled RJ move enforces the gate.
        if self._band_leaf_cap is not None and self.leaf_cap_settings.update:
            self._update_band_leaf_caps(model, new_state, band_info["band_counts"])

        # if self.is_rj_prop:
        #     pass  # print(self.name, "2nd count check:", new_state.branches["gb"].inds.sum(axis=-1).mean(axis=-1), "\nll:", new_state.log_like[0] - orig_store, new_state.log_like[0])

        # new_state.log_prior[:] = model.compute_log_prior_fn(new_state.branches_coords, inds=new_state.branches_inds, supps=new_state.supplemental)
        accepted = np.zeros((ntemps, nwalkers), dtype=bool)

        num_active_sources = new_state.branches["gb"].inds.sum(axis=-1)[0]
        logger.info(f"Current number of active sources in cold chain is {num_active_sources}")

        # ACCEPTANCE RATES for this propose, split RJ vs in-model, cold chain
        # (temp 0) and all-temperature. Nothing logged them before, which made
        # every proposal-machinery A/B unjudgeable -- whether the pure in_model
        # move still earns its place, a changed jump scale, the trust-region
        # gate's cost in rejected candidates. Pure logging; counters already
        # exist.
        try:
            _pc, _ac = asnumpy(prop_counts), asnumpy(acc_counts)

            def _rate(row, cold_only):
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
            # * acceptance of the Fisher jumps per jump scale, cold chain and all temperatures
            scale_counts = asnumpy(self._jump_scale_counts)
            scale_parts = []
            for scale_index, scale in enumerate(asnumpy(self.jump_scales)):
                proposed = scale_counts[0, scale_index]
                accepted_jumps = scale_counts[1, scale_index]
                cold = accepted_jumps[0] / proposed[0] if proposed[0] else float("nan")
                total = accepted_jumps.sum() / proposed.sum() if proposed.sum() else float("nan")
                scale_parts.append(
                    f"{scale:.3f}: cold {cold:.4f} (n={proposed[0]}) "
                    f"all {total:.4f} (n={proposed.sum()})"
                )
            logger.info(
                "[GB_ACCEPT_SCALES %s] Fisher jump scale %s", self.name, "; ".join(scale_parts)
            )
        except Exception as exc:  # never break a propose for a log line
            logger.debug("[GB_ACCEPT %s] skipped: %r", self.name, exc)

        if self._track_counter is not None:
            logger.info(f"{self.name}: {self._track_counter.summary()}")

        # Stage-timing breakdown for this propose (see _ProposeTimer).
        logger.info(
            "[GB_TIMING %s] %s",
            self.name,
            tm.report(time.perf_counter() - st_all),
        )
        if getattr(self, "_card_record", None) is not None:
            logger.info("[GB_CARDS %s] %s", self.name, self._card_record.report())
            self._card_record = None
        if self._mem_probe is not None:
            self._mem_probe.finish()

        self._release_stft_comp_groups()
        # * Nothing reads the incoming state after the propose; kept, it pins a whole sampler state
        # * on the host.
        self.current_state = None
        
        # ! ensuring the memory used by the band buffers gets freed on all devices.
        model.analysis_container_arr.free_gpu_memory()

        return new_state, accepted

    def _track_note(self) -> str:
        """Store-window track count so far, appended to the drift warnings; empty without windows."""
        if self._track_counter is None:
            return ""
        return f" So far this propose, {self._track_counter.summary()}."

    def check_ll_inject(self, model, band_sorter, verbose=False):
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
        """Per-GPU shard copy of ``aca.linear_data_arr``. Returns a list of
        device-local buffers (one per entry in ``aca.linear_data_arr``).
        """
        if aca.gpus is None:
            return [b.copy() for b in aca.linear_data_arr]
        main_gpu = cp.cuda.runtime.getDevice()
        try:
            out = []
            for i, gpu in enumerate(aca.gpus):
                with cp.cuda.Device(int(gpu)):
                    out.append(aca.linear_data_arr[i].copy())
            return out
        finally:
            cp.cuda.runtime.setDevice(main_gpu)

    @staticmethod
    def _restore_linear_data_arr(aca, snapshot):
        """In-place restore of every shard from the matching snapshot entry."""
        if aca.gpus is None:
            for buf, snap in zip(aca.linear_data_arr, snapshot):
                buf[:] = snap[:]
            return
        main_gpu = cp.cuda.runtime.getDevice()
        try:
            for i, gpu in enumerate(aca.gpus):
                with cp.cuda.Device(int(gpu)):
                    aca.linear_data_arr[i][:] = snapshot[i][:]
        finally:
            cp.cuda.runtime.setDevice(main_gpu)

    @property
    def ranks_needed(self):
        if not hasattr(self, "_ranks_needed"):
            raise ValueError("Need to set ranks needed for this class.")

        return self._ranks_needed

    @ranks_needed.setter
    def ranks_needed(self, ranks_needed):
        assert isinstance(ranks_needed, int)
        self._ranks_needed = ranks_needed


class GBSpecialStretchMove(GBSpecialBase):
    """In-model GB move with the band-aware group-stretch / info-matrix mix.

    All machinery lives in :class:`GBSpecialBase`; the cold-chain friend
    table for the group stretch is rebuilt at the top of every ``propose``
    call (see ``build_friend_index``), so no per-iteration setup is needed
    here.
    """

    pass


class GBSpecialRJPriorMove(GBSpecialBase):
    """Reversible-jump GB move that draws proposals from the prior distribution."""
    pass


def gb_search_func(comm, curr, main_rank, class_extra_gpus, class_ranks_list):
    """Worker entry point for ranks dedicated to the GB bulk search.

    # TODO/DOCS: full handshake protocol with ``main_rank``; the body is the
    canonical reference. Worker ranks pin themselves to a GPU, receive
    band-split assignments, run :func:`run_gb_bulk_search`, and report
    back.

    Args:
        comm: MPI communicator.
        curr: Global-fit info object.
        main_rank: Rank that orchestrates the search.
        class_extra_gpus: GPU indices owned by this move class.
        class_ranks_list: Ranks owned by this move class.
    """
    assert comm is not None

    # get current rank and get index into class_ranks_list
    logger.info(f"INSIDE GB search, RANK: {comm.Get_rank()}")
    rank = comm.Get_rank()
    rank_index = class_ranks_list.index(rank)
    if rank_index == 0:
        comm_info = {"process_ranks_for_fit": class_ranks_list}
        logger.info("waiting to send process ranks")
        comm.send(comm_info, dest=main_rank, tag=232342)
        logger.info("sent process ranks")

    fit_each_leaf(rank, curr, main_rank, comm)

def fit_gmm(samples, comm, comm_info):
    """Fit a Gaussian mixture model to per-leaf GB chain samples.

    # TODO/DOCS: cross-rank protocol; mirrors the helper in
    :mod:`lisatools.globalfit.galaxyglobal` but is invoked by worker ranks
    of the GB special move set.
    """

    if len(samples) == 0:
        return None

    keep = np.arange(8)  # array([0, 1, 2, 4, 6, 7])

    if samples.ndim == 4:
        num_keep, num_samp, nwalkers_keep, ndim = samples.shape

        args = []
        for band in range(num_keep):
            args.append(samples[band].reshape(-1, ndim)[:, keep])

    elif samples.ndim == 2:
        max_groups = samples[:, 0].astype(int).max()

        args = []
        for group in np.unique(samples[:, 0].astype(int)):
            keep_samp = samples[:, 0].astype(int) == group
            if keep_samp.sum() > 0:
                if np.any(np.isnan(samples[keep_samp, 3:])) or np.any(
                    np.isinf(samples[keep_samp, 3:])
                ):
                    breakpoint()
                args.append(samples[keep_samp, 3:][:, keep])

    else:
        raise ValueError

    # for debugging
    # args = args[:1000]

    batch = 10000
    breaks = np.arange(0, len(args) + batch, batch)
    logger.info("BREAKS", breaks)
    if len(breaks) == 1:
        breakpoint()
    process_ranks_for_fit = comm_info["process_ranks_for_fit"]
    gmm_info_all = []
    for i in range(len(breaks) - 1):
        start = breaks[i]
        end = breaks[i + 1]
        args_tmp = args[start:end]
        gmm_info = [None for tmp in args_tmp]
        gmm_complete = np.zeros(len(gmm_info), dtype=bool)

        # OPPOSITE
        # send_tags = comm_info["rec_tags"]
        # rec_tags = comm_info["send_tags"]
        outer_iteration = 0
        current_send_arg_index = 0
        current_status = [False for _ in process_ranks_for_fit]

        while np.any(~gmm_complete):
            time.sleep(0.1)
            if current_send_arg_index >= len(args_tmp) and np.all(~np.asarray(current_status)):
                current_send_arg_index = 0

            outer_iteration += 1
            if outer_iteration % 500 == 0:
                logger.info(
                    f"ITERATION: {outer_iteration}, need:",
                    np.sum(~gmm_complete),
                    current_status,
                )

            for proc_i, proc_rank in enumerate(process_ranks_for_fit):
                # time.sleep(0.6)
                if current_status[proc_i]:
                    rec_tag = int(str(proc_rank) + "4545")
                    check_output = comm.irecv(source=proc_rank)

                    if not check_output.get_status():
                        check_output.cancel()
                    else:
                        # first two give some delay for the processor that messes up
                        try:
                            output_info = check_output.wait()
                        except (
                            pickle.UnpicklingError,
                            UnicodeDecodeError,
                            ValueError,
                            OverflowError,
                        ) as e:
                            current_status[proc_i] = False
                            logger.warning("BAD error on return")
                            continue
                        if "BAD" in output_info:
                            current_status[proc_i] = False
                            logger.warning("BAD", output_info["BAD"])
                            continue
                        # print(output_info)

                        arg_index = output_info["arg"]
                        rank_recv = output_info["rank"]
                        output_list = output_info["output"]

                        gmm_info[arg_index] = output_list
                        gmm_complete[arg_index] = True
                        current_status[proc_i] = False

                        if gmm_complete.sum() + 25 > len(args):
                            print(proc_i, current_status)

                if not current_status[proc_i]:
                    while (
                        current_send_arg_index < len(args_tmp)
                        and gmm_complete[current_send_arg_index]
                    ):
                        current_send_arg_index += 1

                    if current_send_arg_index < len(args_tmp):
                        send_info = {
                            "samples": args_tmp[current_send_arg_index],
                            "arg": current_send_arg_index,
                        }
                        # print("sending", process_ranks_for_fit[index_add])
                        send_tag = int(str(proc_rank) + "67676")
                        comm.send(send_info, dest=proc_rank, tag=send_tag)
                        current_status[proc_i] = True

                        current_send_arg_index += 1

        gmm_info_all.append(gmm_info)

    weights = [tmp[0] for tmp in gmm_info]
    means = [tmp[1] for tmp in gmm_info]
    covs = [tmp[2] for tmp in gmm_info]
    invcovs = [tmp[3] for tmp in gmm_info]
    dets = [tmp[4] for tmp in gmm_info]
    mins = [tmp[5] for tmp in gmm_info]
    maxs = [tmp[6] for tmp in gmm_info]

    output = [weights, means, covs, invcovs, dets, mins, maxs]

    return output


def fit_each_leaf(rank, curr, gather_rank, comm):
    """Worker-side helper that fits one GMM per assigned GB leaf."""

    run_process = True

    while run_process:
        try:
            check = comm.recv(source=gather_rank)
        except (
            pickle.UnpicklingError,
            UnicodeDecodeError,
            ValueError,
            OverflowError,
        ) as e:
            # print("BAD BAD ", rank)
            comm.send({"BAD": "receiving issue"}, dest=gather_rank, tag=send_tag)
            continue

        if isinstance(check, str):
            if check == "end":
                run_process = False
            continue

        assert isinstance(check, dict)

        try:
            arg_index = check["arg"]

            # print("INSIDE", rank, arg_index)
            samples = check["samples"]
        except KeyError:
            comm.send({"BAD": "KeyError"}, dest=gather_rank, tag=send_tag)
            continue

        assert isinstance(samples, np.ndarray)

        gmm = GMMFit(samples)
        output_list = [
            gmm.keep_mix.weights_,
            gmm.keep_mix.means_,
            gmm.keep_mix.covariances_,
            np.array(
                [
                    np.linalg.inv(gmm.keep_mix.covariances_[i])
                    for i in range(len(gmm.keep_mix.weights_))
                ]
            ),
            np.array(
                [
                    np.linalg.det(gmm.keep_mix.covariances_[i])
                    for i in range(len(gmm.keep_mix.weights_))
                ]
            ),
            gmm.sample_mins,
            gmm.sample_maxs,
        ]
        comm.send({"output": output_list, "rank": rank, "arg": arg_index}, dest=gather_rank)
    return


def gb_refit_func(comm, curr, main_rank, class_extra_gpus, class_ranks_list):
    """Worker entry point for ranks dedicated to GMM-based GB refits.

    # TODO/DOCS: full protocol; coordinates the per-leaf GMM refits used to
    refresh ``rj_proposal_distribution`` on the GB RJ moves.
    """
    assert comm is not None

    # get current rank and get index into class_ranks_list
    logger.info(f"INSIDE GB refit, RANK: {comm.Get_rank()}")
    rank = comm.Get_rank()
    rank_index = class_ranks_list.index(rank)
    gather_rank = class_ranks_list[0]
    if rank_index == 0:
        split_remainder = 0  # will fix this setup in the future
        num_search = 2
        gpu = class_extra_gpus[0]
        comm_info = {"process_ranks_for_fit": class_ranks_list[1:]}
        # run search here
        # run_gb_bulk_search(gpu, curr, comm, comm_info, main_rank, num_search, split_remainder)
        pass

    else:
        # run GMM fit here
        fit_each_leaf(rank, curr, gather_rank, comm)
        pass


class BayesGMMFit:
    """Variational Bayesian GMM fit to per-leaf GB samples (sklearn ``BayesianGaussianMixture``).

    Stores the per-feature min/max so samples can be transformed in/out of
    a ``[-1, 1]`` GMM basis.

    Args:
        samples_in: 2D NumPy array of GB samples to fit.
    """

    def __init__(self, samples_in):

        assert isinstance(samples_in, np.ndarray)

        run = True
        min_bic = np.inf
        self.sample_mins = sample_mins = samples_in.min(axis=0)
        self.sample_maxs = sample_maxs = samples_in.max(axis=0)

        samples = self.transform_to_gmm_basis(samples_in)

        mixture = BayesianGaussianMixture(
            weight_concentration_prior_type="dirichlet_distribution",
            n_components=60,
            # reg_covar=0,
            # init_params="random",
            max_iter=5000,
            # mean_precision_prior=0.8,
            # random_state=random_state,
        )
        mixture.fit(samples)

        self.keep_mix = mixture

    def transform_to_gmm_basis(self, samples):
        """Map samples from physical to ``[-1, 1]`` GMM basis."""
        return (
            (samples - self.sample_mins[None, :])
            / (self.sample_maxs[None, :] - self.sample_mins[None, :])
        ) * 2 - 1

    def transform_from_gmm_basis(self, samples):
        """Map samples from ``[-1, 1]`` GMM basis back to physical."""
        return (samples + 1.0) / 2.0 * (
            self.sample_maxs[None, :] - self.sample_mins[None, :]
        ) + self.sample_mins[None, :]


from sklearn.mixture import GaussianMixture


class GMMFit:
    """Plain GMM fit to per-leaf GB samples (sklearn ``GaussianMixture``).

    Args:
        samples_in: 2D NumPy array of GB samples to fit.
    """

    def __init__(self, samples_in):

        assert isinstance(samples_in, np.ndarray)

        run = True
        min_bic = np.inf
        self.sample_mins = sample_mins = samples_in.min(axis=0)
        self.sample_maxs = sample_maxs = samples_in.max(axis=0)

        samples = self.transform_to_gmm_basis(samples_in)

        mixture = GaussianMixture(n_components=30, verbose=False, verbose_interval=2)

        mixture.fit(samples)

        # bad = False
        # for n_components in range(1, 31)[-1:]:
        #     if not run:
        #         continue
        #     #fit_gaussian_mixture_model(n_components, samples)
        #     #breakpoint()
        #     try:
        #         mixture = GaussianMixture(n_components=n_components, verbose=False, verbose_interval=2)

        #         mixture.fit(samples)
        #         test_bic = mixture.bic(samples)
        #     except ValueError:
        #         # print("ValueError", samples)
        #         run = False
        #         bad = True
        #         continue
        #     # print(n_components, test_bic)
        #     if test_bic < min_bic:
        #         min_bic = test_bic
        #         keep_mix = mixture
        #         keep_components = n_components

        #     else:
        #         run = False

        #         # print(leaf, n_components - 1, et - st)

        #     """if keep_components >= 9:
        #         new_samples = keep_mix.sample(n_samples=100000)[0]
        #         old_samples = samples
        #         fig = corner.corner(old_samples, hist_kwargs=dict(density=True, color="r"), color="r", plot_datapoints=False, plot_density=False)
        #         corner.corner(new_samples, hist_kwargs=dict(density=True, color="b"), color="b", plot_datapoints=False, plot_contours=True, plot_density=False, fig=fig)
        #         fig.savefig("mix_check.png")
        #         plt.close()
        #         breakpoint()"""

        # if bad:
        #     print("BAD")
        # if keep_components >= 19:
        #     print(keep_components)
        # # output_list = [keep_mix.weights_, keep_mix.means_, keep_mix.covariances_, np.array([np.linalg.inv(keep_mix.covariances_[i]) for i in range(len(keep_mix.weights_))]), np.array([np.linalg.det(keep_mix.covariances_[i]) for i in range(len(keep_mix.weights_))]), sample_mins, sample_maxs]

        self.keep_mix = mixture

    def transform_to_gmm_basis(self, samples):
        """Map samples from physical to ``[-1, 1]`` GMM basis."""
        return (
            (samples - self.sample_mins[None, :])
            / (self.sample_maxs[None, :] - self.sample_mins[None, :])
        ) * 2 - 1

    def transform_from_gmm_basis(self, samples):
        """Map samples from ``[-1, 1]`` GMM basis back to physical."""
        return (samples + 1.0) / 2.0 * (
            self.sample_maxs[None, :] - self.sample_mins[None, :]
        ) + self.sample_mins[None, :]


def gather_gmms(gmms):
    """Pack a list of GMM fits into the dict format expected by :func:`make_gmm`."""
    weights = []
    means = []
    covs = []
    inv_covs = []
    dets = []
    sample_mins = []
    sample_maxs = []

    for gmm in gmms:
        weights.append(gmm.keep_mix.weights_)
        means.append(gmm.keep_mix.means_)
        covs.append(gmm.keep_mix.covariances_)
        inv_covs.append(
            np.array(
                [
                    np.linalg.inv(gmm.keep_mix.covariances_[i])
                    for i in range(len(gmm.keep_mix.weights_))
                ]
            )
        )
        dets.append(
            np.array(
                [
                    np.linalg.det(gmm.keep_mix.covariances_[i])
                    for i in range(len(gmm.keep_mix.weights_))
                ]
            )
        )
        sample_mins.append(gmm.sample_mins)
        sample_maxs.append(gmm.sample_maxs)

    return (weights, means, covs, inv_covs, dets, sample_mins, sample_maxs)


from lisatools.sampling.gmm import vec_fit_gmm_min_bic

# ======================================================================================================================
# The search memory: GMM fits of the F-statistic searches, the counts of the searches and the rule that limits them
# ======================================================================================================================
# It runs no search and uses numpy and the standard library only, so the search move, the split and merge move and the
# recipe can share one object that lives on the host. Its fits are of three kinds, by the input of the search that made
# them: the residual of the best walker (set as a whole after every search that gives a proposal), the data in the reach
# windows around the sources (raw data) and that residual with the window's own sources added back (residual plus
# sources); the last two are added. It saves itself to one file after every change, so a restarted run has its fits and
# its counts.

# Columns of a fit: the sampling columns of the GB branch, as the search's record holds them
FIT_COLUMNS = 8
# What a fit description (a dict handed to set_fits or add_fits) must hold, and what it may hold with its default
_REQUIRED_FIT_ENTRIES = ("weights", "means", "covs", "mins", "maxs", "low_mhz", "high_mhz")
_OPTIONAL_FIT_ENTRIES = {"search_number": 0, "pass_number": 0, "walker": 0, "largest_snr": float("nan"),
                         "threshold": float("nan"), "share": 1.0}


def _read_only(array):
    """The array with its write flag off, so that a fit handed out cannot be changed by its reader."""
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class SearchFit:
    """One Gaussian mixture of one search of one frequency range.

    ``means`` (components, 8) and ``covs`` (components, 8, 8) are in the unit box of the searched range, y = 2 (x - min)
    / (max - min) - 1 per column, with the box corners ``mins`` and ``maxs`` (8,) in sampling units; ``weights``
    (components,) sum to one. ``largest_snr`` is the largest sqrt(2F) of the search's first stage and ``threshold`` the
    gate's threshold on it. ``share`` is the fit's weight relative to the other fits of its kind in its band (1 for
    all: equal). The arrays are read-only. Fits compare by field, not by ``==``.
    """

    kind: str
    band: int
    low_mhz: float
    high_mhz: float
    search_number: int
    pass_number: int
    walker: int
    largest_snr: float
    threshold: float
    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray
    mins: np.ndarray
    maxs: np.ndarray
    share: float = 1.0


class FStatSearchMemory:
    """The fits of the F-statistic searches, the counts of the searches of one kind, and the rule that limits them.

    The memory is bound to the layout of the run once: the edges of the GB bands, the width of one frequency bin (one
    over the span) and the reach window W of each band, all in mHz. A second bind with another layout is an error.

    A restart from an older sampler checkpoint finds the memory as the last run left it, so its fits and counts may be
    newer than the sampler state; that is harmless in the burn-in and has no effect in the kept steps. The search of
    the kind "raw data" is made once in a run, so the memory also keeps a flag for it (``raw_data_searched``).

    Args:
        path: The file the memory saves itself to and loads at the bind; None keeps the memory in memory only.
        resume: True for a run that resumes: the bind then loads the file when it exists. False for a run that starts
            fresh: the bind then raises ValueError when the file exists, so that a file left by an earlier run in the
            same folder cannot seed a new run.
    """

    # The kinds of fit, by the input of the search that made them
    KIND_RESIDUAL = "residual"
    KIND_RAW_DATA = "raw_data"
    KIND_RESIDUAL_PLUS_SOURCES = "residual_plus_sources"
    KINDS = (KIND_RESIDUAL, KIND_RAW_DATA, KIND_RESIDUAL_PLUS_SOURCES)
    # * A search of the kind "residual plus sources" starts only while fewer than this
    # * many searches of that kind are counted within the reach window around the middle of its window
    MAX_SEARCHES_WITHIN_REACH = 5
    # The layout of a restarted run is computed again, so two layouts agree when their numbers agree to this
    LAYOUT_RELATIVE_TOLERANCE = 1e-12
    # The format of the file, stored in it
    FILE_FORMAT = 1

    def __init__(self, path=None, resume=False):
        self.path = None if path is None else os.fspath(path)
        self.resume = bool(resume)
        self._layout = None
        self._counts = None
        self._fits = []
        self._searched = []
        self._version = 0
        self._fixed = False
        self._raw_data_searched = False

    # ==================================================================================================================
    # The layout and the state that can be read
    # ==================================================================================================================

    def bind(self, band_edges_mhz, bin_mhz, window_mhz):
        """Bind the memory to the layout of the run, and load the file at ``path`` when the run resumes.

        Args:
            band_edges_mhz: The edges of the GB bands (number of bands + 1,), increasing.
            bin_mhz: The width of one frequency bin, one over the span.
            window_mhz: The reach window W of each band (number of bands,).

        A second bind with the same layout does nothing. When ``resume`` is True and the file exists, it is loaded; when
        ``resume`` is False and the file exists, the bind raises ValueError naming the file. Raises ValueError also for a
        layout that is not valid, for a second bind with another layout, for a file that was made for another layout, and
        for a file that cannot be read. An error at the first bind leaves the memory not bound; an error at a later bind
        leaves it as it was.
        """
        layout = self._checked_layout(band_edges_mhz, bin_mhz, window_mhz)
        if self._layout is not None:
            self._require_same_layout(layout, "this bind")
            return
        file_exists = self.path is not None and os.path.exists(self.path)
        if file_exists and not self.resume:
            raise ValueError(f"the search memory file {self.path} exists, but this run does not resume: remove the file, "
                             "use another folder, or bind a memory made with resume=True")
        self._layout = layout
        self._counts = np.zeros(self._number_of_bins(), dtype=np.int32)
        if file_exists:
            try:
                self._load()
            except Exception:
                self._layout, self._counts = None, None
                raise

    @property
    def is_bound(self):
        return self._layout is not None

    @property
    def version(self):
        """A number that grows by one with every call of ``set_fits``, ``add_fits`` or ``finish_raw_data_search`` that
        changes the fits; counts, searched ranges and the raw data flag do not change it."""
        return self._version

    @property
    def fixed(self):
        """True from the start of the kept steps: the split and merge's search part is fixed, so the memory takes no new
        fit and starts no new search."""
        return self._fixed

    @property
    def raw_data_searched(self):
        """True once the search of the kind "raw data", which is made once in a run, has ended and its fits are stored.

        The flag is saved with the fits, so a run that resumes knows that the search was made also when it gave no fit.
        """
        return self._raw_data_searched

    @property
    def search_counts(self):
        """A copy of the counts: one integer per frequency bin of the run, the searches of the kind "residual plus
        sources" counted at the bin in the middle of their window."""
        self._require_bound()
        return self._counts.copy()

    @property
    def searched_ranges(self):
        """The searched windows of the kind "residual plus sources", (n, 2) (low, high) in mHz in the order they
        started, whether or not they gave a fit."""
        return np.array(self._searched, dtype=np.float64).reshape(-1, 2)

    def band_of(self, frequency_mhz):
        """The band of each frequency (scalar or array), by the sorter's rule: the band holds its lower edge and not its
        upper edge, and the last edge belongs to the last band. Raises ValueError outside the layout."""
        self._require_bound()
        edges = self._layout["band_edges_mhz"]
        frequency = self._checked_frequency(frequency_mhz)
        return np.minimum(np.searchsorted(edges, frequency, side="right") - 1, edges.size - 2)

    def bin_of(self, frequency_mhz):
        """The frequency bin of each frequency (scalar or array), counted from the first band edge. Raises ValueError
        outside the layout."""
        self._require_bound()
        frequency = self._checked_frequency(frequency_mhz)
        index = np.floor((frequency - self._layout["band_edges_mhz"][0]) / self._layout["bin_mhz"]).astype(np.int64)
        return np.minimum(index, self._counts.size - 1)

    # ==================================================================================================================
    # The fits
    # ==================================================================================================================

    def fix(self):
        """Fix the memory from the start of the kept steps: it takes no new fit and starts no new search from now on, which
        keeps what the split and merge reads the same after a restart. The flag is saved."""
        self._require_bound()
        if not self._fixed:
            self._fixed = True
            self._save()

    def set_fits(self, kind, fits):
        """Set all fits of one kind in one change: remove every stored fit of the kind and store the given list.

        The search move sets the kind "residual" this way after every search that adds to its union, every fit of the
        union with its group's share, so that the memory mirrors the union (:class:`FStatUnion`).

        Args:
            kind: One of ``KINDS``.
            fits: A list of fit descriptions, possibly empty. A description is a dict with ``weights`` (components,),
                ``means`` (components, 8) and ``covs`` (components, 8, 8) in the unit box; ``mins`` and ``maxs`` (8,),
                the corners of that box in sampling units, with maxs above mins; ``low_mhz`` and ``high_mhz``, the
                searched range, whose middle gives the band of the fit; and optionally ``search_number``,
                ``pass_number``, ``walker``, ``largest_snr`` and ``threshold``, what the search reports about itself,
                and ``share``, the fit's weight relative to the other fits of its kind in its band (positive, 1 by
                default).

        The version grows by one and the file is written once when anything changed; nothing changes when the kind had
        no fit and the list is empty. Returns True when the memory took the list and False when it is fixed. Every
        description is checked before anything changes and its arrays are copied. Raises ValueError for an unknown
        kind, a description with an entry missing or unknown, an array of the wrong shape or with a value that is not
        finite, a box without width, or a range outside the layout.
        """
        self._require_bound()
        new_fits = self._checked_fits(kind, fits)
        if self._fixed:
            return False
        kept = [fit for fit in self._fits if fit.kind != kind]
        if len(kept) == len(self._fits) and not new_fits:
            return True
        self._fits = kept + new_fits
        self._version += 1
        self._save()
        return True

    def add_fits(self, kind, fits):
        """Add several fits of one kind in one change: the fits of all windows and passes of one search call.

        The arguments and checks are those of ``set_fits``, which describes a fit; the fits already stored stay. The
        version grows by one and the file is written once; an empty list changes nothing. Returns True when the memory
        took the list and False when it is fixed.
        """
        self._require_bound()
        new_fits = self._checked_fits(kind, fits)
        if self._fixed:
            return False
        if new_fits:
            self._fits += new_fits
            self._version += 1
            self._save()
        return True

    def finish_raw_data_search(self, fits):
        """Add the fits of the kind "raw data" and record that this search was made, in one change and one file write.

        The search of this kind is made once in a run. The fits and the flag ``raw_data_searched`` are saved together,
        so a kill leaves both or neither, and a run that resumes knows that the search was made also when it gave no
        fit (``fits`` may be empty). The arguments and checks are those of ``add_fits``. The version grows by one when
        ``fits`` is not empty. Returns True when the memory took the list and False when it is fixed. Raises
        RuntimeError when the search was already recorded.
        """
        self._require_bound()
        new_fits = self._checked_fits(self.KIND_RAW_DATA, fits)
        if self._fixed:
            return False
        if self._raw_data_searched:
            raise RuntimeError("the search of the kind raw data was already recorded")
        self._fits += new_fits
        self._raw_data_searched = True
        if new_fits:
            self._version += 1
        self._save()
        return True

    def screen_fits(self, kind, fits):
        """Apply the memory's own check to each fit description alone, and change nothing.

        ``set_fits``, ``add_fits`` and ``finish_raw_data_search`` check a whole list and raise ValueError for the
        first description that fails. A caller that wants to store the good ones and leave the others out asks here
        first; the rule stays in one place, ``_checked_fit``, which this method calls for each description.

        Args:
            kind: One of ``KINDS``.
            fits: A list of fit descriptions, as ``set_fits`` takes them.

        Returns ``(accepted, refused)``: ``accepted`` holds the descriptions that pass, the very objects, in the order
        given; ``refused`` holds a ``(position, reason)`` for each description that fails, with its position in
        ``fits`` and the message of the ValueError that ``add_fits`` raises for it. The call changes no state and writes
        no file, also when the memory is fixed. Raises ValueError for an unknown kind and RuntimeError when the memory
        is not bound.
        """
        self._require_bound()
        # an unknown kind is a mistake of the caller, refused as in the other calls, and not a flawed description
        self._checked_fits(kind, [])
        accepted, refused = [], []
        for position, description in enumerate(fits):
            try:
                self._checked_fit(kind, description)
            except ValueError as error:
                refused.append((position, str(error)))
            else:
                accepted.append(description)
        return accepted, refused

    def fits(self, band=None, kind=None):
        """The stored fits, in the order they were added, as a list of ``SearchFit``; only those of ``band`` and
        of ``kind`` when given."""
        return [fit for fit in self._fits
                if (band is None or fit.band == band) and (kind is None or fit.kind == kind)]

    def count_fits(self, band, kind):
        """The number of fits of ``kind`` in ``band``."""
        return len(self.fits(band=band, kind=kind))

    def combined(self, band, weights_by_kind):
        """One mixture of a band from the fits of chosen kinds, in one unit box that spans them.

        Args:
            band: The band.
            weights_by_kind: A dict from kind to the weight of that kind, in the order the components are to follow. The
                weight of a kind is shared among the fits of that kind in the band in proportion to their ``share``
                (equally when all are 1), and a kind without a fit gives its weight to the others: the shares are
                divided by their total.

        Returns a dict with ``weights`` (components,), ``means`` (components, 8), ``covs`` (components, 8, 8), ``mins``
        and ``maxs`` (8,), the components of the kinds in the order of the dict and, within a kind, in the order the fits
        were added; or None when no chosen kind has a fit in the band. Raises ValueError for an unknown kind or a weight
        that is negative or not finite.
        """
        chosen, shares = [], []
        for kind, weight in weights_by_kind.items():
            if kind not in self.KINDS:
                raise ValueError(f"unknown kind {kind!r}; the kinds are {list(self.KINDS)}")
            if not np.isfinite(weight) or weight < 0.0:
                raise ValueError(f"the weight of kind {kind!r} must be finite and not negative, not {weight}")
            of_kind = self.fits(band=band, kind=kind)
            if weight == 0.0 or not of_kind:
                continue
            chosen += of_kind
            kind_total = sum(fit.share for fit in of_kind)
            shares += [weight * fit.share / kind_total for fit in of_kind]
        if not chosen:
            return None
        total = sum(shares)
        return self.combine_fits(chosen, [share / total for share in shares])

    @staticmethod
    def combine_fits(fits, shares):
        """The mixture of several fits of one band in the box that spans them, the shares of the fits as the weight
        of each fit's components.

        Each fit's means are taken to sampling units and back into the spanning box, a mean by the map between the two
        boxes and a covariance by the ratio of the half widths on both sides. Nothing else changes, so the combined
        mixture is the weighted union of the fits' mixtures. Args: ``fits``, a list of ``SearchFit``, and ``shares``, one
        per fit, summing to one. Returns the dict of ``combined``. Raises ValueError for a spanning box without width.
        """
        mins = np.min([fit.mins for fit in fits], axis=0)
        maxs = np.max([fit.maxs for fit in fits], axis=0)
        half = 0.5 * (maxs - mins)
        if np.any(half <= 0.0):
            raise ValueError(f"the spanning box has no width in the columns {np.flatnonzero(half <= 0.0).tolist()}")
        weights, means, covariances = [], [], []
        for fit, share in zip(fits, shares):
            source_half = 0.5 * (fit.maxs - fit.mins)
            # A component in sampling units, then in the spanning box: an affine map per column, so a covariance
            # scales by the ratio of the half widths on both sides
            sampling_means = fit.mins + (fit.means + 1.0) * source_half
            means.append((sampling_means - mins) / half - 1.0)
            ratio = source_half / half
            covariances.append(fit.covs * ratio[None, :, None] * ratio[None, None, :])
            weights.append(share * fit.weights / fit.weights.sum())
        return {"weights": np.concatenate(weights), "means": np.concatenate(means), "covs": np.concatenate(covariances),
                "mins": mins, "maxs": maxs}

    # ==================================================================================================================
    # The counts and the searched ranges of the kind "residual plus sources"
    # ==================================================================================================================

    def search_count_within_reach(self, frequency_mhz):
        """The searches counted within the reach window around a frequency: the counts of the bins from f - W to f + W,
        with W the reach window of the band of that frequency. Returns an int."""
        self._require_bound()
        edges = self._layout["band_edges_mhz"]
        frequency = float(frequency_mhz)
        reach = float(self._layout["window_mhz"][self.band_of(frequency)])
        first = self.bin_of(max(frequency - reach, edges[0]))
        last = self.bin_of(min(frequency + reach, edges[-1]))
        return int(self._counts[first:last + 1].sum())

    def start_window_searches(self, windows):
        """Ask to start searches of the kind "residual plus sources" in several windows, and count those that may start.

        The windows are taken in order, each by the limit: a search may start only while fewer than
        ``MAX_SEARCHES_WITHIN_REACH`` searches are counted within the reach window around the middle of its window, the
        searches started earlier in this call included. A search that starts adds one to the count of the bin at the
        middle and keeps the window in the searched ranges, whether or not it gives a fit. The file is written once for
        the call, when a search started.

        Args:
            windows: The low and high end of each window in mHz, (n, 2), a list of pairs or an array.

        Returns a boolean array of length n, True where the search may start. A fixed memory starts none and changes
        nothing. Every window is checked before anything changes; raises ValueError for a window that is not a pair,
        is empty, or lies outside the layout.
        """
        self._require_bound()
        edges = self._layout["band_edges_mhz"]
        try:
            checked = [(float(low), float(high)) for low, high in windows]
        except (TypeError, ValueError) as error:
            raise ValueError(f"windows must be pairs of a low and a high end in mHz: {error}") from error
        for low, high in checked:
            if not (edges[0] <= low < high <= edges[-1]):
                raise ValueError(f"the window {low} to {high} mHz is empty or outside the layout "
                                 f"{edges[0]} to {edges[-1]} mHz")
        started = np.zeros(len(checked), dtype=bool)
        if self._fixed:
            return started
        for position, (low, high) in enumerate(checked):
            middle = 0.5 * (low + high)
            if self.search_count_within_reach(middle) < self.MAX_SEARCHES_WITHIN_REACH:
                self._counts[self.bin_of(middle)] += 1
                self._searched.append((low, high))
                started[position] = True
        if started.any():
            self._save()
        return started

    def would_start_window_searches(self, windows):
        """The answer of ``start_window_searches`` without a change: which windows the limit would let start.

        The call takes the windows in order and counts those that would start, as ``start_window_searches`` does, and
        changes no count, no range, no file and no version. A caller can then search first and register afterwards,
        so that a search that is cut short leaves nothing registered. The arguments, the checks and the result are
        those of ``start_window_searches``.
        """
        self._require_bound()
        # The same code on a copy that shares the fits, which it does not change, and has no file to write
        probe = type(self).__new__(type(self))
        probe.__dict__.update(self.__dict__, path=None, _counts=self._counts.copy(), _searched=list(self._searched))
        return probe.start_window_searches(windows)

    def outside_searched_ranges(self, frequencies_mhz):
        """Which frequencies lie in no searched range of the kind "residual plus sources" (the ends of a range count as
        inside). Returns a boolean array of the shape of the input."""
        frequencies = np.asarray(frequencies_mhz, dtype=np.float64)
        inside = np.zeros(frequencies.shape, dtype=bool)
        for low, high in self._searched:
            inside |= (frequencies >= low) & (frequencies <= high)
        return ~inside

    # ==================================================================================================================
    # The checks of what comes in
    # ==================================================================================================================

    def _require_bound(self):
        if self._layout is None:
            raise RuntimeError("the memory is not bound to a layout: call bind first")

    def _number_of_bins(self):
        span = self._layout["band_edges_mhz"][-1] - self._layout["band_edges_mhz"][0]
        return int(np.ceil(span / self._layout["bin_mhz"]))

    def _checked_frequency(self, frequency_mhz):
        frequency = np.asarray(frequency_mhz, dtype=np.float64)
        edges = self._layout["band_edges_mhz"]
        if np.any(frequency < edges[0]) or np.any(frequency > edges[-1]) or not np.all(np.isfinite(frequency)):
            raise ValueError(f"a frequency lies outside the layout, {edges[0]} to {edges[-1]} mHz")
        return frequency

    @staticmethod
    def _checked_layout(band_edges_mhz, bin_mhz, window_mhz):
        edges = np.array(band_edges_mhz, dtype=np.float64)
        windows = np.array(window_mhz, dtype=np.float64)
        bin_width = float(bin_mhz)
        if edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
            raise ValueError("band_edges_mhz must be one-dimensional, finite, increasing and hold at least two edges")
        if windows.shape != (edges.size - 1,) or not np.all(np.isfinite(windows)) or np.any(windows <= 0.0):
            raise ValueError(f"window_mhz must hold one positive window for each of the {edges.size - 1} bands")
        if not np.isfinite(bin_width) or bin_width <= 0.0:
            raise ValueError(f"bin_mhz must be positive, not {bin_mhz}")
        return {"band_edges_mhz": edges, "bin_mhz": bin_width, "window_mhz": windows}

    def _require_same_layout(self, layout, what):
        """Raises ValueError unless ``layout`` agrees with the bound layout, naming what differs."""
        tolerance = self.LAYOUT_RELATIVE_TOLERANCE
        differing = []
        for name in ("band_edges_mhz", "window_mhz"):
            first, second = self._layout[name], layout[name]
            if first.shape != second.shape or not np.allclose(first, second, rtol=tolerance, atol=0.0):
                differing.append(f"{name} ({first.size} against {second.size} values)")
        if not np.isclose(self._layout["bin_mhz"], layout["bin_mhz"], rtol=tolerance, atol=0.0):
            differing.append(f"bin_mhz ({self._layout['bin_mhz']} against {layout['bin_mhz']})")
        if differing:
            raise ValueError(f"the layout of {what} differs from the bound layout in: {', '.join(differing)}")

    def _checked_fits(self, kind, fits):
        """The fits of a list of descriptions as ``SearchFit``, all checked, or ValueError."""
        if kind not in self.KINDS:
            raise ValueError(f"unknown kind {kind!r}; the kinds are {list(self.KINDS)}")
        return [self._checked_fit(kind, description) for description in fits]

    def _checked_fit(self, kind, description):
        if not hasattr(description, "keys"):
            raise ValueError(f"a fit description must be a dict, not {type(description).__name__}")
        missing = [name for name in _REQUIRED_FIT_ENTRIES if name not in description]
        unknown = [name for name in description if name not in _REQUIRED_FIT_ENTRIES and name not in _OPTIONAL_FIT_ENTRIES]
        if missing or unknown:
            raise ValueError(f"a fit description lacks the entries {missing} and has the unknown entries {unknown}")
        entries = {**_OPTIONAL_FIT_ENTRIES, **description}
        low_mhz, high_mhz = entries["low_mhz"], entries["high_mhz"]
        arrays = [np.array(entries[name], dtype=np.float64) for name in ("weights", "means", "covs", "mins", "maxs")]
        weights, means, covs, mins, maxs = arrays
        count = weights.shape[0] if weights.ndim == 1 else 0
        if (count < 1 or means.shape != (count, FIT_COLUMNS) or covs.shape != (count, FIT_COLUMNS, FIT_COLUMNS)
                or mins.shape != (FIT_COLUMNS,) or maxs.shape != (FIT_COLUMNS,)):
            raise ValueError(f"a fit needs weights (c,), means (c, {FIT_COLUMNS}), covs (c, {FIT_COLUMNS}, "
                             f"{FIT_COLUMNS}), mins and maxs ({FIT_COLUMNS},); got {weights.shape}, {means.shape}, "
                             f"{covs.shape}, {mins.shape}, {maxs.shape}")
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("a fit must hold finite values only")
        if np.any(weights < 0.0) or weights.sum() <= 0.0:
            raise ValueError("the weights of a fit must not be negative and must have a positive sum")
        if np.any(maxs <= mins):
            raise ValueError("the box of a fit needs maxs above mins in every column")
        if not (self._layout["band_edges_mhz"][0] <= low_mhz < high_mhz <= self._layout["band_edges_mhz"][-1]):
            raise ValueError(f"the searched range {low_mhz} to {high_mhz} mHz is empty or outside the layout")
        share = float(entries["share"])
        if not (np.isfinite(share) and share > 0.0):
            raise ValueError(f"the share of a fit must be positive and finite, not {share}")
        band = int(self.band_of(0.5 * (low_mhz + high_mhz)))
        return SearchFit(kind=kind, band=band, low_mhz=float(low_mhz), high_mhz=float(high_mhz),
                         search_number=int(entries["search_number"]), pass_number=int(entries["pass_number"]),
                         walker=int(entries["walker"]), largest_snr=float(entries["largest_snr"]),
                         threshold=float(entries["threshold"]), share=share,
                         **{name: _read_only(array) for name, array in
                            zip(("weights", "means", "covs", "mins", "maxs"), arrays)})

    # ==================================================================================================================
    # The file
    # ==================================================================================================================

    def _state_arrays(self):
        """The whole state as arrays (no pickles): the layout, the counts, the searched ranges, and the fits padded to the
        largest number of components with NaN, as the search's record pads its bands."""
        fits = self._fits
        most = max((fit.weights.size for fit in fits), default=0)
        padded = {"fit_weights": np.full((len(fits), most), np.nan),
                  "fit_means": np.full((len(fits), most, FIT_COLUMNS), np.nan),
                  "fit_covs": np.full((len(fits), most, FIT_COLUMNS, FIT_COLUMNS), np.nan)}
        for index, fit in enumerate(fits):
            count = fit.weights.size
            padded["fit_weights"][index, :count] = fit.weights
            padded["fit_means"][index, :count] = fit.means
            padded["fit_covs"][index, :count] = fit.covs
        return {
            "file_format": np.array(self.FILE_FORMAT), "version": np.array(self._version), "fixed": np.array(self._fixed),
            "raw_data_searched": np.array(self._raw_data_searched),
            "band_edges_mhz": self._layout["band_edges_mhz"], "bin_mhz": np.array(self._layout["bin_mhz"]),
            "window_mhz": self._layout["window_mhz"], "counts": self._counts, "searched_ranges": self.searched_ranges,
            "fit_kinds": np.array([fit.kind for fit in fits], dtype="U32"),
            "fit_bands": np.array([fit.band for fit in fits], dtype=np.int64),
            "fit_low_mhz": np.array([fit.low_mhz for fit in fits], dtype=np.float64),
            "fit_high_mhz": np.array([fit.high_mhz for fit in fits], dtype=np.float64),
            "fit_search_numbers": np.array([fit.search_number for fit in fits], dtype=np.int64),
            "fit_pass_numbers": np.array([fit.pass_number for fit in fits], dtype=np.int64),
            "fit_walkers": np.array([fit.walker for fit in fits], dtype=np.int64),
            "fit_largest_snr": np.array([fit.largest_snr for fit in fits], dtype=np.float64),
            "fit_thresholds": np.array([fit.threshold for fit in fits], dtype=np.float64),
            "fit_shares": np.array([fit.share for fit in fits], dtype=np.float64),
            "fit_component_counts": np.array([fit.weights.size for fit in fits], dtype=np.int64),
            "fit_mins": np.array([fit.mins for fit in fits], dtype=np.float64).reshape(len(fits), FIT_COLUMNS),
            "fit_maxs": np.array([fit.maxs for fit in fits], dtype=np.float64).reshape(len(fits), FIT_COLUMNS),
            **padded,
        }

    @staticmethod
    def _state_keys():
        """The names of the arrays a file must hold."""
        return ("version", "fixed", "band_edges_mhz", "bin_mhz", "window_mhz", "counts", "searched_ranges", "fit_kinds",
                "fit_bands", "fit_low_mhz", "fit_high_mhz", "fit_search_numbers", "fit_pass_numbers", "fit_walkers",
                "fit_largest_snr", "fit_thresholds", "fit_component_counts", "fit_mins", "fit_maxs", "fit_weights",
                "fit_means", "fit_covs")

    def _save(self):
        """Write the state to ``path`` under a temporary name and rename it over the file, so that a reader or a crash
        never sees half a file. Does nothing without a path."""
        if self.path is None:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        temporary = self.path + ".tmp"
        with open(temporary, "wb") as handle:
            np.savez_compressed(handle, **self._state_arrays())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)

    def _load(self):
        """Read the file into the state. Raises ValueError for a file that cannot be read, of another format or made for
        another layout; the state is changed only when the whole file is valid."""
        try:
            with np.load(self.path, allow_pickle=False) as stored:
                arrays = {key: stored[key] for key in stored.files}
        except Exception as error:
            raise ValueError(f"cannot read the search memory file {self.path}: {error}") from error
        if int(arrays.get("file_format", -1)) != self.FILE_FORMAT:
            raise ValueError(f"{self.path} has file format {arrays.get('file_format')}, expected {self.FILE_FORMAT}")
        missing = [key for key in self._state_keys() if key not in arrays]
        if missing:
            raise ValueError(f"{self.path} lacks the entries {missing}")
        layout = self._checked_layout(arrays["band_edges_mhz"], arrays["bin_mhz"], arrays["window_mhz"])
        self._require_same_layout(layout, f"the file {self.path}")
        counts = arrays["counts"].astype(np.int32)
        if counts.shape != self._counts.shape:
            raise ValueError(f"{self.path} holds {counts.size} counts, the layout has {self._counts.size} bins")
        fits = []
        # * a file written before the shares existed has none: every fit had the same share then
        shares = arrays.get("fit_shares", np.ones(arrays["fit_kinds"].size))
        for index in range(arrays["fit_kinds"].size):
            count = int(arrays["fit_component_counts"][index])
            fits.append(SearchFit(
                kind=str(arrays["fit_kinds"][index]), band=int(arrays["fit_bands"][index]),
                low_mhz=float(arrays["fit_low_mhz"][index]), high_mhz=float(arrays["fit_high_mhz"][index]),
                search_number=int(arrays["fit_search_numbers"][index]), pass_number=int(arrays["fit_pass_numbers"][index]),
                walker=int(arrays["fit_walkers"][index]), largest_snr=float(arrays["fit_largest_snr"][index]),
                threshold=float(arrays["fit_thresholds"][index]), share=float(shares[index]),
                weights=_read_only(arrays["fit_weights"][index, :count].copy()),
                means=_read_only(arrays["fit_means"][index, :count].copy()),
                covs=_read_only(arrays["fit_covs"][index, :count].copy()),
                mins=_read_only(arrays["fit_mins"][index].copy()), maxs=_read_only(arrays["fit_maxs"][index].copy())))
        self._counts, self._fits = counts, fits
        self._searched = [(float(low), float(high)) for low, high in arrays["searched_ranges"]]
        self._version, self._fixed = int(arrays["version"]), bool(arrays["fixed"])
        # a file written before the flag existed has no key, and no raw data search was recorded then
        self._raw_data_searched = bool(arrays["raw_data_searched"]) if "raw_data_searched" in arrays else False


# ======================================================================================================================
# The F-statistic RJ move: births from an F-statistic search of the bands on the STFT/DFFR response
# ======================================================================================================================


# The levels of GBFStatSettings.save_search_records
FSTAT_RECORD_LEVELS = ("none", "summary", "full")
# The rules that pick the cold walker whose residual a search of GBFStatRJMove reads
FSTAT_SEARCH_WALKERS = ("random", "max_ll")


@dataclass
class GBFStatSettings:
    """Settings of :class:`GBFStatRJMove`: its search of the bands, the search's schedule and what a search writes.

    The defaults are the reviewed values, from the study on a benchmark group of 11 bands near 2.83 mHz
    (``docs/gb/fstat_move/results.md``); the searched walker comes from the gate test of the accumulated union in the
    sampling-example harness (2026-12-16), the gate's target from two band runs at the targets 6.5 and 5.5 (2026-12-17).
    """

    # Walkers of each band's sampler, in both stages
    nwalkers: int = 32
    # Stage 1, the F-statistic over f0, fdot and the sky: the start ladder (coldest first; Eryn adapts it per band with
    # its ends kept), the burn-in and the stored steps
    betas_1: tuple[float, ...] = (1.0, 0.5, 0.25, 0.12, 0.05, 0.0)
    burn_1: int = 500
    nsteps_1: int = 300
    # Stage 2, the full likelihood over every column, as stage 1: production's spacing 1.2^-k cut to 12 temperatures
    # with T = 10 on top, a fixed ladder rather than the run's own
    betas_2: tuple[float, ...] = tuple(float(1.2**-power) for power in range(11)) + (0.1,)
    burn_2: int = 400
    nsteps_2: int = 500
    # The gate's effective-SNR target on the searched walker's noise (cut on the largest stored sqrt(2F): 6.18 at
    # 32 walkers x 300 steps)
    snr_eff_threshold: float = 5.5
    # The foreground's inflation of the noise PSD below shutoff_high_frequency_threshold: the target there is
    # snr_eff_threshold / sqrt(galfor_inflation_factor); 1 keeps one target in every band
    galfor_inflation_factor: float = 1.0
    # Two separate shutoffs (Hz): a band wholly above the high threshold or wholly below the low threshold is shut off
    # after shutoff_band_iteration searches in a row without a detection; None turns that shutoff off. The gate also
    # reads the high threshold as the foreground's upper edge, below which its target is lower (None: no band below)
    shutoff_high_frequency_threshold: Optional[float] = 6e-3
    shutoff_low_frequency_threshold: Optional[float] = 6e-4
    # Searches in a row without a detection after which a band in a shutoff range is shut off
    shutoff_band_iteration: int = 2
    # Proposes of the move from one search to the next; between searches the union's proposal stays
    search_interval: int = 1
    # The cold walker whose residual a search reads: "random" (drawn uniformly at each search) or "max_ll" (the
    # highest likelihood)
    search_walker: str = "random"
    # Eryn's progress bar for each stage's band samplers: one bar of its burn-in and stored steps over all bands
    progress: bool = True
    # What each search saves to output_dir: "none", "summary" (per-band values, the mixtures, the times) or "full"
    # (also the chains, megabytes per search on tens of bands)
    save_search_records: str = "none"
    # Folder of the search log (fstat_search.log) and of the saved records; the recipe builders fill
    # <run>_artifacts/fstat_search/, and None writes neither
    output_dir: Optional[str] = None

    def __post_init__(self):
        # * The value rules live here, so a config layer that builds the settings checks them at load.
        interval = self.search_interval
        if isinstance(interval, bool) or int(interval) != interval or interval < 1:
            raise ValueError(f"fstat_settings: search_interval must be a positive integer, not {interval}")
        if self.save_search_records not in FSTAT_RECORD_LEVELS:
            raise ValueError(
                f"fstat_settings: save_search_records must be one of {list(FSTAT_RECORD_LEVELS)}, not "
                f"{self.save_search_records!r}"
            )
        if self.search_walker not in FSTAT_SEARCH_WALKERS:
            raise ValueError(
                f"fstat_settings: search_walker must be one of {list(FSTAT_SEARCH_WALKERS)}, not {self.search_walker!r}"
            )
        if not float(self.galfor_inflation_factor) > 0.0:
            raise ValueError(
                f"fstat_settings: galfor_inflation_factor must be positive, not {self.galfor_inflation_factor}"
            )
        low_edge, high_edge = self.shutoff_low_frequency_threshold, self.shutoff_high_frequency_threshold
        if low_edge is not None and high_edge is not None and not float(low_edge) < float(high_edge):
            raise ValueError(
                f"fstat_settings: shutoff_low_frequency_threshold ({low_edge}) must lie below "
                f"shutoff_high_frequency_threshold ({high_edge})"
            )


class FStatSearchBase:
    """The columns, constants and static math of the F-statistic search: the start draws, the amplitudes and their map to
    the extrinsic parameters, the gate, the theta rows, the samplers and the mixture fit.

    :class:`FStatResidualSearch`, which runs the search, and :class:`GBFStatRJMove`, which keeps these names as its own
    class attributes, both inherit it. It has no constructor and holds no state. Points are in the GB sampling basis, with
    the columns ``COL_*``.
    """

    # Sampling columns of the GB branch: ln A, f0 (mHz), fdot, phi0, cos iota, psi, lam, sin beta
    COL_LN_AMP, COL_F0, COL_FDOT, COL_PHI0, COL_COS_IOTA, COL_PSI, COL_LAM, COL_SIN_BETA = range(8)
    NDIM = 8
    # Columns of the waveform rows (amp, f0 in Hz, fdot, fddot, phi0, iota, psi, lam, beta) that the maximizers set
    PHYS_AMP, PHYS_PHI0, PHYS_IOTA, PHYS_PSI = 0, 4, 5, 6
    # Stage 1 samples the columns the F-statistic depends on; it maximizes the other four analytically
    SAMPLED_COLUMNS = (COL_F0, COL_FDOT, COL_LAM, COL_SIN_BETA)
    # The mixture's periodic columns, theta+ in phi0's column, theta- in psi's and lam, with their periods
    GMM_PERIODIC = {COL_PHI0: 2.0 * np.pi, COL_PSI: 2.0 * np.pi, COL_LAM: 2.0 * np.pi}
    # The component counts that vec_fit_gmm_min_bic tries and the draws its BIC is scored on
    GMM_MIN_COMPONENTS, GMM_MAX_COMPONENTS, GMM_BIC_DRAWS = 1, 30, 5000
    # * The mixture fit runs in chunks of bands that fit the free device memory minus 1 GiB or 5 % of the device (the
    # * larger), from an estimate of 12 working arrays of (samples x components) doubles per band
    GMM_HEADROOM_BYTES = 2**30
    GMM_HEADROOM_FRACTION = 0.05
    GMM_WORK_ARRAYS = 12
    # The likelihood value of a row that is not scored, as the band engine writes it
    REJECTED_LL = -1e300
    # * With one source in a band, maximizing the four amplitudes and the four sampled columns puts the stage-1 peak of
    # * 2F at rho_eff^2 + 8; the stored cold samples lie a chi2(4) drop below the peak
    GATE_PEAK_OFFSET = 8.0
    GATE_DROP_DOF = 4
    # Upper-triangle order of the F-statistic overlaps (numpy.triu_indices(4))
    TRIU = np.triu_indices(4)
    # The record's arrays with a steps or walkers axis, which only save_search_records "full" keeps
    CHAIN_KEYS = (
        "stage1_cold_fstat", "stage1_last_cold", "stage2_start", "stage2_start_fstat", "stage2_start_replaced",
        "stage2_cold_coords", "stage2_cold_ll",
    )
    SEARCH_LOG_NAME = "fstat_search.log"

    # ==================================================================================================================
    # Eryn's samplers of the search and the mixture fit
    # ==================================================================================================================

    @staticmethod
    def run_band_samplers(log_like_fn, start, prior_container, transform, gibbs_mask, periodic, burn, nsteps, betas,
                          record_cold_coords=False, progress=True, use_gpu=False):
        """One Eryn EnsembleSampler with one independent sampler per band; keeps the cold chain only.

        ``start`` is (n_bands, ntemps, nwalkers, 8) and ``betas`` the start ladder (coldest first, the same for every
        band), which Eryn adapts per sampler with its ends kept. The sampler stores nothing, since every temperature of
        a full-band search would be large and only the cold rows serve. ``progress`` shows Eryn's progress bar over the
        burn + nsteps steps. ``use_gpu`` runs Eryn's stretch proposal on the card; its random draws then come from
        CuPy's global generator, which the GB moves seed from the run seed when they are built, and not from the
        sampler's own generator. The default keeps the proposal on the host. Returns ``cold_ll`` (n_bands, nsteps,
        nwalkers), ``last_cold`` (n_bands, nwalkers, 8), ``cold_coords`` (n_bands, nsteps, nwalkers, 8) when asked, the
        cold acceptance and the swap acceptance per band, the adapted ladders and the wall time.
        """
        n_bands, ntemps, nwalkers, ndim = start.shape
        gibbs_mask = np.asarray(gibbs_mask, dtype=bool).reshape(1, ndim)
        betas = np.asarray(betas, dtype=float)
        if betas.shape != (ntemps,):
            raise ValueError(f"the ladder has {betas.shape} betas, the start {ntemps} temperatures")
        # the default keeps the original call, so that a caller that wraps StretchMove sees no new keyword
        stretch_move = (StretchMove(gibbs_sampling_setup=("gb", gibbs_mask), use_gpu=True) if use_gpu
                        else StretchMove(gibbs_sampling_setup=("gb", gibbs_mask)))
        sampler = EnsembleSampler(
            nwalkers, ndim, log_like_fn, {"gb": prior_container},
            tempering_kwargs=dict(betas=betas) if ntemps > 1 else {},
            branch_names=["gb"], nleaves_max=1,
            moves=stretch_move,
            vectorize=True, periodic=periodic, nsamplers=n_bands,
            prior_transform_fn={"gb": transform}, track_moves=False,
        )
        state = State({"gb": start[:, :, :, None, :].copy()}, nsamplers=n_bands)
        # row s * ntemps of Eryn's folded leading axis is the cold chain of sampler s
        cold_rows = np.arange(n_bands) * ntemps
        cold_ll = np.zeros((n_bands, nsteps, nwalkers))
        cold_coords = np.zeros((n_bands, nsteps, nwalkers, ndim)) if record_cold_coords else None
        swaps_accepted = np.zeros((n_bands, max(ntemps - 1, 0)))
        time_start = time.perf_counter()
        for step, state in enumerate(sampler.sample(state, iterations=burn + nsteps, store=False, progress=progress)):
            if ntemps > 1:
                swaps_accepted += np.reshape(sampler.temperature_control.swaps_accepted, (n_bands, ntemps - 1))
            if step >= burn:
                cold_ll[:, step - burn] = state.log_like[cold_rows]
                if record_cold_coords:
                    cold_coords[:, step - burn] = state.branches["gb"].coords[cold_rows, :, 0]
        move = sampler.moves[0]
        steps = burn + nsteps
        return {
            "cold_ll": cold_ll,
            "cold_coords": cold_coords,
            "last_cold": state.branches["gb"].coords[cold_rows, :, 0].copy(),
            "acceptance_cold": np.asarray(move.accepted)[cold_rows].mean(axis=-1) / max(move.num_proposals, 1),
            "swap_acceptance": swaps_accepted / max(steps * nwalkers, 1),
            "betas": (np.asarray(sampler.temperature_control.betas).reshape(n_bands, ntemps) if ntemps > 1
                      else np.ones((n_bands, 1))),
            "seconds": time.perf_counter() - time_start,
            "steps": steps,
        }

    @classmethod
    def fit_band_mixtures(cls, samples, gpu, periodic=None):
        """``vec_fit_gmm_min_bic`` per chunk of bands: its seven component lists, one entry per band, and the chunk size.

        ``samples`` is (n_bands, n_samples, n_columns) and ``periodic`` the fit's periodic columns. On a GPU a chunk
        holds as many bands as the free device memory minus the headroom allows, from the estimate GMM_WORK_ARRAYS x
        (n_samples + BIC draws) x components x 8 bytes per band, since all bands of a large search at once may not fit.
        """
        n_bands, n_samples, _ = samples.shape
        if gpu is None:
            chunk = n_bands
            xp = np
        else:
            xp = cp
            total = int(cp.cuda.runtime.memGetInfo()[1])
            budget = free_device_bytes(cp) - max(cls.GMM_HEADROOM_BYTES, cls.GMM_HEADROOM_FRACTION * total)
            per_band = 8 * (n_samples + cls.GMM_BIC_DRAWS) * cls.GMM_MAX_COMPONENTS * cls.GMM_WORK_ARRAYS
            chunk = int(max(1, min(n_bands, budget // per_band)))
        components = [[] for _ in range(7)]
        for first in range(0, n_bands, chunk):
            parts = vec_fit_gmm_min_bic(
                xp.asarray(samples[first : first + chunk]), min_comp=cls.GMM_MIN_COMPONENTS,
                max_comp=cls.GMM_MAX_COMPONENTS, n_samp_bic_test=cls.GMM_BIC_DRAWS, gpu=gpu, verbose=False,
                return_components=True, periodic=periodic)
            for target, part in zip(components, parts):
                target.extend(part)
        return components, chunk

    # ==================================================================================================================
    # The mixtures' padded arrays, as the record keeps them
    # ==================================================================================================================

    @staticmethod
    def padded_components(components):
        """The seven component lists as padded numpy arrays for the record (NaN beyond a band's count)."""
        weights, means, covs, _, _, mins, maxs = components
        counts = np.array([len(asnumpy(weight)) for weight in weights], dtype=int)
        n_bands, most, ncols = len(weights), int(counts.max()), int(asnumpy(means[0]).shape[-1])
        padded = {
            "gmm_counts": counts,
            "gmm_weights": np.full((n_bands, most), np.nan),
            "gmm_means": np.full((n_bands, most, ncols), np.nan),
            "gmm_covs": np.full((n_bands, most, ncols, ncols), np.nan),
            "gmm_mins": np.array([asnumpy(value) for value in mins]),
            "gmm_maxs": np.array([asnumpy(value) for value in maxs]),
        }
        for band, count in enumerate(counts):
            padded["gmm_weights"][band, :count] = asnumpy(weights[band])
            padded["gmm_means"][band, :count] = asnumpy(means[band])
            padded["gmm_covs"][band, :count] = asnumpy(covs[band])
        return padded

    # ==================================================================================================================
    # Math of the search: the band-restricted start draws, the F-statistic algebra, the gate and the theta rows
    # ==================================================================================================================

    @classmethod
    def joint_f0_fdot_prior(cls, prior_container):
        """The joint (f0, fdot) entry of a prior container: its one distribution with a ``get_fdot_bounds`` method."""
        found = [(columns, dist) for columns, dist in prior_container.priors if hasattr(dist, "get_fdot_bounds")]
        if len(found) != 1:
            raise ValueError(f"the prior container holds {len(found)} joint (f0, fdot) entries; the search needs one")
        columns, dist = found[0]
        if np.asarray(columns).reshape(-1).tolist() != [cls.COL_F0, cls.COL_FDOT]:
            raise ValueError(
                f"the joint (f0, fdot) prior sits on columns {columns}, not [{cls.COL_F0}, {cls.COL_FDOT}]")
        return dist

    @staticmethod
    def one_column_bounds(prior_container, column):
        """(minimum, maximum) of the one-column prior of ``column``, or None when the column has none."""
        for columns, dist in prior_container.priors:
            if np.asarray(columns).reshape(-1).tolist() == [column] and hasattr(dist, "minimum"):
                return float(dist.minimum), float(dist.maximum)
        return None

    @classmethod
    def band_start(cls, prior_container, f0_low_mhz, f0_high_mhz, ntemps, nwalkers):
        """Draws of the run prior restricted to each band, shape (n_bands, ntemps, nwalkers, 8), numpy.

        Every column comes from the run prior; then f0 is uniform in the band and fdot uniform between the joint
        prior's bounds at that f0, which is the run prior restricted to the band.
        """
        f0_low = np.asarray(f0_low_mhz, dtype=float)
        f0_high = np.asarray(f0_high_mhz, dtype=float)
        shape = (len(f0_low), ntemps, nwalkers)
        start = np.asarray(asnumpy(prior_container.rvs(size=shape)), dtype=float).copy()
        f0_draws = np.random.uniform(f0_low[:, None, None], f0_high[:, None, None], size=shape)
        fdot_low, fdot_high = cls.joint_f0_fdot_prior(prior_container).get_fdot_bounds(f0_draws)
        start[..., cls.COL_F0] = f0_draws
        start[..., cls.COL_FDOT] = np.random.uniform(asnumpy(fdot_low), asnumpy(fdot_high))
        return start

    @classmethod
    def fstat_amplitudes(cls, projections, overlaps, keep):
        """Maximum-likelihood filter amplitudes per row, the solution a of M a = N; rows not kept get zeros."""
        xp = get_array_module(projections)
        num_rows = projections.shape[0]
        overlap_matrix = xp.zeros((num_rows, 4, 4))
        overlap_matrix[:, xp.asarray(cls.TRIU[0]), xp.asarray(cls.TRIU[1])] = overlaps
        overlap_matrix = overlap_matrix + xp.swapaxes(overlap_matrix, 1, 2)
        diagonal = xp.arange(4)
        # the symmetrisation counted the diagonal twice
        overlap_matrix[:, diagonal, diagonal] *= 0.5
        # rows not run hold zeros; the identity keeps the batched solve defined
        overlap_matrix[~keep] = xp.eye(4)
        return xp.linalg.solve(overlap_matrix, projections[..., None])[..., 0]

    @staticmethod
    def extrinsics_from_amplitudes(amplitudes):
        """(A, cos iota, psi, phi0) of the template sum_i amplitudes_i A_i, by the map of ``GBGPU.get_fstat_ll``.

        The four filters A_i are the templates at A = 2, iota = pi/2 with (psi, phase) = (0, 0), (pi/4, pi),
        (0, 3 pi/2) and (pi/4, pi/2), as in the FD kernel. The DFFR waveform takes phi0 with the LDC sign, as GBGPU's
        map does, but its inclination enters with the opposite sign, so cos iota is the negative of the FD map's.
        """
        xp = get_array_module(amplitudes)
        first, second, third, fourth = (amplitudes[:, index] for index in range(4))
        # harmonic projections
        cos_minus = first + fourth
        sin_minus = third - second
        cos_plus = first - fourth
        sin_plus = -(second + third)
        # for the DFFR template norm_minus = A (1 + cos iota)^2 / 2 and norm_plus = A (1 - cos iota)^2 / 2
        norm_minus = xp.hypot(cos_minus, sin_minus)
        norm_plus = xp.hypot(cos_plus, sin_plus)
        amp_plus = norm_minus + norm_plus
        amp_cross = norm_minus - norm_plus
        two_amp = amp_plus + 2.0 * xp.sqrt(norm_minus * norm_plus)
        amplitude = 0.5 * two_amp
        with np.errstate(invalid="ignore", divide="ignore"):
            # ! the FD map has -amp_cross here; the DFFR waveform needs the opposite sign
            cos_iota = xp.clip(amp_cross / two_amp, -1.0, 1.0)
        # theta_minus = 2 psi - phi0 and theta_plus = 2 psi + phi0
        theta_minus = xp.arctan2(sin_minus, cos_minus)
        theta_plus = xp.arctan2(sin_plus, cos_plus)
        psi = (0.25 * (theta_plus + theta_minus)) % np.pi
        phi0 = (0.5 * (theta_plus - theta_minus)) % (2.0 * np.pi)
        return amplitude, cos_iota, psi, phi0

    @classmethod
    def detection_gate(cls, snr, band_low_hz, snr_eff_threshold, frequency_hz, inflation_factor):
        """Bands whose largest stored cold sqrt(2F) passes the threshold of their effective-SNR target.

        ``snr`` is (bands, steps, walkers). A band at or above ``frequency_hz`` (None puts every band there) has the
        target ``snr_eff_threshold``. Below it the galactic foreground inflates the noise PSD by ``inflation_factor``,
        which lowers a source's effective SNR by its square root, so the target is snr_eff_threshold /
        sqrt(inflation_factor): both regimes pass the same SNR on the settled noise. The threshold on the maximum is
        sqrt(target^2 + 8 - drop), with drop the median of the smallest chi2(4) drop among the stored samples. A
        negative target passes every band. Returns the decisions, the thresholds and the targets.
        """
        snr = np.asarray(snr, dtype=float)
        n_bands = snr.shape[0]
        n_samples = int(np.prod(snr.shape[1:]))
        drop = float(stats.chi2.ppf(1.0 - 0.5 ** (1.0 / n_samples), cls.GATE_DROP_DOF))
        band_low_hz = np.asarray(band_low_hz, dtype=float)
        foreground = np.zeros(n_bands, dtype=bool) if frequency_hz is None else band_low_hz < float(frequency_hz)
        target = np.where(foreground, snr_eff_threshold / np.sqrt(inflation_factor), snr_eff_threshold)
        threshold = np.where(target < 0.0, -np.inf,
                             np.sqrt(np.maximum(target**2 + cls.GATE_PEAK_OFFSET - drop, 0.0)))
        detected = snr.reshape(n_bands, -1).max(axis=1) > threshold
        return detected, threshold, target

    @classmethod
    def theta_rows(cls, rows, xp=np):
        """A copy of sampling rows with theta+ = 2 psi + phi0 in phi0's column and theta- = 2 psi - phi0 in psi's; the
        other columns stay, f0 in column 1, where the mixture's culling reads it."""
        out = xp.asarray(rows, dtype=xp.float64).copy()
        phi0, psi = out[..., cls.COL_PHI0].copy(), out[..., cls.COL_PSI].copy()
        out[..., cls.COL_PHI0] = 2.0 * psi + phi0
        out[..., cls.COL_PSI] = 2.0 * psi - phi0
        return out

    @staticmethod
    def phases_from_theta(theta_plus, theta_minus, phase_copy, psi_copy, xp=np):
        """(phi0, psi) in [0, 2 pi) of theta+- = 2 psi +- phi0, at the copy (phi0 + pi, psi + pi/2) where ``phase_copy``
        is set and at psi + pi where ``psi_copy`` is set: the four points where the template is the same."""
        phi0 = xp.mod(0.5 * (theta_plus - theta_minus) + np.pi * phase_copy, 2.0 * np.pi)
        psi = xp.mod(0.25 * (theta_plus + theta_minus) + 0.5 * np.pi * phase_copy + np.pi * psi_copy, 2.0 * np.pi)
        return phi0, psi


@dataclass
class SeedGrid:
    """The seed grid of one window in factored form: ``n_chirp`` (f0, fdot) points and ``n_sky`` sky points.

    Row ``chirp * n_sky + sky`` of the grid is the pair. ``chirp_node`` is f0 in frequency bins, an integer. The sky
    points are right ascension and sine declination, the frame of the sampled columns 6 and 7 in this run.
    """

    chirp_f0_mhz: np.ndarray
    chirp_fdot: np.ndarray
    chirp_node: np.ndarray
    sky_ra: np.ndarray
    sky_sin_dec: np.ndarray
    ln_amp: float
    observation_seconds: float

    @property
    def n_chirp(self):
        return len(self.chirp_f0_mhz)

    @property
    def n_sky(self):
        return len(self.sky_ra)

    @property
    def bin_mhz(self):
        return 1e3 / self.observation_seconds

    @property
    def drift_bin(self):
        return 1.0 / self.observation_seconds**2

    def rows(self, chirp_index, sky_index=None):
        """Sampling rows (chirp points chosen x sky points chosen, 8), chirp-major.

        The columns that the F-statistic maximizes over (phi0, cos iota, psi) are zero and ln A sits at the middle of
        its prior.
        """
        chirp_index = np.atleast_1d(chirp_index)
        sky_index = np.arange(self.n_sky) if sky_index is None else np.atleast_1d(sky_index)
        rows = np.zeros((len(chirp_index) * len(sky_index), FStatSearchBase.NDIM))
        rows[:, FStatSearchBase.COL_LN_AMP] = self.ln_amp
        rows[:, FStatSearchBase.COL_F0] = np.repeat(self.chirp_f0_mhz[chirp_index], len(sky_index))
        rows[:, FStatSearchBase.COL_FDOT] = np.repeat(self.chirp_fdot[chirp_index], len(sky_index))
        rows[:, FStatSearchBase.COL_LAM] = np.tile(self.sky_ra[sky_index], len(chirp_index))
        rows[:, FStatSearchBase.COL_SIN_BETA] = np.tile(self.sky_sin_dec[sky_index], len(chirp_index))
        return rows


@dataclass(frozen=True)
class SeedStartInputs:
    """What a seeded start needs that differs from call to call, for each searched window in the order of the call.

    ``source_rows`` holds one (sources of the window, 8) array of sampling rows per window, ``reach_bins`` the reach
    window W of each window's band in frequency bins, ``epoch_fraction`` the time from the parameters' epoch to the
    middle of the data over the span, and ``observation_seconds`` the span.
    """

    source_rows: list
    reach_bins: np.ndarray
    epoch_fraction: float
    observation_seconds: float

    def subset(self, window_indices):
        """The inputs of some of the windows, in the order of ``window_indices``."""
        window_indices = np.asarray(window_indices, dtype=int)
        return SeedStartInputs([self.source_rows[index] for index in window_indices],
                               np.asarray(self.reach_bins)[window_indices], self.epoch_fraction,
                               self.observation_seconds)


class FStatResidualSearch(FStatSearchBase, LISAToolsParallelModule):
    """The F-statistic search of bands on the residual of one walker, on the STFT/DFFR response.

    :meth:`run` searches the bands it is given, in these steps, and returns what each step made:

    1. stage 1 samples f0, fdot and the sky of each band with the F-statistic, which maximizes the four amplitude
       parameters analytically; one Eryn sampler per band (``nsamplers``) runs on the run's own prior restricted to
       the band (:class:`BandMaskTransform`);
    2. a band passes when the largest stored cold sqrt(2F) exceeds the gate's threshold (:meth:`detection_gate`);
    3. stage 2 samples every column of the passing bands with the full likelihood, from the F-statistic maximizers at
       stage 1's last state;
    4. one Gaussian mixture per passing band is fitted to its stage-2 cold chain over theta+- = 2 psi +- phi0 with
       theta+-, lam periodic.

    A band may be a window inside one, and :meth:`run` takes any number of them in one call: :meth:`source_windows`
    makes the windows around sources. With ``seeds`` stage 1 starts from the best rows of a seed grid
    (:meth:`seed_grid`) that is scored on the input of the search. :meth:`run_passes` searches a window again after its
    best row is taken out. :meth:`add_sources_back` and :meth:`restored_residual` give a search the walker's residual
    with chosen sources added back, and put the row back as it was.

    On several cards each :meth:`run` copies the walker's data and noise rows to every card (:meth:`_fill_search_holder`),
    and each likelihood call's rows are shared out in equal blocks, so every card works on every stage of the search.
    Since the copies are made at the start of each :meth:`run`, every pass of :meth:`run_passes` reads the residual as
    the passes before left it.

    The search chooses neither the bands nor the walker and changes nothing of the run: the caller turns the fit into a
    proposal. It keeps no sampler and no data between calls, except the containers of those copies, which stay until
    its owner calls :meth:`release_search_holder`. :meth:`finish` writes one line to the run log and a block to
    ``fstat_search.log``, and saves the search's record when ``save_search_records`` asks for one.

    Args:
        fstat_settings: The search's settings, kept as given (the owner of the search holds the copy); None takes the
            defaults of :class:`GBFStatSettings`.
        priors: The run's prior dict; its ``"gb"`` entry is the container of the start draws and of the prior test.
        parameter_transforms: The GB parameter transform container.
        phase_maximize: Whether stage 2 leaves phi0 to the analytic maximum.
        waveform_kwargs: The waveform keywords of stage 2's likelihood; None takes none.
        name: The label of the log lines and the prefix of the record files.
        force_backend: The backend, as for the moves; None takes the preferred one.
    """

    # The seed grid of a window: 192 sky points and 5 fdot values around the line of each source, from the cost test
    # of the window search (the peak was found in 16 of 18 cases at 62.5 s per window searched alone)
    SEED_SKY_POINTS = 192
    SEED_FDOT_HALF_STEPS = 2
    # The step between fdot values, in drift bins (one over the span squared)
    SEED_FDOT_STEP_DRIFT_BINS = 2.0
    # Two seeds at one sky point differ by at least this many f0 bins
    SEED_MIN_F0_BINS = 4
    # * At most this many seeds lie within the reach window of each other: one loud leftover spreads over hundreds of
    # * rows along its f0 and fdot line and would take every seed
    SEED_NEIGHBOURHOOD_CAP = 4
    # The best rows of a grid that its ranking walks down
    SEED_RANKING_POOL = 200_000
    # Rows per call of the grid's likelihood (35.5 us per row on a full card) and rows of a grid made at once (13 MB)
    SEED_BATCH_ROWS = 20_000
    SEED_GRID_PIECE_ROWS = 200_000
    # The golden angle of the Fibonacci spiral that places the sky points
    GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))
    # A window that passes the gate has its best row taken out and is searched again, at most this many times in all
    MAX_PASSES = 4
    # * Windows of one call: as many as the device memory holds (call_window_counts), at most MAX_WINDOWS_PER_CALL. The
    # * cap bounds what a stopped search loses, since the kind "residual plus sources" saves its fits after each call.
    MAX_WINDOWS_PER_CALL = 640
    # Device bytes per padded entry of the seed ranking (select_seeds_of_windows): the scores, the partitioned copy for
    # * the pool's thresholds and the masks. Measured on an A100: 18 to 28 bytes for arrays above 7 million entries.
    SEED_RANK_BYTES_PER_ENTRY = 32
    # Device bytes per stage row: Eryn's state, the waveform rows and the outputs. A stage's fixed buffers (0.42 GiB on
    # * an A100, whatever the rows) come out of the budget's headroom.
    SEARCH_ROW_BYTES = 2048

    def __init__(self, fstat_settings: Optional[GBFStatSettings] = None, *, priors, parameter_transforms,
                 phase_maximize=False, waveform_kwargs=None, name="fstat search", force_backend=None):
        LISAToolsParallelModule.__init__(self, force_backend=force_backend)
        self.fstat_settings = fstat_settings if fstat_settings is not None else GBFStatSettings()
        self.priors = priors
        self.parameter_transforms = parameter_transforms
        self.phase_maximize = phase_maximize
        self.waveform_kwargs = waveform_kwargs if waveform_kwargs is not None else {}
        self.name = name
        # index of the next saved record, counted on from the files in output_dir at the first save
        self._next_record = None
        # one container per card that receives the searched walker, built at the first search on several cards
        self._search_holder = None

    @classmethod
    def supported_backends(cls):
        return ["lisatools_" + backend_name for backend_name in cls.GPU_RECOMMENDED()]

    # ==================================================================================================================
    # The windows around sources and the seed grid of a window
    # ==================================================================================================================

    @classmethod
    def source_windows(cls, source_frequencies_mhz, source_bands, band_edges_mhz, reach_mhz):
        """The windows around sources, in the form of the ``bands`` dict that :meth:`run` takes.

        A source has the window of its frequency plus and minus the reach window of its band, clipped to the band;
        windows of one band that overlap become one. ``source_bands`` holds the band of each source, ``band_edges_mhz``
        (bands + 1) and ``reach_mhz`` (bands) are host arrays. Returns ``ids`` (the band of each window), ``low_mhz``
        and ``high_mhz`` (the windows in order of frequency) and ``active`` (all True). Raises ValueError for a source
        outside its band or a reach that is not positive.
        """
        frequencies = np.asarray(source_frequencies_mhz, dtype=float)
        source_bands = np.asarray(source_bands, dtype=int)
        edges = np.asarray(band_edges_mhz, dtype=float)
        reach = np.asarray(reach_mhz, dtype=float)
        if np.any(reach <= 0.0):
            raise ValueError("every band needs a positive reach window")
        if np.any(frequencies < edges[source_bands]) or np.any(frequencies > edges[source_bands + 1]):
            raise ValueError("a source lies outside its band")
        ids, lows, highs = [], [], []
        for source in np.argsort(frequencies, kind="stable"):
            band = int(source_bands[source])
            low = max(edges[band], frequencies[source] - reach[band])
            high = min(edges[band + 1], frequencies[source] + reach[band])
            if ids and ids[-1] == band and low <= highs[-1]:
                highs[-1] = max(highs[-1], high)
            else:
                ids.append(band)
                lows.append(low)
                highs.append(high)
        return {"ids": np.array(ids, dtype=int), "low_mhz": np.array(lows, dtype=float),
                "high_mhz": np.array(highs, dtype=float), "active": np.ones(len(ids), dtype=bool)}

    @staticmethod
    def window_members(bands, frequencies_mhz):
        """The index of the window that holds each frequency, -1 where none does; the ends of a window count as inside.

        ``bands`` is a dict of windows in order of frequency, as :meth:`source_windows` makes it. A frequency at an edge
        that two windows share belongs to the upper one, as a source at the edge of two bands belongs to the upper band.
        """
        frequencies = np.asarray(frequencies_mhz, dtype=float)
        low = np.asarray(bands["low_mhz"], dtype=float)
        high = np.asarray(bands["high_mhz"], dtype=float)
        if len(low) == 0:
            return np.full(frequencies.shape, -1, dtype=int)
        index = np.searchsorted(low, frequencies, side="right") - 1
        inside = (index >= 0) & (frequencies <= high[np.maximum(index, 0)])
        return np.where(inside, index, -1)

    @classmethod
    def fibonacci_sky(cls, count):
        """Near-uniform points on the sphere along a golden-angle spiral: right ascension and sine declination."""
        index = np.arange(count)
        return np.mod(index * cls.GOLDEN_ANGLE, 2.0 * np.pi), 1.0 - 2.0 * (index + 0.5) / count

    @classmethod
    def line_fdot(cls, f0_mhz, source_rows, epoch_fraction, observation_seconds):
        """fdot at each f0 (mHz) on the line f0 + mu T fdot = constant through each source: (n_f0, n_sources).

        The line is the degeneracy of a chirping source at the parameters' epoch: moving f0 by df moves the best fdot by
        -df / (mu T), with mu T the time from the epoch to the middle of the data.
        """
        f0_mhz = np.atleast_1d(np.asarray(f0_mhz, dtype=float))
        source_rows = np.atleast_2d(source_rows)
        shift_hz = (source_rows[None, :, cls.COL_F0] - f0_mhz[:, None]) * 1e-3
        return source_rows[None, :, cls.COL_FDOT] + shift_hz / (epoch_fraction * observation_seconds)

    @classmethod
    def seed_grid(cls, source_rows, window_low_mhz, window_high_mhz, reach_bins, epoch_fraction, observation_seconds,
                  prior_container):
        """The seed grid of one window.

        The f0 nodes lie one bin apart over the union of the reach windows of the sources, clipped to the window. At
        each node the fdot values lie ``SEED_FDOT_STEP_DRIFT_BINS`` apart on the line of constant mid-span frequency
        through each source whose reach holds the node, ``SEED_SKY_POINTS`` sky points on a Fibonacci sphere go with
        every (f0, fdot), and rows whose fdot lies outside the prior's bounds are dropped. ``source_rows`` are the
        sampling rows of the window's sources and ``reach_bins`` the reach window of the window's band in bins. Returns
        a :class:`SeedGrid`, with no rows when no node lies within the reach of a source.
        """
        bin_mhz, drift_bin = 1e3 / observation_seconds, 1.0 / observation_seconds**2
        sources = np.atleast_2d(np.asarray(source_rows, dtype=float))
        reach_mhz = reach_bins * bin_mhz
        low_mhz = max(float(window_low_mhz), sources[:, cls.COL_F0].min() - reach_mhz)
        high_mhz = min(float(window_high_mhz), sources[:, cls.COL_F0].max() + reach_mhz)
        nodes = np.arange(int(np.ceil(low_mhz / bin_mhz)), int(np.floor(high_mhz / bin_mhz)) + 1)
        near = np.abs(nodes[:, None] * bin_mhz - sources[None, :, cls.COL_F0]) <= reach_mhz
        nodes, near = nodes[near.any(axis=1)], near[near.any(axis=1)]
        sky_ra, sky_sin_dec = cls.fibonacci_sky(cls.SEED_SKY_POINTS)
        bounds = cls.one_column_bounds(prior_container, cls.COL_LN_AMP)
        ln_amp = 0.5 * (bounds[0] + bounds[1]) if bounds is not None else 0.0
        if len(nodes) == 0:
            return SeedGrid(np.zeros(0), np.zeros(0), np.zeros(0, dtype=int), sky_ra, sky_sin_dec, float(ln_amp),
                            float(observation_seconds))
        lines = cls.line_fdot(nodes * bin_mhz, sources, epoch_fraction, observation_seconds)
        step = cls.SEED_FDOT_STEP_DRIFT_BINS * drift_bin
        offsets = np.arange(-cls.SEED_FDOT_HALF_STEPS, cls.SEED_FDOT_HALF_STEPS + 1) * step
        chirp_node, chirp_fdot = [], []
        for position, node in enumerate(nodes):
            values = (lines[position, near[position]][:, None] + offsets[None, :]).ravel()
            # * rounding to the step and keeping the unique values stops near-coincident lines from multiplying rows
            values = np.unique(np.round(values / step)) * step
            chirp_node.append(np.full(len(values), node))
            chirp_fdot.append(values)
        chirp_node, chirp_fdot = np.concatenate(chirp_node), np.concatenate(chirp_fdot)
        chirp_f0 = chirp_node * bin_mhz
        fdot_low, fdot_high = cls.joint_f0_fdot_prior(prior_container).get_fdot_bounds(chirp_f0)
        inside = (chirp_fdot >= asnumpy(fdot_low)) & (chirp_fdot <= asnumpy(fdot_high))
        return SeedGrid(chirp_f0[inside], chirp_fdot[inside], chirp_node[inside], sky_ra, sky_sin_dec, float(ln_amp),
                        float(observation_seconds))

    @classmethod
    def select_seeds(cls, grid, scores, nwalkers, reach_bins):
        """The best rows of a grid, at most ``nwalkers`` of them.

        The ranking by F walks down from the best row and keeps a row unless a kept row has the same sky point and an
        f0 node less than ``SEED_MIN_F0_BINS`` away, or ``SEED_NEIGHBOURHOOD_CAP`` kept rows already lie within
        ``reach_bins`` of its node. ``scores`` are the F values (n_chirp, n_sky). Returns the rows (count, 8) and a dict
        with the chirp index, the sky index and F of each seed; fewer than ``nwalkers`` rows when the ranking runs out
        or the cap blocks the rest. This is :meth:`select_seeds_of_windows` for one window on numpy.
        """
        return cls.select_seeds_of_windows([grid], [scores], nwalkers, [reach_bins])[0]

    @classmethod
    def select_seeds_of_windows(cls, grids, scores, nwalkers, reach_bins, xp=np):
        """The best rows of the seed grids of several windows, at most ``nwalkers`` of each, ranked in one call.

        ``grids`` is a list of :class:`SeedGrid`, ``scores`` the list of their F arrays (n_chirp, n_sky) on the host,
        ``reach_bins`` one value for each window and ``xp`` numpy or cupy. Returns a list with the ``(rows, info)`` that
        :meth:`select_seeds` returns for each window.

        A round takes, in every window, the best entry that no kept seed blocks. A kept seed blocks the entries at its
        sky point less than ``SEED_MIN_F0_BINS`` away in f0 node, and every chirp row that has
        ``SEED_NEIGHBOURHOOD_CAP`` kept seeds within ``reach_bins`` of its node. Only entries with F above
        ``REJECTED_LL`` and among the ``SEED_RANKING_POOL`` largest of their window can become seeds. Both rules only
        block more entries as seeds are kept, so a round gives the seed that a walk down the ranked rows keeps next.

        The windows are padded with -inf into one array (windows, most chirp rows, most sky points) that is built on
        ``xp``, so that only the real entries cross to the card and the host builds no padded copy. The rounds of all
        windows run together and end after the first round that keeps no seed in any window, which costs one small host
        check per round; the kept indices come back in one copy. The call holds the array and one copy of it for the
        pool's thresholds: 16 bytes per padded entry on ``xp``. On numpy the windows are ranked one at a time, so that
        no window is padded to the largest.

        Equal F values: the pool keeps every entry equal to its threshold and a round takes the first best entry in
        chirp-major order. A ranking that sorts a pool cut at exactly ``SEED_RANKING_POOL`` entries leaves the order of
        equal values undefined, so the seeds differ from such a ranking only where F values that it reaches are equal.
        """
        if xp is np and len(grids) > 1:
            # one window at a time: no window is padded to the largest, and the rounds read only its own entries
            ranked = []
            for grid, window_scores, window_reach in zip(grids, scores, reach_bins):
                ranked += cls.select_seeds_of_windows([grid], [window_scores], nwalkers, [window_reach])
            return ranked
        num_windows = len(grids)
        host_scores = [np.asarray(window_scores) for window_scores in scores]
        max_chirp = max((grid.n_chirp for grid in grids), default=0)
        max_sky = max((grid.n_sky for grid in grids), default=0)
        num_rounds = int(nwalkers) if max_chirp * max_sky > 0 else 0
        # rows: chirp index, sky index and 1 for a round that kept a seed; columns: the windows
        kept = np.zeros((3, num_rounds, num_windows), dtype=np.int64)
        if num_rounds:
            # the padding is built on xp, so that only the real entries cross to the card
            open_scores = xp.full((num_windows, max_chirp, max_sky), -xp.inf)
            chirp_nodes = xp.zeros((num_windows, max_chirp), dtype=xp.int64)
            for window, (grid, window_scores) in enumerate(zip(grids, host_scores)):
                open_scores[window, :grid.n_chirp, :grid.n_sky] = xp.asarray(window_scores)
                chirp_nodes[window, :grid.n_chirp] = xp.asarray(grid.chirp_node)
            reach = xp.asarray(np.asarray(reach_bins, dtype=float))
            # rows the ranking never reaches: not scored, or below the pool of the best rows of their window
            xp.copyto(open_scores, -xp.inf, where=open_scores <= cls.REJECTED_LL)
            if max_chirp * max_sky > cls.SEED_RANKING_POOL:
                cut = max_chirp * max_sky - cls.SEED_RANKING_POOL
                thresholds = xp.partition(open_scores.reshape(num_windows, -1), cut, axis=1)[:, cut]
                xp.copyto(open_scores, -xp.inf, where=open_scores < thresholds[:, None, None])
            window_index = xp.arange(num_windows)
            # the same entries with the sky point first, so that one sky point of every window is one indexed read
            open_by_sky = open_scores.swapaxes(1, 2)
            seeds_in_reach = xp.zeros((num_windows, max_chirp), dtype=xp.int64)
            open_rows = xp.ones((num_windows, max_chirp), dtype=bool)
            chosen_chirp, chosen_sky, chosen_valid = [], [], []
            for _ in range(num_rounds):
                # the best open entry of each window: the best chirp row first, then the best sky point of that row
                row_best = xp.where(open_rows, open_scores.max(axis=2), -xp.inf)
                chirp = row_best.argmax(axis=1)
                valid = row_best[window_index, chirp] > -xp.inf
                sky = open_scores[window_index, chirp].argmax(axis=1)
                chosen_chirp.append(chirp)
                chosen_sky.append(sky)
                chosen_valid.append(valid)
                # the one host check of a round: no window has a seed left
                if not bool(valid.any()):
                    break
                # the kept entry closes itself, so that the result does not depend on SEED_MIN_F0_BINS being above 0
                open_scores[window_index, chirp, sky] = xp.where(valid, -xp.inf, open_scores[window_index, chirp, sky])
                node_distance = xp.abs(chirp_nodes - chirp_nodes[window_index, chirp][:, None])
                too_close = valid[:, None] & (node_distance < cls.SEED_MIN_F0_BINS)
                open_by_sky[window_index, sky] = xp.where(too_close, -xp.inf, open_by_sky[window_index, sky])
                seeds_in_reach += valid[:, None] & (node_distance <= reach[:, None])
                open_rows &= seeds_in_reach < cls.SEED_NEIGHBOURHOOD_CAP
            kept = asnumpy(xp.stack([xp.stack(chosen_chirp), xp.stack(chosen_sky),
                                     xp.stack(chosen_valid).astype(xp.int64)]))
        results = []
        for window, (grid, window_scores) in enumerate(zip(grids, host_scores)):
            count = int(kept[2, :, window].sum())
            chirp_index, sky_index = kept[0, :count, window].copy(), kept[1, :count, window].copy()
            rows = (np.concatenate([grid.rows(chirp, sky) for chirp, sky in zip(chirp_index, sky_index)]) if count
                    else np.zeros((0, cls.NDIM)))
            results.append((rows, {"chirp_index": chirp_index, "sky_index": sky_index,
                                   "fstat": window_scores[chirp_index, sky_index] if count else np.zeros(0)}))
        return results

    # ==================================================================================================================
    # The windows of each call, from the device memory
    # ==================================================================================================================

    @classmethod
    def seed_grid_entries(cls, source_rows, window_low_mhz, window_high_mhz, reach_bins, epoch_fraction,
                          observation_seconds, prior_container):
        """Entries (chirp points x sky points) of the seed grid of each window, as :meth:`seed_grid` makes them.

        ``source_rows`` holds one array of sampling rows per window, the other arrays one value per window. The grid
        of a window depends on its sources and its range only, so every pass of a call has the same sizes.
        """
        entries = np.zeros(len(source_rows), dtype=np.int64)
        for window, rows in enumerate(source_rows):
            grid = cls.seed_grid(rows, window_low_mhz[window], window_high_mhz[window], reach_bins[window],
                                 epoch_fraction, observation_seconds, prior_container)
            entries[window] = grid.n_chirp * grid.n_sky
        return entries

    def stage_rows_per_window(self):
        """Rows of one window in the larger of the two stages: walkers times temperatures."""
        settings = self.fstat_settings
        return int(settings.nwalkers) * max(len(settings.betas_1), len(settings.betas_2))

    @classmethod
    def call_window_bytes(cls, largest_entries, rows_per_window):
        """Device bytes that one window of a call takes when the call's largest seed grid has ``largest_entries``
        entries: its padded share of the seed ranking and its stage rows."""
        return int(largest_entries) * cls.SEED_RANK_BYTES_PER_ENTRY + int(rows_per_window) * cls.SEARCH_ROW_BYTES

    @classmethod
    def call_window_counts(cls, grid_entries, rows_per_window, budget_bytes):
        """The number of windows of each call, in the order of the windows.

        Each call takes the most consecutive windows that fit ``budget_bytes``, at least one and at most
        ``MAX_WINDOWS_PER_CALL``. The seed ranking pads every window of a call to the call's largest grid, so a call of
        n windows needs n times :meth:`call_window_bytes` of its largest grid. ``grid_entries`` holds the entries of
        each window's seed grid (:meth:`seed_grid_entries`). The counts sum to the number of windows.
        """
        counts, first, num_windows = [], 0, len(grid_entries)
        while first < num_windows:
            count, largest = 1, int(grid_entries[first])
            while first + count < num_windows and count < cls.MAX_WINDOWS_PER_CALL:
                widest = max(largest, int(grid_entries[first + count]))
                if (count + 1) * cls.call_window_bytes(widest, rows_per_window) > budget_bytes:
                    break
                count, largest = count + 1, widest
            counts.append(count)
            first += count
        return counts

    def reserve_search_holder(self, holder, walker):
        """Build and fill the search holder before a memory budget is read, so that the budget sees its rows on every
        card. On one card there is none and nothing happens; the holder is filled again at each search."""
        self._search_owners(holder, walker)

    # ==================================================================================================================
    # The search, in its steps
    # ==================================================================================================================

    def run(self, holder, walker, bands, *, engine, periodic, seeds=None):
        """One search of the walker's residual in the bands, from stage 1 to the mixture fit.

        ``holder`` is the model's analysis container array, ``walker`` the index of the walker in it, ``bands`` a dict
        of ``ids``, ``low_mhz``, ``high_mhz`` (the f0 edges in mHz) and ``active`` (the bands to search), ``engine`` the
        caller's band likelihood engine and ``periodic`` its Eryn periodic container. A band may be a window inside one
        (:meth:`source_windows`), and the ids of several may repeat. ``seeds`` is None for the start from prior draws,
        or a :class:`SeedStartInputs` with one entry for each searched band for the start from the seed grid. Returns a
        dict with ``walker``, ``bands``, the output of each step that ran and ``status``: "no_range" (no band is
        active), "no_detection" (no band passes the gate), "no_usable_fit" (no passing band has a usable stage-2 chain)
        or "fitted".
        """
        search = {"walker": walker, "bands": bands}
        if not bands["active"].any():
            search["status"] = "no_range"
            return search
        search_holder, owners = self._search_owners(holder, walker)
        search["stage_1"], search["likelihood_1"] = self._run_stage_1(search_holder, owners, bands, engine, periodic,
                                                                      seeds)
        search["gate"] = self._apply_gate(search["stage_1"], bands)
        if not search["gate"]["detected"].any():
            search["status"] = "no_detection"
            return search
        search["start"] = self._stage_2_start(search["likelihood_1"], search["stage_1"], search["gate"])
        search["stage_2"], search["likelihood_2"] = self._run_stage_2(
            search_holder, owners, bands, search["gate"], search["start"], engine, periodic)
        search["mixtures"] = self._fit_mixtures(search["stage_2"])
        search["status"] = "fitted" if search["mixtures"]["usable"].any() else "no_usable_fit"
        return search

    def _band_mask(self, low_mhz, high_mhz):
        """The band restriction of the run prior for Eryn's samplers, one band per sampler."""
        # below the run prior's f0 range, where the joint prior is -inf with finite fdot bounds
        outside_f0 = 0.5 * float(self.joint_f0_fdot_prior(self.priors["gb"]).f0_min)
        return BandMaskTransform(low_mhz, high_mhz, outside_f0)

    def _search_owners(self, holder, walker):
        """The holder the search reads and its rows that hold the walker's residual. On several cards: the search
        holder, with the walker copied into its row on every card; else ``holder`` and the walker itself."""
        gpus = getattr(holder, "gpus", None)
        if gpus is None or len(gpus) < 2:
            return holder, [walker]
        return self._fill_search_holder(holder, walker), list(range(len(gpus)))

    def _build_search_holder(self, holder):
        """One container per card of ``holder`` on its full STFT grid, built as the GB band buffer builds its cells:
        data and noise rows of zeros on the card, a sensitivity backend made from the card's split, and the split's
        Fresnel settings. Its rows receive the searched walker at each search."""
        xp = self.xp
        settings = holder.settings
        data_shape = (int(holder.nchannels),) + tuple(holder.end_shape)
        noise_shape = tuple(holder.shape_sens) + tuple(holder.end_shape)
        containers = []
        for split, card in enumerate(holder.gpus):
            with xp.cuda.Device(int(card)):
                # ! A backend of its own: the array rebinds its containers' noise arrays, which must not be the main
                # ! holder's. The split's backend holds the card's own orbit tables.
                split_backend = holder.cpp_splits[split].sensitivity_backend
                sensitivity = type(split_backend)(**dict(split_backend.kwargs))
                sensitivity.data_shape = settings.basis_shape_active
                noise_zeros = xp.zeros(noise_shape, dtype=xp.complex128)
                sensitivity.sens_mat = noise_zeros
                sensitivity.invC = noise_zeros
                sensitivity.channel_shape = tuple(holder.shape_sens)
                data = settings.associated_class(xp.zeros(data_shape, dtype=xp.complex128), settings)
                containers.append(AnalysisContainer(data, sensitivity))
        group = holder.cpp_splits[0]
        cards = [int(card) for card in holder.gpus]
        return AnalysisContainerArray(
            containers, gpus=cards, complex_psd=True, gpu_assignment=cards,
            domain_group_kwargs=dict(tdi_type=group.tdi_type, window_alpha=group.window_alpha,
                                     use_midpoint=group.use_midpoint, linear_envelope=group.linear_envelope,
                                     use_sym_window=getattr(group, "use_sym_window", True)))

    def _fill_search_holder(self, holder, walker):
        """The search holder, built at the first call, with ``walker``'s data and noise rows of ``holder`` copied card
        to card into its row on every card, and its (d|d) for those rows."""
        if self._search_holder is None:
            self._search_holder = self._build_search_holder(holder)
        search_holder = self._search_holder
        xp = self.xp
        split = int(np.asarray(asnumpy(holder.split_map))[walker])
        row = int(np.flatnonzero(np.asarray(asnumpy(holder.gpu_splits[split])) == walker)[0])
        data_size = int(holder.nchannels) * int(holder.data_length)
        noise_size = int(np.prod(holder.shape_sens)) * int(holder.data_length)
        data_row = holder.linear_data_arr[split][row * data_size:(row + 1) * data_size]
        noise_row = holder.linear_psd_arr[split][row * noise_size:(row + 1) * noise_size]
        # ! The walker's rows come from its card's stream; each copy runs on its target card's stream, which the
        # ! search's kernels then follow.
        xp.cuda.Device(int(holder.gpus[split])).synchronize()
        for target, card in enumerate(search_holder.gpus):
            with xp.cuda.Device(int(card)):
                for source, destination in ((data_row, search_holder.linear_data_arr[target]),
                                            (noise_row, search_holder.linear_psd_arr[target])):
                    if destination.size != source.size:
                        raise ValueError(f"search holder row of {destination.size} entries for a walker row of "
                                         f"{source.size}")
                    destination.data.copy_from_device_async(source.data, source.nbytes)
        search_holder.compute_d_d_terms()
        return search_holder

    def release_search_holder(self):
        """Drop the search holder. Its containers leave the cards once the search dicts that refer to them are gone,
        and the next search on several cards builds it again. On one card there is none."""
        self._search_holder = None

    def _run_stage_1(self, holder, owners, bands, engine, periodic, seeds=None):
        """Stage 1 in the searched bands: the F-statistic over f0, fdot and the sky, from draws of the run prior
        restricted to each band, or from the best rows of each band's seed grid when ``seeds`` (a
        :class:`SeedStartInputs`) is given. ``holder`` and ``owners`` are those of :meth:`_search_owners`. Returns the
        samplers' outputs and the likelihood, whose terms the maximizers reuse; with seeds the outputs hold
        ``seeding``, the facts of :meth:`_seeded_start`."""
        settings = self.fstat_settings
        betas = np.asarray(settings.betas_1, dtype=float)
        low, high = bands["low_mhz"][bands["active"]], bands["high_mhz"][bands["active"]]
        mask = np.zeros(self.NDIM, dtype=bool)
        mask[list(self.SAMPLED_COLUMNS)] = True
        likelihood = FStatSearchLikelihood(engine, holder, owners, self.parameter_transforms,
                                           fstat=True)
        start = self.band_start(self.priors["gb"], low, high, len(betas), int(settings.nwalkers))
        if seeds is not None:
            start, seeding = self._seeded_start(holder, owners, bands, engine, start, seeds)
        output = self.run_band_samplers(likelihood, start, self.priors["gb"], self._band_mask(low, high), mask,
                                        periodic, int(settings.burn_1), int(settings.nsteps_1), betas,
                                        progress=bool(settings.progress), use_gpu=self.backend.uses_cupy)
        if seeds is not None:
            output["seeding"] = seeding
        return output, likelihood

    def _apply_gate(self, stage_1, bands):
        """The gate on each searched band's stage-1 maximum. Returns the decisions, the thresholds, the targets and
        sqrt(2F) of the stored cold samples."""
        settings = self.fstat_settings
        # sqrt(2F) is the optimal SNR of the template at the F-statistic maximum
        snr = np.sqrt(np.maximum(2.0 * stage_1["cold_ll"], 0.0))
        # * the gate reads the maximum: the stage-1 cold walkers sit on several peaks without mixing, so the median and
        # * the minimum read the lower peaks
        detected, thresholds, targets = self.detection_gate(
            snr, bands["low_mhz"][bands["active"]] * 1e-3, float(settings.snr_eff_threshold),
            settings.shutoff_high_frequency_threshold, float(settings.galfor_inflation_factor))
        return {"detected": detected, "thresholds": thresholds, "targets": targets, "snr": snr}

    def _stage_2_start(self, likelihood, stage_1, gate):
        """Stage 2's start in the passing bands: the last stage-1 cold rows with the four analytic columns at their
        maximizers. Returns the rows (bands, walkers, 8), F there, the rows replaced and the seconds."""
        time_start = time.perf_counter()
        nwalkers = int(self.fstat_settings.nwalkers)
        n_detected = int(gate["detected"].sum())
        last = stage_1["last_cold"][gate["detected"]].reshape(-1, self.NDIM)
        rows, fstat, replaced = self._maximized_rows(likelihood, last)
        return {
            "rows": rows.reshape(n_detected, nwalkers, self.NDIM), "fstat": fstat.reshape(n_detected, nwalkers),
            "replaced": replaced.reshape(n_detected, nwalkers), "seconds": time.perf_counter() - time_start,
        }

    def _maximized_rows(self, likelihood, coords):
        """Rows with ln A, phi0, cos iota and psi at the F-statistic maximum, F there, and the rows replaced.

        A row keeps its old values where it cannot be scored, where the maximum has no amplitude, or where the maximized
        point falls outside the run prior; an amplitude beyond the prior's range is clipped into it first.
        """
        xp = likelihood.engine.xp
        transform = self.parameter_transforms
        coords = np.asarray(coords, dtype=float)
        params_phys = transform.both_transforms(coords)
        projections, overlaps, two_f, keep = likelihood.terms(xp.asarray(params_phys))
        amplitudes = self.fstat_amplitudes(projections, overlaps, keep)
        amplitude, cos_iota, psi, phi0 = (np.asarray(asnumpy(value), dtype=float)
                                          for value in self.extrinsics_from_amplitudes(amplitudes))
        fstat = np.asarray(asnumpy(xp.where(keep, 0.5 * two_f, self.REJECTED_LL)), dtype=float)
        fstat[~np.isfinite(fstat)] = self.REJECTED_LL
        maximized_phys = params_phys.copy()
        maximized_phys[:, self.PHYS_AMP] = amplitude
        maximized_phys[:, self.PHYS_PHI0] = phi0
        maximized_phys[:, self.PHYS_IOTA] = np.arccos(cos_iota)
        maximized_phys[:, self.PHYS_PSI] = psi
        scored = (fstat > self.REJECTED_LL) & (amplitude > 0.0) & np.isfinite(amplitude)
        maximized = coords.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            maximized[scored] = transform.both_inverse_transforms(maximized_phys[scored])
        prior_container = self.priors["gb"]
        bounds = self.one_column_bounds(prior_container, self.COL_LN_AMP)
        if bounds is not None:
            # a hair inside the box, so the clipped point is not on the edge the prior may exclude
            margin = 1e-9 * (bounds[1] - bounds[0])
            maximized[scored, self.COL_LN_AMP] = np.clip(maximized[scored, self.COL_LN_AMP], bounds[0] + margin,
                                                         bounds[1] - margin)
        outside = ~np.isfinite(asnumpy(prior_container.logpdf(maximized)))
        maximized[outside] = coords[outside]
        return maximized, fstat, scored & ~outside

    def _run_stage_2(self, holder, owners, bands, gate, start, engine, periodic):
        """Stage 2 in the passing bands: the full likelihood over every column (phi0 left to the analytic maximum when
        phase_maximize), from the maximized rows at every temperature. ``holder`` and ``owners`` are those of
        :meth:`_search_owners`. Returns the samplers' outputs, with the cold chains, and the likelihood."""
        settings = self.fstat_settings
        betas = np.asarray(settings.betas_2, dtype=float)
        passing = np.flatnonzero(bands["active"])[gate["detected"]]
        low, high = bands["low_mhz"][passing], bands["high_mhz"][passing]
        mask = np.ones(self.NDIM, dtype=bool)
        if self.phase_maximize:
            mask[self.COL_PHI0] = False
        likelihood = FStatSearchLikelihood(engine, holder, owners, self.parameter_transforms,
                                           fstat=False, phase_maximize=self.phase_maximize,
                                           waveform_kwargs=self.waveform_kwargs)
        output = self.run_band_samplers(
            likelihood, np.repeat(start["rows"][:, None], len(betas), axis=1), self.priors["gb"],
            self._band_mask(low, high), mask, periodic, int(settings.burn_2), int(settings.nsteps_2), betas,
            record_cold_coords=True, progress=bool(settings.progress), use_gpu=self.backend.uses_cupy)
        return output, likelihood

    def _fit_mixtures(self, stage_2):
        """The mixtures of the passing bands' stage-2 cold chains: one per band over :meth:`theta_rows` with theta+,
        theta- and lam periodic. Returns the usable bands, the mixture's seven component lists (None when no band is
        usable), the bands per fit chunk and the seconds."""
        time_start = time.perf_counter()
        cold_coords = stage_2["cold_coords"]
        samples = cold_coords.reshape(cold_coords.shape[0], -1, self.NDIM)
        # * a band whose chain never moved in a column (zero range, which the mixture's box map divides by) or holds a
        # * value that is not finite is left out, not the search
        usable = np.all(np.isfinite(samples), axis=(1, 2)) & np.all(np.ptp(samples, axis=1) > 0.0, axis=1)
        if not usable.any():
            return {"usable": usable, "components": None, "chunk": None,
                    "seconds": time.perf_counter() - time_start}
        gpu = int(self.xp.cuda.runtime.getDevice()) if self.backend.uses_cupy else None
        theta = self.theta_rows(cold_coords[usable].reshape(int(usable.sum()), -1, self.NDIM))
        components, chunk = self.fit_band_mixtures(theta, gpu, periodic=self.GMM_PERIODIC)
        return {"usable": usable, "components": components, "chunk": chunk,
                "seconds": time.perf_counter() - time_start}

    # ==================================================================================================================
    # The seeded start, the passes and the input of a search
    # ==================================================================================================================

    def _score_seed_grid(self, likelihood, grid):
        """F of every row of a seed grid, (n_chirp, n_sky): in pieces of ``SEED_GRID_PIECE_ROWS`` rows, which bound the
        host memory, and calls of ``SEED_BATCH_ROWS`` rows of the likelihood."""
        scores = np.empty((grid.n_chirp, grid.n_sky))
        chirp_per_piece = max(1, self.SEED_GRID_PIECE_ROWS // grid.n_sky)
        for first_chirp in range(0, grid.n_chirp, chirp_per_piece):
            chirp_index = np.arange(first_chirp, min(first_chirp + chirp_per_piece, grid.n_chirp))
            rows = grid.rows(chirp_index)
            values = np.empty(len(rows))
            for first_row in range(0, len(rows), self.SEED_BATCH_ROWS):
                batch = slice(first_row, first_row + self.SEED_BATCH_ROWS)
                values[batch] = likelihood(rows[batch])
            scores[chirp_index] = values.reshape(len(chirp_index), -1)
        return scores

    def _seeded_start(self, holder, owners, bands, engine, start, seeds):
        """Put the best rows of each searched window's seed grid into the stage-1 start.

        The grid of a window is scored on the input of this search, so it is made anew at every search. The best rows
        become the f0, fdot and sky of the first walkers of every temperature; the walkers that the seeds do not fill
        keep their prior draws. ``holder`` and ``owners`` are those of :meth:`_search_owners`, ``start`` is (windows,
        ntemps, nwalkers, 8) and ``seeds`` a :class:`SeedStartInputs` with one entry for each searched window. Returns
        the start and a dict of facts: ``grid_rows`` scored, their ``seconds``, and ``seed_counts`` and ``best_fstat``
        of each window.

        All windows are scored first and ranked in one call of :meth:`select_seeds_of_windows` on the search's array
        module, so the host holds the scores of all windows of the call at once: about 2 MB per window on average and
        10 MB for the largest windows seen.
        """
        searched = np.flatnonzero(bands["active"])
        if len(seeds.source_rows) != len(searched) or len(seeds.reach_bins) != len(searched):
            raise ValueError("the seeded start needs the sources and the reach of each searched window")
        nwalkers = int(self.fstat_settings.nwalkers)
        # * a likelihood object of its own keeps the rows and seconds of the grids out of the record's stage-1 counts
        likelihood = FStatSearchLikelihood(engine, holder, owners, self.parameter_transforms, fstat=True)
        time_start = time.perf_counter()
        grid_rows, seed_counts, best_fstat = 0, np.zeros(len(searched), dtype=int), np.full(len(searched), np.nan)
        grids, window_scores = [], []
        for window, band in enumerate(searched):
            grids.append(self.seed_grid(seeds.source_rows[window], bands["low_mhz"][band], bands["high_mhz"][band],
                                        seeds.reach_bins[window], seeds.epoch_fraction, seeds.observation_seconds,
                                        self.priors["gb"]))
            window_scores.append(self._score_seed_grid(likelihood, grids[-1]))
        # one ranking for all windows of the call
        chosen = self.select_seeds_of_windows(grids, window_scores, nwalkers, seeds.reach_bins, xp=self.xp)
        for window, ((rows, _), scores) in enumerate(zip(chosen, window_scores)):
            for column in self.SAMPLED_COLUMNS:
                start[window, :, :len(rows), column] = rows[None, :, column]
            grid_rows += scores.size
            seed_counts[window] = len(rows)
            if scores.size:
                best_fstat[window] = scores.max()
        seconds = time.perf_counter() - time_start
        logger.info("[GB_FSTAT_SEARCH %s] seed grids of %d windows: %.3e rows in %.1f s (%.1f us per row), seeds per "
                    "window %d to %d", self.name, len(searched), grid_rows, seconds, 1e6 * seconds / max(grid_rows, 1),
                    seed_counts.min(), seed_counts.max())
        return start, {"grid_rows": grid_rows, "seconds": seconds, "seed_counts": seed_counts, "best_fstat": best_fstat}

    def run_passes(self, holder, walker, bands, *, engine, periodic, seeds=None, after_pass=None):
        """Search windows in passes: a window that passes the gate has the best row of its stage 2 taken out of the
        walker's residual and is searched again, until no window passes or ``MAX_PASSES`` passes have run.

        The first pass searches all of ``bands``. Each later pass searches the windows that passed the gate in the pass
        before, with the same sources (``seeds``, or None for the prior start) and a seed grid made anew on the
        changed residual. Returns a list with one search dict of :meth:`run` for each pass; each holds ``pass_number``,
        ``windows`` (the indices into ``bands`` of the windows it searched) and ``seconds``, and a pass that another
        follows holds ``subtracted_rows`` (:meth:`_subtract_best_rows`). ``after_pass`` is called with the dict of each
        pass as soon as it ends, before the best rows are taken out. The subtractions change the walker's residual, so
        the caller keeps it with :meth:`restored_residual`.
        """
        passes = []
        window_index = np.arange(len(bands["ids"]))
        current, current_seeds = bands, seeds
        for pass_number in range(self.MAX_PASSES):
            time_start = time.perf_counter()
            searched = np.flatnonzero(current["active"])
            search = self.run(holder, walker, current, engine=engine, periodic=periodic, seeds=current_seeds)
            search["pass_number"], search["windows"] = pass_number, window_index[searched]
            search["seconds"] = time.perf_counter() - time_start
            passes.append(search)
            if after_pass is not None:
                after_pass(search)
            if "gate" not in search or not search["gate"]["detected"].any() or pass_number == self.MAX_PASSES - 1:
                break
            passing = search["gate"]["detected"]
            search["subtracted_rows"] = self._subtract_best_rows(holder, walker, search, engine)
            window_index = window_index[searched[passing]]
            current = {name: np.asarray(current[name])[searched[passing]]
                       for name in ("ids", "low_mhz", "high_mhz", "active")}
            current_seeds = None if current_seeds is None else current_seeds.subset(np.flatnonzero(passing))
        return passes

    def _subtract_best_rows(self, holder, walker, search, engine):
        """Take the best stage-2 row of each window that passed the gate out of the walker's residual, in one fill call.

        The best row is the cold row of the largest ln L of the window's chain. A window whose best row was not scored
        keeps its residual, and a warning names it. Returns the best rows (windows that passed, 8), NaN where nothing
        was taken out.
        """
        cold_ll = search["stage_2"]["cold_ll"]
        count = cold_ll.shape[0]
        log_likelihood = cold_ll.reshape(count, -1)
        best = np.argmax(log_likelihood, axis=1)
        rows = search["stage_2"]["cold_coords"].reshape(count, -1, self.NDIM)[np.arange(count), best]
        scored = log_likelihood[np.arange(count), best] > self.REJECTED_LL
        bands = search["bands"]
        passing = np.flatnonzero(bands["active"])[search["gate"]["detected"]]
        for window in passing[~scored]:
            logger.warning("[GB_FSTAT_SEARCH %s] the best row of the window %.6f to %.6f mHz was not scored and "
                           "stays in the residual", self.name, bands["low_mhz"][window], bands["high_mhz"][window])
        self._fill_rows(holder, walker, rows[scored], -1, engine)
        return np.where(scored[:, None], rows, np.nan)

    def _fill_rows(self, holder, walker, source_rows, factor, engine):
        """Put the templates of sampling rows into the walker's row of the container (factor +1) or take them out (-1).

        One fill call for all rows: the kernel adds with atomic operations, so rows of one walker that overlap are safe.
        """
        rows = np.asarray(source_rows, dtype=float).reshape(-1, self.NDIM)
        if len(rows) == 0:
            return
        xp = engine.xp
        params_phys = xp.asarray(self.parameter_transforms.both_transforms(rows))
        walker_index = xp.full(len(rows), int(walker), dtype=xp.int32)
        engine.fill_template(holder, params_phys, walker_index, None, factor=factor,
                             waveform_kwargs=self.waveform_kwargs)

    def add_sources_back(self, holder, walker, source_rows, *, engine):
        """Add the templates of sources back into the walker's residual, in one fill call.

        The input of a search that must see these sources: the data with them present. Pair it with
        :meth:`restored_residual`, which writes the saved row back.
        """
        self._fill_rows(holder, walker, source_rows, +1, engine)

    @staticmethod
    def _walker_row(holder, walker):
        """The walker's row of the container's flat data buffer: a view that the template fills write into."""
        split, intra = int(holder.split_map[walker]), int(holder.ac_to_intra[walker])
        size = int(holder.nchannels) * int(holder.data_length)
        return holder.linear_data_arr[split][intra * size:(intra + 1) * size]

    @contextmanager
    def restored_residual(self, holder, walker):
        """Keep the walker's residual through a block that changes it: copy it on entry, write it back on exit.

        Yields a dict that holds ``likelihood_before``, the walker's ln L on entry, and, after the block,
        ``likelihood_after`` and ``likelihood_difference``. The row is written back also when the block raises. Raises
        RuntimeError when the bytes of the row differ from the copy after the write back.
        """
        walker = int(walker)
        row = self._walker_row(holder, walker)
        device = None if holder.gpus is None else int(holder.gpu_map[walker])
        facts = {"likelihood_before": float(holder.likelihood(index=np.array([walker]))[0])}
        with holder.device_context(device):
            saved = row.copy()
        try:
            yield facts
        finally:
            with holder.device_context(device):
                row[:] = saved
                xp = get_array_module(row)
                # * compared as 64-bit words, so that a sign of zero or a NaN that changed is seen
                differing = bool(xp.any(row.view(xp.uint64) != saved.view(xp.uint64)))
            facts["likelihood_after"] = float(holder.likelihood(index=np.array([walker]))[0])
            facts["likelihood_difference"] = facts["likelihood_after"] - facts["likelihood_before"]
            if differing:
                raise RuntimeError("the walker's residual differs from its copy after the write back")

    @staticmethod
    def fit_descriptions(search, pass_number=0):
        """One fit description for each usable band of a search that fitted, in the order of the mixture's components,
        as :meth:`FStatSearchMemory.set_fits` and ``add_fits`` take it: the band's edges in mHz as the searched range,
        the mixture's weights, means, covariances and box as host arrays, the propose of the move, the walker the search
        ran on and the pass, and the largest sqrt(2F) of the band's first stage with the gate's threshold on it."""
        bands, gate, mixtures = search["bands"], search["gate"], search["mixtures"]
        searched = np.flatnonzero(bands["active"])
        usable = np.flatnonzero(gate["detected"])[mixtures["usable"]]
        largest = gate["snr"].reshape(len(searched), -1).max(axis=1)
        weights, means, covariances, _, _, mins, maxs = mixtures["components"]
        descriptions = []
        for order, position in enumerate(usable):
            band = searched[position]
            descriptions.append({
                "weights": asnumpy(weights[order]), "means": asnumpy(means[order]), "covs": asnumpy(covariances[order]),
                "mins": asnumpy(mins[order]), "maxs": asnumpy(maxs[order]),
                "low_mhz": float(bands["low_mhz"][band]), "high_mhz": float(bands["high_mhz"][band]),
                "search_number": int(search["num_proposals"]), "pass_number": int(pass_number),
                "walker": int(search["walker"]),
                "largest_snr": float(largest[position]), "threshold": float(gate["thresholds"][position]),
            })
        return descriptions

    # ==================================================================================================================
    # The search's logs and record
    # ==================================================================================================================

    def finish(self, search, time_start, outcome, warn=False):
        """The search's line in the run log, its block in the search log and, when asked, its saved record."""
        search["total_seconds"] = time.perf_counter() - time_start
        search["outcome"] = outcome
        (logger.warning if warn else logger.info)("[GB_FSTAT_SEARCH %s] %s", self.name, self._search_summary(search))
        settings = self.fstat_settings
        if settings.output_dir is None:
            return
        os.makedirs(settings.output_dir, exist_ok=True)
        with open(os.path.join(settings.output_dir, self.SEARCH_LOG_NAME), "a") as handle:
            handle.write(self._search_log_block(search))
        if settings.save_search_records != "none":
            self._save_record(self._search_record(search))

    def _search_summary(self, search):
        """One line: the propose, the walker, the bands searched and passing, the outcome and the times."""
        active = search["bands"]["active"]
        parts = [f"propose {search['num_proposals']}, walker {search['walker']}, {int(active.sum())} of "
                 f"{len(active)} bands searched"]
        if "gate" in search:
            gate = search["gate"]
            thresholds = ", ".join(f"{value:.2f}" for value in np.unique(gate["thresholds"]))
            parts.append(f"{int(gate['detected'].sum())} pass (thresholds {thresholds})")
        parts.append(search["outcome"])
        times = [f"{name} {search[key]['seconds']:.1f} s" for name, key in
                 (("stage 1", "stage_1"), ("stage 2", "stage_2"), ("mixtures", "mixtures")) if key in search]
        times.append(f"total {search['total_seconds']:.1f} s")
        return "; ".join(parts) + "; " + ", ".join(times)

    def _search_log_block(self, search):
        """The search's block in fstat_search.log: its line, the stages and one line per passing band."""
        lines = [f"{time.strftime('%Y-%m-%d %H:%M:%S')} {self.name}: {self._search_summary(search)}"]
        if "stage_1" in search:
            stage_1, likelihood = search["stage_1"], search["likelihood_1"]
            lines.append(
                f"  stage 1: {likelihood.rows} rows in {likelihood.calls} calls, {likelihood.seconds:.1f} s in the "
                f"F-statistic; cold acceptance {stage_1['acceptance_cold'].min():.3f} to "
                f"{stage_1['acceptance_cold'].max():.3f}")
        if "start" in search:
            replaced = search["start"]["replaced"]
            lines.append(f"  maximizers: {int(replaced.sum())} of {replaced.size} start rows moved to the maximum, "
                         f"{search['start']['seconds']:.1f} s")
        if "stage_2" in search:
            likelihood = search["likelihood_2"]
            lines.append(f"  stage 2: {likelihood.rows} rows in {likelihood.calls} calls, {likelihood.seconds:.1f} s "
                         "in the likelihood")
        if "gate" in search and search["gate"]["detected"].any():
            bands, gate = search["bands"], search["gate"]
            searched = np.flatnonzero(bands["active"])
            largest = gate["snr"].reshape(len(searched), -1).max(axis=1)
            mixtures = search.get("mixtures")
            counts = iter([] if mixtures is None or mixtures["components"] is None
                          else [len(asnumpy(weights)) for weights in mixtures["components"][0]])
            for order, position in enumerate(np.flatnonzero(gate["detected"])):
                band = searched[position]
                line = (f"    band {bands['ids'][band]}: {bands['low_mhz'][band]:.6f} to {bands['high_mhz'][band]:.6f} "
                        f"mHz, largest sqrt(2F) {largest[position]:.2f} against {gate['thresholds'][position]:.2f}")
                if "stage_2" in search:
                    line += f", stage-2 cold acceptance {search['stage_2']['acceptance_cold'][order]:.3f}"
                if mixtures is not None:
                    line += (f", {next(counts)} mixture components" if mixtures["usable"][order]
                             else ", chain not usable")
                lines.append(line)
        return "\n".join(lines) + "\n"

    def _search_record(self, search):
        """The search's arrays, under the keys of the port's earlier record; at "summary" without CHAIN_KEYS."""
        settings = self.fstat_settings
        bands = search["bands"]
        record = {
            "walker": search["walker"], "num_proposals": search["num_proposals"], "band_ids": bands["ids"],
            "band_low_mhz": bands["low_mhz"], "band_high_mhz": bands["high_mhz"], "active": bands["active"],
            "settings": json.dumps(asdict(settings)), "outcome": search["outcome"],
            "total_seconds": search["total_seconds"],
        }
        if "stage_1" in search:
            stage_1, likelihood, gate = search["stage_1"], search["likelihood_1"], search["gate"]
            snr = gate["snr"]
            record.update({
                "stage1_cold_fstat": stage_1["cold_ll"].astype(np.float32),
                "stage1_snr_quantiles": np.quantile(snr.reshape(len(snr), -1), [0.0, 0.05, 0.5, 0.95, 1.0], axis=1).T,
                "stage1_last_cold": stage_1["last_cold"], "stage1_acceptance_cold": stage_1["acceptance_cold"],
                "stage1_swap_acceptance": stage_1["swap_acceptance"], "stage1_seconds": stage_1["seconds"],
                "stage1_betas_start": np.asarray(settings.betas_1, dtype=float), "stage1_betas_end": stage_1["betas"],
                "stage1_rows": likelihood.rows, "stage1_calls": likelihood.calls,
                "stage1_likelihood_seconds": likelihood.seconds,
                "detected": gate["detected"], "detection_rule": "maximum", "detection_thresholds": gate["thresholds"],
                "detection_targets": gate["targets"],
            })
        if "start" in search:
            start = search["start"]
            record.update({"stage2_start": start["rows"], "stage2_start_fstat": start["fstat"],
                           "stage2_start_replaced": start["replaced"], "maximize_seconds": start["seconds"]})
        if "stage_2" in search:
            stage_2, likelihood = search["stage_2"], search["likelihood_2"]
            record.update({
                "stage2_cold_coords": stage_2["cold_coords"], "stage2_cold_ll": stage_2["cold_ll"],
                "stage2_acceptance_cold": stage_2["acceptance_cold"],
                "stage2_swap_acceptance": stage_2["swap_acceptance"],
                "stage2_betas_start": np.asarray(settings.betas_2, dtype=float), "stage2_betas_end": stage_2["betas"],
                "stage2_seconds": stage_2["seconds"], "stage2_rows": likelihood.rows, "stage2_calls": likelihood.calls,
                "stage2_likelihood_seconds": likelihood.seconds,
            })
        if "mixtures" in search:
            mixtures = search["mixtures"]
            record.update({"gmm_usable": mixtures["usable"], "gmm_seconds": mixtures["seconds"]})
            if mixtures["components"] is not None:
                record.update(self.padded_components(mixtures["components"]), gmm_layout="theta_lam",
                              gmm_chunk_bands=mixtures["chunk"])
        if settings.save_search_records != "full":
            for key in self.CHAIN_KEYS:
                record.pop(key, None)
        return record

    def _save_record(self, record):
        """The record as <move name>_search_<n>.npz in output_dir, n counting on from the files there, so that a
        continued run adds to them."""
        folder = self.fstat_settings.output_dir
        prefix = f"{self.name.replace(' ', '_')}_search_"
        if self._next_record is None:
            taken = [int(name[len(prefix):-4]) for name in os.listdir(folder)
                     if name.startswith(prefix) and name.endswith(".npz") and name[len(prefix):-4].isdigit()]
            self._next_record = max(taken, default=-1) + 1
        np.savez_compressed(os.path.join(folder, f"{prefix}{self._next_record:05d}.npz"), **record)
        self._next_record += 1


class FStatUnion:
    """The accumulated union of the band fits of every search of :class:`GBFStatRJMove`, whose mixture is the move's RJ
    proposal.

    Every fit of a usable band is kept; nothing is replaced or removed. A band holds many sources, so one fit can span
    several f0 peaks: the fit's components, sorted by f0, are cut into peaks where two neighbours lie more than
    ``GROUP_HALF_WIDTH_BINS`` bins (1 / Tobs) apart. Peaks of the same band whose f0 lies within that width of a group's
    anchor form one source group: a peak joins the nearest such group, or starts one with its own f0 as the anchor.

    A group's weight is the mean, over the fits that hold it, of the peak's share of its fit, so a side peak that took
    a small part of a chain stays small. Each fit inside a group has the same share of it, and inside a peak the fitted
    component weights apply. With one peak per fit every group has the same weight. :meth:`freeze` fixes the union for
    the rest of the run, so that the kept steps have a fixed proposal.

    The union is bound to the run's bin width once (:meth:`bind`); it saves itself after every change.

    Args:
        path: The file the union saves itself to and loads at the bind; None keeps it in memory only.
        resume: True for a run that resumes: the bind then loads the file when it exists. False for a run that starts
            fresh: the bind then raises ValueError when the file exists, so that a file left by an earlier run in the
            same folder cannot seed a new run.
    """

    # Largest f0 gap (bins of 1 / Tobs) inside a peak of a fit, and half width of the window around a group's anchor
    GROUP_HALF_WIDTH_BINS = 0.5
    # A fit's seven component parts, in the order of FullGaussianMixtureModel's arguments
    PARTS = ("weights", "means", "covs", "invcovs", "dets", "mins", "maxs")
    # A fit's numbers saved as floats
    FLOAT_KEYS = ("low_mhz", "high_mhz", "largest_snr", "threshold")
    # The bin width of a restarted run is computed again, so two widths agree when they agree to this
    BIN_RELATIVE_TOLERANCE = 1e-12
    # The format of the file, stored in it (2: a group per component; 1 had one per fit)
    FILE_FORMAT = 2

    def __init__(self, path=None, resume=False):
        self.path = None if path is None else os.fspath(path)
        self.resume = bool(resume)
        self._bin_mhz = None
        # one dict per fit: the seven parts (host arrays), the group of each component, its band, search number, walker
        # and gate numbers
        self._fits = []
        # one (band id, f0 in mHz) per group
        self._anchors = []
        self._frozen = False

    def bind(self, bin_mhz):
        """Bind the union to the run's bin width (1 / Tobs in mHz) and load the file when the run resumes.

        A second bind with the same width does nothing. Raises ValueError for a width that is not positive, a second
        bind or a file with another width, a file of a run that does not resume, and a file that cannot be read.
        """
        bin_mhz = float(bin_mhz)
        if not np.isfinite(bin_mhz) or bin_mhz <= 0.0:
            raise ValueError(f"the union's bin width must be positive, not {bin_mhz}")
        if self._bin_mhz is not None:
            self._require_same_bin(bin_mhz, "this bind")
            return
        file_exists = self.path is not None and os.path.exists(self.path)
        if file_exists and not self.resume:
            raise ValueError(f"the F-statistic union file {self.path} exists, but this run does not resume: remove "
                             "the file, use another folder, or bind a union made with resume=True")
        self._bin_mhz = bin_mhz
        if file_exists:
            try:
                self._load()
            except Exception:
                self._bin_mhz = None
                raise

    @property
    def is_bound(self):
        return self._bin_mhz is not None

    @property
    def frozen(self):
        """True after :meth:`freeze`: the union takes no new fit. The flag is saved."""
        return self._frozen

    @property
    def num_fits(self):
        return len(self._fits)

    @property
    def num_groups(self):
        return len(self._anchors)

    @property
    def num_components(self):
        return int(sum(len(fit["weights"]) for fit in self._fits))

    def summary(self):
        """The union's size, for the log."""
        return (f"{self.num_fits} fits in {self.num_groups} groups, {self.num_components} components"
                + (", frozen" if self._frozen else ""))

    @staticmethod
    def component_f0_mhz(fit):
        """The f0 (mHz) of each component's mean, mapped back from the fit's box."""
        mins, maxs = np.ravel(fit["mins"]), np.ravel(fit["maxs"])
        column = FStatSearchBase.COL_F0
        return mins[column] + (fit["means"][:, column] + 1.0) * 0.5 * (maxs[column] - mins[column])

    @classmethod
    def peaks(cls, fit, largest_gap_mhz):
        """The f0 peaks of a fit, low to high: for each, its component indices and their weighted mean f0 (mHz)."""
        f0 = cls.component_f0_mhz(fit)
        order = np.argsort(f0, kind="stable")
        cuts = np.flatnonzero(np.diff(f0[order]) > largest_gap_mhz) + 1
        # * a component of weight zero takes part in the cut; a peak of such components alone has their plain mean
        return [(members, float(np.average(f0[members], weights=fit["weights"][members])
                                if np.sum(fit["weights"][members]) > 0.0 else np.mean(f0[members])))
                for members in np.split(order, cuts)]

    @classmethod
    def fits_of_search(cls, search):
        """One fit for each usable band of a search that fitted, in the order of the mixture's components (the rule of
        :meth:`FStatResidualSearch.fit_descriptions`): the seven parts as host arrays, the band's id and edges in mHz,
        the propose of the move, the walker the search ran on, and the band's largest stage-1 sqrt(2F) with the gate's
        threshold on it."""
        bands, gate, mixtures = search["bands"], search["gate"], search["mixtures"]
        searched = np.flatnonzero(bands["active"])
        usable = np.flatnonzero(gate["detected"])[mixtures["usable"]]
        largest = np.asarray(asnumpy(gate["snr"])).reshape(len(searched), -1).max(axis=1)
        fits = []
        for order, position in enumerate(usable):
            band = searched[position]
            fit = {part: np.array(asnumpy(values[order]), dtype=np.float64)
                   for part, values in zip(cls.PARTS, mixtures["components"])}
            fit["mins"], fit["maxs"] = np.ravel(fit["mins"]), np.ravel(fit["maxs"])
            fit.update(band_id=int(bands["ids"][band]), low_mhz=float(bands["low_mhz"][band]),
                       high_mhz=float(bands["high_mhz"][band]), search_number=int(search["num_proposals"]),
                       walker=int(search["walker"]), largest_snr=float(largest[position]),
                       threshold=float(asnumpy(gate["thresholds"])[position]))
            fits.append(fit)
        return fits

    def add_fits(self, fits):
        """Add the fits of one search (dicts as :meth:`fits_of_search` makes them) and save. Returns the number of
        groups they started. Raises ValueError when the union is frozen or not bound."""
        self._require_bound()
        if self._frozen:
            raise ValueError("the F-statistic union is frozen and takes no new fit")
        half_width = self.GROUP_HALF_WIDTH_BINS * self._bin_mhz
        new_groups = 0
        groups_of_band = {}
        for group, (band, _f0) in enumerate(self._anchors):
            groups_of_band.setdefault(band, []).append(group)
        for fit in fits:
            fit = dict(fit)
            fit["component_groups"] = np.empty(len(fit["weights"]), dtype=np.int64)
            candidates = groups_of_band.setdefault(fit["band_id"], [])
            for members, f0_mhz in self.peaks(fit, half_width):
                distances = [abs(self._anchors[group][1] - f0_mhz) for group in candidates]
                if distances and min(distances) <= half_width:
                    fit["component_groups"][members] = candidates[int(np.argmin(distances))]
                else:
                    fit["component_groups"][members] = len(self._anchors)
                    candidates.append(len(self._anchors))
                    self._anchors.append((fit["band_id"], f0_mhz))
                    new_groups += 1
            self._fits.append(fit)
        if fits:
            self._save()
        return new_groups

    def component_weights(self):
        """The weight of every component in the union's mixture, one array per fit; all of them sum to one."""
        total_share, fits_per_group = np.zeros(len(self._anchors)), np.zeros(len(self._anchors))
        own_weights, peak_shares = [], []
        for fit in self._fits:
            own = fit["weights"] / np.sum(fit["weights"])
            groups, position = np.unique(fit["component_groups"], return_inverse=True)
            share = np.bincount(position, weights=own)
            total_share[groups] += share
            fits_per_group[groups] += share > 0.0
            own_weights.append(own)
            peak_shares.append(share[position])
        # * A component's weight is (the group's mean share) x (1 / the group's fits) x (its part of the fit's peak);
        # * the groups' mean shares are divided by their sum.
        mean_share = total_share / np.maximum(fits_per_group, 1.0)
        per_fit = mean_share / np.sum(mean_share) / np.maximum(fits_per_group, 1.0)
        # ! a peak of components of weight zero holds no share, and its components keep weight zero
        return [per_fit[fit["component_groups"]] * np.divide(own, share, out=np.zeros_like(own), where=share > 0.0)
                for fit, own, share in zip(self._fits, own_weights, peak_shares)]

    def components(self):
        """The seven component lists of every fit for :class:`FullGaussianMixtureModel`, with the union's weights, or
        None while the union is empty."""
        if not self._fits:
            return None
        parts = [[fit[part] for fit in self._fits] for part in self.PARTS]
        # * FullGaussianMixtureModel divides every weight by the number of fits
        parts[0] = [weights * len(self._fits) for weights in self.component_weights()]
        return parts

    def descriptions(self):
        """Every fit as a description for :meth:`FStatSearchMemory.set_fits`: its components' weights in the union,
        scaled to one, with their sum as the fit's share, so that the fits of a band weigh in the memory as they do in
        the union."""
        return [dict(weights=weights / np.sum(weights), means=fit["means"], covs=fit["covs"], mins=fit["mins"],
                     maxs=fit["maxs"], low_mhz=fit["low_mhz"], high_mhz=fit["high_mhz"],
                     search_number=fit["search_number"], walker=fit["walker"], largest_snr=fit["largest_snr"],
                     threshold=fit["threshold"], share=float(np.sum(weights)))
                for fit, weights in zip(self._fits, self.component_weights())]

    def freeze(self):
        """Fix the union for the rest of the run and save the flag; asking again does nothing."""
        if not self._frozen:
            self._frozen = True
            self._save()

    # ==================================================================================================================
    # The file
    # ==================================================================================================================

    def _require_bound(self):
        if self._bin_mhz is None:
            raise ValueError("the F-statistic union is not bound to a bin width; call bind() first")

    def _require_same_bin(self, bin_mhz, what):
        if not np.isclose(bin_mhz, self._bin_mhz, rtol=self.BIN_RELATIVE_TOLERANCE, atol=0.0):
            raise ValueError(f"{what} has the bin width {bin_mhz} mHz, the union {self._bin_mhz} mHz")

    def _state_arrays(self):
        """The state as arrays: the parts padded over the fits to the largest component count."""
        num_fits = len(self._fits)
        counts = np.array([len(fit["weights"]) for fit in self._fits], dtype=np.int64)
        largest = int(counts.max(initial=0))
        ndim = len(self._fits[0]["mins"]) if self._fits else 0
        arrays = dict(file_format=self.FILE_FORMAT, bin_mhz=self._bin_mhz, frozen=self._frozen,
                      component_counts=counts)
        for part in self.PARTS:
            if part in ("mins", "maxs"):
                arrays[part] = np.array([fit[part] for fit in self._fits]).reshape(num_fits, ndim)
                continue
            shape = self._fits[0][part].shape[1:] if self._fits else ()
            padded = np.zeros((num_fits, largest) + shape)
            for index, fit in enumerate(self._fits):
                padded[index, : counts[index]] = fit[part]
            arrays[part] = padded
        # * -1 pads the groups: 0 is a group
        arrays["component_groups"] = np.full((num_fits, largest), -1, dtype=np.int64)
        for index, fit in enumerate(self._fits):
            arrays["component_groups"][index, : counts[index]] = fit["component_groups"]
        for key in ("band_id", "search_number", "walker"):
            arrays[key] = np.array([fit[key] for fit in self._fits], dtype=np.int64)
        for key in self.FLOAT_KEYS:
            arrays[key] = np.array([fit[key] for fit in self._fits], dtype=np.float64)
        arrays["anchor_band_id"] = np.array([band for band, _f0 in self._anchors], dtype=np.int64)
        arrays["anchor_f0_mhz"] = np.array([f0 for _band, f0 in self._anchors], dtype=np.float64)
        return arrays

    def _save(self):
        """Write the state to ``path`` under a temporary name and rename it over the file, so that a reader or a crash
        never sees half a file. Does nothing without a path."""
        if self.path is None:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        temporary = self.path + ".tmp"
        with open(temporary, "wb") as handle:
            np.savez_compressed(handle, **self._state_arrays())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)

    def _load(self):
        """Read the file into the state. Raises ValueError for a file that cannot be read, of another format or made for
        another bin width; the state is changed only when the whole file is valid."""
        try:
            with np.load(self.path, allow_pickle=False) as stored:
                arrays = {key: stored[key] for key in stored.files}
        except Exception as error:
            raise ValueError(f"cannot read the F-statistic union file {self.path}: {error}") from error
        if int(arrays.get("file_format", -1)) != self.FILE_FORMAT:
            raise ValueError(f"{self.path} has file format {arrays.get('file_format')}, expected {self.FILE_FORMAT}")
        self._require_same_bin(float(arrays["bin_mhz"]), f"the file {self.path}")
        fits = []
        for index, count in enumerate(arrays["component_counts"]):
            fit = {part: arrays[part][index].copy() if part in ("mins", "maxs") else arrays[part][index, :count].copy()
                   for part in self.PARTS}
            fit["component_groups"] = arrays["component_groups"][index, :count].copy()
            fit.update({key: int(arrays[key][index]) for key in ("band_id", "search_number", "walker")})
            fit.update({key: float(arrays[key][index]) for key in self.FLOAT_KEYS})
            fits.append(fit)
        self._fits = fits
        self._anchors = [(int(band), float(f0)) for band, f0 in zip(arrays["anchor_band_id"], arrays["anchor_f0_mhz"])]
        self._frozen = bool(arrays["frozen"])


class GBFStatRJMove(FStatSearchBase, GBSpecialBase):
    """Reversible-jump GB move whose births come from an F-statistic search of the bands, on the STFT/DFFR response.

    It keeps production's pass (band sorter, cells, scan, in-model repeats, tempering, write-back). :meth:`setup`
    searches when the schedule of ``search_interval`` says so. A search runs on the residual of one cold walker (the
    setting ``search_walker``: drawn uniformly, or the one with the highest likelihood), in every interior band that is
    not shut off, in the steps of :class:`FStatResidualSearch`: the F-statistic over f0, fdot and the sky (stage 1),
    the gate on its maximum, the full likelihood over every column of the passing bands (stage 2) and one Gaussian
    mixture per passing band over theta+- = 2 psi +- phi0 with theta+-, lam periodic. The fits go to the union of every
    search (:class:`FStatUnion`), whose mixture is the RJ proposal (:class:`FStatPhaseProposal`): a fit stays in it
    when later searches no longer pass its band, so that the walkers that still lack its source keep access to it.

    :meth:`apply_settings` freezes the union at the start of the kept steps: from then on the move searches no more
    and its proposal is fixed, so the kept samples come from an exact Metropolis-Hastings kernel. The union saves
    itself, so that a restart keeps its fits and the freeze.

    The move keeps the schedule, the choice of the bands with the history that shuts them off, and the union. The
    search writes one line to the run log and a block to ``fstat_search.log``, and saves its record when
    ``save_search_records`` asks for one. The columns, the constants and the math of the search are class attributes
    of the move as well (:class:`FStatSearchBase`).

    Given a search memory, the move also mirrors its union in it, for the split and merge move to read: after every
    search that added to the union, every fit of the union as a fit of the kind "residual", with the share that gives
    each source group of a band the same weight. A fixed memory refuses the list without a change to the move.

    Args:
        *args: :class:`GBSpecialBase`'s arguments.
        fstat_settings: The search's settings; None takes the defaults of :class:`GBFStatSettings`.
        fstat_search_memory: The search memory that takes the fit of each search (:class:`FStatSearchMemory`), which the
            split and merge move binds; None writes nothing. The recipe builders hand it over.
        fstat_union: The union of the searches' fits (:class:`FStatUnion`), which the move binds to its bin width; None
            keeps one in memory only. The recipe builders hand over one that saves itself in the run's artifacts.
        **kwargs: :class:`GBSpecialBase`'s keyword arguments.
    """

    # The search memory that takes the fit of each search, or None (set by the constructor)
    fstat_search_memory = None

    def __init__(self, *args, fstat_settings: Optional[GBFStatSettings] = None,
                 fstat_search_memory: Optional[FStatSearchMemory] = None,
                 fstat_union: Optional[FStatUnion] = None, **kwargs):
        # * always an RJ move: its proposal only arrives with the first search, after construction
        super().__init__(*args, **{**kwargs, "is_rj_prop": True})
        self.fstat_settings = deepcopy(fstat_settings) if fstat_settings is not None else GBFStatSettings()
        settings = self.fstat_settings
        if not isinstance(self._basis_settings, STFTSettings):
            raise NotImplementedError(
                f"{type(self).__name__} searches on the STFT response only, not on "
                f"{type(self._basis_settings).__name__}."
            )
        response = getattr(self.gb_stft_comp, "response", None)
        if response != "dffr":
            raise NotImplementedError(
                f"{type(self).__name__} computes its F-statistic with the DFFR response only, not {response!r}."
            )
        # * The value rules are GBFStatSettings' own (__post_init__); output_dir is filled by the builders, so here.
        if settings.save_search_records != "none" and settings.output_dir is None:
            raise ValueError(
                "fstat_settings: save_search_records needs output_dir; the recipe builders set "
                "<run>_artifacts/fstat_search/"
            )
        if fstat_search_memory is not None and not isinstance(fstat_search_memory, FStatSearchMemory):
            raise TypeError(
                f"{type(self).__name__}: fstat_search_memory must be an FStatSearchMemory or None, not "
                f"{type(fstat_search_memory).__name__}"
            )
        self.fstat_search_memory = fstat_search_memory
        if fstat_union is not None and not isinstance(fstat_union, FStatUnion):
            raise TypeError(
                f"{type(self).__name__}: fstat_union must be an FStatUnion or None, not {type(fstat_union).__name__}"
            )
        self.fstat_union = fstat_union if fstat_union is not None else FStatUnion()
        # * the bin of the STFT span, as the split and merge's _coherent_bin_mhz; a resumed run loads its union here
        basis = self._basis_settings
        self.fstat_union.bind(1e3 / (float(basis.NT) * float(basis.dt)))
        if self.fstat_union.num_fits:
            logger.info("[GB_FSTAT_UNION %s] loaded: %s", self.name, self.fstat_union.summary())
        # the search of this move, built at the first search (see residual_search)
        self._residual_search = None

    @property
    def residual_search(self):
        """The search this move runs, built at the first use from the move's own settings, priors, transforms, name and
        backend."""
        if self._residual_search is None:
            self._residual_search = FStatResidualSearch(
                self.fstat_settings, priors=self.priors, parameter_transforms=self.parameter_transforms,
                phase_maximize=self.phase_maximize, waveform_kwargs=self.waveform_kwargs, name=self.name,
                force_backend=self.force_backend)
        return self._residual_search

    def setup(self, model, branches):
        """Search when this propose is due, else keep the union's proposal; a frozen union searches no more.

        The search runs at the move's proposes 0, M, 2M and so on, with M the setting ``search_interval`` (1: at every
        propose). ``num_proposals`` counts the move's earlier proposes (``propose()`` raises it after ``setup()``). A
        move without a proposal searches whatever the schedule, since ``propose()`` skips the whole propose of an RJ
        move that has none: after searches that found nothing. After a restart the proposal is built again from the
        union that the move loaded.
        """
        union = self.fstat_union
        if self.rj_proposal_distribution is None and union.num_fits:
            self._use_union_proposal()
        if union.frozen:
            return
        interval = int(self.fstat_settings.search_interval)
        if self.num_proposals % interval != 0 and self.rj_proposal_distribution is not None:
            logger.info("[GB_FSTAT_SEARCH %s] propose %d: no search (interval %d); the union's proposal stays",
                        self.name, self.num_proposals, interval)
            return
        self._search(model, branches)

    # ==================================================================================================================
    # The search of the move: its bands, its history and its proposal
    # ==================================================================================================================

    def _search(self, model, branches):
        """One search of a cold walker's residual (:meth:`_search_walker`, :meth:`FStatResidualSearch.run`), then the
        history row, the union and the proposal of this move, then the logs and the record
        (:meth:`FStatResidualSearch.finish`) and, with a memory, the fit in it (:meth:`_write_fit_to_memory`)."""
        time_start = time.perf_counter()
        holder = model.analysis_container_arr
        walker = self._search_walker(model, holder)
        search = self.residual_search.run(holder, walker, self._search_bands(),
                                          engine=self._likelihood_engine, periodic=self.periodic)
        search["num_proposals"] = int(self.num_proposals)
        status = search["status"]
        union = self.fstat_union
        if "gate" in search:
            self._record_found_bands(search["bands"], search["gate"])
        if status == "no_range" and union.num_fits:
            outcome = f"every band is shut off; the union stays the proposal ({union.summary()})"
        elif status == "no_range":
            self.rj_proposal_distribution = self.gpu_priors if self.backend.uses_cupy else self.priors
            outcome = "every band is shut off and the union is empty; the prior is the proposal"
        elif status == "no_detection":
            outcome = f"no band passes; the union stays the proposal ({union.summary()})"
        elif status == "no_usable_fit":
            outcome = f"no passing band has a usable stage-2 chain; the union stays the proposal ({union.summary()})"
        else:
            new_groups = union.add_fits(FStatUnion.fits_of_search(search))
            self._use_union_proposal()
            outcome = (f"{int(search['mixtures']['usable'].sum())} bands added to the union, {new_groups} new groups "
                       f"({union.summary()})")
        self.residual_search.finish(search, time_start, outcome, warn=status == "no_usable_fit")
        if self.fstat_search_memory is not None:
            self._write_fit_to_memory(search)
        # * The search of this propose is over; kept, its holder would take memory on every card from the proposals of
        # * all GB moves. The containers leave with ``search`` when this method ends.
        self.residual_search.release_search_holder()

    def _search_bands(self):
        """The interior bands (the two edge bands are only neighbours): their ids, their f0 edges in mHz and the mask of
        those searched, which leaves out the bands that found nothing in the last ``shutoff_band_iteration`` searches
        and lie wholly above ``shutoff_high_frequency_threshold`` or wholly below ``shutoff_low_frequency_threshold``."""
        settings = self.fstat_settings
        edges_mhz = asnumpy(self.band_edges) * 1e3
        ids = np.array([0]) if self.num_bands == 1 else np.arange(1, self.num_bands - 1)
        low, high = edges_mhz[ids], edges_mhz[ids + 1]
        active = np.ones(len(ids), dtype=bool)
        history = getattr(self, "found_source_in_band", None)
        iterations = int(settings.shutoff_band_iteration)
        if history is not None and len(history) >= iterations:
            silent = np.all(~history[-iterations:], axis=0)
            # * two separate shutoffs, each off when its threshold is None
            eligible = np.zeros(len(ids), dtype=bool)
            if settings.shutoff_high_frequency_threshold is not None:
                eligible |= low * 1e-3 >= float(settings.shutoff_high_frequency_threshold)
            if settings.shutoff_low_frequency_threshold is not None:
                eligible |= high * 1e-3 <= float(settings.shutoff_low_frequency_threshold)
            active = ~(silent & eligible)
        return {"ids": ids, "low_mhz": low, "high_mhz": high, "active": active}

    def _record_found_bands(self, bands, gate):
        """Append this search's row to the history that shuts bands off: the bands that passed the gate."""
        found_row = np.zeros(len(bands["ids"]), dtype=bool)
        found_row[np.flatnonzero(bands["active"])[gate["detected"]]] = True
        history = getattr(self, "found_source_in_band", None)
        self.found_source_in_band = found_row[None] if history is None else np.vstack([history, found_row])

    def _proposal_from_fit(self, components):
        """The RJ proposal from the fit's seven component lists: one mixture over every band, wrapped by
        :class:`FStatPhaseProposal`."""
        mixture = FullGaussianMixtureModel(*components, use_cupy=self.backend.uses_cupy, periodic=self.GMM_PERIODIC)
        return FStatPhaseProposal(mixture)

    def _use_union_proposal(self):
        """Make the union's mixture, with its group weights, the RJ proposal."""
        self.rj_proposal_distribution = {"gb": self._proposal_from_fit(self.fstat_union.components())}

    def _search_walker(self, model, holder):
        """The cold walker whose residual this search reads (one row of ``holder`` per cold walker): drawn uniformly
        with the sampler's random state for ``search_walker = "random"``, the highest likelihood for "max_ll"."""
        log_like = asnumpy(holder.likelihood())
        if self.fstat_settings.search_walker == "max_ll":
            return int(np.argmax(log_like))
        return int(getattr(model, "random", np.random).randint(len(log_like)))

    def apply_settings(self, *, fix_search_part: Optional[bool] = None) -> None:
        """Change the move's settings at a recipe step, in the form of the split and merge's ``apply_settings``:
        keyword arguments only, and None keeps the current value.

        ``fix_search_part=True`` freezes the union (:meth:`FStatUnion.freeze`): from then on the move searches no more
        and its proposal stays; asking again does nothing more. ``fix_search_part=False`` asks to release a frozen
        union, which raises ValueError: the freeze holds for the rest of the run.
        """
        if fix_search_part is None:
            return
        if not isinstance(fix_search_part, (bool, np.bool_)):
            raise ValueError(f"{self.name}: fix_search_part must be True, False or None, not {fix_search_part!r}")
        union = self.fstat_union
        if not fix_search_part:
            if union.frozen:
                raise ValueError(f"{self.name}: a frozen F-statistic union cannot be released")
            return
        if union.frozen:
            return
        union.freeze()
        logger.info("[GB_FSTAT_UNION %s] frozen at propose %d: %s", self.name, self.num_proposals, union.summary())
        if not union.num_fits:
            logger.warning("[GB_FSTAT_UNION %s] the union is frozen empty: no F-statistic fit for the rest of the run",
                           self.name)

    # ==================================================================================================================
    # The search memory: the fit of each search, for the split and merge
    # ==================================================================================================================

    def _write_fit_to_memory(self, search):
        """Mirror the union in the memory's fits of the kind "residual" (:meth:`FStatSearchMemory.set_fits`), for the
        split and merge to read.

        After a search that added to the union the memory gets every fit of the union with its group's share
        (:meth:`FStatUnion.descriptions`); after any other search the union, and so the memory, stays as it was. A
        fixed memory refuses the list and the move goes on as before. A description that the memory's check refuses
        (:meth:`FStatSearchMemory.screen_fits`) is left out with a warning and does not stop the run: the other fits are
        set. Called by :meth:`_search` after the search's log and record are written.
        """
        if search["status"] != "fitted":
            return
        memory = self.fstat_search_memory
        descriptions = self.fstat_union.descriptions()
        fits, refused = memory.screen_fits(memory.KIND_RESIDUAL, descriptions)
        for position, reason in refused:
            logger.warning(
                "[GB_SEARCH_MEMORY %s] propose %d: the union's fit of the band %.6f to %.6f mHz is refused by the memory "
                "and left out: %s", self.name, search["num_proposals"], descriptions[position]["low_mhz"],
                descriptions[position]["high_mhz"], reason)
        stored = memory.set_fits(memory.KIND_RESIDUAL, fits)
        logger.info(
            "[GB_SEARCH_MEMORY %s] propose %d: %s", self.name, search["num_proposals"],
            f"fits of the union: {len(fits)} set, version {memory.version}" if stored
            else f"the memory is fixed, fits of the union: {len(fits)} not stored")


# ======================================================================================================================
# The objects the F-statistic search hands to Eryn and the band sorter
# ======================================================================================================================


class BandMaskTransform:
    """Band restriction of the run prior through Eryn's per-sampler prior transform.

    Eryn's ``EnsembleSampler(nsamplers=...)`` calls ``transform_to_prior_basis(coords, samplers_running_idx)`` on a copy
    of the (n_running, ntemps, nwalkers, ndim) coordinates before it evaluates the prior, then ``adjust_logp(logp,
    samplers_running_idx)``. Sampler s covers [f0_low[s], f0_high[s]] in mHz: an f0 outside it is moved to
    ``outside_f0_mhz``, below the run prior's f0 range, where the prior is -inf. Inside the band the density is the run
    prior's own, its f0-dependent fdot bounds included. The band's normalisation is one constant per sampler, which
    neither the stretch nor the swaps inside a sampler see, so ``adjust_logp`` adds nothing.
    """

    def __init__(self, f0_low_mhz, f0_high_mhz, outside_f0_mhz):
        self.f0_low = np.asarray(f0_low_mhz, dtype=float)
        self.f0_high = np.asarray(f0_high_mhz, dtype=float)
        if self.f0_low.shape != self.f0_high.shape or np.any(self.f0_high <= self.f0_low):
            raise ValueError("every band needs f0_low < f0_high")
        self.outside_f0 = float(outside_f0_mhz)

    def transform_to_prior_basis(self, coords, samplers_running_idx):
        low = self.f0_low[samplers_running_idx][:, None, None]
        high = self.f0_high[samplers_running_idx][:, None, None]
        # a view of the f0 column, so the assignment changes Eryn's buffer in place
        f0_column = coords[..., GBFStatRJMove.COL_F0]
        f0_column[(f0_column < low) | (f0_column > high)] = self.outside_f0

    def adjust_logp(self, logp, samplers_running_idx):
        return logp


class FStatSearchLikelihood:
    """Vectorized likelihood of a search sampler against one walker's residual: sampling-basis rows (numpy) to one
    value per row (numpy).

    ``fstat=True`` gives F (stage 1), ``fstat=False`` the full ln L of the band engine's ``get_ll`` (stage 2), both
    against the residual that each of ``owners`` (rows of ``holder``) holds: the walker itself, or its copy on every
    card, which then take equal blocks of each call's rows. :meth:`terms` gives the F-statistic terms that the
    maximizers solve. Counts the calls, the rows and the seconds.
    """

    def __init__(self, engine, holder, owners, transform, fstat, phase_maximize=False, waveform_kwargs=None):
        self.engine, self.holder = engine, holder
        self.owners = np.atleast_1d(np.asarray(owners, dtype=np.int32))
        self.transform, self.fstat = transform, bool(fstat)
        self.phase_maximize = bool(phase_maximize)
        self.waveform_kwargs = {} if waveform_kwargs is None else waveform_kwargs
        self.calls, self.rows, self.seconds = 0, 0, 0.0

    def row_owners(self, num_rows):
        """The holder row that each of ``num_rows`` rows reads: equal consecutive blocks, one per owner."""
        xp = self.engine.xp
        blocks = (xp.arange(num_rows) * len(self.owners)) // max(num_rows, 1)
        return xp.asarray(self.owners)[blocks]

    def terms(self, params_phys):
        """F-statistic terms of waveform rows against the owners' residual: N (n, 4), M (n, 10) and 2F (n).

        One ``get_fstat_terms_stft`` call (the templates T+ and Tx of a row in one pass) per split of the band engine's
        plan, with the split's own comp and window starts, as the engine's ``get_ll`` runs, so the search sees the
        sampling's response, grid and noise. Rows whose f0 bin falls outside the grid are not run (the engine's
        central-bin keep), and their terms stay zero. Returns N, the upper triangle of M (``numpy.triu_indices(4)``
        order), 2F and the keep mask, in xp.
        """
        engine, holder = self.engine, self.holder
        xp = engine.xp
        params_phys = xp.atleast_2d(xp.asarray(params_phys, dtype=xp.float64))
        num_rows = int(params_phys.shape[0])
        projections = xp.zeros((num_rows, 4))
        overlaps = xp.zeros((num_rows, 10))
        two_f = xp.zeros(num_rows)
        keep = engine._central_bin_keep(params_phys)
        if bool(keep.any()):
            rows_kept = xp.where(keep)[0]
            walker_index = self.row_owners(int(rows_kept.shape[0]))
            plan = engine._split_plan(holder, walker_index, walker_index)
            plan_rows = [rows_kept[sub_rows] for _split, sub_rows, _data, _noise, _device in plan]
            # ! Each owner's block goes to its split, and every split launches before any is waited for. A split on
            # ! another card than the caller's runs on its own stream: it waits for the caller's rows and parameters, and
            # ! the caller waits for its outputs before copying them, as the engine's get_ll does; without the waits the
            # ! copies read zero-filled outputs.
            caller_ready = engine._stream_event(plan[0][4]) if plan else None
            launched = []
            for (split, _sub_rows, intra_data, intra_noise, device), rows in zip(plan, plan_rows):
                with holder.device_context(device):
                    engine._wait_events(caller_ready)
                    comp = engine._comp_for_split(holder, split, device)
                    outputs = comp.get_fstat_terms_stft(
                        params_phys[rows], data_index=intra_data, noise_index=intra_noise,
                        start_freq_inds=engine._split_start_inds(holder, split))
                    launched.append((rows, outputs, engine._stream_event(device)))
            for rows, (projections_split, overlaps_split, two_f_split), ready in launched:
                engine._wait_events(ready)
                projections[rows] = projections_split
                overlaps[rows] = overlaps_split
                two_f[rows] = two_f_split
        return projections, overlaps, two_f, keep

    def __call__(self, coords):
        time_start = time.perf_counter()
        xp = self.engine.xp
        coords = np.atleast_2d(np.asarray(coords, dtype=float))
        # the transform runs on the host: Eryn's arrays are numpy, and it is a few array operations per row
        params_phys = xp.asarray(self.transform.both_transforms(coords))
        if self.fstat:
            _, _, two_f, keep = self.terms(params_phys)
            values = xp.where(keep, 0.5 * two_f, GBFStatRJMove.REJECTED_LL)
        else:
            walker_index = self.row_owners(coords.shape[0])
            values = self.engine.get_ll(self.holder, params_phys, data_index=walker_index, noise_index=walker_index,
                                        N_vals=None, phase_maximize=self.phase_maximize,
                                        waveform_kwargs=self.waveform_kwargs)
        out = np.asarray(asnumpy(values), dtype=float)
        # Eryn refuses NaN; a value that is not finite means the row could not be scored
        out[~np.isfinite(out)] = GBFStatRJMove.REJECTED_LL
        self.calls += 1
        self.rows += coords.shape[0]
        self.seconds += time.perf_counter() - time_start
        return out


class FStatPhaseProposal:
    """RJ birth proposal of the F-statistic move on sampling rows, from a mixture over the theta rows
    (:meth:`GBFStatRJMove.theta_rows`).

    ``mixture`` is a :class:`FullGaussianMixtureModel` with theta+, theta- and lam periodic. The template is the same at
    the four points (phi0, psi), (phi0, psi + pi), (phi0 + pi, psi + pi/2) and (phi0 + pi, psi + 3 pi/2) of
    [0, 2 pi)^2, where theta+- agree, and a draw takes one of them with probability 1/4. The map from (phi0, psi) to
    (theta+, theta-) has Jacobian 4, so the density of a row is the mixture's at its theta+-.
    """

    def __init__(self, mixture):
        self.mixture = mixture
        self.xp = cp if mixture.use_cupy else np

    def rvs(self, size=1):
        xp = self.xp
        move = GBFStatRJMove
        shape = (size,) if isinstance(size, (int, np.integer)) else tuple(size)
        rows = self.mixture.rvs(size=(int(np.prod(shape)),))
        theta_plus, theta_minus = rows[:, move.COL_PHI0].copy(), rows[:, move.COL_PSI].copy()
        # * one of the four points of the template's symmetry, each with probability 1/4
        phase_copy = xp.random.rand(theta_plus.shape[0]) < 0.5
        psi_copy = xp.random.rand(theta_plus.shape[0]) < 0.5
        rows[:, move.COL_PHI0], rows[:, move.COL_PSI] = move.phases_from_theta(
            theta_plus, theta_minus, phase_copy, psi_copy, xp=xp)
        return rows.reshape(shape + (move.NDIM,))

    def logpdf(self, x):
        return self.mixture.logpdf(GBFStatRJMove.theta_rows(x, self.xp))


# * The name of the FD serial search, which settings files still import.
GBSpecialRJSerialSearchMCMC = GBFStatRJMove


# ==================================================================================================
# The split and merge moves on the band cells: the helpers shared by the stretched jump and the
# F-statistic split and merge move
# ==================================================================================================


class GBSplitMergeCellsMixin:
    """Production helpers of the GB moves that split one source of a cell into two and merge two
    into one; it comes before :class:`GBSpecialBase` among a move's bases.

    It holds what such moves share, whatever their proposal, and leaves five places to the
    class: :meth:`_run_rj_step` builds the per-half tables through the
    hook :meth:`_half_tables`; :meth:`_run_half` hands the buffer and the band temperatures to the
    class's ``_propose``; the first part of a proposal, from the cells' rows to the direction draw,
    is :meth:`_cell_state`, whose partner kernel takes its width and cutoff per cell;
    :meth:`_apply` counts through the hook :meth:`_outcome_masks` into ``_move_counts``, which
    :meth:`_log_counts` prints under the class's ``LOG_TAG``; and :meth:`rj_bookkeeping_log_terms`
    holds the bookkeeping part of the acceptance, to which each class adds its own terms.

    A class with the mixin sets ``self._frequency_range`` from :meth:`_dead_row_frequency_range`
    in its constructor and defines ``_propose(band_sorter, buffer_obj, band_temps, picked,
    tables)``, ``TERM_NAMES``, ``COUNTER_NAMES`` (the four below first), ``LOG_TAG``,
    ``split_log_acceptance_terms`` with the keywords of ``TERM_NAMES``, and ``_outcome_masks``.
    Points are in the GB sampling basis, ln A in column 0 and f0 (mHz) in column 1.
    """

    # Counters of a propose that every class keeps first, one row each, per temperature
    COUNTER_NAMES = ("split proposed", "split accepted", "merge proposed", "merge accepted")
    LOG_TAG = "GB_SPLIT_MERGE"

    def _dead_row_frequency_range(self):
        """f0 range (mHz) of the distribution from which the band sorter draws the dead rows.

        The band shares are the probabilities that a dead row's pre-drawn f0 falls in each band, so they come from this
        distribution, the prior in the recipe. Its f0 entry is read as :meth:`_prior_box` reads the prior: a one-column
        prior with ``minimum`` and ``maximum``, or a joint (f0, fdot) prior with ``f0_min`` and ``f0_max``.
        """
        # ! like the prior box, this takes the f0 marginal to be uniform; any other would bias the band shares
        for columns, distribution in getattr(self.rj_proposal_distribution["gb"], "priors", []):
            columns = [int(column) for column in np.asarray(columns).reshape(-1)]
            if columns[0] != 1:
                continue
            if len(columns) == 1 and hasattr(distribution, "minimum") and hasattr(distribution, "maximum"):
                return float(distribution.minimum), float(distribution.maximum)
            if len(columns) == 2 and hasattr(distribution, "f0_min") and hasattr(distribution, "get_fdot_bounds"):
                return float(distribution.f0_min), float(distribution.f0_max)
        raise TypeError(
            f"{self.name}: the band shares need the f0 range of rj_proposal_distribution['gb']: a one-column prior "
            "with minimum and maximum, or a joint (f0, fdot) prior with f0_min, f0_max and get_fdot_bounds"
        )

    def _column_periods(self, ndim):
        """Period of each sampling column, np.inf where the column is not periodic."""
        periods = np.full(ndim, np.inf)
        periodic = getattr(self, "periodic", None)
        if periodic is not None:
            for column, period in zip(periodic.inds_periodic.get("gb", []), periodic.periods.get("gb", [])):
                periods[int(column)] = float(period)
        return self.xp.asarray(periods)

    def _inside_band(self, frequencies, bands):
        """Whether f0 (mHz) lies in band ``bands``, by the test that gives a sorter row its band."""
        hertz = frequencies / 1e3
        return (hertz >= self.band_edges[bands]) & (hertz < self.band_edges[bands + 1])

    def _pass_picker(self, phase):
        """:meth:`_pick_members` in the RJ pass of the two-pass order; the base class's picker in the others, where an
        alive row that is not a member still gets its in-model repeats."""
        if phase == "rj":
            return self._pick_members
        return super()._pass_picker(phase)

    def _pick_members(self, band_sorter, buffer_obj, scheduler, eligible):
        """Per active cell, the next row in a random order that is a member of the cell now.

        A row that is not a member at its turn makes no split or merge, so the rows ranked before the member are
        used up with it, and a cell with no member left uses up all its rows. Each cell makes the proposals that
        :meth:`_pick_sources` would give it, in the same random order, in fewer rounds. The result adds
        ``consumed_specials`` and ``consumed_counts``, the rows that each cell used up, for the scheduler.
        """
        xp = self.xp
        candidates = (
            eligible
            & (~band_sorter.has_run_rj)
            & band_sorter.get_subset_bool(special_band_inds=scheduler.active_slot_specials)
        )
        candidate_ids = xp.flatnonzero(candidates)
        if len(candidate_ids) == 0:
            return None

        # * Random order within each cell, as in _pick_sources: the specials are integers, U[0, 0.5) keeps the blocks.
        specials = band_sorter.special_band_inds[candidate_ids]
        order = xp.argsort(specials.astype(xp.float64) + xp.random.rand(len(specials)) * 0.5)
        ids, specials = candidate_ids[order], specials[order]
        is_member = band_sorter.inds[ids] & self._inside_band(band_sorter.coords[ids, 1], band_sorter.band_inds[ids])

        cells, cell_start, cell_of_row = xp.unique(specials, return_index=True, return_inverse=True)
        cell_of_row = cell_of_row.reshape(-1)
        # * Last row used up per cell: its first member in the order, or its last row when it holds none.
        last_used = xp.concatenate([cell_start[1:], xp.asarray([len(ids)], dtype=cell_start.dtype)]) - 1
        member_rows = xp.flatnonzero(is_member)
        _, first_of_cell = xp.unique(cell_of_row[member_rows], return_index=True)
        first_member = member_rows[first_of_cell]
        last_used[cell_of_row[first_member]] = first_member
        band_sorter.has_run_rj[ids[xp.arange(len(ids)) <= last_used[cell_of_row]]] = True

        picked = self._picked_dict(band_sorter, buffer_obj, ids[first_member])
        picked["consumed_specials"] = cells
        picked["consumed_counts"] = last_used - cell_start + 1
        return picked

    def run_proposal(self, model, state, band_sorter, band_temps):
        """Production's pass, with the band shares and the counters set up first and one log line of them after it."""
        xp = self.xp
        with np.errstate(divide="ignore"):
            self._log_band_shares = xp.log(self.band_shares(self.band_edges * 1e3, *self._frequency_range, xp=xp))
        self._move_counts = xp.zeros((len(self.COUNTER_NAMES), self.ntemps), dtype=xp.int64)
        result = super().run_proposal(model, state, band_sorter, band_temps)
        self._log_counts()
        return result

    def _log_counts(self):
        """One log line of the propose's splits and merges: acceptance in the cold chain and over all temperatures,
        and the applications that made no proposal."""
        counts = asnumpy(self._move_counts)
        parts = []
        for kind, proposed, accepted in (("split", counts[0], counts[1]), ("merge", counts[2], counts[3])):
            cold = accepted[0] / proposed[0] if proposed[0] else float("nan")
            total = accepted.sum() / proposed.sum() if proposed.sum() else float("nan")
            parts.append(f"{kind} cold {cold:.4f} (n={proposed[0]}) all {total:.4f} (n={proposed.sum()})")
        # The class's own counters by name, after the four that every class keeps
        names = enumerate(self.COUNTER_NAMES[4:], start=4)
        others = ", ".join(f"{name} {int(counts[row].sum())}" for row, name in names)
        logger.info("[%s %s] %s | %s", self.LOG_TAG, self.name, " | ".join(parts), others)

    def _run_rj_step(self, model, band_sorter, buffer_obj, band_temps, picked,
                     ll_change_log, prop_counts, acc_counts, round_i, scheduler):
        """Split or merge at the picked rows, once per walker parity: the even walkers' cells first, then the odd ones'.

        Before each half the class's tables come from :meth:`_half_tables` (for instance friend
        tables, built from the live rows of the other parity as they are then; None for a
        class that reads none), and the second half reads the outcome of the first. ``round_i``
        and ``scheduler`` serve production's checks of births and deaths.
        """
        xp = self.xp
        num_picked = len(picked["ids"])
        accepted = xp.zeros(num_picked, dtype=bool)
        parity = picked["walker_inds"] % 2
        for half in (0, 1):
            members = xp.flatnonzero(parity == half)
            if len(members) == 0:
                continue
            subset = {
                key: value[members] if getattr(value, "ndim", 0) >= 1 and value.shape[0] == num_picked else value
                for key, value in picked.items()
            }
            tables = self._half_tables(band_sorter, half)
            accepted[members] = self._run_half(
                band_sorter, buffer_obj, band_temps, subset, tables, ll_change_log, prop_counts, acc_counts)
        rj_seq = self.debugger.rj_seq
        if rj_seq is not None:
            rj_seq["accepted"] = bool(accepted[rj_seq["idx"]])

    def _half_tables(self, band_sorter, half):
        """The tables that ``_propose`` reads in the cells of walker parity ``half``: None here.

        A class whose proposal reads friend tables returns those of the other parity, built from
        the live rows as they are before the half.
        """
        return None

    def _run_half(self, band_sorter, buffer_obj, band_temps, picked, tables, ll_change_log, prop_counts,
                  acc_counts):
        """Split or merge in the cells of one walker parity; returns which cells accepted their move."""
        proposal = self._propose(band_sorter, buffer_obj, band_temps, picked, tables)
        delta_ll = self._likelihood_changes(buffer_obj, picked, proposal)
        accepted = self._decide(band_temps, picked, proposal, delta_ll, band_sorter.nleaves_max)
        self._apply(band_sorter, buffer_obj, picked, proposal, delta_ll, accepted, ll_change_log, prop_counts,
                    acc_counts)
        return accepted

    def _cell_rows(self, band_sorter, specials):
        """Rows of the main sorter in each cell ``specials``, one line per cell, padded with -1."""
        xp = self.xp
        order = xp.argsort(specials)
        rows = xp.flatnonzero(xp.isin(band_sorter.special_band_inds, specials))
        cells = order[xp.searchsorted(specials[order], band_sorter.special_band_inds[rows])]
        # Grouped by cell, the sorter's order kept inside a cell; the key has no ties, so any sort gives this order
        grouping = xp.argsort(cells * band_sorter.num_sources + rows)
        rows, cells = rows[grouping], cells[grouping]
        counts = xp.bincount(cells, minlength=len(specials))
        starts = xp.cumsum(counts) - counts
        padded = xp.full((len(specials), int(counts.max())), -1, dtype=rows.dtype)
        padded[cells, xp.arange(len(rows)) - starts[cells]] = rows
        return padded

    def _choose_primaries(self, cell_rows, is_member, picked_ids):
        """Position of each cell's primary in its rows, -1 when the cell makes no move: the picked row while it is a
        member of its cell. A subclass may choose otherwise, with :meth:`_primary_log_ratio` for its term."""
        xp = self.xp
        position = xp.argmax(cell_rows == picked_ids[:, None], axis=1)
        is_primary = is_member[xp.arange(len(picked_ids)), position]
        return xp.where(is_primary, position, -1)

    def _primary_log_ratio(self, num_members_lower):
        """ln of the primary's probability in the upper state over that in the lower state, for a split from a lower
        state with ``num_members_lower`` members. Zero here: the primary is the picked row in both states."""
        return self.xp.zeros(num_members_lower.shape)

    def _coherent_bin_mhz(self):
        """One coherent resolution element, 1 / Tobs, in mHz: the unit of the settings given in bins.

        On FD and WDM production's ``df`` is 1 / Tobs. On STFT the bin comes from the span ``NT * dt`` that the band
        layout uses (``gbbandstructure.stft_band_structure``).
        """
        settings = getattr(self, "_basis_settings", None)
        # ! STFTSettings.df is the segment's pixel spacing 1 / dt, not 1 / Tobs (714 times wider over 714 days)
        if isinstance(settings, STFTSettings):
            return 1e3 / (float(settings.NT) * float(settings.dt))
        return self.df * 1e3

    def _cell_state(self, band_sorter, picked, kernel_width, cutoff, blocked=None):
        """The first part of every class's proposal: the cells' rows and members, the primary, its
        partner probabilities and the direction drawn.

        ``kernel_width`` and ``cutoff`` of the partner kernel are in mHz, scalars or one value per
        cell. ``blocked`` marks the cells that may not propose (None blocks none; the stretched
        jump's cells without a friend table); the direction is drawn for every cell either way.
        Returns a dict of ``bands``, ``periods``, ``cell_rows``, ``alive``, ``frequencies``,
        ``is_member``, ``is_dead``, ``num_dead``, ``num_alive``, ``num_members``, ``position``,
        ``has_primary``, ``primary_rows``, ``old_primary``, ``partner_log_lower``, ``has_partner``,
        ``log_split``, ``log_merge``, ``possible`` and the masks ``split`` and ``merge``.
        """
        xp = self.xp
        num_cells, ndim = len(picked["ids"]), band_sorter.ndim
        bands = picked["band_inds"]
        periods = self._column_periods(ndim)

        # * The cells' rows: the members are the alive rows with f0 inside the band's edges
        cell_rows = self._cell_rows(band_sorter, picked["specials"])
        valid = cell_rows >= 0
        safe_rows = xp.where(valid, cell_rows, 0)
        alive = valid & band_sorter.inds[safe_rows]
        frequencies = band_sorter.coords[safe_rows, 1]
        is_member = alive & self._inside_band(frequencies, bands[:, None])
        is_dead = valid & ~band_sorter.inds[safe_rows]
        num_dead = is_dead.sum(axis=1)
        num_alive = alive.sum(axis=1)
        num_members = is_member.sum(axis=1)

        # * The primary, whether it has a partner within the cutoff, and the direction
        position = self._choose_primaries(cell_rows, is_member, picked["ids"])
        has_primary = position >= 0
        position = xp.where(has_primary, position, 0)
        primary_rows = cell_rows[xp.arange(num_cells), position]
        old_primary = self.wrap_periodic(band_sorter.coords[primary_rows], periods, xp=xp)
        partner_log_lower, has_partner = self.partner_log_probabilities(
            old_primary[:, 1], frequencies, is_member, position, kernel_width, cutoff, xp=xp)
        log_split, log_merge = self.direction_log_probabilities(has_partner, num_dead, xp=xp)
        possible = has_primary & (xp.isfinite(log_split) | xp.isfinite(log_merge))
        if blocked is None:
            blocked = xp.zeros(num_cells, dtype=bool)
        with np.errstate(divide="ignore"):
            split = possible & ~blocked & (xp.log(xp.random.rand(num_cells)) < log_split)
        merge = possible & ~blocked & ~split
        return dict(
            bands=bands, periods=periods, cell_rows=cell_rows, alive=alive, frequencies=frequencies,
            is_member=is_member, is_dead=is_dead, num_dead=num_dead, num_alive=num_alive,
            num_members=num_members, position=position, has_primary=has_primary,
            primary_rows=primary_rows, old_primary=old_primary, partner_log_lower=partner_log_lower,
            has_partner=has_partner, log_split=log_split, log_merge=log_merge, possible=possible,
            split=split, merge=merge,
        )

    @staticmethod
    def _fill_cells(buffer_obj, add, points, slots, N_vals):
        """Put templates into the cells' residuals (``add``) or take them out, one template per cell and call."""
        if len(slots) == 0:
            return
        if add:
            buffer_obj.add_sources_to_band_buffer(points, slots, N_vals)
        else:
            buffer_obj.remove_sources_from_band_buffer(points, slots, N_vals)

    def _likelihood_changes(self, buffer_obj, picked, proposal):
        """ln L changes of the proposals that passed their gates, scored by three calls on the cells' residuals.

        A split takes the primary out, puts child a in and scores child b; a merge takes the primary out, then the
        partner, and scores the merged source. Each call scores one template against the residual as it is then, so
        the cross terms between the templates are exact. Until the decisions, the residuals hold child a (split) and
        lack the partner (merge).
        """
        xp = self.xp
        delta_ll = xp.full(len(picked["ids"]), -1e300)
        rows = xp.flatnonzero(proposal["ok"])
        if len(rows) == 0:
            return delta_ll
        slots = picked["slot_index"][rows]
        N_vals = None if picked["N_vals"] is None else picked["N_vals"][rows]
        split = proposal["split"][rows]
        old_primary, middle = proposal["old_primary"][rows], proposal["middle"][rows]
        removal = buffer_obj.get_removal_ll(old_primary, slots, slots, N_vals)
        primary_h_h = buffer_obj.h_h_out.real.copy()
        buffer_obj.remove_sources_from_band_buffer(old_primary, slots, N_vals)
        # Child a of a split enters the residual and the partner of a merge leaves it, so one call scores both
        buffer_obj.get_ll(middle, slots, slots, N_vals)
        inner_d_h, inner_h_h = buffer_obj.d_h_out.real.copy(), buffer_obj.h_h_out.real.copy()
        middle_change = xp.where(
            buffer_obj.kept_out, xp.where(split, inner_d_h, -inner_d_h) - 0.5 * inner_h_h, -1e300)
        for add, kind in ((True, split), (False, ~split)):
            self._fill_cells(buffer_obj, add, middle[kind], slots[kind], None if N_vals is None else N_vals[kind])
        last_change = buffer_obj.get_add_ll(proposal["last"][rows], slots, slots, N_vals)
        delta_ll[rows] = removal + middle_change + last_change
        # * Resolvability prior: ln w_a + ln w_b - ln w_p - ln Z for a split (primary p, middle a, last b) and
        # * ln w_merged - ln w_p - ln w_partner + ln Z for a merge (middle the partner, last the merged source).
        if resolvability_active(self):
            walkers = picked["walker_inds"][rows]
            log_res_last = self._resolvability_log_terms(buffer_obj.h_h_out.real, walkers, normalise=False)
            log_res_primary = self._resolvability_log_terms(primary_h_h, walkers, normalise=False)
            log_res_middle = self._resolvability_log_terms(inner_h_h, walkers)
            log_res_change = xp.zeros(len(picked["ids"]))
            log_res_change[rows] = log_res_last - log_res_primary + xp.where(split, log_res_middle, -log_res_middle)
            proposal["log_resolvability"] = log_res_change
        return delta_ll

    def _decide(self, band_temps, picked, proposal, delta_ll, num_slots):
        """Accept or reject each proposal, the cells of one walker in turn and in random order, so that the uniform
        prior on the walker's count k is taken at its value just before each decision, as for production's births."""
        xp = self.xp
        num_cells = len(picked["ids"])
        beta = band_temps[picked["band_inds"], picked["temp_inds"]]
        walker_cell = picked["temp_inds"] * self.nwalkers + picked["walker_inds"]
        log_u = xp.log(xp.random.rand(num_cells))
        order = xp.lexsort(xp.stack([xp.random.rand(num_cells), walker_cell]))
        _, first, group = xp.unique(walker_cell[order], return_index=True, return_inverse=True)
        rank = xp.empty(num_cells, dtype=xp.int64)
        rank[order] = xp.arange(num_cells) - first[group]
        split = proposal["split"]
        sign = xp.where(split, 1.0, -1.0)
        # * Set by _likelihood_changes when the resolvability prior is on; untempered, like the other prior terms.
        log_res_change = proposal.get("log_resolvability")
        accepted = xp.zeros(num_cells, dtype=bool)
        for position in range(int(rank.max()) + 1):
            rows = xp.flatnonzero((rank == position) & proposal["ok"])
            if len(rows) == 0:
                continue
            k_now = self._k_walker[walker_cell[rows]]
            # A merge takes minus the terms of its reverse split, whose lower state holds k - 1 sources
            terms = self.split_log_acceptance_terms(
                num_alive_walker=xp.where(split[rows], k_now, k_now - 1), num_slots=num_slots, xp=xp,
                **{name: proposal[name][rows] for name in self.TERM_NAMES})
            log_alpha = beta[rows] * delta_ll[rows] + sign[rows] * (terms + proposal["log_primary_ratio"][rows])
            if log_res_change is not None:
                log_alpha = log_alpha + log_res_change[rows]
            take = rows[(log_alpha >= log_u[rows]) & xp.isfinite(log_alpha) & (delta_ll[rows] > -1e299)]
            accepted[take] = True
            self._k_walker[walker_cell[take]] += xp.where(split[take], 1, -1)
        return accepted

    def _apply(self, band_sorter, buffer_obj, picked, proposal, delta_ll, accepted, ll_change_log, prop_counts,
               acc_counts):
        """Write the outcomes: the residuals, the sorter's rows, the held Fisher matrices and the counters."""
        xp = self.xp
        split, ok = proposal["split"], proposal["ok"]
        slots, N_vals = picked["slot_index"], picked["N_vals"]
        temps, walkers, bands = picked["temp_inds"], picked["walker_inds"], picked["band_inds"]

        def fill(add, rows, points):
            self._fill_cells(buffer_obj, add, points, slots[rows], None if N_vals is None else N_vals[rows])

        # * The residuals: an accepted move adds its last template, a rejected one gets its old templates back. Two
        # * templates of one cell go in separate calls, as in every fill of production.
        rows = xp.flatnonzero(ok)
        fill(True, rows, xp.where(accepted[rows, None], proposal["last"][rows], proposal["old_primary"][rows]))
        rows = xp.flatnonzero(ok & ~accepted & split)
        fill(False, rows, proposal["middle"][rows])
        rows = xp.flatnonzero(ok & ~accepted & ~split)
        fill(True, rows, proposal["middle"][rows])

        # * The sorter: the primary's row holds child a or the merged source; the second row takes child b or dies
        done = xp.flatnonzero(accepted)
        if len(done):
            done_split = split[done]
            primary_rows, second_rows = proposal["primary_rows"][done], proposal["second_rows"][done]
            band_sorter.coords[primary_rows] = xp.where(
                done_split[:, None], proposal["middle"][done], proposal["last"][done])
            band_sorter.coords[second_rows[done_split]] = proposal["last"][done[done_split]]
            band_sorter.inds[second_rows] = done_split
            # Both rows' sources changed, so their held Fisher matrices no longer apply
            held = getattr(self, "_held_fim_rows", None)
            if held is not None:
                changed = asnumpy(xp.concatenate([primary_rows, second_rows]))
                held["fim_valid"][changed] = False
                held["fim_age"][changed] = 0
            ll_change_log[temps[done], walkers[done], bands[done]] += delta_ll[done]
            acc_counts[0][temps[done], walkers[done], bands[done]] += 1

        # * Counters: production's proposal counts, and the move's own per temperature
        proposed = proposal["proposed"]
        prop_counts[0][temps[proposed], walkers[proposed], bands[proposed]] += 1
        masks = self._outcome_masks(proposal, accepted)
        for row, mask in enumerate(masks):
            xp.add.at(self._move_counts[row], temps[mask], 1)

    def _outcome_masks(self, proposal, accepted):
        """The cells that each counter of ``COUNTER_NAMES`` counts, in its order: here the four that
        every class keeps first; a class appends the masks of its own counters."""
        split, proposed = proposal["split"], proposal["proposed"]
        return [proposed & split, accepted & split, proposed & ~split, accepted & ~split]

    # * Math shared by the split and merge moves

    @staticmethod
    def amplitude_vectors(points, xp=np):
        """u = (Re C-, Im C-, Re C+, Im C+) of each point (n, 4), in the DFFR waveform's convention: C- = A (1 +
        cos iota)^2 / 2 exp(i (2 psi - phi0)), C+ = A (1 - cos iota)^2 / 2 exp(i (2 psi + phi0))."""
        amplitude, phase, cos_iota, psi = xp.exp(points[:, 0]), points[:, 3], points[:, 4], points[:, 5]
        norm_minus = 0.5 * amplitude * (1.0 + cos_iota) ** 2
        norm_plus = 0.5 * amplitude * (1.0 - cos_iota) ** 2
        theta_minus, theta_plus = 2.0 * psi - phase, 2.0 * psi + phase
        return xp.stack([norm_minus * xp.cos(theta_minus), norm_minus * xp.sin(theta_minus),
                         norm_plus * xp.cos(theta_plus), norm_plus * xp.sin(theta_plus)], axis=-1)

    @staticmethod
    def amplitude_columns(vectors, copies, xp=np):
        """(ln A, phi0, cos iota, psi) of the point with u = ``vectors``, at its (phi0, psi) copy ``copies`` (n,):
        copy 0 has phi0 = (theta+ - theta-) / 2, an odd copy adds (pi, pi / 2), copies 2 and 3 add pi to psi."""
        root_minus = xp.sqrt(xp.hypot(vectors[:, 0], vectors[:, 1]))
        root_plus = xp.sqrt(xp.hypot(vectors[:, 2], vectors[:, 3]))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_amplitude = xp.log(0.5 * (root_minus + root_plus) ** 2)
            # (|C-| - |C+|) / (2 A), in the form that keeps its digits near cos iota = +-1
            cos_iota = (root_minus - root_plus) / (root_minus + root_plus)
        theta_minus = xp.arctan2(vectors[:, 1], vectors[:, 0])
        theta_plus = xp.arctan2(vectors[:, 3], vectors[:, 2])
        phase_copy, psi_copy = copies % 2, copies // 2
        phase = xp.mod(0.5 * (theta_plus - theta_minus) + np.pi * phase_copy, 2.0 * np.pi)
        psi = xp.mod(0.25 * (theta_plus + theta_minus) + 0.5 * np.pi * phase_copy + np.pi * psi_copy, 2.0 * np.pi)
        return xp.stack([log_amplitude, phase, cos_iota, psi], axis=-1)

    @staticmethod
    def log_volume(points, xp=np):
        """ln |det du / d(ln A, phi0, cos iota, psi)| at each point: A^3 (1 - cos^2 iota)^3, times A for ln A."""
        return 4.0 * points[:, 0] + 3.0 * xp.log1p(-points[:, 4] ** 2)

    @staticmethod
    def principal_difference(difference, periods, xp=np):
        """Shortest signed difference on the circle, in [-P/2, P/2), on the columns with a finite period P.

        ``periods`` holds one entry per column of the last axis of ``difference``, np.inf for a column that is not
        periodic; those columns come back unchanged.
        """
        periods = xp.asarray(periods)
        periodic = xp.isfinite(periods)
        safe_periods = xp.where(periodic, periods, 1.0)
        wrapped = (difference + 0.5 * safe_periods) % safe_periods - 0.5 * safe_periods
        return xp.where(periodic, wrapped, difference)

    @staticmethod
    def wrap_periodic(values, periods, xp=np):
        """Values of the columns with a finite period P moved into [0, P), the support of their uniform priors."""
        periods = xp.asarray(periods)
        periodic = xp.isfinite(periods)
        safe_periods = xp.where(periodic, periods, 1.0)
        return xp.where(periodic, values % safe_periods, values)

    @staticmethod
    def partner_log_probabilities(primary_frequencies, member_frequencies, member_valid, primary_slots, kernel_width,
                                  cutoff, xp=np):
        """ln q(s | r) of each member s as the merge partner of the primary r, and whether r has a partner at all.

        The partners of r are the valid members other than r whose frequency lies within ``cutoff`` of r's, the
        cutoff included. Each gets the weight exp(-(f_r - f_s)^2 / (2 kernel_width^2)), normalised over the partners
        in logarithms, so that a far partner does not underflow; every other member gets -inf.

        ``primary_frequencies`` (n,), ``member_frequencies`` and ``member_valid`` (n, M), ``primary_slots`` (n,) the
        position of r on the member axis; ``kernel_width`` and ``cutoff`` in the units of the
        frequencies, scalars or one value per primary (n,). Returns ``(log_probabilities,
        has_partner)`` of shapes (n, M) and (n,).
        """
        num_members = member_frequencies.shape[1]
        # * a scalar broadcasts against every member, one value per primary against its own row
        kernel_width = xp.reshape(xp.asarray(kernel_width, dtype=xp.float64), (-1, 1))
        cutoff = xp.reshape(xp.asarray(cutoff, dtype=xp.float64), (-1, 1))
        distances = xp.abs(member_frequencies - primary_frequencies[:, None])
        is_primary = xp.arange(num_members)[None, :] == primary_slots[:, None]
        is_partner = member_valid & ~is_primary & (distances <= cutoff)
        has_partner = xp.any(is_partner, axis=1)
        log_weights = xp.where(is_partner, -0.5 * (distances / kernel_width) ** 2, -xp.inf)
        # The row's largest weight is taken out before the sum; a row without partners stays at -inf
        row_maximum = xp.where(has_partner, xp.max(log_weights, axis=1), 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_norm = xp.log(xp.sum(xp.exp(log_weights - row_maximum[:, None]), axis=1)) + row_maximum
            log_probabilities = xp.where(is_partner, log_weights - log_norm[:, None], -xp.inf)
        return log_probabilities, has_partner

    @staticmethod
    def direction_log_probabilities(has_partner, num_dead, xp=np):
        """ln p_split and ln p_merge of an application whose primary is given.

        A split needs a dead row in the cell, a merge a partner within the cutoff. Both possible gives 1/2 each, one
        possible gives it 1, none gives -inf to both (no proposal).
        """
        can_split = xp.asarray(num_dead) >= 1
        can_merge = xp.asarray(has_partner, dtype=bool)
        both = can_split & can_merge
        log_half = np.log(0.5)
        log_split = xp.where(both, log_half, xp.where(can_split, 0.0, -xp.inf))
        log_merge = xp.where(both, log_half, xp.where(can_merge, 0.0, -xp.inf))
        return log_split, log_merge

    @staticmethod
    def band_shares(band_edges, prior_minimum, prior_maximum, xp=np):
        """Share P_b of the prior's frequency range [prior_minimum, prior_maximum] that falls in each band.

        Band b is [band_edges[b], band_edges[b + 1]], in the units of the prior's bounds. With a prior uniform in
        frequency, P_b is the probability that a dead row's pre-drawn frequency falls in band b, the label
        probability that a split removes and a merge restores.
        """
        edges = xp.asarray(band_edges, dtype=xp.float64)
        overlap = xp.minimum(edges[1:], prior_maximum) - xp.maximum(edges[:-1], prior_minimum)
        return xp.clip(overlap, 0.0, None) / (prior_maximum - prior_minimum)

    @staticmethod
    def rj_bookkeeping_log_terms(*, log_prior_ratio, num_alive_walker, num_slots, log_band_share,
                                 num_dead_lower, log_partner_upper, log_merge_upper,
                                 log_split_lower, xp=np):
        """The part of a split's ln alpha that every class shares, for a primary fixed by the scan.

        In the lower state the walker holds k = ``num_alive_walker`` sources and the cell
        m_c = ``num_dead_lower`` dead rows. The terms: ln pi(a') + ln pi(b') - ln pi(a)
        (``log_prior_ratio``); ln((k + 1) / (N - k)), the uniform prior on k against
        N = ``num_slots`` labelled slots; -ln P_b, the label of the dead row the split takes;
        ln m_c, the choice of that row; ln q(s | r, x'), the partner choice of the reverse merge;
        ln p_merge(x'; r) - ln p_split(x; r). A class adds the terms of its own map in its
        ``split_log_acceptance_terms``; a merge takes minus the terms of its reverse split, with
        the counts of its lower state.
        """
        num_alive = xp.asarray(num_alive_walker, dtype=xp.float64)
        with np.errstate(divide="ignore"):
            log_count_prior = xp.log(num_alive + 1.0) - xp.log(num_slots - num_alive)
            log_slot_choice = xp.log(xp.asarray(num_dead_lower, dtype=xp.float64))
        return (
            log_prior_ratio + log_count_prior - log_band_share + log_slot_choice + log_partner_upper
            + log_merge_upper - log_split_lower
        )


# ==================================================================================================
# The F-statistic split and merge move
# ==================================================================================================


@dataclass
class GBFStatSplitMergeSettings:
    """Settings of :class:`GBFStatSplitMergeRJMove`, the options of a production run only: every
    value of the proposal is a class constant of the move (``docs/gb/fstat_split_merge``)."""

    # The search records whose band mixtures form the companion's search part: paths or glob
    # patterns, several files per band merged with equal weight per file. None runs the move
    # without a search part, whose weight then goes to the local and the prior parts.
    record_files: Optional[Sequence[str]] = None


class GBFStatSplitMergeRJMove(GBSplitMergeCellsMixin, GBSpecialBase):
    """Reversible-jump GB move that splits one source of a cell into two and merges two into one,
    with the amplitudes from the F-statistic on the pair-free residual; the method and its tests
    are described in ``docs/gb/fstat_split_merge``.

    It keeps production's pass (band sorter, cells, scan, in-model repeats, tempering, write-back)
    and replaces the birth and death of :class:`GBSpecialRJPriorMove` by a split and a merge, with
    the cell helpers of :class:`GBSplitMergeCellsMixin`. The picked row is the primary of its cell
    while it is a member, an alive source with f0 inside the band's edges. A split keeps the
    parent's intrinsic point in child a, draws child b's from a mixture of the band's search
    record, a local Gaussian of analytic width and the prior, within the window W of the parent's
    frequency, and draws the pair's eight amplitudes from their tempered Gaussian on the
    parent-free residual. A merge takes a partner within W, keeps the primary's intrinsic point and
    draws its four amplitudes from the tempered Gaussian of its F-statistic row on the pair-free
    residual. Every density is a function of the lower state and that residual only.

    STFT buffers with the DFFR response only, whose kernels give the F-statistic and swap rows. The
    math sits in static and class methods in one section, with the array module as an
    argument, so that it runs on numpy arrays as well. Points are in the GB sampling
    basis with the columns ``COL_*``; 6 and 7 hold ICRS right ascension and sine declination.

    Given a search memory that is not fixed, the move also makes the searches that fill it, at
    the start of a propose (:meth:`setup`): the F-statistic search of
    :class:`FStatResidualSearch` in windows around the sources of the cold walker with the highest
    likelihood, on that walker's residual with the sources of the windows added back and the
    walker's residual written back afterwards (:meth:`_search_windows`). The fits go to the memory
    and the search part of the next rebuild reads them. A window search that raises is skipped
    with a warning.

    Args:
        *args: :class:`GBSpecialBase`'s arguments.
        fstat_split_merge_settings: The move's settings; None takes the defaults of
            :class:`GBFStatSplitMergeSettings`.
        fstat_search_memory: The search memory whose fits make the search part of the companion's
            mixture (:class:`FStatSearchMemory`); None reads the record files of the settings. The
            move binds the memory to its layout, builds the search part from it at construction and
            again at the start of each propose when the memory's version changed, and makes the
            searches that fill it at the start of each propose, until :meth:`apply_settings`
            fixes it. Record files and a memory together are an error.
        **kwargs: :class:`GBSpecialBase`'s keyword arguments, with ``rj_proposal_distribution``,
            from which the band sorter draws the dead rows.
    """

    # * Sampling columns of the GB branch, named by what they hold (the F-statistic RJ move
    # * names 6 and 7 COL_LAM and COL_SIN_BETA, after an older frame)
    COL_LN_AMP, COL_F0, COL_FDOT, COL_PHI0, COL_COS_IOTA, COL_PSI, COL_RA, COL_SIN_DEC = range(8)
    NDIM = 8
    # The columns of the circular amplitudes u, in the order of amplitude_columns, and the intrinsic
    # columns in the Cholesky order of every Gaussian over them, right ascension last
    AMPLITUDE_COLUMNS = (COL_LN_AMP, COL_PHI0, COL_COS_IOTA, COL_PSI)
    INTRINSIC_ORDER = (COL_F0, COL_FDOT, COL_SIN_DEC, COL_RA)
    # The companion's columns besides f0, in the order the prior part draws them, and their
    # positions within INTRINSIC_ORDER
    COMPANION_ORDER = (COL_FDOT, COL_SIN_DEC, COL_RA)
    REST_IN_INTRINSIC = (1, 2, 3)
    # The (phi0, psi) copies of one point of u; a draw takes each with probability 1 / 4
    NUM_COPIES = 4
    LOG_NUM_COPIES = float(np.log(4.0))
    TWO_PI = 2.0 * np.pi
    LOG_TWO_PI = float(np.log(TWO_PI))
    # * u = CIRCULAR_FROM_FILTER a for the amplitudes a of the filters (T+, -Tx, i T+, -i Tx): the
    # * harmonic projections of GBFStatRJMove.extrinsics_from_amplitudes. Its rows are orthogonal
    # * with norm sqrt(2), so the inverse is half the transpose and its determinant has magnitude 4.
    CIRCULAR_FROM_FILTER = np.array([
        [1.0, 0.0, 0.0, 1.0],
        [0.0, -1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0],
        [0.0, -1.0, -1.0, 0.0],
    ])
    FILTER_FROM_CIRCULAR = 0.5 * CIRCULAR_FROM_FILTER.T
    # Filter j is FILTER_COEFFICIENTS[j] times template FILTER_TEMPLATES[j] (0 for T+, 1 for Tx)
    FILTER_COEFFICIENTS = np.array([1.0, -1.0, 1.0j, -1.0j])
    FILTER_TEMPLATES = np.array([0, 1, 0, 1])
    # Upper-triangle order of the F-statistic overlaps (numpy.triu_indices(4))
    TRIU = np.triu_indices(4)
    # The sampling rows of the two templates: A = 2, cos iota = 0, phi0 = 0, psi = 0 (T+) or pi / 4
    # (Tx)
    FILTER_LOG_AMPLITUDE = float(np.log(2.0))
    FILTER_CROSS_PSI = 0.25 * np.pi
    # * The companion mixture's weights of the search, local and prior parts, set by hand;
    # * with no search component active around f1, w_s goes to the other two in proportion
    COMPANION_WEIGHTS = (0.50, 0.35, 0.15)
    PART_SEARCH, PART_LOCAL, PART_PRIOR = range(3)
    # * The weights of a band's search part from the memory: the fit on the residual takes two
    # * thirds, and one third is shared equally among the fits of the other two kinds; the memory
    # * divides the shares by their total, so a band without a fit of one side gives its weight to
    # * the other
    RESIDUAL_FIT_WEIGHT = 2.0 / 3.0
    OTHER_FITS_WEIGHT = 1.0 / 3.0
    # The tempered SNR whose width the local part takes when the parent's own tempered SNR is larger
    RHO_REF = 4.5
    # * The sky metric's antenna floor c_ant in 1 per rad^2: against production's Fisher widths,
    # * synthetic points on the ecliptic plane allow 0.5 to 5 per rad^2, and 1 lies closest to
    # * those widths everywhere
    ANTENNA_FLOOR = 1.0
    # The ridge of the amplitude Gaussians, epsilon = RIDGE_FRACTION tr(beta M) / d, keeps them
    # regular when two templates nearly coincide; the move evaluates its own densities, so the
    # ridge costs no exactness
    RIDGE_FRACTION = 1e-3
    # * Right ascension's conditional standard deviation is capped at pi / 2 and its density sums
    # * the images -2 to 2: the first image left out lies at least 5 pi from the conditional mean,
    # * below exp(-48) of the kept terms
    RA_STD_CAP = 0.5 * np.pi
    NUM_IMAGES_PER_SIDE = 2
    # * Pairs of row and component of the search record that one call of the companion's mixture
    # * holds on the device. A call takes about 0.4 kB per pair (measured with numpy), so the
    # * mixture's working memory stays near 0.1 GiB for any number of cells in a pick and of
    # * components in the record.
    COMPANION_PAIRS_PER_CALL = 2 ** 18
    # The window rule: W is half the own-source width at the band's centre, with the chirp drift of
    # a system of this chirp mass over the span in place of the band layout's worst case
    FIDUCIAL_CHIRP_MASS_MSUN = 0.3
    # * The obliquity of the ecliptic (IAU 2006, 84381.406 arcsec): production loads its orbits in
    # * the ICRS frame, where the orbit's pole sits at right ascension 3 pi / 2 and declination
    # * pi / 2 minus this angle
    OBLIQUITY_ICRS_RAD = float(np.deg2rad(84381.406 / 3600.0))
    # The light time of one astronomical unit, the radius of the orbital Doppler phase (499 s)
    LIGHT_TIME_SECONDS = AU_SI / C_SI
    # The precision 12 / w^2 of a uniform prior box of width w, the module's constant, which
    # production's fisher_proposal_factor takes
    PRIOR_PRECISION_FACTOR = PRIOR_PRECISION_FACTOR
    # f0 is sampled in mHz
    HZ_PER_MHZ = 1e-3
    # The record's layout: theta+ and theta- in the columns of phi0 and psi, the others as sampled
    RECORD_LAYOUT = "theta_lam"
    # Keys of a search record that the move reads
    RECORD_KEYS = (
        "band_low_mhz", "active", "detected", "gmm_usable", "gmm_counts", "gmm_weights",
        "gmm_means", "gmm_covs", "gmm_mins", "gmm_maxs", "gmm_layout",
    )
    # Inputs of split_log_acceptance_terms that a proposal carries, besides the walker's count and
    # the slot number
    TERM_NAMES = (
        "log_prior_ratio", "log_band_share", "num_dead_lower", "log_partner_upper",
        "log_merge_upper", "log_split_lower", "log_merge_density", "log_split_density",
    )
    # Counters of a propose, one row each, per temperature; a cell without a proposal counts once,
    # under the first rule it fails
    COUNTER_NAMES = GBSplitMergeCellsMixin.COUNTER_NAMES + (
        "no primary", "no direction possible", "companion beyond window", "companion outside band",
        "band at cap", "companion outside prior", "amplitude system not finite",
        # The proposed splits by the part their companion came from: the share of each part
        "companion from search", "companion from local", "companion from prior",
    )
    # The proposal's masks besides split and merge, all False until a step sets them
    OUTCOME_FLAGS = (
        "usable", "gates", "beyond_window", "outside_band", "at_cap", "outside_prior", "not_finite",
    )
    LOG_TAG = "GB_FSTAT_SPLIT_MERGE"
    # The search memory that makes the search part, or None when it comes from record files (set by
    # the constructor)
    fstat_search_memory = None
    # The search of the move's own fits, built at the first use (see residual_search)
    _residual_search = None

    def __init__(self, *args,
                 fstat_split_merge_settings: Optional[GBFStatSplitMergeSettings] = None,
                 fstat_search_memory: Optional[FStatSearchMemory] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.fstat_split_merge_settings = (
            deepcopy(fstat_split_merge_settings) if fstat_split_merge_settings is not None
            else GBFStatSplitMergeSettings()
        )
        if fstat_search_memory is not None:
            if not isinstance(fstat_search_memory, FStatSearchMemory):
                raise TypeError(
                    f"{type(self).__name__}: fstat_search_memory must be an FStatSearchMemory "
                    f"or None, not {type(fstat_search_memory).__name__}"
                )
            if self.fstat_split_merge_settings.record_files is not None:
                raise ValueError(
                    f"{self.name}: record_files and a search memory both give the search part; "
                    "use one"
                )
        self.fstat_search_memory = fstat_search_memory
        if self.rj_proposal_distribution is None:
            raise ValueError(
                f"{self.name}: the move needs rj_proposal_distribution, from which the band sorter "
                "draws the dead rows"
            )
        periodic = getattr(self, "periodic", None)
        periodic_columns = [] if periodic is None else periodic.inds_periodic.get("gb", [])
        if 1 in [int(column) for column in periodic_columns]:
            raise ValueError(
                f"{self.name}: the split and the merge need a non-periodic f0 in sampling column 1")
        self._frequency_range = self._dead_row_frequency_range()
        settings = self._basis_settings
        if not isinstance(settings, STFTSettings) or self.gb_stft_comp is None:
            raise NotImplementedError(
                f"{type(self).__name__} runs on STFT buffers with an STFT comp only, not on "
                f"{type(settings).__name__} with gb_stft_comp {type(self.gb_stft_comp).__name__}."
            )
        response = getattr(self.gb_stft_comp, "response", None)
        if response != "dffr":
            raise NotImplementedError(
                f"{type(self).__name__} takes its F-statistic and swap rows from the DFFR response "
                f"only, not {response!r}."
            )
        # * The span T = NT dt and the epoch fraction mu = (t0 + T / 2 - t_ref) / T: f0, fdot and
        # * phi0 are values at the comp's t_ref, the catalogue epoch (the move's own t_ref argument
        # * belongs to the FD computation)
        self._observation_seconds = float(settings.NT) * float(settings.dt)
        reference_time = float(self.gb_stft_comp.t_ref)
        self._epoch_fraction = (
            (float(settings.t0) + 0.5 * self._observation_seconds - reference_time)
            / self._observation_seconds
        )
        # The window W of each band (mHz), from the taper of the comp's bound group
        edges_hz = np.asarray(asnumpy(self.band_edges), dtype=float)
        window_mhz = self.own_source_window_mhz(
            0.5 * (edges_hz[:-1] + edges_hz[1:]), self._observation_seconds,
            float(self.gb_stft_comp.stft_comps.window_alpha))
        self._window_mhz = self.xp.asarray(window_mhz)
        window_bins = window_mhz / self._coherent_bin_mhz()
        logger.info(
            "[%s %s] span %.2f days, epoch fraction %.4f, window W from %.1f to %.1f bins",
            self.LOG_TAG, self.name, self._observation_seconds / 86400.0, self._epoch_fraction,
            float(window_bins.min()), float(window_bins.max()),
        )
        if self.fstat_search_memory is None:
            self._load_record(self.fstat_split_merge_settings.record_files)
        else:
            # * only this move computes the reach window of each band, so it binds the memory
            self.fstat_search_memory.bind(
                edges_hz * 1e3, self._coherent_bin_mhz(), window_mhz)
            self._search_part_version = None
            self._refresh_search_part()

    @classmethod
    def own_source_window_mhz(cls, band_centres_hz, observation_seconds, window_alpha):
        """The window W of each band in mHz (host array): half the own-source width of a GB at the
        band's centre, as the search driver ``run_search.py`` computes it.

        The width is the band width rule of ``gbbandstructure`` without its safety factor, with the
        chirp drift over the span of a system of FIDUCIAL_CHIRP_MASS_MSUN in place of the rule's
        worst case: the orbital Doppler swing, that drift and the window's floor, added.
        """
        centres_hz = np.atleast_1d(np.asarray(band_centres_hz, dtype=float))
        full = stft_band_width_hz(
            centres_hz, observation_seconds, window_alpha, k_safety_factor=1.0)
        worst = worst_case_fdot_hz_per_s(centres_hz) * observation_seconds
        fiducial = (
            (96.0 / 5.0) * np.pi ** (8.0 / 3.0)
            * (cls.FIDUCIAL_CHIRP_MASS_MSUN * MTSUN_SI) ** (5.0 / 3.0)
            * centres_hz ** (11.0 / 3.0) * observation_seconds
        )
        return 0.5 * (full - worst + fiducial) * 1e3

    # ==============================================================================================
    # The record of the search part
    # ==============================================================================================

    def _load_record(self, record_files):
        """The companion's search part from the record files (:meth:`record_components`), held on
        the device as ``_record_counts``, ``_record_log_weights``, ``_record_centres``,
        ``_record_means`` and ``_record_factors``."""
        xp = self.xp
        components = self.record_components(
            record_files, np.asarray(asnumpy(self.band_edges), dtype=float) * 1e3,
            self._coherent_bin_mhz())
        for name in ("counts", "log_weights", "centres", "means", "factors"):
            setattr(self, f"_record_{name}", xp.asarray(components[name]))
        counts = components["counts"]
        logger.info(
            "[%s %s] search part: %d record files, %d bands with components, %d components in all, "
            "at most %d in a band", self.LOG_TAG, self.name, len(components["paths"]),
            int(np.count_nonzero(counts)), int(counts.sum()), int(counts.max(initial=0)),
        )

    @classmethod
    def record_components(cls, record_files, band_edges_mhz, bin_mhz):
        """The companion's search part from the record files, padded over the bands (host arrays).

        The bands of each file come from :meth:`record_band_mixtures`, their components' intrinsic
        marginals in the sampling columns from :meth:`record_in_sampling_columns`. A move band holds
        the components of every file that has some for it, each file's weights normalised and
        divided by the number of such files (the equal-weight union of the search readout,
        ``search_readout.union_mixture``). Returns ``paths``, ``counts`` (bands,), ``log_weights``
        and ``centres`` (bands, K), ``means`` (bands, K, 4) and ``factors`` (bands, K, 4, 4) in
        INTRINSIC_ORDER; beyond a band's count the log weights are -inf, the centre frequencies NaN
        (never active), the means zero and the factors the identity.
        """
        num_bands = len(band_edges_mhz) - 1
        parts = [[] for _ in range(num_bands)]
        paths = cls.record_paths(record_files)
        for path in paths:
            with np.load(path, allow_pickle=False) as stored:
                record = {key: stored[key] for key in cls.RECORD_KEYS if key in stored.files}
            mixtures = cls.record_band_mixtures(record, band_edges_mhz, bin_mhz, name=path)
            for band, mixture in mixtures:
                weights, means, _, factors = cls.record_in_sampling_columns(record, mixture)
                parts[band].append((weights / np.sum(weights), means, factors))
        return dict(paths=paths, **cls.padded_search_part(parts))

    @classmethod
    def padded_search_part(cls, parts):
        """The search part padded over the bands (host arrays) from ``parts``: for each band the
        list of its parts, each a (weights, means, factors) with the weights normalised and the
        means and factors in the sampling columns INTRINSIC_ORDER. A band holds the components of
        all its parts, each part's weights divided by the number of parts. Returns what
        :meth:`record_components` returns without ``paths``: ``counts`` (bands,), ``log_weights``
        and ``centres`` (bands, K), ``means`` (bands, K, 4) and ``factors`` (bands, K, 4, 4); beyond
        a band's count the log weights are -inf, the centre frequencies NaN (never active), the
        means zero and the factors the identity.
        """
        num_bands = len(parts)
        dimension = len(cls.INTRINSIC_ORDER)
        counts = np.array(
            [sum(len(part[0]) for part in band_parts) for band_parts in parts], dtype=int)
        most = int(counts.max(initial=0))
        log_weights = np.full((num_bands, most), -np.inf)
        centres = np.full((num_bands, most), np.nan)
        means = np.zeros((num_bands, most, dimension))
        factors = np.tile(np.eye(dimension), (num_bands, most, 1, 1))
        for band, band_parts in enumerate(parts):
            if not band_parts:
                continue
            count = counts[band]
            weights = np.concatenate([part[0] / len(band_parts) for part in band_parts])
            log_weights[band, :count] = np.log(weights / np.sum(weights))
            means[band, :count] = np.concatenate([part[1] for part in band_parts])
            factors[band, :count] = np.concatenate([part[2] for part in band_parts])
            centres[band, :count] = means[band, :count, 0]
        return dict(counts=counts, log_weights=log_weights, centres=centres, means=means,
                    factors=factors)

    @staticmethod
    def record_paths(record_files):
        """The record files of the setting in their order: each entry a path or a glob pattern,
        whose matches come sorted; a file named twice is read once and an entry that matches no
        file is an error. None gives no file."""
        if record_files is None:
            return []
        single = isinstance(record_files, (str, os.PathLike))
        entries = [record_files] if single else list(record_files)
        paths = []
        for entry in entries:
            matches = sorted(glob.glob(os.path.expanduser(str(entry))))
            if not matches:
                raise FileNotFoundError(f"the search record entry {entry!r} matches no file")
            for match in matches:
                if match not in paths:
                    paths.append(match)
        return paths

    @staticmethod
    def record_band_mixtures(record, band_edges_mhz, bin_mhz, name="the record"):
        """(move band, mixture index) of each band of a search record that holds a mixture.

        The record's searched bands (``band_low_mhz``) are matched to the move's bands by their
        lower edge within ``bin_mhz``; a searched band that matches none is an error. As the
        F-statistic move writes its record, ``detected`` runs over the searched bands that were
        ``active``, ``gmm_usable`` over the detected ones and the mixture arrays over the usable
        ones, so a band's mixture index is its rank among the usable. A record without
        ``gmm_counts`` (no band passed the gate) holds no mixture.
        """
        low = np.atleast_1d(np.asarray(record["band_low_mhz"], dtype=float))
        offsets = np.abs(low[:, None] - np.asarray(band_edges_mhz, dtype=float)[None, :-1])
        bands = np.argmin(offsets, axis=1)
        unmatched = offsets[np.arange(len(low)), bands] > bin_mhz
        if unmatched.any():
            raise ValueError(
                f"{name}: the searched bands with lower edges {low[unmatched].tolist()} mHz match "
                "no band of the move within one bin"
            )
        if "gmm_counts" not in record:
            return []
        active = np.atleast_1d(np.asarray(record["active"], dtype=bool))
        detected = np.atleast_1d(np.asarray(record["detected"], dtype=bool))
        usable = np.atleast_1d(np.asarray(record["gmm_usable"], dtype=bool))
        if len(detected) != active.sum() or len(usable) != detected.sum() or (
                len(np.atleast_1d(record["gmm_counts"])) != usable.sum()):
            raise ValueError(f"{name}: the shapes of active, detected, gmm_usable and gmm_counts "
                             "do not nest as the F-statistic move writes them")
        found = []
        detected_rank = usable_rank = 0
        for active_rank, searched in enumerate(np.flatnonzero(active)):
            if not detected[active_rank]:
                continue
            if usable[detected_rank]:
                found.append((int(bands[searched]), usable_rank))
                usable_rank += 1
            detected_rank += 1
        return found

    # ==============================================================================================
    # The search part from the memory
    # ==============================================================================================

    @classmethod
    def search_part_weights(cls, memory, band):
        """The weight of each kind of fit in the search part of ``band``, as
        :meth:`FStatSearchMemory.combined` takes them, in the order the kinds' components follow in
        the mixture.

        The fit on the residual has RESIDUAL_FIT_WEIGHT. OTHER_FITS_WEIGHT is shared among the fits
        on the raw data and on the residual plus the window's sources, so that each of them gets the
        same share whatever its kind: a kind has the share of its fits. A kind without a fit has
        weight zero, and the memory divides the shares by their total, so a band without a fit on
        the residual gives all its weight to the others and the reverse.
        """
        others = (memory.KIND_RAW_DATA, memory.KIND_RESIDUAL_PLUS_SOURCES)
        num_others = sum(memory.count_fits(band, kind) for kind in others)
        weights = {memory.KIND_RESIDUAL: cls.RESIDUAL_FIT_WEIGHT}
        for kind in others:
            weights[kind] = (
                cls.OTHER_FITS_WEIGHT * memory.count_fits(band, kind) / num_others
                if num_others else 0.0
            )
        return weights

    @classmethod
    def memory_components(cls, mixtures, failed=None):
        """The companion's search part from one combined mixture per band, padded over the bands
        (host arrays).

        ``mixtures`` holds, for each band of the move, the dict of
        :meth:`FStatSearchMemory.combined` (weights, means and covariances in the unit box of its
        corners ``mins`` and ``maxs``, the weighting among the fits done) or None for a band without
        a fit. Each goes through :meth:`record_in_sampling_columns` as a record of one band, and the
        bands are padded by :meth:`padded_search_part`, as :meth:`record_components` does for the
        record files. Returns the arrays of :meth:`record_components` without ``paths``.

        When ``failed`` is a list, a band whose covariances have no Cholesky factor (a covariance
        that is not positive definite) or a factor that is not finite is left without a search
        part, as a band without a fit, and its number is appended to the list. Without a list the
        error is raised, as for the record files.
        """
        parts = [[] for _ in mixtures]
        for band, mixture in enumerate(mixtures):
            if mixture is None:
                continue
            record = {
                "gmm_layout": cls.RECORD_LAYOUT, "gmm_counts": np.array([len(mixture["weights"])]),
                "gmm_weights": mixture["weights"][None], "gmm_means": mixture["means"][None],
                "gmm_covs": mixture["covs"][None], "gmm_mins": mixture["mins"][None],
                "gmm_maxs": mixture["maxs"][None],
            }
            try:
                weights, means, _, factors = cls.record_in_sampling_columns(record, 0)
                if failed is not None and not np.isfinite(factors).all():
                    raise np.linalg.LinAlgError("the factor of a covariance is not finite")
            except np.linalg.LinAlgError:
                if failed is None:
                    raise
                failed.append(band)
                continue
            parts[band].append((weights / np.sum(weights), means, factors))
        return cls.padded_search_part(parts)

    def setup(self, model, branches):
        """The start of each propose, which ``propose`` of :class:`GBSpecialBase` calls first.

        While the memory is not fixed (the burn-in) the move first makes the searches that the
        memory still needs (:meth:`_search_windows`: at the first propose the raw data and the
        residual plus the window's sources around every source of the cold walker with the
        highest likelihood, later the residual plus sources around sources that lie in no range
        searched before). Then it brings the search part up to the memory's version
        (:meth:`_refresh_search_part`), so that a fit made at this propose is read at once and the
        arrays do not change within a propose. With a fixed memory it only does the second, and a
        move that reads record files has nothing to do.
        """
        super().setup(model, branches)
        memory = self.fstat_search_memory
        if memory is not None:
            if memory.is_bound and not memory.fixed:
                self._search_windows(model, branches)
            self._refresh_search_part()

    def _refresh_search_part(self):
        """Hold the search part of the memory's fits on the device when the memory's version is not
        the version the arrays were built from: one combined mixture for each band
        (:meth:`search_part_weights`), converted by :meth:`memory_components`. Called by the
        constructor, by :meth:`setup` and by :meth:`apply_settings`; the five arrays are those of
        :meth:`_load_record`.

        A band whose covariances are not positive definite (:meth:`memory_components`) is left
        without a search part, as a band without a fit, and one warning names the band, the
        memory's version and the band's fits. The other bands are built as usual and the version
        counts as built, so the band is tried again at the next version. The skip happens only
        where the arrays are rebuilt: at the construction, at the start of a propose while the
        memory is not fixed and at the request to fix. It does not touch the kept iterations, in
        which the memory is fixed and nothing is rebuilt.
        """
        memory = self.fstat_search_memory
        if memory.version == self._search_part_version:
            return
        mixtures = [
            memory.combined(band, self.search_part_weights(memory, band))
            for band in range(self.num_bands)
        ]
        failed = []
        components = self.memory_components(mixtures, failed=failed)
        for band in failed:
            fits = [(fit.kind, fit.search_number, fit.pass_number)
                    for fit in memory.fits(band=band)]
            logger.warning(
                "[%s %s] search part from the memory, version %d: band %d is left without a search "
                "part: the covariance of its fits (kind, search, pass) %s has no finite Cholesky "
                "factor", self.LOG_TAG, self.name, memory.version, band, fits,
            )
        for name in ("counts", "log_weights", "centres", "means", "factors"):
            setattr(self, f"_record_{name}", self.xp.asarray(components[name]))
        self._search_part_version = memory.version
        counts = components["counts"]
        logger.info(
            "[%s %s] search part from the memory, version %d: %d fits, %d bands with components, "
            "%d components in all, at most %d in a band",
            self.LOG_TAG, self.name, memory.version, len(memory.fits()),
            int(np.count_nonzero(counts)), int(counts.sum()), int(counts.max(initial=0)),
        )

    def apply_settings(self, *, fix_search_part: Optional[bool] = None) -> None:
        """Change the move's settings at a recipe step, in the form of ``apply_settings`` of the
        add/remove move: keyword arguments only, and None keeps the current value.

        ``fix_search_part=True`` brings the search part up to the memory's version and then fixes
        the memory, so that from then on it takes no new fit and the arrays stay; asking again does
        nothing more. A move that reads record files has a search part that does not change, so the
        request does nothing there. ``fix_search_part=False`` asks to release a fixed search part,
        which raises ValueError: the fix holds for the rest of the run.
        """
        if fix_search_part is None:
            return
        if not isinstance(fix_search_part, (bool, np.bool_)):
            raise ValueError(
                f"{self.name}: fix_search_part must be True, False or None, not {fix_search_part!r}"
            )
        memory = self.fstat_search_memory
        if fix_search_part:
            if memory is not None:
                self._refresh_search_part()
                memory.fix()
        elif memory is None or memory.fixed:
            raise ValueError(f"{self.name}: a fixed search part cannot be released")

    # ==============================================================================================
    # The searches at the start of a propose
    # ==============================================================================================

    @property
    def residual_search(self):
        """The search this move runs for its own fits, built at the first use from the class
        defaults of :class:`GBFStatSettings` and the move's priors, transforms, waveform keywords,
        name and backend, as the search move builds its own. It writes no record and no search
        log file: its fits go to the memory."""
        if self._residual_search is None:
            self._residual_search = FStatResidualSearch(
                GBFStatSettings(), priors=self.priors,
                parameter_transforms=self.parameter_transforms,
                phase_maximize=self.phase_maximize, waveform_kwargs=self.waveform_kwargs,
                name=self.name, force_backend=self.force_backend)
        return self._residual_search

    def _search_windows(self, model, branches):
        """Make the searches that the memory still needs, at the start of a propose while the
        memory is not fixed.

        The walker is the one with the highest likelihood in the
        container, and its sources are those of its cold chain in the interior bands
        (:meth:`_walker_sources`). The searches run on the residual of that walker, in windows
        around sources (:meth:`FStatResidualSearch.source_windows`), in two kinds
        (:meth:`_search_kind`):

        - "raw data", once in a run (the memory keeps the flag): a window around every source, on
          the residual with all those sources added back;
        - "residual plus sources": a window around every source that lies in no range searched
          for this kind before, as far as the memory's limit lets the search start, on the
          residual with every source inside these windows added back.

        At the first propose both kinds run, on the same input. Later proposes search only around
        sources that have appeared outside every searched range, and most start nothing. The
        device memory that the searches used goes back to the pool at the end, before the propose
        builds its sorter.
        """
        memory = self.fstat_search_memory
        holder = model.analysis_container_arr
        # * Row w of the container is the residual of walker w of the cold chain: the cells' fills
        # * put the cold sources of walker w into row w (adjust_sources_in_residual_buffer)
        walker = int(np.argmax(asnumpy(holder.likelihood())))
        sources = self._walker_sources(branches, walker)
        frequencies = sources[:, self.COL_F0]
        searched = False
        if not memory.raw_data_searched:
            windows = self._windows_around(frequencies)
            self._search_kind(memory.KIND_RAW_DATA, holder, walker, windows, sources,
                              len(windows["ids"]))
            searched = True
        new_sources = memory.outside_searched_ranges(frequencies)
        if new_sources.any():
            windows = self._windows_around(frequencies[new_sources])
            allowed = memory.would_start_window_searches(
                np.column_stack([windows["low_mhz"], windows["high_mhz"]]))
            if allowed.any():
                self._search_kind(
                    memory.KIND_RESIDUAL_PLUS_SOURCES, holder, walker,
                    {name: values[allowed] for name, values in windows.items()}, sources,
                    len(windows["ids"]))
                searched = True
        if searched:
            # * The searches of this propose are over; kept, their holder would take memory on
            # * every card from the proposals of all GB moves.
            self.residual_search.release_search_holder()
            # the search dicts went out of scope with the calls; this returns their device memory
            free_bytes = free_device_bytes(self.xp, holder.gpus)
            logger.info("[%s %s] device memory free after the searches: %.2f GiB",
                        self.LOG_TAG, self.name, free_bytes / 2**30)

    def _walker_sources(self, branches, walker):
        """The sampling rows (n, 8) of the sources in the cold chain of ``walker`` that lie in an
        interior band, on the host."""
        branch = branches["gb"]
        occupied = np.asarray(asnumpy(branch.inds[0, walker]), dtype=bool)
        rows = np.asarray(asnumpy(branch.coords[0, walker]), dtype=float)[occupied]
        edges_mhz = np.asarray(asnumpy(self.band_edges), dtype=float) * 1e3
        return self.interior_rows(rows, edges_mhz)

    def _windows_around(self, frequencies_mhz):
        """The windows around sources at these frequencies, in the form of the ``bands`` dict that
        the search's ``run`` takes: plus and minus the reach window of each source's band."""
        edges_mhz = np.asarray(asnumpy(self.band_edges), dtype=float) * 1e3
        return self.residual_search.source_windows(
            frequencies_mhz, self.fstat_search_memory.band_of(frequencies_mhz), edges_mhz,
            asnumpy(self._window_mhz))

    def _search_kind(self, kind, holder, walker, windows, sources, num_made):
        """One kind of search over ``windows``, all on one residual of the walker that has every
        source inside the windows added back, and the log line of the kind.

        ``sources`` are the sampling rows of the walker's interior sources and ``num_made`` the
        number of windows before the memory's limit chose among them. The windows go to the search
        in calls that the device memory holds (:meth:`_call_window_counts`), each through
        :meth:`FStatResidualSearch.run_passes`. A
        call that raises is skipped with a warning (:meth:`_warn_skipped_call`): nothing of it is
        registered or stored. For the kind "residual plus sources" each call that ran registers
        its windows and adds its fits to the memory at once (:meth:`_register_call`), so that a
        kill loses one call at most and the next propose searches a skipped call's sources again.
        The fits of the kind "raw data" go to the memory after the last call in one change that
        also sets the flag of that search, whether or not a call gave a fit or ran at all. A fit
        that the memory refuses is left out with a warning (:meth:`_screen_fits`) and its window
        counts as searched. The row is written back before the memory takes the raw data fits;
        an error outside a call passes through.
        """
        memory, search = self.fstat_search_memory, self.residual_search
        raw_data = kind == memory.KIND_RAW_DATA
        num_windows = len(windows["ids"])
        if raw_data and num_windows == 0:
            # A walker without an interior source gives no window; the search is made all the same
            memory.finish_raw_data_search([])
            logger.info("[%s %s] search of the kind %s at propose %d: walker %d holds no source "
                        "in an interior band, no window", self.LOG_TAG, self.name, kind,
                        int(self.num_proposals), walker)
            return
        time_start = time.perf_counter()
        members = search.window_members(windows, sources[:, self.COL_F0])
        window_rows = [sources[members == window] for window in range(num_windows)]
        reach_bins = asnumpy(self._window_mhz)[windows["ids"]] / self._coherent_bin_mhz()
        raw_data_fits = []
        num_calls = num_skipped = num_passes = num_stored = num_refused = grid_rows = 0
        with search.restored_residual(holder, walker) as likelihoods:
            search.add_sources_back(holder, walker, sources[members >= 0],
                                    engine=self._likelihood_engine)
            call_ends = np.cumsum(self._call_window_counts(kind, holder, walker, windows, window_rows,
                                                           reach_bins))
            for first, last in zip(np.concatenate([[0], call_ends[:-1]]), call_ends):
                chosen = slice(int(first), int(last))
                call = {name: values[chosen] for name, values in windows.items()}
                seeds = SeedStartInputs(window_rows[chosen], reach_bins[chosen],
                                        self._epoch_fraction, self._observation_seconds)
                num_calls += 1
                try:
                    passes = search.run_passes(
                        holder, walker, call, engine=self._likelihood_engine,
                        periodic=self.periodic, seeds=seeds,
                        after_pass=lambda finished: self._finish_pass(kind, finished))
                    fits = self._fits_of_passes(passes)
                except Exception as error:
                    num_skipped += 1
                    self._warn_skipped_call(kind, call, error)
                    continue
                num_passes += len(passes)
                grid_rows += sum(entry["stage_1"]["seeding"]["grid_rows"] for entry in passes)
                accepted = self._screen_fits(kind, fits)
                num_refused += len(fits) - len(accepted)
                if raw_data:
                    raw_data_fits += accepted
                else:
                    accepted = self._register_call(call, accepted)
                    num_stored += len(accepted) if memory.add_fits(kind, accepted) else 0
        if raw_data:
            num_stored = len(raw_data_fits) if memory.finish_raw_data_search(raw_data_fits) else 0
        logger.info(
            "[%s %s] search of the kind %s at propose %d, walker %d: %d windows made, %d allowed, "
            "%d calls (%d skipped), %d passes, %d fits stored, %d fits refused, %.3e grid rows, "
            "%.1f s; ln L of the walker before %.6f, after %.6f, difference %.3e", self.LOG_TAG,
            self.name, kind, int(self.num_proposals), walker, num_made, num_windows, num_calls,
            num_skipped, num_passes, num_stored, num_refused, grid_rows,
            time.perf_counter() - time_start,
            likelihoods["likelihood_before"], likelihoods["likelihood_after"],
            likelihoods["likelihood_difference"])

    def _call_window_counts(self, kind, holder, walker, windows, window_rows, reach_bins):
        """The number of windows of each call of a kind (:meth:`FStatResidualSearch.call_window_counts`), with the log
        line of the cut.

        The budget is the smallest free device memory over the holder's cards less the band buffers' headroom
        (``stft_batch_budget_bytes``), read once the walker's residual is in place and the search holder is filled, so
        that it sees both. The mixture fit sizes its own chunks from the memory it finds free.
        """
        search = self.residual_search
        if len(window_rows) == 0:
            return []
        time_start = time.perf_counter()
        entries = search.seed_grid_entries(
            window_rows, windows["low_mhz"], windows["high_mhz"], reach_bins, self._epoch_fraction,
            self._observation_seconds, search.priors["gb"])
        grid_seconds = time.perf_counter() - time_start
        search.reserve_search_holder(holder, walker)
        budget_bytes = stft_batch_budget_bytes(free_device_bytes(self.xp, getattr(holder, "gpus", None)))
        rows_per_window = search.stage_rows_per_window()
        counts = search.call_window_counts(entries, rows_per_window, budget_bytes)
        # * The need of each call, to log the largest
        ends = np.cumsum(counts)
        needs = [count * search.call_window_bytes(entries[last - count:last].max(), rows_per_window)
                 for count, last in zip(counts, ends)]
        largest = int(np.argmax(needs))
        largest_grid = int(entries[ends[largest] - counts[largest]:ends[largest]].max())
        gib = 2**30
        logger.info(
            "[%s %s] kind %s: %d windows in %d calls of %d to %d windows (cap %d), from a budget of %.2f GiB per "
            "card; the largest need is %.2f GiB (seed ranking %.2f, stage rows %.2f) for %d windows; seed grids of %d "
            "to %d entries, sized in %.1f s", self.LOG_TAG, self.name, kind, len(entries), len(counts), min(counts),
            max(counts), search.MAX_WINDOWS_PER_CALL, budget_bytes / gib, needs[largest] / gib,
            counts[largest] * largest_grid * search.SEED_RANK_BYTES_PER_ENTRY / gib,
            counts[largest] * rows_per_window * search.SEARCH_ROW_BYTES / gib, counts[largest],
            int(entries.min()), int(entries.max()), grid_seconds)
        return counts

    def _screen_fits(self, kind, fits):
        """The fit descriptions that the memory accepts, with one warning for each it refuses.

        The memory's own check runs on each description alone
        (:meth:`FStatSearchMemory.screen_fits`), so that one flawed fit does not stop the run or cost
        the good fits of its call. The warning names the kind, the window's range, the pass and the
        memory's reason. The window of a refused fit still counts as searched.
        """
        accepted, refused = self.fstat_search_memory.screen_fits(kind, fits)
        for position, reason in refused:
            fit = fits[position]
            logger.warning(
                "[%s %s] kind %s: the fit of the window %.6f to %.6f mHz in pass %d is refused by "
                "the memory and left out: %s", self.LOG_TAG, self.name, kind, fit["low_mhz"],
                fit["high_mhz"], fit["pass_number"], reason)
        return accepted

    def _register_call(self, call, fits):
        """Count the windows of a call that ran in the memory's limit and return the fits to store.

        The memory counts the windows in order and starts those that the limit allows, which are
        the windows the dry run of :meth:`_search_windows` allowed, since the memory has not
        changed in between. If it starts fewer, which means that the memory changed under the
        move, one warning names the windows and only the fits of the windows it started are kept:
        the others stay outside every searched range and are searched again at a later propose.
        """
        windows = np.column_stack([call["low_mhz"], call["high_mhz"]])
        started = self.fstat_search_memory.start_window_searches(windows)
        if started.all():
            return fits
        refused = ", ".join(f"{low:.6f} to {high:.6f}" for low, high in windows[~started])
        logger.warning(
            "[%s %s] the memory started %d of %d windows that the dry run allowed; the fits of the "
            "others are not stored. Windows refused (mHz): %s", self.LOG_TAG, self.name,
            int(started.sum()), len(started), refused)
        kept = {(float(low), float(high)) for low, high in windows[started]}
        return [fit for fit in fits if (fit["low_mhz"], fit["high_mhz"]) in kept]

    @staticmethod
    def _fits_of_passes(passes):
        """The fit descriptions of the passes of one call, in the order of the passes, as the
        memory takes them (host arrays)."""
        return [description for search in passes if search["status"] == "fitted"
                for description in FStatResidualSearch.fit_descriptions(
                    search, search["pass_number"])]

    def _finish_pass(self, kind, search):
        """The run-log line of one pass of a call, written as the pass ends: the line of
        :meth:`FStatResidualSearch.finish` with the kind and the pass in its outcome. The search
        hands each pass's dict to this method through its ``after_pass`` keyword."""
        search["num_proposals"] = int(self.num_proposals)
        status = search["status"]
        if status == "fitted":
            detail = f"{int(search['mixtures']['usable'].sum())} windows fitted"
        elif status == "no_detection":
            detail = "no window passes"
        elif status == "no_usable_fit":
            detail = "no passing window has a usable stage-2 chain"
        else:
            detail = "no window is active"
        self.residual_search.finish(
            search, time.perf_counter() - search["seconds"],
            f"kind {kind}, pass {search['pass_number']}: {detail}", warn=status == "no_usable_fit")

    def _warn_skipped_call(self, kind, call, error):
        """One warning for a call that raised: the error, the kind and the windows' ranges."""
        ranges = ", ".join(f"{low:.6f} to {high:.6f}"
                           for low, high in zip(call["low_mhz"], call["high_mhz"]))
        logger.warning(
            "[%s %s] kind %s: a call of %d windows raised %s: %s; it is skipped and nothing of "
            "it is registered or stored. Windows (mHz): %s", self.LOG_TAG, self.name, kind,
            len(call["ids"]), type(error).__name__, error, ranges, exc_info=error)

    @classmethod
    def interior_rows(cls, rows, band_edges_mhz):
        """The sampling rows (n, 8) whose f0 lies in an interior band, on host arrays.

        The interior bands are the bands 1 to the second last, or band 0 when the layout has one
        band, as ``GBFStatRJMove._search_bands`` takes them: the two edge bands only serve as
        neighbours. ``band_edges_mhz`` holds the edges of all bands (bands + 1,) in mHz. A band
        holds its lower edge and not its upper edge.
        """
        edges = np.asarray(band_edges_mhz, dtype=float)
        rows = np.asarray(rows, dtype=float)
        first, last = (0, 1) if len(edges) == 2 else (1, len(edges) - 2)
        frequency = rows[:, cls.COL_F0]
        return rows[(frequency >= edges[first]) & (frequency < edges[last])]

    # ==============================================================================================
    # The proposal, in the order of its steps
    # ==============================================================================================

    def _propose(self, band_sorter, buffer_obj, band_temps, picked, tables):
        """Draw each cell's split or merge and work out its acceptance terms but the likelihood and
        the count prior. A split has six parts (the anchor, the primary's row, the companion's
        intrinsic point, the amplitudes, the likelihood change, the acceptance) and a merge five
        (the merged point and its row, the merged amplitudes, the reverse split's densities at the
        current pair, the likelihood change, the acceptance); both run through these steps:

        1. the cells' state and the direction (:meth:`_cell_state`), with the partner kernel of
           width W / 2 and cutoff W of the cell's band;
        2. every proposing cell's primary, and a merge's partner drawn first, out of the residual,
           which is then r_B: the parent-free residual of a split, the pair-free one of a merge;
        3. one F-statistic row per primary on r_B and its tempered four-amplitude Gaussian (the
           primary's row of a split and of a merge);
        4. each split's dead row and companion, and the window rule (the companion's intrinsic
           point);
        5. one F-statistic row per companion or partner and four swap rows per cell on r_B, and the
           pair's tempered eight-amplitude Gaussian (the amplitudes of a split; for a merge, the
           reverse split's densities at the current pair);
        6. the draws, the densities and the bookkeeping terms of each direction
           (:meth:`_split_proposal`, :meth:`_merge_proposal`);
        7. the residual restored, so that the mixin's likelihood sequence and its restoration of
           rejected proposals run as for production's moves.

        The terms are those of a split: a merge carries the terms of its reverse split, which its
        acceptance takes with the opposite sign. The points: ``old_primary`` the primary as it is;
        ``middle`` child a of a split, the partner of a merge; ``last`` child b of a split, the
        merged source of a merge. ``tables`` is None, since this class reads no friend tables.
        """
        xp = self.xp
        timer = getattr(self, "_prop_timer", None)
        num_cells = len(picked["ids"])
        slots, N_vals = picked["slot_index"], picked["N_vals"]
        windows = self._window_mhz[picked["band_inds"]]
        state = self._cell_state(band_sorter, picked, 0.5 * windows, windows)
        split, merge, old_primary = state["split"], state["merge"], state["old_primary"]
        beta = band_temps[picked["band_inds"], picked["temp_inds"]]

        proposal = {name: xp.zeros(num_cells) for name in self.TERM_NAMES + ("log_primary_ratio",)}
        proposal.update({name: xp.zeros(num_cells, dtype=bool) for name in self.OUTCOME_FLAGS})
        proposal.update(
            split=split, merge=merge, primary_rows=state["primary_rows"],
            second_rows=xp.zeros(num_cells, dtype=state["primary_rows"].dtype),
            old_primary=old_primary, middle=old_primary.copy(), last=old_primary.copy(),
            no_primary=~state["has_primary"],
            no_direction=state["has_primary"] & ~state["possible"],
            # For the counters and the test recorder: the companion's part (PART_*, -1 without a
            # companion) and rho*^2 of the primary's row
            companion_part=xp.full(num_cells, -1, dtype=xp.int64),
            rho_star_squared=xp.zeros(num_cells),
        )

        # * 2. The residual r_B: the primaries out, then the merges' partners, drawn first by their
        # * kernel; two templates of one cell go in separate calls, as in every fill of production
        moving = xp.flatnonzero(split | merge)
        splits, merges = xp.flatnonzero(split), xp.flatnonzero(merge)
        partner = self._draw_partners(state, merges)
        partner_points = self.wrap_periodic(
            band_sorter.coords[state["cell_rows"][merges, partner]], state["periods"], xp=xp)
        with _tspan(timer, "fstat_split_merge_fills"):
            self._fill_cells(buffer_obj, False, old_primary[moving], slots[moving],
                             None if N_vals is None else N_vals[moving])
            self._fill_cells(buffer_obj, False, partner_points, slots[merges],
                             None if N_vals is None else N_vals[merges])

        # 3. The primaries' rows on r_B and their amplitude Gaussians (the primary's row of a
        # split and of a merge)
        with _tspan(timer, "fstat_split_merge_rows"):
            primaries = self._primary_systems(buffer_obj, picked, state, beta, moving)
        proposal["rho_star_squared"] = primaries["rho_star_squared"]
        # 4. The splits' dead rows and companions, and the window rule (the companion's intrinsic
        # point)
        companions = self._split_companions(picked, state, beta, primaries, splits)
        proposal["companion_part"][splits] = companions["part"]
        kept_splits = splits[companions["kept"]]
        # 5. The second sources' rows and the swap rows on r_B, the pairs' Gaussians (the
        # amplitudes of split step 4; the reverse split's densities of merge step 3)
        pair_cells = xp.concatenate([kept_splits, merges])
        with _tspan(timer, "fstat_split_merge_rows"):
            pairs = self._pair_systems(
                buffer_obj, picked, beta, primaries, pair_cells, old_primary[pair_cells],
                xp.concatenate([companions["rows"][companions["kept"]], partner_points]))
        # 6. The draws, the densities and the terms of each direction
        num_kept = len(kept_splits)
        self._split_proposal(proposal, picked, state, beta, primaries, companions,
                             [values[:num_kept] for values in pairs])
        self._merge_proposal(proposal, picked, state, beta, primaries, merges, partner,
                             partner_points, [values[num_kept:] for values in pairs])

        # * 7. The residual back as it was, whatever the draws gave. This costs two template fills
        # * per split attempt and four per merge beyond the minimum, since the mixin's
        # * likelihood sequence takes the same templates out again.
        # TODO keep r_B for that sequence instead (no restoration and no second removal), a later
        # TODO optimisation once the move is verified
        with _tspan(timer, "fstat_split_merge_fills"):
            self._fill_cells(buffer_obj, True, partner_points, slots[merges],
                             None if N_vals is None else N_vals[merges])
            self._fill_cells(buffer_obj, True, old_primary[moving], slots[moving],
                             None if N_vals is None else N_vals[moving])

        # * The proposals that reach the likelihood: gates passed and every term finite at the
        # * walker's count now
        k_now = self._k_walker[picked["temp_inds"] * self.nwalkers + picked["walker_inds"]]
        proposal["proposed"] = (split | merge) & proposal["usable"]
        terms_now = self.split_log_acceptance_terms(
            num_alive_walker=xp.where(split, k_now, k_now - 1), num_slots=band_sorter.nleaves_max,
            xp=xp, **{name: proposal[name] for name in self.TERM_NAMES})
        proposal["ok"] = proposal["proposed"] & proposal["gates"] & xp.isfinite(terms_now)
        return proposal

    def _draw_partners(self, state, merges):
        """The position of each merge's partner on the member axis, drawn with its kernel
        probability by the Gumbel-max trick."""
        xp = self.xp
        if len(merges) == 0:
            return xp.zeros(0, dtype=xp.int64)
        with np.errstate(divide="ignore"):
            gumbel = -xp.log(-xp.log(xp.random.rand(len(merges), state["cell_rows"].shape[1])))
        return xp.argmax(state["partner_log_lower"][merges] + gumbel, axis=1)

    def _primary_systems(self, buffer_obj, picked, state, beta, moving):
        """The primary's row of a split and of a merge: the F-statistic row of
        every proposing cell's primary on r_B, its tempered four-amplitude Gaussian and the prior
        box's widths of the intrinsic columns there.

        Returns arrays over all cells, set at ``moving``: ``projections`` and ``overlaps`` in the
        filter basis, ``rho_star_squared`` (2F, the best fit's squared SNR), the Gaussian's ``mean``
        and ``factor`` in u, ``usable`` and ``widths`` in INTRINSIC_ORDER.
        """
        xp = self.xp
        num_cells = len(picked["ids"])
        systems = dict(
            projections=xp.zeros((num_cells, 4)), overlaps=xp.zeros((num_cells, 10)),
            rho_star_squared=xp.zeros(num_cells), mean=xp.zeros((num_cells, 4)),
            factor=xp.tile(xp.eye(4), (num_cells, 1, 1)), usable=xp.zeros(num_cells, dtype=bool),
            widths=xp.ones((num_cells, 4)),
        )
        if len(moving) == 0:
            return systems
        slots = picked["slot_index"][moving]
        points = state["old_primary"][moving]
        projections, overlaps, two_f, kept = buffer_obj.get_fstat_terms(points, slots, slots)
        mean, factor, usable = self._amplitude_gaussian(
            projections, self.overlap_matrices(overlaps, xp=xp), beta[moving], kept)
        # * P of the local width from the prior box at the primary, the frequency's box the cell's
        # * limits, as production's in-model proposal takes each source's box
        lower, upper = self._prior_box(
            points, (buffer_obj.frequency_lims[0][slots], buffer_obj.frequency_lims[1][slots]))
        widths = (upper - lower)[:, list(self.INTRINSIC_ORDER)]
        values = dict(projections=projections, overlaps=overlaps, rho_star_squared=two_f, mean=mean,
                      factor=factor, usable=usable, widths=widths)
        for name, value in values.items():
            systems[name][moving] = value
        return systems

    def _split_companions(self, picked, state, beta, primaries, splits):
        """The companion's intrinsic point of a split: the dead row child b takes,
        its point from the three-part mixture around the anchor, and the rules that end an attempt
        as no proposal.

        A cell counts under the first rule it fails: the primary's amplitude system not finite,
        |f2 - f1| > W, f2 outside the band, the band at its cap, the companion outside the prior's
        box (its prior part density zero, and so its run prior). Returns over ``splits``: the
        companions' sampling rows (the parent's row with the intrinsic columns drawn), the part
        each came from (PART_*), the dead rows' positions, the prior part's log density at the
        companions, the masks of the rules and ``kept``.
        """
        xp = self.xp
        num_splits = len(splits)
        rules = ("not_finite", "beyond_window", "outside_band", "at_cap", "outside_prior", "kept")
        if num_splits == 0:
            empty = {name: xp.zeros(0, dtype=bool) for name in rules}
            return dict(rows=xp.zeros((0, self.NDIM)), part=xp.zeros(0, dtype=xp.int64), **empty)
        bands = picked["band_inds"][splits]
        anchors = state["old_primary"][splits]
        windows = self._window_mhz[bands]
        # Child b's dead row, drawn uniformly among the cell's
        num_dead = state["num_dead"][splits]
        choice = xp.minimum((xp.random.rand(num_splits) * num_dead).astype(xp.int64), num_dead - 1)
        dead_rank = xp.cumsum(state["is_dead"][splits], axis=1) - 1
        slot = xp.argmax(state["is_dead"][splits] & (dead_rank == choice[:, None]), axis=1)
        # * The companion. The prior part reads the run's prior box at f2, which only f2 sets on its
        # * three columns, so any valid row fills the others.
        draws, part, rejected = self._companion_draws(
            bands, anchors, primaries["rho_star_squared"][splits], beta[splits],
            primaries["widths"][splits], windows)
        rows = anchors.copy()
        rows[:, list(self.INTRINSIC_ORDER)] = draws
        log_prior_part = self._prior_part_log_density(rows, anchors, windows)
        # * An attempt that fails a rule ends as no proposal and the state stays; a kept draw
        # * carries the untruncated density
        if self._band_leaf_cap is not None:
            over_cap = state["num_alive"][splits] >= xp.asarray(self._band_leaf_cap)[bands]
        else:
            over_cap = xp.zeros(num_splits, dtype=bool)
        frequencies = rows[:, self.COL_F0]
        not_finite = ~primaries["usable"][splits]
        open_cells = ~not_finite
        beyond_window = open_cells & (xp.abs(frequencies - anchors[:, self.COL_F0]) > windows)
        open_cells = open_cells & ~beyond_window
        outside_band = open_cells & (rejected | ~self._inside_band(frequencies, bands))
        open_cells = open_cells & ~outside_band
        at_cap = open_cells & over_cap
        open_cells = open_cells & ~at_cap
        outside_prior = open_cells & ~xp.isfinite(log_prior_part)
        return dict(
            rows=rows, part=part, slot=slot, log_prior_part=log_prior_part,
            not_finite=not_finite, beyond_window=beyond_window, outside_band=outside_band,
            at_cap=at_cap, outside_prior=outside_prior, kept=open_cells & ~outside_prior,
        )

    def _companion_mixture(self, bands, anchors, rho_star_squared, beta, widths):
        """The pieces of the companion's mixture around anchors (sampling rows) in their bands: the
        anchors' intrinsic points, the local part's wrapped factor of (rho_eff^2 g + P)^-1 with
        rho_eff^2 = min(beta rho*^2, RHO_REF^2) in the ICRS frame, the band's search components with
        their log weights renormalised over the active set |f_j - f1| <= W, and whether a row has
        an active component. A function of the anchor, rho*^2, beta and the record only, so a split
        and its reverse merge form the same mixture."""
        xp = self.xp
        intrinsic = anchors[:, list(self.INTRINSIC_ORDER)]
        log_weights, has_active = self.active_components(
            intrinsic[:, 0], self._record_centres[bands], self._record_log_weights[bands],
            self._window_mhz[bands], xp=xp)
        rho_eff_squared = xp.minimum(beta * rho_star_squared, self.RHO_REF ** 2)
        covariance = self.local_covariance(
            intrinsic, rho_eff_squared, widths, self._observation_seconds, self._epoch_fraction,
            self.LIGHT_TIME_SECONDS, self.ANTENNA_FLOOR, obliquity=self.OBLIQUITY_ICRS_RAD, xp=xp)
        return dict(
            anchor=intrinsic, local_factor=self.wrapped_factor(covariance, xp=xp),
            means=self._record_means[bands], factors=self._record_factors[bands],
            log_weights=log_weights, has_active=has_active,
        )

    def _companion_row_chunks(self, num_rows):
        """Row slices that hold at most COMPANION_PAIRS_PER_CALL pairs of row and component of the
        search record, and at least one row."""
        num_components = max(int(self._record_means.shape[1]), 1)
        rows_per_call = max(self.COMPANION_PAIRS_PER_CALL // num_components, 1)
        return [slice(start, start + rows_per_call) for start in range(0, num_rows, rows_per_call)]

    def _companion_draws(self, bands, anchors, rho_star_squared, beta, widths, windows):
        """The companions' intrinsic points (n, 4), the part each came from and ``rejected`` of
        :meth:`companion_draw`, at anchors in their bands, in two stages. First the mixture is
        formed for a chunk of rows at a time (:meth:`_companion_row_chunks`), so its arrays over
        the pairs of row and component never exceed one chunk, and each row keeps the one
        component it draws. Then one call of :meth:`companion_draw` draws the points of all rows,
        each row with its own component alone."""
        xp = self.xp
        num_rows, dimension = len(bands), len(self.INTRINSIC_ORDER)
        num_components = int(self._record_means.shape[1])
        filler = anchors[:1]
        uniform_part, uniform_component = xp.random.rand(num_rows), xp.random.rand(num_rows)
        standard_normals, uniforms_prior = xp.random.randn(num_rows, 4), xp.random.rand(num_rows, 4)
        anchor = xp.zeros((num_rows, dimension))
        local_factor = xp.zeros((num_rows, dimension, dimension))
        has_active = xp.zeros(num_rows, dtype=bool)
        # A record without components leaves the search part empty, as companion_draw expects it
        own = min(num_components, 1)
        own_means = xp.zeros((num_rows, own, dimension))
        own_factors = xp.zeros((num_rows, own, dimension, dimension))
        for rows in self._companion_row_chunks(num_rows):
            mixture = self._companion_mixture(
                bands[rows], anchors[rows], rho_star_squared[rows], beta[rows], widths[rows])
            anchor[rows], local_factor[rows] = mixture["anchor"], mixture["local_factor"]
            has_active[rows] = mixture["has_active"]
            if num_components:
                drawn = self.drawn_components(
                    mixture["log_weights"], uniform_component[rows], xp=xp)
                line = xp.arange(len(drawn))
                own_means[rows, 0] = mixture["means"][line, drawn]
                own_factors[rows, 0] = mixture["factors"][line, drawn]
            # ! Released before the next chunk is formed, or two chunks would be held at once
            del mixture
        # ! The points are drawn in one call over all rows: on cupy the last bits of einsum depend
        # ! on the number of rows in a call, so a draw chunk by chunk would not repeat this one's
        draws, part, _, rejected = self.companion_draw(
            anchor, local_factor, own_means, own_factors, xp.zeros((num_rows, own)), has_active,
            self.COMPANION_WEIGHTS, windows,
            (self.band_edges[bands] * 1e3, self.band_edges[bands + 1] * 1e3),
            lambda frequencies, uniforms: self._prior_rest_draw(frequencies, uniforms, filler),
            uniform_part, uniform_component, standard_normals, uniforms_prior, xp=xp)
        return draws, part, rejected

    def _companion_log_densities(self, bands, anchors, rho_star_squared, beta, widths, companions,
                                 log_prior_part):
        """ln q_c (n,) of the companions' sampling rows (n, ndim) under the mixture around anchors
        in their bands (:meth:`companion_log_density`), a chunk of rows at a time as in
        :meth:`_companion_draws`. The mixture is a function of the anchor, rho*^2, beta and the
        record only, so it is formed again here and not kept from the draw."""
        xp = self.xp
        intrinsic = list(self.INTRINSIC_ORDER)
        log_density = xp.zeros(len(bands))
        for rows in self._companion_row_chunks(len(bands)):
            mixture = self._companion_mixture(
                bands[rows], anchors[rows], rho_star_squared[rows], beta[rows], widths[rows])
            log_density[rows] = self.companion_log_density(
                companions[rows][:, intrinsic], mixture["anchor"], mixture["local_factor"],
                mixture["means"], mixture["factors"], mixture["log_weights"], log_prior_part[rows],
                mixture["has_active"], self.COMPANION_WEIGHTS, xp=xp)
            # ! Released before the next chunk is formed, or two chunks would be held at once
            del mixture
        return log_density

    def _prior_rest_box(self, rows):
        """Lower and upper bounds (n, 3) of the run's prior box on COMPANION_ORDER at sampling rows
        (n, ndim): fdot's bounds at each row's f0, the boxes of sin dec and ra. The f0 box is not
        read, so the cell's limits are left open."""
        lower, upper = self._prior_box(rows, (-np.inf, np.inf))
        columns = list(self.COMPANION_ORDER)
        return lower[:, columns], upper[:, columns]

    def _prior_rest_draw(self, frequencies, uniforms, filler):
        """The prior part's (fdot, sin dec, ra) at the frequencies f2 (n,): uniform in the run's
        prior box there, from ``uniforms`` (n, 3); ``filler`` (1, ndim) fills the columns that the
        box does not read."""
        xp = self.xp
        if frequencies.shape[0] == 0:
            return xp.zeros((0, len(self.COMPANION_ORDER)))
        rows = xp.repeat(filler, frequencies.shape[0], axis=0)
        rows[:, self.COL_F0] = frequencies
        lower, upper = self._prior_rest_box(rows)
        return lower + uniforms * (upper - lower)

    def _prior_part_log_density(self, rows, anchors, windows):
        """ln q_p (n,) of companions' sampling rows: ln pi(fdot2 | f2) + ln pi(sin dec2)
        + ln pi(ra2) - ln(2 W), the run's prior box uniform on each column, and -inf outside that
        box or beyond the window |f2 - f1| <= W."""
        xp = self.xp
        lower, upper = self._prior_rest_box(rows)
        values = rows[:, list(self.COMPANION_ORDER)]
        inside = (
            xp.all((values >= lower) & (values <= upper) & (upper > lower), axis=1)
            & (xp.abs(rows[:, self.COL_F0] - anchors[:, self.COL_F0]) <= windows)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            log_density = -xp.sum(xp.log(upper - lower), axis=1) - xp.log(2.0 * windows)
        return xp.where(inside, log_density, -xp.inf)

    def _pair_systems(self, buffer_obj, picked, beta, primaries, cells, first_points,
                      second_points):
        """The pair's amplitude system of a split and of a merge's reverse split: the F-statistic
        row of each second source (a split's companion, a merge's partner) and the four swap rows of
        the pair on r_B, and the pair's tempered eight-amplitude Gaussian. Returns its mean and
        factor in u and whether the cell is usable: both rows and the swap rows kept and every part
        finite."""
        xp = self.xp
        if len(cells) == 0:
            return [xp.zeros((0, 8)), xp.zeros((0, 8, 8)), xp.zeros(0, dtype=bool)]
        slots = picked["slot_index"][cells]
        projections_second, overlaps_second, _, kept_second = buffer_obj.get_fstat_terms(
            second_points, slots, slots)
        products, kept_pairs = self._pair_products(buffer_obj, first_points, second_points, slots)
        projections, matrix = self.pair_system(
            primaries["projections"][cells], primaries["overlaps"][cells], projections_second,
            overlaps_second, products, xp=xp)
        mean, factor, usable = self._amplitude_gaussian(
            projections, matrix, beta[cells], kept_second & kept_pairs)
        return [mean, factor, usable & primaries["usable"][cells]]

    def _pair_products(self, buffer_obj, first_points, second_points, slots):
        """(T_a(first) | T_b(second)) (n, 2, 2) of each pair, T_0 = T+ and T_1 = Tx, from one swap
        call that holds the four template pairs of every cell along the batch axis, and whether all
        four were kept."""
        xp = self.xp
        num_rows = first_points.shape[0]
        plus_first, cross_first = self.filter_rows(first_points)
        plus_second, cross_second = self.filter_rows(second_points)
        # * The pairs (T+, T+), (T+, Tx), (Tx, T+) and (Tx, Tx) in this order, so that a reshape to
        # * (2, 2, n) indexes them by (a, b)
        first = xp.concatenate([plus_first, plus_first, cross_first, cross_first])
        second = xp.concatenate([plus_second, cross_second, plus_second, cross_second])
        index = xp.tile(slots, 4)
        products = buffer_obj.get_pair_products(first, second, index, index)
        values = xp.moveaxis(products.first_second.reshape(2, 2, num_rows), -1, 0)
        kept = xp.all(products.kept.reshape(4, num_rows), axis=0)
        return values, kept

    def _amplitude_gaussian(self, projections, matrix, beta, kept):
        """The tempered amplitude Gaussian (:meth:`amplitude_gaussian`) of each row's system in the
        filter basis, 4 or 8 amplitudes, taken to u: mean, lower Cholesky factor of the precision,
        and whether the row is usable (kept by the buffer, beta positive, the system finite with a
        positive trace, the Gaussian finite)."""
        xp = self.xp
        projections_circular, matrix_circular = self.circular_system(projections, matrix, xp=xp)
        dimension = projections_circular.shape[-1]
        finite = (
            kept & (beta > 0.0) & xp.all(xp.isfinite(projections_circular), axis=1)
            & xp.all(xp.isfinite(matrix_circular), axis=(1, 2))
            & (xp.trace(matrix_circular, axis1=1, axis2=2) > 0.0)
        )
        # ! A row that the buffer did not keep holds zeros, whose precision is singular, and one
        # ! singular matrix makes numpy's batched Cholesky raise (cupy leaves NaN in its row); the
        # ! identity stands in for it, and the row makes no proposal
        identity = xp.eye(dimension)
        matrix_circular = xp.where(finite[:, None, None], matrix_circular, identity[None])
        projections_circular = xp.where(finite[:, None], projections_circular, 0.0)
        mean, factor = self.amplitude_gaussian(
            projections_circular, matrix_circular, xp.where(finite, beta, 1.0), self.RIDGE_FRACTION,
            xp=xp)
        usable = (
            finite & xp.all(xp.isfinite(mean), axis=1)
            & xp.all(xp.diagonal(factor, axis1=1, axis2=2) > 0.0, axis=1)
        )
        return mean, factor, usable

    def _split_proposal(self, proposal, picked, state, beta, primaries, companions, pairs):
        """The amplitudes, the densities and the acceptance terms of the splits: the outcome masks
        of every split and, for each kept companion, the eight amplitudes drawn from the pair's
        Gaussian, each child at a copy drawn uniformly, the densities and the inputs of the
        bookkeeping terms (:meth:`rj_bookkeeping_log_terms`). Writes the
        cells' entries of ``proposal``."""
        xp = self.xp
        splits = xp.flatnonzero(state["split"])
        for name in ("not_finite", "beyond_window", "outside_band", "at_cap", "outside_prior"):
            proposal[name][splits] = companions[name]
        kept = companions["kept"]
        cells = splits[kept]
        if len(cells) == 0:
            return
        mean, factor, usable = pairs
        star_mean, star_factor = primaries["mean"][cells], primaries["factor"][cells]
        num, line = len(cells), xp.arange(len(cells))
        bands, position = picked["band_inds"][cells], state["position"][cells]
        slot, windows = companions["slot"][kept], self._window_mhz[bands]
        parents, periods = state["old_primary"][cells], state["periods"]
        amplitude = list(self.AMPLITUDE_COLUMNS)

        # * The draw U = (u_a, u_b) from the pair's Gaussian: child a keeps the parent's intrinsic
        # * point (the anchor), child b takes the companion's, each at one of its four copies
        circular = self.amplitude_draw(mean, factor, xp.random.randn(num, 8), xp=xp)
        copies = xp.floor(xp.random.rand(num, 2) * self.NUM_COPIES).astype(xp.int64)
        child_a, child_b = parents.copy(), companions["rows"][kept]
        with np.errstate(divide="ignore", invalid="ignore"):
            child_a[:, amplitude] = self.amplitude_columns(circular[:, :4], copies[:, 0], xp=xp)
            child_b[:, amplitude] = self.amplitude_columns(circular[:, 4:], copies[:, 1], xp=xp)
        child_a = self.wrap_periodic(child_a, periods, xp=xp)
        child_b = self.wrap_periodic(child_b, periods, xp=xp)

        # * The densities from the stored points, the functions the reverse merge evaluates:
        # * ln q_split = ln q_c + ln N(U) + V(e_a) + V(e_b) + 2 ln(1/4), and the reverse merge's
        # * ln q_merge = ln N(u*) + V(e*) + ln(1/4) from the parent's Gaussian of the primary's row
        log_companion = self._companion_log_densities(
            bands, parents, primaries["rho_star_squared"][cells], beta[cells],
            primaries["widths"][cells], child_b, companions["log_prior_part"][kept])
        stored = xp.concatenate([self.amplitude_vectors(child_a, xp=xp),
                                 self.amplitude_vectors(child_b, xp=xp)], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_split_density = (
                log_companion + self.amplitude_log_density(stored, mean, factor, xp=xp)
                + self.log_volume(child_a, xp=xp) + self.log_volume(child_b, xp=xp)
                - 2.0 * self.LOG_NUM_COPIES
            )
            log_merge_density = (
                self.amplitude_log_density(self.amplitude_vectors(parents, xp=xp), star_mean,
                                           star_factor, xp=xp)
                + self.log_volume(parents, xp=xp) - self.LOG_NUM_COPIES
            )

        # * The bookkeeping, with the upper state's child a in the primary's row and child b a
        # * member in the dead row's place
        upper_frequencies = state["frequencies"][cells].copy()
        upper_frequencies[line, position] = child_a[:, 1]
        upper_frequencies[line, slot] = child_b[:, 1]
        upper_members = state["is_member"][cells].copy()
        upper_members[line, slot] = True
        partner_log_upper, has_partner_upper = self.partner_log_probabilities(
            child_a[:, 1], upper_frequencies, upper_members, position, 0.5 * windows, windows,
            xp=xp)
        priors = self._log_prior_of(xp.concatenate([child_a, child_b, parents]))
        prior_a, prior_b, prior_parent = priors[:num], priors[num:-num], priors[-num:]
        terms = dict(
            log_prior_ratio=prior_a + prior_b - prior_parent,
            log_band_share=self._log_band_shares[bands],
            num_dead_lower=state["num_dead"][cells],
            # -inf when child b lies beyond the cutoff: the reverse merge does not exist
            log_partner_upper=partner_log_upper[line, slot],
            log_merge_upper=self.direction_log_probabilities(
                has_partner_upper, state["num_dead"][cells] - 1, xp=xp)[1],
            log_split_lower=state["log_split"][cells],
            log_primary_ratio=self._primary_log_ratio(state["num_members"][cells]),
            log_merge_density=log_merge_density, log_split_density=log_split_density,
        )
        for name, values in terms.items():
            proposal[name][cells] = values
        gates = (
            usable & self._inside_band(child_a[:, 1], bands)
            & self._inside_band(child_b[:, 1], bands) & xp.isfinite(prior_parent)
        )
        if self._band_leaf_cap is not None:
            # A split into a band at its cap is forbidden, as a birth is
            gates &= state["num_alive"][cells] < xp.asarray(self._band_leaf_cap)[bands]
        proposal["usable"][cells] = usable
        proposal["not_finite"][cells] = ~usable
        proposal["gates"][cells] = gates
        proposal["second_rows"][cells] = state["cell_rows"][cells, slot]
        proposal["middle"][cells] = child_a
        proposal["last"][cells] = child_b

    def _merge_proposal(self, proposal, picked, state, beta, primaries, merges, partner,
                        partner_points, pairs):
        """The merged amplitudes, the reverse split's densities and the acceptance terms of the
        merges: the merged source at the primary's intrinsic point with its four amplitudes drawn
        from the primary's Gaussian (the primary's row on the pair-free residual), the densities,
        and the inputs of the bookkeeping terms of the reverse split
        (:meth:`rj_bookkeeping_log_terms`). Writes the cells' entries of
        ``proposal``."""
        xp = self.xp
        cells = merges
        if len(cells) == 0:
            return
        mean, factor, usable = pairs
        star_mean, star_factor = primaries["mean"][cells], primaries["factor"][cells]
        num, line = len(cells), xp.arange(len(cells))
        bands, position = picked["band_inds"][cells], state["position"][cells]
        windows = self._window_mhz[bands]
        primary_points, periods = state["old_primary"][cells], state["periods"]
        amplitude = list(self.AMPLITUDE_COLUMNS)

        # * The merged amplitudes: the merged source keeps the primary's
        # * intrinsic point; its amplitudes come from the primary's Gaussian on the pair-free
        # * residual, at one of the four copies
        circular = self.amplitude_draw(star_mean, star_factor, xp.random.randn(num, 4), xp=xp)
        copies = xp.floor(xp.random.rand(num) * self.NUM_COPIES).astype(xp.int64)
        merged = primary_points.copy()
        with np.errstate(divide="ignore", invalid="ignore"):
            merged[:, amplitude] = self.amplitude_columns(circular, copies, xp=xp)
        merged = self.wrap_periodic(merged, periods, xp=xp)

        # * The densities from the stored points: this draw's ln q_merge, and the reverse split's
        # * ln q_split at the current pair, its companion density at the
        # * partner with the active set around f1 and the local width from rho*^2 of the primary's
        # * row
        log_companion = self._companion_log_densities(
            bands, primary_points, primaries["rho_star_squared"][cells], beta[cells],
            primaries["widths"][cells], partner_points,
            self._prior_part_log_density(partner_points, primary_points, windows))
        stored = xp.concatenate(
            [self.amplitude_vectors(primary_points, xp=xp),
             self.amplitude_vectors(partner_points, xp=xp)], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_merge_density = (
                self.amplitude_log_density(self.amplitude_vectors(merged, xp=xp), star_mean,
                                           star_factor, xp=xp)
                + self.log_volume(merged, xp=xp) - self.LOG_NUM_COPIES
            )
            log_split_density = (
                log_companion + self.amplitude_log_density(stored, mean, factor, xp=xp)
                + self.log_volume(primary_points, xp=xp) + self.log_volume(partner_points, xp=xp)
                - 2.0 * self.LOG_NUM_COPIES
            )

        # * The bookkeeping of the reverse split, from the lower state: the merged source in the
        # * primary's row, the partner's row dead
        lower_frequencies = state["frequencies"][cells].copy()
        lower_frequencies[line, position] = merged[:, 1]
        lower_members = state["is_member"][cells].copy()
        lower_members[line, partner] = False
        has_partner_merged = self.partner_log_probabilities(
            merged[:, 1], lower_frequencies, lower_members, position, 0.5 * windows, windows,
            xp=xp)[1]
        priors = self._log_prior_of(xp.concatenate([primary_points, partner_points, merged]))
        prior_a, prior_b, prior_merged = priors[:num], priors[num:-num], priors[-num:]
        terms = dict(
            log_prior_ratio=prior_a + prior_b - prior_merged,
            log_band_share=self._log_band_shares[bands],
            num_dead_lower=state["num_dead"][cells] + 1,
            log_partner_upper=state["partner_log_lower"][cells, partner],
            log_merge_upper=state["log_merge"][cells],
            log_split_lower=self.direction_log_probabilities(
                has_partner_merged, state["num_dead"][cells] + 1, xp=xp)[0],
            log_primary_ratio=self._primary_log_ratio(state["num_members"][cells] - 1),
            log_merge_density=log_merge_density, log_split_density=log_split_density,
        )
        for name, values in terms.items():
            proposal[name][cells] = values
        proposal["usable"][cells] = usable
        proposal["not_finite"][cells] = ~usable
        proposal["gates"][cells] = (
            usable & self._inside_band(merged[:, 1], bands) & xp.isfinite(prior_a)
            & xp.isfinite(prior_b)
        )
        proposal["second_rows"][cells] = state["cell_rows"][cells, partner]
        proposal["middle"][cells] = partner_points
        proposal["last"][cells] = merged

    def _log_prior_of(self, points):
        """The run prior's ln density of sampling rows, on the move's array module."""
        return self.xp.asarray(self.gpu_priors["gb"].logpdf(points))

    def _outcome_masks(self, proposal, accepted):
        """The cells of each counter of COUNTER_NAMES in its order: the mixin's four, then the cells
        without a proposal, each under the first rule it failed, then the proposed splits by the
        part their companion came from."""
        proposed_split = proposal["proposed"] & proposal["split"]
        return super()._outcome_masks(proposal, accepted) + [
            proposal["no_primary"], proposal["no_direction"], proposal["beyond_window"],
            proposal["outside_band"], proposal["at_cap"], proposal["outside_prior"],
            proposal["not_finite"],
        ] + [proposed_split & (proposal["companion_part"] == part)
             for part in (self.PART_SEARCH, self.PART_LOCAL, self.PART_PRIOR)]

    # ==============================================================================================
    # Math of the split and the merge, with the array module as an argument, so that it runs on
    # numpy arrays as well; the components of the companion may come one set per row, as the move
    # holds them per band
    # ==============================================================================================

    # The circular amplitudes u of each point: the mixin's amplitude_vectors under the name of u
    circular_amplitudes = staticmethod(GBSplitMergeCellsMixin.amplitude_vectors)

    @staticmethod
    def log_sum_exp(values, axis=-1, xp=np):
        """ln of the sum of exp(values) along ``axis``, on numpy or cupy, by the algorithm of
        scipy.special.logsumexp (scipy 1.18) for real input without weights, so that numpy gives
        scipy's values to the last bit.

        The largest term is taken out and counted, the others are summed relative to it and added
        through log1p; a result that is not finite (every term -inf, or an inf or a NaN among them)
        is the direct ln of the sum, as in scipy.
        """
        values = xp.asarray(values, dtype=xp.float64)
        if values.shape[axis] == 0:
            shape = list(values.shape)
            del shape[axis]
            return xp.full(tuple(shape), -xp.inf)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            direct = xp.log(xp.sum(xp.exp(values), axis=axis, keepdims=True))
            largest = xp.max(values, axis=axis, keepdims=True)
            at_largest = values == largest
            count = xp.sum(at_largest.astype(values.dtype), axis=axis, keepdims=True)
            rest = xp.sum(xp.exp(xp.where(at_largest, -xp.inf, values) - largest), axis=axis,
                          keepdims=True)
            rest = xp.where(rest == 0, rest, rest / count)
            result = xp.log1p(rest) + xp.log(count) + largest
            result = xp.where(xp.isfinite(result), result, direct)
        return xp.squeeze(result, axis=axis)

    @classmethod
    def overlap_matrices(cls, overlaps, xp=np):
        """The 4 by 4 matrices (n, 4, 4) of the kernels' upper triangles (n, 10), as
        GBFStatRJMove.fstat_amplitudes builds them."""
        matrices = xp.zeros(overlaps.shape[:-1] + (4, 4))
        matrices[..., xp.asarray(cls.TRIU[0]), xp.asarray(cls.TRIU[1])] = overlaps
        matrices = matrices + xp.swapaxes(matrices, -1, -2)
        # the symmetrisation counted the diagonal twice
        diagonal = xp.arange(4)
        matrices[..., diagonal, diagonal] *= 0.5
        return matrices

    @classmethod
    def cross_block(cls, products, xp=np):
        """Re(A_i(source 1) | A_j(source 2)) (n, 4, 4) of the four filters, from the swap rows'
        complex products (n, 2, 2), products[:, a, b] = (T_a(source 1) | T_b(source 2)) with
        T_0 = T+ and T_1 = Tx.

        The kernels' inner product is conjugate-linear in its first argument,
        (c x | d y) = conj(c) d (x|y).
        """
        coefficients = xp.asarray(
            np.conj(cls.FILTER_COEFFICIENTS)[:, None] * cls.FILTER_COEFFICIENTS[None, :])
        templates = cls.FILTER_TEMPLATES
        rows, columns = xp.asarray(templates[:, None]), xp.asarray(templates[None, :])
        return xp.real(coefficients * products[..., rows, columns])

    @classmethod
    def pair_system(cls, projections_first, overlaps_first, projections_second, overlaps_second,
                    products, xp=np):
        """The eight-amplitude system of a pair in the filter basis: the projections (n, 8) and the
        matrix (n, 8, 8), from the two F-statistic rows (projections (n, 4), upper triangles
        (n, 10)) and the four swap products (n, 2, 2)."""
        num_rows = projections_first.shape[0]
        block = cls.cross_block(products, xp=xp)
        matrix = xp.zeros((num_rows, 8, 8))
        matrix[:, :4, :4] = cls.overlap_matrices(overlaps_first, xp=xp)
        matrix[:, 4:, 4:] = cls.overlap_matrices(overlaps_second, xp=xp)
        matrix[:, :4, 4:] = block
        matrix[:, 4:, :4] = xp.swapaxes(block, -1, -2)
        return xp.concatenate([projections_first, projections_second], axis=-1), matrix

    @classmethod
    def circular_system(cls, projections, matrix, xp=np):
        """The system in the circular amplitudes, N_u = L^T N and M_u = L^T M L with
        L = FILTER_FROM_CIRCULAR per source, for one source (4 amplitudes) or a pair (8)."""
        num_sources = projections.shape[-1] // 4
        transform = xp.kron(xp.eye(num_sources), xp.asarray(cls.FILTER_FROM_CIRCULAR))
        return projections @ transform, transform.T[None] @ matrix @ transform[None]

    @staticmethod
    def amplitude_gaussian(projections_circular, matrix_circular, beta, ridge_fraction, xp=np):
        """The tempered amplitude Gaussian of a system in the circular amplitudes.

        Precision beta M_u + epsilon I, epsilon = ``ridge_fraction`` times the mean diagonal of
        beta M_u, so that the ridge scales with the source's loudness and with beta;
        mean = precision^-1 beta N_u. Returns the mean (n, d) and the lower Cholesky factor R
        (n, d, d) of the precision, R R^T = precision. A row whose precision is not positive definite
        gets NaN in both, and the move makes no proposal there.
        """
        dimension = projections_circular.shape[-1]
        tempered = beta[:, None, None] * matrix_circular
        ridge = ridge_fraction * xp.trace(tempered, axis1=-2, axis2=-1) / dimension
        precision = tempered + ridge[:, None, None] * xp.eye(dimension)
        right_side = (beta[:, None] * projections_circular)[..., None]
        try:
            factor = xp.linalg.cholesky(precision)
            mean = xp.linalg.solve(precision, right_side)[..., 0]
        except np.linalg.LinAlgError:
            # ! numpy raises for the whole batch when one row is not positive definite, where cupy leaves NaN in
            # ! that row: the rows then one at a time, NaN where one fails, as on the GPU.
            factor = xp.full(precision.shape, xp.nan)
            mean = xp.full(projections_circular.shape, xp.nan)
            for row in range(precision.shape[0]):
                try:
                    factor[row] = xp.linalg.cholesky(precision[row])
                    mean[row] = xp.linalg.solve(precision[row], right_side[row])[:, 0]
                except np.linalg.LinAlgError:
                    factor[row] = xp.nan
        return mean, factor

    @staticmethod
    def amplitude_draw(mean, factor, standard_normals, xp=np):
        """u = mean + R^-T z, whose covariance is (R R^T)^-1."""
        solved = xp.linalg.solve(xp.swapaxes(factor, -1, -2), standard_normals[..., None])
        return mean + solved[..., 0]

    @classmethod
    def amplitude_log_density(cls, circular, mean, factor, xp=np):
        """ln N(u; mean, (R R^T)^-1)."""
        dimension = circular.shape[-1]
        # R^T (u - mean), whose squared norm is the quadratic form of the precision
        whitened = xp.einsum("nji,nj->ni", factor, circular - mean)
        log_det_factor = xp.sum(xp.log(xp.diagonal(factor, axis1=-2, axis2=-1)), axis=-1)
        return (-0.5 * dimension * cls.LOG_TWO_PI + log_det_factor
                - 0.5 * xp.sum(whitened ** 2, axis=-1))

    @classmethod
    def regularised_covariance(cls, information, prior_widths, beta, xp=np):
        """(beta F + P)^-1 (n, d, d) with P = diag(12 / w^2), the covariance whose factor
        production's fisher_proposal_factor returns; solved in correlation form, as there."""
        identity = xp.eye(information.shape[-1])
        precision = (beta[:, None, None] * information
                     + (cls.PRIOR_PRECISION_FACTOR / prior_widths ** 2)[:, :, None] * identity)
        scale = xp.sqrt(xp.diagonal(precision, axis1=-2, axis2=-1))
        correlation = precision / scale[:, :, None] / scale[:, None, :]
        return xp.linalg.inv(correlation) / scale[:, :, None] / scale[:, None, :]

    @classmethod
    def intrinsic_block(cls, covariance, xp=np):
        """The intrinsic block (n, 4, 4) of an 8 by 8 covariance, in INTRINSIC_ORDER."""
        order = xp.asarray(cls.INTRINSIC_ORDER)
        return covariance[:, order[:, None], order[None, :]]

    @classmethod
    def wrapped_factor(cls, covariance, xp=np):
        """The lower Cholesky factor of ``covariance`` (n, d, d) whose last diagonal entry, the
        conditional standard deviation of right ascension given the other coordinates, is capped at
        RA_STD_CAP."""
        factor = xp.linalg.cholesky(covariance)
        factor[:, -1, -1] = xp.minimum(factor[:, -1, -1], cls.RA_STD_CAP)
        return factor

    @classmethod
    def wrapped_draw(cls, mean, factor, standard_normals, xp=np):
        """mean + factor z, the last coordinate (right ascension) wrapped into [0, 2 pi)."""
        values = mean + xp.einsum("nij,nj->ni", factor, standard_normals)
        values[:, -1] = xp.mod(values[:, -1], cls.TWO_PI)
        return values

    @classmethod
    def wrapped_log_density(cls, values, mean, factor, xp=np):
        """ln of the density of wrapped_draw: the Gaussian of the first d - 1 coordinates times the
        wrapped normal of the last one given them, summed over 2 NUM_IMAGES_PER_SIDE + 1 images
        around the conditional mean."""
        leading = values.shape[-1] - 1
        leading_factor = factor[:, :leading, :leading]
        offsets = (values[:, :leading] - mean[:, :leading])[..., None]
        whitened = xp.linalg.solve(leading_factor, offsets)[..., 0]
        conditional_mean = mean[:, -1] + xp.einsum("ni,ni->n", factor[:, -1, :leading], whitened)
        deviation = xp.mod(values[:, -1] - conditional_mean + np.pi, cls.TWO_PI) - np.pi
        shifts = cls.TWO_PI * xp.arange(-cls.NUM_IMAGES_PER_SIDE, cls.NUM_IMAGES_PER_SIDE + 1)
        deviation_std = factor[:, -1, -1]
        log_images = (-0.5 * ((deviation[:, None] + shifts[None, :]) / deviation_std[:, None]) ** 2
                      - xp.log(deviation_std)[:, None] - 0.5 * cls.LOG_TWO_PI)
        log_leading = (-0.5 * xp.sum(whitened ** 2, axis=-1)
                       - xp.sum(xp.log(xp.diagonal(leading_factor, axis1=-2, axis2=-1)), axis=-1)
                       - 0.5 * leading * cls.LOG_TWO_PI)
        return log_leading + cls.log_sum_exp(log_images, axis=-1, xp=xp)

    @staticmethod
    def chirp_metric(observation_seconds, midpoint_fraction, xp=np):
        """The (f0, fdot) block (..., 2, 2) of the metric per unit squared SNR, in Hz and Hz/s.

        f0 and fdot are values at the epoch t_ref, the phase constant is projected out;
        ``midpoint_fraction`` is the time from t_ref to the data's midpoint over the span
        ``observation_seconds``. Its inverse is [[180 mu^2 + 3, -180 mu / T], [-180 mu / T,
        180 / T^2]] / (pi^2 T^2), mu the midpoint fraction and T the span.
        """
        span, midpoint = xp.broadcast_arrays(xp.asarray(observation_seconds, dtype=xp.float64),
                                             xp.asarray(midpoint_fraction, dtype=xp.float64))
        scale = np.pi ** 2 * span ** 2
        metric = xp.empty(span.shape + (2, 2))
        metric[..., 0, 0] = scale / 3.0
        metric[..., 0, 1] = scale * midpoint * span / 3.0
        metric[..., 1, 0] = metric[..., 0, 1]
        metric[..., 1, 1] = scale * (midpoint ** 2 / 3.0 + 1.0 / 180.0) * span ** 2
        return metric

    @staticmethod
    def ecliptic_pole_tangent(right_ascension, sin_dec, obliquity, xp=np):
        """z (..., 2): the components of the unit vector toward the orbit's pole along the tangent
        vectors of increasing declination and increasing right ascension at the source.

        The pole lies at right ascension 3 pi / 2 and declination pi / 2 - obliquity, so
        z_dec = sin dec sin ra sin eps + cos dec cos eps and z_ra = -cos ra sin eps. At obliquity 0
        it is the coordinates' pole and z = (cos dec, 0).
        """
        cos_dec = xp.sqrt(1.0 - sin_dec ** 2)
        sin_obliquity, cos_obliquity = np.sin(obliquity), np.cos(obliquity)
        z_dec = sin_dec * xp.sin(right_ascension) * sin_obliquity + cos_dec * cos_obliquity
        z_ra = -xp.cos(right_ascension) * sin_obliquity
        return xp.stack(xp.broadcast_arrays(z_dec, z_ra), axis=-1)

    @classmethod
    def sky_metric(cls, frequency_hz, sin_dec, light_time_seconds, antenna_floor,
                   right_ascension=None, obliquity=0.0, xp=np):
        """The sky block (n, 2, 2) of the metric per unit squared SNR in the sampling columns
        (sin dec, ra).

        In the orthonormal tangent basis at the source the orbital Doppler phase gives
        (2 pi f R)^2 / 2 (I - z z^T), z the tangent components of the orbit's pole
        (ecliptic_pole_tangent), and the antenna floor adds on both directions; the map to
        (sin dec, ra) scales the declination direction by 1 / cos dec and the right ascension
        direction by cos dec, which leaves the cross term as it is. With obliquity 0 (the default,
        an orbit in the coordinates' equator) the pole is the coordinates' pole and the block is
        diagonal;
        right_ascension is then not needed. The move's ICRS frame takes OBLIQUITY_ICRS_RAD.
        """
        doppler = 0.5 * (cls.TWO_PI * frequency_hz * light_time_seconds) ** 2
        sin_dec = xp.asarray(sin_dec, dtype=xp.float64)
        cos_squared = 1.0 - sin_dec ** 2
        if right_ascension is None:
            if np.any(np.asarray(obliquity) != 0.0):
                raise ValueError("right_ascension is needed when the obliquity is not zero")
            right_ascension = xp.zeros_like(sin_dec)
        pole = cls.ecliptic_pole_tangent(
            xp.asarray(right_ascension, dtype=xp.float64), sin_dec, obliquity, xp=xp)
        metric = xp.zeros(sin_dec.shape + (2, 2))
        metric[..., 0, 0] = (doppler * (1.0 - pole[..., 0] ** 2) + antenna_floor) / cos_squared
        metric[..., 1, 1] = (doppler * (1.0 - pole[..., 1] ** 2) + antenna_floor) * cos_squared
        metric[..., 0, 1] = -doppler * pole[..., 0] * pole[..., 1]
        metric[..., 1, 0] = metric[..., 0, 1]
        return metric

    @classmethod
    def intrinsic_metric(cls, intrinsic, observation_seconds, midpoint_fraction, light_time_seconds,
                         antenna_floor, obliquity=0.0, xp=np):
        """g (n, 4, 4) in INTRINSIC_ORDER and the sampling units at intrinsic points (n, 4) in
        INTRINSIC_ORDER: the chirp block scaled to f0 in mHz, the sky block (its pole set by
        ``obliquity``), no cross terms between them."""
        conversion = xp.asarray([cls.HZ_PER_MHZ, 1.0])
        metric = xp.zeros((intrinsic.shape[0], 4, 4))
        metric[:, :2, :2] = (conversion[:, None]
                             * cls.chirp_metric(observation_seconds, midpoint_fraction, xp=xp)
                             * conversion)
        metric[:, 2:, 2:] = cls.sky_metric(
            cls.HZ_PER_MHZ * intrinsic[:, 0], intrinsic[:, 2], light_time_seconds, antenna_floor,
            right_ascension=intrinsic[:, 3], obliquity=obliquity, xp=xp)
        return metric

    @classmethod
    def local_covariance(cls, intrinsic, rho_eff_squared, prior_widths, observation_seconds,
                         midpoint_fraction, light_time_seconds, antenna_floor, obliquity=0.0,
                         xp=np):
        """(rho_eff^2 g + P)^-1 (n, 4, 4) of the local part at intrinsic points (n, 4), P from
        ``prior_widths`` (n, 4), both in INTRINSIC_ORDER; through regularised_covariance at beta 1,
        so that production's inverse is reused."""
        # ! the default obliquity 0 is an orbit in the coordinates' equator; the move passes
        # ! OBLIQUITY_ICRS_RAD for production's ICRS frame
        information = rho_eff_squared[:, None, None] * cls.intrinsic_metric(
            intrinsic, observation_seconds, midpoint_fraction, light_time_seconds, antenna_floor,
            obliquity=obliquity, xp=xp)
        return cls.regularised_covariance(information, prior_widths, xp.ones(intrinsic.shape[0]),
                                          xp=xp)

    @classmethod
    def record_in_sampling_columns(cls, record, band, xp=np):
        """The intrinsic marginals of one band of a record in production's stored format.

        The record holds per band the weights, means and covariances in the band's unit box,
        y = 2 (x - min) / (max - min) - 1. Returns the weights (c,), the means (c, 4), the
        covariances (c, 4, 4) on the record columns INTRINSIC_ORDER mapped back to the sampling
        units (mean min + (y + 1) (max - min) / 2, covariance D S D with D = (max - min) / 2), and
        their wrapped factors (c, 4, 4); c = gmm_counts[band].
        """
        if str(record["gmm_layout"]) != cls.RECORD_LAYOUT:
            raise ValueError(
                f"record layout {record['gmm_layout']!r}, expected {cls.RECORD_LAYOUT!r}")
        count = int(record["gmm_counts"][band])
        order = xp.asarray(cls.INTRINSIC_ORDER)
        weights = xp.asarray(record["gmm_weights"][band, :count], dtype=xp.float64)
        unit_means = xp.asarray(record["gmm_means"][band, :count], dtype=xp.float64)[:, order]
        unit_covariances = xp.asarray(record["gmm_covs"][band, :count], dtype=xp.float64)[
            :, order[:, None], order[None, :]]
        lower = xp.asarray(record["gmm_mins"][band], dtype=xp.float64)[order]
        half_width = 0.5 * (xp.asarray(record["gmm_maxs"][band], dtype=xp.float64)[order] - lower)
        means = lower + (unit_means + 1.0) * half_width
        covariances = half_width[:, None] * unit_covariances * half_width[None, :]
        factors = cls.wrapped_factor(covariances, xp=xp) if count else xp.zeros((0, 4, 4))
        return weights, means, covariances, factors

    @classmethod
    def active_components(cls, anchor_frequency, component_frequencies, log_weights, window, xp=np):
        """The components' log weights (n, c) renormalised over those with |f_j - f1| <= ``window``,
        -inf elsewhere, and whether a row has an active component (n,).

        The components are shared by the rows, ``component_frequencies`` and ``log_weights`` (c,),
        or one set per row (n, c), as the move holds them per band; ``window`` is a scalar or one
        value per row.
        """
        component_frequencies = xp.asarray(component_frequencies)
        log_weights = xp.asarray(log_weights)
        if component_frequencies.ndim == 1:
            component_frequencies = component_frequencies[None, :]
        if log_weights.ndim == 1:
            log_weights = log_weights[None, :]
        window = xp.asarray(window)
        if window.ndim == 1:
            window = window[:, None]
        active = xp.abs(component_frequencies - anchor_frequency[:, None]) <= window
        has_active = xp.any(active, axis=1)
        masked = xp.where(active, log_weights, -xp.inf)
        if masked.shape[1] == 0:
            return masked, has_active
        with np.errstate(divide="ignore", invalid="ignore"):
            log_norm = xp.where(has_active, cls.log_sum_exp(masked, axis=1, xp=xp), 0.0)
        return xp.where(active, masked - log_norm[:, None], -xp.inf), has_active

    @staticmethod
    def companion_weights(has_active, weights, xp=np):
        """The log weights (n, 3) of the search, local and prior parts from ``weights``
        (w_s, w_l, w_p); a row without an active component gives w_s to the other two in proportion
        to their weights."""
        weight_search, weight_local, weight_prior = weights
        # ! weights with w_l + w_p = 0 (a check of the search part alone) leave the second row NaN;
        # ! it must not be used
        with np.errstate(divide="ignore", invalid="ignore"):
            active_row = np.log([weight_search, weight_local, weight_prior])
            inactive_row = (np.log([0.0, weight_local, weight_prior])
                            - np.log(weight_local + weight_prior))
        return xp.where(xp.asarray(has_active)[:, None], xp.asarray(active_row)[None, :],
                        xp.asarray(inactive_row)[None, :])

    @staticmethod
    def drawn_components(component_log_weights, uniform_component, xp=np):
        """The component (n,) that each row draws from its log weights (n, c), c at least 1, with
        its uniform number (n,): the first whose cumulative weight exceeds the uniform number
        times the row's total weight."""
        component_cumulative = xp.cumsum(xp.exp(component_log_weights), axis=1)
        drawn = xp.sum(
            component_cumulative <= uniform_component[:, None] * component_cumulative[:, -1:],
            axis=1)
        return xp.minimum(drawn, component_log_weights.shape[1] - 1)

    @classmethod
    def companion_draw(cls, anchor, local_factor, component_means, component_factors,
                       component_log_weights, has_active, weights, window, band_limits,
                       prior_rest_draw, uniform_part, uniform_component, standard_normals,
                       uniforms_prior, xp=np):
        """The companion's intrinsic point (n, 4) in INTRINSIC_ORDER from the three-part mixture.

        ``anchor`` (n, 4) and ``local_factor`` (n, 4, 4) give the local part; ``component_means``
        (c, 4) or one set per row (n, c, 4), ``component_factors`` (c, 4, 4) or (n, c, 4, 4) and
        ``component_log_weights`` (n, c) of active_components the search part; the prior part
        draws f2 = f1 + (2 u - 1) W and (fdot, sin dec, ra) from ``prior_rest_draw(f2, uniforms)``.
        ``window`` and the two ``band_limits`` are scalars or one value per row. Returns the point,
        the part drawn (n,), the component (n,) or -1, and ``rejected`` (n,): |f2 - f1| > W or f2
        outside [band low, band high).
        """
        num_rows, num_components = anchor.shape[0], component_means.shape[-2]
        window = xp.broadcast_to(xp.asarray(window, dtype=xp.float64), (num_rows,))
        # A part counts as passed when the uniform reaches its cumulative weight, so a zero weight
        # is never drawn
        part_log_weights = cls.companion_weights(has_active, weights, xp=xp)
        part_cumulative = xp.cumsum(xp.exp(part_log_weights), axis=1)
        part = xp.minimum(xp.sum(part_cumulative <= uniform_part[:, None], axis=1), cls.PART_PRIOR)
        values = cls.wrapped_draw(anchor, local_factor, standard_normals, xp=xp)
        component = xp.full(num_rows, -1)
        if num_components:
            means = xp.broadcast_to(component_means, (num_rows,) + component_means.shape[-2:])
            factors = xp.broadcast_to(component_factors, (num_rows,) + component_factors.shape[-3:])
            drawn = cls.drawn_components(component_log_weights, uniform_component, xp=xp)
            from_search = part == cls.PART_SEARCH
            rows = xp.flatnonzero(from_search)
            values[rows] = cls.wrapped_draw(
                means[rows, drawn[rows]], factors[rows, drawn[rows]], standard_normals[rows], xp=xp)
            component = xp.where(from_search, drawn, -1)
        # ! Integer rows, not a boolean mask: cupy's ix_ does not turn a mask into row numbers as
        # ! numpy's does, and a mask next to another index is read differently by the two
        rows_prior = xp.flatnonzero(part == cls.PART_PRIOR)
        frequency = (anchor[rows_prior, 0]
                     + (2.0 * uniforms_prior[rows_prior, 0] - 1.0) * window[rows_prior])
        values[rows_prior, 0] = frequency
        values[xp.ix_(rows_prior, xp.asarray(cls.REST_IN_INTRINSIC))] = prior_rest_draw(
            frequency, uniforms_prior[rows_prior, 1:])
        offset = xp.abs(values[:, 0] - anchor[:, 0])
        rejected = ((offset > window) | (values[:, 0] < band_limits[0])
                    | (values[:, 0] >= band_limits[1]))
        return values, part, component, rejected

    @classmethod
    def companion_log_density(cls, companion, anchor, local_factor, component_means,
                              component_factors, component_log_weights, log_prior_part, has_active,
                              weights, xp=np):
        """ln q_c (n,) of companions (n, 4) in INTRINSIC_ORDER: the log-sum of the search part (the
        active components' wrapped Gaussians), the local wrapped Gaussian at the anchor and
        ``log_prior_part`` (n,), ln pi(fdot2 | f2) + ln pi(sin dec2) + ln pi(ra2) - ln(2 W), with
        the weights of companion_weights; untruncated. The components are shared, (c, 4) and
        (c, 4, 4), or one set per row, (n, c, 4) and (n, c, 4, 4). The search part scores all pairs
        of row and component in one call of wrapped_log_density."""
        num_rows, num_components = companion.shape[0], component_means.shape[-2]
        log_search = xp.full(num_rows, -xp.inf)
        if num_components:
            means = xp.broadcast_to(component_means, (num_rows,) + component_means.shape[-2:])
            factors = xp.broadcast_to(component_factors, (num_rows,) + component_factors.shape[-3:])
            # * One call over the pairs, in the row-major order of the (rows, components) stack: a
            # * call costs about 1.2 ms of small kernels whatever its rows, and one per component
            # * was a fifth of the step
            repeated = xp.broadcast_to(
                companion[:, None, :], (num_rows, num_components, companion.shape[-1]))
            log_components = cls.wrapped_log_density(
                repeated.reshape(-1, companion.shape[-1]), means.reshape(-1, means.shape[-1]),
                factors.reshape((-1,) + factors.shape[-2:]), xp=xp,
            ).reshape(num_rows, num_components)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_search = cls.log_sum_exp(component_log_weights + log_components, axis=1, xp=xp)
        log_local = cls.wrapped_log_density(companion, anchor, local_factor, xp=xp)
        part_log_weights = cls.companion_weights(has_active, weights, xp=xp)
        log_parts = xp.stack([log_search, log_local, log_prior_part], axis=1) + part_log_weights
        return cls.log_sum_exp(log_parts, axis=1, xp=xp)

    @classmethod
    def filter_rows(cls, rows):
        """The sampling rows of the templates T+ and Tx at each row's intrinsic point: A = 2,
        cos iota = 0, phi0 = 0 and psi = 0 (T+) or pi / 4 (Tx)."""
        plus = rows.copy()
        plus[:, cls.COL_LN_AMP] = cls.FILTER_LOG_AMPLITUDE
        plus[:, cls.COL_PHI0] = 0.0
        plus[:, cls.COL_COS_IOTA] = 0.0
        plus[:, cls.COL_PSI] = 0.0
        cross = plus.copy()
        cross[:, cls.COL_PSI] = cls.FILTER_CROSS_PSI
        return plus, cross

    @staticmethod
    def split_log_acceptance(*, beta, delta_log_likelihood, log_prior_ratio, bookkeeping,
                             log_merge_density, log_split_density):
        """ln alpha of a split, assembled in one place for unit tests: beta Delta ln L
        + ln pi(a) + ln pi(b) - ln pi(parent) + the bookkeeping (without the prior ratio)
        + ln q_merge(parent | children) - ln q_split(children | parent). A merge takes minus the
        terms of its reverse split."""
        return (beta * delta_log_likelihood + log_prior_ratio + bookkeeping + log_merge_density
                - log_split_density)

    @classmethod
    def split_log_acceptance_terms(cls, *, log_prior_ratio, num_alive_walker, num_slots,
                                   log_band_share, num_dead_lower, log_partner_upper,
                                   log_merge_upper, log_split_lower, log_merge_density,
                                   log_split_density, xp=np):
        """ln alpha of a split without the beta Delta ln L term: the mixin's prior ratio and
        bookkeeping, plus ln q_merge - ln q_split. A merge
        takes minus the terms of its reverse split, with the counts of its lower state."""
        bookkeeping = cls.rj_bookkeeping_log_terms(
            log_prior_ratio=log_prior_ratio, num_alive_walker=num_alive_walker, num_slots=num_slots,
            log_band_share=log_band_share, num_dead_lower=num_dead_lower,
            log_partner_upper=log_partner_upper, log_merge_upper=log_merge_upper,
            log_split_lower=log_split_lower, xp=xp)
        return bookkeeping + log_merge_density - log_split_density


class GBSpecialRJSearchMove(GBSpecialBase): #? only needed for mutli GPU usage
    """Reversible-jump GB search move that delegates work to extra GPU/MPI ranks.

    # TODO/DOCS: full multi-GPU coordination protocol with the worker
    function :func:`gb_search_func` — used when sufficient ranks are
    available so the bulk search runs concurrently with PE.
    """
    def get_rank_function(self):
        return gb_search_func

    def setup(self, model, branches):
        self.interact_with_search()
        super(GBSpecialRJSearchMove, self).setup(branches) # should be serial move?

    def interact_with_search(self):
        search_rank = self.ranks[0]

        search_ch = self.comm.irecv(source=search_rank)
        if search_ch.get_status():
            search_req = search_ch.wait()

            if "receive" in search_req and search_req["receive"]:
                search_dict = self.comm.recv(source=search_rank)
                self.rj_proposal_distribution["gb"] = make_gmm(self.gb, search_dict["search"])

            if "send" in search_req and search_req["send"]:
                # DEPRECATED (2026-07 rework): this legacy MPI hand-off read
                # from a stored ``self.mgh`` with a two-shard layout and a
                # ``lisasens_shaped`` attribute that no longer exist. When
                # the multi-GPU search path is revived, read the residual /
                # psd from the model ACA at propose time instead.
                raise NotImplementedError(
                    "GBSpecialRJSearchMove residual hand-off needs re-wiring "
                    "to the model's AnalysisContainerArray (legacy self.mgh "
                    "path removed in the 2026-07 rework)."
                )

        else:
            search_ch.cancel()

        # TODO print("CHECK INSIDE PROP")


from lisatools.globalfit.gathergalaxy import gather_gb_samples
from lisatools.globalfit.hdfbackend import GBHDFBackend, GFHDFBackend, MBHHDFBackend
from lisatools.globalfit.state import GBState


class GBSpecialRJRefitMove(GBSpecialBase):
    """Reversible-jump GB move that uses GMM-refitted proposals.

    Loads per-leaf GMM proposals (refit by :func:`gb_refit_func`) and uses
    them as the RJ proposal distribution. This is typically alternated
    with :class:`GBSpecialRJPriorMove` to sharpen accepted GB candidates.
    """
    def __init__(self, *args, fp=None, **kwargs):
        assert fp is not None and isinstance(fp, str)
        assert os.path.exists(fp)
        self.fp = fp
        GBSpecialBase.__init__(self, *args, **kwargs)

    def setup(self, model, branches):
        samples_keep = self.search_kwargs["refit_start_iteration"]
        nwalkers = self.search_kwargs["nwalkers"]
        num_compare_samples = 1
        # FOR FAST TESTING/DEBUGGING
        # import pickle
        # with open("gmm_tmp.pickle", "rb") as fp:
        #     full_gmm = pickle.load(fp)

        # rj_dist = ProbDistContainer(
        #     {
        #         ("A", "f0", "fdot", "cos_iota", "alpha", "sin_delta"): full_gmm,
        #         "phi0": uniform_dist(0.0, 2 * np.pi),
        #         "psi": uniform_dist(0.0, np.pi),
        #     },
        #     use_cupy=True,
        # )
        # rj_dist.key_order = ["A", "f0", "fdot", "phi0", "cos_iota", "psi", "alpha", "sin_delta"]
        # self.rj_proposal_distribution = {"gb": rj_dist}
        # return
        # run paraensemble MCMC.

        max_logl_walker = np.argmax(model.analysis_container_arr.likelihood()).item()
        self.gb.d_d = 0.0  # model.analysis_container_arr.inner_product()[max_logl_walker]
        reader = GFHDFBackend(
            self.fp, sub_state_bases={"gb": GBState}, sub_backend={"gb": GBHDFBackend}
        )

        st = time.perf_counter()
        sens_mat = model.analysis_container_arr[max_logl_walker].sens_mat
        if reader.iteration < 2 * samples_keep:
            logger.info("Not enough samples to perform refitting, reverting to priors.")
            self.rj_proposal_distribution = {"gb": self.priors if not self.backend.uses_cuda else self.gpu_priors}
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
                "gb": self.priors if not self.backend.uses_cuda else self.gpu_priors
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
                "gb": self.priors if not self.backend.uses_cuda else self.gpu_priors
            }
            return

        cp.cuda.runtime.setDevice(gpu)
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
                self.xp.asarray(samples_here),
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
        rj_dist = ProbDistContainer(
            {
                ("A", "f0", "fdot", "cos_iota", "alpha", "sin_delta"): full_gmm,
                "phi0": uniform_dist(0.0, 2 * np.pi),
                # * the prior's psi range: on [0, pi) the move can neither propose nor remove a source in [pi, 2 pi)
                "psi": uniform_dist(0.0, 2 * np.pi),
            },
            use_cupy=True,
        )
        rj_dist.key_order = ["A", "f0", "fdot", "phi0", "cos_iota", "psi", "alpha", "sin_delta"]
        # if self.ranks_needed == 0:
        #     gmms = [GMMFit(samples_2[i].get().reshape(-1, 8)) for i in range(samples_2.shape[0])[:10]]
        #     gmm_info = gather_gmms(gmms)

        # else:
        #     if self.comm_info is None:
        #         # this only happens the first time through
        #         self.comm_info = self.comm.recv(tag=232342)

        #     gmm_info = fit_gmm(samples_2.get(), self.comm, self.comm_info)

        # full_gmm = FullGaussianMixtureModel(*gmm_info, use_cupy=self.use_gpu)
        # breakpoint()

        # gen_samp = self.xp.asarray(rj_dist.rvs(1000))
        # gen_ll, gen_opt_snr = para_log_like(gen_samp, *ll_args, fstat=False, return_snr=True)
        # print(gen_ll, self.gb.d_h / gen_opt_snr, gen_opt_snr)
        # breakpoint()

        self.rj_proposal_distribution = {"gb": rj_dist}


def get_param_limits(array): # can be used for debugging of coordinate values
    """Return per-column min/max of ``array`` (debug helper for GB coordinates)."""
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
        print(f"For parameter {param_label}, the minimun value is {min_array_i}, the maximum value is {max_array_i}")