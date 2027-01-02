"""How a binary moves: the kinds of in-model steps and the information matrices that
shape them.
"""

from __future__ import annotations

import os
import time
import logging
import numpy as np
from ....domains import FDSettings
from ....utils.deprecation import deprecated
from .chol_cache import (
    chol_cache_enabled,
    get_chol_cache,
    infomat_engine_env,
    new_source_uids,
    source_uid_enabled,
)
from eryn.moves.eigenaxis import (
    axis_prior_bounds,
    eigen_axis_set as _eigen_axis_set_generic,
    prior_box_scales as gb_prior_box_scales,
)
from ....sampling.gb_two_groups import two_group_prior
from ....sampling.gb_observable_basis import (
    OBSERVABLE_CD_FLOORS,
    OBSERVABLE_CD_FLOOR_DEFAULT,
    GBObservableFiberBasis,
    fdot_gr,
    gb_observable_step_scales,
)
from ....utils.utility import get_array_module
from .bands import _RoutedBandEngine

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _to_numpy
from .common import (
    _INMODEL_PROPOSAL_DEFAULT,
    _INMODEL_PROPOSAL_KINDS,
    _OBS_MAP_INELIGIBLE,
    _OBS_PRIOR_STEP_FRAC,
    _OBS_RHO_FALLBACK,
    _VGB_INMODEL_PROPOSAL_DEFAULT,
    _VGB_INMODEL_PROPOSAL_KINDS,
)
from .timing import _tspan

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


# TODO check: keep/remove/document -- parked; share_proposal_tables True raises NotImplementedError
class _SharedProposalTables:
    """PARKED, NOT IN USE -- cold-chain proposal tables shared across proposals.

    Reached only through ``share_proposal_tables=True``, which currently raises
    ``NotImplementedError`` (see the TODO in
    :meth:`GBSpecialBase._ensure_proposal_tables`). The default path rebuilds
    both tables between every RJ step and its in-model sequence; this class is
    the plumbing for reusing one build across the moves of a cycle, kept so the
    option can be evaluated later rather than rewritten.

    A GB search iteration runs several GB moves back to back (fstat-birth ->
    replace -> prior-removal), and each of them wants the same two cold-chain
    products: the group-stretch friend table (frequency-sorted coordinates)
    and the info-matrix Cholesky table (frequency-sorted proposal factors).
    Rebuilding those per move is pure duplication -- the Cholesky side costs
    ~17 waveform evaluations per cold-chain source -- so they are built ONCE
    per larger iteration and reused.

    Lives on the run-shared :class:`AnalysisContainerArray` (see
    :func:`_shared_proposal_tables`), the same lazy-attach idiom as the
    run-shared ``DomainComputationGroupArray``, so no extra wiring is needed
    through the recipe and nothing is added to the picklable settings tree.

    ``iteration`` is the move's own ``self.time``: every move in the cycle
    proposes once per larger iteration, so they agree on it. A move that runs
    on a different cadence simply disagrees and triggers a rebuild -- extra
    work, never a stale table.

    The two products keep SEPARATE stamps so that, if this is ever enabled,
    the cheap friend sort and the expensive Cholesky build can run on
    different cadences.
    """

    def __init__(self):
        self.friends_iteration = None
        self.friends_coords_sorted = None
        self.infomat_iteration = None
        self.infomat_freqs_sorted = None
        self.infomat_chol_sorted = None

    def needs_friends(self, iteration) -> bool:
        """Return True when the friend table was not built at ``iteration``."""
        return self.friends_iteration != iteration

    def needs_infomat(self, iteration, every) -> bool:
        """Return True when the Cholesky table is missing, or due at ``iteration``.

        Due means: not already built at ``iteration`` and ``iteration`` is a multiple of
        ``every`` (taken as at least 1).
        """
        if self.infomat_chol_sorted is None:
            return True
        if self.infomat_iteration == iteration:
            return False            # already built by another move this cycle
        return iteration % max(int(every), 1) == 0


# TODO check: keep/remove/document -- no call sites; plumbing of the parked _SharedProposalTables
def _shared_proposal_tables(acs, branch_name) -> _SharedProposalTables:
    """The run's ONE :class:`_SharedProposalTables` for ``branch_name``.

    Lazily attaches a ``{branch_name: _SharedProposalTables}`` dict to ``acs`` as
    ``acs._gb_shared_proposal_tables`` on first use.
    """
    store = getattr(acs, "_gb_shared_proposal_tables", None)
    if store is None:
        store = {}
        acs._gb_shared_proposal_tables = store
    if branch_name not in store:
        store[branch_name] = _SharedProposalTables()
    return store[branch_name]


def _eigen_axis_on() -> bool:
    """``GB_INMODEL_EIGEN_AXIS=1`` arms the per-eigenaxis in-model proposal.

    Default OFF: the joint Gaussian draw stays the production path until
    this is validated on a cluster run.

    TODO (deferred by the user, 2026-08-31): interval REFLECTION for
    ``cos_iota`` and ``sin_delta``. The periodic angles are already handled
    -- ``periodic.wrap`` runs on the proposal before the prior sees it,
    with ``{"phi0": 2pi, "psi": pi, "alpha": 2pi}`` -- but the cosines are
    uniform on [-1, 1] with NO reflection anywhere in the GB in-model path,
    so an out-of-range step is simply rejected. This matters more once the
    steps grow: the flagship sits at ``cos_iota = -0.883``, only 0.117 from
    the edge, while an unfloored eigen-axis step along the
    ``r``/``cos_iota`` direction moves it by ~0.58. The fix is the billiard
    bounce ``x -> 2b - x``, which is measure preserving and symmetric so
    detailed balance still needs no factor. Treat it as a proposal device
    on a bounded interval, NOT a physical continuation: reflecting
    ``sin_delta`` through the pole would also have to shift ``alpha`` by pi,
    and a "physical" reflection that moved ``sin_delta`` alone would land on
    the wrong sky point and silently corrupt sky posteriors.

    Read only by ``GBSpecialBase._eigen_axis_ready``; the v9 launchers leave
    ``GB_INMODEL_EIGEN_AXIS`` unset (off). This GB eigen-axis switch is
    separate from the observable proposal's eigen mode
    (``GB_INMODEL_OBSERVABLE_EIGEN``, :func:`_observable_eigen_mode`).

    Returns:
        bool: True when ``GB_INMODEL_EIGEN_AXIS == "1"``.
    """
    return os.environ.get("GB_INMODEL_EIGEN_AXIS", "0") == "1"


def _obs_axis_accum_for(move, a, d_fmid, d_lnfd, ok, xp):
    """Per-axis tally for ``move``, or nothing if it has none.

    MODULE-LEVEL for the same reason :func:`_obs_axis_mult_for` is:
    ``_obs_motion_accum`` is driven by duck-typed stubs in
    test_gb_observable_basis_wiring's MotionCensusTest, and calling a
    method on ``self`` from there broke four of them. A getattr
    degrades to "no per-axis census here", which is the right answer
    for an object that never had one.

    Called from ``GBSpecialBase._obs_motion_accum`` once per in-model repeat;
    all array arguments are per-row device arrays, forwarded unchanged to
    ``move._obs_axis_accum``.

    Args:
        move (GBSpecialBase): The move (or a stub).
        a (xp.ndarray): Accepted-and-finite mask as float64.
        d_fmid (xp.ndarray): ``|d f_mid|`` per row, in frequency bins.
        d_lnfd (xp.ndarray): ``|d ln fdot|`` per row.
        ok (xp.ndarray): Finite-row mask (bool).
        xp (module): Array module.
    """
    fn = getattr(move, "_obs_axis_accum", None)
    if fn is not None:
        fn(a, d_fmid, d_lnfd, ok, xp)


def _obs_axis_mult_for(move, source_ids, n_z):
    """PER-SOURCE per-axis step multipliers for ``move``, or ``None``.

    THE SEAM for the adaptive per-source scales. ``None`` -- the answer
    until the table exists, and the answer for any object that never
    grew one -- leaves the step byte-identical to the pre-2026-09-28
    behaviour, so the telemetry landing changes no sampling.

    MODULE-LEVEL and taking the move, for the same reason
    :func:`fstat_band_min_F_for` is: ``_observable_proposal`` is driven
    by duck-typed stubs in the tests and by whatever a fan-out stands
    up in a rank process. A bound method would make every such object
    grow one or crash the draw path; a getattr degrades to "the feature
    is off here", which is the correct answer for anything that never
    armed it.

    ⚠ WHATEVER FILLS THIS MUST BE A PER-LEAF CONSTANT FOR THE WHOLE
    PROPOSE. ``gb_observable_step_scales`` deliberately cannot see
    ``coords`` because a state-dependent step size breaks the
    proposal's symmetry while leaving the acceptance rate looking
    healthy. A multiplier fixed before any draw and changed only
    BETWEEN blocks does not. Anything that reads the current point
    must not enter here.

    As of 2026-10-19 no move defines ``_obs_axis_mult``, so this returns
    ``None`` on every production propose (the seam is in place, the table is
    not).

    Args:
        move (GBSpecialBase): The move (or a stub).
        source_ids: Per-row source ids, forwarded to ``move._obs_axis_mult``.
        n_z (int): Number of observable axes, forwarded.

    Returns:
        xp.ndarray or None: The multipliers, or ``None`` when the move has no table.
    """
    fn = getattr(move, "_obs_axis_mult", None)
    return None if fn is None else fn(source_ids, n_z)


def _proposal_kind_from_env(var, kinds, default) -> str:
    """Read an in-model-proposal selector env var. ONE implementation.

    An unrecognised value warns rather than falling through silently: an
    unknown env var is otherwise ignored without a trace (see
    ``CLAUDE.md``), which is exactly how a typo downgrades a production
    run to the proposal it was launched to replace.

    Args:
        var (str): Environment variable name.
        kinds (tuple[str, ...]): Accepted (lower-case) values.
        default (str): Returned when unset, blank or unrecognised.

    Returns:
        str: The lower-cased value, or ``default``.
    """
    kind = os.environ.get(var, "").strip().lower()
    if not kind:
        return default
    if kind not in kinds:
        logger.warning(
            "%s=%r is not one of %s -- falling back to %r. "
            "This is a typo, not a feature: fix the runbook.",
            var, kind, kinds, default)
        return default
    return kind


def _inmodel_proposal_kind() -> str:
    """Which GB in-model proposal runs: ``"observable"`` or ``"legacy"``.

    Two spellings of one decision. ``GB_INMODEL_PROPOSAL`` is the master
    switch; ``GB_INMODEL_OBSERVABLE_BASIS`` is the per-feature arm and
    WINS when set (``"1"`` = observable, any other non-blank value = legacy),
    so a runbook that armed the feature explicitly keeps meaning what it
    meant after the default flips. The v9 launchers export
    ``GB_INMODEL_PROPOSAL=observable`` and leave ``GB_INMODEL_OBSERVABLE_BASIS``
    unset.

    Returns:
        str: ``"observable"`` (default) or ``"legacy"``.
    """
    explicit = os.environ.get("GB_INMODEL_OBSERVABLE_BASIS")
    if explicit is not None and explicit.strip() != "":
        return "observable" if explicit.strip() == "1" else "legacy"
    return _proposal_kind_from_env(
        "GB_INMODEL_PROPOSAL", _INMODEL_PROPOSAL_KINDS,
        _INMODEL_PROPOSAL_DEFAULT)


def _vgb_inmodel_proposal_kind() -> str:
    """Which VGB in-model proposal runs. ``VGB_INMODEL_PROPOSAL``.

    ``observable`` (DEFAULT, user ruling 2026-09-15: "we should be sampling
    the VGBs just like the GBs now ... still sampling in the observed basis
    for VGBs (just without f0, sky coords)") composes the reduced
    observable step with ``VGB_INMODEL_OBSERVABLE_EIGEN`` exactly as GB
    composes its own pair. ``eigen`` is the previous default (the plain
    SAMPLING-basis one-axis eigen draw) and ``stretch`` the pure-stretch
    legacy; both remain reachable as escapes. Read by
    ``_vgb_inmodel_defaults`` and the :class:`VGBSpecialStretchMove`
    constructor; the v9 launchers export ``VGB_INMODEL_PROPOSAL=observable``.

    Returns:
        str: ``"observable"`` (default), ``"eigen"`` or ``"stretch"``.
    """
    return _proposal_kind_from_env(
        "VGB_INMODEL_PROPOSAL", _VGB_INMODEL_PROPOSAL_KINDS,
        _VGB_INMODEL_PROPOSAL_DEFAULT)


def _observable_knob(name, default):
    """``float`` env knob that refuses to fail silently on a bad value.

    Reads the observable in-model step knobs: ``GB_INMODEL_OBSERVABLE_SHEAR``
    (default 0.5), ``GB_`` / ``VGB_INMODEL_OBSERVABLE_JUMP`` (default 1.0; v9
    exports GB 1.5, VGB 1.0), ``GB_INMODEL_OBSERVABLE_MC_STEP`` (default 0.05),
    ``GB_INMODEL_OBSERVABLE_FIBER_WEIGHT`` (default 0.0) and
    ``GB_INMODEL_OBSERVABLE_EIGEN_SMAX`` (default 10.0).

    Args:
        name (str): Environment variable name.
        default (float): Value when unset, blank, or not parseable (a warning is
            logged in the last case).

    Returns:
        float: The knob value.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return float(default)
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s=%r is not a float -- using %g", name, raw,
                       float(default))
        return float(default)


def _eigen_mode_from_env(var) -> str:
    """Read an ``*_INMODEL_OBSERVABLE_EIGEN`` knob. ONE implementation.

    ``1`` / ``axis`` (default) | ``full`` | ``0`` / ``off`` / empty; anything
    else warns and is ``axis``. Shared verbatim by the GB and VGB knobs so their
    semantics cannot drift apart.

    ``off`` was the default until January 2027. Its steps change all coordinates
    at once, each with a width of its own. Two weeks of data do not measure the
    frequency derivative: that width was 40 to 110 times the prior's, 98 % of
    the steps ended outside the prior, and nothing moved.

    Args:
        var (str): Environment variable name.

    Returns:
        str: ``"off"``, ``"axis"`` or ``"full"``.
    """
    raw = os.environ.get(var, "axis").strip().lower()
    if raw in ("", "0", "off"):
        return "off"
    if raw in ("1", "axis"):
        return "axis"
    if raw == "full":
        return "full"
    logger.warning(
        "%s=%r not recognized (0/off, 1/axis, full); using 'axis'", var, raw)
    return "axis"


def _observable_eigen_mode() -> str:
    """``GB_INMODEL_OBSERVABLE_EIGEN``: observable basis + EIGENBASIS.

    User ruling 2026-09-14: "GB in model should always be observed basis.
    We should combine that with the eigenbasis." The step stays a
    SYMMETRIC draw in the internal observable coordinates z -- ``factors``
    remain exactly the observable log-Jacobian -- but the draw directions
    become the eigenvectors of the information matrix congruenced into z
    and whitened by the analytic step scales. A diagonal ``Gamma_z``
    therefore reduces the combined proposal to the current per-coordinate
    draw; what the eigenbasis ADDS is the residual correlations (the
    extrinsic block -- the measured coordinates are already
    principal-axis-aligned by the basis itself: the shear lives in
    ``f_mid`` and the fiber IS the ``Mc`` axis, which is projected out
    exactly).

    ``0`` / ``off``: every coordinate on its own (the default until January
    2027). ``full``: one joint correlated step across all
    axes per repeat -- the modern, whitened version of the legacy
    full-covariance draw, all coordinates moving per repeat like today.
    ``1`` / ``axis`` (default): ONE whitened eigen-axis per repeat. The v9 launchers
    export ``GB_INMODEL_OBSERVABLE_EIGEN=axis``.

    Returns:
        str: ``"off"``, ``"axis"`` or ``"full"``.
    """
    return _eigen_mode_from_env("GB_INMODEL_OBSERVABLE_EIGEN")


def _vgb_observable_eigen_mode() -> str:
    """``VGB_INMODEL_OBSERVABLE_EIGEN``: the VGB half of the same pair.

    Identical semantics to :func:`_observable_eigen_mode` (same reader),
    applied to the REDUCED observable basis: ``off`` is the byte-identical
    diagonal observable draw, ``axis`` one whitened eigen-axis per repeat,
    ``full`` one joint correlated step. Separate knob because the two
    branches are validated separately -- a knob that silently follows
    another is how machinery gets rearmed with no line saying so. The v9
    launchers export ``VGB_INMODEL_OBSERVABLE_EIGEN=axis``.

    Returns:
        str: ``"off"``, ``"axis"`` or ``"full"``.
    """
    return _eigen_mode_from_env("VGB_INMODEL_OBSERVABLE_EIGEN")


# TODO check: keep/remove/document -- needs GB_INMODEL_EIGEN_AXIS=1 (default off, launchers unset)
def gb_fiber_tangent(coords, dist_col, mc_col, r_col):
    """Unit tangent of the EXACT ``(dist, Mc, r)`` likelihood fiber.

    ``(dist, Mc, r)`` enter the waveform only through ``(A, fdot)`` with
    ``fdot ~ Mc^(5/3) (1+r)`` and ``A ~ Mc^(5/3) / dist``, so holding both
    invariants fixed leaves a 1-D curve along which the likelihood is
    exactly constant (see :mod:`lisatools.sampling.ridge_fiber`, which
    resamples it in closed form with zero likelihood calls). Differentiating
    the invariants at fixed ``(A, fdot)`` gives

        dr/dMc    = -(1 + r) * (5/3) / Mc
        ddist/dMc =  (5/3) * dist / Mc

    Measured on the flagship: ``t^T F t / lambda_max = 4.7e-26`` and the
    overlap with the smallest eigenvector is 1.0000 -- i.e. this is exactly
    the direction the relative eigen-floor exists to tame. Projecting it out
    lets the floor be dropped for the directions that actually carry
    curvature.
    """
    xp = get_array_module(coords)
    n, ndim = coords.shape
    t = xp.zeros((n, ndim), dtype=xp.float64)
    mc = coords[:, mc_col]
    safe_mc = xp.where(xp.abs(mc) > 0, mc, xp.ones_like(mc))
    t[:, mc_col] = 1.0
    t[:, r_col] = -(1.0 + coords[:, r_col]) * (5.0 / 3.0) / safe_mc
    t[:, dist_col] = (5.0 / 3.0) * coords[:, dist_col] / safe_mc
    nrm = xp.sqrt((t * t).sum(axis=-1, keepdims=True))
    return t / xp.where(nrm > 0, nrm, xp.ones_like(nrm))


# TODO check: keep/remove/document -- no src callers (tests only)
def gb_lnfdot_gradient(coords, f0_col, mc_col, r_col):
    """``grad ln(fdot)`` in the sampling basis.

    ``fdot = fdot_gr(f0, Mc) * (1 + r)`` with ``fdot_gr ~ Mc^(5/3)
    f0^(11/3)``, so ``ln fdot = (5/3) ln Mc + (11/3) ln f0 + ln(1+r)``.

    This gradient is EXACTLY orthogonal to :func:`gb_fiber_tangent`
    (the fiber holds ``fdot`` fixed by construction:
    ``(5/3)/Mc * 1 + 1/(1+r) * (-(1+r)(5/3)/Mc) = 0``), which is what makes
    the ridge axis below well posed on the fiber-projected matrix.
    """
    xp = get_array_module(coords)
    n, ndim = coords.shape
    g = xp.zeros((n, ndim), dtype=xp.float64)
    mc = coords[:, mc_col]
    f0 = coords[:, f0_col]
    opr = 1.0 + coords[:, r_col]
    one = xp.ones_like(mc)
    g[:, mc_col] = (5.0 / 3.0) / xp.where(xp.abs(mc) > 0, mc, one)
    g[:, f0_col] = (11.0 / 3.0) / xp.where(xp.abs(f0) > 0, f0, one)
    g[:, r_col] = 1.0 / xp.where(xp.abs(opr) > 0, opr, one)
    return g


# TODO check: keep/remove/document -- only via eigen_axis_set; needs GB_INMODEL_EIGEN_AXIS=1 (off)
def gb_shear_ridge_axis(coords, f0_col, mc_col, r_col, dist_col, tobs):
    """Unit tangent of the ANALYTIC ``f0``-``fdot`` ridge. ``(n, ndim)``.

    Replaces ``F^+ g`` as the installed ridge column (2026-09-01).
    ``F^+ g`` maximises ``fdot`` motion per unit lnL cost, which is the
    right thing to do GIVEN a correct ``F``. This ``F`` is not correct
    where it matters: on the real flagship its joint draw walks a ridge of
    slope ``d f0 / d fdot = -0.898 T`` against the chirp geometry's
    ``-T/2``, so an "optimal" axis built from it inherits exactly that
    wrong direction. (Root cause: the numerical Jacobian differentiates
    through ``f0`` with a step that hits grid quantisation inside
    ``run_wave``; the f0 derivative comes out 34% off.)

    The geometry does not need estimating, so take it directly. ``f0`` is
    the frequency at the START of the data while the data constrains the
    frequency at the MIDDLE, ``f_mid = f0 + fdot*T/2``; and the amplitude
    is measured as ``A``, not as ``dist``. Holding both fixed while moving
    ``ln fdot`` by ``u``, at fixed ``Mc`` (that is the fiber, and
    ``gb_ridge_gibbs`` owns it):

        df0   = -(T/2) * fdot * u                        [Hz]
        dr    = (1 + r) * u * [1 + (11/3) * (T/2) * fdot / f0]
        ddist = -(2/3) * dist * (T/2) * fdot * u / f0

    from ``ln fdot = const + (5/3) ln Mc + (11/3) ln f0 + ln(1+r)`` and
    ``ln A = const + (5/3) ln Mc + (2/3) ln f0 - ln dist``.

    ``T/2`` enters as a DIRECTION only, so a wrong ``tobs`` tilts the axis
    a little and costs acceptance -- never correctness. Same guarantee as
    the observable-basis shear, and for the same reason.
    """
    xp = get_array_module(coords)
    n, ndim = coords.shape
    a = xp.zeros((n, ndim), dtype=xp.float64)
    f0 = coords[:, f0_col] * 1e-3                       # mHz -> Hz
    one = xp.ones_like(f0)
    safe_f0 = xp.where(xp.abs(f0) > 0, f0, one)
    fd = fdot_gr(f0, coords[:, mc_col]) * (1.0 + coords[:, r_col])
    half_t = 0.5 * float(tobs)
    a[:, f0_col] = -half_t * fd * 1e3                   # Hz -> mHz
    a[:, r_col] = (1.0 + coords[:, r_col]) * (
        1.0 + (11.0 / 3.0) * half_t * fd / safe_f0)
    a[:, dist_col] = -(2.0 / 3.0) * coords[:, dist_col] * half_t * fd / safe_f0
    nrm = xp.sqrt((a * a).sum(axis=-1, keepdims=True))
    return a / xp.where(nrm > 0, nrm, xp.ones_like(nrm))


# TODO check: keep/remove/document -- "no longer installed" (own docstring); no src callers
def gb_ridge_axis(evals, evecs, grad):
    """The direction that buys the most ``fdot`` motion per unit lnL cost.

    .. warning::
       **NO LONGER INSTALLED** as ``eigen_axis_set``'s ridge column
       (2026-09-01) -- see :func:`gb_shear_ridge_axis`. The formula below
       is right; the ``F`` it was being fed is not, and the axis inherits
       the error. Kept because the derivation is worth having and because
       it becomes correct again the day the information matrix's ``f0``
       block is trustworthy.

    Maximising ``(g . a)^2 / (a^T F a)`` over ``a`` gives ``a ~ F^+ g`` (any
    other direction is smaller by Cauchy-Schwarz), with the achieved value
    ``g^T F^+ g`` -- i.e. the MARGINAL variance of ``ln fdot``. That is
    exactly the quantity the flagship needs: no eigenvector points along
    this direction, so the best eigen-axis moves ``ln(fdot)`` by only 0.040
    per 1-sigma step against the 0.35 required to walk the near-truth
    cluster (f0 -1.38 bins, fdot 1.35x truth) to the peak.

    ``evals``/``evecs`` must ALREADY EXCLUDE the fiber direction (the caller
    drops it after sorting by fiber overlap). There is deliberately no
    relative eigenvalue tolerance here: a cut of the form ``tol * lam_max``
    is the very pathology this change exists to remove -- with
    ``lam_max ~ 8.5e11`` even ``tol = 1e-12`` discards the genuinely
    informative ``lam = 3.6e-2`` direction, which breaks the Cauchy-Schwarz
    optimality above. Only non-positive eigenvalues (numerical noise) are
    skipped.
    """
    xp = get_array_module(evecs)
    gv = xp.einsum("ni,nik->nk", grad, evecs)
    pos = evals > 0
    inv = xp.where(pos, 1.0 / xp.where(pos, evals, xp.ones_like(evals)),
                   xp.zeros_like(evals))
    a = xp.einsum("nk,nik->ni", gv * inv, evecs)
    nrm = xp.sqrt((a * a).sum(axis=-1, keepdims=True))
    gn = xp.sqrt((grad * grad).sum(axis=-1, keepdims=True))
    fallback = grad / xp.where(gn > 0, gn, xp.ones_like(gn))
    return xp.where(nrm > 0, a / xp.where(nrm > 0, nrm, xp.ones_like(nrm)),
                    fallback)


# TODO check: keep/remove/document -- GB shim; only _eigen_axes_from_info under GB_INMODEL_EIGEN_AXIS=1 (off)
def eigen_axis_set(info, t_fiber, coords, f0_col, mc_col, r_col,
                   dist_col, tobs, sigma_max=1.0):
    """Per-source proposal axes and their own 1-sigma widths (GB shim).

    Old-signature wrapper around the generic
    :func:`eryn.moves.eigenaxis.eigen_axis_set`: it builds the GB-specific
    injections here — the analytic shear ridge from
    :func:`gb_shear_ridge_axis` — and delegates the eigendecomposition,
    fiber projection, column ordering, and curvature widths to eryn.
    Bit-identical to the pre-extraction implementation (pinned by
    ``tests/test_eigen_axis_eryn_parity.py``).

    The set is the ``ndim - 1`` eigenvectors of the fiber-projected
    information matrix PLUS the explicit ridge axis in the LAST column (it
    replaces the fiber-aligned eigenvector). The ridge column is the
    ANALYTIC shear ridge (:func:`gb_shear_ridge_axis`), not ``F^+ g``:
    this ``F``'s ``f0`` block is 34% off, so the "optimal" axis built from
    it pointed 80% too steep. ``dist_col`` and ``tobs`` are required for
    that construction -- deliberately not defaulted, since a silently
    omitted ``tobs`` would give a plausible-looking axis along the wrong
    ridge, which is the exact failure being retired.

    ``sigma_max`` bounds a genuinely flat direction; see the eryn
    docstring for the ``sigma_k = 1 / sqrt(a_k^T F a_k)`` rationale.
    """
    ridge = gb_shear_ridge_axis(coords, f0_col, mc_col, r_col, dist_col,
                                tobs)
    return _eigen_axis_set_generic(info, t_fiber=t_fiber, ridge_axis=ridge,
                                   sigma_max=sigma_max)


def _vgb_inmodel_defaults(kwargs):
    """Apply the ``VGB_INMODEL_PROPOSAL`` env default to a VGB move's kwargs.

    ``observable`` (DEFAULT, user ruling 2026-09-15: "we should be sampling
    the VGBs just like the GBs now ... still sampling in the observed basis
    for VGBs (just without f0, sky coords)") and ``eigen`` (the 09-15
    morning default it supersedes) both arm the inherited info-matrix
    machinery (``use_info_mat_proposal=True``, ``stretch_probability=0.0``):
    the observable composite needs the same per-block information matrix,
    for the extrinsic step widths and for the eigen table in ``z``. With
    exact-truth VGB starts (``VGB_START_FACTOR=0``) a stretch ensemble has
    zero spread and can never move, so both are also the only draws that
    sample from identical starts. ``stretch`` (escape): the legacy
    pure-stretch configuration, bit-identical to the pre-eigen behavior
    — a run that must not change mid-campaign pins
    ``VGB_INMODEL_PROPOSAL=stretch`` explicitly. Cost note: with
    ``VGB_SIGHET_INMODEL=0`` the per-block exact information matrices
    route through the CHUNKED engine (~29-46 ms/instance; 55 leaves x
    ntemps x nwalkers instances per propose). Explicitly passed kwargs
    always win (``setdefault``). Called by
    :class:`VGBSpecialStretchMove`'s constructor; the 9mo / 12mo launchers
    export ``VGB_INMODEL_PROPOSAL=observable`` (and
    ``VGB_SIGHET_INMODEL=1``).

    Args:
        kwargs (dict): The move's constructor kwargs, updated IN PLACE.

    Returns:
        dict: ``kwargs``.
    """
    kind = _vgb_inmodel_proposal_kind()
    if kind == "stretch":
        kwargs.setdefault("use_info_mat_proposal", False)
        kwargs.setdefault("stretch_probability", 1.0)
    else:                                   # observable | eigen
        kwargs.setdefault("use_info_mat_proposal", True)
        kwargs.setdefault("stretch_probability", 0.0)
    return kwargs


class InModelStepsMixin:
    """The in-model steps and their shape."""

    # TODO check: keep/remove/document -- stretch branch only; stretch probability is 0 for GB and VGB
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

    def _infomat_route_check(self, dt, nrows, *, fast_wired, comp):
        """Warn ONCE per propose if the info matrix missed the sig-het route.

        ``fast_wired`` records whether the caller supplied the slot-space
        routing the fast leg needs; a sig-het comp with the reference NOT
        live still answers, just via its chunked delegate, which is exactly
        the silent case this exists to surface. Called after each
        information-matrix build; re-armed per propose in :meth:`run_proposal`.

        Args:
            dt (float): Wall time of the build (s).
            nrows (int): Sources in the build (silent below ``_INFOMAT_MIN_ROWS``).
            fast_wired (bool): Whether slot routing was supplied.
            comp: The in-model comp (a sig-het comp has a ``chunked`` attribute).
        """
        if nrows <= 0 or getattr(self, "_infomat_warned", False):
            return
        # ⚠ A PER-SOURCE RATE NEEDS SOURCES. Dividing a fixed per-call
        # overhead by nrows=1 makes every single-row call look like a
        # fall-through: 6mo v9 job 662 emitted 404 of these warnings and
        # 400 of them were "over 1 rows" at ~17.7 ms/source, against 3 at
        # 2 rows and 1 at 11 rows / 52.9 ms. A warning that fires on
        # arithmetic rather than on the condition it names is noise, and
        # noise is how the real one gets missed.
        if nrows < self._INFOMAT_MIN_ROWS:
            return
        ms = 1e3 * dt / nrows
        if ms < self._INFOMAT_SLOW_MS:
            return
        self._infomat_warned = True
        if not hasattr(comp, "chunked"):
            # No sig-het comp exists on this branch by CONFIGURATION
            # ({VGB,GB}_SIGHET_INMODEL=0): the chunked engine is the
            # configured route, not a fall-through. Say so once at INFO
            # so the per-source cost is on record without a false alarm.
            logger.info(
                "[GB_INFOMAT %s] information_matrix cost %.1f ms/source over "
                "%d rows via the CHUNKED engine -- the configured route on "
                "this branch (no sig-het in-model comp; "
                "{VGB,GB}_SIGHET_INMODEL=0). The sig-het route is ~2.4 "
                "ms/source.", self.name, ms, nrows)
            return
        logger.warning(
            "[GB_INFOMAT %s] information_matrix cost %.1f ms/source over %d "
            "rows -- the sig-het route is ~2.4 ms/source and the chunked "
            "delegate ~46, so this looks like a FALL-THROUGH (sig-het comp: "
            "%s; slot routing wired: %s). Check that "
            "setup_in_model_likelihood ran BEFORE the proposal Cholesky; "
            "built the other way round the reference is not live and the "
            "call silently takes the chunked path.",
            self.name, ms, nrows, hasattr(comp, "chunked"), fast_wired)

    def _ensure_proposal_tables(self, model, band_sorter):
        """Rebuild the cold-chain proposal tables for THIS proposal.

        Called from the first in-model block of the proposal -- i.e. between
        this move's RJ step and its in-model sequence, so both tables describe
        the post-RJ cold chain -- and a no-op on every later block of the same
        proposal.

        Both products come from the cold chain only (``inds & temp_inds == 0``,
        all walkers): the group-stretch friend table (frequency-sorted
        coordinates) and the info-matrix Cholesky table (frequency-sorted
        proposal factors). Every source at every temperature then indexes into
        them, so the factor cost is one cold chain rather than one per
        (temp, walker) block -- roughly a factor ``ntemps`` fewer information
        matrices per proposal, while each RJ proposal still gets factors built
        at its own post-RJ parameters.

        Which products are built: the friend table only when the move builds
        one and ``stretch_probability > 0``; the info-matrix table only with
        the info-matrix proposal and neither ``GB_INFOMAT_PER_BLOCK=1`` nor
        ``infomat_per_block`` set. Under ``GB_INFOMAT_PER_BLOCK=1`` (the
        9mo / 12mo setting, where the GB stretch probability is 0) neither
        table is built: the borrowed table is cleared, every block computes
        exact factors for its own sources, and the only work here is the
        ``GB_CHOL_CACHE`` refresh of the :meth:`_chol_cache` cache when its
        propose ticker says it is due.
        Called by :meth:`_run_in_model_repeats` before the first block's
        repeats; the per-propose ``_tables_indexed`` flag makes later calls
        no-ops.

        Args:
            model (eryn.model.Model): Carries the parent ACA (factor builds).
            band_sorter (BandSorter): The propose's main sorter; the friend
                and info-matrix indices are attached to it.

        Raises:
            NotImplementedError: When ``share_proposal_tables`` is True.
        """
        if self._tables_indexed:
            return
        self._tables_indexed = True

        if self.share_proposal_tables:
            # TODO: LOOK AT THIS MORE CLOSELY BEFORE ENABLING. Reusing one
            # table across proposals (e.g. once per larger iteration, shared
            # by the fstat-birth -> replace -> prior-removal cycle) removes
            # most of the remaining cost, and _SharedProposalTables /
            # _shared_proposal_tables below implement the plumbing for it. It
            # is OFF because the staleness is not understood: RJ births and
            # deaths change the cold chain between the moves of a cycle, so a
            # later move would index into a table describing a source
            # population that no longer exists, and the factors themselves
            # drift as the fit evolves. Needs an acceptance-rate comparison
            # against per-proposal rebuilds before it can be trusted.
            raise NotImplementedError(
                "share_proposal_tables=True is not implemented: sharing the "
                "cold-chain friend / info-matrix tables ACROSS proposals is "
                "unvalidated (the cold chain changes between the RJ moves of "
                "a cycle). Leave it False; see the TODO in "
                "_ensure_proposal_tables."
            )

        tm = getattr(self, "_prop_timer", None)
        with _tspan(tm, "proposal_tables"):
            if self._build_friend_table and self.stretch_probability > 0.0:
                band_sorter.index_friends(
                    band_sorter.build_friend_table(self.nfriends), self.nfriends)
            if self.use_info_mat_proposal:
                # GB_INFOMAT_PER_BLOCK=1 RETIRES the borrow: skip the
                # cold-chain table entirely so ``_proposal_cholesky`` takes
                # its existing direct branch and every block computes EXACT
                # matrices for its OWN sources. Still built ONCE per block,
                # before the repeats and held constant during them. Only the
                # info-matrix half is skipped -- the group-stretch FRIEND
                # table above is a separate product and is still required.
                # Affordable only with the sig-het path (SIGHET_INFOMAT=1):
                # ~2.4 ms/source instead of 46.44, which makes per-block
                # exact CHEAPER than the borrowed table (54 s vs 115 s per
                # proposal) as well as correct.
                per_block = getattr(self, "infomat_per_block", None)
                if per_block is None:
                    per_block = os.environ.get("GB_INFOMAT_PER_BLOCK", "0") == "1"
                if per_block:
                    self._infomat_freqs_sorted = None
                    self._infomat_chol_sorted = None
                    logger.info(
                        "%s: per-block EXACT info matrices (borrow retired)",
                        self.name)
                    # GB_CHOL_CACHE: per-block factors are served from the
                    # host cache (_proposal_cholesky); rebuild it here, once
                    # per proposal at most, when its propose ticker says so.
                    cache = self._chol_cache()
                    if cache is not None and cache.due(int(getattr(self, "time", 0))):
                        with _tspan(tm, "chol_cache_refresh"):
                            cache.refresh(self, model, band_sorter)
                else:
                    self._refresh_infomat_table(model, band_sorter)
                    band_sorter.build_infomat_index(
                        self._infomat_freqs_sorted, self._infomat_chol_sorted)

    def _refresh_infomat_table(self, model, band_sorter):
        """Rebuild the shared cold-chain info-matrix Cholesky table.

        The group-stretch friend table's counterpart for proposal COVARIANCES.
        The cold-chain sources (``inds & temp_inds == 0``, all walkers) are
        sorted in frequency and their Cholesky factors computed in ONE batched
        call; the table then serves every source at every temperature for this
        proposal's in-model sequence, each one taking the nearest entry in
        frequency (see :meth:`BandSorter.build_infomat_index`).

        Two properties make this sound enough to be worth the approximation:
        the information matrix depends only on the parameters and the noise --
        never on the residual -- so a table entry does not go stale as the fit
        subtracts sources; and the factor is only a proposal SHAPE, which M-H
        corrects. It is the same class of approximation as drawing a
        group-stretch partner from a frequency window.

        # TODO: REVIEW THIS PROCESS -- the information matrices change as the
        # fit evolves, and a table refreshed only every N proposals hands
        # sources a covariance built at parameters (and, for the hot chains, at
        # a temperature and a walker's noise realisation) that are not their
        # own. Worth checking: the acceptance-rate cost of the refresh cadence
        # vs computing per block; whether nearest-in-frequency is the right
        # partner rule once sources differ substantially in SNR (the factor
        # scales with amplitude, so a loud neighbour hands a quiet source a
        # badly-sized jump); and whether the cold-chain table should be
        # temperature-corrected before the hot rungs borrow from it.

        The path of ``GB_INFOMAT_PER_BLOCK=0``; the stock settings have
        ``infomat_per_block`` on, which skips this table. Called by
        :meth:`_ensure_proposal_tables` once per proposal; factors are built
        by :meth:`_compute_proposal_cholesky` in chunks of
        ``infomat_table_batch`` sources.

        Args:
            model (eryn.model.Model): Carries the parent ACA.
            band_sorter (BandSorter): The propose's main sorter (cold-chain
                rows are read from it).

        Returns:
            bool: True when a table was built; False when the cold chain
            holds no live source (both table attributes set to ``None``).
        """
        if not self._shared_table_warned:  # this runs in every proposal
            self._shared_table_warned = True
            deprecated("The shared table of information matrices (GB_INFOMAT_PER_BLOCK=0)",
                       "Set GB_INFOMAT_PER_BLOCK=1, so that every block computes its own.")
        cold = band_sorter.inds & (band_sorter.temp_inds == 0)
        n_cold = int(cold.sum())
        if n_cold == 0:
            self._infomat_freqs_sorted = None
            self._infomat_chol_sorted = None
            return False

        cold_ids = self.xp.where(cold)[0]
        order = self.xp.argsort(band_sorter.coords[cold_ids, 1])
        cold_ids = cold_ids[order]
        # Chunked: the per-block call this replaces passed 1-2 sources, while
        # the whole cold chain is (nwalkers x live leaves) and each source
        # costs ~17 waveform evaluations, so one unbounded call would spike
        # peak device memory at production leaf counts.
        step = max(int(self.infomat_table_batch), 1)
        parts = [
            self._compute_proposal_cholesky(model, band_sorter, cold_ids[i:i + step])
            for i in range(0, n_cold, step)
        ]
        self._infomat_chol_sorted = (
            parts[0] if len(parts) == 1 else self.xp.concatenate(parts, axis=0)
        )
        self._infomat_freqs_sorted = band_sorter.coords[cold_ids, 1].copy()
        logger.info(
            "%s: info-matrix table rebuilt from %d cold-chain sources "
            "(iteration %d)", self.name, n_cold, self.time,
        )
        return True

    def _proposal_cholesky(self, model, band_sorter, ids, slots=None,
                           buffer_obj=None):
        """Proposal Cholesky factors for ``ids``: table lookup, else direct.

        Falls back to the direct per-block computation whenever the table is
        unavailable -- a cold chain with no live sources, or a caller that
        reaches the in-model step without ``_ensure_proposal_tables``. On
        that direct path, ``GB_CHOL_CACHE=1`` serves the factors from the
        host cache instead (:mod:`.gb_chol_cache`; misses are computed
        directly with these ``slots``).

        ``slots`` are the per-source buffer slots, aligned row-for-row with
        ``ids`` (both are ``picked[...][alive]``). They are what the sig-het
        fast info-matrix route needs; ``None`` (the shared-table path, which
        spans the whole cold chain and has no single block's slots) keeps the
        validated chunked route. ``buffer_obj`` (the bound SubBandBuffer) is
        forwarded as the router's ``slot_holder`` so multi-shard runs
        partition ``slots`` by the BUFFER's slot shards -- the shard layout
        ``setup_in_model`` actually stashed references under.

        Called once per in-model block by :meth:`_run_in_model_repeats`
        (VGB overrides it). In the 9mo / 12mo runs (``GB_INFOMAT_PER_BLOCK=1``,
        ``GB_CHOL_CACHE=1``) GB factors come from the cache's ``take``.
        Side effect on the table path: sets ``_proposal_param_scales`` (the
        direct path sets it inside :meth:`_compute_proposal_cholesky`).

        Args:
            model (eryn.model.Model): Carries the parent ACA.
            band_sorter (BandSorter): The propose's main sorter.
            ids (xp.ndarray): Sorter row indices of the block's sources.
            slots (xp.ndarray, optional): Buffer slots aligned with ``ids``.
                Default ``None``.
            buffer_obj (SubBandBuffer, optional): The bound buffer. Default
                ``None``.

        Returns:
            xp.ndarray: Proposal factors, one ``(ndim, ndim)`` matrix per row
            of ``ids``.
        """
        if getattr(band_sorter, "infomat_take_inds", None) is None:
            cache = self._chol_cache()
            if cache is not None:
                return cache.take(self, model, band_sorter, ids, slots, buffer_obj)
            return self._compute_proposal_cholesky(
                model, band_sorter, ids, slots=slots, buffer_obj=buffer_obj)
        # The direct path sets these as a side effect; the table path must
        # set them too (in_model_proposal maps the drawn jump back with them).
        s = self.xp.ones(band_sorter.coords.shape[1])
        if self._fdot_col is not None:
            s[self._fdot_col] = self._fdot_scale
        self._proposal_param_scales = s
        return band_sorter.draw_infomat(ids)

    def _chol_cache(self):
        """This process's proposal-factor cache for the move, or ``None``.

        The ``chol_cache`` setting (``GB_CHOL_CACHE``) and an info-matrix proposal. GB
        only: a per-leaf-fill branch (VGB) keeps ``coords[:, 1]`` for
        something other than f0, which the cache's lookup sorts on.

        The cache is shared by every move with the same ``(branch,
        observable eigen mode, eigen-axis flag)`` and lives in the module
        registry of :mod:`.gb_chol_cache`, never on the move, so the move
        deep-copies and pickles without it.

        It is refreshed every ``GB_CHOL_CACHE_EVERY=40`` proposes, with the
        tolerance ``GB_CHOL_CACHE_TOL=5`` (both read in
        :mod:`.gb_chol_cache`). Read by
        :meth:`_ensure_proposal_tables`, :meth:`_proposal_cholesky` and the
        block close of :meth:`_run_in_model_repeats` (re-keys the block's
        entries at their final coordinates).

        Returns:
            gb_chol_cache._CholCache or None: The shared cache, or ``None``
            (cache off, no info-matrix proposal, or a per-leaf-fill branch).
        """
        if (not chol_cache_enabled(self)
                or not self.use_info_mat_proposal
                or getattr(self, "_per_leaf_fill", False)):
            return None
        return get_chol_cache((self.branch_name, self._obs_eigen_mode(),
                               bool(self._eigen_axis_ready())))

    # ---- GB_CHOL_CACHE per-source IDs (see gb_chol_cache's docstring) ------
    #
    # The ID column lives on the GB sub-state (``GBState.source_uid``) and on
    # each propose's sorter (``BandSorter.source_uid``, per ROW). These four
    # hooks are the only places a row's ID changes; a swap relabels the row,
    # so it needs none. Every GB move of a branch must agree (the stock builder
    # gives all of them the one ``gb.chol_cache``): they repack the same
    # sub-state, so one that dropped the column would strip every source of
    # its ID.

    def _state_source_uid(self, state):
        """The sub-state's ID column for this propose's sorter, or ``None``
        (cache off, rollback switch, or no tempered GB sub-state).

        Passed as the sorter's ``source_uid`` by :meth:`_gb_serve_run_proposal`
        and :meth:`_propose_legacy` (``GB_CHOL_CACHE=1`` and
        ``GB_CHOL_CACHE_UID`` unset or 1 in the 9mo / 12mo runs).

        Args:
            state (GFState): The propose's state (rank part or full state).

        Returns:
            np.ndarray or None: The sub-state's per-leaf int64 ID array
            (same shape as the sub-state's ``inds``; ``-1`` = no ID).
        """
        if not (chol_cache_enabled(self) and source_uid_enabled()):
            return None
        sub = (getattr(state, "sub_states", None) or {}).get(self.branch_name)
        if (getattr(sub, "ensure_source_uid", None) is None
                or not getattr(sub, "tempered_initialized", False)):
            return None
        return sub.ensure_source_uid()

    def _issue_missing_uids(self, band_sorter) -> int:
        """Give every alive row without an ID a fresh one; return the count.

        Called right after the sorter build, before any cache lookup. In
        steady state it issues nothing: only the first use after a load or
        relaunch (every alive leaf, once -- the repack writes them back), a
        reseeded rung, or an older pickle have alive rows without an ID.
        Called by :meth:`_gb_serve_run_proposal` and :meth:`_propose_legacy`.

        Args:
            band_sorter (BandSorter): The freshly built sorter; its
                ``source_uid`` column is filled in place.

        Returns:
            int: Number of IDs issued (0 when the sorter carries no IDs).
        """
        uid = getattr(band_sorter, "source_uid", None)
        if uid is None:
            return 0
        need = band_sorter.inds & (uid < 0)
        n = int(need.sum())
        if n:
            uid[need] = get_array_module(uid).asarray(new_source_uids(n))
            logger.info("%s: [GB_CHOL_CACHE] issued %d source IDs to alive "
                        "rows without one.", self.name, n)
        return n

    @staticmethod
    def _rj_flip_uids(band_sorter, acc_ids):
        """After the RJ accept flip of ``acc_ids``: a birth gets a new ID, a
        death's ID is retired.

        Called by :meth:`_run_rj_step` right after the accept flip (so
        ``inds`` already holds the post-flip state). No-op when the sorter
        carries no IDs.

        Args:
            band_sorter (BandSorter): The propose's sorter.
            acc_ids (xp.ndarray): Sorter rows whose RJ proposal was accepted.
        """
        uid = getattr(band_sorter, "source_uid", None)
        if uid is None:
            return
        born = band_sorter.inds[acc_ids]
        uid[acc_ids] = -1
        n = int(born.sum())
        if n:
            uid[acc_ids[born]] = get_array_module(uid).asarray(new_source_uids(n))

    def _write_back_uids(self, new_state, band_sorter, alive, inds_new) -> None:
        """Repack: each alive row's ID lands at its source's new leaf slot,
        every other slot carries none (a sorter without the column leaves
        the state without IDs -- nothing stale survives).

        Called by :meth:`_write_back_state` with the same ``alive`` /
        ``inds_new`` it uses for the coordinates.

        Args:
            new_state (GFState): The state being written back.
            band_sorter (BandSorter): The propose's sorter.
            alive (xp.ndarray): Bool mask over sorter rows that are alive.
            inds_new (tuple): Index arrays of the new leaf slots of those
                rows in the sub-state's ID array.

        Returns:
            None: The sub-state's ID array is overwritten in place.
        """
        sub = (getattr(new_state, "sub_states", None) or {}).get(self.branch_name)
        if (getattr(sub, "ensure_source_uid", None) is None
                or not getattr(sub, "tempered_initialized", False)):
            return
        uid = getattr(band_sorter, "source_uid", None)
        vals = None if uid is None else _to_numpy(uid[alive])
        state_uid = sub.ensure_source_uid()
        state_uid[:] = -1
        if vals is not None:
            state_uid[inds_new] = vals

    def _infomat_phys_inds(self):
        """PHYSICAL output slots the information matrix is taken over.

        Normally the container's own ``test_inds`` -- the output slots the
        sampled columns scatter into -- which is what both the engine
        (``inds=``) and :meth:`_infomat_jacobian` must agree on.

        ONE substitution, and it is the fix for a dead sampled parameter.
        The distance/chirp-mass GB basis routes ``fdot_astro_ratio`` to the
        ``fddot`` output slot (``key_map``), and the astro transform emits
        ``fddot`` EXACTLY 0 -- ``r``'s real physical target is ``fdot``,
        which the same ``key_map`` feeds from ``Mc``. On the GB branch
        ``Mc`` is SAMPLED, so ``fdot`` is already in ``test_inds`` and
        ``r`` gets its curvature through the full congruence (retired
        freeze, 2026-08-17). On the VGB branch ``Mc`` is a per-leaf FILL,
        so ``fdot`` sits OUTSIDE ``test_inds`` and the only column ``r``
        could score against is identically zero:
        ``J[:, :, r] == 0`` exactly, ``info_y`` rank-deficient in ``r``,
        and its eigen step the prior-box width -- a blind jump in the one
        coordinate the VGB branch exists to measure. Substituting the live
        ``fdot`` slot for the dead ``fddot`` one asks the engine for the
        derivative that actually exists.

        A NO-OP wherever ``fdot`` is already scored (every GB basis: the
        9-column one has both slots, the 8-column ``(A, fdot)`` one has
        ``fddot`` as a scalar fill and never in ``test_inds``), so this is
        one implementation serving both branches rather than a VGB fork.
        Called by :meth:`_compute_proposal_cholesky`.

        Returns:
            np.ndarray: Integer output-slot indices, one per sampled column.
        """
        ti = [int(i) for i in
              np.asarray(self.parameter_transforms.fill_dict["test_inds"])]
        ob = list(getattr(self.parameter_transforms, "output_basis", []) or [])
        if "fdot" in ob and "fddot" in ob:
            dead, live = ob.index("fddot"), ob.index("fdot")
            if dead in ti and live not in ti:
                ti[ti.index(dead)] = live
        return np.asarray(ti)

    def _infomat_jacobian(self, coords, test_inds, s, leaf_inds=None):
        """FULL Jacobian ``J[n, a, i] = d(phys[test_inds[a]]) / d(y_i)``.

        ``y = x / s`` are the conditioned sampling coordinates, so the
        ``* s[i]`` below is the chain rule for that rescale. The information
        matrix is mapped with the exact congruence ``Gamma_y = J^T Gamma_x J``
        (a rank-2 tensor transforms on both indices), which is what
        :meth:`_compute_proposal_cholesky` does with the return value.

        Kept as its own method so the basis map is testable without a live
        likelihood engine: it needs only ``self.transform_fn`` and
        ``self.xp`` (see ``tests/test_gb_infomat_basis.py``).

        This used to keep only the DIAGONAL (``a == i``), which is correct
        only when the transform is separable column-for-column. It is not. On
        the 9-column distance/chirp-mass basis ``test_inds`` maps Mc -> fdot
        and fdot_astro_ratio -> the dead fddot slot, while the actual map is

            A    = A(f0, Mc, dist)
            fdot = fdot_gr(f0, Mc) * (1 + r)

        so the diagonal form (i) scored Mc using ONLY ``d(fdot)/d(Mc)``,
        discarding ``d(A)/d(Mc)`` entirely, and (ii) handed fdot_astro_ratio
        exactly zero curvature, because its physical target column is
        identically zero. Both are repaired by keeping every column of the
        perturbed transform instead of one; those columns are already
        computed here, so the congruence costs nothing extra.

        NOTE(infomat-jacobian-batching): this runs ``2 * ndim`` separate
        ``both_transforms`` calls (18 on the 9-column basis) on the full
        ``(n_src, ndim)`` block, which looks like an obvious batching target
        -- stack every perturbed copy into one ``(2 * ndim * n_src, ndim)``
        call. An attempt at that did NOT reproduce this loop (two columns off
        by ~4e-2, far too large for roundoff, cause not isolated), so it is
        deliberately left alone: this feeds the proposal covariance and a
        silently-wrong Jacobian would bias every in-model jump. The
        ``infomat_jacobian`` span measures whether it is worth revisiting.

        ``leaf_inds`` (per-row leaf indices, shape ``coords.shape[:-1]``) is
        REQUIRED when the transform container carries per-leaf fills -- the
        vgb container does, one dict per catalogue source pinning that
        leaf's f0/sky, so a row differentiated against another leaf's fills
        is differentiating the wrong source. ``None`` (GB, whose fills are
        scalar) leaves both calls below byte-identical.

        Central differences with step ``1e-6 * max(|x_i|, 1e-3)`` per row and
        column.

        Args:
            coords (xp.ndarray): Sampling-basis rows, shape ``(n_src, ndim)``.
            test_inds (np.ndarray): Physical output slots, from
                :meth:`_infomat_phys_inds`.
            s (xp.ndarray): Per-column conditioning scales, shape ``(ndim,)``.
            leaf_inds (xp.ndarray, optional): Per-row leaf indices for
                per-leaf fills (VGB). Default ``None``.

        Returns:
            xp.ndarray: ``J``, shape ``(n_src, ndim, ndim)`` (axis 1 runs
            over ``test_inds``, which has ``ndim`` entries).
        """
        xp = self.xp
        n_src, ndim = coords.shape
        J = xp.zeros((n_src, ndim, ndim))
        _lk = {} if leaf_inds is None else {"leaf_inds": leaf_inds}
        for i in range(ndim):
            h = 1e-6 * xp.maximum(xp.abs(coords[:, i]), 1e-3)
            up = coords.copy()
            dn = coords.copy()
            up[:, i] += h
            dn[:, i] -= h
            dphys = (
                self.transform_fn.both_transforms(up, xp=cp, **_lk)
                - self.transform_fn.both_transforms(dn, xp=cp, **_lk)
            )[:, test_inds]
            J[:, :, i] = dphys / (2.0 * h)[:, None] * s[i]
        return J

    @property
    def _axis_acc(self):
        """``[proposed, accepted]`` per axis for the eigen-axis path.

        Lazily allocated pair of length-``_eigen_axis_min_dim`` device arrays,
        filled by :meth:`_run_in_model_repeats` only for the legacy
        ``eigen_axis`` in-model kind (``GB_INMODEL_EIGEN_AXIS=1``, or the VGB
        eigen draw; neither runs in the 9mo / 12mo runs) and drained by
        :meth:`_report_axis_acceptance`.
        """
        acc = getattr(self, "_axis_acc_store", None)
        if acc is None:
            n = int(getattr(self, "_eigen_axis_min_dim", 9))
            acc = [self.xp.zeros(n, dtype=self.xp.float64),
                   self.xp.zeros(n, dtype=self.xp.float64)]
            self._axis_acc_store = acc
        return acc

    def _report_axis_acceptance(self):
        """Log per-axis in-model acceptance, then reset.

        The pooled in-model rate averages nine directions into one number
        -- which is precisely how a direction stepping 95x too short stayed
        invisible. The last axis is the f0-fdot ridge; watch its rate and
        its share of accepted moves.

        Called at the end of every :meth:`run_proposal`; returns at once when
        no eigen-axis tally exists (the 9mo / 12mo case). Emits
        ``[GB_EIGEN_AXIS <move>]``.
        """
        acc = getattr(self, "_axis_acc_store", None)
        if acc is None:
            return
        prop = _to_numpy(acc[0])
        good = _to_numpy(acc[1])
        if float(prop.sum()) <= 0:
            return
        parts = "; ".join(
            f"a{k}{'(ridge)' if k == prop.size - 1 else ''} "
            f"{int(good[k])}/{int(prop[k])} "
            f"({good[k] / max(prop[k], 1.0):.4f})"
            for k in range(prop.size))
        logger.info("[GB_EIGEN_AXIS %s] in-model acceptance by axis -- %s",
                    self.name, parts)
        self._axis_acc_store = None

    def _obs_motion_accum(self, cur, new, accept):
        """``|d ln fdot|`` and ``|d f_mid|`` per in-model draw; device-only.

        The probe gate's headline number. A pooled acceptance rate cannot
        tell "moving well" from "not moving at all" -- the eigen-axis path
        reached 67% cold acceptance while its best axis moved ``ln(fdot)``
        by 0.040 against the 0.35 the flagship needed -- so the motion is
        counted separately, proposed and accepted.

        ``f_mid`` rather than ``f0`` because ``f_mid`` is what the
        likelihood pays for: the legacy draw spends 0.170 bins of it per
        fdot step against a 0.012-bin posterior width at rho = 46, and
        that penalty is the whole reason fdot does not move.

        Six device adds per repeat, no host sync; the pull happens once
        per propose in :meth:`_report_obs_motion`.

        Called by :meth:`_run_in_model_repeats` after each repeat whose draw
        was the observable-basis kind (``GB_INMODEL_PROPOSAL=observable``,
        the 9mo / 12mo setting); also feeds the per-axis tally through
        :func:`_obs_axis_accum_for`. Returns early without the f0 / Mc /
        fdot_astro_ratio columns.

        Args:
            cur (xp.ndarray): Current rows, shape ``(n, ndim)`` (f0 in mHz).
            new (xp.ndarray): Proposed rows, same shape.
            accept (xp.ndarray): Bool accept mask, length ``n``.
        """
        if cur is None or new is None or int(cur.shape[0]) == 0:
            return
        xp = self.xp
        f0c, mcc, rc = self._f0_col, self._mc_col, self._fdot_astro_col
        if f0c is None or mcc is None or rc is None:
            return
        fd_o = fdot_gr(cur[:, f0c] * 1e-3, cur[:, mcc]) * (1.0 + cur[:, rc])
        fd_n = fdot_gr(new[:, f0c] * 1e-3, new[:, mcc]) * (1.0 + new[:, rc])
        d_lnfd = xp.abs(xp.log(xp.abs(fd_n)) - xp.log(xp.abs(fd_o)))
        tobs = 1.0 / float(self.df)
        d_fmid = xp.abs((new[:, f0c] - cur[:, f0c]) * 1e-3
                        + 0.5 * tobs * (fd_n - fd_o)) * tobs      # bins
        # Non-finite rows (a candidate stepped fdot through zero) would
        # poison the running sums for the whole propose; drop them from
        # BOTH the numerator and the count so the mean stays meaningful.
        ok = xp.isfinite(d_lnfd) & xp.isfinite(d_fmid)
        d_lnfd = xp.where(ok, d_lnfd, 0.0)
        d_fmid = xp.where(ok, d_fmid, 0.0)
        a = (accept & ok).astype(xp.float64)
        m = getattr(self, "_obs_motion", None)
        if m is None:
            m = xp.zeros(6, dtype=xp.float64)
        m[0] += ok.sum()
        m[1] += a.sum()
        m[2] += d_lnfd.sum()
        m[3] += (d_lnfd * a).sum()
        m[4] += d_fmid.sum()
        m[5] += (d_fmid * a).sum()
        self._obs_motion = m
        _obs_axis_accum_for(self, a, d_fmid, d_lnfd, ok, xp)

    def _obs_axis_accum(self, a, d_fmid, d_lnfd, ok, xp):   # noqa: D401
        """Per-eigen-axis tally for the observable path.

        The pooled two-axis line cannot say WHICH axis is timid: with one
        axis drawn per row, an axis's accepted/proposed ratio is its OWN
        acceptance, and a 0.7 pooled rate is consistent with f_mid
        accepting 7% while seven other axes accept 80%. That is the
        distinction this exists to make.

        ⚠ LENGTH-GUARDED like the legacy ``_last_axis_pick`` tally: if
        the gate compacted rows, ``pick`` no longer aligns with
        ``accept`` and the whole tally is SKIPPED rather than silently
        attributed to the wrong axes.

        Reached through :func:`_obs_axis_accum_for` from
        :meth:`_obs_motion_accum`. Reads the per-row axis pick and ``|z|``
        that :meth:`_observable_proposal` left in ``_last_obs_axis_pick`` /
        ``_last_obs_axis_absz`` (set only in the ``axis`` eigen mode),
        then clears the pick so a repeat cannot count twice. Accumulates a
        ``(6, naxes)`` table: proposed, accepted, ``|z|`` sums and
        ``|d f_mid|`` sums, each over all draws and over accepted draws.

        Args:
            a (xp.ndarray): Float accept weight per row (accept and finite).
            d_fmid (xp.ndarray): ``|d f_mid|`` per row, in frequency bins.
            d_lnfd (xp.ndarray): ``|d ln fdot|`` per row (not tallied here).
            ok (xp.ndarray): Bool mask of rows with finite motion.
            xp (module): numpy or cupy.
        """
        pick = getattr(self, "_last_obs_axis_pick", None)
        if pick is None:
            return
        n = int(a.shape[0])
        if int(pick.shape[0]) != n:
            return
        absz = getattr(self, "_last_obs_axis_absz", None)
        if absz is None or int(absz.shape[0]) != n:
            return
        _ok = getattr(self, "_last_obs_axis_ok", None)
        use = (ok if _ok is None or int(_ok.shape[0]) != n else (ok & _ok))
        na = int(getattr(self, "_eigen_axis_min_dim", 9))
        t = getattr(self, "_obs_axis_acc", None)
        if t is None or t.shape[1] != na:
            t = xp.zeros((6, na), dtype=xp.float64)
        w = use.astype(xp.float64)
        wa = w * a
        for row, vals in ((0, w), (1, wa),
                          (2, w * absz), (3, wa * absz),
                          (4, w * d_fmid), (5, wa * d_fmid)):
            t[row] = t[row] + xp.bincount(pick, weights=vals,
                                          minlength=na)[:na]
        self._obs_axis_acc = t
        self._last_obs_axis_pick = None

    def _report_obs_motion(self):
        """Log the observable-path motion census, then reset.

        Called at the end of every :meth:`run_proposal`. Emits the
        ``[GB_OBS_BASIS <move>] in-model motion`` line (draws, accepts, mean
        ``|d ln fdot|`` and ``|d f_mid|`` proposed / accepted), then the
        per-axis line of the observable-axis reporter defined right below.
        No-op when no observable draw was tallied.
        """
        m = getattr(self, "_obs_motion", None)
        if m is None:
            return
        v = [float(x) for x in _to_numpy(m)]
        if v[0] <= 0:
            self._obs_motion = None
            return
        logger.info(
            "[GB_OBS_BASIS %s] in-model motion -- draws %d accepted %d "
            "(%.4f); mean |dln_fdot| prop=%.5f acc=%.5f; mean |df_mid| "
            "prop=%.4f acc=%.4f bins",
            self.name, int(v[0]), int(v[1]), v[1] / max(v[0], 1.0),
            v[2] / max(v[0], 1.0), v[3] / max(v[1], 1.0),
            v[4] / max(v[0], 1.0), v[5] / max(v[1], 1.0))
        _fn = getattr(self, "_report_obs_axis", None)
        if _fn is not None:
            _fn()
        self._obs_motion = None

    def _report_obs_axis(self):
        """One greppable per-eigen-axis line, then reset.

        Added alongside the two-axis line, which is left BYTE-IDENTICAL
        so nothing downstream (LOG_KEEP_PATTERN, the monitor's regexes,
        the bench scripts) has to change.
        """
        t = getattr(self, "_obs_axis_acc", None)
        if t is None:
            return
        self._obs_axis_acc = None
        try:
            v = _to_numpy(t)
        except Exception:               # noqa: BLE001 -- diagnostic only
            return
        if float(v[0].sum()) <= 0:
            return
        try:
            from lisatools.sampling.gb_observable_basis import (
                GB_INTERNAL_BASIS)
            names = list(GB_INTERNAL_BASIS)
        except Exception:               # noqa: BLE001
            names = []
        parts = []
        for k in range(v.shape[1]):
            d = float(v[0, k])
            if d <= 0:
                continue
            acc = float(v[1, k])
            nm = names[k] if k < len(names) else f"ax{k}"
            parts.append(
                f"{nm} d={int(d)} a={int(acc)} ({acc / d:.3f}) "
                f"|dz| p={v[2, k] / d:.3f} a={v[3, k] / max(acc, 1.0):.3f} "
                f"|df_mid| p={v[4, k] / d:.4f} a="
                f"{v[5, k] / max(acc, 1.0):.4f}")
        if not parts:
            return
        logger.info("[GB_OBS_BASIS %s] per-axis: %s", self.name,
                    "; ".join(parts))

    def _cold_source_freqs_hz(self, work):
        """f0 (Hz) of every alive COLD-row source, over every walker of the block.

        Sampling-basis f0 is in mHz at column :attr:`_f0_col` (the literal 1
        of the legacy layout when the transform container does not name it),
        mirroring ``BandSorter._source_freqs_hz``. VGB overrides this: its f0
        is a per-leaf transform FILL, never a sampled column.

        ``work.inds`` is ``(ntemps, nwalkers, nleaves_max)`` and rung 0 is the
        cold chain. EVERY walker of the block is summed, not walker 0 alone --
        at a block width above one the split must balance the whole block's
        load, and at one walker the two are the same thing.

        Args:
            work (eryn.state.Branch): The work branch of the block's state
                (:meth:`_work_branch`).

        Returns:
            np.ndarray: 1-D float array of f0 values in Hz (empty when no
            cold leaf is alive).
        """
        col = self._f0_col if getattr(self, "_f0_col", None) is not None else 1
        coords = _to_numpy(work.coords[0])  # (nwalkers, nleaves_max, ndim)
        alive = np.asarray(_to_numpy(work.inds[0]), dtype=bool)
        if not alive.any():
            return np.zeros(0, dtype=float)
        return np.asarray(coords[alive][:, int(col)], dtype=float) / 1e3

    def _eigen_axes_from_info(self, info_y, coords, ndim):
        """Per-axis ``sigma_k * a_k`` table from the conditioned info matrix.

        GB branch (fiber columns resolved + eigen armed): fiber-projected
        axes with the analytic shear ridge — bit-identical to the
        pre-refactor inline block (pinned by
        ``tests/test_gb_inmodel_eigen_axis*``). GENERIC branch
        (``eigen_axis_generic_ok``, e.g. VGB): plain eigenvectors of the
        conditioned matrix, no fiber, no ridge. ``None`` when neither
        branch applies (callers fall through to the joint draw).

        Called by :meth:`_compute_proposal_cholesky`. In the 9mo / 12mo runs
        the GB branch is off (``GB_INMODEL_EIGEN_AXIS`` unset), so only VGB
        (``eigen_axis_generic_ok``) builds a table here. Per-axis widths are
        capped by the prior box (:meth:`_eigen_axis_widths`); the capped
        sigmas are kept in ``_last_axis_sigmas``.

        Args:
            info_y (xp.ndarray): Conditioned information matrices, shape
                ``(n, ndim, ndim)``.
            coords (xp.ndarray): The sources' sampling-basis rows,
                ``(n, ndim)``.
            ndim (int): Sampled dimension.

        Returns:
            xp.ndarray or None: Axis table ``(n, ndim, naxes)`` whose column
            ``k`` is ``sigma_k * a_k``, or ``None``.
        """
        xp = self.xp
        if (self._eigen_axis_ready()
                and int(self._eigen_axis_min_dim) <= int(ndim)):
            t_fiber = gb_fiber_tangent(
                coords, self._dist_col, self._mc_col,
                self._fdot_astro_col)
            axes, sig = eigen_axis_set(
                info_y, t_fiber, coords, self._f0_col, self._mc_col,
                self._fdot_astro_col, self._dist_col,
                1.0 / float(self.df), sigma_max=xp.inf)
        elif getattr(self, "eigen_axis_generic_ok", False):
            axes, sig = _eigen_axis_set_generic(info_y, sigma_max=xp.inf)
        else:
            return None
        bounds = axis_prior_bounds(axes, self._eigen_axis_widths(ndim))
        sig = xp.minimum(sig, bounds)
        self._last_axis_sigmas = sig
        return axes * sig[:, None, :]

    def _eigen_axis_ready(self) -> bool:
        """Armed AND the basis exposes the columns the fiber tangent needs.

        Guarded rather than asserted: the VGB move and the 8-column bases
        have no ``dist`` / ``Mc`` / ``fdot_astro_ratio``, and they must keep
        using the joint draw.

        "Armed" is ``GB_INMODEL_EIGEN_AXIS=1`` (default off; unset in the
        9mo / 12mo launchers, so this is False there). Read by the chol-cache
        key (:meth:`_chol_cache`), :meth:`_eigen_axes_from_info`,
        :meth:`_compute_proposal_cholesky` and :meth:`in_model_proposal`.

        Returns:
            bool: True when the GB per-eigen-axis path may run.
        """
        return (
            _eigen_axis_on()
            and getattr(self, "_dist_col", None) is not None
            and getattr(self, "_mc_col", None) is not None
            and getattr(self, "_fdot_astro_col", None) is not None
            and getattr(self, "_f0_col", None) is not None
        )

    #: minimum sampled dimension for the per-axis path (a basis smaller
    #: than the full 9-column one cannot carry the fiber + ridge structure)
    _eigen_axis_min_dim = 9

    def _eigen_axis_widths(self, ndim):
        """Per-column prior box widths for :func:`axis_prior_bounds`.

        Read once from the branch prior and cached. Falls back to ones --
        i.e. no prior bound beyond ``sigma_max`` -- when a prior does not
        expose finite limits, which keeps the path usable rather than
        crashing on an exotic prior.

        Also the prior-box scale of the observable proposal's Mc step
        (:meth:`_observable_step_scales`). Widths come from
        :func:`eryn.moves.eigenaxis.prior_box_scales` of the integer-keyed priors of
        the branch's GPU prior container.

        Args:
            ndim (int): Sampled dimension.

        Returns:
            xp.ndarray: Shape ``(ndim,)`` per-column widths (cached until
            ``ndim`` changes).
        """
        cached = getattr(self, "_eigen_axis_widths_cache", None)
        if cached is not None and cached.shape[0] == ndim:
            return cached
        lo = np.zeros(ndim)
        hi = np.ones(ndim)
        try:
            pri = self.gpu_priors[self.branch_name].priors_in
            for col, dist in pri.items():
                idx = col if isinstance(col, (int, np.integer)) else None
                if idx is None or not (0 <= int(idx) < ndim):
                    continue
                # eryn's uniform exposes ``minimum``/``maximum``; the
                # ``min_val``/``max_val`` spelling belongs to other
                # distributions. Try both rather than silently falling back
                # to unit widths (which would drop the prior bound
                # entirely and is invisible at runtime).
                _mn = getattr(dist, "minimum",
                              getattr(dist, "min_val", None))
                _mx = getattr(dist, "maximum",
                              getattr(dist, "max_val", None))
                if _mn is None or _mx is None:
                    continue
                lo[int(idx)] = float(_mn)
                hi[int(idx)] = float(_mx)
        except Exception as exc:            # never break the sampler
            logger.warning("[GB_EIGEN_AXIS %s] prior box unavailable (%r); "
                           "falling back to unit widths", self.name, exc)
        w = self.xp.asarray(gb_prior_box_scales(lo, hi))
        self._eigen_axis_widths_cache = w
        return w

    # ---- observable-basis in-model proposal ----------------------------
    # The map and its measure are proved in tests/test_gb_observable_basis*
    # -- everything here is plumbing, which is where what is left can go
    # wrong. See the module docstring of
    # ``lisatools.sampling.gb_observable_basis`` for WHY the sampling basis
    # is the wrong basis to propose in.

    #: The ``y <-> z`` map class for this branch. The VGB move swaps in the
    #: reduced (pinned f0/sky/Mc) restriction; everything downstream reads
    #: the map's own ``INTERNAL_BASIS`` / ``FIBER_INDEX`` so ONE composite
    #: code path serves both.
    _observable_map_class = GBObservableFiberBasis

    #: Sampling-basis column attributes the observable map needs on this
    #: branch. GB requires all four (an 8-column ``(A, fdot)`` basis has
    #: none of them and must keep the legacy draw); the VGB restriction
    #: pins ``f0``/``Mc`` per leaf and so requires only ``dist``/``r``.
    _observable_required_cols = ("_dist_col", "_mc_col", "_fdot_astro_col",
                                 "_f0_col")

    def _inmodel_kind(self) -> str:
        """Which in-model proposal this branch runs (env-selected).

        A per-branch hook rather than a direct module-function call: the VGB
        move reads ``VGB_INMODEL_PROPOSAL`` (whose kinds differ), and the
        composite code path below must not have to know which branch it is
        serving.

        GB reads ``GB_INMODEL_PROPOSAL`` through
        :func:`_inmodel_proposal_kind` (``GB_INMODEL_OBSERVABLE_BASIS``, when
        set, wins); the 9mo / 12mo launchers export ``observable``.

        Returns:
            str: ``"observable"`` or ``"legacy"`` (GB); the VGB override
            returns its own kinds.
        """
        return _inmodel_proposal_kind()

    def _obs_eigen_mode(self) -> str:
        """``off`` / ``axis`` / ``full`` for this branch's eigen knob.

        GB reads ``GB_INMODEL_OBSERVABLE_EIGEN`` (default and launchers
        ``axis``); VGB overrides with ``VGB_INMODEL_OBSERVABLE_EIGEN``. Part
        of the chol-cache key (:meth:`_chol_cache`).

        Returns:
            str: ``"off"``, ``"axis"`` or ``"full"``.
        """
        return _observable_eigen_mode()

    def _observable_leaf_kw(self, band_sorter, source_ids):
        """``{"leaf_inds": ...}`` on a per-leaf-fill branch, else ``{}``.

        Derived exactly as the working scoring path and
        :meth:`_compute_proposal_cholesky` derive it
        (``band_sorter.leaf_inds[ids]``; the 2026-09-15 job-501 fix). EMPTY
        for GB, whose fills are scalar -- so the GB calls below pass no new
        kwarg at all and stay byte-identical.

        Args:
            band_sorter (BandSorter or None): The propose's sorter.
            source_ids (xp.ndarray): Sorter rows of the drawn sources.

        Returns:
            dict: ``{}`` or ``{"leaf_inds": ...}``.
        """
        if not getattr(self, "_per_leaf_fill", False) or band_sorter is None:
            return {}
        return {"leaf_inds": band_sorter.leaf_inds[source_ids]}

    def _observable_map(self):
        """Cached ``y <-> z`` map; ``None`` when the basis is ineligible.

        ``Tobs = 1.0 / self.df``, **never** ``self._basis_settings.Tobs``:
        the latter does not exist on ``FDSettings`` and an unconditional
        read has already broken every FD-domain GB flow once. It is
        snapshotted into the map here so nothing downstream can re-read
        it -- and by the determinant result a stale ``Tobs`` would cost
        efficiency only, never correctness.

        Built from :attr:`_observable_map_class` (GB:
        :class:`~lisatools.sampling.gb_observable_basis.GBObservableFiberBasis`)
        with ``GB_INMODEL_OBSERVABLE_SHEAR`` (default 0.5; launchers 0.5) and
        fiber coordinate ``Mc``. A construction failure is logged once and
        cached as ineligible (the legacy draw is used from then on).

        Returns:
            object or None: The map instance, or ``None`` when ineligible.
        """
        m = getattr(self, "_observable_map_cache", None)
        if m is not None:
            return None if m is _OBS_MAP_INELIGIBLE else m
        try:
            m = self._observable_map_class(
                self.transform_fn,
                Tobs=1.0 / float(self.df),
                shear=_observable_knob("GB_INMODEL_OBSERVABLE_SHEAR", 0.5),
                fiber_coord="Mc",
            )
        except Exception as exc:
            # Loud ONCE, then cached. Falling back to the legacy draw for
            # a whole run is the failure this warns about; re-warning per
            # block would bury it in the same log it is meant to surface.
            logger.warning(
                "[GB_OBS_BASIS %s] observable-basis proposal unavailable "
                "(%r) -- using the legacy in-model draw", self.name, exc)
            self._observable_map_cache = _OBS_MAP_INELIGIBLE
            return None
        self._observable_map_cache = m
        return m

    def _observable_basis_ready(self) -> bool:
        """Armed AND the basis carries this branch's observable columns.

        Guarded rather than asserted: the 8-column ``(A, fdot)`` basis has
        no ``dist`` / ``Mc`` / ``fdot_astro_ratio`` and must keep the legacy
        draw. The required set is per-branch
        (:attr:`_observable_required_cols`) because the VGB restriction
        pins ``f0`` and ``Mc`` per leaf instead of sampling them -- the GB
        list would reject the very basis the reduced map exists to serve.

        The gate of the observable path in :meth:`_run_in_model_repeats`,
        :meth:`_compute_proposal_cholesky` and
        :meth:`_maybe_observable_proposal`. True for GB and VGB in the
        9mo / 12mo runs.

        Returns:
            bool: True when the observable-basis draw may run.
        """
        return (
            self._inmodel_kind() == "observable"
            and all(getattr(self, c, None) is not None
                    for c in self._observable_required_cols)
            and self._observable_map() is not None
        )

    def _observable_rho_snapshot(self, buffer_obj, ids, n_src):
        """Per-source ``rho = sqrt(h_h)``, snapshotted ONCE per block.

        A CORRECTNESS condition, not a cache. The step scales go as
        ``1/rho``; inside the repeat loop ``h_h_out`` holds the
        CANDIDATE's power rather than the block anchor's, so re-reading it
        there would make the step size depend on the current point. The
        proposal then stops being symmetric and ``factors = Jacobian
        only`` silently stops being true -- with the acceptance rate
        looking perfectly healthy the whole time.

        Scattered by SOURCE ID into a full-length array, because
        :meth:`in_model_proposal` sees ``source_ids`` and not the block's
        slice into them.

        Called once per in-model block by :meth:`_run_in_model_repeats`.
        Unset rows stay NaN (the step-scale reader substitutes a fallback
        rho).

        Args:
            buffer_obj (SubBandBuffer): Bound buffer; ``h_h_out`` holds the
                block anchors' ``<h|h>``.
            ids (xp.ndarray): Sorter rows of the block's sources, aligned
                with ``h_h_out``.
            n_src (int): Sorter length (size of the stored array).
        """
        xp = self.xp
        hh = getattr(buffer_obj, "h_h_out", None)
        if hh is None or ids is None:
            return
        rho = getattr(self, "_obs_rho", None)
        if rho is None or int(rho.shape[0]) != int(n_src):
            # NaN, not zero: an unset row must be DISTINGUISHABLE so the
            # fallback below can spot it. Zero would sail through as an
            # infinite step, which is not a quiet no-op.
            rho = xp.full(int(n_src), xp.nan)
        v = xp.asarray(hh).real.ravel()
        i = xp.asarray(ids).ravel()
        m = min(int(v.shape[0]), int(i.shape[0]))
        if m:
            rho[i[:m]] = xp.sqrt(xp.clip(v[:m], 0.0, None))
        self._obs_rho = rho

    def _observable_step_scales(self, chol, source_ids, ndim):
        """Per-column INTERNAL-basis step scales. ``(n, 9)``.

        **Deliberately takes no ``coords``.** State-dependence belongs in
        the coordinate change, never in the step size; a signature that
        cannot express it is cheaper than remembering not to write it.

        ``(lnA, f_mid, fdot)`` are analytic and go as ``1/rho`` from the
        block snapshot. The five extrinsic columns are shared verbatim
        between the two bases, so their width is the legacy marginal
        ``sqrt(diag(B B^T))`` times ``_proposal_param_scales`` -- exactly
        what the production path would have used. ``Mc`` is prior-set
        because the likelihood is flat along the fiber.

        Knobs: the branch jump multiplier named by :meth:`_obs_jump_knob`
        (code default 1.0; launchers GB 1.5, VGB 1.0) and
        ``GB_INMODEL_OBSERVABLE_MC_STEP`` (fraction of the Mc prior box,
        default 0.05). Per-axis multipliers come from
        :func:`_obs_axis_mult_for`. Without a usable ``chol`` the extrinsic
        widths fall back to a fixed fraction of the prior box.

        Args:
            chol (xp.ndarray or None): The block's proposal factors,
                ``(n, ndim, ndim)``.
            source_ids (xp.ndarray): Sorter rows of the drawn sources.
            ndim (int): Sampled dimension.

        Returns:
            xp.ndarray: Shape ``(n, len(INTERNAL_BASIS))`` step scales in the
            map's internal basis (``(n, 9)`` on the GB basis).
        """
        xp = self.xp
        m = self._observable_map()
        ids = xp.asarray(source_ids).ravel()
        n = int(ids.shape[0])
        rho = getattr(self, "_obs_rho", None)
        if rho is None:
            r = xp.full(n, _OBS_RHO_FALLBACK)
        else:
            r = rho[ids]
            r = xp.where(xp.isfinite(r) & (r > 0.0), r, _OBS_RHO_FALLBACK)

        cols = list(m._extrinsic)
        if (chol is not None and getattr(chol, "ndim", 0) == 3
                and int(chol.shape[0]) == n):
            sc = xp.asarray(self._proposal_param_scales).ravel()
            ex = xp.stack(
                [xp.sqrt((chol[:, c, :] ** 2).sum(axis=-1)) * sc[c]
                 for c in cols], axis=-1)
        else:
            w = self._eigen_axis_widths(ndim)   # generic prior-box reader
            ex = xp.broadcast_to(
                _OBS_PRIOR_STEP_FRAC * xp.asarray([w[c] for c in cols]),
                (n, len(cols)))

        # ``Mc`` as a FRACTION of its prior box: the absolute width of
        # m_chirp_lims is a run setting, and a step quoted in solar masses
        # would silently mean something different in every run. A layout
        # with no ``Mc`` column (the VGB restriction pins it per leaf) has
        # no fiber to step along and never reads this.
        mc_step = 0.0
        if "Mc" in m.INTERNAL_BASIS:
            mc_box = float(self._eigen_axis_widths(ndim)[self._mc_col])
            mc_step = mc_box * _observable_knob(
                "GB_INMODEL_OBSERVABLE_MC_STEP", 0.05)
        return gb_observable_step_scales(
            r, m.Tobs,
            extrinsic_scales=ex,
            mc_step=mc_step,
            jump=_observable_knob(self._obs_jump_knob(), 1.0),
            internal_basis=m.INTERNAL_BASIS,
            axis_mult=_obs_axis_mult_for(
                self, source_ids, len(m.INTERNAL_BASIS)),
        )

    def _obs_jump_knob(self) -> str:
        """Env name for this branch's observable-step multiplier.

        Split GB/VGB 2026-09-19. This method is on the SHARED base, so a
        single ``GB_INMODEL_OBSERVABLE_JUMP`` used to scale the VGB step
        too -- the silent-coupling anti-pattern this file already refuses
        elsewhere (see ``_rj_amp_maximize_on``). It bit immediately: under
        ``*_INMODEL_OBSERVABLE_EIGEN=axis`` the two branches landed on
        OPPOSITE sides of the optimum in the same run -- GB over-accepting
        at 0.71 (steps too small) while VGB sat at a healthy 0.26-0.43 --
        so the correction GB needs is the last thing VGB wants.

        Defaults are identical (1.0), so an unset VGB knob reproduces the
        old shared behaviour exactly; only an explicit GB-side change now
        stops at the GB branch.

        Returns:
            str: ``"GB_INMODEL_OBSERVABLE_JUMP"`` here; the VGB move returns
            ``"VGB_INMODEL_OBSERVABLE_JUMP"``.
        """
        return "GB_INMODEL_OBSERVABLE_JUMP"

    def _observable_stash_gamma_z(self, info_y, coords, s, ids, n_src,
                                  leaf_inds=None):
        """Information matrix congruenced into the OBSERVABLE basis z.

        ``Gamma_z = M^T Gamma_x M`` with ``M = dx/dz`` (the
        ``from_internal`` Jacobian -- pure transform algebra, no waveform,
        so none of the grid-quantization hazards of engine-side
        derivatives) and ``Gamma_x = diag(1/s) info_y diag(1/s)`` undoing
        the fdot conditioning of the y congruence. Scattered by SOURCE ID
        like the rho snapshot; consumed once per block by
        :meth:`_observable_eigen_prepare`.

        ``leaf_inds`` is REQUIRED when the map pins per-leaf constants (the
        VGB restriction: a row mapped with another leaf's f0/Mc is a
        different physical source); ``None`` leaves the GB calls
        byte-identical (empty-kwarg guard, no new kwarg at all).

        Called by :meth:`_compute_proposal_cholesky` whenever the
        observable eigen mode is not ``off`` (``axis`` in the 9mo / 12mo
        runs) and :meth:`_observable_basis_ready` holds. Stored in
        ``_obs_gamma_z``, shape ``(n_src, nz, nz)``,
        NaN-filled for rows never written.

        Args:
            info_y (xp.ndarray): Conditioned information matrices,
                ``(n, ndim, ndim)``.
            coords (xp.ndarray): The sources' sampling-basis rows,
                ``(n, ndim)``.
            s (xp.ndarray): Per-column conditioning scales, ``(ndim,)``.
            ids (xp.ndarray): Sorter rows of the sources.
            n_src (int): Sorter length.
            leaf_inds (xp.ndarray, optional): Per-row leaf indices (VGB).
                Default ``None``.
        """
        xp = self.xp
        m = self._observable_map()
        n, ndim = coords.shape
        _lk = {} if leaf_inds is None else {"leaf_inds": leaf_inds}
        z = m.to_internal(coords, **_lk)
        # Per-column central-difference steps: relative, with per-column
        # ABSOLUTE floors (the fdot column lives at ~1e-16; the angle
        # columns are pure passthrough in both maps, so a tiny h is exact
        # there). Keyed by the map's own coordinate NAMES -- a positional
        # list sliced to ndim hands a REDUCED layout the 9-column floors
        # (the VGB fdot column would inherit f_mid's 1e-6 and its
        # derivative would come out pure roundoff). The chain-rule
        # invariance tests in tests/test_gb_observable_eigen.py and
        # tests/test_vgb_observable_basis.py are the guard on these choices.
        floors = xp.asarray([
            OBSERVABLE_CD_FLOORS.get(nm, OBSERVABLE_CD_FLOOR_DEFAULT)
            for nm in m.INTERNAL_BASIS])
        ndim_z = int(z.shape[1])
        M = xp.zeros((n, ndim, ndim_z))
        for i in range(ndim_z):
            h = 1e-6 * xp.maximum(xp.abs(z[:, i]), floors[i])
            up = z.copy()
            dn = z.copy()
            up[:, i] = up[:, i] + h
            dn[:, i] = dn[:, i] - h
            dx = (xp.asarray(m.from_internal(up, template=coords, **_lk))
                  - xp.asarray(m.from_internal(dn, template=coords, **_lk)))
            M[:, :, i] = dx / (2.0 * h)[:, None]
        s_inv = 1.0 / xp.asarray(s).ravel()
        gamma_x = info_y * s_inv[None, :, None] * s_inv[None, None, :]
        gamma_z = xp.einsum("nai,nab,nbj->nij", M, gamma_x, M)
        store = getattr(self, "_obs_gamma_z", None)
        if (store is None or int(store.shape[0]) != int(n_src)
                or int(store.shape[-1]) != ndim_z):
            store = xp.full((int(n_src), ndim_z, ndim_z), xp.nan)
        store[xp.asarray(ids).ravel()] = gamma_z
        self._obs_gamma_z = store

    def _observable_eigen_prepare(self, chol, ids, n_src):
        """Once-per-block eigen table in z, frozen across the repeats.

        Whiten ``Gamma_z`` by the SAME step scales the diagonal path
        uses (so a diagonal matrix reproduces the diagonal proposal
        exactly), eigen-decompose with the Mc fiber projected out EXACTLY
        (``t_fiber = e_Mc`` -- the analytic manifold is a coordinate axis
        in this basis), cap the whitened widths, and un-whiten. The table
        column k is ``sigma_k * a_k`` in z units. Frozen for the block =>
        the draw stays symmetric and ``factors`` stay the plain
        observable log-Jacobian.

        Called once per in-model block by :meth:`_run_in_model_repeats`
        (eigen mode not ``off``). Whitened widths are capped at
        ``GB_INMODEL_OBSERVABLE_EIGEN_SMAX`` (default 10.0; unset in the
        launchers). Stored in ``_obs_eigen_table``, shape
        ``(n_src, nz, nz)``; rows whose ``Gamma_z`` is not finite stay NaN
        and take the diagonal draw. No-op before any ``Gamma_z`` was stashed.

        Args:
            chol (xp.ndarray or None): The block's proposal factors.
            ids (xp.ndarray): Sorter rows of the block's sources.
            n_src (int): Sorter length.
        """
        xp = self.xp
        gz_store = getattr(self, "_obs_gamma_z", None)
        if gz_store is None:
            return
        m = self._observable_map()
        ids_x = xp.asarray(ids).ravel()
        gz = gz_store[ids_x]
        ndim = int(gz.shape[-1])
        ok = xp.isfinite(gz.reshape(gz.shape[0], -1)).all(axis=1)
        w = xp.asarray(self._observable_step_scales(chol, ids, ndim))
        gw = gz * w[:, :, None] * w[:, None, :]
        gw = xp.where(ok[:, None, None], gw,
                      xp.broadcast_to(xp.eye(ndim), gw.shape))
        # No fiber in a layout whose ``Mc`` is pinned (the VGB restriction):
        # ``t_fiber=None`` is eigen_axis_set's own generic branch -- plain
        # eigenvectors of the whitened matrix, nothing projected out, no
        # last-column fiber axis.
        t_fiber = None
        if m.FIBER_INDEX is not None:
            t_fiber = xp.zeros((int(gw.shape[0]), ndim))
            t_fiber[:, m.FIBER_INDEX] = 1.0
        smax = _observable_knob("GB_INMODEL_OBSERVABLE_EIGEN_SMAX", 10.0)
        axes_w, sig_w = _eigen_axis_set_generic(
            gw, t_fiber=t_fiber, sigma_max=smax)
        # table column = sigma_z_k * axis_z_k; the normalize/rescale of the
        # un-whitening cancels in the product: w*a_w*sigma_w exactly.
        table = (w[:, :, None] * axes_w) * sig_w[:, None, :]
        store = getattr(self, "_obs_eigen_table", None)
        if (store is None or int(store.shape[0]) != int(n_src)
                or int(store.shape[-1]) != int(ndim)):
            store = xp.full((int(n_src), ndim, ndim), xp.nan)
        store[ids_x] = xp.where(ok[:, None, None], table,
                                xp.full_like(table, xp.nan))
        self._obs_eigen_table = store

    def _observable_proposal(self, coords, chol, source_ids,
                             leaf_inds=None):
        """One composite observable step. ``(new_coords, factors)``.

        The 8 observable components and the ``Mc`` fiber component come
        from ONE draw, so the fiber ride costs zero extra likelihood
        calls -- it travels inside a scoring call that happens anyway,
        and along it ``delta_ll == 0`` analytically, so the tempered
        acceptance reduces to the prior ratio at every rung with no
        special-casing. Making it an alternative BRANCH instead would
        need a "skip the scoring call" path, which
        ``_resolve_inmodel_repeats`` forbids (fixed budgets keep the
        rigid chunk shapes CUDA-graph capture needs) and which would
        leave ``h_h_out`` / ``d_h_out`` stale for the SNR clamp.

        THE in-model draw of the 9mo / 12mo GB and VGB moves (reached
        through :meth:`_maybe_observable_proposal` from
        :meth:`in_model_proposal` and the VGB override). Eigen mode
        ``axis`` (the launcher setting) draws one table axis per row,
        excluding the pure-fiber axis while
        ``GB_INMODEL_OBSERVABLE_FIBER_WEIGHT`` is 0 (default and
        launchers), and records the pick for the per-axis census; ``full``
        draws a correlated step over all axes; rows without a finite table
        (or mode ``off``) take the diagonal draw scaled by
        :meth:`_observable_step_scales`. The fiber (Mc) component is then
        multiplied by the fiber weight.

        Args:
            coords (xp.ndarray): Current sampling-basis rows, ``(n, ndim)``.
            chol (xp.ndarray or None): The block's proposal factors.
            source_ids (xp.ndarray): Sorter rows of the drawn sources.
            leaf_inds (xp.ndarray, optional): Per-row leaf indices (VGB).
                Default ``None``.

        Returns:
            tuple[xp.ndarray, xp.ndarray]: ``(new_coords, factors)``: the
            proposed rows, same shape as ``coords``, and the per-row log
            proposal factor (the map's log-Jacobian), 1-D float64,
            device-resident.
        """
        xp = self.xp
        m = self._observable_map()
        _lk = {} if leaf_inds is None else {"leaf_inds": leaf_inds}
        z = m.to_internal(coords, **_lk)
        scales = self._observable_step_scales(chol, source_ids,
                                              int(coords.shape[1]))
        # OBSERVABLE + EIGENBASIS (GB_INMODEL_OBSERVABLE_EIGEN /
        # VGB_INMODEL_OBSERVABLE_EIGEN, user rulings 2026-09-14/15): draw
        # along the block-frozen eigen table in z when a row has one; rows
        # without a table (or knob off) take the diagonal draw below,
        # byte-identical to the pre-eigen path INCLUDING the RNG stream
        # (the off branch executes exactly the old statements).
        dz = None
        _mode = self._obs_eigen_mode()
        if _mode != "off":
            _tab_store = getattr(self, "_obs_eigen_table", None)
            if _tab_store is not None:
                _ids_x = xp.asarray(source_ids).ravel()
                T = _tab_store[_ids_x]
                nrow, ndim_z = z.shape
                ok = xp.isfinite(T.reshape(int(nrow), -1)).all(axis=1)
                if bool(ok.any()):
                    _fw = _observable_knob(
                        "GB_INMODEL_OBSERVABLE_FIBER_WEIGHT", 0.0)
                    T_safe = xp.where(ok[:, None, None], T,
                                      xp.zeros_like(T))
                    if _mode == "axis":
                        # the LAST table column is the pure-fiber axis
                        # (prepare sorts it there); drop it from the picks
                        # when the fiber weight is 0. A FIBERLESS layout
                        # (Mc pinned) has no such column, so every axis
                        # stays in the pick set.
                        naxes = int(ndim_z) - (
                            1 if (_fw == 0.0 and m.FIBER_INDEX is not None)
                            else 0)
                        pick = xp.asarray(
                            np.random.randint(0, naxes, size=int(nrow)))
                        _zz = xp.asarray(xp.random.randn(int(nrow)))
                        dz_e = (T_safe[xp.arange(int(nrow)), :, pick]
                                * _zz[:, None])
                        # PER-AXIS CENSUS HOOK. One axis per row is
                        # drawn here and nowhere else, so the index is
                        # only knowable at this point -- the legacy
                        # infomat path records ``_last_axis_pick`` the
                        # same way. ``ok`` rides along because rows
                        # without a table fall back to the diagonal
                        # draw and must not be attributed to an axis.
                        # ``|zz|`` is the step in the axis's OWN unit
                        # (whitened widths), which is what a per-axis
                        # multiplier scales.
                        self._last_obs_axis_pick = pick
                        self._last_obs_axis_ok = ok
                        self._last_obs_axis_absz = xp.abs(_zz)
                    else:  # "full": joint correlated step, all axes
                        _rnd = xp.asarray(
                            xp.random.randn(int(nrow), int(ndim_z)))
                        dz_e = xp.einsum("nij,nj->ni", T_safe, _rnd)
                        # No single axis to attribute to; clear so the
                        # census cannot reuse a previous repeat's pick.
                        self._last_obs_axis_pick = None
                    dz_diag = xp.asarray(
                        xp.random.randn(*z.shape)) * scales
                    dz = xp.where(ok[:, None], dz_e, dz_diag)
        if dz is None:
            dz = xp.asarray(xp.random.randn(*z.shape)) * scales
            self._last_obs_axis_pick = None
        # Fiber weight defaults to 0.0 at first arming: the change under
        # test is the 8-observable step, and ``gb_ridge_gibbs`` already
        # supplies fiber mixing on the main state for free. Independent
        # A/B rather than a coupled one. (On the eigen path the non-fiber
        # axes are exactly Mc-free by the fiber projection, so this
        # multiplier only guards the last-axis / full-mode Mc component.)
        # No-op guard for a FIBERLESS map: there is no Mc column to weight.
        if m.FIBER_INDEX is not None:
            dz[:, m.FIBER_INDEX] = dz[:, m.FIBER_INDEX] * _observable_knob(
                "GB_INMODEL_OBSERVABLE_FIBER_WEIGHT", 0.0)
        new = m.from_internal(z + dz, template=coords, **_lk)
        # ``factors`` MUST be device-resident, float64, C-contiguous, 1-D.
        # ``_imk_layout_problem`` checks dtype and contiguity only, and
        # ``cupy.float64 is numpy.float64``, so a HOST array passes the
        # gate and is then dereferenced as a device pointer: garbage
        # acceptance, no exception, plausible-looking chains.
        factors = xp.ascontiguousarray(
            xp.asarray(m.factors(coords, new, **_lk)).ravel(),
            dtype=xp.float64)
        return new, factors

    def _compute_proposal_cholesky(self, model, band_sorter, ids, slots=None,
                                   buffer_obj=None):
        """Batched Cholesky of the inverse information matrix for ``ids``.

        Domain-symmetric through the fast computation objects:
        FD -> :meth:`GBFDComputations.information_matrix`,
        WDM -> :meth:`GBWDMComputations.information_matrix` (both against the
        parent inverse-covariance rows keyed by walker; the legacy
        SharedMemory ``gb.information_matrix`` path is retired).

        The information matrix comes back in PHYSICAL parameter space; it is
        mapped to the SAMPLING basis by the exact congruence
        ``Gamma_y = J^T Gamma_x J`` with the numerical, per-source FULL
        Jacobian ``J[a, i] = d x[test_inds[a]] / d y_i`` of the transform
        container, then inverted and factorized. The result is the
        information matrix the sampler actually needs -- curvature with
        respect to the sampled coordinates -- and it is what a direct
        second-difference of ``lnL(x(y))`` in ``y`` returns, to the accuracy
        of the physical kernel itself.

        Not used by pure-stretch moves (``use_info_mat_proposal=False``,
        e.g. a VGB move under ``VGB_INMODEL_PROPOSAL=stretch``; the default
        ``observable`` / ``eigen`` VGB kinds DO use it); the fdot
        conditioning column is resolved from the transform container's input
        basis (``self._fdot_col``).

        Returns a per-axis eigen table instead of the joint factor when
        :meth:`_eigen_axes_from_info` produces one (GB with
        ``GB_INMODEL_EIGEN_AXIS=1``, or VGB's ``eigen_axis_generic_ok``):
        same shape, column ``k`` holding ``sigma_k * a_k``. Otherwise the
        factor is ``V diag(lambda^-1/2)`` of the eigendecomposition of the
        sampling-basis information matrix, with the eigenvalues floored at
        ``1e-10`` of the largest. Side effects: sets
        ``_proposal_param_scales`` (fdot conditioning), stashes ``Gamma_z``
        for the observable eigen table (:meth:`_observable_stash_gamma_z`)
        when that mode is on, checks the info-matrix route cost
        (:meth:`_infomat_route_check`), and frees the CuPy pool when
        ``GB_INFOMAT_MEMPOOL_FREE=1`` (code default 0; the 9mo / 12mo
        launchers export 1). Callers:
        :meth:`_proposal_cholesky` (direct path),
        :meth:`_refresh_infomat_table`, and the ``GB_CHOL_CACHE`` refresh /
        miss paths in :mod:`.gb_chol_cache`.

        Args:
            model (eryn.model.Model): Carries the parent ACA
                (``analysis_container_arr``).
            band_sorter (BandSorter): The propose's sorter.
            ids (xp.ndarray): Sorter rows of the sources.
            slots (xp.ndarray, optional): Buffer slots aligned with ``ids``;
                enables the sig-het info-matrix route. Default ``None``.
            buffer_obj (SubBandBuffer, optional): Forwarded as the router's
                slot holder. Default ``None``.

        Returns:
            xp.ndarray: Shape ``(n, ndim, ndim)`` proposal factors in the
            conditioned sampling basis ``y = x / s``.
        """
        xp = self.xp
        coords = band_sorter.coords[ids]
        n_src, ndim = coords.shape
        # PER-LEAF FILLS. A vgb-style container holds one fill dict per leaf
        # (that catalogue source's pinned f0/sky), so every transform call
        # on this path must say which leaf each ROW belongs to -- the
        # container RAISES otherwise. Omitting it took the whole vgb eigen
        # proposal down to stretch on its first cluster run (6mo job 501,
        # 2026-09-15), and the warn-once degrade made it a single log line.
        # Derived exactly as the working scoring path derives it (see the
        # ``band_sorter.leaf_inds[ids]`` uses around the buffer calls); empty
        # for GB, whose fills are scalar, so those calls are unchanged.
        _leaf_kw = ({"leaf_inds": band_sorter.leaf_inds[ids]}
                    if self._per_leaf_fill else {})
        params_phys = self.transform_fn.both_transforms(
            coords, xp=cp, **_leaf_kw)
        _test_inds = self._infomat_phys_inds()
        walker_inds = band_sorter.walker_inds[ids].astype(xp.int32)

        # Route the Fisher matrix per shard: the comp is single-shard by
        # contract, but ``model.analysis_container_arr`` may span GPUs (the
        # noise_index rows can live on different devices). Single-shard /
        # CPU holders pass straight through.
        _info_comp = (
            self.gb_fd_comp
            if isinstance(self._basis_settings, FDSettings)
            else self.gb_wdm_comp
        )
        # Sub-spans: ``inmodel_cholesky`` was 84% of the overnight_v5
        # iteration and lumps three very different costs together (the
        # information-matrix kernel, the numerical Jacobian, and the
        # eigendecomposition). Split them so the next run attributes it.
        # The sig-het fast route (SIGHET_INFOMAT) scores through get_ll_wdm
        # against the in-model reference, and while that reference is live
        # ``data_index`` means the per-source BUFFER SLOT -- not the walker.
        # Raw comps take no such argument, so it goes only to the sig-het
        # wrapper (identified by its ``.chunked`` delegate, the same idiom
        # _fstat_NM uses). Without slots the wrapper falls back to chunked,
        # which is what the shared-table caller wants.
        _di = {}
        if slots is not None and hasattr(_info_comp, "chunked"):
            _di["data_index"] = xp.asarray(slots, dtype=xp.int32)
            if buffer_obj is not None:
                # Slot-space routing (sig-het fast leg): the reference
                # stash lives on the BUFFER's per-device comp replicas,
                # keyed intra-shard -- the router needs the buffer to
                # partition slots coherently on multi-shard runs.
                # Ignored by the router on single-shard buffers.
                _di["slot_holder"] = buffer_obj

        _tm = getattr(self, "_prop_timer", None)
        _t_im0 = time.perf_counter()
        with _tspan(_tm, "infomat_kernel"), infomat_engine_env(_info_comp):
            info_phys = _RoutedBandEngine.route_information_matrix(
                _info_comp, model.analysis_container_arr, params_phys,
                inds=_test_inds, noise_index=walker_inds, **_di,
            )
        # ROUTE INDICATOR. The fall-through to the chunked delegate is
        # SILENT -- unlike the F-stat route, nothing warns -- and it costs
        # ~46 ms/source against ~2.4 ms on the sig-het route (faster still
        # under v5). That invisibility is what burned the overnight_v5 run:
        # it asked for v5, ``inmodel_cholesky`` was 84% of the iteration,
        # and no log line could show whether sig-het was ever reached. The
        # per-source cost is the only available detector, so make it one.
        self._infomat_route_check(
            time.perf_counter() - _t_im0, int(params_phys.shape[0]),
            fast_wired=bool(_di), comp=_info_comp)

        # Conditioning scales for the sampling basis (fdot spans ~1e-13 in
        # sampled units; without the rescale the information matrix inversion is
        # ill-conditioned). The proposal draws in the rescaled coordinates
        # y = x / s and maps back with * s (see in_model_proposal).
        s = xp.ones(ndim)
        if self._fdot_col is not None:
            s[self._fdot_col] = self._fdot_scale
        self._proposal_param_scales = s

        with _tspan(_tm, "infomat_jacobian"):
            J = self._infomat_jacobian(coords, _test_inds, s, **_leaf_kw)

        info_y = xp.einsum("nai,nab,nbj->nij", J, info_phys, J)
        if getattr(self, "infomat_add_prior", False):
            info_y = info_y + xp.diag(self._prior_information(ndim) * s * s)[None]

        # OBSERVABLE + EIGENBASIS: pull the same information matrix into
        # the internal observable basis while it is in hand (a from_internal
        # Jacobian + one einsum -- no extra engine work). Consumed once per
        # block by _observable_eigen_prepare at the rho-snapshot point.
        if (self._obs_eigen_mode() != "off"
                and self._observable_basis_ready()):
            with _tspan(_tm, "infomat_obs_eigen"):
                self._observable_stash_gamma_z(
                    info_y, coords, s, ids,
                    int(band_sorter.inds.shape[0]), **_leaf_kw)

        # Opt-in only (perf, 2026-08-15): this sat INSIDE the per-block
        # info-matrix path, so every in-model block paid a full CuPy pool
        # release -- cudaFree/cudaMalloc churn for every allocation that
        # follows (same rationale as GB_MEMPOOL_FREE_EACH_ROUND). The
        # per-unit / per-proposal frees remain unconditional.
        if os.environ.get("GB_INFOMAT_MEMPOOL_FREE", "0") == "1":
            self.mempool.free_all_blocks()
        # Robust inverse-information-matrix factor: near-zero-SNR (prior-drawn) sources
        # give (numerically) singular information matrices. Eigendecompose and clamp the
        # spectrum to a relative floor; B = V diag(lambda^-1/2) satisfies
        # B B^T = inv(info) and is all the Gaussian proposal needs (the
        # proposal shape only -- M-H corrects).
        # GB_INMODEL_EIGEN_AXIS: replace the joint V diag(lambda^-1/2) draw
        # with a per-axis set. The return SHAPE is unchanged -- column k
        # holds ``sigma_k * a_k`` -- so every caller (including the
        # ``chol[sl]`` slicing in the repeat loop) works untouched; only
        # ``in_model_proposal`` reads it differently, picking one column
        # instead of contracting all of them against a normal draw.
        if ((self._eigen_axis_ready()
                and int(self._eigen_axis_min_dim) <= int(ndim))
                or getattr(self, "eigen_axis_generic_ok", False)):
            with _tspan(_tm, "infomat_eigen_axis"):
                _eigen_tab = self._eigen_axes_from_info(info_y, coords, ndim)
            if _eigen_tab is not None:
                return _eigen_tab

        with _tspan(_tm, "infomat_eigh"):
            evals, evecs = xp.linalg.eigh(info_y)
            floor = 1e-10 * xp.maximum(
                xp.abs(evals).max(axis=-1, keepdims=True), 1e-300
            )
            evals = xp.maximum(xp.abs(evals), floor)
            chol = evecs / xp.sqrt(evals)[:, None, :]
        # NOTE(2026-08-17): fdot_astro_ratio used to be zeroed out here --
        # ``chol[:, self._fdot_astro_col, :] = 0.0`` -- on the reasoning that
        # it is likelihood-degenerate with Mc. It is not: Mc drives the
        # AMPLITUDE as well as fdot, so only the DIAGONAL Jacobian above made
        # r look flat (its test_inds target is the dead fddot slot, hence
        # identically zero curvature, hence an eigen-floored garbage jump
        # that had to be suppressed). Under the full congruence r recovers
        # its true curvature exactly -- verified against a direct
        # sampling-basis second-difference matrix in
        # tests/test_gb_infomat_basis.py -- so the freeze is retired and r is
        # proposed like every other column.
        #
        # The 9-column basis is still over-parameterized: (dist, Mc, r) enter
        # the waveform only through (A, fdot), so ONE direction is exactly
        # flat and the eigen-floor above sets the step along it. That step is
        # 1e5 * (the tightest posterior width), which for GBs is set by f0 --
        # ~0.1 in sampled units at SNR 20 over 3 months, and smaller as SNR
        # or Tobs grow. It is only large for near-zero-SNR prior draws, where
        # the jump is rejected anyway.
        return chol

    def _doppler_jump_should_fire(self, coords) -> bool:
        """1-in-N gate for the sky-Doppler jump kind (search-only, default off).

        ``GB_DOPPLER_JUMP_EVERY`` (0 = off). Per-call 1/N draw (restart-safe --
        no persisted counter, unlike a deterministic cadence); confined to
        search moves so the factors=0 (search-waiver) proposal never enters PE.

        Evaluated on every :meth:`in_model_proposal` call; the knob is unset
        in the 9mo / 12mo launchers, so it returns False there.

        Args:
            coords (xp.ndarray or None): The rows about to be proposed.

        Returns:
            bool: True when this call should draw the Doppler jump.
        """
        try:
            n = int(os.environ.get("GB_DOPPLER_JUMP_EVERY", "0"))
        except ValueError:
            n = 0
        if n <= 0 or "search" not in self.name:
            return False
        if coords is None or int(getattr(coords, "shape", (0,))[0]) == 0:
            return False
        return bool(np.random.rand() < (1.0 / float(n)))

    # TODO check: keep/remove/document -- only _doppler_jump_proposal; GB_DOPPLER_JUMP_EVERY unset (default 0, launchers)
    def _doppler_orbit_window(self):
        """Cached ``(v_over_c, times)`` over the observation window from the
        run's orbit configured grid (ICRS, aligned to data_t0 by the engine).

        ``(None, None)`` if no orbit is available -- the jump then no-ops. The
        window is subsampled to <=240 points (the annual Doppler is slow).
        """
        cache = getattr(self, "_doppler_orbit_cache", None)
        if cache is not None:
            return cache
        orb = (self._proposal_orbits if self._proposal_orbits is not None
               else getattr(self.gb, "orbits", None))
        vc = tt = None
        try:
            if orb is not None:
                t = np.asarray(_to_numpy(orb.t), dtype=float)
                v = np.asarray(_to_numpy(orb.v), dtype=float)   # (N,3sc,3) m/s
                cen = v.mean(axis=1) if v.ndim == 3 else v       # (N,3) center
                N = t.shape[0]
                idx = np.unique(np.linspace(0, N - 1, min(N, 240)).astype(int))
                from ....utils.constants import C_SI as _C_SI
                vc = self.xp.asarray(cen[idx] / _C_SI)
                tt = self.xp.asarray(t[idx] - float(t[idx][0]))
        except Exception as exc:
            logger.warning("%s: Doppler-jump orbit window unavailable (%s); "
                           "jump no-ops.", self.name, str(exc)[:80])
            vc = tt = None
        self._doppler_orbit_cache = (vc, tt)
        return self._doppler_orbit_cache

    # TODO check: keep/remove/document -- search-only sky-Doppler alias jump; needs GB_DOPPLER_JUMP_EVERY>0 (default 0, unset in launchers)
    def _doppler_jump_proposal(self, coords):
        """Sky-Doppler jump proposal -> ``(new_coords, factors=0)``.

        Draws a symmetric large sky step (annulus: mode-sized magnitude, random
        direction, small spread -- not pinned to any target fdot), maps it to
        the compensating (f0, fdot) that preserve the observed Doppler track,
        and writes the sampling-basis coords (f0 mHz col 1; alpha col 6;
        sin_delta col 7; fdot ratio col 8 via ``fdot = fdot_gr*(1+r)``). Mc
        (col 2) is unchanged. factors=0 (search waiver).
        """
        from ....sampling.gb_observable_basis import (
            fdot_gr, sky_doppler_alias_jump_batch)
        xp = self.xp
        n = coords.shape[0]
        vc, tt = self._doppler_orbit_window()
        if vc is None:
            return coords.copy(), xp.zeros(n)
        f0_hz = coords[:, 1] * 1e-3
        mc = coords[:, 2]
        r = coords[:, 8]
        al = coords[:, 6]
        sd = coords[:, 7]
        fdot = fdot_gr(f0_hz, mc) * (1.0 + r)
        try:
            scale = float(os.environ.get("GB_DOPPLER_SKY_SCALE", "0.5"))
        except ValueError:
            scale = 0.5
        ang = xp.asarray(np.random.rand(n) * (2.0 * np.pi))
        mag = xp.asarray(scale * (1.0 + 0.25 * np.random.randn(n)))
        step = xp.stack([mag * xp.cos(ang), 0.5 * mag * xp.sin(ang)], axis=-1)
        f0n, fdn, aln, sdn = sky_doppler_alias_jump_batch(
            f0_hz, fdot, al, sd, sky_step=step, v_over_c=vc, times=tt)
        new = coords.copy()
        new[:, 1] = f0n * 1e3
        new[:, 6] = aln
        new[:, 7] = xp.clip(sdn, -1.0, 1.0)
        new[:, 8] = fdn / xp.maximum(fdot_gr(f0n, mc), 1e-300) - 1.0
        new = self.periodic.wrap(
            {self.branch_name: new[:, None, :]}, xp=xp)[self.branch_name][:, 0]
        return new, xp.zeros(n)

    def _maybe_observable_proposal(self, coords, chol, band_sorter,
                                   source_ids):
        """The composite observable step, or ``None`` when not armed.

        ONE entry point for every branch: the GB default path and the VGB
        move call this, so the leaf-index derivation, the ``_last_im_kind``
        label and the proposal itself exist once. ``None`` means "not
        armed for this branch" and the caller falls through to its own
        legacy component.

        Args:
            coords (xp.ndarray): Current sampling-basis rows, ``(n, ndim)``.
            chol (xp.ndarray or None): The block's proposal factors.
            band_sorter (BandSorter): The propose's sorter (leaf indices for
                VGB).
            source_ids (xp.ndarray): Sorter rows of the drawn sources.

        Returns:
            tuple[xp.ndarray, xp.ndarray] or None: ``(new_coords, factors)``
            from :meth:`_observable_proposal`, or ``None`` when
            :meth:`_observable_basis_ready` is False.
        """
        if not self._observable_basis_ready():
            return None
        self._last_im_kind = "obs_basis"
        return self._observable_proposal(
            coords, chol, source_ids,
            **self._observable_leaf_kw(band_sorter, source_ids))

    def in_model_proposal(self, coords, chol, band_sorter, source_ids, model):
        """Default in-model proposal: group-stretch / info-matrix mix.

        Overridable hook: subclasses provide other proposal components with
        the same ``(new_coords, factors)`` contract (``factors`` are the
        detailed-balance log-factors, zero for symmetric proposals).

        Group stretch is only allowed once the move has completed at least
        one full pass (``self.time >= 1``) and the cold-chain friend table
        exists; it is then drawn with probability ``stretch_probability``
        per repeat round (the info-matrix Cholesky jump otherwise).

        When ``GB_INMODEL_PROPOSAL=observable`` this becomes THE in-model
        proposal for every GB draw and the two legacy components below are
        not reached at all. That is deliberate: for GB,
        ``stretch_probability`` defaults to 0.0, so ``infomat`` is in
        practice the only one of them that ever runs -- and it is the
        measured-broken one (67% cold acceptance against a ~23% 9-D
        optimum, soft directions crushed 95-645x by a relative eigen-floor
        that is not scale-invariant in this basis, and an ``f0`` derivative
        34% wrong). ``GB_INMODEL_PROPOSAL=legacy`` reverts, which is what
        makes a same-seed comparison against the v7 baseline possible.

        Order of the branches: the sky-Doppler jump when
        :meth:`_doppler_jump_should_fire` (``GB_DOPPLER_JUMP_EVERY``, off);
        with the two-group prior, in ``GB_TWO_GROUP_STEP_FRACTION`` (0.2) of the
        repeats, :meth:`~lisatools.sampling.gb_two_groups.TwoGroupPrior.step`;
        the observable step (:meth:`_maybe_observable_proposal`, the 9mo /
        12mo path); group stretch; else the info-matrix jump
        ``coords + jump_factor * dy * s`` with ``dy`` the factor contracted
        with a normal draw (or one eigen-axis column when
        :meth:`_eigen_axis_ready`). The branch taken is recorded in
        ``_last_im_kind`` for the [GB_ACCEPT] per-kind census. Called once
        per repeat by :meth:`_run_in_model_repeats`; VGB overrides it.

        Args:
            coords (xp.ndarray): Current sampling-basis rows, ``(n, ndim)``.
            chol (xp.ndarray or None): The block's proposal factors
                (required on the info-matrix branch).
            band_sorter (BandSorter): The propose's sorter (friend table,
                leaf indices).
            source_ids (xp.ndarray): Sorter rows of the drawn sources.
            model (eryn.model.Model): Supplies the random state of the
                group-stretch draw.

        Returns:
            tuple[xp.ndarray, xp.ndarray]: ``(new_coords, factors)``, the
            proposed rows (same shape as ``coords``) and the per-row
            detailed-balance log-factors.
        """
        xp = self.xp
        # Sky-Doppler degeneracy jump (GB_DOPPLER_JUMP_EVERY, default off): a
        # first-class in-model proposal kind, mixed in 1-in-N. It hops a walker
        # to the second (sky-alias) mode by shifting the sky and compensating
        # f0/fdot to preserve the observed Doppler track -- the mode-jump the
        # local observable step cannot make. SEARCH-ONLY (factors=0; the map is
        # only first-order reversible, exact DB would need the sky Jacobian);
        # gated to search moves. See sky_doppler_alias_jump in gb_observable_basis.
        if self._doppler_jump_should_fire(coords):
            self._last_im_kind = "doppler"
            return self._doppler_jump_proposal(coords)
        # A new frequency derivative with a chirp mass that fits it: the one step
        # that changes the group of a binary. Only with the two-group prior.
        groups = two_group_prior(self.gpu_priors.get(self.branch_name))
        if groups is not None and np.random.rand() < _observable_knob(
                "GB_TWO_GROUP_STEP_FRACTION", 0.2):
            self._last_im_kind = "two_groups"
            self._last_obs_axis_pick = None
            return groups.step(coords, xp.random.rand(coords.shape[0], 4), 1.0 / self.df)
        obs = self._maybe_observable_proposal(coords, chol, band_sorter,
                                              source_ids)
        if obs is not None:
            return obs

        use_stretch = (
            self.stretch_probability > 0.0
            and self.time >= 1
            and getattr(band_sorter, "friend_start_inds", None) is not None
            and bool(np.random.rand() < self.stretch_probability)
        )

        self._last_im_kind = "stretch" if use_stretch else "infomat"
        if use_stretch:
            # Friends drawn per source; Eryn's GroupStretchMove supplies the
            # stretch math + (ndim-1)*log(zz) factors through find_friends.
            self._friends_for_stretch = band_sorter.draw_friends(source_ids)
            q, factors = self.get_proposal(
                {self.branch_name: coords[None, :, None, :]},
                model.random,
                s_inds_all={self.branch_name: xp.ones((1, coords.shape[0], 1), dtype=bool)},
            )
            new_coords = q[self.branch_name][0, :, 0, :]
            factors = factors.reshape(-1)
        else:
            # Gaussian jump through the information matrix Cholesky (drawn in the
            # conditioned coordinates y = x / s; mapped back with * s).
            assert chol is not None, (
                "info-matrix branch requires use_info_mat_proposal=True"
            )
            if self._eigen_axis_ready() and chol.shape[-1] >= int(
                    self._eigen_axis_min_dim):
                # Per-axis draw: column k of ``chol`` already holds
                # ``sigma_k * a_k``, so one column times one normal IS the
                # 1-D step. Symmetric along a fixed axis (the basis is built
                # once per block and held across repeats), so ``factors``
                # stays zero exactly as in the joint branch.
                n = chol.shape[0]
                naxes = chol.shape[-1]
                pick = xp.asarray(
                    np.random.randint(0, naxes, size=n))
                _z = xp.random.randn(n)
                dy = chol[xp.arange(n), :, pick] * _z[:, None]
                self._last_axis_pick = pick
                self._last_im_kind = "eigen_axis"
            else:
                _rand = xp.random.randn(*coords.shape)
                dy = xp.einsum("...ij,...j->...i", chol, _rand)
            new_coords = coords + self.jump_factor * dy * self._proposal_param_scales[None, :]
            factors = xp.zeros(coords.shape[0])   # symmetric draw

        return new_coords, factors
