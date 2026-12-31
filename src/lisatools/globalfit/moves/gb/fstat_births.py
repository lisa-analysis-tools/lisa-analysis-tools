"""Candidates for births from the F-statistic: the plan of a fit, the residual it works
on, the fit over several processes, and the distances and angles at its peaks.
"""

from __future__ import annotations

import glob
import hashlib
import os
import time
import logging
from contextlib import contextmanager
import numpy as np
from ....analysiscontainer import shard_lookup_maps
from ....domains import FDSettings
from eryn.state import Branch
from .bands import _RoutedBandEngine

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _bcast_dtype, _to_numpy
from .common import (
    FStatFitSlot,
    _FSTAT_CTR_TABLE_REGISTRY,
    _FSTAT_ENV_FORCED_ROOTS,
    _FSTAT_GRID_REGISTRY,
    _gb_use_distance,
)
from .search_control import _rj_band_shutoff_live_for, fstat_band_min_F_for
from .timing import _tmark_end, _tmark_start

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


# TODO check: keep/remove/document -- no src callers (tests/test_fstat_multiwalker_plan.py only)
def fstat_fit_plan(layout, refs):
    """Map reference walkers onto compute ranks: ``(FStatFitSlot, ...)``.

    THE ONE SPELLING of the W-way split, so the rank -> slot map and the
    box -> rank map cannot drift apart. It reuses
    :func:`lisatools.sampling.fstat_gridfit.split_box_range` -- the same pure
    function stage A and stage B already split with -- rather than deriving
    a second contiguous partition that merely happens to agree today.

    The decomposition is two nested axes: OUTER = the walker (W independent
    fits, one per reference residual), INNER = the existing contiguous range
    split over that walker's ranks. The design is for everything downstream
    to read this object (the reference row's ``owner_rank`` and ``root``,
    ``n_parts`` and the group-local rank index in the comb and stage-B
    runners, the per-slot cache directory, the release order); as of
    2026-10-19 nothing in ``src`` calls it -- the multi-walker F-stat fit is
    not wired and the production epoch fits one reference walker.

    ``needs_bcast`` is per SLOT but must be decided per COMMAND -- see
    :func:`fstat_plan_is_collective`.

    ``layout`` may be ``None`` (single process): one slot per reference, all
    on the head, nothing broadcast.
    """
    from ...communication.ranks import WalkerBlockLayout  # noqa: F401  (typing only)
    from ....sampling.fstat_gridfit import split_box_range

    refs = [int(w) for w in refs]
    if layout is None:
        return tuple(
            FStatFitSlot(i, w, 0, w, (0,), False) for i, w in enumerate(refs)
        )
    ranks = tuple(layout.compute_ranks)
    bounds = split_box_range(0, len(ranks), max(1, len(refs)))
    slots = []
    for i, w in enumerate(refs):
        a, b = (int(x) for x in bounds[i]) if i < len(bounds) else (0, 0)
        group = ranks[a:b] or (layout.head_rank,)
        owner, local = layout.owner_of(w)
        slots.append(FStatFitSlot(i, w, int(owner), int(local), tuple(group),
                                  len(group) > 1))
    return tuple(slots)


# TODO check: keep/remove/document -- no src callers (tests/test_fstat_multiwalker_plan.py only)
def fstat_plan_is_collective(plan) -> bool:
    """Whether the epoch's commands must be communicator-wide.

    ``comm.Bcast`` is COMMUNICATOR-WIDE: every rank of the fan-out comm must
    call it. So a command in which some slots are singletons (return at once)
    and others are not (block in ``Bcast``) DEADLOCKS.

    The rule is therefore per COMMAND, not per rank: if ANY slot's group has
    more than one rank, every slot uses the collective form. Only the
    all-singleton case takes the non-collective path. Callers must ship this
    one boolean in the payload rather than letting each rank re-derive it
    from its own layout copy -- the existing ``gb_fstat_ref_row`` payload
    already enforces exactly that discipline for ``owner_rank``.
    """
    return any(s.needs_bcast for s in plan)


def fstat_stage_fingerprint_for(move) -> str:
    """Epoch-fingerprint term for ``move``'s per-band F-stat peak floor.

    EMPTY STRING with the feature off, so every existing cache key is
    byte-identical and no resume is invalidated by this change.

    Armed, the fingerprint carries a hash of the per-band floor vector. It
    HAS to: ``run_fstat_grid_fit`` short-circuits a COMPLETE epoch straight
    off disk without re-selecting peaks, so a stage promotion between
    refits would otherwise keep handing back the catalog selected at the
    OLD floor -- silently, and for the rest of the run. A changed floor is
    a new epoch; the comb npz is keyed separately and is reused, so the
    cost is a re-selection plus stage B, never a re-sweep.

    The band-skip set (:func:`fstat_band_skip_for`) is appended the same way;
    unlike the floor, it also re-keys the comb (see the comment in the body).
    In v9 the floor term is always empty (no per-walker stage table) and the
    ``bandskip=`` term is live on ``rj_fstat_search``.

    Args:
        move (GBSpecialBase): The F-stat move (or a duck-typed rank stub).

    Returns:
        str: ``""``, or ``"|stagefloor=<sha1[:12]>"`` and / or
        ``"|bandskip=<sha1[:12]>"``.
    """
    out = ""
    mf = fstat_band_min_F_for(move)
    if mf is not None:
        h = hashlib.sha1(
            np.asarray(mf, dtype=float).tobytes()).hexdigest()[:12]
        out += f"|stagefloor={h}"
    # ⚠ THE SKIP SET IS PART OF WHAT A CACHED EPOCH MEANS, for exactly
    # the reason the floor is: run_fstat_grid_fit short-circuits a
    # COMPLETE epoch straight off disk without re-selecting peaks. A
    # catalog selected while 88% of bands were shut would otherwise keep
    # being handed back AFTER the recipe step released them -- a catalog
    # missing most of the spectrum, silently, for the rest of the run.
    # A changed skip set is a new epoch AND a new comb: this string is
    # part of ``fingerprint_extra``, which the comb npz is stamped with
    # (``comb_cache_usable`` refuses a mismatch), and since 2026-10-10 a
    # skipped band is not even SWEPT (F_max = 0 there), so re-selecting
    # from the old comb after a release would find nothing in the
    # released bands. The re-sweep is the price of the faster stage A.
    bs = fstat_band_skip_for(move)
    if bs is not None:
        hs = hashlib.sha1(
            np.asarray(bs, dtype=bool).tobytes()).hexdigest()[:12]
        out += f"|bandskip={hs}"
    return out


def fstat_band_skip_for(move):
    """Bands ``move``'s next fit may SKIP, or ``None``.

    ``None`` -- the valve-off answer, and the answer for any object that
    never bound the table -- scans everything, exactly as before.

    TWO valves qualify a band, OR-ed (user ruling 2026-10-10), because the
    test is the same for both: could ANY walker still use a peak there?
    There is ONE peak catalog for every walker, so

    * the per-(walker, band) valve qualifies a band only where it is shut
      on EVERY walker (:func:`~lisatools.sampling.fstat_proposal.fstat_band_skip`
      -- ``any`` would starve the walkers still open there);
    * the per-BAND empty-band valve (``_rj_band_shutoff``, births OFF in
      bands above ``GB_RJ_BAND_SHUTOFF_FMIN_MHZ`` that held nothing for
      ``GB_RJ_BAND_SHUTOFF_ITERS``) freezes RJ in that band on EVERY walker
      by construction, so a peak there feeds no birth either. On 9mo job
      753 it held 648 bands -- the dense nsky=512 top of the comb, i.e.
      most of stage A -- and was not in the set.

    Both are SEARCH valves: the per-walker one is bound only in search
    mode (``_arm_search_stage``), the per-band one is live only inside its
    scope (:func:`_rj_band_shutoff_live_for`). A PE move therefore returns
    ``None`` and its fit sweeps every band.

    The skipped bands leave stage A's SWEEP (``run_comb_scan``), not only
    peak selection, so a skip set that covered every INTERIOR band (the
    only bands peaks come from, and the only ones the comb spans) would be
    an empty catalog -- refused, as is the all-bands case.

    MODULE-LEVEL and taking the move, for the same reason
    :func:`fstat_band_min_F_for` is: ``_run_fstat_fit`` runs on
    duck-typed rank stubs, and a getattr degrades to "the feature is off
    here" instead of crashing the fit path. Called by every F-stat epoch fit
    and by :func:`fstat_stage_fingerprint_for`.

    Args:
        move (GBSpecialBase): The F-stat move (or a duck-typed rank stub).

    Returns:
        np.ndarray or None: ``(num_bands,)`` bool skip mask, or ``None`` when no
        valve applies or when every band (or every interior band) would be
        skipped (a warning is logged in that case).

    Raises:
        ValueError: From :func:`_rj_band_shutoff_live_for` on a mis-sized valve.
    """
    from lisatools.sampling.fstat_proposal import fstat_band_skip

    nb = int(getattr(move, "num_bands", 0))
    shut_w = getattr(move, "_rj_band_shutoff_w", None)
    per_walker = None if shut_w is None else fstat_band_skip(shut_w, nb)
    per_band = _rj_band_shutoff_live_for(move)
    if per_band is None:
        out = per_walker
    elif per_walker is None:
        out = per_band.copy()
    else:
        out = np.asarray(per_walker, dtype=bool) | per_band
    if out is None:
        return None
    _interior = out[1:-1] if out.shape[0] > 2 else out
    if bool(out.all()) or bool(_interior.all()):
        # EVERY band (or every interior one) shut. Skipping all of them
        # would produce an empty catalog and no births anywhere -- and the
        # stage is about to end anyway. Refuse rather than ship a fit
        # that cannot help.
        logger.warning(
            "[GB_STAGE %s] every band is shut for the F-stat fit (%d of %d "
            "skippable: shut on every walker, or births OFF under the "
            "per-band valve; every interior band included); NOT skipping "
            "any (an empty catalog would leave the grid with nothing to "
            "propose).", getattr(move, "name", "?"), int(out.sum()),
            int(out.shape[0]))
        return None
    return out


def _claim_env_forced_refit(root) -> bool:
    """True exactly once per process and fit dir while
    ``GB_FSTAT_FORCE_REFIT=1``.

    ``GB_FSTAT_FORCE_REFIT`` defaults to 0 and is unset in the 9mo / 12mo
    launchers (a manual one-relaunch override), so this returns False
    there. Called by :meth:`GBSpecialRJFStatGridMove._setup_at_floor`; the
    claimed roots are kept in ``_FSTAT_ENV_FORCED_ROOTS``.

    Args:
        root (str): The move's fit root (:attr:`GBSpecialRJFStatGridMove._fstat_root`).

    Returns:
        bool: True when this call claims the forced refit for ``root``.
    """
    if os.environ.get("GB_FSTAT_FORCE_REFIT", "0").strip() != "1":
        return False
    key = os.path.abspath(str(root))
    if key in _FSTAT_ENV_FORCED_ROOTS:
        return False
    _FSTAT_ENV_FORCED_ROOTS.add(key)
    return True


def _evict_fstat_epochs(root, keep):
    """Drop every entry of both F-stat registries under fit dir ``root``
    except the epoch dir ``keep``.

    Both registries are keyed by epoch cache directory (``<root>/<epoch>``),
    so the prefix match removes exactly ``root``'s other epochs and leaves
    other fit dirs alone. Called right before a refit (6mo job 738 OOM,
    2026-10-06): without it every earlier epoch's grid and centre table
    stayed resident on the device for the life of the process. A move still
    holding an older epoch keeps its own reference until it installs the
    new one. Called by :meth:`GBSpecialRJFStatGridMove._setup_epoch` on
    every refit.

    Args:
        root (str): The fit root whose other epochs are dropped.
        keep (str): The epoch directory to keep.
    """
    prefix = os.path.join(root, "")
    for reg in (_FSTAT_GRID_REGISTRY, _FSTAT_CTR_TABLE_REGISTRY):
        for key in [k for k in reg if k.startswith(prefix) and k != keep]:
            del reg[key]


class FStatBirthsMixin:
    """What a move needs for candidates from the F-statistic."""

    def _fstat_reference_walker(self, model):
        """Reference walker for the F-stat distance-birth center.

        The MIN-likelihood cold walker of this process's ACA: it calls
        :meth:`_fstat_fit_ref_from` without an epoch, which always takes the
        ``argmin`` (search since 2026-09-21, PE since 2026-09-26).

        Mirrors the serial-search move: the F-stat centers are computed
        against the residual of the reference walker. Computed once per
        ``run_proposal`` (the residual drifts within a proposal, but the
        reference only sets the proposal CENTER, not the accept test).
        Reached in ``run_proposal`` only with the F-stat distance birth on
        (``GB_RJ_FSTAT_DIST_BIRTH``, off in v9), and as the no-fan-out fallback
        of :meth:`_fstat_global_reference` (single-process ``fit.sample``).

        Historical note (fstat refit cadence): an earlier TODO here asked whether
        the peak grid, then built ONCE up front, should be refitted per proposal.
        The grid is now refitted in F-stat EPOCHS on a cadence
        (``GB_FSTAT_REFIT_EVERY`` / ``GB_FSTAT_REFIT_EVERY_PE``, v9: 2 / 150)
        by ``GBSpecialRJFStatGridMove``.

        Args:
            model (eryn.model.Model): Carries ``analysis_container_arr``.

        Returns:
            int: Walker index (0 when the ranking fails; a warning is logged).
        """
        try:
            return self._fstat_fit_ref_from(
                _to_numpy(model.analysis_container_arr.likelihood()))
        except Exception as exc:
            # Never silent: a broken ranking here quietly pins every F-stat
            # reference to walker 0 for the whole run.
            logger.warning(
                "%s: could not rank cold walkers for the F-stat reference "
                "(%r); falling back to walker 0.", self.name, exc)
            return 0

    @property
    def fstat_search_residual(self) -> bool:
        """SEARCH-mode F-stat refit: fit the LIVE residual.

        ``True`` (search): sweep the residual as it stands, i.e. **with the
        GBs subtracted** -- the peaks are what is left to find; the reference
        walker follows ``GB_FSTAT_SEARCH_REF`` (default ``rotate``, see
        :meth:`_fstat_fit_ref_rule`).
        ``False`` (PE, the pre-existing method): **add the GBs back in**
        first so the data looks un-subtracted (unless :attr:`fstat_pe_residual`),
        reference walker per ``GB_FSTAT_PE_REF`` (default ``random``). See
        :meth:`_gb_free_residual` for the two modes side by side.

        Set per move instance by
        :func:`lisatools.globalfit.recipe.build_gb_moves`; a property with a
        ``False`` default so every non-grid move and every direct unit-test
        construction keeps the old semantics without touching its ctor.

        See :meth:`GBSpecialRJFStatGridMove._fstat_root` for why the two
        modes must not share an epoch root.
        """
        return bool(getattr(self, "_fstat_search_residual", False))

    @fstat_search_residual.setter
    def fstat_search_residual(self, value) -> None:
        self._fstat_search_residual = bool(value)

    @property
    def fstat_pe_residual(self) -> bool:
        """PE LIVE-RESIDUAL F-stat: ``rj_fstat_pe_residual`` (ruling 2026-10-12).

        Mike, 2026-10-12: "The second fstat move will fit the gb-inclusive
        residual every 150 iterations" -- the residual as it stands, GB
        templates SUBTRACTED, so its peaks are what the assembled PE model
        has not absorbed (the low-SNR adjustments); "this should not be
        specific to each walker, just specific to the one walker that was
        randomly drawn". So the move sweeps exactly what a search move sweeps
        (the GB-free window stays CLOSED, :meth:`_fstat_gb_free_on`) but is a
        PE move everywhere else:

        * the reference walker follows the PE rule (``GB_FSTAT_PE_REF``,
          default ``random``: ONE uniformly random cold walker per epoch), NOT
          the search moves' min-lnL walker (:meth:`_fstat_fit_ref_rule`), on
          its own seeded stream (:meth:`_fstat_fit_ref_from`);
        * its epochs live under their OWN root, ``shared_pe_residual``
          (:meth:`GBSpecialRJFStatGridMove._fstat_root`): never the galaxy
          move's ``shared`` (a GB-free grid) and never the search stages'
          ``shared_search`` (a min-lnL search grid).

        Implies the live residual on its own -- :attr:`fstat_search_residual`
        stays False on this move, so nothing that keys "search" off that flag
        can mistake it for a search move. Set per instance by
        :func:`lisatools.globalfit.recipe.build_gb_moves`; ``False`` default,
        like :attr:`fstat_search_residual`.
        """
        return bool(getattr(self, "_fstat_pe_residual", False))

    @fstat_pe_residual.setter
    def fstat_pe_residual(self, value) -> None:
        self._fstat_pe_residual = bool(value)

    def _fstat_gb_free_on(self) -> bool:
        """Should the F-stat sweep run against a GB-FREE residual?

        ``GB_FSTAT_GB_FREE`` (default on) AND neither
        :attr:`fstat_search_residual` nor :attr:`fstat_pe_residual`. The mode
        flags WIN over the env var: "fits the live residual" is the definition
        of both modes, so a stray ``GB_FSTAT_GB_FREE=1`` in a submit script
        must not silently turn the GB restore back on for them.

        Single source of truth for all three readers -- the window itself
        (:meth:`_gb_free_residual`), the fan-out payload's ``gb_free``
        request, and the epoch FINGERPRINT -- which must agree or a cache
        key stops describing the residual that was actually swept. In v9
        (``GB_FSTAT_GB_FREE`` unset) only ``rj_fstat_pe`` opens the window.

        Returns:
            bool: Whether the sweep restores the GB templates first.
        """
        if self.fstat_search_residual or getattr(self, "fstat_pe_residual", False):
            return False
        return os.environ.get("GB_FSTAT_GB_FREE", "1") == "1"

    def _fstat_fit_ref_rule(self) -> str:
        """How this move picks the walker an F-stat EPOCH is fitted to.

        ``"rotate"`` in search by default (``GB_FSTAT_SEARCH_REF``; user
        ruling 2026-10-16) and ``"random"`` in PE by default
        (``GB_FSTAT_PE_REF``; user ruling 2026-10-06). The two knobs are
        independent: a PE knob has no effect on a search move
        (:attr:`fstat_search_residual`) and the search knob none on a PE
        move. The PE live-residual move (:attr:`fstat_pe_residual`) is a PE
        move here: it follows ``GB_FSTAT_PE_REF`` like the galaxy move
        (ruling 2026-10-12).

        Why rotate in search (Mike 2026-10-16: "let's rotate the fits during
        search. Not random, but cycle through ... during gb search 1 and
        2"): the search rule had been the MIN-lnL cold walker since
        2026-09-21 ("the residual with the most signal left"). On the 1yr
        flagship's gb_search_2 (job 774) that fitted walker 1 on five
        consecutive epochs while the walker with the FEWEST leaves (walker
        0, by 10-33 leaves) never got a grid: with four walkers within a few
        hundred nats the lnL spread is noise-model and typical-set spread,
        not missing sources, so the min-lnL proxy picks one walker's
        residual over and over. Cycling through the walkers by epoch gives
        every residual a grid every ``nwalkers`` epochs, deterministically
        (a resumed store re-derives the walker from the epoch number, as the
        PE random stream does). ``GB_FSTAT_SEARCH_REF=min`` restores the
        min-lnL rule.

        Why random in PE: in PE every walker is a posterior sample, and the
        min-lnL walker is a systematically atypical one, so fitting it every
        epoch shapes the birth grid around the ensemble's worst state. A
        random cold walker per epoch spreads the fits over the posterior.

        ``GB_FSTAT_PE_REF=max`` fits the max-lnL cold walker instead -- a
        manual one-relaunch override (Mike 2026-10-07: pair it with
        ``GB_FSTAT_FORCE_REFIT=1`` to refit the PE grid on a walker other
        than the min-lnL one the earlier epochs used). ``rotate`` is accepted
        there too, for symmetry; the ruled PE default stays ``random``.
        The v9 launchers export ``GB_FSTAT_SEARCH_REF=rotate`` and leave
        ``GB_FSTAT_PE_REF`` unset (``random``).

        Returns:
            str: ``"rotate"`` / ``"min"`` (search) or ``"random"`` / ``"min"`` /
            ``"max"`` / ``"rotate"`` (PE).

        Raises:
            ValueError: On a value outside those sets.
        """
        if self.fstat_search_residual and not getattr(self, "fstat_pe_residual", False):
            rule = os.environ.get("GB_FSTAT_SEARCH_REF", "rotate").strip().lower()
            if rule not in ("rotate", "min"):
                raise ValueError(
                    f"GB_FSTAT_SEARCH_REF must be 'rotate' or 'min'; got {rule!r} "
                    "(Mike 2026-10-16: the search fits cycle through the walkers, "
                    "not at random)")
            return rule
        rule = os.environ.get("GB_FSTAT_PE_REF", "random").strip().lower()
        if rule not in ("random", "min", "max", "rotate"):
            raise ValueError(
                f"GB_FSTAT_PE_REF must be 'random', 'min', 'max' or 'rotate'; got {rule!r}")
        return rule

    # TODO check: keep/remove/document -- no src callers (multi-walker F-stat fit not wired); tests only
    def _fstat_fit_refs_from(self, lls, n):
        """The ``n`` walkers an F-stat epoch is fitted to, best first.

        The plural of :meth:`_fstat_fit_ref_from`: the ``n`` LOWEST-lnL cold
        walkers, in search and in PE alike (see the scalar selector for why
        PE joined in 2026-09-26). ``n = 1`` is the single-reference fit and
        MUST reproduce the
        scalar selector exactly, tie-breaks included -- that identity is the
        hinge the whole W=1 bit-identity gate hangs on, which is why the
        sort is ``kind="stable"``: numpy's stable sort takes the lowest index
        among equal values, the same tie-break ``argmin``/``argmax`` use.

        **Why fit several at all.** The single reference is a PROXY for "the
        residual with the most left to find", and the proxy is lossy: at v3
        iteration 82 only 6 of 121 occupied bands had every cold walker
        agreeing on its leaf count. A peak walker B still needs disappears
        from the shared grid the moment walker A finds it. Fitting W walkers
        and unioning their peaks removes the proxy -- a peak survives iff at
        least one walker still has it.
        """
        lls = np.asarray(lls, dtype=float).reshape(-1)
        n = max(1, min(int(n), int(lls.size)))
        # Ascending: lowest lnL first, lowest INDEX first among ties --
        # the same tie-break ``argmin`` takes, which is what keeps the
        # n = 1 case bit-identical to the scalar selector.
        order = np.argsort(lls, kind="stable")
        return [int(w) for w in order[:n]]

    def _fstat_global_reference(self, model, *, epoch=None):
        """``(w_global, owner_rank, local_index, lls)`` for the F-stat fit.

        The GLOBAL reference walker chosen by :meth:`_fstat_fit_ref_from`
        over ALL cold walkers -- by default rotating with the ``epoch`` in
        search and a random one per ``epoch`` in PE (no ``epoch`` takes the
        min) -- not a pick over this rank's local block. Under
        the walker-block layout ``_fstat_reference_walker`` ranks only the
        HEAD'S OWN block, so the epoch would be fitted against the best of B
        walkers instead of the best of N -- and the index it returns is used
        downstream as an ACA ROW index, which a global index >= B would
        blow out. Every walker's likelihood comes back through the existing
        ``WalkerFanout.gather_likelihood`` (the ``LIKELIHOOD_OP`` builtin;
        ``acs.likelihood(complex=False)``, the same numbers the local argmax
        sees), and the layout converts the winner into the owning rank plus
        the row index ON that rank.

        With ONE compute rank this is a direct call that returns
        ``(w, head_rank, w, lls)`` -- the same walker
        ``_fstat_reference_walker`` picks today, with the same local index.
        Called on the head at every F-stat epoch fit.

        Args:
            model (eryn.model.Model): Carries ``analysis_container_arr``.
            epoch (int, optional): The F-stat epoch number.

        Returns:
            tuple: ``(w_global, owner_rank, local_index, lls)``; with no fan-out
            (or off the head) ``owner_rank`` is 0, ``local_index == w_global`` and
            ``lls`` is a one-element NaN array; when the ranking raises, walker 0 and
            its owner from the layout.
        """
        fanout = getattr(self, "fanout", None)
        if fanout is None or not fanout.is_head:
            # No fan-out object at all (``_propose_legacy``, the
            # single-process ``fit.sample()`` path), or a caller that is not
            # the head: ``WalkerFanout.run`` -- which ``gather_likelihood``
            # is built on -- is head-only and raises ``RuntimeError`` on a
            # non-head caller (fanout.py:218), so both cases fall back to
            # the local ranking. There is no layout to consult in either
            # case, so ``owner_rank=0`` below is a fixed convention, not a
            # derived value -- a caller with no fan-out (or that is not the
            # head) has no per-rank ACA row of its own to report.
            # DELEGATE, do not re-derive: ``_fstat_reference_walker`` is the
            # local-ranking entry point (subclasses and tests override it)
            # and it now carries the same min/max mode switch this method
            # applies to the gathered vector below. The PE random / max rules
            # are the exception: they need the epoch, which the local entry
            # point does not take, so they rank this process's ACA (every
            # walker) here.
            if epoch is not None and self._fstat_fit_ref_rule() != "min":
                w = self._fstat_fit_ref_from(
                    _to_numpy(model.analysis_container_arr.likelihood()),
                    epoch)
            else:
                w = self._fstat_reference_walker(model)
            return int(w), 0, int(w), np.full(1, np.nan)
        try:
            lls = np.asarray(_to_numpy(fanout.gather_likelihood(
                model.analysis_container_arr)), dtype=float)
            w_global = self._fstat_fit_ref_from(lls, epoch)
        except Exception as exc:
            # Never silent: a broken ranking here quietly pins every F-stat
            # reference to walker 0 for the whole run. The owner of walker 0
            # is ``layout.owner_of(0)`` -- whichever rank holds block 0 --
            # NOT ``layout.head_rank``: those differ whenever ``main_rank``
            # is non-zero (a public ``StockGlobalFit`` constructor knob), so
            # deriving it keeps this fallback correct off the ``main_rank=0``
            # path every in-tree run takes today. ``exc_info=True`` keeps a
            # remote worker's traceback (``RemoteWorkerError.remote_traceback``,
            # fanout.py:53) from being swallowed behind the one-line ``%r``.
            logger.warning(
                "%s: could not rank walkers for the F-stat reference (%r); "
                "falling back to walker 0.", self.name, exc, exc_info=True)
            return (0, *fanout.layout.owner_of(0), np.full(1, np.nan))
        owner, local = fanout.layout.owner_of(w_global)
        return w_global, int(owner), int(local), lls

    # TODO check: keep/remove/document -- dist-birth chain; GB_RJ_FSTAT_DIST_BIRTH off (default + launchers)
    def _log_dist_range(self, band_sorter):
        """``log(width)`` of the birth container's uniform distance (slot 0).

        The container draws ``dist ~ U[dist_lims]``, so its contribution to the
        proposal ``logpdf`` for slot 0 is the constant ``-log(width)``
        regardless of the drawn value. The F-stat distance proposal replaces
        that term, so we need ``log(width)`` to neutralize it in the RJ factor.
        Cached after first lookup.
        """
        if self._log_dist_range_cache is not None:
            return self._log_dist_range_cache
        cont = getattr(band_sorter, "rj_prop", None)
        if isinstance(cont, dict):
            cont = cont.get(self.branch_name)
        val = float(np.log(40.0 - 0.001))  # distance-basis default fallback
        try:
            for inds, dist in cont.priors:
                if 0 in list(inds) and hasattr(dist, "width"):
                    val = float(np.log(float(dist.width)))
                    break
        except Exception:
            pass
        self._log_dist_range_cache = val
        return val

    def _fstat_NM(self, model, params_phys, walker_ref, *, holder=None):
        """Per-binary F-stat ``(N, M)`` from the domain-appropriate comp.

        Domain is the ONLY thing that differs between FD and WDM: pick the
        matching comp and call its ``get_fstat_ll_{fd,wdm}`` against the
        reference walker's residual (``model.analysis_container_arr``). Both
        return the same ``(N (num_bin,4), M_upper (num_bin,10))`` layout at the
        same fixed basis-filter reference, so everything downstream -- the
        Jaranowski-Krol maximization -- is shared and identical. NOTE: routed
        through the NEW GBFDComputations / GBWDMComputations, never the legacy
        SharedMemoryGBGPU ``gb.get_fstat_ll`` (FD-only; floods a WDM buffer).

        Multi-GPU: the comps are single-shard by contract, so the call goes
        through :meth:`_RoutedBandEngine.route_fstat_ll` (the raw-comp shard
        route, same fashion as ``get_ll`` / ``route_information_matrix``) --
        single-shard holders pass straight through; on a sharded parent ACA
        the reference walker's rows run on its owning device and (N, M) come
        back on the caller's device.

        ``holder`` overrides the residual source (the multi-rank fit's
        replicated reference row, scored at row 0). The per-unit lane
        adapter is bypassed under an override: it is armed for a walker's
        ACA row, not for a shipped row pair.

        The chunked per-row F-stat scorer. The epoch fit uses it (through
        ``GBSpecialRJFStatGridMove._fstat_call``) only when the sig-het scorer
        is unavailable: ``FSTAT_USE_SIGHET=0``, an FD basis, or a WDM comp
        without the sig-het F-stat surface. The v9 runs (WDM, sig-het,
        ``FSTAT_USE_SIGHET`` unset = 1) score epochs with
        ``route_sighet_fstat`` instead; the distance-birth centres (off in v9)
        are the other caller.

        Args:
            model (eryn.model.Model): Carries the parent ACA.
            params_phys (xp.ndarray): ``(num_bin, 9)`` physical parameters.
            walker_ref (int): Reference walker (ACA row when ``holder`` is None).
            holder (optional): One-row residual / PSD holder to score at row 0.

        Returns:
            tuple[xp.ndarray, xp.ndarray]: ``(N, M_upper)``, shapes ``(num_bin, 4)``
            and ``(num_bin, 10)``.
        """
        xp = self.xp
        # Multi-device fan-out (2026-08-27, GPU-imbalance autopsy): when the
        # per-unit lane adapter is armed for THIS reference walker, split the
        # batch across every run device instead of pinning it to the walker's
        # shard (route_fstat_ll partitions by walker, and every row here
        # carries the same one). Falls through to the pinned route whenever
        # the adapter is absent or armed for a different walker.
        # Timing: the two routes are named SEPARATELY (fstat_nm_lanes vs
        # fstat_nm_routed) because they have completely different profiles
        # and only one of them runs in a given configuration. Both contain
        # a forced D2H (``asnumpy``), so even under GB_PROP_TIMING_SYNC=0
        # they are comparatively honest -- but they still absorb whatever
        # was queued before them; use GB_PROP_TIMING_SYNC=all to separate.
        # NOTE route_fstat_ll's own route_host_stage / route_dispatch /
        # route_assemble spans read ``holder._prop_timer``, which the parent
        # ACA does NOT carry -- so the [GB_TIMING] ``route_dispatch`` number
        # is band-engine routing only and has never included the F-stat.
        tm = getattr(self, "_prop_timer", None)
        if tm is not None:
            tm.count("fstat_nm_calls", 1)
            tm.count("fstat_nm_rows", int(params_phys.shape[0]))
        _lanes = getattr(self, "_fstat_nm_lanes", None)
        if holder is None and _lanes is not None and _lanes[0] == int(walker_ref):
            _t = _tmark_start(tm)
            try:
                return _lanes[1](params_phys)
            finally:
                _tmark_end(tm, "fstat_nm_lanes", _t)
        _t = _tmark_start(tm)
        try:
            # A shipped row pair is a ONE-ROW holder, so it is scored at row
            # 0: ``walker_ref`` is the GLOBAL walker index under the
            # multi-rank fit and is not an ACA row on any rank but its owner.
            _row = 0 if holder is not None else int(walker_ref)
            di = xp.full(params_phys.shape[0], _row, dtype=xp.int32)
            _holder = model.analysis_container_arr if holder is None else holder
            comp, method_name = self._fstat_comp_method()
            return _RoutedBandEngine.route_fstat_ll(
                comp, method_name, _holder, params_phys,
                data_index=di, noise_index=di, convert_to_ra_dec=False)
        finally:
            _tmark_end(tm, "fstat_nm_routed", _t)

    def _fstat_comp_method(self):
        """The (comp OBJECT, entry-point NAME) pair for per-row F-stat.

        Under GB_SIGHET_INMODEL=1 ``gb_wdm_comp`` is a
        GBSignalHetComputations wrapper, which forwards only the band-engine
        surface (fill_global_wdm / get_ll_wdm / get_swap_ll_wdm / grads /
        information_matrix) to its chunked delegate -- it has no
        __getattr__, so get_fstat_ll_wdm is not reachable through it. Unwrap
        to the delegate: the F-stat is scored against the parent ACA residual
        passed explicitly by the caller, never against the in-model
        heterodyne reference, so the chunked delegate is the correct target
        whether or not a sig-het reference is currently active. The router
        takes the comp OBJECT plus the NAME (not a bound method) so it can
        resolve each shard's device-local replica before binding. Used by
        :meth:`_fstat_NM` and by the per-unit NM lane build in
        :meth:`_run_band_unit` (only with more than one GPU per rank).

        Returns:
            tuple: ``(gb_fd_comp, "get_fstat_ll_fd")`` on the FD basis, else
            ``(wdm_comp, "get_fstat_ll_wdm")`` with the sig-het wrapper unwrapped.
        """
        wdm_comp = getattr(self.gb_wdm_comp, "chunked", self.gb_wdm_comp)
        return (
            (self.gb_fd_comp, "get_fstat_ll_fd")
            if isinstance(self._basis_settings, FDSettings)
            else (wdm_comp, "get_fstat_ll_wdm")
        )

    # TODO check: keep/remove/document -- dist-birth / replace centres; GB_RJ_FSTAT_DIST_BIRTH off
    def _fstat_dist_centers(self, model, rows_params, walker_ref):
        """F-stat 4-parameter extrinsic maxima for a set of birth/death rows.

        Transforms ``rows_params`` to physical, gets the F-stat ``(N, M)`` from
        the domain-appropriate comp (:meth:`_fstat_NM`), then runs the SINGLE
        shared Jaranowski-Krol inversion
        (:func:`lisatools.sampling.fstat_proposal.fstat_maximized_extrinsics`)
        -- identical for FD and WDM -- to recover ``(A_max, phi0_max, iota_max,
        psi_max, F)`` (``SNR^2 = 2F``). The amplitude/phase/iota/psi input
        columns are ignored by the F-stat, so the placeholder distance in
        ``rows_params`` does not matter. Returns arrays on ``self.xp``.
        """
        from ....sampling.fstat_proposal import fstat_maximized_extrinsics

        xp = self.xp
        # Sub-marks: the scorer is reached from the unit-open precompute,
        # from the per-round direct path and from the replace move, so
        # naming the phases HERE costs them once wherever they run.
        tm = getattr(self, "_prop_timer", None)
        # physical layout: [A, f0, fdot, fddot, phi0, iota, psi, alpha, delta]
        _t = _tmark_start(tm)
        x_phys = self.transform_fn.both_transforms(rows_params, xp=xp)
        _tmark_end(tm, "fstat_nm_transform", _t)
        N_arr, M_upper = self._fstat_NM(model, x_phys, walker_ref)
        # The Jaranowski-Krol inversion: a batched 4x4 solve + trig, all on
        # device and all launched asynchronously. Under SYNC-OFF this mark
        # is nearly pure LAUNCH time (the kernels drain at the next sync);
        # under SYNC-ON it is the inversion's real cost.
        _t = _tmark_start(tm)
        A_max, phi0_max, iota_max, psi_max, F = fstat_maximized_extrinsics(
            N_arr, M_upper)
        out = (
            xp.asarray(A_max), xp.asarray(phi0_max),
            xp.asarray(iota_max), xp.asarray(psi_max), xp.asarray(F),
        )
        _tmark_end(tm, "fstat_nm_invert", _t)
        return out

    # TODO check: keep/remove/document -- dist-birth chain; GB_RJ_FSTAT_DIST_BIRTH off (default + launchers)
    def _dist_center_and_width(self, rows_params, A_max, F):
        """``(ln_center, sigma)`` of the slot-0 log proposal from the F-stat.

        Distance basis: center ``ln dist* = ln(gb_amp_from_dist(f0,Mc,1)/A_max)``.
        Amplitude basis: center ``ln A* = ln A_max`` (slot 0 is lnA directly).
        Width ``sigma = 1/SNR`` with ``SNR = sqrt(max(2F, 1))`` (fractional
        amplitude/distance uncertainty from the F-stat curvature), floored so a
        weak/off-peak F-stat gives a broad -- not degenerate -- proposal.
        """
        xp = self.xp
        A_max = xp.clip(A_max, 1e-300, None)
        snr = xp.sqrt(xp.clip(2.0 * F, 1.0, None))
        sigma = 1.0 / snr
        if _gb_use_distance(self):
            from ...stock.erebor.transforms import gb_amp_from_dist
            k_amp = gb_amp_from_dist(rows_params[:, 1] * 1e-3, rows_params[:, 2], 1.0)
            ln_center = xp.log(xp.clip(k_amp / A_max, 1e-300, None))
        else:
            ln_center = xp.log(A_max)
        return ln_center, sigma

    # TODO check: keep/remove/document -- dist-birth chain; GB_RJ_FSTAT_DIST_BIRTH off (default + launchers)
    def _snr_trunc_alpha(self, ln_snr, sigma, snr_limit):
        """Standardized SNR-truncation boundary ``alpha``, floored.

        ``alpha = ln(snr_center / snr_limit) / sigma``: since opt SNR
        scales as ``1/dist`` at fixed intrinsics and the center amplitude's
        F-stat SNR is ``exp(ln_snr)``, the ``opt_snr >= snr_limit`` region
        is ``ln dist <= ln_center + sigma * alpha`` (distance basis) /
        ``lnA >= ln_center - sigma * alpha`` (amplitude basis). ``sigma``
        is the SMEARED proposal width actually used for the draw, so alpha
        is exact in the standardized draw coordinate.
        """
        xp = self.xp
        alpha = (ln_snr - float(np.log(snr_limit))) / sigma
        return xp.clip(alpha, self._SNR_TRUNC_ALPHA_FLOOR, None)

    # TODO check: keep/remove/document -- only the distance-birth truncnorm / slot-0 density (dist birth off)
    def _std_norm_cdf(self, x):
        """Standard normal CDF ``Phi`` on ``self.xp`` arrays."""
        xp = self.xp
        if xp is np:
            from scipy.special import erf
        else:
            from cupyx.scipy.special import erf
        return 0.5 * (1.0 + erf(xp.asarray(x) / np.sqrt(2.0)))

    # TODO check: keep/remove/document -- only _truncnorm_std_draw (distance birth off)
    def _std_norm_ppf(self, p):
        """Standard normal inverse CDF ``Phi^-1`` on ``self.xp`` arrays."""
        xp = self.xp
        if xp is np:
            from scipy.special import erfinv
        else:
            from cupyx.scipy.special import erfinv
        return np.sqrt(2.0) * erfinv(2.0 * xp.asarray(p) - 1.0)

    # TODO check: keep/remove/document -- dist-birth / replace draw; GB_RJ_FSTAT_DIST_BIRTH off
    def _truncnorm_std_draw(self, n, alpha):
        """SNR-truncated standardized draw — ONE uniform per row.

        Inverse-CDF sampling: ``z = Phi^-1(U * Phi(alpha))`` is a standard
        normal truncated ABOVE at ``alpha``. The distance basis uses it
        directly (large z = large dist = small SNR); the amplitude basis
        negates it (lower truncation at ``-alpha``: small lnA = small SNR).
        RNG consumption is one generator call of ``n`` values per round —
        the same shape as the untruncated ``cp.random.randn(n)`` it
        replaces (the raw stream VALUES differ, so runs with the knob
        flipped are not draw-for-draw comparable;
        ``GB_RJ_SNR_TRUNC_DIST=0`` restores the randn path bit-identically).
        For ``alpha >> 1``, ``Phi(alpha) == 1.0`` in double precision and
        the draw reduces to plain inverse-CDF standard-normal sampling.
        """
        xp = self.xp
        u = xp.asarray(cp.random.rand(n))
        p = u * self._std_norm_cdf(alpha)
        # U in [0, 1) can hit 0 exactly; keep the ppf argument inside (0, 1).
        p = xp.clip(p, 1e-15, 1.0 - 1e-16)
        z = self._std_norm_ppf(p)
        return z if _gb_use_distance(self) else -z

    # TODO check: keep/remove/document -- dist-birth density; GB_RJ_FSTAT_DIST_BIRTH off
    def _slot0_log_proposal(self, slot0_vals, ln_center, sigma, alpha=None):
        """``log g`` of the slot-0 value under the F-stat lognormal proposal.

        The proposal is Gaussian in the LOG of slot 0 (log-distance or lnA),
        so the density in the sampled coordinate ``v`` is
        ``g(v) = N(ln v; ln_center, sigma) / v`` (the ``1/v`` is the
        ``ln v -> v`` Jacobian). For the amplitude basis slot 0 is ALREADY lnA
        (sampled in log space), so there is no Jacobian term there.

        ``alpha`` (optional): standardized SNR-truncation boundary from
        :meth:`_snr_trunc_alpha` (already floored). When given, the density
        is the TRUNCATED lognormal — ``-log Phi(alpha)`` renormalizes it
        (per row, since alpha varies per row), and values outside the
        support (beyond the max-distance / min-amplitude boundary, with a
        1e-10-standardized slack absorbing the exp/log FP round trip of
        stored draws) get log-density -1e300. Death-side calls pass the
        SAME per-row alpha as the birth side, so detailed balance is
        exact; the consequence is that a death whose slot-0 value lies
        outside the support is force-rejected HERE (the truncated birth
        proposal could never have produced that value — the prior-RJ death
        path remains the removal route for such rows). For ``alpha >> 1``
        ``Phi(alpha) == 1.0`` in double precision and the support test
        never fires, so the truncated density equals the untruncated one
        exactly.
        """
        xp = self.xp
        lv = xp.log(xp.clip(slot0_vals, 1e-300, None)) if _gb_use_distance(self) else slot0_vals
        logg = (
            -0.5 * ((lv - ln_center) / sigma) ** 2
            - xp.log(sigma) - 0.5 * np.log(2.0 * np.pi)
        )
        if _gb_use_distance(self):
            logg = logg - lv  # Jacobian d(ln dist)/d(dist) = 1/dist
        if alpha is not None:
            logg = logg - xp.log(self._std_norm_cdf(alpha))
            u = (lv - ln_center) / sigma
            side = u if _gb_use_distance(self) else -u
            logg = xp.where(side > alpha + 1e-10, -1e300, logg)
        return logg

    # TODO check: keep/remove/document -- replace dist-birth centre block only (rj_replace + dist birth; off)
    def _slot0_range(self, band_sorter):
        """``(lo, hi)`` support of the birth container's uniform slot-0 prior.

        The same prior :meth:`_log_dist_range` reads the width of — this
        returns its actual bounds (needed to DRAW from the uniform floor,
        not just to normalize by it). Cached after first lookup; the
        fallback mirrors ``_log_dist_range``'s distance-basis default.
        """
        cached = getattr(self, "_slot0_range_cache", None)
        if cached is not None:
            return cached
        cont = getattr(band_sorter, "rj_prop", None)
        if isinstance(cont, dict):
            cont = cont.get(self.branch_name)
        val = (0.001, 40.0) if _gb_use_distance(self) else (
            float(np.log(7e-26)), float(np.log(1e-19)))
        try:
            for inds, dist in cont.priors:
                if 0 in list(inds) and hasattr(dist, "minimum"):
                    val = (float(dist.minimum), float(dist.maximum))
                    break
        except Exception:
            pass
        self._slot0_range_cache = val
        return val

    # TODO check: keep/remove/document -- replace dist-birth centre block only (rj_replace + dist birth; off)
    def _slot0_log_proposal_floored(self, slot0_vals, ln_center, sigma,
                                    alpha, band_sorter, eps):
        """``log g`` of slot 0 under the FLOOR-MIXED (truncated) lognormal.

        ``g_mix = (1 - eps) * g_lognormal + eps * U[slot0 range]`` — the
        REPLACE move's slot-0 density (see
        :meth:`_replace_slot0_floor_eps`). The SAME function evaluates the
        forward (new draw about its own center) and reverse (incumbent
        about its own center) sides with the SAME eps and range constants,
        and the draw samples exactly this mixture, so detailed balance is
        exact. ``eps <= 0`` returns the plain truncated-lognormal density
        unchanged. Out-of-truncation values pick up the floor component
        instead of the -1e300 force-reject — the bounded reverse bill.
        """
        logg = self._slot0_log_proposal(slot0_vals, ln_center, sigma,
                                        alpha=alpha)
        if eps <= 0.0:
            return logg
        xp = self.xp
        lo0, hi0 = self._slot0_range(band_sorter)
        log_range = self._log_dist_range(band_sorter)
        inside = (slot0_vals >= lo0) & (slot0_vals <= hi0)
        a = float(np.log1p(-eps)) + xp.clip(logg, -1e300, None)
        b = xp.where(inside, float(np.log(eps)) - log_range, -np.inf)
        m = xp.maximum(a, b)
        m_safe = xp.where(xp.isfinite(m), m, 0.0)
        out = m_safe + xp.log(xp.exp(a - m_safe) + xp.exp(b - m_safe))
        return xp.where(xp.isfinite(m), out, -1e300)

    # TODO check: keep/remove/document -- read only inside the dist-birth / replace centre blocks (both off in v9)
    def _pe_extr_active(self) -> bool:
        """True when THIS move draws the birth extrinsics in PE mode.

        STAGE SPLIT (user design ruling 2026-08-25): search RJ stages
        (rj_fstat_search / rj_prior_removal / rj_replace) keep the pin +
        uniform-wash convention bit-identically — the recipe only seeds
        :attr:`pe_extrinsic_draw` on the pe-named moves (rj_fstat_pe /
        rj_prior_pe) from ``GBSettings.pe_extrinsic_draw``
        (GB_PE_EXTRINSIC_DRAW, default ON), and only in their strict-PE
        flavor. Everything the flag changes routes through this single
        gate, so False (the constructor default) is bit-identical to the
        pre-flag code path. Its readers sit inside the F-stat distance-birth
        block of ``_run_rj_step`` and the replace step's centre block, so the
        flag is inert unless ``GB_RJ_FSTAT_DIST_BIRTH`` (or ``rj_replace``) is
        on; neither is in the v9 runs.
        """
        return bool(getattr(self, "pe_extrinsic_draw", False))

    # TODO check: keep/remove/document -- PE extrinsic draw helper (dist birth / replace only; off in v9)
    def _pe_extr_floor_eps(self) -> float:
        """Uniform-floor mixture weight of the PE extrinsic proposal.

        Same eps device as the intrinsic ``UniformFloorMixture`` and the
        replace move's slot-0 floor: ``g_mix = (1 - eps) * concentrated +
        eps * U(domain)`` per component, on BOTH density sides, so a
        polished/drifted leaf pays a bounded (~log eps) reverse bill,
        never -inf. One shared knob for the three components:
        ``GB_PE_EXTRINSIC_FLOOR_EPS`` (default 0.05).
        """
        return float(os.environ.get("GB_PE_EXTRINSIC_FLOOR_EPS", "0.05"))

    # TODO check: keep/remove/document -- PE extrinsic draw helper (dist birth / replace only; off in v9)
    def _pe_extr_sigma_geom(self) -> float:
        """O(1) geometric factor of the extrinsic proposal widths.

        ``sigma = geom / snr`` per angle coordinate (see
        ``lisatools.sampling.fstat_proposal.pe_extrinsic_sigma`` for the
        derivation and the weak-F broad floor).
        ``GB_PE_EXTRINSIC_SIGMA_GEOM`` (default 2.0). The epoch-table
        center smear (``_fstat_ctr_smear``) is deliberately NOT applied
        on top: forward and reverse evaluate the same law, so detailed
        balance never needs it, and the default geom is already the
        conservative choice.
        """
        return float(os.environ.get("GB_PE_EXTRINSIC_SIGMA_GEOM", "2.0"))

    # TODO check: keep/remove/document -- PE extrinsic draw helper (dist birth / replace only; off in v9)
    def _pe_extr_draw(self, phi0_c, iota_c, psi_c, ln_snr):
        """Draw ``(phi0, cos_iota, psi)`` about the per-row maximizers."""
        from ....sampling.fstat_proposal import pe_extrinsic_rvs

        xp = self.xp

        def _rand(m):
            """``m`` uniforms from the cupy/numpy global RNG, on ``xp``."""
            return xp.asarray(cp.random.rand(m))

        return pe_extrinsic_rvs(
            phi0_c, iota_c, psi_c, ln_snr,
            eps=self._pe_extr_floor_eps(), geom=self._pe_extr_sigma_geom(),
            rand=_rand)

    # TODO check: keep/remove/document -- PE extrinsic draw helper (dist birth / replace only; off in v9)
    def _pe_extr_logg(self, phi0, cos_iota, psi, phi0_c, iota_c, psi_c,
                      ln_snr):
        """Log density of the PE extrinsic proposal (forward or reverse)."""
        from ....sampling.fstat_proposal import pe_extrinsic_logpdf

        return pe_extrinsic_logpdf(
            phi0, cos_iota, psi, phi0_c, iota_c, psi_c, ln_snr,
            eps=self._pe_extr_floor_eps(), geom=self._pe_extr_sigma_geom())

    # TODO check: keep/remove/document -- dist-birth / replace extrinsics only; GB_RJ_FSTAT_DIST_BIRTH off
    def _pe_or_pin_extrinsics(self, params, rows, phi0_max, iota_max,
                              psi_max, ln_snr, active=None):
        """Write the birth extrinsics for ``rows`` in place; return the RJ
        factor-correction contribution.

        Knob OFF (:meth:`_pe_extr_active` False — every search move, and
        PE with GB_PE_EXTRINSIC_DRAW=0): the historical PIN — extrinsics
        set to the maximizers, contribution exactly ``0.0`` (the
        container's uniform-wash constants stay in the sorter factors),
        bit-identical to the pre-flag code.

        Knob ON: draw from the maximizer-centered proposal and return
        ``-(log g_mix + log V_extr)`` — replacing the container's
        ``+log V_extr`` uniform-wash term in the birth factors with the
        real ``-log g_mix(drawn | centers)``, the mirror of the slot-0
        ``-_bl - _log_range`` swap.

        ``active``: ``None`` (default) reads :meth:`_pe_extr_active`, so
        the RJ birth call sites are unchanged. A bool overrides the gate
        for a caller whose scoping is narrower than the move-level knob —
        the REPLACE step passes :meth:`_replace_pe_extr_active`, which
        additionally requires the PE stage stamp so a search replace can
        never leave the blessed pin path.
        """
        xp = self.xp
        _draw = self._pe_extr_active() if active is None else bool(active)
        if _draw:
            p0, ci, ps = self._pe_extr_draw(phi0_max, iota_max, psi_max,
                                            ln_snr)
            params[rows, 3] = p0
            params[rows, 4] = ci
            params[rows, 5] = ps
            lg = self._pe_extr_logg(p0, ci, ps, phi0_max, iota_max,
                                    psi_max, ln_snr)
            return -(lg + self._LOG_EXTR_UNIFORM_VOL)
        params[rows, 4] = xp.cos(iota_max % np.pi)
        params[rows, 5] = psi_max % np.pi
        params[rows, 3] = phi0_max % (2 * np.pi)
        return 0.0

    # TODO check: keep/remove/document -- dist-birth / replace extrinsics only; GB_RJ_FSTAT_DIST_BIRTH off
    def _pe_death_extr_corr(self, params, rows, phi0_max, iota_max,
                            psi_max, ln_snr, active=None):
        """Death-side mirror of :meth:`_pe_or_pin_extrinsics`.

        Knob OFF: ``0.0`` (uniform-wash constants stay), bit-identical.
        Knob ON: ``+(log g_mix(dead row's extrinsics | its OWN centers) +
        log V_extr)`` — the reverse (re-birth) density of the removed
        row's phi0/cos_iota/psi around the maximizers of ITS intrinsics,
        from the same center machinery the birth side uses (epoch table /
        unit cache / per-row solve), so the pair is exactly symmetric.
        The eps floor bounds the bill for rows whose extrinsics have
        drifted far from their maximizers.

        ``active`` overrides the gate exactly as in
        :meth:`_pe_or_pin_extrinsics` — the two MUST be passed the same
        value on the two sides of one proposal or the densities stop
        pairing.
        """
        _draw = self._pe_extr_active() if active is None else bool(active)
        if not _draw:
            return 0.0
        lg = self._pe_extr_logg(
            params[rows, 3], params[rows, 4], params[rows, 5],
            phi0_max, iota_max, psi_max, ln_snr)
        return lg + self._LOG_EXTR_UNIFORM_VOL

    @staticmethod
    def _fstat_ctr_mode() -> str:
        """Which F-stat center machinery runs: ``"epoch"`` (default) or
        ``"unit"``.

        USER RULING 2026-08-15: *"just compute the center distributions 1
        time when we build the fstat distribution in the first place (inside
        setup()). Compute them once, smear them out for inaccuracy issues
        and call it a day."*

        * ``epoch`` -- ONE batched sweep over the birth proposal's drawable
          f0 support at fit time (:meth:`GBSpecialRJFStatGridMove._install`),
          persisted in the epoch cache dir and looked up per row by f0
          (:meth:`_fstat_ctr_table_lookup`). No per-unit precompute, no
          lookup-miss fallback, NO per-row F-stat evaluation at propose time
          — the 109-953 s/propose center chain becomes a searchsorted.
        * ``unit`` -- the escape hatch: the per-unit countable-row hoist
          (:meth:`_precompute_fstat_centers`) exactly as before, bit-identical
          when selected.

        ``epoch`` silently degrades to ``unit`` for any move that has no
        table (an RJ fstat-birth move that never fits a grid, or an epoch
        whose support was empty) — see :meth:`_fstat_ctr_table_active`.

        Read from ``GB_FSTAT_CTR_MODE`` (default ``epoch``; the 9mo / 12mo
        launchers export ``epoch``) by :meth:`_fstat_ctr_table_active`,
        :meth:`_fstat_ctr_smear`, ``GBSpecialRJFStatGridMove._install_ctr_table``
        and the [FSTAT_CTR] log lines of the propose bodies. The centre
        tables matter only to the distance-birth / replace paths
        (``GB_RJ_FSTAT_DIST_BIRTH``, off in the launchers).

        Returns:
            str: ``"epoch"`` or ``"unit"`` (lower-cased, stripped).

        Raises:
            ValueError: When ``GB_FSTAT_CTR_MODE`` is anything else.
        """
        mode = os.environ.get("GB_FSTAT_CTR_MODE", "epoch").strip().lower()
        if mode not in ("epoch", "unit"):
            raise ValueError(
                f"GB_FSTAT_CTR_MODE must be 'epoch' or 'unit', got {mode!r}")
        return mode

    def _fstat_ctr_smear(self) -> float:
        """Multiplicative widening of the center lognormal's ``sigma``.

        ``GB_FSTAT_CTR_SMEAR`` always wins. Otherwise the default is
        MODE-DEPENDENT, because the two modes carry different staleness:

        * ``unit`` -> 1.5: the cache reads the walker-ref residual once per
          parity unit, so it covers mid-unit residual drift only.
        * ``epoch`` -> 2.0: the table is built once per fit epoch, so it
          covers up to ``GB_FSTAT_REFIT_EVERY`` proposes of residual drift
          PLUS the node-vs-row f0/Mc/sky mismatch of the nearest-node lookup.

        The smeared sigma feeds the draw AND both density sides identically
        (:meth:`_slot0_log_proposal`), so the proposal stays an exactly
        normalized (truncated) lognormal — just broader — and detailed
        balance is untouched.

        In the 9mo / 12mo runs (``GB_FSTAT_CTR_SMEAR`` unset, epoch mode)
        this is 2.0 and its only live reader is the [FSTAT_CTR] install line
        of ``GBSpecialRJFStatGridMove._install_ctr_table``; the smeared-sigma
        consumers sit behind ``GB_RJ_FSTAT_DIST_BIRTH`` (off).

        Returns:
            float: The sigma multiplier.
        """
        raw = os.environ.get("GB_FSTAT_CTR_SMEAR", "").strip()
        if raw:
            return float(raw)
        return 2.0 if self._fstat_ctr_mode() == "epoch" else 1.5

    # TODO check: keep/remove/document -- unit-open centre cache only; needs GB_RJ_FSTAT_DIST_BIRTH=1 (off by default and in the launchers)
    def _unit_cache_smear(self) -> float:
        """Smear for the UNIT-OPEN cache path specifically.

        The smear belongs to the serving MACHINERY's staleness, not the
        mode env: under ``GB_FSTAT_CTR_MODE=epoch`` + per-row-through-
        unit-cache (2026-08-27) the generic resolver would hand the
        unit cache the 2.0 EPOCH smear although it only carries mid-unit
        drift. Env override still always wins; otherwise the unit
        staleness class -> 1.5. The precompute AND the lookup-miss
        fallback both use this, preserving their identical-numbers
        invariant.
        """
        raw = os.environ.get("GB_FSTAT_CTR_SMEAR", "").strip()
        if raw:
            return float(raw)
        return 1.5

    def _fstat_ctr_table_active(self):
        """The live epoch center table, or ``None`` when it must not be used.

        ``None`` means "fall back to the unit hoist / per-round compute":
        either the mode knob selects ``unit``, or this move has no table
        (it never fitted a grid, or the epoch had no drawable f0 support).

        Called every orchestrated propose to fill the ``ctr_table`` flag of
        the rank directive, and by :meth:`_fstat_ctr_hoist_wanted`,
        :meth:`_flush_epoch_artifacts`, the [FSTAT_CTR] log lines and the
        distance-birth / replace centre blocks.

        Returns:
            dict or None: The installed table (device-resident arrays keyed
            ``f0_mHz``, ``ln_snr``, ``ln_A_max``, ``phi0``, ``iota``,
            ``psi``, ...), or ``None``.
        """
        if self._fstat_ctr_mode() != "epoch":
            return None
        return getattr(self, "_fstat_ctr_table", None)

    # TODO check: keep/remove/document -- distance-birth / replace centres only; GB_RJ_FSTAT_DIST_BIRTH off (default and launchers)
    def _fstat_ctr_table_lookup(self, rows_params):
        """Per-row centers from the epoch table — NEAREST node in f0.

        ``rows_params`` are sampling-basis rows (column 1 = f0 [mHz],
        column 2 = Mc), the SAME array the per-round F-stat path would have
        been handed; births look up at their drawn f0 and deaths at the
        leaf's current f0, so the pair is symmetric by construction.

        NEAREST, not interpolated. The stored tuple ``(phi0, iota, psi,
        A_max, F)`` is one joint F-stat maximum: adjacent nodes can sit on
        DIFFERENT sources (node spacing is ~the matched-filter peak width),
        and phi0/iota/psi are angles, so component-wise linear interpolation
        would blend incompatible maxima and wrap-average angles. Nearest
        keeps every row on a physically realizable maximum and pushes the
        node-vs-row mismatch entirely into the smear.

        Only the F-stat MAXIMUM comes from the table. ``(ln_center, sigma)``
        are re-derived per row through the shared
        :meth:`_dist_center_and_width` with the row's OWN ``(f0, Mc)``, so
        the distance basis' ``ln dist* = ln(amp_from_dist(f0, Mc, 1)/A_max)``
        keeps its exact per-row ``Mc**(5/3)`` scaling (that term spans ~11
        e-folds across the Mc prior — far beyond anything a smear could
        cover). Returns the ``_FSTAT_CTR_FIELDS`` 6-tuple.
        """
        xp = self.xp
        t = self._fstat_ctr_table
        f0_nodes = t["f0_mHz"]
        f0 = xp.asarray(rows_params[:, 1], dtype=xp.float64)
        n = int(f0_nodes.shape[0])
        hi = xp.clip(xp.searchsorted(f0_nodes, f0), 0, n - 1)
        lo = xp.clip(hi - 1, 0, n - 1)
        take_lo = xp.abs(f0 - f0_nodes[lo]) <= xp.abs(f0_nodes[hi] - f0)
        pos = xp.where(take_lo, lo, hi)
        ln_snr = t["ln_snr"][pos]
        A_max = xp.exp(t["ln_A_max"][pos])
        # clip(2F, 1) == exp(2 ln_snr) by construction, and only the clipped
        # combination enters _dist_center_and_width -> sigma == sigma_base.
        F = 0.5 * xp.exp(2.0 * ln_snr)
        ln_center, sigma = self._dist_center_and_width(rows_params, A_max, F)
        sigma = sigma * self._fstat_ctr_smear()
        return (t["phi0"][pos], t["iota"][pos], t["psi"][pos],
                ln_center, sigma, ln_snr)

    # TODO check: keep/remove/document -- distance-birth / replace centre solve (precompute + miss fallback); GB_RJ_FSTAT_DIST_BIRTH off
    def _fstat_ctr_compute(self, model, params, smear=None):
        """Batched F-stat center computation for a set of rows.

        The shared low-level path for the unit-open precompute
        (:meth:`_precompute_fstat_centers`) AND the per-round lookup-miss
        fallback (:meth:`_fstat_ctr_lookup`) — both MUST produce identical
        numbers for the same rows, so the ``GB_FSTAT_CTR_BATCH`` batching
        (default 4096, the comb sweep's proven batch), the Jaranowski-Krol
        inversion, the ``(ln_center, sigma)`` mapping and the
        ``GB_FSTAT_CTR_SMEAR`` widening all live here.

        Returns ``(phi0, iota, psi, ln_center, sigma, ln_snr)`` on
        ``self.xp``. ``ln_snr = ln sqrt(max(2F, 1))`` is the F-stat SNR at
        the center amplitude ``A_max`` (the same clipped ``2F`` that sets
        the pre-smear ``sigma = 1/snr`` in :meth:`_dist_center_and_width`;
        cached explicitly because the smear makes ``sigma`` unusable for
        recovering it). It is the quantity the SNR-truncated distance
        proposal turns into its analytic boundary: opt SNR scales as
        ``1/dist`` at fixed intrinsics, so ``SNR >= limit`` <=>
        ``ln dist <= ln_center + ln(snr_center/limit)`` (amplitude basis:
        ``lnA >= ln_center - ln(snr_center/limit)``).
        """
        xp = self.xp
        n = int(params.shape[0])
        walker_ref = getattr(self, "_fstat_walker_ref", 0)
        batch = int(os.environ.get("GB_FSTAT_CTR_BATCH", "4096"))
        A = xp.zeros(n)
        phi0 = xp.zeros(n)
        iota = xp.zeros(n)
        psi = xp.zeros(n)
        F = xp.zeros(n)
        for st in range(0, n, batch):
            en = min(st + batch, n)
            (A[st:en], phi0[st:en], iota[st:en], psi[st:en],
             F[st:en]) = self._fstat_dist_centers(
                model, params[st:en], walker_ref)
        # ---- fstat_ctr_map ----------------------------------------------
        # (A_max, F) -> the slot-0 lognormal (ln_center, sigma) + ln_snr.
        # Small elementwise device work; expected to be a rounding error
        # against the scorer. Named so it can be ruled OUT.
        _t_map = _tmark_start(getattr(self, "_prop_timer", None))
        ln_center, sigma = self._dist_center_and_width(params, A, F)
        # Snapshot-drift smear (user ruling 2026-08-14): the cache reads the
        # live walker-ref residual ONCE at unit open, so the lognormal is
        # WIDENED by _fstat_ctr_smear (unit-mode default 1.5x) to cover mid-unit
        # residual drift. The smeared sigma feeds BOTH the draw and the
        # forward/reverse densities, so the proposal remains exactly
        # detailed-balance-valid -- just broader. (A search-mode variant
        # that re-centers without paying the density -- deliberately
        # breaking detailed balance for faster burn-in -- was considered
        # and PARKED, user 2026-08-14: "maybe not ideal".)
        # smear=None -> the mode-resolved default (table/epoch callers);
        # the unit-cache precompute + its lookup fallback pass
        # _unit_cache_smear() explicitly (machinery-staleness, 2026-08-27).
        sigma = sigma * (self._fstat_ctr_smear() if smear is None
                         else float(smear))
        ln_snr = 0.5 * xp.log(xp.clip(2.0 * F, 1.0, None))
        _tmark_end(getattr(self, "_prop_timer", None), "fstat_ctr_map",
                   _t_map)
        return phi0, iota, psi, ln_center, sigma, ln_snr

    # TODO check: keep/remove/document -- _fstat_ctr_audit helper only; GB_FSTAT_CTR_AUDIT unset (launchers keep it absent)
    @staticmethod
    def _circ_absdiff(a, b, period, xp):
        """Shortest-arc |a-b| on a circle of the given period."""
        d = xp.abs(a - b) % period
        return xp.minimum(d, period - d)

    # TODO check: keep/remove/document -- _fstat_ctr_audit helper only; GB_FSTAT_CTR_AUDIT unset (launchers keep it absent)
    @staticmethod
    def _absdiff_summary(d, xp):
        """``(median, p90, max)`` of a delta array; NaNs on an empty one."""
        if int(d.shape[0]) == 0:
            return float("nan"), float("nan"), float("nan")
        return (float(xp.median(d)), float(xp.percentile(d, 90)),
                float(d.max()))

    # TODO check: keep/remove/document -- GB_FSTAT_CTR_AUDIT reader; only _fstat_ctr_audit; the knob is unset in the launchers
    def _fstat_ctr_audit_rows(self) -> int:
        """How many rows to audit table-vs-per-row (0 = off, the default).

        ``GB_FSTAT_CTR_AUDIT``: unset/"0" off; "1" = the 4096-row default
        sample; any other positive integer = that many rows.
        """
        v = os.environ.get("GB_FSTAT_CTR_AUDIT", "0").strip()
        if v in ("", "0", "off", "false"):
            return 0
        if v in ("1", "on", "true"):
            return 4096
        try:
            return max(int(v), 0)
        except ValueError:
            return 0

    # TODO check: keep/remove/document -- diagnostic; only _precompute_fstat_centers (distance birth off); GB_FSTAT_CTR_AUDIT unset
    def _fstat_ctr_audit(self, params, phi0, iota, psi, ln_center, ln_snr):
        """DIAGNOSTIC: how far is the epoch TABLE from the per-row solve?

        The per-row F-stat center solve is the dominant cost of the search
        move (~725-743 s/propose = ~63% of it, snapshot 12) and the table
        is the cheap alternative, retired for candidate quality by the
        2026-08-26 per-row ruling without anyone measuring the gap. This
        logs that gap on a subsample of rows the precompute has ALREADY
        solved per-row.

        COST (corrected 2026-08-29; the earlier "one extra, near-free table
        lookup and nothing else" here was wrong in KIND, though right in
        order of magnitude). Per unit it runs the table lookup PLUS seven
        delta arrays through median / p90 / max, and ``_absdiff_summary``
        pulls every one of those 21 scalars to the host with ``float()``.
        Measured on CPU at the 4096-row default sample: ~6.5 ms/unit, i.e.
        ~3x the bare lookup, ~1 s per 511k-row propose -- negligible as
        ARITHMETIC. What it is NOT free of is SYNCHRONIZATION: those 21
        ``float()`` calls are 21 forced device syncs per unit, sitting
        inside the ``rj_fstat_centers`` span, so under
        ``GB_PROP_TIMING_SYNC=0`` they can pull queued kernel time INTO
        that span. That is a caveat about the timer, not an explanation of
        the stage: rj_fstat_centers is independently confirmed to be ~99.8%
        the per-row solve. Its own cost is now measured by the
        ``fstat_ctr_audit`` sub-stage; do not re-derive it by subtraction.

        NEVER feeds a proposal -- read-only, no sampling or
        detailed-balance consequence. Off by default
        (:meth:`_fstat_ctr_audit_rows`).

        Reported per output: phi0 (circular, 2*pi), cos(iota) (the actual
        sampled column), psi (circular, pi -- psi is degenerate mod pi),
        ln_center (pure A_max offset: the table lookup re-derives the
        amp_from_dist(f0, Mc) factor per row, so the row's own Mc**(5/3)
        scaling cancels out of this delta) and ln_snr (the F offset, which
        sets the proposal width and the SNR truncation boundary). Also
        reported: the f0 distance to the matched node and the node's OWN
        Mc vs the row's -- the mismatch that drives the rest, and the
        reason a nearest-in-f0 key cannot be extended to more dimensions
        (the table carries ONE node per f0; its mc/alpha/sin_delta are the
        grid's argmax AT that f0, not an independent axis to key on).
        """
        n_aud = self._fstat_ctr_audit_rows()
        if n_aud <= 0 or self._fstat_ctr_table_active() is None:
            return
        xp = self.xp
        n = int(params.shape[0])
        if n == 0:
            return
        step = max(n // n_aud, 1)
        sel = xp.arange(0, n, step)[:n_aud]
        p = params[sel]
        # Audit volume, so the fstat_ctr_audit stage can be normalized per
        # row. NB the "one extra table lookup per sampled row" reading of
        # this method is INCOMPLETE: the lookup is followed by 7 delta
        # arrays x 3 reductions, and _absdiff_summary pulls each result to
        # the host with float() -- ~21 forced device syncs per unit.
        _tm_aud = getattr(self, "_prop_timer", None)
        if _tm_aud is not None:
            _tm_aud.count("fstat_ctr_audit_rows", int(sel.shape[0]))
            _tm_aud.count("fstat_ctr_audit_units", 1)
        try:
            t_phi0, t_iota, t_psi, t_lnc, _t_sig, t_lnsnr = (
                self._fstat_ctr_table_lookup(p))
        except Exception as e:  # pragma: no cover - diagnostic only
            logger.info("%s [FSTAT_CTR_AUDIT] lookup failed: %r", self.name, e)
            return
        d_phi0 = self._circ_absdiff(phi0[sel], t_phi0, 2 * np.pi, xp)
        d_ciota = xp.abs(xp.cos(iota[sel]) - xp.cos(t_iota))
        d_psi = self._circ_absdiff(psi[sel], t_psi, np.pi, xp)
        d_lnc = xp.abs(ln_center[sel] - t_lnc)
        d_lnsnr = xp.abs(ln_snr[sel] - t_lnsnr)
        # Node mismatch driving the above (own searchsorted so the
        # production lookup is untouched).
        t = self._fstat_ctr_table
        f0n = t["f0_mHz"]
        f0 = xp.asarray(p[:, 1], dtype=xp.float64)
        nn = int(f0n.shape[0])
        hi = xp.clip(xp.searchsorted(f0n, f0), 0, nn - 1)
        lo = xp.clip(hi - 1, 0, nn - 1)
        pos = xp.where(xp.abs(f0 - f0n[lo]) <= xp.abs(f0n[hi] - f0), lo, hi)
        d_f0 = xp.abs(f0 - f0n[pos])
        mc_node = t.get("mc")
        d_mc = (xp.abs(xp.asarray(p[:, 2], dtype=xp.float64) - mc_node[pos])
                if mc_node is not None else xp.zeros(0))
        f = lambda d: "%.4g/%.4g/%.4g" % self._absdiff_summary(d, xp)
        logger.info(
            "%s [FSTAT_CTR_AUDIT] table-vs-perrow on %d rows "
            "(med/p90/max): dphi0=%s rad | dcos_iota=%s | dpsi=%s rad | "
            "dln_center=%s (= |ln A_max| offset) | dln_snr=%s || node gap: "
            "df0=%s mHz, dMc=%s",
            self.name, int(sel.shape[0]), f(d_phi0), f(d_ciota), f(d_psi),
            f(d_lnc), f(d_lnsnr), f(d_f0), f(d_mc),
        )

    # TODO check: keep/remove/document -- only _run_band_unit under _fstat_ctr_hoist_wanted, which is False without GB_RJ_FSTAT_DIST_BIRTH (off)
    def _precompute_fstat_centers(self, model, band_sorter, subset):
        """Unit-open F-stat center cache for the distance-birth proposal.

        The job-187 sync autopsy measured the per-round center chain at
        735 s/propose — half the rj black box — for math whose inputs are
        all fixed at unit open: birth coordinates are pre-drawn at sorter
        build, an alive row's coordinates cannot change before its single
        RJ pick (``has_run_rj``; in-model updates only touch rows AFTER
        they pool), and the parent residual is in exactly the state the
        first pick round would see (the parity class is opened before
        :meth:`_run_band_unit`). So the (A, phi0, iota, psi, F) maxima and
        the slot-0 ``(ln_center, sigma)`` are computed ONCE here, batched
        through the F-stat comp (:meth:`_fstat_ctr_compute`), and looked up
        per round. Mid-unit drift of the reference walker's residual (its
        own accepted flips) is the same order of approximation the
        per-round path already accepted mid-propose — and the cache is at
        least internally consistent across the unit where the per-round
        path drifted.

        COUNTABLE-ONLY precompute (2026-08-15; job-195 measured
        rj_fstat_centers at ~372 s/propose with ~80% of the hoist spent on
        AT-CAP birth RESERVE rows at cap 1-2): only rows that can actually
        consume a center this unit are precomputed —

        - ALIVE rows. NOT skippable: every death pick evaluates the
          REVERSE-proposal density at its own center
          (``_run_rj_step``'s death block), so alive rows consume centers.
        - DEAD rows of cells BELOW cap at unit open (pickable births).
          Dead rows of AT-CAP cells never reach a center lookup while the
          cell stays capped: under live-cap gating they are never picked,
          and under the ``GB_RJ_LIVE_CAP_PICK=0`` regimes they are either
          excluded from the subset (``GB_RJ_SKIP_CAPPED=1``) or -inf'ed at
          the prior gate before ``birth_k`` is formed.

        THE TRAP this pairs with (same-commit user constraint): under
        ``GB_RJ_LIVE_CAP_PICK=1`` leaf caps change MID-propose — a cell
        freed by an accepted death exposes its reserve rows to the pick
        pool, and the cache lacks them. :meth:`_fstat_ctr_lookup` therefore
        carries an inline per-round fallback: a miss on a row that belongs
        to this unit (``unit_ids``) computes the missing centers through
        the SAME :meth:`_fstat_ctr_compute` path (batched over that round's
        misses) and appends them, so a row misses at most once; the
        snapshot smear covers the mid-unit residual skew exactly as it does
        for the precomputed rows. A miss on a row OUTSIDE the unit is still
        the loud stale-cache RuntimeError.
        """
        xp = self.xp
        # Sub-span decomposition of the rj_fstat_centers span (see
        # _FSTAT_CTR_SUBSTAGES for what each number means under
        # GB_PROP_TIMING_SYNC=0 vs =1/all). Marks, not `with` blocks, so the
        # body keeps its indentation and its exact statement order --
        # nothing here touches the RNG, the proposal values or acceptance.
        tm = getattr(self, "_prop_timer", None)
        ids = subset.inds_main_band_sorter
        if int(len(ids)) == 0:
            return None
        # ---- fstat_ctr_select -------------------------------------------
        # Countable-row selection + the coordinate gather. Expected to be
        # small: the census arithmetic (see _FSTAT_CTR_SUBSTAGES) already
        # puts ~99.8% of the stage in the solve below. Named so that stays
        # CHECKED rather than assumed -- and note the CuPy boolean fancy
        # index ``ids[countable]`` is the first device sync inside the
        # span, so under GB_PROP_TIMING_SYNC=0 it can absorb drain from the
        # unit open (buffer_build, the NM lane snapshot) and read high.
        _t_sel = _tmark_start(tm)
        # Full unit membership (ascending), kept for the lookup fallback's
        # reserve-row vs foreign-id distinction.
        unit_ids = xp.asarray(ids)
        cap_m = getattr(self, "_rj_at_cap_mask", None)
        if cap_m is not None:
            # subset.inds is the per-row alive bool aligned with
            # inds_main_band_sorter — same countable arithmetic as
            # _run_band_unit's scheduler-budget init.
            countable = subset.inds | ~cap_m[ids]
            ids = ids[countable]
        params = band_sorter.coords[ids]
        _tmark_end(tm, "fstat_ctr_select", _t_sel)
        # ---- fstat_ctr_solve --------------------------------------------
        # THE STAGE. The per-row F-stat centre solve is ~99.8% of
        # rj_fstat_centers (nine per-unit census lines summing to ~1,339 s
        # against a reported 1,334.874 s on the v7 snapshot). It is the
        # phase the [FSTAT_CTR] census line below reports PER UNIT, so
        # ``fstat_ctr_solve`` accumulates to the SUM of those nine numbers.
        # Its interior -- the thing nobody has measured -- decomposes into
        # fstat_nm_transform / fstat_nm_{lanes,routed} / fstat_nm_invert /
        # fstat_ctr_map. ``_t0`` is opened INSIDE the mark so the census
        # line keeps exactly its historical meaning.
        _t_solve = _tmark_start(tm)
        _t0 = time.perf_counter()
        phi0, iota, psi, ln_center, sigma, ln_snr = self._fstat_ctr_compute(
            model, params, smear=self._unit_cache_smear())
        _tmark_end(tm, "fstat_ctr_solve", _t_solve)
        # ---- fstat_ctr_census -------------------------------------------
        # Per-unit precompute census (2026-08-15, job-195 diagnostic: the
        # production rj_fstat_centers stage jumped 374 -> 1953 s/propose on
        # identical code with caps/cells/rounds flat -- this line pins
        # whether the ROW POPULATION or the PER-ROW F-stat cost grew).
        # NOTE FOR ANYONE SUMMING THESE LINES: one is emitted PER BAND UNIT
        # and the move runs NINE units per propose. Nine lines, not one,
        # make up rj_fstat_centers; treating a single line as the whole
        # precompute invents a ~1,185 s phantom hole (2026-08-29).
        # ``int(subset.inds.sum())`` is a device sync evaluated BEFORE the
        # elapsed read, so the census line's "in %.2fs" corresponds to
        # ``fstat_ctr_solve + fstat_ctr_census``, not to solve alone.
        _t_cen = _tmark_start(tm)
        _n_unit = int(len(unit_ids))
        _n_rows = int(len(ids))
        _n_alive = int(subset.inds.sum()) if _n_unit else 0
        logger.info(
            "[FSTAT_CTR %s] unit precompute: %d rows (%d alive / %d "
            "countable-birth; %d at-cap excluded of %d unit rows) in %.2fs; "
            "propose fallback rows so far %d",
            self.name, _n_rows, _n_alive, _n_rows - _n_alive,
            _n_unit - _n_rows, _n_unit, time.perf_counter() - _t0,
            int(getattr(self, "_fstat_ctr_fallback_rows", 0)),
        )
        _tmark_end(tm, "fstat_ctr_census", _t_cen)
        # ---- fstat_ctr_audit --------------------------------------------
        # DIAGNOSTIC (GB_FSTAT_CTR_AUDIT, default off; ARMED IN v7): measure
        # the epoch table against the per-row values just solved. Read-only
        # -- it never feeds a proposal. It runs AFTER the census line, so
        # its cost sat inside the rj_fstat_centers span but OUTSIDE the
        # census number and was invisible until this mark. It is NOT "one
        # extra table lookup": besides the lookup it takes 7 delta arrays
        # through median/p90/max and pulls all 21 of those scalars to the
        # host with ``float()``. Measured ~6.5 ms/unit on CPU (~1 s per
        # propose) -- small against a ~1,331 s stage, but now measured
        # rather than asserted.
        _t_aud = _tmark_start(tm)
        try:
            self._fstat_ctr_audit(params, phi0, iota, psi, ln_center, ln_snr)
        except Exception as e:  # pragma: no cover - never kill a propose
            logger.info("%s [FSTAT_CTR_AUDIT] skipped: %r", self.name, e)
        _tmark_end(tm, "fstat_ctr_audit", _t_aud)
        # ---- fstat_ctr_pack ---------------------------------------------
        # Pure host dict assembly: the decomposition's NOISE FLOOR. If this
        # is ever non-trivial, the surrounding numbers are drain, not work.
        _t_pack = _tmark_start(tm)
        out = {
            # ids is ascending by construction (arange[bool] in
            # get_subset_inds; the countable mask preserves that order) --
            # _fstat_ctr_lookup relies on it.
            "ids": xp.asarray(ids),
            "unit_ids": unit_ids,
            "phi0": phi0, "iota": iota, "psi": psi,
            "ln_center": ln_center, "sigma": sigma, "ln_snr": ln_snr,
            "n_miss": 0,
        }
        _tmark_end(tm, "fstat_ctr_pack", _t_pack)
        if tm is not None:
            tm.count("fstat_ctr_units", 1)
            tm.count("fstat_ctr_rows", _n_rows)
            tm.count("fstat_ctr_atcap_excluded", _n_unit - _n_rows)
        return out

    # TODO check: keep/remove/document -- unit-cache gather of the distance-birth / replace blocks only; GB_RJ_FSTAT_DIST_BIRTH off
    def _fstat_ctr_lookup(self, rows_ids, model=None, band_sorter=None):
        """Cache positions of main-sorter ``rows_ids`` (verified gather).

        Countable-only cache (see :meth:`_precompute_fstat_centers`): a
        miss on a row that belongs to this unit (``unit_ids``) is a
        live-cap reserve row exposed mid-unit — its centers are computed
        inline through the SAME :meth:`_fstat_ctr_compute` path (batched
        over the round's misses) and APPENDED to the cache, so each row
        misses at most once. A miss on a row outside the unit means the
        cache is stale/foreign — fail loudly, the factors it would produce
        are silently wrong.
        """
        xp = self.xp
        c = self._fstat_ctr
        rows_ids = xp.asarray(rows_ids)
        n_cache = int(c["ids"].shape[0])
        pos = xp.searchsorted(c["ids"], rows_ids)
        if n_cache:
            # Clip the gather: searchsorted returns n_cache for ids beyond
            # the last cached id (a miss, not an index error).
            hit = c["ids"][xp.minimum(pos, n_cache - 1)] == rows_ids
        else:
            hit = xp.zeros(rows_ids.shape, dtype=bool)
        if bool(hit.all()):
            return pos
        miss_ids = xp.unique(rows_ids[~hit])
        unit_ids = c.get("unit_ids")
        in_unit = xp.zeros(miss_ids.shape, dtype=bool)
        if unit_ids is not None and int(unit_ids.shape[0]):
            upos = xp.minimum(
                xp.searchsorted(unit_ids, miss_ids),
                int(unit_ids.shape[0]) - 1,
            )
            in_unit = unit_ids[upos] == miss_ids
        if not bool(in_unit.all()):
            raise RuntimeError(
                f"{self.name}: F-stat center cache does not cover the "
                "picked rows and they are outside the unit's subset "
                "(stale unit cache?)"
            )
        if model is None or band_sorter is None:
            raise RuntimeError(
                f"{self.name}: F-stat center cache miss on in-unit reserve "
                "rows but the caller supplied no model/band_sorter for the "
                "inline fallback"
            )
        # ---- fstat_ctr_miss_fallback ------------------------------------
        # Live-cap reserve rows exposed mid-unit: a SECOND per-row F-stat
        # solve, inside a pick round, billed to the per-round
        # rj_fstat_centers mark rather than to the unit-open span. Named so
        # the two solves can never be confused for one. Its scorer phases
        # still show up under fstat_nm_* (shared instrumentation).
        _tm_fb = getattr(self, "_prop_timer", None)
        _t_fb = _tmark_start(_tm_fb)
        new_vals = self._fstat_ctr_compute(
            model, band_sorter.coords[miss_ids],
            smear=self._unit_cache_smear())
        new_ids = xp.concatenate([c["ids"], miss_ids])
        order = xp.argsort(new_ids)
        c["ids"] = new_ids[order]
        for name, vals in zip(self._FSTAT_CTR_FIELDS, new_vals):
            c[name] = xp.concatenate([c[name], vals])[order]
        c["n_miss"] = int(c.get("n_miss", 0)) + int(miss_ids.shape[0])
        _tmark_end(_tm_fb, "fstat_ctr_miss_fallback", _t_fb)
        if _tm_fb is not None:
            _tm_fb.count("fstat_ctr_miss_rows", int(miss_ids.shape[0]))
        self._fstat_ctr_fallback_rows = (
            int(getattr(self, "_fstat_ctr_fallback_rows", 0))
            + int(miss_ids.shape[0])
        )
        logger.debug(
            "%s: F-stat center cache fallback computed %d reserve rows "
            "(unit total misses %d)", self.name, int(miss_ids.shape[0]),
            c["n_miss"])
        return xp.searchsorted(c["ids"], rows_ids)

    # TODO check: keep/remove/document -- only the dist-birth / replace centre blocks; GB_RJ_FSTAT_DIST_BIRTH off (default + launchers)
    @staticmethod
    def _snr_trunc_floor(lim) -> float:
        """The SCALAR boundary the SNR-truncated distance draw is built on.

        ``GB_RJ_SNR_TRUNC_DIST`` truncates the birth/replace distance draw
        at the SNR floor and charges the truncated density -- including its
        per-row ``-log Phi(alpha)`` normalization -- on BOTH sides of the RJ
        factor, so detailed balance stays exact only while the boundary the
        density is normalized against is the boundary the draw actually
        used.

        With a per-(walker, band) floor the obvious move is to truncate each
        row at its own value. This deliberately does NOT: it takes the
        MINIMUM floor in force anywhere and truncates every row there.

        Why the minimum and not the row's own: the truncation is an
        EFFICIENCY device, not a correctness one (the hard clamp downstream
        is what actually enforces the boundary). Truncating at the minimum
        is strictly WIDER than any row needs, so no row is ever drawn
        outside a region its own density covers -- a coarse-floor row can
        still draw below its own floor and be clamped, exactly as it was
        before the truncation existed. Truncating each row at its own floor
        would also be correct, but it makes the normalization per-row in a
        second place and buys only the proposals a coarse row would have
        wasted; the min keeps one scalar flowing through
        ``_snr_trunc_alpha`` and cannot desynchronize the two density
        sides.
        """
        if np.ndim(lim) == 0:
            return float(lim)
        return float(np.min(_to_numpy(lim)))

    # TODO check: keep/remove/document -- dist-birth chain; every call site needs GB_RJ_FSTAT_DIST_BIRTH (off by default + launchers)
    def _rj_birth_perrow(self) -> bool:
        """Per-row F-stat centers for this move's fstat births/deaths?

        USER RULING 2026-08-26 (completes the replace-move candidate-
        quality fix 323ebf4b): SEARCH-cycle fstat RJ moves evaluate the
        exact JKS maximizers (phi0/iota/psi + A_max distance center) at
        each row's DRAWN (f0, Mc, sky) at proposal time — the f0-only
        epoch table hands out the NODE-argmax extrinsics, which can be
        badly inconsistent with the drawn intrinsics (the replace
        forensics' match-0.001 root cause). Death rows inside the same
        move take the same branch, so the forward/reverse densities stay
        exactly symmetric; ``rj_prior_removal`` is untouched (prior
        reverse density, no fstat centers). Cost: one batched F-stat
        solve over the birth/death rows per RJ step (~0.1 s at probe
        scale).

        ``GB_RJ_BIRTH_CTR_MODE``: ``auto`` (default) = per-row for moves
        with "search" in the name (the band-shutoff scoping idiom),
        table for PE moves; ``perrow`` / ``table`` force either way.
        """
        mode = os.environ.get("GB_RJ_BIRTH_CTR_MODE", "auto").strip().lower()
        if mode == "perrow":
            return True
        if mode == "table":
            return False
        return "search" in str(getattr(self, "name", "")).lower()

    # TODO check: keep/remove/document -- dist-birth chain; read only under GB_RJ_FSTAT_DIST_BIRTH (off; launchers export the knob 1, inert)
    def _perrow_unit_cache(self) -> bool:
        """Route per-row F-stat centers through the UNIT-OPEN cache?

        2026-08-27: job 349's [GB_TIMING] measured ``rj_fstat_centers``
        at 726 s/row -- the per-row ruling (2026-08-26) bypassed the
        f0-node epoch TABLE (its target) but ALSO the job-195 unit-open
        center cache (collateral), so every pick round recomputed
        centers whose inputs are fixed at unit open: birth coords are
        pre-drawn at sorter build, alive coords cannot change before
        their single in-model block at unit end, and the F-stat ignores
        the extrinsic columns an accepted birth overwrites. Default ON:
        per-row mode keeps its EXACT per-row values (the cache's
        ``_fstat_ctr_compute`` is the same ``_fstat_dist_centers`` +
        ``_dist_center_and_width`` path, batched once per unit, with the
        blessed unit-mode snapshot smear widening sigma and the lookup's
        inline miss fallback for cap-freed rows). Detailed balance: the
        center remains one deterministic function of (intrinsics,
        unit-open walker-ref residual) shared by the forward and reverse
        densities -- the exact convention the 2026-08-14/15 unit-cache
        rulings blessed. ``GB_FSTAT_PERROW_UNIT_CACHE=0`` restores the
        per-round direct computation bit-for-bit.
        """
        return os.environ.get("GB_FSTAT_PERROW_UNIT_CACHE", "1") != "0"

    # TODO check: keep/remove/document -- called per unit but returns False at once without GB_RJ_FSTAT_DIST_BIRTH (off by default + launchers)
    def _fstat_ctr_hoist_wanted(self) -> bool:
        """Should this unit run the unit-open center precompute?

        Historical behavior: hoist only when NO epoch table is live (the
        table served every lookup). With per-row mode bypassing a live
        table, the hoist must run anyway (else per-row falls through to
        the 726 s/row per-round path) -- gated by
        :meth:`_perrow_unit_cache`. Replace keeps its direct per-row
        evaluations (small row counts; its candidates are fresh draws).

        False unless ``rj_fstat_dist_birth`` (``GB_RJ_FSTAT_DIST_BIRTH``,
        off by default and in the 9mo / 12mo launchers), so the
        ``GB_RJ_FSTAT_CTR_HOIST`` knob (default 1) is never consulted there.
        Called once per unit by :meth:`_run_band_unit`.

        Returns:
            bool: True to run :meth:`_precompute_fstat_centers` at unit open.
        """
        if not getattr(self, "rj_fstat_dist_birth", False):
            return False
        if getattr(self, "rj_replace", False):
            return False
        if os.environ.get("GB_RJ_FSTAT_CTR_HOIST", "1") != "1":
            return False
        if self._fstat_ctr_table_active() is None:
            return True
        return self._rj_birth_perrow() and self._perrow_unit_cache()

    # TODO check: keep/remove/document -- only inside the dist-birth block of _run_rj_step; GB_RJ_FSTAT_DIST_BIRTH off
    def _resolve_rj_ctr(self, tbl, ctr):
        """Resolve which (epoch table, unit cache) an RJ step consumes.

        Per-row mode always bypasses the f0-node TABLE (the 2026-08-26
        ruling's target: node-argmax extrinsics inconsistent with the
        drawn intrinsics). The unit cache survives the bypass under
        :meth:`_perrow_unit_cache` (default) -- exact per-row values,
        computed once per unit; ``GB_FSTAT_PERROW_UNIT_CACHE=0`` drops
        it too and every round computes directly.
        """
        if tbl is not None and self._rj_birth_perrow():
            tbl = None
            if not self._perrow_unit_cache():
                ctr = None
        return tbl, ctr

    #: The multi-rank F-stat fit's replicated reference row (parallel-fit spec
    #: 2026-09-16, decision 2): ``gb_fstat_ref_row`` sets these on EVERY
    #: compute rank, and the head releases its own at the end of the fit
    #: (:meth:`_fstat_release_ref_row`). Class-level defaults so a fresh move
    #: -- or a ``__new__`` skeleton in the tests -- never ``AttributeError``s.
    #: ``_fstat_ref_branches`` is the head-local hand-off into its own copy of
    #: the op body (a branch dict is not shippable); ``_gb_free_n_live`` is
    #: what the GB-free window last restored, published so the head's log line
    #: reports a measured count instead of a guess.
    _fstat_ref_holder = None
    _fstat_ref_call = None
    _fstat_ref_walker = None
    _fstat_ref_branches = None
    # ---- the F-stat epoch fit's fan-out commands ---------------------------
    #
    # ``gb_fstat_ref_row``, ``gb_fstat_comb``, ``gb_fstat_stage_b`` and
    # ``gb_fstat_release``.
    # These are NOT part of the per-propose session above: the head issues
    # them from ``setup()``, where no session (and no state slice) exists on
    # any rank. They are served here, on the base, next to the other
    # ``_gb_serve_*`` bodies ``gf_serve`` dispatches to; the head-side work
    # they support (``_gb_free_residual``, ``_fstat_call``) belongs to
    # :class:`GBSpecialRJFStatGridMove`, which is the only class that ever
    # issues them.

    @staticmethod
    def _fstat_ref_row_payload(w_global, owner_rank, local_index,
                               gb_free_requested):
        """The command payload every rank shares.

        Identical on every rank, which is what keeps the op symmetric: each
        one derives ``root = layout.fanout_rank(owner_rank)`` from these
        fields, and a rank-dependent ``owner_rank`` would have them
        broadcasting against different roots and deadlock the run. (The owner
        alone additionally gets a ``gb_branch`` slice bolted on -- see
        :meth:`_fstat_ref_row_fanout` -- which no other rank reads.)

        ``gb_free_requested`` is what the head ASKED FOR, env flag included,
        so a rank that skipped the window can be told apart from a run with
        ``GB_FSTAT_GB_FREE=0``. Read on the OWNER only, which warns in its
        own log when the head asked for the window and no branch reached it
        (the head's :meth:`_warn_if_gb_free_missed` says the same thing on
        the other side of the wire, off its own local flag -- so the fact is
        recorded on both the rank that failed to open the window and the
        rank an operator reads first).

        Args:
            w_global (int): Global index of the reference walker.
            owner_rank (int): Fan-out rank whose block holds it.
            local_index (int): Its row inside the owner's block.
            gb_free_requested (bool): Whether the head asked for the GB-free
                window.

        Returns:
            dict: ``walker_ref``, ``owner_rank``, ``local_index``,
            ``gb_free``.
        """
        return {
            "walker_ref": int(w_global),
            "owner_rank": int(owner_rank),
            "local_index": int(local_index),
            "gb_free": bool(gb_free_requested),
        }

    def _fstat_ref_branch_slice(self, branches, w0, w1):
        """The owner block's COLD GB branch, as plain host arrays for the wire.

        The GB-free window is the reason the owner needs a branch at all, and
        a rank has none during ``setup()`` -- no session is open, so no state
        slice has been shipped. This is what the head sends instead.

        WHAT ``BandSorter`` ACTUALLY NEEDS (read, not assumed): its non-copy
        constructor touches ``gb_branch.shape``, ``gb_branch.inds`` and
        ``gb_branch.coords`` and nothing else (``gbbands.py`` :5564-5578 and
        :5627); it stores the object as ``gb_branch_orig``, which no other
        code in the tree ever reads back. ``branch_supplemental`` is NOT
        load-bearing here -- the per-source labels (``temp_inds`` /
        ``walker_inds`` / ``leaf_inds``) are derived from the SHAPE, the band
        assignment from ``coords`` through the move's own
        ``parameter_transforms``, and ``N_vals`` from the sorter's
        ``band_N_vals``. So a bare ``Branch(coords, inds=inds)`` is enough,
        and that is the cheapest thing that can be.

        SLICED TO THE BLOCK AND TO TEMP 0. ``_gb_free_residual`` selects with
        ``dict(temp=0, walker=..., apply_inds=True)`` and never reads another
        temperature, so the hot rungs are pure payload weight. Slicing the
        walker axis to ``[w0, w1)`` is what makes ``walker=local_index``
        address the branch column and the owner's ACA row identically --
        ``adjust_sources_in_residual_buffer`` passes ``subset.walker_inds``
        straight into ``fill_template`` as the ACA row index, so the branch's
        walker axis MUST be the rank's block.

        At 6 months with ``B = 5`` this is ~3.6 MB of coords + inds.

        Args:
            branches (dict or None): The head's ``{branch_name: Branch}``.
            w0 (int): First global walker of the owner's block.
            w1 (int): One past its last walker.

        Returns:
            dict or None: ``{"coords", "inds"}`` host arrays of shape
            ``(1, w1 - w0, nleaves_max[, ndim])``, or None without a branch.
        """
        branch = (branches or {}).get(self.branch_name)
        if branch is None:
            return None
        coords = np.asarray(_to_numpy(branch.coords))[0:1, int(w0):int(w1)]
        inds = np.asarray(_to_numpy(branch.inds))[0:1, int(w0):int(w1)]
        return {
            "coords": np.ascontiguousarray(coords),
            "inds": np.ascontiguousarray(inds.astype(bool)),
        }

    def _fstat_ref_branch_from_payload(self, blob):
        """Rebuild the ``{branch_name: Branch}`` dict from a shipped slice.

        Args:
            blob (dict or None): What :meth:`_fstat_ref_branch_slice`
                shipped.

        Returns:
            dict or None: ``{branch_name: eryn.state.Branch}``, or None for an
            empty blob.
        """
        if not blob:
            return None
        return {
            self.branch_name: Branch(
                np.ascontiguousarray(np.asarray(blob["coords"])),
                inds=np.ascontiguousarray(np.asarray(blob["inds"]).astype(bool)),
            )
        }

    @staticmethod
    def _fstat_ref_shard(acs, row):
        """``(view, intra_row)``: the shard OWNING one ACA row, and its index.

        Under the one-rank-per-GPU layout a rank's ACA is single-shard and
        this is the identity ``(acs, row)``. It is NOT single-shard at
        ``n_compute == 1`` on a multi-GPU box -- the production config when
        this was written --
        where ``linear_data_arr`` holds one buffer PER DEVICE: there
        ``linear_data_arr[0]`` is only the first device's rows and
        ``acs_total_entries`` is the total, so a global row index would
        reshape the first shard into the wrong row count and slice a walker
        that does not live there. Same resolution
        :meth:`_RoutedBandEngine.route_fstat_ll` makes for every routed
        F-stat call, through the same cached lookup tables.

        Args:
            acs: The rank's analysis container array.
            row (int): ACA row index.

        Returns:
            tuple: ``(view, intra_row)`` -- the owning shard view (``acs``
            itself when single-shard) and the row inside it.
        """
        if len(acs.linear_data_arr) <= 1:
            return acs, int(row)
        split_map, intra_map = shard_lookup_maps(acs)
        view = _RoutedBandEngine._shard_views(acs)[int(split_map[int(row)])]
        return view, int(intra_map[int(row)])

    def _gb_serve_fstat_ref_row(self, payload, clock, model):
        """Replicate the reference walker's residual + inverse-PSD rows.

        SYMMETRIC: the fan-out comm IS ``ComputeService``'s comm, it contains
        every compute rank and only compute ranks, and every one of them --
        the head included -- enters this body exactly once per command, so
        the ``Bcast`` inside it is legal. Every path below reaches the SAME
        broadcasts in the same order: the only branch that differs by rank
        (``is_owner``) fills the buffers on one side and allocates them on
        the other, and neither side returns early.

        THE STATUS SLOT IS NOT OPTIONAL. Unlike
        ``WalkerFanout.allgather_walker_vector`` -- which is called from the
        rank's own setup path (``run.py`` ``_global_likelihood``), outside
        any try/except, so a raise there aborts the job -- this collective
        runs inside a ``gf_serve`` body, and ``ComputeService.handle``
        CATCHES whatever it raises, replies "failed" and returns that worker
        to ``recv``. A worker that owns the reference walker and dies in the
        fallible owner-only work above (the ``BandSorter`` build has failed
        in production before -- see the ``rj_prop=None`` note in
        :meth:`_gb_free_residual`) would therefore leave every other rank
        parked in ``Bcast`` with no timeout, forever, with the traceback
        visible only in that one worker's log. So the owner catches its own
        failure, logs the traceback, and broadcasts a header whose status
        word is 0; EVERY rank then raises the same error together, one
        collective in.

        The head then sees ITS OWN ``RuntimeError``, not a
        ``RemoteWorkerError``: the head's body raises the status error inside
        ``WalkerFanout.run``'s ``try``, whose ``except BaseException`` drain
        waits the isends, ``recv``s each worker's failure reply and DISCARDS
        it before re-raising the head's exception (``fanout.py`` :260-275,
        the bare ``raise`` being the last of those lines).
        Grep the head log for the message, not for the type.

        EVERY piece of owner-side fallible work is inside the guard --
        ``_bind_rank_acs``, the GB-free window, the shard resolve, the
        snapshot, and the dtype normalization that sizes the header. Two
        things remain uncovered, neither reachable by a ROOT broadcast:

        * a NON-owner failing BEFORE ``Bcast(header)`` -- its own
          ``_bind_rank_acs``;
        * a NON-owner failing BETWEEN the header and data broadcasts -- its
          two ``np.empty`` receive allocations.

        A non-root rank has no way to signal through a header the root owns;
        closing either needs a different primitive (an allgather of status),
        i.e. a fourth collective on every command, deliberately not paid
        here.

        The header is ``(status, n_data, n_psd, data_is_complex,
        psd_is_complex)`` as int64. The two complex flags are not
        decoration: ``AnalysisContainerArray.data_dtype`` is ``float`` only
        in the WDM basis and ``complex`` in FD (and ``noise_dtype`` is
        complex whenever the sensitivity matrix is), so a receiver that
        assumed float64 would allocate the wrong buffer and an owner that
        cast to float64 would discard the imaginary part of every residual
        sample.

        The OWNER rank opens the GB-free window on its LOCAL row (today's
        ``_gb_free_residual`` semantics), snapshots the two rows to host and
        then RESTORES its residual -- so unlike the serial fit, no rank's
        live residual stays mutated for the duration of the sweep. Every
        rank then wraps the pair in an :class:`FStatRefRowHolder` scored
        with ``data_index = noise_index = 0``, stored on
        ``_fstat_ref_holder`` (with ``_fstat_ref_walker``; the scorer
        closure ``_fstat_ref_call`` is reset to be rebuilt lazily).

        Args:
            payload (dict): :meth:`_fstat_ref_row_payload`'s dict, plus
                ``gb_branch`` on the owner under a real fan-out.
            clock (dict): The fan-out clock (not read).
            model: This rank's engine model.

        Returns:
            dict: ``rank``, ``is_owner``, ``gb_free_opened``, ``n_live``,
            ``data_bytes``, ``psd_bytes``.

        Raises:
            RuntimeError: On every rank together when the owner could not
                snapshot the row or broadcast an empty one; or when no row
                reached this rank.
        """
        from .bands import FStatRefRowHolder, snapshot_ref_rows

        payload = payload or {}
        w_global = int(payload["walker_ref"])
        owner_rank = int(payload["owner_rank"])
        local_index = int(payload["local_index"])
        # ``getattr``, not ``self.fanout``: ``_propose_legacy`` and the
        # single-process ``fit.sample()`` path build moves that never see a
        # fan-out at all, and this body is the one they take.
        fanout = getattr(self, "fanout", None)
        is_owner = (fanout is None) or (int(fanout.rank) == owner_rank)

        collective = fanout is not None and not fanout.single

        acs = None
        data_row = psd_row = None
        n_live = -1
        gb_free_opened = False
        owner_failed = False
        # (status, n_data, n_psd, data_is_complex, psd_is_complex). Allocated
        # BEFORE the guard so a failure inside it still has a header to
        # broadcast: an owner that exits this body without one parks every
        # other rank in ``Bcast(header)`` with no timeout, forever.
        header = np.zeros(5, dtype=np.int64)
        try:
            # THE BIND IS INSIDE THE GUARD. It pins the device, refreshes the
            # domain and re-binds the parent engine, any of which can raise --
            # and on the OWNER that is a failure the root CAN signal, unlike a
            # non-owner's.
            acs = self._bind_rank_acs(model)
            if is_owner:
                # ``_fstat_ref_branches`` is the head's own hand-off (no
                # fan-out / one compute rank: nothing is pickled, so the live
                # dict is passed through). Under a real fan-out the head ships
                # the owner's BLOCK-SLICED cold branch in the payload instead
                # -- the owner may be a worker, which has no branch of its own
                # during setup(). Both routes end with the window genuinely
                # open.
                branches = getattr(self, "_fstat_ref_branches", None)
                if branches is None:
                    branches = self._fstat_ref_branch_from_payload(
                        payload.get("gb_branch"))
                if payload.get("gb_free") and branches is None:
                    # What ``gb_free`` is FOR: the head asked for the window,
                    # and this rank has nothing to open it with. The head's
                    # own WARNING names the rank; this one puts the fact in
                    # the owner's log, where the operator is already looking
                    # if anything else went wrong here.
                    logger.warning(
                        "%s: gb_fstat_ref_row on rank %d was asked for a "
                        "GB-FREE window for walker %d but carries no GB "
                        "branch (none shipped, none head-local); the snapshot "
                        "will be of that walker's OWN residual.",
                        self.name, owner_rank, w_global)
                with self._gb_free_residual(model, branches, local_index):
                    gb_free_opened = bool(getattr(self, "_gb_free_opened", False))
                    n_live = int(getattr(self, "_gb_free_n_live", -1))
                    view, intra = self._fstat_ref_shard(acs, local_index)
                    # ``snapshot_ref_rows`` slices ON the owning device; a
                    # shard view carries its own, a single-shard ACA does
                    # not, so the rank's main GPU is passed explicitly.
                    device = getattr(view, "device", None)
                    if device is None and getattr(acs, "gpus", None):
                        device = int(acs.gpus[0])
                    data_row, psd_row = snapshot_ref_rows(
                        acs, view, intra, intra, xp=self.xp, device=device)
                if collective:
                    # Normalize to the canonical width FIRST, so the flag the
                    # receivers act on describes the buffer that is actually
                    # sent. Never a cast ACROSS the real/complex boundary:
                    # that is what would silently drop the imaginary part.
                    # GUARDED TOO -- these are tens of MB, so they can raise
                    # MemoryError, and doing so after the guard closed would
                    # be the same permanent hang. The no-broadcast paths
                    # (no fan-out, one compute rank) convert NOTHING, which
                    # is what keeps the golden-gated serial fit byte-exact.
                    data_row = np.ascontiguousarray(
                        data_row, dtype=_bcast_dtype(data_row))
                    psd_row = np.ascontiguousarray(
                        psd_row, dtype=_bcast_dtype(psd_row))
                    header[:] = (1, data_row.size, psd_row.size,
                                 np.iscomplexobj(data_row),
                                 np.iscomplexobj(psd_row))
        except BaseException:
            if not (collective and is_owner):
                # Nobody is waiting on us -- either there is no collective at
                # all, or we are a NON-owner, which cannot signal through a
                # header the root owns (see the docstring's residual).
                raise
            # Every other rank is about to block in Bcast(header) with no
            # timeout, and ``ComputeService.handle`` would swallow this
            # traceback into a reply the head never gets to read. Log it
            # HERE (the only place it exists) and tell the others through
            # the status word, so the whole command fails together.
            logger.exception(
                "%s: gb_fstat_ref_row FAILED on the owner rank %d while "
                "snapshotting walker %d (local row %d); every compute "
                "rank will raise together.",
                self.name, owner_rank, w_global, local_index)
            owner_failed = True
            data_row = psd_row = None
            header[:] = 0

        if collective:
            comm = fanout.comm
            root = fanout.layout.fanout_rank(owner_rank)
            comm.Bcast(header, root=root)
            # Checked on EVERY rank off the SAME header, so every rank takes
            # the same branch and the collective count stays symmetric: on
            # failure all of them raise here, one collective in.
            if int(header[0]) != 1:
                raise RuntimeError(
                    f"{self.name}: gb_fstat_ref_row aborted -- the owner "
                    f"(rank {owner_rank}, walker {w_global}, local row "
                    f"{local_index}) could not snapshot the reference row. "
                    f"The traceback is in rank {owner_rank}'s log; this rank "
                    "only saw the failure status word."
                )
            if int(header[1]) <= 0 or int(header[2]) <= 0:
                raise RuntimeError(
                    f"{self.name}: gb_fstat_ref_row broadcast an EMPTY "
                    f"reference row (data {int(header[1])} elements, invC "
                    f"{int(header[2])}) from rank {owner_rank}. Scoring the "
                    "whole epoch against empty rows would be silent, so this "
                    "refuses instead."
                )
            if not is_owner:
                data_row = np.empty(
                    int(header[1]),
                    dtype=np.complex128 if header[3] else np.float64)
                psd_row = np.empty(
                    int(header[2]),
                    dtype=np.complex128 if header[4] else np.float64)
            comm.Bcast(data_row, root=root)
            comm.Bcast(psd_row, root=root)

        if data_row is None or psd_row is None:
            # Unreachable by construction: a rank that is not the owner only
            # skips the broadcast when the fan-out reports ONE compute rank,
            # and that rank IS the owner. Refuse rather than hand ``None`` to
            # ``xp.asarray`` -- and safe to raise, because the only shape
            # that reaches it has nobody else waiting in a collective.
            raise RuntimeError(
                f"{self.name}: gb_fstat_ref_row has no reference row on rank "
                f"{getattr(fanout, 'rank', None)}: owner_rank={owner_rank} is "
                "not this rank and no broadcast ran. The head's owner_rank "
                "must name a rank of the fan-out communicator."
            )

        self._fstat_ref_walker = w_global
        self._fstat_ref_call = None       # rebuilt lazily against the holder
        self._fstat_ref_holder = FStatRefRowHolder(
            acs,
            (acs.gpus[0] if getattr(acs, "gpus", None) else None),
            self.xp.asarray(data_row),
            self.xp.asarray(psd_row),
        )
        return {
            "rank": int(getattr(fanout, "rank", 0)),
            "is_owner": bool(is_owner),
            # Did the GB-free window ACTUALLY open? ``n_live`` cannot answer
            # that -- 0 is what a disabled window, an empty walker and a
            # branch-less rank all look like -- and the head's one INFO line
            # is the only thing an operator reads.
            "gb_free_opened": bool(gb_free_opened),
            "n_live": int(n_live),
            # ``data_row`` / ``psd_row`` are still the HOST arrays here --
            # ``xp.asarray`` above copied, it did not rebind -- so this is
            # numpy on the GPU path too (``np.asarray`` of a cupy array
            # raises).
            "data_bytes": int(np.asarray(data_row).nbytes),
            "psd_bytes": int(np.asarray(psd_row).nbytes),
        }

    def _fstat_ref_row_fanout(self, model, branches, w_global, owner_rank,
                              local_index):
        """HEAD: issue ``gb_fstat_ref_row``; every rank ends holding a holder.

        HOW ``branches`` REACHES THE OWNER. The GB-free window needs a live
        branch dict to build its ``BandSorter``, and a compute rank has none
        during ``setup()``. Two routes, chosen by whether a real fan-out
        exists:

        * **No fan-out, or ONE compute rank** -- ``_fstat_ref_branches``
          carries the head's own dict straight into the body. Nothing is
          pickled and nothing is sliced, so this path (every production run
          when this was written, and the one the stage-B goldens gate; the
          multi-rank 9mo / 12mo launches take the route below) is
          byte-for-byte what it was. Cleared in a ``finally`` so a later
          command can never reuse a stale one.

          BYTE-IDENTICAL IS NOT COST-IDENTICAL, and the difference is the
          number an operator diffs against epoch 0: there is no disk round
          trip and no collective, but the body still runs, so
          ``snapshot_ref_rows`` hosts the two rows as genuine COPIES and
          ``xp.asarray`` puts them back on the device -- ~72 MB resident for
          the duration of the fit -- and the sweep then scores through that
          single-slab holder pinned to ``acs.gpus[0]`` rather than through
          the live (possibly multi-shard) ACA at row ``walker_ref``, which on
          a multi-GPU single-rank box changes WHICH device runs it (spec
          decision 8).
        * **Several compute ranks** -- the owner's payload carries its
          BLOCK-SLICED, temp-0 cold branch (:meth:`_fstat_ref_branch_slice`),
          because the owner is a worker roughly ``1 - 1/n_compute`` of the
          time and would otherwise open no window at all: the epoch would be
          fitted against a residual that still has the reference walker's own
          GBs subtracted -- exactly the walker-dependence the GB-free
          redesign exists to remove -- while the cache fingerprint still said
          ``gbfree=1``, so a resume would silently reuse it.

          The HEAD takes the same route when it is the owner under a real
          fan-out, deliberately: its in-memory ``branches`` is the FULL
          ensemble while its ACA is only its block, and ``walker=local_index``
          against a full-ensemble branch picks the right column only when the
          head's block starts at 0. It does under ``main_rank=0``, but
          ``main_rank`` is a public ``StockGlobalFit`` knob and
          ``resolve_roles`` orders ``compute_ranks`` by world rank, so a
          non-zero one puts the head's block elsewhere and the old path would
          have restored a DIFFERENT walker's GBs into the right ACA row. One
          route for every owner removes the trap; it costs a numpy slice of
          arrays the head already holds, not a round trip.

        PAYLOAD SHAPE. Per-rank, but only in the one field no rank but the
        owner reads: every non-owner gets the identical base dict, and the
        owner gets that same dict plus ``gb_branch``. Everything the
        COLLECTIVE depends on -- ``owner_rank``, and therefore the ``root``
        every rank computes -- is identical on every rank, which is the
        invariant that actually matters; broadcasting megabytes of branch to
        ranks that would throw them away is not.

        With NO fan-out at all (``_propose_legacy``, ``fit.sample()``) this
        is a direct call to the body -- no communicator is touched and the
        holder is built from this process's own rows. A non-head rank is NOT
        given a fallback: the fit is head-only work, so ``_fanout_cmd``
        raising ``WalkerFanout.run is head-only`` is the right answer -- a
        local snapshot there would silently be of the wrong walker.

        Called by :meth:`GBSpecialRJFStatGridMove._run_fstat_fit` and
        :meth:`GBSpecialRJFStatGridMove._install_ctr_table` on the head.
        Logs one INFO line and :meth:`_warn_if_gb_free_missed`.

        Args:
            model: The head's engine model.
            branches (dict or None): The head's ``{branch_name: Branch}``
                (needed for the GB-free window).
            w_global (int): Global index of the reference walker.
            owner_rank (int): Fan-out rank owning it.
            local_index (int): Its row in the owner's block.

        Returns:
            dict: ``{rank: reply}``, the shape :meth:`_fanout_cmd` produces
            (``{0: reply}`` without a fan-out).
        """
        fanout = getattr(self, "fanout", None)
        # The payload's ``gb_free`` is what the head ASKED FOR, so it has to
        # account for the env flag too -- otherwise a rank that skipped the
        # window because GB_FSTAT_GB_FREE=0 is indistinguishable from one that
        # skipped it because it had no branch.
        gb_free_requested = (branches is not None
                             and self._fstat_gb_free_on())
        base_payload = self._fstat_ref_row_payload(
            w_global, owner_rank, local_index, gb_free_requested)

        if fanout is None:
            self._fstat_ref_branches = branches
            try:
                result = self._gb_serve_fstat_ref_row(base_payload, {}, model)
            finally:
                self._fstat_ref_branches = None
            logger.info(
                "%s: F-stat reference row built in-process from walker %d "
                "(no fan-out); GB-free window %s, %d cold GB signal(s) "
                "restored for the snapshot; %.1f MB residual + %.1f MB invC",
                self.name, int(w_global),
                "OPEN" if result.get("gb_free_opened") else "not opened",
                int(result.get("n_live", -1)),
                result.get("data_bytes", 0) / 1e6,
                result.get("psd_bytes", 0) / 1e6)
            self._warn_if_gb_free_missed(
                gb_free_requested, bool(result.get("gb_free_opened")),
                owner_rank, w_global)
            return {0: result}

        owner_payload = base_payload
        if fanout.single:
            # ONE compute rank: no slicing and nothing on the wire -- the
            # head's live dict goes through ``_fstat_ref_branches`` exactly
            # as it always has, and every rank (there is one) gets the same
            # payload object.
            self._fstat_ref_branches = branches
        else:
            self._fstat_ref_branches = None
            owner_payload = dict(base_payload)
            if gb_free_requested:
                ow0, ow1 = fanout.layout.block_of(owner_rank)
                owner_payload["gb_branch"] = self._fstat_ref_branch_slice(
                    branches, ow0, ow1)

        def per_rank(rank, w0, w1):
            """The owner's payload (with ``gb_branch``) or the shared base payload."""
            # Only the OWNER's payload differs, and only in ``gb_branch``,
            # which no other rank reads. Every field the COLLECTIVE depends
            # on -- ``owner_rank``, hence the ``root`` each rank derives --
            # is the same object on every rank.
            return owner_payload if int(rank) == owner_rank else base_payload

        try:
            replies, _token = self._fanout_cmd(
                "gb_fstat_ref_row", per_rank, model)
        finally:
            self._fstat_ref_branches = None
        owner_reply = next(
            (r for r in replies.values() if r and r.get("is_owner")), None)
        n_live = -1 if owner_reply is None else int(owner_reply.get("n_live", -1))
        # Every rank ends up holding the SAME pair, so any reply's sizes are
        # the per-rank cost; prefer the OWNER's, which measured them before
        # the broadcast.
        sized = owner_reply or next((r for r in replies.values() if r), {})
        opened = bool((owner_reply or {}).get("gb_free_opened"))
        logger.info(
            "%s: F-stat reference row replicated to %d rank(s) from walker "
            "%d (rank %d, local row %d); GB-free window %s, %d cold GB "
            "signal(s) restored for the snapshot; %.1f MB residual + %.1f MB "
            "invC per rank",
            self.name, len(replies), int(w_global), int(owner_rank),
            int(local_index), "OPEN" if opened else "not opened", n_live,
            (sized.get("data_bytes") or 0) / 1e6,
            (sized.get("psd_bytes") or 0) / 1e6)
        self._warn_if_gb_free_missed(gb_free_requested, opened,
                                     owner_rank, w_global)
        return replies

    def _warn_if_gb_free_missed(self, requested, opened, owner_rank, w_global):
        """The safety net: say so when a requested GB-free window never opened.

        The head's one INFO line is what an operator reads, and ``n_live == 0``
        is ambiguous -- it is what ``GB_FSTAT_GB_FREE=0`` looks like, what a
        walker holding no cold GBs looks like, and what a rank that was handed
        no branch looks like. Meanwhile ``_run_fstat_fit`` stamps
        ``gbfree=<env flag>`` into the epoch's cache fingerprint either way, so
        a silent miss here is resumed as a GB-free grid forever.

        Args:
            requested (bool): The head asked for the window.
            opened (bool): The owner reported it open.
            owner_rank (int): The owner rank, for the message.
            w_global (int): The reference walker, for the message.
        """
        if not requested or opened:
            return
        logger.warning(
            "%s: the F-stat GB-FREE window did NOT open on rank %d for "
            "reference walker %d, although the head requested it. This "
            "epoch's grid is fitted against that walker's own residual while "
            "its cache fingerprint claims gbfree=1 -- the branch the owner "
            "was given did not reach the GB-free window.",
            self.name, int(owner_rank), int(w_global))

    def _fstat_release_ref_row(self):
        """Drop this rank's replicated row, its scorer, ITS BLOCKS, the pool.

        Two callers, on the two sides of the wire:

        * the HEAD, from ``setup()``'s ``finally``
          (:meth:`GBSpecialRJFStatGridMove._setup_at_floor`), once the grid
          fit AND the centre table are done -- they must score against the
          same reference row (the 2026-08-24 same-residual rule), so the
          release cannot happen between them (and from
          :meth:`GBSpecialRJFStatGridMove._install_ctr_table` when that took
          its own row);
        * every COMPUTE rank, serving ``gb_fstat_release``, which the head
          issues from :meth:`_run_fstat_fit` as soon as the last stage-B group
          is assembled and the epoch's artifacts are written. A rank cannot
          tell which ``gb_fstat_stage_b`` command was the last, so the head
          -- which can -- says so explicitly.

        WHAT IS FREED, biggest first:

        * the sig-het scorer's BUCKETED REFERENCE BLOCKS -- ~GB of device
          arrays -- which live on the COMP (``gb_wdm_comp._fstat``), NOT on
          the closure: :func:`build_sighet_call_fstat`'s ``_ensure_block``
          calls ``comp.setup_fstat_references(...)``, which allocates them
          onto the comp, and only then records a SECOND strong reference on
          the closure. Dropping ``_fstat_ref_call`` alone therefore returns
          one of two references and frees nothing at all; the clear goes
          through :meth:`_fstat_clear_comp_references`.
        * ``_fstat_ref_holder`` -- the replicated residual + inverse-PSD
          rows (~72 MB at 6mo);
        * ``_fstat_ref_call`` (the closure) and ``_fstat_ref_walker`` (the
          index).

        Then the memory pool, because dropping references only makes the
        blocks reusable by THIS process -- the pool is what hands them back.

        Nothing else invalidates any of it: ``_gb_serve_fstat_ref_row``
        resets the holder and the closure only when a NEW row arrives, and
        the comp's blocks only when the next ``setup_fstat_references`` runs
        -- at the next refit, ``fstat_refit_every`` iterations later (the
        9mo / 12mo launchers: 2 in ``gb_search_1``, 4 in ``gb_search_2`` via
        ``GB_SEARCH_2_FSTAT_REFIT_EVERY``, 150 for the PE residual fit).
        """
        self._fstat_ref_holder = None
        self._fstat_ref_call = None
        self._fstat_ref_walker = None
        self._fstat_clear_comp_references()
        # THE POOL, LAST. Dropping the references above only makes the blocks
        # reusable by this process; ``free_all_blocks`` is what returns them.
        # It runs AFTER the clear for the obvious reason -- a live-referenced
        # block cannot be reclaimed. ``getattr``: this must work on any GB
        # move (see ``gf_serve``), including one built without a pool.
        pool = getattr(self, "mempool", None)
        if pool is not None:
            pool.free_all_blocks()

    @contextmanager
    def _fstat_detached_timer(self):
        """Run a served F-stat body with NO propose timer bound.

        The F-stat ops are non-session commands issued from ``setup()``, so
        there is no propose to attribute their spans and counters to. On a
        worker the bound timer is a CLOSED session's (``_exit_rank_block``
        deliberately does not restore it), and anything counted into it is
        never printed anywhere -- it just makes a later timing dump read as
        if a propose had done F-stat work. Restores the previous value, so
        the head's own live timer survives its local body unchanged.
        """
        saved = getattr(self, "_prop_timer", None)
        self._prop_timer = None
        try:
            yield
        finally:
            self._prop_timer = saved

    def _fstat_clear_comp_references(self):
        """Drop the sig-het F-stat reference blocks stashed on the GB comp.

        THE EXPENSIVE HALF of an F-stat reference row, and the half a
        ``_fstat_ref_call = None`` does not touch: ``setup_fstat_references``
        writes the whole bucketed block (A0/A1/B0/B1/B0nc/B1nc/mask/refs,
        every one an ``xp`` array) onto ``comp._fstat``, and the closure's
        ``state["stash"]`` is only a second reference to that same dict.

        Safe at any time. ``_ensure_block``'s identity guard treats
        ``comp._fstat is None`` as "rebuild", so a scorer that outlives this
        call (nothing in the F-stat path does -- the closure is dropped in
        the same breath) degrades to one reference-block rebuild rather than
        scoring against a stale block.

        NEVER RAISES. A release is the one command in the protocol that must
        not be the thing that fails (the same principle that exempts
        ``gb_fstat_release`` from ``_FSTAT_OP_REQUIRES``), and this runs on
        every rank including the head's own local body.

        SCOPE: the move's own comp. Device-local comp REPLICAS built by
        ``_RoutedBandEngine._comp_for`` for the multi-shard / multi-device
        LANE path keep their own stash; those belong to the per-unit lane
        adapter, not to the epoch fit, whose holder is single-shard by
        construction and therefore always scores through this comp.
        """
        comp = getattr(self, "gb_wdm_comp", None)
        if comp is None:
            return
        try:
            _clear = getattr(comp, "clear_fstat_references", None)
            if _clear is not None:
                # GBSignalHetComputations.clear_fstat_references
                _clear()
            elif hasattr(comp, "_fstat"):
                # A comp with the stash but no teardown (a future/foreign
                # sig-het surface): drop it by hand rather than silently
                # leaving ~GB resident.
                comp._fstat = None
            # else: a plain GBWDMComputations (GB_SIGHET_INMODEL=0) has no
            # F-stat stash at all -- two failed lookups and nothing to do.
        except Exception as exc:  # noqa: BLE001 -- a release cannot fail
            logger.warning(
                "%s: could not clear the sig-het F-stat reference blocks on "
                "the GB comp (%r); they stay resident until the next "
                "setup_fstat_references.", self.name, exc, exc_info=True)

    def _gb_serve_fstat_release(self, payload, clock, model):
        """Drop this rank's row, scorer and blocks; free the pool.

        NON-SESSION (the head issues it from ``setup()``, like the other
        F-stat ops) and, unlike ``gb_fstat_ref_row``, NO COLLECTIVE and NO
        PAYLOAD: nothing here can block on another rank, so a failure on one
        surfaces as an ordinary remote failure instead of parking the rest.

        UNCONDITIONAL, on every rank including the head's own local body --
        which is why the head's driver (:meth:`_fstat_release_fanout`) saves
        and restores its holder around the command rather than teaching this
        body about roles: a memory-reclaim command with a rank-dependent
        branch is one mis-set flag away from being the thing that keeps the
        memory.

        Returns ``{"rank", "released"}``; ``released`` says whether this rank
        was actually holding anything, so the head's line reports a measured
        count rather than the number of ranks it asked.

        Args:
            payload: Unused (the head ships None).
            clock (dict): The fan-out clock (not read).
            model: This rank's engine model (not read).

        Returns:
            dict: ``{"rank": int or None, "released": bool}``.
        """
        # ``_fstat_ref_walker`` too: it is part of what
        # ``_fstat_release_ref_row`` clears, so a rank holding only the index
        # (an aborted ``gb_fstat_ref_row``) would otherwise report
        # ``released=False`` and under-count the head's line.
        held = (self._fstat_ref_holder is not None
                or self._fstat_ref_call is not None
                or self._fstat_ref_walker is not None)
        # Clears the comp's reference blocks and frees the pool too -- the
        # pool sweep lives THERE so the head's own ``setup()``-level release
        # (which never comes through this body) gets it as well.
        self._fstat_release_ref_row()
        fanout = getattr(self, "fanout", None)
        logger.info(
            "%s%s: F-stat reference row released (%s).", self._rank_tag(),
            self.name, "was held" if held else "nothing was held")
        return {"rank": None if fanout is None else int(fanout.rank),
                "released": bool(held)}

    def _fstat_release_fanout(self, model):
        """HEAD: ``gb_fstat_release`` -- every WORKER drops its reference row.

        Issued from :meth:`_run_fstat_fit` once the last stage-B group has
        been assembled and the epoch's ``.npz`` + ``DONE.json`` are written.
        Stage A and the centre table are head-only, so no worker's holder is
        needed past that point, and waiting for the next fit would leave the
        row plus its built sig-het scorer idle on every worker's device for
        ``fstat_refit_every`` iterations of GB proposals (or for good on a
        fit-once move).

        WRITTEN, NOT YET FSYNCED. The barrier is the head's NEXT propose
        (:meth:`_flush_epoch_artifacts`, from ``_propose_orchestrated``),
        which is after ``setup()`` returns. That is safe because a rank
        serving this command opens no epoch artifact at all; the ranks read
        them at ``_setup_from_directive``, on the far side of the flush.

        THE HEAD PAYS A POOL SWEEP IT DOES NOT WANT: its local body runs
        ``free_all_blocks()`` just before the ~25 s centre sweep re-allocates.
        Accepted deliberately, because the alternative is a role branch
        inside a memory-reclaim command -- one mis-set flag away from being
        the thing that keeps the memory. The head's ROW is unaffected (the
        ``saved`` tuple holds those arrays alive across the sweep); what is
        paid is the pool churn, against a section measured in seconds.

        THE HEAD KEEPS ITS OWN. ``WalkerFanout.run`` always runs
        ``local_body`` (``fanout.py`` :225 / :258), so the head serves this
        command too -- and its holder is exactly what
        :meth:`_install_ctr_table` still has to score against (spec decision
        6). Rather than give the served body a role branch, the head saves the
        three attributes -- AND the comp's sig-het reference blocks, which
        :meth:`_fstat_release_ref_row` now clears as well -- and puts them
        back in a ``finally``. The body's ``free_all_blocks`` cannot reclaim
        any of it while ``saved`` holds a reference, so the head's row and
        its scorer's resident block survive the pool sweep as well as the
        assignment; without the block, the centre sweep would score through
        the same closure but pay a full reference-block REBUILD on its first
        batch (``_ensure_block`` treats ``comp._fstat is None`` as "rebuild").

        No-op with no fan-out, and at ONE compute rank (there is no other rank
        to release, and the byte-identity-gated single-rank path must not grow
        a command it never had). Returns ``{rank: reply}``.

        Called by :meth:`GBSpecialRJFStatGridMove._run_fstat_fit` and
        :meth:`GBSpecialRJFStatGridMove._install_ctr_table`.

        Args:
            model: The head's engine model.

        Returns:
            dict: ``{rank: reply}`` (empty when skipped).
        """
        fanout = getattr(self, "fanout", None)
        if fanout is None or fanout.single:
            return {}
        saved = (self._fstat_ref_holder, self._fstat_ref_call,
                 self._fstat_ref_walker)
        # The comp's resident reference block goes with them (see above).
        # ``getattr`` twice: a plain GBWDMComputations has no ``_fstat``, and
        # a move may carry no comp at all.
        _comp = getattr(self, "gb_wdm_comp", None)
        _saved_blocks = getattr(_comp, "_fstat", None)
        try:
            replies, _token = self._fanout_cmd(
                "gb_fstat_release", lambda rank, w0, w1: None, model)
        finally:
            (self._fstat_ref_holder, self._fstat_ref_call,
             self._fstat_ref_walker) = saved
            if _saved_blocks is not None:
                _comp._fstat = _saved_blocks
        # The head's own reply says "released" too -- its body ran like every
        # other rank's -- but its row is back by the time this line is
        # written, so counting it would misreport what was actually freed.
        head = fanout.layout.head_rank
        workers = [r for rank, r in replies.items() if rank != head]
        n_held = sum(1 for r in workers if (r or {}).get("released"))
        logger.info(
            "%s: F-stat reference row released on %d of %d worker rank(s); "
            "the head keeps its own until the centre table is built.",
            self.name, n_held, len(workers))
        return replies

    def _fstat_holder_call(self, model):
        """The holder-scored ``call_fstat``, built ONCE per fit on this rank.

        Cached because the sig-het scorer is STATEFUL: its bucketed
        reference blocks are built lazily on f0 crossings and stashed on the
        comp, so rebuilding the closure per group would throw that cache
        away between groups -- exactly the rebuild pathology the f0-sorted
        box order exists to avoid.

        Used by the head (the fit and its runners, and the centre table
        under the spec's same-residual rule) and by every rank's
        ``gb_fstat_comb`` / ``gb_fstat_stage_b`` body, so the whole epoch is
        scored against ONE residual snapshot. THE
        SINGLE CHOKEPOINT, and therefore the single place the "is there a
        reference row?" guard lives -- every caller passes through here, so
        duplicating it in the served body would only give one condition two
        different messages.

        Args:
            model: This rank's engine model.

        Returns:
            callable: The cached ``call_fstat`` closure
            (``_fstat_ref_call``), built by
            :meth:`GBSpecialRJFStatGridMove._fstat_call` against
            ``_fstat_ref_holder``.

        Raises:
            RuntimeError: When no reference row is held on this rank, or the
                move has no ``_fstat_call``.
        """
        if self._fstat_ref_holder is None:
            # Without this, ``holder=None`` falls straight through to the
            # LIVE ACA at ``walker_ref=0`` -- some other walker's residual,
            # with no error anywhere and a grid that looks perfectly normal.
            raise RuntimeError(
                f"{self.name}: no replicated F-stat reference row on this "
                "rank -- gb_fstat_ref_row must run before anything scores "
                "through the holder (on a compute rank that means "
                "gb_fstat_stage_b arrived first). Scoring the live ACA at "
                "row 0 instead would silently fit the epoch against the "
                "wrong walker.")
        call = getattr(self, "_fstat_call", None)
        if call is None:
            raise RuntimeError(
                f"{self.name}: only the F-stat grid move "
                "(GBSpecialRJFStatGridMove) can build an F-stat scorer; this "
                "move has no _fstat_call.")
        if self._fstat_ref_call is None:
            self._fstat_ref_call = call(
                model, 0, holder=self._fstat_ref_holder)
        return self._fstat_ref_call

    @staticmethod
    def _fstat_comb_payload(spec, rank_index, a, b):
        """One rank's node range of one comb sky LEVEL, as host arrays.

        The SKY GRID is shipped whole (it defines what a row means, and at
        the largest production level it is 512 pairs = 8 kB); only
        ``f0_nodes`` and the ``[a, b)`` bounds are sliced. ``ckpt_name`` is
        per rank so two ranks never share a progress file -- their
        fingerprints already differ, because the fingerprint hashes the
        SLICED rows plus the label.

        Args:
            spec (CombLevelSpec): The level's full spec.
            rank_index (int): Index of the receiving rank in the split.
            a (int): First node of its range.
            b (int): One past its last node.

        Returns:
            dict: Host-array payload (rebuilt by :meth:`_fstat_comb_spec`).
        """
        sub = spec.sub_range(
            a, b, ckpt_name=f"{spec.ckpt_name}_r{int(rank_index)}")
        return {
            "li": int(sub.li),
            "n_levels": int(sub.n_levels),
            "lv": int(sub.lv),
            "a": int(sub.a),
            "b": int(sub.b),
            "rank_index": int(rank_index),
            "f0_nodes": np.ascontiguousarray(
                np.asarray(sub.f0_nodes, dtype=float)),
            "alpha": np.ascontiguousarray(np.asarray(sub.alpha, dtype=float)),
            "sin_delta": np.ascontiguousarray(
                np.asarray(sub.sin_delta, dtype=float)),
            "mc_fix": float(sub.mc_fix),
            "label": sub.label,
            "ckpt_name": sub.ckpt_name,
            "parts_dir": sub.parts_dir,
            "fingerprint_extra": sub.fingerprint_extra,
        }

    @staticmethod
    def _fstat_comb_spec(payload):
        """Rebuild the :class:`CombLevelSpec` a payload describes.

        Args:
            payload (dict): A :meth:`_fstat_comb_payload` dict.

        Returns:
            CombLevelSpec: The rank's sub-range spec.
        """
        from lisatools.sampling.fstat_gridfit import CombLevelSpec

        return CombLevelSpec(
            li=int(payload["li"]), n_levels=int(payload["n_levels"]),
            lv=int(payload["lv"]), a=int(payload["a"]), b=int(payload["b"]),
            f0_nodes=np.asarray(payload["f0_nodes"], dtype=float),
            alpha=np.asarray(payload["alpha"], dtype=float),
            sin_delta=np.asarray(payload["sin_delta"], dtype=float),
            mc_fix=float(payload["mc_fix"]), label=payload["label"],
            ckpt_name=payload["ckpt_name"], parts_dir=payload["parts_dir"],
            fingerprint_extra=payload["fingerprint_extra"])

    def _gb_serve_fstat_comb(self, payload, clock, model):
        """Sweep this rank's contiguous node range of one comb sky level.

        Runs the SAME :func:`run_comb_level` the serial scan runs, on the
        sliced inputs, scored through the replicated reference row -- so a
        split can only differ from the serial sweep by ``FSTAT_BATCH``
        grouping, which is row-independent.

        The per-node reduction (max over the sky block, and its argmax)
        happens HERE, before anything goes to disk: the level-6 block at 6mo
        is 185 million F values and the reduction of it is 3 x 362,020. The
        finished triple goes to the shared ``_parts`` directory as raw
        float64 anyway, for the same reason stage B's partials do -- it is
        the head that concatenates, and the reply carries only metadata.

        NO COLLECTIVE runs in this body, deliberately (spec decisions 4/5),
        exactly as in :meth:`_gb_serve_fstat_stage_b`: each rank sweeps its
        own range and writes its own file, so a failure on one rank surfaces
        as an ordinary ``RemoteWorkerError`` on the head instead of parking
        every other rank in an untimed collective.

        The missing-reference-row guard is :meth:`_fstat_holder_call`'s: the
        scorer below is built through it, so the condition is checked once,
        before any sweep, with one message.

        Args:
            payload (dict): A :meth:`_fstat_comb_payload` dict.
            clock (dict): The fan-out clock (not read).
            model: This rank's engine model.

        Returns:
            dict: Part metadata: ``li``, ``a``, ``b``, ``rank_index``,
            ``n_nodes``, ``sha1``, ``wall_s``, ``rank``.
        """
        from lisatools.sampling.fstat_gridfit import (
            run_comb_level,
            save_comb_part,
        )

        self._bind_rank_acs(model)
        spec = self._fstat_comb_spec(payload)
        rank_index = int(payload["rank_index"])
        t0 = time.perf_counter()
        F_max, best_al, best_sd = run_comb_level(
            spec, self._fstat_holder_call(model), xp=self.xp)
        _path, n_nodes, sha = save_comb_part(
            spec.parts_dir, spec.li, rank_index, F_max, best_al, best_sd)
        del F_max, best_al, best_sd
        self.mempool.free_all_blocks()
        wall = time.perf_counter() - t0
        logger.info(
            "%s: [FSTAT_COMB] l%d r%d nodes [%d, %d) (%d) in %.1fs",
            self.name, spec.li, rank_index, spec.a, spec.b, n_nodes, wall)
        # ``rank`` is the WORLD rank, for per-rank attribution in a log; it is
        # ``None`` rather than 0 without a fan-out, because labelling a
        # fan-out-less serve "rank 0" is a claim, not a default.
        _fan = getattr(self, "fanout", None)
        return {"li": int(spec.li), "a": int(spec.a), "b": int(spec.b),
                "rank_index": rank_index, "n_nodes": int(n_nodes),
                "sha1": sha, "wall_s": float(wall),
                "rank": None if _fan is None else int(_fan.rank)}

    def _fstat_comb_runner(self, model):
        """HEAD: a ``comb_runner`` that fans ONE sky level out over the ranks.

        ``run_comb_scan`` does everything else -- the node grid, the
        adaptive ``nsky_per_node`` ladder, the peak selection and the npz
        write -- so the parallel path can differ from the serial one only in
        HOW each level's per-node reduction is produced.

        NO COMMUNICATION DECIDES THE WORK. ``nsky_per_node`` is a closed
        form of f0 alone, so every rank would derive the identical level
        assignment; the head does not ship it, it ships the level's node
        slice. Ranges are contiguous and equal-count
        (:func:`split_box_range`), a pure function of ``(a, b, n_compute)``,
        so a resume reproduces the same rank -> range map and each rank
        finds its OWN progress file.

        CONTIGUITY, not interleaving, for the reason stage B needs it: comb
        nodes are f0-ORDERED and the sig-het scorer keeps ONE reference
        block resident, rebuilding it on f0 crossings. An f0-contiguous
        range divides the block builds proportionally; an interleaved one
        would rebuild every block on every rank (measured 4,600 rebuilds ~
        350 s in the F-ordered-box incident).

        REFUSES ANYTHING BUT A REAL FAN-OUT, in code rather than in prose,
        for the same reason :meth:`_fstat_stage_b_runner` does. At
        ``n_compute == 1`` this would otherwise run happily --
        ``WalkerFanout.run``'s single branch calls only ``local_body`` -- and
        the NUMBERS would be unchanged, but ``n_compute == 1`` is the spec's
        byte-identity gate: the checkpoint name would change from the legacy
        ``comb_nsky{lv}`` to ``comb_nsky{lv}_r0`` (invalidating an in-flight
        comb's resume, which at 6mo is up to 47 minutes of scan) and the
        gated serial path would round-trip through disk for nothing.

        Built by :meth:`GBSpecialRJFStatGridMove._run_fstat_fit` when
        :attr:`fanout_active`; the returned runner issues ``gb_fstat_comb``
        per level, checks every reply's range and width, assembles the
        level from the shared ``parts_dir`` and clears the partials.

        Args:
            model: The head's engine model.

        Returns:
            callable: ``runner(spec, call_fstat, *, xp)`` returning the
            assembled level (what :func:`assemble_comb_level` returns).

        Raises:
            RuntimeError: Without a multi-rank fan-out; the runner itself
                raises on a foreign scorer, a missing ``parts_dir``, an
                out-of-order or short partial, or an unreadable partial.
        """
        from lisatools.sampling.fstat_gridfit import (
            assemble_comb_level,
            clear_comb_parts,
            split_box_range,
        )

        fanout = getattr(self, "fanout", None)
        # ``getattr(..., True)``: a real ``WalkerFanout`` always sets
        # ``single``, but reading it bare would answer a fan-out-like object
        # that does not with an ``AttributeError`` instead of this message.
        # Defaulting to "single" keeps the byte-identity gate CLOSED whenever
        # the shape is unknown.
        if fanout is None or getattr(fanout, "single", True):
            raise RuntimeError(
                f"{self.name}: _fstat_comb_runner needs SEVERAL compute "
                "ranks to split the sky level over. With no fan-out, or at "
                "one compute rank, stage A is the serial run_comb_level and "
                "run_comb_scan must be called with no comb_runner at all -- "
                "that path is the byte-identity gate.")
        layout = fanout.layout
        n_parts = int(layout.n_compute)

        def runner(spec, call_fstat, *, xp):
            """Fan one comb sky level out over the compute ranks and assemble it."""
            # Stage A, stage B and the centre table must score against the
            # SAME residual snapshot (spec decision 6). The ranks build their
            # own scorer from the replicated row, so this argument is unused
            # here -- which is exactly why it has to be checked: a wiring that
            # handed ``run_comb_scan`` a live-ACA scorer would fit stage A
            # against one residual and stage B against another, with nothing
            # anywhere to say so.
            if call_fstat is not self._fstat_ref_call:
                raise RuntimeError(
                    f"{self.name}: stage A was handed a scorer that is not "
                    "this rank's cached holder-scored call_fstat "
                    "(_fstat_holder_call). Stage A and stage B would then "
                    "score against different residuals; pass "
                    "self._fstat_holder_call(model) to run_fstat_grid_fit.")
            if not spec.parts_dir:
                raise RuntimeError(
                    f"{self.name}: comb level {spec.li} has no parts_dir -- "
                    "the parallel sweep writes each rank's slice there and "
                    "the head reads them back, so a shared epoch cache "
                    "directory is required.")
            ranges = split_box_range(spec.a, spec.b, n_parts)
            by_rank = {r: ranges[layout.fanout_rank(r)]
                       for r in layout.compute_ranks}
            t0 = time.perf_counter()
            replies, _token = self._fanout_cmd(
                "gb_fstat_comb",
                lambda rank, w0, w1: self._fstat_comb_payload(
                    spec, layout.fanout_rank(rank), *by_rank[rank]),
                model,
            )
            # ``_fanout_cmd`` hands back the BARE result dicts -- ``{rank:
            # result}``, not ``{rank: {"result": ...}}``: ``WalkerFanout.run``
            # unwraps the envelope itself.
            results = {}
            for rank, res in replies.items():
                res = res or {}
                if "rank_index" not in res:
                    raise RuntimeError(
                        f"{self.name}: the gb_fstat_comb reply from rank "
                        f"{rank} carries no 'rank_index', so level "
                        f"{spec.li}'s partial cannot be placed in node "
                        "order; assembling the rest would return an F_max "
                        "whose nodes silently disagree with f0_nodes[a:b].")
                results[int(res["rank_index"])] = res
            for ri, res in results.items():
                # ``assemble_comb_level`` checks only the TOTAL width, so two
                # partials that swapped places would concatenate silently
                # into a reduction mismatched to its own f0 nodes -- every
                # peak then selected at the wrong frequency. The ranges are
                # what put them in order; check them.
                want = ranges[ri] if 0 <= ri < len(ranges) else None
                if want is None or (int(res.get("a", -1)),
                                    int(res.get("b", -1))) != want:
                    raise RuntimeError(
                        f"{self.name}: comb level {spec.li} rank index {ri} "
                        f"reported node range {(res.get('a'), res.get('b'))} "
                        f"but was asked for {want} -- the partials would "
                        "assemble out of node order.")
                # A short partial IS caught downstream, but only as an
                # aggregate width error that names no rank. Check it here,
                # where the rank is still in hand.
                if int(res.get("n_nodes", -1)) != want[1] - want[0]:
                    raise RuntimeError(
                        f"{self.name}: comb level {spec.li} rank index {ri} "
                        f"wrote {res.get('n_nodes')} node(s) for the range "
                        f"{want} ({want[1] - want[0]} expected).")
            sha1s = {i: res.get("sha1") for i, res in results.items()}
            try:
                out = assemble_comb_level(
                    spec.parts_dir, spec.li, n_parts, spec.n_nodes,
                    sha1s=sha1s)
            except OSError as exc:
                # Every rank reported success, so the file exists -- on ITS
                # node. The whole level's wall has already been paid by the
                # time this shows up, and the bare errno says nothing about
                # why. ``OSError``, not just ``FileNotFoundError``: a flaky
                # or node-local shared mount surfaces just as often as a
                # stale NFS handle (ESTALE) or a PermissionError, and the
                # diagnosis below is the right one for all of them.
                raise RuntimeError(
                    f"{self.name}: comb level {spec.li} partial "
                    f"{getattr(exc, 'filename', None)} could not be read on "
                    f"the head ({exc.__class__.__name__}: {exc}) although "
                    "every rank reported writing one. The epoch cache "
                    f"directory ({spec.parts_dir}) must be on a filesystem "
                    "SHARED by every compute rank; a node-local one lets "
                    "each rank write a partial the head can never read."
                ) from exc
            clear_comb_parts(spec.parts_dir, spec.li, n_parts)
            # ``clear_comb_parts`` only unlinks ``r < n_parts``. A fit that
            # died at a LARGER n_compute leaves its high-index partials in
            # the epoch dir forever, and nothing else matches them (the
            # end-of-scan ``ckpt_clear(_parts, "comb_")`` sweeps only the
            # ``.progress.*`` suffixes). The trailing ``*`` also takes
            # ``.npy.tmp`` orphans: ``save_comb_part`` writes through a temp
            # file, so a rank that died mid-``np.save`` at an index above the
            # current ``n_compute`` leaves one ``clear_comb_parts`` never
            # looks at either. The literal ``_r`` after the level number is
            # what stops ``l1`` matching ``l11``.
            for stale in glob.glob(os.path.join(
                    spec.parts_dir, f"comb_l{int(spec.li)}_r*.npy*")):
                try:
                    os.remove(stale)
                except OSError:
                    pass
            walls = [float(res.get("wall_s", 0.0))
                     for res in results.values()] or [0.0]
            logger.info(
                "%s: [FSTAT_COMB] level %d/%d over %d rank(s): nodes %s | "
                "wall min %.1fs max %.1fs (imbalance %.0f%%) | assembled "
                "%.1fs total",
                self.name, spec.li + 1, spec.n_levels, n_parts,
                [b - a for a, b in ranges], min(walls), max(walls),
                100.0 * (max(walls) - min(walls)) / max(max(walls), 1e-9),
                time.perf_counter() - t0)
            return out

        return runner

    @staticmethod
    def _fstat_stage_b_payload(spec, rank_index, a, b):
        """One rank's slice of one group, as host arrays (the wire pickles it).

        The AXES are shipped whole (they define what a row means, and they
        are kilobytes); only ``f0_los`` / ``f0_dxs`` / the leading axis of
        ``node_shape`` are sliced. ``ckpt_name`` is per rank so two ranks
        never share a progress file -- their fingerprints already differ,
        because the fingerprint hashes the SLICED inputs plus ``node_shape``.

        Args:
            spec (StageBGroupSpec): The group's full spec.
            rank_index (int): Index of the receiving rank in the split.
            a (int): First box of its range.
            b (int): One past its last box.

        Returns:
            dict: Host-array payload (rebuilt by :meth:`_fstat_stage_b_spec`).
        """
        sub = spec.sub_range(a, b, ckpt_name=f"{spec.ckpt_name}_r{int(rank_index)}")
        return {
            "gi": int(sub.gi),
            "n_groups": int(sub.n_groups),
            "a": int(sub.a),
            "b": int(sub.b),
            "rank_index": int(rank_index),
            "f0_los": np.ascontiguousarray(np.asarray(sub.f0_los, dtype=float)),
            "f0_dxs": np.ascontiguousarray(np.asarray(sub.f0_dxs, dtype=float)),
            "mc_ax": np.ascontiguousarray(np.asarray(sub.mc_ax, dtype=float)),
            "alpha_ax": np.ascontiguousarray(np.asarray(sub.alpha_ax, dtype=float)),
            "sd_ax": np.ascontiguousarray(np.asarray(sub.sd_ax, dtype=float)),
            "node_shape": tuple(int(v) for v in sub.node_shape),
            "ckpt_name": sub.ckpt_name,
            "parts_dir": sub.parts_dir,
            "fingerprint_extra": sub.fingerprint_extra,
            "fdot_axis": bool(sub.fdot_axis),
            "c_t": float(sub.c_t),
        }

    @staticmethod
    def _fstat_stage_b_spec(payload):
        """Rebuild the :class:`StageBGroupSpec` a payload describes.

        Args:
            payload (dict): A :meth:`_fstat_stage_b_payload` dict.

        Returns:
            StageBGroupSpec: The rank's sub-range spec.
        """
        from lisatools.sampling.fstat_gridfit import StageBGroupSpec

        return StageBGroupSpec(
            gi=int(payload["gi"]), n_groups=int(payload["n_groups"]),
            a=int(payload["a"]), b=int(payload["b"]),
            f0_los=np.asarray(payload["f0_los"], dtype=float),
            f0_dxs=np.asarray(payload["f0_dxs"], dtype=float),
            mc_ax=np.asarray(payload["mc_ax"], dtype=float),
            alpha_ax=np.asarray(payload["alpha_ax"], dtype=float),
            sd_ax=np.asarray(payload["sd_ax"], dtype=float),
            node_shape=tuple(int(v) for v in payload["node_shape"]),
            ckpt_name=payload["ckpt_name"], parts_dir=payload["parts_dir"],
            fingerprint_extra=payload["fingerprint_extra"],
            fdot_axis=bool(payload["fdot_axis"]), c_t=float(payload["c_t"]))

    def _gb_serve_fstat_stage_b(self, payload, clock, model):
        """Sweep this rank's contiguous box range of one stage-B group.

        Runs the SAME :func:`run_stage_b_group` the serial fit runs, on the
        sliced inputs, scored through the replicated reference row -- so a
        split can only differ from the serial sweep by ``FSTAT_BATCH``
        grouping, which is row-independent. The finished slice goes to the
        shared ``_parts`` directory as raw float64; the REPLY carries only
        metadata, because a whole group grid is 163-653 MB at production
        scale against mpi4py's ~2 GiB pickle cap.

        NO COLLECTIVE runs in this body, deliberately (spec decisions 4/5):
        each rank sweeps its own range and writes its own file, so a failure
        on one rank surfaces as an ordinary ``RemoteWorkerError`` on the head
        instead of parking every other rank in an untimed ``Bcast`` -- the
        hazard ``gb_fstat_ref_row`` has to spend a status word on.

        The missing-reference-row guard is :meth:`_fstat_holder_call`'s, not
        a second copy here: the scorer below is built through it, so the
        condition is checked once, before any sweep, with one message.

        Args:
            payload (dict): A :meth:`_fstat_stage_b_payload` dict.
            clock (dict): The fan-out clock (not read).
            model: This rank's engine model.

        Returns:
            dict: Part metadata: ``gi``, ``a``, ``b``, ``rank_index``,
            ``n_rows``, ``sha1``, ``wall_s``, ``rank``.
        """
        from lisatools.sampling.fstat_gridfit import (
            run_stage_b_group,
            save_stage_b_part,
        )

        self._bind_rank_acs(model)
        spec = self._fstat_stage_b_spec(payload)
        rank_index = int(payload["rank_index"])
        t0 = time.perf_counter()
        grid = run_stage_b_group(spec, self._fstat_holder_call(model), xp=self.xp)
        _path, n_rows, sha = save_stage_b_part(
            spec.parts_dir, spec.gi, rank_index, grid)
        del grid
        self.mempool.free_all_blocks()
        wall = time.perf_counter() - t0
        logger.info(
            "%s: [FSTAT_STAGEB] g%d r%d boxes [%d, %d) (%d) in %.1fs",
            self.name, spec.gi, rank_index, spec.a, spec.b, n_rows, wall)
        # ``rank`` is the WORLD rank, for per-rank attribution in a log; it is
        # ``None`` rather than 0 without a fan-out, because labelling a
        # fan-out-less serve "rank 0" is a claim, not a default.
        _fan = getattr(self, "fanout", None)
        return {"gi": int(spec.gi), "a": int(spec.a), "b": int(spec.b),
                "rank_index": rank_index, "n_rows": int(n_rows),
                "sha1": sha, "wall_s": float(wall),
                "rank": None if _fan is None else int(_fan.rank)}

    def _fstat_stage_b_runner(self, model):
        """HEAD: a ``sweep_runner`` that fans ONE group out over the ranks.

        ``run_stacked_stage_b`` does everything else -- the host prep, the
        f0 sort, the Mc grouping, the proposal build and the npz write --
        so the parallel path can differ from the serial one only in HOW each
        group's grid is produced. Ranges are contiguous and equal-count
        (:func:`split_box_range`), a pure function of ``(g_edges,
        n_compute)``, so a resume reproduces the same map; box is the
        slowest axis, so concatenating the partials in rank order
        reproduces the whole-group sweep exactly.

        REFUSES ANYTHING BUT A REAL FAN-OUT, in code rather than in prose.
        At ``n_compute == 1`` this would otherwise run happily --
        ``WalkerFanout.run``'s single branch (``fanout.py`` :223-225, the
        ``if self.single:`` being the first of those lines) calls
        only ``local_body``, so the head would sweep the whole range, write
        ``stageb_g{gi}_r0.npy`` and read it straight back. The NUMBERS would
        be unchanged, but ``n_compute == 1`` is the spec's byte-identity
        gate: the checkpoint name would change from the legacy ``stageb`` to
        ``stageb_r0`` (invalidating an in-flight fit's resume) and the gated
        serial path would round-trip through disk for nothing. So the caller
        must pass NO ``sweep_runner`` there, and this refuses instead of
        trusting a docstring Task 8 may not read.

        Built by :meth:`GBSpecialRJFStatGridMove._run_fstat_fit` when
        :attr:`fanout_active`; the returned runner issues
        ``gb_fstat_stage_b`` per group, checks every reply's range and row
        count, assembles the grid from the shared ``parts_dir`` and clears
        the partials.

        Args:
            model: The head's engine model.

        Returns:
            callable: ``runner(spec, call_fstat, *, xp)`` returning the
            assembled group grid (what :func:`assemble_stage_b_group`
            returns).

        Raises:
            RuntimeError: Without a multi-rank fan-out; the runner itself
                raises on a foreign scorer, a missing ``parts_dir``, an
                out-of-order or short partial, or an unreadable partial.
        """
        from lisatools.sampling.fstat_gridfit import (
            assemble_stage_b_group,
            clear_stage_b_parts,
            split_box_range,
        )

        fanout = getattr(self, "fanout", None)
        # ``getattr(..., True)``: a real ``WalkerFanout`` always sets
        # ``single`` (fanout.py :145), but reading it bare would answer a
        # fan-out-like object that does not with an ``AttributeError``
        # instead of this message. Defaulting to "single" keeps the
        # byte-identity gate CLOSED whenever the shape is unknown.
        if fanout is None or getattr(fanout, "single", True):
            raise RuntimeError(
                f"{self.name}: _fstat_stage_b_runner needs SEVERAL compute "
                "ranks to split the group over. With no fan-out, or at one "
                "compute rank, stage B is the serial run_stage_b_group and "
                "run_stacked_stage_b must be called with no sweep_runner at "
                "all -- that path is the byte-identity gate.")
        layout = fanout.layout
        n_parts = int(layout.n_compute)

        def runner(spec, call_fstat, *, xp):
            """Fan one stage-B group out over the compute ranks and assemble it."""
            # Stage A, stage B and the centre table must score against the
            # SAME residual snapshot (spec decision 6). The ranks build their
            # own scorer from the replicated row, so this argument is unused
            # here -- which is exactly why it has to be checked: a wiring that
            # handed ``run_stacked_stage_b`` a live-ACA scorer would fit
            # stage A against one residual and stage B against another, with
            # nothing anywhere to say so.
            if call_fstat is not self._fstat_ref_call:
                raise RuntimeError(
                    f"{self.name}: stage B was handed a scorer that is not "
                    "this rank's cached holder-scored call_fstat "
                    "(_fstat_holder_call). Stage A and stage B would then "
                    "score against different residuals; pass "
                    "self._fstat_holder_call(model) to run_stacked_stage_b.")
            if not spec.parts_dir:
                raise RuntimeError(
                    f"{self.name}: stage-B group {spec.gi} has no parts_dir -- "
                    "the parallel sweep writes each rank's slice there and the "
                    "head reads them back, so a shared epoch cache directory "
                    "is required.")
            ranges = split_box_range(spec.a, spec.b, n_parts)
            by_rank = {r: ranges[layout.fanout_rank(r)]
                       for r in layout.compute_ranks}
            t0 = time.perf_counter()
            replies, _token = self._fanout_cmd(
                "gb_fstat_stage_b",
                lambda rank, w0, w1: self._fstat_stage_b_payload(
                    spec, layout.fanout_rank(rank), *by_rank[rank]),
                model,
            )
            # ``_fanout_cmd`` hands back the BARE result dicts -- ``{rank:
            # result}``, not ``{rank: {"result": ...}}``: ``WalkerFanout.run``
            # unwraps the envelope itself, ``merge({r: rep["result"] for r,
            # rep in replies.items()})`` (``fanout.py`` :308; the envelope is
            # built by ``_reply``, :71).
            results = {}
            for rank, res in replies.items():
                res = res or {}
                if "rank_index" not in res:
                    raise RuntimeError(
                        f"{self.name}: the gb_fstat_stage_b reply from rank "
                        f"{rank} carries no 'rank_index', so group {spec.gi}'s "
                        "partial cannot be placed in box order; assembling the "
                        "rest would write a grid whose box axis silently "
                        "disagrees with f0_los[a:b].")
                results[int(res["rank_index"])] = res
            for ri, res in results.items():
                # ``assemble_stage_b_group`` checks only the TOTAL shape, so
                # two partials that swapped places would concatenate silently
                # into a grid mismatched to its own f0 nodes. The ranges are
                # what put them in order; check them.
                want = ranges[ri] if 0 <= ri < len(ranges) else None
                if want is None or (int(res.get("a", -1)),
                                    int(res.get("b", -1))) != want:
                    raise RuntimeError(
                        f"{self.name}: stage-B group {spec.gi} rank index {ri} "
                        f"reported box range {(res.get('a'), res.get('b'))} but "
                        f"was asked for {want} -- the partials would assemble "
                        "out of box order.")
                # A short partial IS caught downstream, but only as an
                # aggregate shape error that names no rank. Check it here,
                # where the rank is still in hand.
                if int(res.get("n_rows", -1)) != want[1] - want[0]:
                    raise RuntimeError(
                        f"{self.name}: stage-B group {spec.gi} rank index {ri} "
                        f"wrote {res.get('n_rows')} box row(s) for the range "
                        f"{want} ({want[1] - want[0]} expected).")
            sha1s = {i: res.get("sha1") for i, res in results.items()}
            try:
                grid = assemble_stage_b_group(
                    spec.parts_dir, spec.gi, n_parts, spec.node_shape, xp=xp,
                    sha1s=sha1s)
            except OSError as exc:
                # Every rank reported success, so the file exists -- on ITS
                # node. The whole stage-B wall has already been paid by the
                # time this shows up, and the bare errno says nothing about
                # why. ``OSError``, not just ``FileNotFoundError``: a flaky
                # or node-local shared mount surfaces just as often as a
                # stale NFS handle (ESTALE) or a PermissionError, and the
                # diagnosis below is the right one for all of them.
                raise RuntimeError(
                    f"{self.name}: stage-B group {spec.gi} partial "
                    f"{getattr(exc, 'filename', None)} could not be read on "
                    f"the head ({exc.__class__.__name__}: {exc}) although "
                    "every rank reported writing one. The epoch cache "
                    f"directory ({spec.parts_dir}) must be on a filesystem "
                    "SHARED by every compute rank; a node-local one lets each "
                    "rank write a partial the head can never read."
                ) from exc
            clear_stage_b_parts(spec.parts_dir, spec.gi, n_parts)
            # ``clear_stage_b_parts`` only unlinks ``r < n_parts``. A fit that
            # died at a LARGER n_compute leaves its high-index partials --
            # hundreds of MB each -- in the epoch dir forever, and nothing
            # else matches them (the end-of-stage ``ckpt_clear`` sweeps only
            # the ``.progress.*`` suffixes). The trailing ``*`` also takes
            # ``.npy.tmp`` orphans: ``save_stage_b_part`` writes through a
            # temp file, so a rank that died mid-``np.save`` at an index
            # above the current ``n_compute`` leaves a FULL-SIZE one that
            # ``clear_stage_b_parts`` never looks at either. The literal
            # ``_r`` after the group number is what stops ``g1`` matching
            # ``g11``.
            for stale in glob.glob(os.path.join(
                    spec.parts_dir, f"stageb_g{int(spec.gi)}_r*.npy*")):
                try:
                    os.remove(stale)
                except OSError:
                    pass
            walls = [float(res.get("wall_s", 0.0))
                     for res in results.values()] or [0.0]
            logger.info(
                "%s: [FSTAT_STAGEB] group %d/%d over %d rank(s): boxes %s | "
                "wall min %.1fs max %.1fs (imbalance %.0f%%) | assembled "
                "%.1fs total",
                self.name, spec.gi + 1, spec.n_groups, n_parts,
                [b - a for a, b in ranges], min(walls), max(walls),
                100.0 * (max(walls) - min(walls)) / max(max(walls), 1e-9),
                time.perf_counter() - t0)
            return grid

        return runner
