"""Checks, traces and plots of the galactic-binary moves. They are off unless a setting asks
for them, except for one: ``_ortho_ll_summary`` compares the change of the log-likelihood
that the accepted steps add up to with the one of the whole residual (``GB_ORTHO_LL_CHECK``).
"""

from __future__ import annotations

import os
import time
import logging
import numpy as np
from ....domains import WDMSettings
from ....sampling.gb_observable_basis import fdot_gr

try:
    import cupy as cp
    import cupy
    gpu_available = True
except ModuleNotFoundError:
    import numpy as cp

    gpu_available = False

from ..common import _to_numpy
from .timing import _tspan
from .workspace import _unit_class_label

logger = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")


def _ortho_ll_summary(direct, credited, tol):
    """Per-unit bilinearity discrepancy summary for [GB_ORTHO_LL].

    PHYSICS PREMISE (user ruling, verified): FD inner product ~0 implies
    WDM inner product ~0, even within one wavelet layer, so same-unit
    cells scored concurrently in independent buffer components satisfy
    ``dll(h_i + h_j) = dll_i + dll_j - <h_i|h_j> ~ dll_i + dll_j``.
    ``direct`` is the realized per-cold-walker lnL delta on the overall
    parent residual across one unit (open -> proposals -> close);
    ``credited`` is the sum of the per-buffer (per-cell) lnL deltas the
    ledger accumulated for the same unit. Bilinearity/orthogonality
    failing (concurrent cells' windows interfering) makes them disagree.
    Called per band unit by :meth:`GBSpecialBase.run_proposal` when
    ``GB_ORTHO_LL_CHECK`` is on (default ``"1"``; the v9 launchers export 1).

    Args:
        direct (array-like of float): ``(nwalkers,)`` realized lnL deltas.
        credited (array-like of float): ``(nwalkers,)`` ledger-credited deltas.
        tol (float): Flag threshold on ``max_abs``.

    Returns:
        dict: ``{"mean_abs": float, "max_abs": float, "worst_walker": int,
        "flagged": bool}`` with ``flagged = max_abs > tol``.
    """
    direct = np.asarray(direct, dtype=float)
    credited = np.asarray(credited, dtype=float)
    disc = direct - credited
    abs_disc = np.abs(disc)
    k = int(abs_disc.argmax()) if abs_disc.size else 0
    max_abs = float(abs_disc[k]) if abs_disc.size else 0.0
    return {
        "mean_abs": float(abs_disc.mean()) if abs_disc.size else 0.0,
        "max_abs": max_abs,
        "worst_walker": k,
        "flagged": bool(max_abs > float(tol)),
    }


# TODO check: keep/remove/document -- only _run_ortho_premise_check; GB_ORTHO_CHECK=0 (default, launchers)
def _ortho_boundary_pairs(
    f0, walker_inds, band_inds, eligible, units, remainder, max_pairs=8
):
    """Closest-frequency same-unit cross-band source pairs (per walker).

    Boundary pairs are where the orthogonality premise (see
    :func:`lisatools.globalfit.moves.gbbands.check_band_support_separation`)
    is weakest: sources in DIFFERENT bands of the SAME concurrency unit
    (``band % units == remainder``) that are close in frequency --
    exactly the edge-source pairs whose FD supports
    (``get_N(f)/Tobs`` per side, the 2*get_N width rule's overhang
    analysis) can reach across the closed band(s) between them. Ranking
    by smallest ``|df|`` selects the worst such pairs. Within
    each walker's ``eligible`` sources (callers pass cold-chain alive),
    sort by ``f0`` and take every consecutive pair that crosses a band
    boundary; return the ``max_pairs`` smallest-``|df|`` pairs overall.

    All inputs are host numpy arrays. ``remainder`` is either a scalar
    (one class open for every walker) or a ``(nwalkers,)`` array (the
    per-walker start/direction sweep), in which case each walker's own
    open class is used -- the premise being checked is per-walker
    anyway, since concurrently-scored cells credit into per-walker parent
    rows. Returns ``(i_idx, j_idx)`` int arrays of row indices into the
    input arrays (empty when no cross-band pair exists).
    """
    # ``_to_numpy`` (= gpubackendtools asnumpy), NOT ``np.asarray``: the
    # caller hands these straight off the BandSorter, so on a GPU run they
    # are cupy and ``np.asarray`` raises "Implicit conversion to a NumPy
    # array is not allowed". The whole body below is host numpy
    # (``np.where`` / ``np.unique`` / ``np.argsort``), so the pull has to
    # happen here. This silently disabled GB_ORTHO_CHECK for the entire
    # 2026-08-29 v7 run -- every propose logged "premise check skipped:
    # TypeError(...)" and produced no orthogonality data at all. The guard
    # around the caller downgraded it to a warning, which is why it cost a
    # run's worth of measurement rather than a crash.
    f0 = np.asarray(_to_numpy(f0), dtype=float)
    walker_inds = np.asarray(_to_numpy(walker_inds))
    band_inds = np.asarray(_to_numpy(band_inds))
    eligible = np.asarray(_to_numpy(eligible), dtype=bool)
    _rem = np.asarray(_to_numpy(remainder))
    _in_class = (
        band_inds % int(units) == int(_rem) if _rem.ndim == 0
        else band_inds % int(units) == _rem.astype(int)[walker_inds]
    )
    sel = np.where(eligible & _in_class)[0]
    pairs_i, pairs_j, pair_df = [], [], []
    for wv in np.unique(walker_inds[sel]):
        rows = sel[walker_inds[sel] == wv]
        if rows.size < 2:
            continue
        order = rows[np.argsort(f0[rows], kind="stable")]
        cross = np.where(np.diff(band_inds[order]) != 0)[0]
        pairs_i.append(order[cross])
        pairs_j.append(order[cross + 1])
        pair_df.append(f0[order[cross + 1]] - f0[order[cross]])
    if not pairs_i:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    i_all = np.concatenate(pairs_i)
    j_all = np.concatenate(pairs_j)
    df_all = np.concatenate(pair_df)
    keep = np.argsort(df_all, kind="stable")[: max(0, int(max_pairs))]
    return i_all[keep], j_all[keep]


# TODO check: keep/remove/document -- only reached with GB_INMODEL_ACCEPT_KERNEL=1 (default 0, launchers 0)
def _inmodel_trace_knobs_active() -> bool:
    """Whether either per-repeat MH trace is armed (``GB_INMODEL_TRACE`` / ``GB_JUMP_TRACE``).

    The traces read ``curr`` BETWEEN the accept decision and the state
    writes -- two statements the fused accept kernel merges into one call, so
    a traced repeat would see post-update coordinates. Rather than snapshot
    ``curr`` every repeat (which would give back part of what the fusion
    buys) the kernel path stands down whenever a trace is armed: the traces
    stay exact, and they are debug knobs that never run in production.
    """
    if os.environ.get("GB_JUMP_TRACE", "0") == "1":
        return True
    try:
        return int(os.environ.get("GB_INMODEL_TRACE", "0")) > 0
    except (TypeError, ValueError):
        return False


class DiagnosticsMixin:
    """Checks, traces and plots of a galactic-binary move."""

    # ================= GB-sampler verification (debug mode) =================
    # Each hook does ONE piece at the site where that operation happens in
    # run_proposal; all early-return unless ``self.debug`` is set (so the
    # production path is untouched). Together they realize the residual
    # round-trip the sampler relies on: load the neighbour cold-chain residual
    # -> the band buffer holds that walker's signals -> remove the source being
    # proposed -> get_ll -> add it back -> ll, verifying the single-source
    # get_ll is consistent with both the swap_ll the sampler scores and the
    # full residual change, plus begin/middle/end band plots.

    @property
    def _debug_tiles(self) -> bool:
        """Whether the GB_DEBUG per-cell slab snapshots / band-tile plots run.

        The 3x3 sequence figures, the RJ before/after pair, the band null
        log and :meth:`_debug_plot_band` all reshape a cell's residual slab
        into a WDM ``(nchannels, Nf_active, Nt_active)`` tile and render 2-D
        wavelet images, so they only make sense on the WDM basis. On the FD
        basis there is no such tile (the slab is a flat frequency window), so
        these are skipped; the domain-agnostic GB_DEBUG checks
        (get_add_ll/get_removal_ll deltas, the residual add/remove round-trip,
        the removal identity, and the timing report) still run under
        ``self.debug`` regardless of domain.
        """
        return self.debug and isinstance(self._basis_settings, WDMSettings)

    # TODO check: keep/remove/document -- GB_DEBUG hook; no-op unless GB_DEBUG=1 (no launcher sets it)
    def _debug_cold_chain_residual_loaded(self, model, remainder) -> None:
        """At the cold-chain residual load site: log the neighbour cold-chain
        residual baseline ll for this band unit ("load neighbouring residual")."""
        if not self.debug:
            return
        try:
            ll_np = _to_numpy(model.analysis_container_arr.likelihood())
            logger.info(
                "[GB_DEBUG %s] cold-chain residual loaded (remainder=%s): "
                "sum ll = %.6e over %d walker(s)",
                self.name, remainder, float(np.sum(ll_np.real)), ll_np.size,
            )
        except Exception as e:  # debug-only: never break the sampler
            logger.warning("[GB_DEBUG %s] cold-chain snapshot skipped: %r", self.name, e)

    # TODO check: keep/remove/document -- used only by the GB_DEBUG verify hooks (GB_DEBUG unset in launchers)
    @staticmethod
    def _debug_slab_kwargs(buffer_obj):
        """Slab-layout kwargs for DIRECT engine.fill_template calls in the
        GB_DEBUG hooks. The production fills go through
        ``SubBandBuffer._adjust_via_engine`` which forwards these; the debug
        hooks bypass it and were failing layout inference on narrow slab
        buffers ("templates flat size ... matches neither dense nor
        active")."""
        if getattr(buffer_obj, "band_slab_Nf", None) is not None:
            return dict(band_slab_Nf=buffer_obj.band_slab_Nf,
                        slab_min_f=buffer_obj.slab_min_f)
        return {}

    # TODO check: keep/remove/document -- GB_DEBUG hook; no-op unless GB_DEBUG=1 (no launcher sets it)
    def _debug_verify_rj_step(self, buffer_obj, params, alive, slots, N_vals,
                              delta_ll, keep, picked, round_i, scheduler) -> None:
        """At the RJ scoring site: independently re-verify the birth/death
        deltas through get_add_ll / get_removal_ll, check the removal
        identity ``<r+h|h> = <r|h> + <h|h>`` by an actual residual
        round-trip, and plot the band on the first rounds."""
        if not self.debug:
            return
        try:
            xp = self.xp
            k = _to_numpy(keep).astype(bool)
            if not k.any():
                return
            births = k & ~_to_numpy(alive)
            deaths = k & _to_numpy(alive)

            if births.any():
                b = xp.asarray(np.where(births)[0])
                check = buffer_obj.get_add_ll(params[b], slots[b], slots[b], N_vals[b])
                lhs = delta_ll[b]
                fin = xp.isfinite(check) & (lhs > -1e290)
                if bool(fin.any()):
                    relmax = float(xp.max(xp.abs(lhs[fin] - check[fin])
                                          / xp.maximum(xp.abs(check[fin]), 1.0)))
                    logger.info(
                        "[GB_DEBUG %s] RJ birth delta vs get_add_ll: max rel %.3e",
                        self.name, relmax,
                    )
                d_h_b = buffer_obj.d_h_out.copy()
                h_h_b = buffer_obj.h_h_out.copy()
                self._debug_residual_round_trip(
                    buffer_obj, params[b], slots[b], N_vals[b], d_h_b, h_h_b
                )

            if deaths.any():
                d = xp.asarray(np.where(deaths)[0])
                check = buffer_obj.get_removal_ll(params[d], slots[d], slots[d], N_vals[d])
                lhs = delta_ll[d]
                fin = xp.isfinite(check) & (lhs > -1e290)
                if bool(fin.any()):
                    relmax = float(xp.max(xp.abs(lhs[fin] - check[fin])
                                          / xp.maximum(xp.abs(check[fin]), 1.0)))
                    logger.info(
                        "[GB_DEBUG %s] RJ death delta vs get_removal_ll: max rel %.3e",
                        self.name, relmax,
                    )
                # Removal identity: restore the template (factor +1), then
                # <r+h|h> must equal <r|h> + <h|h>. Restored in ``finally``.
                d_h_1 = buffer_obj.d_h_out.copy()
                h_h_1 = buffer_obj.h_h_out.copy()
                eng = buffer_obj._likelihood_engine
                params_phys = self.transform_fn.both_transforms(params[d], xp=cp)
                di = slots[d].astype(xp.int32)
                eng.fill_template(buffer_obj, params_phys, di, N_vals[d],
                                  factor=+1, waveform_kwargs=self.waveform_kwargs,
                                  **self._debug_slab_kwargs(buffer_obj))
                try:
                    buffer_obj.get_ll(params[d], slots[d], slots[d], N_vals[d])
                    expected = (d_h_1 + h_h_1).real
                    relmax = float(xp.max(xp.abs(buffer_obj.d_h_out.real - expected)
                                          / xp.maximum(xp.abs(expected), 1.0)))
                    logger.info(
                        "[GB_DEBUG %s] removal identity <r+h|h>=<r|h>+<h|h>: max rel %.3e",
                        self.name, relmax,
                    )
                finally:
                    eng.fill_template(buffer_obj, params_phys, di, N_vals[d],
                                      factor=-1, waveform_kwargs=self.waveform_kwargs,
                                      **self._debug_slab_kwargs(buffer_obj))

            if round_i in (0, 1):
                map_cpu = (
                    _to_numpy(picked["temp_inds"]),
                    _to_numpy(picked["walker_inds"]),
                    _to_numpy(picked["band_inds"]),
                )
                self._debug_plot_band(buffer_obj, params, slots, N_vals,
                                      delta_ll, map_cpu, keep, round_i,
                                      stage="rj")
        except Exception as e:  # debug-only: never break the sampler
            logger.warning("[GB_DEBUG %s] verify_rj_step skipped: %r", self.name, e)

    # TODO check: keep/remove/document -- GB_DEBUG hook; no-op unless GB_DEBUG=1 (no launcher sets it)
    def _debug_verify_in_model(self, buffer_obj, curr, new, slots, N_vals,
                               delta_ll, keep, map_cpu, move_i) -> None:
        """At the in-model repeat site: on the first repeat run the residual
        round-trip on the current source (the buffer holds the source-free
        residual) and plot the band at begin/middle/end of the repeats."""
        if not self.debug:
            return
        try:
            if move_i == 0:
                buffer_obj.get_ll(curr, slots, slots, N_vals)
                d_h_c = buffer_obj.d_h_out.copy()
                h_h_c = buffer_obj.h_h_out.copy()
                self._debug_residual_round_trip(
                    buffer_obj, curr, slots, N_vals, d_h_c, h_h_c
                )
            if move_i in (0, self.num_repeat_proposals // 2,
                          max(self.num_repeat_proposals - 1, 0)):
                self._debug_plot_band(buffer_obj, new, slots, N_vals, delta_ll,
                                      map_cpu, keep, move_i, stage="in-model")
        except Exception as e:  # debug-only: never break the sampler
            logger.warning("[GB_DEBUG %s] verify_in_model skipped: %r", self.name, e)

    # TODO check: keep/remove/document -- GB_DEBUG helper (debug verify hooks only; GB_DEBUG unset in launchers)
    def _debug_residual_round_trip(self, buffer_obj, params_add, data_index,
                                   swap_N_vals, d_h_a, h_h_a) -> None:
        """Add the proposed template to the band residual (factor=-1), confirm
        the get_ll shift equals -<h|h>, then remove it (factor=+1) so the buffer
        is restored exactly. Restoration is in a ``finally`` so the live sampler
        state is never left perturbed."""
        if not self.debug:
            return
        xp = self.xp
        eng = buffer_obj._likelihood_engine
        params_phys = self.transform_fn.both_transforms(params_add, xp=cp)
        di = data_index.astype(xp.int32)
        eng.fill_template(buffer_obj.acs_buffer, params_phys, di, swap_N_vals,
                          factor=-1, waveform_kwargs=self.waveform_kwargs,
                          **self._debug_slab_kwargs(buffer_obj))
        try:
            buffer_obj.get_ll(params_add, data_index, data_index, swap_N_vals)
            d_h2 = xp.asarray(buffer_obj.d_h_out).real
            # residual r' = r - h_add  =>  <r'|h_add> = d_h_a - h_h_a
            expected = (xp.asarray(d_h_a) - xp.asarray(h_h_a)).real
            finite = xp.isfinite(d_h2) & xp.isfinite(expected)
            if bool(xp.any(finite)):
                diff = xp.abs(d_h2[finite] - expected[finite])
                scale = xp.maximum(xp.abs(expected[finite]), 1.0)
                relmax = float(xp.max(diff / scale))
                logger.info(
                    "[GB_DEBUG %s] residual add/remove round-trip: max rel diff = %.3e",
                    self.name, relmax,
                )
        finally:
            eng.fill_template(buffer_obj.acs_buffer, params_phys, di, swap_N_vals,
                              factor=+1, waveform_kwargs=self.waveform_kwargs,
                              **self._debug_slab_kwargs(buffer_obj))

    # TODO check: keep/remove/document -- GB_DEBUG tile hook (WDM, GB_DEBUG=1 only; unset in launchers)
    def _debug_seq_select(self, buffer_obj, band_sorter, ids, t_i, w_i, b_i,
                          slots, curr):
        """Pick the entry of this repeat batch to trace with the 3x3
        sequence figures: the chosen (walker, band) cell at its coldest
        temperature present, once per sampler step. With
        ``debug_seq_pick="loudest"`` (or a target f0 in mHz) the trace
        WAITS for the pick round that selects the cell's max-amplitude
        (or nearest-f0) source -- every source is picked exactly once per
        pass, so its round always comes. Returns None when the cell is
        absent, tracing is off, it already ran this step, or the picked
        source is not the requested one yet."""
        # WDM-tile-only (the 3x3 slab figures); no-op on the FD basis.
        if not self._debug_tiles or getattr(self, "_dbg_seq_done", True):
            return None
        try:
            sel_w = self.debug_plot_walker
            sel_b = (self.debug_plot_band if self.debug_plot_band is not None
                     else (len(self.band_edges) - 1) // 2)
            w_np = _to_numpy(w_i); b_np = _to_numpy(b_i); t_np = _to_numpy(t_i)
            match = np.where((w_np == sel_w) & (b_np == sel_b))[0]
            if match.size == 0:
                return None
            idx = int(match[np.argmin(t_np[match])])

            if self.debug_seq_pick != "first":
                # Target source of the traced cell: max amplitude
                # ("loudest") or nearest to an explicit f0 [mHz].
                cell_mask = (
                    (band_sorter.temp_inds == int(t_np[idx]))
                    & (band_sorter.walker_inds == sel_w)
                    & (band_sorter.band_inds == sel_b)
                    & band_sorter.inds
                )
                cell_ids = _to_numpy(
                    self.xp.arange(band_sorter.num_sources)[cell_mask])
                if cell_ids.size == 0:
                    return None
                cell_coords = _to_numpy(band_sorter.coords)[cell_ids]
                if self.debug_seq_pick == "loudest":
                    # SNR proxy, not bare amplitude: an edge-on source can
                    # carry the biggest amplitude at a fraction of the
                    # SNR. amp * sqrt(((1+cos^2 i)/2)^2 + cos^2 i) uses the
                    # sampling coords directly (col 4 = cos_iota); sky/psi
                    # response factors are O(1). Slot 0 is lnA (amplitude
                    # basis) or distance (distance basis) -> amplitude via
                    # the run transform either way.
                    c2 = cell_coords[:, 4] ** 2
                    _amp = _to_numpy(self.transform_fn.both_transforms(
                        cell_coords))[:, 0]
                    snr_proxy = _amp * np.sqrt(
                        ((1.0 + c2) / 2.0) ** 2 + c2)
                    target_id = int(cell_ids[np.argmax(snr_proxy)])
                else:
                    f0_target = float(self.debug_seq_pick)
                    target_id = int(cell_ids[
                        np.argmin(np.abs(cell_coords[:, 1] - f0_target))])
                if int(_to_numpy(ids)[idx]) != target_id:
                    return None  # not this round: keep waiting

            self._dbg_seq_done = True
            f0_old = float(_to_numpy(
                self.transform_fn.both_transforms(curr[idx:idx + 1], xp=cp)[0, 1]))
            return dict(
                idx=idx,
                slot=int(_to_numpy(slots)[idx]),
                temp=int(t_np[idx]), walker=sel_w, band=sel_b,
                f0_old=f0_old, f0_new=f0_old,
                snaps={},
            )
        except Exception as e:
            logger.warning("[GB_DEBUG %s] seq select skipped: %r", self.name, e)
            return None

    # TODO check: keep/remove/document -- GB_DEBUG tile helper (GB_DEBUG=1 only; unset in launchers)
    def _debug_slab_snapshot(self, buffer_obj, slot):
        """Copy one cell's residual slab as ``(nchannels, Nf_band, Nt_active)``.

        ``band_buffer[slot]`` is a PER-BAND slab whose frequency extent is the
        band's local layer count (``band_N``), NOT the full-domain
        ``bs.Nf_active``. Search mode's per-band leaf caps make the two differ
        (e.g. a 7-layer band slab vs. the 137-layer full domain), so infer Nf
        from the slab size rather than assuming the global value -- otherwise
        ``reshape`` raises ``cannot reshape array of size N``. Returns None on
        failure (debug-only: never break the sampler), matching the sibling
        ``_debug_cell_total_template`` / ``_debug_walker_true_data`` helpers.
        """
        try:
            bs = self._basis_settings
            Nt_a = int(getattr(bs, "Nt_active", None) or bs.Nt)
            nc = int(buffer_obj.nchannels)
            arr = _to_numpy(buffer_obj.band_buffer[slot]).copy()
            denom = nc * Nt_a
            if denom <= 0 or arr.size % denom != 0:
                logger.warning(
                    "[GB_DEBUG %s] slab snapshot skipped: size %d not "
                    "divisible by nc*Nt=%d", self.name, arr.size, denom,
                )
                return None
            Nf_band = arr.size // denom
            return arr.reshape(nc, Nf_band, Nt_a)
        except Exception as e:  # debug-only: never break the sampler
            logger.warning(
                "[GB_DEBUG %s] slab snapshot skipped: %r", self.name, e,
            )
            return None

    # TODO check: keep/remove/document -- GB_DEBUG tile helper (GB_DEBUG=1 only; unset in launchers)
    def _debug_cell_total_template(self, buffer_obj, band_sorter, seq):
        """Sum of ALL modeled templates of the traced cell (scratch fill).

        Fills every alive source of the traced (temp, walker, band) cell
        into a zeroed scratch slab through the engine's fill_template with
        factor=+1 -- the same sign convention as
        ``remove_sources_from_band_buffer`` (band_buffer = residual =
        data - sum(templates)), so ``residual + total_template`` is the
        cell's TOTAL DATA view. Returns None on failure (debug-only)."""
        try:
            t, w, b = seq["temp"], seq["walker"], seq["band"]
            mask = (
                (band_sorter.temp_inds == t)
                & (band_sorter.walker_inds == w)
                & (band_sorter.band_inds == b)
                & band_sorter.inds
            )
            bs = self._basis_settings
            Nt_a = int(getattr(bs, "Nt_active", None) or bs.Nt)
            nc = int(buffer_obj.nchannels)
            # PER-BAND slab geometry: match the traced cell's band_buffer slot
            # (search mode's per-band caps make Nf band-local, not the global
            # bs.Nf_active), so the scratch total-template combines cleanly with
            # the per-band residual snapshot (``before_removal + total``).
            _denom = nc * Nt_a
            _slab_sz = int(_to_numpy(buffer_obj.band_buffer[seq["slot"]]).size)
            Nf_a = (
                _slab_sz // _denom
                if _denom and _slab_sz % _denom == 0
                else int(getattr(bs, "Nf_active", None) or bs.Nf)
            )
            n_src = int(mask.sum())
            if n_src == 0:
                return np.zeros((nc, Nf_a, Nt_a))
            coords = band_sorter.coords[mask]
            params_phys = self.transform_fn.both_transforms(
                coords, xp=cp,
                leaf_inds=band_sorter.leaf_inds[mask] if self._per_leaf_fill else None,
            )
            scratch = cp.zeros(nc * Nf_a * Nt_a)

            class _Scratch:
                linear_data_arr = [scratch]

                def __len__(self):
                    return 1

            # The scratch is ONE slot; on the narrow-slab path pass the traced
            # slot's slab origin so the engine writes the slab layout the
            # reshape below expects.
            _slab_kw = {}
            if getattr(buffer_obj, "band_slab_Nf", None) is not None:
                _slab_kw = dict(
                    band_slab_Nf=Nf_a,
                    slab_min_f=buffer_obj.slab_min_f[[seq["slot"]]],
                )
            buffer_obj._likelihood_engine.fill_template(
                _Scratch(), params_phys,
                cp.zeros(n_src, dtype=cp.int32),
                band_sorter.band_N_vals[
                    cp.full(n_src, b, dtype=int)
                ],
                factor=+1, waveform_kwargs=self.waveform_kwargs,
                **_slab_kw,
            )
            return _to_numpy(scratch).reshape(nc, Nf_a, Nt_a)
        except Exception as e:  # debug-only: never break the sampler
            logger.warning(
                "[GB_DEBUG %s] cell total-template fill skipped: %r",
                self.name, e,
            )
            return None

    # TODO check: keep/remove/document -- GB_DEBUG tile helper (GB_DEBUG=1 only; unset in launchers)
    def _debug_walker_true_data(self, acs, walker):
        """The traced walker's TRUE data slab: injection data minus non-GB
        models, from the move's block-start snapshot
        (``reset_non_gb_linear_data_arr`` is taken with ALL cold-chain GB
        templates restored). Unlike the ``residual + cell templates``
        reconstruction, this is correct even when GB sources are modeled
        OUTSIDE the traced band (those subtractions are not undone by the
        cell's own templates). Returns None on failure (debug-only)."""
        try:
            snap = getattr(self, "reset_non_gb_linear_data_arr", None)
            if snap is None:
                return None
            bs = self._basis_settings
            Nf_a = int(getattr(bs, "Nf_active", None) or bs.Nf)
            Nt_a = int(getattr(bs, "Nt_active", None) or bs.Nt)
            nc = int(acs.nchannels)
            for i, split in enumerate(acs.gpu_splits):
                loc = np.where(np.asarray(split) == int(walker))[0]
                if loc.size:
                    arr = _to_numpy(snap[i]).reshape(-1, nc, Nf_a, Nt_a)
                    return arr[int(loc[0])].copy()
            return None
        except Exception as e:  # debug-only: never break the sampler
            logger.warning(
                "[GB_DEBUG %s] true-data slice skipped: %r", self.name, e,
            )
            return None

    # TODO check: keep/remove/document -- GB_DEBUG tile helper (GB_DEBUG=1 only; unset in launchers)
    def _debug_band_source_only_ll(self, buffer_obj, arr, slot, band):
        """Source-only ll ``-1/2 <a|a>`` of ``arr`` (nc, Nf_a, Nt_a), sliced
        to the WDM layers whose centers lie in ``band``'s edge interval
        (same slicing as :meth:`_debug_log_band_null`)."""
        bs = self._basis_settings
        layer_df = float(bs.layer_df)
        ind_min_f = int(bs.ind_min_f)
        Nf_a = arr.shape[1]
        if band is None:
            # full slab (all active layers) -- matches the kernel get_ll
            # support up to its per-source layer gating.
            k0, k1 = 0, Nf_a
        else:
            be = _to_numpy(self.band_edges)
            k0 = max(int(np.ceil(be[band] / layer_df - 1e-9)) - ind_min_f, 0)
            k1 = min(int(np.floor(be[band + 1] / layer_df + 1e-9)) + 1 - ind_min_f,
                     Nf_a)
        dc = float(buffer_obj.settings.differential_component)
        nc = buffer_obj.nchannels
        r = arr[:, k0:k1]
        psd_np = _to_numpy(buffer_obj._materialize(buffer_obj.psd_buffer)[slot])
        if buffer_obj.tdi_channel_setup == "XYZ":
            ic = psd_np.reshape(nc, nc, Nf_a, -1)[:, :, k0:k1]
            return -0.5 * 4.0 * dc * float(
                np.einsum("ifk,ijfk,jfk->", r, ic.real, r))
        ic = psd_np.reshape(nc, Nf_a, -1)[:, k0:k1]
        return -0.5 * 4.0 * dc * float(np.sum(r * ic.real * r))

    # TODO check: keep/remove/document -- GB_DEBUG plot hook (GB_DEBUG=1 only; unset in launchers)
    def _debug_plot_band_sequence(self, buffer_obj, seq) -> None:
        """Four 3x3 figures (rows = X/Y/Z channels; columns =
        |TOTAL template| / |TOTAL data| / |buffer residual|) at the four
        buffer moments of one in-model repeat block on the traced source:

            1 before_removal   (source modeled: residual ~ null)
            2 after_removal    (source UN-modeled: signal IN the residual)
            3 before_addback   (must equal 2 -- repeats never touch the buffer)
            4 after_addback    (final template re-subtracted: signal OUT)

        Column semantics (all reconstructed from the cell's constant TOTAL
        DATA, ``data_const = residual(before_removal) + sum of ALL modeled
        templates``, computed by ``_debug_cell_total_template``):

        - column 1 = ``data_const - residual`` = the SUM of the templates
          currently in the model: removing the picked source appears as a
          small DENT here (7 sources -> 6) ...
        - column 2 = ``data_const`` -- the total data view, identical in
          all four figures (every source visible);
        - column 3 = the RAW buffer residual -- ... and as +1 signal here.

        Each figure's suptitle carries the band's SOURCE-ONLY ll of the
        residual state (-1/2 <r|r> over the band's layers), so the in/out
        shows up numerically too. Buffer sign convention: band_buffer =
        RESIDUAL (data - templates); ``remove_sources_from_band_buffer``
        UN-models (residual += template), ``add_sources_...`` re-subtracts.
        """
        if not self.debug:
            return
        try:
            import os as _os
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            s = seq["snaps"]
            need = ("before_removal", "after_removal",
                    "before_addback", "after_addback")
            if any(k not in s for k in need):
                return
            bs = self._basis_settings
            layer_df = float(bs.layer_df)
            ind_min_f = int(bs.ind_min_f)

            data_const = seq.get("data_const")
            t_tot = seq.get("t_tot")
            if data_const is None or t_tot is None:
                # Total-template fill failed at arm time: fall back to the
                # traced-source-only template diffs for column 1 and the
                # with-source pair state for column 2.
                data_const = s["after_removal"]
                t_tot = s["after_removal"] - s["before_removal"]
            lls = {k: self._debug_band_source_only_ll(
                       buffer_obj, s[k], seq["slot"], seq["band"])
                   for k in need}

            # Cross-check: the FULL-SLAB source-only delta-ll of the addback
            # (ll(after) - ll(before) = <r|h> - 1/2<h|h> analytically) must
            # match the LAST get_ll value of the repeat block (ll_ref of the
            # final accepted coordinates) up to the kernel's per-source
            # layer gating.
            ll_ref_final = seq.get("ll_ref_final")
            dll_addback = (
                self._debug_band_source_only_ll(
                    buffer_obj, s["after_addback"], seq["slot"], None)
                - self._debug_band_source_only_ll(
                    buffer_obj, s["before_addback"], seq["slot"], None)
            )
            if ll_ref_final is not None:
                logger.info(
                    "[GB_DEBUG %s] addback delta-ll (full slab) = %.6e vs "
                    "final get_ll = %.6e (diff %.3e)",
                    self.name, dll_addback, ll_ref_final,
                    abs(dll_addback - ll_ref_final),
                )
            # Total template at each moment: the block-start fill of ALL
            # the cell's modeled templates, minus what has been shifted
            # into the residual since (snap_k - snap_1 = the removed
            # template content). Built from the DIRECT fill -- not
            # data - residual -- so out-of-band models never leak into
            # this column when data_const is the true-data slab.
            def _t_at(k):
                return t_tot - (s[k] - s["before_removal"])

            figures = [
                # (tag, TOTAL template, TOTAL data, ACTUAL buffer state, f0)
                ("1_before_removal", _t_at("before_removal"),
                 data_const, s["before_removal"], seq["f0_old"]),
                ("2_after_removal", _t_at("after_removal"),
                 data_const, s["after_removal"], seq["f0_old"]),
                ("3_before_addback", _t_at("before_addback"),
                 data_const, s["before_addback"], seq["f0_new"]),
                ("4_after_addback", _t_at("after_addback"),
                 data_const, s["after_addback"], seq["f0_new"]),
            ]

            nc = data_const.shape[0]
            ch_names = ["X", "Y", "Z"][:nc]
            local = int(round(seq["f0_old"] / layer_df)) - ind_min_f
            # 5-layer (mm5-style) span: tight enough that neighboring
            # galaxy sources outside the band (e.g. 19.668 mHz, 5 layers
            # below the 20.38 mHz source) stay out of the figures.
            lo = max(local - 2, 0)
            hi = min(local + 3, data_const.shape[1])
            ylo = (ind_min_f + lo - 0.5) * layer_df * 1e3
            yhi = (ind_min_f + hi - 0.5) * layer_df * 1e3

            _os.makedirs(self.debug_plot_dir, exist_ok=True)
            # ONE color scale per channel row, shared by every column of
            # every figure in the sequence: the panels are directly
            # comparable, so the signal entering/leaving the buffer shows
            # up as brightness (a near-null residual stays dark instead of
            # being autoscaled up to look like signal).
            vmax_row = [
                max(float(np.abs(arr[row, lo:hi]).max())
                    for _tag, _T, _D, _R, _f0 in figures
                    for arr in (_T, _D, _R))
                for row in range(nc)
            ]
            for tag, T, D, R, f0 in figures:
                ll_state = lls[tag[2:]]
                fig, axes = plt.subplots(
                    nc, 3, figsize=(13.5, 3.2 * nc), squeeze=False,
                    sharex=True, sharey=True,
                )
                for row in range(nc):
                    for col, (name, arr) in enumerate(
                            [("total template", T), ("total data", D),
                             ("buffer residual", R)]):
                        ax = axes[row][col]
                        im = ax.imshow(
                            np.abs(arr[row, lo:hi]), aspect="auto",
                            origin="lower",
                            extent=[0, arr.shape[2], ylo, yhi],
                            vmin=0.0, vmax=vmax_row[row],
                        )
                        ax.axhline(f0 * 1e3, color="r", ls="--", lw=1.0)
                        if row == 0:
                            ax.set_title(f"|{name}|", fontsize=11)
                        if col == 0:
                            ax.set_ylabel(f"{ch_names[row]}\nfrequency [mHz]",
                                          fontsize=10)
                        if row == nc - 1:
                            ax.set_xlabel("WDM time pixel", fontsize=10)
                        ax.tick_params(labelsize=8)
                        cbar = fig.colorbar(im, ax=ax)
                        cbar.ax.tick_params(labelsize=7)
                extra = ""
                if tag.startswith("4_") and ll_ref_final is not None:
                    extra = (f"  |  addback $\\Delta$ll = {dll_addback:.4e} "
                             f"vs final get_ll = {ll_ref_final:.4e}")
                fig.suptitle(
                    f"GB in-model sequence {tag.replace('_', ' ')} — "
                    f"band {seq['band']} | walker {seq['walker']} | "
                    f"T{seq['temp']} | f0 = {f0 * 1e3:.4f} mHz\n"
                    f"band SOURCE-ONLY ll of buffer residual = "
                    f"{ll_state:.4e}{extra}",
                    fontsize=13,
                )
                fname = _os.path.join(
                    self.debug_plot_dir,
                    f"gb_debug_seq{tag}_band{seq['band']}_w{seq['walker']}"
                    f"_t{seq['temp']}_{self._dbg_plot_counter:04d}.png",
                )
                fig.savefig(fname, dpi=120, bbox_inches="tight")
                plt.close(fig)
                self._dbg_plot_counter += 1
                logger.info("[GB_DEBUG %s] saved sequence plot -> %s",
                            self.name, fname)
        except Exception as e:
            logger.warning("[GB_DEBUG %s] sequence plots skipped: %r",
                           self.name, e)

    # TODO check: keep/remove/document -- GB_DEBUG tile hook (GB_DEBUG=1 only; unset in launchers)
    def _debug_rj_select(self, buffer_obj, picked):
        """Arm the RJ before/after trace for the chosen (walker, band) cell
        (coldest temperature present in this pick round), once per step."""
        self._dbg_rj_seq = None
        # WDM-tile-only (before/after slab snapshots); no-op on the FD basis.
        if not self._debug_tiles or getattr(self, "_dbg_rj_done", True):
            return None
        try:
            sel_w = self.debug_plot_walker
            sel_b = (self.debug_plot_band if self.debug_plot_band is not None
                     else (len(self.band_edges) - 1) // 2)
            w_np = _to_numpy(picked["walker_inds"])
            b_np = _to_numpy(picked["band_inds"])
            t_np = _to_numpy(picked["temp_inds"])
            match = np.where((w_np == sel_w) & (b_np == sel_b))[0]
            if match.size == 0:
                return None
            idx = int(match[np.argmin(t_np[match])])
            slot = int(_to_numpy(picked["slot_index"])[idx])
            rj_seq = dict(
                idx=idx, slot=slot, temp=int(t_np[idx]),
                walker=sel_w, band=sel_b,
                # Identity, not position: _run_rj_step re-subsets the batch
                # (flip-fraction gate) AFTER this select, so the positional
                # idx goes stale -- the accept hook looks the source up by
                # this id in ITS OWN row space.
                source_id=int(_to_numpy(picked["ids"])[idx]),
                before=self._debug_slab_snapshot(buffer_obj, slot),
            )
            # _run_rj_step marks rj_seq["accepted"] from the real accept
            # bookkeeping. A slab diff alone cannot be the signal: the
            # verify hook's add/remove round-trips leave ~1e-10-relative
            # FP dust in the slab even for rejected proposals.
            self._dbg_rj_seq = rj_seq
            return rj_seq
        except Exception as e:
            logger.warning("[GB_DEBUG %s] rj select skipped: %r", self.name, e)
            return None

    # TODO check: keep/remove/document -- GB_DEBUG plot hook (GB_DEBUG=1 only; unset in launchers)
    def _debug_plot_rj_pair(self, buffer_obj, rj_seq) -> None:
        """After the RJ step: if the traced cell's RJ proposal was ACCEPTED
        (per the accept bookkeeping recorded by ``_run_rj_step``), save ONE
        3x3 figure -- rows = channels, columns = |accepted template|
        (after - before) / |buffer before RJ| / |buffer after RJ| -- with
        the band's source-only ll of both states in the title. No figure
        when the proposal was rejected; the slab may still differ by FP
        dust from the verify hook's round-trips, which is why the accept
        flag (not the diff) is the gate."""
        if rj_seq is None or not self.debug:
            return
        try:
            import os as _os
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            after = self._debug_slab_snapshot(buffer_obj, rj_seq["slot"])
            before = rj_seq["before"]
            diff = after - before
            self._dbg_rj_seq = None
            if not rj_seq.get("accepted", False):
                return  # traced cell's RJ proposal was rejected
            self._dbg_rj_done = True

            bs = self._basis_settings
            layer_df = float(bs.layer_df)
            ind_min_f = int(bs.ind_min_f)
            ll_b = self._debug_band_source_only_ll(
                buffer_obj, before, rj_seq["slot"], rj_seq["band"])
            ll_a = self._debug_band_source_only_ll(
                buffer_obj, after, rj_seq["slot"], rj_seq["band"])

            # Center the view on the accepted template's peak layer.
            prof = np.abs(diff).sum(axis=(0, 2))
            local = int(np.argmax(prof))
            lo = max(local - 2, 0)
            hi = min(local + 3, diff.shape[1])
            ylo = (ind_min_f + lo - 0.5) * layer_df * 1e3
            yhi = (ind_min_f + hi - 0.5) * layer_df * 1e3

            nc = diff.shape[0]
            ch_names = ["X", "Y", "Z"][:nc]
            vmax_row = [max(float(np.abs(a[row, lo:hi]).max())
                            for a in (diff, before, after))
                        for row in range(nc)]
            fig, axes = plt.subplots(
                nc, 3, figsize=(13.5, 3.2 * nc), squeeze=False,
                sharex=True, sharey=True,
            )
            for row in range(nc):
                for col, (name, arr) in enumerate(
                        [("accepted template", diff),
                         ("buffer before RJ", before),
                         ("buffer after RJ", after)]):
                    ax = axes[row][col]
                    im = ax.imshow(
                        np.abs(arr[row, lo:hi]), aspect="auto", origin="lower",
                        extent=[0, arr.shape[2], ylo, yhi],
                        vmin=0.0, vmax=vmax_row[row],
                    )
                    if row == 0:
                        ax.set_title(f"|{name}|", fontsize=11)
                    if col == 0:
                        ax.set_ylabel(f"{ch_names[row]}\nfrequency [mHz]",
                                      fontsize=10)
                    if row == nc - 1:
                        ax.set_xlabel("WDM time pixel", fontsize=10)
                    ax.tick_params(labelsize=8)
                    cbar = fig.colorbar(im, ax=ax)
                    cbar.ax.tick_params(labelsize=7)
            fig.suptitle(
                f"GB rj ACCEPTED — band {rj_seq['band']} | "
                f"walker {rj_seq['walker']} | T{rj_seq['temp']}\n"
                f"band SOURCE-ONLY ll: before = {ll_b:.4e}, "
                f"after = {ll_a:.4e} (Δ = {ll_a - ll_b:+.4e})",
                fontsize=13,
            )
            _os.makedirs(self.debug_plot_dir, exist_ok=True)
            fname = _os.path.join(
                self.debug_plot_dir,
                f"gb_debug_seq0_rj_accepted_band{rj_seq['band']}"
                f"_w{rj_seq['walker']}_t{rj_seq['temp']}"
                f"_{self._dbg_plot_counter:04d}.png",
            )
            fig.savefig(fname, dpi=120, bbox_inches="tight")
            plt.close(fig)
            self._dbg_plot_counter += 1
            logger.info("[GB_DEBUG %s] saved RJ before/after plot -> %s",
                        self.name, fname)
        except Exception as e:
            logger.warning("[GB_DEBUG %s] rj pair plot skipped: %r",
                           self.name, e)

    # TODO check: keep/remove/document -- GB_DEBUG tile hook; no-op unless GB_DEBUG=1 (unset in launchers)
    def _debug_log_band_null(self, buffer_obj) -> None:
        """Log the CHOSEN band's source-only residual log-likelihood per
        temperature, once per sampler step (right after the first buffer
        load, i.e. central-band sources subtracted, before any proposal).

        This is the direct null check: with noiseless data and the cold
        chain at (or near) the injection, the chosen band's
        ``-1/2 <r|r>`` restricted to the band's WDM layers must be ~0 for
        T0. The full-buffer ``likelihood(source_only=True)`` cannot show
        this on the WDM path -- each cell slab spans the whole active band,
        so the unsubtracted rest of the galaxy dominates; this slices out
        exactly the band's layers.
        """
        # WDM-tile-only (slices the slab by WDM layers); no-op on the FD basis.
        if not self._debug_tiles or getattr(self, "_dbg_null_logged", True):
            return
        try:
            bs = self._basis_settings
            if not hasattr(bs, "layer_df"):
                return  # WDM-only diagnostic for now
            sel_w = self.debug_plot_walker
            sel_b = (self.debug_plot_band if self.debug_plot_band is not None
                     else (len(self.band_edges) - 1) // 2)

            combos = _to_numpy(buffer_obj.unique_band_combos)
            rows = [i for i in range(combos.shape[0])
                    if int(combos[i, 1]) == sel_w and int(combos[i, 2]) == sel_b]
            if not rows:
                return
            self._dbg_null_logged = True

            layer_df = float(bs.layer_df)
            ind_min_f = int(bs.ind_min_f)
            Nf_a = int(getattr(bs, "Nf_active", None) or bs.Nf)
            Nt_a = int(getattr(bs, "Nt_active", None) or bs.Nt)
            be = _to_numpy(self.band_edges)
            # WDM layers are CENTERED on m*layer_df while band edges are at
            # m*layer_df, so the band interval straddles two layers: include
            # every layer whose center lies in [edge_b, edge_b+1] (both
            # boundary layers), so the carrier layer is always covered.
            k0 = max(int(np.ceil(be[sel_b] / layer_df - 1e-9)) - ind_min_f, 0)
            k1 = min(int(np.floor(be[sel_b + 1] / layer_df + 1e-9)) + 1 - ind_min_f,
                     Nf_a)
            dc = float(buffer_obj.settings.differential_component)
            nc = buffer_obj.nchannels

            band_np = _to_numpy(buffer_obj._materialize(buffer_obj.band_buffer))
            # Shared-psd mirror: psd_buffer is a slot-indexed GATHERER (no
            # per-slot storage) -- materialize only the rows this debug
            # readout touches, never the whole buffer.
            _psd_src = buffer_obj.psd_buffer
            psd_np = (None if getattr(buffer_obj, "_psd_shared_mirror", False)
                      else _to_numpy(buffer_obj._materialize(_psd_src)))

            def _psd_row(i):
                return (psd_np[i] if psd_np is not None
                        else _to_numpy(_psd_src[int(i)]))
            msgs = []
            for i in sorted(rows, key=lambda i: int(combos[i, 0])):
                t = int(combos[i, 0])
                r = band_np[i].reshape(nc, Nf_a, Nt_a)[:, k0:k1]
                if buffer_obj.tdi_channel_setup == "XYZ":
                    ic = _psd_row(i).reshape(nc, nc, Nf_a, Nt_a)[:, :, k0:k1]
                    ll = -0.5 * 4.0 * dc * float(
                        np.einsum("ifk,ijfk,jfk->", r, ic.real, r))
                else:
                    ic = _psd_row(i).reshape(nc, Nf_a, Nt_a)[:, k0:k1]
                    ll = -0.5 * 4.0 * dc * float(np.sum(r * ic.real * r))
                msgs.append(f"T{t}: {ll:.6e}")
            logger.info(
                "[GB_DEBUG %s] sub-band SOURCE-ONLY residual ll "
                "(band %d, walker %d, layers %d:%d): %s "
                "(cold chain at injection should be ~0)",
                self.name, sel_b, sel_w, ind_min_f + k0, ind_min_f + k1,
                "; ".join(msgs),
            )
        except Exception as e:
            logger.warning("[GB_DEBUG %s] band-null log skipped: %r", self.name, e)

    # TODO check: keep/remove/document -- GB_DEBUG plot hook (GB_DEBUG=1 only; unset in launchers)
    def _debug_plot_band(self, buffer_obj, params_add, data_index, swap_N_vals,
                         ll_diff_kept, map_to_update_cpu, keep2, move_i,
                         stage: str = "in-model") -> None:
        """Save ONE WDM time-frequency figure for the CHOSEN (walker, band)
        cell, with a panel per temperature present in this proposal batch.

        Only the cell selected by ``debug_plot_walker`` / ``debug_plot_band``
        (default: walker 0 / the central band) is plotted -- not every
        (temp, walker, band) the proposal touches -- so a debug run produces
        a small, readable progression instead of hundreds of PNGs.

        ``stage`` labels the proposal context in the title and file name:
        ``"rj"`` (birth/death step) or ``"in-model"`` (repeat block).
        """
        # WDM time-frequency tile figure; no-op on the FD basis.
        if not self._debug_tiles:
            return
        try:
            import os as _os
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            xp = self.xp
            bs = self._basis_settings
            layer_df = float(bs.layer_df)
            ind_min_f = int(bs.ind_min_f)

            sel_w = self.debug_plot_walker
            sel_b = (self.debug_plot_band if self.debug_plot_band is not None
                     else (len(self.band_edges) - 1) // 2)

            # ``params_add`` / ``data_index`` / ``ll_diff_kept`` are aligned
            # with the KEPT subset; map_to_update_cpu indexes the full batch,
            # bridged by ``orig``.
            orig = np.where(_to_numpy(keep2).astype(bool))[0]
            if orig.size == 0:
                return
            temps_all, walkers_all, bands_all = map_to_update_cpu
            pos = [i for i, j in enumerate(orig)
                   if int(walkers_all[j]) == sel_w and int(bands_all[j]) == sel_b]
            if not pos:
                return  # chosen cell not in this batch
            # One figure per stage per sampler step: the set is reset at the
            # top of run_proposal, so later picks of the same cell within
            # this step do not save additional figures.
            plotted = getattr(self, "_dbg_plotted_stages", None)
            if plotted is not None:
                if stage in plotted:
                    return
                plotted.add(stage)
            pos.sort(key=lambda i: int(temps_all[orig[i]]))

            params_phys = self.transform_fn.both_transforms(params_add, xp=cp)
            di_np = _to_numpy(data_index)
            ll_np = _to_numpy(xp.asarray(ll_diff_kept))

            # band_buffer is per-slot (num_bands_now, nchannels, data_length)
            # with the WDM tile flattened; recover (Nf_active, Nt_active).
            Nf_a = int(getattr(bs, "Nf_active", None) or bs.Nf)
            Nt_a = int(getattr(bs, "Nt_active", None) or bs.Nt)

            n = len(pos)
            ncols = min(n, 4)
            nrows = (n + ncols - 1) // ncols
            fig, axes = plt.subplots(
                nrows, ncols, figsize=(5.6 * ncols, 4.4 * nrows),
                squeeze=False, sharey=True,
            )
            for ax in axes.flat[n:]:
                ax.set_visible(False)

            for panel, i0 in enumerate(pos):
                ax = axes.flat[panel]
                temp = int(temps_all[orig[i0]])
                slab = int(di_np[i0])
                f0 = float(_to_numpy(params_phys[i0, 1]))
                local = int(round(f0 / layer_df)) - ind_min_f
                ll_val = float(ll_np[i0])
                tile = np.abs(
                    _to_numpy(buffer_obj.band_buffer[slab][0])
                ).reshape(Nf_a, Nt_a)
                # 5-layer (mm5-style) span, matching the sequence figures.
                lo = max(local - 2, 0)
                hi = min(local + 3, tile.shape[0])
                sub = tile[lo:hi]
                # WDM layer m is CENTERED on m*layer_df (span (m +- 1/2)*df):
                # the y-extent runs from the bottom edge of layer lo to the
                # top edge of layer hi-1, i.e. offset -1/2 layer relative to
                # the raw indices. (Without the -0.5 every row displayed a
                # half-layer too high and sources looked misaligned.)
                im = ax.imshow(
                    sub, aspect="auto", origin="lower",
                    extent=[0, sub.shape[1],
                            (ind_min_f + lo - 0.5) * layer_df * 1e3,
                            (ind_min_f + hi - 0.5) * layer_df * 1e3],
                )
                ax.axhline(f0 * 1e3, color="r", ls="--", lw=1.2,
                           label=f"f0 = {f0 * 1e3:.4f} mHz")
                # RJ forbidden proposals carry a -1e300 sentinel, not a
                # likelihood -- label them instead of printing the sentinel.
                ll_txt = ("forbidden proposal" if ll_val < -1e290
                          else f"$\\Delta$logL = {ll_val:.3e}")
                ax.set_title(f"T{temp}  {ll_txt}", fontsize=11)
                ax.set_xlabel("WDM time pixel (X)", fontsize=10)
                if panel % ncols == 0:
                    ax.set_ylabel("frequency [mHz]", fontsize=10)
                ax.tick_params(labelsize=9)
                ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
                cbar = fig.colorbar(im, ax=ax)
                cbar.ax.tick_params(labelsize=8)

            fig.suptitle(
                f"GB {stage} proposal — |WDM residual| around the source | "
                f"band {sel_b} | walker {sel_w} | repeat {move_i} | "
                f"all temperatures",
                fontsize=13,
            )
            _os.makedirs(self.debug_plot_dir, exist_ok=True)
            fname = _os.path.join(
                self.debug_plot_dir,
                f"gb_debug_{stage.replace('-', '')}_band{sel_b}_w{sel_w}"
                f"_move{move_i}_{self._dbg_plot_counter:04d}.png",
            )
            # bbox_inches="tight" guarantees the suptitle, axis labels, and
            # colorbar labels are all inside the saved figure.
            fig.savefig(fname, dpi=130, bbox_inches="tight")
            plt.close(fig)
            self._dbg_plot_counter += 1
            logger.info("[GB_DEBUG %s] saved band plot -> %s", self.name, fname)
        except Exception as e:
            logger.warning("[GB_DEBUG %s] band plot skipped: %r", self.name, e)

    # TODO check: keep/remove/document -- debug fence; returns at once unless GB_MULTIGPU_SYNC_DEBUG=1 (unset)
    def _debug_sync_all_devices(self, model):
        """GB_MULTIGPU_SYNC_DEBUG=1: fence EVERY run device.

        The unit-boundary/fill fences (below and in gbbands) cover the
        WRITE side; this covers the READ side — called immediately before
        each tracked-vs-true ll comparison in ``propose``. Discriminator
        for the shard-1 drift: the parent residual is WALKER-sharded while
        the buffer is BAND-sharded, so closes issue cross-device writes
        (commonly device-0 context -> shard-1 walkers' residuals). If
        ``likelihood()`` reads those rows before the writing device's
        stream flushes, exactly the shard-1 walkers drift and the state
        settles by the next start check — the observed signature. Drift
        gone under this knob = read-side race confirmed (and the knob is
        the interim mitigation); unchanged = the credit/accounting side.
        """
        if os.environ.get("GB_MULTIGPU_SYNC_DEBUG", "0") != "1":
            return
        if not self.backend.uses_cupy:
            return
        for _dev in (
            getattr(model.analysis_container_arr, "gpus", None) or []
        ):
            with self.xp.cuda.Device(int(_dev)):
                self.xp.cuda.runtime.deviceSynchronize()
        self.xp.cuda.runtime.deviceSynchronize()

    # ---- GB_INMODEL_TRACE ------------------------------------------------
    # Step-by-step trace of ONE source through its in-model repeats: every
    # term that enters the MH ratio, printed per repeat, plus an explicit
    # detailed-balance check. Aggregates cannot show what this shows -- a
    # healthy acceptance rate is consistent with a chain that is being
    # scored against the wrong surface, or one whose forward and reverse
    # proposal densities do not match.
    #
    # GB_INMODEL_TRACE=N traces the first N repeats of the loudest COLD row.
    # Cost when unset: one getattr.

    # TODO check: keep/remove/document -- debug trace; returns at once unless GB_INMODEL_TRACE>0 (launchers 0)
    def _inmodel_trace(self, rep, kind, curr, new, chol, factors, beta,
                       ll_ref, new_ll, delta_ll, curr_prior, new_logp,
                       lnpdiff, accept, t_i, w_i, b_i, keep_idx, buf):
        """Step-by-step MH trace of one source; never raises.

        A diagnostic must not be able to abort a run, so the whole body is
        guarded: any surprise in the shapes degrades to a one-line warning
        and the propose continues. (It previously assumed ndim == 9 and that
        ``beta`` matched ``curr`` row-for-row; neither holds universally,
        which crashed a live job.)
        """
        try:
            n_max = int(os.environ.get("GB_INMODEL_TRACE", "0"))
            if n_max <= 0 or rep >= n_max:
                return
            xp = self.xp

            def h(a):
                return None if a is None else np.atleast_1d(_to_numpy(a))

            C, NWc = h(curr), h(new)
            if C is None or C.ndim != 2 or C.shape[0] == 0:
                return
            nrow, ndim = C.shape
            NWc = NWc.reshape(nrow, -1) if NWc is not None else C

            def row(a, i):
                """Scalar of array ``a`` at row ``i``; NaN when unavailable."""
                v = h(a)
                if v is None:
                    return float("nan")
                v = v.ravel()
                return float(v[i]) if i < v.size else float("nan")

            bt = h(beta)
            bt = (np.ones(nrow) if bt is None
                  else np.resize(bt.ravel(), nrow))       # length-safe
            cold = bt >= 1.0
            if not cold.any():
                return
            hh = getattr(buf, "h_h_out", None)
            r = int(np.flatnonzero(cold)[0])
            if hh is not None and keep_idx is not None:
                ki = h(keep_idx).ravel().astype(int)
                hv = h(np.real(_to_numpy(hh))).ravel()
                m = min(ki.size, hv.size)
                if m:
                    _h = np.zeros(nrow)
                    sel = ki[:m][ki[:m] < nrow]
                    _h[sel] = hv[:len(sel)]
                    r = int(np.argmax(np.where(cold, _h, -np.inf)))
            r = int(np.clip(r, 0, nrow - 1))

            c, nw_ = C[r], NWc[r]
            NM = ["dist", "f0[mHz]", "Mc", "phi0", "cos_i", "psi", "alpha",
                  "sin_d", "fdotr"][:ndim]
            fc = self._f0_col if self._f0_col is not None else 1
            df0 = ((nw_[fc] - c[fc]) * 1e-3 / self.df
                   if fc < ndim else float("nan"))

            # DETAILED BALANCE (infomat): y = x + jump_factor * L @ z with L
            # FIXED for the block, so q(x->y) == q(y->x) and factors MUST be
            # 0. Verified numerically, not asserted.
            db, sig = "n/a (stretch: factor is eryn's z-draw)", None
            L3 = h(chol)
            if L3 is not None and L3.ndim == 3 and r < L3.shape[0]:
                L = L3[r]
                sc = np.asarray(_to_numpy(self._proposal_param_scales)).ravel()
                sc = np.resize(sc, ndim)
                sig = self.jump_factor * np.sqrt(np.abs(np.diag(L @ L.T))) * sc
                if kind == "infomat":
                    try:
                        d = (nw_ - c) / max(self.jump_factor, 1e-300) / sc
                        zf = np.linalg.solve(L, d)
                        lq = -0.5 * float(zf @ zf)
                        db = (f"log q(x->y)=log q(y->x)={lq:+.6e} "
                              f"ratio=0 by symmetry; factors="
                              f"{row(factors, r):+.3e} (MUST be 0)")
                    except Exception as _e:
                        db = f"chol solve failed: {_e!r}"

            # DETAILED BALANCE (obs_basis): the step is symmetric in the
            # INTERNAL basis, so ``factors`` is exactly the log-Jacobian
            # ``ln|dy/dz|_new - ln|dy/dz|_old``. That is the one term in
            # this path that can be wrong, and a wrong one produces a skew
            # that reads as an astrophysical result rather than as a bug.
            # So recompute it here from the raw columns, INDEPENDENTLY of
            # the code that produced it -- a live in-production check.
            if kind == "obs_basis":
                try:
                    dc, mcc = self._dist_col, self._mc_col
                    lj = float(
                        np.log(nw_[dc])
                        - np.log(fdot_gr(nw_[fc] * 1e-3, nw_[mcc]))
                        - np.log(c[dc])
                        + np.log(fdot_gr(c[fc] * 1e-3, c[mcc])))
                    got = row(factors, r)
                    ok = (np.isfinite(lj) and np.isfinite(got)
                          and abs(got - lj) <= 1e-8 * max(1.0, abs(lj)))
                    db = (f"ln|dy/dz| recomputed={lj:+.9e} "
                          f"factors={got:+.9e} -> "
                          + ("match" if ok else "*** MISMATCH ***"))
                except Exception as _e:
                    db = f"obs_basis recompute failed: {_e!r}"

            logger.info(
                "[GB_INMODEL_TRACE %s] rep %d kind=%s (T%d,w%d,b%d) beta=%.4g"
                "\n    curr : %s\n    new  : %s\n    delta: %s"
                "\n    df0 = %+.5f bins%s"
                "\n    ll_ref=%.6f new_ll=%.6f delta_ll=%+.6e"
                "\n    prior curr=%.4f new=%.4f  factors=%+.4e"
                "\n    lnpdiff=%+.6e -> %s\n    DB: %s",
                self.name, rep, kind, int(row(t_i, r)), int(row(w_i, r)),
                int(row(b_i, r)), float(bt[r]),
                " ".join(f"{n}={v:.6g}" for n, v in zip(NM, c)),
                " ".join(f"{n}={v:.6g}" for n, v in zip(NM, nw_)),
                " ".join(f"{n}={v:+.3g}" for n, v in zip(NM, nw_ - c)), df0,
                ("" if sig is None else
                 "   [proposal 1-sigma: "
                 + " ".join(f"{n}={v:.3g}" for n, v in zip(NM, sig))
                 + (f"; f0 sigma = {sig[fc]*1e-3/self.df:.4f} bins]"
                    if fc < ndim else "]")),
                row(ll_ref, r), row(new_ll, r), row(delta_ll, r),
                row(curr_prior, r), row(new_logp, r), row(factors, r),
                row(lnpdiff, r),
                "ACCEPT" if bool(row(accept, r)) else "reject", db)
        except Exception as exc:
            if not getattr(self, "_trace_warned", False):
                self._trace_warned = True
                logger.warning(
                    "[GB_INMODEL_TRACE %s] disabled after %r -- diagnostic "
                    "only, sampling is unaffected.", self.name, exc)

    # TODO check: keep/remove/document -- GB_JUMP_TRACE census only (unset in launchers)
    def _jump_trace_new(self, nt):
        """Fresh zeroed ``GB_JUMP_TRACE`` accumulators for ``nt`` rungs."""
        xp = self.xp
        z = lambda k: xp.zeros(k, dtype=xp.float64)
        return dict(nt=nt, n=z(nt), n_acc=z(nt), s_d=z(nt), s_d_acc=z(nt),
                    s_d2=z(nt), snr_n=z(self._JT_NSNR),
                    snr_acc=z(self._JT_NSNR), snr_d=z(self._JT_NSNR))

    # TODO check: keep/remove/document -- returns at once unless GB_JUMP_TRACE=1 (unset in launchers)
    def _jump_trace_accum(self, new, cur, accept, t_idx, keep_idx, h_h):
        """One repeat's (|df0|, accepted) into the census; device-only.

        Five bincounts keyed on the temperature rung, three on an SNR bin.
        No host sync here -- the pull happens once per propose in
        :meth:`_jump_trace_report`.
        """
        if os.environ.get("GB_JUMP_TRACE", "0") != "1":
            return
        fc = self._f0_col
        if fc is None or new.shape[0] == 0:
            return          # cupy.bincount raises on zero-size input
        xp = self.xp
        ti = xp.asarray(t_idx).astype(xp.int32)
        nt = int(getattr(self, "ntemps", 0)) or (int(ti.max()) + 1)
        if self._jt is None or self._jt["nt"] != nt:
            self._jt = self._jump_trace_new(nt)
        S = self._jt
        d = xp.abs(new[:, fc] - cur[:, fc]) * 1e-3 / self.df       # bins
        ac = accept.astype(d.dtype)
        S["n"] += xp.bincount(ti, minlength=nt).astype(d.dtype)
        S["n_acc"] += xp.bincount(ti, weights=ac, minlength=nt)
        S["s_d"] += xp.bincount(ti, weights=d, minlength=nt)
        S["s_d_acc"] += xp.bincount(ti, weights=d * ac, minlength=nt)
        S["s_d2"] += xp.bincount(ti, weights=d * d, minlength=nt)
        # Per-source SNR split: the loud end is exactly where production
        # freezes (within-walker scatter 0.0000 bins at SNR > 40), so an
        # aggregate rate would hide the thing this probe exists to see.
        if h_h is None or keep_idx is None or int(keep_idx.shape[0]) == 0:
            return
        snr = xp.sqrt(xp.clip(xp.asarray(h_h).real, 0.0, None)).ravel()
        dk, ak = d[keep_idx], ac[keep_idx]
        k = min(int(snr.shape[0]), int(dk.shape[0]))
        if k == 0:
            return
        b = xp.clip((snr[:k] / self._JT_SNR_W).astype(xp.int32),
                    0, self._JT_NSNR - 1)
        S["snr_n"] += xp.bincount(b, minlength=self._JT_NSNR).astype(d.dtype)
        S["snr_acc"] += xp.bincount(b, weights=ak[:k], minlength=self._JT_NSNR)
        S["snr_d"] += xp.bincount(b, weights=dk[:k], minlength=self._JT_NSNR)

    # TODO check: keep/remove/document -- GB_JUMP_TRACE report; no-op when the census is empty (knob unset)
    def _jump_trace_report(self):
        """Pull the census to host, log it, and clear. Once per propose."""
        S = self._jt
        if S is None:
            return
        self._jt = None
        n = _to_numpy(S["n"])
        if n.sum() <= 0:
            return
        na, sd = _to_numpy(S["n_acc"]), _to_numpy(S["s_d"])
        sda, sd2 = _to_numpy(S["s_d_acc"]), _to_numpy(S["s_d2"])
        den = np.maximum(n, 1.0)
        acc, mean_d = na / den, sd / den
        rms_d = np.sqrt(sd2 / den)
        mean_da = sda / np.maximum(na, 1.0)
        gate = float(self.sighet_trust_dphase) / (2.0 * np.pi)
        logger.info(
            "[GB_JUMP %s] in-model |df0| in FOURIER BINS (trust gate %.4f, "
            "jump_factor %.3g) -- rung: n acc mean rms mean_accepted | %s",
            self.name, gate, self.jump_factor,
            "; ".join(f"T{i}: {int(n[i])} {acc[i]:.3f} {mean_d[i]:.4f} "
                      f"{rms_d[i]:.4f} {mean_da[i]:.4f}"
                      for i in np.nonzero(n > 0)[0]))
        sn, sa = _to_numpy(S["snr_n"]), _to_numpy(S["snr_acc"])
        sdd = _to_numpy(S["snr_d"])
        if (sn > 0).any():
            logger.info(
                "[GB_JUMP %s] by source SNR -- %s", self.name,
                "; ".join(
                    f"{int(i * self._JT_SNR_W)}-"
                    f"{int((i + 1) * self._JT_SNR_W)}: n {int(sn[i])} "
                    f"acc {sa[i] / max(sn[i], 1.0):.3f} "
                    f"mean|df0| {sdd[i] / max(sn[i], 1.0):.4f} "
                    f"(Fisher {0.551 / ((i + 0.5) * self._JT_SNR_W):.4f})"
                    for i in np.nonzero(sn > 0)[0]))

    # TODO check: keep/remove/document -- diagnostic; returns at once unless GB_ORTHO_CHECK=1 (launchers 0)
    def _run_ortho_premise_check(self, model, band_sorter, units, remainder):
        """[GB_ORTHO] orthogonality premise check (default OFF).

        PHYSICS RULING (user, verified premise): FD inner product ~0
        implies WDM inner product ~0, EVEN within one wavelet layer, so
        the concurrency constraint for GB sub-bands is ORTHOGONALITY
        (frequency separation), not disjoint wavelet-pixel support. Two
        sources with ``|df| * Tobs >> 1`` have ``<h_i|h_j> ~ 0`` and, by
        bilinearity, additive likelihood deltas -- which is what lets
        same-unit cells run concurrently. Boundary pairs (sources near a
        shared sub-band edge, small ``df``) are the one place the premise
        weakens, so this check MEASURES them: at unit close it samples the
        unit's closest-frequency cross-band cold-chain pairs
        (:func:`_ortho_boundary_pairs`) and evaluates each pair's
        normalized overlap ``|<h_i|h_j>| / sqrt(<h_i|h_i> <h_j|h_j>)``
        through the INSTALLED swap-likelihood kernels
        (``BandLikelihoodEngine.get_swap_ll`` -> ``hh_cross`` /
        ``hh_add`` / ``hh_remove``; the same inner products production
        scoring uses -- never hand-rolled).

        Knobs: ``GB_ORTHO_CHECK=1`` enables; ``GB_ORTHO_TOL`` (default
        1e-3) is the WARN threshold on the max overlap;
        ``GB_ORTHO_MAX_PAIRS`` (default 8) caps the pairs per unit.
        Diagnostic only -- never mutates state, and any internal failure
        logs a warning instead of breaking the sampler.
        """
        if os.environ.get("GB_ORTHO_CHECK", "0") != "1":
            return
        try:
            alive = _to_numpy(band_sorter.inds).astype(bool)
            t_i = _to_numpy(band_sorter.temp_inds)
            w_i = _to_numpy(band_sorter.walker_inds)
            b_i = _to_numpy(band_sorter.band_inds)
            # ONE coords_in evaluation. It is a PROPERTY that runs
            # ``both_transforms`` over EVERY source (with per-leaf fills on
            # the VGB branch), and this method used to touch it three times
            # -- three full transforms of the whole sorter per unit close,
            # for a diagnostic. Hoisting also narrows the surface: if the
            # transform is what raises, it now raises in one identifiable
            # place instead of three.
            coords_in = band_sorter.coords_in
            f0 = _to_numpy(coords_in[:, 1])              # physical f0 (Hz)
            max_pairs = int(os.environ.get("GB_ORTHO_MAX_PAIRS", "8"))
            i_idx, j_idx = _ortho_boundary_pairs(
                f0, w_i, b_i, alive & (t_i == 0), units, remainder,
                max_pairs=max_pairs,
            )
            if i_idx.size == 0:
                logger.info(
                    "[GB_ORTHO %s] unit (bands %% %d == %s): no cold-chain "
                    "cross-band boundary pairs to check.",
                    self.name, units, _unit_class_label(remainder),
                )
                return
            xp = self.xp
            rows_i = xp.asarray(i_idx)
            rows_j = xp.asarray(j_idx)
            params_i = coords_in[rows_i]
            params_j = coords_in[rows_j]
            data_index = xp.asarray(w_i[i_idx]).astype(xp.int32)
            N_vals = xp.maximum(
                band_sorter.N_vals[rows_i], band_sorter.N_vals[rows_j]
            )
            res = self._likelihood_engine.get_swap_ll(
                model.analysis_container_arr,
                params_j,
                params_i,
                data_index=data_index,
                noise_index=data_index,
                N_vals=N_vals,
                phase_maximize=False,
                waveform_kwargs=self.waveform_kwargs,
            )
            hh_i = np.abs(_to_numpy(res.hh_add))
            hh_j = np.abs(_to_numpy(res.hh_remove))
            hh_x = np.abs(_to_numpy(res.hh_cross))
            norm = np.sqrt(np.maximum(hh_i * hh_j, 1e-300))
            overlap = hh_x / norm
            k = int(overlap.argmax())
            df_pairs = f0[j_idx] - f0[i_idx]
            tol = float(os.environ.get("GB_ORTHO_TOL", "1e-3"))
            logger.info(
                "[GB_ORTHO %s] unit (bands %% %d == %s): %d boundary pairs; "
                "normalized overlap |<h_i|h_j>|/sqrt(<h_i|h_i><h_j|h_j>) "
                "mean %.3e max %.3e (walker %d, bands %d/%d, df %.3e Hz).",
                self.name, units, _unit_class_label(remainder), int(overlap.size),
                float(overlap.mean()), float(overlap[k]),
                int(w_i[i_idx[k]]), int(b_i[i_idx[k]]), int(b_i[j_idx[k]]),
                float(df_pairs[k]),
            )
            if float(overlap[k]) > tol:
                logger.warning(
                    "[GB_ORTHO %s] max boundary-pair overlap %.3e exceeds "
                    "GB_ORTHO_TOL=%.1e (walker %d, bands %d/%d, df %.3e "
                    "Hz): the orthogonality premise is weak for this pair "
                    "-- consider a larger GB_BAND_UNIT_STRIDE or wider "
                    "minimum bands.",
                    self.name, float(overlap[k]), tol,
                    int(w_i[i_idx[k]]), int(b_i[i_idx[k]]),
                    int(b_i[j_idx[k]]), float(df_pairs[k]),
                )
        except Exception as exc:  # diagnostic only: never break the sampler
            # WITH A TRACEBACK, ONCE. This handler is correct to swallow --
            # a diagnostic must never break the sampler -- but the version
            # that logged only ``repr(exc)`` cost an entire production run:
            # the v7 log carried 3,350 identical
            # "TypeError('Implicit conversion to a NumPy array...')" lines
            # and never said WHICH line raised, so the check produced zero
            # orthogonality data for the whole campaign and nobody could
            # tell why. One traceback would have made it a five-minute fix.
            # First failure per move gets exc_info; the rest stay one-liners
            # so 3,350 tracebacks do not become the next problem.
            _first = not getattr(self, "_ortho_check_failed", False)
            self._ortho_check_failed = True
            logger.warning(
                "[GB_ORTHO %s] premise check skipped: %r%s", self.name, exc,
                " (traceback below; further failures are logged without one)"
                if _first else "",
                exc_info=_first,
            )

    # TODO check: keep/remove/document -- sig-het accuracy diagnostic; returns at once unless GB_SIGHET_TIER_SCAN is set (launchers export "")
    def _sighet_tier_scan(self, buffer_obj, curr, slots, N_vals, l_i,
                          ll_ref, beta, tm, t_i=None, w_i=None):
        """Displacement-resolved sig-het accuracy, in the SAMPLING-RELEVANT lens.

        ``GB_SIGHET_TIER_SCAN`` = comma-separated carrier-phase displacements
        in rad (e.g. ``0.5,1,2,4,8,16``). Off by default.

        **Why this exists, and why the anchor check and the ll AUDIT cannot
        replace it.** Both of those report ``|ll_sighet - ll_exact|`` -- an
        ABSOLUTE error. The sampler never sees an absolute likelihood:

            delta_ll = new_ll - ll_ref        # BOTH sig-het, same reference
            lnpdiff  = beta * delta_ll + (new_logp - curr_prior) + factors

        so a sig-het error that is constant over the candidate neighbourhood
        cancels EXACTLY in every acceptance ratio, and again in
        ``ll_change_log += delta_ll`` (a sum of differences). What survives is
        only how the error VARIES with displacement:

            eps_delta = [sighet(cand) - sighet(anchor)]
                      - [exact(cand)  - exact(anchor)]

        That is the delta-vs-delta quantity the tiered-accuracy spec calls
        for, and neither existing diagnostic measures it -- a large anchor or
        AUDIT number may be entirely harmless offset, and they cannot tell
        the difference.

        **Why the displacements must be DELIBERATE.** The trust gate confines
        the chain inside its own radius, so the chain's own history can never
        say whether a wider radius would be safe -- the evidence is exactly
        what the gate prevents from existing. This scan steps past the gate
        on purpose, scores each displacement both ways, and reports
        ``eps_delta`` against the true lnL drop ``T = |exact(cand) -
        exact(anchor)|``. The spec's allowance is ``max(0.1, T/100)``, so the
        gate belongs at the largest displacement that still passes.

        Cost: one batched sig-het call per tier (cheap, reference live) plus
        one exact call per tier inside a single clear/rebuild of the
        reference -- the same toggle the anchor check already performs.
        """
        raw = os.environ.get("GB_SIGHET_TIER_SCAN", "").strip()
        if not raw or self._f0_col is None:
            return
        try:
            tiers = [float(x) for x in raw.split(",") if x.strip()]
        except ValueError:
            logger.warning("%s: GB_SIGHET_TIER_SCAN=%r is not a "
                           "comma-separated list of radians; skipping.",
                           self.name, raw)
            return
        tobs = float(self._basis_settings.Tobs)
        n_src = int(curr.shape[0])
        # h_h_out currently holds the BLOCK's ll_ref evaluation; the scan's
        # own get_add_ll calls below overwrite it, so snapshot the per-source
        # reference SNR now for the worst-offender report.
        _hh0 = getattr(buffer_obj, "h_h_out", None)
        snr_ref = (cp.sqrt(cp.clip(cp.asarray(_hh0).real, 0.0, None))
                   if _hh0 is not None else None)
        # dphase = 2*pi*|df0|*Tobs, and f0 is sampled in mHz. Alternate the
        # sign per source so one batch per tier covers both directions.
        sgn = cp.where(cp.arange(n_src) % 2 == 0, 1.0, -1.0)
        cands = []
        for d in tiers:
            c = curr.copy()
            c[:, self._f0_col] += sgn * (1e3 * d / (2.0 * np.pi * tobs))
            cands.append(c)

        _dissect = os.environ.get("GB_SIGHET_DISSECT", "").strip()
        with _tspan(tm, "inmodel_tier_scan"):
            # DISSECT anchor pass (sig-het at curr, i.e. AT the expansion
            # point where r(t) = 1): scored FIRST so its d_h/h_h stash can be
            # snapshotted before the tier candidates overwrite it. Together
            # with the same snapshot after the exact ex0 call below, this
            # splits any anchor error into its data-side (d_h) and
            # template-side (h_h) parts -- the two live in different code
            # (A-moment fold vs B-moment fold / residual slab vs reference
            # build), so the split IS the attribution.
            _dh_het0 = _hh_het0 = _dh_ex0 = _hh_ex0 = _het0 = None
            if _dissect:
                _het0 = buffer_obj.get_add_ll(curr, slots, slots, N_vals,
                                              leaf_inds=l_i)
                _dh_het0 = cp.asarray(buffer_obj.d_h_out).real.copy()
                _hh_het0 = cp.asarray(buffer_obj.h_h_out).real.copy()
            het = [buffer_obj.get_add_ll(c, slots, slots, N_vals,
                                         leaf_inds=l_i) for c in cands]
            buffer_obj.clear_in_model_likelihood()
            ex0 = buffer_obj.get_add_ll(curr, slots, slots, N_vals,
                                        leaf_inds=l_i)
            if _dissect:
                _dh_ex0 = cp.asarray(buffer_obj.d_h_out).real.copy()
                _hh_ex0 = cp.asarray(buffer_obj.h_h_out).real.copy()
            exa = [buffer_obj.get_add_ll(c, slots, slots, N_vals,
                                         leaf_inds=l_i) for c in cands]
            buffer_obj.setup_in_model_likelihood(curr, slots, N_vals,
                                                 leaf_inds=l_i)
        if _dissect:
            try:
                self._sighet_dissect_dump(
                    _dissect, buffer_obj, curr, slots, l_i, tiers,
                    ll_ref, ex0, het, exa, _het0, _dh_het0, _hh_het0,
                    _dh_ex0, _hh_ex0, snr_ref, beta, t_i, w_i)
            except Exception as exc:  # diagnostics must never kill a block
                logger.warning("%s: [GB_DISSECT] dump failed: %r",
                               self.name, exc)
            if os.environ.get("GB_SIGHET_SWEEP", "").strip():
                self._sighet_sweep(
                    _dissect, buffer_obj, curr, slots, N_vals, l_i, tiers,
                    cands, ex0, exa, _het0, beta, t_i, w_i)

        cold = beta > 0.999
        n_c = int(cold.sum())
        if not n_c:
            return
        logger.info(
            "%s: [GB_TIER] sig-het delta-vs-delta accuracy, COLD chain "
            "(%d/%d sources, gate now %.3g rad):",
            self.name, n_c, n_src, self.sighet_trust_dphase)
        # PER-SOURCE, not per-block. Measured 2026-08-18: eps/T varies by an
        # ORDER OF MAGNITUDE between sources inside a single block (one block
        # ran ~0.006-0.013 while another in the SAME run and settings ran
        # ~0.09), so a block median describes no source in particular and
        # hides which ones are actually bad. Four knob A/Bs came back
        # unattributable partly because that per-source spread is wider than
        # the effect being chased.
        #
        # Two statistics changes follow from that:
        #   * report median/p90/max of the per-source RATIO eps_i/T_i, not
        #     median(eps)/median(T) -- a ratio of medians is not the median
        #     of ratios and the two differ exactly when the spread is wide;
        #   * apply the tiered spec PER SOURCE (allowed_i = max(0.1,
        #     T_i/100)) and report the PASS FRACTION, instead of failing a
        #     whole tier on its single worst source.
        cold_idx = cp.where(cold)[0]
        worst_ratio = cp.zeros(int(cold_idx.size))
        for d, hh, ee in zip(tiers, het, exa):
            eps = cp.abs((hh - ll_ref) - (ee - ex0))[cold]
            t_true = cp.abs(ee - ex0)[cold]
            ratio = eps / cp.maximum(t_true, 1e-300)
            worst_ratio = cp.maximum(worst_ratio, ratio)
            allowed_i = cp.maximum(0.1, t_true / 100.0)
            n_pass = int((eps <= allowed_i).sum())
            _r = _to_numpy(ratio)
            logger.info(
                "%s: [GB_TIER] dphase=%6.3f rad (%.4f bins): true T median "
                "%9.3g | eps_delta median %9.3g max %9.3g | eps/T med %7.3g "
                "p90 %7.3g max %7.3g | spec pass %d/%d",
                self.name, d, d / (2.0 * np.pi), float(cp.median(t_true)),
                float(cp.median(eps)), float(eps.max()),
                float(np.median(_r)), float(np.percentile(_r, 90)),
                float(_r.max()), n_pass, n_c)

        # Name the worst sources so the bad tail can be CHARACTERISED rather
        # than averaged over -- if eps/T tracks SNR, or sky position, or a
        # deep null in the reference envelope, that is visible here and
        # nowhere else. snr_ref comes from the block's ll_ref evaluation,
        # captured before this scan's own get_add_ll calls overwrote h_h_out.
        try:
            order = _to_numpy(cp.argsort(worst_ratio))[::-1][:3]
            wr = _to_numpy(worst_ratio)
            ci = _to_numpy(cold_idx)
            for rank, j in enumerate(order):
                src = int(ci[int(j)])
                f0 = float(_to_numpy(self.transform_fn.both_transforms(
                    curr[src:src + 1], xp=cp,
                    leaf_inds=(l_i[src:src + 1] if self._per_leaf_fill
                               else None))[0, 1]))
                logger.info(
                    "%s: [GB_TIER] worst #%d: eps/T max %.3g over the ladder "
                    "| f0=%.6e Hz snr_ref=%s temp=%s walker=%s",
                    self.name, rank + 1, float(wr[int(j)]), f0,
                    ("%.1f" % float(snr_ref[src])) if snr_ref is not None
                    else "n/a",
                    "?" if t_i is None else int(_to_numpy(t_i[src])),
                    "?" if w_i is None else int(_to_numpy(w_i[src])))
        except Exception as exc:  # diagnostics must never kill a block
            logger.debug("%s: [GB_TIER] worst-source report skipped: %r",
                         self.name, exc)

    # TODO check: keep/remove/document -- only via _sighet_tier_scan with GB_SIGHET_DISSECT set (launchers export "")
    def _sighet_dissect_dump(self, out_dir, buffer_obj, curr, slots, l_i,
                             tiers, ll_ref, ex0, het, exa, het0,
                             dh_het0, hh_het0, dh_ex0, hh_ex0,
                             snr_ref, beta, t_i, w_i):
        """``GB_SIGHET_DISSECT=<dir>``: per-source sig-het dissection dump.

        One npz per in-model block, written at BLOCK START on the frozen
        residual -- the state where sig-het at the anchor should equal exact
        almost identically (r(t) = 1; no displacement, resolution or drift
        involved). Everything here rides the production tier scan: same
        engine, same buffer, same residual, same reference build the chain
        itself uses. Requires ``GB_SIGHET_TIER_SCAN`` to be set (the scan is
        the host).

        WHY (2026-08-19): the v4 anchor checks found ll_het ~ -8e3 against
        ll_exact ~ +3e2 at the expansion point itself, recurring at the SAME
        frequencies (1.9727 / 2.9603 / 1.3181 mHz) across blocks, temps and
        walkers -- corrupted references for specific sources, not random
        accuracy noise. The aggregate log lines cannot attribute that; this
        dump can, three ways:

        * ``dh_het0/hh_het0`` vs ``dh_ex0/hh_ex0`` -- the SAME anchor scored
          through both engines, split into the data-side (d_h) and
          template-side (h_h) inner products. h_h wrong => the reference /
          B-moment build; d_h wrong => the residual slab or A-moment fold;
          both right but ll wrong => the composition (phase max, kept mask).
        * ``null_depth`` / ``frac_masked`` from the engine's own c0 stash --
          tests the deep-null-fit-tail hypothesis directly.
        * full per-source identity (f0, band, temp, walker, slot, leaf) --
          so the bad population can be characterised, not averaged over.

        Analyzer: ``scripts/gb_chunked_het/gb_sighet_dissect_report.py``.
        ``GB_SIGHET_DISSECT_MAX`` (default 32) caps the number of dumps.
        """
        n_max = int(os.environ.get("GB_SIGHET_DISSECT_MAX", "32"))
        k = getattr(self, "_dissect_count", 0)
        if k >= n_max:
            return
        self._dissect_count = k + 1
        os.makedirs(out_dir, exist_ok=True)

        n_src = int(curr.shape[0])
        # Physical f0 for identity (Hz). Column 1 of the physical basis.
        phys = self.transform_fn.both_transforms(
            curr, xp=cp, leaf_inds=(l_i if self._per_leaf_fill else None))
        f0_hz = _to_numpy(phys[:, 1])
        band_i = np.searchsorted(
            _to_numpy(cp.asarray(self.band_edges)), f0_hz) - 1

        # ---- null statistics from the engine's own c0 stash --------------
        # c0_sparse_all is (n_ref, 3, Nf_active, N_sparse_t); the windowed
        # build leaves rows outside the carrier window identically zero, so
        # "supported" rows (row_max > 0) are the reference's actual extent.
        # null_depth = min/max supported row power; frac_masked = fraction
        # of supported-row pixels under the v4/v5 row floor (1e-12 * row
        # max) -- the scorer's own mask, see _c0_row_mask_bits.
        null_depth = np.full(n_src, np.nan)
        frac_masked = np.full(n_src, np.nan)
        n_rows_sup = np.full(n_src, -1, dtype=int)
        slots_h = np.asarray(_to_numpy(slots), dtype=int)
        for comp in self._dissect_comps(buffer_obj):
            try:
                s2r = getattr(comp, "_slot_to_ref", None)
                c0 = getattr(comp, "c0_sparse_all", None)
                if s2r is None or c0 is None:
                    continue
                s2r = np.asarray(s2r)
                ok = (slots_h < len(s2r))
                ridx = np.where(ok, s2r[np.clip(slots_h, 0, len(s2r) - 1)],
                                -1)
                sel = np.where(ridx >= 0)[0]
                if not sel.size:
                    continue
                xp_ = comp.xp
                c0d = xp_.asarray(c0)[xp_.asarray(ridx[sel])]
                mag = xp_.abs(c0d)                        # (m, 3, Nf, Nt)
                row_max = mag.max(axis=-1)                # (m, 3, Nf)
                sup = row_max > 0.0
                big = row_max.reshape(len(sel), -1).max(axis=-1)
                small = xp_.where(sup, row_max, xp_.inf).reshape(
                    len(sel), -1).min(axis=-1)
                nd = _to_numpy(small / xp_.maximum(big, 1e-300))
                masked = (mag <= 1e-12 * row_max[..., None]) & sup[..., None]
                fm = _to_numpy(
                    masked.reshape(len(sel), -1).sum(axis=-1)
                    / xp_.maximum(
                        (sup.reshape(len(sel), -1).sum(axis=-1)
                         * mag.shape[-1]), 1))
                ns = _to_numpy(sup.reshape(len(sel), -1).sum(axis=-1))
                null_depth[sel] = nd
                frac_masked[sel] = fm
                n_rows_sup[sel] = ns
            except Exception as exc:
                logger.debug("%s: [GB_DISSECT] c0 stats skipped on one "
                             "shard: %r", self.name, exc)

        # ---- resolved engine config, for cross-run attribution -----------
        cfg = ""
        for comp in self._dissect_comps(buffer_obj):
            g = getattr(comp, "_g", None)
            if isinstance(g, dict) and g:
                cfg = " ".join(f"{kk}={g[kk]}" for kk in sorted(g)
                               if np.isscalar(g.get(kk)))
                break

        # RAW OFFENDER CAPTURE (GB_SIGHET_DISSECT_RAW=1): the top-3 anchor
        # offenders' ACTUAL inputs -- data slab, invC slab, reference params,
        # slab origin -- so the discrepancy can be REPLAYED locally through
        # the in-vitro probe Holder. Added 2026-08-19 after reconstruction
        # was exhausted: every probe (CPU+CUDA, synthetic+real-mojito,
        # slab/pair/batch, CSD/t-mod/edge-boost invC) scores exact, while
        # production still measures the low-f inflation, and its taper-count
        # sensitivity localizes the spurious power to the TIME EDGES. The
        # production slab/invC content is the one thing not reproduced.
        raw = {}
        if os.environ.get("GB_SIGHET_DISSECT_RAW", "0") == "1":
            try:
                _eps = cp.abs((het0 if het0 is not None else ll_ref) - ex0)
                top = _to_numpy(cp.argsort(_eps))[::-1][:3].astype(int)
                for comp in self._dissect_comps(buffer_obj):
                    g = getattr(comp, "_g", None) or {}
                    _sn = getattr(buffer_obj, "band_slab_Nf", None)
                    if _sn is None or not g:
                        break
                    Wd = int(_sn)
                    Ta = int(g["Nt_active"])
                    dat = cp.asarray(
                        buffer_obj.linear_data_arr[0]).reshape(
                        -1, 3, Wd, Ta)
                    # Shared-psd mirror: linear_psd_arr[0] is the parent's
                    # per-walker plane there -- read the slots through the
                    # buffer's gatherer instead of a per-slot reshape.
                    ivc = (None if getattr(buffer_obj, "_psd_shared_mirror", False)
                           else cp.asarray(
                               buffer_obj.linear_psd_arr[0]).reshape(
                               -1, 3, 3, Wd, Ta))
                    sl = _to_numpy(slots).astype(int)
                    phys_top = _to_numpy(self.transform_fn.both_transforms(
                        curr[cp.asarray(top)], xp=cp,
                        leaf_inds=(l_i[cp.asarray(top)]
                                   if self._per_leaf_fill else None)))
                    _slo = getattr(buffer_obj, "slab_min_f", None)
                    raw = dict(
                        raw_idx=top,
                        raw_params_phys=phys_top,
                        raw_slab_data=_to_numpy(dat[sl[top]]),
                        raw_slab_invc=(_to_numpy(ivc[sl[top]]) if ivc is not None
                                       else _to_numpy(buffer_obj.psd_buffer[
                                           cp.asarray(sl[top])])),
                        raw_slab_min_f=(_to_numpy(cp.asarray(_slo))[sl[top]]
                                        if _slo is not None else
                                        np.full(len(top), -1)),
                    )
                    break
            except Exception as exc:
                logger.debug("%s: [GB_DISSECT] raw capture skipped: %r",
                             self.name, exc)

        path = os.path.join(
            out_dir, f"dissect_{self.name}_{k:04d}.npz")
        np.savez_compressed(
            path,
            tiers=np.asarray(tiers, dtype=float),
            config=np.array(cfg),
            move=np.array(self.name),
            f0_hz=f0_hz, band=band_i, slots=slots_h,
            beta=_to_numpy(beta),
            temp=(_to_numpy(t_i) if t_i is not None
                  else np.full(n_src, -1)),
            walker=(_to_numpy(w_i) if w_i is not None
                    else np.full(n_src, -1)),
            snr_ref=(_to_numpy(snr_ref) if snr_ref is not None
                     else np.full(n_src, np.nan)),
            ll_ref=_to_numpy(ll_ref), ex0=_to_numpy(ex0),
            het0=(_to_numpy(het0) if het0 is not None
                  else np.full(n_src, np.nan)),
            dh_het0=(_to_numpy(dh_het0) if dh_het0 is not None
                     else np.full(n_src, np.nan)),
            hh_het0=(_to_numpy(hh_het0) if hh_het0 is not None
                     else np.full(n_src, np.nan)),
            dh_ex0=(_to_numpy(dh_ex0) if dh_ex0 is not None
                    else np.full(n_src, np.nan)),
            hh_ex0=(_to_numpy(hh_ex0) if hh_ex0 is not None
                    else np.full(n_src, np.nan)),
            het=np.stack([_to_numpy(h) for h in het]),
            exa=np.stack([_to_numpy(e) for e in exa]),
            null_depth=null_depth, frac_masked=frac_masked,
            n_rows_sup=n_rows_sup,
            **raw,
        )
        logger.info("%s: [GB_DISSECT] wrote %s (%d sources, %d tiers)",
                    self.name, path, n_src, len(tiers))

    # TODO check: keep/remove/document -- only via _sighet_tier_scan with GB_SIGHET_SWEEP + GB_SIGHET_DISSECT set (launchers export "")
    def _sighet_sweep(self, out_dir, buffer_obj, curr, slots, N_vals, l_i,
                      tiers, cands, ex0, exa, het0_base, beta, t_i, w_i):
        """In-run engine sweep on ONE frozen block (``GB_SIGHET_SWEEP``).

        The direct answer to "sweep the settings inside the real
        infrastructure": for each configuration arm, a fresh sig-het engine
        is built around the SAME underlying chunked comp the production
        engine wraps (``comp.chunked``), installed on the buffer through the
        buffer's own ``rebuild_likelihood_engine`` (the production wiring),
        anchored on the SAME frozen residual with the SAME reference
        parameters, and scored at the anchor plus every tier displacement.
        The exact side is shared across arms (it has no sig-het config), so
        every arm differs by ONE thing only: the engine configuration.
        This is what the five unattributable knob A/Bs never had.

        ``GB_SIGHET_SWEEP`` = semicolon-separated arms of comma ``k=v``
        overrides on the PRODUCTION config (read from the live engine's
        resolved ``_g``), e.g.::

            GB_SIGHET_SWEEP="nt_layer=270;v3_n_nodes=32;v3_n_nodes=128;v5=0;v4_knots=64;m_half=4"

        Keys (aliases in ``_SWEEP_KEYS``): nt_layer, v3_n_nodes, v4_knots,
        v4_band, v5, m_half, n_sparse_fd, n_cp_build, max_r. An empty arm
        ("base") re-scores the production config as a self-consistency
        control; it is always prepended.

        Cost/OOM control: the sweep runs on a SUBSET of the block --
        ``GB_SIGHET_SWEEP_MAX_SRC`` (default 512) sources, chosen as the
        worst anchor offenders (|het0-ex0| desc) plus a random fill, so the
        bad population is guaranteed in-sample and a big-``N_sparse_t`` arm
        (nt_layer=270: ~3.4 MB/source/config at 3 mo) cannot OOM the way the
        full-block stash did. Each arm's comp is freed before the next.
        ``GB_SIGHET_SWEEP_BLOCKS`` (default 2) caps how many blocks sweep.
        Requires GB_SIGHET_DISSECT (the output dir) + GB_SIGHET_TIER_SCAN.
        """
        n_blk = int(os.environ.get("GB_SIGHET_SWEEP_BLOCKS", "2"))
        kblk = getattr(self, "_sweep_count", 0)
        if kblk >= n_blk:
            return
        self._sweep_count = kblk + 1

        # ---- parse arms ---------------------------------------------------
        # Two override namespaces per arm:
        #   plain keys -> for_band_engine (the sig-het CANDIDATE side);
        #   c_<Name>   -> the CHUNKED-HET DELEGATE's ctor kwarg <Name>
        #                 (e.g. c_N_sparse=512, c_Nt_sub=512, c_N_cp_sig=96).
        # The chunked delegate is what make_reference and the whole
        # reference build run through -- the 2026-08-19 dissect showed the
        # anchor corruption is h_h-dominated (template side) and IDENTICAL
        # across every candidate-side arm, so THESE are the arms that can
        # move it. The delegate is rebuilt from its own recorded
        # args/kwargs, the same way the multi-device replica path does.
        arms = [("base", {}, {})]
        for arm in os.environ["GB_SIGHET_SWEEP"].split(";"):
            arm = arm.strip()
            if not arm:
                continue
            kw, ckw = {}, {}
            try:
                for tok in arm.split(","):
                    k, v = tok.split("=")
                    k = k.strip()
                    if k.lower().startswith("c_"):
                        ckw[k[2:]] = int(v)
                    else:
                        kk = self._SWEEP_KEYS[k.lower()]
                        kw[kk] = (float(v) if kk == "max_r" else int(v))
            except Exception:
                logger.warning("%s: [GB_SWEEP] bad arm %r skipped (keys: "
                               "%s, or c_<ChunkedCtorKwarg>)", self.name,
                               arm, sorted(set(self._SWEEP_KEYS)))
                continue
            arms.append((arm, kw, ckw))
        if len(arms) < 2:
            return

        # ---- the production comp + its resolved base config ---------------
        comp0 = next(self._dissect_comps(buffer_obj), None)
        chunked = getattr(comp0, "chunked", None)
        g0 = dict(getattr(comp0, "_g", {}) or {})
        if comp0 is None or chunked is None or not g0:
            logger.warning("%s: [GB_SWEEP] cannot reach the engine's chunked "
                           "comp / resolved config; sweep skipped.", self.name)
            return
        base_kw = dict(
            nt_layer=int(g0["nt_layer"]),
            n_sparse_fd=int(g0["n_sparse_fd"]),
            m_active_half_width=int(g0["m_half"]),
            max_r=float(g0["max_r"]),
            n_cp_build=int(g0["n_cp_build"]),
            v3_n_nodes=int(g0["v3_n_nodes"]),
            v4_knots=int(g0["v4_knots"]),
            v4_band=int(g0["v4_band"]),
            v5=int(g0["v5"]),
        )

        # ---- known-offender targeting (GB_SIGHET_SWEEP_F0) -----------------
        # Comma list of frequencies in Hz. When set, a block only SPENDS one
        # of its GB_SIGHET_SWEEP_BLOCKS budget if it actually CONTAINS a
        # source within GB_SIGHET_SWEEP_F0_TOL_HZ of a target -- the sweep
        # exists to interrogate the known corrupted-reference population
        # (band 10 @ 1.9727 mHz et al.), and blocks are per-unit, so the
        # first blocks to run may not cover those bands at all. Matched
        # sources are FORCED into the subset ahead of the worst-offender
        # ranking.
        n_src = int(curr.shape[0])
        f0_all = _to_numpy(self.transform_fn.both_transforms(
            curr, xp=cp,
            leaf_inds=(l_i if self._per_leaf_fill else None))[:, 1])
        t_idx = np.array([], dtype=int)
        targ = os.environ.get("GB_SIGHET_SWEEP_F0", "").strip()
        if targ:
            try:
                t_f0 = np.asarray(
                    [float(x) for x in targ.split(",") if x.strip()])
            except ValueError:
                logger.warning("%s: [GB_SWEEP] GB_SIGHET_SWEEP_F0=%r is not "
                               "a comma list of Hz; ignoring.",
                               self.name, targ)
                t_f0 = np.array([])
            if t_f0.size:
                tol = float(os.environ.get(
                    "GB_SIGHET_SWEEP_F0_TOL_HZ", "2e-6"))
                t_idx = np.where(np.abs(
                    f0_all[:, None] - t_f0[None, :]).min(axis=1) <= tol)[0]
                if not t_idx.size:
                    # Refund the block budget: wait for a block that holds a
                    # target instead of burning the sweep on bystanders.
                    self._sweep_count = kblk
                    logger.info("%s: [GB_SWEEP] no GB_SIGHET_SWEEP_F0 target "
                                "in this block; deferring.", self.name)
                    return
                logger.info("%s: [GB_SWEEP] %d target source(s) in block "
                            "(f0: %s)", self.name, t_idx.size,
                            np.array2string(f0_all[t_idx], precision=6,
                                            threshold=8))

        # ---- subset: forced targets + worst anchor offenders + random ------
        n_max = int(os.environ.get("GB_SIGHET_SWEEP_MAX_SRC", "512"))
        eps0 = cp.abs(het0_base - ex0) if het0_base is not None else None
        if n_src <= n_max:
            sub = np.arange(n_src)
        else:
            order = [t_idx]
            if eps0 is not None:
                order.append(_to_numpy(cp.argsort(eps0))[::-1])
            order.append(np.random.default_rng(0).permutation(n_src))
            ranked = np.concatenate(order)
            _seen = np.zeros(n_src, dtype=bool)
            sub = []
            for i in ranked:
                if not _seen[i]:
                    _seen[i] = True
                    sub.append(i)
                if len(sub) >= n_max:
                    break
            sub = np.sort(np.asarray(sub, dtype=int))
        sub_d = cp.asarray(sub)
        curr_s = curr[sub_d]
        slots_s = slots[sub_d]
        l_s = l_i[sub_d] if l_i is not None else None
        cands_s = [c[sub_d] for c in cands]

        gb_wdm_comp0 = buffer_obj.gb_wdm_comp
        results = []
        from gbgpu.gbsignalhetcomputations import GBSignalHetComputations

        # ---- MEMORY LIFECYCLE (root-caused from the 2026-08-19 OOM run) ----
        # Two leaks sank the first sweep at 91.5 GB allocated:
        # * _DEVICE_GB_COMP_REPLICAS (source_runtime) is a module-level cache
        #   "kept for the whole run" holding a STRONG ref to (comp, replica)
        #   per device -- so `del comp_a` freed nothing: every arm's comp AND
        #   its device-1 replica (each with a full reference stash) persisted.
        #   Snapshot the cache keys, purge everything the sweep added.
        # * free_all_blocks() only frees the CURRENT device's pool; the arm
        #   stashes live on every shard device. Free them all.
        try:
            from ...stock.erebor.source_runtime import (
                _DEVICE_GB_COMP_REPLICAS as _replica_cache)
        except Exception:
            _replica_cache = None
        _replica_keys0 = (set(_replica_cache) if _replica_cache is not None
                          else set())

        def _purge_and_free():
            if _replica_cache is not None:
                for k in list(_replica_cache):
                    if k not in _replica_keys0:
                        _replica_cache.pop(k, None)
            if cp is np:
                return
            try:
                ndev = cp.cuda.runtime.getDeviceCount()
            except Exception:
                return
            for d in range(ndev):
                try:
                    with cp.cuda.Device(d):
                        cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass

        try:
            # The block's live reference is about to be replaced per arm.
            buffer_obj.clear_in_model_likelihood()
            for name, kw, ckw in arms:
                akw = {**base_kw, **kw}
                t0 = time.perf_counter()
                comp_a = None
                chunked_a = None
                try:
                    ch = chunked
                    if ckw:
                        if not (hasattr(chunked, "args")
                                and hasattr(chunked, "kwargs")):
                            raise RuntimeError(
                                "chunked delegate does not record its ctor "
                                "args/kwargs; c_* arms unavailable")
                        ckw_full = dict(chunked.kwargs)
                        for k in ckw:
                            if k not in ckw_full:
                                raise RuntimeError(
                                    f"chunked ctor has no kwarg {k!r}; it "
                                    f"has {sorted(ckw_full)}")
                        ckw_full.update(ckw)
                        chunked_a = type(chunked)(*chunked.args, **ckw_full)
                        ch = chunked_a
                    comp_a = GBSignalHetComputations.for_band_engine(
                        ch, **akw)
                    buffer_obj.gb_wdm_comp = comp_a
                    buffer_obj.rebuild_likelihood_engine()
                    buffer_obj.setup_in_model_likelihood(
                        curr_s, slots_s, N_vals, leaf_inds=l_s)
                    h0 = _to_numpy(buffer_obj.get_add_ll(
                        curr_s, slots_s, slots_s, N_vals, leaf_inds=l_s))
                    dh0 = _to_numpy(cp.asarray(buffer_obj.d_h_out).real)
                    hh0 = _to_numpy(cp.asarray(buffer_obj.h_h_out).real)
                    ht = [_to_numpy(buffer_obj.get_add_ll(
                        c, slots_s, slots_s, N_vals, leaf_inds=l_s))
                        for c in cands_s]
                    results.append(dict(
                        arm=name, kw={**akw, **{f'c_{k}': v for k, v in ckw.items()}}, het0=h0, dh0=dh0, hh0=hh0,
                        het=np.stack(ht),
                        wall=time.perf_counter() - t0, error=""))
                    logger.info(
                        "%s: [GB_SWEEP] arm %r done in %.1fs "
                        "(anchor |dll| max=%.3e med=%.3e on %d sources)",
                        self.name, name, results[-1]["wall"],
                        float(np.abs(h0 - _to_numpy(ex0)[sub]).max()),
                        float(np.median(np.abs(h0 - _to_numpy(ex0)[sub]))),
                        sub.size)
                except Exception as exc:
                    logger.warning("%s: [GB_SWEEP] arm %r FAILED: %r",
                                   self.name, name, exc)
                    results.append(dict(arm=name, kw={**akw, **{f'c_{k}': v for k, v in ckw.items()}}, het0=None,
                                        dh0=None, hh0=None, het=None,
                                        wall=time.perf_counter() - t0,
                                        error=repr(exc)))
                finally:
                    # Drop the arm's stash even when the arm died mid-setup:
                    # a failed setup can leave a partial reference active on
                    # the arm engine, and that stash is the leak.
                    try:
                        buffer_obj.clear_in_model_likelihood()
                    except Exception:
                        pass
                    buffer_obj.gb_wdm_comp = gb_wdm_comp0
                    if comp_a is not None:
                        del comp_a
                    if chunked_a is not None:
                        del chunked_a
                    _purge_and_free()
        finally:
            # Whatever happened, hand the block back exactly as we found it:
            # production comp, production engine, full-block reference live.
            # Free everything the sweep touched FIRST -- the first sweep run
            # died HERE, restoring a 3386-source reference into a pool the
            # leaked arms had filled.
            buffer_obj.gb_wdm_comp = gb_wdm_comp0
            _purge_and_free()
            buffer_obj.rebuild_likelihood_engine()
            try:
                buffer_obj.setup_in_model_likelihood(curr, slots, N_vals,
                                                     leaf_inds=l_i)
            except Exception:
                # One retry after a hard purge: the restore must not be the
                # thing that kills a production block.
                _purge_and_free()
                buffer_obj.setup_in_model_likelihood(curr, slots, N_vals,
                                                     leaf_inds=l_i)

        # ---- dump ----------------------------------------------------------
        try:
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"sweep_{self.name}_{kblk:04d}.npz")
            payload = dict(
                tiers=np.asarray(tiers, float), sub=sub,
                ex0=_to_numpy(ex0)[sub],
                exa=np.stack([_to_numpy(e)[sub] for e in exa]),
                beta=_to_numpy(beta)[sub],
                temp=(_to_numpy(t_i)[sub] if t_i is not None
                      else np.full(sub.size, -1)),
                walker=(_to_numpy(w_i)[sub] if w_i is not None
                        else np.full(sub.size, -1)),
                arms=np.array([r["arm"] for r in results]),
                arm_kw=np.array([repr(r["kw"]) for r in results]),
                arm_wall=np.array([r["wall"] for r in results]),
                arm_error=np.array([r["error"] for r in results]),
            )
            f0s = self.transform_fn.both_transforms(
                curr_s, xp=cp,
                leaf_inds=(l_s if self._per_leaf_fill else None))[:, 1]
            payload["f0_hz"] = _to_numpy(f0s)
            nan1 = np.full(sub.size, np.nan)
            nanT = np.full((len(tiers), sub.size), np.nan)
            for i, r in enumerate(results):
                a = f"a{i:02d}"
                payload[f"{a}_het0"] = (r["het0"] if r["het0"] is not None
                                        else nan1)
                payload[f"{a}_dh0"] = (r["dh0"] if r["dh0"] is not None
                                       else nan1)
                payload[f"{a}_hh0"] = (r["hh0"] if r["hh0"] is not None
                                       else nan1)
                payload[f"{a}_het"] = (r["het"] if r["het"] is not None
                                       else nanT)
            np.savez_compressed(path, **payload)
            logger.info("%s: [GB_SWEEP] wrote %s (%d arms x %d sources)",
                        self.name, path, len(results), sub.size)
        except Exception as exc:
            logger.warning("%s: [GB_SWEEP] dump failed: %r", self.name, exc)

    # TODO check: keep/remove/document -- helper of the dissect / sweep diagnostics only (GB_SIGHET_DISSECT / GB_SIGHET_SWEEP unset)
    @staticmethod
    def _dissect_comps(buffer_obj):
        """Every reachable sig-het computation object behind a buffer.

        The engine may be a single ``make_band_likelihood_engine`` product
        (``.gb_comps``) or the multi-shard router wrapping one per device;
        probe the known container names defensively -- the dump degrades to
        NaN null stats rather than failing when the layout changes."""
        eng = getattr(buffer_obj, "_likelihood_engine", None)
        if eng is None:
            return
        seen = set()
        # _RoutedBandEngine holds the prototype in ``_engine`` and lazy
        # per-device replicas in ``_engine_by_device``; its __getattr__ also
        # delegates unknown names to the prototype, so probing ``eng``
        # itself covers the single-shard case.
        cands = [eng, getattr(eng, "_engine", None)]
        v = getattr(eng, "_engine_by_device", None)
        if isinstance(v, dict):
            cands += list(v.values())
        for e in cands:
            comp = getattr(e, "gb_comps", None) if e is not None else None
            if comp is not None and id(comp) not in seen:
                seen.add(id(comp))
                yield comp
