"""The recipe of a composed fit as text."""
from __future__ import annotations

from .moves import FixedIterationStop, GatedNoiseSearch, JointMaxLogLSearch
from .settings import _source_ids_from_env
from ...utils.env_register import read_env


# ---- THE RECIPE PRINTOUT (2026-10-07) ---------------------------------------
# ``--print-recipe`` / ``GF_PRINT_RECIPE=1``: compose the fit exactly as a run
# would (build_fit -- construction only: no data, no backend, no MPI) and print
# what it composed. ONE resolver, two consumers: the description is read off the
# built Recipe, so it cannot disagree with what the run would execute.

_SOURCE_MOVES = ("sobbh_pe", "mbh_pe", "emri_pe")


def _envv(knob, default="unset"):
    v = read_env(knob, None)
    return f"{knob}={v if v not in (None, '') else default}"


def _describe_move(m) -> str:
    label = m.name
    inner = "+".join(getattr(m, "inner_names", ()) or ())
    if isinstance(m, GatedNoiseSearch):
        label += f"  [galfor RATCHET gate over {inner}]"
    elif isinstance(m, JointMaxLogLSearch):
        checks = (m.num_checks if m.num_checks is not None
                  else int(read_env("NOISE_SEARCH_CHECKS")))
        cap = (m.iters_per_step if m.iters_per_step is not None
               else int(read_env("MAXLOGL_ITERS_PER_STEP")))
        tol = read_env("MAXLOGL_TOL", "5 (code default)")
        # the instance's OWN tolerance / ceiling when it carries one (the
        # source_search stage); otherwise the globals, worded as before
        own_tol = getattr(m, "tol", None)
        own_cap = getattr(m, "max_rounds", None)
        if getattr(m, "restart_each_propose", False):
            within = (f"{own_tol:g} nats" if own_tol is not None
                      else f"MAXLOGL_TOL={tol} nats")
            label += (f"  [{inner}: TO CONVERGENCE, afresh every cycle -- {checks} "
                      f"flat round(s) per walker within {within} "
                      f"({_envv('MAXLOGL_PER_WALKER', '1')}), ceiling {cap} rounds]")
        else:
            within = f"{own_tol:g} nats" if own_tol is not None else f"MAXLOGL_TOL={tol}"
            label += (f"  [{inner}: joint max-lnL plateau, {checks} flat round(s) "
                      f"within {within}, at most {cap} round(s) per propose"
                      + (f", ceiling {own_cap} rounds" if own_cap is not None else "")
                      + "]")
    ev = int(getattr(m, "every", 1) or 1)
    if ev != 1:
        label += f"  (every {ev} iterations)"
    return label


def _describe_noise(st) -> str:
    names = [m.name for m in st.operators]
    gate = [m for m in st.operators if isinstance(m, GatedNoiseSearch)]
    end = [m for m in st.operators if isinstance(m, JointMaxLogLSearch)
           and getattr(m, "restart_each_propose", False)]
    slots = [n for n in names if n.startswith("noise_joint_search_")]
    if gate:
        return "SAMPLED: ONE galfor-ratchet gate at the head of the cycle (GALFOR_RATCHET=1)"
    if end:
        where = "LAST" if st.operators[-1] is end[-1] else "NOT last (!)"
        return (f"SAMPLED at the END of the cycle: ONE {'+'.join(end[0].inner_names)} "
                f"search to convergence ({where} in the operator list); no rider, no slots")
    if "noise_vgb_joint_search" in names or slots:
        return (f"SAMPLED, interleaved: leading psd+galfor+vgb rider + {len(slots)} "
                f"noise convergence slot(s) after the in-model operators")
    pe = [n for n in names if n in ("psd_pe", "galfor_pe")]
    if pe:
        return f"SAMPLED by the PE operators {pe}"
    if st.kind == "search":
        return "the stage's own joint max-lnL search (see operators)"
    return "FIXED (no psd/galfor operator: held where the last noise stage / start pin left it)"


def _describe_sources(st) -> str:
    ev = {m.name: int(getattr(m, "every", 1) or 1) for m in st.operators
          if m.name in _SOURCE_MOVES}
    if not ev:
        return "none (no sobbh/mbh/emri operator in this stage)"
    if len(set(ev.values())) == 1:
        e = next(iter(ev.values()))
        return (f"{'/'.join(ev)} " + ("EVERY iteration" if e == 1
                                      else f"every {e} iterations"))
    return ", ".join(f"{n} every {e}" for n, e in ev.items())


def _describe_source_search_stop(st) -> str:
    """The fixed-dim source seed's plateau rule, resolved, with its knobs."""
    m = next(mv for mv in st.operators if isinstance(mv, JointMaxLogLSearch))
    if m.num_checks is not None:
        checks, ck = m.num_checks, f"SOURCE_SEARCH_CHECKS={m.num_checks}"
    else:
        checks = int(read_env("NOISE_SEARCH_CHECKS"))
        ck = f"SOURCE_SEARCH_CHECKS unset -> NOISE_SEARCH_CHECKS={checks}"
    if m.tol is not None:
        tol, tk = f"{m.tol:g}", f"SOURCE_SEARCH_TOL={m.tol:g}"
    else:
        tol = read_env("MAXLOGL_TOL", "5 (code default)")
        tk = f"SOURCE_SEARCH_TOL unset -> MAXLOGL_TOL={tol}"
    _mi = int(read_env("MAXLOGL_MAX_ITER") or 0)
    if m.max_rounds is not None:
        cap = f"{m.max_rounds} rounds (SOURCE_SEARCH_MAX_ROUNDS={m.max_rounds})"
    elif _mi:
        cap = f"{_mi} rounds (SOURCE_SEARCH_MAX_ROUNDS unset -> MAXLOGL_MAX_ITER={_mi})"
    else:
        cap = "none (SOURCE_SEARCH_MAX_ROUNDS and MAXLOGL_MAX_ITER unset: unbounded)"
    per_walker = read_env("MAXLOGL_PER_WALKER").strip() not in ("0", "false", "False", "no", "off", "")
    chunk = (m.iters_per_step if m.iters_per_step is not None
             else int(read_env("MAXLOGL_ITERS_PER_STEP")))
    return (f"every walker's cold lnL gains no more than {tol} nats over its baseline "
            f"for {checks} consecutive round(s) ({ck}; {tk}; "
            f"{_envv('MAXLOGL_PER_WALKER', '1')}: "
            + ("the laggard walker decides" if per_walker else "the BEST walker decides")
            + f"), ceiling {cap}; a round = one pass of {'+'.join(m.inner_names)} "
            f"at their in-model repeats, at most {chunk} round(s) per stored row "
            f"(MAXLOGL_ITERS_PER_STEP), the count carried across rows")


def _describe_pe_fstat(st) -> str:
    """A PE stage's F-stat birth operators: what each fits, its cadence and floor,
    and its share of the PE RJ draw (ruling 2026-10-12), resolved."""
    from lisatools.globalfit.moves.globalfitmove import pe_rj_fstat_residual_split
    from lisatools.globalfit.recipe import PE_FSTAT_RESIDUAL_MOVE, pe_fstat_move_config

    names = [m.name for m in st.operators]
    f_tot = float(read_env("GB_PE_RJ_FSTAT_FRACTION"))
    split = pe_rj_fstat_residual_split()
    both = "rj_fstat_pe" in names and PE_FSTAT_RESIDUAL_MOVE in names
    draw_one = read_env("GB_PE_RJ_DRAW_ONE") == "1"
    parts = []
    for name, what in (("rj_fstat_pe", "GB-FREE residual (the whole galaxy), root shared"),
                       (PE_FSTAT_RESIDUAL_MOVE,
                        "LIVE residual (GBs subtracted), root shared_pe_residual")):
        if name not in names:
            continue
        cfg = pe_fstat_move_config(name)
        ev = cfg["fstat_refit_every"]
        floor = cfg["fstat_peak_min_snr"]
        p = (f_tot * (split if name == PE_FSTAT_RESIDUAL_MOVE else 1.0 - split)
             if both else f_tot)
        parts.append(
            f"{name} = {what}, one random cold walker per epoch "
            f"({_envv('GB_FSTAT_PE_REF', 'random')}); "
            + ("fit ONCE (first visit / the stored epoch), never refit"
               if ev == 0 else f"refit every {ev} elapsed iterations")
            + "; peak floor "
            + (f"SNR {floor:g} (its own)" if floor is not None
               else "the stage's declared floor")
            + (f"; P(draw)={p:.3f}" if draw_one else ""))
    if not parts:
        return "none"
    return (" | ".join(parts)
            + f"  [GB_PE_RJ_FSTAT_FRACTION={f_tot:g} split "
              f"GB_PE_RJ_FSTAT_RESIDUAL_SPLIT={split:g}]")


def _describe_stop(st) -> str:
    kw = st.step_kwargs or {}
    fn = kw.get("convergence_fn")
    if isinstance(fn, FixedIterationStop):
        return f"FIXED {fn.n} sampler iterations (GB_SEARCH_SEED_ITERS)"
    if st.kind == "gb_search":
        ci = kw.get("convergence_iter")
        out = (f"every OCCUPIED (walker, band) pair shut off "
               f"({_envv('GB_SEARCH_STAGE_END_ON_SHUTOFF', '1 (code default)')}; valve "
               f"{_envv('GB_SEARCH_BAND_SHUTOFF_PER_WALKER', '1 (code default)')}, "
               f"{_envv('GB_SEARCH_BAND_SHUTOFF_CONV_ITER', '3 (code default)')}, "
               f"{_envv('GB_SEARCH_BAND_SHUTOFF_LL_TOL')}), or the nleaves plateau "
               f"(GB_PLATEAU_ITERS={ci}: window {2 * int(ci or 0) + 1} in-stage rows) "
               f"AND every occupied pair shut")
        if kw.get("ratchet") is not None and kw.get("ratchet_end_stage_on_stop"):
            out += "; OR the galfor ratchet's stop (GALFOR_RATCHET_END_STAGE_ON_STOP)"
        return out
    if st.kind == "replica_pe":
        return (f"min/mean/max cold leaves and lnL each trend < {kw.get('leaf_tol'):g} "
                f"leaves / {kw.get('lnl_tol'):g} nats over {kw.get('window')} rows "
                f"(>= {kw.get('min_iters')} rows in-stage)")
    if st.kind == "pe":
        return "none: PE never stops on its own (NUM_ITERATIONS bounds the run)"
    if st.kind == "search" and st.name == "source_search":
        return _describe_source_search_stop(st)
    if st.kind == "search":
        return "the joint max-lnL plateau inside the stage's operator (done on its first check)"
    if st.kind == "rj":
        return f"nleaves plateau (convergence_iter={kw.get('convergence_iter')})"
    return "?"


def describe_recipe(fit) -> str:
    """The resolved recipe of a BUILT-but-not-run fit, as text.

    Per stage, in order: name, kind, stop rule, the search profile (opt_snr,
    peak_min_snr, phase_maximize, prior_births, reset flags), the valves,
    whether the noise is sampled and how, the sobbh/mbh/emri cadence, the PE
    declarations, and the operator list in execution order. Read off
    ``fit.recipe`` itself, never re-derived from the knobs.
    """
    stages = list(fit.recipe.stages)
    armed = _source_ids_from_env()
    lines = [
        "==== RESOLVED RECIPE (run_combined_staged.build_fit; no data, no MPI) ====",
        f"branches: {list(fit.branches)}",
        f"source_types: {tuple(fit.general.source_types)}",
        "armed sources: " + (", ".join(f"{b}={ids}" for b, ids in armed.items())
                             if armed else "none"),
        f"{_envv('NUM_ITERATIONS')}  {_envv('NWALKERS', '16 (driver default)')}",
    ]
    for i, st in enumerate(stages, 1):
        kw = st.step_kwargs or {}
        lines.append(f"stage {i}/{len(stages)}  {st.name}  kind={st.kind}")
        lines.append(f"  stop:     {_describe_stop(st)}")
        prof = kw.get("profile")
        if prof is not None:
            lines.append("  profile:  " + " ".join(f"{k}={v}" for k, v in prof.items()))
        if st.kind == "gb_search":
            v = ("per-(walker, band) RJ valve DISARMED in this stage"
                 if kw.get("search_shutoff_per_walker") is False else
                 "per-(walker, band) RJ valve released at step entry (new step serial)")
            if (prof or {}).get("reset_valves"):
                v += ("; reset_valves: at a FRESH entry the per-band cold-lnL max is "
                      "re-learned and the per-band barren valve revived")
            if (prof or {}).get("reset_band_max"):
                v += "; reset_band_max: cold-lnL max re-learned at every entry"
            lines.append(f"  valves:   {v}")
        if st.kind in ("gb_search", "rj", "pe", "replica_pe"):
            lines.append(f"  noise:    {_describe_noise(st)}")
            lines.append(f"  sources:  {_describe_sources(st)}")
        elif st.kind == "search":
            # a joint max-lnL search stage: read what its search WRAPS
            inner = {n for m in st.operators for n in (getattr(m, "inner_names", ()) or ())}
            lines.append("  noise:    " + (
                "SAMPLED inside the stage's joint max-lnL search"
                if inner & {"psd_pe", "galfor_pe"} else
                "FIXED (no psd/galfor operator: held at the start pin "
                "PSD_START_PARAMS/GALFOR_START_PARAMS or where the last noise stage left it)"))
            src = [n for n in _SOURCE_MOVES if n in inner]
            lines.append("  sources:  " + (
                f"{'/'.join(src)} inside the joint max-lnL search, EVERY round"
                if src else "none (no sobbh/mbh/emri operator in this stage)"))
        if kw.get("ratchet") is not None:
            lines.append(f"  ratchet:  {kw['ratchet']}")
        if st.kind in ("pe", "replica_pe"):
            lines.append(
                f"  declares: peak_min_snr={kw.get('peak_min_snr')} "
                f"pe_repeats={kw.get('pe_repeats')} "
                f"pe_rj_flip_fraction={kw.get('pe_rj_flip_fraction')}")
            lines.append(f"  F-stat:   {_describe_pe_fstat(st)}")
        ck = st.combine_kwargs or {}
        lines.append(
            "  combine:  " + (" ".join(f"{k}={ck[k]}" for k in sorted(ck))
                              or "(GFCombineMove defaults)"))
        lines.append(f"  operators ({len(st.operators)}):")
        for j, m in enumerate(st.operators, 1):
            lines.append(f"      {j:2d}. {_describe_move(m)}")
    return "\n".join(lines)
