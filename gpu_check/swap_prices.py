"""The vertical swaps down the whole temperature ladder (#106), what their prices are worth, and the
ladder of a run that is started again.

    python swap_prices.py gpu            24 temperatures, 3 rows, five to six minutes (estimate)
    python swap_prices.py cpu            6 temperatures, 2 rows, about six minutes
    python swap_prices.py cpu 24 1       other numbers of temperatures and rows

Run it in the folder of lisatools, with #106, and with or without the factor for the free places (#150).
Exit code 0 and no line with NOT OK is a good result.

A synthetic fit of five galactic binaries in three days of data, births and deaths on, with 60
steps per block, so that the reference of the signal heterodyne is refitted after 25 and 50 steps.
It runs three times from the same seed: with GB_VERT_EXACT_PRICE=0 (a cell is priced with the
running value of the heterodyne), with 1, and with 0 and the convergence rule of the search, which
freezes finished rows at their price of that moment.

THE SWAPS. For the move with births and deaths and for the one without: the tries per pair of
temperatures, the pairs passed over because the total of a cell is not known (there must be none),
and the pairs of two empty cells. The credited likelihood is compared with the recomputed one
([GB_ORTHO_LL]).

THE PRICES. At every pass the exact total of every cell with a picked binary is worked out beside
the price that is used. The report gives the largest difference by temperature, apart for the pass
when a block opens and the pass after a refit, and the number of swaps that the exact total would
have decided differently with the same random number. For comparison it gives the difference just
before a refit, after 25 steps with one reference: no swap happens there, and it must not be zero,
or both numbers come from the same scorer.

THE TIME of a pass. This fit has few ladders, a long run thousands: the decision of a pass is timed
for 2,000 ladders of made-up cells as well.

THE SECOND START. The first run is started again from its store, in a new process, up to its first
proposal. It must begin with the band temperatures of the last stored row, bit for bit.
"""
import copy
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

SETTINGS = """GB_INMODEL_PROPOSAL=observable GB_INMODEL_OBSERVABLE_EIGEN=axis GB_INMODEL_OBSERVABLE_JUMP=1.5
GB_CHOL_CACHE=1 GB_CHOL_CACHE_EVERY=40 GB_INFOMAT_PER_BLOCK=1 SIGHET_INFOMAT=1
SIGHET_INFOMAT_ENGINE=lookup GB_LIKELIHOOD=lookup DATA_BAND_LAYERS=8 GB_DEBUG=0
GB_USE_GALAXY_PRIOR=1 GB_TEMPER_VERTICAL=1 GB_TEMPER_ALL_RUNGS=1 GB_TEMPER_CELL_ORDER=band
GB_TEMPER_VERTICAL_AT_REFIT=1 GB_RUN_FANCY_TEMPERING=0 GB_INMODEL_REPEATS_NEWBORN=60
GB_INMODEL_REPEATS_SURVIVOR=60 GB_PE_RJ_REPLACE=0 GB_RJ_GROUPED_INMODEL=1 GB_BUFFER_FIXED_CAPACITY=1
GB_RJ_DIRECT_BATCH=0 GB_RJ_INMODEL_CHUNK=16384 GB_CELL_LABEL_DEFERRED=1 GB_BAND_WINDOW_STRICT=1
GB_RJ_PHASE_MAXIMIZE=0 GB_PSD_SHARED_MIRROR=1 GB_SIGHET_REFRESH_EVERY=25 GB_SIGHET_REFRESH_DPHASE=0
GB_SIGHET_REFRESH_MIN_BETA=0 GB_SIGHET_TRUST_PHASE_C=49 GB_SIGHET_INMODEL_WINDOWED=1
SIGHET_N_CP=256 SIGHET_TUKEY_ALPHA=0.01 SIGHET_REF_BUILD=lookup SIGHET_ANCHOR_ENGINE=lookup
GB_LEAF_CAP_START= GB_SEARCH_BAND_SHUTOFF_PER_WALKER=0 GB_RJ_BAND_SHUTOFF_ITERS=0 GB_INMODEL_GROUP=0
GB_ORTHO_LL_CHECK=1"""
FREEZE = """GB_INMODEL_CONVERGE=on GB_INMODEL_CONVERGE_ITERS=30 GB_INMODEL_CONVERGE_ITERS_SURVIVOR=25
GB_INMODEL_CONVERGE_DLL=4.0 GB_INMODEL_CONVERGE_MAX=150 GB_INMODEL_CONVERGE_GATE_RUNGS=4
GB_INMODEL_CONVERGE_CLASSES=newborn,mature GB_INMODEL_CONVERGE_REFILL=1"""
RUNS = {"exact price 0": ("0", ""), "exact price 1": ("1", ""), "exact price 0, rows frozen": ("0", FREEZE)}
F0 = [7.42e-3, 7.50e-3, 7.505e-3, 7.62e-3, 7.70e-3]
SHAPE = [(1.0, 1.2, 0.9, 1.0, 4.0, -0.6), (1.3, 2.2, 0.5, 0.3, 1.0, 0.2), (0.9, 0.4, 1.2, 2.0, 2.5, 0.8),
         (1.1, 5.0, 2.4, 1.5, 5.5, -0.2), (0.8, 3.3, 0.7, 0.8, 0.3, 0.5)]


def build(gpu, ntemps, rows, root):
    """The fit, with its files in the folder ``root``; a store that is there is gone on with."""
    import numpy as np

    from lisatools.globalfit.moves import Move
    from lisatools.globalfit.recipe import Recipe, Stage
    from lisatools.globalfit.stock import erebor
    from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp, build_sighet_engine

    if not gpu:
        import lisatools.detector as detector

        detector.LINEAR_INTERP_TIMESTEP = 600.0                     # memory
    fit = erebor.gb_no_fg(debug=True, nwalkers=4, data_mode="synthetic", file_store_dir=root + os.sep,
                          make_diagnostic_plots=False)
    g, gb = fit.general, fit.gb
    g.use_gpu = gpu
    g.num_iterations, g.random_seed, g.fixed_psd_params = rows, 1, [15e-12, 3e-15]
    g.gb_injection_params = [[6e-22 * s[0], f, 5e-16, 0.0, *s[1:]] for f, s in zip(F0, SHAPE)]
    gb.ntemps, gb.betas = ntemps, np.geomspace(1.0, 0.02, ntemps)
    gb.num_repeat_proposals = 60
    gb.likelihood = gb.sighet_ref_build = gb.sighet_anchor_engine = "lookup"
    gb.sighet_inmodel, gb.n_subbands = True, 4096
    # as in the long runs: a move with births and deaths and one without
    gb.mode, gb.search_in_model, gb.search_prior_removal, gb.search_rj_replace = "search", True, False, False
    fit.recipe = Recipe([Stage(name="gb_pe", kind="pe", moves=[
        Move("rj_fstat_search", branch="gb"), Move("in_model", branch="gb")])])
    fit.build()
    info = fit.source_info["gb"]
    info.gb_wdm_comp = build_sighet_engine(
        info, build_gb_wdm_comp(info, fit.general_info, branch="gb"), branch="gb")
    return fit


def second_start(gpu, ntemps, root, out):
    """Starts the run in ``root`` again, up to its first proposal; the ladders go to ``out``."""
    import glob

    import h5py
    import numpy as np

    from lisatools.globalfit.moves import gbspecialstretch as gbs

    class Enough(Exception):
        pass

    def first_proposal(self, model, state):
        info = state.sub_states["gb"].band_info
        begins.update({k: np.array(info[k]).tolist() for k in ("band_temps", "band_ladder_clock")})
        raise Enough

    begins, lines, handler = {}, [], logging.Handler(level=logging.INFO)
    handler.emit = lambda record: lines.append(record.getMessage())
    logging.getLogger("lisatools.globalfit.state").addHandler(handler)
    logging.getLogger("lisatools.globalfit.state").setLevel(logging.INFO)
    gbs.GBSpecialBase._propose_dispatch = first_proposal
    stored = {}
    for path in glob.glob(os.path.join(root, "**", "*.h5"), recursive=True):
        with h5py.File(path, "r") as f:
            if "global_fit/sub_backend/gb/band_temps" in f:
                last, group = int(f["global_fit"].attrs["iteration"]) - 1, f["global_fit/sub_backend/gb"]
                stored = {k: group[k][last].tolist() for k in ("band_temps", "band_ladder_clock")}
    try:
        for _ in build(gpu, ntemps, last + 2, root).sample(iterations=1, store=False):
            pass
    except Enough:
        pass
    with open(out, "w") as f:
        json.dump(dict(begins=begins, stored=stored, configured=np.geomspace(1.0, 0.02, ntemps).tolist(),
                       lines=[m for m in lines if "[LADDER" in m]), f)


def one_fit(gpu, ntemps, rows, out, root):
    """One run with the present value of GB_VERT_EXACT_PRICE; the numbers go to ``out``."""
    import numpy as np

    from lisatools.globalfit.moves import gbbands
    from lisatools.globalfit.moves import gbspecialstretch as gbs

    if gpu:
        import cupy

    def host(x):
        return x.get() if hasattr(x, "get") else np.asarray(x)

    def now():
        if gpu:
            cupy.cuda.get_current_stream().synchronize()
        return time.perf_counter()

    if os.environ.get("GB_INMODEL_CONVERGE") == "on":
        gbs._converge_stage_allows = lambda move: True               # this fit has no search stage
    move_cls, buffer_cls = gbs.GBSpecialBase, gbbands.SubBandBuffer
    sweep, decide, price = move_cls._vertical_swap_sweep, gbs._vert_ladder_pass, buffer_cls.get_add_ll_exact
    zeros = lambda: np.zeros(ntemps)                                 # noqa: E731
    worst = {w: dict(difference=zeros(), cells=zeros(), exponent=0.0, proposed=0, changed=0, frozen=0)
             for w in ("opening", "refit", "before")}
    refer = buffer_cls.setup_in_model_likelihood
    tried, seconds, at = {}, {"pass": [], "price": [], "columns": []}, {}
    unknown = {}

    def timed_price(self, *args, **kwargs):
        if at.get("audit"):
            return price(self, *args, **kwargs)
        t = now()
        try:
            return price(self, *args, **kwargs)
        finally:
            at["price"] = now() - t

    def exact_now(block):
        """The exact value of every row of a block, where it stands."""
        at["audit"] = True
        try:
            return block["buffer_obj"].get_add_ll_exact(
                block["curr"], block["slots"], block["slots"], block["N_vals"], leaf_inds=block["l_i"])
        finally:
            at["audit"] = False

    def note(where, gap, temperature):
        np.maximum.at(worst[where]["difference"], host(temperature), host(gap))
        np.add.at(worst[where]["cells"], host(temperature), 1)

    def audited_reference(self, *args, **kwargs):
        frame = sys._getframe(1)
        if frame.f_code.co_name == "_run_in_model_repeats" and "move_i" in frame.f_locals:
            block = frame.f_locals
            note("before", abs(block["ll_ref"] - exact_now(block)), block["t_i"])
        return refer(self, *args, **kwargs)

    def audited_decide(L, occupied, scorable, dbeta, log_u, xp, veto=None, **places):
        # a pass is decided on the host and carries the number of sources on: a copy for the second one
        again = copy.deepcopy(places)
        answer = decide(L, occupied, scorable, dbeta, log_u, xp, veto=veto, **places)
        t, w = now(), worst[at["where"]]
        carrier, frozen, slot, exact = (
            host(a) if xp is np else a for a in (*(at["table"][k] for k in (1, 5, 6)), at["exact"]))
        off = xp.where(carrier >= 0, exact[xp.maximum(carrier, 0)] - L, 0.0)
        note(at["where"], xp.abs(off[carrier >= 0]), xp.where(carrier >= 0)[1])
        w["frozen"] += int(frozen.sum())
        other = decide(L + off, occupied, scorable, dbeta, log_u, xp, **again)
        w["proposed"] += int(answer[1].sum())
        w["changed"] += int((answer[2] ^ other[2]).sum())
        # what the error of two neighbours does to the logarithm of the swap ratio
        w["exponent"] = max(w["exponent"], float(xp.abs(dbeta * (off[:, 1:] - off[:, :-1])).max()))
        pairs = tried.setdefault(at["move"], np.zeros(ntemps - 1))
        pairs += host(answer[1].sum(axis=0))
        u = unknown.setdefault(at["move"], dict(
            pairs=np.zeros(ntemps - 1), wanted=np.zeros(ntemps - 1), nothing=np.zeros(ntemps - 1),
            empty=0, occupied=0, without_slot=0))
        u["pairs"] += host(answer[3].sum(axis=0))
        u["nothing"] += host(answer[4].sum(axis=0))
        u["wanted"] += host((occupied[:, 1:] | occupied[:, :-1]).sum(axis=0))
        u["without_slot"] += int((scorable & (carrier < 0) & (slot < 0)).sum())
        u["empty"] += int((~scorable & ~occupied).sum())
        u["occupied"] += int((~scorable & occupied).sum())
        at["audit time"] = now() - t
        return answer

    def audited_sweep(self, sorter, betas, t_i, w_i, b_i, slots, beta, used, *args, **kwargs):
        # the block that asks for the pass: its rows, coordinates and running values
        block, table = sys._getframe(1).f_back.f_locals, args[4]
        spent, where = at.pop("price", 0.0), "refit" if "move_i" in block else "opening"
        at.update(where=where, table=table, move=self.name,
                  exact=kwargs["cell_ll_base"] + exact_now(block))
        start = now()
        try:
            return sweep(self, sorter, betas, t_i, w_i, b_i, slots, beta, used, *args, **kwargs)
        finally:
            seconds["pass"].append(now() - start - at.pop("audit time", 0.0))
            seconds["price"].append(spent)
            seconds["columns"].append(int(table[0].shape[0]))

    move_cls._vertical_swap_sweep, gbs._vert_ladder_pass = audited_sweep, audited_decide
    buffer_cls.get_add_ll_exact, buffer_cls.setup_in_model_likelihood = timed_price, audited_reference

    fit = build(gpu, ntemps, rows, root)
    lines, handler = [], logging.Handler(level=logging.INFO)
    handler.emit = lambda record: lines.append((record.levelname, record.getMessage()))
    log = logging.getLogger("lisatools.globalfit.moves.gbspecialstretch")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    start = time.perf_counter()
    for model, state in fit.sample(store=True):
        pass
    total = time.perf_counter() - start
    # the decision of a pass for many ladders at once
    xp, rng, many = cupy if gpu else np, np.random.default_rng(0), []
    held = rng.poisson(0.7, (2000, 24))
    cells = (rng.normal(size=(2000, 24)), held > 0, np.ones((2000, 24), dtype=bool),
             np.full((2000, 23), 0.05), np.log(rng.random((2000, 23))))
    down = [xp.asarray(a) for a in cells[:4]]
    for _ in range(12):
        begin = now()
        if hasattr(gbs, "_FreePlaces"):
            table = [host(a) for a in down]                          # as in _vertical_swap_sweep
            up = decide(*table, cells[4], np, places=gbs._FreePlaces(
                10000, held.sum(axis=0)[:, None], held, np.zeros(2000, dtype=int)))
            [xp.asarray(a) for a in up]
        else:                                                        # lisatools before that factor
            decide(*down, xp.asarray(cells[4]), xp)
        many.append(now() - begin)
    credit = [float(m) for _, line in lines if "[GB_ORTHO_LL" in line
              for m in re.findall(r"discrepancy mean \S+ max (\S+)", line)]
    apart = float(np.abs(host(state.log_like).ravel()
                         - host(model.analysis_container_arr.likelihood()).ravel()).max())
    result = dict(
        array=type(model.analysis_container_arr.xp.zeros(1)).__module__.split(".")[0]
        if hasattr(model.analysis_container_arr, "xp") else "?",
        tried={k: v.tolist() for k, v in tried.items()}, seconds=seconds, total=total,
        unknown={k: {n: v.tolist() if hasattr(v, "tolist") else v for n, v in u.items()}
                 for k, u in unknown.items()},
        sources=np.asarray(host(state.branches["gb"].inds[0])).sum(axis=1).tolist(),
        credit=max(credit, default=float("nan")), apart=apart, many=sorted(many)[len(many) // 2],
        untried=[m for level, m in lines if "no swap was tried" in m],
        unavailable=sum("measurement unavailable" in m for _, m in lines),
        worst={k: {n: v.tolist() if hasattr(v, "tolist") else v for n, v in w.items()}
               for k, w in worst.items()})
    with open(out, "w") as f:
        json.dump(result, f)


def main():
    import statistics

    where = sys.argv[1]
    gpu = where == "gpu"
    ntemps, rows = (int(a) for a in (sys.argv[2:4] if len(sys.argv) > 3 else (24, 3) if gpu else (6, 2)))
    ok, results = True, {}

    def say(what, good=None, value=""):
        nonlocal ok
        ok &= good is None or bool(good)
        mark = "" if good is None else "ok " if good else "NOT OK "
        print(f"== swap prices, {where}: {what}: {mark}{value}", flush=True)

    def process(name, more, *args):
        """One process of its own; what it has written."""
        out = os.path.join(folder, "numbers.json")
        env = dict(os.environ, GB_VERT_EXACT_PRICE=RUNS[name][0], USE_GPU=str(int(gpu)))
        env.update(item.split("=", 1) for item in (SETTINGS + " " + RUNS[name][1]).split())
        run = subprocess.run([sys.executable, "-W", "ignore", __file__, more, str(int(gpu)), str(ntemps),
                              str(rows), out, *args], env=env, capture_output=True, text=True)
        if not os.path.exists(out):
            print("\n".join((run.stdout + run.stderr).splitlines()[-25:]))
            say(f"{name}: the {more}", False, f"stopped with exit code {run.returncode}")
            sys.exit(1)
        with open(out) as f:
            numbers = json.load(f)
        os.remove(out)
        return numbers

    with tempfile.TemporaryDirectory() as folder:
        for k, name in enumerate(RUNS):
            root = os.path.join(folder, f"run{k}")
            os.makedirs(root)
            results[name] = process(name, "fit", root)
            if k == 0:
                again = process(name, "again", root)
            shutil.rmtree(root)
    temps, clock = again["begins"]["band_temps"], again["begins"]["band_ladder_clock"]
    moved = sum(t != again["configured"] for t in temps)
    say("second start: the log says", None, " ".join(again["lines"]) or "nothing about the ladder")
    say("second start: the ladders of some bands had adapted", moved > 0 and max(clock) > 1,
        f"{moved} of {len(temps)} bands, after at most {max(clock)} proposals with swaps")
    say("second start: begins with the stored ladders, bit for bit",
        temps == again["stored"]["band_temps"] and clock == again["stored"]["band_ladder_clock"])
    for name, r in results.items():
        say(f"{name}: arrays, sources in the cold chains, time", None,
            f"{r['array']}, {r['sources']}, {r['total']:.0f} s")
        for move, pairs in r["tried"].items():
            u = r["unknown"][move]
            say(f"{name}: tries per pair, {move}", None, [int(p) for p in pairs])
            say(f"{name}: passed over because a total is not known, per pair, {move}", not any(u["pairs"]),
                f"{[int(p) for p in u['pairs']]}; cells without a total: {u['empty']} empty, "
                f"{u['occupied']} occupied")
            say(f"{name}: two empty cells, nothing to swap, per pair, {move}", None,
                f"{[int(p) for p in u['nothing']]}; empty cells without a place in the buffer that took "
                f"part: {u['without_slot']}")
            left = [t for t, (w, p) in enumerate(zip(u["wanted"], pairs)) if w and not p]
            say(f"{name}: no pair with something to swap was left out, {move}", not left, left or "")
        say(f"{name}: the totals of all cells in the buffer were measured", not r["unavailable"])
        say(f"{name}: warnings about untried pairs", None, " ".join(r["untried"]) or "none")
        for w, when in (("opening", "at the opening passes"), ("refit", "at the refit passes"),
                        ("before", "just before a refit (no swap there)")):
            d = r["worst"][w]
            if w == "before":
                when = "between the running value and the exact one " + when
            else:
                when = "between the price and the exact total " + when
            say(f"{name}: largest difference {when}, by temperature", None,
                " ".join(f"{x:.1e}" if n else "-" for x, n in zip(d["difference"], d["cells"])))
            if w == "before":
                say(f"{name}: the two values come from two scorers", max(d["difference"]) > 1e-9)
                continue
            say(f"{name}: {w} passes, largest error of the logarithm of a swap ratio", None,
                f"{d['exponent']:.1e}; the exact total decides {d['changed']} of {d['proposed']} swaps "
                f"differently; {d['frozen']} cells frozen")
        say(f"{name}: credited against recomputed log-likelihood", r["credit"] < 1e-4 and r["apart"] < 1e-4,
            f"{r['credit']:.1e} in the moves, {r['apart']:.1e} at the end")
        s = r["seconds"]
        say(f"{name}: one pass", None,
            f"median {1e3 * statistics.median(s['pass']):.1f} ms and {1e3 * statistics.median(s['price']):.1f} ms "
            f"for its exact price; {len(s['pass'])} passes over {statistics.mean(s['columns']):.0f} ladders on "
            f"average, together {sum(s['pass']) + sum(s['price']):.1f} s; "
            f"deciding 2,000 ladders of 24 temperatures: {1e3 * r['many']:.1f} ms")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        sys.path.insert(0, ".")
        one_fit(sys.argv[2] == "1", int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
    elif sys.argv[1] == "again":
        sys.path.insert(0, ".")
        second_start(sys.argv[2] == "1", int(sys.argv[3]), sys.argv[6], sys.argv[5])
    else:
        main()
