"""The small fit of the page "How the global fit works", with one change at a time.

    run.py --out NAME.npz [--days 14] [--start truth|dup|empty] [--moves in_model|pe|search+pe] [--rows 30] [KEY=VALUE ...]

KEY=VALUE goes into the environment before lisatools is imported.  Saved: the cold chains after every iteration, the
log-likelihoods, and every in-model step that was tried (coordinates, rung, likelihoods, prior, accepted, why not scored).
"""
import argparse, os, resource, shutil, sys, tempfile, time

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--days", type=float, default=14.0)
p.add_argument("--start", default="truth")
p.add_argument("--moves", default="in_model")
p.add_argument("--rows", type=int, default=30)
p.add_argument("--walkers", type=int, default=4)
p.add_argument("--ntemps", type=int, default=4)
p.add_argument("--betas", default="")
p.add_argument("--repeats", type=int, default=10)
p.add_argument("--seed", type=int, default=103209)
p.add_argument("--snr-scale", type=float, default=1.0, help="factor on all amplitudes")
p.add_argument("--only", default="", help="e.g. 2: only binary number 2 (from 0) in the data")
p.add_argument("--steps", type=int, default=1, help="0: do not store the single steps")
p.add_argument("--warm", type=int, default=0, help="this many rows with one-axis steps (EIGEN=axis, JUMP=1.5) before the settings of KEY=VALUE")
p.add_argument("--audit", action="store_true", help="also the exact likelihood of every step")
p.add_argument("--nleaves", type=int, default=0, help="places for binaries per walker (0: the default, 100)")
p.add_argument("--fixed-ladder", action="store_true", help="the temperatures stay as given")
p.add_argument("--shift", type=float, default=0.0, help="mHz added to all frequencies and to the band; the chirp masses stay")
p.add_argument("--limit-fdot", action="store_true", help="the default step, but fdot not wider than its prior")
p.add_argument("--plain", action="store_true", help="leave the engine that a start with binaries gets by itself")
p.add_argument("--dir", default="")
p.add_argument("env", nargs="*")
a = p.parse_args()
if a.moves == "in_model":    # the pure in-model move exists in search mode only; without the search's limits on bands and places
    os.environ.update(GB_LEAF_CAP_START="", GB_CAP_DRIFT_GATE="0", GB_TEMPER_CAP_GATE="0", GB_RJ_BAND_SHUTOFF_ITERS="0",
                      GB_SEARCH_BAND_SHUTOFF_PER_WALKER="0", GB_INMODEL_CONVERGE="off", GB_INMODEL_GROUP="0")
for item in a.env:
    k, v = item.split("=", 1)
    os.environ[k] = v

import numpy as np

t0 = time.time()
from lisatools.globalfit import Move, Stage
from lisatools.globalfit import run as run_module
from lisatools.globalfit.moves import gbspecialstretch as gbs
from lisatools.globalfit.recipe import Recipe, gb_fdot_rows_to_run_basis
from lisatools.globalfit.stock import erebor

BINARIES = np.array([[1.0e-22, 7.45e-3, 1e-15, 0, 1.0, 0.6, 0.4, 1.5, 0.3],
                     [0.7e-22, 7.56e-3, 1e-15, 0, 2.0, 1.0, 1.0, 4.0, -0.6],
                     [1.2e-22, 7.68e-3, 1e-15, 0, 3.0, 2.3, 0.7, 2.7, 0.1]])
if a.only:
    BINARIES = BINARIES[[int(i) for i in a.only.split(",")]]
BINARIES[:, 0] *= a.snr_scale
if a.shift:
    BINARIES[:, 2] *= (1 + a.shift * 1e-3 / BINARIES[:, 1]) ** (11 / 3)
    BINARIES[:, 1] += a.shift * 1e-3


def sampled(b, mc_lims=(0.001, 1.0)):
    """Physical rows -> the nine sampled columns: dist, f0 [mHz], Mc, phi0, cos_iota, psi, alpha, sin_delta, ratio."""
    rows = np.stack([np.log(b[:, 0]), b[:, 1] * 1e3, b[:, 2], (-b[:, 4]) % (2 * np.pi), np.cos(b[:, 5]), b[:, 6], b[:, 7],
                     np.sin(b[:, 8])], axis=1)
    return gb_fdot_rows_to_run_basis(rows, use_chirp_mass=True, use_fdot_astro=True, m_chirp_lims=mc_lims, use_distance=True)


TRUTH = sampled(BINARIES)
folder = a.dir or tempfile.mkdtemp()
fit = erebor.gb_no_fg_lite(data_mode="synthetic", num_iterations=a.rows, file_store_dir=folder, base_file_name="small",
                           make_diagnostic_plots=False, tobs_target=a.days * 86400.0)
fit.general.gb_injection_params = BINARIES
fit.general.random_seed = a.seed
fit.general.nwalkers = a.walkers
fit.gb.ntemps = a.ntemps
if a.betas:
    fit.gb.betas = np.array([float(x) for x in a.betas.split(",")])
    fit.gb.ntemps = len(fit.gb.betas)
fit.gb.num_repeat_proposals = a.repeats
fit.gb.fstat_refit_every = 0
if a.shift:
    fit.general.min_freq = min(fit.general.min_freq, 7e-3 + a.shift * 1e-3 - 1e-3)
    fit.gb.min_freq, fit.gb.max_freq = 7.36e-3 + a.shift * 1e-3, 7.78e-3 + a.shift * 1e-3
if a.days > 150:
    fit.general.edge_crop_wavelets = 60       # the taper of the heterodyne has to lie outside (the fit says so otherwise)
if a.nleaves:
    fit.gb.nleaves_max = a.nleaves
if a.moves == "in_model":
    fit.gb.mode, fit.gb.search_in_model, fit.gb.search_prior_removal, fit.gb.search_rj_replace = "search", True, False, False
    fit.recipe = Recipe([Stage(name="gb_pe", kind="pe", moves=[Move("in_model", branch="gb")])])
elif a.moves == "search+pe":
    fit.recipe.add_stage(Stage("gb_search", kind="rj", moves=[Move("rj_fstat_search", branch="gb")],
                               step_kwargs={"convergence_iter": 5}), before="gb_pe")
elif a.moves != "pe":
    fit.recipe = Recipe([Stage(name="gb_pe", kind="pe", moves=[Move(m, branch="gb") for m in a.moves.split(",")])])

# ---- where the chains start
owner = next(c for c in vars(run_module).values() if isinstance(c, type) and "load_info" in vars(c))
load_info = owner.load_info


def start(self, *args, **kwargs):
    state = load_info(self, *args, **kwargs)
    if a.start == "empty":
        return state
    if a.start == "truth":
        rows = np.broadcast_to(TRUTH, (a.walkers,) + TRUTH.shape)
    elif a.start == "dup":              # the loudest binary described by two templates, each with half of the amplitude
        k = int(np.argmax(BINARIES[:, 0]))
        half = TRUTH[k].copy(); half[0] *= 2.0
        two = np.concatenate([TRUTH, half[None]]); two[k, 0] *= 2.0
        rows = np.broadcast_to(two, (a.walkers,) + two.shape)
    else:                               # rows of a file: coords (walkers, n, 9) with nan for empty places
        rows = np.load(a.start)["start"]
    sub = state.sub_states["gb"].branch
    for target, cold in ((sub, False), (state.branches["gb"], True)):
        target.inds[:] = False
        for w in range(a.walkers):
            here = rows[w][np.isfinite(rows[w][:, 0])]
            target.coords[:, w, :len(here)] = here
            target.inds[:, w, :len(here)] = True
    return state


owner.load_info = start
if a.start != "empty" and not a.plain:
    # A state that holds binaries makes the residual first, and with it a plain chunked engine; the lookup and the signal
    # heterodyne are then left out without a word.  Put them in first, so that every start has the likelihood of the page.
    from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp, build_sighet_engine
    fit.build()
    info = fit.source_info["gb"]
    info.gb_wdm_comp = build_sighet_engine(info, build_gb_wdm_comp(info, fit.general_info, branch="gb"), branch="gb")

# ---- every in-model step
steps, asked, row_now = [], {}, [0]
base = gbs.GBSpecialBase
STEP = ("GB_INMODEL_OBSERVABLE_EIGEN", "GB_INMODEL_OBSERVABLE_JUMP")
wanted = {k: os.environ.get(k) for k in STEP}


def step_settings(warm):
    for k, v in zip(STEP, ("axis", "1.5")):
        v = v if warm else wanted[k]
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v


step_settings(a.warm > 0)
if a.audit:
    from lisatools.globalfit.moves import gbbands
    scorer = gbbands.SubBandBuffer.get_add_ll

    def get_add_ll(self, params, data_index, noise_index, n_vals, **kwargs):
        asked.update(slots=data_index, n_vals=n_vals, leaf=kwargs.get("leaf_inds"))
        return scorer(self, params, data_index, noise_index, n_vals, **kwargs)

    gbbands.SubBandBuffer.get_add_ll = get_add_ll


def exact(buf, x):
    q = dict(asked)
    return np.array(buf.get_add_ll_exact(x, q["slots"], q["slots"], q["n_vals"], leaf_inds=q["leaf"]))



def trace(self, rep, kind, curr, new, chol, factors, beta, ll_ref, new_ll, delta_ll, curr_prior, new_logp, lnpdiff, accept,
          t_i, w_i, b_i, keep_idx, buf):
    prior = np.asarray(self.gpu_priors["gb"].logpdf(new))
    why = np.where(~np.isfinite(prior), 1, np.where(~np.isfinite(new_logp), 2, np.where(new_ll <= -1e299, 3, 0)))
    pick = getattr(self, "_last_obs_axis_pick", None)
    axis = np.full(len(t_i), -1) if pick is None or len(pick) != len(t_i) else np.asarray(pick)
    extra = {}
    if a.audit:
        e_new, e_cur = np.full(len(t_i), np.nan), np.full(len(t_i), np.nan)
        if len(keep_idx):
            q = dict(asked)
            e_new[keep_idx] = exact(buf, new[keep_idx]); asked.update(q)
            e_cur[keep_idx] = exact(buf, curr[keep_idx]); asked.update(q)
        extra = dict(exact_new=e_new, exact_cur=e_cur)
    ok = getattr(self, "_last_obs_axis_ok", None)
    if pick is not None and ok is not None and len(ok) == len(t_i):
        axis = np.where(ok, axis, -2)                      # no table of axes for this binary: the default step instead
    steps.append(dict(**extra, row=np.full(len(t_i), row_now[0]), rep=np.full(len(t_i), rep), curr=curr.copy(), new=new.copy(), factors=np.array(factors), beta=np.array(beta),
                      ll=np.array(ll_ref), new_ll=np.array(new_ll), prior=np.array(curr_prior), new_prior=prior,
                      accept=np.array(accept) & (why == 0), t=np.array(t_i), w=np.array(w_i), why=why, axis=axis))


if a.fixed_ladder:
    base._adapt_band_temps = lambda self, *args, **kwargs: None
if a.steps:
    base._inmodel_trace = trace
if a.limit_fdot:
    scales = base._observable_step_scales
    GR = 96 / 5 * np.pi ** (8 / 3) * (BINARIES[:, 1].mean()) ** (11 / 3) * (TRUTH[:, 2].mean() * 4.925490947641267e-06) ** (5 / 3)

    def limited(self, chol, ids, ndim):
        w = np.array(scales(self, chol, ids, ndim))
        w[:, 2] = (1 / w[:, 2] ** 2 + 12 / (10 * GR) ** 2) ** -0.5       # column 2 of the internal basis: fdot; the ratio has a box of 10
        return w

    base._observable_step_scales = limited

rows, lnl, per_rung = [], [], []
for it, (model, state) in enumerate(fit.sample()):
    if it == 0:
        print("grid", fit.general_info.domain_settings, "betas", state.sub_states["gb"].betas_all if hasattr(
            state.sub_states["gb"], "betas_all") else "", flush=True)
    row_now[0] = it + 1
    if it + 1 == a.warm:
        step_settings(False)
    cold = state.branches["gb"]
    n = cold.inds[0].sum(-1)
    row = np.full((a.walkers, 20, 9), np.nan)
    for w in range(a.walkers):
        x = cold.coords[0, w][cold.inds[0, w]][:20]
        row[w, :len(x)] = x
    rows.append(row)
    per_rung.append(np.array(state.sub_states["gb"].branch.inds).sum(-1))
    lnl.append(np.array(state.log_like[0]))
    acc = ""
    if steps:
        late = [s for s in steps if s["row"][0] >= a.warm] or steps
        t = np.concatenate([s["t"] for s in late]); ok = np.concatenate([s["accept"] for s in late])
        acc = f"in-model cold {ok[t == 0].mean():.3f} all {ok.mean():.3f}"
    print(f"{it} {time.time() - t0:.0f} s lnL", np.round(lnl[-1], 1), "n", n, acc, flush=True)
    if it % 20 == 19 or it == a.rows - 1:
        out = {k: np.concatenate([s[k] for s in steps]) for k in steps[0]} if steps else {}
        np.savez_compressed(a.out + ".part.npz", rows=np.array(rows), lnl=np.array(lnl), per_rung=np.array(per_rung), truth=TRUTH, **out)
        os.replace(a.out + ".part.npz", a.out)
print("maximum memory", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6), "GB")
log = os.path.join(folder, "small_artifacts", "globalfit_run.log")
if os.path.exists(log):
    shutil.copy(log, a.out.replace(".npz", ".log"))
if not a.dir:
    shutil.rmtree(folder, ignore_errors=True)
