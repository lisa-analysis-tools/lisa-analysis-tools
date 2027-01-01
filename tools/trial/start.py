"""start.py ENV OUT.json [K=V ...]: the staged driver of the long runs with the environment of a launcher, made small, on synthetic data.

ENV is what the launcher hands to the driver (``env -0``). The settings that make the fit small are in SMALL, and every K=V is one
more. OUT.json gets what the moves of the recipe are after they are built.
"""
import importlib.util, json, os, sys
import numpy as np

ROOT = os.environ["TRIAL_ROOT"]
SMALL = dict(x.split("=", 1) for x in """
DATA_MODE=synthetic
USE_GPU=0
GPUS=
TOBS_TARGET=1209600
GB_MIN_FREQ=7.36e-3
GB_MAX_FREQ=7.78e-3
GB_NLEAVES_MAX=60
GB_N_SUBBANDS=256
GB_RJ_INMODEL_CHUNK=256
GB_NTEMPS=6
VGB_NTEMPS=2
MBH_NTEMPS=2
EMRI_NTEMPS=2
SOBBH_NTEMPS=2
PSD_NTEMPS=3
GALFOR_NTEMPS=3
MBH_LADDER_TMAX=2
EMRI_LADDER_TMAX=2
SOBBH_LADDER_TMAX=2
MBH_NUM_PROP_REPEATS=2
EMRI_NUM_PROP_REPEATS=2
SOBBH_NUM_PROP_REPEATS=2
PE_INMODEL_REPEATS=3
GB_NUM_REPEAT_PROPOSALS=3
GB_INMODEL_REPEATS_NEWBORN=4
GB_INMODEL_REPEATS_SURVIVOR=4
GB_INMODEL_CONVERGE_ITERS=6
GB_INMODEL_CONVERGE_ITERS_SURVIVOR=5
GB_INMODEL_CONVERGE_MAX=20
GB_INMODEL_GROUP_ITERS=1
GB_INMODEL_GROUP_MAX_PASSES=3
GB_SEARCH_2_NUM_REPEAT_PROPOSALS=3
GB_SEARCH_2_INMODEL_CONVERGE_ITERS=5
GB_PE_RJ_FLIP_FRACTION=1
SOURCE_SEARCH_MAX_ROUNDS=2
SOURCE_SEARCH_CHECKS=1
NOISE_SEARCH_CHECKS=1
GB_SEARCH_NOISE_ITERS_PER_STEP=2
MAXLOGL_TOL=1e9
GB_PLATEAU_ITERS=1
GB_SEARCH_BAND_SHUTOFF_CONV_ITER=1
GB_SEARCH_BAND_SHUTOFF_LL_TOL=1e9
FSTAT_N_PER_AXIS=8
FSTAT_COMB_NSKY_MAX=32
FSTAT_COMB_NSKY_MIN=8
FSTAT_PEAKS_PER_BAND=5
NUM_ITERATIONS=14
GF_MONITOR_ITER=5
SOURCE_SEARCH_TOL=1e9
GB_FSTAT_REFIT_EVERY_PE=3
""".split("\n") if x)
env = dict(x.split("=", 1) for x in open(sys.argv[1]).read().split("\0") if "=" in x)
keep = ("PATH", "HOME", "PWD", "SHLVL", "_", "DUMP", "MOJITO_DATA_PATH", "MOJITO_INFO_PATH", "FILE_STORE_DIR", "STORE_DIR", "LD_LIBRARY_PATH")
env = {k: v for k, v in env.items() if k not in keep and not k.startswith(("SLURM", "GITHUB", "RUNNER", "I_MPI"))}
more = dict(x.split("=", 1) for x in sys.argv[3:])
os.environ.update({**env, **SMALL, **more})
out = sys.argv[2]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B3 = np.array([[1.0e-22, 7.45e-3, 1e-15, 0, 1.0, 0.6, 0.4, 1.5, 0.3], [0.7e-22, 7.56e-3, 1e-15, 0, 2.0, 1.0, 1.0, 4.0, -0.6],
               [1.2e-22, 7.68e-3, 1e-15, 0, 3.0, 2.3, 0.7, 2.7, 0.1]])

if os.environ.get("TRIAL_SHIFT"):    # the same three, at another frequency (mHz) and with other amplitudes
    B3[:, 2] *= (1 + float(os.environ["TRIAL_SHIFT"]) * 1e-3 / B3[:, 1]) ** (11 / 3)
    B3[:, 1] += float(os.environ["TRIAL_SHIFT"]) * 1e-3
B3[:, 0] *= [float(x) for x in os.environ.get("TRIAL_AMP", "1,1,1").split(",")]
spec = importlib.util.spec_from_file_location("combined_driver", os.path.join(ROOT, "scripts/fstat_proposal/run_combined_staged.py"))
d = importlib.util.module_from_spec(spec); sys.modules["combined_driver"] = d; spec.loader.exec_module(d)
spec = importlib.util.spec_from_file_location("rc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "canonical.py"))
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
old_build = d.build_fit


def build_fit():
    fit = old_build()
    fit.general.gb_injection_params = B3
    fit.general.t_start = fit.general.synthetic_t_start = 1.0e8    # inside the table of the foreground
    return fit


d.build_fit = build_fit
if os.environ.get("HOOK_OUT"):
    import hook
from lisatools.globalfit.recipe import Recipe

old_setup = Recipe.setup


def simple(move):
    """The plain attributes of a move, without arrays and the like."""
    rows = {}
    for k, v in sorted(vars(move).items()):
        if isinstance(v, (bool, int, float, str, type(None))) or (isinstance(v, (list, tuple, dict)) and len(repr(v)) < 400 and "object at" not in repr(v)):
            rows[k] = repr(v)[:400]
        elif not hasattr(v, "shape"):
            rows[k] = f"<{type(v).__name__}>"
    return rows


def walk(moves):
    for m in moves or ():
        m = m[0] if isinstance(m, tuple) else m
        yield m
        inner = getattr(m, "moves", None)
        if inner:
            yield from walk(inner)
        for name in ("inner_moves", "proposal_moves"):
            x = getattr(m, name, None)
            if isinstance(x, (list, tuple)):
                yield from walk(x)


def setup(self, *a, **k):
    r = old_setup(self, *a, **k)
    from mpi4py import MPI
    if MPI.COMM_WORLD.Get_rank() == 0:
        rows = {}
        for entry in self.recipe:
            step = entry["adjust"]
            for i, m in enumerate(walk(getattr(step, "moves", None))):
                name = getattr(m, "gf_move_name", None) or getattr(m, "name", None) or type(m).__name__
                rows[f"{entry['name']}/{i:02d}/{name}"] = {"class": type(m).__name__, **simple(m)}
            rows[f"{entry['name']}/step"] = simple(step)
        json.dump(rows, open(out, "w"), indent=1, sort_keys=True)
        print("MOVES WRITTEN", len(rows), flush=True)
    return r


Recipe.setup = setup
if os.environ.get("TRIAL_OLD_STORE"):    # synthetic data of October had no verification binaries; the mojito data always had them
    import lisatools.globalfit.run as run_module
    run_module.check_store_vgb_table = lambda *a, **k: None
# every cell that leaves the buffer: was there an accepted swap while it was in, and how far is the sampled change from the measured one
import lisatools.globalfit.moves.gbspecialstretch as g

cells, old_move_ll = open(os.path.join(os.path.dirname(out), "cells.jsonl"), "w"), g._ar_move_cell_ll


def move_ll(st, slot_new, *a, **k):
    flag = st.setdefault("swapped", np.zeros(len(st["ll0"]), bool))
    flag[slot_new[slot_new >= 0]] = True
    return old_move_ll(st, slot_new, *a, **k)


def opening(self, st, buffer_obj, slots, *a, **k):
    st.setdefault("swapped", np.zeros(len(st["ll0"]), bool))[slots] = False
    return old_open(self, st, buffer_obj, slots, *a, **k)


def finalize(self, st, buffer_obj, slots, ledger, counts):
    if len(slots):
        lls = buffer_obj.band_likelihoods(source_only=True)
        t, w, b = g.unpack_special_index(st["spec"][slots], self.nwalkers)
        mm = (lls[slots] - st["ll0"][slots]) - (ledger[t, w, b] - st["led0"][slots])
        n = counts[1][t, w, b] - st["rep0"][slots]
        beta = np.clip(np.asarray(st["band_temps"])[b, t], 1e-8, 1)
        for i in range(len(slots)):
            cells.write(json.dumps([self.name, int(t[i]), int(w[i]), int(b[i]), bool(st["swapped"][slots[i]]), float(mm[i]), int(n[i]), 0.05 / float(beta[i])]) + "\n")
        cells.flush()
    return old_finalize(self, st, buffer_obj, slots, ledger, counts)


old_open, old_finalize = g.GBSpecialBase._cell_ll_open, g.GBSpecialBase._cell_ll_finalize
g._ar_move_cell_ll, g.GBSpecialBase._cell_ll_open, g.GBSpecialBase._cell_ll_finalize = move_ll, opening, finalize
from mpi4py import MPI
from lisatools.globalfit.communication.ranks import install_mpi_abort_on_error
from lisatools.globalfit.monitor import rank as monitor_rank
import lisatools
if MPI.COMM_WORLD.Get_rank() == 0:
    print("lisatools", lisatools.__file__, "size", MPI.COMM_WORLD.Get_size(), flush=True)
comm = install_mpi_abort_on_error(MPI.COMM_WORLD)
try:
    rc_ = d.main()
    if not rc_:
        monitor_rank.finish_run_ranks()
except BaseException:
    sys.excepthook(*sys.exc_info())
    raise
sys.exit(rc_)
