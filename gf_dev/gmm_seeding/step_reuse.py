"""Are the derivative steps of the first mode of an MBH source good for its other modes?

Through the run's own path: the mbh block of mojito_input/mojito_run_2 (its waveform, prior, ``info_matrix``
settings and ``fallback_spread``), built alone on one card, seeded from ONE search candidate with
``multimodal: true``. Nothing is sampled.

* reused: ``interface.info_matrix_covariances`` on the candidate's modes, as the seeding calls it: the generator
  estimates the steps at the source's first mode and reuses them at the others;
* own: the same generator settings with ``clear(leaf)`` before every mode: steps estimated at the mode itself.

Per mode: both sets of steps, the diagonal of the information matrix and its 1-sigma widths (before the cap, no
prior term), and the seeding covariances themselves (cap and prior precision in): their 1-sigma widths and the
widest / narrowest direction of the reused one in units of the own one. Modes whose covariance fails with the
reused steps are listed (in a run they take ``fallback_spread`` and show up in ``fallback_leaves``).

    python gf_dev/infomat/wt_python.py gf_dev/gmm_seeding/step_reuse.py <card> [candidate file] [work folder]

The card is the ONLY one made visible (CUDA_VISIBLE_DEVICES, set before cupy / JAX / lisatools are imported).
On a shared card another job can fill the memory, which aborts the response kernel (and the process): the work
is done in a child process, every finished piece is kept in <work folder>/progress.pkl, and the child is started
again (up to 8 times) until all of it is there. Each generator call waits for ``NEED_GIB`` of free memory.
"""

import os
import sys
import tempfile
import time
from pathlib import Path

ARGS = [arg for arg in sys.argv[1:] if arg != "--child"]
if not ARGS or not ARGS[0].isdigit():
    sys.exit(__doc__)
ROOT = Path(__file__).resolve().parents[2]
NAME = ARGS[1] if len(ARGS) > 1 else "candidate_0_18.npy"
WORK = Path(ARGS[2] if len(ARGS) > 2 else tempfile.mkdtemp(prefix="step_reuse_")).absolute()
TAG = "STEPS"

if "--child" not in sys.argv:
    import subprocess

    command = [sys.executable, str(ROOT / "gf_dev" / "infomat" / "wt_python.py"), str(Path(__file__).resolve()),
               ARGS[0], NAME, str(WORK), "--child"]
    for attempt in range(1, 9):
        code = subprocess.run(command).returncode
        if code == 0:
            sys.exit(0)
        print(f"{TAG} attempt {attempt} ended with code {code}; what is finished is kept, starting again in 120 s",
              flush=True)
        time.sleep(120)
    sys.exit(f"{TAG} gave up after 8 attempts")

os.environ["CUDA_VISIBLE_DEVICES"] = ARGS[0]  # before any GPU library: the other cards must stay untouched
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # a shared card: JAX takes what it uses, not 75 % of it

import copy  # noqa: E402
import logging  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402

RUN = ROOT / "mojito_input" / "mojito_run_2"
CANDIDATES = Path("/data/asantini/globalfit/erebor_org_setup/search_results/mbh/candidates_with_multimodality")
PROGRESS = WORK / "progress.pkl"
NEED_GIB = 30.0  # free memory on the card before a generator call starts
LEAF = 0
KEPT = ("eps", "info_matrix", "condition", "time", "extents", "capped", "estimated")

from lisatools.globalfit.stock.l2d.io import RunConfig, read_yaml  # noqa: E402
from lisatools.globalfit.stock.l2d.load_settings import build_curr_info  # noqa: E402

logging.basicConfig(level=logging.WARNING)
logging.getLogger("lisatools.globalfit.searches").setLevel(logging.INFO)
np.set_printoptions(linewidth=240, formatter={"float_kind": lambda value: f"{value:.3g}"})

# ---- the run: mojito_run_2's global settings and mbh block, one card, one source, the one candidate
(WORK / "candidates").mkdir(parents=True, exist_ok=True)
(WORK / "out").mkdir(exist_ok=True)
shutil.copy(CANDIDATES / NAME, WORK / "candidates" / NAME)
raw = read_yaml(RUN / "global.yaml")
raw["run"].update(name="step_reuse", output_dir=str(WORK / "out"), submission_dir=None, defer_posteriors=[])
raw["compute"]["gpus"] = [0]  # the one visible card
raw["data"]["source_types"] = ["mbhb"]  # the data is not used: only its grid
raw["data"]["source_ids"] = {"mbhb": [0]}  # one leaf
block = read_yaml(RUN / "blocks" / "mbh.yaml")
block["search"].update(search_path=str(WORK / "candidates"), multimodal=True)
raw["blocks"] = {"mbh": block}
cfg = RunConfig.model_validate(raw, context={"run_dir": WORK})
print(f"{TAG} building the mbh block of {RUN.name} on card {ARGS[0]} in {WORK}", flush=True)
curr = build_curr_info(cfg)

import cupy  # noqa: E402

import lisatools  # noqa: E402

print(f"{TAG} lisatools from {lisatools.__file__}; visible cards: {cupy.cuda.runtime.getDeviceCount()}", flush=True)
general, info = curr.general_info, curr.source_info["mbh"]
interface, generator = info.search_interface, info.info_matrix_gen
cupy.cuda.runtime.setDevice(general.gpus[0])
basis = list(interface.sampling_basis)
print(f"{TAG} search: multimodal {interface.multimodal}, spread {interface.spread}, fallback "
      f"{interface.fallback_spread is not None}; generator: distance_cap {generator.distance_cap}, "
      f"eps_every {generator.eps_every}, more_accurate {generator.more_accurate}")

points = interface.wrap_periodic(interface.read_samples_from_file(curr))  # (1, num_modes, num_dim)
modes = [int(mode) for mode in np.flatnonzero(interface.mode_mask(points)[LEAF])]
print(f"{TAG} {NAME}: {len(modes)} modes; basis {basis}")
for mode in modes:
    print(f"{TAG} mode {mode} point {points[LEAF, mode]}")

progress = pickle.loads(PROGRESS.read_bytes()) if PROGRESS.exists() else dict(own={})
print(f"{TAG} already done: reused {'reused' in progress}, own modes {sorted(progress['own'])}", flush=True)


def save():
    PROGRESS.with_suffix(".tmp").write_bytes(pickle.dumps(progress))
    os.replace(PROGRESS.with_suffix(".tmp"), PROGRESS)


def memory(label):
    """Give back this process's unused blocks, then wait for room on the card (another job may fill it)."""
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()
    waited = 0
    while True:
        free, total = cupy.cuda.runtime.memGetInfo()
        if free >= NEED_GIB * 2**30 or waited >= 3600:
            break
        if waited % 300 == 0:
            print(f"{TAG} {label}: {free / 2**30:.1f} GiB free on the card, waiting for {NEED_GIB:.0f}", flush=True)
        time.sleep(20)
        waited += 20
    print(f"{TAG} {label}: card {(total - free) / 2**30:.1f} GiB used of {total / 2**30:.0f} (all jobs); this "
          f"process holds {cupy.get_default_memory_pool().total_bytes() / 2**30:.1f} GiB in its cupy pool", flush=True)


class Recorder:
    """The generator, keeping ``last`` (or the error) of every call, and waiting for memory before each."""

    def __init__(self, gen):
        self.gen, self.calls = gen, []

    def __call__(self, *args, **kwargs):
        memory(f"reused call {len(self.calls)}")
        try:
            cov = self.gen(*args, **kwargs)
        except Exception as error:
            self.calls.append(dict(error=f"{type(error).__name__}: {error}"))
            raise
        self.calls.append({key: self.gen.last[key] for key in KEPT})
        return cov

    @property
    def last(self):
        return self.gen.last


def widths(info_matrix):
    """1-sigma widths of an information matrix (no prior term), inverted with a unit diagonal."""
    scale = np.sqrt(np.diag(info_matrix))
    return np.sqrt(np.diag(np.linalg.inv(info_matrix / np.outer(scale, scale)))) / scale


# ---- reused: the seeding's own call (steps of the first mode at every mode)
own_generator = copy.copy(generator)  # same settings and prior precisions, its own step caches
own_generator._steps_cache, own_generator._steps_cache_proposal, own_generator.last = {}, {}, {}
if "reused" not in progress:
    recorder = info.info_matrix_gen = Recorder(generator)
    start = time.perf_counter()
    covs = interface.info_matrix_covariances(curr, points, np.ones(1))[0, LEAF]  # (num_modes, ndim, ndim)
    progress["reused"] = dict(covs=covs, calls=dict(zip(modes, recorder.calls)), seconds=time.perf_counter() - start,
                              fallback=list(interface.fallback_leaves))
    save()
reused = progress["reused"]
print(f"{TAG} reused: {reused['seconds']:.0f} s; fallback (leaf, mode): {reused['fallback']}; steps estimated at "
      f"modes: {[mode for mode, call in reused['calls'].items() if call.get('estimated')]}; seconds per mode: "
      f"{[round(call.get('time', float('nan'))) for call in reused['calls'].values()]}", flush=True)

# ---- own: steps estimated at every mode
psd = general.sensitivity_backend("info_matrix", **general.fixed_psd_kwargs)
grid = general.input_data_residual_array.settings
for mode in modes:
    if mode in progress["own"]:
        continue
    memory(f"own mode {mode}")
    own_generator.clear(LEAF)
    try:
        cov = own_generator(points[LEAF, mode], info.signal_gen, psd, grid, leaf=LEAF, betas=np.ones(1), cap=True)[0]
    except Exception as error:
        progress["own"][mode] = dict(error=f"{type(error).__name__}: {error}")
    else:
        progress["own"][mode] = dict(cov=cov, **{key: own_generator.last[key] for key in KEPT})
    save()
    print(f"{TAG} own mode {mode} done", flush=True)

# ---- the comparison
results, failed, worst = {}, [], dict(diag=0.0, sigma=0.0, seed=0.0, direction=0.0)
for mode in modes:
    own, call = progress["own"][mode], reused["calls"][mode]
    for which, entry in (("own", own), ("reused", call)):
        if "error" in entry:
            print(f"{TAG} mode {mode} {which.upper()} STEPS FAILED: {entry['error']}")
            failed.append((mode, which))
    if "error" in own or "error" in call:
        continue
    print(f"{TAG} mode {mode} own steps    {own['eps']}  ({own['time']:.0f} s, condition {own['condition']:.2e}, "
          f"{own['capped']} directions capped)")
    diag = np.diag(call["info_matrix"]) / np.diag(own["info_matrix"])
    sigma = widths(call["info_matrix"]) / widths(own["info_matrix"])
    seed = np.sqrt(np.diag(reused["covs"][mode]) / np.diag(own["cov"]))
    # the reused seeding covariance in units of the own one: width ratios along its principal directions
    directions = np.sqrt(scipy.linalg.eigh(reused["covs"][mode], own["cov"], eigvals_only=True))
    results[mode] = dict(point=points[LEAF, mode], eps_own=own["eps"], eps_reused=call["eps"], diag=diag, sigma=sigma,
                         seed=seed, directions=directions, capped=(call["capped"], own["capped"]),
                         cov_reused=reused["covs"][mode], cov_own=own["cov"],
                         info_reused=call["info_matrix"], info_own=own["info_matrix"])
    print(f"{TAG} mode {mode} steps reused / own                    {call['eps'] / own['eps']}")
    print(f"{TAG} mode {mode} information diagonal reused / own     {diag}")
    print(f"{TAG} mode {mode} sigma (no cap, no prior) reused / own {sigma}")
    print(f"{TAG} mode {mode} seeding sigma reused / own            {seed}  (capped directions: reused "
          f"{call['capped']}, own {own['capped']})")
    print(f"{TAG} mode {mode} seeding widths along principal directions, reused / own: "
          f"{directions.min():.3f} to {directions.max():.3f}", flush=True)
    if mode != modes[0]:
        worst["diag"] = max(worst["diag"], float(np.abs(diag - 1).max()))
        worst["sigma"] = max(worst["sigma"], float(np.abs(sigma - 1).max()))
        worst["seed"] = max(worst["seed"], float(np.abs(seed - 1).max()))
        worst["direction"] = max(worst["direction"], float(np.abs(directions - 1).max()))

out = Path(__file__).with_name(f"step_reuse_{Path(NAME).stem}.npz")
np.savez(out, basis=basis, modes=modes, **{f"mode{m}_{k}": v for m, r in results.items() for k, v in r.items()})
print(f"{TAG} over the modes after the first, largest |ratio - 1|: information diagonal {worst['diag']:.2e}, "
      f"sigma {worst['sigma']:.2e}, seeding sigma {worst['seed']:.2e}, seeding principal widths {worst['direction']:.2e}")
print(f"{TAG} failed (mode, which steps): {failed}; saved {out}")
