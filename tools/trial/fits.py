"""fits.py NAME OUT [--rows N] [--days D] [--start-truth] [KEY=VALUE ...] [block.field=python ...]

Runs one ready-made fit on synthetic data and prints, for every kind of source: the accepted share of its steps for each
temperature, of its births and deaths and of its swaps, the time of an iteration, and the largest memory.
OUT.json also holds every environment variable that the code asked for, with the default and the place (file:line), so
"does this fit reach the setting" is measured and not guessed.
"""
import argparse, collections, glob, json, os, re, resource, shutil, sys, tempfile, time, warnings

p = argparse.ArgumentParser()
p.add_argument("name"); p.add_argument("out"); p.add_argument("--rows", type=int, default=10)
p.add_argument("--drop", default="", help="branches to remove, e.g. emri,mbh")
p.add_argument("--keep", default="", help="the folder of the run is kept here")
p.add_argument("items", nargs="*")
a = p.parse_args()
env = [i.split("=", 1) for i in a.items if "." not in i.split("=", 1)[0]]
fields = [i.split("=", 1) for i in a.items if "." in i.split("=", 1)[0]]
for k, v in env:
    os.environ[k] = v

asked = collections.defaultdict(lambda: collections.Counter())
base = type(os.environ)
get0, item0, has0, set0 = base.get, base.__getitem__, base.__contains__, base.setdefault
depth = [0]


def note(name, default):
    name = name.decode() if isinstance(name, bytes) else str(name)
    f = sys._getframe(2)
    for _ in range(6):                      # the reader, not the helper that reads for it
        n = f.f_code.co_name
        if "env" in n or "knob" in n or n in ("get", "__getitem__", "getenv", "<lambda>", "_factory", "factory"):
            if f.f_back is None: break
            f = f.f_back
        else:
            break
    asked[name][(repr(default), f"{f.f_code.co_filename.split('site/')[-1].split('site-packages/')[-1]}:{f.f_code.co_name}")] += 1


def get(self, key, default=None):
    note(key, default)
    try:
        return item0(self, key)
    except KeyError:
        return default


def item(self, key):
    note(key, "<required>")
    return item0(self, key)


def has(self, key):
    note(key, "<is it set?>")
    return has0(self, key)


base.get, base.__getitem__, base.__contains__ = get, item, has

import numpy as np

t0 = time.time()
from lisatools.globalfit.stock import erebor

folder = a.keep or tempfile.mkdtemp()
fit = erebor.get_stock(a.name, data_mode="synthetic", num_iterations=a.rows, file_store_dir=folder, base_file_name="fit",
                       make_diagnostic_plots=False)
for b in filter(None, a.drop.split(",")):
    fit.remove_branch(b)
for k, v in fields:
    block, field = k.split(".", 1)
    target = getattr(fit, block)
    if not hasattr(target, field):
        raise SystemExit(f"no setting {k}")
    setattr(target, field, eval(v, {"np": np}))
print(fit.list_moves())
times = []
for model, state in fit.sample():
    times.append(time.time() - t0)
    n = {k: b.inds[0].sum(-1).tolist() for k, b in state.branches.items() if k in ("gb",)}
    print(f"{len(times) - 1} {times[-1]:.0f} s lnL", np.round(state.log_like[0], 1), n or "", flush=True)
mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6)
steps = np.diff(times)
print(f"RESULT {a.name} {' '.join(a.items)} | first iteration {times[0]:.0f} s, then {np.median(steps) if len(steps) else float('nan'):.2f} s | memory {mem:.2f} GB")

import lisatools, pandas as pd

pd.set_option("display.width", 250, "display.max_columns", 30)
run = lisatools.open_store(glob.glob(folder + "/*.h5")[0] if len(glob.glob(folder + "/*.h5")) == 1 else
                           [f for f in glob.glob(folder + "/*testing.h5")][0])
result = dict(name=a.name, items=a.items, times=times, memory=mem, lnl=np.array(run.log_like()).tolist(), accept={})
for b in run:
    try:
        t = run[b].acceptance(discard=min(2, a.rows // 3))
    except Exception as e:
        print(b, "has no counts:", str(e)[:150]); continue
    print(f"ACCEPT {b}\n{t.round(3)}", flush=True)
    result["accept"][b] = json.loads(t.to_json())
    result.setdefault("betas", {})
    try: result["betas"][b] = np.array(run[b].betas()).tolist()
    except Exception: pass
log = "".join(open(f, errors="replace").read() for f in glob.glob(folder + "/**/globalfit_run.log", recursive=True))
for pattern in (r"\[GB_ACCEPT[^\n]*", r"[^\n]*(?:ACCEPT|accept)[^\n]*(?:mbh|emri|sobbh|psd|galfor|sgwb)[^\n]*"):
    for l in re.findall(pattern, log)[-6:]:
        print("LOG", l[:420])
for l in [l for l in log.split("\n") if "WARNING" in l][:400]:
    l = re.sub(r"^[\d\-: ,]+", "", l)
    result.setdefault("warnings", []).append(l[:400])
for l, n in collections.Counter(re.sub(r"[\d.e+-]+", "#", w) for w in result.get("warnings", [])).most_common(25):
    print("WARN", n, l[:260])
result["log"] = log if len(log) < 3e6 else log[:1500000] + "\n...\n" + log[-1500000:]
result["asked"] = {k: [[d, w, n] for (d, w), n in v.items()] for k, v in asked.items()}
json.dump(result, open(a.out, "w"))
if not a.keep:
    shutil.rmtree(folder, ignore_errors=True)
