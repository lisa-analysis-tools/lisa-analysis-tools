"""Where do two runs of the source on ranks begin to differ? Rows of their stores, one by one."""
import os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, h5py
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
env = {**os.environ, "PYTHONPATH": os.pathsep.join([root, *filter(None, [os.environ.get("PYTHONPATH")])])}
def run(folder, *parts):
    for n, seed in parts:
        r = subprocess.run(["mpiexec", "--oversubscribe", "-n", "3", sys.executable, "-W", "ignore", root + "/tests/test_restart.py", "rank", "source", folder, str(n), str(seed)], capture_output=True, text=True, cwd=root, env=env)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith("testing.h5")][0]
def compare(name, a, b):
    with h5py.File(a) as fa, h5py.File(b) as fb:
        ga, gb = fa["global_fit/sub_backend/line"], fb["global_fit/sub_backend/line"]
        for row in range(12):
            bad = []
            for key in sorted(ga):
                x, y = ga[key][row], gb[key][row]
                if x.dtype.kind == "f":
                    d = np.nanmax(np.abs(x - y)) if x.size else 0
                    if d > 0: bad.append(f"{key} {d:.1e}" + (" walkers " + str(sorted(set(np.nonzero(x != y)[1].tolist()))) if key == "chain" else ""))
                elif not np.array_equal(x, y): bad.append(key)
            print(f"  {name} row {row}:", bad or "the same bits", flush=True)
with tempfile.TemporaryDirectory() as d:
    whole = run(d + "/whole", (12, 1))
    compare("again", whole, run(d + "/again", (12, 1)))
    compare("6 + 6", whole, run(d + "/parts", (6, 1), (6, 77)))
    compare("7 + 5", whole, run(d + "/other", (7, 1), (5, 77)))
