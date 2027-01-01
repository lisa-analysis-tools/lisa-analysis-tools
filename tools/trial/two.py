"""two.py --out FILE SEED [KEY=VALUE ...]: the fit of tests/test_gb_two_groups_fit.py at infinite temperature; prints the three
numbers that it checks.  The test fixes its seed, so a repetition without another seed is the same chain again."""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "..", ".."))
import numpy as np
from lisatools.globalfit.stock.erebor.variants.gb_no_fg import GBNoForegroundGlobalFit as Fit
from tests.test_gb_two_groups_fit import RecoveryTest as T
seed, build = int(sys.argv[3]), Fit.build


def seeded(self, *args, **kwargs):
    self.general.random_seed = seed
    np.random.seed(seed)
    return build(self, *args, **kwargs)


Fit.build = seeded
T.ENV = dict(T.ENV, **dict(a.split("=", 1) for a in sys.argv[4:]))
T.setUpClass()
g = T.groups
for name, f, want in (("share", lambda x: (x[:, 2] < -0.5).mean(), 0.5), ("mass detached", lambda x: x[x[:, 2] > -0.5, 1].mean(), 0.55),
                      ("mass transferring", lambda x: x[x[:, 2] < -0.5, 1].mean(), 0.2)):
    c = np.array([f(g[g[:, 0] == k]) for k in np.unique(g[:, 0])])
    print(f"VALUE {name}: {c.mean():.4f} +- {c.std(ddof=1) / len(c) ** 0.5:.4f} (want {want})")
T.doClassCleanups()
