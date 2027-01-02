import sys, numpy as np
sys.path.insert(0, "../LISAanalysistools/tests")
import test_mbh_paths_accuracy as T
H = T.HOUR
for tm in (26.3 * H, 26.3 * H + 1.567):
    c = T._Case([1.0e6, 5.0e5, 0.5, 0.3, 1.0e4, 1.0, np.pi / 3, 0.5, 1.5, 0.3, tm], dt=5.0, hours=36)
    a, b = c.path_a(), c.path_b()
    root = None
    inv = np.moveaxis(np.real(np.asarray(c.noise.invC)), (0, 1), (-2, -1))
    root = np.linalg.cholesky(inv)
    def w(h): return np.einsum("ftji,jft->ift", root, np.asarray(c.pixels(h).arr))
    ref = np.sum(w(c.filtered) ** 2)
    for name, d in (("A-F", a - c.filtered), ("B-F", b - c.filtered), ("B-S", b - c.sampled), ("S-F", c.sampled - c.filtered)):
        e = np.sum(w(d) ** 2, axis=(0, 1)) / ref * 0.5e6
        print(tm, name, "total %.2e" % e.sum(), "by pixel:", " ".join("%d:%.0e" % (i + c.wdm.ind_min_t, v) for i, v in enumerate(e)))
    for name, d in (("A-F", a - c.filtered), ("B-S", b - c.sampled)):
        print(name, "max per hour / max", " ".join("%.0e" % v for v in np.abs(d).reshape(3, -1, 720).max(axis=(0, 2)) / np.abs(c.sampled).max()))
