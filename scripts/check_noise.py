"""<h|h> with every kind of noise matrix, and the noise likelihood of the noise move with time modulation and extra components."""
import os
import sys
import tempfile
import numpy as np
os.environ.update(USE_GPU="0", MAKE_DIAGNOSTIC_PLOTS="0", FILE_STORE_DIR=tempfile.mkdtemp())
sys.path.insert(0, "lat/tests")
from lisatools import sensitivity as S
from lisatools.detector import sangria
from lisatools.diagnostic import inner_product, batched_residual_full_source_and_noise_likelihoods as like
from lisatools.domains import FDSettings, FDSignal, WDMSettings, WDMSignal

out, rng = {}, np.random.default_rng(11)
new = hasattr(S, "_sym3x3_det_inv")
fd = FDSettings(N=2001, df=1e-5, min_freq=1e-4, max_freq=2e-2, force_backend="cpu")
fd0 = FDSettings(N=2001, df=1e-5, force_backend="cpu")                         # with the bin at zero frequency
wdm = WDMSettings(64, 128, 20.0, min_freq=5e-4, max_freq=2e-2, force_backend="cpu")
ltts = 8.3 + np.array([0.0, 0.03, -0.05, 0.02, 0.01, -0.04])
ua = lambda s: S.CompositeSensitivityMatrix(s, [S.UnequalArmInstrumentNoise(ltts=ltts, model=sangria)])  # noqa: E731


def hermitian(s, n):
    a = rng.normal(size=(n, n) + tuple(s.basis_shape_active)) + 1j * rng.normal(size=(n, n) + tuple(s.basis_shape_active))
    return np.einsum("ik...,jk...->ij...", a, a.conj()) * 1e-40


for sn, s, sig in (("FD", fd, FDSignal), ("FD with f=0", fd0, FDSignal), ("WDM", wdm, WDMSignal)):
    mats = {"XYZ1": S.XYZ1SensitivityMatrix(s, model="sangria"), "XYZ2": S.XYZ2SensitivityMatrix(s, model="sangria"), "AET2": S.AET2SensitivityMatrix(s, model="sangria"),
            "one curve": S.LISASensSensitivityMatrix(s, 3, model="sangria") if sn == "FD" else None}
    try:
        mats["unequal arms"] = ua(s)
    except Exception as e:
        print(sn, "unequal arms:", type(e).__name__, str(e)[:200])
    for n in (2, 3, 4):
        h = hermitian(s, n)
        mats[f"random {n}"] = S.SensitivityMatrix(s, h if sn != "WDM" else h.real)
    for mn, m in mats.items():
        if m is None: continue
        n = m.shape[0] if len(m.channel_shape) == 2 else 3
        C = np.asarray(m.invC)
        if len(m.channel_shape) == 2:
            a = np.abs(C - C.conj().swapaxes(0, 1)); d = np.sqrt(np.abs(np.einsum("ii...,jj...->ij...", C, C))); print(f"{sn:12s} {mn:14s} complex {np.iscomplexobj(C)} largest imaginary part {np.nanmax(np.abs(C.imag) / np.where(d > 0, d, 1)):.1e} not Hermitian {np.nanmax(a / np.where(d > 0, d, 1)):.1e}")
        for batch in ((), (3,)):
            x = rng.normal(size=batch + (n,) + tuple(s.basis_shape_active)) * 1e-20
            if sn != "WDM": x = x + 1j * rng.normal(size=x.shape) * 1e-20
            h = sig(x, s); k = f"{sn} {mn} {batch}"
            for cx in (False, True):
                try:
                    out[f"{k} complex={cx}"] = np.atleast_1d(np.asarray(inner_product(h, h, psd=m, complex=cx)))
                    out[f"{k} complex={cx} with a copy"] = np.atleast_1d(np.asarray(inner_product(h, sig(x.copy(), s), psd=m, complex=cx)))
                except Exception as e:
                    print(k, cx, type(e).__name__, str(e)[:120])

# the noise move: matrices of a real (small) fit, then with a modulation in time and an extra component
import test_psd_move_batched as T
from eryn.state import BranchSupplemental
case = T.BatchedMoveStockParityTest("test_symmetric_inverse")
for variant, sampled in (("noise_only", ("psd", "galfor")), ("noise_sgwb", ("psd", "galfor", "sgwb"))):
    for method in ("fold", "layer_calibrated"):
        os.environ["WDM_PSD_METHOD"] = method
        try:
            curr, state, acs, make, _ = case._fixture(variant=variant, sampled=sampled)
            move = make(psd_batch=True); assert move._batched_route_ready(), move._batch_route_reason
            rt = move._batch_device_runtime(None); st = rt["settings"]; shape = tuple(st.basis_shape_active); nt = shape[-1]
            nb = len(acs); phys = {"psd": np.stack([np.array([1.5e-11, 3e-15]) * (1 + 0.1 * rng.normal(size=2)) for _ in range(nb)])}
            tf = {"galfor": move.galfor_transform_fn, "sgwb": move.sgwb_transform_fn}
            co = {k: np.asarray(move._work_branch(state, k).coords)[0, :, 0] for k in sampled}
            for k in ("galfor", "sgwb"):
                phys[k] = np.stack([np.asarray(move._to_physical(tf[k], r), dtype=float) for r in co[k]]) if k in sampled else None
            sym = lambda *tail: (lambda a: a @ a.transpose(0, 1, 3, 2) if a.ndim == 4 else a @ a.T)(rng.normal(size=tail + (3, 3)) if not tail else rng.normal(size=(1,) + tail + (3, 3)))  # noqa: E731
            m2 = sym(); m3 = np.moveaxis(sym(nt)[0], 0, -1)
            extra = np.asarray(rt["B_oms"]) * 1e-23 * (1 + 0.1 * rng.uniform(size=shape))
            for name, mod, ex in (("as it is", rt["galfor_mod"], rt["extra_covs"]), ("constant modulation", m2, []), ("modulated in time", m3, [extra])):
                r2 = dict(rt, galfor_mod=mod, extra_covs=ex)
                if new: print(variant, method, name, "upper:", all(move._is_real_symmetric(m, np) for m in (rt["B_oms"], rt["B_acc"], mod, rt["sgwb_mod"], *ex)))
                move._batch_runtime[None] = r2
                out[f"noise {variant} {method} {name}"] = move._score_split_batch(0, None, np.arange(nb), phys["psd"], phys["galfor"], phys["sgwb"])
                if new:
                    r2["upper"] = False
                    out[f"noise {variant} {method} {name}, nine pairs"] = move._score_split_batch(0, None, np.arange(nb), phys["psd"], phys["galfor"], phys["sgwb"])
                else:
                    out[f"noise {variant} {method} {name}, nine pairs"] = out[f"noise {variant} {method} {name}"]
        except Exception as e:
            import traceback; traceback.print_exc()
np.savez_compressed(sys.argv[1], **out)
print(len(out), "arrays")
