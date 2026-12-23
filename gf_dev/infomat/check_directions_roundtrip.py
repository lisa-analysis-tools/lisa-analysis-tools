"""CPU check: can the matrix found along refined directions go back to the sampling basis and through the existing
steps of InfoMatrixGenerator (prior precision, temperatures, inverse) without losing the weak direction?

On the chain of EMRI source 7; no waveform is called.

    CUDA_VISIBLE_DEVICES= python gf_dev/infomat/wt_python.py gf_dev/infomat/check_directions_roundtrip.py
"""
import os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np
from eryn.backends import HDFBackend
from ereborpriors.stock.mojitolight import EMRIPrior
from lisatools.diagnostic import covariance
from lisatools.globalfit.infomatrix import InfoMatrixGenerator
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infomat_directions import compare_covariances

CHAIN = "/data/asantini/globalfit/erebor_org_setup/mojito_runs/test_emri_psd_runtime_act_ensemble_parameter_estimation_main.h5"
chain = HDFBackend(CHAIN, name="global_fit").get_chain(discard=100, temp_index=0)["emri"]
samples = chain[..., 0, :].reshape(-1, chain.shape[-1])
C = np.cov(samples, rowvar=False)
sigma = np.sqrt(np.diag(C))
lam, V = np.linalg.eigh(C / np.outer(sigma, sigma))
D = (sigma[:, None] * V) * np.sqrt(lam)          # columns: principal axes, one sigma long -> info_u = identity
print("raw covariance eigenvalue ratio %.1e, unit-diagonal %.1e" % (np.linalg.eigvalsh(C)[0] / np.linalg.eigvalsh(C)[-1], lam[0] / lam[-1]))

prior = EMRIPrior.prior_factory()
P = InfoMatrixGenerator(prior).prior_precision
print("prior sigma / posterior sigma, smallest and largest: %.1e %.1e" % ((1 / np.sqrt(P) / sigma).min(), (1 / np.sqrt(P) / sigma).max()))

rng = np.random.default_rng(0)
for label, info_u in (("exact", np.eye(12)), ("1e-3 noise", np.eye(12) + (lambda n: 0.5 * (n + n.T))(1e-3 * rng.standard_normal((12, 12))))):
    truth = D @ np.linalg.inv(info_u) @ D.T                     # what the dev route returns today
    Dinv = np.linalg.inv(D)
    info_x = Dinv.T @ info_u @ Dinv                              # back to the sampling basis, float64
    info_x = 0.5 * (info_x + info_x.T)
    for beta in (1.0, 1e-2, 1e-4):
        # route A: the generator's existing step, in the sampling basis
        a = covariance(info_mat=beta * info_x, prior_precision=P)
        # route B: everything in the directions' coordinates, mapped back last
        b = D @ np.linalg.inv(beta * info_u + D.T @ (P[:, None] * D)) @ D.T
        _, lo, hi = compare_covariances(a, b)
        _, lo_t, hi_t = compare_covariances(a, truth / beta)
        print(f"{label:10s} beta {beta:7.0e}: sampling-basis route against directions route {lo:.9f} to {hi:.9f}; against the matrix alone {lo_t:.6f} to {hi_t:.6f}")
    draws = np.random.default_rng(1).multivariate_normal(samples.mean(0), covariance(info_mat=info_x, prior_precision=P), size=200000)
    _, lo, hi = compare_covariances(np.cov(draws, rowvar=False), truth)
    print(f"{label:10s} 200000 draws from the sampling-basis covariance against the target: {lo:.4f} to {hi:.4f}")
