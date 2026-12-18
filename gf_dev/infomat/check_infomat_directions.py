"""CPU check of infomat_directions.py: a toy with a known covariance, the EMRI directions on the chain, and a
rehearsal of the EMRI test with a stand-in waveform.

    CUDA_VISIBLE_DEVICES= python check_infomat_directions.py

The toy is a four-parameter packet seen through a nearly singular linear mixing of its parameters (smallest
eigenvalue of the unit-diagonal information matrix about 1e-7), with a pseudo-random phase error on every waveform
that stands in for the noise of a trajectory integrator. Its true covariance is known from the clean packet.
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from lisatools import domains
from lisatools.diagnostic import covariance, info_matrix, inner_product
from lisatools.sensitivity import SensitivityMatrix

import infomat_directions as idir

N_FREQ, DF = 2049, 1.0 / (4096 * 5.0)
SNR, PHASE_NOISE = 50.0, 1e-4
CHAIN = "/data/asantini/globalfit/erebor_org_setup/mojito_runs/test_emri_psd_runtime_act_ensemble_parameter_estimation_main.h5"


def variance_ratios(cov, truth):
    """Smallest and largest variance ratio of ``cov`` to ``truth`` over all directions."""
    sigma = np.sqrt(np.diag(truth))
    values, vectors = np.linalg.eigh(truth / np.outer(sigma, sigma))
    whiten = (vectors / np.sqrt(values)).T / sigma
    ratios = np.linalg.eigvalsh(whiten @ cov @ whiten.T)
    return ratios[0], ratios[-1]


def toy():
    settings = domains.FDSettings(N_FREQ, DF, force_backend="cpu")
    freqs = np.arange(N_FREQ) * DF
    psd = SensitivityMatrix(settings, [1.0 + (freqs / 0.02) ** 2] * 2)
    kwargs = dict(inner_product_kwargs=dict(psd=psd))

    def packet(amp, f0, phi, tc):
        one = amp * np.exp(-0.5 * ((freqs - f0) / 2e-3) ** 2) * np.exp(1j * (phi - 2 * np.pi * freqs * tc))
        return domains.FDSignal(np.stack([one, 0.5j * one]), settings)

    theta0 = np.array([1.0, 0.03, 0.4, 20.0])
    unit = packet(*theta0)
    theta0[0] = SNR / np.sqrt(inner_product(unit, unit, psd=psd))

    # the clean packet in its own parameters: the truth
    info_theta = info_matrix(np.array([1e-4 * theta0[0], 1e-7, 1e-4, 1e-3]), packet, theta0, **kwargs)
    cov_theta = covariance(info_mat=info_theta, precision=True)

    # x: a nearly singular mixing of the packet parameters, theta = theta0 + mixing @ x
    rng = np.random.default_rng(11)
    left, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    right, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    mixing = (left * np.array([1.0, 0.1, 0.01, 3e-4])) @ right.T / np.sqrt(np.diag(info_theta))[:, None]
    unmix = np.linalg.inv(mixing)
    truth = unmix @ cov_theta @ unmix.T
    info_x = mixing.T @ info_theta @ mixing
    diag = np.sqrt(np.diag(info_x))
    print(f"toy: SNR {SNR:.0f}, smallest eigenvalue of the unit-diagonal information matrix in x {np.linalg.eigvalsh(info_x / np.outer(diag, diag))[0]:.1e}")

    weights = rng.standard_normal(4)
    calls = [0]

    def noisy(*x):
        calls[0] += 1
        x = np.asarray(x)
        clean = packet(*(theta0 + mixing @ x))
        jitter = PHASE_NOISE * np.sin(1e9 * np.sum(weights * x / np.sqrt(np.diag(truth))))
        return domains.FDSignal(clean.arr * np.exp(1j * jitter), settings)

    point = np.zeros(4)

    def report(label):
        def show(number, result):
            low, high = variance_ratios(result["cov"], truth)
            print(f"   {label}, pass {number}: smallest eigenvalue in its directions {result['smallest_eigenvalue']:.1e}, "
                  f"step change {result['step_change']:.1e}, variance ratio to the truth {low:.3f} to {high:.3f}, {calls[0]} waveforms")
        return show

    results = idir.refine(noisy, point, passes=4, report=report("plain axes, refined"), **kwargs)
    low, high = variance_ratios(results[-1]["cov"], truth)
    assert 0.97 < low and high < 1.03, (low, high)
    first = variance_ratios(results[0]["cov"], truth)
    assert not (0.97 < first[0] and first[1] < 1.03), f"the plain axes were expected to fail in this toy, got {first}"

    # the packet's own parameters as starting directions: much better than the plain axes, still correlated
    # (phase against time shift), so one more pass is taken
    calls[0] = 0
    own = idir.refine(noisy, point, directions=unmix, starts=np.full(4, 1e-3), passes=3, report=report("packet parameters"), **kwargs)
    low, high = variance_ratios(own[-1]["cov"], truth)
    assert len(own) == 2 and 0.97 < low and high < 1.03, (len(own), low, high)

    # a prior that cuts close to the point: the stencils must stay inside, and the answer must not change
    class Box:
        def logpdf(self, points):
            return np.where(np.all(np.abs(points) < 2.0 * np.sqrt(np.diag(truth)), axis=1), 0.0, -np.inf)

    boxed = idir.refine(noisy, point, passes=4, prior=Box(), **kwargs)
    low, high = variance_ratios(boxed[-1]["cov"], truth)
    print(f"   with a prior two sigma wide around the point: variance ratio to the truth {low:.3f} to {high:.3f} after {len(boxed)} passes")
    assert 0.95 < low and high < 1.05, (low, high)
    print("toy: OK")


def emri():
    if not os.path.exists(CHAIN):
        print("EMRI check skipped: chain file not found")
        return
    from eryn.backends import HDFBackend
    from ereborpriors.stock.mojitolight import EMRIPrior

    backend = HDFBackend(CHAIN, name="global_fit")
    chain = backend.get_chain(discard=100, temp_index=0)["emri"]
    logl = backend.get_log_like(discard=100, temp_index=0).flatten()
    samples = chain[..., 0, :].reshape(-1, chain.shape[-1])
    prior = EMRIPrior.prior_factory()
    container = prior.get_transforms()
    traj = EMRIPrior.prior_factory(sample_final_quantities=True).traj
    point = samples[int(np.argmax(logl))]

    epochs = idir.emri_epochs(point, container, traj, t_data=1.95)
    directions = idir.jacobian_directions(lambda x: idir.emri_measured_coordinates(x, container, traj, epochs), point)
    u = (samples - point) @ np.linalg.inv(directions).T

    def smallest(x):
        info = np.linalg.inv(np.corrcoef(x, rowvar=False))
        diag = np.sqrt(np.diag(info))
        return np.linalg.eigvalsh(info / np.outer(diag, diag))[0]

    print(f"EMRI: epochs {epochs[0]:.3f} and {epochs[1]:.3f} yr; smallest eigenvalue on the chain: plain axes {smallest(samples):.2e}, "
          f"measured-quantities directions {smallest(u):.2e}")
    assert smallest(u) > 1e-3
    sigma_ratio, low, high = idir.compare_with_samples(np.cov(samples, rowvar=False), samples)
    assert np.allclose(sigma_ratio, 1.0) and abs(low - 1) < 1e-6 and abs(high - 1) < 1e-6, (low, high)
    try:
        idir.emri_epochs(point, container, traj, t_data=1.0)
    except NotImplementedError as error:
        print("EMRI: a plunge after the end of the data is refused:", str(error)[:60], "...")
    else:
        raise AssertionError("a plunge after the end of the data should be refused")
    print("EMRI: OK")


def rehearsal(phase_noise=1e-4):
    """``run_emri_test`` with the real prior, transforms, chain and trajectory code, and a stand-in waveform: a
    linear signal whose information matrix is the inverse of the chain covariance, plus a carrier of SNR 40 with
    a pseudo-random phase error. The right answer is then the chain covariance itself."""
    if not os.path.exists(CHAIN):
        print("rehearsal skipped: chain file not found")
        return
    import tempfile

    from eryn.backends import HDFBackend
    from ereborpriors.stock.mojitolight import EMRIPrior
    from lisatools.utils.constants import YRSID_SI

    backend = HDFBackend(CHAIN, name="global_fit")
    chain = backend.get_chain(discard=100, temp_index=0)["emri"]
    logl = backend.get_log_like(discard=100, temp_index=0).flatten()
    samples = chain[..., 0, :].reshape(-1, chain.shape[-1])
    prior = EMRIPrior.prior_factory()
    container = prior.get_transforms()
    point = samples[int(np.argmax(logl))]

    cov = np.cov(samples, rowvar=False)
    sigma = np.sqrt(np.diag(cov))
    values, vectors = np.linalg.eigh(cov / np.outer(sigma, sigma))
    whiten = (vectors / np.sqrt(values)).T / sigma

    size, df = 64, 1e-3
    settings = domains.FDSettings(size, df, force_backend="cpu")
    psd = SensitivityMatrix(settings, [np.ones(size)] * 2)
    weights = np.random.default_rng(3).standard_normal(len(point))

    class StandIn:
        waveform_t0 = 0.0

        class domain_settings:
            t_end = 1.95 * YRSID_SI

        def get_signals_for_residuals(self, *physical, **kwargs):
            x = container.both_inverse_transforms(np.asarray(physical, dtype=float)[None, :])[0]
            white = whiten @ (x - point)
            arr = np.zeros((2, size), dtype=complex)
            arr[0, 1:1 + len(white)] = white / np.sqrt(4 * df)
            jitter = phase_noise * np.sin(1e9 * np.sum(weights * white))
            arr[1, 20] = 40.0 / np.sqrt(4 * df) * np.exp(1j * jitter)
            return domains.FDSignal(arr, settings)

    with tempfile.TemporaryDirectory() as folder:
        out = idir.run_emri_test(
            StandIn(), container, prior, samples, logl, dict(psd=psd), settings,
            save_prefix=os.path.join(folder, "rehearsal"),
        )
    for key in ("cov_plain_axes", "cov_refined", "cov_measured", "cov_measured_refined"):
        _, low, high = idir.compare_with_samples(out[key], samples)
        print(f"rehearsal, phase error {phase_noise:.0e} rad: {key} variance ratio to the chain {low:.4f} to {high:.4f}")
        if key.endswith("refined"):
            assert 0.98 < low and high < 1.02, (key, low, high)
    low, high = out["agreement"]
    print(f"rehearsal: the two routes against each other {low:.4f} to {high:.4f}")
    assert 0.98 < low and high < 1.02, (low, high)

    # seed walkers on the stand-in: its waveform distance is the chi-square of the chain covariance, so the seeds
    # of the refined matrix and the chain samples sit at the median of a chi-square with 12 degrees of freedom
    # (11.3), and the diagonal spread of the run that made the chain far outside
    run_spread = np.array([1e-6] * 5 + [1e-3] * 7)
    seeds = idir.run_emri_seed_test(
        StandIn(), container, prior, samples, out["point"],
        {"refined": out["cov_refined"], "run_spread": np.diag(run_spread**2)}, dict(psd=psd), settings,
    )
    for label, distance in seeds["distances"].items():
        print(f"rehearsal, seeds: {label}: median waveform distance {np.median(distance):.3g}")
    assert 8.0 < np.median(seeds["distances"]["refined"]) < 15.0, np.median(seeds["distances"]["refined"])
    # the chain is not centred on its max-likelihood sample: its distances are larger by that offset
    assert 8.0 < np.median(seeds["distances"]["chain"]) < 20.0, np.median(seeds["distances"]["chain"])
    assert np.median(seeds["distances"]["run_spread"]) > 1e3, np.median(seeds["distances"]["run_spread"])
    assert set(seeds["redraw_passes"]) == {"refined", "run_spread"}
    print("rehearsal: OK")


if __name__ == "__main__":
    toy()
    emri()
    rehearsal()
