"""Does the installed family work together?

    python check.py base        lisaanalysistools alone
    python check.py user        with [globalfit,gb,plot]
    python check.py all         with [all]

Versions, a galactic binary and its inner product, a black hole binary, an empty fit.
"""

import importlib
import importlib.metadata as md
import importlib.util
import os
import sys
import tempfile

import numpy as np

NEW = {"lisaanalysistools": "2.0.0b1", "eryn": "1.3.0b1", "gpubackendtools": "0.2.0b1",
       "gbgpu": "2.0.0b1", "bbhx": "2.0.0b1"}
IMPORT = {"lisaanalysistools": "lisatools"}
WANTED = {"base": list(NEW)[:3], "user": list(NEW)[:4], "all": list(NEW)}


def main(kind):
    import lisatools

    for name, version in NEW.items():
        module = IMPORT.get(name, name)
        if name not in WANTED[kind]:
            assert importlib.util.find_spec(module) is None, f"{name} is there and was not asked for"
            continue
        have = md.version(name)
        m = importlib.import_module(module)
        print(f"{name} {have} in {os.path.dirname(m.__file__)}")
        assert have.split("+")[0] == version, f"{name} {have} instead of {version}"
        assert m.__version__ == have, (m.__version__, have)
        assert "site-packages" in m.__file__
        if name != "eryn":
            assert m.has_backend("cpu" if name != "gpubackendtools" else "gbt_cpu"), name
    assert "lisatools" not in {d.metadata["Name"] for d in md.distributions()}

    from lisatools.analysiscontainer import AnalysisContainer
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.domains import FDSettings, FDSignal
    from lisatools.sensitivity import XYZ2SensitivityMatrix

    N, DT = 256 * 256, 5.0
    T = N * DT
    grid = FDSettings(N=N // 2 + 1, df=1 / T, force_backend="cpu")
    orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
    noise = XYZ2SensitivityMatrix(grid, model="scirdv1")
    rng = np.random.default_rng(1)
    white = 1e-21 * (rng.normal(size=(3, grid.N)) + 1j * rng.normal(size=(3, grid.N)))
    white[:, 0] = 0.0
    signal = FDSignal(white, grid)
    if kind != "base":
        from lisatools.sources.gb import GBXYZTDIWaveform

        waveform = GBXYZTDIWaveform(orbits=orbits)
        parameters = np.array([10**-21.5, 5e-3, 1e-17, 0.0, 2.0, 0.7, 1.2, 2.0, 0.5])
        signal = FDSignal(waveform(parameters, T, DT), grid)
    data = AnalysisContainer(signal, noise)
    snr = data.snr()
    inner = data.inner_product()
    print(f"SNR {snr:.3f}, square root of the inner product {np.sqrt(np.real(inner)):.3f}")
    np.testing.assert_allclose(np.sqrt(np.real(inner)), snr, rtol=1e-9)
    if kind != "base":
        # The number of the Quickstart. The signal begins and ends abruptly, so it has a little power
        # at every frequency, and next to nothing of noise stands against it far below 1 mHz.
        x, C, above = signal.arr, noise.sens_mat, grid.f_arr > 1e-3
        above = np.flatnonzero(above)
        parts = [np.real(x[:, i].conj() @ np.linalg.solve(C[:, :, i], x[:, i])) for i in above]
        high = np.sqrt(4 * grid.df * np.sum(parts))
        print(f"SNR above 1 mHz {high:.3f}")
        np.testing.assert_allclose(high, 31.2, atol=0.1)
    if kind == "base":
        return

    from eryn.priors import UniformDistribution
    from lisatools.globalfit.stock import erebor

    with tempfile.TemporaryDirectory() as folder:
        fit = erebor.blank(nwalkers=4, ntemps=2, include_noise=True, min_freq=1e-3, file_store_dir=folder,
                           make_diagnostic_plots=False)
        fit.add_branch("binary", ndim=2, priors={0: UniformDistribution(-23.0, -21.0),
                                                 1: UniformDistribution(4.99, 5.01)},
                       signal_gen=lambda a, f: FDSignal(waveform(np.array(
                           [10**a, f * 1e-3, 1e-17, 0.0, 2.0, 0.7, 1.2, 2.0, 0.5]), T, DT), grid),
                       injection=np.array([[-21.5, 5.0]]))
        fit.build()
        values = [np.array(state.log_like[0]) for _, state in fit.sample(iterations=5, progress=False)]
    assert len(values) == 5 and np.isfinite(values).all()
    print("log-likelihood of the first walker:", [round(float(v[0]), 2) for v in values])


if __name__ == "__main__":
    main(sys.argv[1])
    print("ok")
