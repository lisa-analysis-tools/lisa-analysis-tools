"""Check an installed CPU wheel of lisaanalysistools.

Imports the package, loads the CPU backend and uses it for the orbits, a noise curve, one
round trip from time to wavelets and back, and a TDI response. Runs the command
lisatools_citations. Also checks that the wheel holds the files that the native builds of BBHx
and GBGPU read from it. Run it with the Python that has the wheel and gpubackendtools installed:

    python tools/smoke_cpu.py
"""

import os
import subprocess
import sysconfig

import gpubackendtools
import numpy as np
from check_wheels import BUILD_FILES, DATA_FILES

import lisatools
from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import TDSettings, TDSignal, WDMSettings
from lisatools.response.tdionfly import TDTDIonTheFly
from lisatools.sensitivity import LISASens, get_sensitivity

LIGHT = 299792458.0
YEAR = 365.25 * 86400


def check_orbits():
    # The default grid takes 2 GB. This one is coarser and exact enough here.
    orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
    t = np.linspace(0.1, 0.9, 7) * YEAR
    delay = orbits.get_light_travel_times(t, 12)
    print(f"light travel time: {delay.mean():.6f} s")
    # The motion of the spacecraft changes it by 1e-4
    np.testing.assert_allclose(delay, 2.5e9 / LIGHT, rtol=2e-4)
    distance = np.linalg.norm(orbits.get_pos(t, 1), axis=-1)
    np.testing.assert_allclose(distance, 1.496e11, rtol=0.02)
    return orbits


def check_noise():
    """Against equation 13 of Robson, Cornish & Liu (2019), for one channel of two.

    With the noise levels of the default model: 7.9 pm and 2.4 fm/s^2.
    """
    f = np.logspace(-4, -2, 20)
    ours = get_sensitivity(f, sens_fn=LISASens)
    arm, f_star = 2.5e9, LIGHT / (2 * np.pi * 2.5e9)
    optical = 7.9e-12**2 * (1 + (2e-3 / f) ** 4)
    acceleration = 2.4e-15**2 * (1 + (4e-4 / f) ** 2) * (1 + (f / 8e-3) ** 4)
    paper = optical + 2 * (1 + np.cos(f / f_star) ** 2) * acceleration / (2 * np.pi * f) ** 4
    paper *= 10 / (3 * arm**2) * (1 + 0.6 * (f / f_star) ** 2)
    ratio = ours / (2 * paper)
    print(f"noise curve / published curve: {ratio.min():.3f} to {ratio.max():.3f}")
    np.testing.assert_allclose(ratio, 1.0, atol=0.1)


def check_wavelets():
    Nf, Nt, dt = 64, 128, 10.0
    x = np.random.default_rng(1).standard_normal((3, Nf * Nt))
    time_domain = TDSettings(Nf * Nt, dt, force_backend="cpu")
    wavelets = TDSignal(x, time_domain).transform(WDMSettings(Nf, Nt, dt, force_backend="cpu"))
    assert wavelets.arr.shape[-2:] == (Nf, Nt)
    difference = np.abs(wavelets.transform(time_domain).arr - x).max()
    print(f"time to wavelets to time, white noise: largest difference {difference:.1e}")
    assert difference < 1e-10


def check_response(orbits):
    """Splines of gpubackendtools go into the response kernel of lisatools.

    Both are compiled classes from separately built wheels. This fails if the two were built
    with different versions of nanobind or different C++ libraries.
    """
    f0 = 3e-3
    t_in = np.linspace(0.2 * YEAR, 0.2 * YEAR + 2e5, 400)
    t = np.linspace(t_in[0] + 5e3, t_in[-1] - 5e3, 200)
    response = TDTDIonTheFly(
        t,
        np.full((1, t_in.size), 1e-21),
        2 * np.pi * f0 * t_in[None, :],
        sampling_frequency=0.1,
        num_sub=1,
        t_input=t_in,
        tdi_config="2nd generation",
        orbits=orbits,
        force_backend="cpu",
    )(np.array([0.4]), np.array([0.3]), np.array([1.0]), np.array([0.2]))
    amplitude = np.asarray(response.tdi_amp)
    print(f"TDI response: amplitudes up to {amplitude.max():.1e} for a strain of 1e-21")
    assert amplitude.shape == (1, 3, t.size) and np.isfinite(amplitude).all()
    assert 1e-23 < amplitude.max() < 1e-20


def check_citations():
    """The command reads CITATION.cff, which has to be in the wheel."""
    command = os.path.join(sysconfig.get_path("scripts"), "lisatools_citations")
    found = subprocess.run([command], check=True, capture_output=True, text=True).stdout
    print(f"lisatools_citations: {found.count('@')} references")
    assert "@software{LISAToolsPackage" in found


def main():
    print(f"lisatools {lisatools.__version__} in {lisatools.__file__}")
    print(f"gpubackendtools {gpubackendtools.__version__}")
    assert not lisatools._is_editable, "this is the source tree, not an installed wheel"
    assert lisatools.get_backend("cpu").xp is np

    orbits = check_orbits()
    check_noise()
    check_wavelets()
    check_response(orbits)
    check_citations()

    root = os.path.dirname(os.path.dirname(lisatools.__file__))
    missing = [f for f in BUILD_FILES | DATA_FILES if not os.path.isfile(os.path.join(root, f))]
    assert not missing, f"missing in {root}: {missing}"
    print("CPU wheel ok")


if __name__ == "__main__":
    main()
