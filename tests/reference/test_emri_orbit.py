"""R2, EMRI orbits: the trajectory and what lisatools reads from it, on fixed inputs.

Needs FastEMRIWaveforms (FEW), but not its large file of mode amplitudes; those are in
``test_emri.py``, which uses the same sources. The trajectories are integrated with the
settings of the long runs (``EMRI_INSPIRAL_KWARGS`` and an integrator tolerance of 1e-11,
which FEW's waveforms use unless told otherwise). The record is of FEW 2; ``few_versions.py``
compares FEW 3 with it.

Pinned: the time to plunge, the orbit and the phases at fixed times, the frequencies and
their derivatives, the dense output, the angles for FEW and for the response, and the domain
mask on fixed points, inside and outside. The coefficients of the dense output belong to the
steps of the integrator, and another processor takes other steps. There, only what the
coefficients give at fixed times is compared.
"""

import functools
import unittest
from types import SimpleNamespace

import numpy as np

from tests.reference.fixed_inputs import ReferenceTest, elsewhere, norms, scaled

DAY, YEAR = 86400.0, 31558149.763545603
#: Absolute tolerance of the integrator, in FEW's units.
TOLERANCE = 1e-11

#: The waveform basis: ``M, mu, a, p0, e0, xI0, dist [Gpc], qS, phiS, qK, phiK, Phi_phi0,
#: Phi_theta0, Phi_r0``. The first plunges after 49 days, which is inside the data of
#: ``test_emri.py``; the second is prograde too, and the third retrograde. Drawn at random, and
#: kept because their list of modes is not at a limit: it is the same with a threshold that is
#: 5 % larger or smaller, and when a parameter moves in its last digits. FEW weighs the modes on
#: the steps of the integrator, and one source in ten gains or loses a mode with other steps.
SOURCES = np.array([
    [1.31e6, 55.0, 0.81, 6.12, 0.11, 1.0, 1.0, 1.24, 2.64, 1.78, 0.60, 1.33, 4.76, 5.95],
    [1.16e6, 20.0, 0.68, 8.17, 0.28, 1.0, 0.8, 1.20, 6.17, 0.79, 2.85, 5.91, 4.15, 2.81],
    [1.58e6, 14.0, 0.37, 12.12, 0.24, -1.0, 0.6, 2.82, 5.22, 2.30, 3.76, 1.13, 3.37, 4.19],
])
#: Tolerance of the second derivative of the phases on another machine. The phases are
#: polynomials on the steps of the integrator. With other steps they move by 1e-10, their second
#: derivative by up to 1e-6, and the third by too much to compare.
SECOND_DERIVATIVE = 1e-5
#: Three harmonics ``(l, m, k, n)`` for the frequencies.
MODES = ((2, 2, 0, 0), (3, 3, 0, 1), (2, 0, 0, 1))

#: Sky and spin angles ``qS, phiS, qK, phiK``: those of the sources and two degenerate ones,
#: the same azimuth and a spin along the pole.
ANGLES = np.concatenate([SOURCES[:, 7:11], [[0.8, 1.2, 1.5, 1.2], [0.8, 2.0, 0.0, 0.0]]])


def dense(knots, coefficients, t):
    """The dense output ``(n - 1, 3, 8)``: what it gives at the times ``t``, and its size.

    The phases [rad] and their first two derivatives, each ``(times, 3)``, from the coefficients
    alone. Then the number of steps, and one size for each phase and coefficient.
    """
    from lisatools.sources.emri.wdm_direct import dense_eval_derivs

    step = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, knots.size - 2)
    length = np.diff(knots)[step][:, None]
    phase, rate, change = dense_eval_derivs(coefficients[step], (t - knots[step])[:, None] / length)
    return {"dense_phase": by_column(phase), "dense_rate": by_column(rate / length),
            "dense_change": elsewhere(by_column(change / length**2), SECOND_DERIVATIVE),
            "dense_steps": elsewhere([knots.size - 1], None),
            "dense_coefficients": elsewhere(norms(coefficients, axis=0), None)}


def skip_with_few3(test):
    """The records are those of the branch of FEW 2, to more digits than two codes share."""
    from lisatools.sources.emri import _few3

    if _few3.fits():
        test.skipTest("few_versions.py compares FEW 3 with FEW 2")


def by_column(values):
    """Values compared with the largest entry of their column."""
    return scaled(values, np.abs(values).max(axis=0))


def harmonics(tracks):
    """Phase [rad], frequency [Hz] and its two derivatives, each ``(times, harmonics)``."""
    phase, f, fdot, fddot = (np.array([getattr(track, name) for track in tracks]).T
                             for name in ("phase", "f", "fdot", "fddot"))
    return {"phase": by_column(phase), "f": by_column(f),
            "fdot": elsewhere(by_column(fdot), SECOND_DERIVATIVE), "fddot": elsewhere(fddot, None)}


@functools.lru_cache(maxsize=1)
def inspiral():
    """FEW's module of trajectories. It takes 0.6 GB, so there is one for all orbits."""
    from lisatools.sources.emri import _few3
    from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS

    if _few3.fits():
        from few.trajectory.interface import EvolveTrajectory
        from few.trajectory.models import KerrEccentric0PAFluxPEX

        return EvolveTrajectory(model=KerrEccentric0PAFluxPEX)
    from few.trajectory.inspiral import EMRIInspiral

    return EMRIInspiral(func="KerrEccEqFlux", **{**EMRI_INSPIRAL_KWARGS, "err": TOLERANCE})


def solve(row, T, tolerance=TOLERANCE):
    """One trajectory of at most ``T`` seconds, from whichever FEW is installed.

    Returns ``(orbit, t, evaluate)``: the orbit as :func:`few_interface.last_orbit` gives it,
    the times of the steps, and ``p, e`` at any times. An orbit of FEW 2 lasts until the next.
    """
    from lisatools.sources.emri import _few3
    from lisatools.sources.emri.response import EMRI_INSPIRAL_KWARGS

    M, mu, a, p0, e0, xI0 = row[:6]
    if xI0 < 0:     # as FEW's waveforms call it
        a, xI0 = -a, -xI0
    if _few3.fits():
        result = inspiral()(dict(m1=M, m2=mu, chi1=a, p=p0, e=e0, x=xI0, Phi_phi=row[11], Phi_r=row[13]),
                            **_few3.trajectory_kwargs(T, tolerance))
        return (_few3.Orbit(result, tolerance), result.t,
                lambda t: result(np.asarray(t)).state_vector[:2].T)
    from few.trajectory.pool import reset_stepper

    reset_stepper(inspiral())       # or the orbit depends a little on the one before
    out = inspiral()(M, mu, a, p0, e0, xI0, Phi_phi0=row[11], Phi_theta0=row[12], Phi_r0=row[13],
                     T=T / YEAR, dt=5.0, **{**EMRI_INSPIRAL_KWARGS, "err": tolerance})
    orbit = inspiral().inspiral_generator
    return orbit, out[0], lambda t: np.asarray(orbit.eval_integrator_spline(np.asarray(t)))[:, :2]


def orbit(row, T):
    """An orbit of :func:`solve` with the fields that lisatools reads from FEW's modes, for
    simple amplitudes: ``(holder, orbit, evaluate)``."""
    solved, t, evaluate = solve(row, T)
    p = evaluate(t)[:, 0]
    l, m, k, n = np.array(MODES).T
    teuk = np.stack([(j + 1) * np.exp(1j * j) * (1 + 0.1 * p / p[0]) for j in range(len(MODES))], axis=1)
    ylms = np.exp(1j * np.arange(2 * len(MODES)))
    return SimpleNamespace(t_arr=np.array(t), teuk_modes=teuk, ylms=ylms, ls=l, ms=m, ks=k, ns=n,
                           integrate_backwards=False), solved, evaluate


def domain_points():
    """``(a, p0, e0)`` in and around the domain of validity, and in pairs across its edges."""
    a = [0.0, 0.3, 0.8, 0.998, 0.9995]
    p0 = [1.6, 3.0, 5.0, 6.7, 9.0, 12.0, 40.0, 190.0, 230.0]
    e0 = [-0.1, 0.0, 0.3, 0.7, 0.88, 0.95, 1.0]
    grid = [x.ravel() for x in np.meshgrid(a, p0, e0, indexing="ij")]
    rng = np.random.default_rng(6)
    anywhere = rng.uniform([[0.0], [2.0], [0.0]], [[1.0], [16.0], [0.9]], (3, 85))
    # close to the plunge, two prograde and two retrograde; at large e0, the same; far out
    plunge = [(0.5, 4.681159, 0.3), (0.9, 2.835236, 0.5), (0.5, 8.291862, 0.3), (0.9, 10.080972, 0.5)]
    eccentric = [(0.5, 7.68, 0.803116), (0.9, 5.84, 0.742572), (0.5, 11.29, 0.875211), (0.9, 13.08, 0.895788)]
    edges = ([(a, p + d, e) for a, p, e in plunge for d in (-2e-4, 2e-4)]
             + [(a, p, e + d) for a, p, e in eccentric for d in (-1e-3, 1e-3)]
             + [(0.5, 199.99, 0.3), (0.5, 200.01, 0.3)])
    return np.concatenate([grid, anywhere, np.array(edges).T], axis=1)


def compute():
    from lisatools.sources.emri import EMRITDIonFly, emri_kerr_domain_mask
    from lisatools.sources.emri.wdm_direct import (
        dense_inputs_from_holder,
        harmonic_tracks_from_holder,
    )

    out = {}
    for i, row in enumerate(SOURCES):
        holder, integrator, evaluate = orbit(row, 4 * YEAR)
        out[f"source_{i}/tolerance"] = np.array([integrator.tolerance])
        # the orbit ends where a root is found; on an Apple M1, 6e-9 away from the record
        out[f"source_{i}/plunge"] = elsewhere(
            np.concatenate([holder.t_arr[-1:], evaluate(holder.t_arr[-1:])[0]]), 1e-7)

        # the stretch that the data of test_emri.py hold, as the waveforms integrate it
        holder, integrator, evaluate = orbit(row, 60 * DAY)
        t = np.array([0.0, 10.0, 25.0, 40.0, 46.0]) * DAY
        out[f"source_{i}/p_e"] = evaluate(t)
        knots, C, mkn, are, aim = dense_inputs_from_holder(holder, integrator, a=row[2], xI0=row[5])
        out.update({f"source_{i}/{name}": value for name, value in dense(knots, C, t).items()})
        out[f"source_{i}/harmonics"] = mkn
        out[f"source_{i}/amplitudes"] = elsewhere(np.stack([norms(are, axis=1), norms(aim, axis=1)]), None)
        tracks = harmonic_tracks_from_holder(holder, integrator, t, a=row[2], xI0=row[5])
        out.update({f"source_{i}/{name}": value for name, value in harmonics(tracks).items()})

    fly = EMRITDIonFly(None, None, None, 5.0, DAY, 0.0, frame="icrs_special")
    angles = np.array([fly.sky(*x) for x in ANGLES], dtype=float)
    out["angles/theta_phi_psi_lam_beta"] = scaled(angles, 1.0)

    a, p0, e0 = domain_points()
    for name, xI in (("prograde", 1.0), ("retrograde", -1.0)):
        out[f"domain/{name}"] = emri_kerr_domain_mask(a, p0, e0, xI).astype(int)
    return out


class EMRIOrbitReferenceTest(ReferenceTest):
    def test_matches_the_record(self):
        skip_with_few3(self)
        self.assert_matches_record("emri_orbit", compute())

    def test_the_phases_are_those_of_the_integrator(self):
        """The dense output that the direct template reads, against FEW's own evaluation."""
        from lisatools.sources.emri.few_interface import orbit_phases
        from lisatools.sources.emri.wdm_direct import dense_inputs_from_holder, dense_phase_eval

        for i, row in enumerate(SOURCES):
            with self.subTest(source=i):
                holder, integrator, _ = orbit(row, 60 * DAY)
                t = np.linspace(0.0, holder.t_arr[-1], 500)
                knots, C, *_ = dense_inputs_from_holder(holder, integrator, a=row[2], xI0=row[5])
                self.assertLess(np.abs(dense_phase_eval(knots, C, t) - orbit_phases(integrator, t)).max(), 1e-7)

    def test_the_points_are_on_both_sides_of_the_domain(self):
        from lisatools.sources.emri import emri_kerr_domain_mask

        for xI in (1.0, -1.0):
            inside = emri_kerr_domain_mask(*domain_points(), xI)
            self.assertGreater(min(inside.sum(), (~inside).sum()), 50)


if __name__ == "__main__":
    unittest.main()
