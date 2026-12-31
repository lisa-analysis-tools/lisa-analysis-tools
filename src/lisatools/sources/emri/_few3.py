"""FastEMRIWaveforms 3, as released, for :mod:`~lisatools.sources.emri.few_interface`.

What the functions take and return is documented there, in the conventions of FEW 2. What FEW 3
does differently, and what is done about it here:

- *Sign.* The amplitudes of FEW 3 have the opposite sign of those of FEW 2. The sign of the full
  waveform in the frame of the detector is the same, because FEW 2 turned it there. So the sign is
  changed back in one place, :meth:`Model.mode_data`.
- *Accuracy.* The tolerance of the integrator is 1e-9 by default and the sum is in single
  precision. Here it is 1e-11, as FEW 2 has it, and double precision.
- *Steps.* The integrator of FEW 3 takes longer steps: often two for the length of the data, where
  FEW 2 takes six. The amplitudes are splines through the steps, and the choice of modes weighs
  them by their lengths. So the steps are made shorter here, to have eight or more (:data:`STEPS`).
- *Phases.* They are in radians. There is no polar phase, as the orbits are equatorial; it is zero
  here. The dense output has one more row, for derivatives at the last point; it is left out.
- *Retrograde orbits.* A spin ``a`` with ``xI0 = -1`` is given to FEW 3 as the spin ``-a`` with
  ``x = 1``, which is what FEW 2 did inside. The azimuth of the observer changes from ``-pi/2`` to
  ``pi/2`` with it. FEW 3 fixes that angle, so the harmonics get the factor ``(-1)**m`` instead.
- *Results.* A call of FEW 3 returns new objects and changes nothing in the model.
"""

from __future__ import annotations

import logging

import numpy as np

from ...utils.constants import YRSID_SI
from .few_interface import host_holder, import_few, viewing_angles

logger = logging.getLogger(__name__)

#: As in FEW 2, where a call that does not give them has these.
TOLERANCE = 1e-11
THRESHOLD = 1e-5
#: The longest step of the integrator is the duration divided by this. Not a whole number: a step
#: that ends at the end but for the rounding is followed by one of length zero.
STEPS = 7.5


def fits():
    """Whether FEW 3 is installed."""
    return hasattr(import_few("few.waveform"), "GSFEccentricWaveform")


def require():
    import_few("few.waveform.models")


# ----------------------------------------------------------------------
# Waveforms
# ----------------------------------------------------------------------

def build_generator(*, force_backend, inspiral_kwargs, sum_kwargs, mode_selector_kwargs):
    if force_backend not in (None, "cpu"):
        logger.warning("EMRI waveforms with FastEMRIWaveforms 3 have not been compared with "
                       "those of the branch 'gpu_backend' on a GPU yet (backend %s).", force_backend)
    inspiral, summation, selector = (dict(x or {}) for x in (inspiral_kwargs, sum_kwargs, mode_selector_kwargs))
    tolerance = inspiral.pop("err", TOLERANCE)
    # the size of a buffer and the backend of the trajectory, which is the CPU
    inspiral.pop("max_init_len", None), inspiral.pop("force_backend", None)
    if inspiral.pop("DENSE_STEPPING", 0):
        raise NotImplementedError("DENSE_STEPPING is not available with FastEMRIWaveforms 3 here")
    pad_output = summation.pop("pad_output", False)
    selector.pop("mode_selection_threshold", None)      # every call has its own
    unknown = sorted({**inspiral, **summation, **selector})
    if unknown:
        raise TypeError(f"options without a counterpart in FastEMRIWaveforms 3: {', '.join(unknown)}")
    model = import_few("few.waveform").GSFEccentricWaveform(force_backend=force_backend)
    return Generator(Model(model, tolerance), pad_output)


class Generator:
    """The full waveform, called as ``GenerateEMRIWaveform`` of FEW 2."""

    def __init__(self, model, pad_output=True):
        self.model = model
        self.pad_output = pad_output

    def __call__(self, *params, T=1.0, dt=10.0, **options):
        """``h_+ - i h_x`` in the ecliptic frame, every ``dt`` seconds for ``T`` years."""
        M, mu, a, p0, e0, xI0, dist, qS, phiS, qK, phiK, Phi_phi0, _, Phi_r0 = params[:14]
        if xI0 < 0:     # as FEW 2 does, see the notes on retrograde orbits
            a, qK, phiK, Phi_phi0 = -a, np.pi - qK, phiK + np.pi, Phi_phi0 + np.pi
        seconds = T * YRSID_SI
        orbit = dict(m1=M, m2=mu, chi1=a, p=p0, e=e0, x=1.0, Phi_phi=Phi_phi0, Phi_r=Phi_r0,
                     distance=dist, alpha=phiS, delta=np.pi / 2 - qS, thetazS=qK, phizS=phiK)
        model = self.model
        modes, kwargs = model.selection(**options)
        result = model.few(orbit, output_domain="td", output_frame="detector",
                           trajectory_kwargs=model.trajectory_kwargs(seconds),
                           amplitude_kwargs=dict(specific_modes=modes, mode_selector_kwargs=kwargs))
        return result.get_polarisations(dt=dt, duration=seconds, pad_output=self.pad_output,
                                        precision="double", spline_precision="double")


def trajectory_kwargs(duration, tolerance=TOLERANCE):
    """The options of every trajectory: the longest duration in seconds and the accuracy."""
    return dict(duration=duration, abs_tol=tolerance, rel_tol=0.0, max_step_size=duration / STEPS)


class Orbit:
    """A solved trajectory (``few.trajectory.result.TrajectoryResult``)."""

    def __init__(self, result, tolerance):
        self.result = result
        self.tolerance = tolerance


class Model:
    """FEW's model with the settings of the calls, and the orbit of the latest one."""

    def __init__(self, few, tolerance=TOLERANCE):
        self.few = few
        self.tolerance = tolerance
        self.orbit = None
        self.cache = None

    def trajectory_kwargs(self, duration):
        return trajectory_kwargs(duration, self.tolerance)

    @staticmethod
    def selection(mode_selection=None, mode_selection_threshold=THRESHOLD, include_minus_mkn=True):
        """The options of FEW 2 for the choice of modes, as ``(list of modes, selector options)``."""
        if isinstance(mode_selection, str):
            mode_selection_threshold = {"all": 0.0, "threshold": mode_selection_threshold}[mode_selection]
            mode_selection = None
        modes = None if mode_selection is None else np.array(mode_selection, dtype=int)
        return modes, dict(mode_selection_threshold=mode_selection_threshold,
                           include_minus_modes=include_minus_mkn)

    def trajectory(self, orbit, T):
        """The trajectory of ``orbit`` for at most ``T`` seconds, from the cache if it is there."""
        if self.cache is not None:
            result = self.cache.get(orbit, T)
        else:
            result = self.few.trajectory_generator(orbit, **self.trajectory_kwargs(T))
        if result.npoints < 3:      # FEW 3 gives the start alone when that is on the edge
            raise ValueError(f"the trajectory has {result.npoints} point(s): its start is on the "
                             "edge or outside the domain of FastEMRIWaveforms")
        return result

    def mode_data(self, params, T, times, mode_kwargs):
        M, mu, a, p0, e0, xI0, dist, qS, phiS, qK, phiK, Phi_phi0, _, Phi_r0 = params[:14]
        theta, _ = viewing_angles(qS, phiS, qK, phiK)
        retrograde = xI0 < 0
        if retrograde:
            a, theta = -a, np.pi - theta
        values = dict(m1=M, m2=mu, chi1=a, p=p0, e=e0, x=1.0, Phi_phi=Phi_phi0, Phi_r=Phi_r0,
                      distance=dist, theta=theta)
        orbit = self.trajectory({k: float(v) for k, v in values.items()}, T)
        self.orbit = Orbit(orbit, self.tolerance)
        points = orbit
        if times is not None:
            points = orbit.interpolate_solution(times[(times >= orbit.t[0]) & (times <= orbit.t[-1])])
        requested, kwargs = self.selection(**mode_kwargs)
        modes = self.few.mode_generator(points, specific_modes=requested, mode_selector_kwargs=kwargs)
        ls, ms, ks, ns = (modes.modes[name] for name in ("l", "m", "k", "n"))
        # The one place where the sign of FEW 3 is changed to that of FEW 2: its amplitudes are
        # those of FEW 2 times -1 (few/amplitude/models/kerreccentric.py).
        amplitudes = -1.0 * modes.amplitudes * modes.mass_distance_amplitude_scale_factor
        ylms = modes.harmonics
        if retrograde:
            ylms = ylms * modes.xp.concatenate([1.0 - 2.0 * (ms % 2)] * 2)
        holder = host_holder(_Holder(
            t_arr=points.t, teuk_modes=amplitudes, ylms=ylms, ls=ls, ms=ms, ks=ks, ns=ns,
            phases=orbit_phases(self.orbit, points.t), freqs=orbit_phases(self.orbit, points.t, 1) / (2 * np.pi)))
        return holder if requested is None else _in_order(holder, requested)


class _Holder:
    integrate_backwards = False

    def __init__(self, **fields):
        self.__dict__.update(fields)


def _in_order(holder, requested):
    """The modes in the order of the list that asked for them; FEW 3 puts ``m = 0`` first."""
    place = {mode: i for i, mode in enumerate(zip(holder.ls.tolist(), holder.ms.tolist(),
                                                  holder.ks.tolist(), holder.ns.tolist()))}
    order = np.array([place[tuple(mode)] for mode in requested.tolist()])
    holder.teuk_modes = holder.teuk_modes[:, order]
    holder.ylms = holder.ylms[np.concatenate([order, order + len(order)])]
    for name in ("ls", "ms", "ks", "ns"):
        setattr(holder, name, getattr(holder, name)[order])
    return holder


#: What comes from this module, for the choice in few_interface.
OBJECTS = (Generator, Model, Orbit)


def mode_model(generator):
    return generator.model


def mode_data(model, params, *, T, dt, times=None, include_minus_mkn=True, **options):
    # dt is the step of an integration with fixed steps, which is not used
    return model.mode_data(params, T, times, dict(options, include_minus_mkn=include_minus_mkn))


# ----------------------------------------------------------------------
# The orbit
# ----------------------------------------------------------------------

def last_orbit(model):
    return model.orbit


def orbit_phases(orbit, t, order=0):
    result, t = orbit.result, np.atleast_1d(np.asarray(t, dtype=float))
    if np.any((t < result.t[0]) | (t > result.t[-1])):      # FEW 3 would give nan
        raise ValueError(f"times outside the orbit, which ends at {result.t[-1]} s")
    states = result.interpolate_solution(t, order=order).state_vector
    out = np.zeros((t.size, 3))
    out[:, 0] = states[result.state_element_index("Phi_phi")]
    out[:, 2] = states[result.state_element_index("Phi_r")]
    return out


def dense_output(orbit):
    # a row per step and one more, and zeros for the polar phase, which this model does not have
    C = orbit.result.get_spline_coefficients_for_labels(["Phi_phi", "Phi_theta", "Phi_r"])
    return np.array(orbit.result.t, dtype=float), C[:-1]


# ----------------------------------------------------------------------
# The domain of validity
# ----------------------------------------------------------------------

def domain_coordinates(a, p0, e0, xI=1.0):
    get_separatrix = import_few("few.trajectory.geodesic").get_separatrix
    mapping = import_few("few.parameters.mappings.kerreccentric")
    coordinates = mapping.kerreccentric_forward_map(a, p0, e0, np.full(len(a), xI))
    direction = np.where(a < 0, -1.0, 1.0)
    p_sep = get_separatrix(np.abs(a), e0, direction * xI)
    return coordinates[0], coordinates[1], p_sep + 2.0 * mapping.DELTAPMIN


def off_grid_exceptions():
    exceptions = import_few("few.core.exceptions")
    return exceptions.TrajectoryOffGridException, exceptions.InterpolantOutOfBoundsException


# ----------------------------------------------------------------------
# Trajectories in other processes
# ----------------------------------------------------------------------

_EVOLVE = {}


def _integrate(tolerance, calls):
    """Integrate ``calls``, a list of ``(orbit, T)``, in a worker process.

    Returns a list with a trajectory or, for a source that FEW refuses, ``None``: the process
    that asked integrates that one again and meets the error itself.
    """
    if not _EVOLVE:
        models = import_few("few.trajectory.models")
        _EVOLVE["evolve"] = import_few("few.trajectory.interface").EvolveTrajectory(
            model=models.KerrEccentric0PAFluxPEX)
        # compile now, not at the first call
        _EVOLVE["evolve"](dict(m1=1e6, m2=10.0, chi1=0.5, p=10.0, e=0.2, x=1.0), duration=1e5)
    results = []
    for orbit, T in calls:
        try:
            results.append(_EVOLVE["evolve"](orbit, **trajectory_kwargs(T, tolerance)))
        except Exception:       # noqa: BLE001 - see above
            results.append(None)
    return results


class _Asked(BaseException):
    """Stops a call once the trajectory that it needs is noted."""


class TrajectoryCache:
    """Trajectories that worker processes integrated, for one :class:`Model`."""

    def __init__(self, model):
        self.model = model
        self.hits = self.misses = 0
        self._results = {}
        self._asked = None

    @staticmethod
    def _key(orbit, T):
        return tuple(sorted(orbit.items())), float(T)

    def get(self, orbit, T):
        key = self._key(orbit, T)
        if self._asked is not None:
            self._asked[key] = (orbit, T)
            raise _Asked
        if key in self._results:
            self.hits += 1
            return self._results[key]
        self.misses += 1
        return self.model.few.trajectory_generator(orbit, **self.model.trajectory_kwargs(T))

    def precompute(self, call, rows, pool):
        self._asked = {}
        try:
            for row in rows:
                try:
                    call(*row)
                except _Asked:
                    pass
        finally:
            asked, self._asked = self._asked, None
        executor, n_workers = pool
        keys, calls = list(asked), list(asked.values())
        futures = [executor.submit(_integrate, self.model.tolerance, calls[i::n_workers])
                   for i in range(min(n_workers, len(calls)))]
        errors = 0
        for i, future in enumerate(futures):
            for key, result in zip(keys[i::n_workers], future.result()):
                if result is None:
                    errors += 1
                else:
                    self._results[key] = result
        return dict(rows=len(rows), computed=len(calls) - errors, errors=errors)

    def clear(self):
        self._results.clear()


def trajectory_worker(model):
    return _integrate, (model.tolerance, [])


def trajectory_cache(model, n_workers, executor):
    model.cache = TrajectoryCache(model)
    return (executor, n_workers), model.cache


def remove_trajectory_cache(model):
    model.cache = None
