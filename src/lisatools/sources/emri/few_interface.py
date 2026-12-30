"""Everything lisatools needs from FastEMRIWaveforms (FEW), in one place.

No other module of lisatools imports FEW or reads the inside of its objects. What this module
hands out is in the conventions of FEW 2: the 14 parameters below, angles in radians, times in
seconds from the start of the trajectory, phases in radians with the last axis
``(Phi_phi, Phi_theta, Phi_r)``, and amplitudes with the sign of FEW 2's bare model.

The functions are written for the branch ``gpu_backend`` of FEW. Support for FEW 3 is meant to
come as a second set of the same functions, chosen here by FEW's version. The callers stay as
they are, and the two sets can be compared value by value.

**The 14 parameters** (``params``): ``M, mu`` [solar masses], ``a``, ``p0``, ``e0``, ``xI0`` (+1 or
-1), ``dist`` [Gpc], ``qS, phiS`` (sky) and ``qK, phiK`` (spin of the primary), both ecliptic polar
angles, and the initial phases ``Phi_phi0, Phi_theta0, Phi_r0``.

**Three kinds of FEW objects** pass through the callers, who do not look inside:

- the *generator* of :func:`build_generator`: called with the parameters, it returns the full
  waveform ``h_+ - i h_x`` in the time domain;
- its *model* (:func:`mode_model`), for the modes without the sum (:func:`mode_data`);
- the *orbit* (:func:`last_orbit`), the solved trajectory of the model's latest call. The next
  call replaces it, so it is read before that.

**Importing.** FEW is imported when it is first needed, for two reasons it goes through
:func:`import_few`:

- *A clear message.* The EMRI code uses functions that are not in the released packages, so a
  missing FEW and a released one both end in an :class:`ImportError` that says what to install.
- *Random numbers.* Importing FEW can reseed NumPy's global random state (its
  ``few.trajectory.dopr853`` calls ``np.random.seed(5)``). In the middle of a run that would give
  every rank the same random numbers. The state is put back as it was.
"""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np

from ...utils.constants import YRSID_SI

#: The FEW model of all EMRI templates: flux-driven eccentric orbits in the equatorial plane.
FEW_MODEL = "FastKerrEccentricEquatorialFlux"

FEW_HELP = (
    "EMRI waveforms need FastEMRIWaveforms built from the branch 'gpu_backend' of "
    "https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms (install.sh builds it). "
    "The released packages on PyPI and conda-forge do not work with lisatools yet. A global fit "
    "runs without it when it has no EMRI branch: fit.remove_branch(\"emri\")."
)

#: Parts of the messages by which FEW refuses a source outside its domain of validity. FEW
#: raises them as ``ValueError`` or ``AssertionError`` (``sanity_check_init`` and the
#: ``isvalid_*`` checks of the trajectory).
FEW_DOMAIN_ERROR_PATTERNS = (
    "out of bounds",  # trajectory/interpolant isvalid_* checks (p, e, a, x)
    "outside of our domain of validity",  # sanity_check_init (a, p0, e0)
    "too close to the separatrix",  # sanity_check_init NaN forward map
    "not allowed",  # Schwarzschild e0 > 0.75
    "not physical",  # e0 < 0
    "Initial p0 is too large",  # Schwarzschild outer p0 bound
    # CubicSplineInterpolant: near-plunge trajectory with < 3 sparse points —
    # too short for the batched tridiagonal spline solve (the GPU cusparse
    # kernel requires m >= 3 and would otherwise hard-exit the process).
    "must have length greater than 2",
)


# ----------------------------------------------------------------------
# Import
# ----------------------------------------------------------------------

def import_few(name: str = "few"):
    """Import a module of FEW and leave NumPy's global random state unchanged.

    Args:
        name: Full module name, e.g. ``"few.utils.geodesic"``.

    Returns:
        types.ModuleType: The module.

    Raises:
        ImportError: FEW is missing or cannot be imported; the message says what to install.
    """
    module = sys.modules.get(name)
    if module is not None:
        return module
    state = np.random.get_state()
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(f"{name} could not be imported ({exc}). {FEW_HELP}") from exc
    finally:
        np.random.set_state(state)


def require_few() -> None:
    """Import the parts of FEW that the EMRI code uses, or say what to install.

    The stock fits call this at the start of the build when an EMRI branch is configured, so that
    a missing package stops the run there and not in the middle of the sampling.

    Raises:
        ImportError: FEW is missing, or is a build without the functions used here.
    """
    if not hasattr(import_few("few.waveform.base"), "SparseInfoHolder"):
        version = getattr(import_few("few"), "__version__", "unknown")
        raise ImportError(f"The installed FastEMRIWaveforms {version} does not fit. {FEW_HELP}")
    import_few("few.waveform.waveform")


# ----------------------------------------------------------------------
# Waveforms
# ----------------------------------------------------------------------

def build_generator(*, force_backend, inspiral_kwargs, sum_kwargs, mode_selector_kwargs):
    """The generator of full waveforms. It loads the mode amplitudes, 5 GB.

    Args:
        force_backend (str): Backend name, e.g. ``"cpu"`` or ``"cuda13x"``. The trajectory
            always runs on the CPU.
        inspiral_kwargs (dict): Options of the trajectory. FEW keeps this dict and adds the
            tolerance of the integrator (``err``, 1e-11 unless given) at the first call.
        sum_kwargs (dict): Options of the mode sum.
        mode_selector_kwargs (dict): Options of the mode selector. The threshold in it has no
            effect: every call has its own, ``mode_selection_threshold`` (1e-5 unless given).

    Returns:
        few.waveform.GenerateEMRIWaveform: Called with the 14 parameters, ``T`` in years, ``dt``
        in seconds and the options of the mode selection, it returns ``h_+ - i h_x`` for the
        ecliptic frame, on the backend.

    Raises:
        ImportError: FEW is missing or does not fit (:func:`require_few`).
    """
    require_few()
    return import_few("few.waveform.waveform").GenerateEMRIWaveform(
        FEW_MODEL,
        return_list=False,
        inspiral_kwargs=inspiral_kwargs,
        sum_kwargs=sum_kwargs,
        frame="detector",
        mode_selector_kwargs=mode_selector_kwargs,
        force_backend=force_backend,
    )


def mode_model(generator):
    """The model inside a generator, which :func:`mode_data` calls. Nothing is loaded again."""
    return generator.waveform_generator


def mode_data(model, params, *, T, dt, times=None, include_minus_mkn=True, **options):
    """The harmonics of one source, not summed: ONE call of FEW.

    The options of the trajectory that FEW would keep from this call are removed again, so a
    model that others share does not change.

    Args:
        model: From :func:`mode_model`, or a FEW model itself
            (``few.waveform.FastKerrEccentricEquatorialFlux``).
        params (sequence): The 14 parameters; more are ignored.
        T (float): Longest duration in seconds. The orbit ends there or at the plunge.
        dt (float): Data step in seconds.
        times (np.ndarray, optional): Give the harmonics at these times (seconds from the
            start) instead of the steps of the integrator.
        include_minus_mkn (bool, optional): Whether a list of modes also stands for the
            partners ``(l, -m, -k, -n)``. Default ``True``.
        **options: The other options of FEW's call. ``mode_selection_threshold`` keeps the
            modes that hold ``(1 - threshold)**2`` of the power; ``mode_selection`` is a list of
            ``(l, m, k, n)`` instead.

    Returns:
        types.SimpleNamespace: See :func:`host_holder`. The orbit is in :func:`last_orbit`.
    """
    m1, m2, a, p0, e0, xI0, dist, qS, phiS, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0 = params[:14]
    theta, phi = viewing_angles(qS, phiS, qK, phiK)
    if times is not None:
        options["inspiral_kwargs"] = {"upsample": True, "fix_t": True, "new_t": times}
    # FEW merges the options of a call into those of the model (few/waveform/base.py)
    kept = getattr(model, "inspiral_kwargs", None)
    saved = dict(kept) if isinstance(kept, dict) else None
    try:
        holder = model(m1, m2, a, p0, e0, xI0, theta, phi, dist=dist, Phi_phi0=Phi_phi0,
                       Phi_theta0=Phi_theta0, Phi_r0=Phi_r0, T=T / YRSID_SI, dt=dt,
                       return_sparse_holder=True, include_minus_mkn=include_minus_mkn, **options)
    finally:
        if saved is not None:
            kept.clear()
            kept.update(saved)
    return host_holder(holder)


def host_holder(H):
    """Host (numpy) copy of a FEW SparseInfoHolder.

    On a GPU FEW generator the holder's arrays are cupy; the TOF feed, the harmonic tracks
    and the mode bookkeeping are small host-side computations (the response itself runs on
    the TOF backend), so everything downstream reads this copy.

    Args:
        H: FEW ``SparseInfoHolder`` (``return_sparse_holder=True`` output).

    Returns:
        types.SimpleNamespace: ``t_arr``, ``teuk_modes``, ``phases``, ``freqs``, ``ylms``,
        ``ls``, ``ms``, ``ks``, ``ns`` as numpy arrays (``phases`` / ``freqs`` ``None`` when
        absent) and ``integrate_backwards`` as a bool.
    """
    def _h(x):
        return x.get() if hasattr(x, "get") else (np.asarray(x) if x is not None else None)

    return types.SimpleNamespace(
        t_arr=_h(H.t_arr), teuk_modes=_h(H.teuk_modes), phases=_h(getattr(H, "phases", None)),
        freqs=_h(getattr(H, "freqs", None)), ylms=_h(H.ylms), ls=_h(H.ls), ms=_h(H.ms), ks=_h(H.ks),
        ns=_h(H.ns), integrate_backwards=bool(getattr(H, "integrate_backwards", False)),
    )


# ----------------------------------------------------------------------
# The orbit
# ----------------------------------------------------------------------

def last_orbit(model):
    """The solved orbit of the model's latest call; the next call replaces it."""
    return model.inspiral_generator.inspiral_generator


def orbit_phases(orbit, t, order=0):
    """The three phases of an orbit, or their time derivatives, from the dense output.

    Args:
        orbit: From :func:`last_orbit`.
        t (np.ndarray): Times in seconds from the start, ``(n,)``.
        order (int, optional): 0 (default) for the phases, 1 to 3 for a derivative.

    Returns:
        np.ndarray: ``(n, 3)``, a copy: ``Phi_phi, Phi_theta, Phi_r`` in rad/s**order.
    """
    if order == 0:
        cols = np.asarray(orbit.eval_integrator_spline(t))[:, 3:6]
    else:
        cols = np.asarray(orbit.eval_integrator_derivative_spline(t, order=order))[:, 3:6]
    return np.array(cols, dtype=float, copy=True)


def dense_output(orbit):
    """The dense output of the phases: the coefficients of the integrator (DOPR853).

    With ``s`` from 0 to 1 over a step, a phase is ``r1 + s (r2 + (1 - s)(r3 + s (r4 + (1 - s)
    (r5 + s (r6 + (1 - s)(r7 + s r8))))))``, the form that the lookup kernel reads.

    Args:
        orbit: From :func:`last_orbit`.

    Returns:
        tuple[np.ndarray, np.ndarray]: The times of the steps ``(K,)`` in seconds, and the
        coefficients ``(K - 1, 3, 8)`` in radians. Copies.
    """
    t = np.asarray(orbit.integrator_t_cache, dtype=float).copy()
    C = np.array(orbit.integrator_spline_coeff, dtype=float)[:, 3:6, :] / orbit.massratio
    if orbit.integrate_backwards:              # eval_integrator_spline's adjustment
        traj = np.asarray(orbit.trajectory)
        C[:, :, 0] += (traj[0, 4:7] + traj[-1, 4:7])[None, :]
    return t, C


# ----------------------------------------------------------------------
# The domain of validity
# ----------------------------------------------------------------------

def domain_coordinates(a, p0, e0, xI=1.0):
    """Where orbits start in FEW's grid, and how close to the plunge they may start.

    Args:
        a (np.ndarray): Spins, negative for a retrograde orbit, ``(n,)``.
        p0 (np.ndarray): Initial semi-latus rectum, ``(n,)``.
        e0 (np.ndarray): Initial eccentricity, ``(n,)``.
        xI (float, optional): Size of the inclination cosine. Default ``1.0``.

    Returns:
        tuple: ``(u, w, p_min)``, each ``(n,)``. The grid holds ``u`` and ``w`` from 0 to 1;
        ``nan`` is outside. ``p_min`` is the separatrix plus the distance that the trajectory
        needs at its start.
    """
    get_separatrix = import_few("few.utils.geodesic").get_separatrix
    kerrecceq = import_few("few.utils.mappings.kerrecceq")
    coordinates = kerrecceq.kerrecceq_forward_map(a, p0, e0, np.full(len(a), xI))
    direction = np.sign(a)
    direction[direction == 0] = 1.0
    p_sep = get_separatrix(np.abs(a), e0, direction * xI)
    return coordinates[0], coordinates[1], p_sep + 2.0 * kerrecceq.DELTAPMIN


def off_grid_exceptions():
    """FEW's typed off-grid trajectory exception classes, as an ``except`` tuple.

    Returns:
        tuple: Empty, which ``except`` treats as "match nothing", when FEW is unavailable; then
        only the messages of :data:`FEW_DOMAIN_ERROR_PATTERNS` count.
    """
    try:
        return (import_few("few.utils.exceptions").TrajectoryOffGridException,)
    except (ImportError, AttributeError):
        return ()


# ----------------------------------------------------------------------
# Angles: the formulas of FEW 2
# ----------------------------------------------------------------------

def viewing_angles(qS, phiS, qK, phiK):
    """The direction to the observer in the frame of the source.

    Args:
        qS (float): Polar angle of the sky position [rad].
        phiS (float): Azimuth of the sky position [rad].
        qK (float): Polar angle of the spin of the primary [rad], in the same frame.
        phiK (float): Azimuth of the spin [rad].

    Returns:
        tuple[float, float]: ``(theta, phi)`` [rad]: ``theta`` is the angle between the spin and
        the direction to the observer, and ``phi = -pi/2`` by the choice of the source frame.
    """
    sky = np.array([np.sin(qS) * np.cos(phiS), np.sin(qS) * np.sin(phiS), np.cos(qS)])
    spin = np.array([np.sin(qK) * np.cos(phiK), np.sin(qK) * np.sin(phiK), np.cos(qK)])
    return np.arccos(-np.dot(sky, spin)), -np.pi / 2.0


def polarization_angle(qS, phiS, qK, phiK):
    """The angle that turns the polarisations of the source frame to those of the sky frame.

    The convention of the LISA Data Challenges.

    Args:
        qS (float): Polar angle of the sky position [rad].
        phiS (float): Azimuth of the sky position [rad].
        qK (float): Polar angle of the spin of the primary [rad], in the same frame.
        phiK (float): Azimuth of the spin [rad].

    Returns:
        float: The angle [rad], from ``-pi`` to ``pi``; ``pi/2`` where it is not defined.
    """
    up = np.cos(qS) * np.sin(qK) * np.cos(phiS - phiK) - np.cos(qK) * np.sin(qS)
    down = np.sin(qK) * np.sin(phiS - phiK)
    return -np.arctan2(up, down) if down != 0.0 else 0.5 * np.pi


# ----------------------------------------------------------------------
# Trajectories in other processes
# ----------------------------------------------------------------------

def trajectory_worker(model):
    """What a new worker process runs once, to be ready for trajectories of ``model``.

    Returns:
        tuple: ``(function, arguments)``, to be pickled.
    """
    pool = import_few("few.trajectory.pool")
    return pool._worker_run, (pool.inspiral_init_kwargs_from(model), [])


def trajectory_cache(model, n_workers, executor):
    """Let ``model`` take its trajectories from a cache that worker processes fill.

    Args:
        model: From :func:`mode_model`. It is changed in place, until
            :func:`remove_trajectory_cache`.
        n_workers (int): Number of worker processes.
        executor (concurrent.futures.Executor): Their executor. It stays with the caller.

    Returns:
        tuple: ``(pool, cache)``. ``cache.precompute(call, rows, pool)`` integrates the
        trajectories that ``call(*row)`` would ask for; ``cache.clear()`` forgets them;
        ``cache.hits`` and ``cache.misses`` count.
    """
    pool = import_few("few.trajectory.pool")
    workers = pool.TrajectoryPool(n_workers=n_workers, executor=executor,
                                  inspiral_init_kwargs=pool.inspiral_init_kwargs_from(model))
    return workers, pool.TrajectoryCache.install(model)


def remove_trajectory_cache(model):
    """Undo :func:`trajectory_cache`: ``model`` integrates by itself again."""
    import_few("few.trajectory.pool").TrajectoryCache.uninstall(model)
