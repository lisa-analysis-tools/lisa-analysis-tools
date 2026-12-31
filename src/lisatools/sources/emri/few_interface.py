"""Everything lisatools needs from FastEMRIWaveforms (FEW), in one place.

No other module of lisatools imports FEW or reads the inside of its objects. What this module
hands out is in the conventions of FEW 2: the 14 parameters below, angles in radians, times in
seconds from the start of the trajectory, phases in radians with the last axis
``(Phi_phi, Phi_theta, Phi_r)``, and amplitudes with the sign of FEW 2's bare model.

**Two versions of FEW** work, each with a module that has the functions below: the branch
``gpu_backend`` of FEW 2 (``_few2.py``), which the long runs use, and the released FEW 3
(``_few3.py``), which has not run on a GPU yet. The installed one decides, and an object that was
made by one of them stays with it. The callers are the same for both.
``tests/reference/few_versions.py`` compares the two value by value.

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

- *A clear message.* The EMRI code uses functions that are not in the released FEW 2, so a
  missing FEW and a FEW that does not fit both end in an :class:`ImportError` that says what to
  install.
- *Random numbers.* Importing FEW 2 reseeds NumPy's global random state (its
  ``few.trajectory.dopr853`` calls ``np.random.seed(5)``). In the middle of a run that would give
  every rank the same random numbers. The state is put back as it was.
"""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np

FEW_HELP = (
    "EMRI waveforms need FastEMRIWaveforms built from the branch 'gpu_backend' of "
    "https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms (install.sh builds it), or "
    "version 3 from PyPI (pip install --pre 'fastemriwaveforms>=3.0.0rc0'), which has not been "
    "tried on a GPU yet. Released versions before 3 do not work with lisatools. A global fit "
    "runs without it when it has no EMRI branch: fit.remove_branch(\"emri\")."
)

#: Parts of the messages by which FEW refuses a source outside its domain of validity. FEW
#: raises them as ``ValueError`` or ``AssertionError``. The first ones are of FEW 2
#: (``sanity_check_init`` and the ``isvalid_*`` checks of the trajectory).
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
    # FEW 3: the bounds of its parameters, the grids of its fluxes and amplitudes, a start on
    # the edge of the domain, and a start that is not a number
    "outside of bounds",
    "outside the domain of",
    "Cannot generate a waveform",
    "contains NaN values",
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
    _few().require()


def _few(handle=None):
    """The module for the FEW that made ``handle``, or for the installed one."""
    from . import _few2, _few3

    if handle is not None:
        return _few3 if isinstance(handle, _few3.OBJECTS) else _few2
    for module in (_few2, _few3):
        if module.fits():
            return module
    version = getattr(import_few("few"), "__version__", "unknown")
    raise ImportError(f"The installed FastEMRIWaveforms {version} does not fit. {FEW_HELP}")


# ----------------------------------------------------------------------
# Waveforms
# ----------------------------------------------------------------------

def build_generator(*, force_backend, inspiral_kwargs, sum_kwargs, mode_selector_kwargs):
    """The generator of full waveforms. It loads the mode amplitudes, 5 GB.

    Args:
        force_backend (str): Backend name, e.g. ``"cpu"`` or ``"cuda13x"``. The trajectory
            always runs on the CPU.
        inspiral_kwargs (dict): Options of the trajectory in the names of FEW 2, among them the
            tolerance of the integrator (``err``, 1e-11 unless given). FEW 2 keeps this dict and
            adds the tolerance at the first call.
        sum_kwargs (dict): Options of the mode sum.
        mode_selector_kwargs (dict): Options of the mode selector. The threshold in it has no
            effect: every call has its own, ``mode_selection_threshold`` (1e-5 unless given).

    Returns:
        Callable: ``few.waveform.GenerateEMRIWaveform`` of FEW 2 or its like for FEW 3. Called
        with the 14 parameters, ``T`` in years, ``dt`` in seconds and the options of the mode
        selection, it returns ``h_+ - i h_x`` for the ecliptic frame, on the backend.

    Raises:
        ImportError: FEW is missing or does not fit (:func:`require_few`).
    """
    return _few().build_generator(
        force_backend=force_backend, inspiral_kwargs=inspiral_kwargs, sum_kwargs=sum_kwargs,
        mode_selector_kwargs=mode_selector_kwargs)


def mode_model(generator):
    """The model inside a generator, which :func:`mode_data` calls. Nothing is loaded again."""
    return _few(generator).mode_model(generator)


def mode_data(model, params, *, T, dt, times=None, include_minus_mkn=True, **options):
    """The harmonics of one source, not summed: ONE call of FEW.

    The options of the trajectory that FEW would keep from this call are removed again, so a
    model that others share does not change.

    Args:
        model: From :func:`mode_model`, or a model of FEW 2 itself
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
    return _few(model).mode_data(model, params, T=T, dt=dt, times=times,
                                 include_minus_mkn=include_minus_mkn, **options)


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
    return _few(model).last_orbit(model)


def orbit_phases(orbit, t, order=0):
    """The three phases of an orbit, or their time derivatives, from the dense output.

    Args:
        orbit: From :func:`last_orbit`.
        t (np.ndarray): Times in seconds from the start, ``(n,)``.
        order (int, optional): 0 (default) for the phases, 1 to 3 for a derivative.

    Returns:
        np.ndarray: ``(n, 3)``, a copy: ``Phi_phi, Phi_theta, Phi_r`` in rad/s**order.
    """
    return _few(orbit).orbit_phases(orbit, t, order)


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
    return _few(orbit).dense_output(orbit)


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
    return _few().domain_coordinates(a, p0, e0, xI)


def off_grid_exceptions():
    """FEW's typed off-grid trajectory exception classes, as an ``except`` tuple.

    Returns:
        tuple: Empty, which ``except`` treats as "match nothing", when FEW is unavailable; then
        only the messages of :data:`FEW_DOMAIN_ERROR_PATTERNS` count.
    """
    try:
        return _few().off_grid_exceptions()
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
    return _few(model).trajectory_worker(model)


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
    return _few(model).trajectory_cache(model, n_workers, executor)


def remove_trajectory_cache(model):
    """Undo :func:`trajectory_cache`: ``model`` integrates by itself again."""
    _few(model).remove_trajectory_cache(model)
