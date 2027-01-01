"""FastEMRIWaveforms 2, the branch ``gpu_backend``, for :mod:`~lisatools.sources.emri.few_interface`.

What the functions take and return is documented there.
"""

from __future__ import annotations

import numpy as np

from ...utils.constants import YRSID_SI
from .few_interface import host_holder, import_few, viewing_angles

#: Flux-driven eccentric orbits in the equatorial plane.
FEW_MODEL = "FastKerrEccentricEquatorialFlux"


def fits():
    """Whether this is the branch: the released FEW 2 only gives the summed waveform."""
    return hasattr(import_few("few.waveform.base"), "SparseInfoHolder")


def require():
    import_few("few.waveform.waveform")


def build_generator(*, force_backend, inspiral_kwargs, sum_kwargs, mode_selector_kwargs):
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
    return generator.waveform_generator


def mode_data(model, params, *, T, dt, times=None, include_minus_mkn=True, **options):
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


def last_orbit(model):
    return model.inspiral_generator.inspiral_generator


def orbit_phases(orbit, t, order=0):
    if order == 0:
        cols = np.asarray(orbit.eval_integrator_spline(t))[:, 3:6]
    else:
        cols = np.asarray(orbit.eval_integrator_derivative_spline(t, order=order))[:, 3:6]
    return np.array(cols, dtype=float, copy=True)


def dense_output(orbit):
    t = np.asarray(orbit.integrator_t_cache, dtype=float).copy()
    C = np.array(orbit.integrator_spline_coeff, dtype=float)[:, 3:6, :] / orbit.massratio
    if orbit.integrate_backwards:              # eval_integrator_spline's adjustment
        traj = np.asarray(orbit.trajectory)
        C[:, :, 0] += (traj[0, 4:7] + traj[-1, 4:7])[None, :]
    return t, C


def domain_coordinates(a, p0, e0, xI=1.0):
    get_separatrix = import_few("few.utils.geodesic").get_separatrix
    kerrecceq = import_few("few.utils.mappings.kerrecceq")
    coordinates = kerrecceq.kerrecceq_forward_map(a, p0, e0, np.full(len(a), xI))
    direction = np.sign(a)
    direction[direction == 0] = 1.0
    p_sep = get_separatrix(np.abs(a), e0, direction * xI)
    return coordinates[0], coordinates[1], p_sep + 2.0 * kerrecceq.DELTAPMIN


def off_grid_exceptions():
    return (import_few("few.utils.exceptions").TrajectoryOffGridException,)


def trajectory_worker(model):
    pool = import_few("few.trajectory.pool")
    return pool._worker_run, (pool.inspiral_init_kwargs_from(model), [])


def trajectory_cache(model, n_workers, executor):
    pool = import_few("few.trajectory.pool")
    workers = pool.TrajectoryPool(n_workers=n_workers, executor=executor,
                                  inspiral_init_kwargs=pool.inspiral_init_kwargs_from(model))
    return workers, pool.TrajectoryCache.install(model)


def remove_trajectory_cache(model):
    import_few("few.trajectory.pool").TrajectoryCache.uninstall(model)
