"""Information matrix along chosen directions: a linear change of variables at the point.

``x = point + D u``. The waveform derivatives are taken with respect to ``u``, the matrix is inverted there and the
covariance mapped back, ``cov_x = D cov_u D^T``. In exact arithmetic every invertible ``D`` gives the same
covariance. With noisy derivatives it matters: along the plain axes of a strongly correlated basis the weak
direction is a near-cancellation between large derivatives, while along directions in which the parameters are
nearly uncorrelated each derivative is measured directly.

Two ways to choose ``D``, both through :func:`directions_info_matrix`:

* :func:`refine` uses nothing about the source. It starts from the plain axes and, pass after pass, replaces the
  directions by the principal axes of its current estimate, until the matrix in ``u`` is close to the identity.
* :func:`jacobian_directions` of quantities the data measure (:func:`emri_measured_coordinates`): a first guess
  for an EMRI that can save a pass.

Every direction is scaled to unit waveform distance (``<dh|dh> = 1`` for a unit step), so the steps need no
per-parameter tuning: the derivative step is a few of those units for every source and every direction.
"""

import logging
import time

import numpy as np

from lisatools.diagnostic import covariance, info_matrix

logger = logging.getLogger(__name__)


class Directions:
    """Stands in for the transform container and the prior: ``u -> point + D u`` first."""

    def __init__(self, point, directions, container=None, prior=None):
        self.point, self.directions = np.asarray(point, dtype=float), np.asarray(directions, dtype=float)
        self.container, self.prior = container, prior

    def to_x(self, u):
        return self.point + np.atleast_2d(u) @ self.directions.T

    def both_transforms(self, u, **kwargs):
        x = self.to_x(u)
        return x if self.container is None else self.container.both_transforms(x, **kwargs)

    def inside_prior(self, u):
        if self.prior is None:
            return True
        log_prior = self.prior.logpdf(self.to_x(u))
        log_prior = log_prior.get() if hasattr(log_prior, "get") else log_prior
        return bool(np.all(np.isfinite(np.asarray(log_prior, dtype=float))))

    def stencil_inside_prior(self, index, step, more_accurate):
        offsets = step * np.array([-2.0, -1.0, 1.0, 2.0] if more_accurate else [-1.0, 1.0])
        points = np.zeros((len(offsets), self.directions.shape[1]))
        points[:, index] = offsets
        return self.inside_prior(points)


def unit_distance(waveform_model, lin, index, start=1.0, inner_product_kwargs=None, max_iter=12, **kwargs):
    """Step along direction ``index`` of ``lin`` that moves the waveform by one unit of ``<.|.>`` distance.

    Fixed point of ``step -> 1 / sqrt(<dh|dh>)`` with the two-point derivative at ``step``. A step far too large
    (waveforms fully out of phase) shrinks by about the SNR per iteration; a step below the noise of the waveform
    grows by the inverse of that noise; in between the map returns the answer at once.
    """
    zero = np.zeros(lin.directions.shape[1])
    step, last_error = float(start), "none"
    for _ in range(max_iter):
        norm = None
        if lin.stencil_inside_prior(index, step, more_accurate=False):
            try:
                norm = float(info_matrix(
                    np.array([step]), waveform_model, zero, deriv_inds=[index], more_accurate=False,
                    inner_product_kwargs=inner_product_kwargs or {}, parameter_transforms=lin, **kwargs,
                )[0, 0])
            except Exception as error:  # a step this large leaves the domain of the waveform or of the transform
                last_error = f"{type(error).__name__}: {error}"
                logger.info("direction %d, step %.3g: %s", index, step, last_error)
        if norm is None:
            step /= 10.0
        elif not np.isfinite(norm) or norm <= 0.0:
            step *= 100.0  # below the resolution of the waveform: the stencil points give the same waveform
        else:
            new = 1.0 / np.sqrt(norm)
            if abs(np.log(new / step)) < np.log(2.0):
                return new
            step = new
    raise RuntimeError(
        f"Direction {index}: no step of unit waveform distance found (last step {step:.3g}, last error {last_error})."
    )


def directions_info_matrix(
    waveform_model, point, directions, parameter_transforms=None, prior=None, inner_product_kwargs=None,
    starts=None, steps=(1.0, 3.0), **kwargs,
):
    """Information matrix at ``point`` with the derivatives taken along the columns of ``directions``.

    Args:
        waveform_model, point, parameter_transforms, inner_product_kwargs, **kwargs: as for
            :func:`lisatools.diagnostic.info_matrix` (``kwargs`` e.g. ``basis_settings``, ``waveform_kwargs``).
        directions: ``(ndim, ndim)`` array, one direction per column, any length.
        prior: prior of ``point`` (``logpdf(points)``). Stencils are kept inside its support.
        starts: first guess of the unit-distance step along each direction (default 1: the columns are already
            about one unit long).
        steps: derivative steps in units of waveform distance. The matrix of the last one is used; the others
            only measure how much the result depends on the step.

    Returns:
        dict with ``cov`` (covariance in the basis of ``point``), ``directions`` (the columns scaled to unit
        distance), ``info_u``, ``smallest_eigenvalue`` (of the unit-diagonal ``info_u``: 1 means the directions are
        uncorrelated, and derivative errors well below its square root are harmless) and ``step_change`` (largest
        relative change of a standard deviation between the first and the last of ``steps``).
    """
    point = np.asarray(point, dtype=float)
    ndim = len(point)
    inner_product_kwargs = inner_product_kwargs or {}
    starts = np.ones(ndim) if starts is None else np.asarray(starts, dtype=float)
    zero = np.zeros(ndim)

    lin = Directions(point, directions, parameter_transforms, prior)
    if not lin.inside_prior(zero[None, :]):
        raise ValueError(f"The point {point.tolist()} is outside the prior.")
    scale = np.array([
        unit_distance(waveform_model, lin, i, starts[i], inner_product_kwargs, **kwargs) for i in range(ndim)
    ])
    lin = Directions(point, lin.directions * scale, parameter_transforms, prior)

    covs = []
    for step in steps:
        eps = np.full(ndim, float(step))
        for i in range(ndim):
            while not lin.stencil_inside_prior(i, eps[i], more_accurate=True):
                eps[i] /= 2.0
        info_u = info_matrix(
            eps, waveform_model, zero, inner_product_kwargs=inner_product_kwargs, parameter_transforms=lin, **kwargs
        )
        cov_u = covariance(info_mat=info_u, precision=True)
        covs.append(lin.directions @ cov_u @ lin.directions.T)

    diag = np.sqrt(np.diag(info_u))
    sigmas = [np.sqrt(np.diag(cov)) for cov in covs]
    return dict(
        cov=covs[-1],
        directions=lin.directions,
        info_u=info_u,
        smallest_eigenvalue=float(np.linalg.eigvalsh(info_u / np.outer(diag, diag))[0]),
        step_change=float(np.max(np.abs(sigmas[0] / sigmas[-1] - 1.0))) if len(covs) > 1 else np.nan,
    )


def principal_directions(result):
    """Principal axes of the covariance of ``result``, each one standard deviation long.

    Taken from ``info_u`` (well scaled) rather than from the covariance in the basis of the point.
    """
    diag = np.sqrt(np.diag(result["info_u"]))
    values, vectors = np.linalg.eigh(result["info_u"] / np.outer(diag, diag))
    values = np.clip(values, 1e-14, None)
    return (result["directions"] / diag) @ vectors / np.sqrt(values)


def refine(
    waveform_model, point, parameter_transforms=None, directions=None, starts=None, passes=3, target=0.1,
    report=None, **kwargs,
):
    """Information matrix along directions found by the matrix itself.

    Each pass computes the matrix along the current directions and takes the principal axes of the result as the
    next directions. It stops when the smallest eigenvalue of the unit-diagonal matrix in ``u`` exceeds ``target``
    (the directions are then close to uncorrelated) or after ``passes``.

    Args:
        directions: starting directions (default: the plain axes of ``point``).
        starts: first guess of the unit-distance steps of the starting directions (default
            ``1e-7 * max(|point|, 1)`` for the plain axes).
        report: called as ``report(pass_number, result)`` after each pass.

    Returns:
        list of the results of :func:`directions_info_matrix`, one per pass; the last is the answer.
    """
    point = np.asarray(point, dtype=float)
    if directions is None:
        directions = np.eye(len(point))
        if starts is None:
            starts = 1e-7 * np.maximum(np.abs(point), 1.0)
    results = []
    for number in range(1, passes + 1):
        result = directions_info_matrix(waveform_model, point, directions, parameter_transforms, starts=starts, **kwargs)
        results.append(result)
        if report is not None:
            report(number, result)
        if result["smallest_eigenvalue"] > target:
            break
        directions, starts = principal_directions(result), None
    return results


def jacobian_directions(coordinates, point, rel_step=1e-6):
    """Directions of unit steps of ``coordinates(point)``: the inverse of its central-difference Jacobian."""
    point = np.asarray(point, dtype=float)
    jacobian = np.empty((len(point), len(point)))
    for j in range(len(point)):
        step = rel_step * max(abs(point[j]), 1.0)
        up, down = point.copy(), point.copy()
        up[j] += step
        down[j] -= step
        jacobian[:, j] = (coordinates(up) - coordinates(down)) / (2 * step)
    return np.linalg.inv(jacobian)


def compare_covariances(cov, reference):
    """How a covariance compares with a reference one.

    Returns ``(sigma_ratio, lowest, highest)``: the ratio of the standard deviations per parameter (``cov`` over
    ``reference``) and the smallest and largest variance ratio over all directions of parameter space (1 and 1 for
    equal matrices).
    """
    sigma = np.sqrt(np.diag(reference))
    values, vectors = np.linalg.eigh(reference / np.outer(sigma, sigma))
    whiten = (vectors / np.sqrt(values)).T / sigma  # whiten @ reference @ whiten.T = identity
    ratios = np.linalg.eigvalsh(whiten @ cov @ whiten.T)
    return np.sqrt(np.diag(cov)) / sigma, float(ratios[0]), float(ratios[-1])


def compare_with_samples(cov, samples):
    """:func:`compare_covariances` against the covariance of posterior samples (their own noise and
    non-Gaussianity keep the ratios from being exactly 1)."""
    return compare_covariances(cov, np.cov(samples, rowvar=False))


# ------------------------------------------------------------------------------------------------ EMRI
def emri_epochs(point, container, traj, t_data, err=1e-8):
    """Two reference epochs (years after t0) for :func:`emri_measured_coordinates`: 0.5 and 0.93 of the time the
    source spends in the data before it plunges. ``t_data`` is the data span after t0 in years."""
    from ereborpriors.utility import evolve_emri_forward

    physical = container.both_transforms(np.asarray(point, dtype=float)[None, :])[0]
    plunge = evolve_emri_forward(*physical[:6], physical[9], 0.0, physical[11], traj, err=err)[0]
    if plunge > t_data:
        raise NotImplementedError(
            f"The source plunges at {plunge:.3f} yr, after the end of the data ({t_data:.3f} yr): the plunge time "
            "is then not a measured quantity, and coordinates for that case have not been tested."
        )
    return 0.5 * plunge, 0.93 * plunge


def emri_measured_coordinates(point, container, traj, epochs, err=1e-8):
    """Quantities the data measure almost independently, for a point of the initial sampling basis.

    In the order of the basis (``log_m1, m2, a, p0, e0, d_L, cos_qK, phiK, Phi_phi0, Phi_r0, alpha, sin_delta``):
    ``m2 -> plunge time``, ``a -> log f_phi(late)``, ``p0 -> log f_phi(mid)``, ``e0 -> log f_r(mid)``, the two
    phases at ``mid``; the others unchanged. ``epochs = (mid, late)`` in years, fixed numbers (from
    :func:`emri_epochs` at the central point), not recomputed per point.
    """
    from ereborpriors.utility import evolve_emri_forward
    from few.utils.constants import MTSUN_SI
    from few.utils.geodesic import get_fundamental_frequencies

    point = np.asarray(point, dtype=float)
    physical = container.both_transforms(point[None, :])[0]
    m1, m2, a, p0, e0, x = physical[:6]
    phases = dict(Phi_phi0=physical[9], Phi_theta0=0.0, Phi_r0=physical[11], err=err)
    mid = traj(m1, m2, a, p0, e0, x, T=epochs[0], **phases)
    late = traj(m1, m2, a, p0, e0, x, T=epochs[1], **phases)
    plunge = evolve_emri_forward(m1, m2, a, p0, e0, x, physical[9], 0.0, physical[11], traj, err=err)[0]

    def log_frequencies(state):  # azimuthal and radial, in Hz
        omega_phi, _, omega_r = get_fundamental_frequencies(a, state[1][-1], state[2][-1], state[3][-1])
        scale = 2 * np.pi * (m1 + m2) * MTSUN_SI
        return np.log(abs(float(omega_phi)) / scale), np.log(abs(float(omega_r)) / scale)

    out = point.copy()
    out[1] = plunge
    out[2] = log_frequencies(late)[0]
    out[3], out[4] = log_frequencies(mid)
    out[8], out[9] = mid[4][-1], mid[6][-1]
    return out


def run_emri_test(
    wave_gen, container, prior, samples, logl, inner_product_kwargs, basis_settings, passes=3,
    waveform_kwargs=None, save_prefix="./emri_directions",
):
    """The test for ``dev_infomat_emri.py``: the same information matrix two ways, each against the chain.

    1. ``refine`` from the plain axes of the initial basis (pass 1 is the plain-axes matrix itself);
    2. the measured-quantities directions of :func:`emri_measured_coordinates`, refined once by their own
       principal axes if they are not yet close to uncorrelated.

    ``container`` and ``prior`` are those of the initial basis (``EMRIPrior.prior_factory()``), ``samples`` the
    chain in that basis and ``logl`` its log-likelihoods; the point is the max-likelihood sample. Every covariance
    is saved to ``<save_prefix>_results.npz`` as soon as it exists.
    """
    from few.trajectory.inspiral import EMRIInspiral
    from few.trajectory.ode import KerrEccEqFlux
    from lisatools.utils.constants import YRSID_SI

    samples = np.asarray(samples, dtype=float)
    names = list(prior.priors_in.keys())
    point = samples[int(np.argmax(logl))].copy()
    output = {"point": point}
    calls = [0]

    def waveform(*args, **kw):
        calls[0] += 1
        return wave_gen.get_signals_for_residuals(*args, **kw)

    common = dict(
        parameter_transforms=container, prior=prior, inner_product_kwargs=inner_product_kwargs,
        basis_settings=basis_settings,
    )
    if waveform_kwargs:
        common["waveform_kwargs"] = waveform_kwargs

    def show(label, key):
        def report(number, result):
            output[f"cov_{key}_pass{number}"] = result["cov"]
            np.savez(f"{save_prefix}_results.npz", **output)
            if number > 1:
                _, lowest, highest = compare_covariances(result["cov"], output[f"cov_{key}_pass{number - 1}"])
                logger.info("%s, pass %d: variance ratio to pass %d from %.3f to %.3f", label, number, number - 1, lowest, highest)
            sigma_ratio, lowest, highest = compare_with_samples(result["cov"], samples)
            logger.info(
                "%s, pass %d: smallest eigenvalue in its directions %.2e, change between the two steps %.1e, "
                "variance ratio to the chain from %.3f to %.3f over all directions, %d waveforms so far",
                label, number, result["smallest_eigenvalue"], result["step_change"], lowest, highest, calls[0],
            )
            logger.info("   sigma ratio to the chain: %s", ", ".join(f"{n} {r:.2f}" for n, r in zip(names, sigma_ratio)))
        return report

    # everything that needs no waveform first: a mistake here should not cost a run
    half = len(samples) // 2
    _, lowest, highest = compare_with_samples(np.cov(samples[:half], rowvar=False), samples[half:])
    logger.info(
        "reference: the first half of the chain against the second gives variance ratios from %.3f to %.3f; "
        "a matrix cannot be told from the chain more finely than that", lowest, highest,
    )
    traj = EMRIInspiral(func=KerrEccEqFlux, buffer_length=100)
    t_data = float(wave_gen.domain_settings.t_end - wave_gen.waveform_t0) / YRSID_SI
    try:
        epochs = emri_epochs(point, container, traj, t_data)
    except NotImplementedError as error:
        logger.info("measured-quantities directions skipped: %s", error)
        directions = None
    else:
        logger.info("measured-quantities directions: epochs %.3f and %.3f yr (data span %.3f yr)", *epochs, t_data)
        directions = jacobian_directions(lambda x: emri_measured_coordinates(x, container, traj, epochs), point)

    start = time.perf_counter()
    waveform(*container.both_transforms(point[None, :])[0], **(waveform_kwargs or {}))
    logger.info("one waveform: %.2f s", time.perf_counter() - start)

    plain = refine(waveform, point, passes=passes, report=show("plain axes, refined", "plain"), **common)
    output["cov_plain_axes"], output["cov_refined"] = plain[0]["cov"], plain[-1]["cov"]

    if directions is not None:
        # a unit step of a log-frequency or of a year is millions of standard deviations: start small
        measured = refine(
            waveform, point, directions=directions, starts=np.full(len(point), 1e-7), passes=2,
            report=show("measured quantities", "measured"), **common,
        )
        output["cov_measured"], output["cov_measured_refined"] = measured[0]["cov"], measured[-1]["cov"]
        # the check that does not involve the chain: two unrelated sets of starting directions, one matrix
        _, lowest, highest = compare_covariances(output["cov_refined"], output["cov_measured_refined"])
        output["agreement"] = np.array([lowest, highest])
        logger.info(
            "plain axes refined against measured quantities refined: variance ratio from %.3f to %.3f "
            "(1 and 1: the result does not depend on the starting directions)", lowest, highest,
        )

    np.savez(f"{save_prefix}_results.npz", **output)
    logger.info("covariances saved to %s_results.npz (%d waveforms in total)", save_prefix, calls[0])
    return output


# ------------------------------------------------------------------------------------------------ seeds
def draw_inside_prior(rng, mean, cov, prior, size, max_tries=50):
    """``size`` Gaussian draws around ``mean``; those outside the support of ``prior`` are drawn again, as the
    seeding of a run does. Returns the draws and the number of passes that had to redraw."""
    from lisatools.globalfit.infomatrix import _PriorSupport

    support = _PriorSupport(prior)  # wraps the periodic columns before asking the prior
    draws = rng.multivariate_normal(mean, cov, size=size)
    for passes in range(max_tries + 1):
        log_prior = support.logpdf(draws)
        log_prior = log_prior.get() if hasattr(log_prior, "get") else log_prior
        outside = ~np.isfinite(np.asarray(log_prior, dtype=float))
        if not outside.any():
            return draws, passes
        if passes < max_tries:
            draws[outside] = rng.multivariate_normal(mean, cov, size=int(outside.sum()))
    raise RuntimeError(f"{int(outside.sum())} of {size} draws are still outside the prior after {max_tries} redraws.")


def run_emri_seed_test(
    wave_gen, container, prior, samples, point, covariances, inner_product_kwargs, basis_settings,
    num_walkers=60, waveform_kwargs=None, seed=0, save_path=None,
):
    """Waveform distance of seed walkers from ``point``, on the waveform of ``wave_gen``.

    ``d2 = <h(x) - h(point) | h(x) - h(point)>``. Without noise the log-likelihood of ``x`` is ``d2 / 2`` below
    that of ``point``; the ``d2`` of the samples of a Gaussian posterior centred on ``point`` follow a chi-square
    with ``ndim`` degrees of freedom (median 11.3 for 12).

    Seeds: for every ``label: covariance`` of ``covariances``, ``num_walkers`` Gaussian draws around ``point``,
    drawn again when outside the prior; and, as the reference (label ``chain``), ``num_walkers`` of ``samples``.

    Returns:
        dict with ``distances`` (label -> ``d2`` per walker; infinite where the waveform fails), ``seeds``
        (label -> points) and ``redraw_passes`` (label -> passes that had to redraw; the drawn sets only).
        With ``save_path`` the distances and seeds are saved there after each set.
    """
    from lisatools.diagnostic import _place_on_grid, inner_product

    rng = np.random.default_rng(seed)
    waveform_kwargs = waveform_kwargs or {}
    point = np.asarray(point, dtype=float)

    def signal(x):
        physical = container.both_transforms(np.asarray(x, dtype=float)[None, :])[0]
        return _place_on_grid(wave_gen.get_signals_for_residuals(*physical, **waveform_kwargs), basis_settings)

    reference = signal(point)

    def distance(x):
        try:
            h = signal(x)
            difference = h.settings.associated_class(h.arr - reference.arr, h.settings)
            d2 = inner_product(difference, difference, **inner_product_kwargs)
            d2 = float(d2.get() if hasattr(d2, "get") else d2)
        except Exception as error:  # a seed outside the domain of the transform or of the waveform
            logger.info("seed %s has no waveform: %s: %s", np.asarray(x).tolist(), type(error).__name__, error)
            return np.inf
        return d2 if np.isfinite(d2) else np.inf

    seeds, redraw_passes = {}, {}
    for label, cov in covariances.items():
        seeds[label], redraw_passes[label] = draw_inside_prior(rng, point, cov, prior, num_walkers)
    seeds["chain"] = np.asarray(samples, dtype=float)[rng.choice(len(samples), size=num_walkers, replace=False)]

    distances, saved = {}, {"point": point}
    for label, points in seeds.items():
        start = time.perf_counter()
        distances[label] = np.array([distance(x) for x in points])
        finite = distances[label][np.isfinite(distances[label])]
        low, median, high = np.percentile(finite, [16, 50, 84]) if len(finite) else (np.nan,) * 3
        logger.info(
            "seeds %s: waveform distance median %.4g (16%% to 84%%: %.4g to %.4g, largest %.4g), %d of %d without "
            "a waveform, %d redraw passes, %.0f s",
            label, median, low, high, finite.max() if len(finite) else np.nan, len(points) - len(finite),
            len(points), redraw_passes.get(label, 0), time.perf_counter() - start,
        )
        saved[f"distance_{label}"], saved[f"seeds_{label}"] = distances[label], points
        if save_path is not None:
            np.savez(save_path, **saved)
    return dict(distances=distances, seeds=seeds, redraw_passes=redraw_passes)
