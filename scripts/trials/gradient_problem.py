"""The posterior of one (or two) synthetic galactic binaries, as a fast JAX function with a gradient.

The signal, the wavelet grid, the noise model and the inner product are those of lisatools and GBGPU.
The likelihood is heterodyned: the TDI signal is a slow complex function of time times a fixed
reference phase. The slow function is computed at ``K`` nodes and interpolated by a cubic spline. What
the data, the noise and the wavelet transform do to each spline is computed once, with the functions of
``lisatools.jax.wdm``. After that one likelihood is a small sum, as in the signal heterodyne of the fit.
``Problem.compare`` shows how well it agrees with ``GBWDMComputations`` in C++, and the gradient with
``get_ll_grad_wdm``.

Coordinates, per binary, are those in which the fit makes its steps (``gb_observable_basis``), without
the chirp mass, which the signal does not feel once amplitude and frequency derivative are given::

    0 ln(A / A_injected)   1 f_mid * T   2 fdot * T**2   3 phi0   4 cos(iota)   5 psi   6 lambda   7 sin(beta)

``f_mid`` is the frequency in the middle of the data, minus the injected one. Priors as in the fit:
uniform in the distance, in the angles, in the sky, in the frequency within 5 bins, and in the ratio of the frequency derivative to that
of general relativity, from -4 to 6, at a fixed chirp mass.
"""
import functools

import numpy as np

import jax
import jax.numpy as jnp

NF, DT, PIXEL = 180, 20.0, 3600.0            # layers, sampling step [s], length of a pixel [s]
START = 15778800.0                           # start of the data, half a year into the orbit file [s]
GEOMETRY = dict(Nt_sub=256, n_pad=32, N_sparse=256)          # as in the fit
EDGE = 48                                    # pixels left out at each end of the data
MC = 0.3                                     # chirp mass [solar masses]
D = 8
TWO_PI = 2 * np.pi


@jax.custom_jvp
def sincos(x):
    """Sine and cosine in double precision, written so that the compiler can use vector instructions.

    ``jnp.sin`` calls a library function for each number on a CPU, which took most of the time.
    """
    turn = jnp.round(x * (2 / np.pi))
    r = (x - turn * 1.5707963267341256) - turn * 6.077100506506192e-11
    q = r * r
    s = r * (1 + q * (-1 / 6 + q * (1 / 120 + q * (-1 / 5040 + q * (1 / 362880 + q * (
        -1 / 39916800 + q * (1 / 6227020800 - q / 1307674368000)))))))
    c = 1 + q * (-0.5 + q * (1 / 24 + q * (-1 / 720 + q * (1 / 40320 + q * (-1 / 3628800 + q * (
        1 / 479001600 + q * (-1 / 87178291200 + q / 20922789888000)))))))
    quarter = turn - 4 * jnp.floor(turn * 0.25)
    odd = (quarter == 1) | (quarter == 3)
    s, c = jnp.where(odd, c, s), jnp.where(odd, s, c)
    return jnp.where(quarter >= 2, -s, s), jnp.where((quarter == 1) | (quarter == 2), -c, c)


@sincos.defjvp
def _(at, along):
    s, c = sincos(at[0])
    return (s, c), (c * along[0], -s * along[0])


def fdot_gr(f0, mc=MC):
    from lisatools.sampling.gb_observable_basis import fdot_gr as function
    return float(function(f0, mc))


class Problem:
    """Data of one or two binaries, their log-likelihood with its gradient, and the information matrix.

    Args:
        f0: Frequency [Hz].
        days: Length of the data. A multiple of ten days.
        snr: Signal-to-noise ratio of each binary, list or number.
        cosi: cos(inclination) of the first binary.
        offset: Frequency of the second binary minus that of the first, in bins. ``None``: one binary.
        noise_seed: Gaussian noise in the data, or ``None`` for none.
        beta: Inverse temperature of the likelihood.
    """

    def __init__(self, f0=3e-3, days=360, snr=20.0, cosi=0.5, offset=None, noise_seed=None, beta=1.0):
        from gbgpu.gbcomps import GBWDMComputations
        from lisatools.analysiscontainer import AnalysisContainer
        from lisatools.detector import EqualArmlengthOrbits
        from lisatools.domains import WDMSettings, WDMSignal
        from lisatools.sensitivity import XYZ2SensitivityMatrix

        self.Nt = int(round(days * 24))
        self.T = self.Nt * PIXEL
        self.days, self.f_ref, self.beta = days, f0, beta
        layer_df = 1.0 / (2 * NF * DT)
        layer = int(f0 / layer_df)
        self.grid = WDMSettings(
            NF, self.Nt, DT, t0=START, min_freq=(layer - 3) * layer_df, max_freq=(layer + 3.5) * layer_df,
            min_time=EDGE * PIXEL, max_time=(self.Nt - EDGE) * PIXEL, force_backend="cpu")
        orbits = EqualArmlengthOrbits(force_backend="cpu")
        orbits._configure(t_arr=np.arange(-3e5, self.T + 3e5, 1000.0) + START)
        self.comps = {name: GBWDMComputations(self.grid, START, orbits=orbits, tdi_config="2nd generation",
                                              force_backend=name, **GEOMETRY) for name in ("cpu", "jax")}

        # the injected binaries
        self.fgr = fdot_gr(f0) * self.T**2
        first = [0.0, 0.0, self.fgr, 1.3, cosi, 0.6, 2.0, 0.45]
        self.truth = np.array([first] if offset is None else
                              [first, [0.0, offset, self.fgr, 3.4, 0.3, 0.9, 2.0, 0.45]])
        self.S = len(self.truth)
        self.size = np.full(self.S, 1e-22)
        snrs = np.broadcast_to(np.asarray(snr, dtype=float), (self.S,))
        empty = AnalysisContainer(WDMSignal(np.zeros((3, self.grid.Nf_active, self.grid.Nt_active)), self.grid),
                                  XYZ2SensitivityMatrix(self.grid))
        cpp = self.comps["cpu"]
        cpp.get_ll_wdm(self.physical(self.truth), empty)
        self.size = self.size * snrs / np.sqrt(np.asarray(cpp.h_h_out))
        data = np.zeros((3, self.grid.Nf_active, self.grid.Nt_active))
        cpp.fill_global_wdm(self.physical(self.truth), data)
        holder = cpp._as_wdm_holder(empty)
        shape = (self.grid.Nf_active, self.grid.Nt_active)
        self.invC = np.array(holder.linear_psd_arr[0]).reshape(3, 3, *shape)
        if noise_seed is not None:
            cov = np.linalg.inv(np.moveaxis(self.invC, (0, 1), (-2, -1)))
            white = np.random.default_rng(noise_seed).normal(size=shape + (3, 1))
            data = data + np.moveaxis((np.linalg.cholesky(cov) @ white)[..., 0], -1, 0)
        self.data = data
        self.holder = AnalysisContainer(WDMSignal(data.copy(), self.grid), XYZ2SensitivityMatrix(self.grid))

        self.K = 16 if days <= 100 else 40        # 96 per year changes the log-likelihood by 1e-3
        self._nodes()
        self._fold()
        self._functions()

    # ---- coordinates -----------------------------------------------------------------------------
    def physical(self, z, source=None):
        """The nine parameters of GBGPU, for rows of coordinates of one binary each."""
        z = np.atleast_2d(z)
        size = self.size[:len(z)] if source is None else self.size[source]
        fdot = z[:, 2] / self.T**2
        return np.stack([size * np.exp(z[:, 0]), self.f_ref + (z[:, 1] - 0.5 * z[:, 2]) / self.T, fdot,
                         0 * fdot, z[:, 3], np.arccos(z[:, 4]), z[:, 5], z[:, 6], np.arcsin(z[:, 7])], axis=1)

    # ---- the signal at the nodes -------------------------------------------------------------------
    def _nodes(self):
        orbits, tdi = self.comps["jax"].cpp_orbits, self.comps["jax"].cpp_tdi_config
        from lisatools.utils.constants import C_SI
        self.t_nodes = t = START + np.linspace(0.0, self.T, self.K)
        base = np.array([orbits.get_link_ind(link) for link in tdi.tdi_base_links])
        signs = np.zeros((tdi.num_units, tdi.num_channels))
        signs[np.arange(tdi.num_units), tdi.channels] = tdi.tdi_signs
        ltt = np.asarray(orbits.get_light_travel_time_of(jnp.asarray(t)[:, None], np.arange(6)))
        received = t[:, None] - ltt @ tdi.delay_counts(orbits).T
        emitted = received - np.asarray(orbits.get_light_travel_time_of(jnp.asarray(received), base))
        x_rec = np.asarray(orbits.get_pos_of(jnp.asarray(received), orbits.sc_r[base] - 1))
        x_em = np.asarray(orbits.get_pos_of(jnp.asarray(emitted), orbits.sc_e[base] - 1))
        arm = x_rec - x_em
        arm /= np.linalg.norm(arm, axis=-1, keepdims=True)
        self.orbits = orbits
        k = self._direction(self.truth[0, 6], self.truth[0, 7])
        p = self.physical(self.truth)[0]

        def reference_phase(time):
            """Phase of the first injected binary at the first spacecraft."""
            x = np.asarray(orbits.get_pos(jnp.asarray(time), 1))
            tau = time - x @ k / C_SI - START
            return TWO_PI * (p[1] * tau + 0.5 * p[2] * tau**2)

        self.reference_phase = reference_phase
        self.geometry = tuple(jnp.asarray(a) for a in (
            np.stack([emitted, received]) - START, np.stack([x_em, x_rec]) / C_SI, arm, signs,
            reference_phase(t)[:, None]))

    @staticmethod
    def _direction(lam, sb, xp=np):
        cb = xp.sqrt(1.0 - sb * sb)
        return xp.stack([-cb * xp.cos(lam), -cb * xp.sin(lam), -sb])

    def slow_signal(self, z, source):
        """Real and imaginary part of the slow signal at the nodes, ``(K, 6)`` (``get_tdi_Xf_single``)."""
        time, place, arm, signs, reference = self.geometry
        lam, sb, cosi = z[6], z[7], z[4]
        cb = jnp.sqrt(1.0 - sb * sb)
        cl, sl = jnp.cos(lam), jnp.sin(lam)
        k = jnp.stack([-cb * cl, -cb * sl, -sb])
        u_n = arm @ jnp.stack([sl, -cl, 0.0 * sl])
        v_n = arm @ jnp.stack([-sb * cl, -sb * sl, cb])
        factor = 1.0 / (1.0 - arm @ k)
        plus, cross = 0.5 * (u_n * u_n - v_n * v_n) * factor, u_n * v_n * factor

        tau = time - place @ k
        fdot = z[2] / self.T**2
        f0 = self.f_ref + (z[1] - 0.5 * z[2]) / self.T
        phase = TWO_PI * tau * (f0 + 0.5 * fdot * tau) - z[3] - reference
        size = self.size[source] * jnp.exp(z[0]) * (1.0 + 2.0 / 3.0 * fdot / f0 * tau)
        im, re = sincos(phase)
        re, im = size * re, size * im
        re, im = re[0] - re[1], im[0] - im[1]
        p_re, p_im = (plus * re) @ signs, (plus * im) @ signs
        c_re, c_im = (cross * re) @ signs, (cross * im) @ signs

        c2, s2 = jnp.cos(2.0 * z[5]), jnp.sin(2.0 * z[5])
        a, b = -(1.0 + cosi * cosi), 2.0 * cosi
        # the conjugate of weight_p * plus + weight_c * cross of get_polarization_weights
        out_re = a * c2 * p_re + b * s2 * p_im + a * s2 * c_re - b * c2 * c_im
        out_im = a * c2 * p_im - b * s2 * p_re + a * s2 * c_im + b * c2 * c_re
        return jnp.concatenate([out_re, out_im], axis=-1)

    # ---- what data and noise do to each spline -------------------------------------------------------
    def _fold(self):
        from scipy.interpolate import BSpline, make_interp_spline
        from lisatools.jax.wdm.fast_inner_heterodyne import _resolve_alpha, _tukey_window, chunk_layers

        comp, grid = self.comps["jax"], self.grid
        spline = make_interp_spline(self.t_nodes, np.eye(self.K), k=3)
        starts, keep_lo, keep_hi, n_lo, window = self._chunks(comp)
        N, T_chunk = comp.N_sparse, comp.T_chunk
        taper = np.asarray(_tukey_window(N, _resolve_alpha(float(comp.resolved_tukey_alpha), N)))
        layers = jnp.arange(grid.ind_min_f, grid.ind_max_f + 1)
        transform = jax.jit(lambda spectrum, k0: chunk_layers(spectrum, k0, layers, jnp.asarray(window), NF, DT,
                                                              T_chunk))
        self.offsets = J = 5
        linear = np.zeros((self.K, 6))
        gram = np.zeros((self.K, J + 1, 6, 6))
        d_invC = np.einsum("cdmn,dmn->cmn", self.invC, self.data)
        k0 = int(np.floor(self.f_ref * T_chunk + 0.5))
        tau = np.arange(N) * (T_chunk / N)
        for start, lo, hi, first in zip(starts, keep_lo, keep_hi, n_lo):
            n = np.arange(lo, hi)
            where = first - lo + n - grid.ind_min_t
            inside = (where >= 0) & (where < grid.Nt_active)
            if not inside.any():
                continue
            n, where = n[inside], where[inside]
            t = start + tau
            basis = BSpline.design_matrix(np.clip(t, spline.t[3], spline.t[-4]), spline.t, 3).toarray()
            used = np.flatnonzero(np.abs(basis).max(axis=0) > 0)
            carrier = np.exp(1j * (self.reference_phase(t) - TWO_PI * k0 / T_chunk * tau)) * taper
            full = np.zeros((N, self.K), dtype=complex)            # one shape, so one compiled function
            full[:, :len(used)] = np.fft.fft(basis[:, used] * carrier[:, None], axis=0)
            pixels = np.asarray(transform(jnp.asarray(full), k0))[:, n, :len(used)]
            pixels = np.stack([pixels.real, -pixels.imag])                       # (2, layers, times, splines)
            part = np.einsum("cmn,amnk->kac", d_invC[:, :, where], pixels)
            linear[used] += part.reshape(len(used), 6)
            weighted = np.einsum("cdmn,amnk->cdamnk", self.invC[:, :, :, where], pixels)
            part = np.einsum("cdamnk,bmnl->klacbd", weighted, pixels).reshape(len(used), len(used), 6, 6)
            for i, k in enumerate(used):
                for j, l in enumerate(used):
                    if 0 <= l - k <= J:
                        gram[k, l - k] += part[i, j]
        gram[:, 1:] *= 2.0
        self.to_splines = jnp.asarray(spline.c)
        self.linear, self.gram = jnp.asarray(linear), jnp.asarray(gram)
        self.d_d = float(np.sum(d_invC * self.data))

    @staticmethod
    def _chunks(comp):
        from lisatools.wdm_het import compute_chunk_geometry, compute_wdm_window
        g = compute_chunk_geometry(comp.wdm_settings.Nt, comp.Nt_sub, GEOMETRY["n_pad"])
        return (START + g["starts"] * PIXEL, g["keep_lo"], g["keep_hi"], g["n_global_lo"],
                compute_wdm_window(NF, comp.Nt_sub, DT))

    # ---- the functions -----------------------------------------------------------------------------
    def _product(self, x, y):
        """``<x|y>``, with the splines of two signals."""
        later = jnp.arange(self.K)[:, None] + jnp.arange(self.offsets + 1)
        rows = jnp.concatenate([y, jnp.zeros((self.offsets, 6))])[later]
        return jnp.einsum("ka,kjab,kjb->", x, self.gram, rows)

    def splines(self, z):
        z = z.reshape(self.S, D)
        return self.to_splines @ sum(self.slow_signal(z[s], s) for s in range(self.S))

    def log_like(self, z):
        """``<d|h> - <h|h> / 2``."""
        x = self.splines(z)
        return jnp.sum(x * self.linear) - 0.5 * self._product(x, x)

    def _functions(self):
        lo, hi = np.full(D, -np.inf), np.full(D, np.inf)
        lo[[0, 1, 2, 4, 7]], hi[[0, 1, 2, 4, 7]] = [-3.5, -5, -4 * self.fgr, -1, -1], [8.0, 5, 6 * self.fgr, 1, 1]
        self.lo, self.hi = np.tile(lo, self.S), np.tile(hi, self.S)
        #: the priors that the fit adds to the information matrix: 12 / width**2
        width = np.array([np.inf, np.inf, 10 * self.fgr, TWO_PI, 2.0, np.pi, np.inf, np.inf])
        self.prior_information = np.tile(12.0 / width**2, self.S)
        sky = np.array([np.inf] * 6 + [TWO_PI, 2.0])
        self.sky_information = np.tile(12.0 / sky**2, self.S)
        lo, hi = jnp.asarray(self.lo), jnp.asarray(self.hi)
        amplitude = np.arange(self.S) * D

        def prior(z):
            """Logarithm of the prior: uniform in the distance and in everything else, -inf outside of the box."""
            return jnp.where(jnp.all((z >= lo) & (z <= hi)), -jnp.sum(z[amplitude]), -jnp.inf)

        def inner(z):
            """``z``, or the nearest point a little inside of the box, where all derivatives are finite."""
            return jnp.clip(z, lo + 1e-9 * jnp.where(jnp.isfinite(lo), jnp.abs(lo), 0.0),
                            hi - 1e-9 * jnp.where(jnp.isfinite(hi), jnp.abs(hi), 0.0))

        def like(z, flat=False):
            """The log-likelihood; outside of the box that of the nearest point inside. ``flat``: zero."""
            return 0.0 * z[0] if flat else self.log_like(inner(z))

        def like_and_slope(z, flat=False):
            """The same with its gradient."""
            return (0.0 * z[0], 0.0 * z) if flat else jax.value_and_grad(self.log_like)(inner(z))

        def along(z, step):
            """``z + step``, where the path turns back on the same line when it meets an edge of the box.

            The line through both points and its part inside of the box are the same seen from either
            end, so a symmetric step stays symmetric.
            """
            inverse = 1.0 / jnp.where(step == 0.0, 1e-300, step)
            ends = jnp.stack([(lo - z) * inverse, (hi - z) * inverse])
            first, last = jnp.max(jnp.min(ends, axis=0)), jnp.min(jnp.max(ends, axis=0))
            part = jnp.mod((1.0 - first) / (last - first), 2.0)
            part = first + (last - first) * jnp.where(part > 1.0, 2.0 - part, part)
            return jnp.clip(z + step * jnp.where(jnp.isfinite(last - first), part, 1.0), lo, hi)

        def bounce(z, p, T, time):
            """Move from ``z`` with the velocity ``T @ p`` for ``time``, with a reflection at each edge.

            A reflection turns the part of ``p`` around that is normal to the edge in the coordinates in
            which the kinetic energy is ``p @ p / 2``. It keeps energy and volume, and the way back is the
            same. After ten reflections the point is nan, and the path is rejected.
            """
            def leg(carry, _):
                z, p, left = carry
                v = T @ p
                wall = jnp.where(v > 0, hi, lo)
                hit = jnp.where(v == 0.0, jnp.inf, (wall - z) / jnp.where(v == 0.0, 1.0, v))
                i = jnp.argmin(hit)
                reached = hit[i] < left
                go = jnp.where(reached, hit[i], left)
                moved = z + go * v
                moved = jnp.where(reached, moved.at[i].set(wall[i]), moved)
                normal = T[i]
                turned = p - 2.0 * (normal @ p) / (normal @ normal) * normal
                return (moved, jnp.where(reached, turned, p), left - go), None
            (z, p, left), _ = jax.lax.scan(leg, (z, p, time), None, length=11)
            return jnp.where(left > 1e-12 * time, jnp.nan, z), p

        self.prior, self.inner, self.like, self.like_and_slope = prior, inner, like, like_and_slope
        self.along, self.bounce = along, bounce
        #: gradient of the logarithm of the prior
        self.prior_slope = jnp.zeros(self.S * D).at[amplitude].set(-1.0)

    def information(self, z):
        """Information matrix of the likelihood at ``z``: the products of the derivatives of the signal."""
        slopes = jnp.moveaxis(jax.jacfwd(self.splines)(z), -1, 0)
        one_way = jax.vmap(lambda x: jax.vmap(lambda y: self._product(x, y))(slopes))(slopes)
        return 0.5 * (one_way + one_way.T)

    # ---- is it the likelihood of the fit? ------------------------------------------------------------
    def compare(self, points):
        """Against ``GBWDMComputations``: the C++ log-likelihood, and the gradient in JAX.

        ``points`` has rows of coordinates of one binary. Returns the largest and the root mean square
        difference of the log-likelihood, and the largest of the gradient in units of its largest entry.
        """
        assert self.S == 1
        index = np.zeros(len(points), dtype=int)
        physical = self.physical(points, index)
        exact = np.asarray(self.comps["cpu"].get_ll_wdm(physical, self.holder))
        fast = np.asarray(jax.jit(jax.vmap(self.log_like))(jnp.asarray(points)))
        # relative to the first point: a constant does not matter to a sampler
        off = (fast - exact) - np.mean(fast - exact)
        few = slice(0, 4)
        slope = np.asarray(self.comps["jax"].get_ll_grad_wdm(physical[few], self.holder))
        jacobian = np.stack([(self.physical(points[few] + e, index[few]) - self.physical(points[few] - e, index[few]))
                             / 2e-6 for e in 1e-6 * np.eye(D)], axis=-1)
        chained = np.einsum("ni,nij->nj", slope, jacobian)
        own = np.asarray(jax.jit(jax.vmap(jax.grad(self.log_like)))(jnp.asarray(points[few])))
        unit = 1.0 / np.sqrt(np.diag(np.asarray(self.information(jnp.asarray(points[0])))))
        return dict(log_like_max=float(np.abs(off).max()), log_like_rms=float(off.std()),
                    log_like_constant=float(np.mean(fast - exact)),
                    gradient_max=float(np.abs((chained - own) * unit).max()),
                    gradient_size=float(np.abs(own * unit).max()))


def steps_of_the_fit(problem, matrix, z, sky=False, cap=10.0, beta=1.0):
    """The table of step directions of the fit: column ``k`` is one standard deviation along axis ``k``.

    ``_observable_eigen_prepare``: the information matrix, with the uniform priors in it, in units of the
    step scales; its eigenvectors; widths of at most ``cap`` scales. The scales of the angles are the
    widths from the matrix in the nine sampled parameters, whose eigenvalues are kept above 1e-10 of the
    largest. ``matrix`` is that of the likelihood; one binary.
    """
    T, fgr = problem.T, problem.fgr
    total = beta * matrix + jnp.diag(jnp.asarray(problem.prior_information[:D])
                                     + (jnp.asarray(problem.sky_information[:D]) if sky else 0.0))
    snr = jnp.clip(jnp.sqrt(matrix[0, 0]), 1.0, 1e4)
    f0 = problem.f_ref + (z[1] - 0.5 * z[2]) / T
    dist, ratio = 8.0 * jnp.exp(-z[0]), z[2] / fgr
    # derivatives of the coordinates by dist [kpc], f0 [mHz], Mc, phi0, cos_iota, psi, alpha, sin_delta, r
    J = jnp.zeros((D, 9))
    J = J.at[0, 0].set(-1.0 / dist).at[0, 1].set(2e-3 / 3 / f0).at[0, 2].set(5.0 / 3 / MC)
    by_f, by_mc = fgr * ratio * 11.0 / 3 / f0 * 1e-3, fgr * ratio * 5.0 / 3 / MC
    J = J.at[2, 1].set(by_f).at[2, 2].set(by_mc).at[2, 8].set(fgr)
    J = J.at[1, 1].set(1e-3 * T + 0.5 * by_f).at[1, 2].set(0.5 * by_mc).at[1, 8].set(0.5 * fgr)
    for i in range(3, 8):
        J = J.at[i, i].set(1.0)
    values, vectors = jnp.linalg.eigh(J.T @ total @ J)
    values = jnp.maximum(jnp.abs(values), 1e-10 * jnp.max(jnp.abs(values)))
    widths = jnp.sqrt(jnp.sum(vectors**2 / values, axis=1))[3:8]
    scale = jnp.concatenate([jnp.array([1.0, 0.5513, 4.2705]) / snr, widths])
    values, vectors = jnp.linalg.eigh(total * scale[:, None] * scale[None, :])
    sigma = jnp.minimum(1.0 / jnp.sqrt(jnp.maximum(values, 1e-300)), cap)
    return scale[:, None] * vectors * sigma


def joint_steps(problem, matrix, sky=False, beta=1.0, cap=10.0):
    """A table for any number of coordinates, from the matrix in units of its own diagonal."""
    total = beta * matrix + jnp.diag(jnp.asarray(problem.prior_information)
                                     + (jnp.asarray(problem.sky_information) if sky else 0.0))
    unit = 1.0 / jnp.sqrt(jnp.diag(total))
    values, vectors = jnp.linalg.eigh(total * unit[:, None] * unit[None, :])
    return unit[:, None] * vectors * jnp.minimum(1.0 / jnp.sqrt(jnp.maximum(jnp.abs(values), 1e-10)), cap)


make = functools.lru_cache(maxsize=None)(Problem)
