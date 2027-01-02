"""Samplers for one posterior, with and without the gradient, that share everything except the step.

Each step uses a table ``T`` of directions: column ``k`` is one standard deviation along axis ``k``, so
``T @ T.T`` is the covariance that the metric stands for. The chains come in two halves. The table of a
chain is computed at the present point of its partner in the other half, and kept for ``renew`` evaluations.
Given the other half it is fixed, so every step below is exact. ``own=True`` computes it at the point of
the chain itself, as the fit does; that is not exact.

At the edges of the prior a step either ends outside and is rejected, as in the fit, or it turns back
(``bounce=True``, ``Problem.along`` and ``Problem.bounce``).

Cost is counted in evaluations of the likelihood and of the likelihood with its gradient, per chain.
"""
import functools

import numpy as np

import jax
import jax.numpy as jnp

from gradient_problem import D, TWO_PI, joint_steps, steps_of_the_fit


# ---- tables --------------------------------------------------------------------------------------
def table_function(problem, metric):
    """A function of points ``(number, n)`` and an inverse temperature that gives their tables ``T``.

    ``metric``: ``fit``; ``sky``, with the prior of the sky in it too; ``four`` and ``all``, the same from
    the mean of the matrices of four partners, and of all; ``hessian``; ``joint`` for two binaries.
    """
    n = problem.S * D

    def steps(matrix, z, beta, sky):
        out = jnp.zeros((n, n))
        for s in range(problem.S):
            part = slice(s * D, (s + 1) * D)
            out = out.at[part, part].set(steps_of_the_fit(problem, matrix[part, part], z[part], beta=beta, sky=sky))
        return out

    def table(z, beta):
        if metric in ("fit", "sky"):
            return steps(problem.information(z), z, beta, metric == "sky")
        if metric == "joint":
            return joint_steps(problem, problem.information(z), sky=True, beta=beta)
        if metric == "hessian":                 # |-H| as hessian_wdm(psd_fix=True) makes it, plus the priors
            H = -jax.hessian(problem.log_like)(z)
            unit = jnp.sqrt(jnp.abs(jnp.diag(H)))
            values, vectors = jnp.linalg.eigh(H / unit[:, None] / unit[None, :])
            return joint_steps(problem, (vectors * jnp.abs(values)) @ vectors.T * unit[:, None] * unit[None, :],
                               sky=True, beta=beta)
        raise ValueError(metric)

    def tables(z, beta):
        z = jax.vmap(problem.inner)(z)
        if metric not in ("four", "all"):
            return jax.vmap(table, (0, None))(z, beta)
        matrices = jax.vmap(problem.information)(z)
        number = 4 if metric == "four" else len(z)
        mean = sum(jnp.roll(matrices, i, axis=0) for i in range(number)) / number
        return jax.vmap(steps, (0, 0, None, None))(mean, z, beta, True)
    return tables


def images(problem):
    """Shifts of one binary that give the same signal: psi + 90 deg with phi0 + 180 deg, and full turns."""
    rows = [(a, b, c) for a in range(-3, 4) for b in range(-2, 3) for c in (-1, 0, 1)]
    out = np.zeros((len(rows), D))
    for i, (a, b, c) in enumerate(rows):
        out[i, 5], out[i, 3], out[i, 6] = a * np.pi / 2, a * np.pi + b * TWO_PI, c * TWO_PI
    return jnp.asarray(out)


# ---- one step of one chain -----------------------------------------------------------------------
def make_step(problem, method, bounce, flat, **o):
    """``step(key, state, aux, beta)``; the state is the point, its log-likelihood and the gradient of that."""
    like = functools.partial(problem.like, flat=flat)
    like_and_slope = functools.partial(problem.like_and_slope, flat=flat)
    along = problem.along if bounce else lambda z, step: z + step
    drift = problem.bounce if bounce else lambda z, p, T, time: (z + time * T @ p, p)
    n = problem.S * D

    def log(state, beta):
        return beta * state[1] + problem.prior(state[0])

    def decide(key, log_ratio, new, old):
        accept = jnp.log(jax.random.uniform(key)) < jnp.where(jnp.isnan(log_ratio), -jnp.inf, log_ratio)
        return jax.tree.map(lambda a, b: jnp.where(accept, a, b), new, old), accept.astype(float)

    def walk(key, state, step, beta):
        z = along(state[0], step)
        new = (z, like(z), state[2])
        return decide(key, log(new, beta) - log(state, beta), new, state)

    def axis(key, state, aux, beta):
        k1, k2, k3 = jax.random.split(key, 3)
        pick = jax.random.randint(k1, (), 0, n)
        return walk(k3, state, o["scale"] * aux[0][:, pick] * jax.random.normal(k2), beta)

    def joint(key, state, aux, beta):
        k1, k2 = jax.random.split(key)
        return walk(k2, state, o["scale"] * aux[0] @ jax.random.normal(k1, (n,)), beta)

    def hmc(key, state, aux, beta):
        """A path of ``leaps`` leapfrog steps. One step is the Langevin step with a Metropolis test (MALA)."""
        k1, k2, k3 = jax.random.split(key, 3)
        T, e = aux[0], o["eps"] * jax.random.uniform(k1, (), minval=0.8, maxval=1.2)
        p0 = jax.random.normal(k2, (n,))

        def kick(p, slope):
            return p + 0.5 * e * T.T @ (beta * slope + problem.prior_slope)

        def leap(carry, _):
            (z, _, slope), p = carry
            z, p = drift(z, kick(p, slope), T, e)
            new = (z, *like_and_slope(z))
            return (new, kick(p, new[2])), None
        (new, p), _ = jax.lax.scan(leap, (state, p0), None, length=o["leaps"])
        return decide(k3, log(new, beta) - log(state, beta) - 0.5 * (p @ p - p0 @ p0), new, state)

    def independent(key, state, aux, beta):
        """A draw from a Student t around the centre of the table, with all images of the centre."""
        k1, k2, k3 = jax.random.split(key, 3)
        (T, centre, inverse), nu = aux, 8.0
        u = jax.random.normal(k1, (n,)) / jnp.sqrt(jax.random.gamma(k2, nu / 2) / (nu / 2))
        z = centre + o["scale"] * T @ u

        def log_q(z):
            r = (z - centre + shifts) @ inverse.T / o["scale"]
            return jax.scipy.special.logsumexp(-0.5 * (nu + n) * jnp.log1p(jnp.sum(r * r, axis=-1) / nu))
        new = (z, like(z), state[2])
        return decide(k3, log(new, beta) - log(state, beta) + log_q(state[0]) - log_q(z), new, state)

    shifts = images(problem) if method == "independent" else None
    return dict(axis=axis, joint=joint, hmc=hmc, independent=independent)[method]


def per_chain(options, method, steps):
    """Evaluations of one chain: of the likelihood alone, and with the gradient."""
    return dict(values=0, gradients=steps * options["leaps"]) if method == "hmc" else dict(values=steps, gradients=0)


def run(problem, method, z0, seed, rows, thin=1, renew=400, metric="fit", bounce=False, flat=False, own=False,
        cold_table=False, **options):
    """``rows`` recorded points of each chain, ``thin`` steps apart, at the temperature of the problem.

    Returns:
        dict: ``chain`` ``(rows, chains, n)``, ``log`` (the log-density), ``accept`` per chain, and the
        ``values`` and ``gradients`` computed per chain.
    """
    step = jax.vmap(make_step(problem, method, bounce, flat, **options), (0, 0, 0, None))
    table, beta = table_function(problem, metric), problem.beta

    def centres(z, T):
        # the centre: one step of Newton's method from the partner, from one gradient
        move = T.T @ (beta * problem.like_and_slope(z, flat)[1] + problem.prior_slope)
        return problem.inner(z + T @ move * jnp.minimum(1.0, 4.0 / jnp.linalg.norm(move))), jnp.linalg.inv(T)

    def auxiliary(z):
        T = table(z, 1.0 if cold_table else beta)
        return (T, *jax.vmap(centres)(z, T)) if method == "independent" else (T,)
    chains, half = len(z0), len(z0) // 2
    renew = max(thin, renew // options.get("leaps", 1) // thin * thin)          # in steps, from evaluations
    per_block = renew // thin

    def advance(state, partner, key):
        aux = auxiliary(state[0] if own else partner)

        def one(state, key):
            return step(jax.random.split(key, half), state, aux, beta)

        def recorded(state, key):
            state, acc = jax.lax.scan(one, state, jax.random.split(key, thin))
            return state, (state[0], state[1], acc.mean(axis=0))
        return jax.lax.scan(recorded, state, jax.random.split(key, per_block))

    def block(carry, key):
        a, b = carry
        k1, k2 = jax.random.split(key)
        a, out_a = advance(a, b[0], k1)
        b, out_b = advance(b, a[0], k2)
        return (a, b), jax.tree.map(lambda x, y: jnp.concatenate([x, y], axis=1), out_a, out_b)

    blocks = int(np.ceil(rows / per_block))

    @jax.jit
    def go(z0, key):
        state = (z0, *jax.vmap(functools.partial(problem.like_and_slope, flat=flat))(z0))
        split = tuple(jax.tree.map(lambda x: x[i * half:(i + 1) * half], state) for i in range(2))
        return jax.lax.scan(block, split, jax.random.split(key, blocks))[1]

    chain, log, accept = (np.asarray(x) for x in go(jnp.asarray(z0), jax.random.PRNGKey(seed)))
    chain, log = (x.reshape(-1, *x.shape[2:])[:rows] for x in (chain, log))
    return dict(chain=chain, log=log, accept=accept.reshape(-1, chains).mean(axis=0),
                **per_chain(options, method, rows * thin))


def ladder(snr, floor=3.0):
    """Inverse temperatures, a factor of two apart, until the signal-to-noise ratio is ``floor``."""
    number = max(3, int(np.ceil(np.log2((snr / floor) ** 2))) + 1)
    return np.geomspace(1.0, min((floor / snr) ** 2, 0.25), number)


def run_tempered(problem, method, z0, seed, sweeps, betas, evaluations=25, metric="fit", bounce=False,
                 cold_table=False, **options):
    """The same with a ladder of temperatures: ``evaluations`` at each rung, then a pass of swaps.

    ``z0`` is ``(rungs, chains, n)``. Returns the coldest chains, one row per sweep, and all last points.
    The swaps go through all pairs of neighbours, those that begin with an even rung first.
    """
    step = jax.vmap(jax.vmap(make_step(problem, method, bounce, False, **options), (0, 0, 0, None)))
    table = jax.vmap(table_function(problem, metric))
    betas = jnp.asarray(betas * problem.beta)
    rungs, half = len(betas), z0.shape[1] // 2
    steps = evaluations // options.get("leaps", 1)

    def sweep(states, key):
        accepted = []
        for i in (0, 1):
            key, k1 = jax.random.split(key)
            aux = (table(states[1 - i][0], jnp.ones_like(betas) if cold_table else betas),)

            def go(state, k, aux=aux):
                return step(jax.random.split(k, (rungs, half)), state, aux, betas)
            new, acc = jax.lax.scan(go, states[i], jax.random.split(k1, steps))
            accepted.append(acc.mean(axis=(0, 2)))
            for first in (0, 1):
                key, k2 = jax.random.split(key)
                cold = jnp.arange(first, rungs - 1, 2)
                ratio = (betas[cold] - betas[cold + 1])[:, None] * (new[1][cold + 1] - new[1][cold])
                swap = jnp.log(jax.random.uniform(k2, ratio.shape)) < ratio

                def exchange(a, cold=cold, swap=swap):
                    s = swap.reshape(swap.shape + (1,) * (a.ndim - 2))
                    c, h = a[cold], a[cold + 1]
                    return a.at[cold].set(jnp.where(s, h, c)).at[cold + 1].set(jnp.where(s, c, h))
                new = jax.tree.map(exchange, new)
            states = (new, states[1]) if i == 0 else (states[0], new)
        out = tuple(jnp.concatenate([s[j][0] for s in states]) for j in (0, 1))
        return states, (*out, (accepted[0] + accepted[1]) / 2)

    @jax.jit
    def go(z0, key):
        state = (z0, *jax.vmap(jax.vmap(problem.like_and_slope))(z0))
        split = tuple(jax.tree.map(lambda x: x[:, i * half:(i + 1) * half], state) for i in range(2))
        states, out = jax.lax.scan(sweep, split, jax.random.split(key, sweeps))
        return jnp.concatenate([s[0] for s in states], axis=1), out

    last, (chain, log, accept) = go(jnp.asarray(z0), jax.random.PRNGKey(seed))
    return dict(chain=np.asarray(chain), log=np.asarray(log), accept=np.asarray(accept).mean(axis=0),
                last=np.asarray(last), **per_chain(options, method, sweeps * steps))


# ---- NUTS: the class of Eryn -----------------------------------------------------------------------
class Evaluations:
    """A batched ``(log-density, gradient)``, which remembers the last points.

    Eryn's ``NUTSSampler`` asks for the gradient twice per leapfrog step and for the density once more.
    ``asked`` counts its calls, ``made`` those that were needed.
    """

    def __init__(self, function, spoil=None):
        self.function, self.spoil, self.kept = function, spoil, {}
        self.asked = self.made = 0

    def _get(self, x):
        self.asked += 1
        key = x.tobytes()
        if key not in self.kept:
            self.made += 1
            if len(self.kept) > 6:
                self.kept.pop(next(iter(self.kept)))
            self.kept[key] = tuple(np.array(a) for a in self.function(x))
        return self.kept[key]

    def value(self, x):
        return self._get(x)[0]

    def slope(self, x):
        out = self._get(x)[1]
        return out if self.spoil is None else self.spoil(x, out.copy())


def run_nuts(problem, z0, seed, rows, eps, renew=60, metric="fit", bounce=False, flat=False, own=False,
             depth=6, spoil=None):
    """The same with ``eryn.moves.NUTSSampler``. ``own``: the metric as a function of the position."""
    from eryn.moves import NUTSSampler

    beta = problem.beta
    tables = jax.jit(lambda z: table_function(problem, metric)(z, beta))
    drift = jax.jit(jax.vmap(problem.bounce))

    class Counted(NUTSSampler):
        """Counts the leapfrog steps of each chain up to the end of its own tree, and turns back at the edges."""
        level = 0

        def step(self, x):
            self.alive, self.steps = np.ones(len(x), dtype=bool), np.zeros(len(x))
            self.ends = [x.copy(), None, x.copy(), None]
            return super().step(x)

        def _leapfrog(self, x, r, eps_signed):
            if not bounce:
                return super()._leapfrog(x, r, eps_signed)
            # in the coordinates in which the kinetic energy is p @ p / 2: r = T^-T p
            p = np.einsum("nji,nj->ni", self.T, r + 0.5 * eps_signed[:, None] * self._safe_grad(x))
            sign = np.sign(eps_signed)[:, None]
            x, p = (np.array(a) for a in drift(x, sign * p, self.T, np.abs(eps_signed)))
            x = np.where(np.isfinite(x), x, 1e9)                          # outside: the path ends there
            r = np.linalg.solve(np.swapaxes(self.T, 1, 2), (sign * p)[:, :, None])[:, :, 0]
            return x, r + 0.5 * eps_signed[:, None] * self._safe_grad(x)

        def _build_tree(self, x, r, log_u, v, j, eps, H0):
            self.level += 1
            out = super()._build_tree(x, r, log_u, v, j, eps, H0)
            self.level -= 1
            if self.level == 0:
                if self.ends[1] is None:
                    self.ends[1], self.ends[3] = r.copy(), r.copy()
                self.steps += self.alive * 2.0**j
                back = (v < 0)[:, None]
                for i, name in enumerate(("x_m", "r_m", "x_p", "r_p")):
                    self.ends[i] = np.where(back if i < 2 else ~back, out[name], self.ends[i])
                x_m, r_m, x_p, r_p = self.ends
                turn = (np.sum((x_p - x_m) * self._velocity(r_m), axis=-1) < 0) | (
                    np.sum((x_p - x_m) * self._velocity(r_p), axis=-1) < 0)
                self.alive &= (out["s"] > 0) & ~turn
            return out

    def mass(x, sampler, keep):
        sampler.T = np.array(tables(x) if keep is None else keep)
        return np.linalg.inv(sampler.T @ np.swapaxes(sampler.T, 1, 2))

    @jax.jit
    @jax.vmap
    def density(z):
        like, slope = problem.like_and_slope(z, flat)
        return beta * like + problem.prior(z), beta * slope + problem.prior_slope
    evaluations = Evaluations(density, spoil)
    half, n = len(z0) // 2, z0.shape[1]
    halves = [np.array(z0[:half]), np.array(z0[half:])]
    random = np.random.RandomState(seed)
    chain, log = np.empty((rows, 2 * half, n)), np.empty((rows, 2 * half))
    moved, steps, batched = np.zeros(2 * half), np.zeros(2 * half), 0
    for first in range(0, rows, renew):
        count = min(renew, rows - first)
        for i in (0, 1):
            keep = None if own else tables(halves[1 - i])
            sampler = Counted(evaluations.slope, evaluations.value, n, step_size=eps, max_tree_depth=depth,
                              metric=lambda x: mass(x, sampler, keep), random=random)
            x, mine = halves[i], slice(i * half, (i + 1) * half)
            for row in range(first, first + count):
                x, acc = sampler.step(x)
                chain[row, mine], moved[mine] = x, moved[mine] + acc
                log[row, mine] = evaluations.value(x)
                steps[mine] += sampler.steps
                batched += 2**sampler.last_tree_depth - 1
            halves[i] = x
    return dict(chain=chain, log=log, accept=moved / rows, values=0, gradients=float(steps.mean()),
                in_batch=batched / 2, asked_per_needed=evaluations.asked / evaluations.made)


# ---- how many independent draws ---------------------------------------------------------------------
NAMES = ("lnA", "f_mid", "fdot", "phi0", "cos_iota", "psi", "lambda", "sin_beta")
TURNS = {3: 2, 5: 4, 6: 1}              # (psi + 90 deg, phi0 + 180 deg) is the same signal: 4 psi and 2 phi0


def quantities(chain, log, about=None):
    """What is looked at, ``(rows, chains, number)``: angles as a sine about their circular mean.

    ``about`` is a chain that gives the circular means, default ``chain`` itself.
    """
    out, names = [], []
    for i in range(chain.shape[-1]):
        x, name, turns = chain[..., i], NAMES[i % D], TURNS.get(i % D)
        if turns:
            x = np.sin(turns * x - np.angle(np.exp(1j * turns * (chain if about is None else about)[..., i]).mean()))
        out.append(x)
        names.append(name + ("" if i < D else "_2"))
    return np.stack(out + [log], axis=-1), names + ["log"]


def effective(x, between=True):
    """Independent draws in chains ``(rows, chains, number)``, with the variance between the chains.

    Gelman et al., Bayesian Data Analysis, 3rd edition, section 11.5, and the initial monotone sequence
    of Geyer, as in Stan. ``between=False`` leaves out that the means of the chains differ, for chains
    that stay in different modes: how fast a chain forgets its place in its own mode.
    """
    rows, chains, _ = x.shape
    centred = x - x.mean(axis=0)
    size = 2 ** int(np.ceil(np.log2(2 * rows)))
    spectrum = np.fft.rfft(centred, n=size, axis=0)
    covariance = np.fft.irfft(np.abs(spectrum) ** 2, n=size, axis=0)[:rows] / rows
    W = covariance[0].mean(axis=0) * rows / (rows - 1)
    total = W * (rows - 1) / rows + (x.mean(axis=0).var(axis=0, ddof=1) if between else 0.0)
    rho = 1.0 - (W - covariance.mean(axis=1) * rows / (rows - 1)) / total
    rho[0] = 1.0
    pairs = rho[:rows // 2 * 2].reshape(rows // 2, 2, -1).sum(axis=1)
    out = np.empty(x.shape[-1])
    for i in range(len(out)):
        p = pairs[:, i]
        end = np.argmax(p < 0) if (p < 0).any() else len(p)
        out[i] = rows * chains / max(-1.0 + 2.0 * np.minimum.accumulate(p[:end]).sum(), 1.0 / np.log10(rows * chains))
    return out


def summary(result, reference=None, groups=8):
    """Independent draws per evaluation, for each quantity, with the scatter of ``groups`` sets of chains."""
    x, names = quantities(result["chain"], result["log"], None if reference is None else reference["chain"])
    rows, chains, _ = x.shape
    each, size = result["values"] + result["gradients"], chains // groups                # evaluations of one chain
    out = dict(names=names, accept=np.atleast_1d(result["accept"]).tolist(), values=result["values"],
               gradients=result["gradients"], rows=rows, chains=chains)
    for name, between in (("rate", True), ("rate_within", False)):
        out[name] = (effective(x, between) / (chains * each)).tolist()
        parts = np.array([effective(x[:, i * size:(i + 1) * size], between) / (size * each) for i in range(groups)])
        out[name + "_error"] = (parts.std(axis=0, ddof=1) / np.sqrt(groups)).tolist()
    mean, std = x.mean(axis=(0, 1)), x.std(axis=(0, 1))
    error = std / np.sqrt(np.maximum(np.array(out["rate"]) * chains * each, 1.0))
    out.update(mean=mean.tolist(), std=std.tolist(), mean_error=error.tolist())
    if reference is not None:                   # difference to the reference, in units of its error, and in widths
        out["offset"] = ((mean - reference["mean"]) / np.hypot(error, reference["error"])).tolist()
        out["offset_in_widths"] = ((mean - reference["mean"]) / reference["std"]).tolist()
        out["offset_in_widths_error"] = (np.hypot(error, reference["error"]) / reference["std"]).tolist()
    return out | {k: result[k] for k in ("in_batch", "asked_per_needed") if k in result}
