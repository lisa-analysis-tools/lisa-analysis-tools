"""Samplers for one posterior, with and without the gradient, that share everything except the step.

Each step uses a table ``T`` of directions: column ``k`` is one standard deviation along axis ``k``, so
``T @ T.T`` is the covariance that the metric stands for. The chains come in two halves. The table of a
chain is computed at the present point of its partner in the other half, and kept for ``renew`` evaluations.
Given the other half it is fixed, so every step below is exact. ``own=True`` computes it at the point of
the chain itself, which is not exact.

Cost is counted in evaluations of the likelihood and of the likelihood with its gradient, per chain.
"""
import functools

import numpy as np

import jax
import jax.numpy as jnp

from gradient_problem import D, TWO_PI, joint_steps, steps_of_the_fit


# ---- tables --------------------------------------------------------------------------------------
def table_function(problem, metric, tempered=True):
    """The tables ``T`` at points ``(number, n)``.

    ``metric``: ``fit``; ``sky``, with the prior of the sky in it too; ``four``, the same from the mean of
    the matrices of four partners; ``hessian``; ``joint`` for two binaries; or a fixed covariance.
    """
    beta = problem.beta if tempered else 1.0
    n = problem.S * D

    def blocks(matrix, z, **kw):
        out = jnp.zeros((n, n))
        for s in range(problem.S):
            part = slice(s * D, (s + 1) * D)
            out = out.at[part, part].set(steps_of_the_fit(problem, matrix[part, part], z[part], beta=beta, **kw))
        return out

    def table(z):
        if not isinstance(metric, str):
            return jnp.asarray(np.linalg.cholesky(np.asarray(metric)))
        if metric == "fit":
            return blocks(problem.information(z), z)
        if metric == "sky":
            return blocks(problem.information(z), z, sky=True)
        if metric == "joint":
            return joint_steps(problem, problem.information(z), beta=beta)
        if metric == "hessian":                 # |-H| as hessian_wdm(psd_fix=True) makes it, plus the priors
            H = -jax.hessian(problem.log_like)(z)
            unit = jnp.sqrt(jnp.abs(jnp.diag(H)))
            values, vectors = jnp.linalg.eigh(H / unit[:, None] / unit[None, :])
            return joint_steps(problem, (vectors * jnp.abs(values)) @ vectors.T * unit[:, None] * unit[None, :],
                               sky=True, beta=beta)
        raise ValueError(metric)

    if not (isinstance(metric, str) and metric == "four"):
        return jax.vmap(table)

    def average(z):                             # the mean of the matrices of four partners
        matrices = jax.vmap(problem.information)(z)
        mean = sum(jnp.roll(matrices, i, axis=0) for i in range(4)) / 4
        return jax.vmap(lambda m, z: steps_of_the_fit(problem, m, z, sky=True, beta=beta))(mean, z)
    return average


def images(problem):
    """Shifts of one binary that give the same signal: psi + 90 deg with phi0 + 180 deg, and full turns."""
    rows = [(a, b, c) for a in range(-3, 4) for b in range(-2, 3) for c in (-1, 0, 1)]
    out = np.zeros((len(rows), D))
    for i, (a, b, c) in enumerate(rows):
        out[i, 5], out[i, 3], out[i, 6] = a * np.pi / 2, a * np.pi + b * TWO_PI, c * TWO_PI
    return jnp.asarray(out)


# ---- one step of one chain -----------------------------------------------------------------------
def make_step(problem, method, mirror, flat, **o):
    value = functools.partial(problem.value, flat=flat, mirror=mirror)
    density = functools.partial(problem.density, flat=flat, mirror=mirror)
    n = problem.S * D

    def decide(key, log_ratio, new, old):
        accept = jnp.log(jax.random.uniform(key)) < log_ratio
        return jax.tree.map(lambda a, b: jnp.where(accept, a, b), new, old), accept.astype(float)

    def axis(key, state, aux):
        k1, k2, k3 = jax.random.split(key, 3)
        pick = jax.random.randint(k1, (), 0, n)
        z = state[0] + o["scale"] * aux[0][:, pick] * jax.random.normal(k2)
        new = (z, value(z), state[2])
        return decide(k3, new[1] - state[1], new, state)

    def joint(key, state, aux):
        k1, k2 = jax.random.split(key)
        z = state[0] + o["scale"] * aux[0] @ jax.random.normal(k1, (n,))
        new = (z, value(z), state[2])
        return decide(k2, new[1] - state[1], new, state)

    def mala(key, state, aux):
        k1, k2 = jax.random.split(key)
        T, e = aux[0], o["eps"]
        noise = jax.random.normal(k1, (n,))
        move = 0.5 * e**2 * T.T @ state[2] + e * noise
        z = state[0] + T @ move
        new = (z, *density(z))
        back = (-move - 0.5 * e**2 * T.T @ new[2]) / e
        return decide(k2, new[1] - state[1] - 0.5 * (back @ back - noise @ noise), new, state)

    def hmc(key, state, aux):
        k1, k2, k3 = jax.random.split(key, 3)
        T, e = aux[0], o["eps"] * jax.random.uniform(k1, (), minval=0.8, maxval=1.2)
        p0 = jax.random.normal(k2, (n,))

        def leap(carry, _):
            z, lp, g, p = carry
            p = p + 0.5 * e * T.T @ g
            z = z + e * T @ p
            lp, g = density(z)
            return (z, lp, g, p + 0.5 * e * T.T @ g), None
        (z, lp, g, p), _ = jax.lax.scan(leap, (*state, p0), None, length=o["leaps"])
        ratio = lp - state[1] - 0.5 * (p @ p - p0 @ p0)
        return decide(k3, jnp.where(jnp.isnan(ratio), -jnp.inf, ratio), (z, lp, g), state)

    def independent(key, state, aux):
        """A draw from a Student t around the centre of the table, with all images of the centre."""
        k1, k2, k3 = jax.random.split(key, 3)
        (T, centre, inverse), nu = aux, 8.0
        u = jax.random.normal(k1, (n,)) / jnp.sqrt(jax.random.gamma(k2, nu / 2) / (nu / 2))
        z = centre + o["scale"] * T @ u

        def log_q(z):
            r = (z - centre + shifts) @ inverse.T / o["scale"]
            return jax.scipy.special.logsumexp(-0.5 * (nu + n) * jnp.log1p(jnp.sum(r * r, axis=-1) / nu))
        new = (z, value(z), state[2])
        new, acc = decide(k3, new[1] - state[1] + log_q(state[0]) - log_q(z), new, state)
        return new, acc

    shifts = images(problem) if method == "independent" else None
    return dict(axis=axis, joint=joint, mala=mala, hmc=hmc, independent=independent)[method]


NEEDS_GRADIENT = ("mala", "hmc")


def run(problem, method, z0, seed, rows, thin=1, renew=400, metric="fit", mirror=False, flat=False, own=False,
        tempered=True, **options):
    """``rows`` recorded points of each chain, ``thin`` steps apart.

    Returns:
        dict: ``chain`` ``(rows, chains, n)``, ``log`` (the log-density), ``accept`` per chain, and the
        ``values`` and ``gradients`` computed per chain.
    """
    step = jax.vmap(make_step(problem, method, mirror, flat, **options))
    table = table_function(problem, metric, tempered)
    density = functools.partial(problem.density, flat=flat)

    def centres(z, T):
        # the centre: one step of Newton's method from the partner, from one gradient
        move = T.T @ density(z)[1]
        return problem.fold(z + T @ move * jnp.minimum(1.0, 4.0 / jnp.linalg.norm(move)))[0], jnp.linalg.inv(T)

    def auxiliary(z):
        T = table(z)
        return (T, *jax.vmap(centres)(z, T)) if method == "independent" else (T,)
    chains, half = len(z0), len(z0) // 2
    renew = max(thin, renew // options.get("leaps", 1) // thin * thin)          # in steps, from evaluations
    per_block = renew // thin

    def tidy(state):                            # the mirror image inside of the box, which has the same density
        if not mirror:
            return state
        z, sign = jax.vmap(problem.fold)(state[0])
        return z, state[1], state[2] * sign

    def advance(state, partner, key):
        aux = auxiliary(state[0] if own else partner)

        def one(state, key):
            state, acc = step(jax.random.split(key, half), state, aux)
            return tidy(state), acc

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
        value, slope = jax.vmap(density)(z0)
        state = z0, value, slope
        split = tuple(jax.tree.map(lambda x: x[i * half:(i + 1) * half], state) for i in range(2))
        return jax.lax.scan(block, split, jax.random.split(key, blocks))[1]

    chain, log, accept = (np.asarray(x) for x in go(jnp.asarray(z0), jax.random.PRNGKey(seed)))
    chain, log = (x.reshape(-1, *x.shape[2:])[:rows] for x in (chain, log))
    steps = rows * thin
    gradients = steps * options.get("leaps", 1) if method in NEEDS_GRADIENT else 0
    return dict(chain=chain, log=log, accept=accept.reshape(-1, chains).mean(axis=0),
                values=0 if gradients else steps, gradients=gradients)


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


def run_nuts(problem, z0, seed, rows, eps, renew=60, metric="fit", mirror=False, flat=False, own=False,
             depth=6, spoil=None):
    """The same with ``eryn.moves.NUTSSampler``. ``own``: the metric as a function of the position."""
    from eryn.moves import NUTSSampler

    class Counted(NUTSSampler):
        """Counts the leapfrog steps of each chain up to the end of its own tree."""
        level = 0

        def step(self, x):
            self.alive, self.steps = np.ones(len(x), dtype=bool), np.zeros(len(x))
            self.ends = [x.copy(), None, x.copy(), None]
            return super().step(x)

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

    density = jax.jit(jax.vmap(functools.partial(problem.density, flat=flat, mirror=mirror)))
    table = table_function(problem, metric)
    masses = jax.jit(lambda z: jax.vmap(lambda T: jnp.linalg.inv(T @ T.T))(table(z)))
    fold = jax.jit(jax.vmap(problem.fold))
    evaluations = Evaluations(lambda x: density(x), spoil)
    half, n = len(z0) // 2, z0.shape[1]
    halves = [np.array(z0[:half]), np.array(z0[half:])]
    random = np.random.RandomState(seed)
    chain, log = np.empty((rows, 2 * half, n)), np.empty((rows, 2 * half))
    moved, steps, batched = np.zeros(2 * half), np.zeros(2 * half), 0
    for first in range(0, rows, renew):
        count = min(renew, rows - first)
        for i in (0, 1):
            fixed = None if own else np.array(masses(halves[1 - i]))
            sampler = Counted(evaluations.slope, evaluations.value, n, step_size=eps, max_tree_depth=depth,
                              metric=(lambda x: np.array(masses(x))) if own else (lambda x: fixed), random=random)
            x, mine = halves[i], slice(i * half, (i + 1) * half)
            for row in range(first, first + count):
                x, acc = sampler.step(x)
                if mirror:
                    x = np.array(fold(x)[0])
                chain[row, mine], moved[mine] = x, moved[mine] + acc
                log[row, mine] = evaluations.value(x)
                steps[mine] += sampler.steps
                batched += 2**sampler.last_tree_depth - 1
            halves[i] = x
    return dict(chain=chain, log=log, accept=moved / rows, values=0, gradients=float(steps.mean()),
                in_batch=batched / 2, asked_per_needed=evaluations.asked / evaluations.made)


# ---- how many independent draws ---------------------------------------------------------------------
NAMES = ("lnA", "f_mid", "fdot", "phi0", "cos_iota", "psi", "lambda", "sin_beta")


def quantities(chain, log):
    """What is looked at, ``(rows, chains, number)``: angles as a sine about their circular mean.

    ``(psi + 90 deg, phi0 + 180 deg)`` is the same signal, so the angles are 4 psi and 2 phi0.
    """
    out, names = [], []
    for i in range(chain.shape[-1]):
        x, name = chain[..., i], NAMES[i % D]
        turns = {3: 2, 5: 4, 6: 1}.get(i % D)
        if turns:
            x = turns * x
            x = np.sin(x - np.angle(np.exp(1j * x).mean()))
        out.append(x)
        names.append(name + ("" if i < D else "_2"))
    return np.stack(out + [log], axis=-1), names + ["log"]


def effective(x):
    """Independent draws in chains ``(rows, chains, number)``, with the variance between the chains.

    Gelman et al., Bayesian Data Analysis, 3rd edition, section 11.5, and the initial monotone sequence
    of Geyer, as in Stan.
    """
    rows, chains, _ = x.shape
    centred = x - x.mean(axis=0)
    size = 2 ** int(np.ceil(np.log2(2 * rows)))
    spectrum = np.fft.rfft(centred, n=size, axis=0)
    covariance = np.fft.irfft(np.abs(spectrum) ** 2, n=size, axis=0)[:rows] / rows
    within = covariance[0] * rows / (rows - 1)
    W = within.mean(axis=0)
    total = W * (rows - 1) / rows + x.mean(axis=0).var(axis=0, ddof=1)
    rho = 1.0 - (W - covariance.mean(axis=1) * rows / (rows - 1)) / total
    rho[0] = 1.0
    pairs = rho[:rows // 2 * 2].reshape(rows // 2, 2, -1).sum(axis=1)
    out = np.empty(x.shape[-1])
    for i in range(len(out)):
        p = pairs[:, i]
        end = np.argmax(p < 0) if (p < 0).any() else len(p)
        out[i] = rows * chains / max(-1.0 + 2.0 * np.minimum.accumulate(p[:end]).sum(), 1.0 / np.log10(rows * chains))
    return out


def summary(result, groups=8):
    """Independent draws per evaluation, for each quantity, with the scatter of ``groups`` sets of chains."""
    x, names = quantities(result["chain"], result["log"])
    rows, chains, _ = x.shape
    each = result["values"] + result["gradients"]                    # evaluations of one chain
    whole = effective(x) / (chains * each)
    size = chains // groups
    parts = np.array([effective(x[:, i * size:(i + 1) * size]) / (size * each) for i in range(groups)])
    means, spread = x.mean(axis=(0, 1)), x.std(axis=(0, 1))
    return dict(names=names, rate=whole.tolist(), rate_error=(parts.std(axis=0, ddof=1) / np.sqrt(groups)).tolist(),
                accept=float(result["accept"].mean()), accept_lowest=float(result["accept"].min()),
                values=result["values"], gradients=result["gradients"], rows=rows, chains=chains,
                mean=means.tolist(), std=spread.tolist(),
                mean_error=(spread / np.sqrt(np.maximum(whole * chains * each, 1.0))).tolist(),
                **{k: result[k] for k in ("in_batch", "asked_per_needed") if k in result})
