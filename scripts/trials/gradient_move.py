"""Would a gradient help the steps of a galactic binary? Measured on synthetic binaries.

``python gradient_move.py case NAME`` compares the samplers of ``gradient_samplers`` on one posterior of
``gradient_problem``; ``cost`` measures what each evaluation costs; ``exact`` looks for bias. Results go
to ``out/*.json``. Run it with one thread per process; the workflow ``trial-gradient-move.yml`` does.
"""
import argparse
import json
import pathlib
import time

import numpy as np

import jax
import jax.numpy as jnp

from gradient_problem import D, GEOMETRY, Problem, joint_steps, steps_of_the_fit
from gradient_samplers import effective, images, quantities, run, run_nuts, summary

OUT = pathlib.Path("out")
CASES = {f"f{f}_snr{snr}_d{days}": dict(f0=f * 1e-3, snr=snr, days=days)
         for f in (1, 3, 8) for snr in (8, 20, 60) for days in (90, 360)}
CASES.update(
    face_on=dict(f0=3e-3, snr=20, days=360, cosi=0.95),
    face_on_loud=dict(f0=3e-3, snr=60, days=360, cosi=0.95),
    with_noise=dict(f0=3e-3, snr=20, days=360, noise_seed=5),
    pair=dict(f0=3e-3, snr=20, days=360, offset=0.6),
    hot=dict(f0=3e-3, snr=20, days=360, beta=0.1),
)


# ---- draws from the whole posterior, with temperatures ------------------------------------------------
def tempered(problem, seed, chains=64, sweeps=2000, steps=8, floor=3.5):
    """Draws by parallel tempering from the injected binary: steps along the axes, and swaps.

    The reference for all other samplers, and their starting points. ``floor`` is the signal-to-noise
    ratio of the hottest chain.
    """
    snr = float(np.sqrt(2 * problem.log_like(jnp.asarray(problem.truth.ravel()))))
    number = max(3, int(np.ceil(np.log2((snr / floor) ** 2))) + 1)
    betas = jnp.asarray(np.geomspace(1.0, min((floor / snr) ** 2, 0.25), number) * problem.beta)
    n, half = problem.S * D, chains // 2
    lo, hi = jnp.asarray(problem.lo), jnp.asarray(problem.hi)
    amplitude = np.arange(problem.S) * D

    def parts(z):
        inside = jnp.all((z >= lo) & (z <= hi))
        return problem.log_like(jnp.clip(z, lo + 1e-12, hi - 1e-12)), jnp.where(inside, -jnp.sum(z[amplitude]), -jnp.inf)

    def table(z, beta):
        matrix = problem.information(z)
        if problem.S > 1:
            return joint_steps(problem, matrix, sky=True, beta=beta)
        return steps_of_the_fit(problem, matrix, z, sky=True, beta=beta)

    def one(key, state, T, beta):
        k1, k2, k3 = jax.random.split(key, 3)
        z = problem.fold(state[0] + 2.0 * T[:, jax.random.randint(k1, (), 0, n)] * jax.random.normal(k2))[0]
        like, prior = parts(z)
        accept = jnp.log(jax.random.uniform(k3)) < beta * (like - state[1]) + prior - state[2]
        return jax.tree.map(lambda a, b: jnp.where(accept, a, b), (z, like, prior), state)

    each = jax.vmap(jax.vmap(one, (0, 0, 0, None)), (0, 0, 0, 0))             # (temperatures, chains)
    tables = jax.vmap(jax.vmap(table, (0, None)), (0, 0))

    def sweep(states, key):
        for i in (0, 1):
            key, k1 = jax.random.split(key)
            T = tables(states[1 - i][0], betas)

            def go(state, k, T=T):
                return each(jax.random.split(k, (number, half)), state, T, betas), None
            new = jax.lax.scan(go, states[i], jax.random.split(k1, steps))[0]
            for first in (0, 1):                                              # pairs (0, 1), (2, 3) ...; then (1, 2) ...
                key, k2 = jax.random.split(key)
                cold = jnp.arange(first, number - 1, 2)
                ratio = (betas[cold] - betas[cold + 1])[:, None] * (new[1][cold + 1] - new[1][cold])
                swap = jnp.log(jax.random.uniform(k2, ratio.shape)) < ratio

                def exchange(a):
                    s = swap.reshape(swap.shape + (1,) * (a.ndim - 2))
                    c, h = a[cold], a[cold + 1]
                    return a.at[cold].set(jnp.where(s, h, c)).at[cold + 1].set(jnp.where(s, c, h))
                new = jax.tree.map(exchange, new)
            states = (new, states[1]) if i == 0 else (states[0], new)
        return states, tuple((s[0][0], s[1][0]) for s in states)

    truth = jnp.asarray(problem.truth.ravel())
    T = table(truth, problem.beta)
    z = truth + 0.3 * jax.random.normal(jax.random.PRNGKey(seed), (2, number, half, n)) @ T.T
    z = jax.vmap(jax.vmap(jax.vmap(lambda z: problem.fold(z)[0])))(z)
    start = tuple((z[i], *jax.vmap(jax.vmap(parts))(z[i])) for i in (0, 1))
    _, out = jax.jit(lambda s, k: jax.lax.scan(sweep, s, k))(start, jax.random.split(jax.random.PRNGKey(seed + 1), sweeps))
    chain = np.concatenate([np.asarray(o[0]) for o in out], axis=1)
    like = np.concatenate([np.asarray(o[1]) for o in out], axis=1)
    keep = slice(sweeps // 4, None)
    return chain[keep], problem.beta * like[keep] - chain[keep][..., amplitude].sum(axis=-1), np.asarray(betas)


# ---- the comparison -----------------------------------------------------------------------------------
def variants(name, problem, quick):
    """Name, sampler and options of every run."""
    steps, slopes = (16000, 4800) if not quick else (640, 320)

    def axis(scale, mirror=True, metric="fit", label="", **more):
        return (f"axis {scale} {metric}" + (" mirror" if mirror else "") + label, "axis",
                dict(rows=steps // 16, thin=16, scale=scale, mirror=mirror, metric=metric, **more))

    def hmc(eps, leaps, mirror=True, metric="fit", **more):
        return (f"hmc {eps} {leaps} {metric}" + (" mirror" if mirror else ""), "hmc",
                dict(rows=slopes // leaps, eps=eps, leaps=leaps, mirror=mirror, metric=metric, **more))

    def nuts(eps, metric="fit"):
        return f"nuts {eps} {metric} mirror", "nuts", dict(rows=slopes // 10, eps=eps, mirror=True, metric=metric, depth=5)

    if problem.S == 2:
        for metric in ("fit", "joint"):
            yield from (axis(1.0, False, metric), axis(2.4, True, metric), hmc(0.15, 8, True, metric),
                        hmc(0.25, 5, True, metric), hmc(0.25, 10, True, metric), hmc(0.4, 5, True, metric))
        return
    yield from (axis(1.0, False), axis(1.0), axis(1.7), axis(2.4), axis(3.4), axis(2.4, False))
    yield "joint 0.84 fit mirror", "joint", dict(rows=steps // 16, thin=16, scale=0.84, mirror=True)
    yield "independent 1.0 fit mirror", "independent", dict(rows=steps // 8, thin=8, scale=1.0, mirror=True)
    for eps, mirror in ((0.7, True), (1.0, True), (1.0, False)):
        yield (f"mala {eps} fit" + (" mirror" if mirror else ""), "mala",
               dict(rows=slopes // 4, thin=4, eps=eps, mirror=mirror))
    for eps, leaps in ((0.25, 8), (0.4, 3), (0.4, 5), (0.4, 8), (0.6, 2), (0.6, 3), (0.6, 5), (0.8, 2), (0.8, 3), (1.0, 2)):
        yield hmc(eps, leaps)
    yield hmc(0.4, 5, False)
    yield from (axis(2.4, True, "sky"), hmc(0.4, 5, True, "sky"), axis(2.4, True, "hessian"), hmc(0.4, 5, True, "hessian"))
    yield axis(2.4, True, "four")
    for eps, leaps in ((0.4, 5), (0.6, 3), (0.6, 5), (0.8, 3)):
        yield hmc(eps, leaps, True, "four")
    yield from (axis(2.4, True, "all"), hmc(0.4, 5, True, "all"), hmc(0.6, 3, True, "all"))
    if problem.beta != 1:
        yield from (axis(1.0, False, label=", cold table", tempered=False), axis(2.4, label=", cold table", tempered=False))
    yield from (nuts(0.4), nuts(0.6), nuts(0.6, "four"))


def second_variants(problem, quick):
    """After the first comparison: more without a gradient, and a matrix at the position of the chain itself."""
    steps, slopes = (16000, 4800) if not quick else (640, 320)
    for scale, metric in ((0.84, "sky"), (0.84, "four"), (0.6, "four"), (0.84, "all")):
        yield (f"joint {scale} {metric} mirror", "joint",
               dict(rows=steps // 16, thin=16, scale=scale, mirror=True, metric=metric))
    for eps in (0.7, 1.0):
        yield f"mala {eps} four mirror", "mala", dict(rows=slopes // 4, thin=4, eps=eps, mirror=True, metric="four")
    yield "hmc 0.25 8 four mirror", "hmc", dict(rows=slopes // 8, eps=0.25, leaps=8, mirror=True, metric="four")
    # as in the fit: the matrix of the chain itself, built again after 1000 steps
    for renew in (1000, 4000):
        yield (f"axis 1.0 fit, own position, {renew}", "axis",
               dict(rows=2 * steps // 25, thin=25, scale=1.0, own=True, renew=renew))
        yield (f"axis 2.4 fit mirror, own position, {renew}", "axis",
               dict(rows=2 * steps // 25, thin=25, scale=2.4, mirror=True, own=True, renew=renew))
        yield (f"hmc 0.4 5 fit mirror, own position, {renew}", "hmc",
               dict(rows=3 * slopes // 5, eps=0.4, leaps=5, mirror=True, own=True, renew=renew))


def case(name, quick=False, chains=64, second=False):
    clock = time.time()
    problem = Problem(**CASES[name])
    out = dict(case=CASES[name], chains=chains, nodes=problem.K)
    chain, log, betas = tempered(problem, 1, chains, 2000 if not quick else 60)
    if problem.S == 2:                          # the two binaries can change their names: the lower frequency first
        two = chain.reshape(*chain.shape[:2], 2, D)
        chain = np.where((two[:, :, 0, 1] < two[:, :, 1, 1])[..., None, None], two, two[:, :, ::-1]).reshape(chain.shape)
    x, names = quantities(chain, log)
    draws = effective(x)
    out["reference"] = dict(names=names, draws=draws.tolist(), mean=x.mean(axis=(0, 1)).tolist(),
                            std=x.std(axis=(0, 1)).tolist(), betas=betas.tolist(), seconds=time.time() - clock)
    flat = chain.reshape(-1, chain.shape[-1])
    at_edge = {f"{i}": float(np.mean(np.abs(flat[:, i]) > (0.95 * problem.hi[i]))) for i in (4, 7)}
    out["share_near_the_edge"] = at_edge
    out["width"] = flat.std(axis=0).tolist()
    middle = problem.truth.ravel()
    print(name, f"{time.time() - clock:.0f} s; reference draws", np.round(draws), flush=True)
    if problem.S == 1:
        pick = np.random.default_rng(3).choice(len(flat), 64, replace=False)
        out["against_cpp"] = problem.compare(flat[pick])
        print("against C++", out["against_cpp"], flush=True)
    out["information_at_truth"] = np.asarray(problem.information(jnp.asarray(middle))).tolist()
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", draws=flat[:: max(1, len(flat) // 4000)], truth=middle)
    start, out["runs"] = chain[-1], {}
    for i, (label, method, options) in enumerate(second_variants(problem, quick) if second else variants(name, problem, quick)):
        begin = time.time()
        if method == "nuts":
            result = run_nuts(problem, start, 100 + i, **options)
        else:
            result = run(problem, method, start, 100 + i, **options)
        s = summary(result)
        s["seconds"] = time.time() - begin
        # difference to the reference, in units of its error
        error = np.hypot(s["mean_error"], x.std(axis=(0, 1)) / np.sqrt(draws))
        s["offset"] = ((quantities_at(result, chain) - x.mean(axis=(0, 1))) / error).tolist()
        out["runs"][label] = s
        rate = 1e3 * np.array(s["rate"])
        print(f"{label:28s} accepted {s['accept']:.2f}; draws per 1000 evaluations: lowest {rate[:-1].min():6.2f}"
              f" median {np.median(rate[:-1]):6.2f}; {s['seconds']:.0f} s", flush=True)
        (OUT / f"{name}{'_second' if second else ''}.json").write_text(json.dumps(out))
    print(f"done {time.time() - clock:.0f} s", flush=True)


def quantities_at(result, chain):
    """Means of the quantities, with the angles about the circular mean of the reference."""
    means = []
    for i in range(chain.shape[-1]):
        x = result["chain"][..., i]
        turns = {3: 2, 5: 4, 6: 1}.get(i % D)
        if turns:
            x = np.sin(turns * x - np.angle(np.exp(1j * turns * chain[..., i]).mean()))
        means.append(x.mean())
    return np.array(means + [result["log"].mean()])


# ---- what an evaluation costs ---------------------------------------------------------------------------
def cost():
    from gbgpu.gbsignalhetcomputations import GBSignalHetComputations
    out = {}

    def measure(function, repeat=5):
        function()
        times = []
        for _ in range(repeat):
            begin = time.perf_counter()
            function()
            times.append(time.perf_counter() - begin)
        return min(times)

    for days in (90, 360):
        problem = Problem(f0=3e-3, days=days, snr=20)
        z = problem.truth[0]
        T = np.asarray(steps_of_the_fit(problem, problem.information(jnp.asarray(z)), jnp.asarray(z)))
        points = np.clip(z + 0.5 * (T @ np.random.default_rng(0).normal(size=(D, 64))).T, problem.lo + 1e-3, problem.hi - 1e-3)
        physical = problem.physical(points, np.zeros(64, dtype=int))
        cpp, in_jax, holder = problem.comps["cpu"], problem.comps["jax"], problem.comps["cpu"]._as_wdm_holder(problem.holder)
        row = out[days] = {"nodes": problem.K}
        row["chunked, C++"] = measure(lambda: cpp.get_ll_wdm(physical, holder)) / 64
        for name, number in (("get_ll_wdm", 16), ("get_ll_grad_wdm", 16), ("hessian_wdm", 4)):
            row[name + ", JAX"] = measure(lambda: np.asarray(getattr(in_jax, name)(physical[:number], holder)), 3) / number
        het = GBSignalHetComputations.for_band_engine(
            cpp, nt_layer=180 if days > 100 else 60, tukey_alpha=0.005, n_cp_build=256, v3_n_nodes=64, v4_knots=128,
            v4_band=16, v5=1)
        slot = np.zeros(1, dtype=np.int32)

        def reference():
            het.clear_in_model()
            het.setup_in_model(holder, problem.physical(z[None]), slot)
        row["signal heterodyne, C++: a new reference"] = measure(reference, 3)
        which = np.zeros(64, dtype=np.int32)
        row["signal heterodyne, C++"] = measure(lambda: het.get_ll_wdm(physical, holder, data_index=which)) / 64
        fast = np.array(het.get_ll_wdm(physical, holder, data_index=which))
        exact = np.array(cpp.get_ll_wdm(physical, holder))
        row["largest error of the signal heterodyne"] = float(np.abs((fast - exact) - (fast - exact).mean()).max())
        many = jnp.asarray(points[:32])
        for name, function in (("value", problem.value), ("value and gradient, reverse", problem.density),
                               ("gradient, forward", jax.jacfwd(problem.log_like)),
                               ("information matrix", problem.information), ("second derivatives", jax.hessian(problem.log_like)),
                               ("table of the fit", lambda z: steps_of_the_fit(problem, problem.information(z), z))):
            compiled = jax.jit(jax.vmap(function))
            row["this script: " + name] = measure(lambda: jax.block_until_ready(compiled(many)), 10) / 32
        for name, value in row.items():
            print(f"{days:4d} days  {name:45s} {value:.3g}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "cost.json").write_text(json.dumps(out))


# ---- is it exact? -----------------------------------------------------------------------------------------
def exact(quick=False, chains=64):
    """Recovery of the prior without a likelihood, and not finite gradients."""
    from scipy.stats import kstest
    out = {"prior": {}}
    rows = 600 if not quick else 40
    for name in ("f3_snr20_d90", "f8_snr20_d90"):
        problem = Problem(**CASES[name])
        rng = np.random.default_rng(2)
        # draws from the prior: uniform in the box, and exponential in ln(A)
        lo, hi = np.where(np.isfinite(problem.lo), problem.lo, 0.0), np.where(np.isfinite(problem.hi), problem.hi, 2 * np.pi)
        start = lo + (hi - lo) * rng.uniform(size=(chains, D))
        a, b = np.exp(-lo[0]), np.exp(-hi[0])
        start[:, 0] = -np.log(a + (b - a) * rng.uniform(size=chains))

        def check(result):
            last = result["chain"][result["chain"].shape[0] // 3:]
            answer = {}
            for i, label in ((0, "distance"), (1, "f_mid"), (2, "fdot"), (4, "cos_iota"), (7, "sin_beta")):
                x = last[..., i]
                u = (a - np.exp(-x)) / (a - b) if i == 0 else (x - lo[i]) / (hi[i] - lo[i])
                thin = u - 0.5
                # mean and variance against 1/2 and 1/12, in units of their error
                draws = np.maximum(effective(np.stack([thin, thin**2], axis=-1)), 2.0)
                answer[label] = dict(mean=float(u.mean()), mean_sigma=float(thin.mean() * np.sqrt(12 * draws[0])),
                                     spread=float((thin**2).mean() * 12),
                                     spread_sigma=float(((thin**2).mean() - 1 / 12) * np.sqrt(180 * draws[1])),
                                     draws=draws.tolist(),
                                     ks=float(kstest(u[-1], "uniform").pvalue))
            return dict(accept=float(result["accept"].mean()), **answer)

        runs = out["prior"][name] = {}
        for own in (False, True):
            tag = "own position" if own else "partner"
            common = dict(flat=True, own=own, mirror=True)
            # the information matrix of the likelihood shapes the steps, the density is the prior alone
            runs[f"axis 1.0, every 25 steps, {tag}"] = check(run(problem, "axis", start, 5, 4 * rows, thin=25, renew=25, scale=1.0, **common))
            runs[f"mala 1.0, every step, {tag}"] = check(run(problem, "mala", start, 5, 4 * rows, thin=8, renew=8, eps=1.0, **common)
                                                         if not own else run(problem, "mala", start, 5, 8 * rows, renew=1, eps=1.0, **common))
            runs[f"hmc 0.6 3, every path, {tag}"] = check(run(problem, "hmc", start, 5, 8 * rows, renew=3, eps=0.6, leaps=3, **common))
            runs[f"nuts 0.6, every path, {tag}"] = check(run_nuts(problem, start, 5, rows, 0.6, renew=1 if not own else 50, depth=5, **common))
        runs["hmc 0.6 3, no mirror, partner"] = check(run(problem, "hmc", start, 5, 8 * rows, renew=3, eps=0.6, leaps=3, flat=True))
        for label, r in runs.items():
            print(name, f"{label:42s} accepted {r['accept']:.2f} ", *(
                f"{k} {v['mean']:.3f} ({v['mean_sigma']:+.1f}) {v['spread']:.3f} ({v['spread_sigma']:+.1f});"
                for k, v in r.items() if k != "accept"), flush=True)

    # entries of the gradient that are not finite, in part of the posterior
    problem = Problem(**CASES["f3_snr20_d360"])
    chain, log, _ = tempered(problem, 1, chains, 2000 if not quick else 60)
    x, names = quantities(chain, log)
    error = x.std(axis=(0, 1)) / np.sqrt(effective(x))
    spoil = {"as it is": None,
             "all entries nan where cos(iota) > 0.5": lambda z, g: np.where((z[:, 4] > 0.5)[:, None], np.nan, g),
             "one entry always nan": lambda z, g: np.where(np.arange(D) == 1, np.nan, g)}
    out["not finite"] = {}
    for label, function in spoil.items():
        result = run_nuts(problem, chain[-1], 9, rows, 0.5, mirror=True, spoil=function)
        s = summary(result)
        s["offset"] = ((quantities_at(result, chain) - x.mean(axis=(0, 1))) / np.hypot(s["mean_error"], error)).tolist()
        out["not finite"][label] = s
        print(f"{label:40s} accepted {s['accept']:.2f}, leapfrog steps per draw {s['gradients'] / rows:.1f}, draws per "
              f"1000 gradients {1e3 * min(s['rate'][:-1]):.1f}, offsets", np.round(s["offset"], 1), flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "exact.json").write_text(json.dumps(out))


def importance(name="f3_snr20_d360", number=30000):
    """The posterior of ``GBWDMComputations`` by importance sampling, against the chains of the heterodyne."""
    problem = Problem(**CASES[name])
    chain, log, _ = tempered(problem, 1)
    x, names = quantities(chain, log)
    flat = chain.reshape(-1, D)
    shifts = np.asarray(images(problem))
    # one image of the signal, and a Student t with its mean and covariance
    centre = problem.truth[0]
    near = np.argmin([np.sum(((flat - centre + s)[:, [3, 5, 6]]) ** 2, axis=1) for s in shifts], axis=0)
    flat = flat + shifts[near]
    mean, cov = flat.mean(axis=0), np.cov(flat.T)
    L, nu, rng = np.linalg.cholesky(cov * 1.2), 6.0, np.random.default_rng(8)
    z = mean + (L @ (rng.normal(size=(D, number)) / np.sqrt(rng.chisquare(nu, size=number) / nu))).T
    r = np.linalg.solve(L, (z[:, None] - mean + shifts).reshape(-1, D).T).T.reshape(number, -1, D)
    log_q = np.logaddexp.reduce(-0.5 * (nu + D) * np.log1p(np.sum(r**2, axis=-1) / nu), axis=1)
    inside = np.all((z >= problem.lo) & (z <= problem.hi), axis=1)
    log_p = np.full(number, -np.inf)
    comp, rows = problem.comps["jax"], problem.physical(z[inside], np.zeros(inside.sum(), dtype=int))
    holder = comp._as_wdm_holder(problem.holder)
    log_p[inside] = np.concatenate([np.array(comp.get_ll_wdm(rows[i:i + 64], holder))
                                    for i in range(0, len(rows), 64)]) - z[inside, 0]
    w = np.exp(log_p - log_q - np.max(log_p - log_q))
    draws = w.sum() ** 2 / (w**2).sum()
    means, errors = [], []
    for i in range(D):
        turns = {3: 2, 5: 4, 6: 1}.get(i)
        y = z[:, i]
        if turns:
            y = np.sin(turns * y - np.angle(np.exp(1j * turns * chain[..., i]).mean()))
        m = np.sum(w * y) / w.sum()
        means.append(m)
        errors.append(np.sqrt(np.sum(w**2 * (y - m) ** 2)) / w.sum())
    width, chains_error = x.std(axis=(0, 1))[:D], (x.std(axis=(0, 1)) / np.sqrt(effective(x)))[:D]
    off = (np.array(means) - x.mean(axis=(0, 1))[:D]) / width
    error = np.hypot(errors, chains_error) / width
    print(name, f"{draws:.0f} independent draws of {number}; difference in widths")
    for label, a, b in zip(names, off, error):
        print(f"  {label:10s} {a:+.3f} +- {b:.3f}", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"importance_{name}.json").write_text(json.dumps(dict(draws=draws, names=names[:D], off=off.tolist(), error=error.tolist())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("case", "second", "cost", "exact", "importance"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--quick", action="store_true")
    given = parser.parse_args()
    if given.what in ("case", "second"):
        for one in given.names:
            case(one, given.quick, 16 if given.quick else 64, given.what == "second")
    elif given.what == "cost":
        cost()
    elif given.what == "exact":
        exact(given.quick, 16 if given.quick else 64)
    else:
        for one in given.names or ("f3_snr20_d360",):
            importance(one)
