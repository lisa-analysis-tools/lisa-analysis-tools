"""Would a gradient help the steps of a galactic binary? Measured on synthetic binaries.

``python gradient_move.py WHAT NAMES`` with WHAT one of

* ``case``: the samplers of ``gradient_samplers`` on one posterior of ``gradient_problem``;
* ``joint``: the joint step that the fit has already, against its usual one;
* ``ladder``: the best of them with a ladder of temperatures around each;
* ``own``: the matrix at the position of the chain itself, as in the fit: how large is the error?
* ``cost``: what each evaluation costs;
* ``exact``: recovery of the prior, and gradients that are not finite;
* ``importance``: the posterior of ``GBWDMComputations`` by importance sampling.

Results go to ``out/*.json``. Run it with one thread per process; the workflow ``trial-gradient-move.yml`` does.
"""
import argparse
import json
import pathlib
import time

import numpy as np

import jax
import jax.numpy as jnp

from gradient_problem import D, Problem, steps_of_the_fit
from gradient_samplers import (TURNS, effective, images, ladder, quantities, run, run_nuts, run_tempered,
                               summary, table_function)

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


def save(name, out):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(out))


def reference(problem, seed=1, chains=64, sweeps=1500):
    """Draws from the whole posterior with a ladder of temperatures, without a gradient.

    The reference for all other samplers, and their starting points.
    """
    truth = problem.truth.ravel()
    snr = float(np.sqrt(2 * problem.beta * problem.log_like(jnp.asarray(truth))))
    betas = ladder(snr, 2.5)
    metric = "sky" if problem.S == 1 else "joint"
    T = np.asarray(table_function(problem, metric)(jnp.asarray(truth)[None], problem.beta))[0]
    z = truth + 0.3 * np.random.default_rng(seed).normal(size=(len(betas), chains, len(truth))) @ T.T
    z = np.clip(z, problem.lo + 1e-6, problem.hi - 1e-6)
    result = run_tempered(problem, "axis", z, seed, sweeps, betas, 10, metric, True, scale=2.0)
    chain, log = result["chain"][sweeps // 4:], result["log"][sweeps // 4:]
    log = problem.beta * log - chain[..., np.arange(problem.S) * D].sum(axis=-1)
    if problem.S == 2:                          # the two binaries can change their names: the lower frequency first
        def ordered(z):
            two = z.reshape(*z.shape[:-1], 2, D)
            return np.where((two[..., 0, 1] < two[..., 1, 1])[..., None, None], two, two[..., ::-1, :]).reshape(z.shape)
        chain, result["last"] = ordered(chain), ordered(result["last"])
    x, names = quantities(chain, log)
    draws = effective(x)
    std = x.std(axis=(0, 1))
    return dict(chain=chain, log=log, last=result["last"], betas=betas, names=names, draws=draws,
                mean=x.mean(axis=(0, 1)), std=std, error=std / np.sqrt(draws))


def compared(problem, result, known):
    """``summary`` against the reference; the log-density with the prior in it."""
    if "last" in result or result["values"] or not result.get("in_batch"):
        result["log"] = problem.beta * result["log"] - result["chain"][..., np.arange(problem.S) * D].sum(axis=-1)
    return summary(result, known)


def line(label, s, seconds):
    rate, within = 1e3 * np.array(s["rate"][:-1]), 1e3 * np.array(s["rate_within"][:-1])
    print(f"{label:36s} accepted {s['accept'][0] if len(s['accept']) < 20 else np.mean(s['accept']):.2f}; per 1000 "
          f"evaluations: lowest {rate.min():6.2f} median {np.median(rate):6.2f}; within a mode {within.min():6.2f} "
          f"{np.median(within):6.2f}; {seconds:.0f} s", flush=True)


# ---- the comparison -----------------------------------------------------------------------------------
def variants(problem, quick):
    """Name, sampler and options of every run."""
    steps, slopes = (16000, 4800) if not quick else (640, 320)

    def named(method, numbers, metric, bounce, label="", **options):
        name = " ".join([method, *(f"{v}" for v in numbers), metric]) + (" bounce" if bounce else "") + label
        return name, method, dict(metric=metric, bounce=bounce, **options)

    def axis(scale, metric="fit", bounce=True, label="", **more):
        return named("axis", [scale], metric, bounce, label, rows=steps // 16, thin=16, scale=scale, **more)

    def joint(scale, metric, bounce=True):
        return named("joint", [scale], metric, bounce, rows=steps // 16, thin=16, scale=scale)

    def hmc(eps, leaps, metric="fit", bounce=True):
        return named("hmc", [eps, leaps], metric, bounce, rows=slopes // leaps, eps=eps, leaps=leaps)

    def nuts(eps, metric):
        return named("nuts", [eps], metric, True, rows=slopes // 10, eps=eps, depth=5)

    if problem.S == 2:
        for metric in ("fit", "joint"):
            yield from (axis(1.0, metric, False), axis(2.4, metric), hmc(0.15, 8, metric), hmc(0.25, 5, metric),
                        hmc(0.25, 10, metric), hmc(0.4, 5, metric))
        return
    yield from (axis(1.0, bounce=False), axis(1.0), axis(2.4, bounce=False), axis(2.4), axis(2.4, "four"))
    yield from (joint(0.84, "fit"), joint(0.84, "four"), joint(0.6, "four"))
    yield from (hmc(1.0, 1), hmc(0.4, 5), hmc(0.6, 3), hmc(0.6, 5))
    for eps, leaps in ((0.7, 1), (0.25, 8), (0.4, 5), (0.6, 3), (0.6, 5), (0.8, 3)):
        yield hmc(eps, leaps, "four")
    yield from (hmc(0.4, 5, "four", False), hmc(0.4, 5, "hessian"), hmc(0.4, 5, "all"), hmc(0.6, 5, "all"))
    if problem.beta != 1:
        yield from (axis(1.0, bounce=False, label=", cold table", cold_table=True),
                    axis(2.4, label=", cold table", cold_table=True))
    yield from (nuts(0.4, "fit"), nuts(0.4, "four"), nuts(0.6, "four"))
    yield named("independent", [1.0], "fit", False, rows=steps // 8, thin=8, scale=1.0)


def case(name, quick, chains):
    clock = time.time()
    problem = Problem(**CASES[name])
    known = reference(problem, 1, chains, 1500 if not quick else 60)
    flat = known["chain"].reshape(-1, known["chain"].shape[-1])
    out = dict(case=CASES[name], chains=chains, nodes=problem.K, runs={}, width=flat.std(axis=0).tolist(),
               reference={k: np.asarray(known[k]).tolist() for k in ("names", "draws", "mean", "std", "betas")},
               share_near_the_edge={NAME: float(np.mean(np.abs(flat[:, i]) > 0.95)) for NAME, i in (("cos_iota", 4), ("sin_beta", 7))})
    print(name, f"{time.time() - clock:.0f} s; reference draws", np.round(known["draws"]), flush=True)
    if problem.S == 1:
        out["against_cpp"] = problem.compare(flat[np.random.default_rng(3).choice(len(flat), 64, replace=False)])
        print("against C++", out["against_cpp"], flush=True)
    start = known["last"][0]
    for i, (label, method, options) in enumerate(variants(problem, quick)):
        begin = time.time()
        if method == "nuts":
            result = run_nuts(problem, start, 100 + i, **options)
        else:
            result = run(problem, method, start, 100 + i, **options)
        out["runs"][label] = s = compared(problem, result, known)
        line(label, s, time.time() - begin)
        save(name, out)
    print(f"done {time.time() - clock:.0f} s", flush=True)


def joint_step(name, quick, chains):
    """The joint step that the fit has already (``GB_INMODEL_OBSERVABLE_EIGEN=full``) against its usual one."""
    problem = Problem(**CASES[name])
    known = reference(problem, 1, chains, 600 if not quick else 60)
    out = dict(case=CASES[name], runs={})
    steps = 24000 if not quick else 640
    for i, (label, method, options) in enumerate((
            ("axis 1.0 fit", "axis", dict(scale=1.0)),
            ("joint 1.0 fit", "joint", dict(scale=1.0)),
            ("joint 0.84 fit", "joint", dict(scale=0.84)),
            ("joint 0.6 fit", "joint", dict(scale=0.6)),
            ("joint 0.84 fit bounce", "joint", dict(scale=0.84, bounce=True)))):
        begin = time.time()
        result = run(problem, method, known["last"][0], 400 + i, steps // 16, thin=16, **options)
        out["runs"][label] = s = compared(problem, result, known)
        line(f"{name} {label}", s, time.time() - begin)
        save(f"{name}_joint", out)


def with_ladder(name, quick, chains):
    """25 evaluations at each temperature, then a pass of swaps, as in a visit of the fit."""
    clock = time.time()
    problem = Problem(**CASES[name])
    known = reference(problem, 1, chains, 1500 if not quick else 60)
    betas = ladder(CASES[name]["snr"])
    start = known["last"][np.linspace(0, len(known["last"]) - 1, len(betas)).round().astype(int)]
    out = dict(case=CASES[name], betas=betas.tolist(), runs={}, reference=dict(draws=known["draws"].tolist()))
    print(name, f"{time.time() - clock:.0f} s; reference draws", np.round(known["draws"]), "rungs", len(betas), flush=True)
    sweeps = 400 if not quick else 40
    for i, (label, method, options) in enumerate((
            ("as in the fit: axis 1.0, cold table", "axis", dict(scale=1.0, cold_table=True)),
            ("axis 1.0, tempered table", "axis", dict(scale=1.0)),
            ("axis 2.4 bounce, tempered table", "axis", dict(scale=2.4, bounce=True)),
            ("joint 0.84 four bounce", "joint", dict(scale=0.84, bounce=True, metric="four")),
            ("hmc 0.4 5 fit bounce", "hmc", dict(eps=0.4, leaps=5, bounce=True)),
            ("hmc 0.4 5 four bounce", "hmc", dict(eps=0.4, leaps=5, bounce=True, metric="four")),
            ("hmc 0.6 5 four bounce", "hmc", dict(eps=0.6, leaps=5, bounce=True, metric="four")))):
        begin = time.time()
        result = run_tempered(problem, method, start, 200 + i, sweeps, betas, **options)
        out["runs"][label] = s = compared(problem, result, known)
        line(label, s, time.time() - begin)
        save(f"{name}_ladder", out)
    print(f"done {time.time() - clock:.0f} s", flush=True)


def own_position(name, quick, chains):
    """A matrix at the position of the chain itself, built again after 1000 evaluations, or after 4000."""
    clock = time.time()
    problem = Problem(**CASES[name])
    known = reference(problem, 1, chains, 3000 if not quick else 60)
    out = dict(case=CASES[name], runs={})
    steps, slopes = (64000, 32000) if not quick else (640, 320)
    for renew in (1000, 4000):
        for i, (label, method, options) in enumerate((
                ("axis 1.0", "axis", dict(rows=steps // 25, thin=25, scale=1.0)),
                ("axis 2.4 bounce", "axis", dict(rows=steps // 25, thin=25, scale=2.4, bounce=True)),
                ("hmc 0.4 5 bounce", "hmc", dict(rows=slopes // 5, eps=0.4, leaps=5, bounce=True)))):
            begin = time.time()
            result = run(problem, method, known["last"][0], 300 + i, own=True, renew=renew, **options)
            out["runs"][f"{label}, {renew}"] = s = compared(problem, result, known)
            line(f"{label}, new after {renew}", s, time.time() - begin)
            print("   shift in widths", " ".join(f"{n} {a:+.3f}+-{b:.3f}" for n, a, b in zip(
                s["names"], s["offset_in_widths"], s["offset_in_widths_error"])), flush=True)
            save(f"{name}_own", out)
    print(f"done {time.time() - clock:.0f} s", flush=True)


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

        def new_reference():
            het.clear_in_model()
            het.setup_in_model(holder, problem.physical(z[None]), slot)
        row["signal heterodyne, C++: a new reference"] = measure(new_reference, 3)
        which = np.zeros(64, dtype=np.int32)
        row["signal heterodyne, C++"] = measure(lambda: het.get_ll_wdm(physical, holder, data_index=which)) / 64
        fast = np.array(het.get_ll_wdm(physical, holder, data_index=which))
        exact = np.array(cpp.get_ll_wdm(physical, holder))
        row["largest error of the signal heterodyne"] = float(np.abs((fast - exact) - (fast - exact).mean()).max())
        row["largest error of this script"] = problem.compare(points)["log_like_max"]
        many = jnp.asarray(points[:32])
        for name, function in (("value", problem.like), ("value and gradient, reverse", problem.like_and_slope),
                               ("gradient, forward", jax.jacfwd(problem.log_like)),
                               ("information matrix", problem.information), ("second derivatives", jax.hessian(problem.log_like)),
                               ("table of the fit", lambda z: steps_of_the_fit(problem, problem.information(z), z))):
            compiled = jax.jit(jax.vmap(function))
            row["this script: " + name] = measure(lambda: jax.block_until_ready(compiled(many)), 20) / 32
        begin = time.perf_counter()
        problem._fold()
        row["this script: a new reference"] = time.perf_counter() - begin
        for name, value in row.items():
            print(f"{days:4d} days  {name:45s} {value:.3g}", flush=True)
    save("cost", out)


# ---- is it exact? -----------------------------------------------------------------------------------------
def exact(quick, chains):
    """Recovery of the prior without a likelihood, and gradients that are not finite."""
    out, rows = {"prior": {}}, 600 if not quick else 40
    for number, name in enumerate(("f3_snr20_d90", "f8_snr20_d90")):
        problem = Problem(**CASES[name])
        rng = np.random.default_rng(2 + number)
        # draws from the prior: uniform in the box, and exponential in ln(A)
        lo, hi = np.where(np.isfinite(problem.lo), problem.lo, 0.0), np.where(np.isfinite(problem.hi), problem.hi, 2 * np.pi)
        start = lo + (hi - lo) * rng.uniform(size=(chains, D))
        a, b = np.exp(-lo[0]), np.exp(-hi[0])
        start[:, 0] = -np.log(a + (b - a) * rng.uniform(size=chains))

        def check(label, result):
            last, answer = result["chain"][result["chain"].shape[0] // 3:], {}
            for i, parameter in ((0, "distance"), (1, "f_mid"), (2, "fdot"), (4, "cos_iota"), (7, "sin_beta")):
                x = last[..., i]
                u = ((a - np.exp(-x)) / (a - b) if i == 0 else (x - lo[i]) / (hi[i] - lo[i])) - 0.5
                # mean and variance against those of a uniform distribution, in units of their error
                draws = np.maximum(effective(np.stack([u, u**2], axis=-1)), 2.0)
                answer[parameter] = dict(mean=float(u.mean() + 0.5), mean_sigma=float(u.mean() * np.sqrt(12 * draws[0])),
                                         spread=float((u**2).mean() * 12),
                                         spread_sigma=float(((u**2).mean() - 1 / 12) * np.sqrt(180 * draws[1])),
                                         draws=draws.tolist())
            out["prior"].setdefault(name, {})[label] = dict(accept=float(result["accept"].mean()), **answer)
            print(name, f"{label:42s} accepted {result['accept'].mean():.2f} ", *(
                f"{k} {v['mean']:.3f} ({v['mean_sigma']:+.1f}) {v['spread']:.3f} ({v['spread_sigma']:+.1f});"
                for k, v in answer.items()), flush=True)
            save("exact", out)

        # the information matrix of the likelihood shapes the steps, the density is the prior alone
        for own in (False, True):
            tag, common = "own position" if own else "partner", dict(flat=True, own=own, bounce=True)
            check(f"axis 1.0, {tag}", run(problem, "axis", start, 5, 4 * rows, thin=25, renew=25, scale=1.0, **common))
            check(f"axis 1.0, no bounce, {tag}", run(problem, "axis", start, 5, 4 * rows, thin=25, renew=25, scale=1.0,
                                                     flat=True, own=own))
            check(f"joint 0.84, {tag}", run(problem, "joint", start, 5, 4 * rows, thin=25, renew=25, scale=0.84, **common))
            check(f"hmc 1.0 1, {tag}", run(problem, "hmc", start, 5, 8 * rows, renew=1, eps=1.0, leaps=1, **common))
            check(f"hmc 0.6 3, {tag}", run(problem, "hmc", start, 5, 8 * rows, renew=3, eps=0.6, leaps=3, **common))
            check(f"nuts 0.6, {tag}", run_nuts(problem, start, 5, 2 * rows, 0.6, renew=50 if own else 1, depth=5, **common))
        check("hmc 0.6 3, no bounce, partner", run(problem, "hmc", start, 5, 8 * rows, renew=3, eps=0.6, leaps=3, flat=True))

    # entries of the gradient that are not finite, in part of the posterior
    problem = Problem(**CASES["f3_snr60_d360"])
    known = reference(problem, 1, chains, 1500 if not quick else 60)
    spoil = {"as it is": None,
             "all entries nan where cos(iota) > 0.5": lambda z, g: np.where((z[:, 4] > 0.5)[:, None], np.nan, g),
             "one entry always nan": lambda z, g: np.where(np.arange(D) == 1, np.nan, g)}
    out["not finite"] = {}
    for label, function in spoil.items():
        out["not finite"][label] = s = summary(run_nuts(problem, known["last"][0], 9, rows, 0.5, bounce=True, spoil=function), known)
        print(f"{label:40s} accepted {np.mean(s['accept']):.2f}, leapfrog steps per draw {s['gradients'] / rows:.1f}, draws per "
              f"1000 gradients {1e3 * min(s['rate'][:-1]):.1f}, offsets", np.round(s["offset"], 1), flush=True)
    save("exact", out)


def importance(name, number=30000, parts=1000):
    """The posterior of ``GBWDMComputations`` by importance sampling, against the chains of the heterodyne.

    The draws come from a mixture: a Student t around each of ``parts`` points of the chains, with the
    shape of the information matrix there.
    """
    problem = Problem(**CASES[name])
    known = reference(problem)
    chain, x = known["chain"], quantities(known["chain"], known["log"])[0]
    rng, flat = np.random.default_rng(8), chain.reshape(-1, D)
    points = jnp.asarray(flat[rng.choice(len(flat), parts, replace=False)])
    shifts, nu, scale = images(problem), 6.0, 0.7
    T = scale * jax.jit(table_function(problem, "sky"))(points, 1.0)
    inverse, size = jnp.linalg.inv(T), jnp.linalg.slogdet(T)[1]
    which = rng.integers(parts, size=number)
    u = rng.normal(size=(number, D)) / np.sqrt(rng.chisquare(nu, size=(number, 1)) / nu)
    z = np.asarray(points)[which] + np.einsum("nij,nj->ni", np.asarray(T)[which], u)

    @jax.jit
    def log_q(z):
        r = jnp.einsum("pij,psj->psi", inverse, z - points[:, None] + shifts)
        return jax.scipy.special.logsumexp(-0.5 * (nu + D) * jnp.log1p(jnp.sum(r * r, axis=-1) / nu) - size[:, None])
    q = np.concatenate([np.asarray(jax.lax.map(log_q, jnp.asarray(z[i:i + 1000]))) for i in range(0, number, 1000)])
    inside = np.all((z >= problem.lo) & (z <= problem.hi), axis=1)
    log_p = np.full(number, -np.inf)
    comp, rows = problem.comps["jax"], problem.physical(z[inside], np.zeros(inside.sum(), dtype=int))
    holder = comp._as_wdm_holder(problem.holder)
    log_p[inside] = np.concatenate([np.array(comp.get_ll_wdm(rows[i:i + 64], holder))
                                    for i in range(0, len(rows), 64)]) - z[inside, 0]
    w = np.exp(log_p - q - np.max(log_p - q))
    draws = w.sum() ** 2 / (w**2).sum()
    off, error = [], []
    for i in range(D):
        y = z[:, i]
        if i in TURNS:
            y = np.sin(TURNS[i] * y - np.angle(np.exp(1j * TURNS[i] * chain[..., i]).mean()))
        mean, width = np.sum(w * y) / w.sum(), known["std"][i]
        off.append((mean - known["mean"][i]) / width)
        error.append(np.hypot(np.sqrt(np.sum(w**2 * (y - mean) ** 2)) / w.sum(), known["error"][i]) / width)
        print(name, f"{known['names'][i]:10s} {off[-1]:+.3f} +- {error[-1]:.3f} widths", flush=True)
    print(name, f"{draws:.0f} independent draws of {number}")
    save(f"importance_{name}", dict(draws=draws, names=known["names"][:D], off=off, error=error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("case", "joint", "ladder", "own", "cost", "exact", "importance"))
    parser.add_argument("names", nargs="*")
    parser.add_argument("--quick", action="store_true")
    given = parser.parse_args()
    number = 16 if given.quick else 64
    if given.what == "cost":
        cost()
    elif given.what == "exact":
        exact(given.quick, number)
    for one in given.names:
        if given.what == "importance":
            importance(one)
        else:
            dict(case=case, joint=joint_step, ladder=with_ladder, own=own_position)[given.what](one, given.quick, number)
