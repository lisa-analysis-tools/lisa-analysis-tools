"""Eryn's NearestGroupStretchMove on a GPU (pull request 62), against the CPU and an exact answer.

    python gpu_group_stretch.py            on a node with a GPU, CuPy and Eryn; one to two minutes (estimate)
    python gpu_group_stretch.py stand-in   without a GPU: a small stand-in for CuPy on NumPy, see below

The last line is "== group stretch on the GPU: ok", or says what is wrong. Exit code 0 means ok.

THE SAME NUMBERS. The move makes the same group on both. Then it proposes one step on both with the same
random numbers. The probabilities of the friends, the widths for the periodic parameter, the new
points and the acceptance factors must agree to 1e-10.

THE RIGHT ANSWER. 3000 walkers at two temperatures, with births, deaths and temperature swaps. Each
of the 1 to 3 sources is a Gaussian in parameter 0 and a von Mises distribution in parameter 1, which
is periodic. All numbers of sources are equally likely at temperature 1. The walkers start as exact
draws. After 40 steps they still have to be: means, variances and the numbers of sources are
compared with the exact values, in standard errors. The likelihood runs on the GPU as well. To show
that this check sees a mistake, it runs once more with the factor for the friends left out.

THE STAND-IN knows no GPU and says nothing about the speed. Like CuPy it refuses to mix its arrays with
those of NumPy, has .get(), and gives arrays where NumPy gives numbers. So it finds a missing transfer
between host and GPU, but not a function that CuPy does not have or that works differently there.
"""
import sys
import time
import types
import warnings

import numpy as np

STAND_IN = sys.argv[1:] == ["stand-in"]


def stand_in():
    """A module that looks like CuPy and computes with NumPy."""
    class ndarray(np.ndarray):
        def get(self):
            return np.array(self, copy=True).view(np.ndarray)

        def __array_ufunc__(self, ufunc, method, *args, out=None, **kwargs):
            if out is not None:
                kwargs["out"] = tuple(host(a) for a in out)
            result = device(getattr(ufunc, method)(*(host(a) for a in args), **kwargs))
            return out[0] if out is not None else result

        def __array_function__(self, function, kinds, args, kwargs):
            return device(function(*host(args), **host(kwargs)))

        def __getitem__(self, key):
            return device(self.view(np.ndarray)[host(key)])

        def __setitem__(self, key, value):
            self.view(np.ndarray)[host(key)] = host(value)

    def host(a):
        if isinstance(a, ndarray):
            return a.view(np.ndarray)
        if isinstance(a, np.ndarray) and a.ndim:
            raise TypeError("an array of NumPy was used together with one of the GPU")
        if isinstance(a, (tuple, list)):
            return type(a)(host(b) for b in a)
        return {k: host(v) for k, v in a.items()} if isinstance(a, dict) else a

    def device(a):
        if isinstance(a, tuple):
            return tuple(device(b) for b in a)
        return np.asarray(a).view(ndarray) if isinstance(a, (np.ndarray, np.generic)) else a

    def wrap(function):
        return lambda *args, **kwargs: device(function(*host(args), **host(kwargs)))

    class Module(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            found = getattr(np, name)
            return wrap(found) if callable(found) and not isinstance(found, type) else found

    cupy = Module("cupy")
    cupy.ndarray = ndarray
    cupy.asarray = cupy.array = lambda a, *args, **kwargs: np.array(a, *args, **kwargs).view(ndarray)
    cupy.asnumpy = lambda a: a.get()
    cupy.random = Module("cupy.random")
    cupy.random.rand = wrap(np.random.rand)
    cupy.random.seed = np.random.seed
    cupy.cuda = types.SimpleNamespace(
        get_current_stream=lambda: types.SimpleNamespace(synchronize=lambda: None))
    sys.modules["cupy"] = cupy


if STAND_IN:
    stand_in()

P, KAPPA, HALF = 2 * np.pi, 2.0, 9.0
BETAS, NWALKERS, MOST, STEPS = np.array([1.0, 0.5]), 3000, 3, 40
SCALES = {"leaf": {0: 0.5, 1: 0.5}}
WHERE = "group stretch on the stand-in for a GPU" if STAND_IN else "group stretch on the GPU"
wrong = []


def say(what, good=None, value=""):
    if good is not None and not good:
        wrong.append(what)
    print(f"{what}: {'' if good is None else 'ok, ' if good else 'NOT OK, '}{value}", flush=True)


def finish():
    print(f"== {WHERE}: " + ("ok" if not wrong else "NOT OK: " + "; ".join(wrong)))
    sys.exit(1 if wrong else 0)


def main():
    try:
        import cupy
        cupy.zeros(1).get()
    except Exception as e:                                           # no CuPy, or no GPU
        print(f"== {WHERE}: NOT RUN, CuPy does not find a GPU ({type(e).__name__}: {e})")
        sys.exit(1)

    from scipy.special import i0, iv

    from eryn.ensemble import EnsembleSampler
    from eryn.moves import NearestGroupStretchMove
    from eryn.priors import ProbDistContainer, UniformDistribution
    from eryn.state import State
    from eryn.utils import PeriodicContainer

    class Mistake(NearestGroupStretchMove):
        """Friends by the present position, and no factor for it in the acceptance."""

        def find_friends(self, *args, **kwargs):
            self.scales = SCALES
            friends = super().find_friends(*args, **kwargs)
            self.scales = {}                                         # a branch without scales gets no factor
            return friends

    host = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)  # noqa: E731
    shape = (len(BETAS), NWALKERS, MOST)
    log_norm = np.log(2 * HALF * P) - np.log(np.sqrt(2 * np.pi) * P * i0(KAPPA))

    def fractions(beta):
        """Exact fraction of walkers with 1, 2, 3 sources."""
        one = np.exp(beta * log_norm) * np.sqrt(2 * np.pi / beta) * P * i0(beta * KAPPA) / (2 * HALF * P)
        return one ** np.arange(1, MOST + 1) / np.sum(one ** np.arange(1, MOST + 1))

    def draws(rng):
        """Exact draws, in any of the places."""
        x, inds = np.zeros(shape + (2,)), np.zeros(shape, dtype=bool)
        for t, beta in enumerate(BETAS):
            x[t, ..., 0] = rng.standard_normal(shape[1:]) / np.sqrt(beta)
            x[t, ..., 1] = rng.vonmises(0.0, beta * KAPPA, shape[1:]) % P
            n = rng.choice(MOST, size=NWALKERS, p=fractions(beta)) + 1
            inds[t] = rng.uniform(size=shape[1:]).argsort(axis=-1) < n[:, None]
        return State({"leaf": x}, inds={"leaf": inds})

    def other_group(rng):
        """A group from somewhere else, so that it is independent of the walkers."""
        x = np.stack([rng.uniform(-3, 3, shape), rng.uniform(0, P, shape)], axis=-1)
        return State({"leaf": x}, inds={"leaf": np.arange(NWALKERS)[None, :, None] < np.full(shape, 50)}).branches

    # ---- the same numbers
    rng = np.random.RandomState(1)
    state, group = draws(rng), other_group(rng)
    periodic = PeriodicContainer({"leaf": {1: P}})
    cpu, gpu = (NearestGroupStretchMove(SCALES, periodic=periodic, use_gpu=u) for u in (False, True))
    for move in (cpu, gpu):
        move.setup_friends(group)
    members = []
    for move in (cpu, gpu):                                          # the order of the members may differ
        coords, owner = (host(a) for a in move.friends["leaf"])
        members.append([sorted(zip(o, *c.T)) for c, o in zip(coords, owner)])
    say("the same group", members[0] == members[1], f"{len(members[0][0])} members")
    say("the group is on the GPU", isinstance(gpu.friends["leaf"][0], cupy.ndarray))
    gpu.friends = {"leaf": tuple(cupy.asarray(a) for a in cpu.friends["leaf"])}

    inds = state.branches["leaf"].inds
    temp, walker, _ = np.nonzero(inds)
    x = state.branches["leaf"].coords[inds]
    a = cpu.friend_log_prob("leaf", x, temp, walker)
    b = gpu.friend_log_prob("leaf", cupy.asarray(x), cupy.asarray(temp), cupy.asarray(walker))
    say("double precision", b.dtype == np.float64, str(b.dtype))
    b, near = host(b), a > -200
    say("probabilities of the friends", np.array_equal(np.isinf(a), np.isinf(b)) and
        np.abs(a - b)[near].max() < 1e-10, f"largest difference {np.abs(a - b)[near].max():.1e}")
    a, b = cpu.lift_widths("leaf", None), host(gpu.lift_widths("leaf", None))
    say("widths for the periodic parameter", np.abs(a - b).max() < 1e-10, f"{np.abs(a - b).max():.1e}")

    numbers, gpu_rand = np.random.RandomState(2), cupy.random.rand
    cupy.random.rand = lambda *size: cupy.asarray(numbers.rand(*size))
    try:
        out = [move.get_proposal({"leaf": state.branches["leaf"].coords}, np.random.RandomState(2),
                                 gibbs_ndim=2 * inds.sum(axis=-1), s_inds_all={"leaf": inds})
               for move in (cpu, gpu)]
    finally:
        cupy.random.rand = gpu_rand
    for what, a, b in (("new points", out[0][0]["leaf"], out[1][0]["leaf"]),
                       ("acceptance factors", out[0][1], out[1][1])):
        say(what, type(b) is np.ndarray and np.abs(a - b).max() < 1e-10, f"{np.abs(a - b).max():.1e}")

    # ---- the right answer
    def log_like_on(xp):
        def log_like(x, groups):
            x, count = xp.asarray(x), int(groups.max()) + 1
            one = log_norm - 0.5 * x[:, 0] ** 2 + KAPPA * xp.cos(x[:, 1])
            return host(xp.bincount(xp.asarray(groups), weights=one, minlength=count))
        return log_like

    def largest_deviation(move, xp, steps=STEPS, seed=3):
        """The largest difference from the exact values after the run, in standard errors."""
        rng = np.random.RandomState(seed)
        start = draws(rng)
        move.setup_friends(other_group(rng))
        move.iter, move.freeze_after = 1, 0                          # this group stays
        np.random.seed(seed)
        xp.random.seed(seed)
        sampler = EnsembleSampler(
            NWALKERS, 2, log_like_on(xp),
            {"leaf": ProbDistContainer({0: UniformDistribution(-HALF, HALF), 1: UniformDistribution(0, P)})},
            branch_names=["leaf"], nleaves_max=MOST, nleaves_min=1, moves=move, rj_moves=True,
            tempering_kwargs=dict(betas=BETAS, adaptive=False), vectorize=True, provide_groups=True,
            periodic={"leaf": {1: P}})
        begin = time.perf_counter()
        last = sampler.run_mcmc(start, steps, progress=False).branches["leaf"]
        seconds, found = time.perf_counter() - begin, []

        def compare(values, mean, var):
            found.append(abs(values.mean() - mean) / np.sqrt(var / len(values)))

        for t, beta in enumerate(BETAS):
            y, angle = last.coords[t][last.inds[t]].T
            compare(y, 0.0, 1 / beta)
            compare(y**2, 1 / beta, 2 / beta**2)
            c1, c2 = (iv(n, beta * KAPPA) / i0(beta * KAPPA) for n in (1, 2))
            compare(np.cos(angle), c1, 0.5 * (1 + c2) - c1**2)
            compare(np.sin(angle), 0.0, 0.5 * (1 - c2))
            for n, p in enumerate(fractions(beta), start=1):
                compare(last.inds[t].sum(axis=-1) == n, p, p * (1 - p))
        return max(found), move.acceptance_fraction[0].mean(), seconds

    print(f"{NWALKERS} walkers, {len(BETAS)} temperatures, {STEPS} steps with births, deaths and swaps")
    accepted = []
    for name, xp, use_gpu in (("CPU", np, False), ("GPU", cupy, True)):
        move = NearestGroupStretchMove(SCALES, use_gpu=use_gpu)
        largest, fraction, seconds = largest_deviation(move, xp)
        accepted.append(fraction)
        say(f"exact values, {name}", largest < 4.5, f"largest deviation {largest:.1f} standard errors, "
            f"{fraction:.3f} of the steps accepted, {seconds:.1f} s")
    say("the same fraction accepted", abs(accepted[0] - accepted[1]) < 0.02)
    largest = largest_deviation(Mistake(SCALES, use_gpu=True), cupy, steps=3 * STEPS)[0]
    say("a planted mistake is seen", largest > 4.5, f"{largest:.1f} standard errors")
    finish()


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        wrong.append(f"stopped with {type(e).__name__}: {e}")
        finish()
