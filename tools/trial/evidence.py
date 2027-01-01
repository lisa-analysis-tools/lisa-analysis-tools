"""evidence.py DAYS OUT.npz [--steps 6000] [--seed 1] [--rungs 48]: the evidence ratio Z2 / Z1 of two templates against one for ONE
binary in noise-free data, by a sampler of its own.  No code of the moves of lisatools is used, only its template, noise and prior.

Path between the models: the second template is multiplied by s, from s = 0 (one template, the second follows the prior) to s = 1:
    ln Z2/Z1 = ln P(SNR >= 5 in the prior) + sum over neighbours of ln Z(s_k+1) / Z(s_k), each by Bennett's acceptance ratio.
Replica exchange between the values of s; steps: differences of two states of the history of the same s (ter Braak & Vrugt 2008),
draws from the prior, and draws from the prior with f0 near the signal (density known).  Both templates need SNR >= 5 by themselves.
Z_n here: templates with places ("labelled"), each with the normalised prior.  The run of lisatools, where each of L places holds
a binary or not, then has  p(2) / p(1) = (L - 1) / 2 * Z2 / Z1.
"""
import sys, time, types, os
import numpy as np
opt = lambda n, d: type(d)(sys.argv[sys.argv.index(n) + 1]) if n in sys.argv else d
DAYS, OUT = sys.argv[1], sys.argv[2]
NSTEP, SEED, M, FLOOR = opt("--steps", 6000), opt("--seed", 1), opt("--rungs", 48), opt("--floor", 5.0)
REP = opt("--replicas", 2)
BETA = opt("--beta", 1.0)                 # evidence of L^beta: a hot rung. The same as noise that is 1 / beta times as large; the floor stays
BIN = opt("--binary", 2)                  # which of the three binaries is in the data
argv, sys.argv = sys.argv, ["look.py", DAYS, BIN]
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "look.py")).read().split('if __name__ == "__main__"')[0].replace("__file__", repr(os.path.join(here, "look.py")))
exec(compile(src, "look.py", "exec"))
fit_, info, comp, acs, state, model = setup()
rng = np.random.default_rng(SEED)
plain = comp.chunked                     # the lookup engine, without the heterodyne
look = plain._lookup
Nt, Nf, lo = look.Nt_active, look.Nf_active, look.ind_min_f
data = np.array(acs.linear_data_arr[0]).reshape(-1, 3, Nf, Nt)[0]
invC = np.array(acs.linear_psd_arr[0]).reshape(-1, 3, 3, Nf, Nt)[0]
prior = [p for p in info.priors.values()][0] if isinstance(info.priors, dict) else info.priors
logp = lambda x: np.asarray(prior.logpdf(x))
phys = lambda x: np.asarray(info.transform.both_transforms(x))
TOBS = float(DAYS) * 86400.0
# only the layers that the prior of f0 can reach, for speed
band = (info.f0_lims[0] * 1e3, info.f0_lims[1] * 1e3)
N = M * REP                               # chains: every s, REP times
k0 = int(band[0] * 1e-3 / look.layer_df) - 2; W = int(band[1] * 1e-3 / look.layer_df) + 3 - k0      # absolute layers k0 ... k0 + W - 1
data, invC = data[:, k0 - lo:k0 - lo + W].copy(), np.ascontiguousarray(invC[:, :, k0 - lo:k0 - lo + W])
invC *= BETA; FLOOR *= BETA ** 0.5
print("layers", k0, W, "of", lo, Nf, flush=True)
slab = np.empty((N, 3, W, Nt)); noise = np.ascontiguousarray(np.broadcast_to(invC, (1, 3, 3, W, Nt))).copy()


def templates(x):
    buf = np.zeros((len(x), 3, W, Nt))
    look.fill_lookup(phys(x), buf, data_index=np.arange(len(x), dtype=np.int32), band_slab_Nf=W, slab_min_f=np.full(len(x), k0, dtype=np.int32))
    return buf


def products(x, against):
    """(d | h) and (h | h), d = against[i]"""
    against = np.ascontiguousarray(against)
    hold = types.SimpleNamespace(linear_data_arr=[against.reshape(-1)], linear_psd_arr=[noise.reshape(-1)], band_slab_Nf=W, slab_min_f=np.full(len(against), k0, dtype=np.int32))
    look.get_ll_wdm(phys(x), hold, data_index=np.arange(len(x), dtype=np.int32), noise_index=np.zeros(len(x), dtype=np.int32))
    return look.d_h_out.copy(), look.h_h_out.copy()


inner = lambda a, b: np.einsum("ncft,cdft,ndft->n", a, invC, b, optimize=True)
t0 = time.time()
truth = TRUTH[:1]
data = data + templates(truth)[0]         # the run has subtracted the binary that it starts with
h = templates(truth); dh, hh = products(truth, data[None])
print("check: (d|h)", dh, "by hand", inner(data[None], h), "(h|h)", hh, "by hand", inner(h, h), "(d|d)", inner(data[None], data[None]), flush=True)
DD = inner(data[None], data[None])[0]

# ---- the prior: is it normalised, how much of it is louder than the floor, and the density of f0 for a given chirp mass
draws = np.asarray(prior.rvs(size=400000))
for cols, dist in prior.priors:
    c = list(np.atleast_1d(cols)); q = np.asarray(dist.logpdf(draws[:, c] if len(c) > 1 else draws[:, c[0]])).ravel()
    lo_, hi_ = draws[:, c].min(0), draws[:, c].max(0)
    u = rng.uniform(lo_, hi_, (400000, len(c))); pu = np.exp(np.asarray(dist.logpdf(u if len(c) > 1 else u[:, 0])).ravel())
    print("prior", c, type(dist).__name__, "integral over its box", (pu.mean() * np.prod(hi_ - lo_)).round(4), "+-",
          (pu.std() / 632 * np.prod(hi_ - lo_)).round(4), "box", lo_.round(4), hi_.round(4), flush=True)
loud = []
zero = np.zeros_like(slab)
for i in range(0, 48000, N):
    loud.append(np.sqrt(products(draws[i:i + N], zero)[1]))
loud = np.concatenate(loud)
P5 = (loud >= FLOOR).mean(); print("prior with SNR >= floor:", P5, "+-", (P5 * (1 - P5) / len(loud)) ** .5, "median SNR", np.median(loud), flush=True)
fm = [dist for cols, dist in prior.priors if list(np.atleast_1d(cols)) == [1, 2]][0]
FG = np.linspace(draws[:, 1].min(), draws[:, 1].max(), 400)


def lnp_f_given_mc(f, mc):
    grid = np.exp(np.asarray(fm.logpdf(np.stack([np.tile(FG, len(mc)), np.repeat(mc, len(FG))], 1))).reshape(len(mc), len(FG)))
    return np.asarray(fm.logpdf(np.stack([f, mc], 1))) - np.log(np.trapezoid(np.nan_to_num(grid), FG, axis=1))


FS, SF = truth[0, 1], 1e3 / TOBS * 1.5      # mHz


def near(n):
    """prior draws with f0 near the signal, and ln q - ln p of any x: q is half prior, half this"""
    x = np.asarray(prior.rvs(size=n)).copy(); x[:, 1] = FS + SF * rng.standard_normal(n); return x


def lnq_minus_lnp(x):
    g = -0.5 * ((x[:, 1] - FS) / SF) ** 2 - np.log(SF * (2 * np.pi) ** .5) - lnp_f_given_mc(x[:, 1], x[:, 2])
    return np.logaddexp(np.log(0.5), np.log(0.5) + g)


PER = {3: 2 * np.pi, 5: np.pi, 6: 2 * np.pi}
MC = 4.925490947641267e-06


def wrap(x):
    for c, p in PER.items():
        x[:, c] = x[:, c] % p
    return x


# ---- the chains.  x1, x2: (N, 9).  s_of[i]: which s chain i has
S = np.concatenate([[0.0], np.geomspace(3e-4, 1.0, M - 1)])
s_of = np.tile(np.arange(M), REP)
x1 = np.repeat(truth, N, 0) * (1 + 1e-9 * rng.standard_normal((N, 9))); x1 = wrap(x1)
x2 = []
while sum(map(len, x2)) < N:
    d_ = np.asarray(prior.rvs(size=N)); x2.append(d_[np.sqrt(products(d_, zero[:N])[1]) >= FLOOR])
x2 = np.concatenate(x2)[:N]
h1, h2 = templates(x1), templates(x2)
p1, p2 = logp(x1), logp(x2)
HIST = 3000; hist1 = np.empty((M, HIST, 9)); hist2 = np.empty((M, HIST, 9)); nh = np.zeros(M, int)
acc = np.zeros((2, 4, M, 2)); swaps = np.zeros((M - 1, 2)); rec = []; f2 = []
LOGD = 0


def lnlike(dh_, hh_, s):
    return s * dh_ - 0.5 * s * s * hh_


def update(which, kind):
    """One step of template 1 or 2 in every chain."""
    global x1, x2, p1, p2
    x, p, hist = (x1, p1, hist1) if which == 1 else (x2, p2, hist2)
    s = np.ones(N) if which == 1 else S[s_of]
    extra = np.zeros(N)
    if kind == 0:                          # differences of the history
        ok = nh[s_of] > 50
        a_, b_ = (rng.random((2, N)) * np.maximum(nh[s_of], 1)).astype(int)
        d_ = hist[s_of, a_] - hist[s_of, b_]
        for c, per in PER.items():
            d_[:, c] = (d_[:, c] + per / 2) % per - per / 2
        keep = rng.random((N, 9)) < rng.choice([0.25, 0.6, 1.0], N)[:, None]
        # f0, fdot and the phase belong together
        keep[:, 1] |= ~keep.any(1)
        gam = np.where(rng.random(N) < 0.1, 1.0, 2.38 / np.sqrt(2 * np.maximum(keep.sum(1), 1)) * rng.choice([0.3, 1.0], N))
        new = x + np.where(keep, d_ * gam[:, None], 0.0)
        # the distance is stepped in its logarithm
        new[:, 0] = np.where(keep[:, 0], x[:, 0] * np.exp(gam * np.log(hist[s_of, a_, 0] / hist[s_of, b_, 0])), x[:, 0])
        extra += np.log(new[:, 0] / x[:, 0])
        new = np.where(ok[:, None], new, x + 0.0)
    elif kind == 1:                        # half prior, half near the signal
        take = rng.random(N) < 0.5
        new = np.where(take[:, None], np.asarray(prior.rvs(size=N)), near(N))
        extra = (p + lnq_minus_lnp(x)) - 0.0
    elif kind == 2:                        # a random step in few columns, sizes over five decades
        width = np.array([x[0, 0] * 0 + 1.0, 1e3 / TOBS, 0.1, 1.0, 0.3, 0.5, 0.5, 0.3, 1.0])
        keep = rng.random((N, 9)) < 0.25
        new = x + keep * width * rng.standard_normal((N, 9)) * 10 ** rng.uniform(-3, 0, (N, 1)) * np.where(np.arange(9) == 0, x[:, :1], 1.0)
        bad = new[:, 0] <= 0; new[bad, 0] = x[bad, 0]
        # the distance step is not symmetric: its width grows with the distance. Leave it out here.
        new[:, 0] = x[:, 0]
    else:                                  # distance, inclination: loud and edge-on against faint and face-on, amplitude kept
        new = x.copy(); new[:, 4] = rng.uniform(-1, 1, N); k = (1 + new[:, 4] ** 2 + 2 * np.abs(new[:, 4])) / (1 + x[:, 4] ** 2 + 2 * np.abs(x[:, 4]))
        new[:, 0] = x[:, 0] * k; extra = np.log(k)
    new = wrap(new)
    lp = logp(new); good = np.isfinite(lp)
    if kind == 1:
        extra = np.where(good, extra - (np.where(good, lp, 0) + lnq_minus_lnp(np.where(good[:, None], new, x))), 0)
    new = np.where(good[:, None], new, x)
    against = data[None] - (S[s_of][:, None, None, None] * h2 if which == 1 else h1)
    d_new, hh_new = products(new, against); d_old, hh_old = products(x, against)
    ratio = lnlike(d_new, hh_new, s) - lnlike(d_old, hh_old, s) + np.where(good, lp, 0) - p + extra
    take = good & (hh_new >= FLOOR ** 2) & (np.log(rng.random(N)) < ratio)
    np.add.at(acc[which - 1, kind, :, 0], s_of, 1); np.add.at(acc[which - 1, kind, :, 1], s_of, take)
    x = np.where(take[:, None], new, x); p = np.where(take, lp, p)
    if take.any():
        (h1 if which == 1 else h2)[take] = templates(x[take])
    if which == 1:
        x1, p1 = x, p
    else:
        x2, p2 = x, p


KINDS = [0, 0, 0, 2, 3, 1]
for it in range(NSTEP):
    for which in (2, 1):
        for kind in (KINDS if which == 2 else [0, 0, 2, 3]):
            update(which, kind)
    # s -> neighbour
    r1h2 = inner(data[None] - h1, h2); h2h2 = inner(h2, h2)
    for par in (0, 1):
        for rep in range(REP):
            where = np.empty(M, int); sel = np.arange(rep * M, (rep + 1) * M); where[s_of[sel]] = sel
            for k in range(par, M - 1, 2):
                i, j = where[k], where[k + 1]
                a_, b_ = S[k], S[k + 1]
                e = lambda c, s: lnlike(r1h2[c], h2h2[c], s)
                swaps[k, 0] += 1
                if np.log(rng.random()) < e(i, b_) + e(j, a_) - e(i, a_) - e(j, b_):
                    s_of[i], s_of[j] = k + 1, k; swaps[k, 1] += 1
    # the two templates of a chain change places: allowed at s = 1 always, elsewhere by the likelihood
    s = S[s_of]; h1h1 = inner(h1, h1); r2h1 = inner(data[None] - h2, h1); dh1 = inner(data[None], h1); dh2 = inner(data[None], h2)
    L = dh1 - 0.5 * h1h1 + lnlike(r1h2, h2h2, s); Lx = dh2 - 0.5 * h2h2 + lnlike(r2h1, h1h1, s)
    sw = np.log(rng.random(N)) < Lx - L
    x1[sw], x2[sw] = x2[sw].copy(), x1[sw].copy(); p1[sw], p2[sw] = p2[sw].copy(), p1[sw].copy(); h1[sw], h2[sw] = h2[sw].copy(), h1[sw].copy()
    # record
    r1h2 = inner(data[None] - h1, h2); h2h2 = inner(h2, h2)
    g = np.empty((REP, M, 2)); fr = np.empty((REP, M)); order = s_of + M * (np.arange(N) // M)
    g.reshape(-1, 2)[order] = np.stack([r1h2, h2h2], 1); fr.reshape(-1)[order] = np.abs(x2[:, 1] - FS) * 1e-3 * TOBS < 5
    rec.append(g); f2.append(fr)
    if it % 2 == 0 and it < NSTEP // 2 or it % 10 == 0:
        k = nh[s_of] % HIST
        for i in range(N):
            q = s_of[i]; hist1[q, nh[q] % HIST] = x1[i]; hist2[q, nh[q] % HIST] = x2[i]; nh[q] = min(nh[q] + 1, HIST) if nh[q] < HIST else HIST
            if nh[q] == HIST:
                z = rng.integers(HIST); hist1[q, z] = x1[i]; hist2[q, z] = x2[i]
    if it % 200 == 199 or it == NSTEP - 1:
        R = np.array(rec); n0 = len(R) // 3
        def lnz(R):
            """Bennett: R is (steps, chains, s, 2)"""
            total = 0.0
            for k in range(M - 1):
                u = lambda q: (S[k + 1] - S[k]) * R[:, :, q, 0].ravel() - 0.5 * (S[k + 1] ** 2 - S[k] ** 2) * R[:, :, q, 1].ravel()
                up, down = u(k), u(k + 1); c_lo, c_hi = -60.0, 60.0
                for _ in range(60):
                    c = 0.5 * (c_lo + c_hi)
                    if (1 / (1 + np.exp(np.clip(c - up, -500, 500)))).sum() > (1 / (1 + np.exp(np.clip(down - c, -500, 500)))).sum():
                        c_lo = c
                    else:
                        c_hi = c
                total += c
            return total
        whole = lnz(R[n0:]); blocks = np.array([lnz(b) for b in np.array_split(R[n0:], 8)])
        reps = [lnz(R[n0:, r:r + 1]) for r in range(REP)]
        est = np.log(P5) + whole
        F = np.array(f2)[n0:].mean((0, 1))
        print(f"{it + 1} {time.time() - t0:.0f} s  ln Z2/Z1 = {est:.2f} +- {blocks.std() / 8 ** .5:.2f} (blocks), replicas {np.round(np.log(P5) + np.array(reps), 2)} "
              f"| places for odds 1: {2 / np.exp(est) + 1:.0f} | second template near the signal at s = 0, .1, .3, 1: {F[0]:.3f} {F[np.searchsorted(S, .1)]:.3f} {F[np.searchsorted(S, .3)]:.3f} {F[-1]:.3f}", flush=True)
        np.savez_compressed(OUT, S=S, rec=R, est=est, P5=P5, acc=acc, swaps=swaps, near=np.array(f2), x1=x1, x2=x2, s_of=s_of, hist1=hist1[-1][:nh[-1]], hist2=hist2[-1][:nh[-1]], truth=truth)
print("accepted, template 2, kinds", (acc[1, :, :, 1] / np.maximum(acc[1, :, :, 0], 1))[:, ::6].round(3).tolist())
print("accepted, template 1, kinds", (acc[0, :, :, 1] / np.maximum(acc[0, :, :, 0], 1))[:, ::6].round(3).tolist())
print("swaps", (swaps[:, 1] / swaps[:, 0]).round(2).tolist())
