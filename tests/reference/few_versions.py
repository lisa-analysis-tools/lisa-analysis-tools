"""Compare FastEMRIWaveforms (FEW) 3 with the branch of FEW 2 that the long runs use.

The two cannot be installed together. Each writes its results to a file, through the functions of
``lisatools.sources.emri.few_interface``, and the third command compares the files::

    python -m tests.reference.few_versions --write few2.pkl      # with FEW 2
    python -m tests.reference.few_versions --write few3.pkl      # with FEW 3
    python -m tests.reference.few_versions --compare few2.pkl few3.pkl

``--plain FILE`` writes the orbits and waveforms of any FEW 2, without the interface, to see what
its own releases changed. All of it needs the file of mode amplitudes (5.1 GB).
``.github/workflows/few3.yml`` does it on GitHub, on the CPU, started by hand.

``--write FILE --backend cuda12x`` makes the waveforms and templates on a GPU; FEW integrates the
orbits on the CPU in any case. ``--verdict few2.pkl few3.pkl`` prints one line for each test, with
its limit. The speed on a GPU is in ``few_speed.py``.

The tests are named T1 to T10; what is timed, S1, S2 and S4. The sources and the settings are
those of ``test_emri.py``.
"""

import argparse
import contextlib
import os
import pickle
import sys
import threading
import time
import traceback

import numpy as np

from tests.reference.test_emri_orbit import DAY, SOURCES, YEAR

#: What the data of ``test_emri.py`` need: 26 days before them, 30 days, and the margin that the
#: direct template takes.
SPAN = 1.0e8 - 97729089.327664 + 30 * DAY + 2000.0
DT = 5.0
#: The modes of every source at a threshold of 1e-3 with FEW 2 are pinned from its file.
THRESHOLDS = (1e-3, 1e-5)
TIMES = np.linspace(0.0, 1.0, 201)
#: Random sources for T10, for the amplitudes between the steps and, for T8, to be started by FEW;
#: and for each time that is measured, seconds and repeats. ``--small`` makes them small, to try
#: the tool.
SIZES = dict(selection=120, knots=60, domain=3000, seconds=2.0, repeats=5)
#: Length of the orbits, and tolerance of the integrator. The last one is to tell the errors of
#: the steps, which it makes small, from differences in what is integrated.
STRETCHES = {"data": (SPAN, 1e-11), "9mo": (0.75 * YEAR, 1e-11), "2yr": (2 * YEAR, 1e-11),
             "2yr, 1e-13": (2 * YEAR, 1e-13)}


def random_sources(n, seed=3):
    """Sources like those of the long runs, a third of them retrograde."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        x = -1.0 if i % 3 == 0 else 1.0
        rows.append([rng.uniform(0.6, 1.6) * 1e6, rng.uniform(10, 30), rng.uniform(0.3, 0.95 if x > 0 else 0.8),
                     rng.uniform(8, 10) if x > 0 else rng.uniform(12, 14), rng.uniform(0.1, 0.5), x, 1.0,
                     np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), np.arccos(rng.uniform(-1, 1)),
                     rng.uniform(0, 2 * np.pi), *rng.uniform(0, 2 * np.pi, 3)])
    return np.array(rows)


def end_with_parent(parent):
    """Runs first in every worker process of ``few_speed.py``: end it when ``parent`` is gone.

    When the parent is killed, a worker waits for its next task for ever and keeps its memory.
    """
    def watch():
        while os.getppid() == parent:
            time.sleep(0.5)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def lap(name, start):
    print(f"  {name}: {time.time() - start:.1f} s", flush=True)


def orbits():
    """T1, T2: phases at fixed times over each of the :data:`STRETCHES`."""
    from lisatools.sources.emri.few_interface import dense_output, orbit_phases
    from lisatools.sources.emri.wdm_direct import dense_phase_eval
    from tests.reference.test_emri_orbit import solve

    out = {}
    for i, row in enumerate(SOURCES):
        for name, (T, tolerance) in STRETCHES.items():
            orbit, knots, evaluate = solve(row, T, tolerance)
            end = float(knots[-1])
            t = TIMES * min(end, T) * (0.999 if end < T - 1.0 else 1.0 - 1e-12)
            phases = orbit_phases(orbit, t)
            steps, C = dense_output(orbit)
            out[f"{name}/{i}"] = dict(
                t=t, phases=phases, frequency=orbit_phases(orbit, t, 1) / (2 * np.pi), p_e=evaluate(t),
                dense=np.abs(dense_phase_eval(steps, C, t) - phases)[:, [0, 2]].max(),
                end=end, steps=len(knots) - 1)
    return out


def modes_of(model, row, **options):
    from lisatools.sources.emri.few_interface import mode_data

    return mode_data(model, row, T=SPAN, dt=DT, **options)


def labels(H):
    return list(zip(H.ls.tolist(), H.ms.tolist(), H.ks.tolist(), H.ns.tolist()))


def harmonics(model, pinned):
    """T3, T4, T10: amplitudes of the same modes at the same times, and what is selected."""
    from scipy.interpolate import CubicSpline

    out = {}
    for i, row in enumerate(SOURCES):
        own = {eps: modes_of(model, row, mode_selection_threshold=eps) for eps in THRESHOLDS}
        modes = pinned[i] if pinned else labels(own[1e-3])
        knots = modes_of(model, row, mode_selection=modes)
        t = TIMES[:-1] * (min(knots.t_arr[-1], SPAN) - 1.0)
        fixed = modes_of(model, row, mode_selection=modes, times=t)
        # the same amplitudes from the steps of the integrator, as the templates use them
        out[i] = dict(
            modes=modes, t=t, amplitudes=fixed.teuk_modes, ylms=fixed.ylms, t_fixed=fixed.t_arr,
            splined=CubicSpline(knots.t_arr, knots.teuk_modes, axis=0)(t), steps=len(knots.t_arr) - 1,
            selected={eps: sorted(labels(H)) for eps, H in own.items()})
    return out


@contextlib.contextmanager
def longest_step(steps):
    """Let FEW 3 take steps up to ``T / steps``; with 0, any step that its tolerance allows."""
    from lisatools.sources.emri import _few3

    kept, _few3.STEPS = _few3.STEPS, steps or 1e-9
    try:
        yield
    finally:
        _few3.STEPS = kept


def knots(model):
    """Error of the amplitudes between the steps for many sources, over the data and 9 months.

    The templates take the amplitudes from a spline through the steps of the integrator. Per
    source: the squared error over the power, of all modes together, the number of steps, and the
    share of every mode in the power.
    """
    from scipy.interpolate import CubicSpline

    from lisatools.sources.emri.few_interface import mode_data

    out = {}
    for name in ("data", "9mo"):
        rows = []
        for row in random_sources(SIZES["knots"]):
            options = dict(T=STRETCHES[name][0], dt=DT, mode_selection_threshold=1e-3)
            H = mode_data(model, row, **options)
            t = np.linspace(0, 0.999 * H.t_arr[-1], 100)
            options.update(mode_selection=labels(H), times=t)
            fixed = mode_data(model, row, **options)
            exact, weight = fixed.teuk_modes, np.abs(fixed.ylms.reshape(2, -1)) ** 2
            error = CubicSpline(H.t_arr, H.teuk_modes, axis=0)(t) - exact
            power = np.sum(np.abs(exact) ** 2, axis=0) * (weight[0] + weight[1] * (H.ms != 0))
            rows.append((np.sum(np.abs(error) ** 2) / np.sum(np.abs(exact) ** 2), len(H.t_arr) - 1,
                         dict(zip(labels(H), power / power.sum()))))
        out[name] = rows
    return out


def selection(model):
    """T10 for many sources: the list, those after a change of ``p0`` in the last digits, and the
    list when FEW gets the amplitudes at equal intervals of time instead of the steps."""
    out = []
    for row in random_sources(SIZES["selection"]):
        lists = []
        for j in range(4):
            moved = row.copy()
            moved[3] *= 1 + j * 1e-13
            H = modes_of(model, moved, mode_selection_threshold=1e-3)
            lists.append(frozenset(labels(H)))
        t = np.linspace(0.0, 0.999999 * H.t_arr[-1], 300)
        even = frozenset(labels(modes_of(model, row, mode_selection_threshold=1e-3, times=t)))
        out.append((lists, even))
    return out


def waveforms(generator, pinned):
    """T6: the full waveform of the pinned modes, in the time domain."""
    return {i: np.asarray(_host(generator(*row, T=SPAN / YEAR, dt=DT, mode_selection=pinned[i])))
            for i, row in enumerate(SOURCES)}


def _host(x):
    return x.get() if hasattr(x, "get") else x


def domain():
    """T8: the mask on 10,000 points, and whether FEW starts there."""
    from lisatools.sources.emri import emri_kerr_domain_mask

    rng = np.random.default_rng(8)
    points = rng.uniform([0.0, 1.2, 0.0], [1.0, 20.0, 0.95], (9000, 3))
    points = np.concatenate([points, rng.uniform([0.0, 20.0, 0.0], [0.999, 210.0, 0.95], (1000, 3))])
    masks = {x: emri_kerr_domain_mask(*points.T, x) for x in (1.0, -1.0)}
    accepted = {x: np.array([refusal(row_at(point, x))[0] == "accepted" for point in points[:SIZES["domain"]]])
                for x in (1.0, -1.0)}
    return dict(points=points, masks=masks, accepted=accepted)


def row_at(point, x):
    row = SOURCES[0].copy()
    row[2:6] = point[0], point[1], point[2], x
    return row


def refusal(row, call=None):
    """What a source ends in: ``("accepted", "")``, or the type of the error and its message."""
    from lisatools.sources.emri import few_domain_guard
    from lisatools.utils.exceptions import WaveformDomainError
    from tests.reference.test_emri_orbit import solve

    try:
        with few_domain_guard():
            (call or (lambda r: solve(r, 1e5)))(row)
    except WaveformDomainError as exc:
        return "refused", str(exc)
    except Exception as exc:        # noqa: BLE001 - the kinds of errors are what is asked
        return type(exc).__name__, str(exc)
    return "accepted", ""


def errors(model):
    """T9: rows outside the domain, each refused with the typed error, and a good row after them."""
    bad = dict(inside_the_plunge=dict(p0=2.0), at_the_separatrix=dict(p0=2.9106), spin=dict(a=0.9995),
               far_out=dict(p0=250.0), eccentric=dict(p0=6.0, e0=0.86), hyperbolic=dict(e0=1.1),
               negative_e=dict(e0=-0.1), negative_p=dict(p0=-3.0), not_a_number=dict(p0=np.nan))
    names = dict(a=2, p0=3, e0=4)
    out = {}
    for name, change in bad.items():
        row = SOURCES[0].copy()
        for key, value in change.items():
            row[names[key]] = value
        out[name] = refusal(row, lambda r: modes_of(model, r, mode_selection_threshold=1e-3))
    out["a good row"] = refusal(SOURCES[0], lambda r: modes_of(model, r, mode_selection_threshold=1e-3))
    return out


def angles():
    """T5: the angles of FEW 3 for 1000 directions, against the formulas in lisatools."""
    from lisatools.sources.emri import _few3
    from lisatools.sources.emri.few_interface import polarization_angle, viewing_angles

    if not _few3.fits():
        return None
    from few.parameters import angles as deprecated
    from few.parameters import frame

    rng = np.random.default_rng(5)
    polar = np.arccos(rng.uniform(-1, 1, (1000, 2)))
    azimuth = rng.uniform(0, 2 * np.pi, (1000, 2))
    rows = []
    for (qS, qK), (phiS, phiK) in zip(polar, azimuth):
        psi, theta = polarization_angle(qS, phiS, qK, phiK), viewing_angles(qS, phiS, qK, phiK)[0]
        observer = (phiS, np.pi / 2 - qS, qK, phiK)
        rows.append((psi, theta, frame.polarization_angle_between_source_and_observer_frames(*observer),
                     frame.observer_angles_to_source_angles(*observer)[0],
                     deprecated.polarisation_angle(qS, phiS, qK, phiK)))
    return np.array(rows)


def own_retrograde(generator, pinned):
    """T6 with FEW 3's own form of a retrograde orbit, ``x = -1`` with the spin as it is.

    There the azimuth is counted around the spin of the primary and runs backwards. FEW 2 turns
    the source around first. So the same waveform has the initial azimuth ``-Phi_phi0`` here, and
    its mode ``(l, m, k, n)`` is ``(l, m, -k, -n)`` here.
    """
    from lisatools.sources.emri import _few3

    if not _few3.fits():
        return None
    M, mu, a, p0, e0, x, dist, qS, phiS, qK, phiK, Phi_phi0, _, Phi_r0 = SOURCES[2]
    model = generator.model
    out = []
    for phi, modes in ((Phi_phi0, [1, 1, 1, 1]), (-Phi_phi0, [1, 1, -1, -1])):
        result = model.few(
            dict(m1=M, m2=mu, chi1=a, p=p0, e=e0, x=x, Phi_phi=phi, Phi_r=Phi_r0, distance=dist,
                 alpha=phiS, delta=np.pi / 2 - qS, thetazS=qK, phizS=phiK),
            trajectory_kwargs=model.trajectory_kwargs(SPAN),
            amplitude_kwargs=dict(specific_modes=np.array(pinned[2]) * modes))
        out.append(np.asarray(_host(result.get_polarisations(dt=DT, duration=SPAN, precision="double"))))
    return out


def raw_amplitudes(model, pinned):
    """T3: the amplitudes of FEW 3 before the interface changes their sign."""
    from lisatools.sources.emri import _few3

    if not _few3.fits():
        return None
    M, mu, a, p0, e0, _, dist, *_ = SOURCES[0]
    orbit = model.few.trajectory_generator(
        dict(m1=M, m2=mu, chi1=a, p=p0, e=e0, x=1.0, distance=dist, theta=1.0), **model.trajectory_kwargs(SPAN))
    result = model.few.mode_generator(orbit, specific_modes=np.array(pinned[0]))
    order = {tuple(m): i for i, m in enumerate(result.modes_arr.tolist())}
    return _host(result.amplitudes)[0][[order[tuple(m)] for m in pinned[0]]] * result.mass_distance_amplitude_scale_factor


@contextlib.contextmanager
def lookup_table(table):
    """Use the lookup table in the file ``table``, and build it there when it is missing."""
    from lisatools import wdm_lookup_store

    build = wdm_lookup_store.build_lookup_table

    def once(path, **kwargs):
        return table if table and os.path.exists(table) else build(table or path, **kwargs)

    wdm_lookup_store.build_lookup_table = once
    try:
        yield
    finally:
        wdm_lookup_store.build_lookup_table = build


def templates():
    """T6, T7: the direct template and the slow waveform of ``test_emri.py`` on the wavelet grid."""
    from tests.reference import test_emri

    setup = test_emri.setup()
    fast, slow, ok = test_emri.templates()
    return dict(fast=fast, slow=slow, accepted=ok, covariance=setup.covariance,
                kernel=not setup.fast.direct._kernel_fallback_warned)


def speed(model):
    """S1: orbits per second in one process. S2: one source from the orbit to the modes."""
    from tests.reference.test_emri_orbit import solve

    out = {}
    for name, T in (("data", SPAN), ("9mo", 0.75 * YEAR), ("2yr", 2 * YEAR)):
        out[f"S1 {name}"] = best(lambda: [solve(row, T) for row in SOURCES]) / len(SOURCES)
    out["S2"] = best(lambda: [modes_of(model, row, mode_selection_threshold=1e-3) for row in SOURCES]) / len(SOURCES)
    from lisatools.sources.emri.few_interface import mode_data

    out["S2 2yr"] = best(lambda: [mode_data(model, row, T=2 * YEAR, dt=DT, mode_selection_threshold=1e-3)
                                  for row in SOURCES]) / len(SOURCES)
    return out


def best(call):
    """The shortest of a few averages, in seconds per call."""
    seconds, repeats = SIZES["seconds"], SIZES["repeats"]
    call()
    n, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds / repeats:
        call()
        n += 1
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(max(n, 1)):
            call()
        times.append((time.perf_counter() - start) / max(n, 1))
    return min(times)


def first_orbit():
    """S4: seconds for the imports and one orbit. The compiler's work is stored on the disk, so
    the first process on a computer takes longer than the next."""
    start = time.time()
    from tests.reference.test_emri_orbit import solve

    solve(SOURCES[0], 1e5)
    return time.time() - start


def write(path, pinned=None, table=None, quick=False, backend="cpu"):
    start = time.time()
    first_orbit()
    lap("first orbit", start)
    from lisatools.sources.emri import _few3
    from lisatools.sources.emri.few_interface import import_few, mode_model
    from tests.reference import test_emri

    results = {"version": getattr(import_few("few"), "__version__", "unknown"), "backend": backend, "failed": {}}

    def part(name, call):
        """A part that fails is noted, and the others still count."""
        try:
            results[name] = call()
        except Exception as error:      # noqa: BLE001
            traceback.print_exc()
            results["failed"][name] = repr(error)
        lap(name, start)

    part("orbits", orbits)
    part("angles", angles)
    part("domain", domain)
    if not quick:
        if pinned:
            with open(pinned, "rb") as fh:
                pinned = pickle.load(fh)["pinned"]
        test_emri.BACKEND = backend
        with lookup_table(table):
            setup = test_emri.setup()
        generator = setup.slow.wave_gen.waveform_gen
        model = mode_model(generator)
        part("templates", templates)
        part("harmonics", lambda: harmonics(model, pinned))
        results["pinned"] = modes = pinned or [results["harmonics"][i]["modes"] for i in range(len(SOURCES))]
        part("waveforms", lambda: waveforms(generator, modes))
        part("own_retrograde", lambda: own_retrograde(generator, modes))
        part("raw_amplitudes", lambda: raw_amplitudes(model, modes))
        part("errors", lambda: errors(model))
        part("speed", lambda: speed(model))
        part("selection", lambda: selection(model))
        part("knots", lambda: knots(model))
        if _few3.fits():
            with longest_step(0):       # as FEW 3 does it by itself
                part("own steps", lambda: dict(selection=selection(model), knots=knots(model), speed=speed(model),
                                               harmonics=harmonics(model, modes), orbits=orbits()))
    with open(path, "wb") as fh:
        pickle.dump(results, fh)
    print("wrote", path)
    if results["failed"]:
        sys.exit("failed: " + "; ".join(f"{name}: {error}" for name, error in results["failed"].items()))


def write_plain(path, pinned):
    """The orbits and waveforms of any FEW 2, called as its users do."""
    import few
    from few.trajectory.inspiral import EMRIInspiral
    from few.waveform import GenerateEMRIWaveform

    with open(pinned, "rb") as fh:
        pinned = pickle.load(fh)["pinned"]
    inspiral = EMRIInspiral(func="KerrEccEqFlux")
    generator = GenerateEMRIWaveform("FastKerrEccentricEquatorialFlux", frame="detector", force_backend="cpu",
                                     inspiral_kwargs=dict(err=1e-11), sum_kwargs=dict(pad_output=True))
    results = {"version": few.__version__, "orbits": {}, "waveforms": {}}
    for i, row in enumerate(SOURCES):
        a, x = (row[2], 1.0) if row[5] > 0 else (-row[2], 1.0)
        for name, (T, tolerance) in STRETCHES.items():
            out = inspiral(row[0], row[1], a, row[3], row[4], x, Phi_phi0=row[11], Phi_theta0=row[12],
                           Phi_r0=row[13], T=T / YEAR, dt=DT, err=tolerance)
            end = float(out[0][-1])
            t = TIMES * min(end, T) * (0.999 if end < T - 1.0 else 1.0 - 1e-12)
            states = inspiral.inspiral_generator.eval_integrator_spline(t)
            results["orbits"][f"{name}/{i}"] = dict(t=t, phases=states[:, 3:6], p_e=states[:, :2],
                                                    end=end, steps=len(out[0]) - 1)
        results["waveforms"][i] = np.asarray(generator(*row, T=SPAN / YEAR, dt=DT, mode_selection=pinned[i]))
    with open(path, "wb") as fh:
        pickle.dump(results, fh)
    print("wrote", path)


# ---- comparison

def overlap(a, b):
    """Normalised, with the same weight at every time; the sign shows a flip."""
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    return float(np.vdot(a, b).real / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real))


def weighted(covariance):
    """``(a, b) -> <a|b>`` with the noise of ``test_emri.py``."""
    inverse = np.moveaxis(np.linalg.inv(np.moveaxis(covariance, (0, 1), (-2, -1))), (-2, -1), (0, 1))
    return lambda a, b: float(np.einsum("iab,ijab,jab->", a, inverse, b))


def compare_orbits(old, new, title="## T2, orbits: old against new, largest difference"):
    print(f"\n{title}\n")
    print("| Stretch | Source | Steps | Phi_phi [rad] | Phi_r [rad] | p | e | end [s] | cycles of Phi_phi |")
    print("|---|---|---|---|---|---|---|---|---|")
    for key, a in old["orbits"].items():
        b = new["orbits"][key]
        name, i = key.split("/")
        # the plunges differ a little, and the times with them
        shift = (b["t"] - a["t"])[:, None] * np.gradient(a["phases"], a["t"], axis=0)
        phases = (a["phases"] + shift - b["phases"])[:, [0, 2]].T
        dp, de = np.abs(a["p_e"] - b["p_e"]).max(axis=0)
        print(f"| {name} | {i} | {a['steps']} / {b['steps']} | {np.abs(phases[0]).max():.2g} | "
              f"{np.abs(phases[1]).max():.2g} | {dp:.2g} | {de:.2g} | {b['end'] - a['end']:.2g} | "
              f"{abs(a['phases'][-1, 0] - a['phases'][0, 0]) / (2 * np.pi):.0f} |")


def compare_waveforms(old, new, title):
    print(f"\n## {title}")
    for i in range(len(SOURCES)):
        a, b = old["waveforms"][i], new["waveforms"][i]
        n = min(len(a), len(b))
        print(f"- source {i}: {len(a)} / {len(b)} samples, mismatch {1 - overlap(a, b):.2g}, ratio of sizes - 1 "
              f"{np.linalg.norm(b[:n]) / np.linalg.norm(a[:n]) - 1:.2g}, largest difference "
              f"{np.abs(a[:n] - b[:n]).max() / np.abs(a[:n]).max():.2g} of the largest value")


def compare_steps(old, new):
    """What the integrator's own steps do to the amplitudes and to the choice of the modes."""
    cases = {"old": old, "new": new, "new with its own steps": new["own steps"]}
    print("\n| Random sources | Lists of modes as the old ones | Most modes different | Lists as with equal "
          "intervals of time | Most modes different | Lists that change when p0 moves by 1e-13 |\n"
          "|---|---|---|---|---|---|")
    for name, few in cases.items():
        apart = [len(a[0] ^ b[0]) for (a, _), (b, _) in zip(old["selection"], few["selection"])]
        even = [len(lists[0] ^ list_) for lists, list_ in few["selection"]]
        print(f"| {name} | {apart.count(0)} of {len(apart)} | {max(apart)} | {even.count(0)} | {max(even)} | "
              f"{sum(len(set(lists)) > 1 for lists, _ in few['selection'])} |")
    apart = [len(a ^ b) for (_, a), (_, b) in zip(old["selection"], new["selection"])]
    print(f"\nWith equal intervals of time, old and new have the same list for {apart.count(0)} of {len(apart)}.")
    print("\n## The amplitudes between the steps, and the modes")
    print("| Length | Random sources | Steps, median | Squared error over power, median | Largest | "
          "Largest share in the power of modes that only one of them has |\n|---|---|---|---|---|---|")
    for length in old["knots"]:
        for name, few in cases.items():
            error, steps, shares = zip(*few["knots"][length])
            apart = [sum(share for x, y in ((a, b), (b, a)) for mode, share in x.items() if mode not in y)
                     for a, b in zip((row[2] for row in old["knots"][length]), shares)]
            print(f"| {length} | {name} | {np.median(steps):.0f} | {np.median(error):.2g} | {max(error):.2g} | "
                  f"{max(apart):.2g} |")
    compare_orbits(old, new["own steps"], "The three sources with FEW 3's own steps:")
    for i in range(len(SOURCES)):
        print(f"- source {i}: the spline through {new['own steps']['harmonics'][i]['steps']} steps is off by "
              f"{spline_error(new['own steps']['harmonics'][i]):.2g} of the largest value of a mode")


def spline_error(few):
    size = np.abs(few["amplitudes"]).max(axis=0)
    return (np.abs(few["splined"] - few["amplitudes"]) / size).max()


def heading(old, new):
    return "FastEMRIWaveforms " + " against ".join(
        f"{few['version']} on {few.get('backend', 'cpu')} ({name})" for name, few in (("old", old), ("new", new)))


def verdicts(old, new):
    """``(test, what, value, limit, ok)`` for each of T1 to T10."""
    three = range(len(SOURCES))
    product = weighted(old["templates"]["covariance"]) if "templates" in old else None

    def each(call):
        return np.max([call(i) for i in three])     # nan if one is

    def phases(i):
        a, b = (few["orbits"][f"2yr/{i}"] for few in (old, new))
        shift = (b["t"] - a["t"])[:, None] * np.gradient(a["phases"], a["t"], axis=0)
        return np.abs(a["phases"] + shift - b["phases"])[:, [0, 2]].max()

    def amplitudes(i):
        a, b = (few["harmonics"][i]["amplitudes"] for few in (old, new))
        n = min(len(a), len(b))
        return (np.abs(a[:n] - b[:n]) / np.abs(a[:n]).max(axis=0)).max()

    def raw():
        a = old["harmonics"][0]["amplitudes"][0]
        return (np.abs(new["raw_amplitudes"] + a) / np.abs(a)).max()

    def angle():
        psi, _, psi3, *_ = new["angles"].T
        return np.abs(np.sin(psi - psi3)).max()

    def mismatch(a, b):
        return 1 - product(a, b) / np.sqrt(product(a, a) * product(b, b))

    def between(kind):
        return lambda: each(lambda i: mismatch(old["templates"][kind][i], new["templates"][kind][i]))

    def loglike(i):
        change = old["templates"]["fast"][i] - new["templates"]["fast"][i]
        return 0.5 * product(change, change)

    def not_typed():
        good = "a good row"
        return sum(kind != ("accepted" if name == good else "refused") for name, (kind, _) in new["errors"].items())

    def shares():
        rows = zip(old["knots"]["data"], new["knots"]["data"])
        return np.max([sum(share for x, y in ((a, b), (b, a)) for mode, share in x.items() if mode not in y)
                       for (_, _, a), (_, _, b) in rows])

    tests = [
        ("T1", "dense output against the evaluation of FEW, new [rad]", 1e-10,
         lambda: np.max([o["dense"] for o in new["orbits"].values()])),
        ("T2", "orbital phases over 2 years [rad]", 1e-5, lambda: each(phases)),
        ("T3", "amplitudes of the modes, relative", 1e-6, lambda: each(amplitudes)),
        ("T3", "raw amplitudes of FEW 3 plus the old ones, relative", 1e-6, raw),
        ("T4", "spherical harmonics", 1e-12, lambda: each(
            lambda i: np.abs(old["harmonics"][i]["ylms"] - new["harmonics"][i]["ylms"]).max())),
        ("T5", "polarisation angle modulo pi [rad]", 1e-12, angle),
        ("T6", "slow waveform, mismatch in time", 1e-6, lambda: each(
            lambda i: 1 - overlap(old["waveforms"][i], new["waveforms"][i]))),
        ("T6", "slow waveform, mismatch on the wavelet grid", 1e-6, between("slow")),
        ("T7", "direct template, mismatch", 1e-5, between("fast")),
        ("T7", "direct template, change of the log-likelihood at the injection", 0.1, lambda: each(loglike)),
        ("T7", "direct template against the slow waveform, old, mismatch", 1e-4, lambda: each(
            lambda i: mismatch(old["templates"]["slow"][i], old["templates"]["fast"][i]))),
        ("T7", "direct template against the slow waveform, new, mismatch", 1e-4, lambda: each(
            lambda i: mismatch(new["templates"]["slow"][i], new["templates"]["fast"][i]))),
        ("T7", "files of the two in which the compiled kernel did not make the direct template", 0,
         lambda: sum(not few["templates"]["kernel"] for few in (old, new))),
        ("T8", "points of 20000 where the domain masks differ", 0, lambda: sum(
            int((old["domain"]["masks"][x] != new["domain"]["masks"][x]).sum()) for x in (1.0, -1.0))),
        ("T9", "sources outside the domain without the typed error, or a good one after them that fails, new", 0,
         not_typed),
        ("T10", "sources of the three with another list of modes at 1e-3", 0, lambda: sum(
            old["harmonics"][i]["selected"][1e-3] != new["harmonics"][i]["selected"][1e-3] for i in three)),
        ("T10", "random sources with another list, from equal intervals of time", 0, lambda: sum(
            a != b for (_, a), (_, b) in zip(old["selection"], new["selection"]))),
        ("T10", "share in the power of modes that only one list has", 2e-3, shares),
    ]
    for name, what, limit, call in tests:
        try:
            value = call()
            yield name, what, f"{value:.3g}", f"{limit:g}", bool(value <= limit)    # nan is not ok
        except Exception as error:      # noqa: BLE001 - a part that failed when the file was written
            if new.get("angles", 0) is None and name in ("T3", "T5") and ("raw" in what or name == "T5"):
                continue                # FEW 2 has neither
            yield name, what, f"not measured, {error!r}", f"{limit:g}", False


def print_verdicts(rows):
    """One line per row of :func:`verdicts`. Returns whether all of them are ok."""
    good = True
    for name, what, value, limit, ok in rows:
        print(f"{name:4s} {'ok    ' if ok else 'NOT OK'} {what}: {value} (limit {limit})")
        good &= ok
    return good


def compare(old, new):
    print(f"# {heading(old, new)}")
    if "domain" not in old or "domain" not in new:
        compare_orbits(old, new)
        if "waveforms" in old and "waveforms" in new:
            compare_waveforms(old, new, "Waveforms of the same modes, in the frame of the detector")
        return
    print("\n## T1, dense output against the evaluation of FEW [rad]")
    for name, few in (("old", old), ("new", new)):
        print(f"- {name}: {max(o['dense'] for o in few['orbits'].values()):.2g}")
    compare_orbits(old, new)
    if new["angles"] is not None:
        psi, theta, psi3, theta3, deprecated = new["angles"].T
        print("\n## T5, angles of FEW 3 against the formulas of FEW 2")
        print(f"- polarisation angle modulo pi: {np.abs(np.sin(psi - psi3)).max():.2g}; shifted by pi in "
              f"{int((np.cos(psi - psi3) < 0).sum())} of {len(psi)} directions")
        print(f"- the deprecated polarisation_angle: {np.abs(np.angle(np.exp(1j * (psi - deprecated)))).max():.2g}")
        print(f"- polar viewing angle: {np.abs(theta - theta3).max():.2g}")
    print("\n## T8, domain")
    a, b = old["domain"], new["domain"]
    for x in (1.0, -1.0):
        differ = np.flatnonzero(a["masks"][x] != b["masks"][x])
        print(f"- x = {x:+.0f}: masks differ in {len(differ)} of {len(a['points'])} points"
              + "".join(f"; (a, p0, e0) = {np.round(a['points'][j], 5).tolist()}" for j in differ[:5]))
        for name, few in (("old", a), ("new", b)):
            mask, ok = few["masks"][x][:len(few["accepted"][x])], few["accepted"][x]
            print(f"  - {name}: of {len(ok)} points, {int((mask & ~ok).sum())} are in the mask and refused by FEW, "
                  f"{int((~mask & ok).sum())} are not in the mask and accepted")
            worst = np.flatnonzero(mask != ok)[:4]
            for j in worst:
                print(f"    - {np.round(few['points'][j], 5).tolist()} mask {bool(mask[j])}, FEW {bool(ok[j])}")
    if "templates" not in old or "templates" not in new:
        return
    print("\n## T3, amplitudes of the same modes")
    for i in range(len(SOURCES)):
        a, b = old["harmonics"][i], new["harmonics"][i]
        n = min(len(a["amplitudes"]), len(b["amplitudes"]))
        exact, exact3 = a["amplitudes"][:n], b["amplitudes"][:n]
        size = np.abs(exact).max(axis=0)
        print(f"- source {i}, {len(a['modes'])} modes at the same times: {(np.abs(exact3 - exact) / size).max():.2g} of "
              f"the largest value of the mode; the spline through the steps against that: old {spline_error(a):.2g} "
              f"({a['steps']} steps), new {spline_error(b):.2g} ({b['steps']} steps)")
    raw, a = new["raw_amplitudes"], old["harmonics"][0]["amplitudes"][0]
    print(f"- raw amplitudes of FEW 3 plus the old ones, at the start of source 0: {(np.abs(raw + a) / np.abs(a)).max():.2g}")
    print("\n## T4, spherical harmonics of the same modes, +m and -m")
    for i in range(len(SOURCES)):
        a, b = old["harmonics"][i]["ylms"], new["harmonics"][i]["ylms"]
        print(f"- source {i} ({'retrograde' if SOURCES[i, 5] < 0 else 'prograde'}): {np.abs(a - b).max():.2g}")
    compare_waveforms(old, new, "T6, full waveform of the same modes, in the frame of the detector")
    same, mirrored = (1 - overlap(old["waveforms"][2], h) for h in new["own_retrograde"])
    print(f"- source 2 in FEW 3's own form, x = -1: mismatch with the old one {same:.2g}, and with the initial "
          f"azimuth and the labels of the modes mirrored {mirrored:.2g}")
    print("\n## T6 and T7, on the wavelet grid with the noise of the 9-month run")
    print("| Source | Compared | Mismatch | (h\\|h) ratio - 1 | log-likelihood of new with old as the data | SNR |")
    print("|---|---|---|---|---|---|")
    product = weighted(old["templates"]["covariance"])
    for i in range(len(SOURCES)):
        o, n = old["templates"], new["templates"]
        for name, a, b in (("slow, old and new", o["slow"][i], n["slow"][i]), ("direct, old and new", o["fast"][i], n["fast"][i]),
                           ("old, direct and slow", o["slow"][i], o["fast"][i]), ("new, direct and slow", n["slow"][i], n["fast"][i])):
            aa, bb, ab = product(a, a), product(b, b), product(a, b)
            print(f"| {i} | {name} | {1 - ab / np.sqrt(aa * bb):.2g} | {bb / aa - 1:.2g} | "
                  f"{-0.5 * (aa + bb - 2 * ab):.2g} | {np.sqrt(aa):.1f} |")
    print("\n## T9, sources outside the domain")
    for name in new["errors"]:
        print(f"- {name.replace('_', ' ')}: old {old['errors'][name]}, new {new['errors'][name]}")
    print("\n## T10, modes that are selected")
    for i in range(len(SOURCES)):
        for eps in THRESHOLDS:
            a, b = (set(few["harmonics"][i]["selected"][eps]) for few in (old, new))
            print(f"- source {i}, threshold {eps:g}: {len(a)} / {len(b)} modes"
                  + ("" if a == b else f"; only old {sorted(a - b)}, only new {sorted(b - a)}"))
    compare_steps(old, new)
    print("\n## Time on this computer [ms]")
    print("| What | Old | New | New with its own steps |\n|---|---|---|---|")
    for name in old["speed"]:
        print(f"| {name} | " + " | ".join(f"{1e3 * few['speed'][name]:.3g}" for few in (old, new, new["own steps"])) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", metavar="FILE")
    parser.add_argument("--plain", metavar="FILE")
    parser.add_argument("--pinned", metavar="FILE", help="take the lists of modes from this file of FEW 2")
    parser.add_argument("--table", metavar="FILE", help="lookup table, built there when it is missing")
    parser.add_argument("--quick", action="store_true", help="only what needs no amplitudes")
    parser.add_argument("--small", action="store_true", help="few sources and short times, to try the tool")
    parser.add_argument("--start", action="store_true", help="print the time to the first orbit")
    parser.add_argument("--backend", default="cpu", help="where the waveforms are made, for example cuda12x")
    parser.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"))
    parser.add_argument("--verdict", nargs=2, metavar=("OLD", "NEW"), help="one line for each test")
    options = parser.parse_args()
    if options.small:
        SIZES.update(selection=4, knots=2, domain=100, seconds=0.1, repeats=1)
    with contextlib.suppress(BrokenPipeError):
        if options.write:
            write(options.write, options.pinned, options.table, options.quick, options.backend)
        if options.start:
            print(f"- first orbit after {first_orbit():.1f} s")
        if options.plain:
            write_plain(options.plain, options.pinned)
        if options.compare:
            compare(*(pickle.load(open(path, "rb")) for path in options.compare))
        if options.verdict:
            old, new = (pickle.load(open(path, "rb")) for path in options.verdict)
            print(heading(old, new))
            print_verdicts(verdicts(old, new))
