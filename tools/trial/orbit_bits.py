"""Everything that reads the orbit tables, at times inside of them, for one state of the code.

    python orbit_bits.py run OUT.npz
    python orbit_bits.py compare OLD NEW ...    (.npz files: every array bit by bit)
"""
import sys

import numpy as np


def run(out):
    from gbgpu.gbcomps import GBWDMComputations
    from lisatools.detector import EqualArmlengthOrbits, ESAOrbits
    from lisatools.domains import WDMSettings
    from lisatools.response.directresponse import pyResponseTDI
    from lisatools.response.tdionfly import TDTDIonTheFly

    rng, kept = np.random.default_rng(1), {}
    tables = dict(equal=EqualArmlengthOrbits(force_backend="cpu"),                    # the default table, 50 s
                  esa=ESAOrbits(force_backend="cpu", linear_interp_setup=False, dt=600.0))
    for name, orbits in tables.items():
        rows = np.asarray(orbits.t)
        last = rows[-2]                                       # old: the last row of ESAOrbits lies off the grid
        kept[f"{name} times"] = rows[:-1]
        for table in ("x", "ltt", "n"):
            kept[f"{name} {table}"] = np.asarray(getattr(orbits, table))[:-1]
        t = np.sort(np.concatenate([[0.0, last], rng.uniform(0.0, last, 200_000), rows[rng.integers(0, rows.size - 1, 50_000)]]))
        for sc in (1, 2, 3):
            kept[f"{name} position {sc}"] = np.asarray(orbits.get_pos(t, sc))
        for link in (12, 23, 31, 13, 32, 21):
            kept[f"{name} light travel time {link}"] = np.asarray(orbits.get_light_travel_times(t, link))
            kept[f"{name} unit vector {link}"] = np.asarray(orbits.get_normal_unit_vec(t, link))

        # the channels sample by sample. The old code went on for one step before the first row: right from ``right`` on
        right = max(0.0, 67.0 - orbits.dt)
        t_in = np.arange(-3600.0, last, 3600.0)
        t = np.concatenate([np.linspace(right, 4000.0, 2000), np.sort(rng.uniform(right, t_in[-1], 20_000))])
        for tdi in ("1st generation", "2nd generation"):
            wave = TDTDIonTheFly(t, np.ones((1, t_in.size)), 2 * np.pi * 1e-4 * t_in[None], 1.0, 1, t_input=t_in, orbits=orbits,
                                 tdi_config=tdi, force_backend="cpu")
            made = wave(0.7, 1.9, 4.0, -0.8, return_spline=False)
            for k in ("tdi_amp", "tdi_phase", "phase_ref"):
                kept[f"{name} on the fly {tdi} {k}"] = np.asarray(getattr(made, k))

        # the response in the time domain: first link at the start, then far inside, then up to the last row
        n, dt = 20_000, 10.0
        h = np.exp(-2j * np.pi * 3e-3 * dt * np.arange(n))
        for t0 in (-7800.0, 1.0e7, last - n * dt):
            response = pyResponseTDI(1 / dt, n, orbits=orbits, order=25, tdi="2nd generation", tdi_chan="XYZ", force_backend="cpu")
            response.get_projections(h, 4.0, -0.8, t0=t0, t_buffer=10_000.0)
            kept[f"{name} links from {t0}"] = np.asarray(response.y_gw_flat).copy()
            kept[f"{name} time-domain TDI from {t0}"] = np.stack([np.asarray(c) for c in response.get_tdi_delays()])

        # the chunked kernels, with the orbits from the tables and from splines, which were right from the first row on
        for nodes, starts in ((0, (right, 100.0, 2.0e7)), (32, (0.0, 30.0, 100.0, 2.0e7))):
            for t0 in starts:
                settings = WDMSettings(64, 512, 15.0, t0=t0, force_backend="cpu")
                comp = GBWDMComputations(settings, t_ref=t0, Nt_sub=128, n_pad=8, N_sparse=256, N_cp_orbit=nodes, tukey_alpha=0.0, orbits=orbits,
                                         tdi_config="2nd generation", force_backend="cpu")
                comp.convert_to_ra_dec = False
                shape = (3, int(settings.ind_max_f) + 1 - int(settings.ind_min_f), 512)
                holder = type("Data", (list,), {})([0])
                holder.linear_data_arr = [np.random.default_rng(5).normal(size=shape).ravel()]
                holder.linear_psd_arr = [(np.eye(3)[:, :, None, None] * np.ones(shape[1:])).ravel()]
                p = np.array([[1.0, 8e-3, 0.0, 0.0, 1.2, 0.7, 0.4, 2.0, 0.5], [2.0, 5e-3, 1e-15, 0.0, 0.2, 1.7, 0.1, 5.0, -0.5]])
                comp.get_ll_wdm(p, holder)
                kept[f"{name} chunks from {t0}, {nodes} nodes"] = np.stack([comp.d_h_out, comp.h_h_out])
    np.savez(out, **kept)
    print(f"{out}: {len(kept)} arrays, {sum(a.size for a in kept.values())} numbers")


def compare(files):
    bad = 0
    for old, new in zip(files[::2], files[1::2]):
        a, b = np.load(old), np.load(new)
        names = sorted(set(a.files) | set(b.files))
        for k in names:
            if k not in a.files or k not in b.files:
                bad += 1; print(f"MISSING in one of the two: {k}"); continue
            x, y = a[k], b[k]
            if x.shape != y.shape or not np.array_equal(x, y, equal_nan=True):
                bad += 1
                d = np.nanmax(np.abs(x - y)) if x.shape == y.shape else "shape"
                where = np.argwhere(x != y)[:3].tolist() if x.shape == y.shape else ""
                print(f"DIFFERENT: {k}: {d} of {np.nanmax(np.abs(x))}, {np.sum(x != y)} of {x.size} numbers, first at {where}")
            elif not np.any(x):
                print(f"equal but ZERO: {k}")
        print(f"{old} and {new}: {len(names)} arrays compared")
    print("all equal bit by bit" if not bad else f"{bad} arrays differ")
    sys.exit(bool(bad))


if __name__ == "__main__":
    run(sys.argv[2]) if sys.argv[1] == "run" else compare(sys.argv[2:])
