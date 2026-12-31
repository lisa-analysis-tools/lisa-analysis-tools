"""Synthetic data without noise minus the template at the injected parameters, one kind of source at a time."""
import sys, os, copy, resource, time
import numpy as np
from lisatools.utils.utility import asnumpy


def build(branch, nf, nt, dt, crop, **general):
    from lisatools.globalfit.stock import erebor
    fit = erebor.all_sources(data_mode="synthetic", mojito_data_path="/nonexistent/")
    for name in list(fit._branch_names):
        if name != branch:
            fit.remove_branch(name)
    g = fit.general
    g.nf, g.nt, g.dt, g.use_gpu, g.nwalkers, g.add_instrument_noise = nf, nt, dt, False, 4, False
    g.edge_crop_wavelets = crop
    for k, v in general.items():
        setattr(g, k, v)
    return fit, fit.build()


def templates(branch, fit, curr):
    """[(name, row, template)] on the grid of the fit."""
    gi, info = curr.general_info, curr.source_info[branch]
    if branch in ("gb", "vgb"):
        from lisatools.domains import WDMSignal
        from lisatools.globalfit.stock.erebor.gb import build_gb_wdm_comp
        from lisatools.globalfit.stock.erebor.injections import GB_INJECTION_PARAMS
        if branch == "gb":
            rows = np.atleast_2d(np.asarray(GB_INJECTION_PARAMS, float))
        else:
            from lisatools.globalfit.stock.erebor.variants.all_sources import load_vgb_table, vgb_physical_rows
            rows = vgb_physical_rows(load_vgb_table("/nonexistent/", fit.vgb.table)[0])
        for like in os.environ.get("LIKES", "chunked,lookup").split(","):
            info.likelihood = like
            comp = build_gb_wdm_comp(info, gi, branch=branch)
            d = gi.domain_settings
            buf = np.zeros((3, d.Nf_active, d.Nt_active))
            comp.fill_global_wdm(rows.copy(), buf)
            yield like, rows, buf
    else:
        from lisatools.globalfit.stock.erebor.source_runtime import find_source_cfg
        cfg = find_source_cfg(curr)
        print("RESULT   scoring", {k: v for k, v in cfg.items() if k.endswith("_likelihood")}, flush=True)
        rows = np.atleast_2d(np.asarray(info.injection, float))
        one = lambda row, i: np.asarray(asnumpy(info.signal_gen(*row, leaf_inds=np.array(i)).arr))
        yield "the template of the residual", rows, sum(one(r, i) for i, r in enumerate(rows))
        shifted = rows.copy()
        shifted[:, 0] *= 1.0 + 1e-6
        yield "control: first parameter 1e-6 larger", rows, sum(one(r, i) for i, r in enumerate(shifted))
        if branch == "mbh":
            yield "the template of the scoring move", rows, windowed(rows, info, gi, cfg)


def windowed(rows, info, gi, cfg):
    from lisatools.globalfit.moves.mbhbatchedmove import mbh_window_layers
    from lisatools.globalfit.stock.erebor.source_runtime import get_mbh_windowed_gen
    adapter, d = get_mbh_windowed_gen(gi, cfg), gi.domain_settings
    total = np.zeros((3, d.Nf_active, d.Nt_active))
    for i, row in enumerate(rows):
        p = np.array(info.transform.both_transforms(row, leaf_inds=np.array(i)), float)
        geom = mbh_window_layers(d, cfg["mbh_waveform_t0"] + p[-1], cfg["mbh_window_before"], cfg["mbh_window_after"],
                                 cfg["mbh_window_pad"], 86400.0, t0_abs=adapter.t0_abs)
        print("RESULT   window", geom, flush=True)
        adapter.set_window(geom["n_start"], geom["Nt_keep"], geom["n_pad_lo"], geom["n_pad_hi"])
        p[-1] -= adapter.t_plunge_snap
        out = np.asarray(asnumpy(adapter(*p).arr))
        j = geom["n_start"] - int(d.ind_min_t)
        total[:, :, j:j + out.shape[-1]] += out
    return total


def compare(d, h, settings, sens):
    from lisatools.diagnostic import inner_product
    from lisatools.domains import WDMSignal
    S = lambda a: WDMSignal(np.ascontiguousarray(a), settings)
    ip = lambda a, b: float(np.real(inner_product(S(a), S(b), psd=sens)))
    r = d - h
    dd, hh, dh, rr = ip(d, d), ip(h, h), ip(d, h), ip(r, r)
    return dict(snr=dd ** .5, fraction=rr / dd, lnL=-rr / 2, mismatch=1 - dh / (dd * hh) ** .5, amplitude=(hh / dd) ** .5 - 1)


if __name__ == "__main__":
    from lisatools.sensitivity import CompositeSensitivityBackend
    branch, nf, nt, dt, crop = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    t0 = time.time()
    fit, curr = build(branch, nf, nt, dt, crop)
    gi = curr.general_info
    data = gi.input_data_residual_array
    arr = np.asarray(asnumpy(getattr(data, "arr", data[:])))
    s = gi.domain_settings
    sens = CompositeSensitivityBackend(s, force_backend="cpu")("fixed", [15e-12, 3e-15], galfor_params=None)
    print("RESULT", branch, "grid", nf, nt, dt, "days", nf * nt * dt / 86400, "crop", crop, "data", arr.shape, type(data).__name__, flush=True)
    for name, rows, h in templates(branch, fit, curr):
        c = compare(arr, h, s, sens)
        print("RESULT", branch, name, "sources", len(rows), " ".join(f"{k}={v:.4g}" for k, v in c.items()), flush=True)
        r2, d2 = ((arr - h) ** 2).sum((0, 1)), (arr ** 2).sum((0, 1))
        n = len(r2)
        print("RESULT   share of the difference in the first/last 10 time layers", (r2[:10].sum() + r2[-10:].sum()) / r2.sum(), flush=True)
    print("RESULT time", round(time.time() - t0), "s, memory", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 2 ** 20)
