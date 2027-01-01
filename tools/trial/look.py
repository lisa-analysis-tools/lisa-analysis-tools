"""look.py: the prior and the likelihood engine of the small fit, pickled for evidence.py; only the loudest binary in the data."""
import sys, pickle, tempfile, types, numpy as np
sys.argv = ["run.py", "--out", "x.npz", "--moves", "in_model", "--rows", "1", "--only", str(sys.argv[2]) if len(sys.argv) > 2 else "2", "--steps", "0", "--start", "truth", "--days", sys.argv[1]]
src = open(__file__.replace("look.py", "run.py")).read().split("rows, lnl, per_rung")[0]
exec(compile(src, "run.py", "exec"))
def setup():
    """Returns (engine with fill and likelihood, transform, prior, data slab, invC slab, first layer, truth, seconds of data)."""
    for model, state in fit.sample(store=False):
        break
    info = fit.source_info["gb"]
    comp = info.gb_wdm_comp
    acs = model.analysis_container_arr
    return fit, info, comp, acs, state, model
if __name__ == "__main__":
    fit, info, comp, acs, state, model = setup()
    look = comp.chunked._lookup if hasattr(comp, "chunked") else comp._lookup
    print("engine", type(comp), type(look), "lookup_fill", getattr(comp.chunked, "lookup_fill", None))
    print("T", fit.general_info.domain_settings.Tobs, "Nt", look.Nt_active, "Nf", look.Nf_active, "first layer", look.ind_min_f, "layer", look.layer_df)
    data, invC = np.array(acs.linear_data_arr[0]), np.array(acs.linear_psd_arr[0])
    print("data", data.size, "invC", invC.size, "walkers", acs.__dict__.keys())
    pr = None
    for p in info.priors.items() if isinstance(info.priors, dict) else []:
        print(p[0], type(p[1]))
        pr = p[1]
    for cols, dist in pr.priors:
        print(cols, type(dist).__name__, {k: v for k, v in vars(dist).items() if np.isscalar(v)})
    x = np.asarray(pr.rvs(size=200000))
    lp = np.asarray(pr.logpdf(x))
    print("rvs", x.shape, "min", x.min(0).round(4), "max", x.max(0).round(4), "finite", np.isfinite(lp).mean())
    for cols, dist in pr.priors:
        c = list(np.atleast_1d(cols)); q = np.asarray(dist.logpdf(x[:, c] if len(c) > 1 else x[:, c[0]])).ravel()
        v = np.exp(-q); print(cols, "volume of the support from 1/p:", v.mean(), "+-", v.std() / len(v) ** .5, "box", np.prod(x[:, c].max(0) - x[:, c].min(0)))
    f = np.histogram(x[:, 1], bins=12)[0]; print("f0 histogram", f)
    # SNR of prior draws
    tr = info.transform if hasattr(info, "transform") else None
    print([k for k in dir(info) if "trans" in k])
