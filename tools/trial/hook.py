"""Notes for every source of a heterodyned block what the heterodyne and the exact likelihood say at the first and the last position,
also with other engines built on the same residual. Import it before the fit is built; the lines go to $HOOK_OUT."""
import contextlib, copy, json, os, sys
import numpy as np
import lisatools.globalfit.stock.erebor.gb as gbmod
from lisatools.globalfit.moves import gbbands

OUT = open(os.environ["HOOK_OUT"], "w")
ALL = os.environ.get("HOOK_ALL_TEMPS", "0") == "1"
made, variants = {}, {}
build = gbmod.build_sighet_engine


def build_and_keep(info, comp, *, branch):
    if branch == "gb":
        made["gb"] = (info, comp)
    return build(info, comp, branch=branch)


gbmod.build_sighet_engine = build_and_keep
for name in ("gb_no_fg", "all_sources"):
    m = __import__(f"lisatools.globalfit.stock.erebor.variants.{name}", fromlist=["x"])
    if hasattr(m, "build_sighet_engine"):
        m.build_sighet_engine = build_and_keep

#: one change at a time: fields of fit.gb, and environment
CHANGES = {
    "nt_x2": dict(sighet_nt_layer="x2"), "nt_x4": dict(sighet_nt_layer="x4"), "nt_half": dict(sighet_nt_layer="x0.5"),
    "nodes128": dict(sighet_v3_nodes=128), "knots256": dict(sighet_v4_knots=256), "band32": dict(sighet_v4_band=32),
    "fd2048": dict(sighet_n_sparse_fd=2048), "ncp512": dict(sighet_n_cp=512), "mhalf3": dict(M=3),
    "ref_fd": dict(E={"SIGHET_REF_BUILD": "fd", "SIGHET_ANCHOR_ENGINE": "chunked"}),
    "tukey": dict(sighet_tukey_alpha=0.001),
}


@contextlib.contextmanager
def env(change):
    old = {k: os.environ.get(k) for k in change}
    os.environ.update(change)
    try:
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def variant(name, main):
    if name in variants:
        return variants[name]
    info, comp = made["gb"]
    change = dict(CHANGES[name]); E = change.pop("E", {}); M = change.pop("M", None)
    info = copy.copy(info)
    Nt = int(comp.wdm_settings.Nt)
    for k, v in change.items():
        if k == "sighet_nt_layer":
            v = max(8, min(Nt, int(round(float(v[1:]) * int(main._g["nt_layer"])))))
        object.__setattr__(info, k, v)
    try:
        with env(E):
            if M is None:
                eng = build(info, comp, branch="gb")
            else:
                from gbgpu.gbsignalhetcomputations import GBSignalHetComputations
                eng = GBSignalHetComputations.for_band_engine(comp, m_active_half_width=M, **gbmod.sighet_engine_kwargs(info))
    except Exception as exc:
        print("HOOK variant", name, "cannot be built:", repr(exc)[:300], flush=True); eng = None
    variants[name] = (eng, E)
    return variants[name]


clear = gbbands.SubBandBuffer.clear_in_model_likelihood


def values(buf, rows, L):
    """ln L, <d|h>, <h|h> of these rows with what is active."""
    v = buf.get_add_ll(rows, L["slots"], L["slots"], L["N_vals"], leaf_inds=L["l_i"])
    return np.array(v, float), np.array(buf.d_h_out.real, float), np.array(buf.h_h_out.real, float)


def hooked(self):
    L = sys._getframe(1).f_locals
    if sys._getframe(1).f_code.co_name != "_run_in_model_repeats" or "_ll_het_final" not in L or L["self"]._per_leaf_fill:
        return clear(self)
    move, curr, ref = L["self"], L["curr"].copy(), L["ref_track"]
    cold = np.asarray(L["beta"]) > 0.999
    if not (cold.any() or ALL):
        return clear(self)
    start = L["band_sorter"].coords[L["ids"]].copy()
    h0, h1 = values(self, start, L)[0], values(self, curr, L)[0]
    clear(self)
    (e0, d0, s0), (e1, d1, s1) = values(self, start, L), values(self, curr, L)
    other = {}
    eng = self._likelihood_engine._engine if hasattr(self._likelihood_engine, "_engine") else self._likelihood_engine
    main = eng.gb_comps
    names = [x for x in os.environ.get("HOOK_VARIANTS", "").split(",") if x]
    for name in ["same", "ref_end", *names]:
        comp, E = (main, {}) if name in ("same", "ref_end") else variant(name, main)
        if comp is None:
            continue
        eng.gb_comps = comp
        try:
            with env(E):
                self.setup_in_model_likelihood(curr if name == "ref_end" else ref, L["slots"], L["N_vals"], leaf_inds=L["l_i"])
                other[name] = (values(self, start, L)[0], values(self, curr, L)[0])
        except Exception as exc:
            print("HOOK", name, repr(exc)[:300], flush=True); variants[name] = (None, {})
        finally:
            clear(self); eng.gb_comps = main
    phys = [np.asarray(move.transform_fn.both_transforms(x, xp=np)) for x in (start, curr, ref)]
    lims = [np.asarray(x)[np.asarray(L["slots"])] for x in self.frequency_lims]
    for i in range(len(h0)):
        if not (cold[i] or ALL):
            continue
        OUT.write(json.dumps(dict(move=move.name, stage=str(getattr(move, "gf_stage_name", "")), t=int(L["t_i"][i]), w=int(L["w_i"][i]), b=int(L["b_i"][i]),
                                  pm=bool(move.phase_maximize), nrep=int(L.get("_n_done", -1)), beta=float(L["beta"][i]), tracked=float(L["_ll_het_final"][i]),
                                  het=[h0[i], h1[i]], exact=[e0[i], e1[i]], dh=[d0[i], d1[i]], hh=[s0[i], s1[i]],
                                  other={k: [float(a[i]), float(b[i])] for k, (a, b) in other.items()},
                                  start=phys[0][i].tolist(), end=phys[1][i].tolist(), ref=phys[2][i].tolist(),
                                  lims=[float(lims[0][i]), float(lims[1][i])], nt=int(main._g["nt_layer"]))) + "\n")
    OUT.flush()


gbbands.SubBandBuffer.clear_in_model_likelihood = hooked
