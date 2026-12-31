"""A small store with every type of branch, written by the classes that a run writes with."""

import warnings
from types import SimpleNamespace

import h5py
import numpy as np

from lisatools.detector import EqualArmlengthOrbits
from lisatools.domains import WDMSettings
from lisatools.globalfit.hdfbackend import (
    EMRIHDFBackend,
    GBHDFBackend,
    GFHDFBackend,
    MBHHDFBackend,
    ModuleSubBackend,
    SOBBHHDFBackend,
)
from lisatools.globalfit.run_record import write_run
from lisatools.globalfit.state import (
    EMRIState,
    GBState,
    GFState,
    MBHState,
    ModuleSubState,
    SOBBHState,
)
from lisatools.globalfit.stock.erebor.noise import (
    make_galfor_log_transform_container,
    make_psd_log_transform_container,
)
from lisatools.globalfit.stock.erebor.transforms import (
    make_emri_transform_container,
    make_gb_transform_container,
    make_mbh_transform_container,
    make_sobbh_transform_container,
)

NWALKERS, NTEMPS, NBANDS = 3, 2, 4
VGB_BASIS = ["dist", "phi0", "cos_iota", "psi", "Mc", "fdot_astro_ratio"]

#: The box that the parameters are drawn from: ``{branch: [(low, high), ...]}``.
RANGES = {
    "gb": [(1, 9), (2, 8), (0.2, 0.9), (0, 6), (-1, 1), (0, 3), (0, 6), (-1, 1), (-2, 2)],
    "vgb": [(1, 9), (0, 6), (-1, 1), (0, 3), (0.2, 0.9), (-2, 2)],
    "mbh": [(13, 15), (1, 4), (-0.9, 0.9), (-0.9, 0.9), (1, 30), (0, 6), (-1, 1), (0, 3), (0, 6),
            (-1, 1), (1e5, 9e5)],
    "emri": [(13, 14), (5, 50), (0.1, 0.9), (8, 12), (0.1, 0.4), (1, 5), (-1, 1), (0, 6), (-1, 1),
             (0, 6), (0, 6), (0, 6)],
    "sobbh": [(3, 4), (2, 3), (-0.9, 0.9), (-0.9, 0.9), (0.1, 0.5), (-1, 1), (0.01, 0.02), (0, 6),
              (-1, 1), (0, 3), (0, 6)],
    "psd": [(-25.2, -24.8), (-33.6, -33.2)],
    "galfor": [(-44, -43), (-2.8, -2.6), (1, 2), (-3.1, -2.9), (-3.6, -3.4)],
    "line": [(-23, -21), (2.9, 3.1)],
}
NLEAVES = {"gb": 5, "vgb": 2, "mbh": 2, "emri": 2, "sobbh": 2, "psd": 1, "galfor": 1, "line": 2}
SUB = {"gb": (GBHDFBackend, GBState), "vgb": (GBHDFBackend, GBState),
       "mbh": (MBHHDFBackend, MBHState), "emri": (EMRIHDFBackend, EMRIState),
       "sobbh": (SOBBHHDFBackend, SOBBHState), "psd": (ModuleSubBackend, ModuleSubState),
       "galfor": (ModuleSubBackend, ModuleSubState), "line": (None, None)}
NAMES = list(RANGES)

#: As a run passes them on; ``vgb`` and ``galfor`` have numbered parameters.
KEY_ORDER = {
    "gb": ["dist", "f0", "Mc", "phi0", "cos_iota", "psi", "alpha", "sin_delta",
           "fdot_astro_ratio"],
    "vgb": list(range(6)), "galfor": list(range(5)),
    "mbh": ["logM", "Q", "s1z", "s2z", "dist", "phi_ref", "cos_iota", "psi", "alpha",
            "sin_delta", "t_plunge"],
    "emri": ["logm1", "m2", "a", "p0", "e0", "dist", "qS", "phiS", "qK", "phiK", "Phi_phi0",
             "Phi_r0"],
    "sobbh": ["logm1", "logm2", "s1", "s2", "dist", "cosinc", "f_low", "phiS", "cosqS", "psi",
              "phi0"],
    "psd": [r"$\ln S_{\rm oms}$", r"$\ln S_{\rm tm}$"], "line": ["log10_amp", "f_mhz"],
}
GRID = dict(Nf=16, Nt=16, dt=5.0, t0=0.0, min_freq=0.01)


def transforms():
    """The transforms of the stock branches; ``line`` samples its physical parameters."""
    fixed = [{"f0": 3.1, "alpha": 1.0, "sin_delta": 0.2}, {"f0": 6.2, "alpha": 2.0, "sin_delta": -0.4}]
    astro = dict(use_chirp_mass=True, use_fdot_astro=True, use_distance=True)
    return {
        "gb": make_gb_transform_container(**astro),
        "vgb": make_gb_transform_container(**astro, input_basis=VGB_BASIS, fill_dict=fixed),
        "mbh": make_mbh_transform_container(),
        "emri": make_emri_transform_container(np.array([[1.0, 0.5], [-1.0, 0.25]])),
        "sobbh": make_sobbh_transform_container(),
        "psd": make_psd_log_transform_container(),
        "galfor": make_galfor_log_transform_container(),
        "line": None,
    }


def state(row, names=NAMES):
    """The state that is saved as iteration ``row``. Equal arguments give equal states."""
    rng = np.random.default_rng([row, 7])
    coords, inds = {}, {}
    for name in names:
        low, high = np.array(RANGES[name], dtype=float).T
        shape = (NTEMPS, NWALKERS, NLEAVES[name])
        coords[name] = rng.uniform(low, high, size=(*shape, len(low)))
        inds[name] = rng.random(shape) < 0.6 if name == "gb" else np.ones(shape, dtype=bool)
    out = GFState({k: v[:1] for k, v in coords.items()}, inds={k: v[:1] for k, v in inds.items()},
                  log_like=rng.normal(-1e4, 5, (1, NWALKERS)),
                  log_prior=rng.normal(size=(1, NWALKERS)), betas=np.ones(1),
                  random_state=np.random.RandomState(row).get_state(),
                  sub_state_bases={name: SUB[name][1] for name in names})
    ladder = np.linspace(1.0, 0.1 + 0.01 * row, NTEMPS)
    for name, sub in out.sub_states.items():
        if sub is None:
            continue
        if isinstance(sub, GBState):
            sub.initialize_band_information(NWALKERS, NTEMPS, np.linspace(1e-3, 9e-3, NBANDS + 1),
                                            np.tile(ladder, (NBANDS, 1)))
            counters = {k: v for k, v in sub.band_info.items()
                        if k.startswith(("band_num_p", "band_num_a", "band_swaps"))}
        else:
            if hasattr(sub, "betas_all"):
                sub.betas_all = np.tile(ladder, (NLEAVES[name], 1))
            else:
                sub.betas = ladder.copy()
        sub.initialize_tempered(NTEMPS, NWALKERS, NLEAVES[name], len(RANGES[name]),
                                coords=coords[name], inds=inds[name])
        if not isinstance(sub, GBState):
            sub.log_prior[:] = rng.normal(size=sub.log_prior.shape)
            sub.log_like[:] = rng.normal(size=sub.log_like.shape)
            counters = {k: getattr(sub, k) for k in sub.delta_counter_names}
        for key, values in counters.items():
            values[:] = rng.integers(20, 40, values.shape) if "proposed" in key \
                else rng.integers(0, 20, values.shape)
        sub.d_h[:], sub.h_h[:] = rng.uniform(10, 99, (2, *sub.d_h.shape))
    return out


def open_backend(path, names=NAMES):
    """The backend a run would have for the store at ``path``."""
    return GFHDFBackend(str(path), compression="gzip", compression_opts=4,
                        sub_backend={name: SUB[name][0] for name in names},
                        sub_state_bases={name: SUB[name][1] for name in names})


def save(backend, row, names=NAMES):
    """Save one iteration as a run does."""
    backend.grow(1, None)
    backend.save_step(state(row, names), np.zeros((1, NWALKERS)))


IDENTITY = {
    "instrument_component": "InstrumentNoise", "unequal_arm": False, "wdm_psd_method": "fold",
    "ltts_digest": "", "galfor_modulation": "", "galfor_modulation_digest": "",
    "galfor_modulation_t0": 0.0, "data_t0": 0.0, "psd_log_sampling": True,
    "galfor_log_sampling": True}

BINARIES = {"source": "public", "names": ["one", "two"]}


def a_run(names=NAMES, branches=None, data=None, settings=None, **general):
    """What :func:`~lisatools.globalfit.run_record.write_run` wants to know of a built fit.

    ``data`` changes the data: ``start``, ``duration`` and a ``factor``. ``settings`` are more
    general settings.
    """
    from eryn.prior import ProbDistContainer
    from eryn.priors.analytical import UniformDistribution

    infos = {}
    for name in names:
        columns = KEY_ORDER[name]
        infos[name] = {
            "transform": transforms()[name],
            "priors": {name: ProbDistContainer(
                {column: UniformDistribution(*map(float, box))
                 for column, box in zip(columns, RANGES[name])})}}
    if "vgb" in infos:
        infos["vgb"].update(table_record=BINARIES,
                            fixed_params=np.array([[3.1, 1.0, 0.2], [6.2, 2.0, -0.4]]))
    for name, changes in (branches or {}).items():
        infos[name].update(changes)
    data = {"start": 0.0, "duration": 1280.0, "factor": 1.0, **(data or {})}
    values = np.random.default_rng(3).normal(size=(3, GRID["Nf"], GRID["Nt"])) * data["factor"]
    return SimpleNamespace(
        option_name="synthetic", source_info=infos,
        general_info=SimpleNamespace(**{
            "domain_settings": WDMSettings(**GRID, force_backend="cpu"), "nwalkers": NWALKERS,
            "gpus": None, "sensitivity_init_kwargs": {}, "random_seed": 1,
            "input_data_residual_array": SimpleNamespace(arr=values), "data_t0": data["start"],
            "data_dt": GRID["dt"], "Tobs": data["duration"], "data_processor": None,
            "processor_init_kwargs": None, "orbits": EqualArmlengthOrbits(force_backend="cpu"),
            **(settings or {}), **general}))


def make_older(path):
    """Give a store the layout from before the record: only the grid and the noise model."""
    with h5py.File(path, "a") as f:
        run = f["global_fit"]
        for name, part in (("domain_settings", "data/grid"), ("noise_model_identity", "noise/model")):
            del run[name]
            run.move(f"record/{part}", name)
            for key in ("description", "use", "format", "fingerprint"):
                del run[name].attrs[key]
        for key in list(run["domain_settings"].attrs):
            if key != "class_name":
                del run["domain_settings"].attrs[key]
        del run["record"]


def make_store(path, rows=6, names=NAMES, records=True, identity=IDENTITY, **run):
    """Write a store of ``rows`` iterations.

    ``records=False`` gives it the layout of versions from before the record. What else is given
    goes to :func:`a_run`.
    """
    names = list(names)
    backend = open_backend(path, names)
    first = state(0, names)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        backend.reset(NWALKERS, {n: len(RANGES[n]) for n in names}, ntemps=1, branch_names=names,
                      nleaves_max={n: NLEAVES[n] for n in names},
                      key_order={n: KEY_ORDER[n] for n in names},
                      sub_reset_kwargs={n: s.reset_kwargs for n, s in first.sub_states.items()
                                        if s is not None})
    write_run(backend, a_run(names, **run), identity)
    if not records:
        make_older(path)
    for row in range(rows):
        save(backend, row, names)
    return backend


def everything(path, below="global_fit", without=("record",)):
    """``{name: (attributes, values)}`` of a file, to see whether anything changed."""
    found = {}
    with h5py.File(path, "r") as f:
        def visit(node, name):
            value = node[()] if isinstance(node, h5py.Dataset) else None
            found[name] = ({k: np.asarray(v).tolist() for k, v in node.attrs.items()},
                           None if value is None else repr(np.asarray(value).tolist()))
            if isinstance(node, h5py.Group):
                for key in node:
                    if key not in without:
                        visit(node[key], f"{name}/{key}")
        visit(f[below], "")
    return found
