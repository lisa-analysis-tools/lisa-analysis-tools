"""Every environment variable of lisatools: its name, its kind, its default, and what it does.

A setting of a global fit can be given in two ways: as an attribute in Python
(``fit.gb.ntemps = 12``), or, for a run on a cluster, as an environment variable
(``GB_NTEMPS=12``). This file is the one list of the variables. The code takes their defaults
from here, and the page "Environment variables" of the documentation is made from it.

**To add a variable,** write an entry next to its neighbours::

    _add("GB_NTEMPS", int, 24, "Temperatures of the galactic binaries.", field="gb.ntemps")

and read it with one of:

* ``env_default("GB_NTEMPS")`` for a field of a settings class
  (:mod:`lisatools.globalfit.stock.base`). The value has the kind of the entry;
* ``read_env("GB_NTEMPS")`` everywhere else. It gives the text of the variable, as
  ``os.environ.get`` does, or else the default of the entry as text.

Then write the page and the record of the tests::

    python -m tests.reference.env_reads

``tests/test_env_register.py`` fails when a variable is read that has no entry, when an entry has
no reader, and when the page is old.

**What an entry says.** The kind is ``int``, ``float``, ``str``, or

* ``bool``: 1/0, true/false, yes/no and on/off are all understood;
* ``FLAG``: 1 or 0. Other words are not understood everywhere, so do not use them;
* a text, where the value has a form of its own.

``None`` as the default means that the variable is normally not set. ``{BRANCH}`` in a name stands for
each of the branches in ``of``, and ``{N}`` for the number of a search stage. ``elsewhere`` has the
places with another default: the name of a file, and the default there. After a comma it may say when that one
counts. ``package`` names the program
that reads a variable when lisatools itself does not. ``use`` is ``"user"`` for a
setting of the fit, ``"cluster"`` for memory, devices, files and the watching of a run, ``"debug"``
for checks and for ways back to older code, and ``"launcher"`` for what only the job scripts in
``scripts/flagship`` read.

This module imports nothing but the standard library.
"""

from __future__ import annotations

import difflib
import os
import re
import typing

__all__ = ["ENV_ALIASES", "FLAG", "REGISTER", "REMOVED_ENV", "Variable", "default_of", "kind_of", "our_names",
           "read_env", "unknown_variables", "without_effect"]

#: 1 or 0
FLAG = "1 or 0"


class Variable(typing.NamedTuple):
    """One entry of the register. The module docstring explains the parts."""

    name: str
    kind: typing.Any
    default: typing.Any
    text: str
    field: str
    use: str
    section: str
    of: typing.Tuple[str, ...]
    elsewhere: typing.Dict[str, typing.Any]
    package: str

    def names(self) -> typing.Dict[str, typing.Any]:
        """The full name of every variable of this entry, with its default."""
        if not self.of:
            return {self.name: self.default}
        by_part = self.default if isinstance(self.default, dict) else dict.fromkeys(self.of, self.default)
        return {_fill(self.name, part): by_part[part] for part in self.of}


#: The entries by name, in the order of this file.
REGISTER: typing.Dict[str, Variable] = {}
_DEFAULTS: typing.Dict[str, typing.Any] = {}
_ENTRY: typing.Dict[str, str] = {}
_NOT_GIVEN = object()
_section_now = ("", "user")


def _fill(name: str, part: str) -> str:
    return re.sub(r"\{\w+\}", part, name)


def _section(title: str, use: str = "user") -> None:
    global _section_now
    _section_now = (title, use)


def _add(name, kind, default, text, field="", use=None, of=(), elsewhere=None, package=""):
    of = tuple(default) if isinstance(default, dict) else tuple(of)
    entry = Variable(name, kind, default, text, field, use or _section_now[1], _section_now[0], of,
                     elsewhere or {}, package)
    REGISTER[name] = entry
    for full, value in entry.names().items():
        if full in _DEFAULTS:
            raise ValueError(f"{full} is in the register twice")
        _DEFAULTS[full], _ENTRY[full] = value, name


def default_of(name: str, of: typing.Optional[str] = None):
    """The default of a variable. ``of`` is the part in braces, as in :func:`read_env`."""
    full = name if of is None else _fill(name, of)
    if full in _DEFAULTS:
        return _DEFAULTS[full]
    # a branch that the user made has the default of the others, if they all have the same
    values = list(REGISTER[name].names().values()) if name in REGISTER else []
    if not values or any(value != values[0] for value in values):
        raise KeyError(f"{full} has no default in lisatools.utils.env_register")
    return values[0]


def kind_of(name: str) -> type:
    """``int``, ``float``, ``bool`` or ``str``: what the text of a variable is turned into."""
    entry = REGISTER.get(_ENTRY.get(name, name))
    return entry.kind if entry and isinstance(entry.kind, type) else str


def read_env(name: str, default=_NOT_GIVEN, of: typing.Optional[str] = None, env=None) -> typing.Optional[str]:
    """The text of an environment variable, or else its default.

    Args:
        name: The name as it is in the register.
        default: Only where the default is another one than that of the register, or where the code
            has to know whether the variable is set (``None`` or ``""``).
        of: What stands for the braces, in capitals: ``read_env("{BRANCH}_DEBUG", of="MBH")``.
        env: Read this mapping and not ``os.environ``.

    Returns:
        str | None: The value as text, as ``os.environ.get`` gives it. A default that is yes or no
        comes as ``"1"`` or ``"0"``.

    Example:
        >>> from lisatools.utils.env_register import read_env
        >>> read_env("GB_ORTHO_TOL", env={}), read_env("GB_ORTHO_TOL", env={"GB_ORTHO_TOL": "0.1"})
        ('0.001', '0.1')
    """
    value = (os.environ if env is None else env).get(name if of is None else _fill(name, of))
    if value is not None:
        return value
    if default is _NOT_GIVEN:
        default = default_of(name, of)
    if isinstance(default, bool):
        default = int(default)
    return None if default is None else str(default)


#: Variables with these beginnings belong to lisatools. One that is not in the register is misspelt.
PREFIXES = ("ADDREMOVE_", "CHUNKED_", "COARSE_", "COMBINED_", "EMRI_", "FSTAT_", "FULL_PE_", "GALFOR_", "GB_", "GF_",
            "MAXLOGL_", "MBHB_", "MBH_", "NOISE_SEARCH_", "PE_INMODEL_", "PSD_", "REPLICA_PE_", "SGWB_", "SIGHET_",
            "SOBBH_", "SOBHB_", "SOURCE_SEARCH_", "SOURCE_WARM_", "STAGE_", "VGB_")


def our_names() -> typing.Set[str]:
    """Every name that lisatools itself reads, with the older names and the removed ones."""
    ours = {*REMOVED_ENV, *(old for names in ENV_ALIASES.values() for old in names)}
    for entry in REGISTER.values():
        if not entry.package and entry.use != "launcher":
            ours.update(entry.names())
    return ours


def unknown_variables(env=None) -> typing.Dict[str, typing.List[str]]:
    """Variables that look like ours and that nothing reads, each with the nearest names of the register."""
    known = our_names() | set(_DEFAULTS)
    return {name: difflib.get_close_matches(name, known, n=3, cutoff=0.8)
            for name in sorted(os.environ if env is None else env)
            if name.startswith(PREFIXES) and name not in known}


def without_effect(env=None) -> typing.Dict[str, str]:
    """The variables that are set and that nothing reads, each with a sentence that says why.

    Those of a removed feature (:data:`REMOVED_ENV`), and those that look like ours and are misspelt
    (:func:`unknown_variables`).
    """
    env = os.environ if env is None else env
    why = {name: f"{name}={env[name]!r} has no effect: {text}." for name, text in REMOVED_ENV.items() if name in env}
    for name, close in unknown_variables(env).items():
        why[name] = (f"{name}={env[name]!r} has no effect: lisatools does not know this variable."
                     + (f" Did you mean {' or '.join(close)}?" if close else ""))
    return why


#: NAMING RULE: the variable of a settings field is the **capitalized attribute name**:
#: ``general.data_mode`` -> ``DATA_MODE``. The blocks of the branches put the name of the branch in
#: front (``gb.min_freq`` -> ``GB_MIN_FREQ``), because the bare name would be that of the general block.
#:
#: This table has the older names that still work, with a warning.
ENV_ALIASES: typing.Dict[str, typing.Tuple[str, ...]] = {
    "NUM_ITERATIONS": ("GF_NUM_ITER",),
    "DATA_MODE": ("DATA_PROCESSOR",),
    "MAKE_DIAGNOSTIC_PLOTS": ("MAKE_PLOTS",),
    "WAVELET_DURATION_MIN": ("WAVELET_DUR_MIN",),
    "WAVELET_DURATION_MAX": ("WAVELET_DUR_MAX",),
    "FIT_SGWB": ("ALL_SOURCES_SGWB",),
    "GB_USE_ASTROPHYSICAL_F0_MC_PRIOR": ("GB_F0MC_GMM_PRIOR",),
}


#: Environment variables whose feature was removed: name -> what to do instead.
#: They have no effect. The first fit constructed in a process warns about the ones
#: that are set, so that an old script does not seem to work.
REMOVED_ENV: typing.Dict[str, str] = {
    "MIDIT_CHECKPOINT": (
        "the mid-iteration checkpoint was removed. A run resumes from the last row "
        "of its store; to lose less work, let it store rows more often (see 'How "
        "often a run saves' in the stock global fits page of the documentation)"
    ),
    **dict.fromkeys(("GB_LADDER_HOT_RATIO", "GB_LADDER_HOT_FROM", "GB_LADDER_PIN_LAST"), (
        "no ready-made fit ever used it. GB_NTEMPS gives the number of temperatures of the "
        "galactic binaries, and fit.gb.betas the temperatures themselves"
    )),
}

SOURCES = ("MBH", "EMRI", "SOBBH")
NOISE = ("PSD", "GALFOR", "SGWB")
BINARIES = ("GB", "VGB")
STAGES = ("1", "2", "3")
DAY = 86400.0

# ======================================================================================
_section("The run")

_add("NUM_ITERATIONS", int, 500,
     "Iterations of the sampler, which is the number of stored rows.",
     field="general.num_iterations", elsewhere={"gb_no_fg, with `GB_DEBUG=1`": 4})
_add("NITER", int, None, "Another name for `NUM_ITERATIONS`, in the staged run only.")
_add("NWALKERS", int, 4,
     "Number of walkers.",
     field="general.nwalkers", elsewhere={"full_year_combined": 6, "gb_no_fg, with `GB_DEBUG=1`": 3, "compose": 16})
_add("NTEMPS", int, None,
     "Only for `erebor.blank`: temperatures of the branches that you add. Every other fit refuses it, because each "
     "branch has a number of its own (`GB_NTEMPS`, ...).",
     field="general.ntemps", elsewhere={"blank": 2})
_add("FILE_STORE_DIR", str, "./gf_output/",
     "Folder for the store, the logs and the plots.",
     field="general.file_store_dir", elsewhere={"singlewalker": "./gf_output_single_walker/", "blank":
         "./gf_output_blank/", "gb_no_fg": "./gf_output_gb_no_fg/", "noise": "./gf_output_noise/", "noise_mojito":
         ("./gf_output_noise_mojito/", "./gf_output_noise_galfor_mojito/"), "vgb": "./gf_output_vgb/"})
_add("BASE_FILE_NAME", str, "erebor_run",
     "Beginning of the names of the files of the run.",
     field="general.base_file_name", elsewhere={"singlewalker": "single_walker_fit", "all_sources":
         "global_fit_smoke_test", "blank": "blank_fit", "full_year_combined": "full_year_combined_run", "gb_no_fg":
         "gb_no_fg_test_2", "noise": "noise_smoke_test", "noise_mojito": ("noise_mojito", "noise_galfor_mojito"),
         "vgb": "vgb_test_1"})
_add("BACKUP_ITER", int, 1,
     "A backup copy of the store is made at every so many-th save.",
     field="general.backup_iter")
_add("HOT_ROWS_EVERY", int, 10,
     "Of the hot temperatures of the galactic binaries the store keeps every so many-th row, and always the last "
     "one.",
     field="general.hot_rows_every")
_add("ON_OTHER_DATA", str, "refuse",
     "When a store would be continued with other data or on another grid: `refuse` or `warn`.",
     field="general.on_other_data")
_add("VERBOSE", bool, False,
     "Show the messages on the screen. Without it they are only in the log files of the run.",
     field="general.verbose")
_add("PROGRESS", bool, None, "Show a progress bar. Not set: as `VERBOSE`.", field="general.progress")
_add("MAKE_DIAGNOSTIC_PLOTS", bool, True,
     "Make the plots of Eryn during the run.",
     field="general.make_diagnostic_plots")
_add("PLOT_ITERATIONS", int, 100, "Iterations between two rounds of these plots.", field="general.plot_iterations")
_add("LIKELIHOOD_SOURCE_ONLY", bool, False,
     "Leave the normalization of the noise out of the likelihood. Only for a fit that does not sample the noise.",
     field="general.likelihood_source_only")

_section("Devices and MPI ranks", "cluster")

_add("USE_GPU", bool, None, "Run on a GPU. Not set: yes if there is one.", field="general.use_gpu")
_add("GPU_BACKEND", str, "auto",
     "`cuda11x`, `cuda12x`, `cuda13x`, or `auto` for the one that is installed.",
     field="general.gpu_backend")
_add("GPUS", "numbers, as 0,1", None, "The GPUs to use. Not set: the first one.", field="general.gpus")
_add("GPUS_PER_RANK", int, None,
     "GPUs that one rank uses for its walkers. Not set: from the numbers of GPUs and ranks.",
     field="general.gpus_per_rank")
_add("RANKS_PER_GPU", int, 1, "Ranks that share one GPU.", field="general.ranks_per_gpu")
_add("RANKS_PER_BLOCK", int, None,
     "Ranks that share the same walkers. Not set: from the numbers of walkers and ranks.",
     field="general.ranks_per_block")
_add("GF_GPU_ROUTING", bool, False,
     "Allow more ranks than walkers: the sources of a walker are split over several GPUs.")
_add("GF_ONE_WALKER_REPLICAS", FLAG, 1, "Allow several ranks for a fit with one walker.")
_add("GF_LEGACY_RANK_LAYOUT", FLAG, 0, "The older layout, in which one rank samples with all GPUs.")
_add("GF_LAYOUT_DRY_RUN", FLAG, 0, "Print what each rank would do and stop before the data are loaded.")
_add("{BRANCH}_LIKELIHOOD_FANOUT", FLAG, None,
     "With several ranks for the same walkers: share the likelihoods of this branch out to them. Not set: as the "
     "operator says, which is yes.",
     of=(*SOURCES, *NOISE, *BINARIES))
_add("GB_PROPOSE_ORCHESTRATE", FLAG, 0,
     "Send the steps of the galactic binaries through the code for several ranks also when there is only one. For "
     "tests.",
     use="debug")
_add("GF_FANOUT_DIGEST", FLAG, 0,
     "Log a line in every iteration that shows whether all ranks have the same state.",
     use="debug")

_section("Data")

_add("DATA_MODE", str, "mojito",
     "`mojito`: the mojito data. `synthetic`: signals and noise made by lisatools. `sangria`: the LDC2 data, in "
     "`all_sources` only.",
     field="general.data_mode", elsewhere={"blank": "synthetic"})
_add("DATA_PROCESSOR", str, "mojito",
     "The older name of `DATA_MODE`. The two fits `noise_mojito` and `noise_galfor_mojito` read only this one, and "
     "only `mojito` is possible there.",
     field="general.data_mode")
_add("MOJITO_DATA_PATH", str, os.path.expanduser("~/.mojito_cache/brickmarket/mojito_light_v1_0_0/"),
     "Folder of the mojito data, the one that contains `data/`.",
     field="general.mojito_data_path", elsewhere={"match_referee, when a warm start is made":
         os.path.expanduser("~/.mojito_cache/brickmarket/mojito_light_v1_0_0")})
_add("MOJITO_COMBINED_FILE", str, "",
     "One file with the signals of all sources. Not set: it is looked for in `MOJITO_DATA_PATH`.")
_add("MOJITO_GALFOR_FILE", str, "",
     "One file with the signal of the galactic foreground. Not set: it is looked for in `MOJITO_DATA_PATH`.")
_add("SOURCE_TYPES", "names, as NOISE,GB", None,
     "Streams of the mojito data that are added up, in the staged run. Not set: `NOISE,GB,VGB` and the classes with "
     "`MBHB_IDS`, `EMRI_IDS`, `SOBHB_IDS`.",
     field="general.source_types")
_add("{BRANCH}_IDS", "numbers, as 2,5,16", None,
     "Numbers of the sources of this class in the mojito catalogue that are fitted. Not set: none; in "
     "`full_year_combined` EMRI 1.",
     field="general.mojito_source_ids", of=("MBHB", "EMRI", "SOBHB"))
_add("NOISE_FILE", str, None,
     "File with the mojito noise. Not set: it is looked for in `MOJITO_DATA_PATH`.",
     field="general.noise_file")
_add("PSD_FROM_NOISE_FILE", bool, None,
     "Fits with fixed noise: read its level from the noise file. Not set: yes if the file is found.",
     field="general.psd_from_noise_file")
_add("LDC_SOURCE_FILE", str, "LDC2_sangria_training_v2.h5",
     "File for `DATA_MODE=sangria`.",
     field="general.ldc_source_file")
_add("SYNTHESIZE_MISSING_BRICKS", bool, False,
     "When the mojito file of a source is missing, make its signal from the catalogue and do not stop.",
     field="general.synthesize_missing_bricks")
_add("ADD_INSTRUMENT_NOISE", "yes, no, mojito or synthetic", True,
     "Add instrument noise to the data: that of mojito, synthetic noise, or none. Yes: that of mojito where it is "
     "found.",
     field="general.add_instrument_noise")
_add("INCLUDE_NOISE", bool, False,
     "`erebor.blank`: draw noise. Without it the data are zero.",
     field="general.include_noise")
_add("NOISE_SEED", int, 0, "Seed of the synthetic noise.", field="general.noise_seed")
_add("SYNTHETIC_INJECTIONS", str, None,
     "Which synthetic sources: `stock`, a fixed list, or `prior`, drawn from the prior. Not set: `stock`, or "
     "`prior` when mojito data were asked for and are not there.",
     field="general.synthetic_injections")
_add("SYNTHETIC_INJECTION_SEED", int, 1234,
     "Seed for the draws from the prior.",
     field="general.synthetic_injection_seed")
_add("SYNTHETIC_INJECTION_BACKEND", str, "cpu",
     "Where the synthetic signals are made: `cpu`, `gpu`, `auto`, or the name of a backend.",
     field="general.synthetic_injection_backend")
_add("GB_SYNTH_N_SPARSE", int, None,
     "Points in time for synthetic galactic binaries in the frequency domain. Not set: from the length of the data.")
_add("CHOP_WINDOW", bool, False,
     "`full_year_combined` with one source: analyse only a piece of the data around it.",
     field="general.chop_window")

_section("Grid, band and window")

_add("TOBS_TARGET", float, 90 * DAY,
     "Length of the data in seconds. The grid comes close to it.",
     field="general.tobs_target", elsewhere={"gb_no_fg, with `GB_DEBUG=1`": 3 * DAY})
_add("WAVELET_DURATION_MIN", float, 3600.0,
     "Shortest wavelet, in seconds, when the grid is chosen.",
     field="general.wavelet_duration_min", elsewhere={"full_year_combined": 40000.0})
_add("WAVELET_DURATION_MAX", float, 4400.0,
     "Longest wavelet, in seconds.",
     field="general.wavelet_duration_max", elsewhere={"full_year_combined": 48000.0})
_add("NF", int, 1440,
     "Layers in frequency, in `noise_mojito`. With `NT` it takes the place of `TOBS_TARGET`.",
     field="general.nf")
_add("NT", int, 2160, "Points in time of a layer, in `noise_mojito`.", field="general.nt")
_add("MIN_FREQ", float, 1e-4,
     "Lower end of the analysed band, in Hz.",
     field="general.min_freq", elsewhere={"all_sources": 2.5e-4, "blank": None, "gb_no_fg": 6e-3, "noise": 3e-4,
         "noise_mojito": 2.5e-4, "vgb": 2e-4})
_add("MAX_FREQ", float, 0.025,
     "Upper end of the analysed band, in Hz.",
     field="general.max_freq", elsewhere={"blank": 8e-3, "noise": 8e-3, "vgb": 7e-3})
_add("WINDOW_TUKEY_ALPHA", float, 0.05,
     "Share of the data under the taper of the Tukey window. Counts only when `WINDOW_TAPER_WAVELETS` is 0.",
     field="general.window_tukey_alpha")
_add("WINDOW_TAPER_WAVELETS", int, 2,
     "Length of the taper at each end, in wavelets. It does not grow with the data.",
     field="general.window_taper_wavelets", elsewhere={"blank": 0})
_add("EDGE_CROP_WAVELETS", int, None,
     "Wavelets at each end of the data that the likelihood leaves out. Not set: from the window.",
     field="general.edge_crop_wavelets", elsewhere={"all_sources": 20, "full_year_combined": 20, "noise_mojito": 20})

# ======================================================================================
_section("Noise: model and priors")

_add("UNEQUAL_ARM", bool, True,
     "Model the instrument noise with the real length of each arm.",
     field="general.unequal_arm")
_add("UNEQUAL_ARM_STRIDE", int, 200,
     "Of the table of the arm lengths, every so many-th point is used. The table has a point every 2.5 s.",
     field="general.unequal_arm_stride")
_add("WDM_PSD_METHOD", str, "layer_calibrated",
     "How the noise is brought onto the wavelet grid: `fold` is exact, `layer_constant` and `layer_calibrated` are "
     "faster.",
     field="general.wdm_psd_method", elsewhere={"noise": None})
_add("FIT_SGWB", bool, False, "Also fit a stochastic background with a power law.", field="general.fit_sgwb")
_add("JOINT_NOISE_MOVE", bool, False,
     "One operator for the instrument and the foreground together. Needs `PSD_NTEMPS` equal to `GALFOR_NTEMPS`.",
     field="general.joint_noise_move")
_add("PSD_BUILD_THREADS", int, 1,
     "CPU threads that build the noise of the walkers.",
     field="general.psd_build_threads", use="cluster")
_add("KEEP_NOISE_ESTIMATES", bool, False,
     "`noise_mojito`: keep the noise estimate of the mojito file and the raw noise.",
     field="general.keep_noise_estimates")
_add("GALFOR_MODULATION_PATH", str, "auto",
     "File with the change of the foreground over the year. `auto`: the one in lisatools. `none`: no change over "
     "the year.",
     field="general.galfor_modulation_path", elsewhere={"noise": None})
_add("GALFOR_MODULATION_T0", "data or a time in s", None,
     "Time at which this table begins. `data`: the first sample. Not set: `data` for the table in lisatools, else "
     "the times are those of the data.",
     field="general.galfor_modulation_t0")
_add("{BRANCH}_LOG_SAMPLING", bool, {"PSD": False, "GALFOR": True},
     "Sample the logarithm of the noise levels. For the foreground: of all its parameters but alpha.",
     field="{branch}.log_sampling")
_add("GALFOR_ALPHA_MAX", float, None, "Upper end of the prior of the slope alpha of the foreground. Not set: 20.")
_add("GALFOR_FREQ_PRIOR", "two numbers in Hz, as 1e-4,1e-2", None,
     "Prior range of the three frequencies of the foreground (f_k, f_1, f_2) together.")
_add("GALFOR_FK_PRIOR", "two numbers in Hz", None, "Prior range of the knee frequency f_k alone.")
_add("GALFOR_F1_PRIOR", "two numbers in Hz", None, "Prior range of f_1 alone.")
_add("GALFOR_F2_PRIOR", "two numbers in Hz", None, "Prior range of f_2 alone.")
_add("{BRANCH}_START_PARAMS", "numbers, with commas", None,
     "Start every walker at these values. Instrument: Soms_d and Sa_a, not squared. Foreground: amplitude, f_k, "
     "alpha, f_1, f_2. Never logarithms.",
     of=("PSD", "GALFOR"))
_add("{BRANCH}_FIXED_PARAMS", "numbers, with commas", None,
     "Staged run without noise operators: the fixed noise, in the same form as `PSD_START_PARAMS` and "
     "`GALFOR_START_PARAMS`.",
     field="general.fixed_psd_kwargs", of=("PSD", "GALFOR"))
_add("PSD_TRUTH", "two numbers", None,
     "The true Soms_d and Sa_a of the noise in the data, for the lines in the plots. Not set: those fitted to the "
     "mojito noise.")
_add("MOJITO_PSD_REFERENCE_FIT_UNEQUAL_ARM", FLAG, 1,
     "These reference levels were fitted with the real arm lengths. 0: the older fit with equal arms, to continue a "
     "run that began with it.")
_add("MOJITO_PSD_FIT_UNEQUAL_ARM", FLAG, None, "The older name of `MOJITO_PSD_REFERENCE_FIT_UNEQUAL_ARM`.")

_section("Temperatures and steps, for sources and noise")

_add("{BRANCH}_NTEMPS", int, {"PSD": 12, "GALFOR": 12, "SGWB": 12, "MBH": 8, "EMRI": 12, "SOBBH": 8, "GB": 24, "VGB":
         8},
     "Number of temperatures of this branch.",
     field="{branch}.ntemps", elsewhere={"gb_no_fg, GB with `GB_DEBUG=1`": 2})
_add("{BRANCH}_NUM_PROP_REPEATS", int, {"PSD": 10, "GALFOR": 10, "SGWB": 50, "MBH": 25, "EMRI": 25, "SOBBH": 25},
     "Steps in each iteration. For the sources: steps of each source.",
     field="{branch}.num_prop_repeats")
_add("{BRANCH}_INNER_MOVE_KIND", str, {"PSD": None, "GALFOR": None, "SGWB": None, "MBH": "eigen", "EMRI": "eigen",
         "SOBBH": "eigen"},
     "`eigen`: steps along the axes of the information matrix. `stretch`: the stretch move. Not set, for the noise: "
     "from the number of walkers.",
     field="{branch}.inner_move_kind")
_add("{BRANCH}_EIGEN_REFRESH", int, dict.fromkeys((*NOISE, *SOURCES), 10),
     "The information matrix is built again after so many calls of the operator.",
     field="{branch}.eigen_refresh_every")
_add("{BRANCH}_EIGEN_INFO", str, {"PSD": "expected", "GALFOR": "expected", "SGWB": "ll", "MBH": "gram", "EMRI":
         "gram", "SOBBH": "gram"},
     "How the information matrix is made. `ll`: second differences of the log-likelihood. `gram`, for the sources: "
     "inner products of the derivatives of the template. `expected`, for the noise: the formula.",
     field="{branch}.eigen_info", elsewhere={"addremovemove": "ll", "psdmove": "ll"})
_add("{BRANCH}_EIGEN_EPS_REL", float, dict.fromkeys((*NOISE, *SOURCES), 1e-4),
     "Step of the differences for `ll`, as a share of the width of the prior.",
     field="psd|galfor|sgwb.eigen_eps_rel")
_add("{BRANCH}_EIGEN_SCOPE", str, {**dict.fromkeys(NOISE, "cold_per_walker"), **dict.fromkeys(SOURCES, "walker_max")},
     "Sources: one information matrix, at the walker with the highest log-likelihood (`walker_max`), or one for "
     "each walker and temperature (`per_walker`). Noise: one for each walker (`cold_per_walker`), or for each "
     "temperature (`per_temp`).",
     field="mbh|emri|sobbh.eigen_table_scope")
_add("{BRANCH}_EIGEN_TEMPER_SIGMAS", bool, dict.fromkeys((*NOISE, *SOURCES), True),
     "Longer steps at higher temperatures.",
     field="mbh|emri|sobbh.eigen_temper_sigmas", elsewhere={"addremovemove": False})
_add("{BRANCH}_EIGEN_GRAM_TARGET", float, 1e-3,
     "For `gram`: the step of the differences is chosen so that it changes the template by this share. 0: the step "
     "of `EIGEN_GRAM_EPS_REL`.",
     of=SOURCES)
_add("{BRANCH}_EIGEN_GRAM_EPS_REL", float, None,
     "For `gram`: the first step of the differences, as a share of the width of the prior. Not set: as "
     "`EIGEN_EPS_REL`.",
     of=SOURCES)
_add("{BRANCH}_EIGEN_JUMP_MIX", float, 0.1,
     "Share of the steps that are longer.",
     field="{branch}.eigen_jump_mix", of=SOURCES)
_add("{BRANCH}_EIGEN_JUMP_FACTOR", float, 3.0,
     "These are longer by this factor.",
     field="{branch}.eigen_jump_factor", of=SOURCES)
_add("{BRANCH}_EIGEN_AXIS_ADAPT", bool, True,
     "Fit the length of the steps along each axis to the width of the chain.",
     field="{branch}.eigen_axis_adapt", of=SOURCES, elsewhere={"addremovemove": False})
_add("{BRANCH}_EIGEN_ADAPT_POOL", bool, True,
     "With several ranks: use the walkers of all of them for that.",
     field="{branch}.eigen_adapt_pool", of=SOURCES, elsewhere={"addremovemove": False})
_add("{BRANCH}_EIGEN_ADAPT_VISITS", int, 50, "Use the last so many visits to a source for it.", of=SOURCES)
_add("{BRANCH}_EIGEN_ADAPT_MIN_VISITS", int, 10, "Begin with it after so many visits.", of=SOURCES)
_add("{BRANCH}_EIGEN_ADAPT_MAX_FACTOR", float, 100.0,
     "A step gets at most this much longer than the information matrix says. 0: no limit.",
     field="{branch}.eigen_adapt_max_factor", of=SOURCES)
_add("{BRANCH}_EIGEN_AXIS_ACC_LOG", bool, True,
     "Log the accepted share for each axis.",
     field="{branch}.eigen_axis_acc_log", of=SOURCES, elsewhere={"addremovemove": False})
_add("{BRANCH}_EIGEN_AXIS_ACC_TUNE", bool, True,
     "Change the length of the steps along an axis when its accepted share is too low or too high.",
     field="{branch}.eigen_axis_acc_tune", of=SOURCES, elsewhere={"addremovemove": False})
_add("{BRANCH}_EIGEN_AXIS_ACC_MIN", float, 0.1,
     "Too low is below this.",
     field="{branch}.eigen_axis_acc_min", of=SOURCES)
_add("{BRANCH}_EIGEN_AXIS_ACC_MAX", float, 0.5,
     "Too high is above this.",
     field="{branch}.eigen_axis_acc_max", of=SOURCES)
_add("{BRANCH}_EIGEN_AXIS_ACC_FACTOR", float, 2.0,
     "The length is changed by this factor.",
     field="{branch}.eigen_axis_acc_factor", of=SOURCES)
_add("{BRANCH}_DE_JUMP_MIX", float, {"MBH": 0.1, "EMRI": 0.2, "SOBBH": 0.2},
     "Share of the steps that go along the difference of two other walkers.",
     field="{branch}.de_jump_mix")
_add("{BRANCH}_DE_JUMP_MODE_FRAC", float, 0.5,
     "Share of these that have the full length of the difference, to get from one maximum to another.",
     field="{branch}.de_jump_mode_frac", of=SOURCES)
_add("{BRANCH}_LADDER_TMAX", float, {"MBH": 10.0, "EMRI": 625.0, "SOBBH": 6.0},
     "Highest temperature.",
     field="{branch}.ladder_tmax", elsewhere={"addremovemove": None})
_add("{BRANCH}_LADDER_TOP_SNR", "a number, yes or no", 0.0,
     "Above 0: each source gets a highest temperature of its own, (its SNR / this number) squared. Yes means 2.",
     field="{branch}.ladder_top_snr", of=SOURCES)
_add("{BRANCH}_LADDER_TMAX_MIN", float, 4.0,
     "With `LADDER_TOP_SNR`: a highest temperature is at least this.",
     field="{branch}.ladder_tmax_min", of=SOURCES)
_add("{BRANCH}_LADDER_TOP_SNR_REFRESH", int, 0,
     "With `LADDER_TOP_SNR`: take the SNR of the chain again after so many calls. 0: never.",
     field="{branch}.ladder_top_snr_refresh", of=SOURCES)
_add("{BRANCH}_LADDER_TOP_SNR_REFRESH_PE", bool, False,
     "Do that also while posterior samples are taken. They are then not exact.",
     field="{branch}.ladder_top_snr_refresh_pe", of=SOURCES)
_add("{BRANCH}_LADDER_RESET_ON_RESUME", bool, False,
     "When a run is continued, take the temperatures of the settings and not those of the store.",
     field="{branch}.ladder_reset_on_resume", of=SOURCES)
_add("{BRANCH}_LADDER_REANCHOR_NATS", float, {"MBH": 0.0, "EMRI": 100.0, "SOBBH": 60.0},
     "A temperature whose log-likelihood is this far below that of the cold chain, more than its temperature "
     "explains, starts again from the cold chain. 0: never.",
     field="{branch}.ladder_reanchor_nats", elsewhere={"addremovemove": 200.0})
_add("{BRANCH}_COLD_TO_HOT_EVERY", int, 125,
     "In a search, the cold chain is copied to the hottest temperature after so many steps of a source. 0: never.",
     of=SOURCES)
_add("{BRANCH}_PERMUTE_EVERY", int, None,
     "Exchange temperatures between different walkers at every so many-th call of the operator. 0: only within a "
     "walker. Not set: as the operator says.",
     of=SOURCES)
_add("ADDREMOVE_PERMUTE_EVERY", int, None, "The same for black holes, EMRIs and stellar-mass binaries together.")
_add("EIGEN_TABLES_PERSIST", bool, True,
     "Keep the lengths of the steps in a file beside the store, for a run that is continued.")
_add("PE_INMODEL_REPEATS", int, None,
     "Staged run, last stage: steps in each iteration for the branches in `PE_INMODEL_REPEATS_BRANCHES`. Not set: "
     "as in the searches.")
_add("PE_INMODEL_REPEATS_BRANCHES", "names, as gb,vgb", "gb,vgb,sobbh,mbh,psd,galfor",
     "The branches for `PE_INMODEL_REPEATS`.")

_section("Where the walkers start")

_add("{BRANCH}_START_FACTOR", float, {"MBH": 1e-5, "EMRI": 1e-5, "SOBBH": 1e-5, "GB": 1e-4, "VGB": 1e-5},
     "Scatter of the walkers around the true values at the start, as a share of each value. 0: all at the true "
     "values.")
_add("SOURCE_WARM_START_STORE", str, None,
     "Store of an earlier run. Black holes, EMRIs and stellar-mass binaries that it has start at its last samples.",
     field="{branch}.source_warm_start_store")
_add("SOURCE_WARM_START_SNR_MIN", float, 10.0,
     "Only sources with more SNR than this.",
     field="{branch}.source_warm_start_snr_min")
_add("SOURCE_WARM_START_SNR_UNKNOWN", str, "refuse",
     "When the earlier store has no SNR for a source: `refuse` stops, `truth` starts at the catalogue, `warm` at "
     "the samples.",
     field="{branch}.source_warm_start_snr_unknown")
_add("{BRANCH}_SOURCE_WARM_START_IDS", "numbers, or none", None,
     "The catalogue numbers that the earlier run had for this branch. `none`: start at the catalogue.",
     field="{branch}.source_warm_start_ids", of=SOURCES)
_section("Noise: search with groups of copies, and checks")

_add("{BRANCH}_ENSEMBLE_SEARCH", bool, False,
     "In a search, give each walker a small group of copies that take stretch moves among themselves.",
     field="{branch}.ensemble_search", of=("PSD", "GALFOR"))
_add("{BRANCH}_ENSEMBLE_REPEATS", int, 10,
     "Copies of each walker in such a group.",
     field="{branch}.ensemble_repeats", of=("PSD", "GALFOR"))
_add("{BRANCH}_ENSEMBLE_SPREAD_LO", float, 1.0,
     "The copies are spread until their log-likelihoods differ by at least this.",
     field="{branch}.ensemble_spread_lo", of=("PSD", "GALFOR"))
_add("{BRANCH}_ENSEMBLE_SPREAD_HI", float, 10.0,
     "And by at most this.",
     field="{branch}.ensemble_spread_hi", of=("PSD", "GALFOR"))
_add("{BRANCH}_ENSEMBLE_SCALE0", float, 1e-3,
     "First try for the spread, as a share of the width of the prior.",
     field="{branch}.ensemble_scale0", of=("PSD", "GALFOR"))
_add("{BRANCH}_ENSEMBLE_SCALE_TRIES", int, 4,
     "How often the spread is corrected.",
     field="{branch}.ensemble_scale_tries", of=("PSD", "GALFOR"))
_add("PSD_BATCH", FLAG, 1, "Compute the noise of all walkers in one call.", use="debug")
_add("PSD_DEBUG_CHECKS", FLAG, 0,
     "Check every noise matrix for values that are not finite or not positive. Slow.",
     use="debug")

_section("Noise: the coarse likelihood")

_add("COARSE_Q", int, 1,
     "Average so many points in time for the likelihood of the noise. 1: no averaging.",
     field="general.coarse_Q")
_add("COARSE_USE_WS", bool, True,
     "Count the degrees of freedom of an average after Welch and Satterthwaite. 0: the number of points.",
     field="general.coarse_use_ws")
_add("COARSE_FIDUCIAL", str, "injection",
     "Noise at which the degrees of freedom are counted: `injection` or `initial`.",
     field="general.coarse_fiducial")
_add("COARSE_GPU_MODE", str, "off",
     "The same in a fit with sources: `off`, `auto`, `search_approx` (searches only) or `delayed_acceptance` (the "
     "only one that is right for posterior samples).",
     field="general.coarse_gpu_mode")
_add("COARSE_GPU_BATCH_BYTES", int, 256 * 1024 * 1024,
     "Memory for one batch of it, in bytes.",
     field="general.coarse_gpu_batch_bytes", use="cluster")
_add("COARSE_GPU_DEBUG", bool, False,
     "Check it against the full likelihood.",
     field="general.coarse_gpu_debug", use="debug")

# ======================================================================================
_section("Massive black holes")

_add("USE_TDIONFLY", bool, False,
     "Response of the waveforms of black holes computed on the fly, not with the older code.",
     field="{branch}.use_tdionfly", elsewhere={"source_runtime, for stellar-mass binaries": True})
_add("MBH_LIKELIHOOD", str, "auto",
     "`batched`: a window around the merger, many at once. `full`: all data, one after the other. `auto`: `batched` "
     "where it is possible.",
     field="mbh.likelihood")
_add("MBH_BATCH_MAX_SIZE", int, 8, "Waveforms in one batch.", field="mbh.batch_max_size", use="cluster")
_add("MBH_RESPONSE_ORDER", int, 8, "Order of the interpolation in the response.", field="mbh.response_order")
_add("MBH_WINDOW_BEFORE_DAYS", float, 90.0,
     "The window begins so many days before the merger.",
     field="mbh.window_before_days")
_add("MBH_WINDOW_AFTER_DAYS", float, 10.0, "And ends so many days after it.", field="mbh.window_after_days")
_add("MBH_WINDOW_PAD_DAYS", float, 4.0,
     "Days at each end of it that are computed and thrown away.",
     field="mbh.window_pad_days")
_add("MBH_WINDOW_MARGIN_DAYS", float, 1.0, "Days around the part that is used.", field="mbh.window_margin_days")
_add("MBH_WINDOW_DECIMATE", int, None,
     "Compute the window with every so many-th point in time. Not set: 2 for data with 2.5 s between two points, "
     "else 1.",
     field="mbh.window_decimate")
_add("MBH_WAVEFORM_DURATION", "seconds, or none", 31558149.763545595 / 12,
     "Length of the waveforms for `full`. `none`: as long as the data.",
     field="mbh.waveform_duration")
_add("MBH_MERGER_TIME_BUFFER", float, 14 * DAY,
     "Also fit black holes that merge up to so many seconds after the end of the data.",
     field="mbh.mbh_merger_time_buffer")
_add("{BRANCH}_PROPOSAL_FRAME", str, {"MBH": "lisa"},
     "Take the steps in the coordinates of LISA (`lisa`) or in those that are sampled (`sampling`).",
     field="mbh.proposal_frame", elsewhere={"addremovemove": "sampling"})
_add("MBH_SKY_MOVE_BOTH_WEIGHT", float, 0.02,
     "Share of the steps that hop to another of the eight similar sky positions.",
     field="mbh.sky_move_both_weight")
_add("MBH_SKY_MOVE_LAT_WEIGHT", float, 0.04,
     "Share of the hops to the other side of the plane of LISA.",
     field="mbh.sky_move_lat_weight")
_add("MBH_SKY_MOVE_LONG_WEIGHT", float, 0.02,
     "Share of the hops by 0, 90, 180 or 270 degrees in this plane.",
     field="mbh.sky_move_long_weight")
_add("{BRANCH}_REJECT_OUTSIDE_BOX", FLAG, {"MBH": 1},
     "Refuse a step whose merger is outside the window that is computed. 0: score what is left of it.",
     use="debug")
_add("MBH_BATCHED_FILL", FLAG, 1, "Also add and subtract the templates in batches.", use="debug")

_section("EMRIs")

_add("EMRI_EPS", float, 1e-5,
     "Modes of the waveform that are weaker than this are left out. Larger is faster and less exact.",
     field="emri.eps")
_add("EMRI_LIKELIHOOD", str, "auto",
     "`direct`: templates straight on the wavelet grid. `full`: through the time domain. `auto`: `direct` where it "
     "is possible.",
     field="emri.likelihood")
_add("EMRI_BATCH_MAX_SIZE", int, 8, "Templates in one batch.", field="emri.batch_max_size", use="cluster")
_add("EMRI_TRAJ_WORKERS", int, 0,
     "Extra processes that compute the orbits. 0: none.",
     field="emri.traj_workers", use="cluster")
_add("EMRI_DIRECT_TABLE", str, None,
     "File with the table of wavelets for `direct`. Not set: one in the folder of the run, or one that all your "
     "runs share, made when it is missing.",
     field="emri.direct_table", use="cluster")
_add("EMRI_DIRECT_RESPONSE", str, "dense",
     "Response for `direct`: `dense` or `spline`.",
     field="emri.direct_response")
_add("EMRI_DIRECT_RESPONSE_GRID", str, "sparse",
     "Where the `dense` response is computed: `sparse`, at the points of the orbit, or `pixels`, at every point of "
     "the grid.")
_add("EMRI_DIRECT_SPARSE_DT", float, 43200.0, "For `sparse`: at most so many seconds between two points.")
_add("EMRI_DIRECT_NUM_M_LAYERS", int, 2, "Layers in frequency on each side of a mode that get a part of it.")
_add("EMRI_DIRECT_PLUNGE_TAPER_S", float, 120.0, "Length of the taper at the plunge, in seconds.")
_add("EMRI_DIRECT_HANDOFF_BOUND", FLAG, 1,
     "Find out quickly, by a bound, whether any mode reaches the last part, where the plunge needs a finer grid. 0: "
     "always compute every mode for that.",
     use="debug")
_add("EMRI_DIRECT_LOOKUP", str, "kernel",
     "Use the table with compiled code (`kernel`) or with Python (`python`).",
     use="debug")
_add("EMRI_DIRECT_LOOKUP_CHUNK", int, 2_000_000, "For `python`: pixels in one batch.", use="cluster")
_add("EMRI_DIRECT_MODE_BLOCK_ELEMS", float, 2e7, "For `python`: numbers in one array.", use="cluster")
_add("EMRI_DIRECT_TAIL_BLOCK_ELEMS", float, 2e7, "Numbers in one array for the last orbits.", use="cluster")
_add("EMRI_TRACER", str, "analytic",
     "How the frequency of a mode is taken from its phase: `analytic`, or `stencil` with differences.",
     use="debug")
_add("EMRI_TRACER_H_FDOT", float, 300.0, "For `stencil`: the step in seconds.", use="debug")
_add("EMRI_TRACER_MAX_ELEMS", float, 6e7, "Numbers in one array of this step.", use="debug")

_section("Stellar-mass binary black holes")

_add("SOBBH_LIKELIHOOD", str, "lookup",
     "`lookup`: templates from a table of wavelets. `chunked`: with a heterodyne in pieces. `full`: through the "
     "time domain.",
     field="sobbh.likelihood")
_add("SOBBH_LOOKUP_TABLE_PATH", str, "",
     "File with the table. Empty: one in the folder of the run, or one that all your runs share, made when it is "
     "missing.",
     field="sobbh.lookup_table_path", use="cluster")
_add("SOBBH_LOOKUP_NUM_M_LAYERS", int, 2,
     "`lookup`: layers in frequency on each side of the signal.",
     field="sobbh.lookup_num_m_layers")
_add("SOBBH_LOOKUP_EVAL_DT", float, 43200.0,
     "`lookup`: seconds between two points of the response.",
     field="sobbh.lookup_eval_dt")
_add("SOBBH_LOOKUP_INTERP", str, "spline",
     "`lookup`: interpolation in the table, `spline`, `cubic` or `linear`.",
     field="sobbh.lookup_interp")
_add("SOBBH_LOOKUP_ROW_BATCH", int, 32,
     "`lookup`: templates in one batch.",
     field="sobbh.lookup_row_batch", use="cluster")
_add("SOBBH_LOOKUP_KERNEL", str, "auto",
     "`lookup`: with compiled code (`kernel`), with Python (`python`), or what is there (`auto`).",
     field="sobbh.lookup_kernel", use="debug")
_add("SOBBH_NT_SUB", int, 32,
     "`chunked`: points in time of a piece. 0: from the length of the data.",
     field="sobbh.nt_sub")
_add("SOBBH_SWEEP_MAX_LAYERS", float, 3.5,
     "`chunked`: layers in frequency that the signal may cross within a piece.",
     field="sobbh.sweep_max_layers")
_add("SOBBH_N_SPARSE", int, 256, "`chunked`: points of the heterodyne in a piece.", field="sobbh.n_sparse")
_add("SOBBH_N_PAD", int, 4, "`chunked`: points that the pieces overlap.", field="sobbh.n_pad")
_add("SOBBH_M_BAND_HALF_WIDTH", int, 3,
     "`chunked`: layers on each side of the signal that count in the likelihood.",
     field="sobbh.m_band_half_width")
_add("SOBBH_FILL_M_BAND_HALF_WIDTH", int, 8,
     "`chunked`: layers on each side that are written when a template is added or subtracted.",
     field="sobbh.fill_m_band_half_width")
_add("SOBBH_CHUNKED_FILL", FLAG, 1,
     "`chunked`: also add and subtract templates this way. 0: through the time domain, half a minute each.",
     use="debug")
_add("SOBBH_GEOM_CACHE", FLAG, 1, "`chunked`: keep the grid on the GPU between two calls.", use="debug")
_add("SOBBH_SINGLE_CALL", FLAG, 1,
     "Score all walkers in one call and not in two halves. Not for the stretch move. In spite of its name it also "
     "holds for black holes and EMRIs.",
     use="debug")
_add("SOBBH_TAYLOR_T3_PATH", str, None,
     "File of the waveform with its eccentric terms. Not set: the one in BBHx.",
     use="debug", package="bbhx")

# ======================================================================================
_section("Galactic binaries: sources, band and priors")

_add("GB_MODE", str, "pe",
     "`pe`: posterior samples, starting at the catalogue. `search`: start without any source.",
     field="gb.mode", elsewhere={"settings": "search"})
_add("VGB_MODE", str, "pe",
     "`search` gives the verification binaries the numbers of steps of a search. No ready-made fit does that.",
     use="debug")
_add("GB_START", str, "truth", "For `pe`: start at the `truth`, or at draws from the `prior`.", field="gb.start")
_add("GB_MIN_FREQ", float, 0.00055,
     "Lower end of the band in which binaries are sampled, in Hz.",
     field="gb.min_freq", elsewhere={"gb_no_fg": 0.00736})
_add("GB_MAX_FREQ", float, 0.022, "Upper end of it.", field="gb.max_freq", elsewhere={"gb_no_fg": 0.00778})
_add("GB_CENTER_FREQ", float, None,
     "Another way to give the band: its centre in Hz, with `GB_N_LAYERS`. It wins over `GB_MIN_FREQ` and "
     "`GB_MAX_FREQ`.",
     field="gb.center_freq")
_add("GB_N_LAYERS", int, None,
     "Width of the band around `GB_CENTER_FREQ`, in layers of the wavelet grid.",
     field="gb.n_layers")
_add("GB_HIGHEST_FREQUENCIES", int, None,
     "A third way: centre it on the binary with the N-th highest frequency of the catalogue.",
     field="gb.highest_frequencies")
_add("DATA_BAND_LAYERS", int, None,
     "Keep only so many layers of the data on each side of the band of the binaries, to save memory. Not in "
     "`all_sources`.",
     field="gb.data_band_layers")
_add("GB_DOMAIN", str, "wdm", "`wdm`: the wavelet grid. `fd`: the frequency domain.")
_add("GB_FD_BANDWIDTH", float, None, "For `fd`: width of the band in Hz.", field="gb.fd_bandwidth")
_add("GB_SUBTRACT_NEIGHBORS", bool, False,
     "Take binaries of the catalogue just outside the band out of the data.",
     field="gb.subtract_neighbors")
_add("GB_SUBTRACT_OUT_OF_BAND", bool, False,
     "Take every binary of the catalogue outside the band out of the data.",
     field="gb.subtract_out_of_band")
_add("GB_SUBTRACT_BUFFER_LAYERS", int, 8,
     "Layers beyond the data in which such binaries are taken out too, because their signals reach into it.")
_add("GB_NLEAVES_MAX", int, None,
     "Places for binaries in each walker. Not set: twice the number in the catalogue, at most `GB_NLEAVES_MAX_CAP`.",
     field="gb.nleaves_max")
_add("GB_NLEAVES_MAX_CAP", int, 20000, "See `GB_NLEAVES_MAX`.", field="gb.nleaves_max_cap")
_add("GB_USE_CHIRP_MASS", bool, True,
     "Sample the chirp mass and not the frequency derivative.",
     field="gb.use_chirp_mass")
_add("GB_USE_ASTROPHYSICAL_F0_MC_PRIOR", bool, True,
     "Prior of frequency and chirp mass from a model of the Galaxy. No: both uniform.",
     field="gb.use_astrophysical_f0_mc_prior")
_add("GB_FDOT_ASTRO_RATIO_MAX", float, 5.0,
     "The frequency derivative may differ from that of gravitational waves alone by this factor: fdot = fdot_gw (1 "
     "+ r), with r between minus and plus this.",
     field="gb.fdot_astro_ratio_max")
_add("GB_TWO_GROUP_PRIOR", bool, False,
     "One prior for frequency, chirp mass and r with two groups: detached binaries and binaries with mass transfer.",
     field="gb.two_group_prior")
_add("GB_TWO_GROUP_STEP_FRACTION", float, 0.2, "With it: share of the steps that go from one group to the other.")
_add("GB_USE_GALAXY_PRIOR", bool, True,
     "Prior of distance and sky position from a model of the Galaxy. No: uniform.",
     field="gb.use_galaxy_prior")
_add("GB_OPT_SNR_LIMIT", float, 5.0,
     "Smallest optimal SNR of a binary. It belongs to the prior.",
     elsewhere={"recipe, in a search": 8.0})
_add("GB_OPT_SNR_LIMIT_SEARCH", float, None,
     "The same for the operators of a search. Not set: `GB_OPT_SNR_LIMIT`, or 8.")
_add("GB_OPT_SNR_LIMIT_PE", float, None,
     "The same for the operators that take posterior samples. Not set: `GB_OPT_SNR_LIMIT`, or 5.")
_add("GB_SNR_REJ_DETECTED", FLAG, 0, "Also refuse binaries whose SNR measured in the data is below the limit.")

_section("Galactic binaries: operators")

_add("GB_PE_MOVES_STRICT", FLAG, 0,
     "Operators with `pe` in their name take right posterior samples also in a fit in search mode.",
     elsewhere={"settings": 1})
_add("GB_SEARCH_IN_MODEL", bool, True,
     "In a search, an operator with steps only, before the one that removes binaries.",
     field="gb.search_in_model")
_add("GB_SEARCH_PRIOR_REMOVAL", bool, True,
     "In a search, an operator that removes binaries.",
     field="gb.search_prior_removal")
_add("GB_SEARCH_PRIOR_REMOVAL_ONLY", bool, True,
     "This operator only removes them. No: it also draws new ones from the prior.",
     field="gb.search_prior_removal_only")
_add("GB_SEARCH_RJ_REPLACE", bool, False,
     "In a search, an operator that puts a new binary in the place of an old one.",
     field="gb.search_rj_replace")
_add("GB_PE_RJ_REPLACE", bool, False, "The same while posterior samples are taken.", field="gb.pe_rj_replace")
_add("GB_RIDGE_GIBBS", FLAG, 1,
     "Steps along the line on which distance, chirp mass and frequency derivative change together and the signal "
     "stays the same.")
_add("GB_RIDGE_GIBBS_LEAF_FRACTION", float, 1.0, "Share of the binaries that it moves in each iteration.")
_add("{BRANCH}_RJ_FLIP_FRACTION", float, None,
     "Share of the places for binaries at which a birth or a death is tried in one round, for every operator. Not set: "
     "one of the next two.",
     of=BINARIES)
_add("GB_SEARCH_RJ_FLIP_FRACTION", float, 0.2, "The same for the operators of a search.")
_add("GB_PE_RJ_FLIP_FRACTION", float, 0.2, "The same for the operators that take posterior samples.")
_add("GB_PE_RJ_DRAW_ONE", FLAG, 0,
     "While posterior samples are taken, draw one of the birth operators in each iteration. 0: all of them run.")
_add("GB_PE_RJ_FSTAT_FRACTION", float, 0.8, "With it: chance of births from the map of the F-statistic.")
_add("GB_PE_RJ_WARM_FRACTION", float, 0.0, "Chance of births from the warm start.")
_add("GB_PE_RJ_PARA_FRACTION", float, 0.0,
     "Chance of births from `GB_PARA_SEARCH`. What is left goes to births from the prior.")
_add("GB_PE_RJ_FSTAT_RESIDUAL_SPLIT", float, 0.5,
     "There are two such maps. Share of the one on the residual, without the binaries that are already there. The "
     "rest is the map of the whole Galaxy.")
_add("GB_PE_EXTRINSIC_DRAW", bool, True,
     "Births from the map draw phase, inclination and polarization around their best values. No: they take the best "
     "values, which is not exact.",
     field="gb.pe_extrinsic_draw")
_add("GB_PE_EXTRINSIC_SIGMA_GEOM", float, 2.0, "Width of these draws, times 1/SNR.")
_add("GB_PE_EXTRINSIC_FLOOR_EPS", float, 0.05, "Share of them that is uniform.")
_add("GB_RJ_PHASE_MAXIMIZE", FLAG, 0,
     "Births take the best phase. Only for a search.",
     elsewhere={"gb_no_fg, in a search with `gb_no_fg`": 1})
_add("GB_RJ_AMP_MAXIMIZE", FLAG, 0, "Births take the best amplitude. Only for a search.")
_add("GB_PE_PHASE_MAXIMIZE", FLAG, 0,
     "Let births take the best phase while posterior samples are taken. The samples are then wrong. For tests.",
     use="debug")
_add("GB_RJ_FSTAT_DIST_BIRTH", FLAG, None,
     "Births draw the distance around the best one of the F-statistic, and not from the prior. Not set: each operator "
     "as it was built.")
_add("GB_RJ_SNR_TRUNC_DIST", FLAG, 1, "With it: do not draw distances at which the SNR would be below the limit.")
_add("GB_RJ_GROUPED_INMODEL", FLAG, 1,
     "Try all births and deaths of a round first, and then take steps with all binaries together. 0: in turns.")
_add("GB_RJ_DIRECT_BATCH", FLAG, 1,
     "With it: in batches of a fixed size. 0: in rounds, until the steps have converged; the searches need that.")
_add("GB_RJ_LIVE_CAP_PICK", FLAG, 1,
     "With a limit on the number of binaries: look at the limit again when a place is chosen.")
_add("GB_RJ_SKIP_CAPPED", FLAG, 1,
     "With such a limit, and without `GB_RJ_LIVE_CAP_PICK`: try no birth where it is reached.")

_section("Galactic binaries: steps")

_add("{BRANCH}_NUM_REPEAT_PROPOSALS", int, {"GB": 25, "VGB": 1},
     "Steps of each binary in one call of an operator.",
     field="{branch}.num_repeat_proposals")
_add("{BRANCH}_INMODEL_REPEATS_NEWBORN", int, None,
     "Steps of a binary that was just born. Not set: 200 in a search, else `NUM_REPEAT_PROPOSALS`.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_REPEATS_SURVIVOR", int, None,
     "Steps of every other binary after the births and deaths. Not set: 25 in a search, else "
     "`NUM_REPEAT_PROPOSALS`.",
     of=BINARIES)
_add("GB_INMODEL_PROPOSAL", str, "observable",
     "`observable`: steps in what the data measure. `legacy`: steps in the sampled parameters.")
_add("GB_INMODEL_OBSERVABLE_BASIS", FLAG, None,
     "An older way to say that: 1 is `observable`, 0 is `legacy`. It wins.")
_add("VGB_INMODEL_PROPOSAL", str, "observable",
     "The same for the verification binaries: `observable`, `eigen` (along the axes of the information matrix) or "
     "`stretch`.")
_add("{BRANCH}_INMODEL_OBSERVABLE_EIGEN", str, "axis",
     "For `observable`: `axis`, one axis of the information matrix in each step; `full`, all at once; `off`, each "
     "parameter with a width of its own.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_OBSERVABLE_JUMP", float, 1.0,
     "For `observable`: factor on the length of the steps.",
     of=BINARIES)
_add("GB_INMODEL_OBSERVABLE_EIGEN_SMAX", float, 10.0,
     "For `axis` and `full`: a step along an axis gets at most this much longer than the step without the "
     "information matrix.")
_add("GB_INMODEL_OBSERVABLE_SHEAR", float, 0.5,
     "For `observable`: the frequency is taken at this part of the observation; 0.5 is the middle.")
_add("GB_INMODEL_OBSERVABLE_MC_STEP", float, 0.05,
     "For `observable`: step of the chirp mass, as a share of its prior range.")
_add("GB_INMODEL_OBSERVABLE_FIBER_WEIGHT", float, 0.0,
     "For `observable`: share of the steps along the line on which the signal stays the same. 0: `GB_RIDGE_GIBBS` "
     "does that.")
_add("{BRANCH}_JUMP_FACTOR", float, None,
     "For `legacy`: factor on the length of the steps. Not set: as the operator says.",
     of=("GB",))
_add("{BRANCH}_STRETCH_PROBABILITY", float, None,
     "Share of stretch moves among the steps. Not set: as the operator says. It also holds for the verification "
     "binaries.",
     of=("GB",))
_add("GB_INMODEL_EIGEN_AXIS", FLAG, 0, "For `legacy`: one axis of the information matrix in each step.")
_add("GB_INFOMAT_PER_BLOCK", bool, True,
     "Build the information matrix for the binaries of each batch. No: one table for all, from the cold chain.",
     field="gb.infomat_per_block", elsewhere={"steps": 0})
_add("GB_CHOL_CACHE", bool, True,
     "Keep the information matrix of a binary from one call to the next.",
     field="gb.chol_cache", elsewhere={"chol_cache": 0})
_add("GB_CHOL_CACHE_EVERY", int, 40, "With it: build all matrices again after so many calls.")
_add("GB_CHOL_CACHE_TOL", float, 5.0,
     "With it: a binary without a number is found again by its parameters, when they are within so many widths.")
_add("GB_CHOL_CACHE_WINDOW", int, 32, "With it: how many neighbours in frequency are looked at for that.")
_add("GB_CHOL_CACHE_BATCH", int, 4096, "With it: matrices in one batch.", use="cluster")
_add("GB_CHOL_CACHE_UID", FLAG, 1, "With it: every binary has a number, by which it is found again.", use="debug")
_add("GB_DOPPLER_JUMP_EVERY", int, 0,
     "In a search: one in so many steps jumps to another sky position with the same Doppler shift. 0: never.")
_add("GB_DOPPLER_SKY_SCALE", float, 0.5, "With it: length of these jumps, in radians.")
_add("GB_BAND_WINDOW_STRICT", FLAG, 1,
     "A step stays in the sub-band of its binary. 0: the older code, with an error of units, where it could go "
     "almost anywhere.",
     use="debug")
_add("GB_INMODEL_POOL_AT_CAP", FLAG, 1,
     "With a limit on the number of binaries: binaries where it is reached take steps too.")
_add("GB_INMODEL_ACCEPT_KERNEL", FLAG, 0, "Accept or refuse the steps in compiled code.", use="debug")

_section("Galactic binaries: steps until convergence, for the searches")

_add("{BRANCH}_INMODEL_CONVERGE", str, "off",
     "`on`: a binary takes steps until its log-likelihood no longer rises. `observe`: only log it. `off`: the fixed "
     "number of steps.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_CLASSES", "names", "newborn",
     "Which binaries: `newborn`, or `newborn,mature` for all.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_ITERS", int, 100,
     "Converged: it did not rise by `_DLL` in so many steps.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_ITERS_SURVIVOR", int, 0, "The same for `mature`. 0: as `_ITERS`.", of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_DLL", float, None,
     "How much it has to rise to go on. Not set: half of `GB_LEAF_CAP_NDIM`, which is 4.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW", FLAG, 0, "Scale it with the number of steps.", of=BINARIES)
_add("INMODEL_CONVERGE_DLL_SCALE_WITH_WINDOW", FLAG, 0, "The same for all branches.")
_add("{BRANCH}_INMODEL_CONVERGE_MAX", int, 0, "At most so many steps. 0: four times the fixed number.", of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_STOP_FRAC", float, 0.5,
     "A batch ends when this share of its sub-bands has converged.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_GATE_FRAC", float, 0.5,
     "A sub-band has converged when this share of its temperatures has, from the coldest on.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_GATE_RUNGS", int, None, "The same as a number of temperatures. It wins.", of=BINARIES)
_add("{BRANCH}_INMODEL_CONVERGE_REFILL", bool, True,
     "Put waiting binaries in the places of those that have converged.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_POST_GATE_NEWBORN", int, 100,
     "After that, the other temperatures take so many more steps.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_POST_GATE_SURVIVOR", int, 0, "The same for binaries that were not just born.", of=BINARIES)
_add("{BRANCH}_INMODEL_GROUP", bool, False,
     "Repeat an operator with steps only until each walker has converged in each sub-band.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_GROUP_ITERS", int, 3, "Converged: no rise by `_DLL` in so many rounds.", of=BINARIES)
_add("{BRANCH}_INMODEL_GROUP_DLL", float, None,
     "How much it has to rise to go on. Not set: as for a single binary.",
     of=BINARIES)
_add("{BRANCH}_INMODEL_GROUP_MAX_PASSES", int, 20, "At most so many rounds.", of=BINARIES)
_add("{BRANCH}_INMODEL_GROUP_SCALE", str, "flat",
     "`flat`: the same `_DLL` everywhere. `per_source`: times the number of binaries.",
     of=BINARIES)

# ======================================================================================
_section("Galactic binaries: exchange between temperatures")

_add("GB_LADDER_RATIO", float, 1.2,
     "Ratio of two neighbouring temperatures in a block `GBSettings` that is set up by itself. The ready-made fits "
     "do not use it.")
_add("GB_TEMPER_EVERY_PROPOSES", int, 1,
     "Exchange temperatures after every so many-th call of an operator that takes posterior samples.")
_add("GB_TEMPER_ALL_MOVES", FLAG, 1,
     "In a search, exchange in all operators with births and deaths, not in one of them.")
_add("GB_TEMPER_ON_REMOVAL", FLAG, 1,
     "Without `GB_TEMPER_ALL_MOVES`: exchange in the operator that removes binaries, which is the last one.")
_add("{BRANCH}_RUN_FANCY_TEMPERING", FLAG, None,
     "0: no exchange between different walkers. Not set: as the operator says.",
     of=BINARIES)
_add("{BRANCH}_TEMPER_VERTICAL", bool, False, "Also exchange within a walker, after each step.", of=BINARIES)
_add("{BRANCH}_TEMPER_CELL_ORDER", str, "band",
     "With it: put the temperatures of a sub-band next to each other in the memory (`band`), so that they can be "
     "exchanged, or those with most binaries first (`count`).",
     of=BINARIES, use="debug")
_add("{BRANCH}_VERTICAL_ADAPT_LADDER", "auto, 1 or 0", "auto",
     "Adapt the temperatures with the exchange within a walker. `auto`: when there is no other exchange.",
     of=BINARIES)
_add("GB_TEMPER_VERT_ADAPT_EVERY", int, 1, "With it: adapt after so many batches. 0: never within a call.")
_add("GB_TEMPER_ALL_RUNGS", bool, False,
     "With `GB_TEMPER_VERTICAL`: exchange all temperatures of a sub-band, and not only those that took a step.")
_add("GB_TEMPER_VERTICAL_AT_REFIT", bool, False,
     "With `GB_TEMPER_VERTICAL`: exchange only in steps in which the reference of the heterodyne is renewed.")
_add("GB_VERT_EXACT_PRICE", bool, False,
     "With `GB_TEMPER_VERTICAL`: compute the likelihood of each exchange without the heterodyne.")
_add("GB_TEMPER_SKIP_SHUTOFF_BANDS", FLAG, 0, "No exchange in sub-bands that a search has closed.")
_add("GB_TEMPER_SKIP_EMPTY", FLAG, 1, "Do not load sub-bands without binaries for the exchange.", use="debug")
_add("GB_TEMPER_COMPACT_ROWS", FLAG, 0, "Leave them out of the batches. Faster, same result.", use="cluster")
_add("GB_TEMPER_CENSUS_HOIST", FLAG, 0,
     "Count the binaries once and not for every batch. Faster, same result.",
     use="cluster")
_add("GB_TEMPER_BATCH_PERMS", FLAG, 0,
     "Draw the order of the walkers for all sub-bands at once. Faster, with other random numbers.",
     use="cluster")
_add("GB_TEMPER_PRELOAD_CELLS", int, 1200, "Sub-bands, times temperatures, in one batch.", use="cluster")

_section("Galactic binaries: sub-bands")

_add("GB_SUBBAND_DIVISOR", int, 8, "Sub-bands in each layer of the wavelet grid.", field="gb.subband_divisor")
_add("GB_BAND_EDGES_MODE", str, "uniform",
     "`uniform`: sub-bands of the same width. `get_n`: each as narrow as the signals allow.",
     field="gb.band_edges_mode")
_add("GB_BAND_TARGET_COUNT", int, 0,
     "For `get_n`: join sub-bands until there are about so many. 0: do not.",
     field="gb.band_target_count")
_add("GB_BAND_MIN_LAYERS", float, None, "Has no effect any more.", field="gb.band_min_layers")
_add("{BRANCH}_BAND_UNIT_STRIDE", int, {"GB": 9, "VGB": None},
     "Every so many-th sub-band is worked on at the same time. Their signals must not overlap. Verification "
     "binaries, not set: as `GB_BAND_UNIT_STRIDE`, or 2 for `VGB_BAND_EDGES_MODE=preset`.",
     field="{branch}.band_unit_stride")
_add("{BRANCH}_BAND_UNIT_START_PER_WALKER", bool, False, "Each walker begins with other sub-bands.", of=BINARIES)
_add("{BRANCH}_BAND_UNIT_DIR_PER_WALKER", bool, False,
     "Each walker goes up or down through them, at random.",
     of=BINARIES)
_add("GB_ORTHO_SEP_FACTOR", float, 1.0,
     "Distance that is asked for between the signals of two sub-bands that are worked on together, times their "
     "width.")
_add("GB_N_SUBBANDS", int, 1024,
     "Sub-bands, times walkers and temperatures, in the memory of the GPU at once. More is faster and needs more "
     "memory.",
     field="gb.n_subbands", use="cluster")
_add("GB_WDM_BAND_SLAB_LAYERS", int, 0,
     "Layers of data that are kept for each of them. 0: as many as needed.",
     field="gb.wdm_band_slab_layers", use="cluster")
_add("GB_WDM_SLAB_GUARD_LAYERS", int, 0,
     "Extra layers on each side, when that is 0.",
     field="gb.wdm_slab_guard_layers", use="cluster")
_add("GB_SLAB_SUPPORT_CHECK", FLAG, 1, "Stop when they are too few for the signals.", use="debug")

_section("Galactic binaries: map of the F-statistic, from which births are drawn")

_add("GB_FSTAT_FIT_IN_MOVE", bool, True,
     "Make the map during the run, from the residual.",
     field="gb.fstat_fit_in_move")
_add("GB_FSTAT_REFIT_EVERY", int, 2,
     "Make a new map after so many iterations. 0: only one.",
     field="gb.fstat_refit_every")
_add("GB_FSTAT_REFIT_EVERY_PE", int, 150, "The same while posterior samples are taken, for the map of the residual.")
_add("GB_FSTAT_REFIT_EVERY_PE_GB_FREE", int, 0, "The same for the map of the whole Galaxy. 0: only one.")
_add("GB_FSTAT_FIT_DIR", str, "",
     "Folder for the maps. Empty: `gb_fstat_fit` beside the store.",
     field="gb.fstat_fit_dir", use="cluster")
_add("GB_FSTAT_SEARCH_REF", str, "rotate",
     "Whose residual the map of a search is made from: `rotate`, each walker in turn, or `min`, the one with the "
     "lowest log-likelihood.")
_add("GB_FSTAT_PE_REF", str, "random", "The same for posterior samples: `random`, `rotate`, `min` or `max`.")
_add("GB_FSTAT_PE_REF_SEED", int, 0, "Seed for `random`.")
_add("GB_FSTAT_FIT_WALKERS", int, 1, "Number of walkers whose residuals go into one map.")
_add("GB_FSTAT_GB_FREE", FLAG, 1,
     "Put the binaries back into the residual before the map is made. The operators that work on the residual do not "
     "do that.")
_add("GB_FSTAT_FIT_PER_MOVE", FLAG, 0, "A map for each operator. 0: operators of the same kind share one.")
_add("GB_FSTAT_FORCE_REFIT", FLAG, 0, "Make a new map when a run is continued, once.")
_add("GB_FSTAT_KEEP_NODES", FLAG, None,
     "Keep the values of the map in memory. Not set: only when an operator needs them.",
     use="cluster")
_add("FSTAT_PEAK_MIN_SNR", float, 8.0,
     "Smallest SNR of a peak that is used. The stages of the staged run have their own.")
_add("FSTAT_PEAK_MIN_F", float, None,
     "The same as a value of the F-statistic, which is SNR squared, over 2. Counts only when `FSTAT_PEAK_MIN_SNR` "
     "is not set.")
_add("GB_FSTAT_PEAK_MIN_SNR_PE_GB_FREE", "a number, or none", 6.5,
     "The same for the map of the whole Galaxy, while posterior samples are taken. `none`: as in the stage.")
_add("FSTAT_PEAK_MIN_SNR_COARSE", float, None,
     "The same with `GB_SEARCH_STAGE_PER_WALKER`, for a walker in the first part. Not set: `FSTAT_PEAK_MIN_SNR`.")
_add("FSTAT_PEAK_MIN_SNR_FINE", float, 6.25, "And in the second part.")
_add("FSTAT_PEAKS_PER_BAND", int, 200, "At most so many peaks in each sub-band.")
_add("FSTAT_PEAKS_TO_FIT", int, None, "At most so many peaks in all. Not set: no limit.")
_add("FSTAT_PEAK_HALF_MHZ", float, 2.5e-3, "Half of the width of the box around a peak, in mHz.")
_add("FSTAT_PEAK_WEIGHTING", str, "fstat", "`fstat`: stronger peaks get more births. `equal`: all the same.")
_add("FSTAT_PEAK_WEIGHT_ALPHA", float, 0.5,
     "For `fstat`: births go with the F-statistic to this power. 0.5 is with the SNR.")
_add("FSTAT_PEAK_WEIGHT_ALPHA_LATE", float, 0.25, "The same for later maps.")
_add("FSTAT_PEAK_WEIGHT_ALPHA_AFTER_EPOCH", int, 1, "These are the maps after so many.")
_add("FSTAT_PEAK_WEIGHT_CELLS", int, 1,
     "Every sub-band is divided into so many parts, and each part with a peak gets the same number of births. 0: no "
     "such rule.")
_add("FSTAT_FLOOR_EPS", float, 0.1, "Share of the births that are uniform.")
_add("FSTAT_COMB_WEIGHT", float, 0.3, "Share of the births from the first, coarse map of the frequencies.")
_add("FSTAT_F0_SPACING_MHZ", float, None, "First map: distance of two frequencies, in mHz. Not set: half of 1/Tobs.")
_add("FSTAT_COMB_MC", float, None, "First map: the chirp mass. Not set: the middle of its range.")
_add("FSTAT_COMB_NSKY", int, None, "First map: number of sky positions. Not set: more at higher frequencies.")
_add("FSTAT_COMB_NSKY_MIN", int, 16, "At least so many.")
_add("FSTAT_COMB_NSKY_MAX", int, 512, "At most so many.")
_add("FSTAT_SKY_VC", float, None,
     "Speed over the speed of light that decides how many are needed. Not set: `FSTAT_COMB_SKY_VC`.")
_add("FSTAT_COMB_SKY_VC", float, 1e-4, "See `FSTAT_SKY_VC`. 1e-4 is the speed of the Earth around the Sun.")
_add("FSTAT_N_F0", int, None,
     "Second map, in the box of a peak: number of frequencies. Not set: from the length of the data.")
_add("FSTAT_N_MC", int, None,
     "With `FSTAT_FDOT_AXIS=0`: number of chirp masses. Not set: from the length of the data.")
_add("FSTAT_N_ALPHA", int, 8,
     "Number of right ascensions. If it is set, the number of sky positions is no longer adapted.")
_add("FSTAT_N_SINDELTA", int, 8, "The same for the declination.")
_add("FSTAT_N_PER_AXIS", int, None, "One number for all axes that have none of their own.")
_add("FSTAT_STAGEB_SKY_ADAPT", FLAG, 1, "More sky positions at higher frequencies.")
_add("FSTAT_STAGEB_NSKY_MIN", int, 64, "At least so many.")
_add("FSTAT_STAGEB_NSKY_MAX", int, 512, "At most so many, for the memory. 0: no limit.")
_add("FSTAT_STAGEB_GROUP_MAX_GB", float, 8.0,
     "Memory for the peaks that are computed together, in GB.",
     use="cluster")
_add("FSTAT_GRID_MEM_MB", float, None, "Memory for one batch of it, in MB. Not set: all at once.", use="cluster")
_add("FSTAT_FDOT_AXIS", FLAG, 1, "The third axis is the frequency derivative. 0: the chirp mass.")
_add("FSTAT_FDOT_RATIO_MAX", float, None,
     "Its range, as in `GB_FDOT_ASTRO_RATIO_MAX`. Not set: as the prior of the fit.",
     elsewhere={"fstat_gridfit, for the table of `GB_FSTAT_CTR_MODE`": 5.0})
_add("FSTAT_MC_MIN", float, 0.01, "Smallest chirp mass.")
_add("FSTAT_MC_ETA", float, 1.0,
     "Distance of two points on the third axis: so many 1/(pi Tobs^2) in the frequency derivative.")
_add("FSTAT_MC_GROUPING", FLAG, 1,
     "Compute peaks together that need about the same number of points on the third axis.",
     use="cluster")
_add("FSTAT_BATCH", int, 4096, "Templates in one batch.", use="cluster")
_add("FSTAT_CKPT_SECS", float, 300.0, "Save the unfinished map after so many seconds.", use="cluster")
_add("FSTAT_USE_SIGHET", FLAG, 1, "Compute the map with the signal heterodyne. 0: slower, without it.")
_add("FSTAT_SIGHET_MULTIDEV", "0, 1 or check", 0,
     "With it: use all GPUs of the rank. `check`: compare with one GPU.",
     use="cluster")
_add("FSTAT_SIGHET_REF_SPACING_HZ", float, None, "With it: distance of two references in Hz. Not set: from the grid.")
_add("FSTAT_SIGHET_REF_BLOCK", int, 512, "With it: references in memory at once.", use="cluster")
_add("FSTAT_PEAK_SAMPLING", str, "grid",
     "Births from the `grid`, or from a mixture of Gaussians (`gmm`).",
     package="scripts in scripts/fstat_proposal")
_add("FSTAT_FIT_GMM", int, 0, "Fit this mixture.", package="scripts in scripts/fstat_proposal")
_add("FSTAT_GMM_SAMPLES", int, 4096, "Draws for the fit.", package="scripts in scripts/fstat_proposal")
_add("FSTAT_GMM_MAX_COMP", int, 12,
     "At most so many Gaussians for a peak.",
     package="scripts in scripts/fstat_proposal")
_add("FSTAT_PLOT_PEAKS", int, 2, "Plot so many peaks.", package="scripts in scripts/fstat_proposal")
_add("GB_FSTAT_CTR_MODE", str, "epoch",
     "Best distance, phase and orientation for a birth: `epoch`, from a table made with the map, or `unit`, "
     "computed for each batch.")
_add("GB_RJ_BIRTH_CTR_MODE", str, "auto",
     "`perrow`: compute them for each birth. `table`: take the table. `auto`: `perrow` in a search.")
_add("GB_FSTAT_CTR_SMEAR", float, None,
     "Widen the draw of the distance by this factor. Not set: 2 with the table, else 1.5.")
_add("GB_FSTAT_CTR_MAX_NODES", int, 1_000_000, "Largest size of the table.", use="cluster")
_add("GB_FSTAT_CTR_BATCH", int, 4096, "Births in one batch of this step.", use="cluster")
_add("GB_FSTAT_CTR_AUDIT", int, 0,
     "Compare the table with an exact computation for so many births. 1 means 4096.",
     use="debug")
_add("GB_FSTAT_PERROW_UNIT_CACHE", FLAG, 1,
     "For `perrow`: compute them once for each batch of sub-bands.",
     use="debug")
_add("GB_RJ_FSTAT_CTR_HOIST", FLAG, 1, "Compute them before the births are tried, all together.", use="debug")
_add("GB_FSTAT_BIRTH_RATIO_TIGHT", FLAG, 1, "Births take the frequency derivative of the map. 0: from the prior.")
_add("GB_FSTAT_BIRTH_RATIO_PHASE", float, 6.283185307179586,
     "With it: width of this draw, as the phase in radians that it changes over the observation.")
_add("GB_FSTAT_BIRTH_RATIO_EPS", float, 0.1, "With it: share from the prior.")
_add("GB_FSTAT_BIRTH_RATIO_WMIN", float, 0.05, "With it: smallest width.")
_add("GB_FSTAT_NM_MULTIDEV", "0, 1 or check", 1,
     "Use all GPUs of the rank for this. `check`: compare with one GPU.",
     use="cluster")
_add("GB_FSTAT_NM_LANE_WEIGHTS", "numbers, with commas", None, "Share of each GPU. Not set: equal.", use="cluster")
_add("GB_FSTAT_FOLD", FLAG, 1, "A faster kernel for the F-statistic. Read when lisatools is imported.", use="debug")
_add("GB_FSTAT_ORBIT_CACHE", FLAG, 1,
     "Interpolate the orbits for the F-statistic, as the likelihood does. Read when lisatools is imported.",
     use="debug")

_section("Galactic binaries: warm start from an earlier run")

_add("GB_WARM_START_COMPONENTS", str, "",
     "File with a mixture of Gaussians that was fitted to an earlier run. Births are drawn from it. Empty: no warm "
     "start.",
     field="gb.warm_start_components")
_add("GB_WARM_START_SOURCE_STORE", str, "",
     "Store of the earlier run. If the file above is missing, it is made from it.")
_add("GB_WARM_START_SOURCE_TOBS", float, 7776000.0, "Length of the data of the earlier run, in seconds.")
_add("GB_WARM_START_LAST_K", int, 10, "Take the last so many rows of its store.")
_add("GB_WARM_START_BUILD_TIMEOUT", float, 7200.0, "Stop when this takes longer than so many seconds.", use="cluster")
_add("GB_WARM_START_REFEREE_BACKEND", str, "cpu", "Where the overlaps for it are computed.", use="cluster")
_add("GB_WARM_START_REFEREE_CHUNK_GB", float, 1.0, "Memory for one batch of them, in GB.", use="cluster")
_add("GB_WARM_START_WEIGHT", float, None, "Has no effect.", field="gb.warm_start_weight")
_add("GB_WARM_START_FLOOR_EPS", float, 0.05, "Share of these births that is uniform.")
_add("GB_WARM_START_P_FLOOR", float, 0.0, "Give each Gaussian at least this weight.")
_add("GB_WARM_START_CIRC_IMAGES", int, 3,
     "For the density of the angles, count so many full turns on each side. Only while posterior samples are taken.")
_add("GB_WARM_START_F0_WINDOW_DF", float, 10.0,
     "For the density, look only at Gaussians within so many 1/Tobs in frequency.")
_add("GB_WARM_START_LOGPDF_MAX_BYTES", int, 1 << 30, "Memory for one batch of the density, in bytes.", use="cluster")
_add("GB_WARM_SELF", bool, True,
     "During the run, fit the mixture again to the last rows of this run.",
     field="gb.warm_self")
_add("GB_WARM_SELF_EVERY_SEARCH", int, 1,
     "In a search: after so many rows. 0: never.",
     field="gb.warm_self_every_search")
_add("GB_WARM_SELF_EVERY_PE", int, 25,
     "While posterior samples are taken: after so many rows.",
     field="gb.warm_self_every_pe")
_add("GB_WARM_SELF_LAST_K", int, 50, "Use the last so many rows.", field="gb.warm_self_last_k")
_add("GB_WARM_SELF_AT_ENTRY", bool, True,
     "Do it when the operator begins. No: on the rank that saves, after a save.",
     field="gb.warm_self_at_entry")
_add("GB_WARM_SELF_ADOPT_LAG", bool, True,
     "The operator that made a new fit still draws from the one before.",
     field="gb.warm_self_adopt_lag")
_add("GB_WARM_SELF_SPLIT_SEARCH", "three weights", "0.5,0,0.5",
     "In a search: shares of births from the earlier run, from this run, and from this run without the binaries "
     "that every walker has.",
     field="gb.warm_self_split_search")
_add("GB_WARM_SELF_SPLIT_PE", "three weights", "1,1,1",
     "The same while posterior samples are taken.",
     field="gb.warm_self_split_pe")
_add("GB_WARM_SELF_CONSENSUS", float, 0.95,
     "Every walker has a binary when it is in more than this share of the samples.",
     field="gb.warm_self_consensus")
_add("{OLD}", float, None,
     "Has no effect any more. Use `GB_WARM_SELF_SPLIT_SEARCH` and `GB_WARM_SELF_SPLIT_PE`.",
     of=("GB_WARM_SELF_FRACTION", "GB_WARM_SELF_FRACTION_SEARCH"))

# ======================================================================================
_section("Searches: a limit on the number of binaries")

_add("GB_LEAF_CAP_START", int, None,
     "First limit on the number of binaries of a walker in each part of the band. It rises during the search. Not "
     "set: no limits.",
     elsewhere={"gb_no_fg, in a search with `gb_no_fg`": 1})
_add("GB_LEAF_CAP_MIN_ITERS", int, 3,
     "The limit of a part rises when the log-likelihood did not improve there for so many iterations.")
_add("GB_LEAF_CAP_LL_IMPROVE", FLAG, 1,
     "This rule. 0: an older one, which compares with the scatter of the log-likelihood.",
     elsewhere={"recipe, with `GB_LEAF_CAP_ITER_ONLY=1`": 0})
_add("GB_LEAF_CAP_NDIM", float, 8.0, "An improvement is half of this, the number of parameters of a binary.")
_add("GB_LEAF_CAP_LL_NSIGMA", float, 3.0, "For the older rule: how many widths of the scatter.")
_add("GB_LEAF_CAP_OCCUPANCY", FLAG, 1, "For the older rule: the limit has to be reached before it rises.")
_add("GB_LEAF_CAP_ITER_ONLY", bool, False,
     "Raise the limits after `GB_LEAF_CAP_MIN_ITERS` iterations, whatever happens.",
     field="gb.leaf_cap_iter_only")
_add("GB_LEAF_CAP_PER_WALKER", bool, False, "Limits of its own for each walker.", field="gb.leaf_cap_per_walker")
_add("GB_LEAF_CAP_REQUIRE_IMPROVEMENT", FLAG, 0, "Begin to count the iterations when a part has improved once.")
_add("GB_LEAF_CAP_ENGAGE_TOL", float, 0.1, "With it: what counts as improved.")
_add("GB_LEAF_CAP_ALL_WALKERS", FLAG, 0,
     "Raise a limit only when no walker improves any more, and not only the best one.")
_add("GB_CAP_DIVISOR", int, 1, "Parts in each sub-band that have a limit.", field="gb.cap_divisor")
_add("GB_CAP_STAGGER", bool, True, "Shift the parts by half a width against the sub-bands.", field="gb.cap_stagger")
_add("GB_CAP_OVERLAP_FRAC", float, 0.0,
     "Share of its width that a part overlaps with the next.",
     field="gb.cap_overlap_frac")
_add("GB_CAP_CELL_MAX", int, 0, "No limit rises above this. 0: `GB_NLEAVES_MAX`.")
_add("GB_CAP_DRIFT_GATE", FLAG, 1, "Steps must not bring a binary into a part where the limit is reached.")
_add("GB_CAP_DRIFT_GATE_EDGE_LEAK", FLAG, 0, "Keep this rule also when the parts are the sub-bands.")
_add("GB_CAP_INMODEL_HEADROOM", int, 2, "But so many more than the limit may come by steps.")
_add("GB_CAP_DEST_BAND", FLAG, 1, "Take the limit at the new frequency. 0: at the old one.", use="debug")
_add("GB_CAP_TEMPER_GATE", FLAG, 1, "The limits also hold when temperatures are exchanged.")
_add("GB_CAP_LL_SOURCE", str, "auto",
     "Log-likelihood of a part from the `residual`, or from the binaries (`source`). `auto`: from the residual "
     "where the grid is fine enough.")
_add("GB_SEARCH_CAP_QUIESCENT", FLAG, 1, "The search does not end while a limit is about to rise.")
_add("GB_SEARCH_CAP_HEADROOM", int, 0,
     "The search does not end before every part with binaries has so many free places. 0: no such rule.")

_section("Searches: closing sub-bands and ending")

_add("GB_SEARCH_BAND_SHUTOFF_PER_WALKER", bool, True,
     "Close a sub-band of a walker, so that no births, deaths and exchanges are tried there, when its "
     "log-likelihood no longer rises.",
     field="gb.search_shutoff_per_walker")
_add("GB_SEARCH_BAND_SHUTOFF_CONV_ITER", int, 3,
     "No rise for so many iterations.",
     field="gb.search_shutoff_conv_iter", elsewhere={"move": 5})
_add("GB_SEARCH_BAND_SHUTOFF_LL_TOL", float, None,
     "A rise is more than this. Not set: half of `GB_LEAF_CAP_NDIM`, which is 4.",
     elsewhere={"_generator, on the page that shows a run": 4.0})
_add("GB_SEARCH_BAND_SHUTOFF_REQUIRE_OCC", FLAG, 1, "Do not close a sub-band without binaries by this rule.")
_add("GB_SEARCH_BAND_SHUTOFF_ALL_WALKERS", bool, True, "Close it only when that is so for every walker.")
_add("GB_SEARCH_STAGE_END_ON_SHUTOFF", bool, True, "The stage ends when all sub-bands are closed.")
_add("GB_PLATEAU_ITERS", int, 5,
     "The stage also ends when the number of binaries did not grow for so many iterations.")
_add("GB_SEARCH_STAGE_PER_WALKER", bool, False,
     "Two parts of the search for each walker and sub-band: first binaries with a higher SNR, then fainter ones.",
     field="gb.search_stage_per_walker")
_add("GB_SEARCH_STAGE_MIN_ITERS", int, 20,
     "With it: the second part begins when the number did not change for so many iterations.",
     field="gb.search_stage_min_iters")
_add("GB_OPT_SNR_LIMIT_SEARCH_COARSE", float, None,
     "With it: smallest SNR in the first part. Not set: that of the operator.",
     field="gb.opt_snr_limit_search_coarse")
_add("GB_OPT_SNR_LIMIT_SEARCH_FINE", float, 5.0,
     "With it: smallest SNR in the second part.",
     field="gb.opt_snr_limit_search_fine")
_add("GB_RJ_BAND_SHUTOFF_SCOPE", str, "search",
     "Another rule, for high frequencies: try no births in a sub-band that stays empty. `search`: in searches. "
     "`all`: always. `off`: never.")
_add("GB_RJ_BAND_SHUTOFF_ITERS", int, 2, "Empty in every walker for so many iterations. 0: never.")
_add("GB_RJ_BAND_SHUTOFF_AFTER", int, None, "The older name of `GB_RJ_BAND_SHUTOFF_ITERS`.")
_add("GB_RJ_BAND_SHUTOFF_FMIN_MHZ", float, 10.0, "Only above this frequency, in mHz.")
_add("GB_RJ_BAND_SHUTOFF_RESET_ITERS", int, 10, "After so many iterations, open them again if the noise has changed.")
_add("GB_RJ_BAND_SHUTOFF_NOISE_TOL", float, 1e-3, "Changed: a parameter of the noise by more than this share.")
_add("GB_RJ_BAND_SHUTOFF_EPOCH_REVIVE", FLAG, 0, "Open them again with every new map of the F-statistic.")
_add("GB_COLD_RESEED_EVERY", int, 0,
     "In the operator that replaces binaries: start the hottest temperature again from the cold chain after so many "
     "iterations. 0: never.")
_add("GB_COLD_RESEED_REPLACE_PASSES", int, 3, "With it: rounds of replacing before that.")

_section("Searches: replacing a binary")

_add("GB_REPLACE_PASSES", "names, as fstat,warm", None,
     "Where the new binaries come from: the map of the F-statistic, the warm start, or both. Not set: what there "
     "is.")
_add("GB_REPLACE_WARM_PASS", FLAG, 1, "Also take them from the warm start, if there is one.")
_add("GB_REPLACE_CTR_MODE", str, "auto", "As `GB_RJ_BIRTH_CTR_MODE`.")
_add("GB_REPLACE_INCELL", str, "trilinear", "Draw within a cell of the map after its corners, or `uniform`.")
_add("GB_REPLACE_PHASE_MAX", "auto, 1 or 0", "auto", "Take the best phase. `auto`: in a search.")
_add("GB_REPLACE_FSTAT_MAX", "auto, 1 or 0", "auto", "Take the best amplitude and orientation. `auto`: in a search.")
_add("GB_REPLACE_SLOT0_FLOOR_EPS", float, 0.05, "Share of the distances that are drawn uniformly.")
_add("GB_REPLACE_DEBUG", FLAG, 0, "Check that the residual is the same after a binary that was refused.", use="debug")
_add("GB_REPLACE_FORCE_ACCEPT", FLAG, 0, "Accept every one. Only for a test.", use="debug")

_section("Searches: maximum of the log-likelihood")

_add("MAXLOGL_TOL", float, 5.0,
     "A search for the best noise, or for the best sources, goes on while the log-likelihood rises by more than "
     "this.")
_add("MAXLOGL_MAX_ITER", int, 0, "At most so many rounds. 0: no limit.")
_add("MAXLOGL_ITERS_PER_STEP", int, 10, "Rounds in one iteration, which is one row of the store.")
_add("MAXLOGL_PER_WALKER", bool, True, "Every walker has to stop rising. No: only the best one.")
_add("MAXLOGL_FREEZE_CONVERGED", bool, False, "Hold the walkers that have stopped.")
_add("MAXLOGL_LOG_EVERY", int, 1, "Log every so many-th round. 0: none.")
_add("NOISE_SEARCH_CHECKS", int, 5, "Stopped: no rise for so many rounds.")

# ======================================================================================
_section("The staged run")

_add("COMBINED_SMOKE", FLAG, 0, "A small run with all stages, for a test.", use="debug")
_add("COMBINED_DRY_RUN", FLAG, 0, "Put the fit together and stop.", use="debug")
_add("GF_PRINT_RECIPE", FLAG, 0, "Print the stages with their operators and stop, as `--print-recipe`.", use="debug")
_add("NULL_CHECK_ONLY", bool, False,
     "Compute the log-likelihood of the start and stop. With all sources at the true values it has to be that of "
     "the noise alone.",
     use="debug")
_add("GB_ONLY", FLAG, 0, "Sample only galactic binaries, with fixed noise (`erebor.gb_no_fg`).")
_add("REMOVE_BRANCHES", "names, as gb,vgb", "", "Leave these out: of the fit, and of the default for `SOURCE_TYPES`.")
_add("STAGE_V9_SEARCH", FLAG, 1, "The search for binaries has the numbered stages. 0: one older stage.")
_add("GB_SEARCH_STAGES", "numbers, as 1,2", None, "Which of the three numbered stages. Not set: all.")
_add("GB_SEARCH_SEED_ITERS", int, 5,
     "Iterations of the stage before them, in which the binaries of the earlier run come in. 0: no such stage.")
_add("STAGE_SKIP_NOISE", FLAG, 0, "No stages that search for the noise.")
_add("STAGE_FORCE_NOISE_SEARCH", FLAG, 0, "Have them also when the noise starts at given values.")
_add("STAGE_NOISE_PSD_ONLY", FLAG, 0,
     "They search for the instrument noise only. The foreground stays at `GALFOR_START_PARAMS`.")
_add("STAGE_SKIP_NOISE_VGB", FLAG, 0, "No stage for noise and verification binaries together.")
_add("STAGE_NOISE_ONLY", FLAG, 0, "Stop after the stages for the noise.")
_add("STAGE_NOISE_VGB_PE", FLAG, 0, "After them, take posterior samples of noise and verification binaries.")
_add("STAGE_SKIP_SOURCE_SEARCH", FLAG, 0, "No stage that searches for black holes, EMRIs and stellar-mass binaries.")
_add("SOURCE_SEARCH_POSITION", str, "first",
     "Where this stage is: `first`, or `after_seed`, when the binaries of the earlier run are in.")
_add("SOURCE_SEARCH_CHECKS", int, None, "As `NOISE_SEARCH_CHECKS`, for this stage. Not set: the same.")
_add("SOURCE_SEARCH_TOL", float, None, "As `MAXLOGL_TOL`, for this stage. Not set: the same.")
_add("SOURCE_SEARCH_MAX_ROUNDS", int, None, "As `MAXLOGL_MAX_ITER`, for this stage. Not set: the same.")
_add("GB_SEARCH_SOURCE_EVERY", int, 5,
     "In the searches for binaries, the other sources take steps in every so many-th iteration.")
_add("GB_SEARCH_{N}_SOURCE_EVERY", int, None,
     "The same for one stage. 0: never. Not set: `GB_SEARCH_SOURCE_EVERY`.",
     of=STAGES)
_add("GB_SEARCH_{N}_OPT_SNR", float, {"2": 5.0, "3": 5.0},
     "Smallest optimal SNR of a binary in this stage. Stage 1 has 8.")
_add("GB_SEARCH_{N}_PRIOR_BIRTHS", bool, {"1": False, "2": True, "3": True},
     "The operator that removes binaries also draws new ones from the prior.")
_add("GB_SEARCH_{N}_NOISE_MODE", str, None,
     "The noise in this stage: `fixed`, `interleaved` (searched several times in an iteration) or `cycle_end` (at "
     "its end, until it has converged). Not set: `fixed`, and `interleaved` in stage 3.",
     of=STAGES)
_add("GB_SEARCH_{N}_NOISE_MAX_ROUNDS", int, 5000, "For `cycle_end`: at most so many rounds.", of=STAGES)
_add("GB_SEARCH_{N}_RESET_VALVES", bool, False, "Open all closed sub-bands when this stage begins.", of=STAGES)
_add("GB_SEARCH_{N}_NUM_REPEAT_PROPOSALS", int, None,
     "As `GB_NUM_REPEAT_PROPOSALS`, for this stage. Not set: the same.",
     of=STAGES)
_add("GB_SEARCH_{N}_INMODEL_GROUP_ITERS", int, None, "As `GB_INMODEL_GROUP_ITERS`, for this stage.", of=STAGES)
_add("GB_SEARCH_{N}_INMODEL_CONVERGE_ITERS", int, None, "As `GB_INMODEL_CONVERGE_ITERS`, for this stage.", of=STAGES)
_add("GB_SEARCH_{N}_FSTAT_REFIT_EVERY", int, None, "As `GB_FSTAT_REFIT_EVERY`, for this stage.", of=STAGES)
_add("GB_SEARCH_3_WARM_EVERY", int, 5, "In stage 3, births from the warm start in every so many-th iteration.")
_add("GB_SEARCH_SAMPLE_NOISE_ALL_STAGES", FLAG, 0, "`interleaved` in all three stages.")
_add("GB_SEARCH_NOISE_CHECKS", int, 1, "As `NOISE_SEARCH_CHECKS`, for the noise within these stages.")
_add("GB_SEARCH_NOISE_ITERS_PER_STEP", int, 0, "As `MAXLOGL_ITERS_PER_STEP`, for the same. 0: the same number.")
_add("GB_SEARCH_LEGS", FLAG, 0,
     "Store a row after each group of operators, and not only after all of them. A run that is stopped then loses "
     "less.")
_add("GB_SEARCH_DROP_MOVES", "names", "", "Leave these operators out of the search stages.")
_add("GB_SEARCH_INMODEL_AFTER_REMOVAL", bool, True, "Take steps after the operator that removes binaries.")
_add("GB_SEARCH_IN_MODEL_REPLACE", bool, False, "Take steps after the operator that replaces them.")
_add("STAGE_REPLICA_PE", FLAG, 1, "A stage before the last one that takes samples until nothing drifts any more.")
_add("REPLICA_PE_WINDOW", int, 10, "For it: look at the last so many rows.")
_add("REPLICA_PE_LEAF_TOL", float, 10.0, "For it: the number of binaries may change by this much.")
_add("REPLICA_PE_LNL_TOL", float, 100.0, "For it: the log-likelihood may change by this much.")
_add("REPLICA_PE_MIN_ITERS", int, None, "For it: at least so many iterations. Not set: `REPLICA_PE_WINDOW`.")
_add("FULL_PE_WEIGHTED_CYCLE", FLAG, 1, "Last stage: draw in each iteration which operators run, as many as there are.")
_add("FULL_PE_RANDOM_CHOICE", FLAG, 0, "Last stage: one operator, drawn at random, in each iteration.")
_add("GF_PERSIST_STAGE_START", bool, False,
     "A stage of a run that is continued goes on counting its iterations, and does not begin at 0.")

_section("The staged run: lowering the foreground again and again")

_add("GALFOR_RATCHET", bool, False,
     "In stage 3, push the foreground down and let it go in turns, so that binaries take its place. Not in use "
     "since October 2026.")
_add("GALFOR_RATCHET_HOLD", int, 3, "Iterations in which it is held down.")
_add("GALFOR_RATCHET_RELEASE", int, 2, "Iterations in which it is free.")
_add("GALFOR_RATCHET_CYCLES", int, 2, "How often, at most.")
_add("GALFOR_RATCHET_RELEASE_FIRST", bool, False, "Begin with a free part.")
_add("GALFOR_RATCHET_STOP_RULE", str, "galfor",
     "End by the change of the foreground (`galfor`), of the log-likelihood (`gain`), or only after `_CYCLES` "
     "(`off`).")
_add("GALFOR_RATCHET_MIN_GAIN", float, 0.0, "For `gain`: end when the log-likelihood rose by less.")
_add("GALFOR_RATCHET_MIN_DROP", float, 0.01, "For `galfor`: end when it fell by less than this share.")
_add("GALFOR_RATCHET_DROP_BAND", "two numbers in Hz", None, "For `galfor`: in this band. Not set: 3e-3,5e-3.")
_add("GALFOR_RATCHET_MIN_NUDGES", int, 0, "Do not end before so many pushes.")
_add("GALFOR_RATCHET_DLOG10_AMP", float, -0.05, "A push adds this to the logarithm of the amplitude.")
_add("GALFOR_RATCHET_DLOG10_FK", float, -0.10, "The same for f_k.")
_add("GALFOR_RATCHET_DLOG10_F2", float, -0.15, "The same for f_2.")
_add("GALFOR_RATCHET_RELEASE_CHECKS", int, None, "As `NOISE_SEARCH_CHECKS`, for the free part. Not set: the same.")
_add("GALFOR_RATCHET_RELEASE_ITERS", int, 5000, "At most so many rounds in the free part.")
_add("GALFOR_RATCHET_RELEASE_TOL", float, 5.0, "As `MAXLOGL_TOL`, for the free part.")
_add("GALFOR_RATCHET_CLOCK_RESET", bool, False, "Begin again when a run is continued.")
_add("GALFOR_RATCHET_CLOCK_START", int, 0, "With it: begin at this iteration.")
_add("GALFOR_RATCHET_HOLD_STAGE", bool, True, "The stage does not end before that.")
_add("GALFOR_RATCHET_END_STAGE_ON_STOP", FLAG, 1, "And then it ends.")
_add("GALFOR_RATCHET_SHUTOFF_MIN_FREQ", float, 7e-3, "Close sub-bands only above this frequency, in Hz, until then.")
_add("GALFOR_RATCHET_REFIT_ONLY_ON_NUDGE", bool, True, "New maps of the F-statistic only after a push.")

# ======================================================================================
_section("Galactic binaries: likelihood")

_add("GB_LIKELIHOOD", str, "lookup",
     "`lookup`: templates from a table of wavelets. `chunked`: with a heterodyne in pieces.",
     field="gb.likelihood")
_add("GB_SIGHET_INMODEL", bool, True,
     "Steps use the signal heterodyne: the template relative to a reference close to it. Much faster.",
     field="gb.sighet_inmodel")
_add("VGB_SIGHET_INMODEL", bool, True,
     "The same for the verification binaries. Not set: as `GB_SIGHET_INMODEL`.",
     field="vgb.sighet_inmodel")
_add("GB_LOOKUP_TABLE_PATH", str, "",
     "File with the table of wavelets. Empty: made when it is missing, in `GB_LOOKUP_TABLE_DIR`.",
     field="gb.lookup_table_path", use="cluster")
_add("GB_LOOKUP_TABLE_DIR", str, "",
     "Folder for the table. Empty: `LISATOOLS_LOOKUP_TABLE_DIR`.",
     field="gb.lookup_table_dir", use="cluster")
_add("LISATOOLS_LOOKUP_TABLE_DIR", str, None,
     "Folder for all tables of wavelets, which your runs share. Not set: `~/.cache/gb_lookup_tables`.",
     use="cluster")
_add("GB_LOOKUP_N_NODES", int, -1,
     "`lookup`: points in time at which the response is computed. -1: one every 2.8 days.",
     field="gb.lookup_n_nodes")
_add("GB_LOOKUP_K_COARSE", bool, True,
     "`lookup`: compute the part of the response that changes slowly at fewer points.",
     field="gb.lookup_k_coarse")
_add("GB_LOOKUP_FILL", bool, True,
     "`lookup`: also add and subtract templates with the table.",
     field="gb.lookup_fill")
_add("GB_LOOKUP_NODE_SPACING_DAYS", float, 2.8,
     "For `GB_LOOKUP_N_NODES=-1`: the distance of the points, in days.",
     package="gbgpu")
_add("GB_LOOKUP_VERBOSE", FLAG, None, "Messages of the kernel for the table.", use="debug", package="gbgpu")
_add("CHUNKED_NT_SUB", int, 256,
     "`chunked`: points in time of a piece.",
     field="gb.nt_sub", elsewhere={"gb_no_fg, with `GB_DEBUG=1`": 64})
_add("CHUNKED_N_PAD", int, 32,
     "`chunked`: points that the pieces overlap.",
     field="gb.n_pad", elsewhere={"gb_no_fg, with `GB_DEBUG=1`": 8})
_add("CHUNKED_N_SPARSE", int, 256,
     "`chunked`: points of the heterodyne in a piece.",
     field="gb.n_sparse", elsewhere={"gb_no_fg, with `GB_DEBUG=1`": 64})
_add("CHUNKED_N_CP_SIG", int, 48,
     "`chunked`: points of the splines of the signal.",
     field="gb.n_cp_sig", elsewhere={"gb_no_fg, with `GB_DEBUG=1`": 16})
_add("CHUNKED_N_CP_ORBIT", int, 32,
     "`chunked`: points of the splines of the orbits.",
     field="gb.n_cp_orbit", elsewhere={"gb_no_fg, with `GB_DEBUG=1`": 16})

_section("Galactic binaries: signal heterodyne")

_add("SIGHET_NT_LAYER", int, None,
     "Points in time at which the heterodyne is computed. Not set: 64 up to three months of data, then one every 35 "
     "hours. -1: always the latter.",
     field="gb.sighet_nt_layer")
_add("SIGHET_NT_AUTO_SPACING_H", float, 35.0, "For -1: their distance in hours.", package="gbgpu")
_add("SIGHET_N_SPARSE_FD", int, 1024, "Points in frequency of the reference.", field="gb.sighet_n_sparse_fd")
_add("SIGHET_N_CP", int, 256,
     "Points of the splines of the signal. -1: from the length of the data. 0: no splines.",
     field="gb.sighet_n_cp")
_add("SIGHET_N_CP_SPACING", float, 0.35 * DAY, "For -1: their distance in seconds.", package="gbgpu")
_add("SIGHET_V5", int, 1,
     "The kernel in use. 0: the one before. 2: for comparisons.",
     field="gb.sighet_v5", use="debug")
_add("SIGHET_V4_KNOTS", int, 128,
     "Points at which the kernel computes the ratio to the reference. 0: at all.",
     field="gb.sighet_v4_knots")
_add("SIGHET_V4_BAND", int, 16,
     "Neighbours of a point that count for the spline between them. 0: all.",
     field="gb.sighet_v4_band")
_add("SIGHET_V3_NODES", int, 64,
     "The same as `SIGHET_V4_KNOTS`, for an older kernel. 0: off. -1: from the data.",
     field="gb.sighet_v3_nodes", use="debug")
_add("SIGHET_MAX_R", float, 0.0, "Largest ratio to the reference. 0: no limit.", field="gb.sighet_max_r", use="debug")
_add("SIGHET_TUKEY_ALPHA", float, 0.01,
     "Share of the data under the taper of the reference.",
     field="gb.sighet_tukey_alpha")
_add("SIGHET_REF_BUILD", str, "lookup",
     "Make the reference from the table of wavelets (`lookup`) or in the frequency domain (`fd`).",
     field="gb.sighet_ref_build")
_add("SIGHET_ANCHOR_ENGINE", str, "lookup",
     "Likelihood of the reference itself: `lookup` or `chunked`.",
     field="gb.sighet_anchor_engine")
_add("SIGHET_ANCHOR_CORRECT", "1, 0 or auto", 1,
     "Correct the heterodyne so that it is exact at the reference.",
     package="gbgpu")
_add("SIGHET_INFOMAT_ENGINE", str, "lookup",
     "Information matrix from the table of wavelets (`lookup`), or as before (`default`).",
     field="gb.sighet_infomat_engine")
_add("SIGHET_INFOMAT", FLAG, 0,
     "For `default`: the information matrix from differences of the log-likelihood.",
     package="gbgpu")
_add("SIGHET_INFOMAT_BATCH", int, 4096, "With it: templates in one batch.", use="cluster")
_add("SIGHET_INFOMAT_EPS_SCALE", float, 1.0, "With it: factor on the steps of the differences.", package="gbgpu")
_add("SIGHET_INFOMAT_ONESIDED", FLAG, 0, "With it: differences to one side only.", use="debug", package="gbgpu")
_add("SIGHET_INFOMAT_VALIDATE", FLAG, 0, "With it: compare with the other way.", use="debug", package="gbgpu")
_add("SIGHET_CP_REPR", str, "carrier",
     "What the splines hold: `carrier`, `polar` or `reim`.",
     use="debug", package="gbgpu")
_add("SIGHET_CARRIER_LAYOUT", str, "sym",
     "How the sums of the reference are stored: `sym`, `collapsed` or `full`.",
     use="debug", package="gbgpu")
_add("SIGHET_CARRIER_COLLAPSE", FLAG, 1, "0: as `SIGHET_CARRIER_LAYOUT=full`.", use="debug", package="gbgpu")
_add("SIGHET_CARRIER_C1", FLAG, 1, "Count the change of the signal within a wavelet.", use="debug", package="gbgpu")
_add("SIGHET_FSTAT_CARRIER", FLAG, 1, "The same way for the F-statistic.", use="debug", package="gbgpu")
_add("SIGHET_SETUP_PROFILE", FLAG, 0,
     "Log the time of the parts of making a reference.",
     use="debug", package="gbgpu")
_add("GB_SIGHET_FSTAT_MODE", int, 0, "1: check the sums of the F-statistic.", use="debug", package="gbgpu")
_add("GB_SIGHET_V5_VERBOSE", FLAG, None, "Messages of the kernel.", use="debug", package="gbgpu")
_add("GB_SIGHET_INMODEL_WINDOWED", FLAG, None,
     "Keep only the layers around each reference. Not set: with `SIGHET_V5`.",
     use="cluster", package="gbgpu")
_add("GB_SIGHET_WINDOW_MARGIN", int, 1, "With it: extra layers on each side.", use="debug", package="gbgpu")
_add("GB_SIGHET_FOLD_MAX_BYTES", int, 1 << 30,
     "Memory for one batch of references, in bytes.",
     use="cluster", package="gbgpu")
_add("GB_PHASE_MAX_FUSED", FLAG, 1,
     "Find the best phase with one likelihood and not with two.",
     use="debug", package="gbgpu")
_add("GB_SIGHET_GATE_CENTER", str, "random",
     "A binary may not go far from its reference. The middle of the allowed region is drawn at `random`, or is "
     "where it was at the `start`, which makes posteriors too narrow.",
     field="gb.sighet_gate_center")
_add("GB_SIGHET_TRUST_DLNA", float, 1.5,
     "Half of the width of this region in the logarithm of the amplitude. 0: no limit.")
_add("GB_SIGHET_TRUST_SNR_C", float, 30.0, "Narrower for strong signals: this over the SNR. 0: the same for all.")
_add("GB_SIGHET_TRUST_DLNA_MIN", float, 0.3, "But not narrower than this.")
_add("GB_SIGHET_TRUST_DPHASE", float, 0.5, "Half of the width of this region in the phase, in radians. 0: no limit.")
_add("GB_SIGHET_TRUST_PHASE_C", float, 0.0, "Wider for weak signals: this over the SNR. 0: the same for all.")
_add("GB_SIGHET_TRUST_DPHASE_MAX", float, 20.0, "But not wider than this.")
_add("GB_SIGHET_REFRESH_EVERY", int, 0, "Make new references after so many steps in one call. 0: never.")
_add("GB_SIGHET_REFRESH_DPHASE", float, 0.5, "With it: only for binaries whose phase moved by more than this.")
_add("GB_SIGHET_REFRESH_MIN_BETA", float, 0.1, "With it: only for inverse temperatures above this.")
_add("GB_SIGHET_ANCHOR_CHECK", FLAG, 0,
     "Compare the heterodyne with the full likelihood at the reference, in every batch.",
     use="debug")
_add("GB_SIGHET_DRIFT_CHECK", FLAG, 0, "Log how far the binaries went from their references.", use="debug")
_add("GB_SIGHET_TIER_SCAN", str, "",
     "Log the error of the heterodyne at these distances from the reference, in radians of phase, with commas.",
     use="debug")
_add("GB_SIGHET_DISSECT", float, None,
     "With it: store the parts of the likelihood when the error is above this.",
     use="debug")
_add("GB_SIGHET_DISSECT_MAX", int, 32, "With it: at most so many files.", use="debug")
_add("GB_SIGHET_DISSECT_RAW", FLAG, 0, "With it: also store the data.", use="debug")
_add("GB_SIGHET_SWEEP", str, "",
     "With it: compare other settings of the heterodyne, for example `nt_layer=256;n_cp=512`.",
     use="debug")
_add("GB_SIGHET_SWEEP_BLOCKS", int, 2, "For `GB_SIGHET_SWEEP`: so many batches.", use="debug")
_add("GB_SIGHET_SWEEP_F0", "numbers in Hz", "", "For `GB_SIGHET_SWEEP`: binaries at these frequencies.", use="debug")
_add("GB_SIGHET_SWEEP_F0_TOL_HZ", float, 2e-6, "For `GB_SIGHET_SWEEP`: within this, in Hz.", use="debug")
_add("GB_SIGHET_SWEEP_MAX_SRC", int, 512, "For `GB_SIGHET_SWEEP`: at most so many binaries.", use="debug")

_section("Verification binaries")

_add("VGB_TABLE", str, "auto",
     "Which table: `mojito`, `public`, or `auto` for that of mojito where it is found.",
     field="vgb.table")
_add("VGB_OPT_SNR_LIMIT", float, 0.0, "Smallest optimal SNR. 0: none, because these binaries are known to be there.")
_add("VGB_SAMPLE_DISTANCE", bool, True, "Sample the distance and not the amplitude.", field="vgb.sample_distance")
_add("VGB_CHIRP_MASS_BASIS", bool, True,
     "Also sample the chirp mass. No: it stays at the value of the table.",
     field="vgb.chirp_mass_basis")
_add("VGB_RATIO_INIT_WIDTH", float, 0.02,
     "Scatter of r (see `GB_FDOT_ASTRO_RATIO_MAX`) at the start, as a share of its prior, times `VGB_START_FACTOR`.",
     field="vgb.ratio_init_width")
_add("VGB_BAND_EDGES_MODE", str, "uniform",
     "As `GB_BAND_EDGES_MODE`. `preset`: a sub-band around each binary.",
     field="vgb.band_edges_mode")
_add("VGB_BAND_LAYERS", int, 8,
     "For `uniform`: join so many sub-bands of the galactic binaries.",
     field="vgb.band_layers")
_add("VGB_BAND_TARGET_COUNT", int, 0, "As `GB_BAND_TARGET_COUNT`.", field="vgb.band_target_count")
_add("VGB_BAND_MIN_LAYERS", float, 1.0, "Has no effect any more.", field="vgb.band_min_layers")
_add("VGB_PRESET_WIDTH_CAP_LAYERS", float, 8.0,
     "For `preset`: widest sub-band, in layers.",
     field="vgb.preset_width_cap_layers")
_add("VGB_PRESET_SUPPORT_MARGIN", float, 1.0,
     "For `preset`: width, times that of the signal.",
     field="vgb.preset_support_margin")

_section("Galactic binaries: a search beside the sampler, for births")

_add("GB_PARA_SEARCH", bool, False,
     "Search the residual with many short chains, and draw births from what they find. See docs/gb-para-search.md.",
     field="gb.para_search")
_add("GB_PARA_SEARCH_EVERY_PE", int, 100, "Do it after so many iterations.", field="gb.para_search_every_pe")
_add("GB_PARA_SEARCH_NTEMPS", int, 8,
     "First part, with the F-statistic: temperatures.",
     field="gb.para_search_ntemps")
_add("GB_PARA_SEARCH_NWALKERS", int, 16, "First part: walkers in each sub-band.", field="gb.para_search_nwalkers")
_add("GB_PARA_SEARCH_MIN_STEPS", int, 100, "First part: at least so many steps.", field="gb.para_search_min_steps")
_add("GB_PARA_SEARCH_MAX_STEPS", int, 600, "First part: at most so many.", field="gb.para_search_max_steps")
_add("GB_PARA_SEARCH_CONVERGE_TOL", float, 0.5,
     "First part: it ends when the log-likelihood rose by less than this.",
     field="gb.para_search_converge_tol")
_add("GB_PARA_SEARCH_CONVERGE_WINDOW", int, 50,
     "First part: in so many steps.",
     field="gb.para_search_converge_window")
_add("GB_PARA_SEARCH_INIT", str, "comb",
     "First part: start from a coarse map (`comb`) or from the `prior`.",
     field="gb.para_search_init")
_add("GB_PARA_SEARCH_INIT_NSKY_MIN", int, 8,
     "For `comb`: at least so many sky positions.",
     field="gb.para_search_init_nsky_min")
_add("GB_PARA_SEARCH_INIT_NSKY_MAX", int, 64, "For `comb`: at most so many.", field="gb.para_search_init_nsky_max")
_add("GB_PARA_SEARCH_SCORER", str, "auto",
     "First part: F-statistic with the signal heterodyne (`auto`) or `chunked`.",
     field="gb.para_search_scorer")
_add("GB_PARA_SEARCH_GROUP_BANDS", int, 0,
     "First part: sub-bands together. 0: as many as the memory allows.",
     field="gb.para_search_group_bands", use="cluster")
_add("GB_PARA_SEARCH_CLUSTER_RUNGS", int, 2,
     "Look for groups of samples in so many of the coldest temperatures.",
     field="gb.para_search_cluster_rungs")
_add("GB_PARA_SEARCH_SPLIT_BINS", float, 4.0,
     "Two groups are two binaries when they are further apart than so many 1/Tobs.",
     field="gb.para_search_split_bins")
_add("GB_PARA_SEARCH_SNR_MIN", float, 5.0, "Smallest SNR of a find.", field="gb.para_search_snr_min")
_add("GB_PARA_SEARCH_DET_FRAC", float, 0.7,
     "Smallest SNR measured in the data, over the optimal one.",
     field="gb.para_search_det_frac")
_add("GB_PARA_SEARCH_MAX_FINDS", int, 512,
     "Keep at most so many finds of a walker.",
     field="gb.para_search_max_finds")
_add("GB_PARA_SEARCH_STAGE2_NTEMPS", int, 4,
     "Second part, with the likelihood: temperatures.",
     field="gb.para_search_stage2_ntemps")
_add("GB_PARA_SEARCH_STAGE2_STEPS", int, 100, "Second part: steps.", field="gb.para_search_stage2_steps")

_section("Galactic binaries: memory and speed on a GPU", "cluster")

_add("GB_INMODEL_SETUP_BATCH", int, 0, "References of the signal heterodyne in memory at once. 0: all.")
_add("GB_RJ_INMODEL_CHUNK", int, 4096, "Binaries that take steps together, after births and deaths.")
_add("GB_BAND_LL_CHUNK", int, 1024, "Sub-bands in one batch of their log-likelihoods.")
_add("GB_FILL_CHUNK", int, 2048, "Sub-bands in one batch when their data are loaded.")
_add("GB_MEMPOOL_FREE_EACH_ROUND", FLAG, 0, "Give memory back after each round of births and deaths.")
_add("GB_INFOMAT_MEMPOOL_FREE", FLAG, 0, "Give memory back before each information matrix.")
_add("GB_INMODEL_BATCH_MEMPOOL_FREE", FLAG, 1, "Give memory back between the batches of `GB_INMODEL_SETUP_BATCH`.")
_add("GB_BUFFER_PERSIST", FLAG, 1,
     "Keep the memory of the sub-bands from one call to the next. 0: give it to the other sources.")
_add("GB_BUFFER_FIXED_CAPACITY", FLAG, 1, "One size of it for all batches.")
_add("GB_BUFFER_FIXED_CAPACITY_TWIN", FLAG, 1, "The same for the exchange between temperatures.")
_add("GB_BUFFER_CACHE_PER_SIZE", FLAG, 0, "Without a fixed size: keep one for each size.")
_add("GB_BUFFER_CACHE_MAX", int, 8, "With it: at most so many.")
_add("GB_PSD_SHARED_MIRROR", bool, None,
     "Keep the noise once for each walker and not for every sub-band. Not set: yes, where the kernels can do it.",
     field="gb.psd_shared_mirror")
_add("GB_PSD_MIRROR_PARITY_PROPOSES", int, 0,
     "With it: compare with the other way in the first so many batches.",
     field="gb.psd_mirror_parity_proposes", use="debug")
_add("GB_PSD_MIRROR_PARITY_ROWS", int, 64,
     "For this comparison: so many sub-bands.",
     field="gb.psd_mirror_parity_rows", use="debug")
_add("GB_ROUTER_THREADED", FLAG, 1, "Several GPUs in one rank work at the same time.")
_add("GB_ROUTER_DEVICE_RESIDENT", FLAG, 1, "Copy between them directly and not through the memory of the computer.")
_add("GB_CELL_LABEL_DEFERRED", FLAG, 1,
     "Write exchanged temperatures into the table of the binaries once for each batch.",
     use="debug")

_section("Galactic binaries: checks and debugging", "debug")

_add("{BRANCH}_DEBUG", FLAG, 0,
     "Checks and plots for this branch. For `erebor.gb_no_fg` also a small, short fit.",
     of=("GB", *SOURCES, *NOISE, "FG"), elsewhere={"gb_no_fg, GB with `gb_no_fg(debug=True)`": 1})
_add("{BRANCH}_DEBUG_DIR", str, {"GB": "./gf_output/gb_debug/", "MBH": "./gf_output/mbh_debug/", "EMRI":
         "./gf_output/emri_debug/", "SOBBH": "./gf_output/sobbh_debug/", "PSD": "./gf_output/psd_debug/", "GALFOR":
         "./gf_output/galfor_debug/", "FG": "./gf_output/galfor_debug/", "SGWB": "./gf_output/sgwb_debug/"},
     "Folder for these plots.")
_add("{BRANCH}_DEBUG_PLOT_WALKER", int, 0, "The walker that is plotted.", of=("GB", *SOURCES, *NOISE, "FG"))
_add("{BRANCH}_DEBUG_EVERY", int, 1, "Plot at every so many-th call.", of=(*SOURCES, *NOISE, "FG"))
_add("{BRANCH}_DEBUG_PLOT_LEAF", int, None, "The source that is plotted. Not set: the first.", of=SOURCES)
_add("{BRANCH}_DEBUG_LOG", FLAG, 1, "Logarithmic colours.", of=SOURCES)
_add("GB_DEBUG_PLOT_BAND", int, None,
     "The sub-band that is plotted. Not set: all in the staged run, which makes thousands of plots, and the middle "
     "one in `gb_no_fg`.")
_add("GB_DEBUG_SEQ_PICK", "first, loudest or a number in mHz", "first", "The binary in it whose steps are plotted.")
_add("{BRANCH}_SWAP_DEBUG", FLAG, 0, "Log every exchange between temperatures.", of=SOURCES)
_add("{BRANCH}_RECORD_DH", FLAG, 1,
     "Store the SNR of each source with every row.",
     of=SOURCES, elsewhere={"addremovemove": 0})
_add("{BRANCH}_CHECK_LL", "1, 0 or strict", None,
     "Compare the fast log-likelihood with the full one at every source, and warn. `strict`: stop. Not set: as "
     "`ADDREMOVE_CHECK_LL`.",
     of=SOURCES)
_add("ADDREMOVE_CHECK_LL", "1, 0 or strict", 1, "The same for black holes, EMRIs and stellar-mass binaries together.")
_add("{BRANCH}_CHECK_LL_EVERY", int, None,
     "With it: only at every so many-th time. Not set: as the operator says.",
     of=SOURCES)
_add("{BRANCH}_CHECK_LL_TOL", float, {"MBH": 0.5, "EMRI": 1.0, "SOBBH": 0.5}, "With it: the largest difference.")
_add("{BRANCH}_CHECK_LL_MM", float, {"EMRI": 3e-4}, "With it: also allow this share of the SNR squared.")
_add("ADDREMOVE_ROUNDTRIP", FLAG, None, "Check that subtracting a source and adding it again changes nothing.")
_add("GF_RESIDUAL_CHECK", float, 0.0,
     "Compare every residual with the data minus all templates after each operator of your own. 1: to 1e-8 of the "
     "largest number in the data; another number: to this fraction. Slow. `fit.check()` does it for every operator.")
_add("GF_SUBSTATE_CHECK", FLAG, 1, "Check after each operator that the two copies of the cold chain are the same.")
_add("GB_CELL_LL_CREDIT", FLAG, 1,
     "Take the change of a sub-band's log-likelihood from the data before and after, and not from the sum of the "
     "steps.")
_add("GB_CELL_LL_REP_TOL", float, 0.05, "With it: warn when the two differ by more than this.")
_add("GB_CELL_LL_TEMP_SCALED", FLAG, 1, "With it: allow more at higher temperatures.")
_add("GB_ORTHO_LL_CHECK", FLAG, 1, "Check that sub-bands that are worked on together do not disturb each other.")
_add("GB_ORTHO_LL_TOL", float, 0.05, "With it: the largest difference of the log-likelihood.")
_add("GB_ORTHO_CHECK", FLAG, 0, "Compute the overlap of the closest binaries of such sub-bands.")
_add("GB_ORTHO_MAX_PAIRS", int, 8, "With it: so many pairs.")
_add("GB_ORTHO_TOL", float, 1e-3, "With it: the largest overlap.")
_add("GB_INFO_VALIDATE", FLAG, 0, "At the start, compare the information matrix of one binary with its SNR.")
_add("GB_INDEX_ASSERTS", FLAG, 0, "Check every index before it goes to a kernel. Slow.")
_add("GB_MULTIGPU_SYNC_DEBUG", FLAG, 0, "Wait for all GPUs after each step.")
_add("GB_INMODEL_TRACE", int, 0, "Log every step of one binary.")
_add("GB_JUMP_TRACE", FLAG, 0, "Log the lengths of the steps in frequency.")
_add("GB_RJ_TRACE", FLAG, None, "Log every death that is tried in the cold chain.")
_add("GB_RJ_BIRTH_DEBUG", FLAG, None, "Log why births were refused before their likelihood was computed.")
_add("GB_LADDER_DEBUG_BAND", int, None, "Log every exchange between temperatures in this sub-band.")
_add("GB_LADDER_DEBUG_WALKER", int, 0, "With it: of this walker.")
_add("GB_TEMPER_AUDIT", FLAG, 0, "Compare the log-likelihood after the exchange with a new computation.")
_add("GB_CAP_DIAG", FLAG, 0, "Count pairs of binaries at the edges of the sub-bands.")
_add("GB_CAP_PW_DIAG", FLAG, 0, "Log the limits on the number of binaries for each walker.")
_add("GB_CAP_PW_DIAG_MAX", int, 20, "With it: at most so many lines.")
_add("GB_CAP_INC_DIAG", FLAG, 1, "Log every limit that rises.")
_add("GB_CAP_LL_CHECK", FLAG, 0, "Check that the parts of a sub-band add up to its log-likelihood.")
_add("GB_CAP_LL_CHECK_TOL", float, 1e-6, "With it: the largest difference, as a share.")
_add("GB_SEARCH_STAGE_DIAG", FLAG, 0, "Log each walker and sub-band that goes to the second part of the search.")
_add("GB_SEARCH_STAGE_DIAG_MAX", int, 20, "With it: at most so many lines.")
_add("GB_UNIT_POOL_LOG_EVERY", int, 25, "Log the memory of the GPU after so many batches. 0: never.")
_add("GB_LAYER_CHI2", FLAG, None, "Log the power of the residual in each layer at the start.")

# ======================================================================================
_section("Timing and memory of a run", "cluster")

_add("GF_STAGE_TIMING", str, "off",
     "Log the time of the parts of a run: `off`, `on`, or `exact`, which waits for the GPU and is slower.",
     field="general.stage_timing")
_add("GF_MOVE_TIMING", FLAG, 0, "Older: as `GF_STAGE_TIMING=on`.")
_add("GF_MOVE_TIMING_SYNC", FLAG, 0, "Older: with `GF_MOVE_TIMING`, as `GF_STAGE_TIMING=exact`.")
_add("GB_PROP_TIMING_SYNC", FLAG, 0, "Older: as `GF_STAGE_TIMING=exact`.")
_add("MBHTDIONFLY_TIMING", FLAG, 0, "Older: as `GF_STAGE_TIMING=exact`.")
_add("GF_MEMWATCH", bool, True, "Log the memory of the computer during the run.")
_add("GF_MEMWATCH_PERIOD", float, 30.0, "With it: look after so many seconds.")
_add("GF_MEMWATCH_FAST_PERIOD", float, 5.0, "With it: seconds when memory is short.")
_add("GF_MEMWATCH_PRESS_FRAC", float, 0.30, "With it: short means less free than this share.")
_add("GF_MEMWATCH_DELTA_GB", float, 2.0, "With it: log a change of this many GB.")
_add("GF_MEMWATCH_HEARTBEAT_S", float, 600.0, "With it: log a line at least after so many seconds.")
_add("GF_MEMWATCH_TOP_S", float, 600.0, "With it: log the largest processes after so many seconds.")
_add("GF_MEMWATCH_LOW_FRAC", float, 0.15, "With it: below this free share, log them more often.")
_add("GF_MEMWATCH_LOW_S", float, 15.0, "With it: then after so many seconds.")
_add("GF_MEMWATCH_DUMP", bool, True, "With it: then also log what the largest process is doing.")
_add("GF_MEMWATCH_DUMP_GAP_S", float, 120.0, "With it: at most once in so many seconds.")

_section("The page that shows a run", "cluster")

_add("GF_MONITOR_AFTER_SAVE", FLAG, 0, "Make the page during the run, after a save.")
_add("GF_MONITOR_RANK", bool, False, "A rank of its own makes it, so that no save has to wait.")
_add("GF_MONITOR_ITER", int, 1, "After every so many-th save.")
_add("GF_MONITOR_PAGE", FLAG, 1, "Make the page.")
_add("GF_MONITOR_PAGE_SHORT", FLAG, 0, "Make a short one in its place, in less than a minute.")
_add("GF_MONITOR_SNAPSHOT", FLAG, 1, "Also make a small archive of the run.")
_add("GF_MONITOR_SNAPSHOT_SHORT", FLAG, 0, "With only what the short page needs.")
_add("GF_MONITOR_SNAPSHOT_FSTAT", FLAG, 0, "Also with the maps of the F-statistic.")
_add("GF_MONITOR_OUT", str, None, "File of the page. Not set: beside the folder of the run.")
_add("GF_MONITOR_TIMEOUT", float, 1800.0, "Give up after so many seconds.")
_add("GF_MONITOR_WARN_FRAC", float, 0.25, "Warn when it takes more than this share of the time between two saves.")
_add("GF_MONITOR_SUBPROCESS", bool, False, "Make it in a process of its own.")
_add("GF_MONITOR_ADD_INFO", "folders, with colons", None,
     "Folders of other runs that are drawn in the same plots. `none`: no others.")
_add("GF_MONITOR_MATCH_STATS", FLAG, 1, "Show which binaries of the catalogue were found.")
_add("GF_MONITOR_MATCH_MM", float, 0.8, "Found: an overlap above this.")
_add("GF_MONITOR_USETEX", bool, False, "Write the text in the plots with LaTeX.")
_add("GF_MONITOR_PNG_QUANTIZE", bool, True, "Make the plots smaller by using fewer colours.")
_add("GF_RESIDUAL_SNAPSHOT_EVERY", int, 3, "Write the residual for the page after so many iterations. 0: never.")
_add("MOJITO_INFO_PATH", str, None,
     "Folder with the catalogues and the data of mojito, for the page. Not set: it is looked for where the run had "
     "its data.")
_add("MOJITO_CAT", str, None, "Catalogue of the galactic binaries, or its folder, for the page.")
_add("ITERATION", int, None,
     "For `python -m lisatools.globalfit.monitor.build_truth`: the row of the store whose noise is used for the "
     "SNR.")

_section("The library")

_add("LISATOOLS_ORBITS_CACHE", FLAG, 1,
     "Orbits from the same file share their tables. 0: each has its own.",
     use="debug")
_add("LISATOOLS_USETEX", FLAG, 0, "Write the text in the plots with LaTeX. Slow.")
_add("LISATOOLS_WDM_CLEAR_FFT_CACHE", bool, False,
     "Forget the plans of the FFT on a GPU after each transform, to save memory. Read when lisatools is imported.",
     use="cluster")
_add("LISATOOLS_VERBOSE", FLAG, None, "Messages of the compiled code for the response.", use="debug")
_add("WDM_BUILD_KIND", str, "n_ref_only",
     "How a table of wavelets is made: `n_ref_only`, or the older `per_n`. Read when lisatools is imported.",
     use="debug")
_add("WDM_LOOKUP_INTERP", str, "linear",
     "Interpolation in such a table: `linear`, `cubic` or `spline`. Read when lisatools is imported.")
_add("ACA_REPACK_FREE_BLOCKS", FLAG, 1,
     "Give memory of the GPU back when the data of the walkers are put together.",
     use="cluster")

_section("Other programs", "cluster")

_add("MOJITO_CACHE_DIR", str, None, "Folder in which the package mojito keeps its files.")
_add("CUDA_VISIBLE_DEVICES", "numbers, as 0,1", None,
     "The GPUs that a process can see. Each rank sets it for itself.")
_add("XLA_PYTHON_CLIENT_PREALLOCATE", "true or false", "false",
     "Whether JAX takes most of the memory of the GPU at once. lisatools sets `false`, unless you set it.",
     elsewhere={"configure, JAX alone": "true"})
_add("XLA_PYTHON_CLIENT_MEM_FRACTION", float, None, "The share that JAX takes.")
_add("{LIBRARY}_NUM_THREADS", int, 1,
     "Threads for linear algebra. The programs that make a warm start set 1, unless you set it.",
     of=("OMP", "OPENBLAS"))
_add("VECLIB_MAXIMUM_THREADS", int, 1, "The same on a Mac.")
_add("TMPDIR", str, "/tmp", "Folder for temporary files.")
_add("SLURM_JOB_ID", int, None, "Number of the job. Only read, for names of files.")
_add("{RANK}", int, None,
     "Number of a rank, among all of them. Only read.",
     of=("PMI_RANK", "PMIX_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"))
_add("{LOCAL_RANK}", int, None,
     "Number of a rank on its computer. Only read.",
     of=("MPI_LOCALRANKID", "PMI_LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK",
         "SLURM_LOCALID"))
_add("HDF5_USE_FILE_LOCKING", "TRUE or FALSE", None,
     "Whether HDF5 locks its files. The launchers set `FALSE`.",
     package="HDF5")

_section("Job scripts in scripts/flagship", "launcher")

_add("NGPUS", int, 4, "Number of GPUs of the job: 2, 4 or 8.")
_add("NODES", int, None, "Number of computers. Not set: from `NGPUS`.")
_add("PARTITION", str, None, "Partition of the cluster. Not set: from `NGPUS`.")
_add("STORE_DIR", str, None, "Folder of the run. It becomes `FILE_STORE_DIR`. Not set: that of the script.")
_add("GF_SEED_STORE", str, None, "Store of the earlier run. The warm start and the first noise come from it.")
_add("V9_PIN_REQUIRED", FLAG, 0, "Stop when the noise cannot be taken from it.")
_add("GPU_SAMPLE_SEC", int, 5, "The use of the GPUs is written to a file after so many seconds.")
_add("I_MPI_FABRICS", str, None, "How the ranks talk to each other. Set by the script.", package="Intel MPI")
_add("FI_PROVIDER", str, None, "The same.", package="libfabric")
_add("I_MPI_HYDRA_BOOTSTRAP", str, None, "How the ranks are started. Set by the script.", package="Intel MPI")
_add("I_MPI_JOB_RESPECT_PROCESS_PLACEMENT", FLAG, None,
     "Set to 0 by the script, which places the ranks itself.",
     package="Intel MPI")
