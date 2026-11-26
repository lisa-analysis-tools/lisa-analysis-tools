"""Read an L2D run folder (``global.yaml`` + ``blocks/*.yaml``) into a validated config."""

from __future__ import annotations

import inspect
import os

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict,PositiveInt, PositiveFloat, Field, PrivateAttr, field_validator, model_validator, Discriminator, Tag

from typing import Annotated

from lisatools.utils.constants import YRSID_SI

from .blocks import BlockSpec
from .blocks.base import SourceBlock
from .typing import Duration, RunPath

SCHEMA_VERSION = 1


class _Loader(yaml.SafeLoader):
    """SafeLoader that also reads ``1e-4`` as a float (YAML 1.2 rule; PyYAML gives a str)."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":  # `<<: *anchor`, expanded by SafeLoader
                continue
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    f"found duplicate key {key!r}", key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)

_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$"),
    list("-+0123456789"),
)


def read_yaml(path: Path) -> dict[str, Any]:
    """Load one YAML file; an empty file is an empty mapping."""
    with open(path) as f:
        data = yaml.load(f, Loader=_Loader)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping, got {type(data).__name__}.")
    return data


class _Section(BaseModel):
    """Base for config sections: unknown keys are errors, never silently ignored."""

    model_config = ConfigDict(extra="forbid")


class RunSection(_Section):
    name: str
    output_dir: RunPath
    seed: int | None = None
    num_iterations: PositiveInt = 500
    backup_iter: PositiveInt = 5
    submission_dir: RunPath | None = None
    defer_posteriors: list[str] = []  # branches post-processed later by scripts/postprocess_submission.py


class SamplerSection(_Section):
    nwalkers: PositiveInt
    ntemps: PositiveInt


class ComputeSection(_Section):
    gpus: list[int] | None = None  # None -> CPU run
    backend: Literal["cpu", "cuda11x", "cuda12x", "cuda13x"] = "cpu"
    head_rank: int = 1
    main_rank: int = 0
    flow_gpu: int | None = None  # where every flow trainer runs; never a sampling GPU (None -> the cpu)

    @model_validator(mode="after")
    def _cpu_means_no_gpus(self):
        if (self.backend == "cpu") != (self.gpus is None):
            raise ValueError("use backend: cpu with no gpus, or a cuda backend with gpus: [...]")
        if self.flow_gpu is not None and self.backend == "cpu":
            raise ValueError("flow_gpu needs a cuda backend; on cpu the flow trainers run on the cpu.")
        if self.flow_gpu is not None and self.flow_gpu in self.gpus:
            raise ValueError(f"flow_gpu {self.flow_gpu} is a sampling GPU (gpus: {self.gpus}); use another one.")
        return self

    @model_validator(mode="after")
    def _validate_gpus(self):
        if self.gpus is not None:
            visible = _jax_gpus(self.gpus)
            if len(self.gpus) != len(visible):
                raise ValueError(
                    f"gpus {self.gpus} does not match the GPUs JAX sees: {visible}. "
                    "Check CUDA_VISIBLE_DEVICES or jax_cuda_visible_devices."
                )
        return self


def _jax_gpus(gpus: list[int]) -> list:
    """Pin JAX to ``gpus`` and return the GPU devices it then sees.

    The pin is process-wide and takes effect only before JAX starts its GPU backend: afterwards JAX keeps the
    devices it started with (e.g. every card, each with its memory preallocated), which the count check reports.
    """
    import jax
    import os
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"  # avoid preallocating every card's memory
    jax.config.update("jax_cuda_visible_devices", ",".join(str(gpu) for gpu in gpus))
    
    return _keeping_current_device(lambda: jax.devices("gpu"))


def _keeping_current_device(call):
    """``call()``, with the CUDA device that was current before it made current again after it."""
    try:
        import cupy
    except ImportError:
        return call()
    # ! JAX's device discovery leaves the last card current on this thread: the general setup that follows would
    # ! build its data, orbit table and sensitivity arrays on that card instead of on gpus[0].
    device = cupy.cuda.runtime.getDevice()
    try:
        return call()
    finally:
        cupy.cuda.runtime.setDevice(device)

class BlockConfig(BaseModel):
    """One source/noise block. Type-specific fields are validated in a later step."""

    model_config = ConfigDict(extra="allow")

    type: str
    enabled: bool = True

# --- Data section --- #

class FilterSpec(_Section):
    cutoff: PositiveFloat  # Hz
    order: PositiveInt = 2
    zero_phase: bool = True

class TrimSpec(_Section):
    duration: Duration  # seconds, or a fraction when is_percent
    is_percent: bool = False
    trimming_type: Literal["from_each_end", "keep_from_start", "discard_from_start"] = "from_each_end"

class DownsampleSpec(_Section):
    """Resample to fs=1/dt with dt taken from the data section."""

    window: tuple[str, float] = ("kaiser", 31.0)

class AafilterSpec(_Section):
    """Anti-aliasing filter for downsampling."""
    attenuation: float = 186.2 # [dB]
    freq1: float = 0.09432 # [Hz]
    freq2: float = 0.20585 # [Hz]
    fs: float = 4.0 # [Hz]

class L1OrbitsSpec(_Section):
    """Orbits read from the mojito L1 data folder (``lisatools.detector.L1Orbits``)."""

    type: Literal["l1"]
    frame: Literal["icrs", "ecliptic"] = "icrs"
    armlength: PositiveFloat | None = None  # None -> L1Orbits' own default
    force_backend: Literal["cpu", "cuda11x", "cuda12x", "cuda13x"] = "cpu"


class EqualArmlengthOrbitsSpec(_Section):
    """Packaged equal-armlength orbit file (``EqualArmlengthOrbits``)."""

    type: Literal["equal_armlength"]
    force_backend: Literal["cpu", "cuda11x", "cuda12x", "cuda13x"] = "cpu"


class ESAOrbitsSpec(_Section):
    """Packaged ESA trailing orbit file (``ESAOrbits``)."""

    type: Literal["esa"]
    force_backend: Literal["cpu", "cuda11x", "cuda12x", "cuda13x"] = "cpu"

OrbitsSpec = Annotated[
    L1OrbitsSpec | EqualArmlengthOrbitsSpec | ESAOrbitsSpec, Field(discriminator="type")
]

# Which orbit types each loader can build (L1DataLoader passes the L1 orbit file to the class).
_ORBITS_PER_LOADER = {"mojito_l1": ("l1",)}

class DataSection(_Section):
    loader: Literal["mojito_l1"] = "mojito_l1"
    path: RunPath
    source_types: list[str]
    source_ids: dict[str, list[int]] = Field(default_factory=dict)
    orbits: OrbitsSpec = Field(default_factory=lambda: L1OrbitsSpec(type="l1"))
    reference_time: float | None = None  # absolute SSB time (s) the source waveforms are referenced to
    Tobs: Duration
    dt: Duration                      # seconds: `dt: 5.0` or `dt: 5 s`
    highpass: FilterSpec | None = None
    lowpass: FilterSpec | None = None
    aafilter: AafilterSpec | Literal["mojito"] | None = "mojito" # attenuation, freq1, freq2, fs; used only for the downsampling done by L01
    downsample: DownsampleSpec | None = None
    trim: TrimSpec | None = None
    alias_correction: bool = True  # whether to apply the alias correction to the data (default: True)
    # keep a time-domain residual (one shared CPU AnalysisContainer, walker 0) next to the analysis-domain
    # ones; the seeded signals are subtracted from it through the blocks' TD generators (td_waveform)
    keep_td: bool = False


    @model_validator(mode="after")
    def _orbits_match_loader(self):
        allowed = _ORBITS_PER_LOADER[self.loader]
        if self.orbits.type not in allowed:
            raise ValueError(
                f"loader {self.loader!r} can build orbits of type {allowed}, got {self.orbits.type!r}."
            )
        return self

    @model_validator(mode="after")
    def _filters_need_explicit_trim(self):
        if (self.highpass is not None or self.lowpass is not None) and self.trim is None:
            raise ValueError(
                "filtering without data.trim makes process() trim 100 h from each end; set data.trim."
            )
        return self

    @model_validator(mode="after")
    def _validate_aafilter(self):
        if self.aafilter is None:
            return self
        if isinstance(self.aafilter, str):
            if self.aafilter != "mojito":
                raise ValueError(f"data.aafilter: unknown string {self.aafilter!r}; use a dict or 'mojito'.")
            self.aafilter = AafilterSpec()  # mojito's default values
        return self

# --- Domain section --- #

class _Band(_Section):
    min_freq: PositiveFloat
    max_freq: PositiveFloat

    @model_validator(mode="after")
    def _ordered(self):
        if self.min_freq >= self.max_freq:
            raise ValueError(f"min_freq ({self.min_freq}) must be below max_freq ({self.max_freq}).")
        return self


class FDDomain(_Band):
    type: Literal["fd"]


class STFTDomain(_Band):
    type: Literal["stft"]
    segment_duration: Duration  # -> STFTSettings.make_factory(big_dt=...)
    # Segments covering each data sample: 1 is the contiguous grid; 3 or more overlaps segments
    # segment_duration / overlap apart under a Tukey alpha = 1 window, the window section unused.
    overlap: int = 1  # -> STFTSettings(overlap=...)
    # The overlapping grid's segment window (data and templates): symmetric, zero on the first and
    # the last sample (LAT's tukey()), or periodic. Overlap above 1 only.
    segment_window: Literal["symmetric", "periodic"] = "symmetric"  # -> STFTSettings(sym_window=...)

    @model_validator(mode="after")
    def _overlap_is_valid(self):
        if not (self.overlap == 1 or self.overlap >= 3):
            raise ValueError(
                f"domain.overlap must be 1 (contiguous segments) or at least 3, got {self.overlap}: "
                "a Tukey window's squares sum to a constant only at a hop of a third of the segment "
                "or less."
            )
        # * By value, not by the fields given: the run snapshot writes every field back.
        if self.overlap == 1 and self.segment_window != "symmetric":
            raise ValueError(
                "domain.segment_window applies to overlapping segments (domain.overlap >= 3); "
                "contiguous segments take the window section."
            )
        return self


Domain = Annotated[FDDomain | STFTDomain, Field(discriminator="type")]

# --- Window section --- #

WindowType = Literal[
    "tukey", "planck", "kaiser", "hamming", "hanning", "welch", "rectangular",
    "blackman-harris", "bh92", "nuttall", "nuttall3", "nuttall3a", "nuttall3b",
    "nuttall4", "nuttall4a", "nuttall4b", "nuttall4c",
]


# The fraction of its span a window's taper may take, for the types that read alpha = taper / span as a taper
# (utility.windowfun): tukey asserts 0 < alpha < 1, planck tapers both ends by alpha. The others ignore it or read it
# as a shape parameter (kaiser's beta).
WINDOW_TAPER_LIMITS = {"tukey": 1.0, "planck": 0.5}


class WindowSection(_Section):
    type: WindowType = "tukey"
    taper_duration: Literal["auto"] | Duration = "auto"  # auto -> 1/domain.min_freq (builder)
    normalize: bool = False  # pass the window to the sensitivity backend (window_values)

# --- Sensitivity section --- #

# Constructor arguments GeneralSetup fills in itself; never given in the YAML.
_ENGINE_FILLED = frozenset({"settings", "orbits", "force_backend", "window_values"})


def _sensitivity_class(name: str) -> type:
    from lisatools import sensitivity  # local: only needed to check this section

    cls = getattr(sensitivity, name, None)
    if not isinstance(cls, type):
        raise ValueError(f"lisatools.sensitivity has no class {name!r}.")
    return cls

def _init_params(cls: type) -> set[str] | None:
    """Names ``cls.__init__`` accepts; ``None`` if it takes ``**kwargs`` (anything goes)."""
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return None
    return set(params) - {"self"}

class SensitivitySection(_Section):
    """A class from ``lisatools.sensitivity`` and the kwargs for its ``__init__``."""

    class_name: str = Field(alias="class")
    kwargs: dict[str, Any] = Field(default_factory=dict)
    fixed_psd_kwargs: dict[str, Any] | None = None  # call kwargs; used only without a psd block

    @model_validator(mode="after")
    def _kwargs_match_class(self):
        given = set(self.kwargs)
        if given & _ENGINE_FILLED:
            raise ValueError(f"{sorted(given & _ENGINE_FILLED)} are filled in by the engine; remove them.")
        accepted = _init_params(_sensitivity_class(self.class_name))
        if accepted is not None and given - accepted:
            raise ValueError(
                f"{self.class_name} does not accept {sorted(given - accepted)}; "
                f"it takes {sorted(accepted - _ENGINE_FILLED)}."
            )
        return self

#--- Global metadata section ---#

class MetadataSection(_Section):
    codename: str | None = "Erebor"
    version: str | None = Field(default=None, pattern=r"^[^_]+_.+$")  # "<run_type>_<run_id>"
    contact: str | None = None
    code_link: str | None = None
    input_data_link: str | None = None
    input_reference: str | None = None
    noise_model: str | None = None
    noise_model_code_link: str | None = None
    comment: str | None = None


#--- Recipe section ---#

class StockRecipeSpec(_Section):
    """A recipe from ``build_recipe.STOCK_RECIPES`` and its kwargs."""

    class_name: str = Field(default="StockRecipe", alias="class")
    kwargs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known_recipe(self):
        from .build_recipe import make_stock_recipe  # local: build_recipe is the runtime side

        make_stock_recipe(self.class_name, self.kwargs)
        return self


class RecipeFile(_Section):
    """A Python file whose ``function`` adds the recipe steps once the library has seeded the state."""

    file: RunPath
    function: str = "setup_recipe"
    # whether the function takes the ``l2d`` RecipeContext (the blocks' moves and stage settings), read at load
    _takes_l2d: bool = PrivateAttr(default=False)

    @model_validator(mode="after")
    def _function_fits(self):
        from .build_recipe import load_recipe_function

        fn = load_recipe_function(self.file, self.function)
        self._takes_l2d = "l2d" in inspect.signature(fn).parameters
        return self


def _recipe_kind(v):
    if isinstance(v, dict):
        return "file" if "file" in v else "class"
    return "file" if isinstance(v, RecipeFile) else "class"


RecipeRef = Annotated[
    Annotated[StockRecipeSpec, Tag("class")] | Annotated[RecipeFile, Tag("file")],
    Discriminator(_recipe_kind),
]


class RunConfig(_Section):
    schema_version: int
    run: RunSection
    sampler: SamplerSection
    compute: ComputeSection = Field(default_factory=ComputeSection)
    blocks: dict[str, BlockSpec] = Field(default_factory=dict)
    data: DataSection
    domain: Domain
    metadata: MetadataSection = Field(default_factory=MetadataSection)
    window: WindowSection = Field(default_factory=WindowSection)
    sensitivity: SensitivitySection
    recipe: RecipeRef = Field(default_factory=StockRecipeSpec)  # absent -> the stock recipe, no kwargs

    @field_validator("schema_version")
    @classmethod
    def _known_version(cls, v: int) -> int:
        if v != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {v}; this code reads {SCHEMA_VERSION}.")
        return v

    @model_validator(mode="after")
    def _normalize_needs_window_values(self):
        if self.window.normalize:
            accepted = _init_params(_sensitivity_class(self.sensitivity.class_name))
            if accepted is not None and "window_values" not in accepted:
                raise ValueError(
                    f"window.normalize has no effect: {self.sensitivity.class_name} takes no window_values."
                )
        return self

    @property
    def taper_duration(self) -> float:
        """The window taper in seconds: ``window.taper_duration``, or ``1 / domain.min_freq`` when ``auto``."""
        taper = self.window.taper_duration
        return 1.0 / self.domain.min_freq if taper == "auto" else float(taper)

    @model_validator(mode="after")
    def _window_fits_the_domain(self):
        """The taper must fit the span the window covers (GeneralSetup: alpha = taper / span).

        STFT: the span is one segment, a whole number of data.dt steps, so the check is exact. FD: the span is the
        preprocessed data, at most data.Tobs (trimming shortens it), so only taper < limit * Tobs is checked here.
        """
        if self.domain.type == "stft":
            steps = self.domain.segment_duration / self.data.dt
            if abs(steps - round(steps)) > 1e-10 * steps:
                raise ValueError(
                    f"domain.segment_duration ({self.domain.segment_duration} s) must be a whole number of "
                    f"data.dt ({self.data.dt} s)."
                )
            if self.domain.overlap != 1:
                # * The segments take the grid's own Tukey alpha = 1 window (STFTSettings.segment_window).
                if round(steps) % self.domain.overlap:
                    raise ValueError(
                        f"the hop domain.segment_duration / domain.overlap must be a whole number of data.dt: "
                        f"{round(steps)} samples per segment do not divide by {self.domain.overlap}."
                    )
                # * By value, not by the fields given: the run snapshot writes every field back.
                defaults = WindowSection()
                unused = {
                    name for name in ("type", "taper_duration")
                    if getattr(self.window, name) != getattr(defaults, name)
                }
                if unused:
                    raise ValueError(
                        f"window.{', window.'.join(sorted(unused))} apply to contiguous segments only: overlapping "
                        "segments (domain.overlap >= 3) take their own Tukey alpha = 1 window "
                        "(domain.segment_window)."
                    )
                return self
            span, what = float(self.domain.segment_duration), "an stft segment"
        else:
            span, what = float(self.data.Tobs), "the data (data.Tobs)"
        limit = WINDOW_TAPER_LIMITS.get(self.window.type)
        if limit is not None and not self.taper_duration < limit * span:
            source = "auto = 1/domain.min_freq" if self.window.taper_duration == "auto" else "window.taper_duration"
            raise ValueError(
                f"the {self.window.type} taper ({source} = {self.taper_duration:g} s) must be below {limit:g} of "
                f"{what} ({span:g} s): lengthen the segment or give a shorter window.taper_duration."
            )
        return self

    @model_validator(mode="after")
    def _extra_moves_fit_the_domain(self):
        """An extra move the block's table marks ``stft_only`` needs an STFT domain (the block cannot see it)."""
        for name, block in self.blocks.items():
            if not block.enabled:
                continue
            for key, spec in (getattr(block, "extra_moves", None) or {}).items():
                if block.EXTRA_MOVES[spec.class_name].stft_only and self.domain.type != "stft":
                    raise ValueError(
                        f"block {name!r}: extra_moves {key} ({spec.class_name}) runs on an stft domain only, not "
                        f"{self.domain.type}."
                    )
        return self

    @model_validator(mode="after")
    def _blocks_fit_the_run(self):
        """Check the blocks against the data section (reference time, source ids and types)."""
        data = self.data
        source_types = {s.lower() for s in data.source_types}
        for name, block in self.blocks.items():
            if name != block.type:
                raise ValueError(f"blocks/{name} has type {block.type!r}; name the file {block.type}.yaml.")
            if not block.enabled:
                continue
            # a ladder may use a subset of the sampler's temperatures, never more (galfor has none: the psd move's)
            tempering = getattr(block, "tempering", None)
            ntemps = None if tempering is None else tempering.rungs  # len(betas) or ntemps
            what = "the length of tempering.betas" if tempering is not None and tempering.betas else "tempering.ntemps"
            if ntemps is not None and ntemps > self.sampler.ntemps:
                raise ValueError(
                    f"block {name!r}: {what} ({ntemps}) is above sampler.ntemps ({self.sampler.ntemps})."
                )
            if ntemps is not None and block.FULL_LADDER and ntemps != self.sampler.ntemps:
                raise ValueError(
                    f"block {name!r}: its ladder spans every temperature; {what} ({ntemps}) "
                    f"must equal sampler.ntemps ({self.sampler.ntemps}) or be left out."
                )
            if tempering is not None and tempering.Tmax is not None:
                # * The ladder must keep decreasing, with the cold chain at beta 1.
                rungs = ntemps or self.sampler.ntemps
                second_hottest = tempering.ratio ** (rungs - 2) if rungs >= 2 else None
                if second_hottest is None or tempering.Tmax <= second_hottest:
                    raise ValueError(
                        f"block {name!r}: tempering.Tmax ({tempering.Tmax}) needs at least two rungs and must be "
                        f"above the second-hottest rung's temperature, ratio ** (ntemps - 2) = {second_hottest}."
                    )
            if block.NEEDS_REFERENCE_TIME and data.reference_time is None:
                raise ValueError(f"block {name!r} needs data.reference_time (absolute SSB time, in seconds).")
            if isinstance(block, SourceBlock):
                key = block.SOURCE_IDS_KEY
                if key not in source_types:
                    raise ValueError(f"block {name!r} needs {key!r} in data.source_types.")
                if block.nleaves == "auto" and not data.source_ids.get(key):
                    raise ValueError(f"block {name!r}: nleaves: auto needs data.source_ids[{key!r}].")
        return self

    @model_validator(mode="after")
    def _block_stages_are_recipe_stages(self):
        """A block's ``stages`` keys, and the ``stage_weights`` keys of its ``extra_moves``, must be stages of the
        stock recipe.

        A recipe file decides its own steps, so their names are checked once it has run
        (``build_recipe.check_recipe_uses_the_blocks``); here, it must at least take ``l2d``, the only way it gets
        the blocks' extra moves and stage settings.
        """
        if not isinstance(self.recipe, StockRecipeSpec):
            uses = sorted(
                f"{name}.{key}" for name, block in self.blocks.items() if block.enabled
                for key in ("stages", "extra_moves", "adaptive_repeats") if getattr(block, key, None)
            )
            if uses and not self.recipe._takes_l2d:
                raise ValueError(
                    f"{uses} are set, but the recipe function {self.recipe.function} takes no l2d argument, so it "
                    "never gets them: add l2d to its parameters and build the steps from l2d.block_moves "
                    "(build_recipe.JointPEMoves), l2d.move_settings and l2d.adaptive_repeats."
                )
            return self
        from .build_recipe import make_stock_recipe  # local: build_recipe is the runtime side

        names = make_stock_recipe(self.recipe.class_name, self.recipe.kwargs).stage_names
        for name, block in self.blocks.items():
            if not block.enabled:
                continue
            named = {"stages": set(getattr(block, "stages", None) or ())}
            for key, spec in (getattr(block, "extra_moves", None) or {}).items():
                named[f"extra_moves {key} stage_weights"] = set(spec.stage_weights)
                named[f"extra_moves {key} stages"] = set(spec.stages)
            for where, stages in named.items():
                unknown = sorted(stages - set(names))
                if unknown:
                    raise ValueError(f"block {name!r}: {where} {unknown} are not recipe stages {names}.")
            if getattr(block, "adaptive_repeats", None) is not None:
                # tuned in the stages before the last that leave num_prop_repeats to it
                tuning = [
                    stage for stage in names[:-1]
                    if stage not in block.stages or block.stages[stage].num_prop_repeats is None
                ]
                if not tuning:
                    raise ValueError(
                        f"block {name!r}: adaptive_repeats tunes the repeats in the stages before the last "
                        f"({names[-1]!r}) that set no num_prop_repeats of their own; there is none in {names}."
                    )
        return self

    @model_validator(mode="after")
    def _galfor_rides_on_psd(self):
        """galfor is sampled by the psd move, through the sensitivity's galactic grid."""
        galfor = self.blocks.get("galfor")
        if galfor is None or not galfor.enabled:
            return self
        psd = self.blocks.get("psd")
        if psd is None or not psd.enabled:
            raise ValueError("the galfor block is sampled by the psd move; add an enabled psd block.")
        accepted = _init_params(_sensitivity_class(self.sensitivity.class_name))
        if accepted is not None and "galactic_grid_kwargs" not in accepted:
            raise ValueError(f"the galfor block needs a sensitivity with a galactic grid; {self.sensitivity.class_name} has none.")
        if not self.sensitivity.kwargs.get("galactic_grid_kwargs"):
            raise ValueError(
                "the galfor block needs sensitivity.kwargs.galactic_grid_kwargs (R_d, z_d, ...); "
                "without the grid the sensitivity has no galaxy and galfor would sample nothing."
            )
        return self


def load_run(path: str | Path) -> RunConfig:
    """Load a run folder (``global.yaml`` + ``blocks/*.yaml``) or a single resolved config file.

    Relative paths inside are relative to that folder (for a file: the folder it sits in).
    """
    path = Path(path).absolute()
    if path.is_dir():
        raw = read_yaml(path / "global.yaml")
        if "blocks" in raw:
            raise ValueError("global.yaml must not define 'blocks'; use one file per block in blocks/.")
        raw["blocks"] = {p.stem: read_yaml(p) for p in sorted((path / "blocks").glob("*.yaml"))}
        run_dir = path
    else:
        raw = read_yaml(path)
        run_dir = path.parent
    return RunConfig.model_validate(raw, context={"run_dir": run_dir})


def dump_run(cfg: RunConfig, path: str | Path) -> Path:
    """Write ``cfg`` fully resolved (defaults filled, paths absolute) as one reloadable YAML file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg.model_dump(mode="json", by_alias=True), f, sort_keys=False)
    return path