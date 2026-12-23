"""Pieces shared by every block type: schema parts, class lookup + kwarg checks, build helpers."""
from __future__ import annotations

import importlib
import inspect
import os
import warnings
from types import SimpleNamespace
from copy import deepcopy
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple, Annotated, TYPE_CHECKING, List
import numpy as np
from pydantic import (
    BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt, model_validator,
    Discriminator, Tag,
    field_validator,
)

from .utility import find_class, accepted_kwargs, check_kwargs, prior_class
from ..generators import SignalGen, WaveformHandle
from ..typing import RunPath

if TYPE_CHECKING:
    from ereborpriors.base import GFBasePrior
    from lisatools.globalfit.engine import GeneralSetup

# Waveform constructor arguments the builder fills from GeneralSetup / the block's time_reference.
ENGINE_WAVEFORM_KWARGS = frozenset({
    "waveform_t0", "data_td_settings", "sampling_frequency", "orbits", "tukey_alpha",
    "stft_dt", "freq_min", "freq_max", "force_backend",
})
MOVE_MODULES = ("eryn.moves", "lisatools.sampling.moves.skymodehop")
# filled by the block builder (e.g. MBHBlock.filled_move_kwargs); the YAML gives only `which` and the weight
ENGINE_MOVE_KWARGS = {"SkyMove": frozenset({"ind_map", "coord_frame", "to_lisa_frame", "from_lisa_frame"})}
ENGINE_PRIOR_KWARGS = frozenset({"observation_time", "orbits", "reference_time"})  # filled from GeneralSetup

# flow: classes and the arguments the builder fills (make_flow_move); eryn.flows imports torch only for
# the torch classes, on lookup
FLOW_MODULES = ("eryn.flows",)
FLOW_MODEL_FILLED = frozenset({"dims", "device", "conditioning", "data_transform", "seed"})
FLOW_TRANSFORM_FILLED = frozenset({"ndim", "periodic"})
FLOW_TRAINER_FILLED = frozenset({"flow", "worker_device", "seed", "save_path", "diagnostics_dir"})
FLOW_GAUSSIAN_FILLED = frozenset({"flow", "branch_name", "flow_params", "executor", "harvest_every", "harvest_temp_index"})

# PE move arguments the recipe fills (build_recipe.py); the YAML gives only the knobs.
SPECIAL_SOURCE_MOVE_FILLED = frozenset({
    "dcga", "acs", "waveform_gen", "branch_name", "coords_shape", "waveform_gen_method", "waveform_gen_kwargs",
    "waveform_like_method", "waveform_like_kwargs", "num_repeats", "transform_fn", "priors", "inner_moves",
    "betas_all", "temperature_control", "Tmax", "periodic", "name", "flow_buffer_thin",
})
GENERIC_SOURCE_MOVE_FILLED = frozenset({
    "branch_name", "wave_gen", "waveform_gen_kwargs", "waveform_like_kwargs", "num_repeats", "inner_moves",
    "transform", "betas", "Tmax", "move_name",
    # passed on to ResidualAddOneRemoveOneMove by the builder itself
    "coords_shape", "waveform_gen", "acs", "transform_fn", "priors", "betas_all", "name",
})
SPECIAL_PSD_MOVE_FILLED = frozenset({
    "dcga", "acs", "priors", "max_logl_mode", "name", "num_repeats", "psd_transform_fn", "galfor_transform_fn",
    "sensitivity_backend", "temperature_control", "periodic", "use_gpu",
})
GENERIC_PSD_MOVE_FILLED = frozenset({"branch_name", "num_repeats", "Tmax", "betas"})
# search interface arguments the builder fills from the prior (make_search_interface)
SEARCH_INTERFACE_FILLED = frozenset({"transform", "periodic"})


class PEMove(NamedTuple):
    """A class a block may name in ``pe_move``: where it lives and which arguments the recipe fills."""

    module: str
    filled: frozenset[str]
    forwards_to: str | None = None  # "<module>.<Class>" that receives the class's **kwargs


SPECIAL_MOVES = "lisatools.globalfit.moves"
GENERIC_MOVES = "lisatools.globalfit.recipe"
RESIDUAL_MOVE = "lisatools.globalfit.moves.addremovemove.ResidualAddOneRemoveOneMove"

class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClassSpec(_Spec):
    class_name: str = Field(alias="class")
    kwargs: dict[str, Any] = Field(default_factory=dict)


class WaveformSpec(ClassSpec):
    runtime_kwargs: dict[str, Any] = Field(default_factory=dict)  # -> Settings.waveform_kwargs


class TDWaveformSpec(_Spec):
    """The block's time-domain TDI generator: ``method`` of the block's own waveform, or of ``class``.

    Without ``class`` the block's waveform instance is reused (one waveform object for the PE move and both
    generators) and ``kwargs`` must be empty. With ``class`` (a separate generator, e.g. for GBs) ``kwargs``
    are its constructor arguments next to the engine-filled ones it accepts. ``runtime_kwargs`` go to every
    call (default: the block's ``waveform.runtime_kwargs`` without ``class``, none with it).
    """

    class_name: str | None = Field(default=None, alias="class")
    method: str | None = None  # None -> the block's TD_WAVEFORM_METHOD
    kwargs: dict[str, Any] = Field(default_factory=dict)
    runtime_kwargs: dict[str, Any] | None = None


class MoveSpec(ClassSpec):
    weight: PositiveFloat = 1.0

class StageSpec(_Spec):
    """A source block's PE-move settings during one recipe stage (``recipe.kwargs.stages``).

    Left-out keys take the block's own values (``num_prop_repeats``, ``inner_moves[*].weight``, ``flow.weight``),
    so every stage sets the move completely and a restart into it is deterministic. A weight of 0 switches a
    move off for the stage.
    """

    num_prop_repeats: PositiveInt | None = None
    inner_move_weights: list[NonNegativeFloat] | None = None  # in the order of the block's inner_moves
    flow_weight: NonNegativeFloat | None = None
    # Anything else of the PE move: attribute path -> value, set when the stage starts (recipe.set_attribute).
    # The path goes through attributes and integer indices and may end on a method, which is then called with
    # the value (a dict as keyword arguments): {flow_buffer_thin: 10, "moves[-1].executor.tune": {train_every: 10}}.
    # They stay set in the later stages (a restart into a later stage sets them again, in the stages' order).
    attributes: dict[str, Any] = Field(default_factory=dict)

    @property
    def needs_apply_settings(self) -> bool:
        return any(v is not None for v in (self.num_prop_repeats, self.inner_move_weights, self.flow_weight))


class MoveStageSpec(_Spec):
    """What a recipe stage sets on ONE move of a block with several (a gb ``extra_moves`` entry): attribute
    path -> value, as ``StageSpec.attributes``, set after the block's own ``stages`` and going over them."""

    attributes: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _paths_read(self):
        from lisatools.utils.utility import attribute_path

        for path in self.attributes:
            attribute_path(path)
        return self


class AdaptiveRepeatsSpec(_Spec):
    """A source block's proposal repeats follow its inner autocorrelation time (``recipe.RepeatController``).

    In every recipe stage but the last the repeats go to ``per_act`` inner ACTs, starting from the block's
    ``num_prop_repeats``; the last stage, which keeps its samples, runs with the value reached, fixed. A stage
    whose ``stages`` entry sets ``num_prop_repeats`` runs with that number instead.
    """

    min: PositiveInt = 10
    max: PositiveInt = 500
    per_act: PositiveFloat = 2.0  # inner ACTs per iteration
    every: PositiveInt = 10  # iterations of the block's move between updates
    window: PositiveInt = 20  # iterations of the block's move the ACT is measured over
    max_step: float = Field(default=2.0, gt=1.0)  # largest factor the repeats change by in one update

    @model_validator(mode="after")
    def _bounds(self):
        if self.min > self.max:
            raise ValueError(f"adaptive_repeats: min ({self.min}) is above max ({self.max}).")
        if self.window < self.every:
            raise ValueError(f"adaptive_repeats: window ({self.window}) is below every ({self.every}).")
        return self


class TemperingSpec(_Spec):
    ntemps: PositiveInt | None = None  # None -> sampler.ntemps
    ratio: float | None = Field(default=1.2, gt=1.0)  # geometric ladder: betas = ratio ** -arange(ntemps)
    # the hottest rung's temperature: its beta becomes 1 / Tmax, the other rungs stay ratio ** -k
    Tmax: float | None = Field(default=None, gt=1.0)
    # the ladder itself, coldest first (strictly decreasing, in (0, 1]); replaces ntemps, ratio and Tmax
    betas: list[float] | None = None

    @model_validator(mode="after")
    def _ladder_is_consistent(self):
        if self.betas is None:
            return self
        # * by value, not by fields set: a snapshot writes every field out (ratio at its default, the others None)
        clashing = [key for key in ("ntemps", "ratio", "Tmax") if getattr(self, key) != type(self).model_fields[key].default]
        if clashing:
            raise ValueError(f"tempering.betas gives the ladder itself; leave out {clashing}.")
        betas = np.asarray(self.betas, dtype=float)
        # * The cold chain samples the posterior: the ladder starts at beta 1, as the ratio and Tmax ladders do.
        if betas.size == 0 or np.any(np.diff(betas) >= 0) or betas[0] != 1.0 or betas[-1] <= 0.0:
            raise ValueError(
                f"tempering.betas {self.betas} must be a strictly decreasing list from 1.0 (the cold chain), "
                "positive to the end."
            )
        return self

    @property
    def rungs(self) -> int | None:
        """The ladder's number of rungs when the spec fixes it (betas or ntemps); None -> sampler.ntemps."""
        return len(self.betas) if self.betas is not None else self.ntemps

class FlowSpec(_Spec):
    """A normalizing-flow proposal (``ConditionalFlowMove``) trained online by a ``ProcessExecutor``.

    With ``parameters`` the flow covers only those columns of the prior's input basis and the other columns
    take a Gaussian random walk, in one ``FlowGaussianMove`` (each proposal moves one half, the flow's with
    probability ``flow_prob``); ``gaussian`` holds its arguments (default: ``flow_prob`` 0.5 and a per-leaf
    covariance adapted from the chain, ``{adapt_cov: true}``). The builder
    fills the flow's dimensions, leaf conditioning, periodic map, seed, trainer device (``compute.flow_gpu``,
    the cpu without it) and output paths; the trainer is started by the setup function.
    """

    weight: PositiveFloat  # among the block's inner moves
    parameters: list[str] | None = None  # names in the prior's input basis; None -> every column
    gaussian: dict[str, Any] | None = None  # FlowGaussianMove kwargs for the columns outside parameters
    model: ClassSpec  # a Flow from eryn.flows, e.g. ZukoFlow
    data_transform: ClassSpec | None = None  # a DataTransform from eryn.flows; None -> the flow's default
    trainer: dict[str, Any] = Field(default_factory=dict)  # ProcessExecutor kwargs (incl. fit_kwargs)

    @model_validator(mode="after")
    def _classes_and_kwargs(self):
        from eryn.flows import DataTransform, Flow, ProcessExecutor
        from eryn.moves import FlowGaussianMove

        if self.parameters is not None and (not self.parameters or len(set(self.parameters)) != len(self.parameters)):
            raise ValueError("flow.parameters must be distinct names, at least one.")
        if self.gaussian is not None and self.parameters is None:
            raise ValueError("flow.gaussian moves the columns outside flow.parameters; give parameters too.")

        model = resolve_class(self.model.class_name, FLOW_MODULES)
        if not issubclass(model, Flow):
            raise ValueError(f"flow.model {self.model.class_name!r} is not a Flow.")
        # only the filled names: a flow hands the rest to its backend (e.g. ZukoFlow -> zuko), which checks them
        if set(self.model.kwargs) & FLOW_MODEL_FILLED:
            raise ValueError(f"{sorted(set(self.model.kwargs) & FLOW_MODEL_FILLED)} are filled in by the builder; remove them.")
        if self.data_transform is not None:
            transform = resolve_class(self.data_transform.class_name, FLOW_MODULES)
            if not issubclass(transform, DataTransform):
                raise ValueError(f"flow.data_transform {self.data_transform.class_name!r} is not a DataTransform.")
            check_kwargs(self.data_transform.kwargs, transform, FLOW_TRANSFORM_FILLED)
        check_kwargs(self.trainer, ProcessExecutor, FLOW_TRAINER_FILLED)
        if self.gaussian is not None:
            check_kwargs(self.gaussian, FlowGaussianMove, FLOW_GAUSSIAN_FILLED)
        return self


class InfoMatrixSpec(_Spec):
    """The settings of a source block's information matrix (``lisatools.globalfit.infomatrix.InfoMatrixGenerator``).

    The generator gives the starting scatter of ``search.spread: info_matrix``. The builder gives it the branch
    prior, or one prior per source with ``proposal_priors``; the waveform, the PSD and the grid reach it at each
    call. ``distance_cap`` shortens the scatter where the waveform is not linear over one sigma.
    """

    more_accurate: bool = True  # five-point stencil for the derivatives (three-point without)
    # the ladder of derivative steps to choose from: one for every parameter, or one per parameter;
    # None -> the default ladder of lisatools.diagnostic.estimate_eps
    steps: list[float] | list[list[float]] | None = None
    # estimate a leaf's derivative steps again after this many uses; None -> once per leaf
    eps_every: PositiveInt | None = None
    # cap of the starting scatter: each principal axis of the scatter is shortened until one sigma along it
    # changes the waveform by at most this <dh|dh>; None -> no cap
    distance_cap: PositiveFloat | None = None
    # largest number of passes of the refined route, for sources whose parameters are strongly correlated (EMRIs):
    # the derivatives are taken along directions the matrix finds itself (the principal axes of the pass before)
    # and `steps` / `eps_every` are not used; 0 -> the plain route, derivatives along the parameters
    refine_passes: NonNegativeInt = 0
    # keyword arguments added to every waveform call of the information matrix, over the block's runtime_kwargs
    # (e.g. a lower mode_selection_threshold: derivatives need a smoother waveform than the likelihood does);
    # None -> the waveform as the likelihood calls it
    waveform_kwargs: dict[str, Any] | None = None


class SearchSpec(_Spec):
    """How a block's walkers are seeded: the arguments of the branch's search interface.

    The interface (``lisatools.globalfit.searches``) gets the prior's transform and periodicity from
    the builder and seeds through the inverse transform (``GlobalFit.load_info``, fresh starts). A block
    without ``search`` gets its ``DEFAULT_SEARCH``: none for source branches (they start empty), ``prior`` for
    psd/galfor. The psd max-likelihood search runs whatever the seeding. ``spread`` scatters the walkers
    around a point: numbers, or ``info_matrix`` for the covariance from the information matrix at each
    source's point (mbh, emri, sobbh; a ``catalog`` or ``point_estimate`` search over all parameters, with the
    block's ``info_matrix`` settings). ``multimodal`` (a ``point_estimate`` search) seeds each source around
    several points, the modes of its posterior, with equal shares of the walkers. ``kwargs`` are the interface
    class's own arguments (e.g. ``evolve_to_data_start`` of the GB interface), checked against that class
    at load.
    """

    search_type: Literal["prior", "distribution", "samples", "point_estimate", "catalog"] = "catalog"
    # samples / point estimates: a file or a folder (one file per source), each a .npy of physical values or an
    # .h5/.hdf5 catalogue table (one root dataset per catalogue column); catalog reads the injection catalogue, no file
    search_path: RunPath | None = None
    parameters_searched: list[str] | Literal["all"] = "all"  # names in the prior's input (sampling) basis
    # scalar, per-parameter (1-D), full covariance (2-D) or one covariance per leaf (3-D); or "info_matrix": the
    # covariance from the information matrix at each source's point (source blocks; see the block's info_matrix)
    spread: (
        Literal["info_matrix"] | float | list[float] | list[list[float]] | list[list[list[float]]] | None
    ) = None
    # with spread "info_matrix": the numeric spread (same forms as spread) of a source whose information matrix
    # cannot be computed (e.g. a search point on the edge of the prior); None -> such a source stops the run
    fallback_spread: float | list[float] | list[list[float]] | list[list[list[float]]] | None = None
    # point_estimate only: several points per source, one per mode of its posterior (a file per source holds
    # (num_modes, num_dim) rows; sources may have different numbers); the walkers are split evenly over the modes
    multimodal: bool = False
    is_eryn_backend: bool = False  # search results are an eryn backend, already in the sampling basis
    max_resample_tries: PositiveInt = 50  # redraws of walkers that land outside the prior around a point value
    kwargs: dict[str, Any] = Field(default_factory=dict)  # the interface class's own arguments

    @model_validator(mode="after")
    def _same_rules_as_the_interface(self):
        if self.search_type not in ("catalog", "prior") and self.search_path is None:
            raise ValueError(f"search_type {self.search_type!r} needs search_path.")
        if self.search_type == "catalog" and self.search_path is not None:
            raise ValueError(
                "search_type 'catalog' seeds from the injection catalogue and reads no search_path; give a search "
                "file as point_estimate (one point per source) or samples."
            )
        if self.search_type in ("catalog", "point_estimate") and self.spread is None:
            raise ValueError(f"search_type {self.search_type!r} needs spread.")
        if self.multimodal and self.search_type != "point_estimate":
            raise ValueError(
                f"multimodal seeds around several points per source: it needs search_type point_estimate, not "
                f"{self.search_type!r}."
            )
        if self.spread == "info_matrix":
            if self.search_type not in ("catalog", "point_estimate"):
                raise ValueError(
                    f"spread 'info_matrix' scatters around one point per source (search_type catalog or "
                    f"point_estimate), not with search_type {self.search_type!r}."
                )
            if self.parameters_searched != "all":
                raise ValueError(
                    "spread 'info_matrix' is the covariance of every parameter at the point: it needs "
                    "parameters_searched: all."
                )
        if self.fallback_spread is not None and self.spread != "info_matrix":
            raise ValueError(
                "fallback_spread is the numeric spread of the sources whose information matrix cannot be computed: "
                "it needs spread 'info_matrix'; a numeric spread goes in spread."
            )
        if self.search_path is not None and not self.search_path.exists():
            raise ValueError(f"search_path {self.search_path} does not exist.")
        return self

class StockPrior(_Spec):                                                                                                                              
    """A GFBasePrior subclass from ereborpriors.stock and its kwargs."""                                                                              
    class_name: str = Field(alias="class")                                                                                                            
    kwargs: dict[str, Any] = Field(default_factory=dict) 
    output_file: RunPath | None = None  # where to write the prior's YAML; relative paths are relative to the run folder                                                                                             
                                                                                                                                                    
    @model_validator(mode="after")                                                                                                                    
    def _class_and_kwargs(self):
        cls = prior_class(self.class_name)
        factory = getattr(cls, "prior_factory", cls)                                                                                                                 
        check_kwargs(self.kwargs, factory, ENGINE_PRIOR_KWARGS)                                                                  
        return self                                                                                                                                   
                                                                                                                                                    
                                                                                                                                                    
class ProposalPriorsSpec(_Spec):
    """Per-leaf priors for the PE move only: ``factory`` of a stock prior class returns one prior per source,
    indexed by source id (``data.source_ids``); leaf j gets the one of the j-th sorted source id."""
    class_name: str = Field(alias="class")
    factory: str = "per_source_prior_factory"
    kwargs: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _factory_and_kwargs(self):
        method = getattr(prior_class(self.class_name), self.factory, None)
        if not callable(method):
            raise ValueError(f"{self.class_name} has no factory {self.factory!r}.")
        check_kwargs(self.kwargs, method, ENGINE_PRIOR_KWARGS)
        return self


class PriorFile(_Spec):                                                                                                                               
    """A prior file for ``GFBasePrior.from_yaml``; relative paths are relative to the run folder."""                                                  
    file: RunPath
    output_file: RunPath | None = None  # where to write the prior's YAML; relative paths are relative to the run folder                                                                                                                                
                                                                                                                                                    
    @field_validator("file")                                                                                                                          
    @classmethod                                                                                                                                      
    def _exists(cls, v):                                                                                                                              
        if not v.is_file():                                                                                                                           
            raise ValueError(f"prior file {v} does not exist.")                                                                                       
        return v                                                                                                                                                                                                                                                             
                                                                                                                                                    
def _prior_kind(v):                                                                                                                                   
    if isinstance(v, dict):                                                                                                                           
        return "file" if "file" in v else "class"                                                                                                     
    return "file" if isinstance(v, PriorFile) else "class"                                                                                            
                                                                                                                                                    
                                                                                                                                                    
PriorRef = Annotated[                                                                                                                                 
    Annotated[StockPrior, Tag("class")] | Annotated[PriorFile, Tag("file")],                                                                          
    Discriminator(_prior_kind),                                                                                                                       
]                                                                                                                                                     

class Links(_Spec):
    prior_model_code_link: str = ""
    prior_model_config_file: str = ""

class SourceLinks(Links):
    waveform_model_code_link: str = ""

class BlockBase(_Spec):
    """Base class for all block specs: the branch's prior, seeding and links."""

    NEEDS_REFERENCE_TIME: ClassVar[bool] = False  # True -> data.reference_time is required
    SEARCH_INTERFACE: ClassVar[str]  # class in lisatools.globalfit.searches that seeds this branch
    # "distribution" is not implemented by the interface yet
    SEARCH_TYPES: ClassVar[tuple[str, ...]] = ("prior", "samples", "point_estimate", "catalog")
    # the interface's seeding without a `search:` (None -> no interface: load_info leaves the branch off)
    DEFAULT_SEARCH: ClassVar[SearchSpec | None] = None
    # True -> the block may scatter its seeds with the information matrix of its waveform (source blocks with a
    # Settings.signal_gen)
    SUPPORTS_INFO_MATRIX: ClassVar[bool] = False

    type: str  # block type == file stem == branch name (source_info / priors / recipe key)
    priors: PriorRef
    enabled: bool = True
    links: Links = Field(default_factory=Links)
    injection: dict[str, float] | None = None  # for diagnostic plots, keyed like the prior basis
    search: SearchSpec | None = None  # None -> no search interface (see SearchSpec)

    @model_validator(mode="after")
    def _search_type_is_available(self):
        if self.search is not None and self.search.search_type not in self.SEARCH_TYPES:
            raise ValueError(
                f"search_type {self.search.search_type!r} is not available for the {self.type!r} block; "
                f"use one of {list(self.SEARCH_TYPES)}."
            )
        return self

    @property
    def uses_info_matrix(self) -> bool:
        """The block scatters its seeds with the information matrix."""
        return self.search is not None and self.search.spread == "info_matrix"

    @model_validator(mode="after")
    def _info_matrix_is_available(self):
        given = getattr(self, "info_matrix", None) is not None  # by value: a snapshot writes the key out as null
        if (self.uses_info_matrix or given) and not self.SUPPORTS_INFO_MATRIX:
            raise ValueError(
                f"the {self.type!r} block has no information matrix: leave out spread 'info_matrix' and info_matrix."
            )
        return self

    @model_validator(mode="after")
    def _search_kwargs_fit_the_interface(self):
        if self.search is None or not self.search.kwargs:
            return self
        fields = sorted(set(self.search.kwargs) & set(SearchSpec.model_fields))
        if fields:
            raise ValueError(f"{fields} are search fields; give them next to search_type, not in search.kwargs.")
        interface = getattr(importlib.import_module("lisatools.globalfit.searches"), self.SEARCH_INTERFACE)
        check_kwargs(self.search.kwargs, interface, SEARCH_INTERFACE_FILLED)
        return self

    def parse_prior_information(self, g: GeneralSetup, reference_time: float | None=None) -> dict[str, Any]:
        """Return the prior, transform container, periodicity and basis for this block's priors."""
        priors_obj = make_priors(self, g, reference_time)
        branch = priors_obj.branch_name
        if branch != self.type:
            raise ValueError(
                f"{type(priors_obj).__name__} is the prior of the {branch!r} branch, "
                f"but this is the {self.type!r} block."
            )
        prior_model = priors_obj.__class__.__name__
        priors = {branch: priors_obj}
        transform_fn = priors_obj.get_transforms()
        periodic = priors_obj.get_periodic()
        periodic = {branch: periodic} if periodic else None  # the engine keys periodicity by branch
        basis = priors_obj.get_input_basis()
        ndim = priors_obj.ndim

        if self.injection is not None:
            missing = set(basis) - set(self.injection)
            extra = set(self.injection) - set(basis)
            if missing or extra:
                raise ValueError(f"injection keys {sorted(self.injection)} do not match prior basis {sorted(basis)}.")
            injection = np.array([self.injection[n] for n in basis])
        else:
            injection = None

        return dict(
            prior_model=prior_model,
            priors=priors,
            transform_fn=transform_fn,
            periodic=periodic,
            basis=basis,
            ndim=ndim,
            injection=injection,
        )


class MoveBlock(BlockBase):
    """A block whose branch has its own PE move: psd and the source blocks (galfor rides on the psd move)."""

    PE_MOVES: ClassVar[dict[str, PEMove]]  # classes this block may name in pe_move
    FULL_LADDER: ClassVar[bool] = False  # True -> tempering.ntemps must equal sampler.ntemps
    STAGES_HINT: ClassVar[str] = ""  # what a block whose pe_move takes no stage settings uses instead

    # the branch's PE move (special or generic family) and its knobs; each block type sets the reference default
    pe_move: ClassSpec
    tempering: TemperingSpec | None = None
    nleaves: PositiveInt = 1  # source blocks override: "auto" -> len(data.source_ids[SOURCE_IDS_KEY])
    num_prop_repeats: PositiveInt = 100  # how many times to repeat the proposal per walker per iteration
    inner_moves: list[MoveSpec] | None = None  # None -> the Setup's default (StretchMove)

    @model_validator(mode="after")
    def _no_info_matrix_move(self):
        # eryn's InfoMatrixMove needs its covariances from the PE move, which does not supply them
        if any(move.class_name == "InfoMatrixMove" for move in self.inner_moves or []):
            raise ValueError(
                "InfoMatrixMove is not available as an inner move: the information matrix only scatters the "
                "starting points (search.spread 'info_matrix')."
            )
        return self

    @model_validator(mode="after")
    def _pe_move_is_available(self):
        check_pe_move(self.pe_move, self.PE_MOVES)
        return self


def resolve_class(name: str, modules: tuple[str, ...]) -> type:
    """``find_class`` as a validation error: pydantic only turns ValueError into one, not ImportError."""
    try:
        return find_class(name, modules)
    except ImportError as err:
        raise ValueError(f"cannot import {list(modules)} to look up {name!r}: {err}") from err


def check_pe_move(spec: ClassSpec, allowed: dict[str, PEMove]) -> type:
    """Check a ``pe_move`` against the block's allowed classes; return the class."""
    rule = allowed.get(spec.class_name)
    if rule is None:
        raise ValueError(f"pe_move class {spec.class_name!r} is not available here; use one of {sorted(allowed)}.")
    cls = resolve_class(spec.class_name, (rule.module,))
    if rule.forwards_to is None:
        check_kwargs(spec.kwargs, cls, rule.filled)
        return cls
    # the class's own arguments, plus what its **kwargs hand on to forwards_to
    module, _, name = rule.forwards_to.rpartition(".")
    own = accepted_kwargs(cls) or set()
    rest = {k: v for k, v in spec.kwargs.items() if k not in own or k in rule.filled}
    check_kwargs(rest, resolve_class(name, (module,)), rule.filled)
    return cls


class SourceBlock(MoveBlock):
    """A source branch (mbh, emri, ...): leaves, waveform, sampler knobs, simple inner moves.

    A subclass declares the class variables and, if its inner moves need builder-filled
    kwargs, overrides :meth:`filled_move_kwargs`; the build itself is shared (:meth:`build_source`).
    """

    CATALOGUE_KEY: ClassVar[str]      # key of the data catalogue entries (e.g. "MBHB")
    SOURCE_IDS_KEY: ClassVar[str]     # key in data.source_ids / data.source_types (e.g. "mbhb")
    WAVEFORM_MODULES: ClassVar[tuple[str, ...]]
    SOURCE_TYPE: ClassVar[str]        # SourceMetadata.source_type
    SETTINGS_NAME: ClassVar[str]      # Settings / Setup classes in lisatools.globalfit.stock.erebor
    SETUP_NAME: ClassVar[str]
    NEEDS_REFERENCE_TIME: ClassVar[bool] = True
    # the residuals of a seeded state are rebuilt with one waveform call per leaf over the walkers (False: one
    # call per walker)
    BATCHED_SIGNAL_GEN: ClassVar[bool] = False
    SUPPORTS_INFO_MATRIX: ClassVar[bool] = True
    # waveform methods the special PE move must be told about (TDMBHSpecialMove sets its own)
    WAVEFORM_METHODS: ClassVar[dict[str, str]] = {}
    LIKE_KWARGS_FROM_WAVEFORM_KWARGS: ClassVar[bool] = False  # the likelihood call takes the waveform kwargs too
    # default method of the block's waveform for the TD generator; None -> no TD generator unless td_waveform
    TD_WAVEFORM_METHOD: ClassVar[str | None] = None
    # constructor arguments of the block's waveform that the builder fills (engine_waveform_kwargs)
    ENGINE_WAVEFORM_KWARGS: ClassVar[frozenset[str]] = ENGINE_WAVEFORM_KWARGS

    nleaves: Literal["auto"] | PositiveInt = "auto"
    waveform: WaveformSpec
    td_waveform: TDWaveformSpec | None = None  # None -> TD_WAVEFORM_METHOD of the waveform, if any
    links: SourceLinks = Field(default_factory=SourceLinks)  # adds waveform_model_code_link
    # Always a ladder (default: ratio 1.2 over sampler.ntemps, as the reference settings pass). Not None: the Setup's
    # own default is 24 rungs, which cannot seed a state with fewer temperatures.
    tempering: TemperingSpec = Field(default_factory=TemperingSpec)
    flow: FlowSpec | None = None  # added to the inner moves at flow.weight
    # what the waveforms (and so the sampled times/phases and the search results) are referenced to:
    # data.reference_time (MOJITO_REFERENCE_TIME) or the start of the preprocessed TD data
    time_reference: Literal["mojito", "data_start"] = "mojito"
    # recipe stage name -> the PE move's settings in that stage (special pe_moves only; see StageSpec)
    stages: dict[str, StageSpec] = Field(default_factory=dict)
    # the proposal repeats follow the inner autocorrelation time (special pe_moves with inner_act; see the spec)
    adaptive_repeats: AdaptiveRepeatsSpec | None = None
    # per-leaf priors for the PE move (the branch prior `priors` stays for the transform, seeding and sampler)
    proposal_priors: ProposalPriorsSpec | None = None
    # the information matrix behind search.spread 'info_matrix'; None -> the spec's defaults
    info_matrix: InfoMatrixSpec | None = None

    @model_validator(mode="after")
    def _info_matrix_fits_the_block(self):
        if not self.SUPPORTS_INFO_MATRIX:  # refused in _info_matrix_is_available
            return self
        if self.info_matrix is not None and not self.uses_info_matrix:
            raise ValueError(
                "info_matrix: the block uses no information matrix; give search.spread 'info_matrix' or leave "
                "info_matrix out."
            )
        return self

    @model_validator(mode="after")
    def _proposal_priors_fit_the_leaves(self):
        if self.proposal_priors is None:
            return self
        # if self.nleaves != "auto":
        #     raise ValueError("proposal_priors: the leaves are the source ids, so nleaves must be 'auto'.")
        if self.search is not None and self.search.search_type == "prior":
            raise ValueError(
                "proposal_priors: a prior search draws from the branch prior, outside the per-leaf priors; "
                "seed from a catalog or point_estimate search."
            )
        return self

    @model_validator(mode="after")
    def _adaptive_repeats_fit_the_move(self):
        spec = self.adaptive_repeats
        if spec is None:
            return self
        cls = resolve_class(self.pe_move.class_name, (self.PE_MOVES[self.pe_move.class_name].module,))
        if not hasattr(cls, "inner_act"):
            raise ValueError(
                f"adaptive_repeats: the pe_move {self.pe_move.class_name} measures no inner autocorrelation time "
                "(only the single-source special moves of mbh, emri and sobbh do)."
            )
        if not spec.min <= self.num_prop_repeats <= spec.max:
            raise ValueError(
                f"adaptive_repeats: num_prop_repeats ({self.num_prop_repeats}), the starting value, must be within "
                f"[min, max] = [{spec.min}, {spec.max}]."
            )
        return self

    @model_validator(mode="after")
    def _stages_fit_the_moves(self):
        if not self.stages:
            return self
        # * The capability, not where the class lives: stage settings reach the move through apply_settings.
        cls = resolve_class(self.pe_move.class_name, (self.PE_MOVES[self.pe_move.class_name].module,))
        if not hasattr(cls, "apply_settings") and any(stage.needs_apply_settings for stage in self.stages.values()):
            raise ValueError(
                f"stages: the pe_move {self.pe_move.class_name} takes no stage settings (it has no apply_settings);"
                " a stage can still set its attributes." + self.STAGES_HINT
            )
        from lisatools.utils.utility import attribute_path  # the path syntax only: the moves are not built yet

        for stage in self.stages.values():
            for path in stage.attributes:
                attribute_path(path)
        for name, stage in self.stages.items():
            weights = stage.inner_move_weights
            if weights is not None and self.inner_moves is None:
                raise ValueError(f"stages.{name}.inner_move_weights: give inner_moves to set their weights.")
            if weights is not None and len(weights) != len(self.inner_moves):
                raise ValueError(
                    f"stages.{name}.inner_move_weights has {len(weights)} weights for {len(self.inner_moves)} inner moves."
                )
            if stage.flow_weight is not None and self.flow is None:
                raise ValueError(f"stages.{name}.flow_weight: the block has no flow.")
        return self

    @model_validator(mode="after")
    def _catalog_is_referenced_to_mojito(self):
        if self.time_reference == "data_start" and self.search is not None and self.search.search_type == "catalog":
            raise ValueError(
                f"block {self.type!r}: the catalogue is referenced to data.reference_time, so a catalog search "
                "needs time_reference: mojito (or seed from a search referenced to the data start)."
            )
        return self

    def waveform_t0(self, ctx: BuildContext) -> float:
        """The absolute SSB time (s) the block's waveforms are referenced to (``time_reference``)."""
        return ctx.cfg.data.reference_time if self.time_reference == "mojito" else ctx.general.data_t0

    def search_interface_kwargs(self) -> dict[str, Any]:
        """Extra constructor arguments of the block's search interface (``SEARCH_INTERFACE``); none by default."""
        return {}

    def engine_waveform_kwargs(self, ctx: BuildContext) -> dict[str, Any]:
        """The builder-filled constructor arguments of the block's waveform (``ENGINE_WAVEFORM_KWARGS``).

        Default: the shared set (:func:`engine_waveform_kwargs`). A block whose waveform takes other
        arguments overrides this and ``ENGINE_WAVEFORM_KWARGS``; a separate ``td_waveform`` class always
        gets the shared set.
        """
        return engine_waveform_kwargs(ctx, self)

    @model_validator(mode="after")
    def _flow_fits_the_moves(self):
        if self.flow is None:
            return self
        rule = self.PE_MOVES[self.pe_move.class_name]
        if rule.module != SPECIAL_MOVES:
            special = sorted(n for n, r in self.PE_MOVES.items() if r.module == SPECIAL_MOVES)
            raise ValueError(f"flow: needs a special pe_move ({special}); {self.pe_move.class_name} cannot feed a flow.")
        # during flow_burnin the PE move draws only inner moves without a flow
        module, _, name = RESIDUAL_MOVE.rpartition(".")
        default = inspect.signature(resolve_class(name, (module,))).parameters["flow_burnin"].default
        if self.pe_move.kwargs.get("flow_burnin", default) > 0 and self.inner_moves == []:
            raise ValueError(
                "with flow: and no other inner moves, set pe_move kwargs flow_burnin: 0, or give inner_moves "
                "(or leave them out for the default) for the PE move to use during the burn-in."
            )
        return self

    @model_validator(mode="after")
    def _classes_and_kwargs(self):
        cls = resolve_class(self.waveform.class_name, self.WAVEFORM_MODULES)
        check_kwargs(self.waveform.kwargs, cls, self.ENGINE_WAVEFORM_KWARGS)
        for move in self.inner_moves or []:
            cls = resolve_class(move.class_name, MOVE_MODULES)
            if cls.__name__ in ("ConditionalFlowMove", "FlowGaussianMove"):
                raise ValueError("flow moves are not supported yet (they come with the recipe step).")
            check_kwargs(move.kwargs, cls, ENGINE_MOVE_KWARGS.get(cls.__name__, frozenset()))
        self.td_generator()  # raises on a bad td_waveform
        return self

    def td_generator(self) -> TDGenerator | None:
        """The resolved TD generator (class, method, kwargs), or ``None`` when the block has none."""
        spec = self.td_waveform
        if spec is None and self.TD_WAVEFORM_METHOD is None:
            return None
        spec = spec or TDWaveformSpec()
        method = spec.method or self.TD_WAVEFORM_METHOD
        if method is None:
            raise ValueError(f"td_waveform: block {self.type!r} has no default TD method; give td_waveform.method.")
        if spec.class_name is None:
            if spec.kwargs:
                raise ValueError("td_waveform.kwargs construct a separate class; give td_waveform.class too.")
            cls = resolve_class(self.waveform.class_name, self.WAVEFORM_MODULES)
            runtime = self.waveform.runtime_kwargs if spec.runtime_kwargs is None else spec.runtime_kwargs
        else:
            cls = resolve_class(spec.class_name, self.WAVEFORM_MODULES)
            check_kwargs(spec.kwargs, cls, ENGINE_WAVEFORM_KWARGS)
            runtime = spec.runtime_kwargs or {}
        if not callable(getattr(cls, method, None)):
            raise ValueError(f"td_waveform: {cls.__name__} has no method {method!r}.")
        return TDGenerator(None if spec.class_name is None else cls, method, dict(spec.kwargs), dict(runtime))

    @model_validator(mode="after")
    def _warn_without_search(self):
        if self.enabled and self.search is None:
            warnings.warn(
                f"block {self.type!r} has no search: the branch starts empty and gets no moves.",
                UserWarning, stacklevel=2,
            )
        return self

    def resolve_nleaves(self, cfg) -> int:
        if self.nleaves != "auto":
            return self.nleaves
        return len(cfg.data.source_ids[self.SOURCE_IDS_KEY])

    def filled_move_kwargs(self, ctx: BuildContext, info: dict[str, Any]) -> dict[str, dict]:
        """Builder-filled kwargs of the inner moves, by move class name (e.g. ``SkyMove``)."""
        return {}

    def frequency_ranges(self, ctx: BuildContext, info: dict[str, Any]) -> list[tuple[float, float]]:
        """The frequency ranges ``SourceMetadata`` records: the analysis band (``info``: the parsed priors, for
        the blocks whose leaves have bounds of their own)."""
        return [(ctx.general.start_freq, ctx.general.end_freq)]

    def metadata_comment(self, ctx: BuildContext) -> str:
        """``SourceMetadata.comment``: the epoch the sampled (and written) waveform quantities are referenced to."""
        if self.time_reference == "mojito":
            return "The waveform quantities are referenced to the MOJITO_REFERENCE_TIME (t_init)."
        return "The waveform quantities are referenced to the data start (t_0)."

    def build_source(self, ctx: BuildContext) -> BlockBuild:
        """Build this branch's Setup and metadata (the waveform class is resolved, not constructed)."""
        erebor = importlib.import_module("lisatools.globalfit.stock.erebor")
        g = ctx.general

        info = self.parse_prior_information(g, self.waveform_t0(ctx))
        nleaves = self.resolve_nleaves(ctx.cfg)
        init_kwargs = {**deepcopy(self.waveform.kwargs), **self.engine_waveform_kwargs(ctx)}
        waveform_class = find_class(self.waveform.class_name, self.WAVEFORM_MODULES)
        # seeded branches: the engine builds their residuals from the state (GlobalFitSettings.rebuild_residuals)
        # through this generator; the same objects as the Settings', so the engine's deep copy keeps them together
        signal_gen = None
        if self.search is not None:
            signal_gen = SignalGen(
                WaveformHandle(waveform_class, init_kwargs), "get_signals_for_residuals",
                info["transform_fn"], self.waveform.runtime_kwargs, supports_batch=self.BATCHED_SIGNAL_GEN,
            )
        search_interface = make_search_interface(self, info)
        # the leaves' own priors (proposal_priors): the seeds of a leaf are drawn inside its prior, and the
        # information matrix of its starting scatter is bounded by it; the same list the PE move gets
        leaf_priors = None
        if self.proposal_priors is not None and search_interface is not None:
            leaf_priors = make_proposal_priors(self, ctx.cfg, info["priors"][self.type])
            search_interface.leaf_priors = leaf_priors
        # the generator of the starting scatter: the search interface reads it from the Settings when it seeds
        info_matrix_gen = None
        if self.uses_info_matrix:
            from lisatools.globalfit.infomatrix import InfoMatrixGenerator

            prior = info["priors"][self.type] if leaf_priors is None else leaf_priors
            info_matrix_gen = InfoMatrixGenerator(prior, **(self.info_matrix or InfoMatrixSpec()).model_dump())
        injection = info["injection"]  # the YAML's, if given
        if injection is None and search_interface is not None and search_interface.search_type == "catalog":
            # the diagnostic plots' truths: here, so a restart (which does not seed) keeps them
            injection = search_interface.catalog_truths(SimpleNamespace(general_info=g))

        settings = getattr(erebor, self.SETTINGS_NAME)(
            log_dir=g.artifacts_file_dir,
            Tobs=g.Tobs,
            dt=g.dt,
            initialize_kwargs=init_kwargs,
            transform=info["transform_fn"],
            periodic=info["periodic"],
            priors=info["priors"],
            waveform_kwargs=deepcopy(self.waveform.runtime_kwargs),
            nleaves_max=nleaves,
            nleaves_min=nleaves,
            ndim=info["ndim"],
            num_prop_repeats=self.num_prop_repeats,
            betas=make_betas(self.tempering, ctx.cfg.sampler.ntemps, ndim=info["ndim"]),
            inner_moves=make_inner_moves(self, self.filled_move_kwargs(ctx, info)),
            injection=injection,
            search_interface=search_interface,
            signal_gen=signal_gen,
            info_matrix_gen=info_matrix_gen,
        )
        setup = getattr(erebor, self.SETUP_NAME)(settings)
        if self.flow is not None:
            # after the Setup, so a block without inner_moves keeps the Setup's default next to the flow
            setup.inner_moves = [*setup.inner_moves, (make_flow_move(self, ctx, info, nleaves), self.flow.weight)]
        metadata = source_metadata(self, ctx, init_kwargs, self.frequency_ranges(ctx, info))
        return BlockBuild(setup, metadata, waveform_class, resolve_td_generator(self, ctx))

# --- build helpers (heavy imports stay inside functions) ---

class BuildContext(NamedTuple):
    cfg: Any      # RunConfig
    general: Any  # built GeneralSetup


class TDGenerator(NamedTuple):
    """A block's time-domain TDI generator, resolved from ``td_waveform`` (built by the recipe)."""

    waveform_class: type | None    # None -> the block's own waveform instance
    method: str                    # e.g. "get_td_signals"
    init_kwargs: dict[str, Any]    # constructor arguments of a separate class (engine-filled ones included)
    runtime_kwargs: dict[str, Any]  # passed to every call


class BlockBuild(NamedTuple):
    setup: Any                   # the branch Setup (PSDSetup, MBHSetup, ...)
    metadata: Any                # SourceMetadata / StochasticMetadata
    waveform_class: type | None  # constructed later by the recipe
    td_generator: TDGenerator | None = None  # the block's TD generator, if any

def resolve_td_generator(block: SourceBlock, ctx: BuildContext) -> TDGenerator | None:
    """The block's TD generator; a separate class also gets the engine-filled arguments it accepts."""
    td = block.td_generator()
    if td is None or td.waveform_class is None:
        return td
    accepted = accepted_kwargs(td.waveform_class)
    engine = {k: v for k, v in engine_waveform_kwargs(ctx, block).items() if accepted is None or k in accepted}
    return td._replace(init_kwargs={**deepcopy(td.init_kwargs), **engine})


def make_betas(tempering: TemperingSpec | None, default_ntemps: int, ndim: int) -> np.ndarray | None:
    import numpy as np

    if tempering is None:
        return None
    if tempering.betas is not None:
        return np.asarray(tempering.betas, dtype=float)
    ntemps = tempering.ntemps or default_ntemps
    if tempering.ratio is None:
        from eryn.moves.tempering import make_ladder
        betas = make_ladder(ndim=ndim, ntemps=ntemps, Tmax=tempering.Tmax)
    else:
        betas = 1.0 / tempering.ratio ** np.arange(ntemps)
        if tempering.Tmax is not None:
            betas[-1] = 1.0 / tempering.Tmax
    return betas

def make_search_interface(block: BlockBase, info: dict[str, Any], defaults: dict[str, Any] | None = None):
    """The block's search interface, or ``None`` without ``search``.

    The prior supplies what the interface needs to seed through the inverse transform: its transform and
    its (branch-keyed) periodicity. ``defaults`` are interface arguments the block sets unless its search
    kwargs do.
    """
    spec = block.search if block.search is not None else block.DEFAULT_SEARCH
    if spec is None:
        return None

    parameters = None if spec.parameters_searched == "all" else list(spec.parameters_searched)
    unknown = sorted(set(parameters or []) - set(info["basis"]))
    if unknown:
        raise ValueError(f"parameters_searched {unknown} are not in the prior basis {info['basis']}.")

    searches = importlib.import_module("lisatools.globalfit.searches")
    return getattr(searches, block.SEARCH_INTERFACE)(
        search_type=spec.search_type,
        transform=info["transform_fn"],
        parameters_searched=parameters,
        search_path=None if spec.search_path is None else str(spec.search_path),
        # "info_matrix" as it is: the interface computes the covariances when it seeds
        spread=spec.spread if spec.spread is None or isinstance(spec.spread, str) else np.asarray(spec.spread, dtype=float),
        fallback_spread=None if spec.fallback_spread is None else np.asarray(spec.fallback_spread, dtype=float),
        multimodal=spec.multimodal,
        is_eryn_backend=spec.is_eryn_backend,
        periodic=info["periodic"],
        max_resample_tries=spec.max_resample_tries,
        **{**(defaults or {}), **deepcopy(spec.kwargs)},
    )

def engine_waveform_kwargs(ctx: BuildContext, block: SourceBlock) -> dict[str, Any]:
    """The waveform constructor arguments the engine owns (see ``ENGINE_WAVEFORM_KWARGS``)."""
    g = ctx.general
    return dict(
        waveform_t0=block.waveform_t0(ctx),
        data_td_settings=g.data_td_settings,
        sampling_frequency=1.0 / g.dt,
        orbits=g.gpu_orbits if g.force_backend == g.gpu_backend else g.orbits,  # as GeneralSetup does
        tukey_alpha=g.window_alpha,
        stft_dt=g.stft_dt,
        freq_min=g.start_freq,
        freq_max=g.end_freq,
        force_backend=g.force_backend,
    )

# SourceMetadata name of each time_reference (next to the absolute waveform_t0 it resolved to)
TIME_REFERENCE_NAMES = {"mojito": "MOJITO_REFERENCE_TIME", "data_start": "data_start"}


def waveform_metadata_config(init_kwargs: dict, time_reference: str) -> dict:
    """What SourceMetadata records: no live objects (data/STFT settings, orbits), CPU backend (as the settings
    files did), and what ``waveform_t0`` is (the sampled times and phases are referenced to it)."""
    # * A copy of its own: the waveform is built from init_kwargs later and may write into its nested dicts
    # * (few puts the trajectory class into inspiral_kwargs["func"]), which must not reach the metadata.
    config = deepcopy({k: v for k, v in init_kwargs.items() if k not in ("data_td_settings", "settings", "orbits")})
    config["force_backend"] = "cpu"
    # config["time_reference"] = TIME_REFERENCE_NAMES[time_reference] # not needed for the metadata
    return config


def make_inner_moves(block: BlockBase, filled: dict[str, dict]) -> list[tuple[Any, float]]:
    """``[(move, weight)]``; ``filled`` maps class name -> builder-filled kwargs (e.g. SkyMove ind_map)."""
    if block.inner_moves is None:
        return None
    moves = []
    for spec in block.inner_moves:
        cls = find_class(spec.class_name, MOVE_MODULES)
        moves.append((cls(**deepcopy(spec.kwargs), **filled.get(cls.__name__, {})), spec.weight))
    return moves

def make_flow_move(block: SourceBlock, ctx: BuildContext, info: dict[str, Any], nleaves: int):
    """The inner move for ``block.flow``: a ``ConditionalFlowMove``, or a ``FlowGaussianMove`` with ``parameters``.

    The flow's columns are the ``parameters`` in prior-basis order; the trainer's arguments are kept on the
    move (``executor_init_kwargs``) and the trainer is started by the setup function
    (``build_recipe.attach_flow_trainers``): a live trainer does not survive ``CurrentInfoGlobalFit``'s deepcopy.
    """
    import eryn.flows
    from eryn.moves import ConditionalFlowMove, FlowGaussianMove

    spec, branch, basis = block.flow, block.type, info["basis"]
    unknown = sorted(set(spec.parameters or ()) - set(basis))
    if unknown:
        raise ValueError(f"flow.parameters {unknown} are not in the prior basis {basis}.")
    names = [n for n in basis if spec.parameters is None or n in spec.parameters]
    split = len(names) < len(basis)
    if spec.gaussian is not None and not split:
        raise ValueError("flow.gaussian has no columns left: flow.parameters covers the whole prior basis.")
    seed = {} if ctx.cfg.run.seed is None else {"seed": ctx.cfg.run.seed}

    transform = None
    if spec.data_transform is not None:
        cls = find_class(spec.data_transform.class_name, FLOW_MODULES)
        periodic = (info["periodic"] or {}).get(branch, {})
        filled = dict(ndim=len(names), periodic={names.index(n): (0.0, p) for n, p in periodic.items() if n in names})
        accepted = accepted_kwargs(cls)
        transform = cls(
            **deepcopy(spec.data_transform.kwargs),
            **{k: v for k, v in filled.items() if accepted is None or k in accepted},
        )
    flow = find_class(spec.model.class_name, FLOW_MODULES)(
        dims=len(names),
        device="cpu",  # the proposal side; the trainer runs on compute.flow_gpu (or the cpu)
        conditioning=eryn.flows.OneHotLeafConditioning(nleaves_max=nleaves),
        data_transform=transform,
        **seed,
        **deepcopy(spec.model.kwargs),
    )
    # fed by the PE move (one batch per leaf per iteration), not by harvesting
    if split:
        gaussian = {"adapt_cov": True} if spec.gaussian is None else deepcopy(spec.gaussian)
        flow_move = FlowGaussianMove(
            flow, branch, flow_params=np.isin(basis, names), executor=None, harvest_every=None, **gaussian
        )
    else:
        flow_move = ConditionalFlowMove(flow, branch, executor=None, harvest_every=None)
    flow_gpu = ctx.cfg.compute.flow_gpu
    out_dir = os.path.join(ctx.general.artifacts_file_dir, f"{branch}_flow")
    flow_move.executor_init_kwargs = dict(
        deepcopy(spec.trainer),
        worker_device="cpu" if flow_gpu is None else f"cuda:{flow_gpu}",
        save_path=os.path.join(out_dir, f"{branch}_flow_latest.h5"),
        diagnostics_dir=out_dir,
        **seed,
    )
    return flow_move


def make_priors(block: BlockBase, general, reference_time: float | None=None) -> GFBasePrior:
    """``{name: prior}`` for the block's priors, with builder-filled kwargs (e.g. observation_time)."""
    from ereborpriors.base import GFBasePrior

    if isinstance(block.priors, PriorFile):
        # TODO(l2d): GFBasePrior.from_yaml returns the base class, which has no get_transforms / get_periodic.
        raise NotImplementedError("priors: {file: ...} is not supported yet; use priors: {class: ...}.")

    else:
        cls = prior_class(block.priors.class_name)
        factory = getattr(cls, "prior_factory", cls)
        # the source observation time is defined wrt the reference time, so 
        # in the prior we have to account for the time shift between the reference time and the data start
        shift = 0.0 if reference_time is None else general.data_t0 - reference_time
        engine = {"observation_time": general.Tobs + shift, "orbits": general.orbits, "reference_time": reference_time}
        accepted = accepted_kwargs(factory)

        kwargs = deepcopy(block.priors.kwargs)
        for k, v in engine.items():
            if accepted is None or k in accepted:
                kwargs[k] = v

        prior_cls = factory(**kwargs)

    if block.priors.output_file is not None:
        # every MPI rank builds the blocks: write aside, then rename (atomic), so ranks never see a half file
        out = Path(general.artifacts_file_dir, block.priors.output_file)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        prior_cls.to_yaml(str(tmp))
        os.replace(tmp, out)

        if hasattr(block, "links") and isinstance(block.links, Links):
            block.links.prior_model_config_file = str(block.priors.output_file)

    return prior_cls

def make_proposal_priors(block: SourceBlock, cfg, branch_prior) -> list:
    """The PE move's per-leaf priors (``block.proposal_priors``): leaf j gets the factory's prior for the j-th
    sorted source id, the order the catalogue seeds the leaves in. A block with fewer leaves than source ids (a
    fixed ``nleaves``: more sources injected than fitted) takes the first ``nleaves`` of them."""
    spec = block.proposal_priors
    tiles = getattr(prior_class(spec.class_name), spec.factory)(**deepcopy(spec.kwargs))
    ids = sorted(cfg.data.source_ids[block.SOURCE_IDS_KEY])[: block.resolve_nleaves(cfg)]
    missing = [i for i in ids if i >= len(tiles)]
    if missing:
        raise ValueError(f"proposal_priors: {spec.factory} gives {len(tiles)} priors, none for source ids {missing}.")
    basis = branch_prior.get_input_basis()
    leaf_priors = [tiles[i] for i in ids]
    for i, prior in zip(ids, leaf_priors):
        if prior.get_input_basis() != basis:
            raise ValueError(
                f"proposal_priors: the prior of source {i} samples {prior.get_input_basis()}, the branch prior {basis}."
            )

    # save the proposal priors to a file as the shared one
    if block.priors.output_file is not None:
        files = []
        for i, prior in zip(ids, leaf_priors):
            single_file = f"{block.proposal_priors.output_file}_{i}.yaml"
            out = Path(cfg.general.artifacts_file_dir, single_file)
            tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
            prior.to_yaml(str(tmp))
            os.replace(tmp, out)

            files.append(single_file)
        
        if hasattr(block, "links") and isinstance(block.links, Links):
            existing = block.links.prior_model_config_file
            if existing is None:
                block.links.prior_model_config_file = files
            elif isinstance(existing, list):
                block.links.prior_model_config_file = existing + files
            else:
                block.links.prior_model_config_file = [existing] + files

    return leaf_priors


def source_metadata(
    block: SourceBlock, ctx: BuildContext, init_kwargs: dict, frequency_ranges: list[tuple[float, float]],
):
    """``t_0`` is the data start, ``t_init`` the epoch the block's waveforms are referenced to (``waveform_t0``);
    the comment (``block.metadata_comment``) says which epoch the written quantities belong to."""
    from lisatools.globalfit.postprocessing import SourceMetadata

    return SourceMetadata(
        t_0=float(ctx.general.data_t0),
        t_init=float(block.waveform_t0(ctx)),
        # stays False: a block whose written quantities are moved to another epoch (sobbh, in the
        # postprocessing) documents the procedure in the comment instead
        time_shift_corrected=False,
        source_type=block.SOURCE_TYPE,
        frequency_ranges=frequency_ranges,
        waveform_model=block.waveform.class_name,
        waveform_model_code_link=block.links.waveform_model_code_link,
        waveform_model_config=waveform_metadata_config(init_kwargs, block.time_reference),
        prior_model_code_link=block.links.prior_model_code_link,
        prior_model_config_file=block.links.prior_model_config_file,
        comment=block.metadata_comment(ctx),
    )