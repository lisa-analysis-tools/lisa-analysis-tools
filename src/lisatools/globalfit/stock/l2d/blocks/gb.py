"""GB block: the galactic binaries, GBs and VGBs together, in one reversible-jump source branch (STFT domain).

It is set up like ``mbh.yaml``. ``pe_move`` names a GB special move and its knobs; the recipe fills the
engine-owned arguments (``recipe.prepare_gb_moves``). The in-model proposals belong to that move: its
``stretch_probability`` sets how often a proposal is a stretch instead of a Fisher-matrix one, so the block
takes no ``inner_moves`` and no ``flow``. ``waveform.runtime_kwargs`` and ``stft`` hold the knobs of
``GBWaveformSettings`` and ``GBSTFTSettings``; the builder fills their time grid, window, orbits and domain
from the ``GeneralSetup``. ``waveform.runtime_kwargs.t_ref`` is the epoch of the sampled parameters, the mojito
reference time unless set. ``extra_moves`` adds GB moves that take turns with ``pe_move`` (``EXTRA_MOVES``, the
F-statistic RJ move ``GBFStatRJMove`` and the F-statistic split and merge ``GBFStatSplitMergeRJMove`` among them),
each in its share of each recipe stage's iterations. The search seeds each source's walkers at the four copies of
(phi0, psi) where the template is the same (``seed_phase_copies`` of ``GBSearchInterface``) unless its ``kwargs`` set
``seed_phase_copies: false``. The search is a ``point_estimate`` over a candidates file (a catalogue table, e.g.
``gb_candidates.hdf5``): the injection catalogue holds the GB population as one entry of arrays, so a ``catalog``
search cannot seed GBs.
"""
from __future__ import annotations

import dataclasses
import importlib
from copy import deepcopy
from typing import Annotated, Any, ClassVar, Literal, NamedTuple

from pydantic import Field, PositiveInt, model_validator

from .base import (
    SPECIAL_MOVES, BlockBuild, BuildContext, ClassSpec, MoveStageSpec, PEMove, SourceBlock, TemperingSpec, WaveformSpec,
    make_betas, make_search_interface,
)
from .utility import check_kwargs, find_class

# GBSpecialBase arguments the recipe fills (recipe.prepare_gb_moves and build_recipe.gb_moves), and the search memory
# that the builders hand to the F-statistic moves
GB_SPECIAL_MOVE_FILLED = frozenset({
    "gb", "priors", "start_freq_ind", "data_length", "acs", "band_edges", "band_N_vals", "gpu_priors",
    "waveform_kwargs", "parameter_transforms", "provide_betas", "skip_supp_names_update", "random_seed",
    "force_backend", "nfriends", "temperature_control", "gb_wdm_comp", "gb_fd_comp", "gb_stft_comp", "orbits",
    "tdi_config", "t_ref", "ntemps", "stft_store_windows", "rj_proposal_distribution", "num_repeat_proposals",
    "name", "fstat_search_memory", "resolvability",
})
# GBWaveformSettings and GBSTFTSettings fields the builder fills from the GeneralSetup
GB_WAVEFORM_FILLED = frozenset({"dt", "T", "start_freq_ind", "window", "window_alpha", "orbits", "t0", "force_backend"})
GB_STFT_FILLED = frozenset({"domain_settings", "band_alpha"})
# Module of the GB moves and their settings dataclasses
GB_SPECIAL_MOVE_MODULE = "lisatools.globalfit.moves.gbspecialmove"
# pe_move and extra_moves kwargs the YAML gives as mappings, and the dataclass each one becomes
GB_MOVE_DATACLASSES = {
    "debug_settings": ("lisatools.globalfit.moves.gbdebug", "GBDebugSettings"),
    "leaf_cap_settings": ("lisatools.globalfit.moves.gbspecialmove", "GBLeafCapSettings"),
    "sighet_settings": ("lisatools.globalfit.moves.gbspecialmove", "GBSigHetSettings"),
    "fstat_settings": ("lisatools.globalfit.moves.gbspecialmove", "GBFStatSettings"),
    "fstat_split_merge_settings": ("lisatools.globalfit.moves.gbspecialmove", "GBFStatSplitMergeSettings"),
}
# GBSearchInterface arguments the block sets unless its search kwargs do: the walkers start at every copy of the phases
GB_SEARCH_DEFAULTS = {"seed_phase_copies": True}
# The extra moves that run on the STFT domain with the DFFR response only: their F-statistic and swap rows come from it
DFFR_ONLY_MOVES = frozenset({"GBFStatRJMove", "GBFStatSplitMergeRJMove"})


class ExtraMove(NamedTuple):
    """A class the gb block may name in ``extra_moves``: where it lives and where its RJ proposal comes from."""

    module: str
    # True: the band sorter draws the move's dead rows from the prior, as for pe_move; False: the move builds its own
    # proposal (the F-statistic move at its first search)
    prior_proposal: bool
    # True: the move runs on an STFT domain only (checked against the run's domain at load, io.RunConfig)
    stft_only: bool = False


class ExtraMoveSpec(ClassSpec):
    """A GB move that takes turns with ``pe_move``: its class, its kwargs over the pe_move's, and its share of the
    iterations of each recipe stage."""

    # the share of a stage's iterations in which the block runs this move instead of pe_move; 0: not in the stage
    weight: float = Field(ge=0.0, lt=1.0)
    # recipe stage name (recipe.kwargs.stages) -> the share in that stage; left-out stages take weight
    stage_weights: dict[str, Annotated[float, Field(ge=0.0, lt=1.0)]] = Field(default_factory=dict)
    # recipe stage name -> what the stage sets on this move alone (the block's `stages` set every move of the block)
    stages: dict[str, MoveStageSpec] = Field(default_factory=dict)

    def share(self, stage: str | None) -> float:
        return self.stage_weights.get(stage, self.weight)


class GBBlock(SourceBlock):
    """Block for the galactic binaries: GBs and VGBs share the ``gb`` branch, which may hold no source."""

    type: Literal["gb"]
    CATALOGUE_KEY: ClassVar[str] = "GB"
    SOURCE_IDS_KEY: ClassVar[str] = "gb"
    WAVEFORM_MODULES: ClassVar[tuple[str, ...]] = ("gbgpu.gbgpu",)
    SOURCE_TYPE: ClassVar[str] = "gb"
    SETTINGS_NAME: ClassVar[str] = "GBSettings"
    SETUP_NAME: ClassVar[str] = "GBSetup"
    SEARCH_INTERFACE: ClassVar[str] = "GBSearchInterface"
    # * The injection catalogue holds the GB population as one entry of arrays, which the interface cannot unpack per
    # * source: GBs are seeded from a candidates file (a catalogue table) with point_estimate, never with catalog.
    SEARCH_TYPES: ClassVar[tuple[str, ...]] = ("point_estimate",)
    FULL_LADDER: ClassVar[bool] = True  # the band temperatures span every temperature
    STAGES_HINT: ClassVar[str] = " Set the moves' shares per stage in extra_moves.<name>.stage_weights."
    # The STFT computations take the parameters at waveform.runtime_kwargs.t_ref, not at data.reference_time.
    NEEDS_REFERENCE_TIME: ClassVar[bool] = False
    # * GBGPU registers no Settings.signal_gen, and the GB move makes its own in-model proposals.
    SUPPORTS_INFO_MATRIX: ClassVar[bool] = False
    PE_MOVES: ClassVar[dict[str, PEMove]] = {
        "GBSpecialRJPriorMove": PEMove(SPECIAL_MOVES, GB_SPECIAL_MOVE_FILLED),
    }
    # * The classes extra_moves may name; the recipe fills GB_SPECIAL_MOVE_FILLED for them as for pe_move
    EXTRA_MOVES: ClassVar[dict[str, ExtraMove]] = {
        "GBFStatRJMove": ExtraMove(SPECIAL_MOVES, prior_proposal=False, stft_only=True),
        "GBFStatSplitMergeRJMove": ExtraMove(SPECIAL_MOVES, prior_proposal=True, stft_only=True),
    }

    nleaves: PositiveInt = 8000  # the most sources at once (nleaves_max); the least is 0
    num_prop_repeats: PositiveInt = 50  # the move's num_repeat_proposals
    waveform: WaveformSpec = Field(default_factory=lambda: WaveformSpec.model_validate({"class": "GBGPU"}))
    stft: dict[str, Any] = Field(default_factory=dict)  # GBSTFTSettings knobs
    # * The reference ladder: ratio 1.2, with the hottest rung at T = 1e4.
    tempering: TemperingSpec = Field(default_factory=lambda: TemperingSpec(Tmax=1e4))
    # * The rj_prior move of recipe.build_gb_moves; stretch_probability 0: every in-model proposal is a
    # * Fisher-matrix one.
    pe_move: ClassSpec = Field(default_factory=lambda: ClassSpec.model_validate({
        "class": "GBSpecialRJPriorMove",
        "kwargs": dict(
            stretch_probability=0.0, num_stationary_fim_steps=50, run_swaps=True, use_prior_removal=False,
            phase_maximize=False, ranks_needed=0,
        ),
    }))
    # * Moves that take turns with pe_move, keyed by a name that names the move ("gb <name> move"). Each runs in its
    # * share of each stage's iterations and pe_move in the rest. Their kwargs go over the pe_move's, so the moves share
    # * the in-model knobs unless an entry sets its own.
    extra_moves: dict[str, ExtraMoveSpec] = Field(default_factory=dict)
    # * The resolvability prior (GBResolvabilitySettings fields) of every GB move of the block: one setting for the
    # * block, so that the pe_move and the extra moves target one posterior. Empty: the prior is off.
    resolvability: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _resolvability_is_valid(self):
        if self.resolvability:
            settings_class = find_class("GBResolvabilitySettings", (GB_SPECIAL_MOVE_MODULE,))
            check_kwargs(self.resolvability, settings_class, frozenset())
            try:
                block_resolvability_settings(self)
            except (TypeError, ValueError) as err:  # pydantic reports only ValueError as a config error
                raise ValueError(f"resolvability: {err}") from err
        return self

    @model_validator(mode="after")
    def _extra_moves_fit_the_block(self):
        for name, spec in self.extra_moves.items():
            if name == "pe":
                raise ValueError("extra_moves: the name pe is the pe_move's (gb pe move); choose another.")
            if spec.class_name not in self.EXTRA_MOVES:
                raise ValueError(
                    f"extra_moves {name}: the class {spec.class_name} is not one of {sorted(self.EXTRA_MOVES)}."
                )
            if spec.weight == 0.0 and not any(spec.stage_weights.values()):
                raise ValueError(f"extra_moves {name} has no share in any stage, so it would never run.")
            if spec.class_name in DFFR_ONLY_MOVES and self.stft.get("response", "dffr") != "dffr":
                raise ValueError(
                    f"extra_moves {name}: {spec.class_name} computes its F-statistic with the stft response dffr only."
                )
            cls = find_class(spec.class_name, (self.EXTRA_MOVES[spec.class_name].module,))
            check_kwargs(spec.kwargs, cls, GB_SPECIAL_MOVE_FILLED)
            for key, (module, class_name) in GB_MOVE_DATACLASSES.items():
                value = spec.kwargs.get(key)
                if value is not None and not isinstance(value, dict):
                    raise ValueError(f"extra_moves {name} kwargs {key} must be a mapping of {class_name} fields.")
                if value is not None:
                    check_kwargs(value, find_class(class_name, (module,)), frozenset())
        # None: any stage none of them names
        stages = [None, *sorted({stage for spec in self.extra_moves.values() for stage in spec.stage_weights})]
        for stage in stages:
            total = sum(spec.share(stage) for spec in self.extra_moves.values())
            if total >= 1.0:
                where = "a stage without stage_weights" if stage is None else f"stage {stage!r}"
                raise ValueError(
                    f"the gb block's extra_moves take {total:g} of the iterations of {where}; they must leave "
                    "pe_move a share above 0."
                )
        return self

    @model_validator(mode="after")
    def _proposals_belong_to_the_pe_move(self):
        if self.inner_moves is not None or self.flow is not None:
            raise ValueError(
                "the gb block takes no inner_moves and no flow: its pe_move's stretch_probability sets the "
                "in-model proposals."
            )
        return self

    @model_validator(mode="after")
    def _groups_fit_the_settings(self):
        if self.waveform.kwargs:
            raise ValueError(
                "the gb block fills GBGPU's constructor arguments (orbits, t0, force_backend); give the waveform "
                "knobs in waveform.runtime_kwargs."
            )
        erebor = importlib.import_module("lisatools.globalfit.stock.erebor")
        check_kwargs(self.waveform.runtime_kwargs, erebor.GBWaveformSettings, GB_WAVEFORM_FILLED)
        check_kwargs(self.stft, erebor.GBSTFTSettings, GB_STFT_FILLED)
        for name, (module, class_name) in GB_MOVE_DATACLASSES.items():
            value = self.pe_move.kwargs.get(name)
            if value is None:
                continue
            if not isinstance(value, dict):
                raise ValueError(f"pe_move kwargs {name} must be a mapping of {class_name} fields.")
            check_kwargs(value, find_class(class_name, (module,)), frozenset())
        return self

    @model_validator(mode="after")
    def _move_settings_are_valid(self):
        """Build the moves' settings dataclasses as the builder does (``gb_move_kwargs``), so their own value rules
        (e.g. ``GBFStatSettings.__post_init__``) fail at load, not after the band setup. After the key checks above."""
        merged = [("pe_move", None)]
        merged += [(f"extra_moves {key}", {**self.pe_move.kwargs, **spec.kwargs}) for key, spec in self.extra_moves.items()]
        for where, kwargs in merged:
            try:
                gb_move_kwargs(self, kwargs)
            except (TypeError, ValueError) as err:  # pydantic reports only ValueError as a config error
                raise ValueError(f"{where}: {err}") from err
        return self

    def build_source(self, ctx: BuildContext) -> BlockBuild:
        """The GB setup, from the grouped ``GBSettings`` (``GBSettings.from_general_setup``)."""
        from lisatools.globalfit.stock.erebor import (
            GBMoveSettings, GBSettings, GBSetup, GBSTFTSettings, GBWaveformSettings,
        )

        general_setup = ctx.general
        info = self.parse_prior_information(general_setup)
        # * The setup records the move knobs it has fields for; the recipe builds the move from pe_move itself.
        move_fields = {settings_field.name for settings_field in dataclasses.fields(GBMoveSettings)}
        moves = GBMoveSettings(
            num_repeat_proposals=self.num_prop_repeats,
            resolvability_settings=block_resolvability_settings(self),
            **{name: value for name, value in gb_move_kwargs(self).items() if name in move_fields},
        )
        search_interface = make_search_interface(self, info, defaults=GB_SEARCH_DEFAULTS)
        settings = GBSettings.from_general_setup(
            general_setup,
            priors=info["priors"],
            nleaves_max=self.nleaves,
            nleaves_min=0,
            betas=make_betas(self.tempering, ctx.cfg.sampler.ntemps),
            waveform=GBWaveformSettings(**deepcopy(self.waveform.runtime_kwargs)),
            stft=GBSTFTSettings(**deepcopy(self.stft)),
            moves=moves,
            search_interface=search_interface,
        )
        setup = GBSetup(settings)
        metadata = setup.make_source_metadata(
            waveform_model_code_link=self.links.waveform_model_code_link,
            prior_model_code_link=self.links.prior_model_code_link,
            prior_model_config_file=self.links.prior_model_config_file,
            data_t0=general_setup.data_t0,
        )
        return BlockBuild(setup, metadata, find_class(self.waveform.class_name, self.WAVEFORM_MODULES))


def gb_move_kwargs(block: GBBlock, kwargs: dict[str, Any] | None = None) -> dict[str, Any]:
    """The pe_move kwargs (or the given ones, e.g. an extra move's over the pe_move's), with their mappings made into
    the move's settings dataclasses."""
    kwargs = deepcopy(block.pe_move.kwargs if kwargs is None else kwargs)
    for name, (module, class_name) in GB_MOVE_DATACLASSES.items():
        if isinstance(kwargs.get(name), dict):
            kwargs[name] = find_class(class_name, (module,))(**kwargs[name])
    return kwargs


def block_resolvability_settings(block: GBBlock):
    """The block's ``resolvability`` mapping as ``GBResolvabilitySettings``, or None when it is empty."""
    if not block.resolvability:
        return None
    return find_class("GBResolvabilitySettings", (GB_SPECIAL_MOVE_MODULE,))(**deepcopy(block.resolvability))


def reads_search_memory(class_name: str, kwargs: dict[str, Any]) -> bool:
    """Whether a GB move is the split and merge without record files, whose search part comes from the search memory
    that the builders make. ``kwargs`` are those of ``gb_move_kwargs``, whose settings are a dataclass."""
    settings = kwargs.get("fstat_split_merge_settings")
    return class_name == "GBFStatSplitMergeRJMove" and (settings is None or settings.record_files is None)
