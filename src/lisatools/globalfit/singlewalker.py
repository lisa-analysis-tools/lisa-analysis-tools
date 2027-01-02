"""One walker, and blocks that are sampled in turn: :class:`SingleWalkerTestGlobalFit`.

**This is for tests, not for results.** With one walker nothing shows whether the chain has
reached the right place: there is no second walker to compare it with.

A *block* models one part of the data, a signal, the noise, or both. The fit goes round the
blocks. Each one gets the data minus the signals of all the others, takes its sampling step, and
gives back a new state. There are no temperatures, no stages and no MPI. The data, the grid, the
GPU, the store and the loop are those of :class:`BlankGlobalFit
<lisatools.globalfit.stock.erebor.variants.blank.BlankGlobalFit>`.

A block is any object with

* ``name``, a text;
* ``role``, ``"signal"`` or ``"noise"``. A noise block gives a noise matrix, and may give a signal
  as well;
* ``initial_sample(residual, noise, *, rng)``, the first state;
* ``sample(residual, noise, current, *, rng)``, the next state;
* ``state_from_parameters(parameters, reference)``, the same state without sampling, from the
  parameters and the grid of the signal ``reference`` alone. The fit calls it when it goes on from
  its store.

States are :class:`BlockState` objects. ``residual`` is the data minus the signals of the other
blocks, a :class:`~lisatools.domains.WDMSignal` on the device of the run. ``noise`` is a
:class:`~lisatools.sensitivity.SensitivityMatrix`, the variance of the wavelet coefficients: for a
signal block the sum over all noise blocks, for a noise block the sum over the others, and ``None``
if there is none yet. All three objects are copies, which a block may change.

This is the interface of enchilada (https://github.com/nsgs-analysis-center/enchilada) by Aaron
Johnson. A block written for it runs here unchanged when that package is installed. The fit
recognizes it by the names of the arguments, and hands it the classes of enchilada, in host memory.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import typing
from copy import deepcopy

import numpy as np

from ..domains import DomainBase, WDMSignal
from ..sensitivity import SensitivityMatrix, SensitivityMatrixBase
from ..utils.utility import asnumpy
from .stock.base import env_default
from .stock.erebor.injections import UserDataProcessor
from .stock.erebor.variants.blank import BlankGeneralSettings, BlankGlobalFit
from .store import open_store

__all__ = ["BlockState", "EnchiladaOrchestrator", "SingleWalkerTestGlobalFit"]

ROLES = ("signal", "noise")

#: The engine and the store treat these branches in a way of their own.
STOCK_BRANCHES = ("gb", "vgb", "mbh", "emri", "sobbh", "psd", "galfor", "sgwb", "idle")


@dataclasses.dataclass
class BlockState:
    """What a block gives back.

    Args:
        parameters: The parameters of the block: numbers or arrays, with the same names and shapes
            every time. They go into the store.
        template: The signal of the block, on the grid of the data that it got (or in the time or
            frequency domain, for the same stretch of data). ``None``: no signal.
        noise: The noise matrix of the block, on that grid: its own part alone. Only for a block
            with the role ``"noise"``, which has to give one.
    """

    parameters: typing.Dict[str, typing.Any] = dataclasses.field(default_factory=dict)
    template: typing.Optional[DomainBase] = None
    noise: typing.Optional[SensitivityMatrixBase] = None
    #: What a block of enchilada returned; it gets this back at its next step.
    _original: typing.Any = dataclasses.field(default=None, repr=False)

    def copy(self) -> "BlockState":
        """An independent copy."""
        return BlockState(
            deepcopy(self.parameters),
            None if self.template is None else _signal(self.template.arr, self.template.settings),
            None if self.noise is None else _matrix(self.noise.sens_mat, self.noise.basis_settings),
            deepcopy(self._original))


def _signal(array, settings) -> WDMSignal:
    return WDMSignal(array.copy(), settings)


def _matrix(array, settings) -> SensitivityMatrix:
    return SensitivityMatrix(settings, array.copy())


# ----------------------------------------------------------------------
# Parameters as one row of numbers
# ----------------------------------------------------------------------


class _Columns:
    """Turns the parameters of a block into a row of the store, and back."""

    TYPES = {"b": bool, "i": int, "u": np.uint64}

    def __init__(self, parameters):
        self.shapes = self._shapes(parameters)
        self.names = []
        for key, (shape, kind) in self.shapes.items():
            for index in np.ndindex(shape):
                name = f"{key}[{','.join(map(str, index))}]" if shape else key
                self.names += [f"{name}.real", f"{name}.imag"] if kind == "c" else [name]

    @staticmethod
    def _shapes(parameters):
        arrays = {key: np.asarray(value) for key, value in parameters.items()}
        for key, value in arrays.items():
            if not isinstance(key, str) or value.dtype.kind not in "biufc":
                raise TypeError(f"the parameter {key!r} must have a text as its name and numbers "
                                "as its value")
        return {key: (value.shape, value.dtype.kind) for key, value in arrays.items()}

    def row(self, parameters) -> np.ndarray:
        found = self._shapes(parameters)
        if found != self.shapes:
            raise ValueError("the parameters changed their names, shapes or types: from "
                             f"{self.shapes} to {found}")
        parts = [np.zeros(0)]
        for value in map(np.asarray, parameters.values()):
            if value.dtype.kind == "c":
                value = np.stack([value.real, value.imag], -1)
            parts.append(value)
        return np.concatenate([np.ravel(part).astype(float) for part in parts])

    def parameters(self, row) -> dict:
        out, start = {}, 0
        for key, (shape, kind) in self.shapes.items():
            size = int(np.prod(shape))
            if kind == "c":
                value = row[start:start + 2 * size:2] + 1j * row[start + 1:start + 2 * size:2]
                start += 2 * size
            else:
                value = row[start:start + size].astype(self.TYPES.get(kind, float))
                start += size
            out[key] = value.reshape(shape)[()]
        return out


class _Start:
    """Takes the place of a prior, which stays in the block: starts the branch at one value."""

    def __init__(self, value):
        self.value = value

    def rvs(self, size=1):
        return np.full(size, self.value)

    def logpdf(self, x):
        return np.zeros(len(x))


# ----------------------------------------------------------------------
# Blocks written for enchilada
# ----------------------------------------------------------------------


class _EnchiladaBlock:
    """Gives a block written for enchilada the interface of this module.

    The two packages have the same wavelet coefficients, and the covariance of the one is the noise
    matrix of the other: the variance of a coefficient. So this only renames, and it moves data to
    the grid that the block asked for with enchilada's own ``transform``.
    """

    def __init__(self, block, data_domain, channels, tdi_generation):
        import enchilada

        self.block, self.name, self.role = block, block.name, block.role
        self.data_domain, self.channels = data_domain or "time", tuple(channels)
        self.tdi_generation = tdi_generation
        self.package = enchilada

    def initial_sample(self, residual, noise, *, rng):
        data, covariance = self._inputs(residual, noise)
        return self._state(residual, data, self.block.initial_sample(
            conditional_residual=data, covariance=covariance, rng=rng))

    def sample(self, residual, noise, current, *, rng):
        data, covariance = self._inputs(residual, noise)
        return self._state(residual, data, self.block.sample(
            conditional_residual=data, covariance=covariance,
            current_block_state=current._original, rng=rng))

    def state_from_parameters(self, parameters, reference):
        data, _ = self._inputs(reference, None)
        return self._state(reference, data, self.block.state_from_parameters(parameters, data))

    def _inputs(self, signal, noise):
        """A signal and a noise matrix of the fit as ``L1Data`` and ``Covariance``."""
        settings = signal.settings
        if len(self.channels) != len(signal.arr):
            raise ValueError(f"block {self.name!r} was written for enchilada, which needs a name "
                             f"for each of the {len(signal.arr)} channels: channels=(...).")
        if signal.arr.shape[1:] != (settings.Nf, settings.Nt):
            raise ValueError(f"block {self.name!r} was written for enchilada and needs the whole "
                             "grid. Leave out min_freq, max_freq and edge_crop_wavelets.")
        data = self.package.L1Data(
            dict(zip(self.channels, asnumpy(signal.arr))), channel_names=self.channels,
            sample_rate_hz=1.0 / settings.data_dt, start_time_gps=float(settings.t0),
            data_domain="wdm", tdi_generation=self.tdi_generation,
            physical_observable="fractional_frequency")
        if noise is not None:
            noise = self.package.Covariance(
                asnumpy(noise.sens_mat), channel_names=self.channels, grid=data.grid)
            noise = self.package.transform(noise, self.data_domain)
        return self.package.transform(data, self.data_domain), noise

    def _state(self, reference, data, returned):
        """Their ``BlockState`` as ours."""
        if not isinstance(returned, self.package.BlockState):
            raise TypeError(f"expected a BlockState of enchilada, got a {type(returned).__name__}")
        settings, xp = reference.settings, reference.xp
        to_wdm = dict(target_domain="wdm", num_frequency_divisions=settings.Nf)
        template, noise = None, returned.covariance
        if returned.template is not None:
            data.block_state(returned.template)     # their check of the grid
            moved = self.package.transform(returned, reference_data=data, **to_wdm).template
            moved = np.stack([moved[channel] for channel in self.channels])
            template = WDMSignal(xp.asarray(moved), settings)
        if noise is not None:
            if not isinstance(noise, self.package.Covariance):
                raise NotImplementedError("noise that correlates neighbouring pixels "
                                          f"({type(noise).__name__}) does not fit a noise matrix")
            noise.check_compatible(data)
            moved = self.package.transform(noise, **to_wdm).blocks
            noise = SensitivityMatrix(settings, xp.asarray(moved))
        return BlockState(returned.parameters, template, noise, returned)


# ----------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------


@dataclasses.dataclass
class SingleWalkerSettings(BlankGeneralSettings):
    """The settings of the blank fit, for one walker and the whole grid.

    See :class:`~lisatools.globalfit.stock.erebor.variants.blank.BlankGeneralSettings`.
    """

    nwalkers: int = 1
    ntemps: int = 1
    min_freq: float = 0.0
    max_freq: typing.Optional[float] = None
    make_diagnostic_plots: bool = False
    file_store_dir: str = dataclasses.field(
        default_factory=env_default("FILE_STORE_DIR", "./gf_output_single_walker/"))
    base_file_name: str = dataclasses.field(
        default_factory=env_default("BASE_FILE_NAME", "single_walker_fit"))


class SingleWalkerTestGlobalFit(BlankGlobalFit):
    """A global fit for tests: ONE walker, and blocks that are sampled in turn.

    **Not for results.** One walker gives no check between walkers, so nothing shows whether the
    chain has reached the right place. For results, use a fit with several walkers
    (:mod:`lisatools.globalfit.stock.erebor`).

    What a block is: :mod:`lisatools.globalfit.singlewalker`.

    Args:
        data: The data in the time domain, ``(channels, samples)``, NumPy or CuPy. The number of
            samples must be ``nf`` times an even number. ``None``: those of the blank fit, zeros or,
            with ``include_noise=True``, simulated noise of three channels.
        dt: Time between two samples [s].
        t_start: Time of the first sample [s].
        nf: Number of frequency layers of the wavelet grid; even. Default 256.
        channels: Names of the channels, for blocks written for enchilada. Default X, Y, Z for three
            channels, and else A, E.
        seed: Seed of the random numbers that the blocks get.
        **knobs: Any setting of the blank fit, for example ``use_gpu=True``,
            ``file_store_dir="..."``, ``orbits=...`` (on a GPU also ``gpu_orbits=...``), or
            ``min_freq`` and ``max_freq`` for a part of the grid.

    Without a noise block, the noise is the fixed one of the blank fit (``fixed_psd_params``), which
    has three channels.

    A cycle counts as a whole: if a block raises, the fit is as it was before the cycle, with its
    random numbers. What a block keeps in its own attributes is its own business.

    Example:
        .. code-block:: python

            fit = SingleWalkerTestGlobalFit(data=xyz, dt=5.0, nf=720, seed=1)
            fit.add_block(noise)
            fit.add_block(binary)
            for model, state in fit.sample(iterations=1000):
                print(state.log_like, fit.states["binary"].parameters)

            run = lisatools.open_store(fit.general_info.main_file_path)
            run["binary"].samples()
    """

    option_name = "single_walker_test"
    description = "For tests: one walker, and blocks that are sampled in turn."
    general_settings_class = SingleWalkerSettings

    def __init__(self, data=None, dt=None, *, t_start=0.0, nf=None, channels=None, seed=None,
                 **knobs):
        self._blocks, self._fixed, self._columns = {}, set(), {}
        self._states: typing.Dict[str, BlockState] = {}
        self._rng, self.seed, self.channels = None, seed, channels
        super().__init__(**knobs)
        general = self.general
        general.nf = nf or general.nf
        if data is not None:
            if dt is None:
                raise TypeError("dt, the time between two samples, goes with the data.")
            data = np.atleast_2d(asnumpy(data))
            nf, n = general.nf, data.shape[1]
            if nf % 2 or n % (2 * nf) or not n:
                raise ValueError(f"The data have {n} samples, which is not nf = {nf} times an even "
                                 "number. Cut the data or choose another even nf.")
            general.dt, general.nt = float(dt), n // nf
            general.t_start = float(t_start)
            general.data_processor_class = UserDataProcessor
            general.processor_init_kwargs = dict(
                data=data, dt=general.dt, t_start=general.t_start, verbose=False)

    # -- the blocks ---------------------------------------------------------

    def add_block(self, block, *, fixed: bool = False, data_domain: typing.Optional[str] = None):
        """Add a block. Blocks are visited in the order in which they were added.

        Their first states are drawn when the fit starts, in the same order. For its first state, a
        signal block gets the noise only if a noise block came before it.

        Args:
            block: See :mod:`lisatools.globalfit.singlewalker`.
            fixed: Keep the first state, for example that of a known signal.
            data_domain: Only for a block written for enchilada: the domain of its data, ``"time"``
                (default), ``"frequency"`` or ``"wdm"``.

        The store has a branch with the name of the block. The names of the ready-made branches
        (``"gb"``, ``"mbh"``, ``"psd"``, ...) get ``_block`` at the end there.
        """
        if self._runner is not None:
            raise RuntimeError("Add blocks before the fit starts, or call reset_build() first.")
        name, role = getattr(block, "name", None), getattr(block, "role", None)
        if not isinstance(name, str) or not name:
            raise ValueError(f"A block needs a name, a text; this one has {name!r}.")
        if self._branch(name) in map(self._branch, self._blocks):
            raise ValueError(f"There is a block {name!r} already.")
        if role not in ROLES:
            raise ValueError(f"The role of block {name!r} must be 'signal' or 'noise'; it is "
                             f"{role!r}.")
        for method in ("initial_sample", "sample", "state_from_parameters"):
            if not callable(getattr(block, method, None)):
                raise TypeError(f"Block {name!r} has no method {method}().")
        if "conditional_residual" in inspect.signature(block.sample).parameters:
            nchannels = 3 if self._data is None else len(self._data)
            channels = self.channels or ("XYZ" if nchannels == 3 else "AET"[:nchannels])
            tdi_generation = {1: "1.5"}.get(self.general.tdi_gen, "2.0")
            block = _EnchiladaBlock(block, data_domain, channels, tdi_generation)
        elif data_domain is not None:
            raise TypeError(f"data_domain is for blocks written for enchilada. Block {name!r} gets "
                            "a WDMSignal, which has a method transform().")
        self._blocks[name] = block
        if fixed:
            self._fixed.add(name)

    @staticmethod
    def _branch(name):
        """The branch of the state and of the store that has the parameters of a block."""
        return f"{name}_block" if name in STOCK_BRANCHES else name

    @property
    def _data(self):
        return (self.general.processor_init_kwargs or {}).get("data")

    @property
    def uses_stock_noise(self) -> bool:
        """Whether the noise is the fixed one of the blank fit: there is no noise block."""
        return not any(block.role == "noise" for block in self._blocks.values())

    # -- starting -------------------------------------------------------------

    def prepare(self, comm=None):
        """Load the data, get the first state of every block, and open the store.

        With an earlier run in the store, the blocks go on from its last row. They still draw a
        first state, which gives them the chance to set themselves up.

        See :meth:`StockGlobalFit.prepare <lisatools.globalfit.stock.base.StockGlobalFit.prepare>`.
        """
        if (self.general.nwalkers, self.general.ntemps) != (1, 1):
            raise ValueError(f"{type(self).__name__} has one walker and one temperature.")
        self._replace_runner()
        self.general.likelihood_source_only = self.uses_stock_noise
        general = self.build_general()
        self._grid = general.domain_settings
        self._observed = general.input_data_residual_array.arr
        self._stock_noise = None
        if self.uses_stock_noise:
            self._stock_noise = general.sensitivity_backend("fixed", **general.fixed_psd_kwargs)
        else:
            # read by the engine when it builds the residual: always the noise of the moment
            general.sensitivity_backend = lambda name, *args, **kwargs: self._noise()
            general.noise_model_identity = {"instrument_component": "blocks"}

        self._states, self._rng = {}, np.random.default_rng(self.seed)
        for name in self._blocks:
            self._visit(name, "initial_sample")
        for name, state in self._states.items():
            columns = _Columns(state.parameters)
            if name in self._columns and self._columns[name].shapes != columns.shapes:
                raise ValueError(f"Block {name!r} has other parameters than at the last start.")
            self._columns[name] = columns
            if columns.names and self._branch(name) not in self.branches:
                self._add_block_branch(name, columns)
        if "blocks" not in self.recipe.operator_names():
            # a function, because copies of the settings must not copy the fit
            self.add_operator(lambda model, state: self._cycle(model, state), name="blocks")

        self._check_store(general.main_file_path)
        run = super().prepare(comm)
        stored = int(run.run_backend.iteration)
        if stored:
            self._go_on(run.state, stored)
        self._publish(run.model, run.state)
        return run

    def _check_store(self, path):
        """An earlier run in the store must have had blocks with the same parameters."""
        store = open_store(path) if os.path.exists(path) else None
        if store is None or not store.iterations:
            return
        # "idle" is what the blank fit stores when nothing has parameters
        there = {name: list(store[name].parameters()) for name in store if name != "idle"}
        here = {self._branch(name): columns.names
                for name, columns in self._columns.items() if columns.names}
        if there != here:
            raise ValueError(f"{path} belongs to a run with other blocks: it has {there}, and this "
                             f"fit has {here}. Choose another file_store_dir, or remove the file.")

    def _add_block_branch(self, name, columns):
        """The branch that holds the parameters of a block in the state and in the store."""
        from eryn.priors import ProbDistContainer

        start = columns.row(self._states[name].parameters)

        def template(*row):
            state = self._from_row(name, np.array(row, dtype=float).ravel())
            return self._zero() if state.template is None else state.template

        branch = self._branch(name)
        self.add_branch(
            branch, ndim=len(start), signal_gen=template, operators=[],
            priors=ProbDistContainer(dict(zip(columns.names, map(_Start, start)))))
        self._info_branches.remove(branch)  # it needs no operator of its own: "blocks" samples them all

    def _from_row(self, name, row) -> BlockState:
        returned = self._blocks[name].state_from_parameters(
            self._columns[name].parameters(row), _signal(self._observed, self._grid))
        return self._checked(name, "state_from_parameters", returned)

    def _go_on(self, state, stored):
        """Take the blocks to the last row of the store."""
        for name in self._states:
            if self._columns[name].names:
                row = np.array(state.branches[self._branch(name)].coords[0, 0, 0])
                self._states[name] = self._from_row(name, row)
        # a stream of its own, not the one that made the first rows
        self._rng = np.random.default_rng(None if self.seed is None else [self.seed, stored])

    # -- one cycle ------------------------------------------------------------

    def _cycle(self, model, state):
        """The operator of this fit: every block once."""
        before = self._states, self._rng
        self._states = dict(self._states)
        try:
            for name in self._blocks:
                if name not in self._fixed:
                    self._visit(name, "sample", self._states[name].copy())
        except BaseException:
            self._states, self._rng = before
            raise
        self._publish(model, state)
        return state, None

    def _visit(self, name, method, *current):
        """One call of a block. Its state is taken over with the random numbers that it used."""
        rng = deepcopy(self._rng)
        noise = self._noise(exclude=name if self._blocks[name].role == "noise" else None)
        state = self._checked(name, method, getattr(self._blocks[name], method)(
            self._residual(name), noise, *current, rng=rng))
        self._states[name], self._rng = state, deepcopy(rng)

    def _publish(self, model, state):
        """Bring the parameters, the residual and the noise of the engine up to date."""
        for name, block_state in self._states.items():
            if self._columns[name].names:
                branch = state.branches[self._branch(name)]
                branch.coords[..., :] = self._columns[name].row(block_state.parameters)
                branch.inds[:] = True
        containers = model.analysis_container_arr
        containers[0].data.arr[:] = self._residual().arr
        if not self.uses_stock_noise:
            containers[0].sens_mat = self._noise()
            containers.reset_linear_psd_arr()

    def _checked(self, name, method, returned) -> BlockState:
        """A copy of what a block returned, on the grid of the run.

        Raises:
            TypeError: It is not a state.
            ValueError: It does not fit the role, the grid or the parameters of the block, or has
                numbers that are not finite.
        """
        what = f"{name}.{method}()"
        if not isinstance(returned, BlockState):
            raise TypeError(f"{what} must return a BlockState, not a {type(returned).__name__}.")
        role = self._blocks[name].role
        if (returned.noise is None) != (role == "signal"):
            raise ValueError(f"{what} returned {'no' if returned.noise is None else 'a'} noise "
                             f"matrix, but the role of the block is {role!r}.")
        template, noise = returned.template, returned.noise
        if template is not None:
            if template.settings != self._grid:
                template = template.transform(self._grid)
            if template.arr.shape != self._observed.shape:
                raise ValueError(f"{what} returned a signal of the shape {template.arr.shape}; "
                                 f"the data have {self._observed.shape}.")
        if noise is not None:
            nchannels = len(self._observed)
            wanted = (nchannels, *self._observed.shape)
            if noise.sens_mat.shape != wanted or noise.basis_settings != self._grid:
                raise ValueError(f"{what} returned a noise matrix of the shape "
                                 f"{noise.sens_mat.shape}; the data need {wanted}, on their grid.")
        for part, array in (("signal", None if template is None else template.arr),
                            ("noise matrix", None if noise is None else noise.sens_mat)):
            if array is not None and not bool(self._grid.xp.isfinite(array).all()):
                raise ValueError(f"{what} returned a {part} with numbers that are not finite.")
        try:
            if name in self._columns:
                self._columns[name].row(returned.parameters)
            else:
                _Columns(returned.parameters)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"{what}: {exc}.") from None
        return BlockState(returned.parameters, template, noise, returned._original).copy()

    # -- running ----------------------------------------------------------------

    def sample(self, iterations=None, **kwargs):
        """Yield ``(model, state)`` after every cycle. A second call goes on.

        Args:
            iterations: Number of cycles. Default ``general.num_iterations``.
            **kwargs: For :meth:`GlobalFit.sample <lisatools.globalfit.run.GlobalFit.sample>`, for
                example ``store=False``.
        """
        yield from self._run().sample(iterations=iterations, **kwargs)

    def run(self, iterations=None, on_cycle_complete=None, **kwargs):
        """Go through the cycles without a loop of your own. A second call goes on.

        Args:
            iterations: Number of cycles. Default ``general.num_iterations``.
            on_cycle_complete: Called as ``f(cycle, fit)`` after every cycle, counted from 0.
            **kwargs: See :meth:`sample`.
        """
        for cycle, _ in enumerate(self.sample(iterations, **kwargs)):
            if on_cycle_complete is not None:
                on_cycle_complete(cycle, self)

    def _run(self):
        return self._runner or self.prepare()

    # -- looking at it ------------------------------------------------------------

    @property
    def states(self) -> typing.Dict[str, BlockState]:
        """Copies of the present states of the blocks."""
        self._run()
        return {name: state.copy() for name, state in self._states.items()}

    def _zero(self) -> WDMSignal:
        return WDMSignal(self._grid.xp.zeros_like(self._observed), self._grid)

    def residual(self, exclude_block_name: typing.Optional[str] = None) -> WDMSignal:
        """The data minus the signals of all blocks, except that of ``exclude_block_name``."""
        self._run()
        if exclude_block_name is not None and exclude_block_name not in self._blocks:
            raise KeyError(f"No block {exclude_block_name!r}. The blocks: {list(self._blocks)}.")
        return self._residual(exclude_block_name)

    def _residual(self, exclude=None):
        out = _signal(self._observed, self._grid)
        for name, state in self._states.items():
            if name != exclude and state.template is not None:
                out.arr[:] -= state.template.arr
        return out

    def contribution(self, block_name: str) -> WDMSignal:
        """The signal of one block; zero if it has none."""
        self._run()
        template = self._states[block_name].template
        return self._zero() if template is None else _signal(template.arr, self._grid)

    @property
    def covariance(self) -> SensitivityMatrix:
        """The noise matrix of the fit: the sum over the noise blocks."""
        self._run()
        return self._noise()

    def _noise(self, exclude=None):
        if self.uses_stock_noise:
            return _matrix(self._stock_noise.sens_mat, self._grid)
        parts = [state.noise for name, state in self._states.items()
                 if name != exclude and state.noise is not None]
        return _matrix(sum(part.sens_mat for part in parts), self._grid) if parts else None

    # -- the names of enchilada -----------------------------------------------------

    #: The same as :meth:`add_block`.
    add = add_block


class EnchiladaOrchestrator(SingleWalkerTestGlobalFit):
    """The same as :class:`SingleWalkerTestGlobalFit`, for people who come from enchilada."""
