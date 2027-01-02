"""One walker, and blocks that are sampled in turn: :class:`SingleWalkerTestGlobalFit`.

**This is for tests, not for results.** With one walker nothing shows whether the chain has
reached the right place: there is no second walker to compare it with.

A *block* models one part of the data, a signal, the noise, or both. The fit goes round the
blocks. Each one gets the data minus the signals of all the others, takes its sampling step, and
gives back a new state. There are no temperatures, no stages and no MPI. The data, the grid, the
GPU, the store and the loop are those of :class:`BlankGlobalFit
<lisatools.globalfit.stock.erebor.variants.blank.BlankGlobalFit>`.

What a block is, and what it gets and gives: :mod:`lisatools.globalfit.blocks`. That is the
interface of enchilada (https://github.com/nsgs-analysis-center/enchilada) by Aaron Johnson. A block
written for it runs here unchanged when that package is installed.
"""

from __future__ import annotations

import dataclasses
import os
import typing
from copy import deepcopy

import numpy as np

from ..domains import WDMSignal
from ..sensitivity import SensitivityMatrix
from ..utils.utility import asnumpy
from .blocks import (
    STOCK_BRANCHES,
    BlockState,
    Columns,
    EnchiladaBlock,
    StartValue,
    as_block,
    checked_state,
    new_matrix,
    new_signal,
)
from .stock.base import env_default
from .stock.erebor.injections import UserDataProcessor
from .stock.erebor.variants.blank import BlankGeneralSettings, BlankGlobalFit
from .store import open_store

__all__ = ["BlockState", "EnchiladaOrchestrator", "SingleWalkerTestGlobalFit"]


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
    base_file_name: str = dataclasses.field(default_factory=env_default("BASE_FILE_NAME", "single_walker_fit"))


class SingleWalkerTestGlobalFit(BlankGlobalFit):
    """A global fit for tests: ONE walker, and blocks that are sampled in turn.

    **Not for results.** One walker gives no check between walkers, so nothing shows whether the
    chain has reached the right place. For results, use a fit with several walkers
    (:mod:`lisatools.globalfit.stock.erebor`).

    What a block is: :mod:`lisatools.globalfit.blocks`.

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
            block: See :mod:`lisatools.globalfit.blocks`.
            fixed: Keep the first state, for example that of a known signal.
            data_domain: Only for a block written for enchilada: the domain of its data, ``"time"``
                (default), ``"frequency"`` or ``"wdm"``.

        The store has a branch with the name of the block. The names of the ready-made branches
        (``"gb"``, ``"mbh"``, ``"psd"``, ...) get ``_block`` at the end there.
        """
        if self._runner is not None:
            raise RuntimeError("Add blocks before the fit starts, or call reset_build() first.")
        nchannels = 3 if self._data is None else len(self._data)
        block = as_block(block, nchannels=nchannels, data_domain=data_domain,
                         channels=self.channels, tdi_gen=self.general.tdi_gen)
        name = block.name
        if self._branch(name) in map(self._branch, self._blocks):
            raise ValueError(f"There is a block {name!r} already.")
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
        for block in self._blocks.values():
            if isinstance(block, EnchiladaBlock):
                block.start_time = general.data_t0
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
            columns = Columns(state.parameters)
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
            priors=ProbDistContainer(dict(zip(columns.names, map(StartValue, start)))))
        self._info_branches.remove(branch)  # it needs no operator of its own: "blocks" samples them all

    def _from_row(self, name, row) -> BlockState:
        returned = self._blocks[name].state_from_parameters(
            self._columns[name].parameters(row), new_signal(self._observed, self._grid))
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
        """A copy of what a block returned, on the grid of the run; see :func:`checked_state`."""
        return checked_state(returned, f"{name}.{method}()", self._blocks[name].role, self._grid,
                             len(self._observed), self._columns.get(name))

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
        out = new_signal(self._observed, self._grid)
        for name, state in self._states.items():
            if name != exclude and state.template is not None:
                out.arr[:] -= state.template.arr
        return out

    def contribution(self, block_name: str) -> WDMSignal:
        """The signal of one block; zero if it has none."""
        self._run()
        template = self._states[block_name].template
        return self._zero() if template is None else new_signal(template.arr, self._grid)

    @property
    def covariance(self) -> SensitivityMatrix:
        """The noise matrix of the fit: the sum over the noise blocks."""
        self._run()
        return self._noise()

    def _noise(self, exclude=None):
        if self.uses_stock_noise:
            return new_matrix(self._stock_noise.sens_mat, self._grid)
        parts = [state.noise for name, state in self._states.items()
                 if name != exclude and state.noise is not None]
        return new_matrix(sum(part.sens_mat for part in parts), self._grid) if parts else None

    # -- the names of enchilada -----------------------------------------------------

    #: The same as :meth:`add_block`.
    add = add_block


class EnchiladaOrchestrator(SingleWalkerTestGlobalFit):
    """The same as :class:`SingleWalkerTestGlobalFit`, for people who come from enchilada."""
