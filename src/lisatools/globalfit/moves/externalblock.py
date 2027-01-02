"""A block of another package as a move of the global fit: :class:`ExternalBlockMove`.

A block models one signal, or one part of the noise, with a sampler of its own
(:mod:`lisatools.globalfit.blocks`). It knows one state. The global fit has several walkers, and each
is a complete state of the fit, with its own residual and its own noise. So the move keeps one state
of the block for each walker. In every iteration, for every walker, it

1. puts the template of the block back into the residual of the walker;
2. hands over copies: this residual, the noise and the state from last time;
3. hands over the random generator of this block and walker;
4. checks what comes back;
5. takes all of it over or nothing: the parameters, the template, the noise, and the generator as the
   block left it;
6. subtracts the same array that it keeps.

If a block stops with an error or returns something invalid, the walker stays as it was, and
:class:`BlockError` names the block and the walker.

``fit.add_block`` adds one (:meth:`StockGlobalFit.add_block
<lisatools.globalfit.stock.base.StockGlobalFit.add_block>`).
"""

from __future__ import annotations

import functools
import logging
import zlib
from copy import deepcopy

import numpy as np
from eryn.moves import Move as ErynMove

from ...domains import WDMSettings, WDMSignal
from ...sensitivity import SensitivityMatrix
from ...utils.device import device_context
from ...utils.utility import asnumpy
from ..blocks import (
    STOCK_BRANCHES,
    Columns,
    EnchiladaBlock,
    StartValue,
    as_block,
    checked_state,
    new_matrix,
    new_signal,
)
from ..state import ExternalBlockState
from .globalfitmove import GlobalFitMove, Move
from .walkerfanout import WalkerFanoutMixin

logger = logging.getLogger(__name__)

__all__ = ["BlockError", "ExternalBlockMove"]

#: The only column of a block without parameters: a branch needs one.
NO_PARAMETERS = "no_parameters"

#: How well a block must make its state again from the parameters, and repeat itself.
ROUND_TRIP = 1e-9


class BlockError(RuntimeError):
    """A block stopped with an error, or returned something invalid. The walker is as it was before."""


class _Given:
    """The class, function or object that the user gave.

    Copies of a fit share it. It may be large, and there are objects that cannot be copied.
    """

    def __init__(self, block, settings):
        self.block = block
        self.is_object = not isinstance(block, type) and hasattr(block, "sample")
        if not self.is_object:
            if not callable(block):
                raise TypeError("A block is an object with a method sample(), or a class or function "
                                f"that makes one; got a {type(block).__name__}.")
            self.block = functools.partial(block, **(settings or {}))
        elif settings:
            raise TypeError("settings go with a class or a function, not with an object that exists.")

    def __deepcopy__(self, memo):
        return self


class _BlockNoise:
    """Takes the place of the noise model of a fit that has its noise from blocks.

    The containers are made with the noise of the first states. Each walker gets its own when the
    moves are set up.
    """

    def __init__(self, grid):
        self.grid, self.parts = grid, {}

    def __call__(self, name, *args, **kwargs):
        return SensitivityMatrix(self.grid, sum(self.parts.values()))


class _Template:
    """The ``signal_gen`` of a block: the signal for the numbers of one row of the store."""

    def __init__(self, move):
        self.move = move

    def __call__(self, *row):
        template = self.move._rebuild(self.move._reference, np.array(row, dtype=float).ravel()).template
        return self.move._zero() if template is None else template

    def __deepcopy__(self, memo):
        return self


def first_generator(seed, name, walker) -> np.random.Generator:
    """The random generator with which the block ``name`` starts in ``walker`` (counted over all ranks)."""
    return np.random.default_rng([seed, zlib.crc32(name.encode()), walker])


def _words(rng) -> np.ndarray:
    """The state of a ``PCG64`` generator as six unsigned integers."""
    state = rng.bit_generator.state
    large = (state["state"]["state"], state["state"]["inc"])
    halves = [half for number in large for half in (number >> 64, number & (2**64 - 1))]
    return np.array([*halves, state["has_uint32"], state["uinteger"]], dtype=np.uint64)


def _generator(words) -> np.random.Generator:
    """The generator with the state ``words``."""
    a, b, c, d, has_uint32, uinteger = map(int, words)
    bits = np.random.PCG64()
    bits.state = {"bit_generator": "PCG64", "state": {"state": a << 64 | b, "inc": c << 64 | d},
                  "has_uint32": has_uint32, "uinteger": uinteger}
    return np.random.Generator(bits)


def _arrays(state) -> list:
    """All large arrays of a :class:`~lisatools.globalfit.blocks.BlockState`."""
    theirs = state._original
    found = [None if state.template is None else state.template.arr,
             None if state.noise is None else state.noise.sens_mat,
             getattr(getattr(theirs, "covariance", None), "blocks", None),
             *(getattr(theirs, "template", None) or {}).values()]
    return [array for array in found if array is not None]


class ExternalBlockMove(WalkerFanoutMixin, Move, GlobalFitMove, ErynMove):
    """Samples one branch with a block that was written for one state.

    Which object samples which walker:

    * ``block`` is a class or a function that makes a block: each walker gets one of its own. A spare
      one tells the names of the parameters and makes templates from the store.
    * ``block`` is an object: each walker gets a copy. The copies are made before its first step.
    * It is an object with the attribute ``stateless = True``. With it the author of the block says
      that ``sample`` and ``initial_sample`` depend on their arguments alone. Then the one object
      serves all walkers in turn. At the start the move compares two equal calls with another one in
      between, and stops if they differ.
    * It is an object that cannot be copied and does not say so: refused, unless the fit has one
      walker. ``anchor=w`` lets it sample walker ``w`` alone, and the others use the state of this
      walker. This is not a fit with several walkers any more, as far as this block is concerned: its
      uncertainty is not in the residuals of the others, and comparing the walkers does not show
      whether it has converged. The log and the store say so.

    Under several MPI ranks, each rank samples its own walkers. The move keeps a full template for
    each walker, and for a noise block a full noise matrix. The log says how much that is.

    Args:
        name: Name of the branch, and of the move. The names of the ready-made branches are taken.
        block: See above, and :mod:`lisatools.globalfit.blocks` for what a block is.
        settings (dict, optional): Arguments for ``block``, if it is a class or a function.
        data_domain: Only for a block written for enchilada: the domain of its data, ``"time"``
            (default), ``"frequency"`` or ``"wdm"``. If the fit uses a part of the grid, see
            :class:`~lisatools.globalfit.blocks.EnchiladaBlock`.
        channels: Names of the channels, for such a block. Default X, Y, Z.
        parameters (dict, optional): An example of the parameters of the block. The fit needs their
            names before it starts. Without it, ``initial_sample`` of a spare block is called once.
        priors: The prior of the parameters, as in ``fit.add_branch``, for those who read the store.
            The block samples with its own prior, and nothing here looks at this one.
        anchor (int, optional): See above.
        walkers_per_visit (int, optional): Sample at most so many walkers in one iteration, those
            whose turn it is, to save time. Default: all.
        every: Run the move in every ``every``-th iteration of its stage.

    Attributes:
        role: ``"signal"`` or ``"noise"``, when the fit is built.
    """

    adds_branch = True

    def __init__(self, name, block, settings=None, *, data_domain=None, channels=None, parameters=None,
                 priors=None, anchor=None, walkers_per_visit=None, every=1):
        if name in STOCK_BRANCHES:
            raise ValueError(f"{name!r} is the name of a ready-made branch. Choose another name.")
        if walkers_per_visit is not None and walkers_per_visit < 1:
            raise ValueError("walkers_per_visit must be at least 1.")
        Move.__init__(self, name, branch=name, every=every)
        GlobalFitMove.__init__(self, name=name)
        ErynMove.__init__(self)
        self.given = _Given(block, settings)
        self.data_domain, self.channels = data_domain, channels
        self.parameters, self.priors = parameters, priors
        self.anchor, self.walkers_per_visit = anchor, walkers_per_visit
        self.role = None
        self._own_branch = None             # whether this move has added its branch
        self._columns = self._reference = None
        self._drop_run()

    def _drop_run(self):
        self._containers = self._noise_parts = None
        self._first = 0                     # global number of the first walker of this process
        self._blocks, self._held, self._rows = [], [], []   # one entry for each walker of this process

    def __getstate__(self):
        state = super().__getstate__()
        state.update(_containers=None, _noise_parts=None, _blocks=[], _held=[], _rows=[], _reference=None,
                     fanout=None)
        return state

    def fanout_temperature_controls(self):
        """None: a block has no temperatures that the fit knows of."""
        return []

    # -- before the fit is built: what the branch looks like --------------------

    def before_build(self, fit, general):
        """Find out the role and the parameters of the block, and add its branch to the fit."""
        if not isinstance(general.domain_settings, WDMSettings):
            raise TypeError(f"Block {self.name!r} needs a fit in the wavelet domain.")
        self._grid = general.domain_settings
        self._nchannels = len(general.input_data_residual_array.arr)
        self._tdi_gen, self._start_time = getattr(fit.general, "tdi_gen", None), general.data_t0
        if self.anchor is not None and not 0 <= self.anchor < fit.general.nwalkers:
            raise ValueError(f"anchor={self.anchor}: the fit has the walkers 0 to {fit.general.nwalkers - 1}.")
        if self._own_branch is None:
            self._own_branch = self.branch not in fit.branches

        self._reference, spare = self._spare_block(fit.general.nwalkers)
        self.role = self._reference.role
        if self.role == "noise":
            self._check_noise(fit)
        if self.parameters is None and not spare:
            raise ValueError(
                f"Block {self.name!r} cannot be copied, so the names of its parameters have to be given: "
                "parameters={name: an example}.")
        method = "initial_sample" if self.parameters is None else "state_from_parameters"
        try:
            if self.parameters is None:
                data = new_signal(general.input_data_residual_array.arr, self._grid)
                arguments = (data, self._noise_before(general)), dict(rng=np.random.default_rng(0))
            else:
                arguments = (dict(self.parameters), self._zero()), {}
            returned = getattr(self._reference, method)(*arguments[0], **arguments[1])
            first = self._checked(self._reference, method, returned)
        except Exception as error:
            raise BlockError(f"Block {self.name!r}: {method}() failed when the fit asked for the names of the "
                             f"parameters. {type(error).__name__}: {error}") from error
        self._columns = Columns(first.parameters)
        names = self._columns.names or [NO_PARAMETERS]

        if self.role == "noise":
            noise = general.sensitivity_backend
            if not isinstance(noise, _BlockNoise):
                noise = general.sensitivity_backend = _BlockNoise(self._grid)
                # the noise changes, so its normalization belongs to the likelihood
                general.likelihood_source_only = False
                general.noise_model_identity = {"instrument_component": "blocks"}
            noise.parts[self.branch] = first.noise.sens_mat
        if not self._own_branch:
            if int(fit.branches[self.branch].ndim) != len(names):
                raise ValueError(
                    f"The branch {self.branch!r} has {fit.branches[self.branch].ndim} parameter(s), and the "
                    f"block has {len(names)}: {', '.join(names)}.")
            return
        from eryn.priors import ProbDistContainer

        from ..hdfbackend import ExternalBlockHDFBackend

        self._check_store(general.main_file_path, names)
        row = self._row(first.parameters)
        fit.add_branch(
            self.branch, ndim=len(names), ntemps=1, moves=[],
            priors=self.priors or ProbDistContainer(dict(zip(names, map(StartValue, row)))),
            injection=None if self.priors is None else row[None],
            signal_gen=None if first.template is None else _Template(self),
            sub_state=ExternalBlockState, sub_backend=ExternalBlockHDFBackend)

    def _as_block(self, block):
        block = as_block(block, nchannels=self._nchannels, data_domain=self.data_domain,
                         channels=self.channels, tdi_gen=self._tdi_gen)
        if isinstance(block, EnchiladaBlock):
            block.start_time = self._start_time
        return block

    def _spare_block(self, nwalkers):
        """``(block, spare)``: one to ask for templates and names; ``spare`` if it samples no walker."""
        given = self.given
        if not given.is_object:
            return self._as_block(given.block()), True
        if getattr(given.block, "stateless", False):
            return self._as_block(given.block), True
        try:
            return self._as_block(deepcopy(given.block)), True
        except Exception as error:
            block = self._as_block(given.block)
            if nwalkers > 1 and self.anchor is None:
                raise ValueError(
                    f"Block {self.name!r} is one object, which cannot be copied "
                    f"({type(error).__name__}: {error}), and the fit has {nwalkers} walkers. Each needs a "
                    "state of its own. You can\n"
                    "* give the class and its settings in place of the object, and each walker gets an "
                    "object of its own: fit.add_block(name, TheClass, dict(...));\n"
                    "* set stateless = True on the object, if its methods sample and initial_sample "
                    "depend on their arguments alone. Then it serves all walkers in turn;\n"
                    "* run the fit with one walker: nwalkers=1;\n"
                    "* give anchor=0. Then it samples walker 0 alone, and the other walkers use the state "
                    "of walker 0. Their comparison says nothing about this block then.") from error
            return block, False

    def _check_noise(self, fit):
        """Whether the noise of this fit can come from blocks."""
        sampled = [name for name in ("psd", "galfor", "sgwb") if name in fit.branches]
        if sampled:
            raise ValueError(
                f"Block {self.name!r} models noise, and so do the branches {sampled} of this fit. Their "
                "moves replace the whole noise. Use one or the other (fit.remove_branch).")
        if not self._own_branch:
            raise ValueError(f"Block {self.name!r} models noise. Add it with fit.add_block, which makes "
                             "the fit take its noise from there.")

    def _noise_before(self, general):
        """The noise of the fit at this time, for the call that finds out the parameters.

        ``None`` if it is no noise for these data: the instrument noise has three channels, and no
        value at zero frequency. A noise block that comes later replaces it.
        """
        noise = general.sensitivity_backend("blocks", **(general.fixed_psd_kwargs or {}))
        matrix, n, xp = noise.sens_mat, self._nchannels, self._grid.xp
        good = (matrix.shape == (n, n, *self._grid.basis_shape_active) and bool(xp.isfinite(matrix).all())
                and bool((xp.einsum("ii...->i...", matrix) > 0).all()))
        return new_matrix(matrix, self._grid) if good else None

    def _check_store(self, path, names):
        """An earlier run in the store must have had the same parameters."""
        import os

        from ..store import open_store

        store = open_store(path) if os.path.exists(path) else None
        if store is not None and store.iterations and self.branch in list(store):
            there = store[self.branch].parameters()
            if list(there) != list(names):
                raise ValueError(
                    f"{path} belongs to a run in which the block {self.branch!r} had the parameters "
                    f"{list(there)}, and not {list(names)}. Choose another file_store_dir.")

    # -- when the run is prepared -----------------------------------------------

    def setup(self, ctx):
        """Make the blocks, and give each walker its first state, or the one of the store.

        Raises:
            BlockError: The block stopped with an error, or what it returned is not valid.
        """
        if self._containers is ctx.acs:
            return None         # the move is in several stages, and it is ready
        several = ctx.layout is not None and not ctx.layout.is_single()
        if several and self.anchor is not None:
            raise ValueError(f"Block {self.name!r}: anchor=... works in one process only.")
        if several and ctx.layout.replica_mode:
            raise NotImplementedError(f"Block {self.name!r} cannot run when several ranks share a walker "
                                      "(ranks_per_block, GF_GPU_ROUTING).")
        sub = ctx.state.sub_states.get(self.branch)
        if not isinstance(sub, ExternalBlockState):
            raise TypeError(
                f"The branch {self.branch!r} does not keep the random numbers of its block. Use "
                "fit.add_block, or add_branch(..., sub_state=ExternalBlockState, "
                "sub_backend=ExternalBlockHDFBackend).")
        self._drop_run()
        self.fanout_branches = [self.branch]
        self.install_walker_fanout(ctx.curr)
        self._containers, n = ctx.acs, len(ctx.acs)
        self._first = int(ctx.layout.block_of(ctx.rank)[0]) if several else 0
        self._share_noise(ctx)
        self._blocks, how = self._make_blocks(n)
        self._held, self._rows = [None] * n, [None] * n

        here = slice(self._first, self._first + n)
        seed = None if sub.streams.any(axis=1).all() else self._seed(ctx)
        self._take_out(ctx.state)
        for w in self._own_walkers():
            self._start(w, ctx.state, sub, seed)
        if several:
            rows = ctx.fanout.allgather_walker_vector(ctx.state.branches[self.branch].coords[0, here, 0])
            sub.streams[:] = ctx.fanout.allgather_walker_vector(sub.streams[here])
            self._write(ctx.state, sub, slice(None), rows)
        sub.state_from_walker[:] = np.arange(sub.nwalkers) if self.anchor is None else self.anchor
        if self.role == "noise":
            self._containers.reset_linear_psd_arr()
        self._check_round_trip()
        if getattr(self.given.block, "stateless", False) and self.given.is_object:
            self._look_for_hidden_state()
        self._report(how)
        return None

    def _share_noise(self, ctx):
        """``{noise block: {walker: matrix}}``, one for all blocks of a run; empty without noise blocks."""
        if not hasattr(ctx.acs, "noise_of_blocks"):
            moves = [move for stage in ctx.recipe.stages for move in stage.moves]
            ctx.acs.noise_of_blocks = {
                move.branch: {} for move in moves
                if isinstance(move, ExternalBlockMove) and move.role == "noise"}
        self._noise_parts = ctx.acs.noise_of_blocks

    def _make_blocks(self, n):
        """One entry for each walker of this process, and how they were made, in words."""
        given = self.given
        if self.anchor is not None:
            block = self._as_block(given.block if given.is_object else given.block())
            return [block] * n, f"SHARED: it samples walker {self.anchor} alone"
        if not given.is_object:
            return [self._as_block(given.block()) for _ in range(n)], "one object for each walker"
        if getattr(given.block, "stateless", False):
            return [self._as_block(given.block)] * n, "one object that serves the walkers in turn"
        try:
            copies = [self._as_block(deepcopy(given.block)) for _ in range(n)]
            return copies, "a copy of the object for each walker"
        except Exception:
            return [self._as_block(given.block)] * n, "the object itself, for the only walker"

    def _seed(self, ctx) -> int:
        """The number from which the random numbers of all walkers of a new run come."""
        seed = getattr(ctx.curr.general_info, "random_seed", None)
        if ctx.fanout is not None:
            seed = ctx.fanout.clock.get("seed_base", seed)
        return int(np.random.randint(2**31)) if seed is None else int(seed)

    def _take_out(self, state):
        """Put back the templates that the fit has subtracted when it made the residuals."""
        for w, container in enumerate(self._containers):
            if self.branch in (container.model_names or ()):
                row = state.branches[self.branch].coords[0, self._first + w]
                with self._device(w):
                    container.data.arr[:] += container.build_template({self.branch: row}).arr

    def _start(self, w, state, sub, seed):
        """The first state of walker ``w`` of this process, or the one that the store has for it."""
        at = self._first + w
        new_run = not sub.streams[at].any()
        if new_run:
            sub.streams[at] = _words(first_generator(seed, self.branch, at))
        row = state.branches[self.branch].coords[0, at, 0].copy()
        with self._device(w):
            residual = self._without_block(w)
            # on a restart as well: it gives the block the chance to set itself up
            new, words = self._call(w, "initial_sample", residual, sub.streams[at])
            if new_run and self._own_branch:
                sub.streams[at] = words
                row = self._row(new.parameters)
            else:
                new = self._rebuild(self._blocks[w], row, w)
            self._adopt(w, new, residual, row)
        self._write(state, sub, at if self.anchor is None else slice(None), row)

    # -- one iteration ----------------------------------------------------------

    def propose_local(self, model, state):
        """One step of the block for each walker of this process.

        Returns:
            tuple: ``(state, accepted)``, the state that it was given and whether a walker moved.

        Raises:
            BlockError: See there. The walkers before this one have made their step, and this one and
                those after it have not.
        """
        sub, accepted = state.sub_states[self.branch], np.zeros(np.shape(state.log_like))
        self._follow(state)
        try:
            for w in self._turn(sub):
                before = self._rows[w]
                row = self._visit(w, sub)
                who = w if self.anchor is None else slice(None)
                self._write(state, sub, who, row)
                sub.visits[who] += 1
                accepted[0, who] = not np.array_equal(row, before, equal_nan=True)
        finally:
            if self.role == "noise":
                self._containers.reset_linear_psd_arr()
            state.log_like[:] = asnumpy(self._containers.likelihood(complex=False))[None, :]
        return state, accepted

    def _own_walkers(self):
        """The walkers that have a state of their own, in this process."""
        return range(len(self._containers)) if self.anchor is None else [self.anchor]

    def _follow(self, state):
        """Take over the parameters in ``state``, where somebody else has changed them.

        This happens when a step ended with an error and the run went on, or in a loop over
        ``fit.sample()``. What is subtracted is still the template that is kept here.
        """
        for w in self._own_walkers():
            row = state.branches[self.branch].coords[0, w, 0].copy()
            if not np.array_equal(row, self._rows[w], equal_nan=True):
                with self._device(w):
                    self._adopt(w, self._rebuild(self._blocks[w], row, w), self._without_block(w), row)

    def _without_block(self, w):
        """A copy of the residual of walker ``w`` with the template of this block put back."""
        residual, held = new_signal(self._containers[w].data.arr, self._grid), self._held[w]
        if held is not None and held.template is not None:
            residual.arr[:] += held.template.arr
        return residual

    def _turn(self, sub):
        """The walkers to sample now."""
        if self.anchor is not None:
            return [self.anchor]
        # those with the fewest steps: this does not depend on where the chains are
        return np.sort(np.argsort(sub.visits, kind="stable")[:self.walkers_per_visit])

    def _visit(self, w, sub):
        """One step of walker ``w``. Returns the row of its new parameters."""
        with self._device(w):
            residual = self._without_block(w)
            new, words = self._call(w, "sample", residual, sub.streams[w], self._held[w].copy())
            row = self._row(new.parameters)
            self._adopt(w, new, residual, row)
        sub.streams[w] = words
        return row

    def _call(self, w, method, residual, words, *current):
        """One call of the block for walker ``w``. Changes nothing of the fit.

        Returns:
            tuple: The checked state, and the random generator as the block has left it.
        """
        block, rng = self._blocks[w], _generator(words)
        try:
            returned = getattr(block, method)(
                new_signal(residual.arr, self._grid), self._noise_for(w), *current, rng=rng)
            return self._checked(block, method, returned), _words(rng)
        except Exception as error:
            raise self._error(w, method, error) from error

    def _error(self, w, method, error):
        return BlockError(f"Block {self.name!r}, walker {self._first + w}: {method}() failed, and the "
                          f"walker stays as it was. {type(error).__name__}: {error}")

    def _noise_for(self, w):
        """A copy of the noise for walker ``w``: all of it, or for a noise block what the others give."""
        if not self._noise_parts:
            return new_matrix(self._containers[w].sens_mat.sens_mat, self._grid)
        own = self.branch if self.role == "noise" else None
        parts = [part[w] for name, part in self._noise_parts.items() if name != own and w in part]
        return SensitivityMatrix(self._grid, sum(parts)) if parts else None

    def _adopt(self, w, new, residual, row):
        """Take ``new`` over. ``residual`` has the template of the block in it still.

        The block has no part in this any more, so it happens as a whole.
        """
        for v in [w] if self.anchor is None else range(len(self._containers)):
            container, held = self._containers[v], self._held[v]
            live = container.data.arr
            if v == w:
                live[:] = residual.arr
            elif held is not None and held.template is not None:
                live[:] += held.template.arr
            if new.template is not None:
                live[:] -= new.template.arr
            self._held[v], self._rows[v] = new, row
            if new.noise is not None:
                self._noise_parts[self.branch][v] = new.noise.sens_mat
                container.sens_mat = SensitivityMatrix(
                    self._grid, sum(part[v] for part in self._noise_parts.values() if v in part))

    def _write(self, state, sub, who, row):
        """Write the parameters of walkers ``who`` into the state and the sub-state."""
        for target in (state.branches[self.branch], sub):
            target.coords[:, who, 0] = row
            target.inds[:, who, 0] = True

    # -- small things -----------------------------------------------------------

    def _device(self, w):
        c = self._containers
        return device_context(c.xp, None if c.gpus is None else c.gpu_map[w])

    def _zero(self):
        return WDMSignal(self._grid.xp.zeros((self._nchannels, *self._grid.basis_shape_active)), self._grid)

    def _row(self, parameters):
        return self._columns.row(parameters) if self._columns.names else np.zeros(1)

    def _checked(self, block, method, returned):
        return checked_state(returned, f"{method}()", block.role, self._grid, self._nchannels, self._columns)

    def _rebuild(self, block, row, w=None):
        """The state with the parameters ``row``, made by ``state_from_parameters``."""
        method = "state_from_parameters"
        try:
            return self._checked(block, method, block.state_from_parameters(
                self._columns.parameters(row), self._zero()))
        except Exception as error:
            if w is None:
                raise
            raise self._error(w, method, error) from error

    @staticmethod
    def _differ(one, other) -> bool:
        """Whether two states have other templates or noise matrices."""
        for a, b in ((one.template, other.template), (one.noise, other.noise)):
            if a is None and b is None:
                continue
            if a is None or b is None:
                return True
            a, b = (x.arr if hasattr(x, "arr") else x.sens_mat for x in (a, b))
            if float(abs(a - b).max()) > ROUND_TRIP * float(abs(a).max()):
                return True
        return False

    def _check_round_trip(self):
        """The store has parameters only, so the block must make the same state from them again."""
        w = 0 if self.anchor is None else self.anchor
        with self._device(w):
            again = self._rebuild(self._blocks[w], self._rows[w], w)
            if self._differ(self._held[w], again):
                raise BlockError(
                    f"Block {self.name!r}, walker {self._first + w}: state_from_parameters() does not give "
                    f"the signal or the noise again that came with these parameters (to {ROUND_TRIP:g}). A "
                    "restart would go on with another state.")

    def _look_for_hidden_state(self):
        """Two equal calls, with a call for another walker in between, must give the same."""
        last = len(self._containers) - 1

        def step(w, seed):
            words = _words(np.random.default_rng(seed))
            with self._device(w):
                residual = self._without_block(w)
                return (self._call(w, "initial_sample", residual, words)[0],
                        self._call(w, "sample", residual, words, self._held[w].copy())[0])

        before, _, after = step(0, 1), step(last, 2), step(0, 1)
        for method, one, other in zip(("initial_sample", "sample"), before, after):
            a, b = self._row(one.parameters), self._row(other.parameters)
            if self._differ(one, other) or not np.allclose(a, b, rtol=ROUND_TRIP, atol=0.0, equal_nan=True):
                raise BlockError(
                    f"Block {self.name!r} says that it is stateless, and it is not: two calls of "
                    f"{method}() with the same arguments and the same random numbers gave different "
                    "states, after a call for another walker in between. It remembers something. Take "
                    "stateless away. Then each walker gets a copy of its own.")

    def _report(self, how):
        """Say in the log which object samples which walker, and what it costs."""
        arrays = {id(array): array.nbytes for held in self._held for array in _arrays(held)}
        n, mb = len(self._held), sum(arrays.values()) / 1e6
        logger.info(
            "block %r (%s), walkers %d to %d: %s. Full templates and noise matrices that stay in memory: "
            "%.3g MB, %.3g MB for each walker. What the block itself keeps comes on top, for each object.",
            self.name, self.role, self._first, self._first + n - 1, how, mb, mb / n)
        if self.anchor is not None:
            logger.warning(
                "block %r is SHARED (anchor=%d): it samples walker %d alone, and all walkers use this "
                "state. Only walker %d is a chain of the joint posterior. The uncertainty of this block is "
                "not in the residuals of the others, and agreement of the walkers does not show that it has "
                "converged. In the store: sub_backend/%s/state_from_walker.",
                self.name, self.anchor, self.anchor, self.anchor, self.branch)
