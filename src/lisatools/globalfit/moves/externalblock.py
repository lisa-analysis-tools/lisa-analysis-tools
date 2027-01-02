"""A block of another package as an operator of the global fit: :class:`ExternalBlockOperator`.

A block models one signal, or one part of the noise, with a sampler of its own
(:mod:`lisatools.globalfit.blocks`). It knows one state. The global fit has several walkers, and each
is a complete state of the fit, with its own residual and its own noise. So each walker has a state of
the block of its own. In every iteration, for every walker, the operator

1. makes the template of the parameters that the walker has now, with ``state_from_parameters`` of the
   block, and puts it back into the residual;
2. hands over copies: this residual, the noise, and the state with the present parameters;
3. hands over the random generator of this block and walker;
4. checks what comes back;
5. takes all of it over or nothing: the parameters, the noise, and the generator as the block left it;
6. makes the template of the new parameters in the same way, and subtracts it.

The parameters in the state are the only record of the block. Another operator may change them, together
with the residual, as :func:`~lisatools.globalfit.branch_view` does. The next step starts from there.
The array that a block returned is compared with the one that is subtracted, and not used otherwise.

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
from .globalfitmove import GlobalFitOperator, Operator
from .walkerfanout import WalkerFanoutMixin

logger = logging.getLogger(__name__)

__all__ = ["BlockError", "ExternalBlockOperator"]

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
    operators are set up.
    """

    def __init__(self, grid):
        self.grid, self.parts = grid, {}

    def __call__(self, name, *args, **kwargs):
        return SensitivityMatrix(self.grid, sum(self.parts.values()))


class _Template:
    """The ``signal_gen`` of a block: the signal for the numbers of one row of the store."""

    def __init__(self, operator):
        self.operator = operator

    def __call__(self, *row):
        template = self.operator._rebuild(np.array(row, dtype=float).ravel()).template
        return self.operator._zero() if template is None else template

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


class ExternalBlockOperator(WalkerFanoutMixin, Operator, GlobalFitOperator, ErynMove):
    """Samples one branch with a block that was written for one state.

    Which object samples which walker:

    * ``block`` is a class or a function that makes a block: each walker gets one of its own. A spare
      one tells the names of the parameters and makes templates from the store.
    * ``block`` is an object: each walker gets a copy. The copies are made before its first step.
    * It is an object with the attribute ``stateless = True``. With it the author of the block says
      that ``sample`` and ``initial_sample`` depend on their arguments alone. Then the one object
      serves all walkers in turn. At the start the operator compares two equal calls with another one in
      between, and stops if they differ.
    * It is an object that cannot be copied and does not say so: refused, unless the fit has one
      walker. ``anchor=w`` lets it sample walker ``w`` alone, and the others use the state of this
      walker. This is not a fit with several walkers any more, as far as this block is concerned: its
      uncertainty is not in the residuals of the others, and comparing the walkers does not show
      whether it has converged. The log and the store say so.

    Under several MPI ranks, each rank samples its own walkers.

    Args:
        name: Name of the branch, and of the operator. The names of the ready-made branches are taken.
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
        keep_templates: Keep the last template of each walker, and for a noise block its last matrix.
            They are used again if the parameters are the same to the last bit, which saves one call
            of ``state_from_parameters`` for each step. The log says how much memory it takes. With
            ``False`` nothing is kept.
        every: Run the operator in every ``every``-th iteration of its stage.

    Attributes:
        role: ``"signal"`` or ``"noise"``, when the fit is built.
    """

    adds_branch = True

    def __init__(self, name, block, settings=None, *, data_domain=None, channels=None, parameters=None,
                 priors=None, anchor=None, walkers_per_visit=None, keep_templates=True, every=1):
        if name in STOCK_BRANCHES:
            raise ValueError(f"{name!r} is the name of a ready-made branch. Choose another name.")
        if walkers_per_visit is not None and walkers_per_visit < 1:
            raise ValueError("walkers_per_visit must be at least 1.")
        Operator.__init__(self, name, branch=name, every=every)
        GlobalFitOperator.__init__(self, name=name)
        ErynMove.__init__(self)
        self.given = _Given(block, settings)
        self.data_domain, self.channels = data_domain, channels
        self.parameters, self.priors = parameters, priors
        self.anchor, self.walkers_per_visit = anchor, walkers_per_visit
        self.keep_templates = bool(keep_templates)
        self.role = None
        self._own_branch = None             # whether this operator has added its branch
        self._no_signal = False             # a noise block without a signal: its branch has no signal_gen
        self._columns = self._reference = None
        self._drop_run()

    @property
    def gives_noise(self) -> bool:
        """Whether it is a noise block. Before the fit is built, as far as the class says it."""
        block = self.given.block
        return (self.role or getattr(getattr(block, "func", block), "role", None)) == "noise"

    def _drop_run(self):
        self._containers = self._stopped_in = None
        self._noise_blocks = {}
        self._first = 0                     # global number of the first walker of this process
        self._blocks = []                   # one entry for each walker of this process
        self._kept = {}                     # parameters -> the state that was made from them

    def __getstate__(self):
        state = super().__getstate__()
        state.update(_containers=None, _stopped_in=None, _noise_blocks={}, _blocks=[], _kept={},
                     _reference=None, fanout=None)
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

        self._no_signal = False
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
            first = self._checked(self._reference, method, returned, copy=True)
        except Exception as error:
            raise BlockError(f"Block {self.name!r}: {method}() failed when the fit asked for the names of the "
                             f"parameters. {type(error).__name__}: {error}") from error
        self._columns = Columns(first.parameters)
        self._no_signal = self.role == "noise" and first.template is None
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
            if fit.branches[self.branch].signal_gen is None:
                raise ValueError(f"The branch {self.branch!r} needs a signal_gen, as the fit subtracts the "
                                 "templates at the start. fit.add_block makes the branch with one.")
            return
        from eryn.priors import ProbDistContainer

        from ..hdfbackend import ExternalBlockHDFBackend

        self._check_store(general.main_file_path, names)
        row = self._row(first.parameters)
        fit.add_branch(
            self.branch, ndim=len(names), ntemps=1, operators=[],
            priors=self.priors or ProbDistContainer(dict(zip(names, map(StartValue, row)))),
            injection=None if self.priors is None else row[None],
            signal_gen=None if self._no_signal else _Template(self),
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
                "operators replace the whole noise. Use one or the other (fit.remove_branch).")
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
        """Make the blocks, and give each walker its first state, or go on from the one of the store.

        Raises:
            BlockError: The block stopped with an error, or what it returned is not valid.
        """
        if self._containers is ctx.acs:
            return None         # the operator is in several stages, and it is ready
        several = ctx.layout is not None and not ctx.layout.is_single()
        if several and self.anchor is not None:
            raise ValueError(f"Block {self.name!r}: anchor=... works in one process only.")
        if several and ctx.layout.replica_mode:
            raise NotImplementedError(f"Block {self.name!r} cannot run when several ranks share a walker "
                                      "(ranks_per_block, GF_GPU_ROUTING).")
        state, sub = ctx.state, ctx.state.sub_states.get(self.branch)
        if not isinstance(sub, ExternalBlockState):
            raise TypeError(
                f"The branch {self.branch!r} does not keep the random numbers of its block. Use "
                "fit.add_block, or add_branch(..., sub_state=ExternalBlockState, "
                "sub_backend=ExternalBlockHDFBackend).")
        self._drop_run()
        self.fanout_branches = [self.branch]
        self.install_walker_fanout(ctx.curr)
        self._containers, n = ctx.acs, len(ctx.acs)
        self._first = first = int(ctx.layout.block_of(ctx.rank)[0]) if several else 0
        self._find_noise_blocks(ctx)
        self._blocks, how = self._make_blocks(n)

        seed = None if sub.streams.any(axis=1).all() else self._seed(ctx)
        for w in self._own_walkers():
            self._start(w, state, sub, seed)
        if several:
            here = slice(first, first + n)
            rows = ctx.fanout.allgather_walker_vector(state.branches[self.branch].coords[0, here, 0])
            sub.streams[:] = ctx.fanout.allgather_walker_vector(sub.streams[here])
            self._write(state, sub, slice(None), rows)
        sub.state_from_walker[:] = np.arange(sub.nwalkers) if self.anchor is None else self.anchor
        if self.role == "noise":
            for w in range(n):
                with self._device(w):
                    own = self._state_of(w, self._row_in(state, first + w))
                    self._containers[w].sens_mat = self._whole_noise(w, state, first + w, own)
            self._containers.reset_linear_psd_arr()
        self._forget(state, first)
        if getattr(self.given.block, "stateless", False) and self.given.is_object:
            self._look_for_hidden_state(state)
            self._forget(state, first)
        self._report(how)
        return None

    def _find_noise_blocks(self, ctx):
        """``{name: operator}`` of the noise blocks of this run, one for all blocks; empty without any.

        The operator is ``None`` as long as its walkers have no state.
        """
        if not hasattr(ctx.acs, "noise_blocks"):
            operators = [operator for stage in ctx.recipe.stages for operator in stage.operators]
            ctx.acs.noise_blocks = {operator.branch: None for operator in operators
                                    if isinstance(operator, ExternalBlockOperator) and operator.role == "noise"}
        self._noise_blocks = ctx.acs.noise_blocks
        if self.role == "noise":
            self._noise_blocks[self.branch] = self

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

    def _start(self, w, state, sub, seed):
        """The first call of the block for walker ``w`` of this process.

        The fit has made the residuals with the parameters in ``state``. In a new run those are only
        an example, and the block chooses others. On a restart they stay, and the call gives the block
        the chance to set itself up.
        """
        at = self._first + w
        new_run = not sub.streams[at].any()
        if new_run:
            sub.streams[at] = _words(first_generator(seed, self.branch, at))
        if new_run and self._own_branch:
            self._step(w, "initial_sample", state, sub, self._first)
        else:
            with self._device(w):
                self._call(w, "initial_sample", self._residual_without_block(w, state, at),
                           self._noise_for(w, state, at), sub.streams[at])

    # -- one iteration ----------------------------------------------------------

    def propose_local(self, model, state):
        """One step of the block for each walker of this process.

        Returns:
            tuple: ``(state, accepted)``, the state that it was given and whether a walker moved.

        Raises:
            BlockError: See there. The walkers before this one have made their step, in ``state`` and
                in the residuals. This one and those after it have not.
        """
        if self._stopped_in is not None and self._stopped_in is not state:
            raise BlockError(
                f"An iteration stopped with an error in block {self.name!r}. The residuals are ahead of "
                "the state from which the fit wants to go on now. Call fit.prepare() again. It goes on "
                "from the last stored iteration.")
        self._stopped_in = state            # until this has come to its end
        sub, accepted = state.sub_states[self.branch], np.zeros(np.shape(state.log_like))
        try:
            for w in self._turn(sub):
                before = self._row_in(state, w)
                after = self._step(w, "sample", state, sub, 0)
                who = w if self.anchor is None else slice(None)
                sub.visits[who] += 1
                accepted[0, who] = not np.array_equal(after, before, equal_nan=True)
            self._stopped_in = None
        finally:
            self._forget(state, 0)
            if self.role == "noise":
                self._containers.reset_linear_psd_arr()
            state.log_like[:] = asnumpy(self._containers.likelihood(complex=False))[None, :]
        return state, accepted

    def _own_walkers(self):
        """The walkers that the block samples, in this process."""
        return range(len(self._containers)) if self.anchor is None else [self.anchor]

    def _turn(self, sub):
        """The walkers to sample now."""
        if self.anchor is not None:
            return [self.anchor]
        # those with the fewest steps: this does not depend on where the chains are
        return np.sort(np.argsort(sub.visits, kind="stable")[:self.walkers_per_visit])

    def _step(self, w, method, state, sub, offset):
        """One call of the block for walker ``w``, and what follows from it for the fit.

        Args:
            w: The walker, as this process counts them.
            method: ``"initial_sample"`` or ``"sample"``.
            state: The state. Walker ``w`` is number ``offset + w`` in it.
            sub: The sub-state of the branch.
            offset: See ``state``.

        Returns:
            np.ndarray: The new parameters.
        """
        at = offset + w
        with self._device(w):
            current = self._state_of(w, self._row_in(state, at))
            row, words = self._call(
                w, method, self._residual_without_block(w, state, at), self._noise_for(w, state, at),
                sub.streams[at], *([] if method == "initial_sample" else [current.copy()]))
        changes = []
        for v in [w] if self.anchor is None else range(len(self._containers)):
            with self._device(v):
                new, residual = self._state_of(v, row), self._residual_without_block(v, state, offset + v)
                if new.template is not None:
                    residual.arr[:] -= new.template.arr
                noise = None if new.noise is None else self._whole_noise(v, state, offset + v, new)
                changes.append((v, residual.arr, noise))
        # the block has no part in this any more, so it happens as a whole
        for v, residual, noise in changes:
            self._containers[v].data.arr[:] = residual
            if noise is not None:
                self._containers[v].sens_mat = noise
        self._write(state, sub, at if self.anchor is None else slice(None), row)
        sub.streams[at] = words
        self._forget(state, offset)
        return row

    def _call(self, w, method, residual, noise, words, *current):
        """One call of the block for walker ``w``. Changes nothing of the fit.

        Returns:
            tuple: The parameters that the block returned, and the random generator as it has left it.
        """
        block, rng = self._blocks[w], _generator(words)
        try:
            returned = getattr(block, method)(residual, noise, *current, rng=rng)
            returned = self._checked(block, method, returned)
            row = self._row(returned.parameters)
            if self._differ(returned, self._state_of(w, row)):
                raise ValueError("state_from_parameters() does not give the signal or the noise again "
                                 f"that came with these parameters (to {ROUND_TRIP:g})")
            return row, _words(rng)
        except BlockError:
            raise
        except Exception as error:
            raise self._error(w, method, error) from error

    def _error(self, w, method, error):
        return BlockError(f"Block {self.name!r}, walker {self._first + w}: {method}() failed, and the "
                          f"walker stays as it was. {type(error).__name__}: {error}")

    # -- what belongs to parameters ---------------------------------------------

    def _row_in(self, state, at):
        """The parameters that ``state`` has for its walker ``at``. They are the only record."""
        return state.branches[self.branch].coords[0, at, 0].copy()

    def _state_of(self, w, row):
        """The signal and the noise of the parameters ``row``, on the device of walker ``w``.

        Everything that is subtracted or put back comes from here, and so from the parameters alone.
        What is kept is used again only if the parameters are the same to the last bit.
        """
        key = self._key(w, row)
        if key not in self._kept:
            try:
                self._kept[key] = self._rebuild(row)
            except Exception as error:
                raise self._error(w, "state_from_parameters", error) from error
        return self._kept[key]

    def _key(self, w, row):
        c = self._containers
        return None if c.gpus is None else int(c.gpu_map[w]), row.tobytes()

    def _forget(self, state, offset):
        """Keep what belongs to the parameters in ``state``, to save the next call; or nothing."""
        for operator in {self, *filter(None, self._noise_blocks.values())}:
            walkers = range(len(operator._containers) if operator.keep_templates else 0)
            now = {operator._key(w, operator._row_in(state, offset + w)) for w in walkers}
            operator._kept = {key: kept for key, kept in operator._kept.items() if key in now}

    def _rebuild(self, row):
        """The state with the parameters ``row``, made by ``state_from_parameters``."""
        block, method = self._reference, "state_from_parameters"
        return self._checked(block, method, block.state_from_parameters(
            self._columns.parameters(row), self._zero()), copy=True)

    def _residual_without_block(self, w, state, at):
        """A copy of the residual of walker ``w``, with the template of its parameters put back."""
        residual = new_signal(self._containers[w].data.arr, self._grid)
        template = self._state_of(w, self._row_in(state, at)).template
        if template is not None:
            residual.arr[:] += template.arr
        return residual

    def _noise_for(self, w, state, at):
        """A copy of the noise for walker ``w``: all of it, or for a noise block what the others give."""
        if self.role == "noise":
            others = self._noise_of_others(w, state, at)
            return SensitivityMatrix(self._grid, sum(others)) if others else None
        if self._noise_blocks and not any(self._noise_blocks.values()):
            return None             # there will be noise blocks, and none has a state yet
        return new_matrix(self._containers[w].sens_mat.sens_mat, self._grid)

    def _noise_of_others(self, w, state, at):
        """The matrices of the other noise blocks, from their parameters in ``state``."""
        return [operator._state_of(w, operator._row_in(state, at)).noise.sens_mat
                for operator in self._noise_blocks.values() if operator not in (None, self)]

    def _whole_noise(self, w, state, at, own):
        """The noise of walker ``w``: what the other noise blocks give, and the state ``own`` of this one."""
        return SensitivityMatrix(
            self._grid, sum([*self._noise_of_others(w, state, at), own.noise.sens_mat]))

    # -- small things -----------------------------------------------------------

    def _write(self, state, sub, who, row):
        """Write the parameters of walkers ``who`` into the state and the sub-state."""
        for target in (state.branches[self.branch], sub):
            target.coords[:, who, 0] = row
            target.inds[:, who, 0] = True

    def _device(self, w):
        c = self._containers
        return device_context(c.xp, None if c.gpus is None else c.gpu_map[w])

    def _zero(self):
        shape = (self._nchannels, *self._grid.basis_shape_active)
        return WDMSignal(self._grid.xp.zeros(shape), self._grid)

    def _row(self, parameters):
        return self._columns.row(parameters) if self._columns.names else np.zeros(1)

    def _checked(self, block, method, returned, copy=False):
        state = checked_state(returned, f"{method}()", block.role, self._grid, self._nchannels,
                              self._columns, copy=copy)
        if state.template is not None and self._no_signal:
            raise ValueError(f"{method}() returned a signal, and the first state of this block had none")
        return state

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

    def _look_for_hidden_state(self, state):
        """Two equal calls, with a call for another walker in between, must give the same."""
        last = len(self._containers) - 1

        def step(w, seed):
            at, words = self._first + w, _words(np.random.default_rng(seed))
            with self._device(w):
                given = [(self._residual_without_block(w, state, at), self._noise_for(w, state, at))
                         for _ in range(2)]
                current = self._state_of(w, self._row_in(state, at)).copy()
                return (self._call(w, "initial_sample", *given[0], words)[0],
                        self._call(w, "sample", *given[1], words, current)[0])

        before, _, after = step(0, 1), step(last, 2), step(0, 1)
        for method, a, b in zip(("initial_sample", "sample"), before, after):
            if not np.allclose(a, b, rtol=ROUND_TRIP, atol=0.0, equal_nan=True):
                raise BlockError(
                    f"Block {self.name!r} says that it is stateless, and it is not: two calls of "
                    f"{method}() with the same arguments and the same random numbers gave different "
                    "states, after a call for another walker in between. It remembers something. Take "
                    "stateless away. Then each walker gets a copy of its own.")

    def _report(self, how):
        """Say in the log which object samples which walker, and what it costs."""
        n = len(self._containers)
        mb = sum(a.nbytes for kept in self._kept.values() for a in _arrays(kept)) / 1e6
        memory = (f"Full templates and noise matrices that stay in memory, to save time: {mb:.3g} MB, "
                  f"{mb / n:.3g} MB for each walker (keep_templates=False: none)" if self.keep_templates
                  else "No template stays in memory")
        logger.info("block %r (%s), walkers %d to %d: %s. %s. What the block itself keeps comes on top, for "
                    "each object.", self.name, self.role, self._first, self._first + n - 1, how, memory)
        if self.anchor is not None:
            logger.warning(
                "block %r is SHARED (anchor=%d): it samples walker %d alone, and all walkers use this "
                "state. Only walker %d is a chain of the joint posterior. The uncertainty of this block is "
                "not in the residuals of the others, and agreement of the walkers does not show that it has "
                "converged. In the store: sub_backend/%s/state_from_walker.",
                self.name, self.anchor, self.anchor, self.anchor, self.branch)
