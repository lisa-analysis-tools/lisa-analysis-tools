"""Blocks: parts of a model that take their own sampling step, and how a fit talks to them.

A *block* models one part of the data, a signal or the noise. It gets the data minus the signals of
everything else, takes its step with a sampler of its own, and gives back a complete new state. Two
fits run blocks: :class:`~lisatools.globalfit.singlewalker.SingleWalkerTestGlobalFit`, with one
walker, and every ready-made fit, with several walkers, through
:class:`~lisatools.globalfit.moves.externalblock.ExternalBlockOperator` (``fit.add_block``). What both
need is here.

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
Johnson. A block written for it runs here unchanged when that package is installed
(:class:`EnchiladaBlock`). It is recognized by the names of the arguments, and gets the classes of
enchilada, in host memory.
"""

from __future__ import annotations

import dataclasses
import inspect
import typing
from copy import deepcopy

import numpy as np

from ..domains import DomainBase, WDMSignal
from ..sensitivity import SensitivityMatrix, SensitivityMatrixBase
from ..utils.utility import asnumpy

__all__ = ["BlockState", "EnchiladaBlock", "as_block", "checked_state"]

ROLES = ("signal", "noise")
METHODS = ("initial_sample", "sample", "state_from_parameters")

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
            None if self.template is None else new_signal(self.template.arr, self.template.settings),
            None if self.noise is None else new_matrix(self.noise.sens_mat, self.noise.basis_settings),
            deepcopy(self._original))


def new_signal(array, settings) -> WDMSignal:
    """A signal with a copy of ``array``."""
    return WDMSignal(array.copy(), settings)


def new_matrix(array, settings) -> SensitivityMatrix:
    """A noise matrix with a copy of ``array``."""
    return SensitivityMatrix(settings, array.copy())


# ----------------------------------------------------------------------
# Parameters as one row of numbers
# ----------------------------------------------------------------------


class Columns:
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
        """The numbers of ``parameters``, in the order of :attr:`names`."""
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
        """The parameters of a :meth:`row`."""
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


class StartValue:
    """Takes the place of a prior, which stays in the block: starts the branch at one value."""

    def __init__(self, value):
        self.value = value

    def rvs(self, size=1):
        """``value``, ``size`` times."""
        return np.full(size, self.value)

    def logpdf(self, x):
        """Zero: the block knows its prior, and nobody else does."""
        return np.zeros(len(x))


# ----------------------------------------------------------------------
# Taking a block, and what it returns
# ----------------------------------------------------------------------


def as_block(block, *, nchannels, data_domain=None, channels=None, tdi_gen=None):
    """Check that ``block`` is one, and give a block of enchilada the interface of this module.

    Args:
        block: See :mod:`lisatools.globalfit.blocks`.
        nchannels: Number of channels of the data.
        data_domain: Only for a block written for enchilada: the domain of its data, ``"time"``
            (default), ``"frequency"`` or ``"wdm"``.
        channels: Names of the channels, for such a block. Default X, Y, Z for three channels, and
            else A, E.
        tdi_gen: TDI generation of the data, for such a block.

    Raises:
        ValueError: The block has no name, or another role than ``"signal"`` and ``"noise"``.
        TypeError: It lacks a method, or ``data_domain`` is given for a block that is not one of
            enchilada.
    """
    name, role = getattr(block, "name", None), getattr(block, "role", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"A block needs a name, a text; this one has {name!r}.")
    if role not in ROLES:
        raise ValueError(f"The role of block {name!r} must be 'signal' or 'noise'; it is {role!r}.")
    for method in METHODS:
        if not callable(getattr(block, method, None)):
            raise TypeError(f"Block {name!r} has no method {method}().")
    if "conditional_residual" in inspect.signature(block.sample).parameters:
        return EnchiladaBlock(
            block, data_domain, channels or ("XYZ" if nchannels == 3 else "AET"[:nchannels]),
            {1: "1.5"}.get(tdi_gen, "2.0"))
    if data_domain is not None:
        raise TypeError(f"data_domain is for blocks written for enchilada. Block {name!r} gets "
                        "a WDMSignal, which has a method transform().")
    return block


def checked_state(returned, what, role, grid, nchannels, columns=None, *, copy=True) -> BlockState:
    """What a block returned, on the grid of the run.

    Args:
        returned: The return value.
        what: Where it comes from, for the messages.
        role: The role of the block.
        grid: The settings of the data.
        nchannels: Their number of channels.
        columns (Columns, optional): The parameters that the block had before.
        copy: Return an independent copy, which the block cannot change any more.

    Raises:
        TypeError: It is not a state.
        ValueError: It does not fit the role, the grid or the parameters of the block, or has
            numbers that are not finite.
    """
    if not isinstance(returned, BlockState):
        raise TypeError(f"{what} must return a BlockState, not a {type(returned).__name__}.")
    if (returned.noise is None) != (role == "signal"):
        raise ValueError(f"{what} returned {'no' if returned.noise is None else 'a'} noise "
                         f"matrix, but the role of the block is {role!r}.")
    template, noise = returned.template, returned.noise
    shape = (nchannels, *grid.basis_shape_active)
    if template is not None:
        if template.settings != grid:
            template = template.transform(grid)
        if template.arr.shape != shape:
            raise ValueError(f"{what} returned a signal of the shape {template.arr.shape}; "
                             f"the data have {shape}.")
    if noise is not None:
        wanted = (nchannels, *shape)
        if noise.sens_mat.shape != wanted or noise.basis_settings != grid:
            raise ValueError(f"{what} returned a noise matrix of the shape "
                             f"{noise.sens_mat.shape}; the data need {wanted}, on their grid.")
    for part, array in (("signal", None if template is None else template.arr),
                        ("noise matrix", None if noise is None else noise.sens_mat)):
        if array is not None and not bool(grid.xp.isfinite(array).all()):
            raise ValueError(f"{what} returned a {part} with numbers that are not finite.")
    try:
        (columns or Columns(returned.parameters)).row(returned.parameters)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{what}: {exc}.") from None
    state = BlockState(returned.parameters, template, noise, returned._original)
    return state.copy() if copy else state


# ----------------------------------------------------------------------
# Blocks written for enchilada
# ----------------------------------------------------------------------


class EnchiladaBlock:
    """Gives a block written for enchilada the interface of this module.

    The two packages have the same wavelet coefficients, and the covariance of the one is the noise
    matrix of the other: the variance of a coefficient. So this only renames, and it moves data to
    the grid that the block asked for with enchilada's own ``transform``.

    enchilada has no data on a part of the grid. If the fit uses only a band, or leaves out the
    edges in time, the block gets the whole grid. Where the fit has no data, the residual is zero
    and the variance :attr:`OUTSIDE` times the largest one, so that these coefficients say nothing.
    That is right for a signal block that works with wavelets, and for a frequency band also in the
    frequency domain (where a quarter of a layer is lost at either edge). Other blocks are refused.
    """

    #: The variance where the fit has no data, in units of its largest one.
    OUTSIDE = 1e12
    #: Time of the first sample of the data [s]. The fit sets it: its grid starts at zero.
    start_time = 0.0

    def __init__(self, block, data_domain, channels, tdi_generation):
        import enchilada

        self.block, self.name, self.role = block, block.name, block.role
        self.data_domain, self.channels = data_domain or "time", tuple(channels)
        self.tdi_generation = tdi_generation
        self.package = enchilada

    def initial_sample(self, residual, noise, *, rng):
        """The first state of the block."""
        data, covariance = self._inputs(residual, noise)
        return self._state(residual, data, self.block.initial_sample(
            conditional_residual=data, covariance=covariance, rng=rng))

    def sample(self, residual, noise, current, *, rng):
        """The next state of the block."""
        data, covariance = self._inputs(residual, noise)
        return self._state(residual, data, self.block.sample(
            conditional_residual=data, covariance=covariance,
            current_block_state=current._original, rng=rng))

    def state_from_parameters(self, parameters, reference):
        """The state with these parameters."""
        data, _ = self._inputs(reference, None)
        return self._state(reference, data, self.block.state_from_parameters(parameters, data))

    def _inputs(self, signal, noise):
        """A signal and a noise matrix of the fit as ``L1Data`` and ``Covariance``."""
        settings = signal.settings
        if len(self.channels) != len(signal.arr):
            raise ValueError(f"block {self.name!r} was written for enchilada, which needs a name "
                             f"for each of the {len(signal.arr)} channels: channels=(...).")
        values = self._on_whole_grid(asnumpy(signal.arr), settings)
        data = self.package.L1Data(
            dict(zip(self.channels, values)), channel_names=self.channels,
            sample_rate_hz=1.0 / settings.data_dt, start_time_gps=float(self.start_time),
            data_domain="wdm", tdi_generation=self.tdi_generation,
            physical_observable="fractional_frequency")
        if noise is not None:
            matrix = asnumpy(noise.sens_mat)
            matrix = 0.5 * (matrix + matrix.swapaxes(0, 1))     # they want it symmetric to the last bit
            matrix = self._on_whole_grid(matrix, settings, outside=self.OUTSIDE * matrix.max())
            noise = self.package.Covariance(matrix, channel_names=self.channels, grid=data.grid)
            noise = self.package.transform(noise, self.data_domain)
        return self.package.transform(data, self.data_domain), noise

    def _on_whole_grid(self, values, settings, outside=None):
        """``values`` ``(..., layers, times)`` with zeros where the fit has no data.

        With ``outside``, ``values`` is a matrix for each pixel, and that is its diagonal there.
        """
        whole = (settings.Nf, settings.Nt)
        if values.shape[-2:] == whole:
            return values
        all_times = values.shape[-1] == settings.Nt
        if self.role == "noise" or not (
                self.data_domain == "wdm" or self.data_domain == "frequency" and all_times):
            what = "a noise block" if self.role == "noise" else f"data_domain={self.data_domain!r}"
            raise ValueError(
                f"block {self.name!r} was written for enchilada, and {what} needs the whole grid: "
                "the fit must have min_freq=0, max_freq=None and edge_crop_wavelets=0. On a part of "
                "it, a signal block can work with data_domain='wdm', and with 'frequency' if only "
                "the band is cut.")
        out = np.zeros(values.shape[:-2] + whole)
        if outside is not None:
            out[np.arange(len(out)), np.arange(len(out))] = outside
        out[(..., *settings.active_slice)] = values
        return out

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
            template = WDMSignal(xp.asarray(moved[(..., *settings.active_slice)]), settings)
        if noise is not None:
            if not isinstance(noise, self.package.Covariance):
                raise NotImplementedError("noise that correlates neighbouring pixels "
                                          f"({type(noise).__name__}) does not fit a noise matrix")
            noise.check_compatible(data)
            moved = self.package.transform(noise, **to_wdm).blocks
            noise = SensitivityMatrix(settings, xp.asarray(moved))
        return BlockState(returned.parameters, template, noise, returned)
