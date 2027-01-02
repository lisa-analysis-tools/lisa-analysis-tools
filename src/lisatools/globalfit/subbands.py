"""Ready-made functions that pick sources for an operator: :class:`SubBand` and :class:`SubBands`.

They pick the sources in a range of one parameter, for example the lines between 3.00 and 3.01 mHz::

    fit.add_operator(my_function, branch="line", residual=SubBand("line", 3.00, 3.01, parameter=1))

They are small functions of the state like the ones that you write yourself. Everything else, for example that a
source that has left the range is subtracted again, and handed over again at the next call (``stay_open``), is the same
for every such function, see :class:`~lisatools.globalfit.moves.functionmove.FunctionOperator`.
"""

import numpy as np

__all__ = ["SubBand", "SubBands"]


class SubBands:
    """Picks the sources of a branch by one parameter, in neighbouring sub-bands.

    Use it as ``residual=`` of ``fit.add_operator``. It picks every source that is in one of the sub-bands at the
    start of a call. A source that the operator has had once is handed over again at every call, also if
    somebody has moved it out of all sub-bands (``stay_open = True``). Another source out there is not.

    Args:
        branch (str): Name of the branch.
        edges (array_like): The edges, increasing. ``n`` sub-bands have ``n + 1`` edges. A sub-band
            includes its lower edge.
        parameter (int): Index of the parameter, in the basis that the branch samples.

    Raises:
        ValueError: The edges do not increase.

    Example:
        >>> from lisatools.globalfit import SubBands
        >>> SubBands("line", [3.00, 3.01, 3.02], parameter=1)
        SubBands('line', [3.0, 3.01, 3.02], parameter=1)

    Note:
        The sources of all sub-bands are in the residual together, so a likelihood has to contain all of them. An
        operator that goes through the sub-bands one after the other is a class that is added with
        ``residual="full"`` and opens a block for each. The others are subtracted then:

        .. code-block:: python

            BANDS = [SubBand("line", 3.00, 3.01), SubBand("line", 3.01, 3.02)]

            def propose(self, model, state):
                for band in BANDS:
                    with self.own_residual(model, state, band) as own:
                        ...                       # change the sources in own.model.own_sources["line"]
                return state, accepted
    """

    #: Hand over again the sources that the operator has had.
    stay_open = True

    def __init__(self, branch: str, edges, parameter: int = 1):
        self.branch, self.parameter = branch, int(parameter)
        self.edges = np.array(edges, dtype=float)
        if self.edges.ndim != 1 or len(self.edges) < 2 or not np.all(np.diff(self.edges) > 0):
            raise ValueError(f"The edges of sub-bands have to increase: {edges}.")

    def __repr__(self):
        return f"{type(self).__name__}({self.branch!r}, {self.edges.tolist()}, parameter={self.parameter})"

    def __call__(self, state) -> dict:
        """``{branch: boolean array}``: the sources that are in one of the sub-bands."""
        x = state.branches[self.branch].coords[..., self.parameter]
        return {self.branch: (x >= self.edges[0]) & (x < self.edges[-1])}

    def numbers(self, state, own) -> np.ndarray:
        """The number of the sub-band of each of your sources ``[walker, source]``, -1 for the others.

        A source that is outside of all sub-bands belongs to the first or to the last one.

        Args:
            state (GFState): The state.
            own (np.ndarray): Your sources: ``model.own_sources[branch]`` while the operator runs, or
                the attribute ``own_sources[branch]`` of the operator afterwards.
        """
        x = state.branches[self.branch].coords[0, :, :, self.parameter]
        last = len(self.edges) - 2
        return np.where(own, np.clip(np.searchsorted(self.edges, x, side="right") - 1, 0, last), -1)

    def actual_edges(self, state, own) -> np.ndarray:
        """The range of each sub-band that encloses your sources, ``[walker, sub-band, (low, high)]``.

        It is never narrower than the sub-band itself. It is for plots, no rule depends on it. The arguments
        are those of :meth:`numbers`.
        """
        x = state.branches[self.branch].coords[0, :, :, self.parameter]
        out = np.tile(np.stack([self.edges[:-1], self.edges[1:]], axis=-1), (len(x), 1, 1))
        for (w, slot), band in zip(np.argwhere(own), self.numbers(state, own)[own]):
            out[w, band] = min(out[w, band, 0], x[w, slot]), max(out[w, band, 1], x[w, slot])
        return out


class SubBand(SubBands):
    """Picks the sources of a branch whose parameter is between ``low`` and ``high``.

    The same as :class:`SubBands` with one sub-band; see there.

    Args:
        branch (str): Name of the branch.
        low, high (float): The edges. ``low`` is included. They may be infinite.
        parameter (int): Index of the parameter, in the basis that the branch samples.

    Example:
        >>> from lisatools.globalfit import SubBand
        >>> SubBand("line", 3.00, 3.01, parameter=1)
        SubBand('line', 3.0, 3.01, parameter=1)
    """

    def __init__(self, branch: str, low: float, high: float, parameter: int = 1):
        super().__init__(branch, [low, high], parameter)

    def __repr__(self):
        low, high = self.edges.tolist()
        return f"{type(self).__name__}({self.branch!r}, {low}, {high}, parameter={self.parameter})"
