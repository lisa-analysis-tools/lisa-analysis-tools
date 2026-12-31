"""One form for the warning about a name that is going away."""

import warnings

__all__ = ["deprecated"]


def deprecated(name: str, instead: str, removal: str = "2.3", stacklevel: int = 1) -> None:
    """Warn that ``name`` still works, but will be removed.

    A deprecated name keeps working for at least two minor releases (see the page "Stability"
    of the documentation).

    Args:
        name: What is going away, as the user writes it.
        instead: A sentence that says what to use.
        removal: The lisatools release that will not have it any more.
        stacklevel: Whose line the warning names: 1 is the caller of the function or class
            (or the importer of the module) that calls this.

    Example:
        >>> import warnings
        >>> from lisatools.utils.deprecation import deprecated
        >>> def old_sum(x):
        ...     deprecated("old_sum", "Use sum.")
        ...     return sum(x)
        >>> with warnings.catch_warnings(record=True) as caught:
        ...     warnings.simplefilter("always")
        ...     total = old_sum([1, 2])
        >>> str(caught[0].message)
        'old_sum is deprecated and will be removed in lisatools 2.3. Use sum.'
    """
    warnings.warn(f"{name} is deprecated and will be removed in lisatools {removal}. {instead}",
                  DeprecationWarning, stacklevel=stacklevel + 2)
