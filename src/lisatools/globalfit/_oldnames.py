"""The names from before 2.0.0b1, when an operator was called a move. They work without a warning."""

import functools

__all__ = ["OldMethodNames", "old_argument"]


def old_argument(new, old):
    """Decorator: the function also takes its argument ``new`` under the keyword ``old``.

    Raises:
        TypeError: From the function, when a call has both.

    Example:
        >>> @old_argument("operators", "moves")
        ... def count(operators=()):
        ...     return len(operators)
        >>> count(moves=["a", "b"])
        2
        >>> count(operators=[], moves=["a"])
        Traceback (most recent call last):
            ...
        TypeError: count: give operators= or moves=, not both (moves is the old name of operators).
    """
    def decorate(function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(f"{function.__qualname__}: give {new}= or {old}=, not both "
                                    f"({old} is the old name of {new}).")
                kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)
        return call
    return decorate


class OldMethodNames:
    """Base class: every method of ``_OLD_NAMES`` (``{new: old}``) has both names.

    A subclass may define a method under either name. Both names then mean the method of the
    subclass, so the package finds it, whichever name the package calls.
    """

    _OLD_NAMES = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for new, old in cls._OLD_NAMES.items():
            if new in vars(cls) and old not in vars(cls):
                setattr(cls, old, vars(cls)[new])
            elif old in vars(cls) and new not in vars(cls):
                setattr(cls, new, vars(cls)[old])
