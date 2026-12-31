"""The text of the galactic-binary moves for the tests that look for words in it.

The code of ``gbspecialstretch`` is spread over the files that the module lists
in ``_PARTS``, and the methods of ``GBSpecialBase`` over their mixin classes.
``inspect.getsource`` of the module or of the class would give the head of it
only: a test for words that must be there fails, and one for words that must
not be there passes without having looked.
"""

import inspect
import types

from lisatools.globalfit.moves import gbspecialstretch


def source_text(what=gbspecialstretch):
    """The whole text behind the module, or behind a move class and its mixins."""
    if isinstance(what, types.ModuleType):
        pieces = what._PARTS
    else:
        pieces = [k for k in what.__mro__ if k is what or k.__name__.endswith("Mixin")]
    return "\n".join(inspect.getsource(p) for p in pieces)
