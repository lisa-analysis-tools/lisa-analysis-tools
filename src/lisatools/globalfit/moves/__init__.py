"""Custom ``eryn`` MCMC moves used by the LISA global fit.

A move IS a proposal: every stage of a :class:`~lisatools.globalfit.recipe.Recipe` runs its moves
inside one :class:`~lisatools.globalfit.moves.globalfitmove.GFCombineMove`, once per global-fit
iteration. This package re-exports the classes the recipe builders
(:mod:`lisatools.globalfit.recipe`, :mod:`lisatools.globalfit.stock`) construct:

* recipe layer (:mod:`~lisatools.globalfit.moves.globalfitmove`,
  :mod:`~lisatools.globalfit.moves.functionmove`): ``Move``, ``MoveBuildContext``,
  ``FunctionMove``, the ``GlobalFitMove`` mixin and the per-stage ``GFCombineMove``;
* simple branches (:mod:`~lisatools.globalfit.moves.slicemove`): ``SliceMove``, for a branch that
  was added without a move;
* blocks of other packages (:mod:`~lisatools.globalfit.moves.externalblock`): ``ExternalBlockMove``,
  which ``fit.add_block`` makes;
* GB / VGB (:mod:`~lisatools.globalfit.moves.gbspecialstretch`): ``GBSpecialStretchMove``
  (``in_model*``), ``VGBSpecialStretchMove`` (``vgb_pe``), ``GBSpecialRJPriorMove``
  (``rj_prior_*``, ``rj_warm_*``), ``GBSpecialRJFStatGridMove`` (``rj_fstat_*``),
  ``GBSpecialRJSerialSearchMCMC`` (``rj_fstat_mcmc*``), ``GBSpecialRJRefitMove`` (``rj_refit*``);
* noise (:mod:`~lisatools.globalfit.moves.psdmove`): ``PSDMove`` (``psd_pe`` / ``galfor_pe`` /
  ``sgwb_pe`` and their ``*_search`` twins, one instance per noise branch);
* single sources (:mod:`~lisatools.globalfit.moves.addremovemove` and its subclasses):
  ``ResidualAddOneRemoveOneMove``, ``MBHBatchedLikeMove`` (``mbh_pe``), ``EMRIDirectLikeMove``
  (``emri_pe``), ``SOBBHChunkedLikeMove`` (``sobbh_pe``).

Legacy names kept in the import surface but built by no recipe builder: ``MBHSpecialMove`` and
``TDMBHSpecialMove`` (:mod:`~lisatools.globalfit.moves.mbhspecialmove`; the MBH branch runs
``MBHBatchedLikeMove`` or the base ``ResidualAddOneRemoveOneMove``) and ``MultiGPUPSDMove``
(a deprecated alias of ``PSDMove(acs, priors, dcga=...)``).

The classes and the submodules are imported when they are asked for, so
``from lisatools.globalfit.moves import PSDMove`` loads the noise move and not the others.
"""

import importlib
import pkgutil

#: Public class -> the submodule that defines it.
_DEFINED_IN = {
    "ResidualAddOneRemoveOneMove": "addremovemove",
    "BlockError": "externalblock",
    "EMRIDirectLikeMove": "emridirectmove",
    "ExternalBlockMove": "externalblock",
    "FunctionMove": "functionmove",
    "GBSpecialRJFStatGridMove": "gbspecialstretch",
    "GBSpecialRJPriorMove": "gbspecialstretch",
    "GBSpecialRJRefitMove": "gbspecialstretch",
    "GBSpecialRJSerialSearchMCMC": "gbspecialstretch",
    "GBSpecialStretchMove": "gbspecialstretch",
    "VGBSpecialStretchMove": "gbspecialstretch",
    "GFCombineMove": "globalfitmove",
    "GlobalFitMove": "globalfitmove",
    "Move": "globalfitmove",
    "MoveBuildContext": "globalfitmove",
    "MBHBatchedLikeMove": "mbhbatchedmove",
    "MBHSpecialMove": "mbhspecialmove",
    "TDMBHSpecialMove": "mbhspecialmove",
    "MultiGPUPSDMove": "psdmove",
    "PSDMove": "psdmove",
    "SliceMove": "slicemove",
    "SOBBHChunkedLikeMove": "sobbhspecialmove",
}
_SUBMODULES = frozenset(module.name for module in pkgutil.iter_modules(__path__))

__all__ = sorted(_DEFINED_IN)


def __getattr__(name):
    if name in _DEFINED_IN:
        value = getattr(importlib.import_module(f"{__name__}.{_DEFINED_IN[name]}"), name)
    elif name in _SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *_DEFINED_IN, *_SUBMODULES})
