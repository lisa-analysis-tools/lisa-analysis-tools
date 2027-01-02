"""Erebor stock global-fit family.

This package holds the Erebor recipe's building blocks (per-branch
``*Settings``/``*Setup`` pairs, transform containers, shared infrastructure)
plus the registered stock run variants.

Primary interface::

    from lisatools.globalfit.stock import erebor

    erebor.get_stock_options()          # available variants + descriptions
    fit = erebor.get_stock("gb_no_fg", nwalkers=16)
    fit = erebor.gb_no_fg(nwalkers=16)  # same thing via the module attribute

The two spellings differ in one respect: ``get_stock`` constructs a new
instance from the class (env-backed field defaults are read at that call),
while ``erebor.<name>(**overrides)`` clones the module-level default
instance built at import (its env-resolved values were read at import, and
any session edit made to ``erebor.<name>`` itself is inherited).

An installed package can add a fit of its own to this list, by an entry point of the group
``lisatools.stock`` (:class:`~lisatools.globalfit.stock.base.StockRegistry`). Such a fit is
reached with ``get_stock`` only.

Registered variants (``option_name``; each in ``variants/``): ``blank``
(zero-branch canvas for the simple API), ``gb_no_fg`` (GB-only, fixed PSD),
``vgb`` (verification binaries), ``all_sources`` (THE production variant:
gb + vgb + mbh + emri + sobbh + psd + galfor, optional sgwb),
``full_year_combined``, ``noise_only``, ``noise_sgwb``, ``noise_mojito``,
``noise_galfor_mojito``, and the laptop-smoke twins ``gb_no_fg_lite``,
``vgb_lite``, ``all_sources_lite``, ``full_year_combined_lite``,
``noise_only_lite``, ``noise_sgwb_lite`` (``erebor.<name>(lite=True)`` is
the same preset). The 9mo / 12mo production launchers
(``scripts/fstat_proposal/submit_gf_9mo_v9.sh``,
``scripts/flagship/submit_gf_12mo.sh``) run
``scripts/fstat_proposal/run_combined_staged.py``, which clones
``erebor.all_sources(nwalkers=4)`` and composes its own staged recipe.

Building blocks re-exported here: the general block
(:class:`~.fit.EreborGeneralSettings`, :class:`~.fit.EreborFit`), the branch
blocks (:mod:`.gb`, :mod:`.vgb`, :mod:`.mbh`, :mod:`.emri`, :mod:`.sobbh`,
:mod:`.noise`, :mod:`.stochastic`) and the transform atoms
(:mod:`.transforms`). Everything importable from the old
``stock/erebor.py`` module remains importable from here.

Note:
    ``erebor.vgb`` is the default VGB *fit instance*, not the branch module:
    the attribute is rebound after import. Import the module as
    ``lisatools.globalfit.stock.erebor.vgb`` (``from ...erebor.vgb import
    VGBSettings``) or use the re-exports ``erebor.VGBSettings`` /
    ``erebor.VGBSetup``.

Example:
    .. code-block:: python

        from lisatools.globalfit.stock import erebor

        fit = erebor.all_sources(nwalkers=4)     # production variant (clone)
        fit.general.num_iterations = 50
        fit.emri.ntemps = 12                     # per-branch knob (env EMRI_NTEMPS)
        fit.build()
        fit.run()
"""

from __future__ import annotations

__all__ = [
    "all_sources", "all_sources_lite", "blank", "full_year_combined", "full_year_combined_lite",
    "gb_no_fg", "gb_no_fg_lite", "get_stock", "get_stock_options", "noise_galfor_mojito",
    "noise_mojito", "noise_only", "noise_only_lite", "noise_sgwb", "noise_sgwb_lite", "vgb",
    "vgb_lite",
]

# --- back-compat: the full public surface of the old erebor.py module ------
from ...engine import GeneralSetup, Settings, Setup  # noqa: F401
from ..base import StockRegistry
from .emri import EMRIHDFBackend, EMRISettings, EMRISetup, EMRIState  # noqa: F401
from .gb import GBHDFBackend, GBSettings, GBSetup, GBState  # noqa: F401
from .mbh import MBHHDFBackend, MBHSettings, MBHSetup, MBHState  # noqa: F401
from .noise import (  # noqa: F401
    EqualArmlengthOrbits,
    GalForSettings,
    GalForSetup,
    PSDSettings,
    PSDSetup,
    get_galfor_erebor_settings,
)
from .stochastic import (  # noqa: F401
    SGWBSettings,
    SGWBSetup,
    get_sgwb_erebor_settings,
)
from .sobbh import SOBBHHDFBackend, SOBBHSettings, SOBBHSetup, SOBBHState  # noqa: F401
from .vgb import VGBSettings, VGBSetup, prepare_vgb_branch  # noqa: F401
from . import transforms as _transforms
from .transforms import (  # noqa: F401
    beta_to_cosqS,
    cosqS_to_beta,
    f_ms_to_s,
    f_s_to_ms,
    gpc_to_mpc,
    m1_m2_to_mT_Q,
    m1_m2_to_mT_q,
    make_emri_transform_container,
    make_gb_transform_container,
    make_mbh_transform_container,
    make_sobbh_transform_container,
    mbh_dist_trans,
    mpc_to_gpc,
    mT_Q,
    ten_to_the_x,
)

# --- stock family base + variant registry ----------------------------------
from .fit import EreborFit, EreborGeneralSettings  # noqa: F401

_registry = StockRegistry("erebor")

get_stock = _registry.get
get_stock_options = _registry.options

from .variants.all_sources import AllSourcesGlobalFit  # noqa: E402
from .variants.blank import BlankGlobalFit  # noqa: E402
from .variants.full_year_combined import FullYearCombinedGlobalFit  # noqa: E402
from .variants.gb_no_fg import GBNoForegroundGlobalFit  # noqa: E402
from .variants.lite import (  # noqa: E402
    AllSourcesLiteGlobalFit,
    FullYearCombinedLiteGlobalFit,
    GBNoForegroundLiteGlobalFit,
    NoiseOnlyLiteGlobalFit,
    NoiseSGWBLiteGlobalFit,
    VGBLiteGlobalFit,
)
from .variants.noise import NoiseOnlyGlobalFit, NoiseSGWBGlobalFit  # noqa: E402
from .variants.noise_mojito import (  # noqa: E402
    MojitoNoiseGalForGlobalFit,
    MojitoNoiseGlobalFit,
)
from .variants.vgb import VGBGlobalFit  # noqa: E402

for _cls in (
    BlankGlobalFit,
    GBNoForegroundGlobalFit,
    VGBGlobalFit,
    AllSourcesGlobalFit,
    FullYearCombinedGlobalFit,
    NoiseOnlyGlobalFit,
    NoiseSGWBGlobalFit,
    MojitoNoiseGlobalFit,
    MojitoNoiseGalForGlobalFit,
    GBNoForegroundLiteGlobalFit,
    AllSourcesLiteGlobalFit,
    FullYearCombinedLiteGlobalFit,
    NoiseOnlyLiteGlobalFit,
    NoiseSGWBLiteGlobalFit,
    VGBLiteGlobalFit,
):
    _registry.register(_cls)

#: Names of the stock options of lisatools (mirrors the sensitivity.py idiom). Those of other packages are in
#: :func:`get_stock_options`: they are imported when somebody asks, and not here.
__stock_globalfit_options__ = sorted(_registry._classes)

# Module-level callable default instances: lightweight, so the defaults live
# in memory. ``erebor.gb_no_fg(**overrides)`` CLONES the defaults into a
# fresh fit (the primary pattern); mutating ``erebor.gb_no_fg`` itself
# changes the session-wide default for later clones — deliberate, but shared.
# Every full model has a ``*_lite`` laptop-smoke twin (same machinery, all
# knobs turned down; equivalently ``erebor.<name>(lite=True)``).
blank = BlankGlobalFit()
gb_no_fg = GBNoForegroundGlobalFit()
# NOTE: rebinds the package attribute ``erebor.vgb`` from the branch
# submodule (stock/erebor/vgb.py) to the default fit instance — the module
# stays importable as ``lisatools.globalfit.stock.erebor.vgb`` (sys.modules).
vgb = VGBGlobalFit()
all_sources = AllSourcesGlobalFit()
full_year_combined = FullYearCombinedGlobalFit()
noise_only = NoiseOnlyGlobalFit()
noise_sgwb = NoiseSGWBGlobalFit()
noise_mojito = MojitoNoiseGlobalFit()
noise_galfor_mojito = MojitoNoiseGalForGlobalFit()
gb_no_fg_lite = GBNoForegroundLiteGlobalFit()
vgb_lite = VGBLiteGlobalFit()
all_sources_lite = AllSourcesLiteGlobalFit()
full_year_combined_lite = FullYearCombinedLiteGlobalFit()
noise_only_lite = NoiseOnlyLiteGlobalFit()
noise_sgwb_lite = NoiseSGWBLiteGlobalFit()


def __getattr__(name):
    if name in _transforms._FROM_BBHX:
        return getattr(_transforms, name)
    # Nicer error messages on unknown attributes; the variant module
    # attributes (gb_no_fg, ...) are real module globals set above.
    raise AttributeError(
        f"module {__name__!r} has no attribute {name!r}. "
        f"Stock options: {__stock_globalfit_options__}."
    )
