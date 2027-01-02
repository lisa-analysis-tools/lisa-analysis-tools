Stock Global Fits
~~~~~~~~~~~~~~~~~~~~~

Run configurations are **installed classes, not settings files**. Pick a stock
fit, turn knobs as plain attributes, build, run::

    from lisatools.globalfit.stock import erebor

    erebor.get_stock_options()             # [(name, description), ...]
    fit = erebor.all_sources(nwalkers=4)   # or erebor.get_stock("all_sources", nwalkers=4)
    fit.general.num_iterations = 50        # plain attribute access on the blocks
    fit.emri.ntemps = 12                   # per-branch field (env EMRI_NTEMPS)
    fit.remove_branch("galfor")            # compose whole branches out (drops galfor_pe too)
    fit.pop_operator("sobbh_pe")           # named operators per recipe stage (here full_pe)
    print(fit.list_operators())
    fit.build()                            # the heavy stage, on command; returns fit
    fit.run()                              # MPI run: launch under mpiexec

``all_sources`` is the production variant: the 9-month and 12-month runs
(``scripts/fstat_proposal/submit_gf_9mo_v9.sh``, ``scripts/flagship/submit_gf_12mo.sh``)
start ``scripts/fstat_proposal/run_combined_staged.py``, which clones
``erebor.all_sources(nwalkers=4)`` and replaces its recipe with the staged search + PE
recipe. ``erebor.<name>(**overrides)`` clones the module-level default instance;
``erebor.get_stock(name, **overrides)`` constructs a fresh one. ``fit.sample()`` is the
single-process generator mode (``for model, state in fit.sample(iterations=3): ...``), and
every full variant except ``noise_mojito`` / ``noise_galfor_mojito`` has a ``*_lite``
laptop-smoke twin (``erebor.gb_no_fg_lite``, ...; ``blank`` is already minimal).

Two rules make this work: nothing heavy happens in ``__init__`` (data loads,
waveform builds and HDF backends are deferred to ``.build()``), and the
pre-build fit must pickle/deepcopy — so runtime-only objects attach after the
deepcopy via ``attach_runtime_objects``.

Environment knobs are named for the field they seed: ``general.data_mode`` →
``DATA_MODE``, ``general.num_iterations`` → ``NUM_ITERATIONS``; per-branch
blocks prefix the branch (``gb.min_freq`` → ``GB_MIN_FREQ``). Resolution order
is *explicit kwarg > env var > lite preset > hard default*. Renames go through
``ENV_ALIASES`` (honored with a ``DeprecationWarning``), so that an old runbook
keeps its meaning. The name, the default and a sentence for every variable are in
one place, :mod:`lisatools.utils.env_register`; the page
:doc:`environment_variables` is made from it. A variable that looks like one of
them and is not there gives a warning when the first fit is made.

Arm lengths in the noise model
++++++++++++++++++++++++++++++++

The instrument noise is modelled with the real length of each arm (``general.unequal_arm``,
on by default). The light travel times come from the NOISE file of the mojito data. Data
without such a table, synthetic data for example, take them from the orbits of the run, and
synthetic noise is drawn with the same ones. Set other orbits before the build::

    from lisatools.detector import ESAOrbits

    fit = erebor.noise_only_lite(data_mode="synthetic")
    fit.general.orbits = ESAOrbits()       # on a GPU also fit.general.gpu_orbits
    fit.build()

Without this line synthetic runs use equal-arm orbits, and the result is the equal-arm noise
model. ``fit.general.unequal_arm = False`` (``UNEQUAL_ARM=0``) switches it off.

How often a run saves
+++++++++++++++++++++++

A run stores one row after every iteration, and an iteration runs every operator of the
stage once. A run that is stopped continues from its last stored row, so you lose at most
one iteration. If that is too much, make the iterations shorter:

* **One row per search leg.** A ``gb_search`` stage can store a row each time an
  ``in_model*`` operator ends, and not only after the whole cycle::

      Stage("gb_search_1", kind="gb_search", operators=[...],
            combine_kwargs=dict(leg_ends="auto"), step_kwargs=dict(legs=True))

  A stopped run continues with the operator after the last stored leg. The driver of the
  9- and 24-month runs switches this on with ``GB_SEARCH_LEGS=1``. See
  :mod:`lisatools.globalfit.legs`.
* **Less work per visit.** Lower ``num_prop_repeats`` of the slow branches
  (``fit.emri.num_prop_repeats = 5``, or ``EMRI_NUM_PROP_REPEATS=5``), or
  ``fit.gb.num_repeat_proposals`` for the galactic binaries.
* **Slow operators less often.** ``Operator("mbh_pe", branch="mbh", every=5)`` in the ``operators``
  of a :class:`~lisatools.globalfit.recipe.Stage` runs one on every fifth iteration.
* **Stages with fewer operators**, one after the other, in place of one stage with all of them.

Each row costs disk space and a write. Two settings do not help here: ``thin_by`` of a stage
stores *fewer* rows, and ``general.backup_iter`` sets how often the backup copy of the store
is renewed. The copy is only read when the store itself was damaged by a stop during a write.

The mid-iteration checkpoint of earlier development versions (``MIDIT_CHECKPOINT``) was
removed. A file ``*_midit_checkpoint.pkl`` next to a store is ignored and can be deleted.

The building blocks
+++++++++++++++++++++++

.. automodule:: lisatools.globalfit.stock.base
    :members:
    :show-inheritance:
    :ignore-module-all:
    :exclude-members: add_move, pop_move, list_moves, set_move_debug

The erebor family
+++++++++++++++++++++++

.. automodule:: lisatools.globalfit.stock.erebor

.. automodule:: lisatools.globalfit.stock.erebor.fit
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.common
    :members:
    :show-inheritance:

Per-branch settings
+++++++++++++++++++++++

Each source class owns its parameter basis and its own knob block.

**Where the verification binaries come from.** The ``vgb`` branch fits binaries that are known from
telescopes. Without the mojito data, it uses the 40 binaries of
`Kupfer et al. (2024) <https://doi.org/10.3847/1538-4357/ad2068>`_, in a table that comes with
lisatools (``globalfit/stock/erebor/verification_binaries.csv``). Its header says what is measured and
what is assumed. If the folder ``general.mojito_data_path`` holds the table of the mojito data, that one is
used. ``fit.vgb.table = "public"`` (``VGB_TABLE=public``) always takes the public one. Please cite the
paper if you use it.

A store keeps its table: a run cannot be continued with the other one.

The fit keeps the frequency and the position of these binaries at the values of the table. For data that
are not made from the same table, this has two consequences. A binary whose published period is not
precise enough is missed; the log names them. And the fit starts at an assumed polarization and phase, so
give the starting points a wide scatter, for example ``VGB_START_FACTOR=0.3``.

.. automodule:: lisatools.globalfit.stock.erebor.gb
    :members:
    :show-inheritance:
    :exclude-members: get_n_based_band_edges

.. automodule:: lisatools.globalfit.stock.erebor.vgb
    :members:
    :show-inheritance:
    :exclude-members: vgb_preset_band_edges

.. automodule:: lisatools.globalfit.stock.erebor.mbh
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.emri
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.sobbh
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.noise
    :members:
    :show-inheritance:
    :exclude-members: get_galfor_erebor_settings

.. automodule:: lisatools.globalfit.stock.erebor.stochastic
    :members:
    :show-inheritance:
    :exclude-members: get_sgwb_erebor_settings

Transforms, wrappers and runtime glue
++++++++++++++++++++++++++++++++++++++++

.. automodule:: lisatools.globalfit.stock.erebor.transforms
    :members:
    :show-inheritance:
    :exclude-members: mbh_dist_trans, m1_m2_to_mT_q

.. automodule:: lisatools.globalfit.stock.erebor.wrappers
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.source_runtime
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.injections
    :members:
    :show-inheritance:
    :exclude-members: emri_full_to_sampling, sobbh_full_to_sampling, SyntheticEMRIProcessingStep, SyntheticSOBBHProcessingStep, mbh_phentax_injection_full_basis, AnnualModulatedGalacticForeground

The variants
+++++++++++++++++++++++

A variant's data pipeline swaps with one knob (``general.data_mode``: ``"mojito"`` by
default, ``"synthetic"`` for in-process streams, and the legacy ``"sangria"`` on
``all_sources`` only; ``blank`` supports ``"synthetic"`` only; ``noise_mojito`` /
``noise_galfor_mojito`` support ``"mojito"`` only and read it from the legacy env name
``DATA_PROCESSOR``).
``all_sources`` is the production variant; ``full_year_combined`` is a separate,
non-production variant. The six ``*_lite``
laptop-smoke twins live in :mod:`~lisatools.globalfit.stock.erebor.variants.lite`
(``noise_mojito``, ``noise_galfor_mojito`` and ``blank`` have none).

.. automodule:: lisatools.globalfit.stock.erebor.variants.all_sources
    :members:
    :show-inheritance:
    :exclude-members: active_source

.. automodule:: lisatools.globalfit.stock.erebor.variants.gb_no_fg
    :members:
    :show-inheritance:
    :exclude-members: t0, oversample

.. automodule:: lisatools.globalfit.stock.erebor.variants.vgb
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.variants.noise
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.variants.noise_mojito
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.variants.full_year_combined
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.variants.blank
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.stock.erebor.variants.lite
    :members:
    :show-inheritance:

The staged run
+++++++++++++++++++++++

The fit of the long runs, ``all_sources`` with a recipe of several stages. The command
``lisatools_globalfit`` shows and runs it.

.. automodule:: lisatools.globalfit.staged
    :members:

.. automodule:: lisatools.globalfit.staged.command
    :members: command

.. automodule:: lisatools.globalfit.staged.moves
    :members:
    :show-inheritance:

One walker, for tests
+++++++++++++++++++++

Your own blocks, sampled in turn. The page :doc:`../howto/one_walker` shows how it is used.

.. automodule:: lisatools.globalfit.singlewalker
    :members:
    :show-inheritance:
