Global Fit Internals
~~~~~~~~~~~~~~~~~~~~~~~~~~

Run infrastructure below the recipe: the MPI rank layout and walker-block fan-out, the
mid-iteration checkpoint, the residual snapshot for the monitor, the host-memory telemetry,
the galactic-foreground readout and the GB prior components.

Rank layout and communication
++++++++++++++++++++++++++++++

.. automodule:: lisatools.globalfit.communication

.. automodule:: lisatools.globalfit.communication.ranks
    :members:
    :show-inheritance:
    :exclude-members: ranks_on_device

.. automodule:: lisatools.globalfit.communication.fanout
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.communication.walkerslice
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.communication.rowfanout
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.communication.fakecomm
    :members:
    :show-inheritance:

What walkers tell each other
++++++++++++++++++++++++++++

The walkers of a run are not independent: some operators read more than their own walker. This is why two
sets of walkers of one run that agree prove little (:mod:`lisatools.globalfit.compare`), and two runs
with different random seeds do.

The last column is for the day when the walkers of a run are split into separate groups: ``group``
means that a mechanism should then read only its own group, ``all`` that it may read every walker,
because it carries no states. There is no such setting now. Every mechanism reads all walkers, and a
number of groups that can only be 1 would say nothing. The docstring of each owner has the same line,
beginning with "Between walkers".

.. list-table::
   :header-rows: 1
   :widths: 34 28 28 10

   * - Mechanism
     - Owner
     - Carries
     - Scope
   * - Partners of the difference jump
     - ``WalkerDifferenceJumpMove``
     - states
     - group
   * - Widths of the source steps, from the chains
     - ``_eigen_adapt_rung_samples`` in ``addremovemove``
     - states, as widths
     - group
   * - Warm start refitted from this run
     - ``warmstart.self_refit``
     - a fit to the states
     - group
   * - Births from the F-statistic of a live residual
     - ``GBSpecialRJFStatGridMove``
     - the residual of one walker
     - group
   * - Births from the F-statistic of the whole galaxy
     - ``GBSpecialRJFStatGridMove``
     - a grid that is fitted once
     - all
   * - Finished and empty bands, in the search
     - ``_update_search_band_shutoff``, ``_update_band_shutoff``
     - decisions
     - group
   * - Cold state copied to a hot temperature, in the search
     - ``rotate_cold_into_hot``
     - states
     - group
   * - Temperature ladders
     - ``pooled_ladder_step``, ``_vertical_adapt_ladder``
     - counts of swaps
     - all
   * - Ends of stages
     - ``RJRecipeStep``
     - timing
     - all

What a store says about its run
+++++++++++++++++++++++++++++++

.. automodule:: lisatools.globalfit.run_record
    :members:

.. automodule:: lisatools.globalfit.restart
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.store_record
    :members:

The size of a store
+++++++++++++++++++

Nearly all of the store of a large fit is the parameters of ``gb`` at all temperatures. So the store keeps
every 10th row of them and the latest. Small stores keep every row. To keep every row of a large one as well::

    fit.general.hot_rows_every = 1          # or HOT_ROWS_EVERY=1

A store of 2000 rows with 24 temperatures, 4 walkers and 20000 slots then has about 5 GB instead of
26 GB. The cold chain keeps every row, and the latest row is always there at all temperatures, so the
run can be stopped and continued at any time. What a run has not kept cannot be brought back. The number can be changed when a run is continued; the
session record says which one was in force. A version of lisatools from before this option cannot
continue such a store: it stops and says that the last row is incomplete.

.. automodule:: lisatools.globalfit.row_storage
    :members:

How long the parts of a run take
++++++++++++++++++++++++++++++++

One switch times a run, from the stages of its recipe to the response inside a likelihood::

    fit.general.stage_timing = "on"         # or GF_STAGE_TIMING=on

- ``"off"`` is the default.
- ``"on"`` measures the time on the host. It costs a few microseconds per stage. A GPU works while the
  host goes on, so the time of a kernel counts for the stage in which somebody waits for its result.
- ``"exact"`` waits for all GPUs of the process at every stage. Each stage then has the time of its own
  kernels, and the run is slower.

The samples are the same for all three. With the switch on,

- the log has a line ``[GF_TIMING]`` for every move of every iteration;
- each process prints a table when it ends, with every stage below the one that it is part of;
- the store keeps the seconds of each move with the row, about 100 bytes per iteration::

      run = lisatools.open_store(path)
      run.seconds_per_operator().mean()

The log lines ``[GB_TIMING]`` and ``[PSD_TIMING]``, with the parts of a single proposal, are always there;
``"exact"`` makes them exact as well. In your own code, ``with stage("name"):`` from
:mod:`lisatools.utils.stagetimer` adds a stage.

The switch replaces ``GF_MOVE_TIMING=1`` (now ``on``) and ``GF_MOVE_TIMING_SYNC=1``,
``GB_PROP_TIMING_SYNC=1`` and ``MBHTDIONFLY_TIMING=1`` (now ``exact``). The old names still work for now,
but each one now switches everything on.

Residual snapshot
++++++++++++++++++

.. automodule:: lisatools.globalfit.residual_snapshot
    :members:
    :show-inheritance:

Host-memory telemetry
++++++++++++++++++++++

.. automodule:: lisatools.globalfit.memwatch
    :members:
    :show-inheritance:
    :ignore-module-all:

Galactic-foreground readout (``lisatools.globalfit.noise_ratchet``)
+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

The galfor ratchet itself was dropped from production on 2026-10-03 (``GALFOR_RATCHET=0``;
:func:`~lisatools.globalfit.noise_ratchet.ratchet_from_env` then returns ``None``). The module
still provides the foreground-curve readout and the ``STOP_RULES`` table the GB search stages
validate against; the ratchet-only gate and schedule classes are not listed here.

.. automodule:: lisatools.globalfit.noise_ratchet
    :members:
    :show-inheritance:
    :ignore-module-all:
    :exclude-members: RatchetSchedule, NoiseRatchetGate, min_gain_from_env, stop_rule_from_env, min_drop_from_env, drop_band_from_env, galfor_band_drop, nudge_delta_from_env, is_noise_ratchet_gate, reset_maxlogl_search

Priors (``lisatools.globalfit.priors``)
++++++++++++++++++++++++++++++++++++++++

The GB galaxy sky / distance prior (``GB_USE_GALAXY_PRIOR``) and the mojito ``fdot`` helper.
The unused ``priors.gfpriors`` module is listed in :doc:`legacy`.

.. automodule:: lisatools.globalfit.priors.galaxy_sky_dist
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.priors.galaxy_prior_3d
    :members:
    :show-inheritance:
    :exclude-members: build_prior

.. automodule:: lisatools.globalfit.priors.gbpriors
    :members:
    :show-inheritance:
    :exclude-members: GalacticBinaryPrior, f_Hz_to_mHz
