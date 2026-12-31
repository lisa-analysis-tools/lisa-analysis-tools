"""The moves of the galactic binaries, and of the verification binaries.

One update of these moves changes the binaries of every walker at every temperature.
Binaries that lie far enough apart in frequency do not feel each other. So the frequency
axis is cut into bands, and bands with enough others between them are worked on at the
same time.

What happens in one update, in this order, and where to read it:

1. ``propose.py``: ``GBSpecialBase.propose`` starts the update. With several processes,
   ``_propose_orchestrated`` sends each of them its walkers and puts the answers
   together (``ranks.py`` has the commands and what a process does with them). With one
   process, ``_propose_legacy`` does the same work directly.
2. ``setup`` gets the candidates for new binaries ready. ``fstat_move.py`` fits a grid to
   the peaks of the F-statistic of the residual, now and then; ``fstat_births.py`` has what
   that fit needs, also over several processes. Other candidates come from the prior or
   from an earlier run.
3. ``bands.py``: ``BandSorter`` lists all binaries by band, walker and temperature.
4. ``passes.py``: ``run_proposal`` goes through the groups of bands that can be worked on
   together. For each group the binaries of the cold chain go back into the residual, and
   ``_run_band_unit`` loads the bands into the buffers of the GPU (``workspace.py``, and
   ``SubBandBuffer`` in ``bands.py``, which also computes the likelihoods).
5. ``births.py``: ``_run_rj_step`` offers a birth or a death in every band at once; this is
   repeated until every place for a binary has had its turn.
6. ``in_model.py``: ``_run_in_model_repeats`` moves the binaries that are there, many times.
   ``steps.py`` draws the steps, with widths from the information matrix; ``chol_cache.py``
   keeps those widths from one update to the next.
7. ``tempering.py``: between the repeats, neighbouring temperatures of a band exchange their
   binaries (``_vertical_swap_sweep``).
8. At the end of a group, the binaries of the cold chain are taken out of the residual again,
   with their new parameters. After the last group come the swaps between different walkers
   (``run_tempering``), if they are turned on, and the sampler state gets the new binaries
   and log-likelihoods.
9. ``search_control.py``: in a search, a band that has stopped improving is finished, and the
   next updates leave it out.

``common.py`` and ``timing.py`` hold what all of them use. ``diagnostics.py`` has checks and
traces that a setting turns on. What the long runs do not use is in ``optional/``.

The classes for a run: ``GBSpecialStretchMove`` (no births), ``VGBSpecialStretchMove``
(verification binaries) and ``GBSpecialRJPriorMove`` (births from the prior or from an
earlier run) in ``move.py``, ``GBSpecialRJFStatGridMove`` (births at peaks of the
F-statistic) in ``fstat_move.py``. All inherit ``GBSpecialBase``. Its methods are spread
over these files as mixin classes, so ``self.something`` can be in any of them; no name is
used twice.

The former module :mod:`lisatools.globalfit.moves.gbspecialstretch` still has every name.
"""
