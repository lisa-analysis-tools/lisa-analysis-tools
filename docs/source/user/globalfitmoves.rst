Global Fit Operators
~~~~~~~~~~~~~~~~~~~~

A fit has a state, a store, an engine and a pool of operators. An operator is **any object with**
``propose(model, state) -> (new_state, accepted)``. It receives the model
(whose ``analysis_container_arr`` holds the per-walker residuals) and the
sampler state, may edit the residuals or state in place so the next operator sees
the update, and returns the (possibly changed) state plus an ``accepted``
mask. It need not be an MCMC proposal at all — a diagnostics dumper, a residual
surgeon, or a bridge to an external code are all legal operators. A *move* is one proposal
of a sampler inside an operator, such as the ``StretchMove`` of ``eryn``.

Operators were called moves before version 2.0.0b1. The old names of the base classes still
work, and the classes of the stock operators (``PSDMove``, ``GBSpecialStretchMove``, ...) and
the modules keep the word in their names for now.

.. automodule:: lisatools.globalfit.moves

Base and combination
+++++++++++++++++++++++

.. automodule:: lisatools.globalfit.moves.globalfitmove
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.functionmove
    :members:
    :show-inheritance:

Your own sampler for a source
++++++++++++++++++++++++++++++++++++

An operator gets the data minus the templates of all sources. ``branch_view`` puts one source back, or one branch, and
writes the new parameters together with the residual. ``SliceMove`` is built on it and samples a branch that was added
without an operator. For a step that changes several sources together, ``residual=`` of ``fit.add_operator`` has
them put back for the whole call (:class:`~lisatools.globalfit.branchview.OwnResidual`).
The page :doc:`../howto/three_ways_in` shows how to use them.

.. automodule:: lisatools.globalfit.branchview
    :members:

.. automodule:: lisatools.globalfit.subbands
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.slicemove
    :members:
    :show-inheritance:

Blocks of other packages
++++++++++++++++++++++++

A block has a sampler of its own and knows one state. ``fit.add_block`` gives each walker one of its own.
The page :doc:`../howto/use_an_enchilada_block` shows how.

.. automodule:: lisatools.globalfit.moves.externalblock
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.blocks
    :members:

Add / remove — the single-source PE choreography
++++++++++++++++++++++++++++++++++++++++++++++++++++

Expose the source in the residual → sample it → fold it back. Shared by MBH,
EMRI and SOBBH. This is a **fixed-leaf** operator: every visited leaf must be alive
on every walker and rung (asserted), and each leaf runs on its own ladder, the
``betas_all[leaf]`` row of the branch's sub-state. The production operators are the
fast-likelihood subclasses ``MBHBatchedLikeMove`` (``mbh_pe``),
``EMRIDirectLikeMove`` (``emri_pe``) and ``SOBBHChunkedLikeMove``
(``sobbh_pe``).

.. automodule:: lisatools.globalfit.moves.addremovemove
    :members:
    :show-inheritance:
    :exclude-members: get_waveform_here, replace_residuals, MultiGPUResidualAddRemoveMove

.. automodule:: lisatools.globalfit.moves.mbhbatchedmove
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.emridirectmove
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.sobbhspecialmove
    :members:
    :show-inheritance:

Eigen proposal tables
++++++++++++++++++++++

The per-leaf eigen tables of the add/remove and noise PE operators, and their sidecar persistence
(``<store>_eigen_tables.pkl``).

.. automodule:: lisatools.globalfit.moves.eigen_refresh
    :members:
    :show-inheritance:
    :exclude-members: transform_information, eigen_table_from_waveform

.. automodule:: lisatools.globalfit.moves.eigen_table_persist
    :members:
    :show-inheritance:

Galactic binaries
+++++++++++++++++++++++

.. automodule:: lisatools.globalfit.moves.gb

.. automodule:: lisatools.globalfit.moves.gb.move
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.propose
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.passes
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.fstat_move
    :members:
    :show-inheritance:
    :exclude-members: fstat_fit_walkers

.. automodule:: lisatools.globalfit.moves.gb.births
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.fstat_births
    :members:
    :show-inheritance:
    :exclude-members: fstat_fit_plan, fstat_plan_is_collective

.. automodule:: lisatools.globalfit.moves.gb.in_model
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.steps
    :members:
    :show-inheritance:
    :exclude-members: gb_fiber_tangent, gb_lnfdot_gradient, gb_shear_ridge_axis, gb_ridge_axis, eigen_axis_set, find_friends

.. automodule:: lisatools.globalfit.moves.gb.chol_cache
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.tempering
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.search_control
    :members:
    :show-inheritance:
    :exclude-members: apply_shutoff_floor, observe

.. automodule:: lisatools.globalfit.moves.gb.bands
    :members:
    :show-inheritance:
    :ignore-module-all:
    :exclude-members: get_swap_ll, get_ll_grad, hessian, get_add_ll_exact, get_removal_ll, remove_sources_from_template_buffer, adjust_sources_in_band_buffer, unique_N, build_friend_index, build_friend_table, index_friends, draw_friends

.. automodule:: lisatools.globalfit.moves.gb.workspace
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.ranks
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.common
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.timing
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.diagnostics
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.optional

.. automodule:: lisatools.globalfit.moves.gb.optional.caps
    :members:
    :show-inheritance:
    :exclude-members: cap_diag_birth_violations

.. automodule:: lisatools.globalfit.moves.gb.optional.replace
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb.optional.search_moves
    :members:
    :show-inheritance:
    :exclude-members: get_param_limits

.. automodule:: lisatools.globalfit.moves.gbspecialstretch

Helpers for every move
+++++++++++++++++++++++

.. automodule:: lisatools.globalfit.moves.common

Noise / PSD
+++++++++++++++++++++++

.. automodule:: lisatools.globalfit.moves.psdmove
    :members:
    :show-inheritance:
    :exclude-members: forced_noise_step, clip_shift_to_prior, MultiGPUPSDMove

Walker-block fan-out
+++++++++++++++++++++++

The whole-``propose`` fan-out over the compute ranks' walker blocks, mixed into the add/remove
and PSD operators (see :doc:`globalfit_internals` for the rank layout).

.. automodule:: lisatools.globalfit.moves.walkerfanout
    :members:
    :show-inheritance:

Legacy operators (not used by the stock fits)
++++++++++++++++++++++++++++++++++++++++++++++

No recipe builder constructs these. :mod:`~lisatools.globalfit.moves.mbhspecialmove` holds the
pre-batched MBH operators (the MBH branch runs ``MBHBatchedLikeMove`` or the base
``ResidualAddOneRemoveOneMove``), :mod:`~lisatools.globalfit.moves.multigpumove` a DCGA holder
that nothing subclasses, and :mod:`~lisatools.globalfit.moves.gb_likelihood` a deprecation
shim that re-exports ``gbgpu.gb_likelihood`` (importing it warns).

.. automodule:: lisatools.globalfit.moves.mbhspecialmove
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.multigpumove
    :members:
    :show-inheritance:

.. automodule:: lisatools.globalfit.moves.gb_likelihood
