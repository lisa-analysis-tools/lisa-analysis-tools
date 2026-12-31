"""What the long runs do not use: a reader of the galactic-binary moves can skip it.

* ``caps.py``: an upper limit on the number of binaries in a piece of frequency, raised step
  by step during a search.
* ``replace.py``: a step that takes one binary out and puts another one in, and the restart of
  the hottest temperature from the cold chain.
* ``search_moves.py``: a serial search on the F-statistic, a refit of the binaries found so
  far, and a search of the residual next to the sampling.

The files are loaded all the same, because ``GBSpecialBase`` inherits from the mixin classes
in them. The code outside asks them in a few places whether they are turned on
(``_survivor_pool_mask``, ``_temper_cap_gate_on``, ``_cap_drift_gate_setup``,
``_check_rank_cap_table``, ``_reseed_host_armed``, ``_replace_passes``,
``_replace_pass_container``, ``_replace_census_report``). Without a setting for them these
functions return at once.
"""
