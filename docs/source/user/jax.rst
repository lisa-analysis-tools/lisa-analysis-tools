JAX Backend
~~~~~~~~~~~~~~~~~~~~~~~~~~

The pure-JAX backend (``lisatools_jax``), and the response and the wavelet-domain likelihood in JAX.
They take the source as an argument, so they work for any waveform that you can write in JAX as an
amplitude and a phase. ``gbgpu`` adds galactic binaries and the backend ``gbgpu_jax``, and ``bbhx``
stellar-mass black hole binaries and ``bbhx_jax``. For their likelihoods with the gradient and the
second derivatives, read the page on JAX in the documentation of ``gbgpu``, which has an example.

The JAX code may be written differently from the C++/CUDA code, but the inner products agree to about
1e-12 of the norms (tested). The 9-month and 12-month runs compute on ``cuda13x``; from this package they
use only :class:`~lisatools.jax.jaxbase.JaxBase`, the mixin of the phentax MBH generator.

Most of these modules import ``jax`` at module level, so this page renders fully only when the
documentation is built in an environment with ``jax`` installed.

Setting JAX up
----------------

``import lisatools`` neither imports JAX nor changes its settings. lisatools turns on 64-bit
numbers when it first uses JAX. If you use JAX yourself in the same program, call
:func:`~lisatools.jax.configure.configure_jax` before your own code; until then JAX works with
32-bit numbers, as it does by default.

.. automodule:: lisatools.jax.configure
    :members:

The package
-------------

.. automodule:: lisatools.jax

Backend and orbits
--------------------

.. automodule:: lisatools.jax.backend
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.orbits
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.l1orbits
    :members: JAXL1Orbits
    :show-inheritance:

.. automodule:: lisatools.jax.jaxbase
    :members:
    :show-inheritance:

Response (``lisatools.jax.response``)
--------------------------------------

.. automodule:: lisatools.jax.response.base
    :members:
    :show-inheritance:
    :exclude-members: n_params, param_names, inc_index

.. automodule:: lisatools.jax.response.projection
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.response.tdi_config
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.response.amp_phase_extract
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.response.tdi_on_the_fly
    :members:
    :show-inheritance:

WDM (``lisatools.jax.wdm``)
-----------------------------

.. automodule:: lisatools.jax.wdm.chunked_het
    :members:
    :show-inheritance:
    :exclude-members: count, index

.. automodule:: lisatools.jax.wdm.computation_group
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.wdm.fast_inner_heterodyne
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.wdm.wdm_settings
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.wdm.wdm_domain
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.wdm.wavelet_lookup
    :members:
    :show-inheritance:

.. automodule:: lisatools.jax.wdm.fast_inner
    :members:
    :show-inheritance:
