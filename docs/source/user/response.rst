LISA Response
~~~~~~~~~~~~~~~~~~~~~~~~~~

The response turns a gravitational wave, h\ :sub:`+` and h\ :sub:`x`, into what LISA records: the changes of length of
its six laser links, combined into the three TDI channels X, Y and Z. This is for waveforms that you have as a function
of time. The waveforms in :doc:`sources` do it themselves.

.. code-block:: python

    import numpy as np
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.response.directresponse import ResponseWrapper


    def wave(amplitude, f0, phase, dt):
        """Ten days of a binary that is seen from above: h_plus + i h_cross."""
        t = np.arange(0.0, 10 * 86400.0, dt)
        return amplitude * np.exp(1j * (2 * np.pi * f0 * t + phase))


    orbits = EqualArmlengthOrbits(dt=600.0, linear_interp_setup=False, force_backend="cpu")
    observe = ResponseWrapper(
        wave, Tobs=None, dt=10.0,               # None: as long as the wave is
        index_lambda=3, index_beta=4,           # where the sky angles are in the list of arguments
        remove_sky_coords=True,                 # wave() does not take them
        orbits=orbits, tdi="2nd generation", force_backend="cpu",
    )
    # amplitude, frequency, phase, and then the ecliptic longitude and latitude
    X, Y, Z = observe(1e-21, 3e-3, 0.0, 2.0, 0.5)
    print(len(X))                               # 84400, and the wave has 86400 points

The response needs the wave a little before and after each time. So the result is shorter than the wave: ``t_buffer``,
10,000 seconds, is missing at each end. With ``remove_garbage="zero"`` these points are there and zero.

The sky angles are in the frame of the orbits. ``EqualArmlengthOrbits`` are ecliptic. The global fit runs in ICRS, with
right ascension and declination, and :class:`~lisatools.detector.L1Orbits` loaded with ``frame="icrs"``. The argument
``convert_to_ra_dec=True`` of a call is deprecated. lisatools cannot see whether two angles are in the wrong frame, see
:ref:`which-conventions-are-checked`.

This code was the package ``fastlisaresponse`` before version 2.0. Import it from ``lisatools.response`` now.

Direct Response (``lisatools.response.directresponse``)
========================================================

Fast Response Function
-----------------------

.. autoclass:: lisatools.response.directresponse.pyResponseTDI
    :members:
    :show-inheritance:
    :inherited-members:
    :exclude-members: xp

Response Function Wrapper
--------------------------

.. autoclass:: lisatools.response.directresponse.ResponseWrapper
    :members:
    :show-inheritance:
    :inherited-members:

Coordinate Transforms
----------------------

These use ``astropy``'s ``barycentrictrueecliptic`` frame. The global-fit recipe, the EMRI
catalogue glue and the MBH LISA-frame proposal map use the fixed-obliquity
:func:`lisatools.sources.utils.icrs_to_ecliptic` / :func:`lisatools.sources.utils.ecliptic_to_icrs`
instead (see :doc:`sources`).

.. autofunction:: lisatools.response.directresponse.ecliptic_to_icrs

.. autofunction:: lisatools.response.directresponse.icrs_to_ecliptic

TDI Configuration (``lisatools.response.tdiconfig``)
=====================================================

.. autoclass:: lisatools.response.tdiconfig.TDIConfig
    :members:
    :show-inheritance:
    :inherited-members:

Parallel Module Base (``lisatools.response.parallelbase``)
===========================================================

.. autoclass:: lisatools.response.parallelbase.FastLISAResponseParallelModule
    :members:
    :show-inheritance:

TDI-on-the-Fly (``lisatools.response.tdionfly``)
=================================================

Generic Base Classes
---------------------

.. autoclass:: lisatools.response.tdionfly.TDIonTheFly
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: lisatools.response.tdionfly.TDTDIonTheFly
    :members:
    :show-inheritance:

.. autoclass:: lisatools.response.tdionfly.FDTDIonTheFly
    :members:
    :show-inheritance:

TDI Output Containers
---------------------

.. autoclass:: lisatools.response.tdionfly.TDIOutput
    :members:
    :show-inheritance:

.. autoclass:: lisatools.response.tdionfly.TDTDIOutput
    :members:
    :show-inheritance:

.. autoclass:: lisatools.response.tdionfly.FDTDIOutput
    :members:
    :show-inheritance:

Source-class Subclasses
------------------------

These subclasses route to source-specific backends (``gbgpu.*`` /
``bbhx.*``). The end-user typically instantiates them from the
matching source-class frontend (``GBWDMComputations``,
``SOBBHWDMComputations``, ...) rather than directly.

.. autoclass:: lisatools.response.tdionfly.GBTDIonTheFly
    :members:
    :show-inheritance:

.. autoclass:: lisatools.response.tdionfly.SOBBHTDIonTheFly
    :members:
    :show-inheritance:

.. autoclass:: lisatools.response.tdionfly.GBFDTDIonTheFly
    :members:
    :show-inheritance:

Multi-harmonic Dense TDI (EMRI)
--------------------------------

Runs on the LISA Analysis Tools backend itself (``TDDenseTDIWaveformWrap``); it is the
``EMRI_DIRECT_RESPONSE=dense`` path of :class:`~lisatools.sources.emri.wdm_direct.EMRIDirectWDM`
that both production launchers select.

.. autoclass:: lisatools.response.tdionfly.TDDenseTDIonTheFly
    :members:
    :show-inheritance:
