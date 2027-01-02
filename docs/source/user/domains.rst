Domains
~~~~~~~~~~~~~~~~~~~~~~~~~~

A signal knows its own grid: how many points, in time or in frequency, and how far apart. Here the same signal in three
domains:

.. code-block:: python

    import numpy as np
    from lisatools.domains import FDSettings, TDSettings, TDSignal, WDMSettings

    N, DT = 256 * 256, 5.0                      # number of samples, and seconds between them
    t = np.arange(N) * DT
    time = TDSignal(np.sin(2 * np.pi * 3e-3 * t)[None, :], TDSettings(N=N, dt=DT, force_backend="cpu"))

    frequency = time.transform(FDSettings(N=N // 2 + 1, df=1 / (N * DT), force_backend="cpu"))
    wavelets = time.transform(WDMSettings(Nf=256, Nt=256, dt=DT, force_backend="cpu"))

    peak = np.argmax(np.abs(frequency.arr[0]))
    print(f"{1e3 * frequency.settings.f_arr[peak]:.2f} mHz")          # 3.00 mHz
    print(time.arr.shape, frequency.arr.shape, wavelets.arr.shape)    # (1, 65536) (1, 32769) (1, 256, 256)
    print(np.abs(wavelets.transform(time.settings).arr - time.arr).max() < 1e-12)    # True: nothing is lost

The first axis has the channels, here one. For wavelets the next two are frequency and time, ``Nf`` layers of ``Nt``
points, with ``Nf * Nt`` the number of samples. ``force_backend="cpu"`` can be ``"cuda12x"`` for a GPU.

There are four domains:

- time: :class:`~lisatools.domains.TDSettings` and :class:`~lisatools.domains.TDSignal`
- frequency: :class:`~lisatools.domains.FDSettings` and :class:`~lisatools.domains.FDSignal`
- short Fourier transforms: :class:`~lisatools.domains.STFTSettings` and :class:`~lisatools.domains.STFTSignal`
- wavelets (WDM): :class:`~lisatools.domains.WDMSettings` and :class:`~lisatools.domains.WDMSignal`. The long global
  fits use this one

A domain is never given as a string. Functions look at the class of the settings. A global fit takes a settings object,
or a function that makes one when the data are there: ``WDMSettings.make_factory``, and the same for the others.

.. _which-conventions-are-checked:

Which conventions are checked, and which cannot be
--------------------------------------------------

Two signals, or a signal and a noise matrix, can have the same shape and still not belong together. The result is then a
number that looks right. lisatools compares what both of them know, and stops with an error that has both values:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - You combine
     - It has to agree
   * - two signals: ``+``, ``-``, ``add_signal``, ``subtract_signal``, ``inner_product``
     - the domain, the steps, the band, the number of channels, and the start time. In time, and with short Fourier
       transforms, ``add_signal`` and ``subtract_signal`` put the template at its own times. They must be times of the data
   * - a signal and a noise matrix: ``inner_product``, ``AnalysisContainer``
     - the grid, the number of channels, and the start time of wavelets
   * - two noise matrices, or the parts of one
     - the grid, the channels and the generation of TDI
   * - a signal and the grid that it is transformed to
     - the step, the length, and the start time
   * - a response and its orbits
     - the orbits cover the data, and both are on the same backend

**The start time** is ``t0`` of the grid, in seconds. A spectrum has no ``t0``, and keeps the start time of the signal that it
was made from, as ``start_time``. So do wavelets on a grid without ``t0``. The value 0 is the default. It means "counted from
the first sample", and is not compared.

**The channels and the generation of TDI** cannot be seen in an array: three channels are X, Y, Z or A, E, T. The ready-made
noise matrices know theirs. Say what your data are, and noise for something else is an error. All that you make of the signal
keeps it:

.. code-block:: python

    import numpy as np
    from lisatools.analysiscontainer import AnalysisContainer
    from lisatools.domains import FDSettings, TDSettings, TDSignal
    from lisatools.sensitivity import AET2SensitivityMatrix, XYZ2SensitivityMatrix

    N, DT = 4096, 5.0
    data = TDSignal(np.random.default_rng(1).normal(size=(3, N)), TDSettings(N=N, dt=DT, t0=9.7e7, force_backend="cpu"))
    data.tdi_channels = "XYZ"                   # or "AET", "AE"
    data.tdi_generation = 2                     # or 1
    data = data.transform(FDSettings(N=N // 2 + 1, df=1 / (N * DT), min_freq=1e-3, max_freq=2.5e-2, force_backend="cpu"))

    print(data.tdi_channels, data.start_time)   # XYZ 97000000.0
    AnalysisContainer(data, XYZ2SensitivityMatrix(data.settings))
    try:
        AnalysisContainer(data, AET2SensitivityMatrix(data.settings))
    except ValueError as error:
        print(error)                            # Different channels: one has XYZ, the other (AET2SensitivityMatrix) has AET. ...

A :class:`~lisatools.response.directresponse.ResponseWrapper` has the same two names, to copy from: ``tdi_channels`` and
``tdi_generation``. Its default is the first generation, and ``XYZ2SensitivityMatrix`` is for the second.

**No check can see these.** Look at them yourself, above all if an SNR is a little off:

- *The frame of the sky angles.* They must be in the frame of the orbits, ``orbits.frame``: ecliptic longitude and latitude,
  or right ascension and declination. Two angles do not say which they are. The wrong ones give a good signal, from another
  place in the sky.
- *Channels, generation and start time that nobody has said*, as above.
- *The units of a noise curve that you give as an array.* It is a one-sided power spectral density in 1/Hz, of relative frequency,
  and not its square root.
- *The arms.* The curves and matrices for equal arms (``X2TDISens``, ``XYZ2SensitivityMatrix``, ...) have 2.5 million km,
  whatever orbits the response has. ``UnequalArmInstrumentNoise`` takes the light travel times of the links.
- *The default noise* of ``inner_product`` and ``snr`` is ``"LISASens"``, the sky average for the polarizations of a wave. For TDI
  channels give a matrix, ``psd=XYZ2SensitivityMatrix(...)``.

Settings and signals (``lisatools.domains``)
---------------------------------------------

.. automodule:: lisatools.domains
    :members:
    :show-inheritance:
    :ignore-module-all:
    :exclude-members: get_fd_window_for_wdm, wavelet

Per-domain computation groups (``lisatools.domaincomputation``)
----------------------------------------------------------------

Batched ``(d|h)`` / ``(h|h)`` likelihood groups over the C++ domain wraps, one per GPU split of
an :class:`~lisatools.analysiscontainer.AnalysisContainerArray`. The global fit builds them only
on multi-GPU runs whose sensitivity matrix carries orbits, so the stock runs'
:class:`~lisatools.sensitivity.CompositeSensitivityBackend` does not use them. Importing this
module requires ``jax``.

.. automodule:: lisatools.domaincomputation
    :members:
    :show-inheritance:

Coarse WDM noise surrogate (``lisatools.coarsewdm``)
-----------------------------------------------------

A time-coarsened WDM statistic for fast noise-likelihood evaluation. It is off by
default (``COARSE_Q=1``, ``COARSE_GPU_MODE=off``): with ``Q <= 1`` the run never builds
:class:`~lisatools.coarsewdm.CoarseWDMRuntime`.

.. automodule:: lisatools.coarsewdm
    :members:
    :show-inheritance:
