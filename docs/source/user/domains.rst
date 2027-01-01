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
