Analysis Container
~~~~~~~~~~~~~~~~~~~~~~~~~

The central likelihood object (data + sensitivity matrix + optional signal generator), and its
many-walker, multi-GPU array form that every global-fit operator scores against. The data are a
domain signal: :class:`~lisatools.domains.FDSignal`, :class:`~lisatools.domains.WDMSignal`,
:class:`~lisatools.domains.TDSignal` or :class:`~lisatools.domains.STFTSignal` (:doc:`domains`).

.. automodule:: lisatools.analysiscontainer
    :members:
    :show-inheritance:
    :ignore-module-all:

DataResidualArray (deprecated)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The array wrapper from before the domain signals. It will be removed in lisatools 2.3. An
:class:`~lisatools.analysiscontainer.AnalysisContainer` still accepts one until then.

.. autoclass:: lisatools.datacontainer.DataResidualArray
    :members:
    :show-inheritance:
