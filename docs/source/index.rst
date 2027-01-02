.. include:: readme.md
   :parser: myst_parser.sphinx_

.. toctree::
   :maxdepth: 1
   :caption: Get started

   start/install
   start/quickstart
   start/troubleshooting

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   start/tutorials
   latw/00_SetupAndAtlas
   latw/01_GlobalFitQuickstart
   latw/02_StockGlobalFitsInDepth
   latw/03_StockGlobalFitGallery
   latw/04_Foundations
   latw/05_ResponseAndTDI
   latw/06_SourceWaveforms
   latw/07_ErynSmallToLarge
   latw/08_BackendsAndDevWorkflow
   latw/09_ReadAStore
   latw/10_JointEMGW
   latw/11_BlocksAndOneWalker

.. toctree::
   :maxdepth: 1
   :caption: How to

   howto/configure_a_run
   howto/run_on_a_cluster
   howto/read_a_store
   howto/add_a_source
   howto/three_ways_in
   howto/check_your_plugin
   howto/one_walker
   howto/use_an_enchilada_block
   howto/ranks_and_gpus

.. toctree::
   :maxdepth: 1
   :caption: Concepts

   concepts/how_the_global_fit_works
   concepts/memory
   concepts/glossary

.. toctree::
   :maxdepth: 2
   :caption: Reference: library

   user/backends
   user/domains
   user/sensitivity
   user/detector
   user/response
   user/stochastic
   user/datacontainer
   user/diagnostic
   user/likelihoodengines
   user/sources
   user/sampling
   user/jax
   user/utility

.. toctree::
   :maxdepth: 2
   :caption: Reference: global fit

   user/globalfitstock
   user/environment_variables
   user/globalfit
   user/globalfitmoves
   user/plugins
   user/globalfit_internals
   user/globalfitwarmstart
   user/globalfitmonitor
   user/legacy

.. toctree::
   :maxdepth: 1
   :caption: Developer guides

   howto/work_in_a_fork
   devguides/conventions
   devguides/architecture-map
   devguides/codebase-map
   devguides/global-fit-launch
   devguides/stock-stages-and-moves
   devguides/multigpu-cluster-validation

.. toctree::
   :maxdepth: 1
   :caption: About

   about/whats_new
   about/coming_from_1.2
   about/stability
   about/validation
   about/known_issues
   about/todos
