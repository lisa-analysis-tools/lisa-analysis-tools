"""
Global fit interface with external search results.
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from abc import ABC, abstractmethod
import logging
from eryn.prior import ProbDistContainer
from eryn.utils.transform import TransformContainer
import numpy as np
import typing

# Type-only imports: ``run`` imports ``recipe`` and pulls in MPI, so importing it at module scope would create an
# import cycle and make this module unimportable without MPI. ``from __future__ import annotations`` keeps these
# names out of the runtime.
if typing.TYPE_CHECKING:
    from .state import GFState
    from .run import CurrentInfoGlobalFit

logger = logging.getLogger(__name__)

GMM_KWARGS = dict(weight_concentration_prior_type='dirichlet_process', covariance_type='full', n_init=5, warm_start=True, init_params='k-means++', reg_covar=1e-10)
GMM_MAX_SAMPLES = 5000
HDF5_EXTENSIONS = ("h5", "hdf5")  # the galaxy search writes gb_candidates.hdf5
SAMPLE_FILE_EXTENSIONS = ("npy", *HDF5_EXTENSIONS)  # the files of a folder that read_samples_from_file reads
# write_seed_samples: the largest error of file -> sampling basis that passes without a warning, in units of the
# spread of the written samples
ROUND_TRIP_TOLERANCE = 1e-2

def pad_ladder(betas: typing.Optional[np.ndarray | list[float]], ntemps: int) -> np.ndarray:
    """A branch's (subset) ladder padded with its last rung to ``ntemps``; ``None`` -> no scaling (all ones).

    The state keeps every temperature, so a branch tempered over fewer rungs repeats its coldest-to-hottest
    ladder's last rung (see :meth:`BaseSearchInterface.populate_state`).
    """
    if betas is None:
        return np.ones(ntemps)
    betas = np.asarray(betas, dtype=float)
    if len(betas) > ntemps:
        raise ValueError(f"the branch ladder has {len(betas)} rungs, more than the sampler's {ntemps}.")
    return np.concatenate([betas, np.full(ntemps - len(betas), betas[-1])])


def resample_outside_prior(points: np.ndarray,
                           redraw: typing.Callable[[np.ndarray], np.ndarray],
                           prior,
                           parameters_searched: np.ndarray,
                           max_resample_tries: int,
                           describe: typing.Optional[typing.Callable[[np.ndarray], str]] = None) -> int:
    """Redraw, in place, the rows of ``points`` that fall outside the support of ``prior``.

    Parameters
    ----------
    points : np.ndarray
        Shape (num_points, num_dim), full points in the sampling basis; modified in place.
    redraw : callable
        ``redraw(bad)`` takes the boolean mask of the rows outside the prior and returns their new values in the
        searched parameters, shape (bad.sum(), len(parameters_searched)).
    prior
        Anything with a ``logpdf`` over full points (a ``ProbDistContainer``): ``-inf`` / NaN marks outside.
    parameters_searched : np.ndarray
        Indices of the parameters ``redraw`` returns; the others keep their values.
    max_resample_tries : int
        Resample passes allowed before giving up.
    describe : callable, optional
        ``describe(bad)`` returns context (which leaf, temperature, center, ...) for the error message.

    Returns
    -------
    int
        Number of resample passes needed (0 if every point was already inside).

    Raises
    ------
    RuntimeError
        If points are still outside the prior after ``max_resample_tries`` passes.
    """
    bad = ~np.isfinite(prior.logpdf(points))
    tries = 0
    while bad.any():
        if tries >= max_resample_tries:
            context = f"{describe(bad)}: " if describe is not None else ""
            raise RuntimeError(
                f"{context}{int(bad.sum())}/{len(points)} walkers still outside prior support "
                f"after {max_resample_tries} resample passes. "
                f"Last resampled points (showing up to 10): {points[bad][:10].tolist()}"
            )
        points[np.ix_(bad, parameters_searched)] = redraw(bad)
        bad = ~np.isfinite(prior.logpdf(points))
        tries += 1
    return tries


def seed_from_search_interfaces(curr: CurrentInfoGlobalFit, state: GFState, interfaces: dict,
                                priors: dict, ntemps: int) -> None:
    """Fill a fresh state through the branches' search interfaces (coords and on-indices).

    Every index of ``state`` must be off; branches without an interface stay off. Each interface gets its
    branch's ladder (``source_info[name].betas``) padded to ``ntemps``.
    """
    for name, interface in interfaces.items():
        betas = pad_ladder(getattr(curr.source_info[name], "betas", None), ntemps)
        interface.populate_state(curr, state, betas, priors=priors)
        logger.info(
            f"Seeded {name} from its {interface.search_type} search interface: "
            f"{int(state.branches_inds[name][0, 0].sum())} leaves on"
        )


class BaseSearchInterface(ABC):
    """
    Base class for search interfaces.

    The ``point_estimate`` and ``catalog`` searches scatter the walkers around one point per source (several with
    ``multimodal``, a ``point_estimate`` search: one per mode of the source's posterior, with equal shares of the
    walkers) with a
    covariance given by ``spread``: numbers (a covariance for all sources or one per source, divided by beta per
    temperature), or the string ``"info_matrix"``. With the string, the covariance of a source is the inverse of its information
    matrix at the starting point plus the prior precision, one matrix per temperature from ``beta`` times the
    information matrix (:meth:`info_matrix_covariances`), so that no temperature is wider than the prior. This needs,
    on the branch's settings (``curr.source_info[branch_name]``), a ``signal_gen`` (the waveform of the sampling
    parameters) and an ``info_matrix_gen`` (:class:`~lisatools.globalfit.infomatrix.InfoMatrixGenerator`), and a
    search over every parameter of the sampling basis. The noise is the fixed one of the run
    (``general_info.fixed_psd_kwargs``, which must be set, also in a run that samples the noise). The cost is the estimation of the
    derivative steps, once per source: of order 44 waveforms per parameter.
    """

    # The value of ``spread`` that asks for the information-matrix covariance, and the search types that take it
    INFO_MATRIX_SPREAD = "info_matrix"
    INFO_MATRIX_SEARCH_TYPES = ("point_estimate", "catalog")

    def __init__(self,
                 search_type: str,
                 transform: typing.Optional[TransformContainer] = None,
                 parameters_searched: typing.Optional[list[str]] = None,
                 search_path: typing.Optional[str] = None,
                 spread: typing.Optional[float | np.ndarray | str] = None,
                 multimodal: bool = False,
                 is_eryn_backend: bool = False,
                 periodic: typing.Optional[dict[str, dict[str, float]]] = None,
                 max_resample_tries: int = 50,
                 fallback_spread: typing.Optional[float | np.ndarray] = None,
                 leaf_priors: typing.Optional[list] = None):
        """
        Parameters
        ----------
        search_type : str
            Type of search to perform. Must be one of ``["prior", "distribution", "samples", "point_estimate", "catalog"]``.
        transform : TransformContainer, optional
            TransformContainer for the source type, used to transform between physical and sampling bases.
        parameters_searched : list[str], optional
            List of parameter names in the sampling basis that are being searched. If None, all parameters in the sampling basis are searched.
        search_path : str, optional
            Path to the file or directory containing the search results. Required for ``search_type`` in ``["distribution", "samples", "point_estimate"]``.
            For ``catalog``, an optional HDF5 file whose root holds one dataset per catalogue column, read in place of the loaded catalogue.
        spread : float or np.ndarray or str, optional
            Spread to use for scattering walkers around the starting points. Can be a scalar, 1-D array (diagonal covariance), 2-D array (full covariance), or 3-D array (one covariance per leaf). Required for ``search_type`` in ``["point_estimate", "catalog"]``.
            The string ``"info_matrix"`` (those two search types only) takes the information-matrix covariance at each
            source's starting point, regularised by the prior, one matrix per temperature. It needs ``signal_gen``
            and ``info_matrix_gen`` on the branch's settings and every sampling parameter searched
            (``parameters_searched`` left out, or the whole sampling basis in its order); the noise is
            ``general_info.fixed_psd_kwargs``. Cost: the derivative steps are estimated once per source, of order
            44 waveforms per parameter. No other string is accepted.
        multimodal : bool, optional
            ``point_estimate`` only: the search gives several points per source, one per mode of its posterior
            (e.g. the sky modes of an MBHB), and the walkers of the source are split evenly over them, each
            scattered around its own point with ``spread``. The points are read with the shape rules of
            :meth:`read_samples_from_file`, the samples axis holding the modes; sources may have different
            numbers of modes. Default is False (one point per source: a source with several rows is refused).
        is_eryn_backend : bool, optional
            Whether the search results are from an Eryn backend. If True, the search results are assumed to be in the sampling basis and no inverse transform is applied.
        periodic : dict, optional
            Periodic parameters in the settings format ``{branch_name: {sampling-basis name: period}}``
            (e.g. ``curr.source_info["mbh"].periodic``). Starting points are wrapped into ``[0, period)``
            after the transform to the sampling basis.
        max_resample_tries : int, optional
            Resample passes for walkers drawn outside the prior, around a point value or from a distribution. Default 50.
        fallback_spread : float or np.ndarray, optional
            With ``spread="info_matrix"``: the numeric spread (same forms as ``spread``) of a source whose
            information matrix cannot be computed, e.g. a starting point on the edge of the prior. Such a source
            is seeded with it, with a warning; the others keep their matrix. Without it that source raises.
        leaf_priors : list, optional
            One prior per leaf (the per-source priors the PE move scores the leaves with). If given, the walkers
            scattered around the point of leaf ``k`` are redrawn until they are inside ``leaf_priors[k]``; the
            branch prior otherwise.
        """

        self.search_type = search_type
        self.fallback_spread = fallback_spread
        self.leaf_priors = leaf_priors
        self.fallback_leaves = []  # leaves seeded with fallback_spread at the last info_matrix_covariances
        self.resample_passes = None  # (num_temps, num_leaves) resample passes of the last draw
        self.max_resample_tries = int(max_resample_tries)
        self.search_path = search_path
        self.spread = spread
        self.multimodal = bool(multimodal)
        self.mode_labels = None  # (num_temps, num_walkers, num_leaves) mode of each walker at the last draw_from_point_value
        self.transform = transform
        self.is_eryn_backend = is_eryn_backend
        self.parameters_searched = self.get_parameters_searched_indices(parameters_searched) if parameters_searched is not None else np.arange(len(self.sampling_basis))
        self.periodic = self.get_periodic_indices(periodic) if periodic is not None else None

        self.validate_search_type()

    @property
    def branch_name(self) -> str:
        """
        Returns the branch name for the specific source type.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    @property
    def catalog_source_name(self) -> str:
        """
        Returns the catalog source name for the specific source type.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    @property
    def sampling_basis(self) -> list[str]:
        """
        Returns the sampling basis for the specific source type.
        """
        if self.transform is not None:
            return self.transform.input_basis
        else:
            raise ValueError("TransformContainer is not provided. Cannot determine sampling basis.")

    @property
    def allowed_search_types(self) -> list[str]:
        """
        Returns the allowed search types.
        """
        return ["prior", "distribution", "samples", "point_estimate", "catalog"]

    @property
    def search_methods_map(self,) -> dict[str, typing.Callable]:
        """
        Returns a mapping of search types to their corresponding methods.
        """
        return {
            "prior": self.draw_from_distribution,
            "distribution": self.draw_from_distribution,
            "samples": self.draw_from_distribution,
            "point_estimate": self.draw_from_point_value,
            "catalog": self.draw_from_point_value,
        }

    def get_parameters_searched_indices(self, parameters_searched: list[str]) -> np.ndarray:
        """
        Returns the indices of the parameters that are being searched, based on the sampling basis.
        """
        return np.array([self.sampling_basis.index(param) for param in parameters_searched])

    def get_periodic_indices(self, periodic: dict[str, dict[str, float]]) -> dict[int, float]:
        """
        Returns a mapping from sampling-basis index to period for the periodic parameters of this branch.
        """
        if self.branch_name not in periodic:
            raise ValueError(f"periodic must be keyed by branch name ({self.branch_name}); got keys {list(periodic.keys())}")

        return {self.sampling_basis.index(param): period for param, period in periodic[self.branch_name].items()}

    def wrap_periodic(self, params: np.ndarray) -> np.ndarray:
        """
        Wraps the periodic parameters into ``[0, period)``. ``params`` must be in the sampling basis, with its last
        axis following ``parameters_searched`` when the search covers only a subset of the sampling basis.
        """
        if self.periodic is None:
            return params

        columns = list(self.parameters_searched) if self.parameters_searched is not None else list(range(params.shape[-1]))
        params = params.copy()
        for ind, period in self.periodic.items():
            if ind in columns:
                params[..., columns.index(ind)] %= period

        return params

    def validate_search_type(self):
        """
        Validates the search type.
        """

        # check if the search type is allowed
        if self.search_type not in self.allowed_search_types:
            raise ValueError(f"Search type {self.search_type} is not allowed. Allowed types are: {self.allowed_search_types}")

        if self.multimodal and self.search_type != "point_estimate":
            raise ValueError(
                f"multimodal seeds around several points per source: it needs search type point_estimate, not "
                f"{self.search_type}"
            )
        if self.multimodal and self.is_eryn_backend:
            raise ValueError(
                "multimodal reads one point per mode of each source; the samples of an eryn backend are not modes"
            )

        if self.search_type not in ["catalog", "prior"] and self.search_path is None:
            raise ValueError(f"Search path must be provided for search type {self.search_type}")

        # * catalog is the injection catalogue (curr.general_info.catalogue): a file would be silently ignored
        if self.search_type == "catalog" and self.search_path is not None:
            raise ValueError(
                f"search type catalog seeds from the injection catalogue and reads no search_path ({self.search_path});"
                " give a search file as point_estimate (one point per source) or samples."
            )

        if self.search_type in ["catalog", "point_estimate"] and self.spread is None:
            raise ValueError(f"Spread must be provided for search type {self.search_type}")

        if isinstance(self.spread, str):
            if self.spread != self.INFO_MATRIX_SPREAD:
                raise ValueError(
                    f"spread must be numbers or the string '{self.INFO_MATRIX_SPREAD}'; got the string {self.spread!r}"
                )
            if self.search_type not in self.INFO_MATRIX_SEARCH_TYPES:
                raise ValueError(
                    f"spread '{self.INFO_MATRIX_SPREAD}' scatters walkers around one point per source: it is only "
                    f"allowed for search types {list(self.INFO_MATRIX_SEARCH_TYPES)}, not {self.search_type}"
                )
            # the waveform takes the whole sampling basis in its order, and so does the information matrix
            if not np.array_equal(self.parameters_searched, np.arange(len(self.sampling_basis))):
                raise ValueError(
                    f"spread '{self.INFO_MATRIX_SPREAD}' needs every parameter of the {self.branch_name} sampling "
                    f"basis {list(self.sampling_basis)} searched, in that order; parameters_searched selects "
                    f"{[self.sampling_basis[index] for index in self.parameters_searched]}"
                )

        # catalog values are in the physical basis: without a transform they would be used as sampling-basis values
        if self.search_type == "catalog" and self.transform is None:
            raise ValueError("A TransformContainer must be provided for search type catalog")

        logger.info(f"Search type {self.search_type} validated successfully.")

    def transform_to_sampling_basis(self, params: np.ndarray) -> np.ndarray:
        """
        Transforms the parameters to the sampling basis using the inverse transform of the provided TransformContainer, if available.
        Subclasses can override this method to implement specific transformations for different source types.

        Parameters
        ----------
        params : np.ndarray
            The parameters to be transformed.

        Returns
        -------
        np.ndarray
            The transformed parameters in the sampling basis.
        """
        if self.transform is not None:
            # * Rows with every waveform-basis column (e.g. the EMRI catalogue rows) are inverted as they are.
            if params.shape[-1] != self.transform.ndim_full:
                # * Other rows hold the searched parameters in the sampling-basis order: place them, then add the
                # * transform's fixed columns (e.g. the GB fddot), which the inverse transform expects.
                filled = np.ones((*params.shape[:-1], self.transform.ndim))
                filled[..., self.parameters_searched] = params
                params = self.transform.fill_values(filled)
            params = self.transform.both_inverse_transforms(params)[..., self.parameters_searched]

        return params

    def get_source_catalog(self, curr: CurrentInfoGlobalFit) -> list[dict]:
        """
        Returns the source catalog for the specific source type.
        """
        catalog = getattr(curr.general_info, "catalogue", {}).get(self.catalog_source_name, {})
        if not catalog:
            raise ValueError(f"No catalog found for source type {self.catalog_source_name}")

        entries = [catalog[source_id] for source_id in sorted(catalog.keys())]
        return entries

    @abstractmethod
    def unpack_catalog_entries(self, catalog_entry: dict, curr: CurrentInfoGlobalFit) -> np.ndarray:
        """
        Unpacks the catalog entries for the specific source type.
        This method should be implemented in subclasses to handle specific source types.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    def get_catalog_values(self, curr: CurrentInfoGlobalFit) -> np.ndarray:
        """
        Returns the catalog values for the specific source type, in the sampling basis with periodic parameters wrapped.
        """
        catalog_entries = self.get_source_catalog(curr)
        physical_params = np.array([self.unpack_catalog_entries(entry, curr) for entry in catalog_entries]) # shape: (num_leaves, num_physical_params)
        sampling_params = self.transform_to_sampling_basis(physical_params)
        return self.wrap_periodic(sampling_params) #shape: (num_leaves, num_dim)

    def read_samples_from_file(self, curr: CurrentInfoGlobalFit = None) -> np.ndarray:
        """
        Reads samples from a file or directory for the specific source type.

        A single file holds all sources: a 3-D array is ``(num_leaves, num_samples, num_dim)`` and a 2-D array is
        ``(num_leaves, num_dim)`` (one point per source). A directory holds one file per source, read in sorted
        filename order: a 2-D array is ``(num_samples, num_dim)`` and a 1-D array is ``(num_dim,)``. These files hold
        physical-basis values and are inverse-transformed to the sampling basis.

        A file is a ``.npy`` array of the physical parameters, or an ``.h5`` catalogue table: one root dataset per
        catalogue column, unpacked per entry by ``unpack_catalog_entries`` into the array of the columns' shape
        (``(num_rows,)`` columns give the 2-D array above, ``(num_sources, num_samples)`` columns the 3-D one).

        When the sources of a directory have different numbers of rows, a ``samples`` search subsamples each to the
        smallest count. A ``point_estimate`` search never drops a row: sources with fewer rows than the largest
        count are padded with NaN rows. Without ``multimodal``, :meth:`generate_initial_draws` then refuses more
        than one row per source.

        With ``multimodal`` the samples axis holds the modes of each source, ``(num_leaves, num_modes, num_dim)``,
        padded as above (a single file may hold such rows itself). A mode is a row with every entry finite
        (:meth:`mode_mask`); only those rows are inverse-transformed.

        Eryn backends (``is_eryn_backend``) are read from the cold chain as ``(num_leaves, num_samples, num_dim)``
        and must already be in the sampling basis of this branch (no inverse transform is applied). Only the samples
        where a leaf is active are kept, and leaves that are never active are dropped; for reversible-jump chains,
        leaf ``k`` is assumed to track the same source across walkers and steps.

        Parameters
        ----------
        curr : CurrentInfoGlobalFit, optional
            The current information holder for the global fit, for ``unpack_catalog_entries`` (e.g. the data start
            the GB parameters are evolved to); needed only for an ``.h5`` catalogue table.

        Returns
        -------
        np.ndarray
            Array of shape ``(num_leaves, num_samples, num_dim)`` in the sampling basis.
        """
        # check if the search path is provided and if it is a file or a directory
        if self.search_path is None:
            raise ValueError("Search path must be provided for reading samples from a file.")

        if not os.path.exists(self.search_path):
            raise FileNotFoundError("Search path does not exist.")

        hdf5_extensions = HDF5_EXTENSIONS
        supported_extensions = list(SAMPLE_FILE_EXTENSIONS)

        def stack_sources(all_samples, source_label):
            if self.search_type == "point_estimate":
                # * the rows are points (modes with multimodal), never samples: none is dropped, sources with fewer
                # * are padded with NaN rows. Without multimodal, several rows are then refused by
                # * generate_initial_draws instead of being cut to one random row.
                num_modes = max(samples_leaf.shape[1] for samples_leaf in all_samples)
                return np.concatenate([
                    np.pad(samples_leaf, ((0, 0), (0, num_modes - samples_leaf.shape[1]), (0, 0)), constant_values=np.nan)
                    for samples_leaf in all_samples
                ], axis=0)  # shape: (num_leaves, num_modes, num_dim)
            # samples: sources can have different numbers of them, subsample each to the smallest so they can be stacked
            num_samples = min(samples_leaf.shape[1] for samples_leaf in all_samples)
            if any(samples_leaf.shape[1] != num_samples for samples_leaf in all_samples):
                logger.warning(f"Sources in {source_label} have different numbers of samples; randomly subsampling each to {num_samples}")
                all_samples = [
                    samples_leaf[:, np.sort(np.random.choice(samples_leaf.shape[1], num_samples, replace=False)), :]
                    for samples_leaf in all_samples
                ]
            return np.concatenate(all_samples, axis=0) # shape: (num_leaves, num_samples, num_dim)

        def read_from_one_file(filepath, one_source_per_file):
            extension = filepath.split(".")[-1]
            if extension in hdf5_extensions and self.is_eryn_backend:
                from eryn.backends.hdfbackend import HDFBackend
                backend = HDFBackend(filepath, read_only=True)
                chain = backend.get_chain(temp_index=0)[self.branch_name] # shape: (num_steps, num_walkers, num_leaves, num_dim)
                inds = backend.get_inds(temp_index=0)[self.branch_name] # shape: (num_steps, num_walkers, num_leaves)
                # discard the first 10% of the steps as burn-in and flatten the steps and walkers dimensions
                num_steps, _, num_leaves, num_dim = chain.shape
                chain = chain[int(num_steps * 0.1):].transpose(2, 0, 1, 3).reshape(num_leaves, -1, num_dim) # shape: (num_leaves, num_samples, num_dim)
                inds = inds[int(num_steps * 0.1):].transpose(2, 0, 1).reshape(num_leaves, -1) # shape: (num_leaves, num_samples)

                # inactive leaves are stored as NaN: keep only the samples where each leaf is active
                active_leaves = [chain[leaf, inds[leaf]][np.newaxis] for leaf in range(num_leaves) if inds[leaf].any()]
                if not active_leaves:
                    raise ValueError(f"No active {self.branch_name} leaves after burn-in in {filepath}")
                if len(active_leaves) < num_leaves:
                    logger.warning(f"Dropping {num_leaves - len(active_leaves)}/{num_leaves} {self.branch_name} leaves never active after burn-in in {filepath}")

                # eryn chains are already in the sampling basis
                return stack_sources(active_leaves, filepath)

            if extension in hdf5_extensions:
                # * A catalogue table holds physical values, as a .npy does: unpacked per entry into the file's own
                # * shape, it takes the same shape rules and transform below.
                entries, shape = self.read_file_as_catalog(filepath)
                samples = np.array([self.unpack_catalog_entries(entry, curr) for entry in entries]).reshape(*shape, -1)
            elif extension == "npy":
                samples = np.load(filepath)
            else:
                raise ValueError(f"Unsupported file extension: {extension}. Supported extensions are: {supported_extensions}")

            if samples.ndim == 1:
                samples = samples[np.newaxis, np.newaxis, :]  # shape: (1, 1, num_dim)
            elif samples.ndim == 2:
                # one source: (num_samples, num_dim); all sources: (num_leaves, num_dim)
                samples = samples[np.newaxis, :, :] if one_source_per_file else samples[:, np.newaxis, :]
            elif samples.ndim != 3:
                raise ValueError(f"Samples in {filepath} must be 1-D, 2-D or 3-D; got shape {samples.shape}")

            if self.multimodal:
                # * NaN rows are padding and stay NaN: only the modes go through the inverse transform
                try:
                    modes = self.mode_mask(samples)
                except ValueError as error:
                    raise ValueError(f"{filepath}: {error}") from error
                transformed = self.transform_to_sampling_basis(samples[modes])
                padded = np.full((*samples.shape[:-1], transformed.shape[-1]), np.nan)
                padded[modes] = transformed
                return padded

            return self.transform_to_sampling_basis(samples)  # physical basis -> sampling basis

        if os.path.isfile(self.search_path):
            samples = read_from_one_file(self.search_path, one_source_per_file=False)

        elif os.path.isdir(self.search_path):  # one file per source found
            filenames = sorted(os.listdir(self.search_path))
            filepaths = [os.path.join(self.search_path, filename) for filename in filenames
                         if filename.split(".")[-1] in supported_extensions and os.path.isfile(os.path.join(self.search_path, filename))]
            skipped = [filename for filename in filenames if os.path.join(self.search_path, filename) not in filepaths]
            if skipped:
                logger.warning(f"Skipping unsupported entries in {self.search_path}: {skipped}")
            if not filepaths:
                raise FileNotFoundError(f"No {supported_extensions} files found in {self.search_path}")

            all_samples = [read_from_one_file(filepath, one_source_per_file=True) for filepath in filepaths]
            samples = stack_sources(all_samples, self.search_path)
        else:
            raise ValueError("Search path must be a file or a directory.")

        logger.info(f"Read samples from {self.search_path} with shape {samples.shape}")

        return samples

    @staticmethod
    def mode_mask(points: np.ndarray) -> np.ndarray:
        """Which rows of ``points``, shape ``(num_leaves, num_modes, num_dim)``, are modes: boolean
        ``(num_leaves, num_modes)``, True where every entry of the row is finite (the other rows are NaN padding).

        Raises
        ------
        ValueError
            If a row is finite only in part, or a leaf has no mode.
        """
        finite = np.isfinite(np.asarray(points, dtype=float))
        modes = finite.all(axis=-1)
        broken = np.argwhere(finite.any(axis=-1) & ~modes)
        if len(broken):
            leaf, row = broken[0]
            raise ValueError(
                f"leaf {leaf}, row {row} is finite only in part ({np.asarray(points)[leaf, row].tolist()}): a mode "
                "has every parameter, and a padding row is all NaN"
            )
        empty = np.flatnonzero(~modes.any(axis=-1))
        if len(empty):
            raise ValueError(f"leaf {empty[0]} has no mode: all its rows are padding")
        return modes

    @staticmethod
    def assign_walkers_to_modes(num_walkers: int, num_modes: int) -> np.ndarray:
        """The mode of each walker, integer labels of shape ``(num_walkers,)``: an even split, shuffled.

        Every mode gets ``num_walkers // num_modes`` walkers and ``num_walkers % num_modes`` modes, picked at
        random, get one more (with fewer walkers than modes, that many random modes get one walker). With one
        mode nothing is drawn from ``np.random``, so one point per source keeps its random stream.
        """
        if num_modes == 1:
            return np.zeros(num_walkers, dtype=int)
        labels = np.random.permutation(num_modes)[np.arange(num_walkers) % num_modes]
        return np.random.permutation(labels)

    @staticmethod
    def read_file_as_catalog(filepath: str) -> tuple[list[dict], tuple[int, ...]]:
        """The entries of the catalogue table at ``filepath`` and their shape.

        The file's root holds one dataset per catalogue column (groups, such as a search's own columns, are
        skipped). A file with no dataset at its root is read from its ``Binaries`` group, the layout of the mojito
        catalogue. The columns share one shape: ``(num_rows,)``, or ``(num_sources, num_samples)`` for samples of
        each source. Returns one ``{column: value}`` dict per entry, in C order over that shape, and the shape.
        """
        import h5py

        with h5py.File(filepath, "r") as catalog_file:
            def datasets(group):
                return {name: np.atleast_1d(item[()]) for name, item in group.items()
                        if isinstance(item, h5py.Dataset)}

            columns = datasets(catalog_file)
            if not columns and isinstance(catalog_file.get("Binaries"), h5py.Group):
                columns = datasets(catalog_file["Binaries"])
        if not columns:
            raise ValueError(f"{filepath} holds no catalogue columns at its root or in a Binaries group")

        shapes = {name: values.shape for name, values in columns.items()}
        shape = next(iter(shapes.values()))
        if any(column_shape != shape for column_shape in shapes.values()):
            raise ValueError(f"the catalogue columns of {filepath} must share one shape; got {shapes}")
        entries = [{name: values[index] for name, values in columns.items()} for index in np.ndindex(shape)]
        return entries, shape

    def get_covariance_matrices_from_spread(self, num_leaves: int, num_dim: int, spread=None) -> np.ndarray:
        """
        Returns the covariance matrix computed from the spread for the given number of leaves.

        ``spread`` defaults to ``self.spread``; pass another numeric spread (e.g. ``fallback_spread``) to convert it.
        """
        spread = self.spread if spread is None else spread
        if isinstance(spread, str):
            raise ValueError(
                f"spread {spread!r} is not a numeric spread: its covariances come from info_matrix_covariances"
            )

        spread = np.asarray(spread, dtype=float)
        if spread.ndim == 0:
            cov = spread.item() ** 2 * np.eye(num_dim)
            covs = np.tile(cov, (num_leaves, 1, 1))
        elif spread.ndim == 1:
            cov = np.diag(spread**2)
            covs = np.tile(cov, (num_leaves, 1, 1))
        elif spread.ndim == 2:
            covs = np.tile(spread, (num_leaves, 1, 1))
        elif spread.ndim == 3:
            assert spread.shape == (num_leaves, num_dim, num_dim)
            covs = spread
        else:
            raise ValueError(f"spread must be scalar, 1-D, 2-D, or 3-D; got shape {spread.shape}")

        return covs

    def info_matrix_covariances(self,
                                curr: CurrentInfoGlobalFit,
                                starting_points: np.ndarray,
                                betas: typing.Optional[typing.Union[np.ndarray, list[float]]] = None,
                                ) -> np.ndarray:
        """
        The information-matrix covariance of every source at its starting point, one per temperature.

        Each matrix is the inverse of ``beta`` times the information matrix plus the prior precision (see
        :class:`~lisatools.globalfit.infomatrix.InfoMatrixGenerator`), so the temperature is already inside and no
        temperature is wider than the prior (``beta = 0`` gives the prior's own variances).

        These covariances are for the starting scatter, so each call asks the generator for its waveform-distance
        cap (``cap=True``); the cap runs only if the generator has a ``distance_cap``, and is otherwise a no-op.

        Read from ``curr``: ``source_info[branch_name].signal_gen`` (called with the sampling-basis parameters as
        positional scalars, returning a ``DomainBase``), ``source_info[branch_name].info_matrix_gen``, and from
        ``general_info`` the grid ``input_data_residual_array.settings``, the noise
        ``sensitivity_backend("info_matrix", **fixed_psd_kwargs)`` (built once per call of this method) and ``gpus``.

        Parameters
        ----------
        curr : CurrentInfoGlobalFit
            The current information holder for the global fit.
        starting_points : np.ndarray
            Array of shape (num_leaves, num_dim), in the sampling basis; or, with several modes per source,
            (num_leaves, num_modes, num_dim) with NaN rows as padding (see :meth:`mode_mask`).
        betas : np.ndarray, optional
            Inverse temperatures, shape (num_temps,). ``None``: one temperature at beta 1.

        Returns
        -------
        np.ndarray
            Array of shape (num_temps, num_leaves, num_dim, num_dim); with modes,
            (num_temps, num_leaves, num_modes, num_dim, num_dim), NaN at the padding.

        Notes
        -----
        With modes, every mode of a source is one call of the generator with ``leaf`` the source index (the index
        of its prior and of its cached derivative steps): the steps estimated at the first mode of a source are
        reused at its other modes, unless the generator re-estimates them itself (``eps_every``).
        ``fallback_leaves`` then holds ``(leaf, mode)`` pairs.

        Raises
        ------
        ValueError
            If the branch has no ``signal_gen`` or no ``info_matrix_gen``, or the run has no ``fixed_psd_kwargs``.
        ValueError or RuntimeError
            If the covariance of a source fails (a ``ValueError`` of the generator stays a ``ValueError``); the
            message names the branch, the source and its starting point.
        """
        info = curr.source_info[self.branch_name]
        for attribute, what in (("signal_gen", "the waveform of the sampling parameters"),
                                ("info_matrix_gen", "an InfoMatrixGenerator")):
            if getattr(info, attribute, None) is None:
                raise ValueError(
                    f"spread '{self.INFO_MATRIX_SPREAD}' needs {attribute} ({what}) on the settings of branch "
                    f"{self.branch_name}, which has none"
                )
        signal_gen, info_matrix_gen = info.signal_gen, info.info_matrix_gen

        general_info = curr.general_info
        if getattr(general_info, "fixed_psd_kwargs", None) is None:
            raise ValueError(
                f"spread '{self.INFO_MATRIX_SPREAD}' of branch {self.branch_name} takes its noise from "
                "general_info.fixed_psd_kwargs, which is not set"
            )

        # * Seeding runs before build_acs: select the first device as it does, before the noise and the waveform
        # * (built on its first call) allocate anything.
        if general_info.gpus is not None:
            try:
                import cupy
            except (ImportError, ModuleNotFoundError):
                cupy = None
            if cupy is not None:
                cupy.cuda.runtime.setDevice(general_info.gpus[0])

        grid = general_info.input_data_residual_array.settings
        # * Used as returned, without a deep copy: the backend hands out a matrix of its own arrays per call
        # * (a new object, or a shallow copy whose sens_mat / invC / detC are rebound), the inner products only
        # * read it, and it is dropped at the end of this method.
        psd = general_info.sensitivity_backend("info_matrix", **general_info.fixed_psd_kwargs)

        starting_points = np.asarray(starting_points, dtype=float)
        betas = np.ones(1) if betas is None else np.asarray(betas, dtype=float)
        if starting_points.ndim == 3:  # several modes per source
            num_leaves, num_modes, num_dim = starting_points.shape
            # * (leaf, mode): where the covariance goes, after the temperature axis
            targets = [(int(leaf), int(mode)) for leaf, mode in np.argwhere(self.mode_mask(starting_points))]
            covs = np.full((len(betas), num_leaves, num_modes, num_dim, num_dim), np.nan)
        else:
            num_leaves, num_dim = starting_points.shape
            targets = [(leaf,) for leaf in range(num_leaves)]
            covs = np.empty((len(betas), num_leaves, num_dim, num_dim), dtype=float)

        fallback = None
        if self.fallback_spread is not None:
            fallback = self.get_covariance_matrices_from_spread(num_leaves, num_dim, spread=self.fallback_spread)
        self.fallback_leaves = []
        for target in targets:
            leaf, point = target[0], starting_points[target]
            source = f"source {leaf}" if len(target) == 1 else f"source {leaf}, mode {target[1]}"
            where = (slice(None), *target)
            try:
                # * cap=True: the starting scatter only (the generator caps if it has a distance_cap)
                # * leaf: the source, also for each of its modes (its prior, and its cached derivative steps)
                covs[where] = info_matrix_gen(point, signal_gen, psd, grid, leaf=leaf, betas=betas, cap=True)
            except Exception as error:
                message = (
                    f"The information-matrix covariance of branch {self.branch_name}, {source} failed at the "
                    f"starting point {point.tolist()} (sampling basis {list(self.sampling_basis)}): "
                    f"{error}"
                )
                if fallback is None:
                    error_class = ValueError if isinstance(error, ValueError) else RuntimeError
                    raise error_class(message) from error
                # * The source is seeded with the numeric fallback, widened by 1 / beta as a numeric spread is.
                logger.warning(f"{message} Seeding this source with fallback_spread instead.")
                covs[where] = fallback[leaf][None] / np.maximum(betas, 1e-10)[:, None, None]
                self.fallback_leaves.append(leaf if len(target) == 1 else target)
                continue
            last = getattr(info_matrix_gen, "last", None) or {}
            # * Only what the generator reports about its cap: nothing is added when it did not run.
            cap_report = ""
            if last.get("capped") is not None:
                cap_report += f", {int(last['capped'])} directions capped"
            extents = last.get("extents")
            if extents is not None and np.size(extents) > 0:
                cap_report += f", smallest extent {float(np.min(np.asarray(extents, dtype=float))):.3g}"
            # * The refined route has no derivative steps: its passes are reported in their place.
            refine = last.get("refine")
            if refine:
                route = (
                    f"{refine['passes']} passes, smallest eigenvalue {refine['smallest_eigenvalue']:.3g}, "
                    f"step change {refine['step_change']:.3g}"
                )
            else:
                route = f"steps {np.asarray(last.get('eps', [])).tolist()}"
            logger.info(
                f"Information-matrix covariance of {self.branch_name} {source}: "
                f"{last.get('time', float('nan')):.2f} s, {route}, "
                f"condition number {last.get('condition', float('nan')):.3e}{cap_report}"
            )

        return covs

    def covariances_from_spread(self, curr: CurrentInfoGlobalFit, starting_points: np.ndarray,
                                betas: typing.Optional[typing.Union[np.ndarray, list[float]]]) -> np.ndarray:
        """The covariances of ``spread`` around the starting points: per leaf for numbers, and per temperature and
        leaf (:meth:`info_matrix_covariances`) for the string ``"info_matrix"``.

        With several modes per source (``starting_points`` of shape (num_leaves, num_modes, num_dim)) the numbers
        still give one covariance per leaf, shared by its modes, and ``"info_matrix"`` one per temperature, leaf
        and mode."""
        # isinstance, not ==: comparing an array spread with a string is not a single truth value
        if isinstance(self.spread, str):
            return self.info_matrix_covariances(curr, starting_points, betas)
        return self.get_covariance_matrices_from_spread(starting_points.shape[0], starting_points.shape[-1])

    def get_covariance_matrices_from_samples(self, samples: np.ndarray) -> np.ndarray:
        """
        Returns the covariance matrix computed from the samples for the given number of leaves.
        """
        num_leaves, num_samples, num_dim = samples.shape
        covs = np.empty((num_leaves, num_dim, num_dim), dtype=float)
        for leaf in range(num_leaves):
            covs[leaf] = np.cov(samples[leaf], rowvar=False)
        return covs

    def fit_gmm_to_samples(self, samples: np.ndarray) -> callable | list[callable]:
        """
        Fits a Gaussian Mixture Model (GMM) to the samples for each leaf and returns the fitted GMMs.

        Parameters
        ----------
        samples : np.ndarray
            Array of shape (num_leaves, num_samples, num_dim) containing the samples for each leaf.

        Returns
        -------
        callable | list[callable]
            A callable that takes a point and returns the probability density for the GMM of each leaf, or a list of
            such callables if there are multiple leaves.
        """
        from sklearn.mixture import BayesianGaussianMixture

        class CustomBayesianGaussianMixture:
            def __init__(self, *args, **kwargs):
                self.gmm = BayesianGaussianMixture(*args, **kwargs)

            def rvs(self, size: tuple[int, ...]):
                """Draw random samples from the fitted GMM."""
                # flatten the size tuple to a single integer for the number of samples
                num_samples = int(np.prod(size))
                # * sample() comes back grouped by component: shuffle so the walkers do not get them in order
                samples = np.random.permutation(self.gmm.sample(num_samples)[0]) * self.scale + self.shift
                # reshape the samples to the desired size
                num_features = samples.shape[1]
                return samples.reshape((*size, num_features))

            def fit(self, X: np.ndarray):
                """Fit the GMM to the data, each parameter scaled to zero mean and unit spread."""
                # * reg_covar is added to the variances of the fit: on the raw samples it swamps every parameter whose
                # * spread is below its square root (1e-5; an EMRI eccentricity has 2e-7). The map is linear, so the
                # * mixture of the scaled samples is a mixture of the raw ones, with the same modes and weights.
                self.shift = X.mean(axis=0)
                spread = X.std(axis=0)
                self.scale = np.where(spread > 0, spread, 1.0)  # a parameter with a single value stays as it is
                self.gmm.fit((X - self.shift) / self.scale)
                # * the fit stays seeded, but sample() rebuilds its RNG from an int random_state on every call and
                # * would return the same points each time (a redraw of walkers outside the prior could never move
                # * them): draw from numpy's global stream, as draw_from_point_value does
                self.gmm.random_state = None

        num_leaves, num_samples, num_dim = samples.shape
        gmm_models = []
        for leaf in range(num_leaves):
            logger.info(f"Fitting GMM to samples of leaf {leaf} with shape {samples[leaf].shape}")
            gmm = CustomBayesianGaussianMixture(n_components=8, random_state=42, **GMM_KWARGS)
            gmm.fit(samples[leaf][:GMM_MAX_SAMPLES])
            logger.info(f"GMM fitted")

            gmm_models.append(gmm)

        return gmm_models if num_leaves > 1 else gmm_models[0]


    def draw_from_point_value(self,
                            starting_points: np.ndarray,
                            covariances: np.ndarray,
                            num_walkers: int,
                            priors: ProbDistContainer,
                            betas: typing.Optional[typing.Union[np.ndarray, list[float]]] = None, 
                            max_resample_tries: typing.Optional[int] = 50  
                            ) -> np.ndarray:
        """
        Scatter walkers around the given starting points, optionally scaling the covariance by betas and enforcing priors.

        Every source has one or more modes. The walkers of a leaf are split evenly over its modes
        (:meth:`assign_walkers_to_modes`, anew for every temperature), each scattered around its own mode and, when
        it lands outside the prior, redrawn around the same mode. One point per source is one mode per source: it is
        lifted to that form first, and with one mode no extra random number is drawn. The mode of every walker is
        kept in ``mode_labels``, shape (num_temps, num_walkers, num_leaves).

        Parameters
        ----------
        starting_points : np.ndarray
            Shape (num_leaves, num_dim), one point per leaf; or (num_leaves, num_modes, num_dim), several modes per
            leaf, NaN rows as padding (see :meth:`mode_mask`). These must already be in the sampling basis.
        covariances : np.ndarray
            Either one covariance per leaf, shape (num_leaves, num_dim, num_dim), shared by its modes and divided by
            beta for each temperature (``cov / max(beta, 1e-10)``); or one per temperature, leaf and mode, used as it
            is: the temperature is already inside (see :meth:`info_matrix_covariances`) and nothing is divided by
            beta. Its shape is then (num_temps, num_leaves, num_dim, num_dim) with one point per leaf, and
            (num_temps, num_leaves, num_modes, num_dim, num_dim) with modes. ``num_temps`` is ``len(betas)``, or 1
            without ``betas``.
        num_walkers : int
            Number of walkers to scatter around each starting point.
        betas : np.ndarray, optional
            Array of shape (num_temps,) representing the inverse temperatures for each temperature. If provided, per-leaf covariances (3-D) will be scaled by 1/beta for each temperature; covariances with a temperature axis are not scaled.
        priors : ProbDistContainer, optional
            A container of prior distributions for each branch. If provided, walkers will be resampled until they fall within the support of the prior.
        max_resample_tries : int, optional
            Maximum number of resampling attempts for walkers that fall outside the prior support.

        Returns
        -------
        np.ndarray
            Array of shape (num_temps, num_walkers, num_leaves, num_dim) containing the scattered walker coordinates for each temperature, walker, leaf, and dimension.
        """
        starting_points = np.asarray(starting_points, dtype=float)
        covariances = np.asarray(covariances)
        given = covariances.shape  # * the errors name the shape the caller passed
        if starting_points.ndim == 2:
            # * One point per source is one mode per source. A covariance with a temperature axis gets a mode axis
            # * after its leaf axis (a 5-D one becomes 6-D, and is refused as before).
            starting_points = starting_points[:, None]
            if covariances.ndim > 3:
                covariances = covariances[:, :, None]
        num_leaves, num_modes, num_dim = starting_points.shape
        modes = self.mode_mask(starting_points)

        num_temps = len(betas) if betas is not None else 1

        per_temperature = covariances.ndim == 5
        if covariances.shape != (num_leaves, num_dim, num_dim) and (
            not per_temperature or covariances.shape[1:] != (num_leaves, num_modes, num_dim, num_dim)
        ):
            raise ValueError(
                f"covariances must have shape (num_leaves, num_dim, num_dim) = {(num_leaves, num_dim, num_dim)} "
                f"(one per leaf, shared by its modes), or one per temperature: (num_temps, num_leaves, num_dim, "
                f"num_dim) with one point per source, (num_temps, num_leaves, num_modes, num_dim, num_dim) = "
                f"{(num_temps, num_leaves, num_modes, num_dim, num_dim)} with modes; got {given}"
            )
        if per_temperature and covariances.shape[0] != num_temps:
            raise ValueError(
                f"covariances hold {covariances.shape[0]} temperatures (shape {given}), but the walkers "
                f"are drawn at {num_temps}"
            )

        if per_temperature:
            logger.info(f"Initial covariances given per temperature (betas: {betas}): not scaled by beta")
        elif betas is not None:
            logger.info(f"Scaling initial covariance by betas: {betas}")

        branch_prior = priors[self.branch_name]
        if self.leaf_priors is not None and len(self.leaf_priors) != num_leaves:
            raise ValueError(
                f"leaf_priors holds {len(self.leaf_priors)} priors for the {num_leaves} leaves of {self.branch_name}"
            )

        # * resample passes each (temperature, leaf) needed: a diagnostic of how much of the scatter the prior cuts
        self.resample_passes = np.zeros((num_temps, num_leaves), dtype=int)
        # * the mode (row of starting_points[leaf]) each walker is drawn around; 0 with one point per source
        self.mode_labels = np.zeros((num_temps, num_walkers, num_leaves), dtype=int)
        coords = branch_prior.rvs(size=(num_temps, num_walkers, num_leaves)) # np.empty((num_temps, num_walkers, num_leaves, num_dim), dtype=float)
        parameters_searched = self.parameters_searched if self.parameters_searched is not None else np.arange(num_dim)

        for leaf in range(num_leaves):
            # * the modes of the leaf: the rows of starting_points[leaf] that are not padding
            rows = np.flatnonzero(modes[leaf])
            centers = starting_points[leaf, rows]
            if num_walkers < len(rows):
                logger.warning(
                    f"{self.branch_name} leaf {leaf} has {len(rows)} modes for {num_walkers} walkers per temperature: "
                    f"{len(rows) - num_walkers} modes, picked at random at each temperature, get no walker"
                )
            # * the prior the walkers of this leaf must be inside: its own, if the leaves have their own
            leaf_prior = branch_prior if self.leaf_priors is None else self.leaf_priors[leaf]
            for t in range(num_temps):
                # * one covariance per mode of the leaf
                if per_temperature:
                    scaled_covs = covariances[t, leaf, rows]  # the temperature is already inside
                elif betas is not None:
                    scaled_covs = [covariances[leaf] / max(betas[t], 1e-10)] * len(rows)
                else:
                    scaled_covs = [covariances[leaf]] * len(rows)

                # * an even split over the modes; with one mode no random number is used
                labels = self.assign_walkers_to_modes(num_walkers, len(rows))
                self.mode_labels[t, :, leaf] = rows[labels]

                def scatter(walkers):
                    """Draws for the walkers of the boolean mask, each around its own mode."""
                    labels_drawn = labels[walkers]
                    draws = np.empty((len(labels_drawn), num_dim))
                    for mode in range(len(rows)):
                        of_mode = labels_drawn == mode
                        if of_mode.any():
                            draws[of_mode] = np.random.multivariate_normal(
                                centers[mode], scaled_covs[mode], size=int(of_mode.sum())
                            )
                    return draws

                draws = scatter(np.ones(num_walkers, dtype=bool))

                draws_tmp = leaf_prior.rvs(size=(num_walkers,))
                draws_tmp[:, parameters_searched] = draws

                def describe(bad):
                    bad_modes = np.unique(labels[bad])
                    # * a leaf with one mode is reported as one point per source always was
                    of_modes = f" (modes {rows[bad_modes].tolist()})" if len(rows) > 1 else ""
                    bad_centers = centers[bad_modes] if len(rows) > 1 else centers[0]
                    return (
                        f"draw_from_point_value: leaf={leaf} temp={t}{of_modes}, "
                        f"injection sampling-basis params = {bad_centers.tolist()}. "
                        f"Likely the injection sits on / outside a prior edge, or "
                        f"the scatter is too wide for the prior range"
                    )

                self.resample_passes[t, leaf] = resample_outside_prior(
                    draws_tmp, scatter, leaf_prior, parameters_searched, max_resample_tries, describe
                )

                coords[t, :, leaf] = draws_tmp
        return coords

    def draw_from_distribution(self, 
                        num_walkers: int, 
                        distribution: typing.Union[typing.Callable[..., np.ndarray], list[typing.Callable[..., np.ndarray]]],
                        betas: np.ndarray | list[float],
                        priors: ProbDistContainer,
                        num_leaves_max: typing.Optional[int] = None,
                        max_resample_tries: typing.Optional[int] = 50,
                        ) -> np.ndarray:
        """
        Draws samples from a distribution for each leaf and temperature, redrawing those outside the prior.

        A fitted distribution (e.g. the GMM of the ``samples`` search) can reach past the prior support: walkers
        drawn there are redrawn from the same distribution until they are inside the prior of their leaf
        (``leaf_priors[leaf]`` if given, else the branch prior). The passes needed are kept in
        ``resample_passes``, shape (num_temps, num_leaves).

        Parameters
        ----------
        num_walkers : int
            Number of walkers to draw for each leaf and temperature.
        distribution : typing.Callable[..., np.ndarray] or list of typing.Callable[..., np.ndarray]
            A distribution implementing a `rvs` method that can draw samples. This can either be the prior distribution for the branch, 
            or a custom distribution provided by the user. A list of per-leaf distributions can also be provided, in which case the `rvs` method will be called for each leaf separately.
        betas : np.ndarray or list of float
            Array of shape (num_temps,) representing the inverse temperatures for each temperature.
        num_leaves : int
            Number of leaves to draw samples for.
        priors : ProbDistContainer
            The container holding the prior distributions for each branch.
        max_resample_tries : int, optional
            Maximum number of resampling passes for walkers that fall outside the prior support.

        Returns
        -------
        np.ndarray
            Array of shape (num_temps, num_walkers, num_leaves, num_dim) containing the drawn samples for each temperature, walker, leaf, and dimension.
        """

        num_temps = len(betas)

        if isinstance(distribution, list):
            num_leaves = len(distribution)
        else:
            if num_leaves_max is None:
                raise ValueError("num_leaves_max must be provided when using a single distribution for all leaves.")
            num_leaves = num_leaves_max

        coords = priors[self.branch_name].rvs(size=(num_temps, num_walkers, num_leaves))  # shape: (num_temps, num_walkers, num_leaves, num_dim)
        parameters_searched = self.parameters_searched if self.parameters_searched is not None else np.arange(coords.shape[-1])
        if isinstance(distribution, list):

            for leaf in range(num_leaves):
                if not hasattr(distribution[leaf], "rvs"):
                    raise ValueError(f"Distribution for leaf {leaf} does not have an 'rvs' method")

                coords[:, :, leaf, parameters_searched] = distribution[leaf].rvs(size=(num_temps, num_walkers))

        else:
            if not hasattr(distribution, "rvs"):
                raise ValueError("Distribution does not have an 'rvs' method")

            coords[:, :, :, parameters_searched] = distribution.rvs(size=(num_temps, num_walkers, num_leaves))

        # * The distribution is fitted on the samples as the transform returns them, e.g. a LISA-frame alpha in
        # * (-pi, pi]: wrap the draws into [0, period) before the prior check, or a whole mode stays outside.
        coords[..., parameters_searched] = self.wrap_periodic(coords[..., parameters_searched])

        branch_prior = priors[self.branch_name]
        if self.leaf_priors is not None and len(self.leaf_priors) != num_leaves:
            raise ValueError(
                f"leaf_priors holds {len(self.leaf_priors)} priors for the {num_leaves} leaves of {self.branch_name}"
            )

        self.resample_passes = np.zeros((num_temps, num_leaves), dtype=int)
        for leaf in range(num_leaves):
            leaf_prior = branch_prior if self.leaf_priors is None else self.leaf_priors[leaf]
            leaf_distribution = distribution[leaf] if isinstance(distribution, list) else distribution

            def redraw(bad):
                return self.wrap_periodic(leaf_distribution.rvs(size=(int(bad.sum()),)))

            for t in range(num_temps):
                # * coords[t, :, leaf] is a view: the redraws land in coords
                self.resample_passes[t, leaf] = resample_outside_prior(
                    coords[t, :, leaf], redraw, leaf_prior, parameters_searched, max_resample_tries,
                    describe=lambda bad: (
                        f"draw_from_distribution: {self.branch_name} leaf={leaf} temp={t}. "
                        f"Likely the distribution reaches well past the prior range"
                    ),
                )

        return coords


    def generate_initial_draws(self,
                               curr: CurrentInfoGlobalFit,
                               num_walkers: int,
                               betas: typing.Union[np.ndarray, list[float]],
                               num_leaves_max: typing.Optional[int] = None,
                               **kwargs) -> np.ndarray:

        """
        Generates initial draws for the walkers based on the search type.

        Parameters
        ----------
        curr : CurrentInfoGlobalFit
            The current information holder for the global fit.
        num_walkers : int
            Number of walkers to generate draws for.
        **kwargs : dict
            Additional keyword arguments to be passed to the specific draw method.

        Returns
        -------
        np.ndarray
            Array of shape (num_temps, num_walkers, num_leaves, num_dim) containing the generated draws for each temperature, walker, leaf, and dimension.
        """
        if self.search_type in ["prior", "distribution", "samples"]:
            if self.search_type == "distribution":
                raise ValueError("search_type 'distribution' is not implemented yet. Use 'prior' or 'samples'.")
            elif self.search_type == "prior":
                distribution = kwargs.get("priors")[self.branch_name]
            else:
                # check if the search path leads to samples or a distribution weight file
                samples = self.read_samples_from_file(curr)
                distribution = self.fit_gmm_to_samples(samples)
                # * one mixture per source of the search, also for a single source: a lone mixture would be drawn
                # * from for every leaf of the branch
                if not isinstance(distribution, list):
                    distribution = [distribution]
                if num_leaves_max is not None and len(distribution) < num_leaves_max:
                    logger.warning(
                        f"The samples search of {self.branch_name} holds {len(distribution)} source"
                        f"{'s' if len(distribution) > 1 else ''} for {num_leaves_max} leaves: the other leaves "
                        "stay off"
                    )

            return self.search_methods_map[self.search_type](
                num_walkers=num_walkers,
                betas=betas,
                distribution=distribution,
                num_leaves_max=num_leaves_max,
                **{"max_resample_tries": self.max_resample_tries, **kwargs},
            )

        else:
            if self.search_type == "point_estimate":
                starting_points = self.read_samples_from_file(curr)
                if self.multimodal:
                    # * (num_leaves, num_modes, num_dim), NaN rows as padding: kept, each leaf seeded around its modes
                    num_modes = self.mode_mask(starting_points).sum(axis=1)
                    logger.info(
                        f"Seeding {self.branch_name} around {int(num_modes.sum())} modes of {len(num_modes)} sources "
                        f"(modes per source: {num_modes.tolist()})"
                    )
                elif starting_points.ndim == 3:
                    if starting_points.shape[1] != 1:
                        raise ValueError(
                            f"point_estimate expects one point per source; got shape {starting_points.shape}. "
                            "Pass multimodal=True to seed around several points (modes) per source."
                        )
                    starting_points = starting_points[:, 0, :]  # shape: (num_leaves, num_dim)
                starting_points = self.wrap_periodic(starting_points)
                covariances = self.covariances_from_spread(curr, starting_points, betas)

            else:
                starting_points = self.get_catalog_values(curr)
                covariances = self.covariances_from_spread(curr, starting_points, betas)

            return self.search_methods_map[self.search_type](
                starting_points=starting_points,
                covariances=covariances,
                num_walkers=num_walkers,
                betas=betas,
                **{"max_resample_tries": self.max_resample_tries, **kwargs},
            )

    def write_seed_samples(self, curr: CurrentInfoGlobalFit, priors: ProbDistContainer, directory: str,
                           num_samples: int = GMM_MAX_SAMPLES) -> list[str]:
        """
        Writes the walkers this interface seeds with as sample files, one per source, for a ``samples`` search.

        For a ``catalog`` or ``point_estimate`` search. ``num_samples`` walkers per source are drawn as the cold
        chain of a run is seeded (:meth:`generate_initial_draws` at beta 1: around the point of the source, with
        ``spread``, so with the information-matrix covariance for ``spread="info_matrix"``, redrawn inside the
        prior), taken to the waveform basis with the forward transform and saved as
        ``<directory>/<branch>_<leaf>[_source_<catalogue id>].npy``, shape (num_samples, transform.ndim_full).

        A ``samples`` search with ``search_path=directory`` reads the files back in leaf order (the file names
        sort in it). The file of a source can then be replaced by the samples of a real search of that source,
        with the same columns.

        Parameters
        ----------
        curr : CurrentInfoGlobalFit
            The current information holder for the global fit (see :meth:`generate_initial_draws`).
        priors : ProbDistContainer
            The priors, by branch name: the walkers are redrawn until they are inside.
        directory : str
            Folder of the files; created if missing. It must hold no file a ``samples`` search would read.
        num_samples : int, optional
            Rows per file. Default: as many as the mixture of a ``samples`` search is fitted on.

        Returns
        -------
        list[str]
            The paths of the files, in leaf order.

        Raises
        ------
        ValueError
            If the search has no points (``prior``, ``samples``), has no transform or covers a subset of the
            sampling basis; if ``directory`` already holds sample files; if a source was seeded with
            ``fallback_spread`` (its file would not hold what the others do); if the forward transform gives
            non-finite values. Nothing is written in any of these cases.
        """
        if self.search_type not in ("catalog", "point_estimate"):
            raise ValueError(
                f"write_seed_samples writes the walkers scattered around the points of a catalog or point_estimate "
                f"search; the search of branch {self.branch_name} is '{self.search_type}'"
            )
        if self.transform is None or len(self.parameters_searched) != len(self.sampling_basis):
            raise ValueError(
                f"write_seed_samples of branch {self.branch_name} needs a transform and every sampling parameter "
                "searched: a file holds whole rows of the waveform basis"
            )
        present = []
        if os.path.isdir(directory):
            present = sorted(name for name in os.listdir(directory) if name.split(".")[-1] in SAMPLE_FILE_EXTENSIONS)
        if present:
            raise ValueError(
                f"{directory} already holds sample files ({present}), which a samples search would read as sources: "
                "give an empty folder"
            )

        # * (num_samples, num_leaves, num_dim): the cold chain of the seeding
        draws = self.generate_initial_draws(curr=curr, num_walkers=int(num_samples), betas=np.ones(1), priors=priors)[0]
        if isinstance(self.spread, str) and self.fallback_leaves:
            raise ValueError(
                f"The information matrix of branch {self.branch_name} failed for the sources {self.fallback_leaves}, "
                "which were drawn with fallback_spread: no file is written. Their files would not hold what the "
                "others do."
            )
        labels = None
        if self.search_type == "catalog":
            labels = sorted(getattr(curr.general_info, "catalogue", {}).get(self.catalog_source_name, {}).keys())
            labels = labels if len(labels) == draws.shape[1] else None  # the catalogue was read from elsewhere
        subset_inds = self.get_subset_inds(curr=curr, priors=priors)
        if subset_inds is not None:
            draws = draws[:, subset_inds]
            labels = None if labels is None else [labels[index] for index in subset_inds]

        num_leaves = draws.shape[1]
        width = max(3, len(str(num_leaves - 1)))
        files = []
        for leaf in range(num_leaves):
            walkers = draws[:, leaf]
            rows = np.asarray(self.transform.both_transforms(walkers), dtype=float)
            if not np.all(np.isfinite(rows)):
                raise ValueError(
                    f"The forward transform of branch {self.branch_name} gives non-finite values for source {leaf}: "
                    "no file is written"
                )
            # * what a samples search reads back from the file, against what was drawn
            error = self.transform_to_sampling_basis(rows) - walkers
            for ind, period in (self.periodic or {}).items():
                error[:, ind] = (error[:, ind] + period / 2) % period - period / 2
            spread = walkers.std(axis=0)
            error = float(np.max(np.abs(error) / np.where(spread > 0, spread, 1.0)))
            name = f"{self.branch_name}_{leaf:0{width}d}"
            if labels is not None:
                name += f"_source_{labels[leaf]}"
            files.append((os.path.join(directory, f"{name}.npy"), rows, error))

        os.makedirs(directory, exist_ok=True)
        for path, rows, error in files:
            np.save(path, rows)
            report = (
                f"Wrote {rows.shape[0]} seed samples of {self.branch_name} to {path} "
                f"(round trip to the sampling basis within {error:.1e} of their spread)"
            )
            if error > ROUND_TRIP_TOLERANCE:
                logger.warning(
                    f"{report}: the round trip is not exact, a samples search will not read these walkers back as "
                    "they were drawn"
                )
            else:
                logger.info(report)
        return [path for path, _, _ in files]

    def get_subset_inds(self, curr: CurrentInfoGlobalFit, **kwargs) -> typing.Optional[np.ndarray]:
        """
        Returns the subset of indices to use for the initial draws, based on the provided keyword arguments.
        This method can be overridden in subclasses to implement specific logic for determining the subset of indices.
        """
        return None

    def populate_state(self,
                        curr: CurrentInfoGlobalFit,
                        state: GFState,
                        betas: typing.Union[np.ndarray, list[float]],
                        **kwargs
                        ):
        """
        Populates the state with the initial draws for the walkers.
        """
        coords = state.branches_coords[self.branch_name]
        _, num_walkers, num_leaves_max, _ = coords.shape

        draws = self.generate_initial_draws(curr=curr, num_walkers=num_walkers, betas=betas, num_leaves_max=num_leaves_max, **kwargs)

        subset_inds = self.get_subset_inds(curr=curr, **kwargs)

        if subset_inds is not None:
            draws = draws[:, :, subset_inds, :]

        if draws.shape[2] > num_leaves_max:
            raise ValueError(
                f"The {self.search_type} search provides {draws.shape[2]} sources, but branch {self.branch_name} "
                f"has nleaves_max={num_leaves_max}. Increase nleaves_max or pass subset_inds."
            )

        for leaf in range(draws.shape[2]):
            coords[:, :, leaf, :] = draws[:, :, leaf, :]
            state.branches_inds[self.branch_name][:, :, leaf] = True

    def catalog_truths(self, curr: CurrentInfoGlobalFit) -> np.ndarray:
        """The catalog values of the sources this interface seeds (sampling basis, periodic wrapped).

        The truths of the diagnostic plots. Set when the run is built, not while seeding, so a restart (which
        does not seed) keeps them. Reads ``curr.general_info`` (catalogue, data start).
        """
        truths = self.get_catalog_values(curr)
        subset_inds = self.get_subset_inds(curr=curr)
        return truths if subset_inds is None else truths[subset_inds]

class MBHBSearchInterface(BaseSearchInterface):

    @property
    def branch_name(self):
        return "mbh"

    @property
    def catalog_source_name(self) -> str:
        """
        Returns the catalog source name for the specific source type.
        """
        return "MBHB"

    @property
    def physical_parameters(self) -> list[str]:
        """
        Returns the list of physical parameters for the MBHB source type.
        """
        return [
            "PrimaryMassSSBFrame",
            "SecondaryMassSSBFrame",
            "PrimarySpinCompZ",
            "SecondarySpinCompZ",
            "LuminosityDistance",
            "PhaseReferenceSourceFrame",
            "InclinationAngle",
            "PolarisationAngle",
            "RightAscension",
            "Declination",
            "TimeCoalescencePhenomTPHMSSBFrame"
        ]

    def unpack_catalog_entries(self, catalog_entry: dict, curr: CurrentInfoGlobalFit) -> np.ndarray:
        """
        Unpacks the catalog entries for the specific source type.
        """
        m1 = float(catalog_entry["PrimaryMassSSBFrame"])
        m2 = float(catalog_entry["SecondaryMassSSBFrame"])
    
        # Ensure m1 >= m2
        if m2 > m1:
            m1, m2 = m2, m1
    
        s1z = float(catalog_entry["PrimarySpinCompZ"])
        s2z = float(catalog_entry["SecondarySpinCompZ"])
        dist = float(catalog_entry["LuminosityDistance"])
        phi_ref = float(catalog_entry["PhaseReferenceSourceFrame"]) % (2 * np.pi)
        iota = float(catalog_entry["InclinationAngle"])
    
        # Sky coordinates: catalogue is ICRS
        ra = float(catalog_entry["RightAscension"]) % (2 * np.pi)
        dec = float(catalog_entry["Declination"])
        psi = float(catalog_entry["PolarisationAngle"]) % (2 * np.pi)  # ensure polarization is within [0, 2*pi]
        t_ssb = float(catalog_entry["TimeCoalescencePhenomTPHMSSBFrame"])

        return np.array([m1, m2, s1z, s2z, dist, phi_ref, iota, psi, ra, dec, t_ssb])

class EMRISearchInterface(BaseSearchInterface):

    @property
    def branch_name(self):
        return "emri"

    @property
    def catalog_source_name(self) -> str:
        """
        Returns the catalog source name for the specific source type.
        """
        return "EMRI"

    @property
    def physical_parameters(self) -> list[str]:
        """
        Returns the list of physical parameters for the EMRI source type.
        """
        return [
            "PrimaryMassSSBFrame",
            "SecondaryMassSSBFrame",
            "PrimarySpinParameter",
            "SemiLatusRectum",
            "Eccentricity",
            "InclinationAngle",
            "LuminosityDistance",
            "PolarAnglePrimarySpin",
            "AzimuthalAnglePrimarySpin",
            "AzimuthalPhase",
            "PolarPhase",
            "RadialPhase",
            "RightAscension",
            "Declination",
        ]

    def unpack_catalog_entries(self, catalog_entry: dict, curr: CurrentInfoGlobalFit) -> np.ndarray:
        """
        Unpacks the catalog entries for the specific source type.
        """
        m1 = float(catalog_entry["PrimaryMassSSBFrame"])
        m2 = float(catalog_entry["SecondaryMassSSBFrame"])
        a = float(catalog_entry["PrimarySpinParameter"])
        p0 = float(catalog_entry["SemiLatusRectum"])
        e0 = float(catalog_entry["Eccentricity"])
        xI0= float(np.cos(catalog_entry['InclinationAngle']))
        dist = float(catalog_entry["LuminosityDistance"]) * 1e-3  # Mpc -> Gpc (the EMRI output basis is in Gpc)
        ra = float(catalog_entry["RightAscension"]) % (2 * np.pi)
        dec = float(catalog_entry["Declination"])
        qK = float(catalog_entry["PolarAnglePrimarySpin"]) % np.pi
        phiK = float(catalog_entry["AzimuthalAnglePrimarySpin"]) % (2 * np.pi)
        Phi_phi0 = float(catalog_entry["AzimuthalPhase"]) % (2 * np.pi)
        Phi_r0 = float(catalog_entry["RadialPhase"]) % (2 * np.pi)
        Phi_theta0 = float(catalog_entry["PolarPhase"]) % (2 * np.pi)

        return np.array([m1, m2, a, p0, e0, xI0, dist, qK, phiK, Phi_phi0, Phi_theta0, Phi_r0, ra, dec])

class GBSearchInterface(BaseSearchInterface):

    """
    Search interface for GB sources.

    A ``point_estimate`` search seeds from the rows of a catalogue table at ``search_path``, such as the galaxy
    search's ``gb_candidates.hdf5`` (``read_samples_from_file``). The injection catalogue holds the GB population as
    one entry of arrays, so a ``catalog`` search cannot seed GBs. The STFT GB computations take the parameters at the
    catalogue's reference epoch (their ``t_ref``), so STFT runs need ``evolve_to_data_start=False``.

    Attributes
    ----------
    evolve_to_data_start: bool
        If True, when seeding from the catalog values evolve the source parameters to the start of the data segment using the provided evolution function. If False, use the catalog values directly without evolution.
    reference_time: float or None
        The epoch of the GB kernels' parameters (``t_ref``); ``None`` takes the mojito catalogue epoch.
        The STFT GB computations do not use it.
    seed_phase_copies: bool
        If True, the walkers scattered around a point (``catalog``, ``point_estimate``, ``samples``) are spread over
        the four copies of (phi0, psi) where the template is the same, (phi0, psi), (phi0, psi + pi),
        (phi0 + pi, psi + pi/2) and (phi0 + pi, psi + 3 pi/2), each with probability 1/4; it needs phi0 and psi
        among the periodic columns. If False, every walker starts in the copy of its point. The L2D GB block sets it.
    """

    # The search types whose walkers scatter around a point, which seed_phase_copies spreads over the copies
    PHASE_COPY_SEARCH_TYPES = ("catalog", "point_estimate", "samples")

    def __init__(self, evolve_to_data_start: bool = True, reference_time: typing.Optional[float] = None,
                 seed_phase_copies: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.evolve_to_data_start = evolve_to_data_start
        self.reference_time = reference_time
        self.seed_phase_copies = bool(seed_phase_copies)
        if self.seed_phase_copies:
            # (column, period) of phi0 and of psi in the sampling basis
            self._phase_columns = []
            for name in ("phi0", "psi"):
                column = list(self.sampling_basis).index(name) if name in self.sampling_basis else None
                if column is None or self.periodic is None or column not in self.periodic:
                    raise ValueError(
                        f"seed_phase_copies needs {name} as a periodic column of the {self.branch_name} branch's "
                        f"sampling basis {list(self.sampling_basis)}"
                    )
                self._phase_columns.append((column, float(self.periodic[column])))

    def generate_initial_draws(self, curr: CurrentInfoGlobalFit, num_walkers: int,
                               betas: typing.Union[np.ndarray, list[float]],
                               num_leaves_max: typing.Optional[int] = None, **kwargs) -> np.ndarray:
        """The base class's draws; with ``seed_phase_copies`` the scattered draws spread over the four copies."""
        draws = super().generate_initial_draws(curr, num_walkers, betas, num_leaves_max=num_leaves_max, **kwargs)
        if not self.seed_phase_copies or self.search_type not in self.PHASE_COPY_SEARCH_TYPES:
            return draws
        (phi0_column, phi0_period), (psi_column, psi_period) = self._phase_columns
        # * drawn after the scatter, so the scatter is the same as without the switch and only the phases move
        phase_copy = np.random.rand(*draws.shape[:-1]) < 0.5
        psi_copy = np.random.rand(*draws.shape[:-1]) < 0.5
        draws[..., phi0_column], draws[..., psi_column] = self.phase_copies(
            draws[..., phi0_column], draws[..., psi_column], phase_copy, psi_copy, phi0_period, psi_period)
        shares = np.bincount((2 * phase_copy + psi_copy).ravel(), minlength=4) / phase_copy.size
        logger.info(f"Seeded the {self.branch_name} walkers at the four copies of (phi0, psi), shares "
                    + ", ".join(f"{share:.3f}" for share in shares))
        return draws

    @staticmethod
    def phase_copies(phi0, psi, phase_copy, psi_copy, phi0_period=2.0 * np.pi, psi_period=2.0 * np.pi):
        """(phi0, psi) moved to the copy (phi0 + pi, psi + pi/2) where ``phase_copy`` is set and by psi + pi where
        ``psi_copy`` is set, wrapped into [0, period); the template is the same at the four copies. With a psi
        period of pi the psi + pi move maps a point to itself."""
        phi0 = np.mod(phi0 + np.pi * phase_copy, phi0_period)
        psi = np.mod(psi + 0.5 * np.pi * phase_copy + np.pi * psi_copy, psi_period)
        return phi0, psi

    @property
    def branch_name(self):
        return "gb"

    @property
    def catalog_source_name(self) -> str:
        """
        Returns the catalog source name for the specific source type.
        """
        return "GB"

    @property
    def allowed_search_types(self) -> list[str]:
        """
        Returns the allowed search types for the GB source type. These include the result of the iterative subtraction algorithm.
        """
        return super().allowed_search_types + ["iterative_subtraction"]

    @property
    def physical_parameters(self) -> list[str]:
        """
        Returns the list of physical parameters for the GB source type.
        """
        return [
            "Amplitude",
            "GW22FrequencySSBFrame",
            "GW22FrequencyDerivativeSourceFrame",
            "TrueAnomaly",
            "InclinationAngle",
            "PolarisationAngle",
            "RightAscension",
            "Declination",
        ]
    
    def unpack_catalog_entries(self, catalog_entry: dict, curr: CurrentInfoGlobalFit) -> np.ndarray:
        """
        Unpacks the catalog entries for the specific source type.
        """
        amp = float(catalog_entry["Amplitude"])
        f0 = float(catalog_entry["GW22FrequencySSBFrame"])
        fdot = float(catalog_entry["GW22FrequencyDerivativeSourceFrame"])
        phi0 = float(catalog_entry["TrueAnomaly"]) % (2 * np.pi)
        iota = float(catalog_entry["InclinationAngle"])
        psi = float(catalog_entry["PolarisationAngle"]) % (2 * np.pi)  # ensure polarization is within [0, 2*pi]
        ra = float(catalog_entry["RightAscension"]) % (2 * np.pi)
        dec = float(catalog_entry["Declination"])

        if self.evolve_to_data_start:
            from ..sources.utils import evolve_galactic_binary

            t_start = float(catalog_entry["TimeReferenceSSBFrame"])
            t_end = curr.general_info.data_t0
            f0, fdot, phi0 = evolve_galactic_binary(t_start, t_end, f0, fdot, phi0)

        return np.array([amp, f0, fdot, phi0, iota, psi, ra, dec])

    def get_subset_inds(self, curr: CurrentInfoGlobalFit, **kwargs) -> typing.Optional[np.ndarray]:
        """
        Returns the indices of the subset of sources to be used in the current fit. This is currently used only for the iterative subtraction search type, 
        to initialize leaves from the catalog values only for the candidates that were resolved in the iterative subtraction algorithm.
        """

        if self.search_type == "iterative_subtraction":
            iteratively_resolved_population = np.load(self.search_path, allow_pickle=True)
            frequencies = iteratively_resolved_population["Frequency"]
                        
            in_band = (frequencies > curr.source_info[self.branch_name].f0_lims[0]) & (frequencies < curr.source_info[self.branch_name].f0_lims[1])
            logger.info(f"Keeping {np.sum(in_band)} out of {len(iteratively_resolved_population)} iteratively resolved {self.catalog_source_name} sources within the band limits {curr.source_info[self.branch_name].f0_lims[0]} - {curr.source_info[self.branch_name].f0_lims[1]}")
            iteratively_resolved_population = iteratively_resolved_population[in_band]
            subset_inds = np.array([int(name.split('_')[1]) for name in iteratively_resolved_population["Name"]])

            logger.info(f"Injecting {len(subset_inds)} {self.catalog_source_name} sources from iteratively resolved population.")

            return subset_inds

        else:
            return None

class VGBSearchInterface(GBSearchInterface):
    """
    Search interface for VGB sources.

    evolve_to_data_start: bool
        If True, when seeding from the catalog values evolve the source parameters to the start of the data segment using the provided evolution function. If False, use the catalog values directly without evolution.
    """

    @property
    def branch_name(self):
        return "vgb"

    @property
    def catalog_source_name(self) -> str:
        """
        Returns the catalog source name for the specific source type.
        """
        return "VGB"

def sobhb_catalogue_to_gwtf_basis(
    catalogue_entry: dict, delta_t: float = 0.0, phase_at_coalescence: bool = False
) -> np.ndarray:
    """One Mojito SOBHB catalogue entry in the ``GWTF_generator`` waveform basis.

    ``[m1, m2, s1, s2, dist [Gpc], iota, f0, phase, psi, ra, dec]``, the output basis of erebor-priors
    ``SOBHBPrior``. Masses are reordered so that ``m1 >= m2`` (spins follow); the catalogue
    ``GW22FrequencySSBFrame`` is evolved by ``delta_t`` seconds (reference epoch -> data start) with
    :func:`~lisatools.sources.utils.evolve_sobhb`. The catalogue ``TrueAnomaly`` (orbital phase where
    ``f == GW22FrequencySSBFrame``) is mapped to the coalescence phase
    (:func:`~lisatools.sources.utils.sobhb_coalescence_phase`) and, unless ``phase_at_coalescence``, on to
    ``phi_0``, the orbital phase at the evolved ``f0`` (:func:`~lisatools.sources.utils.sobhb_reference_phase`).
    Mojito / TD convention throughout.

    Args:
        catalogue_entry: catalogue parameters of one SOBHB source.
        delta_t: time (s) from the catalogue reference epoch to the data start (gwtf t=0).
        phase_at_coalescence: the phase column is ``phi_coal`` (True) or ``phi_0`` (False, default); must
            match the waveforms' ``phase_at_coalescence``.
    """
    from ..sources.utils import evolve_sobhb, sobhb_coalescence_phase, sobhb_reference_phase

    m1 = float(catalogue_entry["PrimaryMassSSBFrame"])
    m2 = float(catalogue_entry["SecondaryMassSSBFrame"])
    s1 = float(catalogue_entry["PrimarySpinCompZ"])
    s2 = float(catalogue_entry["SecondarySpinCompZ"])
    if m2 > m1:
        m1, m2, s1, s2 = m2, m1, s2, s1

    dist = float(catalogue_entry["LuminosityDistance"]) * 1e-3  # Mpc -> Gpc
    iota = float(catalogue_entry["InclinationAngle"])
    f_ref = float(catalogue_entry["GW22FrequencySSBFrame"])
    f0 = evolve_sobhb(0.0, delta_t, m1, m2, s1, s2, f_ref) if delta_t != 0.0 else f_ref

    phase = sobhb_coalescence_phase(m1, m2, s1, s2, f_ref, float(catalogue_entry["TrueAnomaly"]))
    if not phase_at_coalescence:
        phase = sobhb_reference_phase(m1, m2, s1, s2, f0, phase)  # phi_coal -> phi_0 at the data start

    psi = float(catalogue_entry["PolarisationAngle"]) % (2 * np.pi)
    ra = float(catalogue_entry["RightAscension"]) % (2 * np.pi)
    dec = float(catalogue_entry["Declination"])

    return np.array([m1, m2, s1, s2, dist, iota, f0, phase, psi, ra, dec])


class SOBHBSearchInterface(BaseSearchInterface):
    """
    Search interface for SOBHB sources.

    Args
    ----
    evolve_to_data_start: bool
        If True, when seeding from the catalog values evolve the source parameters to the start of the data segment using the provided evolution function. If False, use the catalog values directly without evolution.
    phase_at_coalescence: bool
        The phase the seeds carry: the coalescence phase (True) or ``phi_0``, the orbital phase at the data start
        (False, default). Must match the waveforms' ``phase_at_coalescence`` (the SOBBH block sets all of them).
    """

    def __init__(self, evolve_to_data_start: bool = True, phase_at_coalescence: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.evolve_to_data_start = evolve_to_data_start
        self.phase_at_coalescence = phase_at_coalescence

    @property
    def branch_name(self):
        return "sobbh"

    @property
    def catalog_source_name(self) -> str:
        """
        Returns the catalog source name for the specific source type.
        """
        return "SOBHB"

    @property
    def physical_parameters(self) -> list[str]:
        """
        Returns the list of physical parameters for the SOBHB source type.
        """
        return [
            "PrimaryMassSSBFrame",
            "SecondaryMassSSBFrame",
            "PrimarySpinCompZ",
            "SecondarySpinCompZ",
            "LuminosityDistance",
            "InclinationAngle",
            "GW22FrequencySSBFrame",
            "TrueAnomaly",
            "PolarisationAngle",
            "RightAscension",
            "Declination"
        ]

    def unpack_catalog_entries(self, catalog_entry: dict, curr: CurrentInfoGlobalFit) -> np.ndarray:
        """
        Unpacks the catalog entries into the GWTF_generator basis
        ``m1, m2, s1, s2, dist [Gpc], iota, f0, phase, psi, ra, dec``.

        ``phase`` is mapped from the catalogue ``TrueAnomaly`` (orbital phase where ``f == GW22FrequencySSBFrame``)
        to ``phi_0`` at the data start, or to the coalescence phase with ``phase_at_coalescence`` (mojito / TD
        convention).
        """
        delta_t = 0.0
        if self.evolve_to_data_start:
            delta_t = curr.general_info.data_t0 - float(catalog_entry["TimeReferenceSSBFrame"])
        return sobhb_catalogue_to_gwtf_basis(catalog_entry, delta_t, self.phase_at_coalescence)

class NoiseSearchInterface(BaseSearchInterface):
    """
    Search interface for noise-only searches.
    """

    @property
    def branch_name(self):
        return "psd"

    @property
    def catalog_source_name(self) -> str:
        """
        Returns the catalog source name for the specific source type.
        """
        return "NOISE"

    @property
    def physical_parameters(self) -> list[str]:
        """
        Returns the list of physical parameters for the noise-only source type.
        """
        return ["S_oms", "S_tm"]

    def unpack_catalog_entries(self, catalog_entry: dict, curr: CurrentInfoGlobalFit) -> np.ndarray:
        raise NotImplementedError("NoiseSearchInterface does not support catalog entries.")

class GalacticForegroundSearchInterface(NoiseSearchInterface):
    """
    Search interface for galactic foreground searches.
    """

    @property
    def branch_name(self):
        return "galfor"

    @property
    def catalog_source_name(self) -> str:
        """
        Returns the catalog source name for the specific source type.
        """
        raise ValueError("GalacticForegroundSearchInterface does not support catalog entries.")

    @property
    def physical_parameters(self) -> list[str]:
        """
        Returns the list of physical parameters for the galactic foreground source type.
        """
        return ["A", "alpha_gal", "f1", "fknee", "f2"]