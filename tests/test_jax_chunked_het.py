"""The chunked-heterodyne likelihood in JAX, against the C++ one.

The JAX functions of lisatools take the source as an argument. The source here is written in this file,
and a small package "jaxtest" is made around it in the way that GBGPU and BBHx do it. The C++ numbers
are those of GBGPU.
"""
import copy
import importlib.util
import pickle
import unittest
import warnings

import numpy as np

needs = unittest.skipUnless(
    importlib.util.find_spec("gbgpu") and importlib.util.find_spec("jax"), "needs gbgpu and jax")

DT, NF, NT = 10.0, 128, 256
LAYER_DF = 1.0 / (2.0 * NF * DT)
T_START = 15778800.0                  # half a year into the orbit file
GEOMETRY = dict(Nt_sub=64, n_pad=8, N_sparse=128)
#: Largest difference of an inner product, as a fraction of the norms of its two sides.
TOLERANCE = 1e-12


class Slots:
    """Data and inverse noise matrices of two walkers, as the kernels read them."""

    def __init__(self, data, invC):
        self.linear_data_arr, self.linear_psd_arr = [data.ravel()], [invC.ravel()]

    def __len__(self):
        return len(self.linear_data_arr)


class NarrowSlots(Slots):
    """The data of each slot hold five layers only, the first of which is ``slab_min_f``."""

    def __init__(self, data, invC, slab_min_f):
        super().__init__(data, invC)
        self.band_slab_Nf, self.slab_min_f = data.shape[2], np.asarray(slab_min_f, dtype=np.int32)


class MirrorSlots(NarrowSlots):
    """And the noise is read from the whole band of walker ``psd_row_index``."""

    def __init__(self, data, invC, slab_min_f, rows):
        super().__init__(data, invC, slab_min_f)
        self.psd_row_index = np.asarray(rows, dtype=np.int32)


def make_classes():
    """The computation class of "jaxtest", and its backend."""
    import jax.numpy as jnp
    from gpubackendtools import Globals
    from lisatools.chunked_het import WDMComputationsBase
    from lisatools.cutils import LISAToolsBackend, LISAToolsBackendMethods
    from lisatools.jax.backend import JaxBackend, fill_table, jax_methods
    from lisatools.jax.response.base import JaxAmpPhaseSource
    from lisatools.jax.wdm.computation_group import WDMHetComputationGroupJAX

    class Chirp(JaxAmpPhaseSource):
        """The same signal as in GBGPU, written in another way."""

        n_params = 9

        def __init__(self, t_ref):
            self.t_ref = t_ref

        def amplitude(self, t, p):
            return p[0] * (1.0 + 2.0 / 3.0 * p[2] / p[1] * (t - self.t_ref))

        def phase(self, t, p):
            tau = t - self.t_ref
            return 2.0 * jnp.pi * tau * (p[1] + tau * (p[2] / 2.0 + tau * p[3] / 6.0)) - p[4]

    class Group(WDMHetComputationGroupJAX):
        _source_cls = Chirp
        gb_wdm_het_get_ll = WDMHetComputationGroupJAX.wdm_het_get_ll
        gb_wdm_het_swap_ll = WDMHetComputationGroupJAX.wdm_het_swap_ll
        gb_wdm_het_fill_global = WDMHetComputationGroupJAX.wdm_het_fill_global
        gb_wdm_het_get_ll_grad = WDMHetComputationGroupJAX.wdm_het_get_ll_grad
        gb_wdm_het_swap_ll_grad = WDMHetComputationGroupJAX.wdm_het_swap_ll_grad
        gb_wdm_het_hessian = WDMHetComputationGroupJAX.wdm_het_hessian

    class JaxTest(JaxBackend, LISAToolsBackend):
        _name = "jaxtest_jax"

        def __init__(self):
            table = fill_table(LISAToolsBackendMethods, "jaxtest", **jax_methods())
            JaxBackend.__init__(self, table)
            LISAToolsBackend.__init__(self, table)
            self.GBComputationGroupWrap = Group

    Globals().backends_manager.add_backends({"jaxtest_jax": JaxTest})

    class Computations(WDMComputationsBase):
        _BACKEND_PREFIX = "jaxtest"
        _FUSED_QUAD_KERNELS = _FSTAT_FOLD_KERNELS = True
        _FSTAT_ORBIT_CACHE_KERNELS = _PSD_MIRROR_KERNELS = True

    return Computations, Chirp


@needs
class JaxAgainstCppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gbgpu.gbcomps import GBWDMComputations
        from lisatools.detector import ESAOrbits
        from lisatools.domains import WDMSettings

        cls.JaxComputations, cls.Source = make_classes()
        orbits = ESAOrbits(force_backend="cpu")
        orbits._configure(t_arr=np.arange(-5e4, NF * NT * DT + 5e4, 1000.0) + T_START)
        cls.comps = {}
        for name, edge, tdi_type in (("cut", 20, "XYZ"), ("whole", 0, "XYZ"), ("cut", 20, "AET")):
            settings = WDMSettings(
                NF, NT, DT, t0=T_START, min_freq=3 * LAYER_DF, max_freq=40 * LAYER_DF,
                min_time=edge * NF * DT, max_time=(NT - edge) * NF * DT, force_backend="cpu")
            kwargs = dict(orbits=orbits, tdi_config="2nd generation", tdi_type=tdi_type, **GEOMETRY)
            cls.comps[name, tdi_type] = (
                GBWDMComputations(settings, T_START, force_backend="cpu", **kwargs),
                cls.JaxComputations(settings, T_START, force_backend="jax", **kwargs))

        rng = np.random.default_rng(3)
        # amplitude, f0, fdot, fddot, phi0, inclination, psi, longitude, latitude
        cls.params = np.array([
            [1e-21, 10.40 * LAYER_DF, 1e-15, 1e-25, 0.4, 0.9, 0.2, 1.0, 0.5],
            [2e-22, 20.95 * LAYER_DF, 1e-13, 0.0, 2.0, 1.5, 1.1, 3.0, -0.9],
            [1e-22, 31.05 * LAYER_DF, -3e-14, 0.0, 5.0, 2.8, 2.9, 5.5, 0.1]])
        # a signal that leaves its layer, and one whose layers stick out of the data
        cls.params = np.vstack([cls.params, [2e-22, 20.9 * LAYER_DF, 4e-10, 0, 1, 1, 1, 1, 1],
                                [2e-22, 39.9 * LAYER_DF, 0, 0, 1, 1, 1, 1, 1]])
        cls.remove = cls.params * (1.0 + 0.01 * rng.normal(size=cls.params.shape))
        cls.remove[1, 1] += 3 * LAYER_DF          # three layers away
        cls.index = np.array([1, 0, 1, 1, 0], dtype=np.int32)
        cls.noise = rng.normal(size=(2, 3, NF, NT))
        cls.scale = 1.0 + rng.uniform(size=(2, NF, NT))

    def slots(self, comp):
        """Noise plus the signals in two slots, and two different noise matrices."""
        ws = comp.wdm_settings
        box = np.s_[..., int(ws.ind_min_f):int(ws.ind_max_f) + 1, int(ws.ind_min_t):int(ws.ind_max_t) + 1]
        data = np.zeros((2, 3, NF, NT))
        comp.fill_global_wdm(self.params, data, data_index=self.index)
        size = np.abs(data).max()
        data = np.ascontiguousarray((data + size * self.noise)[box]) / size
        inverse = (np.array([[2.0, 0.3, 0.1], [0.3, 1.5, -0.2], [0.1, -0.2, 1.0]])[None, :, :, None, None]
                   * self.scale[:, None, None])[box]
        if comp.tdi_type != "XYZ":
            inverse = np.einsum("wccmn->wcmn", inverse)
        return Slots(data * size, np.ascontiguousarray(inverse / size ** 2))

    def assert_terms(self, name, native, jax, norm):
        error = np.abs(np.asarray(jax) - np.asarray(native)) / norm
        self.assertLess(error.max(), TOLERANCE, f"{name}: {native} {jax}")

    def compare(self, native, jax, holder, **kwargs):
        """All inner products of both backends."""
        where = dict(data_index=self.index, noise_index=self.index, **kwargs)
        terms = []
        for comp in (native, jax):
            comp.get_ll_wdm(self.params, holder, **where)
            terms.append([np.array(x) for x in (comp.d_h_out, comp.h_h_out, comp.d_h_im_out)])
        d_d = np.array([np.sum(d * d * np.abs(holder.linear_psd_arr[0]).max()) for d in
                        holder.linear_data_arr[0].reshape(2, -1)])[self.index]
        h_h = np.maximum(terms[0][1], 1e-300)
        self.assertTrue((terms[0][1] > 1.0).all(), terms[0][1])
        for name, norm, a, b in zip(("d_h", "h_h", "d_h_im"), (np.sqrt(d_d * h_h), h_h, np.sqrt(d_d * h_h)), *terms):
            self.assert_terms(name, a, b, norm)
        pairs = []
        for comp in (native, jax):
            pairs.append([np.array(x) for x in comp.get_swap_ll_wdm(self.params, self.remove, holder, **where)[2:]]
                         + [np.array(comp.d_h_add_im_out), np.array(comp.add_remove_im_out)])
        aa, rr = (np.maximum(pairs[0][i], 1e-300) for i in (2, 3))
        norms = (np.sqrt(d_d * aa), np.sqrt(d_d * rr), aa, rr, np.sqrt(aa * rr), np.sqrt(d_d * aa), np.sqrt(aa * rr))
        for name, norm, a, b in zip(("d_a", "d_r", "a_a", "r_r", "a_r", "d_a_im", "a_r_im"), norms, *pairs):
            self.assert_terms(name, a, b, norm)
        return terms[0]

    def test_inner_products(self):
        for (name, tdi_type), (native, jax) in self.comps.items():
            for half_width in (1, 3, 200):
                with self.subTest(grid=name, tdi_type=tdi_type, half_width=half_width):
                    self.compare(native, jax, self.slots(native), m_band_half_width=half_width)

    def test_narrow_and_shared_noise(self):
        native, jax = self.comps["cut", "XYZ"]
        slots, ws = self.slots(native), native.wdm_settings
        shape = (2, 3, int(ws.Nf_active), int(ws.Nt_active))
        data, inverse = slots.linear_data_arr[0].reshape(shape), slots.linear_psd_arr[0].reshape(2, *shape[1:2], *shape[1:])
        first = np.array([19, 8])                # of five layers; slot 1 loses a part of its signals
        cut = [np.s_[..., f - int(ws.ind_min_f):f - int(ws.ind_min_f) + 5, :] for f in first]
        narrow = np.stack([data[i][cut[i]] for i in range(2)])
        params, index = self.params, self.index
        try:
            self.params, self.index = params[[1, 0, 0, 1, 1]], np.array([0, 1, 1, 0, 0], dtype=np.int32)
            one = self.compare(native, jax, NarrowSlots(
                narrow, np.stack([inverse[1 - i][cut[i]] for i in range(2)]), first))
            two = self.compare(native, jax, MirrorSlots(narrow, inverse, first, [1, 0]))
            np.testing.assert_allclose(one[0], two[0], rtol=1e-12)
            fills = [np.zeros((2, 3, 5, shape[3])) for _ in range(2)]
            for comp, fill in zip((native, jax), fills):
                comp.fill_global_wdm(self.params, fill, data_index=self.index, band_slab_Nf=5, slab_min_f=first)
            np.testing.assert_allclose(fills[1], fills[0], rtol=0, atol=1e-9 * np.abs(fills[0]).max())
        finally:
            self.params, self.index = params, index

    def test_templates(self):
        """A pixel agrees less well than an inner product: one rounded phase is seen alone."""
        factors = np.array([1.0, -1.0, 0.5, 1.0, 2.0])
        for (name, _), (native, jax) in list(self.comps.items())[:2]:
            ws = native.wdm_settings
            for shape in ((2, 3, NF, NT), (2, 3, int(ws.Nf_active), int(ws.Nt_active))):
                with self.subTest(grid=name, shape=shape):
                    fills = [np.full(shape, 1e-23) for _ in range(2)]
                    for comp, fill in zip((native, jax), fills):
                        comp.fill_global_wdm(self.params, fill, data_index=self.index, factors=factors)
                    self.assertGreater(np.abs(fills[0]).max(), 1e-22)
                    np.testing.assert_allclose(fills[1], fills[0], rtol=0, atol=1e-9 * np.abs(fills[0]).max())

    def test_one_data_set(self):
        """The functions for JAX users, with everything as an argument."""
        import jax
        import jax.numpy as jnp
        from lisatools.jax.wdm.chunked_het import wdm_het_fill_global_jax, wdm_het_get_ll_jax, wdm_het_swap_ll_jax
        from lisatools.jax.wdm.fast_inner_heterodyne import chunk_fd_to_wdm_jax, fast_wdm_inner_heterodyne_jax
        from lisatools.jax.response.projection import get_sky_vectors

        native, comp = self.comps["cut", "XYZ"]
        ws, holder = native.wdm_settings, self.slots(native)
        nfa, nta = int(ws.Nf_active), int(ws.Nt_active)
        data = holder.linear_data_arr[0].reshape(2, 3, nfa, nta)[0]
        invC = holder.linear_psd_arr[0].reshape(2, 3, 3, nfa, nta)[0]
        *chunks, window = comp._geometry_kernel_args()
        source = self.Source(T_START)
        grid = dict(Nf=NF, Nt=NT, Nt_sub=64, N_sparse=128, dt=DT, T_chunk=comp.T_chunk,
                    tukey_alpha=comp.resolved_tukey_alpha)
        box = dict(ind_min_f=int(ws.ind_min_f), ind_min_t=int(ws.ind_min_t), Nf_active=nfa, Nt_active=nta)
        args = (data, invC, *chunks, source, comp.cpp_orbits, comp.cpp_tdi_config, window)
        native.get_ll_wdm(self.params, holder, m_band_half_width=NF)
        # all layers, and under the jit of the caller
        def terms(p):
            return wdm_het_get_ll_jax(p, *args, **grid, **box)
        for function in (terms, jax.jit(terms)):
            d_h, h_h = function(jnp.asarray(self.params))
            np.testing.assert_allclose(h_h, native.h_h_out, rtol=TOLERANCE)
            np.testing.assert_allclose(d_h, native.d_h_out, rtol=0, atol=1e-9)
        swap = wdm_het_swap_ll_jax(self.params, self.params, *args, **grid, **box)
        np.testing.assert_allclose(swap[4][:3], native.h_h_out[:3], rtol=1e-6)
        fill = wdm_het_fill_global_jax(self.params[:1], np.ones(1), *args[2:], m_band_half_width=1, **grid)
        expected = np.zeros((3, NF, NT))
        native.fill_global_wdm(self.params[:1], expected)
        np.testing.assert_allclose(fill, expected, rtol=0, atol=1e-9 * np.abs(expected).max())

        # A chunk in the middle again, by way of its whole Fourier grid and the transform of lisatools.
        p, j = jnp.asarray(self.params[0]), 2
        chunk, _ = fast_wdm_inner_heterodyne_jax(
            chunks[0][j], comp.T_chunk, 128, NF * 64, p, source, comp.cpp_orbits, comp.cpp_tdi_config,
            *get_sky_vectors(p, source), tukey_alpha=comp.resolved_tukey_alpha)
        whole = chunk_fd_to_wdm_jax(chunk, window, NF, 64, DT)
        kept, start = slice(int(chunks[1][j]), int(chunks[2][j])), int(chunks[3][j])
        np.testing.assert_allclose(
            whole[:, 9:12, kept], expected[:, 9:12, start:start + kept.stop - kept.start],
            rtol=0, atol=1e-9 * np.abs(expected).max())

    def test_gradient_and_second_derivatives(self):
        """Against differences of the C++ log-likelihood, each step a small part of an error bar."""
        native, comp = self.comps["cut", "XYZ"]
        holder, params, index = self.slots(native), self.params[:3], self.index[:3]
        gradient = np.asarray(comp.get_ll_grad_wdm(params, holder, data_index=index, noise_index=index))
        second = np.asarray(comp.hessian_wdm(params, holder, data_index=index, noise_index=index))
        np.testing.assert_allclose(second, second.swapaxes(1, 2), rtol=1e-6, atol=0)
        step = 0.01 / np.sqrt(np.abs(np.einsum("bii->bi", second)))

        def log_like(c, p):
            return np.array(c.get_ll_wdm(p, holder, data_index=index, noise_index=index))

        for i in range(9):
            def moved(k):
                p = params.copy()
                p[:, i] += k * step[:, i]
                return p
            by_hand = (8 * (log_like(native, moved(1)) - log_like(native, moved(-1)))
                       - log_like(native, moved(2)) + log_like(native, moved(-2))) / 12
            size = np.abs(gradient * step).max(axis=1)
            np.testing.assert_allclose(gradient[:, i] * step[:, i], by_hand, rtol=0, atol=1e-6 * size.max(),
                                       err_msg=f"parameter {i}")
            ups, downs = (np.asarray(comp.get_ll_grad_wdm(moved(k), holder, data_index=index, noise_index=index))
                          for k in (1, -1))
            np.testing.assert_allclose(second[:, i] * step * step[:, i, None], (ups - downs) * step / 2,
                                       rtol=0, atol=1e-7, err_msg=f"parameter {i}")

    def test_the_information_matrix(self):
        """With a template as data and no noise, minus the second derivatives are the information matrix."""
        native, comp = self.comps["cut", "XYZ"]
        ws, holder = native.wdm_settings, self.slots(native)
        data = np.zeros((2, 3, int(ws.Nf_active), int(ws.Nt_active)))
        native.fill_global_wdm(self.params[:1], data)
        holder = Slots(data, holder.linear_psd_arr[0])
        gradient, second = (np.asarray(f(self.params[:1], holder))[0]
                            for f in (comp.get_ll_grad_wdm, comp.hessian_wdm))
        sigma = 1.0 / np.sqrt(-np.diag(second))
        information, by_jax = (np.asarray(c.information_matrix(self.params[:1], holder, param_eps=0.003 * sigma))[0]
                               for c in (native, comp))
        np.testing.assert_allclose(by_jax * np.outer(sigma, sigma), information * np.outer(sigma, sigma),
                                   rtol=0, atol=1e-6)
        np.testing.assert_allclose(-second * np.outer(sigma, sigma), information * np.outer(sigma, sigma),
                                   rtol=0, atol=1e-3)
        np.testing.assert_allclose(gradient * sigma, 0.0, atol=1e-9 * np.sqrt(native.get_ll_wdm(self.params[:1], holder)[0]))
        metric = np.asarray(comp.hessian_wdm(self.params[:1], holder, psd_fix=True))[0]
        np.testing.assert_allclose(metric * np.outer(sigma, sigma), -second * np.outer(sigma, sigma), rtol=0, atol=1e-6)
        self.assertGreater(np.linalg.eigvalsh(metric * np.outer(sigma, sigma)).min(), 0.0)

    def test_gradients_of_a_pair(self):
        """By the source to add and by the one to remove."""
        _, comp = self.comps["cut", "XYZ"]
        holder = self.slots(comp)
        add, remove = self.params[:3], self.remove[:3]
        by_add, by_remove = (np.asarray(g) for g in comp.get_swap_ll_grad_wdm(add, remove, holder))

        def value(a, r):
            _, _, d_a, d_r, aa, rr, ar = comp.get_swap_ll_wdm(a, r, holder)
            return d_a - ar - 0.5 * aa, d_r - ar - 0.5 * rr

        for i, step in ((0, 1e-26), (4, 1e-4), (8, 1e-5)):
            def moved(p, k):
                p = p.copy()
                p[:, i] += k * step
                return p
            for k, (by_jax, here) in enumerate((
                    (by_add, lambda s: value(moved(add, s), remove)[0]),
                    (by_remove, lambda s: value(add, moved(remove, s))[1]))):
                np.testing.assert_allclose(by_jax[:, i], (here(1) - here(-1)) / (2 * step), rtol=1e-4,
                                           err_msg=f"parameter {i}, side {k}")

    def test_ecliptic_sky_positions(self):
        """The old conversion to ICRS coordinates works the same in all methods."""
        if importlib.util.find_spec("astropy") is None:
            self.skipTest("needs astropy")
        from lisatools.response.directresponse import ecliptic_to_icrs

        converted = self.params.copy()
        converted[:, 7], converted[:, 8] = ecliptic_to_icrs(self.params[:, 7], self.params[:, 8])
        holder = self.slots(self.comps["cut", "XYZ"][0])
        for comp in self.comps["cut", "XYZ"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                old = [np.asarray(x) for x in (
                    comp.get_ll_wdm(self.params, holder, convert_to_ra_dec=True),
                    *comp.get_swap_ll_wdm(self.params, self.params, holder, convert_to_ra_dec=True))]
            new = [np.asarray(x) for x in (
                comp.get_ll_wdm(converted, holder), *comp.get_swap_ll_wdm(converted, converted, holder))]
            for a, b in zip(old, new):
                np.testing.assert_array_equal(a, b)

    def test_what_is_missing_says_so(self):
        native, comp = self.comps["cut", "XYZ"]
        holder = self.slots(native)
        for call in (native.get_ll_grad_wdm, native.hessian_wdm,
                     lambda p, h: native.get_swap_ll_grad_wdm(p, p, h), comp.get_fstat_ll_wdm):
            with self.assertRaisesRegex(NotImplementedError, "not available in the backend"):
                call(self.params[:1], holder)

    def test_a_copy_computes_the_same(self):
        _, comp = self.comps["cut", "XYZ"]
        holder = self.slots(comp)
        before = comp.get_ll_wdm(self.params, holder).copy()
        pickled = self.JaxComputations.__new__(self.JaxComputations)      # a class made in a function cannot be pickled
        vars(pickled).update(pickle.loads(pickle.dumps(vars(comp))))
        for other in (copy.deepcopy(comp), pickled):
            np.testing.assert_array_equal(other.get_ll_wdm(self.params, holder), before)
        self.assertFalse([name for name, value in vars(comp).items() if type(value).__name__ == "module"])

    def test_a_function_is_compiled_once(self):
        from lisatools.jax.wdm import chunked_het

        _, comp = self.comps["cut", "XYZ"]
        holder = self.slots(comp)
        for number in (3, 4):            # both take the place of four
            comp.get_ll_grad_wdm(self.params[:number], holder)
        compiled = chunked_het.batched_gradient._cache_size()
        other = self.JaxComputations(*comp.args, **comp.kwargs)
        other.get_ll_grad_wdm(self.remove[:4], holder)
        self.assertEqual(chunked_het.batched_gradient._cache_size(), compiled)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    unittest.main()
