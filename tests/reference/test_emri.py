"""R2, extreme-mass-ratio inspirals: the direct-to-WDM template of the long runs, on fixed inputs.

Both generators come from the stock builders with the 9-month settings: the direct template
(``get_emri_direct_gen``, ``EMRI_LIKELIHOOD=direct``) and the slow waveform it stands for
(``get_emri_wave_wrap``: the full mode sum, the response in the time domain, the transform).
What matters is as in the long runs of October 2026: the mode-selection threshold (1e-3), the
integrator tolerance (1e-11), the wavelet grid (layers of 1 hour, a data step of 5 s), the
response order and an epoch of the phases 26 days before the data.
The data are 30 days instead of 9 months, the orbits of LISA are the packaged ones, and the
lookup table has a shorter axis of frequency derivatives, which still holds these sources.

The sources are those of ``test_emri_orbit.py``: a prograde one that plunges inside the data,
a prograde one and a retrograde one.

Pinned: the list of selected modes; amplitude, phase and frequency of the largest harmonics at
fixed times; the dense output of the orbit; ``<h|h>`` of both templates for each channel;
the overlap of the two; the size of the direct template by layer; a refused row.

This needs FastEMRIWaveforms (FEW) and its file of mode amplitudes (5.1 GB, and 9 GB of
memory). The tests never download it, they are skipped without it. ``few_files fetch`` gets it.
"""

import functools
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from tests.reference.fixed_inputs import (
    DATA_T0,
    GALFOR_LEVELS,
    PSD_LEVELS,
    ReferenceTest,
    elsewhere,
    noise_backend,
    norms,
    orbits,
    production,
    scaled,
    wdm_grid,
)
from tests.reference.test_emri_orbit import (
    DAY,
    SOURCES,
    TOLERANCE,
    dense,
    harmonics,
    skip_with_few3,
)

NF, DT, NT, EDGE = 720, 5.0, 720, 60
#: The record was made with this one. The default of the stock fits may be another.
THRESHOLD = 1e-3

#: The axis of the lookup table ends at this many (layer width) / (layer duration), 3.9e-8 Hz/s
#: each. The table of the long runs goes to 8, and takes more than 20 minutes to build on a CPU.
FDOT_MAX = 0.5
AMPLITUDE_FILE = "ZNAmps_l10_m10_n55_DS2Outer.h5"

#: Times after the epoch of the phases, for the harmonics: three before the data end or the
#: first source plunges, and the epoch itself.
TIMES = np.array([0.0, 30.0, 38.0, 46.0]) * DAY
#: Tolerance of the amplitudes on another machine. They are splines through the steps of the
#: integrator, and with other steps they move by up to 3e-6.
AMPLITUDES = 1e-5
#: This many harmonics of each source, the largest ones.
HARMONICS = 6
#: Where the templates are made. ``few_versions.py`` puts the name of a GPU backend here.
BACKEND = "cpu"


def missing_file():
    """Why FEW cannot use its amplitude file, or an empty string. Downloads nothing."""
    from few import get_file_manager

    files = get_file_manager()
    if files.try_get_local_file(AMPLITUDE_FILE) is None:
        return (f"needs {AMPLITUDE_FILE} (5.1 GB) of FastEMRIWaveforms: no complete copy in "
                f"{files.download_dir}; `few_files fetch` downloads it")
    return ""


def generators(Nt=NT, backend="cpu"):
    """The direct and the slow generator of the stock builders, for ``Nt`` hours of data."""
    from lisatools import wdm_lookup_store
    from lisatools.domains import TDSettings
    from lisatools.globalfit.recipe import MOJITO_REFERENCE_TIME
    from lisatools.globalfit.stock.erebor import source_runtime

    wdm = wdm_grid(NF, Nt, DT, EDGE, backend=backend)
    emri = production("emri")
    config = dict(
        source_runtime.resolve_emri_direct_cfg(emri, domain_settings=wdm, tdi_chan="XYZ"),
        nchannels=3, tdi_gen_str="2nd generation", tdi_chan="XYZ",
        data_mode="mojito",         # the phases start at the epoch of the catalogue
        emri_response_order=int(emri.response_order), emri_mode_selection_threshold=THRESHOLD)
    lisa = orbits(wdm.Tobs, before=DATA_T0 - MOJITO_REFERENCE_TIME, backend=backend)
    general = SimpleNamespace(
        gpus=None if backend == "cpu" else [0], orbits=lisa, gpu_orbits=lisa, domain_settings=wdm,
        force_backend=backend, data_t0=DATA_T0, Tobs=wdm.Tobs, dt=DT,
        data_td_settings=TDSettings(wdm.N, DT, force_backend=backend))
    with tempfile.TemporaryDirectory() as folder:
        recipe = dict(fdot_max_factor=FDOT_MAX)
        path = wdm_lookup_store.lookup_table_path(None, folder, NF, DT, recipe=recipe)
        config["emri_direct_table"] = wdm_lookup_store.build_lookup_table(path, Nf=NF, dt=DT, recipe=recipe)
        fast = source_runtime.get_emri_direct_gen(general, config)
    return SimpleNamespace(fast=fast, slow=source_runtime.get_emri_wave_wrap(general, config),
                           general=general, config=config)


@functools.lru_cache(maxsize=1)
def setup():
    """The generators, with the grid and the noise of the data, which stay on the CPU."""
    wdm = wdm_grid(NF, NT, DT, EDGE)
    noise = noise_backend(wdm).matrix_from_params(
        "walker_0", np.array(PSD_LEVELS), galfor_params=GALFOR_LEVELS)
    return SimpleNamespace(wdm=wdm, covariance=noise.sens_mat.real, **vars(generators(NT, BACKEND)))


def product(a, b, channel=None):
    """``<a|b>`` of two templates ``(3, Nf_active, Nt_active)``: X, Y and Z with their
    correlations, or one channel alone."""
    from lisatools.diagnostic import inner_product
    from lisatools.domains import WDMSignal
    from lisatools.sensitivity import SensitivityMatrix

    s = setup()
    noise = s.covariance
    if channel is not None:
        a, b, noise = a[[channel]], b[[channel]], noise[[channel], [channel]]
    return float(inner_product(WDMSignal(a.copy(), s.wdm), WDMSignal(b.copy(), s.wdm),
                               psd=SensitivityMatrix(s.wdm, noise.copy())))


def sizes(h):
    """``<h|h>`` of X, Y and Z alone, then of the three together."""
    return np.array([product(h, h, c) for c in (0, 1, 2, None)])


@functools.lru_cache(maxsize=1)
def templates():
    """``(fast, slow, ok)``, the templates ``(3 sources, 3, Nf_active, Nt_active)``, NumPy arrays.

    ``ok`` has a fourth entry, for a source that starts inside the plunge.
    """
    from lisatools.utils.utility import asnumpy

    s = setup()
    outside = SOURCES[0].copy()
    outside[3] = 2.0
    fast, ok = s.fast.templates(np.concatenate([SOURCES, outside[None]]))
    slow = np.stack([asnumpy(s.slow(*row).arr).reshape(fast.shape[1:]) for row in SOURCES])
    return asnumpy(fast)[:3], slow, ok


def compute():
    from lisatools.sources.emri.few_interface import last_orbit
    from lisatools.sources.emri.wdm_direct import dense_inputs_from_holder, harmonic_tracks_from_holder

    s = setup()
    fast, slow, ok = templates()
    out = {"accepted": ok.astype(int)}
    direct = s.fast.direct
    for i, row in enumerate(SOURCES):
        modes, handoff = direct._mode_list(row, dict(s.fast.runtime_kwargs))
        holder, integrator = direct._last_holder, last_orbit(direct.few_gen)
        out[f"source_{i}/tolerance"] = np.array([integrator.tolerance])
        out[f"source_{i}/end"] = np.array([holder.t_arr[-1]])
        out[f"source_{i}/handoff"] = np.array([] if handoff is None else [handoff])
        out[f"source_{i}/modes"] = np.array(modes)

        tracks = harmonic_tracks_from_holder(holder, integrator, TIMES, a=row[2], xI0=row[5])
        loudest = np.argsort([-np.abs(track.amp).max() for track in tracks])[:HARMONICS]
        tracks = [tracks[j] for j in np.sort(loudest)]
        out[f"source_{i}/harmonics"] = np.array([track.lmkn for track in tracks])
        amplitudes = np.array([track.amp for track in tracks])
        largest = np.abs(amplitudes).max()
        out[f"source_{i}/amplitudes_real"] = elsewhere(scaled(amplitudes.real, largest), AMPLITUDES)
        out[f"source_{i}/amplitudes_imag"] = elsewhere(scaled(amplitudes.imag, largest), AMPLITUDES)
        out.update({f"source_{i}/{name}": value for name, value in harmonics(tracks).items()})

        knots, C, mkn, are, aim = dense_inputs_from_holder(holder, integrator, a=row[2], xI0=row[5])
        out.update({f"source_{i}/{name}": value for name, value in dense(knots, C, TIMES).items()})
        out[f"source_{i}/dense_amplitudes"] = elsewhere(
            norms(np.concatenate([are, aim], axis=1), axis=(0, 1)), None)

        out[f"source_{i}/fast_h_h"] = elsewhere(sizes(fast[i]), AMPLITUDES)
        out[f"source_{i}/slow_h_h"] = elsewhere(sizes(slow[i]), AMPLITUDES)
        out[f"source_{i}/overlap"] = elsewhere(
            [product(fast[i], slow[i]) / np.sqrt(sizes(fast[i])[-1] * sizes(slow[i])[-1])], AMPLITUDES)
        layers = norms(fast[i])
        out[f"source_{i}/fast_layers"] = elsewhere(scaled(layers[:, 1::6], layers.max()), AMPLITUDES)
    return out


class EMRIReferenceTest(ReferenceTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        reason = missing_file()
        if reason:
            raise unittest.SkipTest(reason)

    def test_matches_the_record(self):
        skip_with_few3(self)
        self.assert_matches_record("emri", compute())

    def test_settings_of_the_long_runs(self):
        from lisatools.sources.emri.few_interface import last_orbit

        s = setup()
        templates()
        self.assertEqual(s.config["emri_likelihood"], "direct")
        self.assertEqual(s.config["emri_mode_selection_threshold"], THRESHOLD)
        self.assertEqual(last_orbit(s.fast.direct.few_gen).tolerance, TOLERANCE)
        self.assertEqual(s.wdm.layer_dt, 3600.0)

    def test_fast_template_agrees_with_the_slow_waveform(self):
        fast, slow, _ = templates()
        for i, (h, g) in enumerate(zip(fast, slow)):
            with self.subTest(source=i):
                mismatch = 1 - product(h, g) / np.sqrt(product(h, h) * product(g, g))
                self.assertLess(mismatch, 1e-4)
                self.assertLess(np.abs(sizes(h) / sizes(g) - 1).max(), 1e-3)

    def test_trajectories_from_other_processes(self):
        """Two worker processes integrate the orbits, as the 8 of the long runs do."""
        from lisatools.sources.emri.direct_signal_gen import EMRIDirectWDMSignalGen

        s = setup()
        pooled = EMRIDirectWDMSignalGen(s.fast.direct, s.wdm, nchannels=3, traj_workers=2,
                                        runtime_kwargs=s.fast.runtime_kwargs)
        self.addCleanup(pooled.close_pool)
        got, ok = pooled.templates(SOURCES)
        self.assertEqual((pooled.traj_workers, pooled.pool_totals["computed"]), (2, len(SOURCES)))
        self.assertTrue(ok.all())
        for h, g in zip(got, templates()[0]):
            self.assertLess(norms((h - g).ravel()) / norms(g.ravel()), 1e-6)


if __name__ == "__main__":
    unittest.main()
