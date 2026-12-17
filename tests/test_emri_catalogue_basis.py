"""Retrograde catalogue rows in the EMRI waveform basis and in Run 2's transform.

The Mojito EMRI catalogue stores the spin magnitude in ``PrimarySpinParameter`` and the orbit's
inclination in ``InclinationAngle`` (0 prograde, pi retrograde for the equatorial model). FEW's
``FastKerrEccentricEquatorialFlux`` must receive ``(|a|, xI0 = cos(InclinationAngle))`` with the
raw spin angles: FEW maps ``xI0 = -1`` to its internal signed spin together with flips of ``qK``,
``phiK`` and ``Phi_phi0``, so a negative spin with ``xI0 = +1`` and the raw angles is the mirrored
system. :func:`emri_catalogue_to_waveform_basis` returns that form, and Run 2's branch transform
(``ereborpriors`` ``mojitolight.EMRIPrior``) turns the signed spin of
:func:`lisatools.globalfit.recipe.emri_catalogue_to_sampling_basis` back into it. Synthetic
catalogue dicts only: no data files, no waveform.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from lisatools.globalfit.recipe import emri_catalogue_to_sampling_basis
from lisatools.sources.emri.response import emri_catalogue_to_waveform_basis

try:
    from ereborpriors.stock import mojitolight

    HAVE_EMRI_PRIOR = hasattr(mojitolight, "EMRIPrior")
except ImportError:
    HAVE_EMRI_PRIOR = False

SPINS = (0.988, 0.26, 0.5, 0.998)  # rows 0 and 3 of the catalogue are 0.988 and 0.26
PROGRADE, RETROGRADE = 0.0, np.pi  # the catalogue's two InclinationAngle values
# raw spin angles and azimuthal phase of the synthetic entries, inside [0, 2 pi)
RAW_QK, RAW_PHIK, RAW_PHI_PHI0 = 1.1, 2.3, 0.7
# waveform-basis positions (emri_catalogue_to_waveform_basis)
A, XI0, QK, PHIK, PHI_PHI0 = 2, 5, 9, 10, 11


def _entry(spin: float, inclination: float) -> dict:
    """Every key the conversions read, with plausible values."""
    return {
        "PrimaryMassSSBFrame": 1.2e6,
        "SecondaryMassSSBFrame": 15.0,
        "PrimarySpinParameter": spin,
        "SemiLatusRectum": 9.5,
        "Eccentricity": 0.3,
        "InclinationAngle": inclination,
        "LuminosityDistance": 2500.0,  # Mpc
        "RightAscension": 4.1,
        "Declination": -0.6,
        "PolarAnglePrimarySpin": RAW_QK,
        "AzimuthalAnglePrimarySpin": RAW_PHIK,
        "AzimuthalPhase": RAW_PHI_PHI0,
        "PolarPhase": 1.9,
        "RadialPhase": 3.2,
    }


class EMRICatalogueWaveformBasisTest(unittest.TestCase):
    def test_retrograde_row_has_positive_spin_and_negative_xI0(self):
        for spin in SPINS:
            out = emri_catalogue_to_waveform_basis(_entry(spin, RETROGRADE))
            self.assertEqual(out.shape, (14,))
            self.assertEqual(out[A], spin)
            self.assertEqual(out[XI0], -1.0)

    def test_prograde_row_has_positive_spin_and_positive_xI0(self):
        for spin in SPINS:
            out = emri_catalogue_to_waveform_basis(_entry(spin, PROGRADE))
            self.assertEqual(out.shape, (14,))
            self.assertEqual(out[A], spin)
            self.assertEqual(out[XI0], 1.0)

    def test_inclination_changes_only_xI0(self):
        for spin in SPINS:
            pro = emri_catalogue_to_waveform_basis(_entry(spin, PROGRADE))
            retro = emri_catalogue_to_waveform_basis(_entry(spin, RETROGRADE))
            # every entry but xI0, raw spin angles and phases included, is identical
            self.assertTrue(np.array_equal(np.delete(pro, XI0), np.delete(retro, XI0)))

    def test_xI0_is_cos_inclination_bit_for_bit(self):
        for inclination in (PROGRADE, RETROGRADE):
            out = emri_catalogue_to_waveform_basis(_entry(0.988, inclination))
            self.assertEqual(out[XI0], float(np.cos(inclination)))
            self.assertEqual(np.signbit(out[XI0]), np.signbit(np.cos(inclination)))

    def test_signed_spin_equals_run2_seed(self):
        for spin in SPINS:
            for inclination in (PROGRADE, RETROGRADE):
                entry = _entry(spin, inclination)
                out = emri_catalogue_to_waveform_basis(entry)
                seed = emri_catalogue_to_sampling_basis(entry)
                self.assertEqual(seed[2], out[A] * out[XI0], (spin, inclination))


@unittest.skipUnless(HAVE_EMRI_PRIOR, "ereborpriors.stock.mojitolight.EMRIPrior is not importable")
class Run2EMRISignSplitTest(unittest.TestCase):
    """Run 2's branch transform sends FEW ``(|a|, sign(a))`` with the raw angles.

    The prior and transform are built as Run 2 builds them: ``make_priors`` on the block's prior
    class (``mojito_input/mojito_run_2/blocks/emri.yaml``: ``mojitolight.EMRIPrior``, no kwargs),
    then ``get_transforms()`` (``blocks/base.py``). Run 2 is right for the retrograde rows only
    because this transform decouples the spin sign; these tests pin that.

    Non-zero spins only: ``decouple_spin_sign`` gives ``xI0 = np.sign(0) = 0.0`` for ``a = 0``,
    so the agreement with the helper (``xI0 = cos(InclinationAngle) = +-1``) assumes a non-zero
    catalogue spin (``SPINS``; the Mojito-lite spins are 0.26 to 0.998).
    """

    @classmethod
    def setUpClass(cls):
        from lisatools.globalfit.stock.l2d.blocks.base import make_priors

        block = SimpleNamespace(
            priors=SimpleNamespace(class_name="mojitolight.EMRIPrior", kwargs={}, output_file=None)
        )
        general = SimpleNamespace(Tobs=1e7, data_t0=0.0)
        prior = make_priors(block, general)
        cls.transform = prior.get_transforms()
        cls.out_basis = list(prior.get_output_basis())

    def transformed(self, entries):
        """One ``both_transforms`` call on the stacked recipe seeds of ``entries``."""
        seeds = np.stack([emri_catalogue_to_sampling_basis(e) for e in entries])
        return np.asarray(self.transform.both_transforms(seeds))

    def coords(self, entry):
        out = self.transformed([entry])[0]
        return {name: out[i] for i, name in enumerate(self.out_basis)}

    def test_mixed_sign_batch_equals_single_rows(self):
        # Run 2 transforms all leaves at once with mixed spin signs: each row must be the same
        # alone or in the batch.
        signs = ((RETROGRADE, -1.0), (PROGRADE, 1.0))
        cases = [(spin, inc, xI0) for spin in SPINS for inc, xI0 in signs]
        entries = [_entry(spin, inc) for spin, inc, _ in cases]
        batch = self.transformed(entries)
        self.assertEqual(batch.shape, (len(cases), len(self.out_basis)))
        a, xi = self.out_basis.index("a"), self.out_basis.index("xI0")
        for i, (spin, inc, xI0) in enumerate(cases):
            single = self.transformed([entries[i]])[0]
            self.assertTrue(np.array_equal(batch[i], single), (spin, inc))
            self.assertEqual(batch[i][a], spin, (spin, inc))
            self.assertEqual(batch[i][xi], xI0, (spin, inc))

    def test_retrograde_and_prograde_seeds_reach_FEW_unsigned(self):
        for spin in SPINS:
            for inclination, xI0 in ((RETROGRADE, -1.0), (PROGRADE, 1.0)):
                c = self.coords(_entry(spin, inclination))
                self.assertEqual(c["a"], spin, (spin, inclination))
                self.assertEqual(c["xI0"], xI0, (spin, inclination))
                self.assertAlmostEqual(c["qK"], RAW_QK, delta=1e-12)  # arccos(cos(qK))
                self.assertEqual(c["phiK"], RAW_PHIK)
                self.assertEqual(c["Phi_phi0"], RAW_PHI_PHI0)

    def test_agrees_with_the_waveform_basis_helper(self):
        for spin in SPINS:
            for inclination in (RETROGRADE, PROGRADE):
                entry = _entry(spin, inclination)
                c = self.coords(entry)
                out = emri_catalogue_to_waveform_basis(entry)
                self.assertEqual(c["a"], out[A], (spin, inclination))
                self.assertEqual(c["xI0"], out[XI0], (spin, inclination))
                self.assertAlmostEqual(c["qK"], out[QK], delta=1e-12)
                self.assertEqual(c["phiK"], out[PHIK])
                self.assertEqual(c["Phi_phi0"], out[PHI_PHI0])


if __name__ == "__main__":
    unittest.main()
