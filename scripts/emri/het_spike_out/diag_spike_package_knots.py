"""The heterodyne spike with its own modulo-pi re-unwrap switched off.

The spike's ``Envelope`` re-unwraps the package's amplitude / residual knots with a
linear-extrapolation rule. Since ``signed_amplitude_through_nulls`` landed in the package the
knots are already continuous through the nulls, and an implementation would read them as they
are. This replaces ``Envelope.__init__`` by one that splines the package knots unchanged, then
runs the spike's ``main`` with the command-line arguments given here. Run from the worktree
root, with the spike's own arguments:

    python scripts/emri/het_spike_out/diag_spike_package_knots.py --preset plunging --exact-fill \
        --scales 1 10 100 1000 --num-random 2

Log of 2026-11-24: ``after_fix_plunging_carrier_vs_exact_fill_package_knots.log`` (to compare
with ``after_fix_plunging_carrier_vs_exact_fill.log``, the unmodified spike on the same package).
"""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, "scripts/emri")
import het_inner_products_spike as sp  # noqa: E402


def _init_package_knots(self, source):
    out = self.out = source._out
    x = sp.host(out.x)
    if not np.allclose(x, x[0]):
        raise RuntimeError("one response grid per template expected")
    x = x[0]
    S, nch, nk = out.num_sub, out.nch, x.size
    amp = sp.host(out._amp_spl.y_flat).reshape(S, nch, -1)[..., :nk].copy()
    res = sp.host(out._res_spl.y_flat).reshape(S, nch, -1)[..., :nk].copy()
    self.pi_steps = 0
    self.x = x
    self._amp, self._res = CubicSpline(x, amp, axis=-1), CubicSpline(x, res, axis=-1)


sp.Envelope.__init__ = _init_package_knots
print("WRAPPER: Envelope splines the package knots as they are (no re-unwrap in the spike)", flush=True)
sp.main()
