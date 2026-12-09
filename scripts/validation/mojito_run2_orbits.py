"""Span-limited ICRS orbit reader from the Run 2 validation checkout at 6c7592cc."""

import h5py
import numpy as np

if __package__:
    from .mojito_sources import _brick, _root
else:
    from mojito_sources import _brick, _root


def orbits(path=None, span=None, *, force_backend="cpu", armlength=None):
    """The mojito orbits in ICRS (``L1Orbits(frame="icrs")``), configured.

    Args:
        armlength: Optional nominal L1 arm length in metres. Omit for the L1Orbits default.
        span: ``(t_lo, t_hi)`` absolute times the light-travel times must cover (the signal, not
            only the data window); ``None``: the whole file, 1.2 GB of LTTs read from the drive.
            Before the first LTT sample (REF + 850.5 s) the LTTs are extended on the same 2.5 s
            grid with the file's first LTT derivatives (linear; an EMRI starts at REF).

    A span of ``D`` days holds ``D * 34560 * 6 * 8`` bytes of LTTs twice (the table and the C++
    copy, 33 MB per day of span) plus ~120 MB of positions, velocities and link vectors on a
    500 s grid over the orbit file (1.37e8 s). The LTTs are the same in every signal brick.
    """
    from lisatools.detector import L1Orbits

    path = _root(path)
    brick = _brick(path, "mbh", 0)

    class _SpanOrbits(L1Orbits):
        def _setup(self):
            with h5py.File(self.filename, "r") as f:
                s = f["ltts/sampling"].attrs
                t0, dt, n = float(s["t0"]), float(s["dt"]), int(s["size"])
                lo, hi = (t0, t0 + (n - 1) * dt) if span is None else span
                k_lo = int(np.floor((lo - t0) / dt))
                k_hi = min(int(np.ceil((hi - t0) / dt)) + 1, n)
                links = ("12", "23", "31", "13", "32", "21")  # lisaconstants LINKS
                first = max(k_lo, 0)
                ltt = np.stack([f[f"ltts/ltt_{k}"][first:k_hi] for k in links], axis=1)
                if k_lo < 0:  # before the file: linear in the first derivative
                    slope = np.array([f[f"ltts/ltt_derivative_{k}"][0] for k in links])
                    back = np.arange(k_lo, 0) * dt
                    ltt = np.concatenate([ltt[:1] + back[:, None] * slope[None, :], ltt])
                self.ltt = ltt
                self.ltt_t = t0 + np.arange(k_lo if k_lo < 0 else first, k_hi) * dt
                pos = np.stack([f[f"orbits/sc_position_{i}"][:] for i in (1, 2, 3)], axis=1)
                vel = np.stack([f[f"orbits/sc_velocity_{i}"][:] for i in (1, 2, 3)], axis=1)
                so = f["orbits/sampling"].attrs
                sc_t0, sc_dt, sc_n = float(so["t0"]), float(so["dt"]), int(so["size"])
            if self.frame != "icrs":
                raise ValueError("the module's orbits are ICRS")
            self.x_base, self.v_base = pos, vel
            self.sc_t_base = sc_t0 + np.arange(sc_n) * sc_dt
            self.size_base, self.dt_base = sc_n, sc_dt
            self.ltt_dt, self.sc_dt = dt, sc_dt
            self.ltt_t0, self.sc_t0 = float(self.ltt_t[0]), sc_t0

    kwargs = {} if armlength is None else {"armlength": armlength}
    orbit = _SpanOrbits(brick, force_backend=force_backend, frame="icrs", **kwargs)
    orbit._ensure_configured()  # copies made by the responses are then shallow
    return orbit
