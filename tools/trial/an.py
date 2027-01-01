"""an.py FILE.jsonl ...: error of the heterodyne in the change of ln L over a block"""
import json, sys
import numpy as np
T_OF = lambda r: None
for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]
    rows = [r for r in rows if r["beta"] > .999]
    D = np.array([r["exact"][1] - r["exact"][0] for r in rows]); E = np.array([(r["het"][1] - r["het"][0]) for r in rows]) - D
    A = np.array([r["het"][1] - r["exact"][1] for r in rows]); trk = np.array([r["tracked"] - r["het"][1] for r in rows])
    snr = np.array([np.sqrt(r["hh"][0]) for r in rows]); snr1 = np.array([np.sqrt(max(r["hh"][1], 0)) for r in rows])
    s, e, ref = (np.array([r[k] for r in rows]) for k in ("start", "end", "ref"))
    Tobs = float(__import__("os").environ.get("DAYS", "14")) * 86400
    dA = np.abs(np.log(e[:, 0] / s[:, 0])); dph = 2 * np.pi * np.abs(e[:, 1] - s[:, 1]) * Tobs; dfd = np.pi * np.abs(e[:, 2] - s[:, 2]) * Tobs ** 2
    ang = lambda p: np.stack([np.cos(p[:, 8]) * np.cos(p[:, 7]), np.cos(p[:, 8]) * np.sin(p[:, 7]), np.sin(p[:, 8])], 1)
    sky = np.degrees(np.arccos(np.clip((ang(s) * ang(e)).sum(1), -1, 1))); inc = np.degrees(np.abs(e[:, 5] - s[:, 5]))
    moved = np.any(s != e, axis=1)
    print(f"== {f}: {len(rows)} at temperature 0, moved {moved.sum()}; tracked - het again: max {np.abs(trk).max():.2g}; reference = start: {np.all(s == ref, axis=1).mean():.2f}; |error at the end| max {np.abs(A).max():.2g}; |error in the change| max {np.abs(E).max():.2g}")
    for mv in sorted({r["move"] for r in rows}):
        k = np.array([r["move"] == mv for r in rows]) & moved
        if k.any(): print(f"   {mv:22s} {k.sum():4d} moved: |change| median {np.median(np.abs(D[k])):.2g} max {np.abs(D[k]).max():.3g}; |error| median {np.median(np.abs(E[k])):.1e}, 90 % {np.quantile(np.abs(E[k]), .9):.1e}, max {np.abs(E[k]).max():.2g}; error / change median {np.median(np.abs(E[k] / np.where(D[k] == 0, np.nan, D[k]))):.1e}")
    o = np.argsort(-np.abs(E))[:12]
    print("   worst: move, phase max, error, change, SNR start end, |dlnA|, df0 phase, dfdot phase, sky deg, incl deg, f0, band")
    for i in o:
        r = rows[i]; print(f"     {r['move']:20s} {int(r['pm'])} {E[i]:+.3f} {D[i]:+8.2f}  {snr[i]:5.1f} {snr1[i]:5.1f}  {dA[i]:.3f} {dph[i]:7.3f} {dfd[i]:7.3f} {sky[i]:6.2f} {inc[i]:6.1f}  {s[i,1]*1e3:.4f} [{r['lims'][0]*1e3:.4f},{r['lims'][1]*1e3:.4f}]")
    names = sorted({k for r in rows for k in r["other"]})
    big = np.abs(E) > 0.05
    for nm in names:
        k = np.array([nm in r["other"] for r in rows]); e2 = np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            if nm in r["other"]: e2[i] = r["other"][nm][1] - r["other"][nm][0] - D[i]
        q = k & moved; b = q & big
        print(f"   {nm:9s} rms {np.sqrt(np.nanmean(e2[q]**2)):.2e} (as run {np.sqrt(np.mean(E[q]**2)):.2e}), max {np.nanmax(np.abs(e2[q])):.2g}" + (f"; of the {b.sum()} above 0.05: rms {np.sqrt(np.nanmean(e2[b]**2)):.2e} (as run {np.sqrt(np.mean(E[b]**2)):.2e})" if b.any() else ""))
