"""Figures shared by the source sections: speed curves, stage splits, waveform comparisons."""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

import numpy as np

from ._html import AMBER, CYAN, DIM, GREEN, RED, SERIES, VIOLET, fig_html, figure

__all__ = ["line_figure", "stage_bars", "waveform_figure", "duration_figure"]


def _finite(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def line_figure(series: Mapping[str, Sequence[tuple]], *, xlabel: str, ylabel: str,
                title: str = "", logx: bool = True, logy: bool = True,
                hlines: Optional[Mapping[str, float]] = None, ncols: int = 1,
                panels: Optional[Mapping[str, Mapping[str, Sequence[tuple]]]] = None,
                alt: str = "") -> str:
    """Lines of ``(x, y)`` points per label; ``panels`` = one subplot per key instead.

    ``hlines`` draws dashed reference levels (e.g. the production template's cost).
    """
    groups = panels if panels is not None else {title: series}
    n = len(groups)
    if n == 0:
        return ""
    ncols = max(1, min(int(ncols), n))
    nrows = -(-n // ncols)
    with figure(nrows, ncols, figsize=(5.6 * ncols, 3.6 * nrows), squeeze=False) as (fig, axes):
        for ax, (ttl, ser) in zip(axes.ravel(), groups.items()):
            for i, (lab, pts) in enumerate(ser.items()):
                pts = [(x, y) for x, y in pts if _finite(x) and _finite(y)]
                if not pts:
                    continue
                pts.sort()
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=4, lw=1.4,
                        color=SERIES[i % len(SERIES)], label=lab)
            for j, (lab, y) in enumerate((hlines or {}).items()):
                if _finite(y):
                    ax.axhline(y, ls="--", lw=1.0, color=[DIM, RED, VIOLET][j % 3], label=lab)
            if logx:
                ax.set_xscale("log", base=2)
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            if ttl:
                ax.set_title(ttl)
            if ax.has_data():
                ax.legend(fontsize=8)
        for ax in axes.ravel()[n:]:
            ax.set_visible(False)
        fig.tight_layout()
        return fig_html(fig, alt or title)


def duration_figure(series: Mapping[str, Sequence[tuple]], *, ylabel: str, title: str = "",
                    logy: bool = True, alt: str = "") -> str:
    """Lines of ``(days, y)`` per label."""
    return line_figure(series, xlabel="duration [days]", ylabel=ylabel, title=title,
                       logx=False, logy=logy, alt=alt)


def stage_bars(stages: Mapping[str, Mapping[str, float]], *, unit: str = "ms",
               title: str = "", alt: str = "") -> str:
    """Horizontal stacked bars: one bar per configuration, one segment per stage."""
    if not stages:
        return ""
    labels = list(stages)
    names = []
    for st in stages.values():
        for k in st:
            if k not in names:
                names.append(k)
    h = 0.45 * len(labels) + 1.4
    with figure(figsize=(10.5, h)) as (fig, ax):
        left = np.zeros(len(labels))
        for i, nm in enumerate(names):
            vals = np.array([float(stages[l].get(nm, 0.0) or 0.0) for l in labels])
            ax.barh(labels, vals, left=left, color=SERIES[i % len(SERIES)], label=nm,
                    edgecolor="none", height=0.6)
            left += vals
        ax.invert_yaxis()
        ax.set_xlabel(unit)
        if title:
            ax.set_title(title)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        return fig_html(fig, alt or title)


def _floor(prof, dyn: float = 1e-16) -> float:
    """The plotting floor of a power profile: ``dyn`` below its peak."""
    p = np.asarray(prof, float)
    return max(float(p.max()) if p.size else 1.0, 1e-300) * dyn


def waveform_figure(w: Mapping, title: str = "") -> str:
    """Reference map, difference map, frequency and time profiles of a waveform summary."""
    from matplotlib.colors import LogNorm

    names = [str(x) for x in np.atleast_1d(w["names"])]
    ref_map = np.asarray(w["ref_map"], float)
    diff_map = np.asarray(w["diff_map"], float)
    fe, te = np.asarray(w["f_edges"], float), np.asarray(w["t_edges"], float) / 86400.0
    with figure(2, 2, figsize=(11.5, 7.2)) as (fig, axes):
        (a0, a1), (a2, a3) = axes
        vmax = max(float(ref_map.max()), 1e-300)
        im = a0.pcolormesh(te, fe * 1e3, np.maximum(ref_map, vmax * 1e-8),
                           norm=LogNorm(vmin=vmax * 1e-8, vmax=vmax), cmap="magma",
                           shading="flat", rasterized=True)
        fig.colorbar(im, ax=a0, label="power / peak")
        a0.set_title(f"{names[0]}: power per pixel")
        dm = np.maximum(diff_map, 1e-16)
        im = a1.pcolormesh(te, fe * 1e3, dm, norm=LogNorm(vmin=max(float(dm.min()), 1e-16),
                                                          vmax=max(float(dm.max()), 1e-15)),
                           cmap="viridis", shading="flat", rasterized=True)
        fig.colorbar(im, ax=a1, label="|new - ref|^2 / ref peak")
        a1.set_title(f"{names[1]} - {names[0]}")
        for ax in (a0, a1):
            ax.set_xlabel("time [days]")
            ax.set_ylabel("f [mHz]")
            ax.grid(False)
        f = np.asarray(w["freq"], float) * 1e3
        lo = _floor(w["prof_f_ref"])
        a2.semilogy(f, np.maximum(w["prof_f_ref"], lo), color=CYAN, lw=1.4, label=names[0])
        a2.semilogy(f, np.maximum(w["prof_f_new"], lo), color=AMBER, lw=1.0, ls="--",
                    label=names[1])
        a2.semilogy(f, np.maximum(w["prof_f_diff"], lo), color=RED, lw=1.0,
                    label="difference")
        a2.set_xlabel("f [mHz]")
        a2.set_ylabel("power (summed over time)")
        a2.legend(fontsize=8)
        t = np.asarray(w["time"], float) / 86400.0
        lo = _floor(w["prof_t_ref"])
        a3.semilogy(t, np.maximum(w["prof_t_ref"], lo), color=CYAN, lw=1.4, label=names[0])
        a3.semilogy(t, np.maximum(w["prof_t_new"], lo), color=AMBER, lw=1.0, ls="--",
                    label=names[1])
        a3.semilogy(t, np.maximum(w["prof_t_diff"], lo), color=RED, lw=1.0,
                    label="difference")
        a3.set_xlabel("time [days]")
        a3.set_ylabel("power (summed over frequency)")
        a3.legend(fontsize=8)
        mm = np.atleast_1d(w.get("mismatch", []))
        sup = title + ("  |  flat mismatch X/Y/Z " + "/".join(f"{m:.1e}" for m in mm)
                       if mm.size else "")
        fig.suptitle(sup, fontsize=10, color=GREEN)
        fig.tight_layout()
        return fig_html(fig, title)
