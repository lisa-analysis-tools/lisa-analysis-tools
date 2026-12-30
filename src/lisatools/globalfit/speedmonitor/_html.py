"""HTML and figure helpers for the page (the global-fit monitor's look).

Figures are matplotlib PNGs inlined as base64, drawn inside an explicit
``rc_context`` so the page does not depend on which modules set a global
matplotlib style before it (eryn applies ``science`` at import).
"""

from __future__ import annotations

import base64
import contextlib
import html as _html
import io
import math
from typing import Iterable, Optional, Sequence

__all__ = [
    "PALETTE", "SERIES", "STATUS_CLASS",
    "esc", "fnum", "fms", "figure", "fig_html", "table", "panel", "details", "chip",
    "check_cell", "missing",
]

BG, PANEL_BG, LINE, FG, DIM = "#0A0E14", "#10161F", "#223041", "#B8C6D4", "#67788A"
CYAN, AMBER, GREEN, RED, VIOLET = "#4FD8EB", "#F5A623", "#58C48A", "#E5484D", "#9B7BFF"
PALETTE = dict(bg=BG, panel=PANEL_BG, line=LINE, fg=FG, dim=DIM, cyan=CYAN, amber=AMBER,
               green=GREEN, red=RED, violet=VIOLET)
SERIES = [CYAN, AMBER, GREEN, VIOLET, RED, "#FF8FC8", "#C7D2DD", "#7FE3B0"]

STYLE = {
    "figure.facecolor": PANEL_BG, "axes.facecolor": PANEL_BG, "savefig.facecolor": PANEL_BG,
    "axes.edgecolor": LINE, "axes.labelcolor": FG, "text.color": FG,
    "xtick.color": DIM, "ytick.color": DIM, "grid.color": LINE,
    "axes.grid": True, "grid.linewidth": 0.6, "grid.alpha": 0.5,
    "font.size": 10, "font.family": "monospace", "axes.titlesize": 11,
    "legend.frameon": False, "figure.dpi": 110, "text.usetex": False,
    "axes.prop_cycle": None,     # filled in figure()
}

STATUS_CLASS = {"pass": "ok", "ok": "ok", "fail": "bad", "error": "bad", "oom": "warn",
                "partial": "warn", "skipped": "dim", "not run": "dim", "info": "dim"}


def esc(s) -> str:
    return _html.escape(str(s), quote=True)


def fnum(v, spec: str = ".3g", none: str = "&ndash;") -> str:
    """A number for a table cell (``none`` for missing / NaN)."""
    if v is None:
        return none
    if isinstance(v, str):
        return esc(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return esc(v)
    if math.isnan(f):
        return none
    return format(f, spec)


def fms(seconds, none: str = "&ndash;") -> str:
    """Seconds as a readable duration (us / ms / s)."""
    if seconds is None:
        return none
    s = float(seconds)
    if math.isnan(s):
        return none
    if abs(s) < 1e-3:
        return f"{s * 1e6:.3g} &micro;s"
    if abs(s) < 1.0:
        return f"{s * 1e3:.3g} ms"
    return f"{s:.3g} s"


@contextlib.contextmanager
def figure(nrows: int = 1, ncols: int = 1, **kw):
    """``(fig, axes)`` under the page's matplotlib style; closed on exit."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from cycler import cycler

    style = dict(STYLE)
    style["axes.prop_cycle"] = cycler(color=SERIES)
    with plt.rc_context(style):
        fig, axes = plt.subplots(nrows, ncols, **kw)
        try:
            yield fig, axes
        finally:
            plt.close(fig)


def fig_html(fig, alt: str = "", dpi: Optional[int] = None) -> str:
    """The figure as an inline ``<img>`` (call inside :func:`figure`)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=dpi)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{esc(alt)}">'


def missing(what: str) -> str:
    return f'<div class="missing">{esc(what)}</div>'


def table(headers: Sequence[str], rows: Iterable[Sequence], *, cls: str = "",
          caption: str = "") -> str:
    """An HTML table. A cell is text (inserted as-is: escape it yourself) or
    ``(text, css_class)``. Numeric-looking columns are right-aligned by CSS."""
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for c in row:
            if isinstance(c, tuple):
                txt, klass = c
                cells.append(f'<td class="{klass}">{txt}</td>')
            else:
                cells.append(f"<td>{c}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    cap = f'<div class="caption">{caption}</div>' if caption else ""
    return (f'<div class="tblwrap"><table class="{cls}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>{cap}')


def panel(inner: str, caption: str = "") -> str:
    cap = f'<div class="caption">{caption}</div>' if caption else ""
    return f'<div class="panel">{inner}{cap}</div>'


def details(summary: str, inner: str, open_: bool = False) -> str:
    return (f'<details{" open" if open_ else ""}><summary>{summary}</summary>'
            f'<div class="detail-body">{inner}</div></details>')


def chip(text: str, status: str) -> str:
    return f'<span class="chip {STATUS_CLASS.get(status, "dim")}">{esc(text)}</span>'


def check_cell(check) -> tuple:
    """A :class:`~.records.Check` as ``(text, css_class)``."""
    p = check.passed
    val = fnum(check.value, ".3g")
    if p is None:
        return (f"{val} (not measured)", "dim" if not check.gating else "warn")
    klass = "ok" if p else ("bad" if check.gating else "warn")
    return (f"{val} {esc(check.op)} {fnum(check.limit, '.3g')}", klass)
