"""Swaps between neighbouring temperatures, from the ``[GB_VERT]`` log lines.

Every in-model block writes how often each pair of rungs was tried and how
often it was accepted. The page used to draw the pairs that occur in the log.
Older logs leave out the pairs without a try, so a pair that no block ever
tried was invisible: for three months every second one. Here every pair of the
ladder has its place, for every move, and one without a try is marked as such.
"""

import re

import numpy as np

_LINE = re.compile(r"\[GB_VERT (\w+)\][^\n]*?per rung pair -- ([^\n]*)")
_PAIR = re.compile(r"T(\d+)-T\d+: (\d+)/(\d+)")


def swap_counts(log_text, ntemps=None):
    """Count the swaps of every move, pair by pair.

    Args:
        log_text (str): The run's log.
        ntemps (int, optional): Rungs of the ladder. A log can show more, never
            fewer; without it the hottest pair in the log is taken as the last.

    Returns:
        dict: ``{move: (accepted, tried)}``, both ``(n_pairs,)`` int arrays,
        entry ``t`` for the pair of the rungs ``t`` and ``t + 1``.
    """
    seen, n_pairs = {}, max(int(ntemps or 0) - 1, 0)
    for line in _LINE.finditer(log_text):
        pairs = seen.setdefault(line.group(1), {})
        for pair in _PAIR.finditer(line.group(2)):
            t, accepted, tried = (int(g) for g in pair.groups())
            n_pairs = max(n_pairs, t + 1)
            total = pairs.setdefault(t, [0, 0])
            total[0] += accepted
            total[1] += tried
    out = {}
    for move, pairs in sorted(seen.items()):
        counts = np.zeros((2, n_pairs), dtype=np.int64)
        for t, total in pairs.items():
            counts[:, t] = total
        out[move] = (counts[0], counts[1])
    return out


def draw_swaps(ax, counts, *, red, dim):
    """Acceptance per pair, one line per move, with a gap at an untried pair.

    Args:
        ax: Matplotlib axes.
        counts (dict): From :func:`swap_counts`.
        red, dim (str): Colours for the marks and for the notes.
    """
    n_pairs = max((len(tried) for _, tried in counts.values()), default=0)
    if n_pairs == 0:
        ax.text(0.5, 0.5, "no [GB_VERT] rung-pair data", ha="center", va="center",
                color=dim, transform=ax.transAxes)
        return
    t = np.arange(n_pairs)
    never = np.zeros(n_pairs, dtype=bool)
    for move, (accepted, tried) in counts.items():
        share = np.where(tried > 0, 100.0 * accepted / np.maximum(tried, 1), np.nan)
        ax.plot(t, share, marker="o", ms=3, lw=1, label=move)
        never |= tried == 0
    if never.any():
        ax.plot(t[never], np.zeros(int(never.sum())), "x", color=red, ms=6, mew=2,
                clip_on=False, label="never tried by a move")
    ax.axhline(95.0, color=red, ls="--", lw=1)
    ax.text(0.02, 0.82, "→95% would mean empty↔empty leaked in", color=red, fontsize=7,
            transform=ax.transAxes)
    ax.set_xlim(-0.5, n_pairs - 0.5)
    ax.set_ylim(0, 105)
    ax.set_xlabel("cold rung of the pair (T→T+1)")
    ax.legend(fontsize=6, loc="lower left", bbox_to_anchor=(0.0, 0.06), framealpha=0.4)


def _short(n):
    for size, unit in ((10**9, "G"), (10**6, "M"), (10**3, "k")):
        if n >= size:
            return f"{n / size:.1f}{unit}"
    return str(int(n))


def swap_table(counts):
    """HTML table: how often every move tried every pair, ``never`` in red."""
    n_pairs = max((len(tried) for _, tried in counts.values()), default=0)
    if n_pairs == 0:
        return ""
    head = "".join(f"<th>{t}&ndash;{t + 1}</th>" for t in range(n_pairs))
    rows = "".join(
        f"<tr><td>{move}</td>" + "".join(
            f"<td>{_short(n)}</td>" if n else "<td style='color:var(--red)'>never</td>"
            for n in tried) + "</tr>"
        for move, (_, tried) in counts.items())
    return ("<div style='overflow-x:auto'><table style='border-collapse:collapse;font-size:11px'>"
            f"<tr><th style='text-align:left'>swaps tried between rungs</th>{head}</tr>{rows}"
            "</table></div>")
