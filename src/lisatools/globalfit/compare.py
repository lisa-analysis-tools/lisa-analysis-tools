"""Compare walkers: do they describe the same sky?

Two functions, for the cold chains of a fit:

- :func:`convergence`, also ``run.convergence()``, looks at all walkers of one store together. For every
  parameter it gives the mean and the width of each walker, R-hat, and the number of independent draws.
- :func:`compare_walkers` takes two sets of walkers, from one store or from two, and compares the
  log-likelihood, the number of sources per frequency band, the sources that only one set has, the
  parameters of the others, and the noise.

**What they can show.** Walkers of one run start alike and share proposals, so they are not independent:
agreement proves little, a disagreement is a clear sign that the chains have not mixed. Two runs with
different random seeds are an independent check of the sampling. Neither tests the model: the same
waveforms and priors can be wrong in the same way in both.

**R-hat** compares how far the walkers are from each other with how much each one moves. It is 1 if they
cannot be told apart. This is the version of Vehtari et al. (2021, https://doi.org/10.1214/20-BA1221),
which ArviZ has too: every walker is cut into two halves, so that a slow drift shows up, the values are
replaced by their ranks, so that outliers do no harm, and the widths are compared as well as the means.
With few independent draws, chance alone moves the walkers apart, so the limit for a large R-hat depends
on them: with four walkers 1.64 for 10 draws per walker, 1.05 for 100, and never below :data:`RHAT`.
Because of the ranks, R-hat hardly grows any more once a walker is a few widths away, and one walker of
many changes it little. So the distance of the farthest walker from the others is given too, and counts by
itself, by the rule of the next paragraph. Walkers that all sample the same distribution are reported in
about one of 1,000 parameters when the chains are slow, and in far fewer otherwise.

**The statistics of two sets.** A set has few walkers, so the spread between them says little. A
difference is measured with what each walker does by itself: its *width* is the standard deviation within the
walkers, and its *error* follows from the number of independent draws, that is from the
autocorrelation. A difference is reported when it is more than :data:`SHIFT` widths and more than
:data:`SURE` errors. With fewer than :data:`FEW` independent draws per walker, no such statement is
possible, and the tool says that the chain is too slow. For two sets of two walkers that sample the same
distribution, this rule raises about one false alarm in 10,000 parameters when the chains are slow, and
far fewer otherwise; for sets of one walker, about ten times more.

**Angles** are compared around their common mean, so a posterior across 0 is no difference. Turning the
polarisation by a quarter and the phase by half a turn (a quarter for an orbital phase) gives the same
signal; the tool counts the two as one. For massive black hole binaries this holds for the dominant mode
only: a walker in the other half is not reported, but its likelihood tells.

**Which binary is which.** In ``gb`` the sources come and go, so their slots mean nothing. The rule is
the one that a run uses when it makes a warm start from stored rows
(:mod:`lisatools.globalfit.warmstart.fit_from_store`): all binaries of both sets together are cut at the
gaps of their frequencies, and linked within a piece by frequency, its derivative, amplitude and sky
position, in units of their scatter. A cluster is one source. In all other branches a slot is one
source; those of two runs are paired so that the distances of their parameters are smallest.

Example:
    .. code-block:: python

        import lisatools
        from lisatools.globalfit.compare import compare_walkers

        run = lisatools.open_store("my_run_testing.h5")
        print(run.convergence())                            # all walkers together
        found = compare_walkers(run, [0, 1], walkers_b=[2, 3])
        print(found)
        found.parameters[found.parameters.verdict == "differs"]
"""

from __future__ import annotations

import dataclasses
import json
import typing

import numpy as np
from scipy.special import ndtri
from scipy.stats import chi2, rankdata

from .store import _NOISE, NotInStore, Store, _slice, open_store

__all__ = ["Comparison", "Convergence", "compare_walkers", "convergence", "effective_draws",
           "independent_draws", "r_hat"]

#: A difference matters from this many posterior widths on ...
SHIFT = 0.5
#: ... if it is this many times its error.
SURE = 6.0
#: Fewer independent draws per walker say nothing about a difference.
FEW = 10.0
#: The widths of the two sets differ from this ratio on.
WIDER = 1.5
#: An R-hat up to this is never large.
RHAT = 1.01
#: A set has a source that is there in this share of its draws, and has it not below the second.
HAS, LACKS = 0.5, 0.1
#: The edges of the frequency bands, in mHz.
BANDS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 100.0)
#: At most so many binaries are held in memory (100 bytes each); longer chains are thinned.
_MOST = 1_500_000
#: Numbers read in one go (100 MB).
_BLOCK = 12_500_000

_TURN = 2 * np.pi
#: Periods of the angles of the stock sources. What a store records comes on top.
_STOCK = ("gb", "vgb", "mbh", "emri", "sobbh")
_PERIODS = {"phi0": _TURN, "psi": np.pi, "alpha": _TURN, "phi_ref": _TURN, "phiS": _TURN,
            "phiK": _TURN, "Phi_phi0": _TURN, "Phi_r0": _TURN}
#: ``{branch: (phase, what a quarter turn of psi adds to it, its period then)}``.
_SAME_SIGNAL = {"gb": ("phi0", np.pi, _TURN), "vgb": ("phi0", np.pi, _TURN),
                "sobbh": ("phi0", np.pi / 2, np.pi), "mbh": ("phi_ref", np.pi / 2, np.pi)}


_ONE_RUN = ("These walkers belong to one run. They started alike and share proposals, so they are "
            "not\nindependent: agreement proves little, a difference is a clear sign.")
_ONE_WALKER = ("One walker: R-hat compares only its two halves. It cannot show that the walker is in a "
               "wrong place.")


# ----------------------------------------------------------------------
# The results
# ----------------------------------------------------------------------


#: How the columns of the next table are printed.
_DIGITS = {"mean_": ".7g", "width_": ".2g", "rhat": ".3f", "ess": ".0f", "draws": ".0f", "shift": ".2g"}


@dataclasses.dataclass
class Convergence:
    """What :func:`convergence` found. ``print`` gives the summary.

    Attributes:
        walkers: What was read, as text.
        table (pandas.DataFrame): One row for the log-likelihood, for the number of sources of every
            branch in which it changes, and for each parameter of each source. ``mean_0`` and ``width_0``
            are the mean and the standard deviation of walker 0, and so on. ``rhat`` is R-hat, and ``ess``
            the number of independent draws of all walkers together, both as in ArviZ. ``draws`` is the
            number of independent draws of one walker, looked at by itself: if the walkers sit in
            different places, ``ess`` stays small however long they run, and ``draws`` grows.
            ``walker`` is the one farthest from the others, and ``shift`` its distance from their mean, in
            posterior widths. The ``verdict`` is ``"same"``, ``"differs"`` (R-hat or the shift is larger
            than by chance), ``"too slow"`` (fewer than :data:`FEW` independent draws per walker, and no
            walker is so far away that this is enough) or ``"stuck"`` (a walker never moved).
        notes: What was left out, and why.
    """

    walkers: str
    table: typing.Any
    notes: list

    def __str__(self):
        table, number = self.table, sum(name.startswith("mean_") for name in self.table)
        order = {"stuck": 0, "differs": 1, "too slow": 2, "same": 3}
        shown = table
        if len(table) > 24:
            shown = table.loc[table.assign(order=table.verdict.map(order)).sort_values(
                ["order", "rhat"], ascending=[True, False]).index]
        if number > 4:          # too wide for a screen
            shown = shown[[name for name in shown if not name.startswith(("mean_", "width_"))]]
        lines = [self.walkers, "", _ONE_RUN if number > 1 else _ONE_WALKER, "",
                 _text(shown, 24, _DIGITS), ""]
        lines += [f"Note: {note}" for note in self.notes]
        rows = {verdict: table[table.verdict == verdict] for verdict in order}
        for verdict, words in (
                ("stuck", "A walker never moved in these"), ("differs", "The walkers differ"),
                ("too slow", f"Too slow to tell, below {FEW:.0f} independent draws per walker")):
            if len(rows[verdict]):
                lines.append(f"{words}: " + _names(rows[verdict].drop_duplicates(["branch", "source"])))
        if len(rows["same"]) == len(table):
            lines.append("No difference found. This is needed, but it is no proof: walkers that are all "
                         "wrong\nin the same way agree too.")
        return "\n".join(lines)


@dataclasses.dataclass
class Comparison:
    """What :func:`compare_walkers` found. ``print`` gives the summary.

    A *shift* is always first set minus second set, in posterior widths.

    Attributes:
        sets: What the two sets are, as text.
        independence: What an agreement of these two sets is worth.
        log_like (pandas.DataFrame): One row: for each set the ``mean`` and the ``spread`` in time
            within a walker, and the columns of ``parameters``. ``None`` if the data differ.
        counts (pandas.DataFrame): Sources per branch, and per frequency band (mHz) for ``gb``:
            the same columns.
        only_one (pandas.DataFrame): Sources that one set has and the other has not. ``held_a`` and
            ``held_b`` are the shares of draws with the source. ``moved_to`` is the distance, in
            frequency bins of 1 / Tobs, to the nearest source that only the other set has, if it is
            within 10 bins: the two may be one source in two places.
        parameters (pandas.DataFrame): One row per parameter of each source that both have:
            ``shift``, its ``error``, the ratio of the widths ``wider``, the independent ``draws``
            per walker, and the ``verdict``: ``"same"``, ``"differs"``, ``"wider"`` (the widths
            differ), ``"too slow"`` (too few independent draws) or ``"stuck"`` (a walker never
            moved). ``walker`` is the one farthest from the others. A binary of ``gb`` is named by
            its frequency in mHz.
        noise (pandas.DataFrame): The noise of the X channel at some frequencies: ``ratio`` of the
            two sets, and the columns of ``parameters``. ``None`` if the run did not sample it.
        notes: What could not be compared.
    """

    sets: tuple
    independence: str
    log_like: typing.Any
    counts: typing.Any
    only_one: typing.Any
    parameters: typing.Any
    noise: typing.Any
    notes: list

    @property
    def differences(self) -> list:
        """One line for each thing in which the sets differ; empty if none was found."""
        found = []
        for name, table in (("log-likelihood", self.log_like), ("number of sources", self.counts),
                            ("noise", self.noise)):
            if table is not None and (table.verdict == "differs").any():
                rows = table[table.verdict == "differs"]
                worst = rows.loc[rows["shift"].abs().idxmax()]
                size = f"{worst['shift']:+.1f} widths"
                found.append(f"{name}: " + {
                    "log-likelihood": lambda: size,
                    "noise": lambda: f"{size} at {worst.mhz:.3g} mHz, a factor {worst.ratio:.3g}",
                    "number of sources": lambda: f"{worst.branch} {worst.mhz}".rstrip()
                    + f" {worst.mean_a:.1f} and {worst.mean_b:.1f}"}[name]())
        if len(self.only_one):
            found.append(f"{len(self.only_one)} sources that only one set has")
        for verdict, words in (("differs", "are at different values"),
                               ("wider", "have different widths")):
            rows = self.parameters[self.parameters.verdict == verdict]
            if len(rows):
                sources = rows.drop_duplicates(["branch", "source"])
                found.append(f"{len(sources)} sources whose parameters {words} "
                             f"({_names(sources)})")
        return found

    def __str__(self):
        lines = ["Two sets of walkers", f"  A: {self.sets[0]}", f"  B: {self.sets[1]}", "",
                 self.independence, ""]
        if self.log_like is not None:
            found = self.log_like.iloc[0]
            lines += ["Log-likelihood", *(
                f"  {name}: {found['mean_' + name.lower()]:.1f}, moving by "
                f"{found['spread_' + name.lower()]:.1f} in time" for name in "AB"),
                f"  {found.verdict}: {found['shift']:+.2f} widths, with an error of {found.error:.2f}",
                ""]
        if len(self.counts):
            lines += ["Number of sources (mean, and spread in time within a walker)",
                      _text(self.counts), ""]
        if len(self.only_one):
            lines += [f"Sources that only one set has: {len(self.only_one)}", _text(self.only_one, 20),
                      ""]
        known = self.parameters
        compared = known.drop_duplicates(["branch", "source"]).branch.value_counts(sort=False)
        lines += ["Sources compared: " + ", ".join(f"{n} {name}" for name, n in compared.items()), ""]
        differ = known[known.verdict == "differs"]
        if len(differ):
            order = differ["shift"].abs().sort_values(ascending=False).index
            lines += ["Parameters at different values (A minus B, in posterior widths): "
                      f"{len(differ)} of {len(known)}", _text(differ.loc[order], 20), ""]
        wider = known[known.verdict == "wider"]
        if len(wider):
            lines += [f"Parameters with different widths (A over B): {len(wider)}", _text(wider, 10),
                      ""]
        stuck, slow = (known[known.verdict == verdict] for verdict in ("stuck", "too slow"))
        far = slow[slow["shift"].abs() > SURE * slow.error]
        for rows, words in (
                (stuck, "A walker never moved in these: "),
                (slow, f"Too slow to compare, below {FEW:.0f} independent draws per walker: "),
                (far, "Of the slow ones, far apart all the same: ")):
            if len(rows):
                lines += [words + _names(rows.drop_duplicates(["branch", "source"]))]
        lines += [""] if len(stuck) + len(slow) else []
        if self.noise is not None:
            lines += ["Noise of the X channel, A over B", _text(self.noise), ""]
        lines += [f"Note: {note}" for note in self.notes]
        found = self.differences
        if found:
            lines += [f"The sets differ in {len(found)} respects:", *(f"  - {line}" for line in found)]
        else:
            seen = known[known.verdict == "same"].error
            lines += ["No difference found." + (
                f" Half of the parameters could have shown one of {SURE * seen.median():.1f} widths."
                if len(seen) else "")]
        return "\n".join(lines)


def _names(sources, most=8):
    names = [f"{row.branch} {row.source}" if row.source != "" else f"number of {row.branch}"
             if row.branch else "log-likelihood" for row in sources.itertuples()]
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _text(table, most=None, digits=None):
    shown = table if most is None else table.head(most)
    exact = {name: lambda x, form=form: format(x, form) for name in shown
             for start, form in (digits or {"mean_": ".8g"}).items() if name.startswith(start)}
    text = shown.to_string(index=False, float_format=lambda x: f"{x:.4g}", na_rep="",
                           formatters=exact)
    lines = ["  " + line for line in text.split("\n")]
    if len(shown) < len(table):
        lines.append(f"  ... and {len(table) - len(shown)} more")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# Two sets of chains
# ----------------------------------------------------------------------


def independent_draws(chains) -> np.ndarray:
    """How many independent draws one walker is worth, for each quantity.

    The autocorrelation is averaged over the walkers, each around its own mean, and summed up to five
    times its own length (Sokal). A chain around its own mean looks shorter than it is; the part that
    this takes away is put back. Without that, a chain with 5 independent draws would claim 17.

    Args:
        chains: One array ``[draw, quantity]`` per walker. The lengths may differ.

    Returns:
        np.ndarray: One number per quantity, at least 1; the average over the walkers.
    """
    longest = max(len(chain) for chain in chains)
    length = np.mean([len(chain) for chain in chains])
    size = 2 ** int(np.ceil(np.log2(2 * longest)))
    products = 0.0
    for chain in chains:
        power = np.abs(np.fft.rfft(chain - chain.mean(axis=0), size, axis=0)) ** 2
        products = products + np.fft.irfft(power, size, axis=0)[:longest]
    with np.errstate(invalid="ignore", divide="ignore"):
        measured = products / products[0]
    # Rounding gives a chain that stays where it is a variance above 0, but no range.
    moved = np.any([np.ptp(chain, axis=0) > 0 for chain in chains], axis=0)
    measured[:, ~moved] = 1.0
    time = np.zeros(measured.shape[1])
    lags, columns = np.arange(longest)[:, None], np.arange(measured.shape[1])
    for _ in range(5):
        summed = 2 * np.cumsum(measured + (1 - measured) * time / length, axis=0) - 1
        enough = lags >= 5 * summed
        stop = np.where(enough.any(axis=0), enough.argmax(axis=0), longest - 1)
        time = np.clip(summed[stop, columns], 1.0, length)
    return np.where(moved, length / time, 1.0)


def _shifts(a, b) -> dict:
    """Compare quantities of two sets, see :class:`Comparison`.

    Args:
        a: One array ``[draw, quantity]`` per walker of the first set.
        b: The same for the second set.
    """
    chains = [*a, *b]
    draws = independent_draws(chains)
    means = np.array([chain.mean(axis=0) for chain in chains])
    variances = np.array([chain.var(axis=0) for chain in chains])
    # A walker with n independent draws sees (1 - 1/n) of the variance.
    variances = variances / np.maximum(1 - 1 / np.maximum(draws, 2.0), 0.5)
    moved = np.array([np.ptp(chain, axis=0) > 0 for chain in chains])
    variances = np.where(moved, variances, 0.0)
    in_a = np.arange(len(chains)) < len(a)

    def width(which):
        many = np.maximum(moved[which].sum(axis=0), 1)
        return np.sqrt(variances[which].sum(axis=0) / many)

    error = _error(a, b, draws)
    with np.errstate(invalid="ignore", divide="ignore"):
        shift = (means[in_a].mean(axis=0) - means[~in_a].mean(axis=0)) / width(slice(None))
        ratio = width(in_a) / width(~in_a)
        others = np.array([np.median(np.delete(means, i, axis=0), axis=0) for i in range(len(means))])
        farthest = np.abs(means - others).argmax(axis=0)
    # The widths differ if the mean squared deviations do, by the same rule. So a second mode that is
    # visited now and then is no difference as long as it was visited too rarely to tell.
    squares = [(chain - mean) ** 2 for chain, mean in zip(chains, means)]
    draws_squares = independent_draws(squares)
    with np.errstate(invalid="ignore", divide="ignore"):
        scatter = np.sqrt(np.mean([square.var(axis=0) for square in squares], axis=0))
        gap = (np.mean([s.mean(axis=0) for s in squares[:len(a)]], axis=0)
               - np.mean([s.mean(axis=0) for s in squares[len(a):]], axis=0)) / scatter
        wide = ((np.abs(np.log(ratio)) > np.log(WIDER)) & (draws_squares >= FEW)
                & (np.abs(gap) > SURE * _error(a, b, draws_squares)))
    differs = (np.abs(shift) > SHIFT) & (np.abs(shift) > SURE * error)
    verdict = np.select(
        [~moved.all(axis=0), draws < FEW, differs, wide], ["stuck", "too slow", "differs", "wider"],
        "same")
    return {"shift": shift, "error": error, "wider": ratio, "draws": draws, "verdict": verdict,
            "farthest": farthest, "mean_a": means[in_a].mean(axis=0),
            "mean_b": means[~in_a].mean(axis=0), "width": width(slice(None))}


def _scores(values):
    """The ranks of all numbers ``[draw, walker, quantity]`` together, as draws of a unit Gaussian."""
    ranks = rankdata(values.reshape(-1, values.shape[-1]), axis=0)
    return ndtri((ranks - 0.375) / (len(ranks) + 0.25)).reshape(values.shape)


def _halves(chains):
    """The first and the second half of each walker as walkers of their own."""
    chains = np.stack(chains, axis=1)
    half = len(chains) // 2
    return np.concatenate([chains[:half], chains[-half:]], axis=1)


def r_hat(chains) -> np.ndarray:
    """R-hat of each quantity: rank-normalized, of split chains, for the means and for the widths.

    The same as ``arviz.rhat``; see the module.

    Args:
        chains: One array ``[draw, quantity]`` per walker, all of one length.

    Returns:
        np.ndarray: One number per quantity. 1 if the walkers cannot be told apart.
    """
    halves = _halves(chains)
    size = len(halves)

    def ratio(values):
        between = values.mean(axis=0).var(axis=0, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.sqrt(between / values.var(axis=0, ddof=1).mean(axis=0) + (size - 1) / size)

    folded = np.abs(halves - np.median(halves, axis=(0, 1)))
    return np.maximum(ratio(_scores(halves)), ratio(_scores(folded)))


def effective_draws(chains) -> np.ndarray:
    """How many independent draws all walkers together are worth, for the mean of each quantity.

    The same as ``arviz.ess``, the "bulk" effective sample size: the autocorrelation of the ranks, summed
    up to where its pairs become negative (Geyer). Walkers that disagree count as a long correlation. For
    one walker by itself, see :func:`independent_draws`.

    Args:
        chains: One array ``[draw, quantity]`` per walker, all of one length.

    Returns:
        np.ndarray: One number per quantity.
    """
    scores = _scores(_halves(chains))
    size, many = scores.shape[:2]
    power = np.abs(np.fft.rfft(scores - scores.mean(axis=0), 2 * size, axis=0)) ** 2
    products = np.fft.irfft(power, 2 * size, axis=0)[:size].mean(axis=1) / size
    total = products[0] + scores.mean(axis=0).var(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        measured = 1 - (products[0] * size / (size - 1) - products) / total
    measured[0] = 1.0
    pairs = measured[:size // 2 * 2].reshape(size // 2, 2, -1)
    summed = pairs.sum(axis=1)
    last = max(0, (size - 3) // 2)          # as in ArviZ: without the longest lags
    enough = summed[:last + 1] <= 0
    enough[last] = True
    stop = enough.argmax(axis=0)
    inside = np.arange(len(summed))[:, None] < stop
    time = 2 * np.where(inside, np.minimum.accumulate(summed, axis=0), 0.0).sum(axis=0) - 1
    each = np.arange(len(stop))
    even = pairs[stop, 0, each]             # of the first pair that is not summed
    time += np.where(summed[stop, each] < 0, np.maximum(even, 0.0), even)
    return size * many / np.maximum(time, 1 / np.log10(size * many))


def _by_chance(draws, walkers):
    """The R-hat that walkers of one distribution hardly ever exceed, see the module."""
    halves = 2 * walkers
    spread = chi2.ppf(1 - 1e-4, halves - 1) / (halves - 1)
    # The last factor is the one of _error.
    return np.maximum(RHAT, np.sqrt(1 + 2 * spread / draws * (1 + 4 / draws) ** 2))


def _error(a, b, draws):
    """The error of the difference of two means, in widths."""
    number = np.array([len(a), len(b)])[:, None] * draws
    # The last factor is measured: what the error lacks when the draws are few.
    return np.sqrt((1 / number).sum(axis=0)) * (1 + 4 / draws)


def _turned(branch, names, chains, periods) -> tuple:
    """The chains with every angle near one common value, and the period of each column.

    Args:
        branch: The type of source.
        names: The names of the columns.
        chains: One array ``[draw, column]`` per walker, of one source.
        periods: ``{name: period}``.
    """
    chains, periods = [np.array(chain, dtype=float) for chain in chains], dict(periods)

    def center(column, period):
        angles = np.concatenate([chain[:, column] for chain in chains]) * _TURN / period
        return np.angle(np.exp(1j * angles).mean()) * period / _TURN

    phase, step, period = _SAME_SIGNAL.get(branch, (None, None, None))
    if phase in names and "psi" in names:
        psi, phi, quarter = names.index("psi"), names.index(phase), np.pi / 2
        middle = center(psi, quarter)
        for chain in chains:
            turns = np.floor((chain[:, psi] - middle) / quarter + 0.5)
            chain[:, phi] -= turns * step
        periods.update({"psi": quarter, phase: period})
    for column, name in enumerate(names):
        if name in periods:
            period = periods[name]
            start = center(column, period) - period / 2
            for chain in chains:
                chain[:, column] = (chain[:, column] - start) % period + start
    return chains, periods


# ----------------------------------------------------------------------
# One set in one store
# ----------------------------------------------------------------------


@dataclasses.dataclass
class _Set:
    """Some walkers of one store, from one iteration on."""

    run: Store
    walkers: list
    first: int

    @property
    def rows(self):
        return range(self.first, self.run.iterations)

    def describe(self):
        return (f"{self.run._given_path}, walkers {', '.join(map(str, self.walkers))}, iterations "
                f"{self.first} to {self.run.iterations - 1}")

    def chains(self, branch, leaves):
        """``{leaf: one array [draw, parameter] per walker}``, without the draws that lack it."""
        source, parts = self.run[branch], {leaf: [[] for _ in self.walkers] for leaf in leaves}
        step = max(1, _BLOCK // (self.run.nwalkers * source.nleaves_max * source.ndim))
        for start in range(0, len(self.rows), step):
            values, live = source._chain(self.rows[start:start + step], 0)
            for leaf in leaves:
                for part, walker in zip(parts[leaf], self.walkers):
                    part.append(values[:, walker, leaf][live[:, walker, leaf]])
        return {leaf: [np.concatenate(part) for part in each] for leaf, each in parts.items()}

    def seeds(self):
        return set(self.run.sessions().seed.dropna())


def _first_row(run, discard):
    """The middle of what the last stage has stored, unless it is given."""
    if discard is not None:
        return int(discard)
    starts = run.stages().first_iteration.dropna()
    first = int(starts.iloc[-1]) if len(starts) else 0
    return (first + run.iterations) // 2 if run.iterations - first >= 20 else run.iterations // 2


def _open(run):
    return run if isinstance(run, Store) else open_store(run)


def _check(run, walkers):
    walkers = [run._check_walker(walker) for walker in walkers]
    if not walkers or len(set(walkers)) < len(walkers):
        raise ValueError("Give at least one walker for each set, and none twice.")
    return walkers


def _periods(run, branch, basis="sampling"):
    known = {name: _PERIODS[name] for name in run[branch].parameters(basis)
             if name in _PERIODS and branch in _STOCK}
    if basis == "physical" and run[branch].transform is not None:
        return known
    try:
        table = run[branch].priors().period
        known.update({name: period for name, period in table.items() if period == period})
    except NotInStore:
        pass
    return known


# ----------------------------------------------------------------------
# All walkers of one store
# ----------------------------------------------------------------------


def convergence(run, walkers=None, *, discard=None, basis="sampling") -> Convergence:
    """How well the walkers of one store agree, for every parameter of every source.

    Galactic binaries are left out: they come and go, so a slot is not one source, and an R-hat of a slot
    means nothing. What has a meaning is their number, which is in the table. To compare the binaries
    themselves, use :func:`compare_walkers`.

    Args:
        run: A :class:`~lisatools.globalfit.store.Store` or its file.
        walkers: A list of walkers. ``None`` means all of them.
        discard: Leave out this many iterations at the beginning. By default, the second half of the
            last stage is used (of the store, if that stage is still short).
        basis: ``"sampling"`` or ``"physical"``, see :meth:`~lisatools.globalfit.store.Branch.samples`.

    Returns:
        Convergence: The table, and with ``print`` a summary.

    Raises:
        ValueError: There are fewer than four iterations.
    """
    run = _open(run)
    chosen = _Set(run, _check(run, run._walkers() if walkers is None else walkers),
                  _first_row(run, discard))
    if len(chosen.rows) < 4:
        raise ValueError("There are fewer than four iterations.")

    def whole(table):
        return list(table[chosen.walkers].to_numpy(float).T[:, :, None])

    rows = _agreement("", "", ["log_like"], whole(run.log_like(chosen.first)), {}, chosen.walkers)
    parameters, notes = [], []
    for name, branch in run.items():
        number = branch.n_sources(chosen.first)
        counts = number[chosen.walkers].to_numpy()
        if np.ptp(counts):
            rows += _agreement(name, "", ["n_sources"], whole(number), {}, chosen.walkers)
        if not branch._slots_are_sources(counts):
            notes.append(f"the sources of {name} come and go, so a slot is not one source and has no "
                         "R-hat. Look at their number; compare_walkers links them by frequency.")
            continue
        try:
            names, periods = branch.parameters(basis), _periods(run, name, basis)
            chains = chosen.chains(name, range(branch.nleaves_max))
            full = max(len(chain) for each in chains.values() for chain in each)
            for leaf, each in chains.items():
                lengths = {len(chain) for chain in each}
                if lengths == {0}:
                    continue
                if lengths != {full} or full < 4:
                    notes.append(f"{name} {leaf} is not there in every iteration of every walker, and "
                                 "is left out.")
                    continue
                if basis == "physical":
                    each = [branch._to_physical(chain, np.full(full, leaf)) for chain in each]
                each, turns = _turned(name, names, each, periods)
                parameters += _agreement(name, leaf, names, each, turns, chosen.walkers)
        except NotInStore as problem:
            notes.append(f"{name} is left out: {problem}")
    return Convergence(chosen.describe(), run._pandas.DataFrame(rows + parameters), notes)


def _agreement(branch, source, names, chains, periods, walkers):
    """The rows of :attr:`Convergence.table` for some quantities, ``[draw, quantity]`` per walker."""
    moved = np.array([np.ptp(chain, axis=0) > 0 for chain in chains])
    means = np.array([chain.mean(axis=0) for chain in chains])
    widths = np.array([chain.std(axis=0) for chain in chains])
    rhat, ess = r_hat(chains), effective_draws(chains)
    # Two estimates. The first is also right if the walkers disagree. If they agree, the second scatters
    # less, and if not, it is too small.
    draws = np.fmax(independent_draws(chains), ess / len(chains))
    # A number of sources that stays the same is no defect, but it may be another one in each walker.
    still = ~moved.all(axis=0) if source != "" else ~moved.any(axis=0) & (np.ptp(means, axis=0) > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        others = (means.sum(axis=0) - means) / (len(means) - 1)
        shifts = (means - others) / np.sqrt(np.mean(widths**2, axis=0))
        farthest = np.abs(shifts).argmax(axis=0)
        shift = shifts[farthest, np.arange(len(names))]
        far = (np.abs(shift) > SHIFT) & (np.abs(shift) > SURE * _error(chains[:1], chains[1:], draws))
    verdict = np.select(
        [still, far, draws < FEW, rhat > _by_chance(draws, len(chains))],
        ["stuck" if source != "" else "differs", "differs", "too slow", "differs"], "same")
    rows = []
    for i, name in enumerate(names):
        turn = periods.get(name)
        rows.append({
            "branch": branch, "source": source, "parameter": name,
            **{f"mean_{w}": mean % turn if turn else mean for w, mean in zip(walkers, means[:, i])},
            **{f"width_{w}": width for w, width in zip(walkers, widths[:, i])},
            "rhat": rhat[i], "ess": ess[i], "draws": draws[i], "verdict": verdict[i],
            "walker": walkers[farthest[i]], "shift": shift[i]})
    return rows


# ----------------------------------------------------------------------
# The comparison
# ----------------------------------------------------------------------


def compare_walkers(run_a, walkers_a=None, run_b=None, walkers_b=None, *, discard=None, draws=250,
                    bands=BANDS) -> Comparison:
    """Compare two sets of walkers.

    Args:
        run_a: The store of the first set: a :class:`~lisatools.globalfit.store.Store` or its file.
        walkers_a: Its walkers. ``None`` means all of them, or the first half if there is one store.
        run_b: The store of the second set; the same one if left out.
        walkers_b: Its walkers. ``None`` means all of them, or the others if there is one store.
        discard: Leave out this many iterations at the beginning of each store. By default, the
            second half of the last stage is compared (of the store, if that stage is still short).
        draws: Use at most about this many iterations for the galactic binaries, evenly spaced.
        bands: The edges of the frequency bands in mHz, for the number of galactic binaries.

    Returns:
        Comparison: Tables, and with ``print`` a summary.

    Raises:
        ValueError: A walker is in both sets, or the stores have no branch in common.
        NotInStore: Something is missing in a store, such as the way to physical parameters.
    """
    run_a = _open(run_a)
    run_b = run_a if run_b is None else _open(run_b)
    one_store = run_a.path == run_b.path
    if one_store:
        run_b = run_a
    everyone = [list(range(run.nwalkers)) for run in (run_a, run_b)]
    if walkers_a is None:
        rest = set(everyone[0]) - set(walkers_b or ())
        walkers_a = everyone[0] if not one_store else (
            sorted(rest) if walkers_b else everyone[0][:run_a.nwalkers // 2])
    if walkers_b is None:
        walkers_b = [w for w in everyone[1] if not one_store or w not in walkers_a]
    a = _Set(run_a, _check(run_a, walkers_a), _first_row(run_a, discard))
    b = _Set(run_b, _check(run_b, walkers_b), _first_row(run_b, discard))
    if one_store and set(a.walkers) & set(b.walkers):
        raise ValueError(f"Walkers {sorted(set(a.walkers) & set(b.walkers))} are in both sets.")
    if min(len(a.rows), len(b.rows)) < 4:
        raise ValueError("There are fewer than four iterations to compare.")
    common = [name for name in run_a if name in run_b]
    if not common:
        raise ValueError("The two stores have no branch in common.")

    pandas, notes = run_a._pandas, []
    alone = [name for run, other in ((run_a, run_b), (run_b, run_a)) for name in run
             if name not in other]
    if alone:
        notes.append(f"only one run has the branches {', '.join(alone)}.")
    same_data = one_store or _same_data(run_a, run_b)
    if not same_data:
        notes.append("the runs analysed different data, so their likelihoods are not compared.")

    counts, only, tables = [], [], []
    for branch in common:
        if branch not in _NOISE:
            counts.append(_count(a, b, branch, "", [
                each.run[branch].n_sources(each.first).to_numpy(float) for each in (a, b)]))
        try:
            pairs, missing, periods = _sources(a, b, branch, draws, bands, counts, notes)
        except NotInStore as problem:
            notes.append(f"{branch} is not compared: {problem}")
            continue
        only += missing
        tables += [_parameters(branch, label, a, b, *pair, periods) for label, *pair in pairs]
    parameters = pandas.DataFrame([row for table in tables for row in table], columns=[
        "branch", "source", "parameter", "shift", "error", "wider", "draws", "verdict", "walker",
        "mean_a", "mean_b", "width"])
    only = pandas.DataFrame(only, columns=[
        "branch", "source", "only_in", "held_a", "held_b", "snr", "moved_to"])
    return Comparison(
        sets=(a.describe(), b.describe()), independence=_independence(a, b, one_store),
        log_like=_log_like(a, b) if same_data else None,
        counts=pandas.DataFrame([row for rows in counts for row in rows], columns=[
            "branch", "mhz", "mean_a", "spread_a", "mean_b", "spread_b", "shift", "error", "draws",
            "verdict"]),
        only_one=only, parameters=parameters, noise=_noise(a, b, notes), notes=notes)


def _same_data(run_a, run_b):
    try:
        one, two = (run.record("data/source") for run in (run_a, run_b))
        return (one["start"], one["duration"]) == (two["start"], two["duration"]) and np.allclose(
            one["rms"], two["rms"], rtol=1e-6, atol=0)
    except (NotInStore, KeyError, TypeError):       # not recorded, or left out of a copy
        grids = [run.domain_settings() for run in (run_a, run_b)]
        return grids[0].args == grids[1].args


def _independence(a, b, one_store):
    if one_store:
        return _ONE_RUN
    seeds = a.seeds(), b.seeds()
    if not all(seeds):
        return ("Two runs. At least one store does not say its random seed. If the seeds differ, this "
                "is an\nindependent check of the sampling (not of the model).")
    if seeds[0] & seeds[1]:
        return ("Two runs with the same random seed. They are not an independent check: agreement "
                "proves\nlittle, a difference is a clear sign.")
    return ("Two runs with different random seeds: an independent check of the sampling. It does not "
            "test\nthe model, which both share.")


def _log_like(a, b):
    values = [each.run.log_like(each.first)[each.walkers].to_numpy(float) for each in (a, b)]
    return a.run._pandas.DataFrame([_row(values)])


def _row(values):
    """One quantity of two sets, ``[draw, walker]`` each, as a row of a table."""
    found = _shifts(*([column[:, None] for column in value.T] for value in values))
    row = {key: found[key][0] for key in ("shift", "error", "draws", "verdict")}
    if row["verdict"] == "stuck":       # a number that stays the same is no defect here
        gap = values[0].mean() - values[1].mean()
        if not any(value.var(axis=0).any() for value in values):
            row.update(shift=np.sign(gap) * np.inf if gap else 0.0, error=0.0, draws=np.nan,
                       verdict="differs" if gap else "same")
        elif row["draws"] < FEW:
            row["verdict"] = "too slow"
        else:
            sure = abs(row["shift"]) > max(SHIFT, SURE * row["error"])
            row["verdict"] = "differs" if sure else "same"
    return {**{f"{what}_{name}": number for name, value in zip("ab", values) for what, number in (
                ("mean", value.mean()), ("spread", np.sqrt(value.var(axis=0).mean())))}, **row}


def _count(a, b, branch, band, values):
    """The rows of the table with the number of sources; ``values`` are ``[draw, walker]``."""
    chosen = [value[:, each.walkers] for value, each in zip(values, (a, b))]
    return [{"branch": branch, "mhz": band, **_row(chosen)}]


def _parameters(branch, label, a, b, chains_a, chains_b, names, periods):
    """The rows of the table of parameters for one source."""
    walkers = [*(f"A{w}" for w in a.walkers), *(f"B{w}" for w in b.walkers)]
    kept = [i for i, chain in enumerate([*chains_a, *chains_b]) if len(chain) >= 4]
    chains, periods = _turned(branch, names, [[*chains_a, *chains_b][i] for i in kept], periods)
    split = sum(i < len(chains_a) for i in kept)
    if not 0 < split < len(kept):
        return []
    found = _shifts(chains[:split], chains[split:])
    rows = []
    for i, name in enumerate(names):
        row = {key: found[key][i] for key in ("shift", "error", "wider", "draws", "verdict")}
        turn = periods.get(name)
        means = {key: found[key][i] % turn if turn else found[key][i] for key in ("mean_a", "mean_b")}
        rows.append({"branch": branch, "source": label, "parameter": name, **row,
                     "walker": walkers[kept[found["farthest"][i]]], **means,
                     "width": found["width"][i]})
    return rows


def _sources(a, b, branch, draws, bands, counts, notes):
    """The sources of a branch: those in both sets, and those in one.

    Returns:
        tuple: ``(pairs, only_one, periods)`` with ``pairs`` as ``[(label, chains of the first set,
        chains of the second, names of the columns)]``.
    """
    source = a.run[branch]
    if source.parameters() != b.run[branch].parameters():
        raise NotInStore(f"the parameters differ: {source.parameters()} and "
                         f"{b.run[branch].parameters()}.")
    periods = _periods(a.run, branch)
    live = [each.run[branch].n_sources(each.first)[each.walkers].to_numpy() for each in (a, b)]
    if not all(each.run[branch]._slots_are_sources(value) for value, each in zip(live, (a, b))):
        return (*_binaries(a, b, branch, draws, bands, counts, notes), periods)
    names = source.parameters()
    chains = [each.chains(branch, range(each.run[branch].nleaves_max)) for each in (a, b)]
    if a.run is b.run:
        pairs = [(leaf, leaf) for leaf in chains[0]]
    else:
        pairs = _pair(branch, names, chains, periods)
    held = [{leaf: sum(map(len, each)) / (len(each) * len(s.rows)) for leaf, each in part.items()}
            for part, s in zip(chains, (a, b))]
    both, missing = [], []
    for i, j in pairs:
        share = (held[0].get(i, 0.0), held[1].get(j, 0.0))
        if min(share) > LACKS:
            both.append((i, chains[0][i], chains[1][j], names))
        elif max(share) >= HAS:
            missing.append((branch, i if share[0] else j, "AB"[int(share[1] > share[0])], *share, np.nan,
                            np.nan))
    return both, missing, periods


def _pair(branch, names, chains, periods):
    """Pair the slots of two runs so that the distances between their sources are smallest."""
    from scipy.optimize import linear_sum_assignment

    slots = [[leaf for leaf, each in part.items() if any(map(len, each))] for part in chains]
    cost = np.zeros((len(slots[0]), len(slots[1])))
    for i, one in enumerate(slots[0]):
        for j, two in enumerate(slots[1]):
            parts = [np.concatenate(chains[k][leaf]) for k, leaf in ((0, one), (1, two))]
            (x, y), _ = _turned(branch, names, parts, periods)
            spread = np.sqrt((x.var(axis=0) + y.var(axis=0)) / 2) + 1e-300
            distance = np.abs(np.median(x, axis=0) - np.median(y, axis=0)) / spread
            cost[i, j] = np.minimum(distance, 10.0).mean() - 1e-6 * (one == two)
    pairs = [(slots[0][i], slots[1][j]) for i, j in zip(*linear_sum_assignment(cost))]
    pairs += [(leaf, None) for leaf in slots[0] if leaf not in {i for i, _ in pairs}]
    pairs += [(None, leaf) for leaf in slots[1] if leaf not in {j for _, j in pairs}]
    return pairs


# ----------------------------------------------------------------------
# Galactic binaries
# ----------------------------------------------------------------------


def _binaries(a, b, branch, draws, bands, counts, notes):
    """The sources of a branch whose slots mean nothing, see the module. As :func:`_sources`."""
    from .warmstart.fit_from_store import resplit_blends, segment_f0, split_single_linkage

    names = [*a.run[branch].parameters(), "ln_A", "fdot"]
    if a.run is b.run and a.first == b.first:
        table = _read_binaries(a.run, branch, [*a.walkers, *b.walkers], a.first, draws)
    else:
        parts = [_read_binaries(each.run, branch, each.walkers, each.first, draws) for each in (a, b)]
        parts[1]["walker"] += len(a.walkers)
        table = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    many = table.pop("many")            # draws of each walker
    if many.min() < 4:
        raise NotInStore(f"the store has its parameters for {many.min()} of these iterations.")
    in_a = np.arange(len(many)) < len(a.walkers)
    counts += _counts_in_bands(a, b, branch, table, many, bands)

    # One draw of one walker is one sample of the sky; ``sample`` numbers them.
    sample = table["walker"] * int(many.max()) + table["draw"]
    total, bin_width = int(many.sum()), 1 / min(_duration(each.run) for each in (a, b))
    middle = table["middle"]
    bins, islands, _, _ = segment_f0(middle, bin_width, total)
    order = np.argsort(bins, kind="stable")
    rng, stats = np.random.default_rng(7), dict(
        basis="observable", satellite_merges=0, blend_resplits=0, blend_unsplit=0)
    columns = [names.index(name) for name in ("ln_A", "fdot", "alpha", "sin_delta")]
    both, missing, faint = [], [], 0
    for low, high in islands:
        rows = order[np.searchsorted(bins, low, sorter=order):np.searchsorted(bins, high, sorter=order)]
        amplitude, chirp, alpha, sin_delta = table["values"][rows][:, columns].T
        # The columns that the functions of the warm start read; the last one carries the row.
        features = np.zeros((len(rows), 9))
        features[:, [0, 1, 2, 6, 7]] = np.column_stack(
            [amplitude, middle[rows], chirp, alpha, sin_delta])
        features[:, 8] = rows
        labels = split_single_linkage(features, rng, bin_width, stats)
        for label in range(labels.max() + 1):
            cluster = features[labels == label]
            for piece, samples in resplit_blends(
                    cluster, sample[cluster[:, 8].astype(int)], total, 2.0, rng, bin_width, stats):
                chosen = _one_per_sample(piece, samples)
                walker = table["walker"][chosen]
                held = np.bincount(walker, minlength=len(many)) / many
                share = held[in_a].mean(), held[~in_a].mean()
                if max(share) < HAS:
                    faint += 1
                    continue
                frequency = float(np.median(middle[chosen]))
                label = f"{np.median(table['values'][chosen, names.index('f0')]):.6f}"
                if min(share) <= LACKS:
                    missing.append([branch, label, "AB"[int(share[1] > share[0])], *share,
                                    float(np.sqrt(np.median(table["h_h"][chosen]))), frequency])
                    continue
                chains = [table["values"][chosen[walker == w]] for w in range(len(many))]
                split = len(a.walkers)
                both.append((label, chains[:split], chains[split:], names))
    if faint:
        notes.append(f"{faint} clusters of {branch} are in less than half of the draws of both sets "
                     "(faint sources, or fragments) and are left out.")
    listed = []
    for *row, frequency in missing:     # with the nearest source that only the other set has
        far = [abs(frequency - other[-1]) / bin_width for other in missing if other[2] != row[2]]
        listed.append((*row, min(far) if far and min(far) <= 10 else np.nan))
    return both, listed


def _duration(run):
    grid = run.domain_settings()
    return float(getattr(grid, "Tobs", None) or 1 / grid.df)


def _read_binaries(run, branch, walkers, first, draws):
    """All live sources of these walkers, at no more than about ``draws`` iterations.

    Returns:
        dict: One entry per source: ``values`` (the sampled parameters, ln A and fdot), ``middle``
        (the frequency in the middle of the data, Hz), ``h_h``, ``walker`` (its place in ``walkers``)
        and ``draw``. And ``many``, the draws of each walker.
    """
    source = run[branch]
    sources = source.n_sources(first)[walkers].to_numpy()
    rows = range(first, run.iterations)
    most = min(draws, max(4, int(_MOST / 2 / max(sources.sum(axis=1).mean(), 1.0))))
    rows = rows[::max(1, -(-len(rows) // most))]
    physical = {name: i for i, name in enumerate(source.parameters("physical"))}
    half, parts, draw = _duration(run) / 2, [], 0
    step = max(1, _BLOCK // (run.nwalkers * source.nleaves_max * source.ndim))
    for start in range(0, len(rows), step):
        block = rows[start:start + step]
        chain, live = (each[:, walkers] for each in source._chain(block, 0))
        # A copy of a store may lack the parameters of some rows. These are no draws.
        there = live.any(axis=(1, 2)) | ~sources[[row - first for row in block]].any(axis=1)
        chain, live = chain[there], live[there]
        where = np.argwhere(live)
        sampled = chain[live]
        wave = source._to_physical(sampled, where[:, 2])
        f0, fdot = wave[:, physical["f0"]], wave[:, physical["fdot"]]
        try:
            h_h = source._sub(lambda sub, pick=_slice(block): sub.get_value("h_h", slice_vals=pick),
                              block.stop)[:, walkers][there][live]
        except NotInStore:
            h_h = np.full(len(sampled), np.nan)
        parts.append({
            "values": np.column_stack([sampled, np.log(wave[:, physical["A"]]), fdot]),
            "middle": f0 + fdot * half, "h_h": h_h, "walker": where[:, 1].astype(np.int32),
            "draw": (draw + where[:, 0]).astype(np.int32)})
        draw += int(there.sum())
    table = {key: np.concatenate([part.pop(key) for part in parts]) for key in list(parts[0])}
    return {**table, "many": np.full(len(walkers), draw)}


def _one_per_sample(piece, samples):
    """The rows of a cluster, in order, with one source per sample: the one nearest to its middle."""
    used = piece[:, [0, 1, 2, 6, 7]]
    middle = np.median(used, axis=0)
    scatter = np.median(np.abs(used - middle), axis=0)
    distance = (np.abs(used - middle) / np.where(scatter > 0, scatter, np.inf)).sum(axis=1)
    order = np.lexsort((distance, samples))
    first = np.unique(samples[order], return_index=True)[1]
    return piece[order[first], 8].astype(int)


def _counts_in_bands(a, b, branch, table, many, bands):
    f0 = table["values"][:, a.run[branch].parameters().index("f0")]
    longest, split, rows = int(many.max()), len(a.walkers), []
    where = np.digitize(f0, bands) - 1
    for band in range(len(bands) - 1):
        inside = where == band
        number = np.bincount(table["walker"][inside] * longest + table["draw"][inside],
                             minlength=longest * len(many)).reshape(len(many), longest).T
        if number.any():
            values = [np.zeros((many[i], each.run.nwalkers)) for i, each in ((0, a), (split, b))]
            for value, each, at in ((values[0], a, 0), (values[1], b, split)):
                value[:, each.walkers] = number[:len(value), at:at + len(each.walkers)]
            rows.append(_count(a, b, branch, f"{bands[band]:g} to {bands[band + 1]:g}", values))
    return rows


# ----------------------------------------------------------------------
# The noise
# ----------------------------------------------------------------------


def _noise(a, b, notes):
    """Compare the noise curves at some frequencies."""
    if not all("psd" in each.run for each in (a, b)):
        notes.append("the instrument noise was not sampled, so it is not compared.")
        return None
    try:
        grid = a.run.domain_settings()
        low, high = max(grid.min_freq or 0.0, 3e-4), min(grid.max_freq or 1.0, 2.5e-2)
        frequencies = np.geomspace(1.02 * low, 0.98 * high, 12)
        curves = [_curves(each, frequencies) for each in (a, b)]
    except NotInStore as problem:
        notes.append(f"the noise is not compared: {problem}")
        return None
    found = _shifts(*curves)
    table = a.run._pandas.DataFrame({
        "mhz": 1e3 * frequencies, "ratio": np.exp(found["mean_a"] - found["mean_b"]),
        **{key: found[key] for key in ("shift", "error", "draws", "verdict")}})
    return table


def _curves(each, frequencies):
    """Logarithm of the noise of the X channel: one array ``[draw, frequency]`` per walker.

    With equal arms and without the yearly modulation of the foreground, which are the same for both
    sets and leave the ratio as it is.
    """
    from .. import sensitivity, stochastic
    from ..detector import LISAModel, sangria

    run = each.run
    try:
        settings = json.loads(run.record("noise/settings"))
    except NotInStore:
        settings = {}
    channel = sensitivity.X1TDISens if settings.get("tdi_generation") == 1 else sensitivity.X2TDISens
    units = [channel.get_Sn(frequencies, model=LISAModel(*levels, sangria.orbits, "unit"))
             for levels in ((1.0, 0.0), (0.0, 1.0))]
    name = str(settings.get("galfor_stochastic_fn") or "HyperbolicTangentGalacticForeground")
    foreground = getattr(stochastic, name.split(".")[-1], None)
    out = []
    levels = {branch: each.chains(branch, [0])[0] for branch in ("psd", "galfor") if branch in run}
    for i in range(len(each.walkers)):
        psd = run["psd"]._to_physical(levels["psd"][i], np.zeros(len(levels["psd"][i]), dtype=int))
        curve = psd[:, :1] ** 2 * units[0] + psd[:, 1:2] ** 2 * units[1]
        if "galfor" in levels:
            if foreground is None:
                raise NotInStore(f"lisatools does not know the foreground {name!r}.")
            sampled = levels["galfor"][i]
            physical = run["galfor"]._to_physical(sampled, np.zeros(len(sampled), dtype=int))
            curve = curve + channel.stochastic_transform(
                frequencies, foreground.get_Sh(frequencies, *physical.T[:, :, None]))
        out.append(np.log(curve))
    return out

