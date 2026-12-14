# Update order of the galactic-binary move: one joint pass, or an RJ pass and an in-model pass

A reversible-jump (RJ) move of the galactic-binary (GB) block, in `GBSpecialBase`
(`src/lisatools/globalfit/moves/gbspecialmove.py`), gives every leaf of a cell two updates per propose:
an RJ flip (a birth for a dead leaf, a death for an alive one, or a split or merge) and, if the leaf is
alive after it, a block of in-model repeats. Until December 2026 both updates of a leaf ran in the same
pick round. The class constant `RJ_SWEEP_FIRST` now offers a second order: an RJ pass over every leaf of
a band unit, then an in-model pass over the leaves that are alive after it. The elementary updates are
the same in both orders; only their sequence differs. Since 14 December 2026 the two passes are the
default (`RJ_SWEEP_FIRST = True`): in a run of the three RJ moves they took 37 % less time than the joint
pass, with the same acceptance and source counts (`results.md`, section 5). `RJ_SWEEP_FIRST = False` gives
the joint pass.

| Document | Content |
| --- | --- |
| `README.md` | The pick round, why the joint pass is slow in wide bands, the two passes, why the target distribution is kept, the cost, where the code lives and how to choose the order. |
| [`results.md`](results.md) | The tests: the unchanged default, the visits of each pass, the recovery of the prior, the agreement of the posteriors and the mixing, and the timing on the cards. |

The statistical tests and the card runs behind `results.md` ran outside this repository, with scripts
that drive the production move classes. Author: Coen Rondeel.

## The pick round and the joint pass

- **Cell.** One band, one walker and one temperature.
- **Band unit.** The cells of one band parity and one cell width (the width classes of the DFFR store
  windows: 64 to 4096 STFT bins). The cells of a unit are updated in parallel, each in its own slice of
  the sub-band buffer.
- **Leaves of a cell.** Its alive sources and, in an RJ move, the dead leaves whose pre-drawn frequency
  falls in the band. A dead leaf gets new coordinates from the RJ proposal at every propose.
- **Pick round.** One leaf per active cell that the pass has not yet visited, in random order within the
  cell. A cell leaves the buffer when all its leaves are visited, and a waiting cell takes its slot.

In the joint pass a round runs the RJ step on its picks and then the in-model repeats on the picks that
are alive: `num_repeat_proposals` Metropolis repeats per source, in two halves by walker parity when the
exact stretch is on. A round therefore costs its in-model repeats in full whenever one pick is alive.

## Why the joint pass is slow in wide bands

The number of rounds of a unit is the largest leaf count of its cells, and the dead leaves dominate
that count in the tempered chains. The prior RJ move draws the frequency of a dead leaf from a prior
that is uniform in frequency, so a band receives birth candidates in proportion to its width. In the
profile run of 2026-12-12 (1733 bands, 32 walkers, 12 temperatures, 8000 leaves, 2 A100) the widest band
(18.9 to 26.4 mHz, 28 % of the frequency range) ran 1596 pick rounds for at most 50 alive sources per
cell. Each round made 100 likelihood calls for about 9 alive picks, and a likelihood call of a few
sources costs as much as one of 65. The wide units took 3822 s of the 4849 s of the prior RJ move. The
time of the wide units grows with the number of leaves, not with the number of sources.

## The two passes

With `RJ_SWEEP_FIRST = True` a band unit of an RJ move runs as two passes, each with its own buffer and
its own loop over the cells:

1. **RJ pass.** Every leaf of every cell once, in random order within the cell, the RJ step only. A
   round costs one RJ step.
2. **In-model pass.** Every leaf that is alive when the pass starts, once, with the in-model repeats as
   they are. The number of rounds is the largest alive count of a cell, and each round holds one pick
   of every cell that still has an unvisited alive leaf.

The RJ rounds of a wide unit stay as many as before, but each is cheap. The in-model rounds fall from
the largest leaf count to the largest alive count, and their likelihood calls hold more sources.

## Why the target distribution is kept

Neither order satisfies detailed balance as a whole; no sequential sweep does. What a sweep needs is
that each of its steps leaves the posterior invariant.

- **RJ pass.** Each flip is the kernel of the joint pass. The order of the leaves is random and does not
  depend on which leaves are alive. A sequence of invariant kernels in an order that does not depend on
  the state is invariant.
- **In-model pass.** Its list of leaves depends on the state, but only through the set of alive leaves,
  and an in-model repeat never changes that set. Given the set, the pass is a fixed list of Metropolis
  kernels, each invariant for the posterior of the parameters given the set. The pass therefore leaves
  the joint posterior invariant.

Two conditions carry this argument, and the code meets both:

1. The leaves of the in-model pass are fixed from the alive set at its start, and each is visited once
   (`_run_band_unit_pass`, phase `"in_model"`). A rule such as "the leaves born in this propose", or a
   threshold that the pass itself can move, would break the argument.
2. Both passes run inside one visit of the unit, so the cells see the other bands as they do in the
   joint pass. A cell's slice of the buffer is filled from the parent residual, the copy of the unit's
   cold sources made when the unit was opened, and the rows of the main sorter as they are. None of the
   first two changes between the passes, so the second buffer holds the residual that the first one held
   at its end.

What does change is the moment of the refinement. A source born in the RJ pass gets its in-model
repeats later in the same propose, after the RJ flips of the other leaves of its unit. Until then the
other RJ flips of its cell, and the friend tables of the exact stretch, see its position as drawn. The
tempering and the write-back follow the unit as before, so no unrefined source leaves a propose. The
effect on the mixing is measured in `results.md`.

The other parts of the move are untouched: the RJ step with its uniform prior on the source count and
its sequential decisions per walker, the Fisher matrix held for `num_stationary_fim_steps` blocks (a
birth clears it, as before), the friend tables built from the other walker parity before each half, and
the parallel update of the cells of a unit.

## Cost

The two passes build the buffer of a unit twice: a cell with alive sources is loaded for the RJ pass and
again for the in-model pass. The buffer builds took 61 s of the 4849 s of the prior RJ move in the
profile run, most of it in the 64-bin units with their 250 000 cells. Those units ran 78 rounds with all
15 525 slots busy and about 10 700 alive picks per in-model call, at which the cards are saturated, so
they were expected to gain no time from the two passes. `RJ_SWEEP_FIRST_MIN_WIDTH = 128` keeps the joint
pass for them and the two passes for the wider units; the choice of the order then depends on the band
only, not on the state, so the argument above holds for each unit. In the comparison runs the 64-bin
class took the same time in both orders, within the scatter between its two units: the second buffer
build is paid back by in-model calls of about 16 200 alive sources. The default minimum width is therefore 0.

The two buffers of a unit never exist at once. A buffer takes all the free memory of a card except the
headroom, so the in-model buffer fits only after the RJ buffer's blocks are back on every card. The free
of the memory pool acts on the current card alone; the move therefore frees the pools of all its cards
between the passes and sizes the second buffer from the memory that is then free. A block that is
still held costs slots, not an allocation fault.

## The RJ pass of the split and merge move

In the split and merge move (`GBFStatSplitMergeRJMove`) a picked leaf proposes a split or a merge only
when it is a member of its cell: alive, with f0 inside the band edges. A dead leaf cannot be split or
merged, and an alive leaf in the margin beyond the band edges is no member either. When the RJ pass
picked every leaf in turn, most rounds of a wide unit held dead leaves, the birth candidates that the
band sorter draws for the prior RJ move. In the run of 2026-12-13 the RJ pass of this move took 3203
rounds and 740 s in the wide classes, for at most 57 members per cell, and 937 249 of its picks had no
primary.

The RJ pass of this move therefore picks, in each round and cell, the next member in the random order
of the cell. The leaves ranked before it are used up with it, and a cell with no member left uses up
all its leaves and retires (`GBSplitMergeCellsMixin._pick_members`). This removes only steps that do
nothing:

- Within a cell the leaves are visited in a uniformly random order. Drawing the next member directly
  gives the same member, in distribution, as stepping through that order and doing nothing at the
  leaves before it.
- Between two proposals in a cell nothing in the cell changes, so a leaf that is no member at its turn
  would also be no member at its turn in the old pass. A child placed by a split in a leaf not yet
  visited, or a partner removed by a merge, is visited or skipped as in the old pass.

Each cell therefore makes the same sequence of proposals as before, with the same distribution, in
fewer rounds. What changes is the round in which a proposal falls, and with it the order of the
decisions in the cells of one walker in the other bands of the unit. Those decisions share the
walker's source count k through the prior on k. That order already depended on the state, through the
number of leaves per cell; the chains of `results.md` compare the two pickers directly.

The skip applies to the RJ pass of the two-pass order only. In the joint pass an alive leaf that is
not a member still gets its in-model repeats in the round of its pick, so the joint pass picks every
leaf, as before.

## Where the pieces live

| Code | Role |
| --- | --- |
| `GBSpecialBase.RJ_SWEEP_FIRST` | Class constant. False: one joint pass per band unit. True: an RJ pass, then an in-model pass. Read by every RJ move (`GBSpecialRJPriorMove`, `GBFStatRJMove`, `GBFStatSplitMergeRJMove`); a pure in-model move has one pass in both settings. |
| `GBSpecialBase.RJ_SWEEP_FIRST_MIN_WIDTH` | Class constant. The smallest cell width in STFT bins that takes the two passes; 0 is every class. A move with one cell width follows `RJ_SWEEP_FIRST` alone. |
| `GBSpecialBase._runs_rj_sweep_first` | The decision for one cell width. |
| `GBSpecialBase._run_band_unit` | Runs the unit as one pass (`"joint"`) or as two (`"rj"`, then `"in_model"`). Between the two it gives the pool blocks of the RJ buffer back on every device (`_free_device_pools`) and reads the slot count of the in-model buffer anew from the free memory (`_proposal_num_slots`), as for a new width class. |
| `GBSpecialBase._run_band_unit_pass` | The loop over the pick rounds of one pass. The in-model pass keeps the alive rows of the unit, builds its scheduler from their cells and clears their visit marks. |
| `GBSpecialBase._pick_sources` | One unvisited leaf per active cell. The visit marks are `BandSorter.has_run_rj`; the RJ pass sets them for every leaf of the unit and the in-model pass clears those of its leaves. |
| `GBSpecialBase._pass_picker` | The picker of a pass: `_pick_sources` in every pass of the base class. |
| `GBSplitMergeCellsMixin._pick_members` | The picker of the split and merge move's RJ pass: the next member of each cell, with the leaves before it used up. |
| `BandScheduler.record_picks` | Counts the leaves that each cell used up in a round: one per pick, or the counts that `_pick_members` returns. A cell retires when all its leaves are used up. |

The split-merge move overrides the RJ step (`GBSplitMergeCellsMixin._run_rj_step`) and the picker of
the RJ pass; its pick rounds follow the same passes.

The move's timer line counts the passes apart: `cells_rj`, `pick_rounds_rj` and `picked_sources_rj` for
the RJ pass, `cells_inmodel`, `pick_rounds_inmodel` and `picked_sources_inmodel` for the in-model pass;
the joint pass keeps `cells`, `pick_rounds` and `picked_sources`. In the split and merge move's RJ pass
`picked_sources_rj` counts the members picked, and its log counter "no primary" counts no pick of a
two-pass class. The
log line of a finished pass reads "band unit complete after N RJ pick rounds" or "after N in-model pick
rounds".

## How to choose the order

The constants are class attributes, as the other switches of the GB move (`PARALLEL_GIBBS`,
`STFT_WIDTH_CLASSES`). The defaults give the two passes in every width class. A settings file or the recipe
file of a YAML run that wants the joint pass, or the joint pass in the 64-bin class only, sets them before the
run starts:

```python
from lisatools.globalfit.moves.gbspecialmove import GBSpecialBase

GBSpecialBase.RJ_SWEEP_FIRST = False  # the joint pass in every class
GBSpecialBase.RJ_SWEEP_FIRST_MIN_WIDTH = 128  # with True: the 64-bin units keep the joint pass
```

With the two passes, each propose of an RJ move logs one line that names the order.
