# Lessons

## 2026-07-08 — multi-GPU sync points
Proposed removing the unconditional `synchronize()` before the per-chunk D2H in
`AnalysisContainerArray._compute_group_likelihood`; user corrected: keep it.
**Pattern**: host-consumption barriers (sync before copying per-chunk results
to CPU) are load-bearing and shared across moves (PSD/MBH/EMRI). Optimize by
reducing barrier *frequency* (bigger batches, fewer chunks), never by removing
the barrier itself. Also: `.get()` syncing "should be enough" arguments ignore
off-stream work and shared-code blast radius — weigh risk vs measured gain.

## 2026-10-28 — check a library call before presenting its trade-off (galfor ladder)
Told the user that sizing the psd ladder on psd + galfor dimensions (as the reference does)
would change it; a surviving mutation showed `make_ladder(ndim, ntemps, Tmax)` ignores `ndim`
when both `ntemps` and a finite `Tmax` are given. **Pattern**: before putting a design question
or a downside to the user that rests on a library function's behaviour, call the function
with the two values in question; copying a reference's arguments is not evidence they matter.

## 2026-10-27 — prior bounds are out of scope (ereborpriors)
Reviewed the new `EMRIPrior` and, besides two real interface bugs, flagged its
ranges against the old settings file and FEW limits. User: bounds "are still
subject to change", don't question them. **Pattern**: when checking a prior the
user owns, check only the contract l2d consumes (factory signature, basis
names/order, transforms, periodicity, YAML round trip); never comment on ranges.

## 2026-10-27 — restrict vs fix (l2d recipe)
Proposed rejecting "generic move builder + subset temperature ladder" at config load
because `SingleSourcePEBuilder` hard-coded `coords_shape[0] = ntemps`; user pushed
back ("a move can use fewer temperatures"). The move itself supported it; one line
in the builder did too. **Pattern**: when library code blocks a valid configuration,
first check whether the limitation is in a thin setup layer (a builder, a shape
argument) and offer the small fix alongside the restriction; lead with the fix
when it is a line or two. State the direction of a rule with its reason, not just
the operator.

## 2026-07-08 — venv mutations
User intercepted my rebuild and ran it themselves. Don't run installs/rebuilds
into the shared erebor_org_setup/.venv unprompted — especially with a live
production run attached to it. Prepare the exact command, hand it to the user
(or ask), unless explicitly told to run it.

## 2026-10-28 — optimise the whole model, not just the user's current config
Proposed a `convolve_window` speedup (precomputed convolved bases) that was exact
only for the instrument-noise-only config the user happened to run; user rejected:
"the fix has to generalize to the galaxy and potentially splines, otherwise what's
the point". **Pattern**: a performance fix to a shared backend must cover every
model component the code supports (galaxy foreground, splines, asymmetric noise,
aliasing). Split explicitly into exact vs approximate paths and say which is which;
never ship a fast path that silently only works for one configuration.

## 2026-11-06 — a time anchor is a convention for every source, not a column shift
Planned `time_reference: data_start` only for blocks with a time column (MBH t_c),
reasoning that EMRI phases "can't be shifted". User: it must apply to every block
with a waveform_t0 — for EMRIs the time the reference phases refer to is set by the
search settings. **Pattern**: a reference-time option declares the frame of the
waveform AND of the block's search results; it is not a parameter transform. Only
externally-anchored inputs (the MOJITO catalogue) need conversion, and where that
is impossible (phases) raise for that input, don't restrict the option.
Follow-up: user then rejected converting catalogue values at all — data_start +
catalog search is a ValueError at load. Prefer refusing an inconsistent combination
over silently converting inputs between conventions.

## 2026-11-09 — scope multi-phase ports in rounds
Correction: on the SOBBH YAML port I put the whole 8-step port up for approval at once; the user approved only
steps 1–2 and changed a design point (GWTF_generator basis) for a later step. Rule: for multi-phase
work, propose the first round's scope as the actionable plan and list later phases only as a
sketch, expecting the user to steer them before they are planned in detail.

## 2026-11-09 — show the plan before acting on it
Correction: after a rejected ExitPlanMode I rewrote the plan and acted on an approval the user never saw
("you didnt show me the plan"). Rule: every plan revision goes through a visible ExitPlanMode on the
current plan file, and nothing (not even memory/todo bookkeeping) is written until that approval.

## 2026-11-11 — read the data's shape, don't impose one
Correction: for the catalogue-shaped .h5 search file I planned to always add a samples axis
(`values[:, None, :]`); the user pointed out the file may already carry the right shape. Rule: when a new
input format joins an existing reader, route it through the reader's existing dimensionality rules (here
the .npy 1-D/2-D/3-D normalization, where 2-D means sources in a file but samples in a per-source folder)
instead of a fixed reshape, and test each layout against the format it must match.

## 2026-11-12 — read the library call before building a design rule on it (permuting swap)
Planned to cut the inner-chain series at the walker-permuting temperature swap, assuming it reshuffles which
walker sits in which slot. User: "I thought that permuting the walker there was helpful to decorrelate them".
eryn's `temperature_swaps(permute_here=True)` only randomises the *pairing* across rungs; a cold slot changes only
on an accepted swap, which is a proper transition. **Pattern**: same as 2026-10-28 — a rule that rests on what a
library call does needs that call read (or run) first, also when the rule is "defensive".

## 2026-11-12 — reuse eryn's utilities before writing a new one (ACT)
Planned a new `sampling/act.py` estimator; user: "use the utilities already in eryn as much as possible to prevent
code duplication". **Pattern**: for sampler diagnostics (ACF, ACT, stopping rules) start from `eryn.utils`; add only
what it measurably cannot do, and show the measurement.

## 2026-11-14 — information matrix naming; check what exists before adding
Planning the Eryn proposal work, three corrections from the user in one review:
1. I wrote "Fisher" throughout (function names, YAML value, docs). User: never use that name in the code
   base, only "information matrix" / `info_matrix`. **Pattern**: names, docstrings, comments, logs, YAML and
   tests all say information matrix. (Existing GB code still has the old name; leave it, don't add to it.)
2. I proposed a new `InfoMatrixGaussianMove`; `GaussianMove(mode="am")` already has `update_covariance`. Then a
   new free function that bypassed `diagnostic.covariance`. **Pattern**: before proposing a class or function,
   read the neighbouring ones for a refresh hook or an argument that already does it; extend those first.
3. I stated "inner moves don't have `self.temperature_control`" without checking (the attribute exists and is
   `None` there). **Pattern**: a claim about an attribute or a call path goes in a plan only after a grep.

## 2026-11-14 — validate on more than the worst-case source
Planned the chirp-basis benchmark (offline estimate and end-to-end run) on MBH source 0 only, the source where
the information matrix disagrees with the chain. User: don't limit testing and validation to source 0, the
matrix agrees very well with the chain for source 19. **Pattern**: a benchmark of a proposal or of the matrix
runs on several sources, always including one where the matrix is known to be good (19) next to the one where
it is not (0); a change must be shown not to hurt the good case, and each source needs its own baseline.

## 2026-11-16 — open the folder before asking about it
Planning the seed study I asked the user which MBH starting points to use, saying the search output had only 9 of
11 parameters (`point_estimates.npy`). I had already listed `search_results/mbh/candidates_with_psd/` and not opened
it; the user: "there should be a folder containing one file per source" (11 parameters each, already wired in
`mojito_input/mbh_with_search`). **Pattern**: before a question about what data exists, open every entry of the
directory listing and grep the run configs for the path; ask only what the files cannot answer.

## 2026-11-17 — locate a crash before reporting where it is
Reported that an MBH search candidate crashed the GPU response "on its first waveform" because the harness log
stopped right after printing the point. User: "I am sure I have generated templates for this source before at the
search values". The crash was at a finite-difference stencil point (sin_delta + 2 steps > 1 gives a NaN
declination); the lines printed after the first template were buffered and lost when the process died.
**Pattern**: a process killed by a GPU assert loses its buffered output, so the last line in the log is not where
it died. Before saying where a crash is, reproduce the suspected call alone (it took one script) and flush every
progress print in harnesses. When the user says a claim contradicts their experience, test the claim first.

## 2026-11-20 — never edit the main checkout before a production resume
Correction: asked to "make the change" (MBH generator read-backs) minutes before the user resumed the 7-GPU run, I
edited `waveformbase.py` and `utils/utility.py` in the main checkout, next to the user's own uncommitted edit, and
tested there. User: "making the changes now was stupid ... make a worktree ... I cannot afford to introduce a new
untested thing"; they reverted the waveform code to the remote version. Rule: any code change, however small and
however well it tests on one card, goes in a worktree first, also when the user's own related edit sits uncommitted
in the main checkout (copy their diff into the worktree instead). The main checkout is what the next submission
runs. An offer I made ("in a worktree") stays binding when the user says "yes".

## 2026-12-02 - restrict the visible cards, do not just pick a device

While the production run held cards 0-6 I ran two check scripts that selected card 7 with
`cupy.cuda.Device(7)` but left every card visible. JAX initialises every visible card and builds constants on
its default device (card 0), and cupy returns to device 0 when a device context ends, so those processes touched
a production card. Rule: any script I run next to a production job sets `CUDA_VISIBLE_DEVICES` to the card I am
allowed, in the script itself and before cupy or JAX are imported, and addresses it as device 0. A device id
argument alone is never enough. Comparisons between a process that sees every card and one that sees a single
card are not valid either.

## 2026-12-02 - a test on a shared card needs a memory bound and a time limit

A scratch script of mine kept 300 FFT results alive (62 GiB) on card 7 while another user's job and another
session's job of the same user were running there, then hung for ten minutes on the resulting error because a
helper thread was never stopped. The other session's job died with an out-of-memory error at that time and had to
be restarted. Earlier the same day two scripts let JAX start before `XLA_PYTHON_CLIENT_PREALLOCATE=false` was set,
which reserved most of the card's free memory for a few seconds.
Rules for anything I run on a card that is not mine alone: work out the peak allocation before running and keep it
well under the free memory I read first; never accumulate results in a loop; helper threads are daemons and are
stopped in a `finally`; every run has a hard `timeout`; any process that may import JAX sets the preallocation flag
itself. Check who else is on the card before each run, not once per session.

## 2026-12-18 - ask what was already run; flow fixes are general and keep the full posterior

For the MBH flow I recommended, as a first step, the flow on all columns with one whitening per source, and as the
fix a label read from the MBHB sky lattice with proposals kept inside the walker's current image. The user had
already run the first (extremely poor; no log of it was left, so the run logs could not tell me) and rejected the
second: a fix written for one source type is not general, and a flow that only proposes inside one mode is not a
sample of the full posterior. The chain agreed on generality: the fixed lattice cut connected structure on 3 of 20
sources, which a search for empty gaps in each column left whole.
Rules: before recommending something that is a config switch away, ask whether it has been run; a missing log is
not evidence that it has not. A change to the flow goes in Eryn as a general mechanism (here: the whitening), not
as source-specific labels in lisatools. A flow proposal stays a sampler of the whole posterior of its condition.

## 2026-12-18 - offer a validation run, do not plan it as my task

- I put two 20-30 hour GPU runs into the implementation plan of the mode-aware whitening. The user: "I would
  skip the runs. I am planning a new run to test other gmm tweaks, so running this can be part of that run as
  well. Focus on the implementation."
- Rule: when a change needs a long run to be judged, plan the code, the tests and the log lines that make the
  run readable, and ask whether the run can ride on one the user already plans. Do not schedule long GPU
  runs of my own as plan tasks.

## Keep fixes on their original base

When a fix has already been merged into a feature branch, check the original
fix commit and worktree before editing. Keep follow-up fixes intended for
l2d-dev on codex/recursive-tdi, independent of the EMRI integration worktree.
