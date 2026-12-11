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

## 2026-11-25 — no whole-suite or parallel test runs on the laptop
Correction: during the JAX response work I ran `python -m unittest discover` in the background, then a second run
of fourteen heavy modules (l2d ports, STFT, GB) against the base sources, while also running my own JAX tests.
User: "I had to kill the terminal jobs since they took up too much ram". I already had the note that one FEW
waveform holds ~5.5 GB and that only one FEW-heavy process may run at a time, and did not apply it to the suite.
Rule: on this machine run only the test modules the change touches, one process at a time, in the foreground,
and report the peak memory (`/usr/bin/time -l`). A whole-suite run or a base-vs-branch re-run of unrelated
modules is something to ask for first, with the expected memory, or to hand over as a command.

## 2026-12-10 — test the correction itself

For cross-backend parity, choose pixel and noise-weighted tolerances against the measured
proposal displacement before running the real cases. Verify that a missing or reversed
correction fails even when every backend agrees at the reference.

Segment-route diagnostics use the waveform's array backend. Reuse the sweep's
explicit device-to-host conversion in validation reports and exercise it with an
array that refuses implicit NumPy conversion.

Scope the approved 0.1 physical approximation budget to accepted MBHB proposals against
full fallback. Label any EMRI comparison to 0.1 as a diagnostic.

Compare EMRI response support against the global detector lattice and the
segment-local clock at fractional cadences. Exercise a genuine off-grid query,
both half-sample rounding parities, and the first and last live sample of a
local window against the full response. Use the response cadence for its buffer.

## 2026-12-10 — broadcast effective MBHB parameters

When the waveform chooses a reference time it derives the reference frequency from the start frequency. Select effective frequency options before broadcasting source rows. Test ignored vectors, active vectors, and constructor defaults through the public waveform and its matching correction and fallback.

For concurrent edits in one waveform module, agree on hunk ownership before
staging. Check both the staged and unstaged diffs; a path-limited commit of
the working file includes the other owner's unstaged hunks.
