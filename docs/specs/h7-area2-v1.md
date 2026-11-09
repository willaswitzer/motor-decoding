# H7: does area 2 separate sensed from self-generated movement? (Experiment C) — v1

Frozen once cited (decision log 2026-11-09), with Willa's choices. Fixed before any Experiment C neural data are analysed (only provenance, the loader's tests and the duplicate check have run).

**Hypothesis (plan, H7):** "Somatosensory area 2 separates sensed from self-generated movement: bump versus reach is classifiable from the first 100 ms after movement onset, and a velocity decoder trained on reaches loses accuracy on bumps."

**Data:** DANDI 000127 version 0.220113.0359 (Area2_Bump; monkey Han; one session), the train file (checksums in `checks/data_provenance_area2.json`); `area2_data.py`: 20 ms bins, HAND kinematics at bin ends, valid bins only, rewarded trials of the benchmark's train and val splits (364: 171 passive, 193 active). Units: all 65 (including the 16 the benchmark holds out), each fold's 0.5 Hz filter on its training bins. Rule 13: no duplicate or elevated unit pairs (`checks/unit_synchrony_area2.json`), so the without-duplicates lines equal the main results and are stated once.
- **Passive epoch:** the bump in a passive trial, aligned to its `move_onset_time` (the movement onset around the bump; median 3 ms before `bump_time`). The same trial's later reach is not used.
- **Active epoch:** the reach in an active trial, aligned to its `move_onset_time` (after the go cue).

**Folds:** the session's rewarded train/val trials in time order, cut into 5 contiguous blocks (`folds.make_folds` on this session's trial ids); every trial is scored once, by a model that did not train on it.

## Part 1 — bump vs reach is classifiable from the first 100 ms after movement onset
- Window: the 5 bins starting at the bin containing movement onset ([onset, onset + 100 ms)). Features: mean rate per unit (raw counts). Classifier: L2 logistic regression, C chosen on each fold's validation trials (grid 10^-3..10^3; at a grid edge, one extension adopted only if it gains at least one validation trial's worth of accuracy, per the decision log's classifier caveat to rule 10).
- Metric: balanced accuracy (classes 171/193) pooled over folds, with a 95% trial-bootstrap CI (2,000 resamples of trials, stratified by class).
- Baselines, all reported side by side: chance 0.5; the majority-class rate (0.53); a **kinematic control**: the same classifier on the hand's velocity and acceleration in the same window (mean and peak per axis).
- **Kinematics-matched set (required):** bumps are imposed perturbations, so the kinematic control may separate the classes on its own. Each bump is paired one-to-one with a reach on the window's kinematics: mean velocity (vx, vy) and mean acceleration (ax, ay) over [onset, onset + 100 ms] (acceleration = change in bin-end velocity across the window / 100 ms), each feature standardized by its pooled SD; pairs by optimal assignment (Hungarian algorithm) minimizing the summed Euclidean distance, then dropping pairs farther apart than a caliper of 0.5 (pooled-SD units). Reported: the number of matched pairs, and the kinematic classifier's balanced accuracy on the matched set (it should be near chance by construction). Fewer than 30 pairs: Part 1 is reported as not testable on matched kinematics.
- **Context control (required):** the same classifier on [onset − 100 ms, onset), on the full set and on the matched set, reported next to Part 1. Bumps happen during the centre hold and reaches after a go cue, so task state differs before anything is sensed.
- **Decision rule for Part 1:** the neural balanced accuracy's 95% CI lower bound must exceed max(0.5, the majority-class rate) on the full set AND exceed 0.5 on the kinematics-matched set. **Interpretation fixed now:** if the pre-onset context control's CI lower bound also exceeds 0.5 (on either set), Part 1's claim is worded "confounded by task context", whatever the post-onset result.

## Part 2 — a velocity decoder trained on reaches loses accuracy on bumps
- Decoder: Wiener filter (ridge on lagged, causal-smoothed rates; lags and alpha re-selected on validation within each fold's active training trials, Experiment A's grids with rule 10; the fold's held-out guard on lag windows). Secondary decoder: the GRU at Experiment A's settings (hidden 256, seeds 1–5, trained per fold on the same active-window bins), reported, not required.
- Training: active trials of the training folds, movement-period bins [onset − 100 ms, onset + 500 ms). Testing, pooled over folds, on the held-out fold's (i) active trials and (ii) passive trials (the decoder never trains on a bump), bins [onset − 100 ms, onset + 300 ms) for both (bumps are short).
- Metric: R² of hand velocity within each set (each set's own variance), plus correlation and gain (slope of true on decoded, per axis) to separate a scale error from a direction error.
- **Decision rule for Part 2:** "loses accuracy on bumps" = R²(held-out reaches) − R²(bumps) > 0.10 (a minimum effect size fixed now) AND the 95% bootstrap CI of the difference (trials resampled independently within each set, 2,000 resamples) excludes 0.
- **Bump-trained reference (descriptive):** a Wiener filter trained on bumps (blocked CV within the passive trials: trained on the training folds' passive windows [onset − 100, +300 ms), tested on the held-out fold's) scored on held-out bumps. **Interpretation fixed now:** if the bump-trained decoder also scores low on bumps, defined as R²(bump→bump) more than 0.10 below R²(reach→held-out reaches), a reach→bump drop reflects hard-to-decode bumps rather than different encoding, and is worded that way.
- Sensitivity (descriptive): the same comparison restricted to bins whose true speed lies in the range shared by both sets (a speed-matched comparison).

**H7 is supported only if both parts hold.**

**Known limits, stated in advance:** one session, one monkey; offline; sorted units; bumps differ from reaches in kinematics, timing and the monkey's state (holding vs moving), so a difference is not by itself evidence of a sensed-vs-self-generated code; 16 units are the benchmark's held-out neurons (kept, since this is not the benchmark task).
