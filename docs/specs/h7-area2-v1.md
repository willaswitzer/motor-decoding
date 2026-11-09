# H7: does area 2 separate sensed from self-generated movement? (Experiment C) — v1

DRAFT, not yet cited: frozen only once a decision-log entry cites it with its SHA-256, after Willa confirms the choices marked †. Fixed before any Experiment C neural data are analysed (only provenance, the loader's tests and the duplicate check have run).

**Hypothesis (plan, H7):** "Somatosensory area 2 separates sensed from self-generated movement: bump versus reach is classifiable from the first 100 ms after movement onset, and a velocity decoder trained on reaches loses accuracy on bumps."

**Data:** DANDI 000127 version 0.220113.0359 (Area2_Bump; monkey Han; one session), the train file (checksums in `checks/data_provenance_area2.json`); `area2_data.py`: 20 ms bins, HAND kinematics at bin ends, valid bins only, rewarded trials of the benchmark's train and val splits (364: 171 passive, 193 active). Units: all 65 (including the 16 the benchmark holds out), each fold's 0.5 Hz filter on its training bins. Rule 13: no duplicate or elevated unit pairs (`checks/unit_synchrony_area2.json`), so the without-duplicates lines equal the main results and are stated once.
- **Passive epoch:** the bump in a passive trial, aligned to its `move_onset_time` (the movement onset around the bump; median 3 ms before `bump_time`). The same trial's later reach is not used.
- **Active epoch:** the reach in an active trial, aligned to its `move_onset_time` (after the go cue).

**Folds:** the session's rewarded train/val trials in time order, cut into 5 contiguous blocks (`folds.make_folds` on this session's trial ids); every trial is scored once, by a model that did not train on it.

## Part 1 — bump vs reach is classifiable from the first 100 ms after movement onset
- Window: the 5 bins starting at the bin containing movement onset ([onset, onset + 100 ms)). Features: mean rate per unit (raw counts). Classifier: L2 logistic regression, C chosen on each fold's validation trials (grid 10^-3..10^3; at a grid edge, one extension adopted only if it gains at least one validation trial's worth of accuracy, per the decision log's classifier caveat to rule 10).
- Metric: balanced accuracy (classes 171/193) pooled over folds, with a 95% trial-bootstrap CI (2,000 resamples of trials, stratified by class).
- Baselines, all reported side by side: chance 0.5; the majority-class rate (0.53); a **kinematic control**: the same classifier on the hand's velocity and acceleration in the same window (mean and peak per axis).
- **† Decision rule for Part 1** (bumps are imposed perturbations, so their kinematics differ sharply from reaches; the kinematic control may be near perfect):
  - (a) neural lower CI bound > max(0.5, majority rate), with the kinematic control reported descriptively ("area 2 activity separates the conditions; so do the kinematics");
  - (b) neural lower CI bound > max(0.5, majority rate, kinematic control's point accuracy) (as H6's bar; likely unattainable if kinematics separate perfectly, which would make Part 1 fail for a reason unrelated to area 2);
  - (c) as (a), plus a kinematics-matched test: classification on bump and reach trials matched one-to-one on direction and peak speed within the window, where the kinematic control is near chance by construction; Part 1 needs the neural lower bound > 0.5 on the matched set too.
  - Recommended: (c). It is the version whose success says something about area 2 beyond the kinematics.

## Part 2 — a velocity decoder trained on reaches loses accuracy on bumps
- Decoder: Wiener filter (ridge on lagged, causal-smoothed rates; lags and alpha re-selected on validation within each fold's active training trials, Experiment A's grids with rule 10). † Secondary decoder: the GRU at Experiment A's settings (seeds 1–5), reported, not required.
- Training: active trials of the training folds, movement-period bins † [onset − 100 ms, onset + 500 ms). Testing, pooled over folds, on the held-out fold's (i) active trials and (ii) passive trials (the decoder never trains on a bump), † bins [onset − 100 ms, onset + 300 ms) for passive epochs (bumps are short) and the same window for active epochs in the comparison.
- Metric: R² of hand velocity within each set (each set's own variance), plus correlation and gain (slope of true on decoded, per axis) to separate a scale error from a direction error.
- **Decision rule for Part 2:** "loses accuracy on bumps" = R²(held-out reaches) − R²(bumps) > † 0.10 (a minimum effect size fixed now) AND the 95% bootstrap CI of the difference (trials resampled independently within each set, 2,000 resamples) excludes 0.
- Sensitivity (descriptive): the same comparison restricted to bins whose true speed lies in the range shared by both sets (a speed-matched comparison).

**H7 is supported only if both parts hold.**

**Known limits, stated in advance:** one session, one monkey; offline; sorted units; bumps differ from reaches in kinematics, timing and the monkey's state (holding vs moving), so a difference is not by itself evidence of a sensed-vs-self-generated code; 16 units are the benchmark's held-out neurons (kept, since this is not the benchmark task).
