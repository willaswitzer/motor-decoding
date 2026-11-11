# Experiment E: drift across days (H4, H5) — v1 (DRAFT, NOT frozen, nothing run)

Drafted 2026-11-11 for Willa's review (her request: "Draft (do NOT freeze)"). Choices for Willa are marked **[CHOICE]**. Nothing here is fixed until Willa decides and the spec is frozen with a decision-log entry. Slug: `drift` (already in the manifest's E row).

## Pre-registered hypotheses (README, 2026-11-07; frozen wording, quoted exactly)
- **H4:** "**Drift grows with time.** Without recalibration, a day-0 decoder's R² falls as days elapse, and the drop at days 462–508 is larger than at days 14–32."
- **H5:** "**Cheap alignment recovers most of the drift.** Latent-manifold alignment (Procrustes or CCA on the leading PCs) recovers at least half of the cross-day drop while using at most 10% of the trials a full recalibration uses."
- Each will be reported as supported, not supported or inconclusive (frozen rule 1).
- Their decision rules are not yet written: they are drafted below as choices, to be fixed before any cross-day number is seen.

## Sessions (monkey M, center-out, all on disk)
- **Day 0:** 2014-02-03 (frozen rule 8).
- **21 later sessions** (days elapsed): 2014-02-17 (+14), 02-18 (+15), 03-03 (+28), 03-04 (+29), 03-06 (+31), 03-07 (+32), 06-26 (+143), 06-27 (+144), 09-29 (+238), 12-03 (+303); 2015-05-11 (+462), 05-12 (+463), 06-10 (+492), 06-11 (+493), 06-12 (+494), 06-15 (+497), 06-16 (+498), 06-17 (+499), 06-23 (+505), 06-25 (+507), 06-26 (+508).
- **H4's two groups:**
  - **early**, days 14–32: 6 sessions;
  - **late**, days 462–508: 11 sessions.
- Each later session uses its own Experiment A-style split (70/15/15 by trial in time order). Its test block is the evaluation set, and its training block is the recalibration pool.

## The central problem: unit identity across sessions
Sorted units are re-sorted each day, so unit k on day 0 is not unit k on day 14, and unit counts differ. A day-0 decoder therefore cannot be applied to a later day "without recalibration" unless the input space is defined so that it means the same thing every day. This is the main choice.

| Option | Input space and how a day-0 decoder applies to day d | What it costs | What it tests | Notes |
|---|---|---|---|---|
| **(1) Electrode-pooled** | Sum each electrode's sorted units into one channel per electrode (192 channels, fixed physical identity; `unit_label` already maps units to electrodes, item 16) and train every decoder on these channels | Retrain the 4 decoders on day 0 on electrode inputs: about 25 models (deep seeds 1–5 plus selection) | H4 directly: a fixed decoder on fixed channels | The closest offline analogue of an implant: channels persist, units do not. Electrodes that carry no unit on day 0 but one on day d (or vice versa) are drift, and are counted. Recommended as the primary input space. |
| **(2) Shared latent space** | PCA per day (leading k PCs of the smoothed rates; Gallego et al. 2020 used k = 10 for M1, 15 for PMd), then Procrustes or CCA alignment of day d's PCs onto day 0's, using a small calibration set; the day-0 decoder reads the aligned PCs | No deep retraining if decoders are trained on day-0 PCs; alignment is a linear fit | H5 directly (H5 names this method) | Needs decoders trained on PCs (a second family alongside option 1). The alignment needs trials paired across days: Gallego aligned condition-averaged trajectories, which uses target labels (supervised; "calibration trials"). |
| **(3) Full recalibration (upper bound)** | Retrain each decoder on day d's training block (70%) | 21 sessions × 2 deep decoders × seeds 1–3 = 126 deep models, plus linear fits | The ceiling every fix is scored against | H5's denominator ("the trials a full recalibration uses") is this 70% block. |
| **(4) Fine-tuning at 5, 10, 20%** | Start from the day-0 model (option 1 inputs), fine-tune on the first 5/10/20% of day d's trials (time-ordered) | 21 × 3 fractions × 2 deep × seeds 1–3 = 378 short fine-tunes (minutes each) | Recovery against calibration data used (the plan's output curve) | Choose: all weights, or a new input layer only. |
| **(5) Unit-identity-free decoder** | A decoder that takes a variable set of units (for example a permutation-invariant set encoder, or POYO-style spike tokens) and never needs a correspondence | Large: a new model family; POYO+ feasibility is being checked separately (queue item 7) | Whether identity-free inputs remove most of the drift | Overlaps hypothesis 9 (the foundation model); probably a later phase. |
| **(6) Unsupervised alignment** (in the plan) | Align day d to day 0 without behaviour labels (for example distribution matching of latents) | Method development | Recovery without labels | Plan item; not needed for H4 or H5. |

**[CHOICE 1]** The primary input space for H4: (1) electrode-pooled (recommended), or (2) day-0 PCs. H4 says "a day-0 decoder"; with sorted units it is undefined without one of these.

**[CHOICE 2]** Which fixes to run in E's first pass. Recommended: (1), (2), (3) and (4). (5) and (6) later.

## Decoders
- Wiener, Kalman, GRU, Transformer at Experiment A settings, re-selected on day 0's validation block for the new input space, with frozen rules 9 and 10.
- **[CHOICE 3]** Include channel-dropout GRUs (the robustness group showed they tolerate unit loss, which electrode-pooled drift partly resembles)? Recommended: yes, GRU+dropout 0.5 only.

## Measures
- **Primary:** R² on each later session's test block (all bins, as Experiment A), against days elapsed.
  - Kept fraction = R²(day d) / R²(day 0 test block), seed-matched.
  - The test block is the last 15% of each session's trials.
- **Secondary** (plan): delay-period target decoding (Experiment B's logistic decoder) across days, with day-0 weights.
- **Recovery:**
  - H5: (aligned − naive) / (full recalibration − naive) per session;
  - the plan's curve: the same against the calibration trials used.

## Draft decision rules (for Willa to fix before any cross-day number)
- **H4 [CHOICE 4].** The mean kept fraction in the late group is lower than in the early group. "Lower" means:
  - (a) the late − early difference is below −2·SE, where SE combines sessions (between-session variance / n) and seeds (as the frozen H1 SE); or
  - (b) a session-level bootstrap 95% CI below 0 (resampling sessions within each group, and test trials within sessions).

  Recommended: (b), with (a) reported. Both are defined per decoder. **[CHOICE 5]** Does H4 need all four decoders, or a majority (3 of 4)?
- **H5 [CHOICE 6].** Recovery ≥ 0.5 with calibration ≤ 10% of the trials full recalibration uses (that is, ≤ 7% of a session's trials if full recalibration uses 70%). It is judged on the late group (where the drop is largest) by the session-bootstrap CI's lower bound ≥ 0.5, or by its point estimate. Recommended: the lower bound, which is stricter. Also fix:
  - CCA vs Procrustes: report both; one must be named as decisive;
  - the PC count k: Gallego's 10 for M1 and 15 for PMd, or a variance threshold.
- **Limit:** if day-0 decoders on option-1 inputs fall below a testability floor on day 0 (for example R² < 0.3 for deep, < 0.2 for linear, as item 15's floor), H4 is "not testable" on that input space.

## Monkey C as the later replication
- Monkey C has 53 center-out sessions from 2013-10 to 2016-10 (handoff). Only one is on disk (item 15's 2013-10-03); the rest must be downloaded (DANDI 000688).
- Its arrays are M1 only, so no PMd comparison.
- Plan: after monkey M's E is reported, re-run E's frozen protocol on C with C's own day 0 and day groups matched in elapsed days where possible. Pre-registered there before any C cross-day number, like item 15.
- **[CHOICE 7]** C's day 0 (first session, or 2013-10-03 for continuity with item 15), and whether to download now.

## Cost summary (first pass, choices as recommended)
- Day-0 retrain on electrode inputs: about 25 models.
- PC-input decoders: linear fits plus about 10 deep models.
- Full recalibration: about 126 deep models, about 2–4 h on CPU at item 15's sizes.
- Fine-tuning: about 378 short runs, about 2–3 h.
- Alignment: minutes.
- Scoring: 21 sessions × all conditions, about 1–2 h.
- Total: an overnight run, plus the full suite and cache gates.
- **Disk:** monkey M on disk (2.7 GB); C needs a download (size to check).

## Known limits, stated in advance
- Offline, monkey M only (first pass), sorted units.
- Electrode pooling merges units that the sorter separated.
- The unit-to-electrode map is from each file's `unit_label` (as item 16).
- Behaviour drifts too (the session's kinematics change), so not all of the R² drop is neural drift. Gallego reports behaviour correlation across days > 0.77; we will report day-wise behaviour similarity next to R².
- Split and test blocks per session differ in size.
