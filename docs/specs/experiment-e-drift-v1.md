# Experiment E: drift across days (H4, H5) — v1 (DRAFT, NOT frozen, nothing run)

- **Drafted** 2026-11-11 for Willa's review (her request: "Draft (do NOT freeze)").
- **Revised** 2026-11-11 (b) with Willa's decisions: electrode-pooled input; align the draft with H5's frozen wording and the audit's baseline finding (audit M2); "show me the H4/H5 decision rules before freezing"; monkey C downloaded only after M's results.
- Open choices are marked **[CHOICE]**, each with a recommendation. Nothing here is fixed until Willa approves the decision rules and the spec is frozen with a decision-log entry. Slug: `drift` (already in the manifest's E row).

## Pre-registered hypotheses (README, 2026-11-07; frozen wording, quoted exactly)
- **H4:** "**Drift grows with time.** Without recalibration, a day-0 decoder's R² falls as days elapse, and the drop at days 462–508 is larger than at days 14–32."
- **H5:** "**Cheap alignment recovers most of the drift.** Latent-manifold alignment (Procrustes or CCA on the leading PCs) recovers at least half of the cross-day drop while using at most 10% of the trials a full recalibration uses."
- Each will be reported as supported, not supported or inconclusive (frozen rule 1). H4 has two clauses and both are tested (below).
- **Scope note (audit I4):** frozen rule 2 reads "subject M, center-out sessions only". E's monkey M part is within it; the monkey C replication is outside its literal text, as item 15 was, and is labelled a replication.

## Sessions (monkey M, center-out, all on disk)
- **Day 0:** 2014-02-03 (frozen rule 8).
- **21 later sessions** (days elapsed): 2014-02-17 (+14), 02-18 (+15), 03-03 (+28), 03-04 (+29), 03-06 (+31), 03-07 (+32), 06-26 (+143), 06-27 (+144), 09-29 (+238), 12-03 (+303); 2015-05-11 (+462), 05-12 (+463), 06-10 (+492), 06-11 (+493), 06-12 (+494), 06-15 (+497), 06-16 (+498), 06-17 (+499), 06-23 (+505), 06-25 (+507), 06-26 (+508).
- **H4's two groups:** **early**, days 14–32 (6 sessions); **late**, days 462–508 (11 sessions). The 4 middle sessions (days 143–303) enter H4's first clause (the trend) but neither group.
- Each later session uses its own Experiment A-style split (70/15/15 by trial in time order). Its test block (the last 15%) is the evaluation set; its training block (the first 70%) is the recalibration pool.
- **Trial counts** (read-only, `checks/e_calibration_budget.json`): 174–733 rewarded trials per session. Three mid-2014 sessions are much longer (06-26: 671, 06-27: 609, 09-29: 733). 2014-06-27 uses only 5 target ids and 2014-03-06 uses 9, so the target sets are not identical across sessions; condition averages are matched by target id where both days have it.

## Input space (decided: electrode-pooled)
Sorted units are re-sorted each day, so a day-0 decoder needs inputs that mean the same thing every day. Willa chose **electrode pooling**:
- Each electrode's sorted units are summed into one channel per electrode: 192 channels with fixed physical identity (the unit-to-electrode map is each file's `unit_label`, as item 16).
- Smoothing as Experiment A (causal 50 ms).
- The rate filter (0.5 Hz on day 0's training block) selects day 0's channels; the same channels are read on every day, active or not. An electrode silent on day d enters as zeros; one active on day d but not on day 0 is unused. Both are drift and are counted per session.
- **README amendment (proposed text, for Willa; audit M2):** "*Amendment 2026-11-xx (H4/H5 input space, set before any cross-day result).* Sorted units are not matched across days, so H4 and H5 are tested on electrode-pooled channels (each electrode's sorted units summed), a decoder family distinct from Experiments A–D's unit-level decoders. The definition is in `docs/specs/experiment-e-drift-v1.md`."

## Day-0 statistics carry over (audit M2a) **[CHOICE A]**
"Without recalibration" means nothing is re-fitted on day d. Every normalization a decoder applies (Wiener's and the MLP-style column z-scores, the deep decoders' input z-scores, the PCA mean and loadings) keeps its **day-0 training-block statistics** on day d.
- Recommended: as stated (strict).
- Also reported, not deciding: a **re-normalized** arm that re-computes the input z-score statistics on day d's calibration trials only. This is an unsupervised recalibration, and it shows how much of the drop is a shift in mean rates.

## Decoders
- **H4 family (electrode-pooled channels):** Wiener, Kalman, GRU, Transformer, at Experiment A settings re-selected on day 0's validation block for the new input space (frozen rules 9 and 10). Deep seeds 1–5 (seed 0 for selection only).
- **[CHOICE B]** Add the channel-dropout GRU (rate 0.5) to the H4 family, descriptive only. Recommended: yes; it does not enter H4's rule.
- **H5 family (day-0 PCs of the electrode-pooled channels):** the leading k PCs of day 0's smoothed electrode-pooled rates (training block); Wiener and GRU trained on these PCs. H5 is judged on this family's own drop (audit M2: the alignment acts on PC decoders, so the drop it recovers is the PC decoders' drop).
  - **[CHOICE C]** k: Gallego's 10 for M1 plus 15 for PMd (two arrays aligned separately and concatenated), or one PCA over all 192 channels with k = 10. Recommended: 10 + 15 per array, as Gallego.
  - **[CHOICE D]** Which PC decoders decide H5: Wiener only (Gallego's choice; fast), or Wiener and GRU. Recommended: Wiener decides, GRU reported.

## Conditions per later session d
| Condition | What is fitted on day d | Uses |
|---|---|---|
| **Day 0** | nothing; scored on day 0's own test block | the reference R² |
| **Naive** | nothing: day-0 decoder, day-0 statistics, day-0 PCA loadings | H4; H5's starting point |
| **Aligned** (H5) | day d's PCA and the alignment map, on the calibration trials only | H5 |
| **Full recalibration** | each decoder retrained on day d's training block (70%) | the ceiling; H5's trial budget |
| **Fine-tuning** at 5, 10, 20% (descriptive) | the day-0 deep model fine-tuned on the first 5/10/20% of day d's trials | the plan's recovery-vs-trials curve |

## H5's calibration budget (audit M2, "calibration budget")
- H5's "10% of the trials a full recalibration uses" = 10% of day d's training block, rounded down: **n_cal = floor(0.1 × n_train(d))**. Measured (`checks/e_calibration_budget.json`): n_cal is 12–15 trials in 18 of the 21 sessions (about 1.5–2 per target) and 42–51 in the three long mid-2014 sessions; the late group has 12–37.
- **Calibration trials:** the first n_cal trials of day d's training block, in time order (what a user would record first). Day d's PCA is fitted on these trials only, so the trial budget covers every day-d fit.
- **Pairing for CCA/Procrustes:** each calibration trial on day d is paired with day 0's **condition average for the same target** (day 0's training block), both aligned to the go cue over the same window. Because day 0 contributes averages, not single trials, the pairing needs only one day-d trial per target.
- **Feasibility rule (fixed before any number):** a session whose calibration trials cover fewer than 6 of the 8 targets is reported, and aligned there with the targets it has. If more than a third of the late group falls below 6 targets, H5 is "inconclusive (calibration budget too small to align)". Measured: every late session's calibration trials cover 7 or 8 of 8 targets, so the rule is met; the only session below 6 is 2014-06-27 (5 of its 5 targets).
- **[CHOICE E]** CCA or Procrustes as the deciding method (H5 names both). Recommended: **CCA decides** (Gallego's method), Procrustes reported.

## Measures
- **R²:** on each later session's test block, all bins (Experiment A), with trial-bootstrap CIs.
- **Kept fraction:** K(d) = R²_naive(d) / R²_day0, seed-matched; R²_day0 is the decoder's R² on day 0's own test block.
- **Cross-day drop (H5's wording):** drop(d) = R²_day0 − R²_naive(d), for the PC decoder.
- **Recovery (H5's wording, audit M2):** recovery(d) = (R²_aligned(d) − R²_naive(d)) / (R²_day0 − R²_naive(d)), i.e. the share of the cross-day drop that alignment recovers. The earlier draft's denominator (full recalibration − naive) is reported as a secondary measure, not deciding.
- **Behaviour similarity** per session (the correlation of day d's and day 0's condition-averaged velocities), next to R², because behaviour drifts too.
- **Secondary (plan):** delay-period target decoding (Experiment B's logistic decoder) with day-0 weights.

## Decision rules (draft, for Willa's approval before freezing; no cross-day number has been computed)

**Intervals.** A session-level bootstrap: 2,000 resamples; each resamples the sessions within each group with replacement and, within each drawn session, its test trials with replacement (`bootstrap.resample_counts`); deep seeds are averaged. With 6 early sessions this interval is coarse and may undercover (audit M2, smaller points); that limit is stated with the result. The seed-and-session 2·SE is reported next to it.

**H4 (electrode-pooled family; each decoder separately).** H4 is supported for a decoder if both clauses hold:
1. **"R² falls as days elapse":** the slope of K(d) against log10(days elapsed), over all 21 sessions, has a bootstrap 95% CI below 0.
   - **[CHOICE F]** the trend measure: the slope on log10(days) (recommended: the sessions cluster at 14–32 and 462–508 days, and log spacing weights the two clusters evenly), on days, or the early-group mean K < 1 (the simplest reading of "falls"). Recommended: the log-slope, with "early mean K < 1" reported.
2. **"The drop at days 462–508 is larger than at days 14–32":** mean K(late) − mean K(early) has a bootstrap 95% CI below 0.
- **Across decoders [CHOICE G]:** H4 is **supported** if both clauses hold for all four decoders (recommended, as H1's all-deep-decoders criterion), or for at least 3 of 4.
  - **Not supported** if neither clause holds for any decoder.
  - **Partly supported** otherwise, with the decoders named. README's three outcomes do not include "partly"; if Willa prefers, this case is "not supported", with the per-decoder results reported.
- **Not testable** if a decoder's day-0 R² on electrode-pooled inputs is below item 15's testability floor (deep < 0.30, linear < 0.20). That decoder is reported, not counted.

**H5 (PC family; the deciding PC decoder from CHOICE D; the deciding method from CHOICE E).**
- **Where:** the late group, where the drop is largest.
- **Group recovery:** the ratio of group means, R = mean(aligned − naive) / mean(day 0 − naive) over the late sessions. A ratio of means, not a mean of ratios, because sessions with a small drop make per-session ratios unstable.
- **Supported** if the bootstrap 95% CI of R has its lower bound ≥ 0.5, with n_cal as defined above (≤ 10% of the full-recalibration trials).
- **Not supported** if the CI's upper bound is < 0.5.
- **Inconclusive** if the CI straddles 0.5, if the calibration feasibility rule fails, or if the late group's PC drop is not above 0 (its CI includes 0: there is no drop to recover).
- **[CHOICE H]** Point estimate instead of the lower bound (weaker). Recommended: the CI rule above.

## Monkey C as the later replication (decided: after M's results)
- Monkey C has 53 center-out sessions from 2013-10 to 2016-10 (handoff). Only 2013-10-03 is on disk (item 15).
- They are downloaded only after monkey M's E is reported (Willa). Then E's frozen protocol is re-run on C with C's own day 0 and day groups matched in elapsed days where possible, pre-registered before any C cross-day number, like item 15.
- C's arrays are M1 only, so no PMd comparison.
- **[CHOICE I]** C's day 0: its first session, or 2013-10-03 for continuity with item 15. To decide at download time.

## Cost summary (first pass, choices as recommended)
- Day-0 decoders on electrode inputs: about 25 models (size selection, seeds 1–5, dropout GRU).
- PC decoders: Wiener fits plus about 6 GRUs.
- Full recalibration: 21 sessions × 2 deep decoders × seeds 1–3 = 126 deep models, about 2–4 h on CPU.
- Fine-tuning: about 378 short runs, about 2–3 h.
- Alignment: minutes.
- Scoring: 21 sessions × all conditions, about 1–2 h.
- Total: an overnight run, plus the full suite and cache gates. Monkey M is on disk (2.7 GB).

## Known limits, stated in advance
- Offline, monkey M only (first pass), electrode-pooled sorted units (which merges units the sorter separated).
- The unit-to-electrode map is from each file's `unit_label` (as item 16).
- Behaviour drifts too, so not all of the R² drop is neural drift. Gallego reports behaviour correlation across days > 0.77; day-wise behaviour similarity is reported next to R².
- Split and test blocks per session differ in size.
- The session bootstrap resamples only 6 early and 11 late sessions; its coverage is untested at these sizes.
- H5's calibration budget is 12–15 trials in most sessions; alignment against day 0's condition averages is the design choice that makes it feasible, and is ours, not Gallego's (who aligned with more trials).
