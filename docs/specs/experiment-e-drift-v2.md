# Experiment E: drift across days (H4, H5) — v2 (FROZEN 2026-11-11)

**v2 (2026-11-11, before any cross-day result; replaces v1, which stays unchanged):** adds a general session-exclusion rule (below, "Sessions missing an array"). It was found when training stopped on 2014-06-26: that file, and 2014-06-27's, record only the M1 array. Both are in the middle group, so **H4 and H5 are unaffected**; the descriptive slope and channel-survival analyses use **N = 19** sessions instead of 21. Willa approved the rule after three checks:
- the raw NWB electrode tables, groups and devices, read for all 22 sessions;
- the published DANDI SHA-256 of the two files, matching the local copies;
- confirmation that no cross-day number was computed on them, and that no cached model involves them.

Nothing else changes.

- **Drafted** 2026-11-11 and revised 2026-11-11 (b) with Willa's decisions (electrode-pooled input; alignment with H5's frozen wording; audit M2). A blind day-0 prep (descriptive) trained and scored the H4 family on day 0 only (`results/drift_day0.csv`, 48885ad).
- **Frozen** 2026-11-11 with Willa's decisions on morning report 11c:
  - **H4:** decided by the late-vs-early clause only, which matches the frozen wording. The log10-days slope is reported descriptively; this settles CHOICE F.
  - **G:** supported if at least 3 of 4 decoders hold; otherwise not supported; the decoders are named; there is no "partly".
  - **H5:** the inconclusive clause "the PC drop is not above 0" is replaced by "the lower CI bound of the late group's day-0 − naive drop is ≤ 0.05 R²".
  - **Rule 13:** duplicate pairs sit on different electrodes, so for the without-duplicates line one unit per pair is dropped BEFORE pooling.
  - **Everything else as recommended:** A strict carry-over decides, with a re-normalized arm reported; B yes, descriptive; C per-array PCs, 10 M1 + 15 PMd; D Wiener decides, GRU reported; E CCA decides, Procrustes reported; H the CI lower bound ≥ 0.5; I decided at download time.
  - The README amendment is approved.
- **Operational details** the draft left open are fixed below before any cross-day number, and are marked *(fixed at freeze)*. Only day 0 has been decoded; no later session has been loaded for decoding.
- Slug: `drift`.

## Pre-registered hypotheses (README, 2026-11-07; frozen wording, quoted exactly)
- **H4:** "**Drift grows with time.** Without recalibration, a day-0 decoder's R² falls as days elapse, and the drop at days 462–508 is larger than at days 14–32."
- **H5:** "**Cheap alignment recovers most of the drift.** Latent-manifold alignment (Procrustes or CCA on the leading PCs) recovers at least half of the cross-day drop while using at most 10% of the trials a full recalibration uses."
- Each is reported as supported, not supported or inconclusive (frozen rule 1).
- **Scope note (audit I4):** the monkey M part is within frozen rule 2. The monkey C replication is outside its literal text and is labelled a replication.

## Sessions (monkey M, center-out, all on disk)
- **Day 0:** 2014-02-03 (frozen rule 8).
- **21 later sessions** (days elapsed):
  - 2014-02-17 (+14), 02-18 (+15), 03-03 (+28), 03-04 (+29), 03-06 (+31), 03-07 (+32);
  - 2014-06-26 (+143), 06-27 (+144), 09-29 (+238), 12-03 (+303);
  - 2015-05-11 (+462), 05-12 (+463), 06-10 (+492), 06-11 (+493), 06-12 (+494), 06-15 (+497), 06-16 (+498), 06-17 (+499), 06-23 (+505), 06-25 (+507), 06-26 (+508).
- **Groups:** early = days 14–32 (6 sessions); late = days 462–508 (11 sessions); middle = days 143–303 (4 sessions, which enter only the descriptive slope; 2 after the exclusion below).
- **Sessions missing an array (v2):** a session whose electrodes table lacks an entire array that day 0 records (no electrode of that group) is excluded from E. It is reported with the reason, its electrode-group counts and its group. The rule reads the electrode table only, never decoding output. Applied to monkey M, it excludes 2014-06-26 and 2014-06-27 (96 M1 electrodes, 0 PMd; 26 and 25 units; middle group). Every other session has 96 M1 and 96 PMd electrodes, like day 0. Losses within an array, such as fewer sorted units or silent channels, are drift and stay in, captured by channel survival. Implemented in `experiments/drift.py`'s session list, not in `data.py` (frozen rule 11).
- **Split:** each session uses its own Experiment A split (70/15/15 by trial, in time order). Its test block is the evaluation set; its training block is the recalibration pool.
- **Trial counts** (`checks/e_calibration_budget.json`): 174–733 rewarded trials per session. Target sets differ in two sessions (2014-06-27: 5 ids; 2014-03-06: 9). Condition averages are matched by target id where both days have it.

## Input space (electrode-pooled)
- **Channels:** each electrode's sorted units are summed into one channel per electrode (192 electrodes; unit-to-electrode map from each file's `unit_label`, as item 16). Electrodes are matched across days by label.
- **Channel set:** the 0.5 Hz filter on day 0's training block selects day 0's channels (75). The same channels are read on every day.
  - An electrode silent on day d enters as zeros.
  - One active on day d but not on day 0 is unused.
  - Both are counted per session.
- **Smoothing:** causal, SD 2.5 bins (as Experiment A).
- **Array of a channel** *(fixed at freeze)*: its electrode group (M1 or PMd) in the electrodes table.
- **README amendment (approved):** "*Amendment 2026-11-11 (H4/H5 input space, set before any cross-day result).* Sorted units are not matched across days, so H4 and H5 are tested on electrode-pooled channels (each electrode's sorted units summed), a decoder family distinct from Experiments A–D's unit-level decoders. The definition is in `docs/specs/experiment-e-drift-v1.md`."

## Day-0 statistics carry over (CHOICE A: strict decides)
- "Without recalibration" means nothing is re-fitted on day d. Every normalization a decoder applies keeps its day-0 training-block statistics on day d: the linear decoders' column z-scores, the deep decoders' input z-scores, and the PCA mean and loadings.
- **Re-normalized arm (reported, not deciding)** *(fixed at freeze)*:
  - Day d's smoothed channels are moment-matched per channel, x' = (x − μ_d) / σ_d · σ_0 + μ_0, where μ_d and σ_d come from day d's calibration bins (below) and μ_0 and σ_0 from day 0's training bins.
  - Fed to a decoder that z-scores with (μ_0, σ_0), this equals z-scoring with day d's calibration statistics.
  - A channel with σ_d = 0 on day d is set to μ_0 (z-score 0).
  - Run for the H4 family.

## Decoders
- **H4 family (electrode-pooled):**
  - Wiener (n_lags 40, α 1e5), Kalman pva (lag 0, q 0.1, r 0.5), GRU hidden 512 and Transformer d_model 32, as selected on day 0 by the prep (`results/drift_day0_selection.json`; frozen rules 9 and 10).
  - Deep seeds 1–5, the cached prep models.
  - Day-0 testability floor: deep ≥ 0.30, linear ≥ 0.20. All four clear it (prep).
- **CHOICE B (yes, descriptive):** GRU+dropout (Experiment A's scheme, per-chunk rate ~U(0, 0.5), dead channels zeroed) at hidden 512, seeds 1–5, trained on day 0. It is reported with the H4 family but does not enter H4's rule.
- **H5 family (CHOICE C: per-array PCs):**
  - Day 0's PCA per array on the smoothed electrode-pooled channels of day 0's training bins, centered on their mean (no scaling): the leading 10 PCs of the M1 channels and 15 of the PMd channels, concatenated (25 inputs).
  - *(Fixed at freeze)*: an array with fewer kept channels than its k uses all of them.
- **PC decoders (CHOICE D):** Wiener decides H5; GRU is reported.
  - *(Fixed at freeze)*: Wiener re-selected on day 0's validation block over Experiment A's grid with rule 10 (`per_area.fit_linear`).
  - *(Fixed at freeze)*: GRU hidden {128, 256, 512} with seed 0 and rule 10 at the edges, then seeds 1–5.

## Conditions per later session d
| Condition | What is fitted on day d | Uses |
|---|---|---|
| **Day 0** | nothing; scored on day 0's own test block | the reference R² |
| **Naive** | nothing: day-0 decoder, day-0 statistics, day-0 PCA mean and loadings | H4; H5's starting point |
| **Re-normalized** (descriptive) | per-channel mean and SD on the calibration bins | how much of the drop is a rate shift (A) |
| **Aligned** (H5) | day d's per-array PCA and the alignment map, on the calibration trials only | H5 (CCA decides; Procrustes reported) |
| **Full recalibration** (descriptive) | each decoder retrained on day d's training block | the ceiling; H5's secondary denominator |

- **Full recalibration** *(fixed at freeze)*:
  - Day d's own 0.5 Hz filter on its pooled channels (training block).
  - The day-0 settings and sizes.
  - Wiener and Kalman, and GRU and Transformer at seeds 1–3.
  - The PC Wiener, with day d's per-array PCA fitted on its training bins.
- **Fine-tuning at 5, 10 and 20% (descriptive): not in this spec** *(fixed at freeze)*. The decoders' `fit()` always starts from a fresh network, and `decoders/` is not changed (Willa). Fine-tuning gets its own descriptive add-on spec, with a warm-start subclass in `experiments/`, shown to Willa before it runs and after E's core verdicts. It decides nothing.
- **Delay-period target decoding with day-0 weights:** still a plan item; not run.

## H5's calibration budget
- **Budget:** n_cal = floor(0.1 × n_train(d)), where n_train(d) is the number of trials in day d's training block. The calibration trials are the first n_cal of them, in time order.
- **Fitted on the calibration trials only:** day d's PCA (on their bins) and the re-normalized arm's statistics. The trial budget therefore covers every day-d fit.
- **Pairing for CCA and Procrustes:**
  - Each calibration trial is paired with day 0's condition average for the same target, taken over day 0's training trials.
  - Both are taken on the same window, from 10 bins before to 40 bins after the go bin (−200 to +800 ms; 51 bins) *(fixed at freeze)*.
  - Each day-d trial contributes its 51 latent rows; the day-0 side contributes the matching average's 51 rows.
  - A calibration trial whose target day 0 lacks is unused.
- **Alignment maps** *(fixed at freeze)*: per array, on the centered paired rows L0 (day 0) and Ld (day d).
  - **CCA (Gallego et al.):**
    - L0 = Q0 R0 and Ld = Qd Rd (QR);
    - U S Vᵀ = svd(Q0ᵀ Qd);
    - M0 = R0⁻¹ U and Md = Rd⁻¹ V;
    - day-d latents map to day 0's space as (z_d − mean_d) Md M0⁻¹ + mean_0.
  - **Procrustes:** R = U Vᵀ from svd(Ldᵀ L0); the map is (z_d − mean_d) R + mean_0.
  - In both, z_d is day d's PC scores (day d's loadings, centered on the calibration mean), and mean_d and mean_0 are the paired rows' means. The aligned latents are fed to the day-0 PC decoder.
- **Feasibility rule:**
  - A session whose calibration trials cover fewer than 6 of the 8 targets is reported, and aligned with the targets it has.
  - If more than a third of the late group falls below 6, H5 is "inconclusive (calibration budget too small to align)".
  - Measured beforehand: every late session covers 7 or 8.

## Measures
- **R²:** on each session's test block, all bins, with trial-bootstrap CIs.
- **Kept fraction:** K(d) = R²_naive(d) / R²_day0, seed-matched. For each seed, R²_naive(d, s) / R²_day0(s) is computed, then averaged over seeds.
- **H5's quantities, on the PC decoder:**
  - drop(d) = R²_day0 − R²_naive(d);
  - gain(d) = R²_aligned(d) − R²_naive(d).
  - **Secondary (not deciding):** recovery over the full-recalibration gap, gain(d) / (R²_full(d) − R²_naive(d)).
- **Behaviour similarity** per session *(fixed at freeze)*: the Pearson correlation of day d's and day 0's condition-averaged velocities (training blocks; the 51-bin go-cue window; matched targets; both axes concatenated).
- **Channel counts** per session: day-0 channels silent on day d; channels active on day d but unused.

## Decision rules

**Intervals (session-level bootstrap):**
- 2,000 resamples, each resampling the sessions within each group with replacement.
- Within each drawn session (each occurrence separately), its test trials are resampled with replacement (`bootstrap.resample_counts`).
- Day 0's test trials are resampled once per resample *(fixed at freeze)*: K and drop share day 0's denominator.
- Deep seeds are averaged within each resample.
- The CI is the 2.5th to 97.5th percentile.
- With 6 early sessions the interval is coarse and may undercover (stated with the result). The seed-and-session 2·SE is reported next to it.

**H4 (electrode-pooled family; each decoder separately):**
- **Clause tested:** a decoder holds H4 if mean K(late) − mean K(early) has a bootstrap 95% CI entirely below 0. This is the frozen wording's testable clause, "the drop at days 462–508 is larger than at days 14–32".
- **Reported descriptively, not deciding:**
  - the slope of K(d) against log10(days elapsed) over all included later sessions (19 after the v2 exclusion), with its bootstrap CI (sessions resampled within the early, middle and late groups);
  - the early-group mean K, against 1.
- **Across decoders (CHOICE G):**
  - **Supported** if at least 3 of the 4 decoders (Wiener, Kalman, GRU, Transformer) hold it.
  - Otherwise **not supported**.
  - The decoders that hold and those that do not are named.
- **Not testable:** a decoder whose day-0 R² is below the floor is reported, not counted. With fewer than 3 testable decoders, H4 is "inconclusive (too few testable decoders)". On the prep's numbers, all four are testable.

**H5 (deciding: PC Wiener with CCA; reported: PC GRU, and Procrustes for both):**
- **Where:** the late group.
- **Group recovery:** R = mean(gain) / mean(drop) over the late sessions, a ratio of group means.
- **Supported:** the bootstrap 95% CI of R has its lower bound ≥ 0.5 (CHOICE H), with n_cal as above (≤ 10% of the full-recalibration trials).
- **Not supported:** the CI's upper bound is < 0.5.
- **Inconclusive if any of these holds:**
  - the CI straddles 0.5;
  - the feasibility rule fails;
  - the lower CI bound of the late group's mean drop (day 0 − naive, PC Wiener) is ≤ 0.05 R² (Willa: too little drop to recover).
- **Order** *(fixed at freeze)*: the two gates (feasibility, then the drop) are checked first; only if both pass is the recovery interval read.

## Rule 13 (without duplicates)
- **The duplicates:** day 0 from `checks/unit_synchrony.json`. The 21 later sessions from a new check run before any decoding (`checks/unit_synchrony_e.py`, `checks/unit_synchrony.py`'s method and thresholds; units passing the 0.5 Hz filter on each session's training block).
- **Drop rule:** item 15's. In each connected cluster of duplicate pairs, keep the unit with the highest training rate. The other units are dropped BEFORE pooling (Willa).
- **What is repeated:**
  - H4: the four H4-family decoders, with their own day-0 models (deep seeds 1–5; linear refit; day-0 sizes and settings unchanged; channel set from the deduplicated day-0 pool);
  - H5: the PC Wiener and PC GRU (CCA and Procrustes), with their own day-0 PCA;
  - each later session dropped by its own pairs.
- **Not repeated:** the dropout GRU, the re-normalized arm and full recalibration (all descriptive).
- Each verdict gets a without-duplicates line, which never changes the verdict (rule 13).

## Outputs
- `results/drift_sessions.csv`: one row per variant × session × decoder × condition, with R² and its CI, K and the channel counts.
- `results/drift_summary.csv`: the H4 and H5 quantities, CIs and verdicts, per variant.
- Rows in `results.csv` (experiment "drift").
- **Cache gate:** `tests/test_drift_cache.py` rebuilds every new request independently. It runs before any number is read. The new day-0 models carry `"experiment": "drift"` in their input spec, and `tests/test_cache_wiring.py` leaves them to this gate.

## Monkey C (later replication)
- Monkey C's 53 CO sessions are downloaded only after monkey M's E is reported.
- The frozen protocol is then re-run with C's own day 0 (CHOICE I, decided at download time), pre-registered before any C cross-day number. C is M1 only.

## Cost *(re-estimated at freeze)*
- **Duplicate check:** 21 sessions, about 1.5 h.
- **New day-0 models:**
  - GRU+dropout: 5;
  - PC GRU: about 8;
  - rule-13 GRU, Transformer and PC GRU: 15.
- **Full recalibration:** 19 × 2 × 3 = 114 deep models (v2).
- **Fine-tuning:** a separate add-on.
- **In all:** about 155 models, roughly 3–4 h, plus scoring.

## Known limits, stated in advance
- **Scope:** offline; monkey M only (first pass); electrode-pooled sorted units, which merges units the sorter separated.
- **Behaviour drifts too:** not all of the R² drop is neural drift. Behaviour similarity is reported next to R².
- **Unequal blocks:** split and test blocks differ in size across sessions.
- **Session bootstrap:** it resamples only 6 early and 11 late sessions, and its coverage is untested at these sizes.
- **Small budget:** H5's calibration budget is 12–15 trials in most sessions. Alignment against day 0's condition averages makes it feasible; that design is ours, not Gallego's (who aligned with more trials).
- **Fine-tuning is a separate add-on**, so the recovery-vs-trials curve is missing from this pass.
