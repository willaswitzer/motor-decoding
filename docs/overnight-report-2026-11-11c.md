# Report, 2026-11-11 (c): Experiment E, drift across days (H4, H5)

Spec `docs/specs/experiment-e-drift-v3.md` (frozen; sha256 bd73afe781e7). Training outputs 567aa3e; scoring code ad81f9a; scoring outputs f50e028. Monkey M, day 0 = 2014-02-03, 19 later sessions (2 excluded under v2). Electrode-pooled channels (README amendment).

## Verdicts
- **H4 ("drift grows with time"): supported.** All 4 deciding decoders hold: Wiener, Kalman, GRU and Transformer (rule: ≥ 3 of 4). For each, mean K(late) − mean K(early) has a 95% CI entirely below 0. **Without duplicates (rule 13): supported, 4 of 4.**
- **H5 ("cheap alignment recovers most of the drift"): inconclusive (CI straddles 0.5).** Deciding arm PC Wiener with CCA: R = 0.61 [0.47, 0.73]. Both gates passed first: feasibility (0 of 11 late sessions with calibration covering < 6 targets) and the drop (lower CI bound 0.64 > 0.05). **Without duplicates: inconclusive, R = 0.59 [0.46, 0.72].**
- **H5 sensitivity line (v3, pre-declared, not deciding):** vacuous. No late session is aligned at reduced k (output: "0 of 11"), so it equals the primary H5 by construction and no separate verdict row exists. The verdicts cannot differ.
- Both verdicts are as frozen; nothing here re-decides them.

## Limits first
- **Days and channel loss cannot be separated.** Pearson r of log10(days) with channel survival is −0.90 (VIF 5.2) across the 19 sessions; without duplicates, −0.92 (VIF 6.2). That is above the pre-set |r| ≥ 0.7 flag. The covariate fit's wide survival intervals are **not evidence of no survival effect**. H4 says K falls with time; it does not say whether lost channels or changed encoding cause the fall (see "Channel loss vs encoding drift", descriptive).
- **Channel survival undercounts turnover** (added 2026-11-12). It counts active channels, not unit identity: a channel that now records a different neuron counts as surviving. So survival underestimates turnover, which is part of why days and survival cannot be separated.
- **Small session bootstrap.** 6 early and 11 late sessions; its coverage is untested at these sizes. H5's interval is wide (0.47 to 0.73) and misses the threshold by 0.03 at its lower end.
- **Late naive R² is near or below zero.** The group-mean late naive K is below 0 for every decoder, so "fraction kept" has no literal meaning there: K < 0 means worse than predicting the mean, and very negative values (down to −3.48) weigh heavily in group means.
- **Small calibration budget.** H5's calibration uses 12–13 trials in 9 of the 11 late sessions (31 and 37 in 2015-05-11 and 05-12). Aligning against day 0's condition averages makes this feasible; that design is ours, not Gallego et al.'s.
- **Procrustes disagrees with CCA.** Reported Procrustes R = 0.14 [−0.47, 0.67] (PC Wiener). The frozen spec has CCA decide; the gap means the H5 reading depends on the alignment method.
- **One monkey, offline, center-out.** Monkey C is not run. Fine-tuning (the recovery-vs-trials curve) is a separate add-on that has not run (below).
- **Two sessions excluded (spec v2):** 2014-06-26 and 06-27 (+143, +144; middle group) record no PMd array. They affect only the descriptive slope and survival analyses (N = 19, not 21), not H4 or H5.

## Run history and disclosures
- **Spec v3 corrects a spec error (Gallego et al. 2020).** v1 and v2 fitted the aligned arm's day-d PCA on day 0's channel set. Gallego fits each day's PCA on that day's own neurons. The first scoring run stopped at 2014-09-29 on a singular Rd. v3 fits the PCA on day d's own channels (0.5 Hz on calibration bins) for every session, with k_d = min(k0, channels, rank).
  - **Early sessions differ under v3.** Every early session's own channel set differs from day 0's: 20–38 extra channels and 19–33 of day 0's 75 missing. All early and late sessions keep full k (10 M1 + 15 PMd), so their CCA/Procrustes formulas are exactly the frozen ones.
  - **Reduced k:** only 2014-12-03 (+303, M1 8 own channels, k = 8), in the **middle group**, outside H5. **Correction:** I earlier told Willa this session was in the late group. It is not; it is at day 303, and the late group is days 462–508.
- **The three pre-scoring checks for v3 (no decoding):**
  1. CCA rank check: on day d's calibration bins, 12 of the 13 sessions from 2014-09-29 on have only 3–9 of day 0's 27 M1 channels active (2015-05-12 has exactly 10).
  2. Own-channel check: the counts above, for both variants.
  3. Own-PCA k_d listing, for both variants: reduced k only for 2014-12-03.
- **Partial runs.** The first scoring run (v2 formula) appended 427 rows to `results.csv` for 7 sessions. They were moved out of the repo **unread** (scratchpad, `drift_partial_results_csv_UNREAD.diff`), and no cross-day number was printed. A second run was stopped before scoring any session. Everything here comes from one clean run at ad81f9a.
- **The `--quick` plumbing run** (2 sessions, outputs to `scratch/quick/`) was read only for pass/fail and tracebacks. One traceback showed a VIF division by zero: with 2 sessions the days–survival correlation is exactly ±1, a property of having two points. It was fixed in ad81f9a (VIF "inf"; covariate-fit CI NaN when no resample has full rank). The quick outputs were compared with their `--summary-only` rebuild byte for byte (`cmp`), with no values read.
- **Gates.**
  - Cache gate before reading any number: 13 passed (`test_drift_cache`, `test_cache_wiring`, `test_model_cache`).
  - Full suite after the outputs were committed: 321 passed, 6 skipped, 0 failing (`scratch/suite-logs/suite-20261111-231908.log`, HEAD f50e028, clean tree).

## H4 (deciding: K(late) − K(early), naive arm)
K(d) = R²_naive(d) / R²_day0, seed-matched. 95% CIs from the seed-and-session bootstrap.

| Decoder | Day-0 R² | Early K | Late K | Late − early | Without duplicates | Re-normalized late − early (descriptive) |
|---|---|---|---|---|---|---|
| Wiener | 0.54 | 0.38 | −1.04 | −1.42 [−2.26, −0.68] | −1.36 [−2.14, −0.67] | −0.72 [−0.87, −0.61] |
| Kalman | 0.41 | 0.78 | −0.03 | −0.81 [−1.05, −0.56] | −0.80 [−1.03, −0.56] | −0.68 [−0.81, −0.59] |
| GRU | 0.75 | 0.41 | −0.30 | −0.71 [−1.04, −0.42] | −0.80 [−1.11, −0.54] | −0.66 [−0.76, −0.57] |
| Transformer | 0.67 | 0.31 | −0.25 | −0.57 [−0.91, −0.28] | −0.54 [−0.75, −0.31] | −0.64 [−0.73, −0.57] |
| GRU+dropout (descriptive) | 0.75 | 0.47 | −0.19 | −0.66 [−0.82, −0.54] | not run (spec) | −0.62 [−0.71, −0.54] |

- **Descriptive slope** of K on log10(days): all decoders negative, with CIs below 0 (Wiener −1.04 [−1.66, −0.54]; Kalman −0.61; GRU −0.54; Transformer −0.42; GRU+dropout −0.50). Without duplicates: Wiener −1.00, Kalman −0.60, GRU −0.60, Transformer −0.40, all CIs below 0.

## H5 (deciding: PC Wiener, CCA; late group, 11 sessions)

| Arm | Drop (day 0 − naive) | Gain (aligned − naive) | Recovery R | Without duplicates: R |
|---|---|---|---|---|
| **PC Wiener, CCA (deciding)** | 0.84 [0.64, 1.15] | 0.51 [0.33, 0.77] | **0.61 [0.47, 0.73]** | **0.59 [0.46, 0.72]** |
| PC Wiener, Procrustes | 0.84 [0.64, 1.15] | 0.12 [−0.51, 0.54] | 0.14 [−0.47, 0.67] | 0.03 [−0.82, 0.66] |
| PC GRU, CCA | 0.76 [0.66, 0.90] | 0.31 [0.20, 0.47] | 0.40 [0.29, 0.54] | 0.42 [0.30, 0.55] |
| PC GRU, Procrustes | 0.76 [0.66, 0.90] | 0.24 [0.11, 0.42] | 0.31 [0.16, 0.47] | 0.29 [0.10, 0.46] |

- **Secondary (not deciding):** recovery over the full-recalibration gap, PC Wiener: CCA 0.64; Procrustes 0.15.
- **Reading:** the point estimate exceeds one half, and cheap CCA alignment clearly recovers part of the drop (gain CI above 0). But the interval reaches below 0.5, so "at least half" is not established. The PC GRU's recovery is lower (0.40), and its CI is mostly below 0.5.

## Channel loss vs encoding drift (descriptive, post hoc reading; does not re-decide anything)
- **Channel survival** (fraction of day 0's 75 channels active on day d) falls from 0.56–0.80 early to 0.24–0.45 late.
- **Rate re-normalization** removes part of the late loss. Wiener's late K goes from −1.04 to 0.15, Kalman's from −0.03 to 0.19. Late re-normalized K stays at 0.06–0.19, against 0.71–0.87 early, so most of the late loss is not a rate-gain change.
- **The dropout GRU is the most informative arm:** trained with per-chunk channel dropout ~U(0, 0.5), dead channels zeroed. Its late K is still −0.19 [−0.33, −0.09] against 0.47 early, only modestly above the plain GRU's −0.30.
  - **Caveat:** late sessions lose 55–76% of day 0's channels, beyond the training range (up to 50%). So its decline does not by itself show encoding drift.
- **Spearman K vs survival:** 0.47 (Wiener) to 0.66 (Kalman), all CIs above 0. Without duplicates: 0.49–0.68.
- **K ~ log10(days) + survival** (session bootstrap, 2000 of 2000 resamples of full rank):
  - The log10(days) coefficient with survival held fixed has a CI below 0 for Kalman (−0.58 [−1.05, −0.09]), GRU (−0.81 [−1.83, −0.11]), Transformer (−0.85 [−1.91, −0.04]) and GRU+dropout (−0.57 [−0.80, −0.21]). Wiener's is −1.92 [−4.51, +0.02].
  - Every survival coefficient's CI includes 0.
  - Without duplicates, the same pattern: days CIs below 0 for Kalman, GRU and Transformer; Wiener [−3.76, +0.02].
  - **With r = −0.90 these estimates are unstable.** The pattern leans toward a time effect beyond what channel survival tracks, but the data cannot separate the two cleanly. The wide survival intervals are not evidence that survival has no effect.

## Sessions to flag (descriptive)
- **2015-05-12 (+463, late):** 21 duplicate pairs (plus 4 "elevated"); 14 units dropped before pooling for rule 13. It is the most extreme late session (naive Wiener K −3.48; without duplicates −3.12). Survival 0.45 (0.36 without duplicates). It is also one of the two late sessions with a larger calibration set (31 trials).
- **June 2014:** 2014-06-26 and 06-27 excluded under v2 (no PMd array; see Limits).
- **2014-03-04 (+29, early):** naive K collapses (Wiener −0.96, PC Wiener −0.09), but re-normalized K is 0.82–0.89. This is consistent with a rate shift on that day, not encoding change. It lowers the early naive mean, which makes H4's late − early contrast smaller, not larger.

## Rule 13, per session with duplicates (naive K, all units → without duplicates)

| Session | Day | Pairs / units dropped | Wiener | Kalman | GRU | Transformer | PC Wiener |
|---|---|---|---|---|---|---|---|
| 2014-02-18 | +15 | 2 / 2 | 0.58 → 0.67 | 0.88 → 0.87 | 0.42 → 0.39 | 0.34 → 0.43 | 0.70 → 0.71 |
| 2014-03-03 | +28 | 9 / 8 | 0.62 → 0.62 | 0.86 → 0.87 | 0.44 → 0.47 | 0.21 → 0.27 | 0.54 → 0.56 |
| 2014-09-29 | +238 | 1 / 1 (plus 1 elevated) | −0.02 → −0.01 | 0.35 → 0.35 | −0.01 → −0.09 | 0.09 → 0.04 | −0.17 → −0.15 |
| 2015-05-12 | +463 | 21 / 14 (plus 4 elevated) | −3.48 → −3.12 | −0.34 → −0.25 | −0.38 → −0.77 | −0.75 → −0.70 | −3.05 → −2.79 |
| 2015-06-25 | +507 | 3 / 3 | −1.32 → −1.32 | −0.10 → −0.12 | −0.41 → −0.53 | −0.26 → −0.40 | −0.58 → −0.56 |

(Per-session K is the spec's seed-matched K(d), R²_d / R²_0 for each seed averaged over all seeds, as written in `results/drift_sessions.csv` notes (`experiments/drift.py:861-865`). Corrected 2026-11-12: the first version of this note said one seed.) No headline changes sign or verdict without duplicates.

## Next
- **Fine-tuning add-on:** drafted in the scratchpad (`ft_stage/`), **not run**, and its real-day-0 test has not run. It waits for Willa's review.
- **Item 28 v3** starts overnight after this report (launcher in the scratchpad); its outputs are left uncommitted for the morning.

## Post hoc checks (2026-11-12)
Descriptive, post hoc, added after the verdicts at Willa's request; **H4 and H5 stay as frozen.** Code 0857dc4 (`experiments/drift_posthoc.py`); outputs e01f331 (`results/drift_posthoc.csv`); decision log, 2026-11-12. Before computing anything new, the script reproduced, to within 1e-9, the frozen H4 differences and the H5 R values for CCA and Procrustes with their CIs, plus the cached naive PC Wiener scores for all 11 late sessions in both variants. Cache gate before the run: 13 passed. No models were added.

**1. Re-centering control for H5** (PC Wiener, late group, 11 sessions; frozen resamples).
The control moment-matches day d's channels to day 0's on day d's calibration bins (the re-normalized arm's step, the same 12–37 trials), then applies day 0's PCA and decoder, with no CCA or Procrustes.

| Arm | Recovery R | Without duplicates |
|---|---|---|
| CCA (deciding arm, frozen) | 0.61 [0.47, 0.73] | 0.59 [0.46, 0.72] |
| **Re-centered, no alignment map** | **0.50 [0.35, 0.63]** | **0.49 [0.34, 0.62]** |
| Procrustes (frozen) | 0.14 [−0.47, 0.67] | 0.03 [−0.82, 0.66] |
| **CCA − re-centered (paired)** | **+0.10 [−0.002, +0.22]** | **+0.10 [−0.005, +0.22]** |
| Procrustes − re-centered (paired) | −0.36 [−1.07, +0.18] | −0.46 [−1.39, +0.18] |

- **Reading:** re-centering alone recovers R = 0.50, about five sixths of CCA's 0.61. CCA's extra +0.10 is not resolved from 0 (CI −0.002 to +0.22), so most of CCA's recovery in this design is re-centering.
- **Caveat: the paired difference is an upper bound on alignment's own contribution.** CCA uses day d's own channels, including channels absent on day 0, while the control uses only day 0's channel set. CCA − re-centered therefore combines alignment with access to new channels. The output file's note on the Procrustes − re-centered rows names CCA; Procrustes also uses day d's own channels, so the same caveat applies there.
- **Silent channels:** 578 of the 825 late-session inputs (70%; day 0's 75 channels × 11 sessions) have zero SD on day d's calibration bins. They are set to day 0's mean (`experiments/drift.py:378-381`). Without duplicates: 557 of 792 (70%). No input is spike-silent with SD > 0 from smoothing leakage (0 of 825; 0 of 792), so the pre-declared sensitivity line equals the control exactly.

**2. H4 robustness** (late − early K, the four deciding decoders).

| Decoder | Frozen: mean | Median (same resamples) | Mean, 2015-05-12 excluded (own bootstrap) | Without duplicates: median / mean excluding 05-12 |
|---|---|---|---|---|
| Wiener | −1.42 [−2.26, −0.68] | −1.39 [−2.08, −0.50] | −1.18 [−1.79, −0.52] | −1.28 [−2.03, −0.51] / −1.15 [−1.75, −0.51] |
| Kalman | −0.81 [−1.05, −0.56] | −0.87 [−1.07, −0.55] | −0.77 [−1.01, −0.54] | −0.86 [−1.05, −0.57] / −0.77 [−1.00, −0.56] |
| GRU | −0.71 [−1.04, −0.42] | −0.61 [−0.91, −0.34] | −0.70 [−1.07, −0.41] | −0.62 [−1.08, −0.44] / −0.76 [−1.09, −0.51] |
| Transformer | −0.57 [−0.91, −0.28] | −0.38 [−0.71, −0.15] | −0.52 [−0.88, −0.25] | −0.41 [−0.82, −0.22] / −0.49 [−0.69, −0.28] |

- **Reading:** every CI is entirely below 0, in both variants (4 of 4 decoders each time). H4's late − early contrast does not depend on using means rather than medians, or on 2015-05-12.

**3. Limit added:** channel survival counts active channels, not unit identity (see Limits first).
