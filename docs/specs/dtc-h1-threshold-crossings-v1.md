# Experiment D-TC: H1 (and H2 where testable) on threshold crossings, FALCON M2 held-in data (monkey N) — v1

**Status: frozen with Willa's OK (decision log, 2026-12-09).** The draft was 9366b3a0f0a7 (39f94ba); the changes from it are Willa's three decisions ("Decisions at the freeze" below). At the freeze, nothing had been decoded and no channel-loss result exists on these data. Before this draft, the following had been read or computed:
- **Metadata only, for D-TC:** `checks/dtc_metadata.json` (script b23ffdc, output 46ba98f), with counts and table fields of the 14 held-in files. The held-out files were never opened, and no EvalAI data were used.
- **Earlier FALCON M2 work, on the same held-in files:**
  - rule-13 synchrony check on the 96 channels (`checks/unit_synchrony_falcon_m2.json`, db2aae5);
  - GRU held-in cross-validation and minival scores for FALCON M2's arms (`docs/specs/falcon-m2-v1.md` to `-v4.md`; `results/falcon_m2_selection.json`).
  So how well a GRU decodes these files with all channels intact had been seen; no decoder has been scored under channel loss.

**What this is.** A pre-registered replication of H1 on a different signal and animal. It copies Experiment D's frozen H1 protocol (`experiments/channel_loss_random.py`; decision log 2026-11-08, "H1 decision rule") and item 15's replication procedure (`docs/specs/item15-replication-v1.md`) wherever they apply. It decides only what threshold crossings and FALCON M2 force. H2 is assessed for testability (below: not testable). Offline only.

## Data (held-in only)

FALCON M2, monkey N, 96 threshold-crossing channels on one array in M1 (electrodes table: group `M1_array`, location M1), finger task: two outputs, `index` and `mrs` (the index finger and the middle-ring-small group, per FALCON). Files under `~/falcon-challenge/data/m2/`, sha256 checked against `checks/falcon_m2.sha256` (14 of 14 held-in).

| Split | File (date, run) | Bins (20 ms) | Duration (s) | Trials | Channels | Channels ≥ 0.5 Hz (whole file) |
|---|---|---|---|---|---|---|
| held-in calibration | 2020-10-19 Run1 | 19,959 | 399 | 337 | 96 | 44 |
| held-in calibration | 2020-10-19 Run2 | 20,081 | 402 | 339 | 96 | 45 |
| held-in calibration | 2020-10-20 Run1 | 15,643 | 313 | 248 | 96 | 52 |
| held-in calibration | 2020-10-20 Run2 | 15,543 | 311 | 245 | 96 | 52 |
| held-in calibration | 2020-10-27 Run1 | 12,248 | 245 | 204 | 96 | 49 |
| held-in calibration | 2020-10-27 Run2 | 14,709 | 294 | 251 | 96 | 52 |
| held-in calibration | 2020-10-28 Run1 | 17,782 | 356 | 299 | 96 | 58 |
| minival (held-in) | each of the 7 runs above | 116–194 | 2–4 | 2 each | 96 | 55–81 |

- **Trials table:** id, start_time, stop_time, tgt_loc, trial_num. **No outcome (reward) column**, so "rewarded trials" cannot be identified.
- **Behaviour:** finger_vel (index, mrs) and finger_pos (index, mrs), one sample per 20 ms bin; eval_mask is true for every bin except 54 in 2020-10-19 Run1.
- **Electrodes table:** one group, `M1_array` (96 electrodes), location M1; x, y and z are all NaN; there is no connector bank or pin field. The same in all 14 files.
- **Units table:** 96 units, one per electrode (threshold crossings, not sorted units).

## What can be tested (decided from the metadata, before any result)

- **H1: testable**, subject to the testability floor below.
- **H2: not testable.** H2 compares the loss of one connector group (one array × bank) with random loss of the same number of units within the same array (README amendment 2026-11-07; decision log "H2 decision rule": at least 5 of 6 banks above 2·SE for at least 4 of 6 decoders). FALCON M2 records one array with no bank, pin or position field. Bank membership cannot be read from the data.
  - Alternative, rejected: assigning banks by channel index (1–32, 33–64, 65–96, a common Blackrock convention). The mapping is not recorded for this dataset and cannot be verified, and the rule's 6 banks across 2 arrays could not be formed anyway (at most 3 banks on 1 array).
  - H2 is reported as "not testable on FALCON M2 (one array; no bank or position information)", not as failed.
- **Out of scope:** the deep > linear ranking, H3 and H6 (both need two areas; this is one M1 array), Experiment B.

## Session (rule on counts only)

- **Rule:** the earliest held-in calibration file (by date, then run) with ≥ 150 trials and ≥ 50 channels at ≥ 0.5 Hz over the whole file. The thresholds are item 15's, unchanged ("≥ 150 rewarded trials and ≥ 50 units after the 0.5 Hz filter"). "Trials" means every row of the trials table, because no outcome column exists.
- **Selected: 2020-10-20 Run1** (248 trials; 52 channels ≥ 0.5 Hz). Skipped: 2020-10-19 Run1 (44 channels) and Run2 (45 channels).
- **Disclosed:** unlike item 15, this rule was written after the counts were seen (Willa asked for the metadata first). The counts alone fix the choice, and no decoding or channel-loss number was seen.
- **One file, not one day:** D used one recording file. Each FALCON run is a separate recording block, and concatenating Run1 and Run2 would add a boundary that D did not have. The minival files are not used: each holds 2 trials.

## Loading, binning and output

- **Loader:** FALCON's (`falcon_challenge.dataloaders.load_nwb`), as `experiments/falcon_m2_lib.py` loads it. Frozen `data.py` cannot read these files and is not edited (frozen rule 11).
- **Bins:** 20 ms, FALCON's binning of the threshold crossings. D's bins are also 20 ms (`WARMUP_BINS = 500` = 10 s). Smoothing as D: causal Gaussian, SD 2.5 bins.
- **Labels:** FALCON's finger velocity per bin, as released. D's bin-end labelling (data.py) does not apply. The label-to-bin alignment is FALCON's, and it is not re-derived here.
- **Output:** the 2 finger velocities (index, MRS) take the place of cursor (vx, vy). **R² is D's** (`common.metrics`: R² per output, then the unweighted mean of the two), not FALCON's variance-weighted R², so D's kept fraction is unchanged.
- **Kalman state:** D's PVA state uses the finger positions (index, MRS) where D used cursor position.
- **Bins used:** bins inside a trial (start_time ≤ bin time < stop_time) with eval_mask true. Other bins are in no split, as D's non-trial bins.

## Split and channels

- **Split:** Experiment A's, 70/15/15 by trial in time order (`common.split_trials`). With 248 trials that gives 174 train, 37 validation and 37 test trials, against D's 28 test trials.
- **Channels:** D's activity filter (`active_units`, ≥ 0.5 Hz on the training bins), applied to the 96 channels. The whole-file count is 52; the training-split count is known only at run time, and it is logged and asserted > 0 before anything is fit.

## Settings (day-0-style selection, as item 15)

On this file's own validation split, by Experiment A's procedure with item 15's grids:
- **Wiener:** lags {25, 30, 40} × α {1e2 … 1e7}.
- **Kalman (state pva):** lag {0, 2, 4, 6} × q_scale {0.01, 0.03, 0.1, 1} × r_shrink {0, 0.5}.
- **GRU:** hidden {128, 256, 512}.
- **Transformer:** d_model {32, 64, 128}.
- **Selection rules:**
  - deep sizes are chosen at seed 0, which is never reported (frozen rule 9);
  - frozen rule 10 applies at grid edges: extend while the gain is ≥ 0.01 validation R²;
  - every selected validation score is logged.
- **Channel-dropout variants:** D's scheme (per-chunk rate ~U(0, 0.5), dead channels zeroed).
- **Seeds 1–5** are reported.

## H1 protocol (D's, unchanged)

- **Decoders:** Wiener, Kalman (PVA), GRU, GRU+dropout, Transformer, Transformer+dropout.
- **Loss:** **50% random loss in zeroed mode** (a silent failure: the channel reads zero and the decoder isn't told), drawn from the active channels.
  - 10 draws, generated once from `DRAW_SEED = 1234` and shared across decoders and seeds, as in D and item 15.
  - Prediction starts 500 bins before the first test bin.
  - D's other loss fractions (0.1, 0.25, 0.75, 0.9) and imputed mode are computed and reported as descriptive rows; only zeroed 50% decides.
- **Measure:** kept fraction = R²(lossy) / R²(clean) per seed and draw, compared with Kalman's, paired by draw.
- **Rule:** `compare_clean_accuracy`, `compare_with_reference` and `print_h1_verdict` from `experiments/channel_loss_random.py`, imported unchanged. Their SE formulas, 2·SE thresholds and three parts:
  1. **Accuracy part:** each plain deep decoder's clean test R² minus Kalman's is greater than 2·SE (SE over seeds).
  2. **Plain-fragility part:** each plain deep decoder's kept fraction minus Kalman's is less than −2·SE, where SE = √(var_draws / n_draws + var_seeds / n_seeds).
  3. **Dropout part:** each dropout decoder's kept fraction minus Kalman's is greater than −2·SE.
- **Testability floor (item 15's):** both linear decoders' clean test R² ≥ 0.20 and every deep decoder's ≥ 0.30 (test block, seed mean). Below it, H1 is "not testable: decoding too weak for kept-fraction ratios", reported with the numbers.
- **Trial-bootstrap CIs (descriptive, no verdict):** as `checks/replication_kept_fraction_cis.py`.
  - The resampling unit is the test trial (37); 2,000 resamples; 95% percentile CI on each deep decoder's kept fraction minus Kalman's.
  - Each point difference is first reproduced from the cached predictions.
  - Bootstrap coverage has been checked at 28 and 24 trials only, so at 37 trials it is untested, and this is stated next to every CI.

## Outcomes

Item 15's practice (Willa): **the all-channels verdict decides**, and the without-duplicates line (rule 13), run in full, is reported beside it. If the two differ, both are reported and the difference is stated; the verdict is still the all-channels one.
- **Replicated:** the floor is met and all three parts hold, with all channels.
- **Not replicated:** the floor is met and at least one part fails, with all channels (the failing parts are named).
- **Not testable:** the floor is not met (as item 15), reported with the numbers. No rule is applied.

Under this rule no "inconclusive" outcome arises: the rule's parts are pass/fail against 2·SE, and the without-duplicates line never decides.

D-TC is reported next to H1's existing results (monkey M, and item 15 on C and T) and never pooled with them. Monkey M's rule was written after seeds 0–4 were seen, whereas on D-TC the rule is fixed before any result.

## Rule 13 (without duplicates)

- **Do duplicates apply?** Not as rule 13 was written. Threshold crossings are one channel per electrode with no spike sorting, so one neuron sorted twice cannot occur. Cross-electrode crosstalk can, and it plays the same role: two channels carrying one signal.
- **Check, already run:** FALCON M2's rule-13 check (`checks/unit_synchrony_falcon_m2.py`, db2aae5), with `checks/unit_synchrony.py`'s method and thresholds unchanged:
  - zero-lag synchrony in a 1 ms window against a shifted baseline;
  - "duplicate" if index ≥ 0.2 and z ≥ 10.
  - It ran on all 7 held-in calibration files before any FALCON training, and before this spec.
  - Pairs flagged "duplicate" in any file: (4, 24) and (31, 76). In the selected file, (4, 24) is flagged.
- **Rule:** item 15's: in each cluster of duplicate pairs, keep the channel with the highest rate and drop the rest. That drops channels 24 and 31 and keeps 4 and 76, using the union over files already committed in db2aae5, not re-derived on the selected file.
- **Without-duplicates run:** the same settings, its own models (item 15). Every headline number, H1's three parts and the trial CIs, gets the line.

## Every difference from Experiment D, and how it is handled

| Difference | D (monkey M, day 0) | D-TC | Handling |
|---|---|---|---|
| Signal | sorted units (114; 100 after the filter) | threshold crossings, one per electrode (96; 52 ≥ 0.5 Hz over the file) | D's filter applied unchanged; 50% loss is of the active channels |
| Animal and benchmark | monkey M, DANDI 000688 | monkey N, FALCON M2 (benchmark preprocessing and threshold) | reported as a different animal and signal; never pooled |
| Area | M1 and PMd arrays | one M1 array | H2, H3, H6 out of scope (H2 not testable) |
| Task | center-out reaching | finger task (2 finger groups) | stated; no task-specific change to the protocol |
| Outputs | cursor (vx, vy), cm/s | finger velocity (index, MRS), FALCON units | D's R² (unweighted mean over the two outputs); kept fraction unchanged |
| Kalman position | cursor position | finger position | D's PVA state on finger position |
| Trials | rewarded trials only (182 of 245) | every trial (248; no outcome column) | stated; trial rows are the only trial definition available |
| Loader and labels | frozen data.py, bin-end labels | FALCON's loader and labels | data.py not edited; alignment is FALCON's |
| Session rule | written before metadata | written after counts were seen (no results) | disclosed; item 15's thresholds unchanged |
| Test block | 28 trials | 37 trials | bootstrap coverage untested at 37 (stated) |
| Duplicates | sorted-unit duplicates (rule 13) | crosstalk pairs (2 channels dropped) | FALCON M2's committed check reused |
| Prior exposure | seeds 0–4 seen before H1's rule (on M) | GRU held-in CV and minival scores seen (FALCON M2); no channel-loss result | disclosed; the rule is fixed before any D-TC result |
| Bin width | 20 ms | 20 ms | unchanged |

## Run order (after the freeze only)

Each step is committed code run on a clean tree, with its outputs committed before the next step.
1. **Code:**
   - `experiments/dtc.py` loads the selected file with FALCON's loader and imports D's rule functions and `decoders/` unchanged.
   - A model-cache family `dtc` gets its own cache gate (`tests/test_dtc_cache.py`).
   - A known-answer check that the imported rule functions reproduce D's committed H1 rows from `results/channel_loss_random_h1.csv` (all rows, stated count).
2. **Selection** on validation (logged).
3. **Seeds 1–5** of the four deep decoders, all channels, then without duplicates.
4. **Cache gate and full suite** (manifest rule 12), then scoring, the verdict and the trial CIs.
5. **Report:** limits first, then the verdict, its without-duplicates line and the CIs.

Every verification step asserts its expected count: 1 file selected; 6 decoders; 5 seeds; 10 draws; 37 test trials; 2 variants.

**Runtime estimate:** as item 15 per monkey, about 2–2.5 h including the without-duplicates line.

## Limits (stated in advance)

- One file (about 5 minutes, 248 trials) from one animal, offline.
- Threshold crossings as released by the benchmark: the threshold and preprocessing are FALCON's and are not varied.
- Only about half of the 96 channels are active, so "50% random loss" removes about 26 channels.
- A different task and output from D: a replication tests the protocol on a different signal, animal, area mix and behaviour at once, and cannot say which difference matters.
- How well a GRU decodes these held-in files with intact channels was seen in FALCON M2.
- The session rule was written after the counts were seen.
- H2 is not testable here.
- The trial-bootstrap CIs are descriptive, with coverage untested at 37 trials.

## Decisions at the freeze (Willa, 2026-12-09)

1. **Outcome labels:** item 15's practice. The all-channels verdict decides, with the without-duplicates line beside it; "not testable" is accepted as a label. The draft's "inconclusive" (all-channels and without-duplicates verdicts differ) is removed.
2. **Duplicates:** the committed union over all 7 held-in files (db2aae5): drop channels 24 and 31.
3. **Session:** one run, 2020-10-20 Run1, as drafted.
