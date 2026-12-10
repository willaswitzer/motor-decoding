# Experiment D-TC: H1-W (H1 with a Wiener reference) on threshold crossings, FALCON M2 held-in data (monkey N) — v2

**Status: frozen with Willa's OK (decision log, 2026-12-10).** The draft was ac6e5b9102f0 (de386d6); the changes from it are Willa's decisions ("Decisions on the v2 draft" at the end) and one wording fix in the run order (the v2 stages live in `experiments/dtc_v2.py`). At the freeze no channel-loss number exists on these data. Drafted from v1 (`docs/specs/dtc-h1-threshold-crossings-v1.md`, frozen sha256 b725c9fdda47, unchanged). v1's outcome stands as recorded: H1 not testable under the frozen floor (claims v25; outputs 7b60da0). v2 does not change or re-decide it. Changes from v1, Willa's, and nothing else (her decisions on the draft are at the end):
1. H1's linear reference is the Wiener filter instead of the Kalman filter. D's three-part rule is otherwise unchanged, with Wiener substituted wherever D uses Kalman. The hypothesis tested is named **H1-W (H1 with a Wiener reference)**; a v2 result is never called "H1 replicated".
2. Same file (2020-10-20 Run1), split, settings and cached models as v1; no retraining.
3. A descriptive line, never deciding: the same analysis on 2020-10-20 Run2, with its own day-0-style selection and training.
4. Testability floor thresholds unchanged (0.20 linear, 0.30 deep); the linear threshold applies to the reference decoder, the Wiener filter, which must still clear 0.20 (it did, at 0.325). This changes v1's literal reading (see the floor below).
5. The disclosure below.
6. Rule 13 as v1.

> **Disclosure: v2 was designed after v1's floor failure.** v1 stopped at its testability floor: the Kalman filter's clean test R² was 0.175 [−0.017, 0.307], below 0.20 (without duplicates 0.172). The Wiener filter's was 0.325 [0.241, 0.393] (without duplicates 0.327), and every deep decoder's was ≥ 0.416. **The choice of the Wiener filter as the reference used these clean scores:** Kalman failed the floor and Wiener passed it. Under v2's floor, D-TC on Run1 is therefore known to be testable before v2 is frozen: Wiener 0.325 ≥ 0.20 and every deep decoder ≥ 0.30 (all channels and without duplicates). **No channel-loss number existed for either version when v2 was drafted.** v1's scoring stopped at the floor, before any draw was scored (`experiments/dtc.py` at 55a0f6c, `results/dtc_h1.json`), and nothing has been computed since. v2's result is reported next to v1's "not testable", never in place of it, and always with this disclosure.

v1's status, as frozen, follows for the record.

**v1 status: frozen with Willa's OK (decision log, 2026-12-09).** The draft was 9366b3a0f0a7 (39f94ba); the changes from it are Willa's three decisions ("Decisions at the freeze" below). At the freeze, nothing had been decoded and no channel-loss result exists on these data. Before this draft, the following had been read or computed:
- **Metadata only, for D-TC:** `checks/dtc_metadata.json` (script b23ffdc, output 46ba98f), with counts and table fields of the 14 held-in files. The held-out files were never opened, and no EvalAI data were used.
- **Earlier FALCON M2 work, on the same held-in files:**
  - rule-13 synchrony check on the 96 channels (`checks/unit_synchrony_falcon_m2.json`, db2aae5);
  - GRU held-in cross-validation and minival scores for FALCON M2's arms (`docs/specs/falcon-m2-v1.md` to `-v4.md`; `results/falcon_m2_selection.json`).
  So how well a GRU decodes these files with all channels intact had been seen; no decoder has been scored under channel loss.

**What this is.** A test of H1-W (H1 with a Wiener reference) on a different signal and animal, registered before any channel-loss result on these data but after v1's clean scores were seen (disclosure above). It is not a replication of H1 as worded, which compares deep decoders with a Kalman filter. It copies Experiment D's frozen H1 protocol (`experiments/channel_loss_random.py`; decision log 2026-11-08, "H1 decision rule"), **with the Wiener filter as the linear reference in place of the Kalman filter (v2)**, and item 15's replication procedure (`docs/specs/item15-replication-v1.md`) wherever they apply. It decides only what threshold crossings and FALCON M2 force. H2 is assessed for testability (below: not testable). Offline only.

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
- **v2, descriptive line only: 2020-10-20 Run2** (245 trials; 52 channels ≥ 0.5 Hz over the file), the other run of the selected day. It is analysed exactly as Run1 (sections below), with its own selection and models, and labelled descriptive wherever it is reported; it never decides and is never pooled with Run1. Its training-split channel count and test-trial count are logged and asserted > 0 at run time (Run1's test count, 37, is not assumed for it).
- **Disclosed:** unlike item 15, this rule was written after the counts were seen (Willa asked for the metadata first). The counts alone fix the choice, and no decoding or channel-loss number was seen.
- **One file, not one day:** D used one recording file. Each FALCON run is a separate recording block, and concatenating Run1 and Run2 would add a boundary that D did not have. The minival files are not used: each holds 2 trials.

## Loading, binning and output

- **Loader:** FALCON's (`falcon_challenge.dataloaders.load_nwb`), as `experiments/falcon_m2_lib.py` loads it. Frozen `data.py` cannot read these files and is not edited (frozen rule 11).
- **Bins:** 20 ms, FALCON's binning of the threshold crossings. D's bins are also 20 ms (`WARMUP_BINS = 500` = 10 s). Smoothing as D: causal Gaussian, SD 2.5 bins.
- **Labels:** FALCON's finger velocity per bin, as released. D's bin-end labelling (data.py) does not apply. The label-to-bin alignment is FALCON's, and it is not re-derived here.
- **Output:** the 2 finger velocities (index, MRS) take the place of cursor (vx, vy). **R² is D's** (`common.metrics`: R² per output, then the unweighted mean of the two), not FALCON's variance-weighted R², so D's kept fraction is unchanged.
- **Kalman state:** D's PVA state uses the finger positions (index, MRS) where D used cursor position. In v2 the Kalman filter is still fit and scored (it is one of D's six decoders), but it is not the reference and no part of the rule uses it.
- **Bins used:** bins inside a trial (start_time ≤ bin time < stop_time) with eval_mask true. Other bins are in no split, as D's non-trial bins.

## Split and channels

- **Split:** Experiment A's, 70/15/15 by trial in time order (`common.split_trials`). With 248 trials that gives 174 train, 37 validation and 37 test trials, against D's 28 test trials.
- **Channels:** D's activity filter (`active_units`, ≥ 0.5 Hz on the training bins), applied to the 96 channels. The whole-file count is 52; the training-split count is known only at run time, and it is logged and asserted > 0 before anything is fit.

## Settings (day-0-style selection, as item 15)

**v2, Run1:** v1's selected settings and v1's cached models are used as they are (`results/dtc_selection.json`, af6762a; `models/dtc-m2-20201020-Run1`, 50 models, cache gate 50 of 50): Wiener n_lags 25, α 1e4; Kalman lag 0, q_scale 1.0, r_shrink 0; GRU hidden 2048; Transformer d_model 128. Nothing is retrained or re-selected; a cache miss stops the run. **v2, Run2 (descriptive):** selected and trained afresh as below, in its own cache directory.

On each file's own validation split, by Experiment A's procedure with item 15's grids:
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

## H1 protocol (D's, with the Wiener filter as the reference)

- **Decoders:** Wiener, Kalman (PVA), GRU, GRU+dropout, Transformer, Transformer+dropout.
- **Loss:** **50% random loss in zeroed mode** (a silent failure: the channel reads zero and the decoder isn't told), drawn from the active channels.
  - 10 draws, generated once from `DRAW_SEED = 1234` and shared across decoders and seeds, as in D and item 15.
  - Prediction starts 500 bins before the first test bin.
  - D's other loss fractions (0.1, 0.25, 0.75, 0.9) and imputed mode are computed and reported as descriptive rows; only zeroed 50% decides.
- **Reference (v2):** the Wiener filter (selected as above; deterministic, one fit), wherever D uses the Kalman filter.
- **Measure:** kept fraction = R²(lossy) / R²(clean) per seed and draw, compared with Wiener's, paired by draw.
- **Rule:** `compare_clean_accuracy`, `compare_with_reference` and `print_h1_verdict` from `experiments/channel_loss_random.py`, imported unchanged. They read the reference from the module constant `H1_REFERENCE` ("Kalman" in D); D-TC v2 sets it to "Wiener" in its own process and edits no line of D's code. Their SE formulas, 2·SE thresholds and three parts, with Wiener substituted:
  1. **Accuracy part:** each plain deep decoder's clean test R² minus Wiener's is greater than 2·SE (SE over seeds).
  2. **Plain-fragility part:** each plain deep decoder's kept fraction minus Wiener's is less than −2·SE, where SE = √(var_draws / n_draws + var_seeds / n_seeds).
  3. **Dropout part:** each dropout decoder's kept fraction minus Wiener's is greater than −2·SE.
- **Kalman (v2):** its clean R² and kept fractions are reported as descriptive rows beside the rule; it enters no part.
- **Testability floor (item 15's thresholds, unchanged; applied to the reference):** the reference decoder's (Wiener's) clean test R² ≥ 0.20 and every deep decoder's ≥ 0.30 (test block, seed mean). Below it, H1-W is "not testable: decoding too weak for kept-fraction ratios", reported with the numbers. **This changes v1's literal reading**, in which both linear decoders had to reach 0.20 (item 15's wording). Why: the floor exists so that the reference decodes meaningfully; the kept fraction is a ratio of R² values, and a reference whose clean R² is near zero makes the ratio, and the comparison against it, noise. In v2 the Kalman filter is not the reference and enters no part of the rule, so its clean R² does not bear on whether the comparison is meaningful; it is reported beside the floor. On Run1 the Wiener filter's clean test R² was 0.325 (v1's clean scores; see the disclosure).
- **Trial-bootstrap CIs (descriptive, no verdict):** as `checks/replication_kept_fraction_cis.py`.
  - The resampling unit is the test trial (37); 2,000 resamples; 95% percentile CI on each deep decoder's kept fraction minus Wiener's.
  - Each point difference is first reproduced from the cached predictions.
  - Bootstrap coverage has been checked at 28 and 24 trials only, so at 37 trials it is untested, and this is stated next to every CI.

## Outcomes

The hypothesis is **H1-W (H1 with a Wiener reference)**: H1's three-part comparison with the Wiener filter in place of the Kalman filter. Its outcomes are **supported**, **not supported** or **not testable**; a v2 result is never called "H1 replicated" or a replication of H1, because H1 as worded compares deep decoders with a Kalman filter. It is reported next to v1's "not testable" (H1 on threshold crossings), with the disclosure.

Item 15's practice (Willa): **the all-channels verdict decides**, and the without-duplicates line (rule 13), run in full, is reported beside it. If the two differ, both are reported and the difference is stated; the verdict is still the all-channels one. Run1 decides.
- **Supported:** the floor is met and all three parts hold, with all channels.
- **Not supported:** the floor is met and at least one part fails, with all channels (the failing parts are named).
- **Not testable:** the floor is not met, reported with the numbers. No rule is applied.

**Run2 (descriptive):** the same analysis and the same three labels, worded as descriptive ("descriptive: the three parts hold / do not hold" or "descriptive: not testable" if Run2 is below the floor). Run2 never decides, never changes the Run1 verdict and is never pooled with Run1.

Under this rule no "inconclusive" outcome arises: the rule's parts are pass/fail against 2·SE, and the without-duplicates line never decides.

D-TC is reported next to H1's existing results (monkey M, and item 15 on C and T) and never pooled with them; H1-W is reported as its own hypothesis, not as H1. Monkey M's rule was written after seeds 0–4 were seen, whereas on D-TC the rule is fixed before any result.

## Rule 13 (without duplicates)

- **Do duplicates apply?** Not as rule 13 was written. Threshold crossings are one channel per electrode with no spike sorting, so one neuron sorted twice cannot occur. Cross-electrode crosstalk can, and it plays the same role: two channels carrying one signal.
- **Check, already run:** FALCON M2's rule-13 check (`checks/unit_synchrony_falcon_m2.py`, db2aae5), with `checks/unit_synchrony.py`'s method and thresholds unchanged:
  - zero-lag synchrony in a 1 ms window against a shifted baseline;
  - "duplicate" if index ≥ 0.2 and z ≥ 10.
  - It ran on all 7 held-in calibration files before any FALCON training, and before this spec.
  - Pairs flagged "duplicate" in any file: (4, 24) and (31, 76). In the selected file, (4, 24) is flagged.
- **Rule:** item 15's: in each cluster of duplicate pairs, keep the channel with the highest rate and drop the rest. That drops channels 24 and 31 and keeps 4 and 76, using the union over files already committed in db2aae5, not re-derived on the selected file.
- **Without-duplicates run:** the same settings, its own models (item 15). Every headline number, H1's three parts and the trial CIs, gets the line.
- **v2:** as v1, unchanged. Run1 uses v1's cached without-duplicates models. Run2 (descriptive) drops the same channels 24 and 31 (the committed union), with its own models.

## Every difference from Experiment D, and how it is handled

| Difference | D (monkey M, day 0) | D-TC | Handling |
|---|---|---|---|
| Signal | sorted units (114; 100 after the filter) | threshold crossings, one per electrode (96; 52 ≥ 0.5 Hz over the file) | D's filter applied unchanged; 50% loss is of the active channels |
| Animal and benchmark | monkey M, DANDI 000688 | monkey N, FALCON M2 (benchmark preprocessing and threshold) | reported as a different animal and signal; never pooled |
| Area | M1 and PMd arrays | one M1 array | H2, H3, H6 out of scope (H2 not testable) |
| Task | center-out reaching | finger task (2 finger groups) | stated; no task-specific change to the protocol |
| Outputs | cursor (vx, vy), cm/s | finger velocity (index, MRS), FALCON units | D's R² (unweighted mean over the two outputs); kept fraction unchanged |
| Linear reference (v2) | Kalman filter (PVA) | Wiener filter | chosen after v1's floor failure, using v1's clean scores (disclosed); D's rule functions unchanged, reference constant set to Wiener |
| Kalman position | cursor position | finger position | D's PVA state on finger position; Kalman descriptive in v2 |
| Trials | rewarded trials only (182 of 245) | every trial (248; no outcome column) | stated; trial rows are the only trial definition available |
| Loader and labels | frozen data.py, bin-end labels | FALCON's loader and labels | data.py not edited; alignment is FALCON's |
| Session rule | written before metadata | written after counts were seen (no results) | disclosed; item 15's thresholds unchanged |
| Test block | 28 trials | 37 trials (Run1; Run2 logged at run time) | bootstrap coverage untested at 37 (stated) |
| Second file (v2) | none | Run2, descriptive | its own selection and models; never decides or pooled |
| Duplicates | sorted-unit duplicates (rule 13) | crosstalk pairs (2 channels dropped) | FALCON M2's committed check reused |
| Prior exposure | seeds 0–4 seen before H1's rule (on M) | GRU held-in CV and minival scores seen (FALCON M2); v1's clean test R² of all six decoders on Run1 seen before v2; no channel-loss result | disclosed; v2's reference chosen using v1's clean scores, before any channel-loss result |
| Bin width | 20 ms | 20 ms | unchanged |

## Run order (after the freeze only)

Each step is committed code run on a clean tree, with its outputs committed before the next step.
1. **Code:**
   - `experiments/dtc_v2.py` holds the v2 stages, reusing `experiments/dtc.py`'s loader (given a file argument; v1's behaviour unchanged): the reference set to Wiener in its own process (`H1_REFERENCE`), a Run2 loader path and cache directory, and v2 output files; v1's code paths and outputs are not changed.
   - A known-answer check: D's rule functions, with the reference left at D's "Kalman", reproduce D's committed H1 rows (18 of 18, as v1); and a check that setting the reference to "Wiener" changes only which decoder is subtracted (on D's committed rows, recomputed by hand).
   - `tests/test_dtc_cache.py` extended to the Run2 cache directory.
2. **Run1 (deciding):** v1's settings and cached models, cache read-only (a miss stops); floor; H1-W; trial CIs; all channels, then without duplicates.
3. **Run2 (descriptive):** selection on its validation split (logged), seeds 1–5 of the four deep decoders, all channels then without duplicates; cache gate and full suite (manifest rule 12); then the same scoring as Run1, labelled descriptive.
4. **Report:** limits and the disclosure first, then the Run1 H1-W verdict, its without-duplicates line and CIs, v1's "not testable" (H1) beside it, then the Run2 descriptive line.

Every verification step asserts its expected count: Run1 — 1 file, 6 decoders, 5 seeds, 10 draws, 37 test trials, 2 variants, 50 cached models and 0 trained; Run2 — 1 file, 6 decoders, 5 seeds, 10 draws, 2 variants, test trials logged and asserted > 0.

**Runtime estimate:** Run1 scoring under an hour (no training); Run2 about as v1's training (about 2.5 h here) plus scoring.

## Limits (stated in advance)

- One file (about 5 minutes, 248 trials) from one animal, offline.
- Threshold crossings as released by the benchmark: the threshold and preprocessing are FALCON's and are not varied.
- Only about half of the 96 channels are active, so "50% random loss" removes about 26 channels.
- A different task and output from D: a replication tests the protocol on a different signal, animal, area mix and behaviour at once, and cannot say which difference matters.
- How well a GRU decodes these held-in files with intact channels was seen in FALCON M2.
- The session rule was written after the counts were seen.
- H2 is not testable here.
- The trial-bootstrap CIs are descriptive, with coverage untested at 37 trials.
- **v2:** the reference was chosen after v1's floor failure, using v1's clean scores (disclosure). The Wiener filter is a different reference from H1's Kalman filter, so v2 tests H1-W, H1's comparison against a different linear decoder, not H1 as worded. Run2 is the same day, the same animal and the same array as Run1, so it is not an independent replication; it is descriptive.

## Decisions at the freeze (Willa, 2026-12-09)

1. **Outcome labels:** item 15's practice. The all-channels verdict decides, with the without-duplicates line beside it; "not testable" is accepted as a label. The draft's "inconclusive" (all-channels and without-duplicates verdicts differ) is removed.
2. **Duplicates:** the committed union over all 7 held-in files (db2aae5): drop channels 24 and 31.
3. **Session:** one run, 2020-10-20 Run1, as drafted.

## Decisions on the v2 draft (Willa, 2026-12-10)

1. **Floor:** the linear floor applies to the reference decoder (Wiener). This changes v1's literal reading (both linear decoders), because the floor exists so the reference decodes meaningfully.
2. **Label:** "H1-W (H1 with a Wiener reference)", with outcomes supported / not supported / not testable; never "H1 replicated". v1's "Replicated / Not replicated" labels and "a pre-registered replication of H1" are replaced accordingly.
3. **Run2:** below the floor it is "not testable" and descriptive.
4. **Ledger:** H1-W gets its own row (when a claims version adds it); v1's D-TC row keeps citing v1.
