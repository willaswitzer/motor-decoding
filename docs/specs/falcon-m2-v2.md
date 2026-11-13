# FALCON M2: drift arms on the benchmark (P-F1) — v2 (FROZEN 2026-11-12)

**v2 (2026-11-12, Willa; replaces v1, which stays unchanged): packaging only.** Nothing here changes a model, a selection, a prediction, the test-phase rules or P-F1's verdict rule.
- **Why:**
  - **numpy pickle mismatch.** Minival submission 589635 (step 1) failed at EvalAI's scoring worker, without a score. The worker unpickles the container's predictions with numpy 1.x (`No module named 'numpy._core'`), and the image had numpy 2.5.4 (decision log 17d148c).
  - **Disk.** v1's pinned PyTorch CUDA base unpacks to about 20 GB, more than the free disk (decision log 0aa03e6).
  - **Visibility.** 589635 showed as public although it was pushed with `--private`.
- **Changes** (marked *(v2)* below):
  - numpy < 2 in every image;
  - the sample ridge model refit under numpy 1.x;
  - the GRU arms ship JSON/state-dict exports checked against the cached models;
  - a slim CPU base;
  - a minival resubmission allowed after a packaging-only failure, with every attempt reported;
  - visibility checked after each push.
- 589635 is minival attempt 1.

## v1 header (kept)

**v1 title:** FALCON M2: drift arms on the benchmark (P-F1) — v1 (FROZEN 2026-11-12)


- **Status:** drafted 2026-11-12 (4a79685) and frozen 2026-11-12 with Willa's decisions. At freeze no FALCON GRU had been trained, no image built and nothing submitted.
- **Willa's decisions at freeze:**
  - all six draft choices take their defaults (marked **[CHOICE n, decided]** below);
  - the local seed spread of each arm is reported on the leave-one-day-out CV (seeds 1–5, local only);
  - P-F1's "supported" needs each step to be at least 0.01 held-out R²;
  - a secondary, local version of the ordering runs on the simulated held-out days, with paired bootstrap CIs per step;
  - no extra test submission exists, by design;
  - P-F1 goes into the README as a dated amendment.
- **What exists:** the M2 data (20 DANDI 000953 files, sha256 checked 20 of 20 with `checks/verify_checksums.py --expected 20`) and the sample ridge decoder's official local minival, Held In R² 0.092 ± 0.036 (setup baseline, 33c2db7).
- **Slug:** `falcon_m2`.

## Question and prediction (written before any GRU is trained)
- **Question:** do Experiment E's three ways of handling drift order the same way on a public benchmark, scored by someone else on labels we cannot see?
- **P-F1 (prediction):** on the FALCON M2 held-out sessions, the official held-out R² orders **(a) < (b) < (c)**: static GRU < GRU with causal online normalization < GRU fine-tuned on each held-out day's calibration data. This mirrors E's order (naive < re-normalized < full recalibration; report 2026-11-11c).
- **Verdict rule (primary, test leaderboard; Willa 2026-11-12):** the steps are b − a = R²_b − R²_a and c − b = R²_c − R²_b, on the leaderboard's held-out mean R².
  - **Supported:** both steps are ≥ 0.01 held-out R².
  - **Same order, below the meaningful gap:** both steps are > 0, and at least one is < 0.01. This is reported in those words. It is not "supported".
  - **Not supported:** either step is ≤ 0.
  - **No intervals:** the test labels are hidden and each arm gets one submission, so no CI is possible. The leaderboard's across-session SD is reported next to each mean. If EvalAI returns per-session values, the number of the 6 held-out sessions in which the ordering holds is also reported (descriptive).
- **Secondary (local, not deciding):** the same ordering on the simulated held-out days, with paired bootstrap CIs per step (section "Secondary: simulated held-out days"). If its reading differs from the primary verdict, the report says so in its first paragraph.
- **Scope:** P-F1 is not one of the README's H1–H8. **[CHOICE 1, decided]** It is recorded as a dated README amendment (2026-11-12), labelled as a benchmark replication of E's arm ordering, outside frozen rule 2's literal scope.

## FALCON rules this design relies on (quoted)
- **Unsupervised test-time adaptation (arm b) is allowed:**
  - FALCON paper, Fig. 1 caption: "test-time adaptive methods can implement behavior-free, unsupervised decoder updates during evaluation."
  - Paper §5: "we allow zero-shot, few-shot, or test-time adaptation and provide generous compute for model inference."
  - README: "During reset, predict, and observe methods, your approach has access to a new timestep of neural observations."
- **Few-shot calibration per session (arm c):**
  - Paper §2.2: decoders "assume the collection of limited calibration data for every session of use."
  - Paper A.3.2: "For held-out sessions, the first 10% of each session is released as the calibration split."
  - README: "During evaluation, data file names are hashed into unique tags." and "Submissions that intend to condition decoding on the data file from which the data comes should make use of these tags."
- **Per-day packaging (arm c): no written rule.** The docs do not say how per-session models must be packaged. They also don't say whether training inside the container at evaluation time is allowed. This spec follows the repo's own examples (commit 770c9b9, falcon-challenge 1.0.2):
  - `decoder_demos/ndt2_sample.Dockerfile` copies per-session checkpoints into the image (`ADD ./local_data/m2_single_oracle_rnn_*.ckpt data/`) and lists them in `ENV ALL_PATHS`.
  - `decoder_demos/sklearn_decoder.py` `reset()` maps each file to `hash_dataset(file.stem)` and selects the model and normalization statistics stored under that tag.
  - **So:** arm (c) is fine-tuned offline, before the build, on the released held-out calibration files. All per-day weights are baked into one image, and `reset()` picks the right one by tag. Nothing is trained inside the container.
- **Not stated anywhere read:** a submission-count limit, an architecture restriction, a definition of latency, and the requirement for an amd64 image. Each is handled conservatively below. The EvalAI challenge pages could not be read (they render client-side).

## Data (DANDI 000953, as on disk at `~/falcon-challenge/data/m2/`)
- **Format:** 96 channels of threshold crossings, 20 ms bins; output is 2 finger velocities. The metric is variance-weighted R² over the 2 outputs, computed per session; held-in and held-out are reported separately ("Mean and standard deviation are computed separately for held-in and held-out splits").
- **Held-in calibration (training), 7 files on 4 days:** tags Run1_20201019, Run2_20201019, Run1_20201020, Run2_20201020, Run1_20201027, Run2_20201027, Run1_20201028.
- **Minival, 7 files:** the same 7 held-in tags (held-in, roughly 120 bins each, 1,011 evaluated bins in all).
- **Held-out calibration, 6 files on 4 days:** Run1_20201030, Run2_20201030, Run1_20201118, Run1_20201119, Run1_20201124, Run2_20201124. These are 2, 21, 22 and 27 days after the last held-in day (10-28).
- **Held-out test data:** hidden; only the remote evaluator sees it.
- **Pre-check before training:** `checks/verify_checksums.py <M2 manifest> <data root> --expected 20` must print "checked 20 of 20". A tag check must also print 7 held-in, 6 held-out and 7 minival tags, with the expected count asserted (standing rule 2026-11-12).

## Shared decoder: the GRU
- **Code:** `decoders/rnn.py`'s `GRUDecoder`, imported unchanged (no change to decoder code that cached models depend on). FALCON-specific code (data loading, the `BCIDecoder` wrapper, the warm-start fine-tune) lives in new files: `experiments/falcon_m2.py` and `falcon/decode_m2.py`.
- **Input:**
  - the 96 channels, causally Gaussian-smoothed (SD 2.5 bins, E's value);
  - then z-scored per channel. The statistics depend on the arm (below).
  - A channel with SD 0 in the statistics' source gets z-score 0.
- **Training data:** all 7 held-in calibration files. Defaults otherwise as in `decoders/rnn.py`: 100-bin chunks, burn-in 10, early stopping on a validation block.
- **Validation block** *(proposed)*: the last 15% of bins of each training file, in time order.
- **Inference:** batch size 1, one bin at a time, hidden state carried forward within a file and reset to zero at each `reset()` (file start). **[CHOICE 2, decided]** `on_done()` (trial end) does not reset the state, because training chunks span trial boundaries. The alternative resets it at every trial end.

## The three arms
| Arm | Weights | Normalization statistics | Uses held-out data | E counterpart |
|---|---|---|---|---|
| **(a) static** | the held-in GRU | the held-in calibration files, pooled | none | naive |
| **(b) online normalization** | the same held-in GRU, the same file | causal running per-channel mean and SD of the evaluation file's own neural data, seeded with arm (a)'s statistics | neural data only, causally, during evaluation | re-normalized |
| **(c) per-day fine-tune** | the held-in GRU, fine-tuned per held-out day on that day's calibration files | that day's calibration files | the day's released calibration data (neural and behaviour), offline | full recalibration (few-shot) |

### Arm (b): causal online normalization
- **Per evaluation file:** at `reset()`, the running statistics start from arm (a)'s held-in mean and variance, weighted as n0 pseudo-bins.
- **Each new bin:** `predict()` first updates the running count, mean and variance (Welford, no forgetting) with that bin's smoothed counts. It then z-scores the bin with the updated statistics. So bin t uses only bins ≤ t of the same file.
- **Held-in files** (minival, and the held-in part of the test phase) are normalized the same way.
- **n0 = 250 bins (5 s), fixed in advance, not selected.**
  - Why fixed: held-in data cannot tell us the right adaptation rate for drift, and choosing it on held-out data is not allowed.
  - Held-in CV and minival report arm (b) at n0 = 250 only, as a check that online normalization does not hurt without drift.
  - **[CHOICE 3, decided]** n0 is fixed. The rejected alternative was a pre-stated grid {50, 250, 1,250} chosen by held-in CV, which would favour the largest n0 (no adaptation) for reasons unrelated to drift.
- **SD floor:** SD below 1e-3 counts as 0 (z-score 0).

### Arm (c): per-day few-shot fine-tuning
- **Unit of fine-tuning:** a held-out day. Both runs' calibration files are pooled where a day has two (10-30 and 11-24). That gives 4 day models, and 6 tags map to them. **[CHOICE 4, decided]** One model per day, as Willa's wording ("each held-out day"). The rejected alternative was one model per tag (6 models).
- **Fine-tuning setup:**
  - Warm start from arm (a)'s weights (a warm-start subclass in `experiments/`, as E planned for its fine-tuning add-on), using the same loss.
  - The day's calibration bins are split by time: the first 80% for training and the last 20% for early stopping.
  - The normalization statistics come from the day's calibration files.
- **Fine-tuning grid**, chosen once by held-in CV (below), then applied unchanged to every held-out day:
  - lr {1e-4, 3e-4, 1e-3};
  - max epochs 30, patience 5;
  - all layers trained.
- **Packaging:**
  - The 4 day checkpoints and their statistics are `ADD`ed to the image, with a JSON map from tag to day model (6 entries).
  - At build time, a check asserts exactly 6 tags and 4 models.
  - At run time, `reset()` raises an error on any tag not in the map and not among the 7 held-in tags. It never silently falls back.
  - Held-in tags use arm (a)'s model and statistics.

## Model selection (held-in CV and minival only)
- **Folds:** leave one held-in day out (4 folds: 10-19, 10-20, 10-27, 10-28). Train on the other days' calibration files and score on the left-out day's files. The score is FALCON's variance-weighted R², averaged over the 4 folds.
- **GRU grid (arms a and b share it):**
  - hidden {128, 256, 512} (E's grid);
  - the other settings at `decoders/rnn.py` defaults (1 layer, dropout 0.2, lr 2e-3, weight decay 1e-4, batch 32, max 60 epochs, patience 8).
  - Selection seed 0 (frozen rule 9: never reported).
  - **Selection rule:** the hidden size with the best mean CV R². A tie within 0.01 goes to the smaller size. A best value at the grid edge extends the grid once (frozen rule 10: 1,024 above, 64 below), stopping when the next step gains < 0.01.
- **Arm (c)'s fine-tune lr:** chosen in the same 4 folds as a simulated held-out day.
  - The fold's base GRU (trained on the other 3 days) is fine-tuned on the first 10% of bins of the left-out day's files, the same fraction FALCON releases.
  - It is scored on the remaining 90%.
  - Selection seed 0, with the same tie rule.
- **Minival** is not used to choose among settings. It confirms the chosen ones:
  - Each arm's final model (seed 1) is scored with the official local minival (`Evaluator(... phase='minival')`).
  - Seeds 1–5 are reported to show seed spread.
  - **Stop rule:** if an arm's local minival held-in R² is below the sample ridge's 0.092, stop and report to Willa before any test submission.
- **Seeds:** final models are trained at seeds 1–5 on all 7 held-in files. **Seed 1 is the one submitted.** Seeds 2–5 are reported on minival only. **[CHOICE 5, decided]** Seed 1 alone: simpler, and it matches a single deployed decoder. The rejected alternative was a 5-seed average as each arm's model.
- **Seed spread on CV (Willa 2026-11-12; local only, descriptive):**
  - Each arm is also run at seeds 1–5 in the 4 leave-one-day-out folds, at the selected settings:
    - (a) the fold's base GRU at seed s;
    - (b) the same model with online normalization;
    - (c) that model fine-tuned at seed s.
  - Reported per arm: the mean over seeds of the fold-mean R², with the seed SD and range.
  - These runs choose nothing. They are the models the secondary analysis below uses.

## Secondary: simulated held-out days (local, not deciding; Willa 2026-11-12)
- **Design:** each of the 4 leave-one-day-out folds treats its left-out held-in day as a held-out day.
  - The first 10% of bins of each of that day's files is the adaptation part. The remaining 90% is the evaluation part.
  - The base GRU is trained on the other 3 days (seeds 1–5, settings as selected).
- **Arms, as on test:**
  - **(a):** the base GRU with the training days' statistics, scored on the evaluation part.
  - **(b):** the same model with causal online normalization over the evaluation part only. Its running statistics are seeded at the start of the evaluation part with the training days' statistics (n0 = 250). It does not read the adaptation part, just as on test it never reads calibration files.
  - **(c):** the base GRU fine-tuned on the adaptation part (selected lr; the adaptation part's first 80% for training and last 20% for early stopping), with the adaptation part's statistics, scored on the evaluation part.
- **Score:** FALCON's variance-weighted R² over the evaluation parts of all 4 days. Bins are pooled within each day, and the day R²s are averaged with equal weight. Deep seeds are averaged within each resample.
- **Paired bootstrap per step (b − a and c − b):**
  - 2,000 resamples. Within each day, contiguous 50-bin blocks (1 s) of the evaluation part are resampled with replacement.
  - The same drawn blocks score all three arms, so each step is paired.
  - The 4 days are fixed, not resampled (too few).
  - The CI is the 2.5th to 97.5th percentile of the step. Bootstrap seed 0.
- **Reading, reported in these words, never a verdict:**
  - "same order, both steps ≥ 0.01 with CI lower bounds > 0";
  - "same order, below the meaningful gap or CI includes 0";
  - "different order".
- **Rule 13:** the without-duplicates line (below) is given for this analysis too.
- **Limit:** each simulated day lies 1 to 9 days from its training days, inside the training period. This is less drift than the test's 2 to 27 days past it, so the secondary analysis tests the method, not the test-time drift.

## Submissions (pre-stated order; every one reported)
1. **Minival, one trivial submission that produces a score** *(v2)*: the repo's sample ridge decoder, refit with the repo's own command under numpy 1.x.
   - Its native local minival must equal v1's 0.092 ± 0.036 to 3 decimals (v1's model: `local_data/sklearn_FalconTask.m2.pkl`, sha256 9e77c328e844, latency 0.079), or the difference is reported before any submission.
   - **Packaging-only failures** *(v2)*: a minival submission that fails before producing a score may be resubmitted after a fix that changes no model or setting. Every attempt is reported; 589635 is attempt 1. Minival is held-in data, so a resubmission adapts nothing to the test set.
   - **Pass:** remote Held In R² equals local to the 3 decimals printed.
   - **Fail:** any difference. Stop; no test submission until it is explained.
2. **Test, arm (a)**, one submission.
3. **Test, arm (b)**, one submission.
4. **Test, arm (c)**, one submission.

- **No other submissions:** none of any arm to minival or test, no resubmission after a failure that produced a score, and no submissions of other variants.
- **No stretch or extra test submission exists, by design.** Any entry made after (a)–(c) are scored would be chosen knowing their test results, so it would be adaptive to the test set. That includes a tuned arm, an ensemble, a without-duplicates variant or a "best of" entry. Later ideas are scored locally only, labelled post hoc, and never on the test phase under this spec.
- **Rejected submissions:** if a test submission errors before producing a score (build, runtime or time limit), it may be resubmitted once after a fix that changes no model or setting. The failure is reported.
- **Visibility:** all submissions are private unless Willa decides otherwise. *(v2)* After each push, the submission's `is_public` is read back. If it is public, it is set private before the next submission, and the check is reported.
- **Reported for every submission:**
  - the image digest, git commit and model sha256s;
  - held-in and held-out R² mean and SD;
  - normalized latency;
  - the EvalAI submission id.

## Build and run
- **Platform:** the Mac is arm64 and EvalAI runs on g4dn.4xlarge (x86_64, T4 GPU), so every image is built for amd64:
  `docker buildx build --platform linux/amd64 -f falcon/Dockerfile.m2 --build-arg ARM=<a|b|c> -t falcon-m2-<arm>:<commit> .`
- **Base** *(v2)*: a pinned slim Python base with CPU torch. It replaces v1's pinned `pytorch/pytorch` CUDA tag, which does not fit the disk.
  - The decoders run at batch size 1; local normalized latency is 0.003 on CPU. EvalAI's T4 goes unused, and latency is still reported from EvalAI's run.
  - Python packages are pinned by version, including `falcon_challenge==1.0.2`.
- **numpy < 2 in every image** *(v2)*:
  - The containers run numpy 1.26.4. The other packages are pinned to versions that support it, resolved and recorded when the image is built.
  - Nothing pickled under numpy 2 enters an image. EvalAI's scoring worker unpickles the predictions with numpy 1.x (589635).
- **Model exports** *(v2)*: each GRU arm ships its cached models as exports, not pickles: the network's state_dict (torch tensors) and the z-score statistics as JSON, written by `falcon/export_m2.py` from committed code.
  - **Gate before any build:** for every arm, the exported decoder's local minival predictions equal the cached model's to within 1e-6.
  - The image's decoder loads only the exports.
- **One Dockerfile, three arms:** the arm is chosen by build argument, so (a) and (b) ship the same weights file. The image's sha256 list is checked at build time with `verify_checksums.py --expected N`.
- **Local check of each image before its test submission:**
  - Run the `test_docker_local.sh` flow (EVALUATION_LOC=local, minival).
  - Under amd64 emulation without a GPU this is slow and CPU-only. It checks behaviour, not latency.
  - **Pass:** the held-in R² matches the native local minival to 3 decimals.
- **Push:** with the EvalAI CLI to the phase named on the challenge page at submission time.
- **Limits:** 6 h per submission. Arm (c) at batch size 1 is expected to be well within it (not measured).

## Latency
- **Official measure:** FALCON's "Normalized Latency", from `evaluator.py`: `np.sum(all_compute_times) / np.sum(all_neural_times)`. That is decoder compute time over the neural data's real time.
  - In the test phase it is computed on the held-out files only.
  - Values below 1 are faster than real time.
- **Reported:** the official value per test submission, and the local value per arm (native, from local minival; hardware stated).
- **Not part of P-F1.** The docs give no latency threshold.

## Rule 13 (without duplicates)
- **Units:** M2 gives threshold crossings per electrode, not sorted units. So the duplicates of rule 13 (one neuron sorted twice) cannot arise as such, but crosstalk between electrodes can.
- **Proposed check:** run `checks/unit_synchrony.py`'s method on the 96 channels of the held-in calibration files before training, and report the pairs.
- **If pairs are found:**
  - Drop one channel per cluster (item 15's rule) and repeat held-in CV and minival for arms (a) and (b). This is the without-duplicates line next to each local headline.
  - It cannot be repeated on test without breaking one submission per arm. **[CHOICE 6, decided]** No extra test submission; the test headline carries the line "without duplicates: not scored on test (one submission per arm); held-in CV and minival lines given".
- **If no pairs are found,** the line says "no duplicate channel pairs (check name, thresholds)".

## Known issue in the scorer
- At `falcon_challenge/evaluator.py:273` (1.0.2), the line that should raise "Missing predictions for …" itself indexes `HELDIN_OR_OUT_MAP[datasplit]` and raises `KeyError: 'm2'`.
- **It only masks the error message.** It fires only when predictions are missing, which is a failed run anyway, and it does not change any score when all files are predicted.
- Upstream: not fixed in 1.0.2 (latest release, 2025-11-14). PR #35, which fixes it, is open and bundles unrelated code. We do not patch the scorer.
- **Guard:** before scoring, our wrapper asserts that it predicted every file the phase lists (7 for minival). It fails with the real message if not.

## Outputs
- **Results files:**
  - `results/falcon_m2_selection.json`: the CV grids and choices;
  - `results/falcon_m2_local.csv`: per arm × seed × fold or minival file, with R² and local latency;
  - `results/falcon_m2_submissions.csv`: one row per submission, all reported, in order.
- **Models:**
  - stored in the project cache with `"experiment": "falcon_m2"` in the input spec;
  - a cache gate `tests/test_falcon_m2_cache.py` runs before any number is read;
  - the full suite runs after training (manifest rule 12).
- **Process:** the usual one. Commit the code first, run on a clean tree, then commit the outputs. No repo writes during runs.

## Cost (rough, not measured)
- **Training:**
  - selection: 3 sizes × 4 folds = 12 GRUs, plus edge extensions;
  - fine-tune selection: 3 lr × 4 folds = 12 short fine-tunes;
  - finals: 5 seeds;
  - arm (c): 4 day fine-tunes (seed 1);
  - CV seed spread and the secondary analysis: 5 seeds × 4 folds = 20 base GRUs and 20 fine-tunes.
  - Data are small (7 files), so likely 2–4 h on this machine.
- **Builds:** 3 amd64 images of a few GB each. Free space is about 18 GiB.
- **Submissions:** 4 (1 minival, 3 test).

## Known limits, stated in advance
- **One number per arm:** no CI, and the 6 held-out sessions sit on only 4 days, 2 to 27 days after training. The drift span is far shorter than E's late group (462–508 days), so (b)'s and (c)'s gains may be small and the ordering fragile.
- **Arm (c) is supervised and offline:** it uses held-out calibration data that FALCON releases for this purpose. Arm (b) uses no labels. The comparison mixes how much data each arm uses with how it uses it, as in E.
- **Hyperparameters can't adapt to drift by design:** they are selected on held-in data only. So arm (b)'s n0 is a fixed guess, and arm (c)'s lr comes from simulated within-held-in days.
- **The rules are thin:** the packaging, latency and amd64 requirements come from the repo's examples, not written rules. If the EvalAI page states otherwise at submission time, Willa decides before submitting.
- **Behaviour:** M2's finger task may differ across held-out days. Behaviour is not measured here, unlike E.

## Citations (CC BY 4.0 data; credit required)
- **Benchmark:** Karpowicz BM, Ye J, Fan C, Tostado-Marcos P, Rizzoglio F, Washington C, Scodeler T, de Lucena D, Nason-Tomaszewski SR, Mender MJ, Ma X, Arneodo EM, Hochberg LR, Chestek CA, Henderson JM, Gentner TQ, Gilja V, Miller LE, Rouse AG, Gaunt RA, Collinger JL, Pandarinath C. "Few-shot Algorithms for Consistent Neural Decoding (FALCON) Benchmark." bioRxiv (v2), doi:10.1101/2024.09.15.613126. *(Check before the report whether a peer-reviewed version should be cited instead.)*
- **Dataset:** Samuel R Nason-Tomaszewski; Matthew J. Mender; Cynthia Chestek (2024) FALCON Benchmark M2: primary motor cortex recordings in primate during finger movement (Version draft) [Data set]. DANDI archive. https://dandiarchive.org/dandiset/000953/draft. License CC-BY-4.0 (`dandiset.yaml`). The data are "distributed under a Creative Commons Attribution 4.0 International license."
- **Code:** falcon-challenge (github.com/snel-repo/falcon-challenge), MIT License (`LICENSE`: "Copyright (c) 2022 Neural Latents"), version 1.0.2, commit 770c9b9.
