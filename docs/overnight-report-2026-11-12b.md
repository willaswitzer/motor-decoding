# Overnight report 2026-11-12 (b): FALCON M2 local stages (spec falcon-m2-v1)

Spec `docs/specs/falcon-m2-v1.md` (frozen, sha256 204f36f59e6a). Code 726ed52; outputs db2aae5 (rule 13), 7897ee7 (check), d234cd5 (select), 71e1dff (ftselect), 6e2db8d (cv), ae0777a (final). No Docker build and no submission were made.

## Verdict and limits first
- **P-F1: not tested yet.** Its verdict comes only from the three test-phase submissions (a, b, c), which have not been made.
- **Secondary (local, not deciding): "same order, both steps ≥ 0.01 with CI lower bounds > 0".** These are the simulated held-out days (leave one held-in day out; the first 10% of each file adapts and the rest is scored; seeds 1–5; paired 50-bin block bootstrap, 2,000 resamples, days fixed).

  | | (a) static | (b) online norm | (c) fine-tune | b − a [95% CI] | c − b [95% CI] |
  |---|---|---|---|---|---|
  | All 96 channels | 0.101 | 0.305 | 0.345 | +0.204 [0.188, 0.219] | +0.041 [0.030, 0.051] |
  | Without duplicates (94 ch) | 0.099 | 0.311 | 0.357 | +0.213 [0.196, 0.229] | +0.045 [0.035, 0.056] |

- **Limits:**
  - The simulated days are 1 to 9 days from their training days. The test's held-out days are 2 to 27 days past training, so this tests the method, not the test-time drift.
  - The 4 days are fixed in the bootstrap, so the intervals cover variation within a day only.
  - The c − b step is small next to b − a.
- **Minival stop rule (spec): passed.** Every arm and seed is above the sample ridge's 0.092, so nothing blocks the test submissions.
- **Minival is tiny:** 1,011 bins over 4 held-in days, so its spread across days is large (SD up to 0.32).

## Choices made (held-in data only)
- **Hidden size: 128.** Mean CV R² at seed 0, from leaving one day out:
  - 128: 0.157
  - 256: 0.140
  - 512: 0.140
  - 64: 0.061 (128 sat at the bottom edge, so rule 10 tried one step down; it gained nothing)
- **Arm (c) learning rate: 3e-4.** Mean simulated-day R²:
  - 1e-4: 0.348
  - 3e-4: 0.352
  - 1e-3: 0.358
  - 3e-4 is within 0.01 of the best, so the tie rule picks it as the smaller value. It is not at a grid edge.
- **Rule 13:** 8,743 channel pairs were checked across the 7 held-in files. Two duplicate pairs were found (4–24 and 31–76), and channels 24 and 31 were dropped for the without-duplicates variant (`checks/unit_synchrony_falcon_m2.json`).

## Seed spread on the leave-one-day-out CV (seeds 1–5, local only)
Each seed's mean over the 4 days, then the mean, SD and range over seeds:

| Arm | All channels | Without duplicates |
|---|---|---|
| (a) | 0.101, SD 0.031 [0.062, 0.146] | 0.099, SD 0.035 [0.046, 0.137] |
| (b) | 0.305, SD 0.014 [0.284, 0.322] | 0.311, SD 0.011 [0.295, 0.322] |
| (c) | 0.345, SD 0.017 [0.320, 0.362] | 0.357, SD 0.011 [0.346, 0.373] |

## Official local minival (FalconEvaluator, held-in, 7 files, 1,011 bins)
| Arm | Seed 1, the one submitted (mean ± SD over days) | Seeds 1–5: mean [range] | Without duplicates, seed 1 | Without duplicates, seeds 1–5 |
|---|---|---|---|---|
| (a) | 0.458 ± 0.292 | 0.554 [0.458, 0.653] | 0.341 ± 0.317 | 0.462 [0.341, 0.604] |
| (b) | 0.452 ± 0.192 | 0.511 [0.444, 0.609] | 0.392 ± 0.162 | 0.472 [0.392, 0.583] |
| (c) | 0.458 ± 0.292 (equals (a) by design: held-in tags use (a)'s model) | — | — | — |

- **Latency:** normalized latency is 0.003 for every arm, native on this Mac with CPU torch. The test phase will measure it on EvalAI's hardware.
- **Check:** for every run, the evaluator's R² equals the offline prediction of the same files to within 8e-8. This confirms the streaming decoder.
- **Within-day versus across days:** minival is within-day, which is why (a) scores much higher there (0.55) than on the left-out days (0.10). (b) is slightly below (a) within-day. Online normalization costs a little where there's no drift.

## Gates
- **Cache gate** (`tests/test_falcon_m2_cache.py`): 3 passed after each stage, before any number was read. It rebuilds every request independently and loads every model.
- **Rule-12 full suite** after each stage that added models: 358 of 358 each time, with no failing tests. Logs:
  - select: `scratch/suite-logs/suite-20261112-184649.log`
  - ftselect: `suite-20261112-185623.log`
  - cv: `suite-20261112-192107.log`
  - final: `suite-20261112-193440.log`
- **Models:** 122 FALCON M2 models, in 9 `models/falcon_m2-*` folders.

## Process notes
- **Operational readings:** the choices I made unattended are logged in the decision log (2026-11-12, "FALCON M2 training: operational readings").
  - Selection at seed 0 only (frozen rule 9).
  - Rule 10 also applied to the learning-rate grid.
  - Training restricted to eval-mask bins.
  - The fine-tune z-scores inputs and targets with the day's statistics.
  - Rule 13 drops the union of the duplicate pairs found in any file.
- **FALCON's session = a day.** The evaluator pools a day's runs before computing R², so the held-out phase scores 4 sessions, not 6. The spec's CV pools the same way.
- **Timing:** the run started 18:11 and finished 19:35. Willa's mid-run message removed the 8:30 deadline. Nothing is running now.

## Before the test submissions (Willa decides)
- **Disk:** the spec pins a PyTorch CUDA base image for the arm images. That base unpacks to about 20 GB, and 13 GiB are free. The minival image used a slim CPU base (decision log, 0aa03e6).
- **Minival submission 589635:** its remote score has not been checked yet. It must equal the native local 0.092 to 3 decimals before any test submission (spec, step 1).
