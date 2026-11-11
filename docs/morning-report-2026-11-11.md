# Morning report, 2026-11-11

Two descriptive runs, done in order with no overlap and no repo writes during either. Both specs were frozen before running.

## 1. Impulse-response test: NOT SUPPORTED
Full report: `docs/overnight-report-2026-11-10f.md`.

- **Limits first:**
  - Offline; one session; monkey M; GRUs only. A one-bin +1 z pulse on the smoothed input is a probe, not a physiological event.
  - τ10 depends on the 10% threshold. Seeds are paired across models by seed number only. F2 values exist only for the plain, dropout 0.5 and untrained GRUs.
  - The tail analysis is post hoc.
- **Reading (all units, deciding): the prediction is not supported.**
  - Prediction: channel-dropout GRUs integrate input longer, more so at higher rates.
  - Measured: every trained GRU's output response to a one-bin pulse decays to 10% of its peak in 22–32 bins (about 0.5 s), at every dropout rate.
  - Part A fails at every rate.
  - Part B's slope is slightly negative: −3.0 bins per unit rate, trial CI [−5.0, −0.7].
  - No model was censored.
- **Rule 13: partly supported.** Only rate 0.25 passes Part A (+2.8 bins).
- **Also found (descriptive):**
  - The hidden state's own decay does lengthen with dropout: 11–12 bins plain, 14–17 dropout, 17–19 corruption-augmented.
  - A slow component survives longer in the dropout models (post hoc): 0.6–1.1% of the peak at 100 bins, against 0.15% for plain. It is about 1% of the response.
  - F2's slow eigenvalues and the one-step Jacobians along the trajectories (spectral radius 0.98–1.00) overpredict the decay 2–300× for every trained GRU. They match for the untrained GRU.
  - A 0.1 z pulse gives identical decay times, so the response is linear and nonlinearity does not explain the gap.
  - Likely reason (post hoc, untested): the slow mode is barely excited, and the Jacobian changes from bin to bin with the input.
- **Implication:** longer integration of input is an unlikely explanation for channel dropout's robustness to unit loss.
- **Gates:**
  - Known-answer tests with mutants passed.
  - Cache gates (16) passed before the run.
  - All 70 models reproduced their own predictions (state within 1e-5, output within 1e-4 cm/s).
  - Full suite: 232 passed (`scratch/suite-logs/suite-20261110-192550.log`, no failures).
  - The run was stopped once at Willa's request (no outputs written; partial log deleted unread) and rerun from a clean start.

## 2. Retraining replication on monkeys C and T: REPLICATES IN 2 OF 2
Spec `docs/specs/replication-retrain-v1.md` (frozen, sha256 bd93dae1697d). Code 7cfd2a2, results 9165d7b.

- **Limits first:**
  - One session per monkey, 24 test trials each (the coverage gate at 24 trials is 0.936).
  - Monkey C is M1 only: 68 units, 59 without duplicates. Monkey T is mostly PMd: 4 M1 and 53 PMd units, 53 without duplicates.
  - Offline; sorted units; cursor velocity; 50% random unit loss only.
  - Retraining assumes a known lost set and a full same-session training set (an upper bound). Deep sizes are item 15's, not re-selected on the survivors.
  - Seeds 1–3, 10 draws.
  - No Transformer rule-13 line. No coverage gate for resampling 10 draws; seeds are averaged.
- **Criterion (fixed before any result).** A monkey replicates if, for both GRU and Transformer:
  - retrained − channel dropout > 0, and
  - channel dropout − zeroed > 0,
  - each in R², paired by seed and draw, with its joint trial × draw 95% interval above 0.
- **Reading: replicates in 2 of 2** (C and T). The rule-13 GRU line holds in both monkeys too.

**Paired differences** (R², joint interval):

| Monkey | Decoder | Retrained − dropout | Dropout − zeroed | Gap closed by dropout |
|---|---|---|---|---|
| C (M1) | GRU | +0.161 [+0.114, +0.219] | +0.275 [+0.202, +0.355] | 0.63 [0.53, 0.73] |
| C (M1) | Transformer | +0.109 [+0.061, +0.163] | +0.278 [+0.204, +0.369] | 0.72 [0.61, 0.84] |
| C, rule 13 (59 units) | GRU | +0.151 [+0.104, +0.206] | +0.210 [+0.129, +0.316] | 0.58 [0.46, 0.69] |
| T (mostly PMd) | GRU | +0.094 [+0.027, +0.168] | +0.428 [+0.330, +0.563] | 0.82 [0.70, 0.94] |
| T (mostly PMd) | Transformer | +0.112 [+0.055, +0.173] | +0.349 [+0.251, +0.460] | 0.76 [0.64, 0.88] |
| T, rule 13 (53 units) | GRU | +0.155 [+0.096, +0.215] | +0.326 [+0.269, +0.392] | 0.68 [0.58, 0.79] |
| M, POST HOC recompute (seeds 1–3) | GRU | +0.138 [+0.095, +0.196] | +0.341 [+0.220, +0.491] | 0.71 [0.55, 0.82] |
| M, POST HOC recompute (seeds 1–3) | Transformer | +0.123 [+0.086, +0.169] | +0.317 [+0.247, +0.407] | 0.72 [0.62, 0.81] |
| M, POST HOC, rule 13 | GRU | +0.124 [+0.099, +0.153] | +0.330 [+0.254, +0.412] | 0.73 [0.65, 0.79] |

**Gap closed (descriptive).** The share of the zeroed→retrained gap closed by channel dropout is 0.58–0.82 across C and T. Monkey M, recomputed the same way, sits inside that range at 0.71–0.73. The intervals overlap across all three monkeys.

**Kept fraction** (R² ÷ own all-unit clean R², 50% loss):

| Monkey | Decoder | Zeroed | Imputed | Channel dropout | Retrained |
|---|---|---|---|---|---|
| C | GRU | 0.21 | 0.57 | 0.64 | 0.88 |
| C | Transformer | 0.18 | 0.56 | 0.65 | 0.83 |
| C | Wiener | −0.08 | 0.62 | — | 0.80 |
| C | Kalman | 0.37 | 0.64 | — | 0.75 |
| T | GRU | 0.13 | 0.39 | 0.67 | 0.86 |
| T | Transformer | 0.11 | 0.49 | 0.60 | 0.78 |
| T | Wiener | 0.15 | 0.59 | — | 0.74 |
| T | Kalman | 0.48 | 0.55 | — | 0.66 |

**Other observations (descriptive):**
- **Fragility order under retraining:** GRU > Transformer > Wiener > Kalman in both monkeys, as on monkey M.
- **Retrained − imputed** is above 0 for every deep decoder: C +0.16 to +0.20, T +0.20 to +0.34.
- **Linear retrained − zeroed:**
  - C: Wiener +0.43, Kalman +0.14.
  - T: Wiener +0.27, Kalman +0.06.
  - C's Wiener collapses when zeroed (kept −0.08).
- **Linear re-selection** (per fraction, rule 10):
  - C: Wiener 40 lags, α 1e4.
  - T: Wiener 60 lags, α 1e4 (rule 10 extended the lag grid).
  - Kalman in both: lag 0, q 0.1, r_shrink 0.

**Gates:**
- The script's 180 requests equaled the cache gate's independent rebuild before training.
- 180 models trained, then the rule-12 suite: 235 passed (`scratch/suite-logs/suite-20261110-212910.log`).
- Cache gates: 18 passed, none skipped.
- Scoring: 310 references reproduced:
  - item 15's committed H1 kept-fraction differences and clean R², both monkeys and both unit pools;
  - monkey M's committed retrain-run rows.
- Full suite on the results commit: 235 passed (`scratch/suite-logs/suite-20261110-215603.log`, no failures).

**Outputs:**
- `results/replication_retrain_draws.csv`
- `results/replication_retrain_summary.csv`
- `results/replication_retrain_selection.json`
- `figures/replication_retrain.png`

## Open for Willa
- **Claims.** Neither result is in the claims yet (v16 is frozen). Candidates for a v17:
  - the retrain result now replicates in 3 monkeys, descriptively;
  - the impulse result is a negative finding for the integration hypothesis.
- **Next in the handoff:** the phase 2→3 audit.
