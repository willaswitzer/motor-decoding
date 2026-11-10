# Overnight report, 2026-11-10: retraining on surviving units

Spec `docs/specs/channel-loss-retrain-v1.md` (frozen, sha256 e2646bfc6b0d). Code c88bb89, results 9f67c21. Monkey M, day 0, Experiment A test block (28 trials).

## Verdicts and limits first
- **No verdict.** This is descriptive. No hypothesis covers retraining; H1 and H2 are not re-decided.
- **Limits:**
  - Offline, one session, and sorted units silenced (not electrodes failing; item 16 is next). Random loss only.
  - Retraining assumes the dead set is known and a full same-session training set exists on the survivors. So it is an upper bound for a fixed decoder, not what a recalibration with little data would reach.
  - Deep settings were not re-selected, so the deep upper bound may be understated. Linear settings were re-selected per loss fraction.
  - The 10/25/75/90% levels use 3 draws × seeds 1–3, so their 2·SE are wide (up to 0.18 at 90%).
  - No Transformer rule-13 line (your choice 3).
  - The trial CIs are conditional on the trained models. Their coverage gate is the existing 28-trial one (`checks/bootstrap_coverage.json`, 0.946). It was cited, not rerun, as for monkey M's H1 CIs.
- **Gates, all passed, in this order before any number was read:**
  - 222 models trained, then the rule-12 full suite: 189 passed.
  - Cache gates (`test_channel_loss_retrain_cache.py` both ways, plus `test_cache_wiring.py`): 5 passed, none skipped.
  - Scoring: every silenced and dropout condition reproduced `results/channel_loss_random_draws.csv` within 5e-5.

## Results at 50% loss (H1's level)
Kept fraction = R² ÷ the same decoder's original all-unit clean R², seed-matched. Every condition uses this one scale.

| Decoder | Silenced, zeroed | Silenced, imputed | Dropout-trained, zeroed | **Retrained** |
|---|---|---|---|---|
| GRU | 0.24 | 0.51 | 0.67 | **0.86** (R² 0.667) |
| Transformer | 0.22 | 0.49 | 0.64 | **0.81** (R² 0.583) |
| Wiener | 0.48 | 0.60 | — | **0.76** (R² 0.438) |
| Kalman | 0.47 | 0.55 | — | **0.64** (R² 0.273) |

**Recovery by retraining.** Values are R², retrained minus silenced-zeroed: ± 2·SE (draws and seeds), then the 95% trial CI.

| Decoder | Retrained − zeroed | Retrained − imputed (± 2·SE) | Retrained − dropout (trial CI) |
|---|---|---|---|
| GRU | +0.480 ± 0.100, [+0.431, +0.545] | +0.268 ± 0.052 | [+0.123, +0.177] |
| Transformer | +0.420 ± 0.089, [+0.379, +0.473] | +0.226 ± 0.054 | [+0.106, +0.144] |
| Wiener | +0.162 ± 0.035, [+0.126, +0.203] | +0.089 ± 0.014 | — |
| Kalman | +0.071 ± 0.015, [+0.042, +0.102] | +0.039 ± 0.008 | — |

**Rule 13 (without the 8 duplicate PMd units; 92-unit pool, 10 new draws).**

| Decoder | Kept fraction: retrained / dropout / zeroed | Retrained − zeroed | Retrained − dropout | Gap closed by dropout |
|---|---|---|---|---|
| GRU | 0.86 / 0.72 / 0.25 | +0.467 ± 0.061, [+0.430, +0.512] | [+0.103, +0.129] | 0.75 |
| Wiener | — | +0.141 ± 0.031, [+0.115, +0.172] | — | — |
| Kalman | — | +0.066 ± 0.018, [+0.047, +0.087] | — | — |

Same picture as with all units.

**Share of the gap closed by channel-dropout training:**

| Decoder | 25% | 50% | 75% | 90% |
|---|---|---|---|---|
| GRU | 0.87 | 0.69 | 0.54 | 0.40 |
| Transformer | 0.89 | 0.70 | 0.44 | 0.31 |

At 10% the share is not reported for the GRU (the denominator is within its 2·SE). The Transformer's is 0.75.

## What the results show (descriptive)
1. **Retraining recovers most of the loss for every decoder, the deep ones most.**
   - At 50% loss the retrained GRU keeps 0.86 of its clean R², against 0.24 left in place with zeros.
   - Dropout training gets about 70% of the way there (rule 13: 75%).
   - Retrained is still above dropout-trained at the trial level for both deep decoders: GRU [+0.12, +0.18], Transformer [+0.11, +0.14].
2. **The share of the gap closed by dropout falls as loss grows.** GRU: 0.87 at 25% → 0.40 at 90%. Losses above 50% are beyond the dropout training range (per-chunk rate up to 0.5). That is an observation, not something the spec tested.
3. **When retraining is allowed, the fragility order reverses.** Silenced, the deep decoders keep less than the linear ones (H1). Retrained, they keep more: GRU 0.86 > Transformer 0.81 > Wiener 0.76 > Kalman 0.64 at 50%. On R², the retrained GRU at 50% loss (0.667) is above the clean all-unit Wiener (0.578). Post hoc observation, no verdict.
4. **At low loss, retraining barely separates from silencing.** At 10%, GRU retrained − zeroed is +0.104 ± 0.113 (3 draws × 3 seeds). Retrained − imputed (+0.045 ± 0.036) does separate.
5. **Linear re-selection was nearly constant across fractions.**
   - Wiener: 40 lags, α 1e5 at every fraction. Rule 10 tried 50 lags and did not keep it (gain < 0.01).
   - Kalman: lag 2, q_scale 0.1, with r_shrink 0.5 at 10–25% and 0 at 50–90%. Rule 10 tried r_shrink 0.75 and did not keep it. Rule 13 at 50% selected lag 0.
   - Details: `results/channel_loss_retrain_selection.json`.

## Whole-array loss: item 13's per-area models (descriptive reference, not the same quantity)
**Corrected 2026-11-10 (Willa).** The first version of this section set item 13's all-bin rows next to this run, but divided by denominators taken from this run's draw rows. `checks/retrain_vs_per_area_bins.py` (output `checks/retrain_vs_per_area_bins.json`) rescored both from cached models on matching bins. Gates: both reproductions matched exactly (item 13's committed means; this run's retrained R²). The prediction method (full session vs 500-bin warm start) changes R² by at most 0.0001.

Kept fraction = R² / the same decoder's Experiment A all-unit clean R², seed-matched, on the same bins. Entries are R² (kept fraction).

**All test bins** (this run's metric):

| Model | Units | GRU | Transformer | Wiener | Kalman |
|---|---|---|---|---|---|
| All units, clean | 100 | 0.776 | 0.724 | 0.578 | 0.429 |
| M1 alone (whole PMd array lost) | 34 | 0.753 (0.97) | 0.675 (0.93) | 0.529 (0.92) | 0.381 (0.89) |
| Random 50% lost, retrained | 50 | 0.667 (0.86) | 0.583 (0.81) | 0.438 (0.76) | 0.273 (0.64) |
| Random 75% lost, retrained | 25 | 0.475 (0.61) | 0.405 (0.57) | 0.276 (0.48) | 0.138 (0.32) |
| PMd draws (M1 lost) | 34 of 66 | 0.324 (0.42) | 0.272 (0.38) | 0.192 (0.33) | 0.048 (0.11) |

**Test bins with true speed > 10 cm/s** (item 13's primary metric):

| Model | Units | GRU | Transformer | Wiener | Kalman |
|---|---|---|---|---|---|
| All units, clean | 100 | 0.862 | 0.816 | 0.709 | 0.529 |
| M1 alone | 34 | 0.843 (0.98) | 0.774 (0.95) | 0.647 (0.91) | 0.479 (0.91) |
| Random 50% lost, retrained | 50 | 0.761 (0.88) | 0.697 (0.86) | 0.541 (0.76) | 0.350 (0.66) |
| Random 75% lost, retrained | 25 | 0.589 (0.68) | 0.530 (0.66) | 0.356 (0.50) | 0.190 (0.36) |
| PMd draws | 34 of 66 | 0.448 (0.52) | 0.399 (0.49) | 0.247 (0.35) | 0.055 (0.10) |

Same picture on either bin set: which units survive matters more than how many.
- 34 M1 units keep 0.89–0.98 of clean R², more than 50 random survivors.
- 34 PMd units keep less than 25 random survivors, for every decoder.

Caveats:
- Item 13 selected its own linear settings.
- Its PMd models use 34 of the 66 PMd units, not all of them.
- No rule-13 line: item 13 has no without-duplicates models.
- Unit counts differ between rows.

## Outputs
- `results/channel_loss_retrain_draws.csv` (1,080 rows)
- `results/channel_loss_retrain_summary.csv`
- `results/channel_loss_retrain_selection.json`
- `figures/channel_loss_retrain.png`: kept fraction against units lost, one panel per decoder, all four conditions. The figure has no rule-13 panel; the rule-13 numbers are above and in the summary CSV.

## Stopped on / needs you
- Nothing blocked. Next in the handoff is **electrode-level loss (item 16)**. It needs a spec first; I have not started it.
- If you want any of the observations above (2–3 especially) in the claims, that would be a claims v16, your call.
