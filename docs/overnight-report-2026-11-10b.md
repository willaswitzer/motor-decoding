# Report, 2026-11-10 (b): item 16, electrode-level loss

Spec `docs/specs/electrode-loss-v1.md` (frozen, sha256 4cf748b09a3f). Code f6a62c5, results ad76eb8. Monkey M, day 0, Experiment A test block (28 trials).

## Verdicts and limits first
- **No verdict.** Descriptive; H1 and H2 are not re-decided.
- **Main result: losing whole electrodes looks like losing the same number of units at random.**
  - 87 of 89 electrode − matched differences are within 2·SE (every decoder, condition and fraction, with and without duplicates).
  - The 2 exceptions clear 2·SE by less than 0.001 R²: GRU zeroed at 90%, −0.022 vs 2·SE 0.022; Wiener zeroed at 50%, +0.062 vs 0.061. That is about what chance gives over 89 comparisons.
  - The spec stated in advance that a small difference was acceptable: only 26 of 192 electrodes carry 2 or more units.
- **Do not read the 50% trial CIs as a difference.**
  - Most of them exclude 0. For example, GRU zeroed is +0.024 [+0.001, +0.049] and imputed is +0.059 [+0.042, +0.080].
  - But they hold the 10 draws fixed, so they leave out draw-to-draw variation, and that variation dominates here. Per-draw GRU zeroed differences run from −0.21 to +0.33.
  - The 2·SE, which includes draws and seeds, is the right yardstick for electrode vs unit loss. It is ±0.05 to ±0.13 at 50%.
- **Limits:**
  - Offline, one session, monkey M only.
  - An "electrode" is a recording channel in the file's table. There is no geometry or connector map, so failures spanning neighbouring electrodes or connectors are not modelled.
  - Loss is random across electrodes.
  - Retraining assumes a known dead set and a full same-session training set (an upper bound). It uses deep seeds 1–3 only, with deep settings not re-selected.
  - Rule 13 is silenced only: no retrained line, and no Transformer line.
- **Gates, all passed, in this order before any number was read:**
  - 120 models trained, then the rule-12 full suite: 198 passed.
  - Cache gates (`test_electrode_loss_cache.py` both ways, plus `test_cache_wiring.py`): 5 passed, none skipped.
  - Scoring: the units-per-electrode table matched the spec, and clean R² reproduced the retrain run for all 34 base models.

## Units lost per draw (electrode pool = all 192)

| Electrodes lost | 10% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| Units lost: mean | 10.6 | 23.0 | 49.3 | 74.0 | 89.1 |
| Units lost: range | 7–17 | 16–30 | 42–57 | 69–81 | 84–94 |
| Units lost without duplicates, mean (of 92) | 10.2 | 20.5 | 45.1 | 68.5 | 82.1 |

## Results at 50% of electrodes lost
Kept fraction, electrode loss / matched unit loss. The scale is the retrain run's: R² ÷ the same decoder's original all-unit clean R², seed-matched.

| Decoder | Zeroed | Imputed | Dropout-trained | Retrained (seeds 1–3) |
|---|---|---|---|---|
| GRU | 0.32 / 0.29 | 0.57 / 0.49 | 0.72 / 0.67 | 0.86 / 0.83 |
| Transformer | 0.27 / 0.25 | 0.57 / 0.49 | 0.67 / 0.62 | 0.84 / 0.82 |
| Wiener | 0.52 / 0.41 | 0.66 / 0.61 | — | 0.80 / 0.76 |
| Kalman | 0.56 / 0.47 | 0.63 / 0.56 | — | 0.72 / 0.65 |

**Rule 13** (92 units; Experiment F's deduplicated GRU and GRU+dropout; 92-unit linear decoders):

| Decoder | Zeroed | Imputed | Dropout-trained |
|---|---|---|---|
| GRU | 0.29 / 0.20 | 0.56 / 0.49 | 0.71 / 0.65 |
| Wiener | 0.51 / 0.48 | 0.65 / 0.59 | — |
| Kalman | 0.56 / 0.48 | 0.63 / 0.53 | — |

Every electrode − matched difference here is within 2·SE.

**The retraining and dropout results carry over to electrode loss.** Values are R², ± 2·SE (draws and seeds 1–3), then the trial CI.

| Decoder | Loss type | Retrained − zeroed | Retrained − dropout | Gap closed by dropout |
|---|---|---|---|---|
| GRU | electrode | +0.420 ± 0.074 [+0.369, +0.480] | +0.110 ± 0.048 [+0.079, +0.144] | 0.74 |
| GRU | matched units | +0.424 ± 0.084 | +0.130 ± 0.084 | 0.69 |
| Transformer | electrode | +0.406 ± 0.059 [+0.366, +0.451] | +0.121 ± 0.075 [+0.097, +0.144] | 0.70 |
| Transformer | matched units | +0.408 ± 0.084 | +0.136 ± 0.082 | 0.67 |
| Wiener | electrode | +0.164 ± 0.066 | — | — |
| Wiener | matched units | +0.202 ± 0.069 | — | — |
| Kalman | electrode | +0.069 ± 0.016 | — | — |
| Kalman | matched units | +0.078 ± 0.020 | — | — |

All of these are close to the retrain run's unit-loss values: GRU +0.480, gap closed 0.69; Transformer +0.420, 0.70.

## Other fractions
- **Curves:** the electrode and matched curves overlap at 10–90% for every decoder (figure, top row).
- **Point differences:** they change sign across fractions, from −0.07 to +0.07, and none clears 2·SE apart from the two exceptions above.
- **Which units are lost matters most.** At a fixed number of units lost, the spread across draws (figure, bottom row) dwarfs any electrode-vs-unit gap. This is consistent with the item 13 reference: 34 M1 units keep 0.89–0.98 of clean R², while 34 PMd units keep 0.10–0.52 (`checks/retrain_vs_per_area_bins.json`).
- **Linear re-selection at 50%:**
  - Wiener: 40 lags, α 1e5 for both loss types.
  - Kalman: lag 0, q 0.1, r_shrink 0 for both.
  - Details: `results/electrode_loss_selection.json`.

## Duplicate partners (rule 13)
Of the duplicate pairs with at least one member on a lost electrode, the share where the partner survived:

| Electrodes lost | 10% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| Electrode loss | 1.00 (11 pairs) | 0.73 (37) | 0.64 (64) | 0.46 (69) | 0.29 (78) |
| Matched unit loss | 1.00 | 0.88 | 0.67 | 0.39 | 0.15 |
| Independent-loss expectation | 0.95 | 0.86 | 0.67 | 0.40 | 0.18 |

Counts are summed over 10 draws. Electrode loss leaves a duplicate's partner alive about as often as independent loss would. The 8 pairs sit on 5 electrode pairs, so outcomes for the 2 pairs on each shared electrode pair move together. (In `results/electrode_loss_duplicates.csv` the expectation column is per draw; do not sum it.)

## References (descriptive; not the same quantity)
- H2's bank- and array-level conditions: `results/channel_loss_structured_h2.csv`.
- Item 13's per-area models on matching bins: `checks/retrain_vs_per_area_bins.json` (report 2026-11-10, corrected section).

## Outputs
- `results/electrode_loss_units_per_electrode.csv`
- `results/electrode_loss_draws.csv`
- `results/electrode_loss_summary.csv`
- `results/electrode_loss_duplicates.csv`
- `results/electrode_loss_selection.json`
- `figures/electrode_loss.png`. Top row: kept fraction against electrodes lost, electrode loss in colour and matched units in grey, with stars for retrained at 50%. Bottom row: per draw against units lost.

## Next
Item 17 (corruptions) needs a spec first; not started. Claims v16 waits for item 17 (one v16 for the robustness group). The "unit loss" relabel and these results go in then.
