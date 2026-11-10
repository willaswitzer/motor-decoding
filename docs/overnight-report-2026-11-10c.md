# Report, 2026-11-10 (c): item 17, channel corruptions

Spec `docs/specs/channel-corruption-v1.md` (frozen, sha256 9738491b9e1a). Code 71e1ea8, results 74f07a7. Monkey M, day 0, Experiment A test block (28 trials). Every comparison below is at 50% of units corrupted, read with the joint trial × draw bootstrap fixed in the spec ("clear" = the 95% joint interval excludes 0).

## Verdicts and limits first
- **No verdict.** Descriptive; H1 and H2 are not re-decided.
- **Main results:**
  - **The severe corruptions hurt most.** Stuck-high and Poisson noise at 2σ are the worst corruptions for every decoder: worse than zeroing, and for the plain decoders often worse than predicting the mean (kept fraction below 0).
  - **Mild corruptions hurt less than zeroing.** Noise, cross-talk and drift at 0.5–1σ, and gain changes, leave the unit carrying signal. They beat zeroing clearly for the plain decoders.
  - **Cheap detection (mean imputation) pays only for severe corruptions.** For mild ones, imputing is clearly worse than leaving the corrupted unit in.
  - **The dropout models keep their advantage only in places.** They keep it under gain changes, stuck-high and Poisson 2σ. It is gone under cross-talk, most drift and most noise, and reversed under "Gaussian" noise at 0.5–1σ for the GRU. That noise is clipped at 0, so on these sparse units it raises the mean; the reversal may be a mean-shift effect (addendum).
- **Limits:**
  - Offline; one session; monkey M only.
  - Corruptions are simulated on sorted-unit counts, not voltage, so effects on spike sorting are not modelled. Corruption is by unit, not electrode.
  - Cross-talk partners are random (no geometry). Drift is linear within one ~9.5-minute window, not across days.
  - **Clipping at 0 matters here.** Units are sparse (median 0.04 spikes per bin, σ 0.20), so clipped Gaussian noise raises the mean nearly as much as Poisson noise does (median +0.77σ at a = 2; table below). "Gaussian" is not zero-mean in this experiment.
  - Imputation assumes the corrupted set is known exactly. Retraining also assumes a full same-session training set (an upper bound).
  - **Multiplicity:** no correction. Corrupted − zeroed excludes 0 in 68 of 84 comparisons at 50% (about 4 expected by chance), so the pattern is not a chance artifact. Single cells near the boundary should still be read with care.
  - No coverage gate exists for resampling 10 draws, and seeds are averaged, not resampled.
  - Other fractions (3 draws) are shown but not read.
- **Gates, all passed, in this order before any number was read:**
  - Known-answer tests (11, with mutants): gain 0 = zeroing; identities = clean; clipping; smoothing after corruption; σ from training bins; cross-talk partner and SD; drift ramp; corrupted set = the zeroed draw.
  - Cache gates: 15 passed, none skipped.
  - The run: 1,114 clean, zeroed, imputed and retrained references reproduced `results/channel_loss_retrain_draws.csv` within 5e-5. No model was trained.
  - Full suite after the run: 209 passed.

## Which corruptions hurt most, per decoder (kept fraction, 50%, means over 10 draws and seeds)
Kept fraction = R² ÷ the decoder's own all-unit clean R². References are in the bottom rows. The right-hand column is the descriptive median mean shift of a corrupted unit over the scored window, in its own σ (clipping included).

| Corruption | Wiener | Kalman | GRU | Transformer | GRU+dropout | Transformer+dropout | Mean shift |
|---|---|---|---|---|---|---|---|
| stuck high | **−1.14** | **−0.35** | −0.38 | −0.44 | **−0.08** | **−0.04** | +2.07σ |
| Poisson 2σ | −0.82 | −0.28 | **−1.46** | **−1.11** | 0.22 | 0.22 | +0.78σ |
| cross-talk 2σ | 0.19 | 0.43 | 0.28 | 0.26 | 0.31 | 0.37 | +0.39σ |
| Gaussian 2σ | 0.62 | 0.70 | 0.30 | 0.30 | 0.25 | 0.35 | +0.77σ |
| drift 2σ | 0.10 | 0.79 | 0.33 | 0.37 | 0.43 | 0.50 | +0.39σ |
| gain ×2 | 0.62 | 0.84 | 0.70 | 0.66 | 0.90 | 0.81 | +0.19σ |
| Poisson 1σ | 0.83 | 0.85 | 0.70 | 0.65 | 0.79 | 0.81 | +0.19σ |
| Gaussian 1σ | 0.90 | 0.91 | 0.74 | 0.72 | 0.58 | 0.63 | +0.38σ |
| cross-talk 1σ | 0.82 | 0.84 | 0.74 | 0.72 | 0.67 | 0.75 | +0.19σ |
| drift 1σ | 0.89 | 0.92 | 0.76 | 0.74 | 0.67 | 0.73 | +0.22σ |
| gain ×0.5 | 0.85 | 0.82 | 0.77 | 0.74 | 0.98 | 0.98 | −0.09σ |
| Gaussian 0.5σ | 0.98 | 0.97 | 0.92 | 0.91 | 0.86 | 0.89 | +0.19σ |
| cross-talk 0.5σ | 0.94 | 0.95 | 0.93 | 0.91 | 0.91 | 0.92 | +0.09σ |
| Poisson 0.5σ | 0.98 | 0.97 | 0.97 | 0.96 | 0.97 | 0.97 | +0.05σ |
| *zeroed* | 0.48 | 0.47 | 0.24 | 0.22 | 0.67 | 0.64 | |
| *imputed* | 0.60 | 0.55 | 0.51 | 0.49 | — | — | |
| *retrained* | 0.76 | 0.64 | 0.86 | 0.81 | — | — | |

**Worst two per decoder:**
- Wiener: stuck high, then Poisson 2σ. Then drift 2σ (0.10), which is very draw-dependent: its joint interval against zeroed is [−0.57, +0.04], and it is 0.47 in the rule-13 draws.
- Kalman: stuck high, then Poisson 2σ. Kalman is the most tolerant plain decoder overall.
- GRU and Transformer: Poisson 2σ, then stuck high.
- Both dropout models: stuck high, then Poisson 2σ (0.22).

**Reading:**
- ~~The damage follows the mean shift more than the added variance.~~ **Corrected (post hoc check, see the addendum):** for the plain decoders, the data cannot separate mean shift from added variance; both track the damage. Only for the dropout models does damage track the mean shift. Poisson's mean shift is λ = (aσ)², which grows with σ², so at a = 2 it is very large on high-rate units; the median in the table understates that.
- Kalman's state dynamics appear to buffer it.
- Corrupted − zeroed is clearly negative only at the severe end: stuck high and Poisson 2σ for every decoder; cross-talk 2σ for Wiener and both dropout models; Gaussian 2σ for both dropout models; drift 2σ for GRU+dropout.

## Does the dropout advantage survive? (dropout − plain, kept fraction, joint interval)

| Corruption | GRU+dropout − GRU | Transformer+dropout − Transformer |
|---|---|---|
| *zeroed (trained for)* | **+0.43** [+0.30, +0.61] | **+0.42** [+0.34, +0.53] |
| gain ×0.5 | **+0.20** [+0.14, +0.28] | **+0.24** [+0.17, +0.31] |
| gain ×2 | **+0.20** [+0.11, +0.33] | **+0.15** [+0.07, +0.27] |
| stuck high | **+0.30** [+0.02, +0.77] | **+0.40** [+0.08, +0.92] |
| Poisson 2σ | **+1.69** [+0.73, +3.15] | **+1.33** [+0.54, +2.59] |
| Poisson 1σ | +0.10 [−0.02, +0.25] | **+0.16** [+0.07, +0.32] |
| drift 2σ | +0.11 [−0.06, +0.38] | **+0.13** [+0.02, +0.28] |
| cross-talk 2σ | +0.03 [−0.07, +0.14] | **+0.11** [+0.02, +0.23] |
| Poisson 0.5σ | +0.00 [−0.01, +0.02] | +0.01 [−0.01, +0.02] |
| cross-talk 0.5σ | −0.02 [−0.05, +0.01] | +0.01 [−0.02, +0.03] |
| cross-talk 1σ | −0.06 [−0.12, +0.00] | +0.02 [−0.03, +0.08] |
| drift 1σ | −0.08 [−0.15, +0.00] | −0.01 [−0.07, +0.06] |
| Gaussian 2σ | −0.05 [−0.18, +0.12] | +0.06 [−0.10, +0.35] |
| Gaussian 0.5σ | **−0.06** [−0.10, −0.03] | −0.03 [−0.06, +0.01] |
| Gaussian 1σ | **−0.17** [−0.24, −0.08] | **−0.09** [−0.15, −0.02] |

Clear differences are in **bold**.

**Kept** (clearly above 0):
- GRU: 4 of 14 corruptions.
- Transformer: 7 of 14.

**Lost** (no clear difference):
- GRU: 8 of 14.
- Transformer: 6 of 14.

**Reversed** (plain clearly better):
- GRU: Gaussian 0.5σ and 1σ.
- Transformer: Gaussian 1σ.

**Reading:**
- The advantage survives where the corruption looks like a change in a unit's scale (gain), or where the plain model collapses (stuck, Poisson 2σ). In those collapses the dropout models also lose most of their accuracy: kept 0.22 and −0.08.
- Under the mild corruptions the plain models hold up well, so there is little advantage left to keep.
- **The reversal under "Gaussian" noise should not be read as a cost under symmetric noise.** The noise is clipped at 0, so on these sparse units it raises the input mean (|shift| 0.37 z at 0.5σ, 0.73 z at 1σ; addendum). The dropout models' damage tracks the mean shift across conditions (partial Spearman −0.96 and −0.98), so the reversal may be a mean-shift effect. That is a possibility, not a tested cause.

## What detection buys: imputed − corrupted next to retrained − corrupted (R², 50%)
Positive means the reference beats leaving the corruption undetected. † marks a joint interval that includes 0.

| Corruption | GRU: imputed | GRU: retrained | Transformer: imputed | Transformer: retrained | Wiener: imputed | Wiener: retrained | Kalman: imputed | Kalman: retrained |
|---|---|---|---|---|---|---|---|---|
| stuck high | +0.69 | +0.96 | +0.67 | +0.90 | +1.01 | +1.09 | +0.38 | +0.42 |
| Poisson 2σ | +1.53 | +1.80 | +1.16 | +1.38 | +0.82 | +0.91 | +0.35 | +0.39 |
| cross-talk 2σ | +0.18 | +0.45 | +0.17 | +0.39 | +0.24 | +0.33 | +0.05† | +0.09 |
| Gaussian 2σ | +0.16 | +0.43 | +0.14 | +0.37 | −0.01† | +0.08† | −0.07 | −0.03† |
| drift 2σ | +0.15† | +0.41 | +0.09† | +0.31 | +0.29 | +0.38 | −0.10 | −0.06† |
| gain ×2 | −0.15 | +0.12 | −0.12 | +0.11 | −0.01† | +0.08† | −0.12 | −0.09† |
| Poisson 1σ | −0.14 | +0.13 | −0.11 | +0.11 | −0.13 | −0.04† | −0.13 | −0.09 |
| Gaussian 1σ | −0.18 | +0.09 | −0.17 | +0.06 | −0.17 | −0.08 | −0.16 | −0.12 |
| cross-talk 1σ | −0.17 | +0.09 | −0.17 | +0.06 | −0.12 | −0.03† | −0.13 | −0.09 |
| drift 1σ | −0.19 | +0.08† | −0.18 | +0.05† | −0.17 | −0.08 | −0.16 | −0.12 |
| gain ×0.5 | −0.20 | +0.07 | −0.18 | +0.05 | −0.14 | −0.05 | −0.12 | −0.08 |
| Gaussian 0.5σ | −0.32 | −0.05 | −0.31 | −0.08 | −0.21 | −0.13 | −0.18 | −0.14 |
| cross-talk 0.5σ | −0.32 | −0.05 | −0.30 | −0.08 | −0.20 | −0.11 | −0.17 | −0.14 |
| Poisson 0.5σ | −0.35 | −0.08 | −0.34 | −0.11 | −0.21 | −0.13 | −0.18 | −0.14 |

**Reading:**
- **Imputation pays only for severe corruptions:** stuck and Poisson 2σ for every decoder; cross-talk 2σ for all but Kalman; Gaussian 2σ for the deep decoders; drift 2σ for Wiener.
- At every level up to 1σ and both gains, imputation is clearly worse than leaving the corrupted unit in, by 0.1–0.35 R². The one exception is Wiener at gain ×2, which shows no clear difference.
- So a detector that flags mildly corrupted channels and imputes them would lose accuracy.
- **For the deep decoders, retraining beats undetected corruption at 1σ and above, and under both gains.** Drift 1σ shows no clear difference. Retraining loses at 0.5σ.
- **For the linear decoders, retraining rarely helps** outside the severe cases. A mildly corrupted unit is worth more than refitting without it.
- **The gap between retrained and imputed is about +0.27 R² for the deep decoders** at every level (+0.08 for Wiener, +0.04 for Kalman). That is the value of retraining on top of detection.
- **Dropout models** (detection reference = their own zeroed result): zeroing beats the corruption clearly only at stuck, Poisson 2σ, cross-talk 2σ and Gaussian 2σ (both), and drift 2σ (GRU+dropout). It is clearly worse at all 0.5σ levels, both gains and Poisson 1σ.

## Rule 13 (92 units; deduplicated GRU and GRU+dropout, 92-unit linear decoders; no Transformer line)
- **Same picture:** stuck high and Poisson 2σ are the worst for every decoder, and mild corruptions beat zeroing.
- Corrupted − zeroed excludes 0 in 48 of 56 comparisons.
- **Dropout advantage (GRU) is kept** under gain ×0.5, gain ×2, stuck high and Poisson 2σ. That is the same 4 as with all units.
- **It is reversed** under Gaussian 0.5σ and 1σ (as with all units) and also under cross-talk 1σ (−0.10 [−0.15, −0.06]). With all units, cross-talk 1σ was −0.06 [−0.12, +0.00], not clear.
- **Detection:** the same reading. Imputation is clearly worse than the corrupted input at every mild level for all three decoders, except Wiener at gain ×2 (no clear difference).
- **Drift 2σ** for Wiener is 0.47 here against 0.10 with all units. The rule-13 draws (and drift signs) differ, so this reflects draw sensitivity, not duplicates.

## Other fractions (3 draws; shown, not read)
- **Curves:** `figures/channel_corruption.png`. Mild corruptions stay near 1 up to 90% for most decoders; stuck high and Poisson 2σ fall steeply with the fraction.
- **Figure limit:** the shared y-axis is stretched by those two collapses, so the mild curves are compressed near the top.

## Outputs
- `results/channel_corruption_draws.csv` (8,192 rows)
- `results/channel_corruption_summary.csv`: comparisons A–D at every fraction, with the joint interval (deciding), 2·SE and trial-only CI.
- `results/channel_corruption_unit_stats.csv`
- `figures/channel_corruption.png`
- The mean-shift column above is descriptive. It was computed after the run, from the committed code's corruption function at 50% (all 10 draws, all units), and is not in the outputs.

## Next
- Claims v16 (the robustness group: retrain, item 16 with its post hoc interval reading, item 17) is now unblocked. It waits for Willa.
- Handoff step 2 is the dropout sweep (item 12).

## Addendum (2026-11-10): mean shift vs added variance — POST HOC, DESCRIPTIVE
Check `checks/corruption_mean_shift.py` (code a12d8fb, output 03c9d36, `checks/corruption_mean_shift.json`). The definitions were fixed before any correlation was computed. Gate: all 280 rebuilt corrupted inputs (14 conditions × 10 draws × 2 variants) reproduced the committed Wiener R² within 1e-6.

**What was measured.**
- The perturbation of the decoder's input on the corrupted units: e = corrupted − clean SMOOTHED input, over the scored window.
- Per unit, in training-scale z units: |mean shift| = |mean e| / training SD, and added variance = var e / training variance.
- Each is averaged over the corrupted units and the 10 draws, giving one value per condition (14 conditions at 50%).
- Correlated with each decoder's mean kept fraction. Primary: Spearman. Secondary: partial Spearman (each measure controlling for the other) and Pearson.
- 95% CIs from 2,000 bootstrap resamples of the 14 conditions. Resamples with undefined correlations were dropped: 0–63 per decoder, most for Transformer+dropout.

**Measured after smoothing.**
- Both measures are taken on the causally smoothed input that the decoders see.
- Smoothing attenuates bin-to-bin random noise much more than it attenuates a constant shift.
- So any statement that "shift matters more than noise" is about the smoothed input. It is not about the raw counts.

**Result: the claim holds for the dropout models only.**

| Decoder | Spearman, \|shift\| | Spearman, added variance | Partial, \|shift\| | Partial, variance |
|---|---|---|---|---|
| Wiener | −0.81 [−0.97, −0.40] | −0.81 [−0.95, −0.49] | −0.62 [−0.95, +0.19] | −0.61 [−0.90, −0.01] |
| Kalman | −0.79 [−0.97, −0.31] | −0.81 [−0.95, −0.48] | −0.57 [−0.96, +0.12] | −0.62 [−0.94, −0.06] |
| GRU | −0.89 [−0.97, −0.54] | −0.86 [−0.96, −0.60] | −0.82 [−0.95, −0.27] | −0.78 [−0.94, −0.24] |
| Transformer | −0.89 [−0.96, −0.60] | −0.86 [−0.95, −0.60] | −0.84 [−0.95, −0.30] | −0.80 [−0.93, −0.30] |
| GRU+dropout | **−0.98** [−1.00, −0.88] | −0.64 [−0.87, −0.14] | **−0.96** [−1.00, −0.82] | +0.10 [−0.71, +0.68] |
| Transformer+dropout | **−0.99** [−1.00, −0.93] | −0.69 [−0.89, −0.28] | **−0.98** [−1.00, −0.85] | −0.33 [−0.79, +0.18] |

Across conditions, the two measures correlate with each other at Spearman +0.67.

**Plain decoders:**
- Both measures track the damage about equally, so the data do not single out the mean shift.
- GRU and Transformer: both partial correlations stay clearly negative.
- Wiener and Kalman: only the variance partial excludes 0, and only narrowly.
- Pearson favours the shift for every decoder (for example GRU −0.70 vs −0.64), but Pearson over 14 conditions is driven by stuck-high's 4.0 z shift. It is secondary.

**Dropout models:**
- Damage tracks the mean shift.
- After controlling for the shift, added variance shows no clear relation.

**Rule 13 (92 units):**
- Same for the dropout GRU: partial |shift| −0.95 [−1.00, −0.81]; partial variance −0.20 [−0.83, +0.58].
- The deduplicated plain GRU leans towards the shift: partial |shift| −0.73 [−0.97, −0.12]; partial variance −0.45 [−0.89, +0.08].
- Kalman: neither partial excludes 0. Wiener: only the variance partial does, narrowly.

**Limits:**
- 14 conditions only, chosen by the spec rather than to separate shift from variance. The two measures are confounded by design (each type scales both).
- The measures are averaged over units of very different rates.
- This is a description across conditions, not a causal test.
