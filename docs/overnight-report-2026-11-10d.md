# Report, 2026-11-10 (d): item 12, channel-dropout sweep and corruption-augmented training

Spec `docs/specs/dropout-sweep-v1.md` (frozen, sha256 4ef0b077407a). Code 64299fe, results b3366ca. Monkey M, day 0, Experiment A test block (28 trials), GRU only.

"Channel dropout" is training with randomly zeroed units, at max rate 0.25, 0.5 (the H1 model), 0.75 or 0.9. "Corruption-augmented training" is training with a random mix of zeroing, Gaussian and Poisson noise, gain, stuck-high and drift (max rate 0.5); cross-talk was held out of it.

Readings use the deciding intervals fixed in the spec:
- the joint trial × draw interval for loss and corruption comparisons (zeroing at 50% and 90%, corruptions at 50%);
- the trial interval for clean cost.

## Verdicts and limits first
- **No verdict.** Descriptive; H1 is not re-decided.
- **Main results:**
  1. **Trade-off.** Higher channel-dropout rates keep more under zeroing, and no rate has a clear clean cost. But costs up to about 0.05 R² are not ruled out at 0.75–0.9, and the higher rates are slightly less tolerant of added noise.
  2. **90% loss.** Training at 0.9 does not rescue 90% loss. Every variant keeps at most 0.11 of its clean R², and 0.9 is not clearly better than 0.5 there with all units. It is clearly better without duplicates, but at R² 0.085.
  3. **Cross-talk.** Corruption-augmented training generalizes to the held-out cross-talk: it is clearly above both channel dropout 0.5 and plain at all three levels. It does so at a large cost under zeroing: kept fraction 0.33 at 50% loss, against 0.67 for channel dropout 0.5.
- **Limits:**
  - Offline; one session; monkey M; GRU only. There are no Transformer variants, so the sweep says nothing about the Transformer.
  - Deep settings are not re-selected per rate, and early stopping uses clean validation data, which favours clean accuracy.
  - **Cross-talk is a weak out-of-distribution test.** By item 17's design it adds the same power (and a similar small mean shift) as the Gaussian noise that corruption-augmented training saw. It is a held-out type, not a held-out kind of perturbation. All the other item 17 corruptions are in its training distribution (same types and levels, different draws), so its scores on them are in-distribution.
  - Corruption-augmented training's zeroing share is about 1/6 of its affected units (one type of six), so its effective zeroing rate is far below channel dropout 0.5's. The mix, not corruption training as such, may explain its weak zeroing result. This was not separated.
  - **Multiplicity:** 288 read comparisons per variant (R² and kept fraction counted separately, so not independent). 185 exclude 0 with all units and 160 without duplicates, against about 14 expected by chance. No correction.
  - The joint interval has no coverage gate for resampling 10 draws, and seeds are averaged.
- **Gates, all passed, in this order before any number was read:**
  - Bit identity: corruption-augmented training at rate 0 trains bit-identically to the plain GRU, and with zeroing only to channel dropout 0.5. Known-answer tests and mutants passed (10 tests).
  - 40 GRUs trained, then the rule-12 full suite: 222 passed.
  - Cache gates: 14 passed, none skipped. All 40 cached and loadable, no extras; the wiring gate was taught the new unit set.
  - Scoring: 4,408 reference R² (plain and channel dropout 0.5: zeroed, rule-13 zeroed, item 17 grid) reproduced the committed runs within 5e-5.
  - Full suite after scoring: result in the notebook entry.

## 1. Clean cost vs robustness, per rate

| Variant | Clean R² [trial CI] | Clean cost vs plain | Kept at 50% zeroed (R²) | Kept at 90% zeroed (R²) |
|---|---|---|---|---|
| plain | 0.776 [0.726, 0.810] | — | 0.24 (0.187) | −0.00 (−0.000) |
| channel dropout 0.25 | 0.784 [0.739, 0.817] | +0.008 [−0.021, +0.031] | 0.59 (0.464) | 0.03 (0.027) |
| channel dropout 0.5 | 0.768 [0.728, 0.800] | −0.007 [−0.037, +0.020] | 0.67 (0.517) | 0.09 (0.067) |
| channel dropout 0.75 | 0.757 [0.717, 0.788] | −0.019 [−0.040, +0.002] | 0.72 (0.543) | 0.10 (0.077) |
| channel dropout 0.9 | 0.753 [0.708, 0.785] | −0.023 [−0.048, +0.004] | 0.74 (0.556) | 0.10 (0.077) |
| corruption-augmented | 0.775 [0.723, 0.812] | −0.001 [−0.025, +0.023] | 0.33 (0.259) | 0.01 (0.008) |

**Clean cost.**
- No variant has a clear clean cost.
- The point estimates fall with the rate (+0.008, −0.007, −0.019, −0.023).
- Costs up to 0.040 (rate 0.75) and 0.048 (rate 0.9) are not ruled out.

**Robustness against channel dropout 0.5**, R² (joint interval):

| Rate | At 50% zeroed | At 90% zeroed |
|---|---|---|
| 0.25 | **−0.054** [−0.086, −0.022] | **−0.040** [−0.065, −0.018] |
| 0.75 | +0.026 [−0.005, +0.063] | +0.009 [−0.038, +0.056] |
| 0.9 | **+0.039** [+0.008, +0.077] | +0.009 [−0.035, +0.050] |

Clear differences are in **bold**.

- **Rate 0.25:** clearly worse at both levels.
- **Rate 0.75:** no clear difference in R². In kept fraction it is +0.045 [+0.006, +0.090].
- **Rate 0.9:** clearly better at 50%, no clear difference at 90%.
- **Every rate is clearly above plain** at both levels.

**Transfer to item 17's corruptions:**
- Against channel dropout 0.5 (kept fraction, 14 corruptions at 50%), the higher rates are never clearly better:
  - 0.75: 0 above, 5 below, 9 no clear difference;
  - 0.9: 0 above, 7 below, 7 no clear difference.
- The losses are under added noise, cross-talk and drift, and they are small: −0.01 to −0.04. For example, Gaussian 1σ: 0.63 / 0.58 / 0.55 / 0.54 kept for rates 0.25 / 0.5 / 0.75 / 0.9, against 0.74 for plain.
- **Rate 0.25 is the reverse:** it is clearly better than 0.5 under noise and cross-talk (7 above, 1 below).

**Reading:** more zeroing in training buys more tolerance of zeroing and slightly less tolerance of added noise. Between 0.5 and 0.9 the zeroing gain flattens: 0.67 → 0.72 → 0.74 kept at 50%.

## 2. The 90% result with the 0.9 rate
- **No variant decodes usefully at 90% loss.**
  - Kept fraction: channel dropout 0.9 0.10 (R² 0.077), 0.75 0.10, 0.5 0.09, 0.25 0.03, corruption-augmented 0.01, plain −0.00.
  - For reference, retraining on the survivors keeps 0.32 at 90%: the retrain run, 3 draws × seeds 1–3, not the same draws.
- **0.9 vs 0.5 at 90%:** +0.009 R² [−0.035, +0.050], no clear difference.
- **Without duplicates:** 0.9 − 0.5 is +0.046 [+0.024, +0.070], clearly above 0, but the absolute level is R² 0.085 (kept 0.11).
- Training across the full range does not fix 90% loss on this array. Most of what is lost there is information, not robustness.

## 3. Does corruption-augmented training generalize to cross-talk?
Kept fraction at 50%; differences use the joint interval.

| Cross-talk level | Corruption-augmented | Channel dropout 0.5 | Plain | Augmented − dropout 0.5 | Augmented − plain |
|---|---|---|---|---|---|
| 0.5σ | 0.97 | 0.91 | 0.93 | **+0.06** [+0.03, +0.10] | **+0.05** [+0.02, +0.07] |
| 1σ | 0.90 | 0.67 | 0.74 | **+0.23** [+0.16, +0.30] | **+0.17** [+0.11, +0.23] |
| 2σ | 0.57 | 0.31 | 0.28 | **+0.26** [+0.16, +0.34] | **+0.29** [+0.22, +0.36] |

- **Yes, by the spec's definition.** Corruption-augmented training is clearly above channel dropout 0.5 at all three held-out cross-talk levels, and clearly above plain.
- **Rule 13:** the same, at +0.08, +0.20 and +0.29 against channel dropout 0.5.
- This is subject to the limit above: cross-talk was matched in power to the trained Gaussian noise.

**Where it stands overall:**
- **Clearly above plain under all 14 corruptions.** It is the only variant with stuck-high above 0 (kept 0.12).
- **Clearly above channel dropout 0.5 under 12 of 14 corruptions.** It is clearly below under gain ×0.5 (−0.14) and gain ×2 (−0.07).
- **Under zeroing it loses most of channel dropout's advantage.**
  - At 50% loss: kept 0.33, R² −0.258 [−0.325, −0.193] below channel dropout 0.5. It is still clearly above plain (+0.072 R² [+0.006, +0.189]).
  - At 90%: no clear difference from plain.
  - Rule 13: the same.
- **So neither scheme dominates.** Channel dropout is best when units die. Corruption-augmented training is best when units stay alive but corrupted.

## Rule 13 (92 units; every variant retrained on the 92)
- **Same trade-off:** zeroing kept at 50% is 0.62 / 0.72 / 0.76 / 0.76 for rates 0.25 / 0.5 / 0.75 / 0.9.
- **Clean cost:** none clear, with the largest at rate 0.75: −0.026 [−0.054, +0.001].
- **Corruption-augmented training:** the same picture (kept 0.30 under zeroing; clearly above channel dropout 0.5 under 12 of 14 corruptions).
- **One difference:** channel dropout 0.9 is clearly worse than 0.5 under stuck-high (−0.40 [−0.70, −0.19] kept). With all units it was −0.02, not clear.

## Outputs
- `results/dropout_sweep_clean.csv`: clean R² and clean cost, trial CIs.
- `results/dropout_sweep_draws.csv` (13,584 rows).
- `results/dropout_sweep_summary.csv`: every comparison, R² and kept, joint (deciding), 2·SE and trial-only.
- `figures/dropout_sweep.png`. Panel 1: the trade-off. Panel 2: zeroing curves. Panel 3: item 17 kept fractions at 50% per variant.

## Next
- Claims v16 gets an item 12 bullet (this report), then waits for Willa's review, to be frozen once.
- Handoff: params / MACs (item 18).
