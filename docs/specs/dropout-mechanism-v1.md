# Dropout mechanism: does channel dropout spread reliance across input units? — v1

Fixed 2026-11-11 with Willa's design (her message of 2026-11-11), before any number was computed; frozen once cited (decision log, "Dropout mechanism: spec frozen"). Willa approved freezing without review provided the prediction and the deciding intervals were written in first, which they are. Slug: `dropout_mechanism`. Descriptive: a pre-specified prediction about cached models, not a pre-registered hypothesis. No training.

**Question.** The textbook account of dropout is that it stops a network relying on a few inputs, so losing any one input costs little. The impulse-response test ruled out longer integration of past input as the mechanism. Does channel dropout instead spread the GRU's reliance more evenly across units?

**Prediction (fixed now, before any number):** channel-dropout GRUs spread reliance more evenly than the plain GRU (higher participation ratio), increasing with the dropout rate.

**Data:**
- Monkey M, day 0, the Experiment A split, the 100 filtered units (rule 13: 92), causal 50 ms smoothing.
- Inputs are z-scored with each model's own training statistics.
- Scored on the 28-trial test block with the 500-bin warm start, as every robustness result.

**Models** (cached; no training): exactly the impulse-response test's 70.
- plain GRU;
- channel dropout 0.25, 0.5, 0.75 and 0.9;
- corruption-augmented;
- untrained GRU (deterministic from the seed);
- seeds 1–5, all units and rule 13.

**Sensitivity per unit (primary).**
- s_u = the mean over test-trial bins of ‖∂ŷ_t / ∂c_u‖₂, where ŷ_t is the decoded velocity (cm/s, both axes) and c_u is a constant offset added to unit u's z-scored input from the start of the warm-start window onward.
- This is the sensitivity to a sustained change in one unit, the kind of change unit loss makes. For a recurrent model it sums the influence of all past bins of that unit.
- **Computation:** central finite difference with ε = 0.01 z: (ŷ(+ε) − ŷ(−ε)) / 2ε. All 100 units are offset in one batched forward run per sign.
- **Untrained GRU:** its readout is untrained, so ŷ is in z-scored output units (no cm/s); it is a control for structure, not for scale.

**Concentration measures** (per model and seed):
- **Participation ratio (primary):** PR = (Σ_u s_u)² / Σ_u s_u². It ranges from 1 (one unit carries everything) to N (all equal). Reported raw and as PR / N.
- **Top-10 share:** the share of Σ s_u carried by the 10 largest s_u.

**Secondary, descriptive:**
1. **Instantaneous sensitivity.** The mean over test bins of ‖∂ŷ_t / ∂x_{u,t}‖₂ (same-bin input only), by autograd through one GRU step. PR and top-10 share as above.
2. **Dead-offset-weighted sensitivity.** s_u × |μ_u / σ_u|, the size of the input change a unit makes when it is zeroed (its dead value in z units). PR and top-10 share as above.

**Decision rule (fixed now):**
- **Part A: every rate.** For each rate r ∈ {0.25, 0.5, 0.75, 0.9}, D_r = the mean over seeds 1–5 of PR(r, s) − PR(plain, s). Seeds are paired by seed number; the pairing is arbitrary and stated. Both must hold:
  - (i) **Seed level:** D_r > 2·SE, where SE = SD of the 5 paired differences / √5.
  - (ii) **Trial bootstrap:** the 95% CI of D_r lies above 0. That is 2,000 resamples of the 28 test trials, seed 0. Each resample reweights the test bins by trial and recomputes every model's s_u and PR.

  Part A holds if every rate passes (i) and (ii).
- **Part B: positive slope.** b = the least-squares slope of seed-mean PR against rate over {0 (plain), 0.25, 0.5, 0.75, 0.9}. Both must hold:
  - the trial-bootstrap 95% CI of b lies above 0;
  - the mean of the per-seed slopes exceeds 2·SE of those slopes.

| Reading | Condition |
|---|---|
| Supported | A and B both hold |
| Partly supported | A holds for at least one rate, or B holds, but not both A (every rate) and B |
| Not supported | A fails for every rate and B fails |

- **Rule 13:** the same rule on the 92-unit models, reported next to the all-unit reading, which is the one that decides.
- **Descriptive only:** corruption-augmented and untrained models (no prediction for them).

**Link to robustness (descriptive):**
- Across all trained model-seeds (plain, the four rates, corruption-augmented: 30 points per unit pool): the Spearman correlation between PR and the kept fraction at 50% zeroed unit loss.
  - Kept fraction: the mean over the 10 draws in `results/dropout_sweep_draws.csv`, which holds every one of these models.
  - CI: 2,000 bootstrap resamples of the 30 points, seed 0.
- The untrained GRU is excluded: its clean R² is near 0, so its kept fraction is meaningless.
- Also reported: the same correlation for the top-10 share.
- A correlation across models trained differently is not evidence of cause. The training rate is a confound, stated.

**Gates:**
- **Known-answer tests** (`tests/test_dropout_mechanism.py`):
  - On a linear recurrence h' = A h + B x with readout y = C h, s_u must equal the analytic steady-state gain ‖C (I − A)⁻¹ B e_u‖ (after the warm-up), within 1e-4.
  - PR of a one-hot vector = 1, of a constant vector = N, of a known vector = its hand value.
  - Top-10 share as hand-computed.
  - Mutants caught:
    - averaging the signed derivative before the norm instead of the norm per bin;
    - PR computed on s² instead of s;
    - offsetting all units at once.
- **Linearity gate:** for seed 1 of every model, s_u at ε = 0.01 and at ε = 0.003 agree within 2% (median over units of the relative difference). Stop otherwise.
- **Reproduction:** the clean batched run reproduces each model's own `predict` over the scored window: output within 1e-4 cm/s. Stop otherwise.
- **Cache gates before any number is read:**
  - `tests/test_model_cache.py`;
  - `tests/test_cache_wiring.py`;
  - `tests/test_interpretability_cache.py`;
  - `tests/test_dropout_sweep_cache.py`.
- **Full suite after the run,** logged in `scratch/suite-logs/`.

**Runtime (estimate):**
- Per model: 2 batched runs of 101 sequences over about 7,900 bins, plus the per-bin Jacobians for the secondary measure. About 10–30 s.
- 70 models: about 15–30 min.

**Outputs** (from `experiments/dropout_mechanism.py`):
- `results/dropout_mechanism_sensitivity.csv`: s_u per model, seed and unit (all three measures).
- `results/dropout_mechanism_summary.csv`: PR, PR / N and top-10 share per model and seed, with trial CIs.
- `results/dropout_mechanism_decision.json`: Parts A and B, all intervals, the reading, the robustness correlations.
- `figures/dropout_mechanism.png`

**Known limits, stated in advance:**
- Offline; one session; monkey M; GRUs only.
- A local linear sensitivity describes small changes. Zeroing a unit is a large change, which is why the dead-offset-weighted measure is reported too.
- PR depends on how many units carry real signal: a model ignoring noisy units has a lower PR without being more fragile.
- Seeds are paired across models by seed number only.
- The robustness correlation is across differently trained models, so it is confounded by the training rate.
