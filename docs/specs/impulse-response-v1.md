# Dropout-integration impulse-response test — v1

Fixed 2026-11-10 with Willa's choices (below), before anything was run; frozen once cited (decision log, "Impulse response: spec frozen"). Plan: handoff step 1 (backlog hypothesis from Experiment F, 2026-11-09). Slug: `impulse_response`. Descriptive: a pre-specified prediction about cached models, not a pre-registered hypothesis (H1–H11 are not touched). No training.

**Question.** How long does a brief input perturbation keep influencing each GRU? Experiment F found that GRU+dropout has no fixed point near its trajectories, only slow points with |λ| up to 0.999, and decodes position better. The backlog hypothesis is that channel-dropout training makes the GRU integrate past input for longer.

**Prediction (fixed now, before any number):** channel-dropout GRUs have longer decay times than the plain GRU, and the decay time rises with the dropout rate.

**Data:** monkey M, day 0, the Experiment A split, 100 filtered units (rule 13: 92), causal 50 ms smoothing, inputs z-scored with each model's own training statistics. The 28 test trials are the trajectories.

**Models** (cached; no training):

| Model | All units | Rule 13 (92 units) |
|---|---|---|
| plain GRU | Experiment A, seeds 1–5 | Experiment F's deduplicated GRU, seeds 1–5 |
| channel dropout 0.25 / 0.75 / 0.9 | item 12, seeds 1–5 | item 12 rule-13 models, seeds 1–5 |
| channel dropout 0.5 | Experiment A (H1 model), seeds 1–5 | Experiment F's deduplicated GRU+dropout, seeds 1–5 |
| corruption-augmented | item 12, seeds 1–5 | item 12 rule-13 models, seeds 1–5 |
| untrained GRU | H8/F control (`interpretability.untrained_gru`, seeds 1–5; deterministic from the seed) | the same on 92 units |

70 models in all.

**Perturbation.**
- **Injection points:** in each test trial, the bins at 25%, 50% and 75% of the trial's duration (3 per trial, 84 points). A point is used only if the full horizon fits before the session ends. With H = 1,500 that leaves 77 points from 26 of the 28 test trials (counted before freezing from the trial bins only, no model output). The trial bootstrap resamples those 26 trials.
- **Pulse:** +1 (in z units of the model's input) on one unit, for one bin, at the injection bin t0. Every unit in turn (100, or 92). Nothing else changes.
- **Runs:**
  - Clean: the hidden state at t0 − 1 comes from running the model statefully over the whole session on clean input, as `predict` does.
  - Perturbed: from that state, the pulsed input at t0, then the real clean inputs for τ = 1 … H.
- **Horizon:** H = 1,500 bins (30 s; Willa's choice a).
- **Recorded,** for τ = 0 … H, per point and unit:
  - Δh(τ) = ‖h_pert − h_clean‖₂;
  - Δy(τ) = ‖ŷ_pert − ŷ_clean‖₂ (the network's output, in z-scored velocity units; τ10 is a ratio to the peak, so the unit does not matter, and peaks are also reported in cm/s for the trained models).
- **Curves:** each model's response curve is the mean over points and units. The trial bootstrap reweights points by their trial.

**Decay time:**
- **Primary: τ10.** The first τ after the curve's peak at which the mean Δy(τ) falls below 10% of that peak.
- **Right-censoring (Willa's choice a):** if the curve never falls below 10% within H, τ10 is recorded as ">1,500" and flagged as censored. In arithmetic (differences, means, slopes, bootstrap) a censored value enters as 1,500, a lower bound.
- **Secondary:**
  - τ10 of Δh;
  - τ50 (the 50% point, less sensitive to the tail);
  - the integrated decay time Σ_τ Δy(τ) / peak.
- For a single mode decaying as |λ|^τ, τ10 = ln 10 / (−ln |λ|) ≈ 2.3 / (1 − |λ|).
- **Untrained GRU:** its readout is untrained, so its Δy is reported but its Δh is the meaningful curve.

**Decision rule** (fixed now; descriptive, not a verdict on any H):
- **Paired difference per rate:** D_r = the mean over seeds 1–5 of τ10(dropout r, seed s) − τ10(plain, seed s). Seeds are paired by seed number; the pairing is arbitrary and stated.
- **Part A: longer than plain.** For each rate r ∈ {0.25, 0.5, 0.75, 0.9}, both must hold:
  - (i) **Trial bootstrap:** the 95% CI of D_r lies above 0. That is 2,000 resamples of the 28 test trials, seed 0. Each resample reweights the injection points by trial and recomputes every model's mean curve and τ10.
  - (ii) **Seed level:** D_r > 2·SE, where SE = SD of the 5 paired differences / √5.

  Part A holds if every rate passes (i) and (ii).
- **Censoring in Part A** (Willa's choice a). Because censored values enter as 1,500:
  - a censored dropout model paired with a plain GRU that decayed counts as longer, and its difference is a lower bound;
  - if both are censored, the pair's difference is 0 (unresolved);
  - if the plain GRU is censored and the dropout model decayed, the difference is negative.
  - Part B uses the same lower-bound values.
- **Part B: rises with the rate.** b = the least-squares slope of seed-mean τ10 against rate over {0 (plain), 0.25, 0.5, 0.75, 0.9}. Both must hold:
  - the trial-bootstrap 95% CI of b lies above 0;
  - the mean of the per-seed slopes b_s (models paired by seed number) exceeds 2·SE of the b_s.

| Reading | Condition |
|---|---|
| Supported | A and B both hold |
| Partly supported | A holds for at least one rate, or B holds, but not both A (every rate) and B |
| Not supported | A fails for every rate and B fails |
| Inconclusive | the PLAIN GRU is censored (does not decay within H) in 2 or more of its 5 seeds (Willa's choice a). Censored dropout models do not make the reading inconclusive. |

- **Rule 13:** the same rule on the 92-unit models, reported as the rule-13 line next to the all-unit reading. The all-unit reading is the one that decides.
- **Descriptive only:** corruption-augmented and untrained models (no prediction for them). They are shown with τ10, CIs and paired differences against the plain GRU.

**Comparison with F2 (`results/interpretability_fixed_points_v2.csv`):**
- **F2 timescale per seed:** 1/(1 − |λ|), with |λ| = the max |eigenvalue| at F2's accepted point nearest the test-state mean (all decided now):
  - trained and untrained GRU: the fixed point flagged nearest;
  - GRU+dropout, which has no fixed point: the accepted slow point with the smallest distance to the test-state mean.
- **F2's implied decay:** τ10 = ln 10 / (−ln |λ|), compared per seed with the measured τ10 (ratio and difference).
- **Coverage:** F2 exists only for plain, dropout 0.5 and untrained (rule 13: plain and untrained). The other rates and corruption-augmented have no F2 value.
- **Mismatch analyses** (fixed now, to explain any gap rather than to tune):
  1. **Local Jacobians along the real trajectories.** At each injection point, the state Jacobian ∂h_{t+1}/∂h_t at (h_t, x_{t+1}). Report its spectral radius (median over points) and the implied τ10. This tests whether trajectories sit in faster or slower dynamics than F2's linearization point.
  2. **State vs output.** τ10 of Δh against τ10 of Δy. A slow state mode that the readout ignores lengthens Δh but not Δy.
  3. **Linearity.** The same measurement with a 0.1 z pulse, on seed 1 of every model. The normalized curves are compared: if τ10 changes, the +1 z response is nonlinear, and a linearization should not be expected to predict it.

**Gates:**
- **Known-answer test** (`tests/test_impulse_response.py`): the measurement code, run on a scalar linear recurrence h' = λh + x with a linear readout, must return τ10 = ⌈ln 0.1 / ln λ⌉ for several λ. Mutants it must catch:
  - measuring from the pulse instead of from the peak;
  - comparing clean with clean;
  - perturbing every unit at once.
- **Reproduction:** the batched step path reproduces each model's own `predict` on clean input over the injection windows: hidden state within 1e-5, decoded output within 1e-4 cm/s. Stop otherwise. These tolerances were set before freezing, after a plumbing check on one model (plain GRU seed 1, one window; no response measured) found float32 step-by-step drift of 1.2e-7 in the state and 1.3e-5 cm/s in the output over 1,500 steps; the first draft's 1e-5 output tolerance would have failed on rounding alone.
- **Cache gates before any number is read:**
  - `tests/test_model_cache.py`;
  - `tests/test_cache_wiring.py`;
  - `tests/test_interpretability_cache.py`;
  - `tests/test_dropout_sweep_cache.py`.
- **Full suite after the run,** logged in `scratch/suite-logs/`. No cache growth is expected.

**Runtime (estimate):**
- Per model: 77 points × 100 units = 7,700 perturbed sequences × 1,500 steps, batched. That is about 3.2 × 10¹² MACs, roughly 1–3 min on this CPU.
- 70 models: about 1.5–3 h.
- Jacobians and the linearity check: a few minutes.

**Outputs** (from `experiments/impulse_response.py`):
- `results/impulse_response_curves.csv`: mean Δy and Δh per model and τ.
- `results/impulse_response_summary.csv`: τ10, τ50, integrated time, censoring, and F2 comparison per model.
- `results/impulse_response_decision.json`: Parts A and B with all intervals and the reading.
- `figures/impulse_response.png`

**Known limits, stated in advance:**
- Offline; one session; monkey M; GRUs only.
- A one-bin +1 z pulse on the smoothed input is a probe, not a physiological event: real spikes enter through the 50 ms kernel.
- The decay time depends on the 10% threshold and the horizon; τ50 and the integrated time are reported for that reason. A censored τ10 is a lower bound, so differences involving it are lower bounds.
- Seed pairing across models is by seed number only.
- F2 values exist for only some models, and F2 linearizes at a point near, not on, the trajectories.
- Even if supported, this shows longer integration, not that integration causes the robustness to channel loss.

**Willa's choices (2026-11-10):**
1. Horizon H = 1,500 bins. Non-decay is right-censored (">1,500"): for Part A, a censored dropout model counts as longer than a plain GRU that decayed. The reading is inconclusive only if the plain GRU fails to decay in 2 or more seeds.
2. Injection at 25%, 50% and 75% of each test trial.
3. Thresholds as written: every rate is required for Part A, with both the trial and the seed criteria.
