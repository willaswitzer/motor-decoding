# Report, 2026-11-11 (a): dropout mechanism (spread of reliance across units)

Spec `docs/specs/dropout-mechanism-v1.md` (frozen before any number). Code 9aa0dae, results 6398c88. Monkey M, day 0, the 28-trial test block, cached GRUs only.

## Reading first
- **Prediction SUPPORTED** under the fixed rule, both with all units (deciding) and with rule 13.
  - Prediction: channel-dropout GRUs spread reliance across input units more evenly than the plain GRU (higher participation ratio, PR), increasing with the rate.
  - **Part A, every rate:** PR is higher than plain by +8.2 to +9.8. Every trial CI is above 0 and every difference is far above 2·SE: for example rate 0.5, +9.8, CI [+9.1, +10.5], 2·SE 0.65.
  - **Part B:** slope +7.9 PR per unit rate, CI [+7.2, +8.4]. Rule 13: +7.2.
- **Read with care: "increasing with rate" is a step, not a gradient.**
  - PR goes from 80 (plain) to 88–90 at every rate (89.1 at 0.25, 90.1 at 0.5, 88.5 at 0.75, 89.4 at 0.9).
  - Part B's slope is positive because the line from rate 0 to the rates runs uphill. Among the dropout rates there is no trend.
  - Any channel dropout spreads reliance; more dropout does not spread it further.

## Limits first
- Offline; one session; monkey M; GRUs only.
- A local linear sensitivity describes small changes, while zeroing a unit is a large one. The linearity gate passed: sensitivities at ε 0.01 and 0.003 agree within 2% for seed 1 of every model.
- PR depends on how many units carry signal.
- Seeds are paired across models by number only.
- The robustness correlations are across differently trained models, so they are confounded by the training scheme, and are not evidence of cause.
- The dead-weighted correlation below is **post hoc**.
- **Gates, all passed:**
  - Known-answer tests: 4, with mutants.
  - Cache gates before the run: 16.
  - Reproduction of each model's own prediction: max 7.6e-6 cm/s.
  - Functional GRU step against `nn.GRU`: max 7.2e-7.
  - Full suite: 239 passed (`scratch/suite-logs/suite-20261110-222420.log`, no failures).

## Numbers (all units; seed mean, range in brackets)

| Model | PR (of 100) | Top-10 share | PR, dead-weighted | Top-10, dead-weighted | PR, same-bin | Kept at 50% zeroed |
|---|---|---|---|---|---|---|
| plain GRU | 80.3 (79.7–81.3) | 0.22 | 46.0 | 0.37 | 91.2 | 0.24 |
| channel dropout 0.25 | 89.1 | 0.18 | 69.0 | 0.26 | 93.0 | 0.59 |
| channel dropout 0.5 | 90.1 | 0.17 | 71.6 | 0.25 | 91.7 | 0.67 |
| channel dropout 0.75 | 88.5 | 0.18 | 71.8 | 0.25 | 89.5 | 0.72 |
| channel dropout 0.9 | 89.4 | 0.18 | 71.4 | 0.25 | 87.9 | 0.74 |
| corruption-augmented | 88.6 | 0.18 | 56.5 | 0.32 | 80.6 | 0.33 |
| untrained GRU | 79.9 | 0.20 | 62.8 | 0.28 | 81.4 | — |

**Rule 13 (92 units), PR / 92:** plain 0.81, dropout rates 0.89–0.90, corruption-augmented 0.87, untrained 0.80. The same picture.

## What it shows (descriptive)
- **Dropout spreads reliance, modestly.** PR/N rises from 0.80 to about 0.89, and the top-10 share falls from 0.22 to 0.17–0.18. The plain GRU is not unusually concentrated: it matches the untrained network (0.80).
- **The spread is in sustained, not same-bin, sensitivity.** With the same-bin (instantaneous) input, PR does not rise with dropout (91 plain vs 88–93). The difference appears when an input is offset over time, which is the kind of change unit loss makes.
- **The effect is largest where a unit actually goes dead.** Weighting each unit by the size of the input change zeroing makes (its dead offset, |μ/σ|):
  - PR rises from 46 (plain) to 69–72 (dropout);
  - the top-10 share falls from 0.37 to 0.25.

  Plain GRUs rely heavily on units whose zeroing is a large input change; dropout models do not.
- **Corruption-augmented training spreads reliance like dropout (PR 88.6), but not on the dead-offset measure (56.5).** This fits its weak robustness to zeroing (kept 0.33).
- **Link to robustness (pre-specified, descriptive):**

  | Measure vs kept fraction | All units | Rule 13 |
  |---|---|---|
  | PR | Spearman 0.55 [0.20, 0.80] | 0.64 [0.32, 0.84] |
  | Top-10 share | −0.56 [−0.79, −0.23] | — |

  Across 30 model-seeds.
- **Post hoc:**

  | Measure vs kept fraction | All units | Rule 13 |
  |---|---|---|
  | Dead-weighted PR | 0.82 [0.56, 0.93] | 0.85 [0.66, 0.93] |
  | Same-bin PR | −0.01 [−0.38, 0.35] | — |

  The measure that weights units by how much zeroing moves them tracks robustness best. This is post hoc, and confounded by training.
- **Mean sensitivity is unchanged by dropout** (0.23 vs 0.26 cm/s per z). Corruption-augmented training lowers it (0.14): it is less sensitive to every unit overall.

## Reading together with the impulse test
- Channel dropout does not make the GRU integrate past input for longer.
- It makes the GRU rely more evenly on its units, above all on the units whose loss would move its input most.
- That is consistent with the textbook mechanism. It is descriptive and not causal.

## Outputs
- `results/dropout_mechanism_sensitivity.csv`: per unit; offset, same-bin and dead-weighted sensitivity.
- `results/dropout_mechanism_summary.csv`
- `results/dropout_mechanism_decision.json`: Parts A and B, the robustness correlations.
- `figures/dropout_mechanism.png`
