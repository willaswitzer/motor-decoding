# Report, 2026-11-10 (f): dropout-integration impulse-response test

Spec `docs/specs/impulse-response-v1.md` (frozen, sha256 e998afe61a8a). Code d33440e, results f1da32f. Monkey M, day 0, the 28-trial test block. Cached models only.

## Reading first
- **Prediction NOT SUPPORTED** (all units, the deciding reading).
  - The prediction, fixed before any number: channel-dropout GRUs decay more slowly than the plain GRU, more so at higher rates.
  - Measured: every trained GRU's output response falls to 10% of its peak in **22–32 bins (0.4–0.6 s)**, whatever the dropout rate.
  - **Part A fails for every rate.** Only rate 0.25's trial interval clears 0, and its seed-level difference does not clear 2·SE (+1.6 bins vs 1.9).
  - **Part B fails.** The slope of decay time against rate is slightly **negative**: −3.0 bins per unit rate, trial CI [−5.0, −0.7].
- **Rule 13: "partly supported."** Rate 0.25 passes Part A (+2.8 bins, CI [+1.2, +4.4], above 2·SE 1.9). The other rates fail, and Part B fails (slope −2.0, CI [−4.4, −0.3]).
- **No model was censored** within the 1,500-bin horizon, so the reading is not inconclusive.

## Limits first
- Offline; one session; monkey M; GRUs only.
- A one-bin +1 z pulse on the smoothed input is a probe, not a physiological event.
- τ10 depends on the 10% threshold.
- Seeds are paired across models by seed number only.
- F2 values exist only for the plain, dropout 0.5 and untrained GRUs.
- The tail analysis below is **post hoc** (not in the spec).
- **Gates, all passed:**
  - Known-answer tests: 8, with mutants.
  - Cache gates before the run: 16 passed.
  - Reproduction for all 70 models: hidden state within 1e-5 and output within 1e-4 cm/s of each model's own prediction (worst output error 0.0).
  - Full suite after the run: 232 passed (`scratch/suite-logs/suite-20261110-192550.log`, no failures).
- **Run history:** the run was started once, then stopped at Willa's request (no outputs written; its partial log was deleted unread). It was rerun from a clean start.

## Decay times (output τ10, bins; seeds 1–5)

| Model | All units | Rule 13 | State τ10 (all units) |
|---|---|---|---|
| plain GRU | 27, 27, 28, 24, 28 | 26, 25, 28, 25, 28 | 11–12 |
| channel dropout 0.25 | 31, 26, 30, 27, 28 | 29, 31, 28, 28, 30 | 14–16 |
| channel dropout 0.5 | 28, 26, 27, 27, 26 | 28, 30, 28, 27, 26 | 14–16 |
| channel dropout 0.75 | 27, 24, 29, 23, 25 | 28, 27, 26, 27, 27 | 16–17 |
| channel dropout 0.9 | 27, 23, 27, 24, 22 | 27, 25, 25, 25, 23 | 15–17 |
| corruption-augmented | 28, 27, 32, 30, 27 | 28, 31, 28, 29, 28 | 17–19 |
| untrained GRU | 5, 5, 4, 4, 4 | 5, 4, 5, 5, 5 | 5 |

**Paired differences from the plain GRU** (all units, output τ10, bins), with the trial interval:

| Rate | Difference | Trial interval | 2·SE |
|---|---|---|---|
| 0.25 | +1.6 | [+0.2, +3.2] | 1.9 |
| 0.5 | 0.0 | [−1.6, +1.8] | 1.8 |
| 0.75 | −1.2 | [−3.2, +1.2] | 1.6 |
| 0.9 | −2.2 | [−4.0, 0.0] | 2.4 |

## What the measurements show (descriptive)
- **Training, not dropout, sets the decay.**
  - Every trained GRU integrates over about 0.5 s; the untrained GRU over about 0.1 s (4–5 bins).
  - Channel dropout changes the output decay time by at most about ±2 bins.
- **The hidden state does decay more slowly with dropout,** though this was not the predicted measure.
  - State τ10 rises from 11–12 bins (plain) to 14–17 (dropout) and 17–19 (corruption-augmented).
  - The rise does not reach the output: the 10% decay times of output and state differ.
- **The difference is in the far tail** (post hoc). As a share of each model's peak output response, the mean over seeds is:

  | Model | At 50 bins | At 100 bins | At 300 bins |
  |---|---|---|---|
  | plain | 1.5% | 0.15% | 0 |
  | channel dropout 0.25–0.9 | 2.6–2.8% | 0.6–1.1% | ≤0.01% |
  | corruption-augmented | 3.4% | 2.1% | 0.07% |

  The dropout models carry a slower component, but it holds about 1% of the response. The 10% threshold fixed in the spec never sees it.
- **Response shape:**
  - The dropout models' response falls to half its peak faster: τ50 is 2–6 bins, against 6–10 for plain.
  - Their response is also a little larger at its peak: about 0.06–0.08 cm/s per +1 z pulse, against about 0.05 for plain (approximate conversion).
  - So channel dropout makes the response sharper at onset, with a small, longer tail.
- **Linearity:**
  - Seed 1 of every model gives the same τ10 with a 0.1 z pulse as with 1 z.
  - The response is in the linear regime, so nonlinearity does not explain the F2 mismatch below.

## Comparison with F2's slow modes
Implied τ10 = ln 10 / (−ln |λ|).

| Model | F2 |λ| | F2-implied τ10 | Jacobian radius along trajectories | Jacobian-implied τ10 | Measured τ10 |
|---|---|---|---|---|---|
| plain GRU | 0.956–0.988 | 51–187 | 0.983–0.993 | 135–332 | 24–28 |
| channel dropout 0.5 | 0.982–0.994 (slow points) | 130–367 | 0.997–0.999 | 820–2,100 | 26–28 |
| channel dropout 0.75 / 0.9, corruption-augmented | — | — | 0.993–1.000 | 310–15,000 | 22–32 |
| untrained GRU | 0.64–0.65 | 5.1–5.4 | 0.73–0.74 | 7.3–7.5 | 4–5 |

**Mismatch.**
- F2 and the one-step Jacobians match the measurement only for the untrained GRU.
- For every trained GRU they **overpredict the decay time 2–300×.** The three analyses fixed in advance point to the reason:
  1. **The trajectories do sit in slow dynamics.** The one-step Jacobian along the real trajectories has spectral radius 0.98–1.00, as slow as F2 or slower. So the gap is not F2's linearization point being away from the trajectories.
  2. **State and output decay differently** (state τ10 11–19 vs output 22–32), but both decay far faster than the eigenvalues imply.
  3. **Not nonlinearity:** the small-pulse decay times are identical.
- **The likely explanation** (post hoc, not tested): the slowest single-step mode has eigenvalue ≈ 1, but the pulse barely excites it, and the hidden-state Jacobian changes from bin to bin with the input. The product of Jacobians along the trajectory therefore contracts much faster than any single step's spectral radius suggests. The surviving slow component is the ~1% tail above.
- A slow eigenvalue at a linearization point is not, on its own, evidence of long integration of input in these networks.

## Implication for the backlog hypothesis
- The hypothesis was that channel dropout's robustness comes from longer integration of past input. As tested (output τ10), the dropout GRUs integrate no longer than the plain GRU.
- What differs is a small slow tail (about 1% of the response) and a sharper onset.
- So longer integration is an unlikely explanation for channel dropout's robustness, at least as integration of a single-bin input. This has not been tested causally.

## Outputs
- `results/impulse_response_summary.csv`: per model and seed:
  - τ10 (output and state), τ50, integrated time, peaks, small-pulse τ10;
  - the F2 eigenvalue and implied τ10;
  - Jacobian radii and implied τ10;
  - reproduction errors.
- `results/impulse_response_curves.csv`: mean response curves (every bin to 100, then every 10).
- `results/impulse_response_decision.json`: Parts A and B, all intervals, the readings.
- `figures/impulse_response.png`
