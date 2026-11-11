# Report, 2026-11-11 (b): items 22, 23, 37: output lag, hold jitter and gain

Spec `docs/specs/output-behavior-v1.md` (frozen before any number). Code 02682de, results 1639dee. Monkey M, day 0. Descriptive: no hypothesis, no prediction.

## Limits first
- **Offline.** A closed-loop user would correct lag and jitter. M1/PMd also carry proprioceptive feedback during real movement, which a paralysed user lacks, so the offline lag is not the online lag.
- **Labels.** The velocity label is the bin-end central difference (±10 ms), so a lag of 0 means within about one bin.
- **Hold bins** are pre-go bins with true speed < 2 cm/s.
- **Scope.** One session: 28 test trials, or 182 under blocked CV. Rule 13 is on the test block only (GRU, GRU+dropout, Wiener, Kalman).
- **Run history.** The first run stopped at a reference lookup (a code bug: the fold column was compared as an integer), before writing anything. It was fixed (02682de) and rerun from a clean tree.
- **Gates:**
  - Known-answer tests with mutants: 4 passed.
  - Cache gates before the run: 11 passed.
  - Every reproduction check passed:
    - test-block R² against Experiment A's rows, and against H1's loss-0 rows for the dropout models;
    - rule-13 R² against the retrain run's rows;
    - per-fold blocked-CV R² against item 9's and H1-CV's rows.
  - Full suite after the run: 243 passed (`scratch/suite-logs/suite-20261110-224508.log`, no failures).

## Results
Blocked CV, 182 trials (test block in brackets where it differs); seeds averaged for deep decoders; 95% trial CIs in `results/output_behavior.csv`.

| Decoder | Lag vx / vy (bins; + = decoder lags) | Hold RMS speed (cm/s; true 0.51) | Gain vx / vy (decoded on true, > 10 cm/s) |
|---|---|---|---|
| Wiener | +1 / +2 [test +1 / +1] | 2.29 (4.5× true) | 0.46 / 0.46 |
| Kalman | 0 / 0 [test −1 / −1] | 1.89 (3.7×) | 0.32 / 0.32 |
| GRU | 0 / 0 [test +1 / +1] | 1.31 (2.6×) | 0.78 / 0.74 |
| Transformer | +1 / +1 | 1.26 (2.5×) | 0.73 / 0.70 |
| GRU+dropout | 0 / 0 | 1.30 (2.6×) | 0.78 / 0.73 |
| Transformer+dropout | +2 / +2 | 1.35 (2.7×) | 0.72 / 0.69 |

- **Lag (item 22).** No decoder lags meaningfully.
  - Every lag is between −1 and +2 bins (−20 to +40 ms).
  - The correlation at the best lag exceeds the correlation at lag 0 by at most 0.008.
  - The Transformer+dropout's 2-bin lag has CI [1, 2].
- **Hold jitter (item 23).** Every decoder moves while the cursor is still.
  - The deep decoders' RMS speed during holds is 2.4–2.7× the true RMS: test block 1.15–1.17 cm/s against a true 0.48.
  - The linear decoders' is 3.7–4.9×, with Wiener the jitteriest.
- **Gain (item 37).** Every decoder shrinks velocity during movement.
  - Deep decoders: slopes 0.69–0.85 (0.76–0.93 on post-go moving bins).
  - Wiener: about 0.47. Kalman: about 0.33, under a third of the true speed.
  - Kalman's low gain, with no lag, is consistent with its low R² on this session.
- **Channel dropout** changes none of the three by more than its CI, except a 1-bin longer lag for the Transformer.
- **Rule 13** (test block): the same values within their CIs. GRU+dropout lag 0 / 0; GRU gain 0.86 / 0.78; jitter 1.18–1.23 cm/s.

## Outputs
- `results/output_behavior.csv`
- `results/output_behavior_lag_curves.csv`
- `figures/output_behavior.png`
