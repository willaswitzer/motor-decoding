# Items 22, 23, 37: decoder output lag, hold jitter and gain — v1

Fixed 2026-11-11 with Willa's definitions (her message of 2026-11-11), before any number was computed; frozen once cited (decision log, "Output behaviour: spec frozen"). Willa pre-approved freezing for this queue ("same rules" as the dropout-mechanism test). Slug: `output_behavior`. Descriptive: no hypothesis, no prediction. Cached predictions only (deep fold and test-block models are loaded; Wiener and Kalman are refit deterministically).

**Questions** (backlog items 22, 23, 37):
- **(a) Lag:** how far does each decoder's output lag the true velocity?
- **(b) Hold jitter:** how much does it move when the cursor is still?
- **(c) Gain:** does it shrink or inflate velocity during movement?

**Decoders** (Experiment A settings, seeds 1–5 for deep): Wiener, Kalman, GRU, Transformer, and channel dropout 0.5 for both deep decoders (GRU+dropout, Transformer+dropout).

**Data:** two scorings.
1. **Test block:** Experiment A's 28 test trials, full-session prediction as Experiment A.
2. **Blocked CV:** all 182 rewarded trials, each scored by the fold model that held it out (item 9's folds).
   - Wiener and Kalman are refit per fold as `blocked_cv.py` does.
   - GRU and Transformer use item 9's cached fold models; GRU+dropout and Transformer+dropout use the H1 blocked-CV fold models (`h1_blocked_cv.py`).
   - All are full-session predictions.

Velocity is the bin-end cursor velocity (cm/s), as everywhere.

**Measures** (thresholds fixed 2026-11-08 for items 23 and 26: STILL = 2.0 cm/s, MOVING = 10.0 cm/s):
- **(a) Effective output lag.** For lags ℓ = −25 … +25 bins (±500 ms), the Pearson correlation between decoded velocity at t + ℓ and true velocity at t, per axis.
  - Pairs are within one trial only (no pair crosses a trial boundary), over all bins of the scored trials.
  - The lag is the ℓ that maximizes the correlation. Positive ℓ means the decoder lags the true velocity.
  - Deep decoders: the correlation curve is averaged over seeds 1–5 before the argmax.
  - Reported in bins and ms (20 ms per bin), with the peak correlation and the correlation at ℓ = 0.
- **(b) Hold jitter.** Hold bins are bins within a trial before its go cue where true speed < STILL.
  - RMS decoded speed √(mean ‖ŷ‖²) on those bins, next to the true RMS speed on the same bins, and their ratio.
  - Deep decoders: the mean over seeds.
- **(c) Gain.** The OLS slope (with intercept) of decoded on true velocity, per axis, on bins with true speed > MOVING.
  - This is the direction fixed for item 37: slope < 1 means the output is shrunk toward the mean.
  - Secondary: the same on post-go bins with true speed > MOVING (item 37's original subset).
  - Deep decoders: the mean of the per-seed slopes.

**Uncertainty:**
- Every quantity gets a 95% trial-bootstrap CI: 2,000 resamples of the scored trials, seed 0; 28 trials for the test block, 182 for blocked CV.
- In each resample the quantity is recomputed on the drawn trials' bins; for the lag, the argmax is recomputed.
- Deep decoders: seeds are averaged in each resample, not resampled.
- No paired comparisons are decided; differences between decoders are described with their CIs.

**Gates:**
- **Known-answer tests** (`tests/test_output_behavior.py`):
  - a decoded series equal to the true series delayed by 3 bins gives lag +3;
  - a decoded series equal to 0.7 × true + noise gives a gain of about 0.7, and decoded on true (not true on decoded) is used;
  - hold RMS on a constant-zero output is 0.
  - Mutants caught: pairs crossing trial boundaries; regressing true on decoded; a lag sign flip.
- **Reproduction** (stop on mismatch):
  - test block: clean R² against `results.csv` "baselines" rows (4 decimals) for Wiener, Kalman, GRU and Transformer, and against the H1 loss-0 rows (`results/channel_loss_random_draws.csv`) within 2e-4 for the dropout models (those used the warm start);
  - blocked CV: per-fold R² against `results.csv` "blocked_cv" rows for the four plain decoders, and against `results/h1_blocked_cv_draws.csv` loss-0 rows within 2e-4 for the dropout models.
- **Cache gates before any number is read:** `tests/test_model_cache.py`, `tests/test_cache_wiring.py`.
- **Full suite after the run,** logged.

**Rule 13:** the test-block measures for the 92-unit models that exist: Experiment F's deduplicated GRU and GRU+dropout, and Wiener and Kalman refit on the 92 units. No Transformer line, and no blocked-CV rule-13 line (no deduplicated fold models exist).

**Outputs** (from `experiments/output_behavior.py`):
- `results/output_behavior.csv`: per scoring, decoder and measure: value, CI and the seed spread.
- `results/output_behavior_lag_curves.csv`
- `figures/output_behavior.png`

**Known limits, stated in advance:**
- Offline: a closed-loop user would correct lag and jitter. M1/PMd also carry proprioceptive feedback during real movement, which a paralysed user lacks, so the offline lag is not the online lag.
- The velocity label is the bin-end central difference (±10 ms), so a lag of 0 bins means within about one bin.
- Hold bins are pre-go bins with low true speed; they include holds at the centre and post-reach holds only if before the next trial's go cue.
- One session (monkey M), 28 test trials, or 182 under blocked CV.
