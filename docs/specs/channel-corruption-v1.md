# Item 17: channel corruptions — v1

Fixed 2026-11-10 with Willa's choices (below), before anything was run; frozen once cited (decision log, "Channel corruptions: spec frozen"). Plan: backlog item 17 (`docs/plan.md` phase 2, "D: electrode-level loss and corruptions"). Slug: `channel_corruption` (added to the manifest's D row). Descriptive: no hypothesis covers corruptions, so no verdict; H1 and H2 are not re-decided.

**Question.** Real channels rarely go cleanly silent. They get noisy, change gain, stick, pick up a neighbour, or drift, and nothing flags them. Four questions:
1. Does an undetected corruption hurt each decoder more or less than clean zeroing of the same units?
2. What does cheap detection buy (the corrupted units known and filled with their training mean, i.e. the committed imputed result)?
3. What would perfect detection plus full retraining on the survivors buy?
4. Does channel-dropout training, which only ever saw zeroing, keep its advantage under corruptions it was never trained on (out of distribution)?

**Data and split:** the same as the retrain run and item 16.
- Monkey M, day 0, bin-end labels.
- 70/15/15 split by trial in time order (127 / 27 / 28 trials).
- The 100 filtered units.
- Causal 50 ms half-Gaussian smoothing.
- Test scored on the 28-trial block with the 500-bin warm start.
- Every model is fit or trained on CLEAN input; corruption is applied to the input at scoring only.

**Which units are corrupted.** Exactly the retrain run's random draws (`channel_loss_random`'s DRAW_SEED sequence via `channel_loss_retrain.setup`). At fraction f and draw k, the corrupted units are the units zeroed in that draw. So each corruption is paired, draw by draw, with the committed zeroed, imputed and retrained-on-survivors results.

**Where a corruption is applied.** To the unit's raw 20 ms spike counts, before the same causal smoothing, so the decoder sees it as it sees real input.
- Statistics are taken on training bins only: the unit's SD σ of the raw 20 ms counts (Willa's choice 1), and q99, the 99th percentile of its smoothed input.
- **Clipped at 0 (Willa's choice 3):** every corrupted count is set to max(·, 0) after the corruption, since counts cannot be negative. Clipping raises the mean of Gaussian noise (no longer zero-mean) and of negative drift (which bottoms out at 0); this is reported next to those results. The other corruptions are non-negative already, so clipping does not change them.
- All randomness (noise, cross-talk partner, drift sign) comes from one generator per (variant, fraction, draw, corruption, level), `np.random.default_rng([CORRUPTION_SEED = 1717, variant index, fraction index, draw, type index, level index])`. It is shared by every decoder and seed, so comparisons stay paired.

**Corruption types and levels (Willa's choice 1: as proposed).**

| Type | Applied to each corrupted unit's counts c(t), then clipped at 0 | Levels |
|---|---|---|
| Gaussian noise | c + ε, ε ~ N(0, (aσ)²) per bin | a = 0.5, 1, 2 |
| Poisson noise | c + n, n ~ Poisson(λ) with λ = (aσ)², so the added SD is aσ (spurious spikes: the mean also rises by λ) | a = 0.5, 1, 2 |
| Gain change | g · c | g = 0.5, 2 |
| Stuck high | constant at q99 (the smoothed input is then q99 after the 11-bin kernel) | one level |
| Cross-talk | c + s · c_j: unit j drawn uniformly from the pool's other units (its clean counts), s = aσ / σ_j, so the copy adds SD aσ (structured noise of the same power as Gaussian at the same a) | a = 0.5, 1, 2 |
| Slow baseline drift | c + d(t): 0 before the warm-start window, then a linear ramp from 0 at its first bin to ±bσ at the last test bin (and held after); the sign is drawn per unit | b = 1, 2 |

14 corruption-level combinations. The drift spans about 9.5 minutes (the 500 warm-up bins plus the test block): slow relative to the test block, not to days.

**Decoders.** Wiener, Kalman, GRU, Transformer, GRU+dropout and Transformer+dropout.
- The all-unit models, cached. Wiener and Kalman are refit at Experiment A settings (deterministic); deep seeds as the retrain run's grid (seed 0 never reported, frozen rule 9).
- The dropout models were trained on zeroing only, so every corruption is out of distribution for them; stated next to every dropout number.
- **No new training.** A cache miss stops the run.

**Grid (Willa's choice 2: c, all five fractions on the retrain run's grid).**
- 50%: draws 0–9, deep seeds 1–5.
- 10, 25, 75 and 90%: draws 0–2, deep seeds 1–3.

**Conditions per (fraction, draw):**
1. Corrupted: each of the 14 combinations, every decoder.
2. Zeroed (undetected-loss reference): rescored; must reproduce `results/channel_loss_retrain_draws.csv` ("silenced zeroed"; "dropout zeroed" for the dropout models).
3. Imputed (cheap-detection reference, added by Willa): the committed "silenced imputed" result for the same draws, i.e. the corrupted units known and filled with their training mean; rescored for per-trial stats and must reproduce the committed R². Plain decoders only: no imputed result is committed for the dropout models. For them, the detection reference is their own zeroed result (zeroing is what they were trained for), stated as such.
4. Retrained on survivors (perfect detection plus retraining): the retrain run's cached models (no new retraining). Deep models are the retrain run's; linear models use its committed settings (`results/channel_loss_retrain_selection.json`). Rescored and must reproduce the committed "retrained" R². For the dropout models, the reference is the retrained plain model of the same class and seed.

**Kept fraction:** the retrain run's scale. R² ÷ the same decoder's original all-unit clean R², seed-matched; dropout models use their own clean R².

**Comparisons, and the interval that decides each (fixed now, before anything is run).**
- Paired per draw and seed, in R² unless stated:
  - (A) corrupted − zeroed, per decoder (dropout models against their own zeroed result);
  - (B) retrained − corrupted (what perfect detection plus retraining buys), per decoder, on the seeds the retrained models exist for;
  - (D) imputed − corrupted (what cheap detection buys), plain decoders, reported next to (B); for the dropout models, their zeroed − corrupted, which is −(A);
  - (C) dropout-trained − plain under the same corruption (GRU+dropout − GRU; Transformer+dropout − Transformer), in kept fraction, since their clean R² differ; next to the same difference at zeroed (the committed advantage). "Keeps its advantage" = (C) above 0.
- **Deciding interval: the joint trial × draw bootstrap,** as for the H2 bounds and the item 16 follow-up.
  - 2,000 resamples of the 28 test trials (`bootstrap.resample_counts`, seed 0).
  - Each resample also redraws the draws with replacement, from `default_rng(bootstrap.RESAMPLE_SEED + 2)`. One draw resample per trial resample, shared by every seed, decoder, corruption and condition. The paired sides of a comparison move together.
  - Seeds are averaged, not resampled.
- **Reading:** above 0, below 0, or "no clear difference" (the interval includes 0), each with its sign and size. Descriptive readings, not verdicts.
- **Read at 50% only** (10 draws). At the other fractions (3 draws) the joint interval is shown but labelled as not reading anything: resampling 3 draws is too coarse.
- **Also shown, labelled secondary:** the trial-only CI and 2·SE (draws and seeds, the item 16 formula).
- **Multiplicity:** for (A) at 50%, 14 combinations × 6 decoders = 84 comparisons, with no correction. The report gives the count that excludes 0 next to the ~4 expected by chance.
- **"Hurts most":** per decoder, the combinations ranked by mean kept fraction at 50%, descriptively.
- **Coverage:** the 28-trial gate (0.946, `checks/bootstrap_coverage.json`) covers trial resampling only. No coverage gate exists for resampling 10 draws; stated as a limit.

**Runtime (estimate).** Scoring only, at ~0.3 s per evaluation (the item 16 follow-up): about 8,000 evaluations (50%: ~3,500; other fractions: ~2,700; rule 13: ~1,900), roughly 40–50 min, plus the full suite (~7 min).

**Rule 13 (without duplicates).**
- At 50%: the retrain run's rule-13 draws (over the 92 units), the same 14 combinations; cross-talk partners drawn from the 92.
- Models: Experiment F's deduplicated GRU and GRU+dropout (seeds 1–5) and 92-unit Wiener and Kalman; references: their committed zeroed and imputed results and the retrain run's rule-13 retrained GRU (seeds 1–5) and linear models.
- Denominators: those 92-unit models' clean R².
- Gap, stated: no Transformer rule-13 line.
- A duplicate pair already acts like cross-talk at a ≈ 1; the rule-13 line shows whether duplicates change the cross-talk result.

**Gates (in order; stop on failure):**
1. **Known-answer tests before any scoring** (`tests/test_channel_corruption.py`):
   - gain 0 reproduces the zeroed input exactly; gain 1, noise level 0 and drift level 0 reproduce the clean input exactly;
   - uncorrupted units are untouched; corrupted counts are never negative;
   - stuck-high input equals q99 after the kernel length;
   - the cross-talk partner is never the unit itself and is in the pool; the added SD is aσ before clipping;
   - drift is 0 before the window, 0 at its start and ±bσ at the last test bin (before clipping);
   - noise is reproducible from the seed and does not depend on the decoder;
   - mutants caught: corrupting after smoothing; corrupting the survivors instead of the draw; σ taken from test bins; no clipping.
2. **Before any number is read:** `tests/test_model_cache.py`, `tests/test_cache_wiring.py`, `tests/test_channel_loss_retrain_cache.py` and `tests/test_interpretability_cache.py` (no new unit sets, since no models are trained).
3. **Reproduction:** clean R² for every model, and every zeroed, imputed and retrained R² used as a reference, must reproduce `results/channel_loss_retrain_draws.csv` within 5e-5 (seed-matched).
4. **Full suite after the run** (Willa). No cache growth is expected; the suite also confirms nothing was trained.

**Outputs** (from `experiments/channel_corruption.py`):
- `results/channel_corruption_draws.csv`: per variant, decoder, seed, fraction, draw, condition, corruption and level: R² and kept fraction.
- `results/channel_corruption_summary.csv`: comparisons A–D with all three intervals, the deciding one marked.
- `results/channel_corruption_unit_stats.csv`: σ and q99 per unit.
- `figures/channel_corruption.png`: kept fraction against the fraction corrupted, one panel per decoder and corruption type, zeroed, imputed and retrained as reference lines.

**Known limits, stated in advance:**
- Offline; one session; monkey M only.
- Corruptions are simulated on sorted-unit counts, not on raw voltage. Real noise, gain change and cross-talk would also change spike sorting, which this does not model.
- Corruption is applied by unit, not by electrode (Willa's choice 4). Item 16 found electrode loss about the same as matched unit loss.
- Cross-talk partners are random; no array geometry is available.
- Drift is linear within one ~9.5-minute window, not across days (cross-day drift is Experiment E).
- Clipping at 0 makes Gaussian noise and negative drift raise the unit's mean, more so for low-rate units.
- The imputed reference assumes the corrupted set is known exactly; retraining also assumes a full same-session training set (an upper bound). At 10/25/75/90% retrained deep models exist for seeds 1–3 only.
- The test block is the last 15% of the session.

**Willa's choices (2026-11-10):**
1. Levels as proposed; noise, cross-talk and drift scaled by σ of the raw 20 ms counts.
2. Grid c: all five fractions on the retrain run's grid.
3. Clip corrupted counts at 0; note that clipping raises the mean of Gaussian noise and negative drift.
4. No electrode-level variant.
5. Add detection + imputation (the committed imputed results) as a reference; report imputed − corrupted next to retrained − corrupted.
