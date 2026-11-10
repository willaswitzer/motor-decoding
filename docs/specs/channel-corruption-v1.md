# Item 17: channel corruptions — v1 (DRAFT, not frozen, nothing run)

Drafted 2026-11-10 for Willa's review. Frozen only after Willa's OK and a decision-log entry ("Channel corruptions: spec frozen"). Plan: backlog item 17 (handoff step 1; `docs/plan.md` phase 2, "D: electrode-level loss and corruptions"). Slug: `channel_corruption` (added to the manifest's D row when frozen). Descriptive: no hypothesis covers corruptions, so no verdict; H1 and H2 are not re-decided.

**Question.** Real channels rarely go cleanly silent. They get noisy, change gain, stick, pick up a neighbour, or drift, and nothing flags them. Three questions:
1. Does an undetected corruption hurt each decoder more or less than clean zeroing of the same units?
2. How much would perfect detection be worth (dropping the units and retraining on the survivors)?
3. Does channel-dropout training, which only ever saw zeroing, transfer to corruptions it was never trained on (out of distribution)?

**Data and split:** the same as the retrain run and item 16.
- Monkey M, day 0, bin-end labels.
- 70/15/15 split by trial in time order (127 / 27 / 28 trials).
- The 100 filtered units.
- Causal 50 ms half-Gaussian smoothing.
- Test scored on the 28-trial block with the 500-bin warm start.

**Which units are corrupted.** Exactly the retrain run's random draws (`channel_loss_random`'s DRAW_SEED sequence via `channel_loss_retrain.setup`). At fraction f and draw k, the corrupted units are the units zeroed in that draw. So each corruption is paired, draw by draw, with the committed zeroed result and with the retrained-on-survivors model.

**Where a corruption is applied.** To the unit's 20 ms spike counts, before the same causal smoothing, so the decoder sees it exactly as it sees real input.
- Zeroing by this route equals the committed zeroed input, which gives a known-answer gate (below).
- Statistics are taken on training bins only: the unit's mean μ and SD σ of the 20 ms counts, and q99, the 99th percentile of its smoothed input.
- All randomness (noise, cross-talk partner, drift sign) comes from one generator per (fraction, draw, corruption, level), `np.random.default_rng([CORRUPTION_SEED = 1717, …])`. It is shared by every decoder and seed, so comparisons stay paired.

**Corruption types and levels.** These are proposed; Willa to confirm or change.

| Type | Applied to each corrupted unit's counts c(t) | Levels |
|---|---|---|
| Gaussian noise | c + ε, ε ~ N(0, (aσ)²) per bin; not clipped (mean unchanged, variance up) | a = 0.5, 1, 2 |
| Poisson noise | c + n, n ~ Poisson(λ) with λ = (aσ)², so the added SD is aσ (spurious spikes: the mean also rises by λ) | a = 0.5, 1, 2 |
| Gain change | g · c | g = 0.5, 2 |
| Stuck high | constant at q99 (the smoothed input is then q99 after the 9-bin kernel) | one level |
| Cross-talk | c + s · c_j: unit j is drawn uniformly from the other 99 units (its clean counts), s = aσ / σ_j, so the copy adds SD aσ (structured noise of the same power as Gaussian at the same a) | a = 0.5, 1, 2 |
| Slow baseline drift | c + d(t): a linear ramp from 0 at the start of the warm-start window to ±bσ at the last test bin; the sign is drawn per unit; not clipped | b = 1, 2 |

That makes 14 corruption-level combinations. The drift spans about 9.5 minutes (the 500 warm-up bins plus the test block). "Slow" here means slow relative to the test block, not to days.

**Decoders.** All four (Wiener, Kalman, GRU, Transformer), plus GRU+dropout and Transformer+dropout.
- Models: the all-unit models, cached. Wiener and Kalman are refit at Experiment A settings (deterministic); deep seeds 1–5 (seed 0 never reported, frozen rule 9).
- The dropout models were trained on zeroing only, so every corruption is out of distribution for them. This is stated next to every dropout number.
- **No new training.** A cache miss stops the run.

**Conditions per (fraction, draw):**
1. Corrupted: each of the 14 combinations.
2. Zeroed: the reference, at the same draws. Rescored, and it must reproduce `results/channel_loss_retrain_draws.csv` ("silenced zeroed" and "dropout zeroed").
3. Retrained on survivors: the perfect-detection reference, from the retrain run's cached models (no new retraining). Deep models are the retrain run's; linear models use its committed settings (`results/channel_loss_retrain_selection.json`). Rescored for per-trial stats, and it must reproduce the committed "retrained" R².

**Kept fraction:** the retrain run's scale. That is R² ÷ the same decoder's original all-unit clean R², seed-matched; dropout models use their own clean R².

**Comparisons, and the interval that decides each (fixed now, before anything is run).**
- Paired per draw and seed:
  - (A) corrupted − zeroed, per decoder (including both dropout models);
  - (B) retrained − corrupted (the cost of not detecting), per decoder, on the seeds the retrained models exist for;
  - (C) dropout-trained − plain under the same corruption (GRU+dropout − GRU; Transformer+dropout − Transformer), in kept fraction, since their clean R² differ.
- **Deciding interval: the joint trial × draw bootstrap,** as for the H2 bounds and the item 16 follow-up.
  - 2,000 resamples of the 28 test trials (`bootstrap.resample_counts`, seed 0).
  - Each resample also redraws the draws with replacement, from `default_rng(bootstrap.RESAMPLE_SEED + 2)`. One draw resample per trial resample, shared by every seed, decoder, corruption and condition. The paired sides of a comparison move together.
  - Seeds are averaged, not resampled.
- **Reading:** "hurts more", "hurts less" or "no clear difference" (the interval includes 0), each with its sign and size. These are descriptive readings, not verdicts.
- **These readings are made at 50% only** (10 draws). At the other fractions (3 draws) the joint interval is shown but labelled as not reading anything: resampling 3 draws is too coarse.
- **Also shown, labelled secondary:** the trial-only CI and 2·SE (draws and seeds, the item 16 formula), so all three intervals can be compared.
- **Multiplicity:** 14 combinations × 6 decoders for (A) at 50% is 84 comparisons, with no correction. The report gives the count that excludes 0 next to the roughly 4 expected by chance.
- **Coverage:** the 28-trial gate (0.946, `checks/bootstrap_coverage.json`) covers trial resampling only. No coverage gate exists for resampling 10 draws; stated as a limit.

**Grid (Willa to choose; no training in any option, so only scoring time differs):**
- (a) 50% only: 10 draws × seeds 1–5.
- (b) 25% and 50% (the backlog's levels): 50% as in (a); 25% on the retrain run's draws 0–2 × seeds 1–3.
- (c) All five fractions on the retrain run's grid: 50% as in (a); 10, 25, 75 and 90% on draws 0–2 × seeds 1–3. Every point has its retrained reference. **Recommended**: it costs only scoring time, and it gives curves.

**Runtime (estimate).** Scoring only. The item 16 follow-up re-scored 1,220 cached-model evaluations in about 6 minutes, roughly 0.3 s each.
- Grid (a): 50% is 10 draws × 14 combinations × 22 model-seeds (3,080 evaluations), plus rule 13 (10 × 14 × 12 = 1,680), plus the references. That is about 4,900 evaluations, roughly 25–30 min.
- Grid (b): adds 25% (3 × 14 × 14 = 588), about 30–35 min.
- Grid (c): adds all four other fractions (2,352), about 40–45 min.
- Plus the full suite (~7 min) in every case.

**Rule 13 (without duplicates).**
- At 50%: the retrain run's rule-13 draws (over the 92 units), with the same 14 combinations.
- Models: Experiment F's deduplicated GRU and GRU+dropout (seeds 1–5) and 92-unit Wiener and Kalman, plus the retrain run's rule-13 retrained GRU and linear models as the reference.
- Denominators: those 92-unit models' clean R².
- Gap, stated: no Transformer rule-13 line.
- Cross-talk note: a duplicate pair already acts like cross-talk at a ≈ 1. The rule-13 line shows whether duplicates change the cross-talk result. For cross-talk the partner is drawn from the 92 units.

**Gates (in order; stop on failure):**
1. **Known-answer tests before any scoring** (`tests/test_channel_corruption.py`):
   - Gain 0 reproduces the zeroed input exactly. Gain 1, noise level 0 and drift level 0 reproduce the clean input exactly.
   - Uncorrupted units are untouched.
   - Stuck-high input equals q99 after the kernel length.
   - The cross-talk partner is never the unit itself, and the added SD is aσ on training bins (within sampling tolerance).
   - Drift is 0 at the start of the window and ±bσ at the last test bin.
   - Noise is reproducible from the seed and shared across decoders.
   - Mutants caught: corrupting after smoothing; corrupting the survivors instead of the draw; σ taken from test bins; a per-decoder noise seed.
2. **Before any number is read:** `tests/test_model_cache.py`, `tests/test_cache_wiring.py` and `tests/test_channel_loss_retrain_cache.py` (no new unit sets, since no models are trained).
3. **Reproduction:** clean R² for every model, and every zeroed and retrained R² used as a reference, must reproduce `results/channel_loss_retrain_draws.csv` within 5e-5 (seed-matched).
4. **Full suite at the end.** No cache growth is expected, so rule 12 is not triggered; the suite is run anyway, to confirm nothing was trained.

**Outputs** (from `experiments/channel_corruption.py`):
- `results/channel_corruption_draws.csv`: per variant, decoder, seed, fraction, draw, corruption and level: R² and kept fraction.
- `results/channel_corruption_summary.csv`: comparisons A–C with all three intervals, the deciding one marked.
- `results/channel_corruption_unit_stats.csv`: μ, σ and q99 per unit, and the cross-talk partners.
- `figures/channel_corruption.png`: kept fraction against the fraction corrupted, one panel per corruption type, zeroed and retrained as reference lines.

**Known limits, stated in advance:**
- Offline; one session; monkey M only.
- Corruptions are simulated on sorted-unit counts, not on raw voltage. Real noise, gain change and cross-talk would also change spike sorting, which this does not model.
- Corruption is applied by unit, not by electrode. Item 16 found electrode loss to be about the same as matched unit loss. Electrode-level corruption is not run here.
- Cross-talk partners are random. No array geometry is available.
- Drift is linear within one ~9.5-minute window, not across days. Cross-day drift is Experiment E.
- Retraining assumes a perfect detector, a known corrupted set and a full same-session training set (an upper bound). Deep retrained models exist at seeds 1–5 at 50% only.
- Gaussian noise and negative drift can make input negative (not clipped). Stated; clipping would change the mean.
- The test block is the last 15% of the session.

**Open choices for Willa:**
1. The corruption levels in the table (noise a = 0.5/1/2; gain ×0.5/×2; drift b = 1/2), and whether noise and cross-talk are scaled by σ of the 20 ms counts (proposed) or of the smoothed input.
2. Grid: (a), (b) or (c) (recommended: c).
3. Gaussian noise and negative drift: leave unclipped (proposed) or clip at 0.
4. Whether to add an electrode-level variant (all units on a corrupted electrode get the same corruption, using item 16's electrode draws). Not proposed.
