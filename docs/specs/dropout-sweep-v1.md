# Item 12: channel-dropout sweep and mixed-corruption training — v1 (DRAFT, not frozen, nothing run)

Drafted 2026-11-10 for Willa's review. Frozen only after Willa's OK and a decision-log entry ("Dropout sweep: spec frozen"). Plan: backlog item 12 (handoff step 1). Slug: `dropout_sweep` (added to the manifest's D row when frozen). Descriptive: no hypothesis covers training rates, so no verdict; H1 is not re-decided (its dropout part used max rate 0.5, which stays the reference).

**Question.** The only channel-dropout scheme tested so far is untuned: a per-chunk rate r ~ U(0, 0.5), with dead units zeroed. Four questions:
1. Trade-off: how does the maximum training rate trade clean accuracy for robustness to unit loss?
2. Range: does training at higher rates hold up better at 75–90% loss? The retrain run showed the dropout GRU's share of the gap closed falling from 0.87 at 25% loss to 0.40 at 90%.
3. Transfer: does any rate change how well dropout transfers to item 17's corruptions, which it was not trained on?
4. Mixed training: does training on a mix of corruptions (zeroing, mean shifts, noise) instead of zeroing alone keep the zeroing advantage and fix item 17's gaps (cross-talk, noise, drift)?

**Data and split:** as items 16 and 17.
- Monkey M, day 0, bin-end labels.
- 70/15/15 split by trial in time order (127 / 27 / 28 trials).
- The 100 filtered units.
- Causal 50 ms half-Gaussian smoothing.
- Test scored on the 28-trial block with the 500-bin warm start.

**Variants** (Experiment A deep settings, fixed; early stopping on clean validation data, as now; seeds 1–5; seed 0 never reported, frozen rule 9):

| Variant | Training corruption | Status |
|---|---|---|
| plain | none | cached (reference) |
| dropout 0.25 | r ~ U(0, 0.25), zeroed | new |
| dropout 0.5 | r ~ U(0, 0.5), zeroed | cached (the H1 model; reference) |
| dropout 0.75 | r ~ U(0, 0.75), zeroed | new |
| dropout 0.9 (option) | r ~ U(0, 0.9), zeroed | new, if Willa wants the training range to reach the 90% test level |
| mixed 0.5 | r ~ U(0, 0.5); each affected unit gets one corruption drawn uniformly from item 17's types (zeroing added as a seventh), at a level drawn uniformly from item 17's levels | new |

- The rate is an experimental factor, not a selected hyperparameter. Nothing is selected on validation, so frozen rule 10 does not apply.
- **Mixed variant (details):**
  - Max rate 0.5, as the H1 model, so mixed − dropout 0.5 isolates the training mix.
  - The corruptions are applied as item 17 applies them: to the raw 20 ms counts of the affected units for the chunk (plus the 10-bin kernel history before it), clipped at 0, then smoothed with the same causal kernel and z-scored with the training statistics. A unit's type and level are held for the whole chunk, as dropout holds a dead unit.
  - σ and q99 come from the training bins (item 17's `unit_stats`).
  - Drift is a ramp over the chunk, from 0 to ±bσ (a 2 s chunk cannot hold a 9.5-minute ramp, so it is approximated as a local slope; stated).
  - Cross-talk partners are drawn uniformly per chunk.
  - **Option (recommended): leave cross-talk out of the training mix**, so one item 17 type stays out of distribution for the mixed model. Otherwise every item 17 type is in its training distribution, and its item 17 scores show in-distribution robustness only (different draws and noise realizations, same types and levels).

**Implementation (Willa to choose; either way it needs Willa's OK, since it touches the deep training path):**
- **(a) Recommended: no change to `decoders/`.**
  - A subclass in `experiments/corruption_training.py` overrides `fit`, copying the training loop and swapping `silence_units` for a corruption sampler that gets the raw counts.
  - Cached models are untouched: the source fingerprint hashes `decoders/*.py` only.
  - The new file's sha256 is added to the mixed models' cache config (`params["train_corruption"]`), so editing it invalidates them.
  - Cost: about 40 duplicated lines of the training loop.
  - Gate: with corruption disabled, the subclass must train bit-identically to `GRUDecoder` (same seed, short synthetic fit, every state_dict tensor equal), as in `checks/refactor_bit_identity.py`.
- **(b) Hook in `decoders/rnn.py`** (a `train_corruption` callable, default None).
  - Cleaner, but it changes the source fingerprint of every cached deep model.
  - Needs a cache migration with a bit-identity re-proof (precedent: decision log line 314, `checks/migrate_model_cache.py`).
- The dropout-rate variants need no code change: `unit_dropout` is already a parameter.

**Evaluation** (no new training beyond the variants):
1. **Clean:** R² on the test block, with a trial CI. Clean cost = variant − plain (paired trial CI, as for v15's clean-cost CIs).
2. **Zeroing:** channel_loss_random's draws (DRAW_SEED), all five fractions 10–90%, 10 draws × seeds 1–5 at every fraction (its committed grid; the plain and dropout 0.5 rows are reproduced from `results/channel_loss_random_draws.csv` within 5e-5). Kept fraction = R² ÷ the variant's own clean R², and also R² itself, since a variant with a lower clean R² can keep a larger fraction of less.
3. **Item 17's corruption grid:** every variant on the 14 combinations, on item 17's grid (50%: 10 draws × seeds 1–5; 10/25/75/90%: 3 draws × seeds 1–3), with item 17's code (`channel_corruption.corrupt_counts`, `combo_rng`). The plain and dropout 0.5 rows must reproduce `results/channel_corruption_draws.csv`.
4. **Trade-off figure:** clean R² against R² at 50% and at 90% zeroed loss, one point per variant (seed means, with trial CIs), plus kept-fraction curves against the fraction lost, and a per-variant panel of item 17 kept fractions.

**Comparisons, and the interval that decides each (fixed now, before anything is run):**
- (A) Each new variant − dropout 0.5 (the H1 model), and each − plain, in R² and in kept fraction:
  - zeroing at 50% and at 90%;
  - each item 17 combination at 50%.
- (B) Clean cost: each variant − plain on clean test R².
- Deciding interval:
  - (A): the joint trial × draw bootstrap (as items 16 and 17: 2,000 trial resamples, seed 0; draw resample `default_rng(RESAMPLE_SEED + 2)`, shared; seeds averaged).
  - (B): the trial-only bootstrap (no draws).
  - Readings: above 0, below 0, no clear difference. Other fractions are shown, not read.
- Secondary, labelled: 2·SE (draws and seeds) and the trial-only CI for (A).
- Multiplicity: the count of intervals excluding 0 is reported next to the count expected by chance. No correction.

**Rule 13 (option, recommended):**
- Train each new variant on the 92 units without duplicates (seeds 1–5), as Experiment F's deduplicated GRU and GRU+dropout.
- Report zeroing at 50% and 90% and item 17 at 50% from those models, with the retrain run's rule-13 draws and item 17's rule-13 corruption draws.
- Without this, the new variants have no rule-13 line, stated as a gap.

**Decoders (Willa to choose):**
- GRU only (the handoff's scope), or GRU and Transformer.
- The Transformer doubles the training. It has no rule-13 line in any case: no deduplicated plain Transformer exists.

**Models and runtime (estimate; GRU ~40 s per model, mixed training ~1.5×, Transformer assumed 2–3×):**

| Choice | New models | Training |
|---|---|---|
| GRU, rates 0.25 and 0.75, mixed | 15 | ~12 min |
| + rate 0.9 | +5 | +4 min |
| + rule 13 (92 units) | +15 (+5 with 0.9) | +12 min |
| + Transformer (all units) | +15 (+5) | +25–40 min |

- Scoring: about 1,200 evaluations per variant for item 17's grid plus 250 for zeroing. That is about 20–30 min for the GRU-only choice, at ~0.3 s each.
- Then the rule-12 full suite (~7 min) after training, and the cache gates before any number is read.

**Cache and gates:**
- **New models** name their training corruption in `params` (`unit_dropout` for the rate variants; `train_corruption` with the file hash for mixed). The unit set is the existing all-unit or rule-13 pool.
- **Before training:**
  - Known-answer tests for the mixed sampler (`tests/test_corruption_training.py`):
    - rate 0 gives the clean batch;
    - zeroing-only reproduces `silence_units` exactly;
    - corrupted chunks equal item 17's `corrupt_counts` followed by smoothing and z-scoring;
    - clipping holds;
    - with the hold-out option, cross-talk is never sampled;
    - mutants caught: corrupting after smoothing; z-scoring with the corrupted statistics; resampling the type per bin.
  - The subclass bit-identity gate (implementation a).
- **Before any number is read:**
  - the experiment cache gate (`tests/test_dropout_sweep_cache.py`, both ways);
  - the cache-wiring gate, taught the new variants;
  - `tests/test_model_cache.py`;
  - the rule-12 suite after training.
- **Reproduction:** the plain and dropout 0.5 references reproduce their committed rows within 5e-5. Stop on mismatch.

**Outputs** (from `experiments/dropout_sweep.py`):
- `results/dropout_sweep_draws.csv`
- `results/dropout_sweep_summary.csv`
- `results/dropout_sweep_clean.csv`
- `figures/dropout_sweep.png`

**Known limits, stated in advance:**
- Offline; one session; monkey M only.
- Deep settings are not re-selected per rate. A higher rate might want a larger network or a longer patience.
- Early stopping uses clean validation data for every variant (as the H1 model), so model selection favours clean accuracy.
- The mixed variant's drift is a local slope within a 2 s chunk, not item 17's 9.5-minute ramp.
- Without the hold-out option, the mixed variant's item 17 scores are in-distribution for type and level.
- Corruptions act on sorted-unit counts, not voltage.
- The test block is the last 15% of the session.

**Open choices for Willa:**
1. Rates: 0.25 and 0.75 (as proposed), plus 0.9?
2. Mixed variant: max rate 0.5, uniform over item 17's types plus zeroing. Leave cross-talk out (recommended)?
3. Implementation: (a) subclass, no `decoders/` change (recommended), or (b) hook plus cache migration.
4. Decoders: GRU only, or GRU and Transformer?
5. Rule 13: train the 92-unit versions (recommended)?
