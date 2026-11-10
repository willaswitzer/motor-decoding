# Item 12: channel-dropout sweep and corruption-augmented training — v1

Fixed 2026-11-10 with Willa's choices (below), before anything was run; frozen once cited (decision log, "Dropout sweep: spec frozen"). Plan: backlog item 12. Slug: `dropout_sweep` (added to the manifest's D row). Descriptive: no hypothesis covers training rates, so no verdict; H1 is not re-decided (its dropout part used max rate 0.5, which stays the reference).

**Names.** "Channel dropout" means training with randomly zeroed units (the existing scheme, at several rates). "Corruption-augmented training" means training with a random mix of corruptions, zeroing included. The two are named separately in this spec, the results and the claims.

**Questions.**
1. Trade-off: how does channel dropout's maximum training rate trade clean accuracy for robustness to unit loss?
2. Range: does training at a 0.9 rate hold up better at 90% loss? (The retrain run's share of the gap closed by dropout fell from 0.87 at 25% to 0.40 at 90%.)
3. Transfer: does the rate change how channel dropout transfers to item 17's corruptions?
4. Corruption-augmented training: does it keep channel dropout's zeroing advantage, and does it generalize to cross-talk, a corruption held out of its training?

**Data and split:** as items 16 and 17.
- Monkey M, day 0, bin-end labels.
- 70/15/15 split by trial in time order (127 / 27 / 28 trials).
- The 100 filtered units.
- Causal 50 ms half-Gaussian smoothing.
- Test scored on the 28-trial block with the 500-bin warm start.

**Variants.** GRU only (Willa's choice 4), Experiment A settings (hidden 256), fixed. Early stopping on clean validation data, as now. Seeds 1–5 (seed 0 never reported, frozen rule 9).

| Variant | Label | Training | Status |
|---|---|---|---|
| plain | GRU | none | cached (reference) |
| channel dropout 0.25 | GRU+dropout0.25 | r ~ U(0, 0.25), zeroed | new |
| channel dropout 0.5 | GRU+dropout | r ~ U(0, 0.5), zeroed | cached (the H1 model; reference) |
| channel dropout 0.75 | GRU+dropout0.75 | r ~ U(0, 0.75), zeroed | new |
| channel dropout 0.9 | GRU+dropout0.9 | r ~ U(0, 0.9), zeroed (Willa's choice 1) | new |
| corruption-augmented | GRU+augmented | r ~ U(0, 0.5); each affected unit gets one of 6 corruptions | new |

- The rate is an experimental factor, not a selected hyperparameter. Nothing is selected on validation, so frozen rule 10 does not apply.
- Gap, stated: no Transformer variants (Willa's choice 4), so the sweep says nothing about the Transformer.

**Corruption-augmented training (details).**
- **Rate and units.** As channel dropout, one per-chunk rate r ~ U(0, 0.5) and one affected-unit mask per chunk. Both are drawn with the same torch calls as `silence_units`, so with zeroing as the only type the scheme is channel dropout 0.5 exactly (gate below). A unit stays affected for the whole chunk.
- **Type and level.** Each affected unit gets one type, uniformly from: zeroing, Gaussian noise, Poisson noise, gain, stuck high, drift. Its level is drawn uniformly from item 17's levels for that type: noise a ∈ {0.5, 1, 2}; gain {0.5, 2}; drift b ∈ {1, 2}.
- **Cross-talk is held out (Willa's choice 2).** It is never applied in training, so it stays out of distribution at test.
- Types and levels come from `np.random.default_rng([seed, 1212])`, separate from torch's stream.
- **Applied as item 17 applies it.** The corruption acts on the affected units' raw 20 ms counts over the chunk plus the 10 kernel-history bins before it (zeros before the session start), using item 17's `corrupt_counts`. Counts are clipped at 0, then smoothed with the same causal kernel, keeping the chunk's bins. The result is z-scored with the clean training statistics.
- Zeroing writes each unit's dead value (zero spikes), as channel dropout does.
- Item 17's σ and q99 come from the training bins.
- **Drift** is a ramp from 0 at the chunk's first bin to ±bσ at its last (a 2 s chunk cannot hold item 17's 9.5-minute ramp, so it is a local slope; stated). Its sign is drawn per unit.

**Implementation (Willa's choice 3a): no change to `decoders/`.**
- `experiments/corruption_training.py` defines `AugmentedGRUDecoder(GRUDecoder)`.
- It overrides `fit`, copying `GRUDecoder.fit` and replacing only the `silence_units` step with the augmentation. That step needs the raw counts, which are passed to `fit` and not kept on the model.
- `params()` adds `train_corruption`: the max rate, types, levels, the RNG tag, and the sha256 of `experiments/corruption_training.py` and `experiments/channel_corruption.py`. Editing either file therefore invalidates the cached augmented models.
- Cached models are untouched, since the source fingerprint hashes `decoders/*.py` only.
- **Bit-identity gates** (`tests/test_corruption_training.py`; short synthetic same-seed fits, every state_dict tensor `torch.equal`):
  - with rate 0, `AugmentedGRUDecoder` trains bit-identically to the plain `GRUDecoder`;
  - with zeroing as the only type at max rate 0.5, it trains bit-identically to `GRUDecoder(unit_dropout=0.5)`.

**Models.**
- All units: 4 new variants × seeds 1–5 = 20.
- Rule 13 (Willa's choice 5): the same 4 variants on the 92 units without duplicates = 20.
- **40 new GRUs.**
- References are cached:
  - all units: Experiment A's plain GRU and GRU+dropout;
  - rule 13: Experiment F's deduplicated GRU and GRU+dropout.
- **Cache identity:** each new model's input spec names a unit set, `{"kind": "all units", "experiment": "dropout_sweep"}`; rule 13 adds `"deduplicated": true, "dropped_hash"` as Experiment F.

**Evaluation** (no training beyond the 40):
1. **Clean:** R² on the test block, per seed.
2. **Zeroing:** channel_loss_random's draws (the retrain run's `setup` sequence).
   - All units: all five fractions 10–90%, 10 draws × seeds 1–5.
   - Rule 13: 50% and 90%, the rule-13 draws.
3. **Item 17's corruption grid:** the 14 combinations, with item 17's code (`corrupt_counts`, `combo_rng`).
   - All units: item 17's grid (50%: 10 draws × seeds 1–5; 10/25/75/90%: 3 draws × seeds 1–3).
   - Rule 13: 50%.
4. **Reported:** R², and kept fraction = R² ÷ the variant's own clean R². Both are needed, because a variant with a lower clean R² can keep a larger fraction of less.

**Comparisons, and the interval that decides each (fixed now, before anything is run):**
- (A) Each new variant − channel dropout 0.5, and each − plain, in R² and in kept fraction:
  - zeroing at 50% and at 90%;
  - each item 17 combination at 50%.
- (B) Clean cost: each variant − plain on clean test R² (also channel dropout 0.5 − plain, recomputed for the same table).
- Deciding intervals:
  - (A): the joint trial × draw bootstrap (2,000 trial resamples, `bootstrap.resample_counts` seed 0; one draw resample per trial resample from `default_rng(bootstrap.RESAMPLE_SEED + 2)`, shared by everything; seeds averaged; the paired sides move together).
  - (B): the trial-only bootstrap on the seed-mean R².
  - Readings: above 0, below 0, or no clear difference.
  - Other fractions are shown, not read.
- Secondary, labelled: 2·SE (draws and seeds) and the trial-only CI for (A).
- **Cross-talk (question 4)** is read from (A) for corruption-augmented training under the three cross-talk levels at 50%. "Generalizes" means it is clearly above channel dropout 0.5 in kept fraction (the joint interval above 0). Against plain it is reported too.
- **Multiplicity:** the count of intervals excluding 0 is reported next to the count expected by chance. No correction.

**Runtime (estimate).**
- Training: 40 GRUs at ~40 s (augmented perhaps 1.5×), about 30–40 min. Then the rule-12 full suite (~8 min).
- Scoring at ~0.3 s per evaluation:
  - all units: 6 variants × (250 zeroing + ~1,450 item 17) ≈ 10,000;
  - rule 13: 6 × (100 + 700) ≈ 4,800.
  - About 75 min in total.

**Gates (in order; stop on failure):**
1. **Before training:**
   - `tests/test_corruption_training.py`:
     - the bit-identity gates;
     - rate 0 gives the clean batch;
     - zeroing-only equals `silence_units`;
     - a corrupted chunk equals item 17's `corrupt_counts`, then smoothing, then z-scoring on that chunk;
     - clipping holds;
     - cross-talk is never sampled;
     - mutants caught: corrupting after smoothing; z-scoring with the corrupted statistics; resampling the type per bin; cross-talk allowed.
   - The script's 40 model requests equal the cache gate's independently rebuilt requests.
2. **After training, before any number is read:**
   - the rule-12 full suite;
   - `tests/test_dropout_sweep_cache.py` (both ways: every request cached and loads, no extras);
   - `tests/test_cache_wiring.py`, taught the new unit set;
   - `tests/test_model_cache.py`.
3. **Reproduction during scoring** (stop on mismatch, tolerance 5e-5):
   - plain and channel dropout 0.5 zeroed R² against `results/channel_loss_random_draws.csv` (all units, all fractions);
   - their item 17 R² against `results/channel_corruption_draws.csv` (all units, all fractions; rule 13 at 50%);
   - the rule-13 zeroed R² at 50% against `results/channel_loss_retrain_draws.csv`.

**Outputs** (from `experiments/dropout_sweep.py`):
- `results/dropout_sweep_draws.csv`
- `results/dropout_sweep_summary.csv`
- `results/dropout_sweep_clean.csv`
- `figures/dropout_sweep.png`: the trade-off (clean R² against R² at 50% and 90% zeroed), kept-fraction curves against the fraction lost, and item 17 kept fractions per variant at 50%.

**Known limits, stated in advance:**
- Offline; one session; monkey M only; GRU only.
- Deep settings are not re-selected per rate. A higher rate might want a larger network or longer patience.
- Early stopping uses clean validation data for every variant, which favours clean accuracy.
- Corruption-augmented training's drift is a local slope within a 2 s chunk. Its item 17 scores are in-distribution for every type except cross-talk (same types and levels, different draws and noise realizations).
- Corruptions act on sorted-unit counts, not voltage.
- The test block is the last 15% of the session.

**Willa's choices (2026-11-10):**
1. Rates 0.25, 0.75 and 0.9, next to the cached 0.5.
2. Cross-talk is left out of corruption-augmented training, so it stays an out-of-distribution test.
3. Implementation (a): a subclass in `experiments/`, `decoders/` unchanged, bit-identity gates.
4. GRU only; the Transformer gap is noted.
5. Rule 13: train the 92-unit versions of every new variant.
6. The mixed variant is named "corruption-augmented training", distinct from channel dropout.
