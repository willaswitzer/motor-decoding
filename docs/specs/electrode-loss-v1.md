# Item 16: electrode-level channel loss — v1

Fixed 2026-11-10 with Willa's choices (below), before anything was run; frozen once cited (decision log, "Electrode-level loss: spec frozen"). Plan: backlog item 16 (handoff step 1). Slug: `electrode_loss` (added to the manifest's D row). Descriptive: no hypothesis covers electrode loss, so no verdict; H1 and H2 are not re-decided.

**Question.** Real arrays fail by electrode: a broken channel or connector pin silences every unit sorted on it, not one sorted unit at a time. Two questions:
1. Does losing whole electrodes hurt each decoder differently from losing the same number of units at random?
2. Do the retraining and channel-dropout results (`docs/overnight-report-2026-11-10.md`) carry over?

**Expectation stated before running (Willa).** Only 26 of the 192 electrodes carry 2 or more filtered units (25 carry two, 1 carries three). Most lost electrodes therefore take 0 or 1 unit, so electrode loss and matched unit loss may differ little. **A small difference is an acceptable outcome**, not a failure of the experiment.

**Data and split (as channel_loss_random and the retrain run):**
- Monkey M, day 0, bin-end labels.
- 70/15/15 split by trial in time order (127 / 27 / 28 trials).
- The 100 units that pass the 0.5 Hz filter on training bins.
- Causal 50 ms half-Gaussian smoothing.
- Test scored on the 28-trial block with the 500-bin warm start.

**Units per electrode (reported first; read-only, from the NWB electrodes table and `unit_label`).**
- The file lists 192 electrodes (96 per Utah array, M1 and PMd), with bank, pin and label. It has no array geometry.
- Every unit is assigned to exactly one electrode (114 of 114).

| Pool | 0 units | 1 unit | 2 units | 3 units | Electrodes carrying units |
|---|---|---|---|---|---|
| 100 filtered units | 119 | 47 | 25 | 1 | 73 (M1 27, PMd 46) |
| All 114 units | 115 | 42 | 33 | 2 | 77 |

Filtered units by area:
- M1: 34 units on 27 electrodes (21 with one unit, 5 with two, 1 with three).
- PMd: 66 units on 46 electrodes (26 with one, 20 with two).

The script recomputes this table, asserts it equals the one above (stops otherwise), and writes `results/electrode_loss_units_per_electrode.csv` before scoring.

**Loss sets.**
- **Electrode loss (Willa's choice 1: pool = all 192 electrodes).**
  - For f ∈ {10, 25, 50, 75, 90%}, draw round(f × 192) electrodes without replacement: 10 draws per fraction.
  - One generator, `np.random.default_rng(ELECTRODE_DRAW_SEED = 1616)`, consumed fraction by fraction in that order, draws 0–9 within each.
  - Every filtered unit on a lost electrode is lost. The count n(f, k) varies by draw and is reported per draw.
- **Matched unit-loss control.**
  - For each (f, k) in the same order, draw n(f, k) of the 100 units uniformly without replacement, from `np.random.default_rng(MATCHED_DRAW_SEED = 1617)`.
  - Paired with its electrode draw: same count, decoder, seed and condition, and the same test bins.
- No re-filtering of survivors.

**Conditions per decoder and draw (as the retrain run):**
1. **Silenced, zeroed.** The all-unit model with dead units reading zero.
2. **Silenced, imputed.** The all-unit model with dead units filled with their training mean.
3. **Channel-dropout training, zeroed.** GRU+dropout and Transformer+dropout only. Their training dropped units independently, so correlated loss is a shift they were not trained on.
4. **Retrained on survivors, 50% only (Willa's choice 2, grid b).**
   - Electrode draws 0–9 and their matched controls, deep seeds 1–3 (GRU and Transformer): 2 × 10 × 3 × 2 = **120 new models**.
   - Deep settings are Experiment A's, fixed (plain, no channel dropout), so the deep upper bound may be understated.
   - Linear decoders are refit on the survivors with settings re-selected on validation over Experiment A's grids, with rule 10 (`per_area.select_with_rule10`). The criterion is the mean validation R² over the 10 draws, selected separately for electrode loss and for the matched control.

Conditions 1–3 are scored at every fraction with all 10 draws and deep seeds 1–5 (no training; seed 0 is never reported, frozen rule 9).

**Reported (descriptive):**
- **R² and kept fraction**, one curve per decoder and condition, for electrode loss and its matched control, plotted two ways:
  - against the fraction of electrodes lost;
  - against the fraction of units lost (per-draw points, the n(f, k)/100 of each draw).
  
  Kept fraction uses the retrain run's scale: the ORIGINAL all-unit clean R² of the same decoder and seed. For the dropout condition it is the dropout model's own clean R².
- **Electrode − matched unit loss**, per decoder, condition and fraction:
  - paired per draw and seed;
  - SE: within-seed draw variance / n_draws + variance of the per-seed means / n_seeds (linear: draws only);
  - reported with 2·SE.
- **Retraining at 50%**, for electrode loss and the matched control:
  - retrained − silenced zeroed and retrained − dropout zeroed, on the paired seeds 1–3;
  - the share of the gap closed by dropout, (dropout − zeroed) / (retrained − zeroed), reported only where the denominator exceeds its 2·SE.
- **At 50%, 95% trial-bootstrap CIs** for:
  - electrode − matched (zeroed, dropout, retrained);
  - retrained − zeroed;
  - retrained − dropout.
  
  2,000 resamples of the 28 test trials. Coverage gate 0.946 at 28 trials (`checks/bootstrap_coverage.json`, cited as for monkey M's H1 CIs).
- **Units lost per draw:** the mean and range of n(f, k) per fraction.
- **Relabelling:** the earlier channel_loss_random and retrain results become "unit loss". The wording goes into claims v16 with items 16 and 17 together (Willa, 2026-11-10).

**Reference, descriptive (Willa's choice 4: no whole-array case run here).** H2's array-level conditions (`results/channel_loss_structured_h2.csv`) and item 13's per-area models (`checks/retrain_vs_per_area_bins.json`) are cited next to the results as the nearest existing whole-array references. They are not the same quantity.

**Rule 13 (without duplicates; Willa's choice 3).** All 8 duplicate pairs are PMd, on 5 electrode pairs with nearby pin numbers in the same bank: A 4/7 (2 pairs), A 11/13 (2), B 27/28 (2), B 15/17, B 5/7. Physical adjacency is not recorded in the file.
- **Survival count (all-unit analysis).** For each fraction and draw: the number of duplicate pairs with exactly one member lost, out of pairs with at least one member lost. Reported next to the independent-loss expectation, 2(1 − f)/(2 − f).
- **Without-duplicates line.**
  - Pool: the 92 units without the lower-rate member of each pair.
  - Electrode draws: the SAME draws, applied to the 92 units.
  - Matched controls: drawn from the 92, from `np.random.default_rng([MATCHED_DRAW_SEED, 13])` in the same order.
  - Conditions: silenced zeroed and imputed, and dropout zeroed. Models: Experiment F's deduplicated GRU and GRU+dropout (seeds 1–5, cached), and Experiment A-settings Wiener and Kalman on the 92 units.
  - Denominators: those 92-unit models' clean R².
- **Gaps, stated:** no retrained rule-13 line (Willa's choice 3); no Transformer rule-13 line (no deduplicated all-unit Transformer exists).

**Cache and gates.**
- **New deep models** name the unit set `{"kind": "surviving units", "loss": "electrode" | "matched unit", "loss_frac": 0.5, "draw": k, "experiment": "electrode_loss"}`.
- **Before training (`tests/test_electrode_loss_draws.py`):** a known-answer test for the draw logic.
  - Every unit on a lost electrode is lost, and no other unit.
  - The matched control has the same count and is reproducible.
  - The rule-13 draws reuse the electrode draws.
  - Mutants caught: losing one unit per lost electrode; drawing electrodes only from those carrying units.
- **Before any number is read:**
  - the experiment cache gate (`tests/test_electrode_loss_cache.py`, both ways, requests rebuilt independently);
  - the cache-wiring gate, taught the new unit set;
  - the rule-12 full suite after training.
- **Reproduction check:** the all-unit and 92-unit models' clean R² must reproduce `results/channel_loss_retrain_draws.csv`'s clean_r2 (seed-matched) within 5e-5. Stop on mismatch.

**Runtime (estimate).** 120 deep models at ~40 s each (the retrain run's average) is about 1.5 h, plus the suite (~7 min). Scoring all fractions, draws, seeds and both loss types takes perhaps 30–60 min.

**Outputs** (from `experiments/electrode_loss.py`):
- `results/electrode_loss_units_per_electrode.csv`
- `results/electrode_loss_draws.csv`: per variant, loss type, decoder, seed, fraction, draw and condition: n lost, R², kept fraction.
- `results/electrode_loss_summary.csv`
- `results/electrode_loss_duplicates.csv`
- `results/electrode_loss_selection.json`
- `figures/electrode_loss.png`

**Known limits, stated in advance.**
- Offline; one session; monkey M only.
- An "electrode" is a recording channel in the file's electrodes table. Failures spanning neighbouring electrodes, banks or connectors are not modelled: there is no geometry or connector map beyond bank and pin.
- Loss is random across electrodes.
- A lost electrode loses all its units at once; real electrodes may degrade gradually (noise and gain changes: item 17).
- Retraining assumes a known dead set and a full same-session training set (an upper bound).
- Deep settings are not re-selected, and retraining uses seeds 1–3 only.
- The test block is the last 15% of the session.

**Willa's choices (2026-11-10):**
1. Pool = all 192 electrodes; plot against both fraction of electrodes lost and fraction of units lost.
2. Retraining grid b: 10 draws × seeds 1–3 at 50%, for electrode draws and matched controls.
3. Without duplicates: Experiment F's deduplicated GRU and GRU+dropout for zeroed, imputed and dropout; no retrained line, noted as a gap.
4. No whole-array case; reference H2's array conditions and item 13.
