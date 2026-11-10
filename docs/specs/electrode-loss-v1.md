# Item 16: electrode-level channel loss — v1 (DRAFT, not frozen; nothing run)

Drafted 2026-11-10 for Willa's review. Plan: backlog item 16 (handoff step 1). Slug: `electrode_loss` (added to the manifest's D row when frozen). Descriptive: no hypothesis covers electrode loss, so no verdict; H1 and H2 are not re-decided. The open choices are at the end.

**Question.** Real arrays fail by electrode (a broken channel or connector pin silences every unit sorted on it), not by sorted unit. Does losing whole electrodes hurt each decoder differently from losing the same number of units at random? And do the retraining and channel-dropout results (`docs/overnight-report-2026-11-10.md`) carry over?

**Data and split (as channel_loss_random and the retrain run):** monkey M, day 0, bin-end labels; 70/15/15 split by trial in time order (127 / 27 / 28 trials); the 100 units that pass the 0.5 Hz filter on training bins; causal 50 ms half-Gaussian smoothing; test scored on the 28-trial block with the 500-bin warm start.

**Units per electrode (reported first; read-only, from the NWB electrodes table and `unit_label`).**
- The file lists 192 electrodes (96 per Utah array, M1 and PMd), with bank, pin and label. It has no array geometry, so physical neighbours cannot be identified.
- Every unit is assigned to exactly one electrode (114 of 114).

| Pool | Electrodes with 0 units | 1 unit | 2 units | 3 units | Electrodes carrying units |
|---|---|---|---|---|---|
| 100 filtered units | 119 | 47 | 25 | 1 | 73 (M1 27, PMd 46) |
| All 114 units | 115 | 42 | 33 | 2 | 77 |

Filtered units by area:
- M1: 34 units on 27 electrodes (21 with one unit, 5 with two, 1 with three).
- PMd: 66 units on 46 electrodes (26 with one unit, 20 with two).

The run script writes this table to `results/electrode_loss_units_per_electrode.csv` before scoring.

**Loss sets.**
- **Electrode loss.** Draw a fraction f ∈ {10, 25, 50, 75, 90%} of the electrodes from the electrode pool (open choice 1), with 10 draws per fraction from a fixed seed (ELECTRODE_DRAW_SEED, recorded). Every filtered unit on a lost electrode is lost. The number of units lost, n(f, k), varies by draw and is reported per draw.
- **Matched unit-loss control.** For each electrode draw k, draw n(f, k) units uniformly from the 100, from a separate fixed seed. Each control is paired with its electrode draw: same count, same decoder, seed and condition, same test bins.
- Electrode loss and its control are compared paired by draw. No re-filtering of survivors.

**Conditions per decoder and draw (as the retrain run):**
1. **Silenced, zeroed.** The all-unit model with dead units reading zero.
2. **Silenced, imputed.** The all-unit model with dead units filled with their training mean.
3. **Channel-dropout training, zeroed.** GRU+dropout and Transformer+dropout only. Their training dropped units independently, so correlated electrode loss is a shift they were not trained on; this is part of what is being measured.
4. **Retrained on survivors, at 50% only.** Settings as the retrain run:
   - Linear decoders re-selected on validation with rule 10. The criterion is the mean validation R² over the 10 draws, separately for electrode loss and for its control.
   - Deep settings fixed, so the deep upper bound may be understated.
   - Both electrode loss and its matched unit control are retrained, so the comparison stays paired.

Conditions 1–3 are scored at every fraction (no training). Condition 4 needs new deep models; see the grid in open choice 2.

**Seeds.** Deep: 1–5 (seed 0 never reported, frozen rule 9), or 1–3 at the non-50% fractions if open choice 2 says so. Linear: deterministic.

**Reported (descriptive):**
- **R² and kept fraction against fraction lost**, one curve per decoder and condition, for electrode loss and the matched control. Kept fraction uses the retrain run's scale: the ORIGINAL all-unit clean R² of the same decoder and seed (for the dropout condition, the dropout model's own clean R²).
- **Electrode − matched unit loss**, per decoder, condition and fraction. Paired per draw; SE as before (draw variance / n_draws + seed variance / n_seeds). Also reported against units lost (the x-axis by count).
- **Retraining at 50%:**
  - retrained − zeroed, and retrained − dropout-zeroed;
  - the share of the gap closed by dropout, for electrode loss and its control, reported only where the denominator exceeds its 2·SE.
- **At 50%:** 95% trial-bootstrap CIs for:
  - electrode − matched (zeroed and dropout conditions);
  - retrained − zeroed;
  - retrained − dropout-zeroed.
  
  2,000 resamples of the 28 test trials; coverage gate 0.946 (`checks/bootstrap_coverage.json`).
- **Relabelling:** the existing channel_loss_random and retrain results are "unit loss" from here on. The wording change goes into claims v16 with items 16 and 17 together (Willa, 2026-11-10).

**Rule 13 (without duplicates).** All 8 duplicate pairs are PMd, on 5 electrode pairs with nearby pin numbers in the same bank: A 4/7 (2 pairs), A 11/13 (2), B 27/28 (2), B 15/17, B 5/7. Electrode loss can remove one member of a pair and leave its partner alive.
- **Survival count (all-unit analysis):** for each fraction and draw, the number of duplicate pairs with exactly one member lost, out of pairs with at least one member lost. Reported next to the independent-loss expectation, 2(1−f)/(2−f): 2/3 at 50%.
- **Without-duplicates line:**
  - Pool: the 92 units without the lower-rate member of each pair.
  - Draws: the SAME electrode draws, now over the 92 units, plus matched unit controls drawn from the 92.
  - Silenced zeroed/imputed: Experiment A-settings linear decoders on the 92 units, and Experiment F's deduplicated GRU and GRU+dropout.
  - Retrained (if open choice 3 says so): GRU seeds as the grid, and the linear decoders.
  - Denominators: those 92-unit models' clean R².
- No Transformer rule-13 line (no deduplicated all-unit Transformer exists); stated as a gap, as in the retrain run.

**Cache and gates.**
- **Cache spec for new deep models:** the unit set is named `{"kind": "surviving units", "loss": "electrode" | "matched unit", "loss_frac": f, "draw": k, "experiment": "electrode_loss"}`, plus `"deduplicated": true` for rule 13.
- **Before any number is read:**
  - an experiment cache gate, `tests/test_electrode_loss_cache.py`, checked both ways;
  - the cache-wiring gate, taught the new unit set;
  - the rule-12 full suite.
- **Known-answer test for the draw logic (`tests/test_electrode_loss_draws.py`):**
  - every unit on a lost electrode is lost, and no other unit;
  - the matched control has the same count;
  - draws are reproducible from the seeds;
  - mutants caught: losing a single unit per electrode, or drawing only from electrodes that carry units when the pool is all 192.
- **Reproduction check:** the all-unit models' clean R² must reproduce `results/channel_loss_retrain_draws.csv`'s clean_r2 within 5e-5; stop on mismatch.

**Runtime (estimate).** The retrain run averaged ~40 s per deep model (222 models in ~2.5 h including the suite and scoring). Silenced and dropout scoring at every fraction is minutes. Retraining depends on open choice 2.

**Known limits, stated in advance.**
- Offline; one session; monkey M only.
- "Electrode" means a recording channel of the file's electrodes table. Failures that span neighbouring electrodes, banks or connectors are not modelled: the file has no geometry and no connector map beyond bank and pin.
- Loss is random across electrodes, not clustered.
- Sorted units on a lost electrode are all lost together, but a real failing electrode may degrade gradually (noise, gain changes; item 17).
- Retraining assumes a known dead set and a full same-session training set (an upper bound).
- Deep settings not re-selected.
- The test block is the last 15% of the session.

## Open choices for Willa
1. **Electrode pool.**
   - (a) **All 192 electrodes** (recommended): hardware fails regardless of whether an electrode carries a unit. Expected units lost is still f × 100, but the count varies more by draw; the matched control absorbs that.
   - (b) **Only the 73 electrodes carrying filtered units**: closer to a unit-count scale, but it conditions on the sort.
2. **Retraining grid at 50%** (electrode draws and matched controls, GRU and Transformer):
   - (a) **10 draws × seeds 1–5:** 200 models, plus rule 13 (below). About 2.5–3.5 h.
   - (b) **10 draws × seeds 1–3:** 120 models. About 1.5–2 h.
   - (c) **5 draws × seeds 1–5:** 100 models. About 1–1.5 h.
3. **Rule 13 retraining.**
   - (a) **Retrain the deduplicated GRU** on the same electrode draws and their matched controls, with the same draws and seeds as choice 2: +100 models at (2a), +60 at (2b), +50 at (2c).
   - (b) **Silenced and dropout conditions only for rule 13** (no new models), with retraining stated as a gap.
4. **Fractions.**
   - (a) **10/25/50/75/90% of electrodes**, 10 draws each, as the unit-loss runs.
   - (b) **Add 100%-of-one-array as a structured case:** every M1 electrode, or every PMd electrode. This overlaps H2 / channel_loss_structured; descriptive only.
