# Retraining on surviving units: replication on monkeys C and T — v1 (DRAFT, not frozen, nothing run)

Drafted 2026-11-10 for Willa's review. Queued after the impulse-response test (no overlapping runs). Frozen only after Willa's OK and a decision-log entry ("Retrain replication: spec frozen"). Slug: `replication_retrain`. Descriptive replication of the monkey M retrain run's 50% result (`docs/specs/channel-loss-retrain-v1.md`; report `docs/overnight-report-2026-11-10.md`) with a replication criterion fixed here. H1 and H2 are not re-decided.

**Limits, up front (Willa):**
- One session per monkey, about 24 test trials each (the coverage gate at 24 trials is 0.936, `checks/bootstrap_coverage_24.json`).
- Monkey C is M1 only: 68 units, 59 without duplicates.
- Monkey T is mostly PMd: 4 M1 and 53 PMd units, 53 without duplicates.
- So the arrays differ from monkey M's (M1 and PMd), and the replication tests the effect on different areas as well as different animals.
- Offline; sorted units; cursor velocity; random unit loss only.

**Question.** On monkey M at 50% random unit loss, retrained-on-survivors > channel dropout 0.5 > zeroed for both deep decoders, and dropout closed about 70% of the zeroed→retrained gap. Does that ordering hold on C and T?

**Sessions and data:** item 15's sessions (`checks/item15_session_selection.json`): C 2013-10-03, T 2013-08-21.
- Each session's own Experiment A split (70/15/15 by trial in time order), the 0.5 Hz filter, causal 50 ms smoothing, bin-end labels.
- Test scored on each session's test block with the 500-bin warm start, as item 15's H1.

**Loss sets.**
- Exactly item 15's H1 draws: `default_rng(DRAW_SEED = 1234)` consumed over the pool fraction by fraction, the 50% draws used, 10 draws. The zeroed condition therefore reproduces item 15's H1 numbers (gate below).
- Rule 13: the same scheme over the deduplicated pool, as item 15's rule-13 H1.

**Conditions** (per monkey, per draw):
1. **Zeroed:** item 15's all-unit plain models, lost units set to 0 (cached).
2. **Imputed:** the same models, lost units set to their training mean (cached).
3. **Channel dropout 0.5:** item 15's GRU+dropout and Transformer+dropout, zeroed (cached).
4. **Retrained on survivors (new):**
   - **Deep:** GRU and Transformer at item 15's selected sizes (C: GRU 512, Transformer 128; T: GRU 256, Transformer 128), plain, Experiment A training otherwise; seeds 1–3.
   - **Linear:** Wiener and Kalman (PVA) re-selected on validation over Experiment A's grids with frozen rule 10 (`per_area.select_with_rule10`), then refit on the survivors (choice 1 below).

**Grid and model count:**
- Deep retrained, all units: 10 draws × seeds 1–3 × {GRU, Transformer} × 2 monkeys = **120 models**.
- Rule 13: GRU only, 10 draws × seeds 1–3 × 2 monkeys = **60 models**.
- **180 new deep models in total.** Base, dropout and deduplicated models are reused from item 15's cache.
- Zeroed, imputed and dropout conditions use seeds 1–3, so every comparison is paired by seed (item 15 cached seeds 1–5; seeds 4–5 are not used here).

**Kept fraction:** R² ÷ the same decoder's own all-unit clean R² (seed-matched), as on monkey M. The dropout models use their own clean R².

**Replication criterion (fixed now, before any number; Willa):**
- "Replicates" in a monkey if, for **both** GRU and Transformer:
  - retrained − dropout > 0, and
  - dropout − zeroed > 0,
  - each on R² (as the monkey M tables), paired per draw and seed, with its **joint trial × draw 95% interval above 0**.
- Joint interval: 2,000 resamples of the test trials (`bootstrap.resample_counts`, seed 0), each with a draw resample (10 with replacement, `default_rng(RESAMPLE_SEED + 2)`) shared by every seed, decoder and condition; seeds averaged.
- The headline is "replicates in k of 2".
- **Rule 13 line** (GRU only, not deciding): the same two differences for the deduplicated GRU, with the same interval.

**Share of the gap closed by dropout (descriptive):**
- (dropout − zeroed) / (retrained − zeroed) in R², per monkey and deep decoder, with its joint-bootstrap interval (the ratio recomputed in each resample).
- Reported only where the denominator's interval lies above 0.
- Shown next to monkey M's values (GRU 0.69, Transformer 0.70; rule 13 GRU 0.75).
- Option (choice 3 below): recompute monkey M's ratio with the same joint interval from its cached models, so the three monkeys are on one footing (post hoc for M, descriptive).

**Also reported (descriptive):**
- Kept fractions per condition.
- Retrained − imputed.
- Linear decoders' retrained − zeroed.
- The fragility order under retraining (on M: GRU > Transformer > Wiener > Kalman).

**Gates:**
1. **Before training:** the script's 180 requests equal the cache gate's independently rebuilt requests (`tests/test_replication_retrain_cache.py`). Item 15's cache gate (`tests/test_replication_cache.py`) is taught to leave the new unit set (`"experiment": "replication_retrain"`) to the new gate, so the new models do not count as extras there.
2. **After training:** the rule-12 full suite (logged in `scratch/suite-logs/`).
3. **Before any number is read:** the new cache gate (both ways), item 15's cache gate and `tests/test_model_cache.py`.
4. **Reproduction during scoring** (stop on mismatch):
   - zeroed and dropout kept-fraction differences against Kalman reproduce item 15's committed H1 values (`results/replication.csv`, "H1 kept fraction …") within the stored precision;
   - clean R² reproduces item 15's clean test R² (seed-mean, within 5e-5 on seeds 1–5).

**Runtime (estimate):**
- 180 models. C's GRU is 512 wide; Transformers are about 2–3× a GRU.
- Roughly 3–4 h of training, plus the suite (~8 min).
- Linear re-selection: minutes per draw.
- Scoring and bootstrap: about 15 min.

**Outputs** (from `experiments/replication_retrain.py`):
- `results/replication_retrain_draws.csv`
- `results/replication_retrain_summary.csv`
- `results/replication_retrain_selection.json`
- `figures/replication_retrain.png`

**Known limits, stated in advance:** as above, plus:
- Retraining assumes a known lost set and a full same-session training set (an upper bound).
- Deep settings are item 15's, not re-selected on survivors.
- Seeds 1–3 only.
- No Transformer rule-13 line.

**Open choices for Willa:**
1. **Linear re-selection: per draw (as written in your message) or per fraction?** Monkey M's retrain run selected once per fraction, by the mean validation R² over that fraction's 10 draws. Per draw differs from M's design, and per fraction matches it ("same design as monkey M"). **Recommended: per fraction, for comparability with M.**
2. **Paired seeds 1–3 for the zeroed, imputed and dropout conditions** (proposed, so every comparison is paired), or seeds 1–5 for those conditions with only the retrained arm on 1–3?
3. **Recompute monkey M's gap-closed share with the joint interval** (post hoc for M, scoring only, about 5 min)? Recommended: yes.
