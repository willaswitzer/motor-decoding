# Experiment D fix: retraining on surviving units (the channel-loss upper bound) — v1

Fixed 2026-11-09 with Willa's choices (below), before anything was run; frozen once cited (decision log, "Retrain on surviving units: spec frozen"). Plan: `docs/plan.md:74` (Experiment D fixes; moved to phase 2 by the 2026-11-08 plan change). Slug: `channel_loss_retrain` (added to the manifest's D row when the spec is frozen). Descriptive: no hypothesis covers retraining, so no verdict; H1 and H2 are not re-decided.

**Question.** When a known set of units is lost, how much accuracy can be recovered by refitting each decoder on the units that survive, compared with leaving the trained decoder in place (dead units read zero, or are filled with their training mean) or with channel-dropout training? Retraining is the upper bound for any fix that keeps the decoder and only knows which units are dead.

**Data and split (as channel_loss_random, Experiment A):** monkey M, day 0, bin-end labels; 70/15/15 split by trial in time order (127 / 27 / 28 trials); the 100 units that pass the 0.5 Hz filter on training bins; causal 50 ms half-Gaussian smoothing; test scored on the 28-trial block with the 500-bin warm start.

**Loss sets (grid, Willa's choice c).** Exactly channel_loss_random's random draws (the DRAW_SEED sequence), shared by every decoder and every condition. At 50% loss (H1's level): all 10 draws, deep seeds 1–5. At 10, 25, 75 and 90%: the first 3 draws (0, 1, 2), deep seeds 1–3; every condition at those fractions is scored on the same draws and seeds, so comparisons stay paired. Survivors = the 100 units minus the draw. No re-filtering of survivors. Random loss only (Willa's choice 2).

**Conditions per decoder, per draw (same test bins):**
1. **Silenced, zeroed** (existing; channel_loss_random rows): the all-unit model, dead units read zero.
2. **Silenced, imputed** (existing): dead units filled with their training mean (the decoder is told).
3. **Channel-dropout training, zeroed** (existing; GRU+dropout and Transformer+dropout only).
4. **Retrained on survivors (new):** the same decoder class refit on the training trials using only the surviving units. Linear decoders (Willa's choice 4): Wiener lags and α, and Kalman (PVA) lag, q_scale and r_shrink, re-selected once per loss fraction on the validation trials over Experiment A's grids (Wiener lags {25, 30, 40} × α {1e2 … 1e7}; Kalman lag {0, 2, 4, 6} × q_scale {0.01, 0.03, 0.1, 1} × r_shrink {0, 0.5}), the criterion being the mean validation R² over that fraction's draws, with frozen rule 10 at grid edges (`per_area.select_with_rule10`). Deep decoders: Experiment A settings, fixed (GRU hidden 256; Transformer d_model 64; plain, no channel dropout; early stopping on the validation trials as in Experiment A); not re-selected, so the deep upper bound may be understated.

**Seeds.** Deep decoders: seeds 1–5 (seed 0 never reported, frozen rule 9); linear decoders deterministic (one fit per draw).

**Reported (descriptive):**
- R² and kept fraction against fraction lost, one curve per decoder and condition: the plan's figure. **Kept fraction, for every condition including retrained, uses as its denominator the ORIGINAL all-unit clean R² of the same decoder and seed** (Experiment A settings, all 100 units; for the dropout condition, the dropout model's own clean R²; for linear decoders, the Experiment A Wiener / Kalman), so retraining and silencing are on one scale.
- Recovery by retraining, per decoder and fraction: retrained − silenced-zeroed and retrained − silenced-imputed (paired per draw; SE as channel_loss_random's compare: draw variance / 10 + seed variance / 5).
- **Share of the gap closed by channel-dropout training:** (dropout-zeroed − plain-zeroed) / (retrained − plain-zeroed), per deep decoder and fraction, from seed- and draw-averaged R²; reported only where the denominator exceeds its 2·SE.
- At 50% loss (H1's level): 95% trial-bootstrap CIs (2,000 resamples of the 28 test trials; coverage gate 0.946) for retrained − silenced-zeroed and retrained − dropout-zeroed.

**Rule 13 (without duplicates):** at 50% loss only (the headline level): 10 random draws (same seed sequence, over 92 units) from the 92 units without the 8 duplicate PMd units; retrained GRU (seeds 1–5) and linear decoders (re-selected as above) on the survivors, compared with Experiment F's deduplicated GRU and GRU+dropout (already cached) and the Experiment A-settings linear decoders on the 92 units, silenced on the same draws; kept-fraction denominators are those 92-unit models' clean R². No Transformer rule-13 line (Willa's choice 3: no deduplicated all-unit Transformer exists, and none is trained); stated as a gap.

**Cache and gates.** New deep models are cached with an input spec naming the unit set `{"kind": "surviving units", "loss_frac": p, "draw": k, "experiment": "channel_loss_retrain"}` (plus "deduplicated": true for rule 13). Before any number is read: a cache gate (`tests/test_channel_loss_retrain_cache.py`, both ways: every requested model cached and loading, no extra models of this experiment), the cache-wiring gate taught the new unit set, and the full suite (rule 12). The silenced and dropout conditions are re-scored from cached models and must reproduce `results/channel_loss_random_draws.csv` to 4 decimals (stop on mismatch).

**Runtime (estimate).** GRU training measured at 23–58 s per model; the transformer not measured, assumed 2–3× that. Grid c: 100 deep models at 50% + 72 at the other fractions + 50 rule-13 GRUs = 222 models, about 3–4.5 h; linear re-selection minutes.

**Whole-array loss (descriptive reference, Willa's choice 2):** retraining after losing a whole array is not run here; item 13's per-area models (`results/per_area_effects.csv`: decoders trained on the 34 M1 units alone, and on 34-unit PMd draws) are cited next to the results as the nearest existing reference, descriptively. They are not the same quantity: item 13's PMd models use 34 of the 66 PMd units, not all of them.

**Outputs.** `results/channel_loss_retrain_draws.csv` (per decoder, seed, fraction, draw, condition: R²), `results/channel_loss_retrain_summary.csv`, `figures/channel_loss_retrain.png`, from `experiments/channel_loss_retrain.py`.

**Known limits, stated in advance.** Offline; one session; sorted units silenced, not electrodes failing (electrode-level loss is item 16, next); retraining assumes the dead set is known and that a full training set is available on the surviving units (a same-session recalibration), so it is an upper bound for a fixed decoder, not what an online recalibration with little data would reach; settings not re-selected (above); the test block is the last 15% of the session.

**Willa's choices (2026-11-09):** (1) grid c; (2) random loss only, item 13's per-area models cited for the whole-array case; (3) no Transformer rule-13 line, noted; (4) linear settings re-selected per loss fraction on validation with rule 10, deep settings fixed.
