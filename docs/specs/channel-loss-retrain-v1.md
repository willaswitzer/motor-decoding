# Experiment D fix: retraining on surviving units (the channel-loss upper bound) — v1

DRAFT for Willa's review (2026-11-09; not cited, so not frozen; nothing has been run). Plan: `docs/plan.md:74` (Experiment D fixes; moved to phase 2 by the 2026-11-08 plan change). Slug: `channel_loss_retrain` (added to the manifest's D row when the spec is frozen). Descriptive: no hypothesis covers retraining, so no verdict; H1 and H2 are not re-decided.

**Question.** When a known set of units is lost, how much accuracy can be recovered by refitting each decoder on the units that survive, compared with leaving the trained decoder in place (dead units read zero, or are filled with their training mean) or with channel-dropout training? Retraining is the upper bound for any fix that keeps the decoder and only knows which units are dead.

**Data and split (as channel_loss_random, Experiment A):** monkey M, day 0, bin-end labels; 70/15/15 split by trial in time order (127 / 27 / 28 trials); the 100 units that pass the 0.5 Hz filter on training bins; causal 50 ms half-Gaussian smoothing; test scored on the 28-trial block with the 500-bin warm start.

**Loss sets.** Exactly channel_loss_random's random draws: loss fractions 10, 25, 50, 75, 90% of the 100 units, 10 draws per fraction, from the DRAW_SEED sequence, shared by every decoder and every fix. Survivors = the 100 units minus the draw. No re-filtering of survivors.

**Conditions per decoder, per draw (same test bins):**
1. **Silenced, zeroed** (existing; channel_loss_random rows): the all-unit model, dead units read zero.
2. **Silenced, imputed** (existing): dead units filled with their training mean (the decoder is told).
3. **Channel-dropout training, zeroed** (existing; GRU+dropout and Transformer+dropout only).
4. **Retrained on survivors (new):** the same decoder class at its Experiment A settings, refit on the training trials using only the surviving units (Wiener 40 lags α 1e5; Kalman PVA lag 2, q 0.1, r_shrink 0.5; GRU hidden 256; Transformer d_model 64; plain, no channel dropout; early stopping on the validation trials as in Experiment A). Settings are NOT re-selected per draw (budget); stated as a limit, since fewer inputs could favour other settings, so the retrained numbers may understate the true upper bound.

**Seeds.** Deep decoders: seeds 1–5 (seed 0 never reported, frozen rule 9); linear decoders deterministic (one fit per draw).

**Reported (descriptive):**
- R² and kept fraction (lossy R² / the same seed's clean all-unit R²) against fraction lost, one curve per decoder and condition: the plan's figure.
- Recovery by retraining, per decoder and fraction: retrained − silenced-zeroed and retrained − silenced-imputed (paired per draw; SE as channel_loss_random's compare: draw variance / 10 + seed variance / 5).
- **Share of the gap closed by channel-dropout training:** (dropout-zeroed − plain-zeroed) / (retrained − plain-zeroed), per deep decoder and fraction, from seed- and draw-averaged R²; reported only where the denominator exceeds its 2·SE.
- At 50% loss (H1's level): 95% trial-bootstrap CIs (2,000 resamples of the 28 test trials; coverage gate 0.946) for retrained − silenced-zeroed and retrained − dropout-zeroed.

**Rule 13 (without duplicates):** at 50% loss only (the headline level): random draws (same seed sequence) from the 92 units without the 8 duplicate PMd units; retrained GRU (seeds 1–5) and linear decoders on the survivors, compared with Experiment F's deduplicated GRU and GRU+dropout (already cached) silenced on the same draws. No Transformer rule-13 line (no deduplicated all-unit Transformer exists; training one would add 5 models; open choice 3).

**Cache and gates.** New deep models are cached with an input spec naming the unit set `{"kind": "surviving units", "loss_frac": p, "draw": k, "experiment": "channel_loss_retrain"}` (plus "deduplicated": true for rule 13). Before any number is read: a cache gate (`tests/test_channel_loss_retrain_cache.py`, both ways: every requested model cached and loading, no extra models of this experiment), the cache-wiring gate taught the new unit set, and the full suite (rule 12). The silenced and dropout conditions are re-scored from cached models and must reproduce `results/channel_loss_random_draws.csv` to 4 decimals (stop on mismatch).

**Runtime (estimate).** GRU training measured at 23–58 s per model (Experiment F's rule-13 models); the transformer not measured, assumed 2–3× that. Full grid: 5 fractions × 10 draws × 5 seeds × 2 deep decoders = 500 models, about 7–10 h; rule 13 adds 50 GRUs (about 0.5 h). Linear refits: seconds each.

**Outputs.** `results/channel_loss_retrain_draws.csv` (per decoder, seed, fraction, draw, condition: R²), `results/channel_loss_retrain_summary.csv`, `figures/channel_loss_retrain.png`, from `experiments/channel_loss_retrain.py`.

**Known limits, stated in advance.** Offline; one session; sorted units silenced, not electrodes failing (electrode-level loss is item 16, next); retraining assumes the dead set is known and that a full training set is available on the surviving units (a same-session recalibration), so it is an upper bound for a fixed decoder, not what an online recalibration with little data would reach; settings not re-selected (above); the test block is the last 15% of the session.

**Open choices for Willa (before freezing):**
1. **Grid size:** (a) full grid, 500 models, ~7–10 h; (b) all fractions with seeds 1–3 (300 models, ~4–6 h); (c) the full 10 draws × 5 seeds at 50% only plus 3 draws × seeds 1–3 at the other fractions (~172 models, ~2.5–3.5 h).
2. **Structured loss:** random loss only (as above), or also retrain on survivors of the bank and whole-array losses from channel_loss_structured (whole-M1 / whole-PMd retraining overlaps item 13's per-area models).
3. **Transformer rule-13 line:** skip (as above) or train 5 deduplicated all-unit Transformers plus their 50%-loss retrains.
4. **Settings re-selection:** keep Experiment A settings (as above), or re-select Wiener α and lags per fraction on validation (cheap for linear decoders; deep sizes stay fixed).
