# H3 per-area decoding protocol (backlog item 13) — v1

Frozen once cited (decision log 2026-11-08, after Willa confirmed the operational choices). Fixed before any per-area result.

**Hypothesis (pre-registered H3):** M1 units carry more velocity information per unit than PMd units; decoding from M1 alone gives higher R² per unit used than decoding from PMd alone. Scope: **movement-period velocity only**. H6 predicts the opposite for delay-period target information (PMd more informative), so H3 makes no claim about the delay period.

**Data:** day 0, bin-end labels, the Experiment A splits (70/15/15 by trial, in time order), units passing the 0.5 Hz training-bin filter (34 M1, 66 PMd).

**Unit sets (N = 34 each):**
- M1: all 34 M1 units.
- PMd, rate-matched (primary): 10 draws. For each draw, the 34 M1 units are visited in random order; each takes a PMd unit chosen uniformly among the 3 unused PMd units nearest in log training-bin firing rate. Draws use a fixed seed, are shared across decoders and seeds, and are generated before any decoder is trained. The rate distributions and a two-sample KS statistic (M1 vs each draw) are reported.
- PMd, unmatched (secondary): 10 draws of 34 PMd units uniformly at random (separate fixed seed).

**Decoders:** the four Experiment A decoders, Wiener, Kalman, GRU and Transformer (dropout variants are robustness variants, not information measures), retrained from scratch on each unit set. Wiener and Kalman are re-selected on validation separately for each unit set (M1, and each PMd draw) over Experiment A's grids (Wiener: lags {25, 30, 40} × α {1e2 … 1e7}; Kalman: state pva, lag {0, 2, 4, 6} × q_scale {0.01, 0.03, 0.1, 1} × r_shrink {0, 0.5}), because settings tuned for 100 units are not fair at 34. The deep decoders keep Experiment A's selected settings (GRU hidden 256; Transformer d_model 64), seeds 1–5 (seed 0 is the selection seed, frozen rule 9). Wiener and Kalman: one deterministic fit per unit set.

**Metric:** test R² on movement-period bins (true speed > 10 cm/s; primary); full-trial test R² (secondary).

**Effect and SE (per decoder):** For seed s, d_s = R²_M1(s) − mean over the 10 PMd draws of R²_PMd(s, draw). Effect = mean of d_s over seeds. SE = sqrt(var_draws / n_draws + var_seeds(d_s) / n_seeds), where var_draws is the per-seed sample variance (ddof = 1) of the PMd draw R², averaged over seeds, and var_seeds uses ddof = 1 (0 for Wiener and Kalman). The draw term is not divided by n_seeds because the draws are shared across seeds and decoders.

**Decision rule:** H3 is supported if the effect exceeds 2·SE for at least 3 of the 4 decoders, using rate-matched PMd subsets (primary). Otherwise H3 is not supported. Unmatched subsets and full-trial R² are reported without a verdict. Effects at or below 2·SE are not positive.

**Known limits, stated in advance:** one session; offline; sorted units; 2·SE is a noise screen, not a significance test, and there is no minimum effect size (known weakness of this rule family, decision log 2026-11-08).
