# H3 per-area decoding protocol (backlog item 13) — v2

Frozen once cited (decision log 2026-11-08). Replaces v1 (frozen, unchanged) before any per-area result. Why: on day 0 M1 units fire much faster than PMd units (training-bin median 4.7 vs 1.4 Hz; 12 of 34 M1 units fire faster than the fastest PMd unit, 7.7 Hz), so v1's nearest-rate matching leaves the matched draws far apart (KS ≈ 0.35 in every draw) and biases the comparison toward M1.

**Hypothesis (pre-registered H3):** M1 units carry more velocity information per unit than PMd units; decoding from M1 alone gives higher R² per unit used than decoding from PMd alone. Scope: **movement-period velocity only** (H6 covers the delay period).

**Data:** day 0, bin-end labels, the Experiment A splits (70/15/15 by trial, in time order), units passing the 0.5 Hz filter on the Experiment A training bins (34 M1, 66 PMd).

**What each analysis answers:**
- **Thinned (primary; the verdict):** information per unit *at equal firing rate*.
- **Unmatched (secondary; always reported next to the verdict):** information per unit *as the units are* (firing rate is part of what a unit carries).

**Unit sets (N = 34 each):**
- Pairs: 10 draws. For each draw, the 34 M1 units are visited in random order; each takes a PMd unit chosen uniformly among the 3 unused PMd units nearest in log training-bin firing rate (fixed seed; `experiments/unit_sets.py`). Each M1 unit and its PMd partner form a pair.
- **Thinned (primary):** in each pair, whichever unit fires faster (training-bin rate) is thinned down to its partner's rate: every spike count c in every bin of the session is replaced by Binomial(c, r_slow / r_fast). The thinning seed is fresh per draw (THINNING_SEED_BASE + draw index, recorded with the results), so thinning noise varies across draws and lands in the draw SE. Thinning is applied before training and testing: decoders train and are scored on thinned data. Within a draw, the M1 set and the PMd set are both the thinned units of that draw's pairs.
- **Unmatched (secondary):** 10 draws of 34 PMd units uniformly at random (separate fixed seed), unthinned, against all 34 M1 units unthinned.
- Reported: rate distributions and a two-sample KS statistic of log rate (M1 vs each draw), before and after thinning.

**Decoders:** the four Experiment A decoders, Wiener, Kalman, GRU and Transformer, retrained from scratch on each unit set. Wiener and Kalman are re-selected on validation separately for each unit set over Experiment A's grids (Wiener: lags {25, 30, 40} × α {1e2 … 1e7}; Kalman: state pva, lag {0, 2, 4, 6} × q_scale {0.01, 0.03, 0.1, 1} × r_shrink {0, 0.5}). The deep decoders keep Experiment A's selected settings (GRU hidden 256; Transformer d_model 64), seeds 1–5 (seed 0 is the selection seed, frozen rule 9).

**Metric:** test R² on movement-period bins (true speed > 10 cm/s; primary); full-trial test R² (secondary).

**Effect and SE (thinned, per decoder):** for seed s and draw j, e_sj = R²_M1(s, j) − R²_PMd(s, j) (the same draw's thinned M1 and PMd sets). d_s = mean over draws of e_sj; effect = mean of d_s over seeds. SE = sqrt(var_draws / n_draws + var_seeds(d_s) / n_seeds), where var_draws is the per-seed sample variance (ddof = 1) of e_sj over draws, averaged over seeds, and var_seeds uses ddof = 1 (0 for Wiener and Kalman). The draw term is not divided by n_seeds because the draws are shared across seeds.
**Effect and SE (unmatched, secondary):** as v1: d_s = R²_M1(s) − mean over draws of R²_PMd(s, j); var_draws is the per-seed variance of the PMd draw R².

**Decision rule:** H3 is supported if the thinned effect exceeds 2·SE for at least 3 of the 4 decoders. Otherwise H3 is not supported. The unmatched result is always reported next to the verdict, without one. Effects at or below 2·SE are not positive.

**Implementation choices (fixed now):** unit sets and the rates used for matching and thinning come from the Experiment A training bins (labels are never used); thinning uses the same training-bin rates as the matching.

**Known limits, stated in advance:** one session; offline; sorted units; thinning changes the thinned units' spike statistics; 2·SE is a noise screen with no minimum effect size.
