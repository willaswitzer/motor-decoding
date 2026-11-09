# H1 under blocked CV (robustness check before any write-up) — v1

Frozen once cited (decision log 2026-11-09), before any H1-CV run; drafted 2026-11-08 during the item 13 run, outside the repo, and committed after it. The frozen H1 verdict stays on the Experiment A block (final 15% of the session); this check reports how H1's measures behave over the whole session and does not re-decide it.

**Question:** do the H1 comparisons (plain deep decoders lose more of their clean R² than Kalman under 50% zeroed random loss; channel-dropout decoders do not) hold when every trial is a test trial once?

**Data and folds:** day 0, bin-end labels; item 9's blocked 5-fold CV folds (`experiments/folds.py`: contiguous folds, 27-trial validation block next to the test fold, 1.2 s purge, excluded and held-out masks).

**Decoders per fold:** Wiener and Kalman at Experiment A's settings (refit per fold with the held-out guard); GRU and Transformer: the item-9 fold models (cached, seeds 1–5); GRU+dropout and Transformer+dropout: trained now per fold with the same masks and Experiment A's dropout settings (per-chunk rate ~U(0, 0.5), dead units zeroed), seeds 1–5 (50 new models). Unit filter and z-scoring per fold, on its training bins.

**Loss:** 50% of the fold's own filtered units, zeroed (their smoothed-rate features set to 0, i.e. silent, as in the frozen H1 measure), 10 draws per fold, drawn independently per fold with seed DRAW_SEED + k (fold k) from that fold's units. Scoring as the frozen H1 path: prediction from 500 bins before the fold's first test bin (from bin 0 when fewer exist), test-fold bins scored.

**Measures:** kept fraction = R² with the units lost / the same model's clean R² (same scoring path), per seed and draw; clean R² from the same path.

**Per fold (descriptive):** the frozen H1 rule applied exactly as on the Experiment A block (accuracy part: every plain deep decoder's clean R² − Kalman's > 2·SE; plain part: every plain deep decoder's kept fraction − Kalman's < −2·SE; dropout part: every dropout decoder's kept fraction − Kalman's > −2·SE; the frozen SE = sqrt(var_draws / n_draws + var_seeds / n_seeds), draw term not divided by n_seeds). Reported as "holds in k/5 folds", per part.

**Pooled (the whole-session check):** for seed s and draw index j, the lossy predictions of the 5 folds (each fold's own draw j) are concatenated over all 182 trials and scored once; kept fraction = pooled lossy R² / pooled clean R². The frozen rule and SE are applied to these pooled values (draw j is a composite of five independent per-fold subsets). Stated as "H1's comparisons hold / do not hold over the whole session".

**Trial-bootstrap CIs (pooled, 182 trials, 2,000 resamples; `experiments/bootstrap.py`):** on the pooled kept-fraction differences vs Kalman for plain GRU, plain Transformer, GRU+dropout and Transformer+dropout. Per resample: each side's kept fraction = mean over seeds and draws of (lossy R² / clean R²) on the resampled trials; difference = decoder − Kalman. Reported next to the pooled 2·SE outcome; they do not re-decide it. Conditional on the trained fold models (fold-model variability is not in them; the per-fold range is given next to each).

**Outputs:** results.csv rows (experiment "h1_blocked_cv"), results/h1_blocked_cv_draws.csv (per fold, decoder, seed, draw: clean and lossy R²), results/h1_blocked_cv_summary.csv (per-fold and pooled rule parts, CIs). The run adds 50 models, so frozen rule 12's hook runs the suite afterwards.

**Runtime:** about 30 min of training plus about 1,100 predictions (about 15 min).

**Known limits, stated in advance:** one session; offline; sorted units; in-distribution loss (random units, zeroed, as in training); per-fold draws differ, so a pooled "draw" pairs unrelated subsets; the pooled CIs are conditional on the fold models.
