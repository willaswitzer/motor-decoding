# H6 delay-period target decoding (Experiment B) — v2

Frozen once cited (decision log 2026-11-08). Replaces v1 (frozen, unchanged) before any phase B run. Why: (1) rate matching cannot equalize M1 and PMd firing rates on day 0 (see `docs/specs/h3-per-area-protocol-v2.md`), so Part 2 uses symmetric thinning; (2) the frozen 12.5% chance understates the trivial baseline: the majority-class rate over the included trials is 14.8% (27 of 182).

**Hypothesis (plan, H6):** "The reach target can be decoded from delay-period activity before the hand moves, and PMd carries more target information per unit than M1 during the delay, the reverse of hypothesis 3."

**Data:** day 0, bin-end labels, rewarded trials. **Evaluation:** item 9's blocked 5-fold CV folds (`experiments/folds.py`), with predictions pooled over all trials.

**Delay window (primary):** from the first bin starting at or after target onset + 200 ms, up to and not including the go bin, to exclude the visual response to target onset. **Secondary:** from the first bin starting at or after target onset to the go bin. A trial whose primary window is empty is excluded and counted. **Features:** mean rate per unit over the window, from raw spike counts.

**Decoders:** multinomial logistic regression (L2; C chosen on each fold's validation trials by accuracy over {1e-3, …, 1e3}, ties to the smaller C, refit on the training trials) and a small GRU classifier over the window's bins (hidden size from {16, 32, 64} chosen per fold on validation accuracy with seed 0; seeds 1–5 reported; AdamW, lr 1e-3, weight decay 1e-2, batch 16, up to 300 epochs, early stopping on validation loss with patience 30). 8 classes.

**Kinematic control:** the same classifiers on hand velocity over the same window (logistic regression: mean vx and vy; GRU: the velocity sequence). The number of trials whose maximum speed in the window exceeds 5 cm/s is reported.

**Part 1 — target decodable before movement:** the bar is max(12.5% chance, the majority-class rate (14.8%), the kinematic control's accuracy for the same decoder); all three are reported side by side. Supported if, for logistic regression or the GRU, the lower end of the 95% trial-bootstrap CI (2,000 resamples of trials, pooled CV predictions; GRU: seed-mean) of all-unit neural accuracy is above the bar. Note: v1's bar of 12.5% chance understated the trivial baseline.

**Part 2 — PMd carries more target information per unit than M1 during the delay:** item 13's v2 unit sets (`docs/specs/h3-per-area-protocol-v2.md`), with delay-period accuracy in place of movement-period R².
- **What each analysis answers:** thinned (primary; the verdict) = information per unit *at equal firing rate*; unmatched (secondary; always reported next to the verdict) = information per unit *as the units are*.
- **Thinned:** for draw j, both sets are that draw's thinned pairs (faster unit of each pair thinned to its partner's rate; fresh seed per draw, recorded; applied before training and testing). Effect = mean over draws of (accuracy_PMd(j) − accuracy_M1(j)); SE as item 13 v2 (paired per draw; seed term for the GRU only).
- **Unmatched:** 10 random 34-unit PMd draws vs all 34 M1 units, unthinned; effect = mean PMd draw accuracy − M1 accuracy, SE as item 13 v1.
- Logistic regression is primary and its thinned effect must exceed 2·SE; the GRU classifier is reported, not required. Unmatched: logistic regression, reported.

**H6 is supported only if both parts hold.**

**Implementation choices (fixed now):** features from raw counts, not the causal-smoothed rates (the smoothing kernel would carry pre-window spikes, including the visual response, into the window); fold membership is by trial and the bin purge is not used (every feature comes from the trial's own window); the all-units filter is refit per fold on its training bins; the Part 2 unit sets and their matching and thinning rates come from the Experiment A training bins (rates only, no labels; those bins include trials of folds 1–4); the GRU hidden size chosen per fold on all units is reused for the Part 2 sets; the secondary full window is scored with logistic regression only.

**Known limits, stated in advance:** one session; offline; sorted units; thinning changes the thinned units' spike statistics; 2·SE is a noise screen with no minimum effect size.
