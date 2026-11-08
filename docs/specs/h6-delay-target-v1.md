# H6 delay-period target decoding (Experiment B) — v1

Frozen once cited (decision log 2026-11-08, after Willa's approval). Fixed before any phase B run; H6 is added to the README, dated, at the same time.

**Hypothesis (plan, H6):** "The reach target can be decoded from delay-period activity before the hand moves, and PMd carries more target information per unit than M1 during the delay, the reverse of hypothesis 3."

**Data:** day 0, bin-end labels, rewarded trials, units passing the 0.5 Hz training-bin filter. **Evaluation:** the blocked-CV folds of item 9 (time-contiguous; defined and frozen in item 9's spec before any H6 run), with predictions pooled over all trials; 28 test trials (one target has a single trial) are too few for 8 classes.

**Delay window (primary):** from target onset + 200 ms up to, not including, the go bin, to exclude the visual response to target onset. **Secondary:** the full window from target onset to the go bin. A trial whose primary window is empty is excluded and counted. **Features:** mean rate per unit over the window (equalizes delay lengths).

**Decoders:** regularized multinomial logistic regression (L2, strength chosen on validation within each training fold) and a small GRU classifier over the window's bins (size chosen on validation within the training data with seed 0; seeds 1–5 reported). 8 classes; chance = 12.5%.

**Kinematic control (fixed now):** the same classifiers on hand velocity over the same window (logistic regression: mean vx and vy; GRU: the velocity sequence). The number of trials whose maximum speed in the window exceeds 5 cm/s is reported.

**Part 1 — target decodable before movement:** supported if, for logistic regression or the GRU, the lower bound of the 95% bootstrap CI (2,000 resamples of trials, pooled CV predictions) of all-unit neural accuracy is above BOTH chance (12.5%) and the kinematic control's accuracy for the same decoder.

**Part 2 — PMd carries more target information per unit than M1 during the delay:** item 13's protocol (`docs/specs/h3-per-area-protocol-v1.md`): N = 34, all M1 units vs 10 rate-matched 34-unit PMd draws (unmatched draws secondary), the same draws and SE definition, with delay-period accuracy in place of movement-period R². Effect = PMd draw mean minus M1. Logistic regression is primary and must exceed 2·SE; the GRU classifier is reported, not required (127 training trials is thin for it).

**H6 is supported only if both parts hold.**

**Known limits, stated in advance:** one session; offline; sorted units; 2·SE is a noise screen with no minimum effect size.
