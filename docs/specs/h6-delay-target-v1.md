# H6 delay-period target decoding (Experiment B) — v1

DRAFT, not yet cited: frozen once a decision-log entry cites it with its SHA-256, after Willa approves. No phase B run happens before that; H6 is then added to the README, dated.

**Hypothesis (plan, H6):** "The reach target can be decoded from delay-period activity before the hand moves, and PMd carries more target information per unit than M1 during the delay, the reverse of hypothesis 3."

**Data:** day 0, bin-end labels, rewarded trials, the Experiment A splits (70/15/15 by trial, in time order), units passing the 0.5 Hz training-bin filter. **Delay window:** for each trial, bins from target onset (`target_on_time`) up to, not including, the go bin. **Features:** spike counts summed over the delay window per unit (‡ or the mean rate per unit; see the choices below).

**Decoders (plan, Experiment B):** regularized multinomial logistic regression (L2, strength chosen on validation) and a small GRU classifier over the delay-window bins (size chosen on validation with seed 0; seeds 1–5 reported). 8 classes; chance = 12.5%.

**Part 1 — target decodable before movement:** supported if, for at least one decoder, test accuracy using all units exceeds chance by its CI: the lower bound of a 95% bootstrap CI over test trials (‡ 2,000 resamples of trials) is above 12.5%.

**Part 2 — PMd carries more target information per unit than M1 during the delay:** item 13's protocol (`docs/specs/h3-per-area-protocol-v1.md`, once frozen): N = 34, all M1 units vs 10 rate-matched 34-unit PMd draws (unmatched draws secondary), the same draws, effect and SE definitions, with delay-period test accuracy in place of movement-period R². Effect = PMd draw mean minus M1 (sign reversed relative to H3). Supported if the effect exceeds 2·SE for ‡ both decoders.

**H6 is supported only if both parts hold.**

**Known limits, stated in advance:** one session; 28 test trials (about 3–4 per target), so the bootstrap CI is wide; blocked CV (item 9) is scheduled before phase B and its folds can replace the single test block (‡ decide before the run); 2·SE is a noise screen with no minimum effect size.
