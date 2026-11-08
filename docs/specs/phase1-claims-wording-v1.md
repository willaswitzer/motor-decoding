# Phase 1 claims: wording to use before items 9/11/34 (bootstrap CIs, blocked CV)

Fixed 2026-11-08 (phase-1 review, question 1). Frozen once cited; a change is a new version.

- **H1:** "On one session (28 test trials), plain deep decoders lost more of their accuracy than a Kalman filter when half the units silently read zero (GRU kept 24% of its clean R², Kalman 47%); channel-dropout training kept 68%. The decision rule was written after seeing seeds 0–4, and the uncertainty shown covers training seeds and draws, not test-trial sampling."
- **Ranking:** state only "both deep decoders beat both linear decoders on this session." Do NOT claim GRU > Transformer until the CIs exist; the 0.05 gap is within plausible trial-sampling noise.
- **H2:** "No detectable effect of bank loss beyond random loss within the same array on one session; underpowered to rule out a modest effect." Never "bank loss doesn't matter."
- **Everything:** day 0 only. No claim about other days or monkeys until Experiment E or backlog item 15.
- **Known confound:** the test set is the last 15% of the session by time, so within-session nonstationarity is confounded with decoder differences. Blocked CV (item 9) addresses both; its folds must be contiguous in time.
