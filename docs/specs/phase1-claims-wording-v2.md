# Phase 1 claims: wording to use before items 9/11/34 (bootstrap CIs, blocked CV) — v2

Fixed 2026-11-08 (phase-1 review, questions 1-3). Replaces v1 (adds the Kalman and absolute-R² items). Frozen once cited; a change is a new version.

- **H1:** "On one session (28 test trials), plain deep decoders lost more of their accuracy than a Kalman filter when half the units silently read zero (GRU kept 24% of its clean R², Kalman 47%); channel-dropout training kept 68%. The decision rule was written after seeing seeds 0–4, and the uncertainty shown covers training seeds and draws, not test-trial sampling."
- **Ranking:** state only "both deep decoders beat both linear decoders on this session." Do NOT claim GRU > Transformer until the CIs exist; the 0.05 gap is within plausible trial-sampling noise.
- **H2:** "No detectable effect of bank loss beyond random loss within the same array on one session; underpowered to rule out a modest effect." Never "bank loss doesn't matter."
- **Everything:** day 0 only. No claim about other days or monkeys until Experiment E or backlog item 15.
- **Known confound:** the test set is the last 15% of the session by time, so within-session nonstationarity is confounded with decoder differences. Blocked CV (item 9) addresses both; its folds must be contiguous in time.
- **Kalman baseline:** "The Kalman filter uses the standard PVA state, was tuned on validation, and its implementation is verified on simulated data; it still scores below a no-neural task-structure template on this session, consistent with the limits of a linear-Gaussian model on this task. H1's fragility result holds against both Kalman and Wiener." Nothing run tests the cause.
- **Absolute test R²:** report every absolute test R² as "on the final 15% of the session" until blocked CV (item 9) gives a whole-session estimate. The test block has less hold time and higher velocity variance than validation (checks/split_difficulty.json), which raises full-trial R² without easier reaches. Comparative claims (H1, deep > linear, template floor) are unaffected: every decoder is scored on the same bins.
