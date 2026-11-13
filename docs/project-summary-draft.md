# Motor decoding from monkey motor cortex: project summary (DRAFT for Willa's review, 2026-11-13)

**How to read this.**
- **Quotation marks:** every number in quotation marks is the frozen wording of claims v19 (`docs/specs/phase1-claims-wording-v19.md`, sha256 2e0629b7152f), quoted exactly.
- **Labels:** anything else that is quantitative is labelled *descriptive* or *post hoc*.
- **Scope:** all results are offline, from recorded data. "All results are offline: decoders replay recorded spikes and predict the recorded cursor velocity".

## What the project asks
Can a decoder read a monkey's intended movement from motor-cortex spikes, and how does that hold up when recording
channels fail, across days, and on a public benchmark?
- **Data:** public recordings (DANDI 000688, 000127 and 000953); mainly monkey M's center-out reaching session on day 0, with monkeys C and T, Han, and later days of M for specific questions.
- **Method:** every hypothesis was written down, with its decision rule, before its result was seen. Each is reported as supported, not supported or inconclusive, whatever the outcome.

## A. Which decoders work best
- Two linear decoders (Wiener, Kalman) against two deep ones (GRU, transformer).
- **Result:** "Both deep decoders beat both linear decoders in every one of 5 time-contiguous CV folds, on monkey M's session and on one session each of monkeys C and T".
- **Whole-session R² on monkey M:** "GRU 0.748 [0.729, 0.763]", "Wiener 0.545 [0.522, 0.566]", "Kalman 0.412 [0.392, 0.431]".
- A control showed the GRU's edge over Wiener is mostly nonlinearity rather than memory: "a feedforward network given exactly Wiener's input is indistinguishable from the GRU at this sample size (MLP − GRU +0.009 [−0.017, +0.038])".
- Figures: `figures/fig1_decoders.png`, `figures/mlp_control.png`.

## D. Channel loss, and what fixes it
- **H1:** "plain deep decoders kept less of their clean R² than a Kalman filter when half the units silently read zero (GRU 24%, Kalman 47%; channel-dropout training 68%)", and "H1 replicates in 2 of 2 additional monkeys under its frozen rule".
- **H2:** "No detectable effect of bank loss beyond random loss within the same array on one session."
- **Retraining** on the surviving units recovers most of the loss: "GRU 0.86 / 0.67 / 0.24" (kept fraction retrained / dropout-trained / zeroed). The retraining comparison "replicates in 2 of 2 additional monkeys under a criterion fixed in advance".
- **Corruptions** (descriptive): "the worst undetected corruptions were a unit stuck high and added Poisson spikes at twice the unit's SD".
- **Why dropout training helps** (descriptive): it makes the GRU rely more evenly on its units ("the participation ratio of per-unit sensitivity rises from 80 of 100 units (plain) to 88–90 at every dropout rate"). It does not make the GRU integrate longer: that prediction "is not supported".
- Figures: `figures/fig4_channel_loss.png`, `figures/fig4b_robustness.png`, `figures/channel_loss_retrain.png`, `figures/replication_retrain.png`, `figures/electrode_loss.png`, `figures/channel_corruption.png`, `figures/dropout_sweep.png`, `figures/dropout_mechanism.png`, `figures/impulse_response.png`.

## B, C, F. Dynamics, sensation, and what the decoders learned
- **B, population dynamics (descriptive):** "jPCA finds rotational structure: the skew-symmetric share of the linear dynamics is 0.86 for all units and 0.84 for M1, above all 100 tensor-maximum-entropy surrogates".
- **H6 (planning):** "Part 1: target decodable from delay-period activity at 81% [76, 87] (logistic), well above a 36% bar set by a cursor-velocity control."
- **H3 (per area):** M1 units carry more velocity information per unit than PMd units, at equal firing rate. The rate confound and the as-recorded numbers are always reported with it (claims v19, H3).
- **H8:** "H8 is not supported under the frozen rule (held-out mean top-6 CCA 0.747 vs 0.8 bar)".
- **C, somatosensory area 2:** "H7 is supported under the frozen rule, with both qualifiers fixed in advance." Bump vs reach classifies at "0.96 [0.94, 0.98]", but "activity in the 100 ms before onset already classifies them (0.86 [0.82, 0.89]), so the result is confounded by task context".
- **F, interpretability (descriptive):** linear probes "read more task information from the trained GRU's hidden state than from an untrained GRU driven by the same spikes, for every variable tested".
- Figures: `figures/fig2_dynamics.png`, `figures/experiment_b_jpca.png`, `figures/experiment_b_timecourse.png`, `figures/fig3_area2.png`, `figures/interpretability.png`.

## E. Drift across days (19 later sessions of monkey M, up to 508 days)
- **H4:** "H4 is supported under the frozen rule (4 of 4 decoders): without recalibration, a day-0 decoder keeps less of its R² at days 462–508 than at days 14–32".
- **H5:** "H5 is inconclusive under the frozen rule: CCA alignment on the leading PCs recovers 0.61 [0.47, 0.73] of the late group's drop (PC Wiener), an interval that straddles the 0.5 bar".
- **Re-centering control (post hoc, descriptive):** "re-centering alone (moment matching on the same calibration bins, no alignment map) recovers 0.50 [0.35, 0.63]".
- Figures: `figures/drift_k_by_day.png`, `figures/drift_h5_recovery.png` (the re-centering control is labelled post hoc there).

## Item 28. Random-target reaching (descriptive)
- "On 6 random-target sessions, both deep decoders beat both linear decoders in every one of 5 blocked-CV folds in 6 of 6 sessions (the same without duplicates)."
- Against an oracle template that knows each reach's endpoint, "the GRU is ahead (trial CI above 0) in 6 of 6 sessions on all test trials".
- Figure: `figures/random_target.png`.

## FALCON benchmark (in progress; no test results yet)
- **The pre-registered test (P-F1):** FALCON M2 (monkey finger movements; held-out days 2–27 days after training). Three ways of handling drift, mirroring Experiment E, are tested against held-out data that only the benchmark's server sees:
  - (a) a fixed GRU;
  - (b) the same GRU with causal online normalization;
  - (c) the GRU fine-tuned on each new day's small calibration set.
- **The prediction**, written before training: the held-out R² orders (a) < (b) < (c), each step by at least 0.01.
- **Submissions:** one per arm, all reported.
- **Arm (d):** a stretch arm whose pieces are chosen only on training data, fixed before any test result. It is reported descriptively, outside the prediction.
- **Specs:** `docs/specs/falcon-m2-v1.md` to `-v3.md`.
- No number from FALCON is a result yet.

## Things NOT to say (claims v19's "never" items)
- "GRU > transformer" as a finding (no verdict on that pair).
- "bank loss doesn't matter".
- "~0 clean cost" for channel-dropout training.
- "damage tracks the mean shift" for the plain decoders.
- "corruption-augmented training is more robust" without naming the failure type.
- "a slow eigenvalue shows long integration", "dropout works by integrating longer", "dropout works by spreading reliance" (as a cause).
- "recurrence does not matter".
- What causes the cross-day drop (days and channel loss cannot be separated).
- "alignment recovers most of the drift".
- Item 28's "beats task structure (iii)" (uninformative on random-target sessions).
- Our all-bins R² next to a reach-only R² from another paper as if comparable.
- Any FALCON test-phase number before it exists, and the unverified NDT2 few-shot figure of 0.43 (not a v19 item; FALCON spec v3 bars it).

## Limits in one line
One session per monkey for most results, offline replay of recorded spikes (not closed-loop control), sorted units, and the cursor's velocity rather than the hand's.
