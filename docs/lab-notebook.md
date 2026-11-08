# Lab notebook — motor-decoding

One entry per session. Format: research-standards §5.

## 2026-11-07 — Project organization, structured channel loss rerun, raw-bin sensitivity check
<!-- In progress; Did/Why/Learned are filled at session end. -->
- **Did:** (session in progress)
- **Why:** (session in progress)
- **Learned:** (session in progress)
- **Next:**
  - Report H3 from the structured-loss rerun's anywhere-random control. The old-script run already showed it: every M1 bank is worse than random loss of the same size, every PMd bank is better or tied, and whole-array M1 loss costs 0.19–0.42 R² more than random. Those rows came from an uncommitted script and were set aside in `scratch/`. The rerun reproduces them under the commit current when it starts (a4a57ed or later). H2 waits for the same-array control.
  - Next phase: B (dynamics + delay-period target decoding). Add H6 to README, dated, before any B run.
  - Open: `docs/plan.md` asks for joint position/velocity/acceleration decoding (6 outputs) in A. It also asks for two more fixes in D: retraining on surviving units, and latent-model imputation. Neither is built yet.
  - Open: bring `experiments/channel_loss_structured.py` (v2, from zip) and the rest of `decoders/rnn.py` up to research-code-standards after H2 is reported.
  - Open: README fixed-choices still says raw bins for deep decoders; dated rule-3 note pending (step 6).
  - Open: no `requirements.txt`; README's install line lists only dandi and pynwb (missing torch, numpy, matplotlib, pytest).
  - Backlog, recorded 2026-11-07; nothing starts until the current sequence ends (H2 commit -> gates 3-5 -> H2 rerun -> raw-bin check -> decision log):
    - Decision log at step 6: Wiener's 800 ms history stop was decided post hoc, before the grid rule existed. Limitations: dropout models reuse clean-data sizes; H1 is formally tested at 50% loss only, and the curves are descriptive.
    - Robustness (show Willa a plan first): (8) A: one extra seed per deep model, report seeds 1-5; channel_loss_random on seeds 1-5 is done (H1 unchanged, 23ac7e3). FLAG WILLA when the Experiment A seeds 1-5 numbers (mean ± SD) are reported: the application text quotes GRU 0.78 ± 0.01, which includes seed 0, the selection seed and the best test seed (0.796); seeds 1-5 give GRU 0.774, Transformer 0.709. (9) A: blocked 5-fold CV as a sensitivity check of the decoder ranking; explain why test R² > val R² for every decoder (reach speed and velocity variance per split). (10) A: feedforward MLP on the Wiener filter's exact 40-bin lagged inputs (nonlinearity vs history length). (11) Trial-level bootstrap 95% CIs for every reported R²; paired bootstraps for GRU vs Wiener and GRU vs GRU+dropout at 50% zeroed loss. (12) GRU dropout-rate sweep, max rate 0.25 / 0.5 / 0.75, 5 seeds; clean vs 50%-zeroed R² as a trade-off, no winner picked. (13) H3 per-unit test: M1 (34 units) vs many random 34-unit PMd subsets, Wiener and GRU.
    - Pipeline-level leakage gate for the experiment scripts (the rnn.py gates don't cover it): confirm `active_units` is computed on training bins only, so unit selection never sees validation or test data; confirm unit filtering and smoothing are identical across decoders.
    - Audit backlog, recorded 2026-11-08; after the current run, the cache work and the existing backlog; plans to Willa first:
      - (16) Electrode-level loss: units are not channels. Group units by electrode (`unit_label` in data.py, taken from each unit's first electrode; count multi-electrode units) and add random electrode loss to channel_loss_random. Keep the unit-level results and relabel them "unit loss". Report units per electrode.
      - (17) Out-of-distribution robustness: evaluate dropout-trained and plain models on corruptions they were not trained on: noisy channels (Poisson noise at the unit's mean rate) and gain changes (rates × 0.5 and × 2), at 25% and 50% of units or electrodes.
      - (18) Hardware-independent cost: parameter count and multiply-adds per 20 ms step for every decoder, next to CPU latency; record the CPU model for latency.
      - (19) H1 metric: log that H1's "more fragile" was evaluated as the fraction of clean R² kept; also report the absolute R² drop at 50% and state whether the two agree.
      - (20) Scoring window: document that R² covers bins inside rewarded trials only (`trial_ids` ≥ 0: failed trials and inter-trial gaps excluded; stateful decoders still run through gaps). Verify whether hold periods fall inside trial start/stop. Add a secondary evaluation on failed-trial bins.
      - (21) Limitations to log: sorted units, not threshold crossings or spike-band power (the files have none; electrode grouping is the proxy); training on rewarded trials only; failure modes beyond silence untested unless item 17 runs. Connector banks are wiring groups, not known spatial clusters (the files have no electrode positions), so the structured-loss result says nothing about spatially clustered loss.
    - Audit backlog round 2, recorded 2026-11-08; scheduled with the robustness items; plans to Willa first:
      - (22) Decoder output lag: per decoder, the lag maximizing the correlation between decoded and true velocity (test set), and how far decoded velocity leads movement onset. Limitation: M1/PMd also carry proprioceptive feedback during real movement, which a paralyzed user lacks.
      - (23) Hold stability: decoded speed while true speed < STILL = 2.0 cm/s, for every decoder, on the test set, reported next to R². Extends the Kalman diagnostic in `experiments/baselines_kalman_check.py` (which used validation bins).
      - (24) Data efficiency: retrain each decoder on 10/25/50/100% of training trials (deep models on seeds 1-5); plot test R² against training trials.
      - (25) Kalman fairness: PVA Kalman on unsmoothed bins, its settings re-selected on validation (grid rule, frozen rule 10), against the smoothed-input version.
      - (26) Secondary metric: R² on movement-period bins only (true speed > MOVING = 10.0 cm/s), next to the full-trial R². Sensitivity check at 5 cm/s, reported without a verdict.
      - Thresholds for (23) and (26), fixed 2026-11-08 before any item-23 or item-26 result: STILL = 2.0 cm/s and MOVING = 10.0 cm/s, reused from `baselines_kalman_check.py`. That diagnostic already looked at Kalman's validation-set behavior with these thresholds; they were not chosen from any test result.
    - Audit backlog round 3, recorded 2026-11-08; plans to Willa first:
      - (27) PRIORITY. Template baseline: for each test trial, predict velocity as the mean training velocity profile for that trial's target, aligned to movement onset. Onset is estimated the same way for train and test, from speed. Score R² on the same test bins as every decoder. Fix the alignment method before computing any result. Report next to Experiment A's numbers.
      - (28) Generalization beyond stereotyped reaches: list the random-target (RT) sessions in 000688, read-only, and propose testing day-0-trained decoders there, or decoders trained on an RT session. Note: 6 subject-M RT sessions are already in `data/sub-M` (2014-01-14, -15, -16, 2014-02-14, -21, -24); the full 000688 RT list still needs a read-only listing.
      - (29) Fragility mechanism: for the plain GRU, compare hidden-state activity when one or more units read their dead value (−mu/sd) versus their training mean. Log it as a test of the "out-of-range input" explanation in the 2026-11-07 Finding.
      - (30) Reproducibility: commit a full lockfile (pip freeze from .venv), record the Python version (3.12.1), and reference both in the README.
    - Before phase B (plan only, show Willa before downloading or running): (15) scope replication on the other 000688 monkeys: subjects, CO sessions, arrays and banks, unit counts, file sizes; whether data.py handles other subjects; a pre-registered same-protocol replication plan naming the hypotheses each monkey can test.
