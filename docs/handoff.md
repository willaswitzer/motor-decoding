# Handoff — 2026-11-11

## Status
- **Phase 1 and Experiments B, C, H8 and item 15 are done.** Verdicts: H1 supported (monkey M; replicates in 2 of 2 additional monkeys, C and T, pre-registered there); H2 not supported; H3 supported (confounded by movement-period firing rate); H6 supported (Part 2 only at equal rate); H7 supported with both qualifiers; H8 not supported. Ranking (both deep > both linear in every blocked-CV fold) holds on M, C and T.
- **Claims:** v16 supersedes v15 (see the robustness entries below). v15 was FROZEN (`docs/specs/phase1-claims-wording-v15.md`, sha256 9bb603a32d1d; decision log 2026-11-09, "Claims wording v15 frozen"): Experiment F (descriptive) and monkey M's trial CIs; "resolved at the trial level in all three monkeys" covers H1's fragility parts only. The ledger is regenerated from v15.
- **Experiment F specs:** v1 (`docs/specs/experiment-f-interpretability-v1.md`) for F1 and F3; v2 (`-v2.md`) for F2, after v1's unconstrained search was recorded as a spec defect. Descriptive; no verdicts beyond H8.
- **Monkey M H1 trial CIs** (descriptive; `checks/h1_kept_fraction_trial_cis_m.json`, 28 test trials, all 4 differences reproduced): GRU −0.230 [−0.278, −0.186], Transformer −0.247 [−0.287, −0.211], GRU+dropout +0.202 [+0.147, +0.272], Transformer+dropout +0.173 [+0.103, +0.251].
- **Experiment F done** (descriptive). F1 and F3 as run under spec v1 (results 169fed0); F2 under spec v2 (results a22c269), v1's F2 recorded as a spec defect and kept as run. Write-up in the lab notebook (last entry). `figures/interpretability.png` is drawn from F2 v2 (`experiments/interpretability.py --figure`).
- **Retrain on surviving units done** (descriptive; results 9f67c21; `docs/overnight-report-2026-11-10.md`): at 50% loss the retrained GRU keeps 0.86 of its clean R² (zeroed 0.24, dropout 0.67); dropout closes ~70% of the gap (falls to 0.40 at 90%); retrained, deep decoders keep more than linear. Rule 13 the same.
- **Item 16 electrode-level loss done** (descriptive; results ad76eb8; `docs/overnight-report-2026-11-10b.md`): electrode loss ~ matched random unit loss (87/89 differences within 2·SE); retraining and dropout results carry over (GRU gap closed 0.74 electrode / 0.69 matched). Rule 13 the same (silenced only).
- **Item 16 interval follow-up** (post hoc, descriptive; `checks/electrode_loss_joint_ci.json`, output 7eba1ae): the deciding interval was chosen after results, so all three are reported at 50%. Electrode loss hurts slightly less (21/21 differences positive), but 0 of 21 exclude 0 under the joint trial × draw bootstrap (2·SE 1/21, trial-only 19/21; corrected from 18/21, decision log 2026-11-11 erratum, audit M4). Decision log 2026-11-10; report addendum.
- **Item 17 channel corruptions done** (descriptive; results 74f07a7; `docs/overnight-report-2026-11-10c.md`): stuck-high and Poisson 2σ hurt most; damage tracks the mean shift for the dropout models only (post hoc, `checks/corruption_mean_shift.json`), shift and added variance are not separable for the plain decoders; mild corruptions beat zeroing; mean imputation helps only for severe corruptions; dropout advantage kept under gain/stuck/Poisson 2σ, gone or reversed under noise and cross-talk. Rule 13 the same.
- **Item 12 dropout sweep done** (descriptive; results b3366ca; `docs/overnight-report-2026-11-10d.md`): higher channel-dropout rates keep more under zeroing with no clear clean cost; 0.9 does not rescue 90% loss; corruption-augmented training generalizes to held-out cross-talk but loses most of the zeroing advantage. GRU only.
- **Item 18 params/MACs done** (descriptive; results e691813; `docs/overnight-report-2026-11-10e.md`): analytic = counted for every decoder; Kalman 636, Wiener 8,000, GRU 273,920, Transformer 4,243,200 MACs per step; latency 1.9 / 7.8 / ~26 / ~238 µs on an Apple M3, single-threaded.
- **Impulse-response test done** (results f1da32f; `docs/overnight-report-2026-11-10f.md`): prediction not supported (output decay 22–32 bins for every trained GRU, no rise with dropout rate; rule 13 partly supported); dropout adds only a ~1% slow tail; F2 / Jacobian eigenvalues overpredict decay 2–300×.
- **Retrain replication on C and T done** (results 9165d7b; `docs/morning-report-2026-11-11.md`): replicates in 2 of 2 (retrained > dropout > zeroed for both deep decoders, joint intervals above 0; rule-13 GRU too); gap closed by dropout 0.63–0.82 (M recomputed 0.71–0.72).
- **Claims v18 FROZEN** (`docs/specs/phase1-claims-wording-v18.md`, sha256 39684a27b3a2; decision log 2026-11-11): replaces v17 (frozen, unchanged); adds the dropout mechanism, output behaviour, literature and MLP control bullets, the 19-of-21 correction and the audit's L1/L5 wording fixes. Ledger regenerated from v18.
- **MLP control (item 10) done** (DESCRIPTIVE, reading fixed before training; results 89a873a): "mostly nonlinearity". MLP 0.785 [0.750, 0.811] vs GRU 0.776 [0.726, 0.810] vs Wiener 0.578; MLP − GRU +0.009 [−0.017, +0.038]; share of the GRU − Wiener gap 1.04 [0.91, 1.19]; rule 13 the same. Models retrained after the `__main__` pickling fix (code in `experiments/mlp_decoder.py`), bit-identical to the first run.
- **Phase 2→3 audit fixes applied** (`docs/audit-phase2-2026-11-11.md`, "Fixes applied", with commits): MLP repair, phase-2 verdict tests (10/10 mutants caught), MLP standardization mutant test, 19/21 erratum, E draft alignment; decision-log note on entries dated a day ahead (L3).
- **Readability batch B done** (8f9b6de; decision log 2026-11-11): plain control flow in `decoders/rnn.py`, `decoders/transformer.py` and both channel-loss scripts; behavior unchanged (AST identity, 9 bit-identical refits, cache re-score byte-identical); decoder fingerprint 581eb60da67e via two overrides.
- **Fig 4 split:** Fig 4 (loss curves + H1 on three monkeys) unchanged; Fig 4b (`figures/fig4b_robustness.png`, `paper_figures.py --fig4b`) holds the five robustness panels.
- **Done 2026-11-11 (descriptive):** dropout mechanism (supported: reliance spreads, a step from plain to any rate; `docs/overnight-report-2026-11-11a.md`); items 22/23/37 (lag negligible, hold jitter 2.5–4.9× true, gain shrinkage; `-11b.md`); literature comparison (`docs/literature-comparison.md`; library L16, L17); foundation-model feasibility (POYO+ CPU forward OK at random init; NDT3 blocked by CUDA; notebook).
- **Suite logs:** every full-suite run writes `scratch/suite-logs/suite-<timestamp>.log` (conftest.py); cite it in notebook lines. Drafts and docs are repo writes during a run (CLAUDE.md).
- **Pre-commit hook** installed (`.githooks/pre-commit`; `git config core.hooksPath .githooks` per clone).
- Limits that apply to everything: offline; sorted units; one session per monkey (~24 test trials on C and T, 28 on M's test block); cursor velocity (H7: hand velocity, monkey Han).

- **Overnight 2026-11-11 (c)** (`docs/morning-report-2026-11-11c.md`): audit fixes done except L6 (suite 282/282, `suite-20261111-052421.log`); E prep, blind, day 0 only (DESCRIPTIVE; 48885ad): electrode-pooled (75 channels) day-0 test R² Wiener 0.540, Kalman 0.406, GRU 0.754, Transformer 0.669, all above the testability floor; 18 models cached. Item 28 NOT run (no confirmed choices reached the session).

## Next steps, in order
1. **Waiting for Willa:**
   - **Item 28:** resend the 4 choices (morning report 11c, section 2); then freeze, run, cache gate, suite.
   - **Experiment E:** approve or change the H4/H5 rules, choices A–I and the README amendment (report 11c, section 4); then freeze and run the cross-day part on monkey M (day-0 models are cached). Monkey C after M's results.
   - **Batch C (audit L6)** readability across 11 phase-2 scripts: schedule or drop.
   - **Deleting** `figures/fig4_robustness_draft.png`.
2. **Phase 3:** foundation-model comparison, NDT3 on a GPU (Colab); plan only.

Later / backlog:
- **Experiment E (plan later):** primary on monkey M, as H4/H5 are worded; monkey C's 53 CO sessions (2013-10 to 2016-10) as the replication afterwards.
- Optional: trial CIs for H1's accuracy part (all three monkeys); not needed for v15.
- Not started: item 35 (provenance table), item 37 (decoder gain), the timing/shape split (post hoc), the GRU fold-1 validation carry-over note for the CV write-up, the rest of Experiment B.
- **Figures 1–4** accepted (`experiments/paper_figures.py`, shared style `experiments/figure_style.py`); `figures/interpretability.png` from `experiments/interpretability.py --figure`.

## Open decisions (Willa)
- **Claims v16 FROZEN** (`docs/specs/phase1-claims-wording-v16.md`, sha256 0ec073466b62; decision log 2026-11-10): the robustness group (retraining, items 16, 17, 12) added, all descriptive. The ledger is regenerated from v16.
- C/T task template per fold is not computed (Figure 1c–d says so); compute it only if wanted.
