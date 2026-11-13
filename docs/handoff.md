# Handoff — 2026-11-12

Read first, every session: this file, `CLAUDE.md` (standing rules), `docs/research-manifest.md` (frozen rules 1–13), the latest `docs/lab-notebook.md` entry, and the latest reports listed below. HEAD at handoff: see the commit that added this file (after 8543a77). The tree was clean.

## Current state (2026-11-12)
- **Experiment E (H4, H5; monkey M; spec `docs/specs/experiment-e-drift-v3.md`, frozen) is done, including its post hoc checks.** Report: `docs/overnight-report-2026-11-11c.md` (limits first; post hoc section dated 2026-11-12).
  - **H4 supported** (4 of 4 deciding decoders; without duplicates 4 of 4). **H5 inconclusive:** CCA recovery R = 0.61 [0.47, 0.73] straddles the 0.5 bar (without duplicates 0.59 [0.46, 0.72]).
  - **Post hoc (descriptive):** re-centering alone recovers R = 0.50 [0.35, 0.63]; CCA − re-centering +0.10 [−0.002, +0.22], an upper bound on alignment's own contribution. H4 holds with medians and without 2015-05-12. log10(days) and channel survival correlate at r = −0.90, so channel loss and encoding drift cannot be separated.
  - **Commits:** training outputs 567aa3e; spec v3 d6f4271; scoring code ad81f9a; outputs f50e028; report 3276336; post hoc code 0857dc4, outputs e01f331, report update fe2874d. Per-session scores: `scratch/drift_cache/ad81f9a/` (gitignored; `experiments/drift.py --summary-only ad81f9a` rebuilds the outputs from them).
  - **Not run:** monkey C (53 CO sessions) as the replication; the fine-tuning add-on (below).
- **Item 28 (random-target sessions; spec `docs/specs/item28-random-target-v3.md`, frozen c35940c) is done.** Descriptive only. Outputs 4e398f3; report `docs/overnight-report-2026-11-12a.md` (81fdcef).
  - **Never cite "beats task structure (iii)" on RT sessions:** the speed-profile template scores R² ≈ 0 (−0.005 to +0.003), so it reduces to R² > 0. Recorded as a spec shortfall.
  - **Informative:** deep > linear in every blocked-CV fold in 6 of 6 sessions; oracle-template margins (GRU 6 of 6, Kalman below the oracle in 3 of 6 on go-cue trials); RT robustness, H1's three parts in 5 of 6.
- **Claims v19 FROZEN** (`docs/specs/phase1-claims-wording-v19.md`, sha256 2e0629b7152f; commit e89d611; ledger rebuilt in 8543a77; decision log 2026-11-12, "Claims wording v19 frozen"). It replaces v18 (unchanged) and adds the item 28, H4 and H5 bullets and an updated Everything bullet. H4 and H5 keep "pre-registered (README wording)": the README text dates from 35571e7 (2026-11-07), unchanged, before any cross-day read for E (first: 9f32f30 / 463c5b2, 2026-11-11).
- **Last full suite:** 329 passed, 0 failing (`scratch/suite-logs/suite-20261112-112240.log`, HEAD 3fe1bad plus the post hoc code, before its commit). No models were added after it.
- **Gap:** the lab notebook has no entries yet for E's scoring, its post hoc checks, or item 28. Write them from the two reports before anything else is cited from the notebook.

## Standing rules (summary; `CLAUDE.md` is authoritative)
- **Wait for Willa's OK before:** freezing or changing a spec (including a claims version); changing a recorded verdict; modifying `data.py` or decoder code that cached models depend on; deleting anything.
- **Runs:** commit the script, then run from a clean tree, then commit the outputs. No repo writes during a run (training, scoring, checks, full suites); stage drafts and docs in the session scratchpad.
- **Cache gate** before reading any new model's numbers; **full suite** after any run that adds models (rule 12), cited by its `scratch/suite-logs/` file with failing tests named.
- **Rule 13:** a without-duplicates line next to every headline. **Reports** lead with verdicts and limits. Descriptive and post hoc work is labelled as such and never re-decides a verdict.
- **Before every commit:** `git status`, and HEAD equal to the last commit seen. Never `--no-verify`. Plain control flow in new code (no conditional expressions or comprehensions).
- **Added 2026-11-11/12 (Willa):**
  - When Willa is away: ask nothing; take the conservative option (changes the least, reads no results it doesn't need), log it in the scratchpad and the decision log, and send scheduled go-signals.
  - Progress checks on a running job filter the log to progress lines only (session, pass, step done), with an allowlist, never result lines (decision log 2026-11-12, after a filter let item 28 result lines through).
  - The claims ledger is generated (`checks/build_claims_ledger.py`); adding a claim means a new claims version, which needs Willa's OK to freeze.

## Next tasks, in order
1. **Lebedev et al. 2019 library note and quote check.** The PDF is now local: `~/os/knowledge/library/motor-decoding/lebedev-2019-rotation-dynamics-pitfalls.pdf`. `docs/library.md` row L14 marks it **inaccessible** (text never read; cited for nothing; decision log line 520), as a candidate counterpoint on jPCA rotations (Experiment B, `docs/specs/experiment-b-dynamics-v1.md`). Read it, add a verbatim supporting passage with its section, set the verdict, and add the shelf file, as for L10–L13. Check every place Experiment B or the claims cite rotational dynamics against what the paper actually says; report any wording that needs a change (a claims change needs a new version and Willa's OK).
2. **FALCON M2 setup.** Plan: `docs/plan.md` (benchmark table, "The leaderboard is FALCON, not NLB"); README Experiment E row ("FALCON M2 submission of the best Experiment D method"); manifest group G (`falcon`). Data DANDI 000953 and siblings; codepack https://github.com/snel-repo/falcon-challenge; EvalAI challenge 2319. Setup only: download, a read-only loader check, and the evaluation protocol from the FALCON paper (Karpowicz et al.). No scored submission without a frozen spec.
3. **Fine-tuning add-on (Experiment E), still unreviewed by Willa; nothing run.** The draft is in `scratch/ft_stage_2026-11-12/` (gitignored; copied unchanged from the 2026-11-11 session scratchpad): `docs/specs/experiment-e-finetune-v1.md`, `experiments/finetune.py`, `tests/test_finetune.py`. Before showing it to Willa:
   - the spec still cites `experiment-e-drift-v1.md`; E is now under v3, so update the references;
   - the spec says the gates "all pass", but `test_real_day0_model_reproduced_with_zero_steps` (the real cached day-0 GRU) has not been confirmed to have run; run the draft's tests outside the repo first and report;
   - it needs Willa's review and freeze before any run.

Carried over, status unchanged since 2026-11-11:
- Batch C readability (audit L6) across 11 phase-2 scripts: schedule or drop (Willa).
- Deleting `figures/fig4_robustness_draft.png`: waiting for Willa.
- Phase 3: foundation-model comparison, NDT3 on a GPU (Colab); plan only.

Later / backlog:
- **Experiment E replication on monkey C** (53 CO sessions, 2013-10 to 2016-10): not started; needs its own spec (monkey M is done).
- Optional: trial CIs for H1's accuracy part (all three monkeys); not needed for v15.
- Not started: item 35 (provenance table), item 37 (decoder gain), the timing/shape split (post hoc), the GRU fold-1 validation carry-over note for the CV write-up, the rest of Experiment B.
- **Figures 1–4** accepted (`experiments/paper_figures.py`, shared style `experiments/figure_style.py`); `figures/interpretability.png` from `experiments/interpretability.py --figure`.

## Earlier status (through 2026-11-11, unchanged)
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

## Open decisions (Willa)
- C/T task template per fold is not computed (Figure 1c–d says so); compute it only if wanted.

## Update 2026-11-12 (late evening)
- **FALCON M2:** local stages done (report docs/overnight-report-2026-11-12b.md). Minival submission 589635 failed at EvalAI's scorer (numpy 2 pickle), no score; set private. Spec **v2** frozen (packaging only, `docs/specs/falcon-m2-v2.md`, sha256 c21bd9eef0bb). Next (2026-11-13 afternoon, after the simulator freeze and practice; not before, the machine must be quiet in the morning): rebuild under v2 (numpy 1.26.4, ridge refit, `falcon/export_m2.py` + export gate), second minival submission, visibility read back. **v3 (arm (d), Design 1)**: drafted 2026-11-12 in `scratch/falcon_m2/falcon-m2-v3-draft.md`, not frozen; must be frozen and arm (d)'s image built (digest recorded) before arm (a)'s test submission.
- **Fine-tuning add-on:** reviewed (scratch/ft_stage_2026-11-12, updated to E v3 and claims v19; real-day-0 gate passes when run against the cache; the test now fails instead of skipping). Deferred until after the simulator sessions or an overnight slot Willa approves; citing results needs claims v20.
- **Figures:** figures/drift_k_by_day.png, figures/drift_h5_recovery.png, figures/random_target.png (080377a).
