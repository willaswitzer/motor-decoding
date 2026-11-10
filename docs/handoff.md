# Handoff — 2026-11-10

## Status
- **Phase 1 and Experiments B, C, H8 and item 15 are done.** Verdicts: H1 supported (monkey M; replicates in 2 of 2 additional monkeys, C and T, pre-registered there); H2 not supported; H3 supported (confounded by movement-period firing rate); H6 supported (Part 2 only at equal rate); H7 supported with both qualifiers; H8 not supported. Ranking (both deep > both linear in every blocked-CV fold) holds on M, C and T.
- **Claims:** v15 is FROZEN (`docs/specs/phase1-claims-wording-v15.md`, sha256 9bb603a32d1d; decision log 2026-11-09, "Claims wording v15 frozen"): Experiment F (descriptive) and monkey M's trial CIs; "resolved at the trial level in all three monkeys" covers H1's fragility parts only. The ledger is regenerated from v15.
- **Experiment F specs:** v1 (`docs/specs/experiment-f-interpretability-v1.md`) for F1 and F3; v2 (`-v2.md`) for F2, after v1's unconstrained search was recorded as a spec defect. Descriptive; no verdicts beyond H8.
- **Monkey M H1 trial CIs** (descriptive; `checks/h1_kept_fraction_trial_cis_m.json`, 28 test trials, all 4 differences reproduced): GRU −0.230 [−0.278, −0.186], Transformer −0.247 [−0.287, −0.211], GRU+dropout +0.202 [+0.147, +0.272], Transformer+dropout +0.173 [+0.103, +0.251].
- **Experiment F done** (descriptive). F1 and F3 as run under spec v1 (results 169fed0); F2 under spec v2 (results a22c269), v1's F2 recorded as a spec defect and kept as run. Write-up in the lab notebook (last entry). `figures/interpretability.png` is drawn from F2 v2 (`experiments/interpretability.py --figure`).
- **Retrain on surviving units done** (descriptive; results 9f67c21; `docs/overnight-report-2026-11-10.md`): at 50% loss the retrained GRU keeps 0.86 of its clean R² (zeroed 0.24, dropout 0.67); dropout closes ~70% of the gap (falls to 0.40 at 90%); retrained, deep decoders keep more than linear. Rule 13 the same.
- **Pre-commit hook** installed (`.githooks/pre-commit`; `git config core.hooksPath .githooks` per clone).
- Limits that apply to everything: offline; sorted units; one session per monkey (~24 test trials on C and T, 28 on M's test block); cursor velocity (H7: hand velocity, monkey Han).

## Next steps, in order
1. **Electrode-level loss (item 16):** spec FROZEN (`docs/specs/electrode-loss-v1.md`, sha256 4cf748b09a3f; Willa's choices: all 192 electrodes, grid b, rule 13 silenced only, no whole-array case). Running: `experiments/electrode_loss.py --train-only` (120 models), then the cache gates and suite, then scoring; report to follow.
2. **Corruptions (item 17):** dropout-trained and plain models on corruptions they were not trained on: noisy channels (Poisson at the unit's mean rate) and gain changes (× 0.5, × 2), at 25% and 50% of units or electrodes.
3. **Dropout sweep (item 12):** GRU channel-dropout max rate 0.25 / 0.5 / 0.75, 5 seeds.
4. **Params / MACs (item 18):** parameter count and multiply-adds per 20 ms step for every decoder, next to CPU latency; record the CPU model.
5. **Dropout-integration impulse-response test** (backlog hypothesis, not a claim): does GRU+dropout integrate past input longer than the plain GRU (no fixed point, |λ| ≈ 0.999, better position decoding), possibly behind its channel-loss robustness? Impulse response of the state at the mean input, seeds 1–5.
6. **Phase 2→3 audit:** the scheduled fresh-context /ml-engineer audit, with readability batch B (`docs/backlog-status.md`).

Later / backlog:
- **Experiment E (plan later):** primary on monkey M, as H4/H5 are worded; monkey C's 53 CO sessions (2013-10 to 2016-10) as the replication afterwards.
- Optional: trial CIs for H1's accuracy part (all three monkeys); not needed for v15.
- Not started: item 35 (provenance table), item 37 (decoder gain), the timing/shape split (post hoc), the GRU fold-1 validation carry-over note for the CV write-up, the rest of Experiment B.
- **Figures 1–4** accepted (`experiments/paper_figures.py`, shared style `experiments/figure_style.py`); `figures/interpretability.png` from `experiments/interpretability.py --figure`.

## Open decisions (Willa)
- Claims v16 waits until items 16 and 17 are done: one v16 for the robustness group (Willa, 2026-11-10); retrain observations and the 'unit loss' relabel go in then.
- Item 16 spec choices (electrode pool, retraining grid, rule-13 retraining, fractions).
- C/T task template per fold is not computed (Figure 1c–d says so); compute it only if wanted.
