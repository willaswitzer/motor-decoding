# Backlog status since the phase-1 review (2026-11-08 to 2026-11-09)

Built 2026-11-09 from the request record (the session transcript: Willa's messages 66–109, from the /research-review launch at 2026-11-08 20:52 UTC, plus two mid-run messages of 2026-11-09), `git log`, the decision log and the evidence files; not from memory. Each evidence line was located by searching its file for a distinctive phrase (rows marked FLAG were not found). Statuses: done / logged-not-started / deferred / dropped; rows outside those four say so.

**Flags, as first built and as resolved (2026-11-09):**
- msg 78: importing `~/Downloads/plan.md` had not been done (the file did not exist on 2026-11-08 21:46). Done 2026-11-09 once Willa supplied the export.
- msgs 66, 79: the README status-line edits are in `~/os/projects/motor-decoding/README.md`, not a git repository: commit n/a.
- msg 74: the independent finite-difference velocity check was recorded only in commit da8871b's message; it is now a script and JSON (checks/independent_velocity.py).
- msg 98: the 50-model confirmation was reported only in the session; it is now a script and JSON (checks/fold_model_count.py).

| Msg | Request | Status | Commit | Evidence |
|---|---|---|---|---|
| 66 | README status line: template floor and post hoc onset-oracle sentence | done | n/a, not a repo | `~/os/projects/motor-decoding/README.md:10` |
| 66 | Phase-1 boundary review: /research-review walk + fresh-context /ml-engineer Mode 4 audit | done | 0358633, 86f6850 | `docs/lab-notebook.md:13` |
| 66 | Item 11 to include the moving ∩ post-go comparison (GRU 0.874 vs template 0.883) | done | 3f9311f (logged), 7c6d7fd | `results/bootstrap_cis.csv:24` |
| 68 | Item 34: trial-bootstrap CIs and blocked CV before any write-up; CI width vs seed spread; H2 bound; moving ∩ post-go | done | c34da84 (logged), 7c6d7fd, 1ce7922 | `docs/lab-notebook.md:90` |
| 68 | Item 35: provenance table of every reported number (pre-registered / pre-specified / post hoc) | logged-not-started | c34da84 | `docs/lab-notebook.md:70` |
| 68 | Item 36: template is a diagnostic, not a decoder (Findings and README) | done | c295aa0 | `README.md:12` |
| 68 | Item 37: decoder gain (regress true on decoded velocity, slope per axis per decoder) | logged-not-started | c34da84 | `docs/lab-notebook.md:72` |
| 69 | Rule-3 amendment entry (smoothed inputs, logged after results) + README amendment line, original kept | done | 2c389d2 | `README.md:45` |
| 70 | Re-prove the decoders/ refactors at their bracketing commits, plain script, per-tensor JSON | done | 880dd7a | `checks/refactor_bit_identity.py:3` |
| 71 | Decision-log backfill (dated, 'backfilled after results', defaults not searched) | done | eeb8874 | `docs/decision-log.md:239` |
| 71 | Grid-edge check (Wiener lag 40, Kalman r_shrink 0.5) under rule 10 | done | 7b94268, 1aafd7b, 7284ff0 | `checks/grid_edge_check.json:33` |
| 71 | Max epochs per decoder; per-seed stop epochs; cap hits | done | eeb8874 | `docs/decision-log.md:249` |
| 71 | Tuning-budget entry stating both directions; link backlog 12 | done | eeb8874 | `docs/decision-log.md:277` |
| 71 | Channel-dropout 'dead' defined in raw and z space; imputed fill defined | done | eeb8874 | `docs/decision-log.md:255` |
| 72 | Reference corrections (Sussillo 2016, Glaser 2020) and docs/library.md with one row per paper | done | 86f6850 | `docs/library.md:14` |
| 73 | Independently verify current labels at bin ends; fix the gate; confirm it fails on a reverted copy | done | da8871b | `tests/test_data_causality.py:4` |
| 73 | Transformer mask: forward-pass causality test on trained models; gate fails on mask-removed copy | done | 5a526eb | `tests/test_rnn_gates.py:34` |
| 73 | Kalman lag: docstring or code reversed? | done | b19de1e (docstring fixed), c4028fe (Wu verified) | `decoders/linear.py:169` |
| 73 | H2 disjoint control as post hoc sensitivity check | done | a08c68c, 5301655 | `results/h2_disjoint_control_post_hoc.csv:5` |
| 73 | Fix the false H2 sentence everywhere | done | c4028fe | `docs/decision-log.md:155` |
| 73 | Library rows carry quoted passages and sections; Wu 2006 author copy | done | c4028fe | `docs/library.md:20` |
| 74 | Independent velocity by a separate finite difference of raw position | done | da8871b (first run, commit message); 5c0c28b (script), 8a74dfe (JSON) | `checks/independent_velocity.json:31` |
| 74 | Readability batch A proven non-functional (AST compare + refit) and recorded in the override | done | b19de1e | `docs/source-overrides.json:20` |
| 74 | Verdict-function boundary tests from the rule text | done | 4f89085 | `tests/test_verdicts.py:1` |
| 74 | Plan: retrain-on-survivors in phase 2; 6-output and latent imputation deferred with a dated entry | done | 56be0dc | `docs/plan.md:38` |
| 76 | Defer readability batch B to the phase 2→3 boundary with its required proof | deferred | 59a829e | `docs/lab-notebook.md:32` |
| 77 | Spec files frozen once cited, versioned; lint checks cited hashes | done | 5a7a6f1 | `checks/decision_log_format.py:8` |
| 78 | Diff ~/Downloads/plan.md against docs/plan.md, keep local additions, commit | done 2026-11-09 (file absent on 2026-11-08 21:46; supplied 2026-11-09) | 33687c1 | `docs/plan.md:5` |
| 78 | Plan-sync workflow (doc → export → commit; report direct edits) | done | 7ae00c2 | `docs/research-manifest.md:10` |
| 79 | README status line reworded to the spec's language, post hoc label, single-session qualifier | done | n/a, not a repo | `~/os/projects/motor-decoding/README.md:10` |
| 79 | Kalman intercept check (centering) and velocity-only vs PVA | done | 8b9389c/109e9da | `docs/decision-log.md:358` |
| 79 | Kalman known-answer test against the true-parameter filter | done | 0e62af6 | `tests/test_kalman_known_answer.py:8` |
| 79 | Wiener kept fraction next to GRU (H1 fragility independent of Kalman?) | done | 8b9389c | `docs/decision-log.md:150` |
| 79 | Item 25 Kalman variants, validation only, adoption rule fixed first | done | 8b9389c, 1769834, 109e9da | `checks/kalman_item25.json:10` |
| 80 | Split-difficulty check (per split behavior, templates, moving-bin R²) | done | 182527f, 8b9bd4a | `checks/split_difficulty.json:23` |
| 80 | Absolute test R² reported as 'on the final 15% of the session' | done | 8b9bd4a (v2); superseded by v7 | `docs/specs/phase1-claims-wording-v2.md:11` |
| 81 | Claims v3: offline-only paragraph, Kalman last place offline, imputed mode upper bound | done | e8f0d44 | `docs/specs/phase1-claims-wording-v3.md:12` |
| 82 | Claims v4: channel-dropout wording with paired SE; drop '~0 clean cost' | done | 41aa4b6 | `docs/specs/phase1-claims-wording-v4.md:15` |
| 82 | Dropout models under bank and whole-array loss (post hoc, descriptive) | done | 41aa4b6, a92b1a0 | `docs/decision-log.md:151` |
| 83 | Timing/shape split logged as post hoc backlog | logged-not-started | c295aa0 | `docs/lab-notebook.md:87` |
| 84 | Claims v5 (Q6 'is consistent with', Q7 H3 not yet tested) | done | a92b1a0 | `docs/specs/phase1-claims-wording-v5.md:16` |
| 84 | Freeze item 13's protocol before any per-area result | done | c80af24 (draft), b3f6c6e (v1), a177f2c (v2) | `docs/specs/h3-per-area-protocol-v2.md:26` |
| 85 | H6 spec with decision rule fixed in advance | done | 7229291 (draft), b3f6c6e (v1), a177f2c (v2) | `docs/specs/h6-delay-target-v2.md:15` |
| 85 | Ordering: 9/11/34 before phase B; items 16, 17 in phase 2 | done | 7229291 | `docs/plan.md:95` |
| 85 | Notebook entry and status line ('passed with open items' unless PASS) | done | 0358633, dab52bf | `docs/lab-notebook.md:32` |
| 86 | Answer: which GRU grid was tried (64?) | done (answered; gap logged) | b3f6c6e | `docs/lab-notebook.md:88` |
| 88 | Blocked CV: purge; refits per fold; combined interval; ranking rule; fold-4 overlap; coverage gate | done | 8ce917f, 4849656 | `docs/specs/uncertainty-and-blocked-cv-v1.md:29` |
| 89 | chunk_starts fix with gapped-mask test failing on the unfixed function; bit-identity | done | 865067d | `tests/test_cv_gaps.py:76` |
| 89 | Kalman pairs and Wiener/Kalman lag stacking respect gaps (tests with mutants) | done | 865067d | `decoders/linear.py:153` |
| 90 | Deterministic constructed crossing case for the mutant test; full suite | done | 865067d | `tests/test_cv_gaps.py:157` |
| 90 | State the GRU fold-1 validation carry-over in the CV write-up | logged-not-started (write-up pending) | 865067d | `docs/lab-notebook.md:89` |
| 91 | Coverage gate with G1 and G2, lower-of-two rule committed before running; no method switch | done | 82a7444, 57a56e3 | `checks/bootstrap_coverage.py:20` |
| 92 | Gate heterogeneity check from train/val; G3 if exceeded | done | 4d0f46a, a387ca7, 811feb4 | `checks/gate_heterogeneity.json:30` |
| 92 | 2b: plain vs dropout on one scoring path; H2 bounds over trials and draws jointly | done | 018daa4, 7c6d7fd | `experiments/uncertainty_bootstrap.py:329` |
| 95 | Grep quick_path/scratch routing; test that a non-quick run writes to results/ | done | c3742fc | `tests/test_output_routing.py:28` |
| 95 | Paired CIs: Wiener/Kalman − template; plain − dropout clean (same path) | done | 362aa63, f4e2cfa | `results/paired_margins.csv:3` |
| 95 | Claims v6 with H2 bounds and 'seed SD understates uncertainty' | done | 34d877f | `docs/specs/phase1-claims-wording-v6.md:8` |
| 96 | Paired CIs GRU/Transformer − template (all, > 10 cm/s) | done | 9e8a5c8, 105f255 | `results/paired_margins.csv:6` |
| 96 | Blocked CV: per-fold template, pooled R², hold/move mix, per-fold > 10 cm/s | done | 9e8a5c8, 1ce7922 | `experiments/blocked_cv.py:18` |
| 98 | Confirm 50 fold models trained with fold masks, no reuse (from cache keys) | done | 5c0c28b (script), 8a74dfe (JSON) | `checks/fold_model_count.json:8` |
| 98 | Pooled whole-session CIs and paired pooled margins | done | 0dab2fc, 6c3c8b8 | `results/blocked_cv_bootstrap.csv:20` |
| 98 | Claims v7: pooled numbers primary; single block as Experiment A results | done | 235d05f | `docs/specs/phase1-claims-wording-v7.md:12` |
| 99 | Claims v8: pooled CIs conditional on fold models; per-fold ranges | done | 0bc387c | `docs/specs/phase1-claims-wording-v8.md:3` |
| 99 | Backlog: H1 under blocked CV (priority before write-up) | done (5/5 folds and pooled; descriptive) | 0bc387c (logged), 686625f (spec), 05a8cf4 (code), 8add4ae (results) | `results/h1_blocked_cv_summary.csv:7` |
| 100 | Item 13 / H6 v2: symmetric thinning, per-draw seeds, unmatched always reported, Part 1 max bar | done | a177f2c | `docs/specs/h6-delay-target-v2.md:15` |
| 101 | README amendment under H6, original kept | done | 614a4e4 | `README.md:51` |
| 101 | Delay-window KS after thinning (descriptive) | done | 07b0eca, 4411d95 | `experiments/delay_target.py:420` |
| 101 | Rule 12 mechanical: exit hook runs the suite after cache growth | done | 15f7d43 | `experiments/common.py:105` |
| 103 | Rule-10 extension in H6 (GRU 128, C 1e4) | done | 040328c, 28feff0 | `experiments/delay_target.py:94` |
| 103 | H6 Finding and claims wording (went to v9; v8 was frozen) | done | d8e8b92 | `docs/specs/phase1-claims-wording-v9.md:19` |
| 103 | Post hoc position and position+velocity controls | done | 040328c, 28feff0 | `results/h6_delay_target.csv:9` |
| 105 | Continue GRU extension to 256 in folds 3 and 5 | done | 3f69c9a, 5a2abc1 | `checks/h6_gru_extension.json:9` |
| 105 | Log rule-10 weakness for small-validation classifiers | done | ff1ff56 | `docs/decision-log.md:475` |
| 105 | Keep the position sentence in v9, labelled post hoc | done | d8e8b92 | `docs/specs/phase1-claims-wording-v9.md:19` |
| 106 | Item 13 run with movement-window KS and trial-bootstrap CIs | done | aff5e7d, 3fb2f06 | `results/per_area_rate_ks.csv:1` |
| 106 | H1-CV spec frozen before running (draw scheme a; pooled whole-session; CIs) | done | 686625f | `docs/specs/h1-blocked-cv-v1.md:11` |
| 107 | Interpretation rule recorded before item 13 results, dated | done | 686625f, 9570414 | `docs/specs/h3-interpretation-rule-v1.md:3` |
| 109 | Item 13 Finding + claims v10 with the rate-residual sentence | done | 05a8cf4 | `docs/specs/phase1-claims-wording-v10.md:20` |
| 109 | Post hoc window-matched thinning (H3 linear, H6 logistic) | done | 05a8cf4 (logged), 544cd04 | `results/window_matched_thinning.csv:12` |
| 109 | The rest of Experiment B | logged-not-started | - | `docs/plan.md:33` |
| mid | Provenance: DANDI version ID, NWB SHA-256, lockfile, fresh-clone test | done | 05a8cf4 (logged); data_provenance, 9270dbb (lockfile), fresh_clone_test | `checks/fresh_clone_test.json:12` |
| mid | Unit quality: sorting fields; zero-lag synchrony duplicates by area; H3 sensitivity | done | c21e841, ac330e8 | `checks/unit_synchrony.json:8` |
| mid | Claims ledger docs/claims-ledger.md | done | this commit | `docs/claims-ledger.md:11` |
| mid | Labels: is cursor_pos hand or cursor; recorded display latency? | done (wording change waits for Willa: frozen specs) | cursor_label_check | `checks/cursor_label_check.json:72` |
| mid | Schedule a fresh-context /ml-engineer audit at the phase 2→3 boundary | logged (scheduled) | 05a8cf4 | `docs/lab-notebook.md:102` |
| mid | docs/backlog-status.md (this file) | done | this commit | this file |

## Deferred until after 2026-11-24 (Willa, 2026-11-13; decision log 2026-11-13, "Scope: five items deferred")
These become the next steps after 2026-11-24; nothing is run, frozen or claimed for them before then, and their order is Willa's to set.

| Msg | Request | Status | Commit | Evidence |
|---|---|---|---|---|
| 2026-11-13 | Fine-tuning add-on (Experiment E; draft unfrozen, `scratch/ft_stage_2026-11-12/`) | deferred (after 2026-11-24) | this commit | `docs/decision-log.md` (2026-11-13, scope) |
| 2026-11-13 | Experiment E replication on monkey C (53 CO sessions; needs its own spec) | deferred (after 2026-11-24) | this commit | `docs/decision-log.md` (2026-11-13, scope) |
| 2026-11-13 | Latent imputation | deferred (after 2026-11-24) | this commit | `docs/decision-log.md` (2026-11-13, scope) |
| 2026-11-13 | 6-output decoding | deferred (after 2026-11-24) | this commit | `docs/decision-log.md` (2026-11-13, scope) |
| 2026-11-13 | NDT3 (phase 3 foundation-model comparison) | deferred (after 2026-11-24) | this commit | `docs/decision-log.md` (2026-11-13, scope) |
