# How motor decoders fail and what brings them back

Decoders for 2D hand velocity from monkey motor cortex, and a measurement of how they fail when recording channels drop out within a day and when the recording drifts across days. The project tests which cheap fixes recover the loss without a full recalibration, and submits one method to the FALCON benchmark.
*Amendment 2026-11-09:* "hand velocity" above means the recorded velocity of the on-screen cursor; the NWB files record no hand series, hand-to-cursor gain or display latency (`checks/cursor_label_check.json`). The analyses are unchanged.

**Paper draft:** [`paper/main.pdf`](paper/main.pdf).

## Status and results (2026-12-10)

**Where the claims live.** Every result is worded in the frozen claims files; quote them, not this README. The current version is **claims v26**, which carries v19's Experiment E bullets, v20's FALCON M2 bullets and v21's Experiment J bullets unchanged, except two sentences that v23 updated because Experiment E-C made them out of date and one sentence that v24 added to J limitation 8 (v25 carries v24 unchanged and adds the D-TC bullet; v26 carries v25 unchanged except two sentences in the D-TC bullet and adds the H1-W bullet):

| File | sha256 | Commit |
|---|---|---|
| `docs/specs/phase1-claims-wording-v19.md` (Experiment E) | `2e0629b7152fe9d15e43ea36fd5a177f98ce981dc8a3c218310ec3d0ea3ced9a` | e89d611 |
| `docs/specs/phase1-claims-wording-v20.md` (FALCON M2) | `83154478b686f0bfb630b54f70187db5492b3b0645a131cd58b8953959ba4266` | 6636813 |
| `docs/specs/phase1-claims-wording-v21.md` (Experiment J) | `2c6ecbba624d37c7aaaf7221aeafc8537aa16d55f3cdfc2a758d536813ace260` | b3943e5 |
| `docs/specs/phase1-claims-wording-v22.md` | `cbf4128e62965ac793d68abebc2db0e2e9b05f9b42583e8316ffe9fc8bd71b00` | b0d2bd7 |
| `docs/specs/phase1-claims-wording-v23.md` (Experiment E-C) | `8fd90ab9c083460fa2a881e4b04ba33192208f45080f5ffd6e00b7c29766a462` | bee93a6 |
| `docs/specs/phase1-claims-wording-v24.md` (Experiment J-S) | `d09e1640366edd3ff5763f5d278faa8c2c5a6c75b664c1bc42c628dee1eacb50` | 45bcf3c |
| `docs/specs/phase1-claims-wording-v25.md` (Experiment D-TC) | `f78cd1ed046ce472ec2490c682708556f00aca094134adfb08401d7033066770` | 5aca064 |
| `docs/specs/phase1-claims-wording-v26.md` (current; Experiment D-TC v2, H1-W) | `5b35c35d32a2b059907a1a55cbe0f88829bea60efbe0c226426d2541ee7dd45f` | 61db3fa |

v22 adds J limitation 8: H11a confounds recording day with encoding-model structure. v23 adds Experiment E-C, the pre-registered replication of H4 and H5 on monkey C (spec [`experiment-e-c-v1.md`](docs/specs/experiment-e-c-v1.md), frozen d57bc6e08057), with its limitations and E-C deviation 1. v24 adds Experiment J-S, an offline decomposition of J limitation 8 (recording day × encoding-model structure; simulated neural activity; estimation only; spec `closed-loop-sim/docs/specs/experiment-js-v2.md`, frozen 56cb8d3bd028), and one sentence in J limitation 8 pointing to it. v25 adds Experiment D-TC, H1 on threshold crossings (FALCON M2 held-in, monkey N; spec [`dtc-h1-threshold-crossings-v1.md`](docs/specs/dtc-h1-threshold-crossings-v1.md), frozen b725c9fdda47): not testable under the frozen testability floor. v26 adds H1-W, H1 with a Wiener reference on the same file (spec [`dtc-h1-threshold-crossings-v2.md`](docs/specs/dtc-h1-threshold-crossings-v2.md), frozen 5c2aa6cb27fe; designed after v1's floor failure, with the reference chosen using v1's clean scores): supported on Run1, with a descriptive Run2 line; it is not a replication of H1. v26 also adds a pointer to H1-W in the D-TC bullet and scopes that bullet's Never item to D-TC v1.

`docs/claims-ledger.md` lists every claim with its status. The paper draft is in [`paper/`](paper/) (`main.tex`, `main.pdf`, `claims-check.md`).

**Drift results in brief** (quoted from claims v24; each claim's limits are in the file and apply in full):
- **H4 (Experiment E; offline, monkey M):** "H4 is supported under the frozen rule (4 of 4 decoders): without recalibration, a day-0 decoder keeps less of its R² at days 462–508 than at days 14–32"
- **H5 (Experiment E):** "H5 is inconclusive under the frozen rule: CCA alignment on the leading PCs recovers 0.61 [0.47, 0.73] of the late group's drop (PC Wiener), an interval that straddles the 0.5 bar (without duplicates 0.59 [0.46, 0.72])."
- **H4 on monkey C (Experiment E-C; offline, replication):** "H4 replicates on monkey C under the frozen rule (4 of 4 decoders; without duplicates, 4 of 4): without recalibration, a day-0 decoder keeps less of its R² at days 522–532 than at days 19–29"
- **P-F1 (FALCON M2; monkey N):** "P-F1 is supported under the frozen rule: on FALCON M2's held-out sessions, held-out R² orders a static GRU (a) 0.037 < the same GRU with causal online normalization (b) 0.244 < the GRU fine-tuned on each held-out day's calibration data (c) 0.324, steps +0.207 and +0.080, each at least the 0.01 required (one submission per arm; no intervals)."
- **H11a and H11b (Experiment J; estimation only, no verdict):** the neural activity in Experiment J is **simulated** (an encoding model fit to monkey M), and there is one participant, who is also the experimenter. The J results and their limits, and those of J-S (an offline decomposition of H11a's day/structure confound, which does not re-estimate H11a), are in claims v24 and in the separate `closed-loop-sim` repository.

The Phase 1 summary of 2026-11-08 (superseded by the claims files above) is in [`docs/phase1-summary-2026-11-08.md`](docs/phase1-summary-2026-11-08.md).

## Question

Which decoder architecture degrades most gracefully when channels are lost or the recording drifts, and how much of the loss can a cheap fix recover without a full recalibration?

## Data

- **DANDI 000688, version `0.250122.1735`**: long-term M1 and PMd recordings during reaching (Perich, Miller et al.; the data behind Gallego et al., *Nature Neuroscience* 2020).
- **Subject M only**: 22 center-out (CO) sessions from 2014-02-03 (day 0) to 2015-06-26 (day 508). Two 96-channel Utah arrays (M1 and PMd), sorted units, cursor velocity at 100 Hz.
- Session days: 0, 14, 15, 28, 29, 31, 32, 143, 144, 238, 303, 462, 463, 492, 493, 494, 497, 498, 499, 505, 507, 508.
- Day 0 has 114 sorted units (34 M1, 80 PMd) and 182 rewarded trials out of 245.
- The electrodes table has no x/y positions, only connector bank (A/B/C) and pin per array. Spatial "quadrant" loss is therefore not testable; connector-level loss (one array × bank, 6 groups) and whole-array loss are tested instead.
- Random-target (RT) sessions are downloaded but not used.

Download: `dandi download "https://dandiarchive.org/dandiset/000688/0.250122.1735/files?location=sub-M"` from inside `data/`.

## Pre-registered hypotheses

Written 2026-11-07, before any decoder beyond a loader sanity check was trained. The only result seen so far is an untuned ridge decoder on day 0 (test R²: vx 0.42, vy 0.51), run to confirm spikes and velocity are aligned.

1. **Deep decoders are more accurate but more fragile.** The GRU and transformer beat the Kalman filter on clean day-0 data, but at 50% random channel loss they keep a smaller fraction of their clean R² than the Kalman filter does, unless they were trained with channel dropout.
2. **Correlated loss hurts more than random loss.** Losing one connector group (one array × bank) lowers R² more than losing the same number of randomly chosen units.
3. **M1 units carry more velocity information per unit than PMd units.** Decoding from M1 alone gives higher R² per unit used than decoding from PMd alone, even though PMd has more than twice as many units.
4. **Drift grows with time.** Without recalibration, a day-0 decoder's R² falls as days elapse, and the drop at days 462–508 is larger than at days 14–32.
5. **Cheap alignment recovers most of the drift.** Latent-manifold alignment (Procrustes or CCA on the leading PCs) recovers at least half of the cross-day drop while using at most 10% of the trials a full recalibration uses.

*Amendment 2026-11-11 (H4/H5 input space, set before any cross-day result).* Sorted units are not matched across days, so H4 and H5 are tested on electrode-pooled channels (each electrode's sorted units summed), a decoder family distinct from Experiments A–D's unit-level decoders. The definition is in `docs/specs/experiment-e-drift-v1.md`.

Each hypothesis is reported as supported, not supported or inconclusive, with the numbers, whatever the outcome.

*Amendment 2026-11-07 (H2 decision rule, set before any same-array result).* H2 is tested against a same-array control in zeroed mode: random units drawn from the bank's own array, holding array identity fixed. H2 is supported if at least 5 of 6 banks show an effect above 2 SE for at least 4 of 6 decoders. The full definition is in `docs/decision-log.md`.

*Added 2026-11-08, before any phase B run (from `docs/plan.md`):*

6. **The reach target can be decoded from delay-period activity before the hand moves, and PMd carries more target information per unit than M1 during the delay**, the reverse of hypothesis 3. Decision rule fixed in advance in `docs/specs/h6-delay-target-v1.md`: delay-period target accuracy above chance and above a kinematic control by its 95% CI, and PMd above M1 per unit by more than 2·SE (logistic regression) using item 13's equal-size, rate-matched protocol. H3 is scoped to movement-period velocity (`docs/specs/h3-per-area-protocol-v1.md`).

   *Amendment 2026-11-09:* "before the hand moves" refers to the recorded cursor (the files record no hand series); the hypothesis and its decision rule are unchanged.

*Amendment 2026-11-08 (H6 and H3 per-area protocols, v2, set before any per-area or phase B result).* M1 units fire much faster than PMd units on day 0, so rate matching alone cannot equalize them. The per-area comparison (H6 Part 2 and H3's item 13) now thins the faster unit of each rate-matched M1–PMd pair to its partner's rate: the verdict answers "per unit at equal firing rate", and the unmatched equal-N comparison ("per unit as the units are") is always reported next to it. H6 Part 1's bar is max(12.5% chance, the 14.8% majority-class rate, the kinematic control). Full definitions: `docs/specs/h6-delay-target-v2.md`, `docs/specs/h3-per-area-protocol-v2.md`; the v1 files above are kept unchanged.

*Added 2026-11-09, before any Experiment C analysis (from `docs/plan.md`):*

7. **Somatosensory area 2 separates sensed from self-generated movement:** bump versus reach is classifiable from the first 100 ms after movement onset, and a velocity decoder trained on reaches loses accuracy on bumps. Data: DANDI 000127 (Area2_Bump) version 0.220113.0359, checksums recorded before any analysis. Decision rule (classification and transfer parts, chance and trivial baselines, a kinematic control, trial-bootstrap CIs, and a minimum loss on bumps) fixed in `docs/specs/h7-area2-v1.md` before any Experiment C neural data are analysed.

*Added 2026-11-09, before any H8 analysis (from `docs/plan.md`):*

8. **The trained GRU's hidden state recovers the population's latent dynamics:** its leading canonical correlations with the Experiment B latent factors exceed 0.8, and its dynamics show the rotational structure jPCA finds.

*Amendment 2026-11-09 (H8, set before any CCA is computed).* "> 0.8" cannot stand alone: in-sample CCA between a 256-dimensional GRU state and 20 factors is inflated by dimensionality, and a randomly initialized GRU driven by the same spikes also tracks population activity. H8 is supported only if cross-validated (held-out trials, blocked folds) leading canonical correlations exceed 0.8 AND exceed an untrained-GRU control by more than 2·SE over seeds; a PCA-of-smoothed-rates reference is reported alongside. Full definition: `docs/specs/h8-gru-latents-v1.md`. Primary scoring is on the 28 Experiment A test trials, which neither the trained GRUs nor the LFADS factors saw (both were fit on Experiment A training trials); the blocked-fold version is secondary. The rotational clause is reported descriptively, without a verdict.

*Added 2026-11-12, before any FALCON GRU is trained (amendment; a benchmark replication of Experiment E's arm ordering, outside frozen rule 2's literal scope):*

P-F1. **E's drift-arm ordering holds on the FALCON M2 benchmark:** on the held-out sessions, the official held-out R² orders a static GRU trained on held-in data < the same GRU with causal online per-channel normalization < the GRU fine-tuned on each held-out day's calibration data. Supported only if each step (b − a, c − b) on the test leaderboard is ≥ 0.01 held-out R²; a smaller positive step is reported as "same order, below the meaningful gap". One test submission per arm, all reported, in the order a, b, c; no extra test submission. Full definition: `docs/specs/falcon-m2-v1.md`.

*Added 2026-12-08 (amendment; E-C, a replication of H4 and H5 on monkey C, outside frozen rules 2 and 8's literal scope; spec drafted, not yet frozen):* H4 and H5 are to be tested again on monkey C's center-out sessions (DANDI 000688, same version), with C's first eligible session (2013-10-03) as day 0 and Experiment E's frozen protocol unchanged wherever it applies. C has no session in days 462–508, so the late window is the 47-day window that starts at C's first session on or after day 462 (days 522–568, 5 sessions); the early window stays days 14–32 (4 sessions). H4 replicates if it is supported on C by E's rule; H5, inconclusive on monkey M, is reported on C as its own verdict. The rules bind only once the spec is frozen (dated in `docs/decision-log.md`); no monkey C cross-day number exists before then. Full definition: `docs/specs/experiment-e-c-v1.md`.

*Amendment 2026-12-08 (E-C spec frozen, before any monkey C cross-day number):* `docs/specs/experiment-e-c-v1.md` is frozen (sha256 d57bc6e08057; `docs/decision-log.md`, 2026-12-08). Full recalibration runs on day 0 and every early- and late-window session only; the other sessions are descriptive only. Two descriptive lines never decide anything: H5 with the calibration budget capped at 13 trials per late session, and H4 with medians.

*Added 2026-12-09 (amendment; D-TC, a replication of H1 on threshold crossings, outside frozen rule 2's literal scope; spec drafted, not yet frozen):* H1 is to be tested again, under its frozen rule and item 15's replication procedure, on FALCON M2's held-in data (monkey N; 96 threshold-crossing channels on one M1 array; finger velocities), never on the held-out or EvalAI data. H2 is not testable there (one array; no bank or position information). Draft spec: `docs/specs/dtc-h1-threshold-crossings-v1.md`; metadata `checks/dtc_metadata.json` (46ba98f). No D-TC decoding or channel-loss result exists; the verdict labels are fixed in the spec before any result.

*Amendment 2026-12-09 (D-TC spec frozen, before any D-TC decoding or channel-loss result):* `docs/specs/dtc-h1-threshold-crossings-v1.md` is frozen (sha256 b725c9fdda47; `docs/decision-log.md`, 2026-12-09). The all-channels verdict decides (replicated, not replicated, or not testable under item 15's floor), with the without-duplicates line beside it; session 2020-10-20 Run1; channels 24 and 31 dropped for rule 13.

*Amendment 2026-12-10 (D-TC v2, H1-W: spec frozen before any channel-loss number on these data; this note added after the outcome):* D-TC v1 was not testable: the Kalman filter's clean test R² (0.175) fell below the 0.20 floor. D-TC v2 was designed after that failure and tests H1-W, H1 with a Wiener reference: D's frozen H1 rule with the Wiener filter in place of the Kalman filter, so it is a different hypothesis and never "H1 replicated". The reference was chosen using v1's clean scores (Kalman 0.175, Wiener 0.325); no channel-loss number existed for either version at the freeze. `docs/specs/dtc-h1-threshold-crossings-v2.md` is frozen (sha256 5c2aa6cb27fe; `docs/decision-log.md`, 2026-12-10). The floor applies to the reference (Wiener), which changes v1's literal reading. Run1 decides from v1's settings and cached models (supported, not supported, or not testable), with the without-duplicates line beside it; 2020-10-20 Run2 is a descriptive line that never decides. The outcome is worded in claims v26 (`docs/specs/phase1-claims-wording-v26.md`, sha256 5b35c35d32a2).

## Fixed analysis choices

- 20 ms bins. Linear decoders get spikes smoothed with a 50 ms Gaussian; deep decoders get raw bins.
  - *Amendment 2026-11-08 (logged after results):* every decoder, the deep ones included, gets the same causally smoothed inputs (50 ms half-Gaussian), for a fair comparison. The original line above is kept as pre-registered. See `docs/decision-log.md`, "Amendment to frozen rule 3".
- Rewarded trials only (`result == "R"`).
- Within a session, trials are split 70/15/15 into train/validation/test in time order. All model selection uses validation only; test is touched once per model.
- 5 seeds per condition, reported as mean ± SD.
- Primary metric: R² on held-out velocity. Also reported: correlation per axis and mean absolute error in cm/s.
- Training session for cross-day experiments: day 0 (2014-02-03).

## Experiments

The experiments as run. Status is the ledger's (`docs/claims-ledger.md`, generated from claims v26); outcomes are worded only in the claims file. "Ledger" gives the row numbers.

| | Experiment | Spec | Ledger status |
|---|---|---|---|
| A | Decoder baselines on day 0 (Wiener, Kalman, GRU, transformer), blocked CV and test-trial uncertainty | [`uncertainty-and-blocked-cv-v1.md`](docs/specs/uncertainty-and-blocked-cv-v1.md) | Ranking (2): pre-specified (blocked-CV rule frozen before item 9; on C and T before their results). Absolute R² (8): pre-specified |
| B | Population dynamics and the delay-period target (H6) | [`experiment-b-dynamics-v1.md`](docs/specs/experiment-b-dynamics-v1.md), [`h6-delay-target-v2.md`](docs/specs/h6-delay-target-v2.md) | H6 (15): pre-registered (README 2026-11-08); amended v1→v2 before results. Dynamics, latent model, target decoding over time (19–21): descriptive (20: check corrected for an invalid baseline) |
| C | Sensed vs self-generated movement, somatosensory area 2, monkey Han (H7) | [`h7-area2-v1.md`](docs/specs/h7-area2-v1.md) | H7 (23): pre-registered (README 2026-11-09) with qualifiers fixed before any neural analysis; descriptive facts and post hoc paired comparisons stated with it |
| D | Channel loss within day 0 (H1, H2), with the replication on monkeys C and T (item 15) and the robustness group | [`item15-replication-v1.md`](docs/specs/item15-replication-v1.md); H2: README amendment 2026-11-07; robustness: [`channel-loss-retrain-v1.md`](docs/specs/channel-loss-retrain-v1.md), [`electrode-loss-v1.md`](docs/specs/electrode-loss-v1.md), [`channel-corruption-v1.md`](docs/specs/channel-corruption-v1.md), [`dropout-sweep-v1.md`](docs/specs/dropout-sweep-v1.md), [`replication-retrain-v1.md`](docs/specs/replication-retrain-v1.md) | H1 (1): pre-registered hypothesis; on monkey M the rule was fixed after seeds 0–4 were seen; on C and T a pre-registered test (item 15). H2 (3): pre-registered; rule amended before any same-array result. Robustness group (28–32): descriptive |
| D-TC | H1 on threshold crossings: D's frozen H1 rule and item 15's procedure on FALCON M2 held-in data (monkey N; one file, 2020-10-20 Run1; 96 channels; finger velocity) | [`dtc-h1-threshold-crossings-v1.md`](docs/specs/dtc-h1-threshold-crossings-v1.md) (frozen b725c9fdda47) | H1 on threshold crossings (49): pre-registered replication of H1 (spec frozen before any D-TC decoding); not testable under the frozen floor, so no rule applied; clean R² descriptive |
| D-TC v2 | H1-W, H1 with a Wiener reference: D's H1 rule with the Wiener filter as the linear reference, on the same file (Run1 decides, from v1's cached models; 2020-10-20 Run2 descriptive, with its own selection and models) | [`dtc-h1-threshold-crossings-v2.md`](docs/specs/dtc-h1-threshold-crossings-v2.md) (frozen 5c2aa6cb27fe) | H1-W (50): pre-registered (spec v2 frozen before any channel-loss number on these data; designed after v1's floor failure, reference chosen using v1's clean scores, disclosed); supported on Run1; Run2 descriptive, never deciding |
| E | Drift across days on electrode-pooled channels (H4, H5) | [`experiment-e-drift-v3.md`](docs/specs/experiment-e-drift-v3.md) | H4, H5 (38, 39): pre-registered (README wording); decision rule frozen before any cross-day result (spec v3 corrected the aligned arm before scoring); H4's medians and the 2015-05-12 exclusion and H5's re-centering control post hoc |
| E-C | Experiment E's protocol on monkey C (H4 replication; H5, its own verdict) | [`experiment-e-c-v1.md`](docs/specs/experiment-e-c-v1.md) | H4 on C (40): pre-registered replication (spec frozen before any C cross-day result; E's rule unchanged); medians pre-declared descriptive; deviation 1 (rebuild check). H5 on C (41): pre-registered (own verdict on C); 13-trial cap and Procrustes descriptive; re-centering post hoc in E. Limitations (42): scope |
| F | What the decoders learned, with H8 | [`experiment-f-interpretability-v2.md`](docs/specs/experiment-f-interpretability-v2.md), [`h8-gru-latents-v1.md`](docs/specs/h8-gru-latents-v1.md) | F (25): descriptive (F1, F3 under spec v1; F2 under spec v2 after a spec defect). H8 (22): pre-registered (README 2026-11-09); rule amended before any CCA |
| Item 28 | Random-target sessions | [`item28-random-target-v3.md`](docs/specs/item28-random-target-v3.md) | (37): descriptive; 'beats task structure (iii)' uninformative there (spec shortfall: the fair template is empty) |
| FALCON M2 | Drift arms on the FALCON M2 benchmark (P-F1); arm (d) descriptive, no leaderboard rank | [`falcon-m2-v1.md`](docs/specs/falcon-m2-v1.md) (rule) to [`falcon-m2-v4.md`](docs/specs/falcon-m2-v4.md) | P-F1 (43): pre-registered prediction (spec frozen before training; outside H1–H8, dated README amendment); test verdict by the frozen rule, no intervals; local paired check pre-specified. Arm (d) (44): descriptive (pre-registered in spec v3 before any test score; ladder on held-in data only); leaderboard context only |
| J | Closed-loop simulator (H11a, H11b), in the separate `closed-loop-sim` repository; simulated neural activity, one participant who is also the experimenter | `closed-loop-sim/docs/specs/experiment-j-v1.md` (frozen c980ef2) | H11a (45): estimation only, no verdict (no late-day encoding model qualified under the pre-registered rule, decided before any human session); simulated neural activity. H11b (46): estimation only, no verdict; simulated neural activity |
| J-S | Offline decomposition of H11a's confound: recording day (0, 508) × encoding-model structure, in `closed-loop-sim`; simulated neural activity | `closed-loop-sim/docs/specs/experiment-js-v2.md` (frozen 56cb8d3bd028; v1 b7b9a8934158) | J-S (48): estimation only, no verdict (spec v1 frozen before any J-S outcome; v2's K1 tolerance set after the K1 diagnosis, before any new fit or outcome); offline; simulated neural activity; Monte-Carlo check failed at R = 80 |

Also run, outside the lettered experiments: H3, per-area information (item 13; [`h3-per-area-protocol-v2.md`](docs/specs/h3-per-area-protocol-v2.md); ledger 14: pre-registered; protocol amended v1→v2 before results; interpretation rule recorded before results), and four descriptive analyses with their own specs: impulse response ([`impulse-response-v1.md`](docs/specs/impulse-response-v1.md); 33), dropout mechanism ([`dropout-mechanism-v1.md`](docs/specs/dropout-mechanism-v1.md); 34), output lag, hold jitter and gain ([`output-behavior-v1.md`](docs/specs/output-behavior-v1.md); 35) and the MLP control ([`mlp-control-v1.md`](docs/specs/mlp-control-v1.md); 36).

### Original plan (2026-11-07, superseded)

Kept as written. **Superseded:** its letters differ from the experiments as run (for example, its C is channel loss and its E is the FALCON submission); see [`docs/plan.md`](docs/plan.md) for the original plan.

| | Experiment | Output |
|---|---|---|
| A | Decoder baselines on day 0: Wiener (ridge on lagged bins), steady-state Kalman, GRU, small causal transformer | Test R² and CPU inference time per 20 ms bin |
| B | Population dynamics on day 0: PCA variance, jPCA rotations, one latent-dynamics model | Velocity decoded from latents vs from spikes |
| C | Channel loss within day 0: random, connector group and whole-array loss at 10–75% | R² vs fraction lost, per decoder and fix |
| D | Drift across days: day-0 decoders tested on every later session | R² vs days elapsed; fraction recovered vs calibration data used |
| E | FALCON M2 submission of the best Experiment D method | Leaderboard position vs published baselines |

## Repo layout

```
.githooks/         # pre-commit hook: decision-log lint, claims-ledger tests, compile check of staged .py files
checks/            # verification scripts and their JSON outputs (checksums, known answers, claims-ledger builder, decision-log lint)
decoders/          # decoder implementations: linear (Wiener, Kalman), RNN (GRU), transformer
docs/              # frozen specs and claims (docs/specs/), decision log, lab notebook, reports, the original plan
experiments/       # one script per analysis; each writes its tables to results/ and its figures to figures/
falcon/            # FALCON M2: model export, Docker build context and submission scripts
figures/           # figures written by the experiment scripts
lfads/             # LFADS (lfads-torch) configs and runners for Experiment B (separate .venv-lfads)
paper/             # preprint draft: main.tex, main.pdf, refs.bib, figures, claims check
results/           # result tables and JSON written by the experiment scripts
tests/             # pytest suite
data.py            # DANDI 000688 NWB -> (spikes[T, N], velocity[T, 2], trial_ids[T]); caches to data/cache/
area2_data.py      # DANDI 000127 (Area2_Bump, Experiment C) loader; caches to data/cache/
inspect_nwb.py     # prints the contents of one NWB file
results.csv        # per-model result rows (Experiment A and later runs)
conftest.py        # pytest hook: every full-suite run writes a log to scratch/suite-logs/
requirements.lock  # pinned environment
CLAUDE.md          # working rules for the AI coding assistant used in this project
data/  models/  scratch/   # not tracked: raw data and caches, the trained-model cache, scratch outputs
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install dandi pynwb
cd data && dandi download "https://dandiarchive.org/dandiset/000688/0.250122.1735/files?location=sub-M" && cd ..
python data.py     # session summary + ridge sanity check
```

**Environment.** Python 3.12.1 with the pinned packages: `uv venv --python 3.12.1 .venv && uv pip install --python .venv/bin/python -r requirements.lock` (the lockfile's own instructions). LFADS (Experiment B) runs in a separate `.venv-lfads` with lfads-torch. Install the pre-commit hook per clone: `git config core.hooksPath .githooks`.

**Tests.** `.venv/bin/python -m pytest -q` runs the full suite; each run writes a log to `scratch/suite-logs/`. Run the cache tests (`tests/test_model_cache.py`, `tests/test_cache_wiring.py`) before reading any newly trained model's numbers.

**Regenerating results.** Each experiment's committed script regenerates its results and figures; its docstring gives the exact command, run time and outputs. Scripts that train many models have a `--train-only` step, then a scoring run (run the cache tests and the full suite in between).

| Experiment | Scripts |
|---|---|
| A | [`baselines_linear.py`](experiments/baselines_linear.py), [`baselines_gru.py`](experiments/baselines_gru.py), [`baselines_transformer.py`](experiments/baselines_transformer.py), [`template_baseline.py`](experiments/template_baseline.py), [`blocked_cv.py`](experiments/blocked_cv.py), [`uncertainty_bootstrap.py`](experiments/uncertainty_bootstrap.py) |
| B | [`experiment_b_dynamics.py`](experiments/experiment_b_dynamics.py), [`experiment_b_timecourse.py`](experiments/experiment_b_timecourse.py), [`delay_target.py`](experiments/delay_target.py); LFADS: [`lfads/run_all_day0.sh`](lfads/run_all_day0.sh) |
| C | [`experiment_c_area2.py`](experiments/experiment_c_area2.py) |
| D | [`channel_loss_random.py`](experiments/channel_loss_random.py), [`channel_loss_structured.py`](experiments/channel_loss_structured.py), [`h1_blocked_cv.py`](experiments/h1_blocked_cv.py), [`replication.py`](experiments/replication.py); robustness: [`channel_loss_retrain.py`](experiments/channel_loss_retrain.py), [`electrode_loss.py`](experiments/electrode_loss.py), [`channel_corruption.py`](experiments/channel_corruption.py), [`dropout_sweep.py`](experiments/dropout_sweep.py), [`replication_retrain.py`](experiments/replication_retrain.py) |
| H3 and other descriptive analyses | [`per_area.py`](experiments/per_area.py), [`impulse_response.py`](experiments/impulse_response.py), [`dropout_mechanism.py`](experiments/dropout_mechanism.py), [`output_behavior.py`](experiments/output_behavior.py), [`mlp_control.py`](experiments/mlp_control.py) |
| E | [`drift.py`](experiments/drift.py), [`drift_posthoc.py`](experiments/drift_posthoc.py) |
| F | [`interpretability.py`](experiments/interpretability.py), [`h8_gru_latents.py`](experiments/h8_gru_latents.py) |
| Item 28 | [`random_target.py`](experiments/random_target.py), [`e_item28_figures.py`](experiments/e_item28_figures.py) |
| FALCON M2 | [`falcon_m2.py`](experiments/falcon_m2.py) (local stages), [`falcon_m2_arm_d.py`](experiments/falcon_m2_arm_d.py), [`falcon/`](falcon/) (export, image build, submission; test scores come only from the FALCON server) |
| J | in the `closed-loop-sim` repository (its README) |
| Paper | [`paper/figures/make_figures.py`](paper/figures/make_figures.py), [`paper/trace_numbers.py`](paper/trace_numbers.py) |

**Data.**
- **Monkey M (and C, T):** DANDI 000688, version `0.250122.1735`, downloaded with the command above into `data/` (sub-C, sub-T likewise with `location=sub-C` / `sub-T`). `data/` is not tracked.
- **Monkey Han (Experiment C):** DANDI 000127 (Area2_Bump) version `0.220113.0359`, into `data/area2_bump/` (path in `area2_data.py`).
- **FALCON M2:** DANDI 000953 (draft; no published version), 20 files: 7 held-in calibration, 7 held-in minival, 6 held-out calibration; held-out evaluation data exist only on EvalAI. Clone github.com/snel-repo/falcon-challenge at 770c9b9 (release 1.0.2) to `~/falcon-challenge`, download with `dandi download DANDI:000953/draft`, and arrange the files as its README describes (`data/m2/held_in_calib/`, `data/m2/held_out_calib/`, `data/m2/minival/`). `checks/falcon_m2.sha256` holds the 20 checksums.

**Models are a cache.** `models/` is not tracked: it is a local cache of trained decoders. Reproducing any result means retraining with the experiment's committed script; run the cache tests (`tests/test_model_cache.py`, `tests/test_cache_wiring.py`) before reading new numbers.

**License:** MIT (`LICENSE`).

## Out of scope for now

Speech decoding, LLM-based decoders, human data (FALCON H1). Threshold crossings appear only in FALCON M2 (96 threshold-crossing channels); every other experiment uses sorted units (electrode-pooled in Experiment E). Possible spring follow-ups.
