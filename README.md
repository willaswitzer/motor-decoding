# How motor decoders fail and what brings them back

Decoders for 2D hand velocity from monkey motor cortex, and a measurement of how they fail when recording channels drop out within a day and when the recording drifts across days. The project tests which cheap fixes recover the loss without a full recalibration, and submits one method to the FALCON benchmark.
*Amendment 2026-11-09:* "hand velocity" above means the recorded velocity of the on-screen cursor; the NWB files record no hand series, hand-to-cursor gain or display latency (`checks/cursor_label_check.json`). The analyses are unchanged.

**Paper draft:** [`paper/main.pdf`](paper/main.pdf).

## Status and results (2026-12-07)

**Where the claims live.** Every result is worded in the frozen claims files; quote them, not this README. The current version is **claims v22**, which carries v19's Experiment E bullets, v20's FALCON M2 bullets and v21's Experiment J bullets unchanged:

| File | sha256 | Commit |
|---|---|---|
| `docs/specs/phase1-claims-wording-v19.md` (Experiment E) | `2e0629b7152fe9d15e43ea36fd5a177f98ce981dc8a3c218310ec3d0ea3ced9a` | e89d611 |
| `docs/specs/phase1-claims-wording-v20.md` (FALCON M2) | `83154478b686f0bfb630b54f70187db5492b3b0645a131cd58b8953959ba4266` | 6636813 |
| `docs/specs/phase1-claims-wording-v21.md` (Experiment J) | `2c6ecbba624d37c7aaaf7221aeafc8537aa16d55f3cdfc2a758d536813ace260` | b3943e5 |
| `docs/specs/phase1-claims-wording-v22.md` (current) | `cbf4128e62965ac793d68abebc2db0e2e9b05f9b42583e8316ffe9fc8bd71b00` | b0d2bd7 |

v22 adds J limitation 8: H11a confounds recording day with encoding-model structure.

`docs/claims-ledger.md` lists every claim with its status. The paper draft is in [`paper/`](paper/) (`main.tex`, `main.pdf`, `claims-check.md`).

**Drift results in brief** (quoted from claims v22; each claim's limits are in the file and apply in full):
- **H4 (Experiment E; offline, monkey M):** "H4 is supported under the frozen rule (4 of 4 decoders): without recalibration, a day-0 decoder keeps less of its R² at days 462–508 than at days 14–32"
- **H5 (Experiment E):** "H5 is inconclusive under the frozen rule: CCA alignment on the leading PCs recovers 0.61 [0.47, 0.73] of the late group's drop (PC Wiener), an interval that straddles the 0.5 bar (without duplicates 0.59 [0.46, 0.72])."
- **P-F1 (FALCON M2; monkey N):** "P-F1 is supported under the frozen rule: on FALCON M2's held-out sessions, held-out R² orders a static GRU (a) 0.037 < the same GRU with causal online normalization (b) 0.244 < the GRU fine-tuned on each held-out day's calibration data (c) 0.324, steps +0.207 and +0.080, each at least the 0.01 required (one submission per arm; no intervals)."
- **H11a and H11b (Experiment J; estimation only, no verdict):** the neural activity in Experiment J is **simulated** (an encoding model fit to monkey M), and there is one participant, who is also the experimenter. The J results and their limits are in claims v22 and in the separate `closed-loop-sim` repository.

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

## Fixed analysis choices

- 20 ms bins. Linear decoders get spikes smoothed with a 50 ms Gaussian; deep decoders get raw bins.
  - *Amendment 2026-11-08 (logged after results):* every decoder, the deep ones included, gets the same causally smoothed inputs (50 ms half-Gaussian), for a fair comparison. The original line above is kept as pre-registered. See `docs/decision-log.md`, "Amendment to frozen rule 3".
- Rewarded trials only (`result == "R"`).
- Within a session, trials are split 70/15/15 into train/validation/test in time order. All model selection uses validation only; test is touched once per model.
- 5 seeds per condition, reported as mean ± SD.
- Primary metric: R² on held-out velocity. Also reported: correlation per axis and mean absolute error in cm/s.
- Training session for cross-day experiments: day 0 (2014-02-03).

## Experiments

| | Experiment | Output |
|---|---|---|
| A | Decoder baselines on day 0: Wiener (ridge on lagged bins), steady-state Kalman, GRU, small causal transformer | Test R² and CPU inference time per 20 ms bin |
| B | Population dynamics on day 0: PCA variance, jPCA rotations, one latent-dynamics model | Velocity decoded from latents vs from spikes |
| C | Channel loss within day 0: random, connector group and whole-array loss at 10–75% | R² vs fraction lost, per decoder and fix |
| D | Drift across days: day-0 decoders tested on every later session | R² vs days elapsed; fraction recovered vs calibration data used |
| E | FALCON M2 submission of the best Experiment D method | Leaderboard position vs published baselines |

## Repo layout

```
data.py            # NWB -> (spikes[T, N], velocity[T, 2], trial_ids[T]); caches to data/cache/
inspect_nwb.py     # prints the contents of one NWB file
decoders/          # (to come)
experiments/       # one script per experiment, each regenerates its figure (to come)
figures/
results.csv
data/              # not tracked by git
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install dandi pynwb
cd data && dandi download "https://dandiarchive.org/dandiset/000688/0.250122.1735/files?location=sub-M" && cd ..
python data.py     # session summary + ridge sanity check
```

**Data.**
- **Monkey M (and C, T):** DANDI 000688, version `0.250122.1735`, downloaded with the command above into `data/` (sub-C, sub-T likewise with `location=sub-C` / `sub-T`). `data/` is not tracked.
- **FALCON M2:** DANDI 000953 (draft; no published version), 20 files: 7 held-in calibration, 7 held-in minival, 6 held-out calibration; held-out evaluation data exist only on EvalAI. Clone github.com/snel-repo/falcon-challenge at 770c9b9 (release 1.0.2) to `~/falcon-challenge`, download with `dandi download DANDI:000953/draft`, and arrange the files as its README describes (`data/m2/held_in_calib/`, `data/m2/held_out_calib/`, `data/m2/minival/`). `checks/falcon_m2.sha256` holds the 20 checksums.

**Models are a cache.** `models/` is not tracked: it is a local cache of trained decoders. Reproducing any result means retraining with the experiment's committed script; run the cache tests (`tests/test_model_cache.py`, `tests/test_cache_wiring.py`) before reading new numbers.

**License:** MIT (`LICENSE`).

## Out of scope for now

Speech decoding, LLM-based decoders, human data (FALCON H1), threshold crossings (not in this dataset). Possible spring follow-ups.
