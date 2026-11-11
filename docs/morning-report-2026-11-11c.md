# Morning report — 2026-11-11 (c): overnight queue

## Read first: item 28 was not run
- Your queue said: "Item 28: I pre-approve freezing its spec with the choices I confirmed". No message confirming item 28's choices reached this session. The last messages it holds are the 11-11b decisions block (whose item 5 settled only the target-template rule) and this queue. The same applies to step 3's "apply my rule changes": no E rule changes reached it.
- So item 28's spec is **not frozen and nothing was run**, because freezing on my own recommendations would go beyond the pre-approval. The E draft's rules are **unchanged** and quoted below for review. If you did send a reply, it was lost; please resend the choices.
- Everything else in the queue ran in order, with no overlap and no repo writes during runs.

## 1. Audit fixes (done)
The approved list was the one in my last report, with the save_model guard first.

| Fix | Commit |
|---|---|
| `save_model` refuses any model whose pickle names a `__main__` class (the model or anything it holds). It writes to a temporary file with the same name, scans it, then moves it into place. | `7a02275` |
| The mechanism test at `test_dropout_mechanism.py:44-46` now runs the per-bin norm through `offset_sensitivity` itself; 2 mutants of its own source must fail. | `4ce2ac0` |
| L2: `--ignore`, `--ignore-glob`, `-x` and `--maxfail` runs are no longer logged as full; logs record the collected count. | `8c3f65e` |
| L4 (a)–(c) in the literature doc. The (b) ranges were re-derived from `results/output_behavior.csv`. | `c5c8f10` |
| I4: dated scope note under frozen rule 2 (wording unchanged), plus a decision-log entry. | `a1e6a98` |

- **Suite:** 282 passed of 282 collected, 0 failing (`scratch/suite-logs/suite-20261111-052421.log`).
- **Not done: L6.** The remaining readability work spans 11 phase-2 scripts. Each needs batch B's proof (a re-score per experiment). Editing `channel_corruption.py` or `corruption_training.py` would change 10 cached models' keys. Deferred to a batch C for you to schedule; the audit file records this.

## 2. Item 28: not run (see above). Choices to confirm
| Choice | Options | Recommended |
|---|---|---|
| CHOICE 1, training regime | (a) within-session; (b) cross-task transfer of day-0 CO decoders, which needs E's electrode-pooled inputs; (c) both | (a) first |
| CHOICE 2 | run the oracle direction-sector templates (ii), or (i) only | (i) only |
| CHOICE 3, ranking rule | "deep > linear" per session as item 9, counted as k of 6; or one pooled test | per session, "k of 6", descriptive |
| CHOICE 4 | add RT robustness (H1's 50% zeroed loss on RT), descriptive | your call; no recommendation in the draft |

Already fixed by your 11-11b rule: the speed-profile template (iii) is the headline baseline; the endpoint template (i) appears only as "oracle-target template (uses the reach endpoint)"; the trial is the resampling unit.

With the choices confirmed, the next steps are: freeze, script, run, cache gate, suite.

## 3. Experiment E prep, blind (done; DESCRIPTIVE, not a test of H4 or H5)

**Limits first**
- **Day 0 only.** Monkey M, 2014-02-03; no later session's data was loaded, scored or looked at. The script's loaders refuse any other file before opening it, and `list_sessions` is disabled. The run records the files it opened: only `sub-M_ses-CO-20140203_behavior+ecephys.nwb`, in both the training and scoring runs.
- **Test block:** Experiment A's, 28 trials.
- **Comparison with unit-level decoders:** points only, with no paired interval.
- **No rule-13 line.** This is prep, not a headline result. Note for the spec: with electrode pooling, a duplicate pair on one electrode is summed into a single channel. How rule 13 applies to pooled channels is a spec question.
- **Not trained:** the channel-dropout GRU (CHOICE B, unconfirmed) and the PC family for H5 (CHOICES C/D, unconfirmed).
- **Spec status:** not frozen; this run fixes nothing in it.

**Inputs**
- 114 sorted units on 77 of the 192 electrodes, summed per electrode.
- The 0.5 Hz filter on the training block keeps **75 channels**. The unit-level Experiment A input has 100 units.

**Selection (Experiment A's procedure, rules 9 and 10)**
- **GRU:** hidden 512. Validation R²: 128 0.639, 256 0.700, 512 0.709. Rule 10 extended the grid to 1024 (0.717), a gain of 0.0085 < 0.01, so the size stays 512.
- **Transformer:** d_model 32. Validation R²: 32 0.657, 64 0.634, 128 0.646. Rule 10 checked 16 (0.604), which is lower.
- **Wiener:** n_lags 40, alpha 1e5 (validation R² 0.458).
- **Kalman (pva):** lag 0, q_scale 0.1, r_shrink 0.5 (validation R² 0.368).
- **Models cached:** 18 (seed-0 selection plus seeds 1–5).

**Day-0 test-block R² (trial-bootstrap 95% CI; deep: mean of seeds 1–5 ± SD)**

| Decoder | Electrode-pooled | Unit-level (Experiment A, for reference) | Testable (floor) |
|---|---|---|---|
| Wiener | 0.540 [0.475, 0.586] | 0.578 | yes (≥ 0.20) |
| Kalman | 0.406 [0.350, 0.449] | 0.429 | yes |
| GRU | 0.754 [0.698, 0.799], SD 0.009 | 0.776 | yes (≥ 0.30) |
| Transformer | 0.669 [0.619, 0.706], SD 0.021 | 0.724 | yes |

- **Reading (descriptive):** pooling costs 0.02–0.06 R² on day 0 (largest for the Transformer), and the deep > linear order holds. All four decoders clear the draft's testability floor, so none would be excluded from H4.

**Gates**
- The cache gate (`tests/test_drift_day0_cache.py`, plus `test_cache_wiring` and `test_model_cache`) passed before any score was read.
- **The rule-12 suite after training FAILED 1 test** (`scratch/suite-logs/suite-20261111-055140.log`). `test_cache_wiring` had no branch for the pooled models. I added one that rebuilds their requests independently (`d3ce957`).
- **Suite before scoring:** 287 passed of 287 (`suite-20261111-060208.log`).
- **Suite after scoring:** 287 passed of 287 (`suite-20261111-061037.log`).

**Commits**
- `aa784eb`: script and tests.
- `1b38aaf`: selection output.
- `d3ce957`: gate fix.
- `48885ad`: scores.

## 4. Experiment E: rules for your review (unchanged; no rule changes reached me)
K(d) = R²_naive(d) / R²_day0, seed-matched. Early group: days 14–32 (6 sessions); late group: days 462–508 (11 sessions).

**H4** (the electrode-pooled family: Wiener, Kalman, GRU, Transformer; each decoder separately). H4 is supported for a decoder if both clauses hold:
1. **"R² falls as days elapse":** the slope of K(d) against log10(days elapsed), over all 21 sessions, has a bootstrap 95% CI below 0 (CHOICE F).
2. **"The drop at days 462–508 is larger than at days 14–32":** mean K(late) − mean K(early) has a bootstrap 95% CI below 0.

Across decoders (CHOICE G):
- **Supported** if both clauses hold for all four decoders.
- **Not supported** if neither clause holds for any decoder.
- **Partly supported** otherwise, with the decoders named. The README has no "partly"; if you prefer, this case becomes "not supported", with the per-decoder results reported.
- **Not testable:** a decoder whose day-0 R² is below the floor (deep < 0.30, linear < 0.20). It is reported but not counted. On today's day-0 numbers, all four clear the floor.

**H5** (the PC family; the deciding decoder per CHOICE D; the method per CHOICE E)
- **Where:** the late group.
- **Group recovery:** R = mean(aligned − naive) / mean(day 0 − naive) over the late sessions, a ratio of group means.
- **Calibration budget:** n_cal = floor(0.1 × n_train(d)), using the first n_cal training trials of day d, each paired with day 0's condition average for the same target.
- **Supported** if R's bootstrap 95% CI lower bound is ≥ 0.5.
- **Not supported** if the CI's upper bound is < 0.5.
- **Inconclusive** if:
  - the CI straddles 0.5;
  - the feasibility rule fails (more than a third of the late group covers fewer than 6 of 8 targets);
  - the late group's PC drop is not above 0.

**Intervals:** a session-level bootstrap, 2,000 resamples; sessions are resampled within each group, then test trials within each drawn session; deep seeds are averaged. Limit: with 6 early sessions the interval is coarse.

**Choices A–I** (draft recommendations in bold)

| Choice | Question | Options (**recommended**) |
|---|---|---|
| A | Day-0 statistics on day d | **Strict carry-over of every day-0 normalization**; a re-normalized arm (input z-scores recomputed on the calibration trials) reported, not deciding |
| B | Channel-dropout GRU (0.5) in the H4 family, descriptive | **Yes**, outside H4's rule |
| C | k PCs | **10 for M1 + 15 for PMd, aligned per array (as Gallego)**, or one PCA over all channels with k = 10 |
| D | Which PC decoders decide H5 | **Wiener decides, GRU reported**, or both decide |
| E | Alignment method | **CCA decides**, Procrustes reported |
| F | H4 trend measure | **slope on log10(days)**, "early mean K < 1" reported; or slope on days; or early mean K < 1 alone |
| G | H4 across decoders | **all 4 decoders**, or at least 3 of 4 |
| H | H5 criterion | **CI lower bound ≥ 0.5**, or point estimate ≥ 0.5 (weaker) |
| I | Monkey C's day 0 | its first session, or 2013-10-03 for continuity with item 15; decided at download time |

The proposed README amendment text (input space set before any cross-day result) is in the draft, under "Input space".

## Decisions for you
1. Resend item 28's four choices (section 2); then I freeze and run it.
2. E: approve or change the H4/H5 rules and choices A–I, plus the README amendment. Then freeze, and run the cross-day part on monkey M.
3. Schedule batch C (L6) or drop it.
4. Still open from before: deleting `figures/fig4_robustness_draft.png`.
