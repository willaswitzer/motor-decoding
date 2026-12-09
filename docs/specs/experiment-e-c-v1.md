# Experiment E-C: drift across days on monkey C, a replication of Experiment E (H4, H5) — v1 (FROZEN 2026-12-08)

**Status: FROZEN 2026-12-08 with Willa's OK (decision log 2026-12-08, "Experiment E-C spec v1 frozen").** Drafted 2026-12-08 (draft sha256 63cb8d95424f); revised before the freeze on Willa's four decisions ("Decisions at the freeze" below). No monkey C cross-day number existed at the freeze.
- **No cross-day number exists for monkey C.** Before this spec, only metadata was read for C's later sessions: dates, trial-table counts, and electrode and unit counts from the NWB tables (`checks/e_c_session_metadata.py`, output `checks/e_c_session_metadata.json` and `.md`). No spike counts, firing rates, rate filters or decoders were computed on any C session after day 0. Day 0 (2013-10-03) was decoded only by item 15 (unit-level, day 0 only; `docs/specs/item15-replication-v1.md`).
- **Source protocol, copied unchanged wherever it applies:** `docs/specs/experiment-e-drift-v3.md` (frozen 2026-11-11; with v2's session-exclusion rule and v1's definitions as v3 keeps them) and the H4 and H5 claims wording of `docs/specs/phase1-claims-wording-v19.md` (frozen 2026-11-12; unchanged through v22). Section references "E §…" below point to v3's headings. Where this file says "as E", E's text applies word for word with "monkey M" read as "monkey C".
- **Decided here, and only because monkey C forces it:** C's day 0; the early and late windows; session exclusions; C's day-0 selection; the H5 PC count for a one-array day 0; and what counts as replicated. Each is a rule on dates and counts alone, set before any C cross-day number. The order is recorded under "Provenance of the rules".
- **Scope (frozen rule 2's scope note, audit I4):** E-C is outside rules 2 and 8's literal text (both name monkey M and its day 0). It runs under this spec, names its sessions, and is reported as a replication on monkey C, never as a test of H1–H5 on monkey M.
- Slug: `drift_c` (to be added to the manifest's E row at freeze).

## Hypotheses (README, 2026-11-07; frozen wording, quoted exactly)
- **H4:** "**Drift grows with time.** Without recalibration, a day-0 decoder's R² falls as days elapse, and the drop at days 462–508 is larger than at days 14–32."
- **H5:** "**Cheap alignment recovers most of the drift.** Latent-manifold alignment (Procrustes or CCA on the leading PCs) recovers at least half of the cross-day drop while using at most 10% of the trials a full recalibration uses."
- On monkey M (claims v19–v22): **H4 supported** (4 of 4 decoders; without duplicates 4 of 4); **H5 inconclusive** (CCA R = 0.61 [0.47, 0.73]; without duplicates 0.59 [0.46, 0.72]).

## What counts as replicated (fixed before any C cross-day number)
Each hypothesis first gets its own verdict on monkey C by E's decision rule, unchanged (below). The replication reading then follows from that verdict and M's alone.

**H4 (M: supported).**
- **Replicated:** H4 is supported on C (at least 3 of the 4 testable decoders hold the late-vs-early clause).
- **Not replicated:** H4 is not supported on C (2 or fewer of 4 hold).
- **Inconclusive:** fewer than 3 decoders are testable on C's day 0, or a window holds fewer than 3 included sessions ("Windows" below).
- Wording: "H4 replicates on monkey C (k of 4 decoders)", "H4 does not replicate on monkey C", or "the replication is inconclusive (reason)". The decoders that hold and those that do not are named.

**H5 (M: inconclusive).** M has no decided verdict, so E-C cannot replicate one; it is a second test of H5, on another monkey.
- **Supported on C:** the CI lower bound of R ≥ 0.5 → "H5 supported on monkey C; inconclusive on monkey M". Never "H5 supported" without the monkey, and never "replicated".
- **Not supported on C:** the CI upper bound < 0.5 → "H5 not supported on monkey C; inconclusive on monkey M".
- **Inconclusive on C:** the CI straddles 0.5, the feasibility rule fails, the drop gate fails, or a window holds fewer than 3 sessions → "H5 inconclusive on both monkeys".
- **Descriptive, never deciding:** whether C's CI for R contains M's point estimate (0.61), stated as "consistent with M's estimate" or not.

**Both.** The without-duplicates line (rule 13) sits next to each verdict and never changes it. If the without-duplicates verdict differs, the report says so in its first paragraph.

## Sessions (monkey C, center-out, DANDI 000688 0.250122.1735)
- **On disk:** all 53 CO sessions, 2013-10-03 to 2016-10-21, checked against DANDI's published SHA-256 (`checks/e_c_sessions.sha256`, 53 of 53).
- **Table:** `checks/e_c_session_metadata.md` (date, day, rewarded trials, n_train, n_cal, targets, units and electrodes per array).

### Day 0
- **Rule:** the earliest C center-out session that has ≥ 150 rewarded trials, ≥ 50 units after the 0.5 Hz filter on its training block (item 15's session rule, 2026-11-09), and the required fields (below).
- **Result:** 2013-10-03, the session item 15 already chose by this rule (159 rewarded trials; 71 units, 68 after the filter; M1 only). It is also C's first CO session, as 2014-02-03 is M's.
- **Why not another:** M's day 0 is its first session (frozen rule 8); the earliest eligible session keeps that, maximizes the span, and was fixed by item 15 before E-C existed. Choosing a day 0 so that C's later sessions fall in M's windows would mean choosing on the drift structure; this rule does not look at later sessions.

### Exclusions (later sessions; read from the NWB tables only, never decoding output)
A later session is excluded, and reported with its reason, counts and group, if:
1. **Missing array (E v2, unchanged):** its electrodes table lacks an entire array that day 0 records. C's day 0 records M1 only, so only a session with no M1 electrode is excluded.
2. **Too few trials (new):** it has fewer than 100 rewarded trials. Then the Experiment A split gives a test block of at least 15 trials and a calibration budget of at least 7 trials, enough for the feasibility rule's 6-target minimum. On monkey M this rule excludes nothing (its smallest session has 174).
3. **Missing fields (new):** its trial table lacks `go_cue_time` or `target_id`, or its behaviour module lacks `cursor_vel`.
- **Arrays present on day d but not on day 0:** unused, as E's channels active on day d but not on day 0. They never enter any decoder, PCA or alignment. Counted per session.
- Losses within M1 (fewer sorted units, silent electrodes) are drift and stay in, as in E.

### Windows
- **Rule:** a window keeps M's bounds if at least 3 included C sessions fall in it. Otherwise it is the window of the same width (in days, inclusive) that starts at the first included C session on or after M's lower bound.
- **Early:** M's 14–32 (width 19).
- **Late:** M's 462–508 (width 47).
- **Middle:** included sessions between the two windows. **Beyond:** included sessions after the late window. Both enter only the descriptive slope.
- **Minimum:** if either window holds fewer than 3 included sessions, H4 and H5 are "inconclusive (too few sessions)".
- **Why this rule:**
  - It keeps each window's width, so the spread of days within a window matches M's.
  - A shifted window starts at or after M's lower bound, so "the drop at days 462–508" is never tested on a shorter span than M's.
  - It takes the nearest sessions past M's bound, not the most distant. Longer spans would favour a larger late drop, and so favour replication.
- **Rejected:**
  - M's windows literally: C has no session in 462–508, so H4 and H5 would be untestable by construction.
  - Every session from day 462 on as "late": spans up to about 2.2 times M's longest, mixing clusters a year apart; it favours H4.
  - A late window chosen to match M's session count: that ties the window to how many sessions C happens to have, not to the days in the hypothesis.

### Applied to monkey C (from `checks/e_c_session_metadata.md`)
- **Exclusions: none.** Every later session has the M1 array (96 electrodes), at least 152 rewarded trials, and all three fields. **52 later sessions are included.**
- **Early (M's 14–32 kept; 4 sessions ≥ 3):** 2013-10-22 (+19), 10-23 (+20), 10-31 (+28), 11-01 (+29).
- **Late (M's 462–508 holds no C session, so it shifts):** C's first session on or after day 462 is 2015-03-09 (+522), so the window is 522–568. It holds 5 sessions: 2015-03-09 (+522), 03-11 (+524), 03-12 (+525), 03-13 (+526), 03-19 (+532).
- **Middle (slope only):** 2013-12-03 (+61), 12-04 (+62), 12-19 (+77), 12-20 (+78).
- **Beyond (slope only):** 39 sessions, 2015-06-29 (+634) to 2016-10-21 (+1114).
- **Mean days:** early 24.0 (M 24.8); late 525.8 (M 492.5), 7% further from day 0.
- **Feasibility, measured beforehand:** every late session's first n_cal training trials (42 to 72) cover all of its targets (8 of 8; 2015-03-13 has 9 target ids, 9 of 9). The feasibility rule cannot fail on C. A calibration trial whose target day 0 lacks is unused (E's pairing rule).

## Where monkey C differs from monkey M, and how this spec handles it
| | Monkey M (E) | Monkey C (E-C) | How this spec handles it |
|---|---|---|---|
| Day 0 | 2014-02-03 (frozen rule 8) | 2013-10-03, by item 15's rule | Day-0 rule above; outside rule 8's literal text (scope note) |
| Arrays on day 0 | M1 + PMd (96 + 96 electrodes) | M1 only (96) | Inputs are M1 channels only; the missing-array rule can fire only on M1 |
| Arrays later | 2 sessions without PMd (excluded, middle group) | the 14 sessions of 2016 (beyond group) add a PMd array | PMd is never read (decoders, PCA, alignment, duplicates); counted per session |
| H5 latent space | 10 M1 + 15 PMd PCs (25) | 10 M1 PCs | E's k for M1; all channels if fewer than 10 pass |
| Day-0 units (all sorted, no filter) | 114 (34 M1, 80 PMd) on 77 electrodes; 75 channels after the filter | 71 (M1) on 47 electrodes; channels after the filter not computed (≤ 47) | Same filter; fewer inputs could fail the testability floor, which makes H4 inconclusive by E's rule |
| Units in the late window (counts only) | 37–90 units; 12–22 M1 electrodes with units | 72–91 units on 42–56 M1 electrodes | Nothing to handle: within-array loss is drift (E); channel counts reported as E |
| Span and sessions | days 0–508; 22 sessions | days 0–1114; 53 sessions | Windows rule; middle and beyond groups enter only the slope |
| Early window | 14–32, 6 sessions | 14–32, 4 sessions | Kept; the 3-session minimum; coarser bootstrap (limits) |
| Late window | 462–508, 11 sessions | 522–568, 5 sessions | Shifted by the windows rule; 7% further in mean days (limits) |
| Excluded sessions | 2 (missing PMd) | 0 | Rules above |
| Day-0 trials | 182 rewarded; 28 test trials | 159 rewarded; split about 111 / 24 / 24 | None; noisier K denominator (limits) |
| Late-window trials and H5 budget | 174–536 rewarded; n_cal 12–37 (12–13 in 9 of 11) | 606–1,039 rewarded; n_cal 42–72 | The 10% rule is H5's wording and stays; C's alignment gets 3–6 times M's trials (limits); a descriptive line caps the budget at 13 trials (added at the freeze) |
| Targets | 8 on day 0; 9 ids in one session | 8 on day 0; 9 ids in 2015-03-13 | E's pairing rule |
| Electrode matching | by label | by label; the M1 label set is identical in all 53 files (hash in the metadata) | As E; whether the physical mapping is unchanged cannot be read from the files (limits) |
| Rule 13, day 0 | `checks/unit_synchrony.json` | `checks/unit_synchrony_item15.json` (sub-C) | Same method and thresholds; later sessions checked on M1 units only |
| Decoder settings | selected on M's day 0 | reselected on C's day-0 validation block | E's prep procedure; M's sizes not carried over |

## Copied from E unchanged
Each item below is E's rule, word for word, with monkey C's day 0 and sessions.
- **Input space (E §Input space):** electrode-pooled channels (each electrode's sorted units summed; electrodes matched across days by label); day 0's channel set from the 0.5 Hz filter on day 0's training block; silent electrodes as zeros; causal smoothing SD 2.5 bins; array of a channel = its electrode group. Only arrays day 0 records are read (C: M1).
- **Day-0 statistics carry over (E §Day-0 statistics, CHOICE A strict decides):** nothing is refitted on day d in the naive arm; the re-normalized arm (moment matching on day d's calibration bins) is reported, not deciding, for the H4 family.
- **Conditions per later session (E §Conditions):** day 0, naive, re-normalized (descriptive), aligned (H5; CCA decides, Procrustes reported), full recalibration (descriptive; day d's own 0.5 Hz filter; Wiener, Kalman, GRU and Transformer at seeds 1–3, the PC Wiener with day d's PCA). **Full recalibration is limited (Willa, at the freeze); see "Full recalibration: which sessions".**
- **H5's calibration budget (E §H5's calibration budget, v3):** n_cal = floor(0.1 × n_train(d)), the first n_cal training trials in time order; day d's PCA on day d's own pooled channels of the arrays day 0 records that pass the 0.5 Hz filter on the calibration bins, k_d = min(day 0's k, channels, rank); pairing against day 0's condition averages on the −200 to +800 ms go-cue window (51 bins); CCA and Procrustes maps, including the reduced-k forms; the feasibility rule (6 of 8 targets; more than a third of the late group below 6 → inconclusive).
- **Measures (E §Measures):** R² on each test block with trial-bootstrap CIs; K(d) = R²_naive(d) / R²_day0, seed-matched (per seed, then averaged); drop(d), gain(d); secondary recovery over the full-recalibration gap; behaviour similarity; channel counts.
- **Bootstrap (E §Decision rules, Intervals):** 2,000 resamples; sessions resampled within each group, test trials within each drawn session (`bootstrap.resample_counts`), day 0's test trials once per resample, deep seeds averaged within each resample; 2.5th to 97.5th percentiles; the seed-and-session 2·SE next to it.
- **H4 rule (E §Decision rules, H4):** per decoder, mean K(late) − mean K(early) with a 95% CI entirely below 0; supported if at least 3 of the 4 (Wiener, Kalman, GRU, Transformer) hold; otherwise not supported; floors deep ≥ 0.30, linear ≥ 0.20 on day 0's test block; fewer than 3 testable → inconclusive. Descriptive, not deciding: the slope of K against log10(days) over all included later sessions (sessions resampled within early, middle, late and beyond), and the early-group mean K against 1.
- **H5 rule (E §Decision rules, H5):** on the late group, R = mean(gain) / mean(drop) for the PC Wiener with CCA; gates first (feasibility, then the drop gate: the CI lower bound of the late mean drop ≤ 0.05 R² → inconclusive); then supported if the CI lower bound ≥ 0.5, not supported if the upper bound < 0.5, inconclusive if it straddles. Reported: PC GRU, and Procrustes for both. Sensitivity (v3): late sessions aligned at the full k only.
- **Rule 13 (E §Rule 13):** duplicates on day 0 from `checks/unit_synchrony_item15.json` (sub-C; item 15's run of `checks/unit_synchrony.py`'s method on 2013-10-03); on every included later session from a new check on its M1 units only, run before any decoding with the same method and thresholds (`checks/unit_synchrony_e_c.py`, to be written). Item 15's cluster drop rule, applied BEFORE pooling. Repeated: the four H4 decoders and the PC Wiener and PC GRU (CCA and Procrustes). Not repeated: the dropout GRU, the re-normalized arm, full recalibration.
- **Descriptive add-ons (E, CHOICE B):** GRU+dropout (per-chunk rate ~U(0, 0.5)), seeds 1–5, reported with the H4 family, outside H4's rule.
- **Re-centering control (POST HOC in E, 2026-11-12; carried over here as a descriptive line, still labelled post hoc):** the PC Wiener on the late group with day d's channels moment-matched to day 0's on day d's calibration bins, then day 0's PCA and decoder, no alignment map; R with its CI next to CCA's and Procrustes's, and the paired difference R(CCA) − R(re-centred) on the same resamples, both variants. As in E it is an upper bound on alignment's own contribution (CCA also sees day d's own channels). It never decides or re-decides H5.
- **Outputs and gates (E §Outputs):** `results/drift_c_sessions.csv`, `results/drift_c_summary.csv`, rows in `results.csv` (experiment `drift_c`); a cache gate `tests/test_drift_c_cache.py` that rebuilds every new request independently and runs before any number is read; new models carry `"experiment": "drift_c"` in their input spec, and `tests/test_cache_wiring.py` leaves them to that gate; the full suite after every run that adds models (rule 12).
- **Code:** a new script `experiments/drift_c.py` that imports `experiments/drift.py`'s functions unchanged. `data.py` and `decoders/` are not changed (rule 11). Before any C number is read, `experiments/drift.py --summary-only ad81f9a` must rebuild E's committed outputs byte for byte, so E is untouched.

## Full recalibration: which sessions (Willa, at the freeze)
- **Every session in the early window, every session in the late window, and day 0 get full recalibration.** That is the 4 early sessions (2013-10-22, 10-23, 10-31, 11-01) and the 5 late sessions (2015-03-09, 03-11, 03-12, 03-13, 03-19), each with E's full-recalibration procedure unchanged: day d's own 0.5 Hz filter on its training block, the day-0 settings and sizes, Wiener and Kalman, GRU and Transformer at seeds 1–3, and the PC Wiener with day d's per-array PCA fitted on its training bins. 9 × 2 × 3 = 54 deep models.
- **Day 0:** its full recalibration is its own day-0 decoders. They are trained on day 0's training block with day 0's filter and settings, which is the full-recalibration procedure applied to day 0. Its full-recalibration row is reported at seeds 1–3, like every other full-recalibration row; no extra model is trained for it.
- **Every other session (the 4 middle and 39 beyond sessions) gets no full recalibration.** Those sessions are descriptive only: they get the naive, re-normalized and aligned arms and enter only the descriptive slope, never a verdict.
- **What this changes:** nothing that decides. H4 never uses full recalibration; H5's deciding quantity uses the naive and aligned arms; its secondary recovery over the full-recalibration gap uses the late group only, which keeps full recalibration.

## Descriptive lines added at the freeze (Willa; they never decide or re-decide anything)
- **H5 with the calibration budget capped at 13 trials (descriptive).** On each late session, n_cal_cap = min(n_cal(d), 13): the first 13 training trials in time order (every late session has 42–72, so the cap binds on all 5). It matches M's late-group budget (12–13 trials in 9 of 11 sessions). Everything the aligned arm fits on day d uses these trials only: day d's own-channel PCA (the 0.5 Hz filter on these calibration bins; k_d = min(10, channels, rank), with E's reduced-k maps) and the CCA and Procrustes maps against day 0's condition averages. Reported for the PC Wiener: R_cap = mean(gain_cap) / mean(drop) over the late group, with its CI on the same bootstrap resamples as the primary H5, for CCA and Procrustes, in both variants (all units; without duplicates), next to the primary R. The targets covered by each session's 13 calibration trials are listed; no feasibility gate and no verdict apply. If its reading differs from the primary H5's, the report says so, labelled descriptive.
- **H4 with medians (descriptive; post hoc in E, pre-declared here).** For each of the four deciding decoders, median K(late) − median K(early), with its CI on the same bootstrap resamples as H4, in both variants, next to the mean contrast. It never decides H4. E's other post hoc H4 line (dropping the most extreme late session) is not carried over.

## C's day-0 selection (C's day-0 validation block only)
E's prep procedure (`experiments/drift_day0.py`; frozen rules 9 and 10), on C's 2013-10-03 Experiment A split (111 / 24 / 24 trials by round(0.70 n) and time order; the exact counts are those of `common.split_trials` on the binned trials):
- **H4 family:** Wiener and Kalman (pva) re-selected over Experiment A's grids with rule 10 (`per_area.fit_linear`); GRU hidden {128, 256, 512} and Transformer d_model {32, 64, 128}, seed 0 only, rule 10 at the edges (extend once by doubling or halving; stop when the step gains < 0.01 validation R²); then seeds 1–5 at the chosen sizes. M's sizes are not carried over.
- **GRU+dropout:** at the chosen GRU size, seeds 1–5.
- **H5 family:** day 0's per-array PCA on the smoothed pooled channels of the training bins, centred, unscaled. C has one array, so the PC input is the leading **10 M1 PCs** (E's k for M1), not 10 + 15; if fewer than 10 M1 channels pass the filter, all of them. PC Wiener re-selected with rule 10; PC GRU hidden {128, 256, 512}, seed 0, rule 10, then seeds 1–5.
- **Testability floor:** as E (deep ≥ 0.30, linear ≥ 0.20, day 0's test block). Item 15's unit-level day-0 numbers do not count; the floor is read on the electrode-pooled day-0 models.
- **Blind order (as E's prep):** the day-0 models are trained and scored on day 0 only, with every loader guarded against other C sessions, before any later session is loaded for decoding.

## Run order (after the freeze)
1. Duplicate check on every included later session (`checks/unit_synchrony_e_c.py`).
2. Day-0 selection and training (guarded to day 0), cache gate, full suite.
3. E's outputs rebuilt byte for byte; then scoring of all later sessions; cache gate; full suite.
4. Report: verdicts and limits first; the replication reading; rule-13 lines; descriptive and post hoc lines labelled.

## Cost (estimate)
- **Duplicate check:** 52 sessions, M1 units only; about 3–4 h (E: 21 sessions, 1.5 h).
- **Day-0 models:** selection at seed 0 (GRU, Transformer and PC GRU grids plus any rule-10 extensions), then seeds 1–5 of GRU, Transformer, GRU+dropout and PC GRU (20) and the rule-13 GRU, Transformer and PC GRU (15): about 45 models.
- **Full recalibration (limited at the freeze):** the 9 early and late sessions × 2 × 3 = 54 deep models, the late ones on sessions of 606–1,039 trials; day 0 needs none extra.
- **In all:** about 100 models, roughly 3–4 h at E's rate (155 models in 3–4 h, larger sessions here), plus scoring and the capped-budget line (no training).

## Known limits, stated in advance
- **Scope:** offline; monkey C only; electrode-pooled sorted units (merges units the sorter separated); one array (M1).
- **Late window shifted:** H4 on C compares days 19–29 with days 522–532, not 462–508; the late sessions are 7% further from day 0 in mean days than M's. The five late sessions fall within 10 days, so "late" is one epoch.
- **Few sessions:** 4 early and 5 late (M: 6 and 11). The session bootstrap is coarser than E's and its coverage is untested at these sizes; the seed-and-session 2·SE is reported next to it.
- **Day 0's test block is 24 trials** (M: 28), so K and drop share a noisier denominator.
- **Much larger late sessions:** 3.8–6.5 times day 0's rewarded trials, so larger test blocks and an H5 budget of 42–72 calibration trials (M's late group: mostly 12–13). H5 on C tests 10% of a much larger session, which may make alignment easier; this is stated next to H5's result, with the 13-trial capped line beside it.
- **Behaviour drifts too:** behaviour similarity is reported next to R², as E.
- **Electrode identity:** the M1 label set is identical across all 53 files; whether each label is the same physical electrode on every day cannot be checked from the files.
- **Day 0 is not unseen:** item 15 decoded 2013-10-03 at the unit level (H1). E-C's electrode-pooled day-0 models are new, and no later C session has been decoded.
- **Single replication:** one more monkey; a disagreement with M is reported as such, never averaged away.

## Decisions at the freeze (Willa, 2026-12-08)
1. **H5 reading:** as drafted. C's H5 gets its own verdict, reported next to M's, and is never called replicated.
2. **Calibration budget:** a descriptive H5 line with the budget capped at 13 trials per late session is added ("Descriptive lines added at the freeze"). It never decides anything.
3. **Full recalibration:** limited, on the condition that every early-window session, every late-window session and day 0 get full recalibration; every other session is descriptive only ("Full recalibration: which sessions").
4. **H4 medians:** added as a descriptive line ("Descriptive lines added at the freeze").

## Provenance of the rules
- 2026-12-08, before C's metadata table was read: the exclusion thresholds (100 rewarded trials; fields), the window rule and the 3-session minimum were written down (session scratchpad), knowing only C's file names, dates and sizes from the DANDI listing and item 15's day-0 record. That file is committed unchanged as `docs/e-c-rules-before-metadata-2026-12-08.md`. Its timing is stated, not independently verifiable: it was not committed before the table was read.
- 2026-12-08, after the metadata table: the exclusions (none) and the windows were applied as written; the differences, cost and limits sections were filled in from the table. No rule changed after the table was read. The one rule added after it, the duplicate check on M1 units only, follows from the earlier rule that arrays absent on day 0 are never read (C's 2016 PMd array).
- 2026-12-08, at the freeze: Willa's four decisions above; no C cross-day number existed.
