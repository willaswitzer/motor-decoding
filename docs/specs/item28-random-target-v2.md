# Item 28: decoding on random-target sessions — v2 (FROZEN 2026-11-11)

**v2 amendment (2026-11-11, before any result; replaces v1, which stays unchanged):** the blocked-CV ranking uses GRU and Transformer **seeds 1–3** in each fold, not 1–5 (Willa). Reason: runtime; 6 sessions × 5 folds × 2 decoders × 5 seeds made blocked CV most of the run. The first run under v1 was stopped before any score was computed. Its 12 cached models and its log were discarded unread (Willa). The Experiment A test block keeps seeds 1–5 for the plain decoders. Nothing else changes.

- **Drafted** 2026-11-11 (not frozen), revised 2026-11-11 (b) with Willa's rule: "use recorded target positions if the trial table has them; an endpoint-inferred template is an oracle and may only appear labelled as such."
- **Frozen** 2026-11-11 with Willa's four choices (decisions on morning report 11c): CHOICE 1 (a) within-session; CHOICE 2 the endpoint oracle (i) only; CHOICE 3 per session, "k of 6", descriptive; CHOICE 4 yes, RT robustness (H1's 50% zeroed loss), descriptive, seeds 1–3. Willa pre-approved the freeze with these choices.
- **Operational details** that the draft left open are fixed below, before any RT result, and are marked *(fixed at freeze)*. Nothing on RT sessions has been run except the read-only loader, trial-structure and target-field checks.
- Slug: `random_target`. **Every result is DESCRIPTIVE**: no pre-registered hypothesis is tested, and no verdict on H1–H8 changes.

## Question
Every result so far is on center-out (CO) reaching: 8 fixed targets and stereotyped reaches, which is why a no-neural task-structure template scores R² ≈ 0.52 there. Random-target (RT) sessions break that structure. Do the decoder rankings, and the decoders' margin over task structure, hold when targets are not fixed?

## Sessions (monkey M, on disk)
- 6 RT sessions: 2014-01-14, 01-15, 01-16, 02-14, 02-21, 02-24 (the first three before CO day 0, the last three between days +11 and +21).
- **Loader:** `data.py` loads RT files unchanged (checked read-only on 2026-11-11); no frozen-rule-11 change.
- **Trial structure:** each trial chains up to 4 reaches, with one go cue per reach (`go_cue_time_array`).
- **Recorded target positions: none** (`checks/rt_target_fields.json`): no `target_corners` column; `target_id` is 1 for every reach; the only behaviour series are cursor position, velocity and acceleration. A target position can only be inferred from the cursor, which uses future data (an **oracle**, Willa).
- **Rewarded trials without go-cue times** *(fixed at freeze; counted read-only through `data.py` while writing this spec, no decoding)*: 17–38 rewarded trials per session (10–18%) have every go-cue entry NaN, although their movements look like the others' (median peak speed 22–25 vs 19–24 cm/s). One trial on 2014-02-14 has 1 go cue; all others have 4.

## Decoders and protocol (CHOICE 1: (a) within-session)
- **Decoders:** Wiener, Kalman (pva), GRU and Transformer; plus channel dropout for the deep decoders (Experiment A's scheme: per-chunk rate ~U(0, 0.5), dead units zeroed).
- **Split:** within each RT session, the Experiment A protocol: 70/15/15 by trial, in time order. The test block is scored on all bins of its rewarded trials, with trial-bootstrap CIs.
- **Inputs:** the 0.5 Hz filter on the session's training block, then causal smoothing (SD 2.5 bins).
- **Settings re-selected per session**, by item 15's procedure (frozen rules 9 and 10; `experiments/replication.py`'s `per_area.fit_linear` and `select_size`):
  - Wiener and Kalman over Experiment A's grids;
  - GRU hidden {128, 256, 512} and Transformer d_model {32, 64, 128}, with seed 0;
  - rule 10 at the grid edges: double or halve while the gain is ≥ 0.01 validation R².
  - Every validation score is logged.
- **Seeds** *(fixed at freeze)*:
  - Plain GRU and Transformer: seeds 1–5.
  - Dropout variants: seeds 1–3, the seeds of CHOICE 4. Their clean R² is also reported on seeds 1–3.
- **Testability floor** *(fixed at freeze; item 15's)*: both linear decoders' clean test R² ≥ 0.20 and every deep decoder's ≥ 0.30 (seed mean). Below it, the ranking and RT robustness are reported for that session as "not testable: decoding too weak", with the numbers. The template margins do not depend on the floor.

## Baselines: "beats task structure" without a fixed target set
**Reach structure** *(fixed at freeze)*:
- A trial's reaches are its finite go cues, in order.
- **Go bin:** reach k's go bin g_k is the bin whose interval contains the go cue, as `template_baseline.trial_table`.
- **Reach bins:** the trial's bins from g_k up to g_(k+1) − 1; the last reach runs to the trial's last bin.
- **Reach start and end:** the start is the cursor position at g_k. The end is the cursor position at g_(k+1), or at the trial's last bin for the last reach. The displacement is d_k = end − start.

| Baseline | Definition *(fixed at freeze)* | Status | Role |
|---|---|---|---|
| **(iii) Speed-profile template** | The mean over training reaches of the velocity vector at each offset (bins since that reach's go bin) | Fair: it uses only go-cue times as they occur, plus training data | **Headline baseline** |
| **(i) Oracle-target template** | Normalised profile p(offset) = mean over training reaches with \|d_k\| ≥ 1 cm of (v · d_k) / \|d_k\|². Prediction for a test reach = p(offset) · d_k, the mean speed profile scaled by distance along the start-to-end direction | **Oracle**: d_k uses the reach end, future data at the go cue | Reported only as "oracle-target template (uses the reach endpoint)", never as "task structure" |
| (iv) Zero | Predicts 0 | Fair | Sanity floor |

Rules that apply to every template:
- **Coverage:** an offset is kept when at least half of the training reaches used have a bin at that offset (template_baseline's MIN_COVERAGE). Outside the kept offsets, the prediction is 0.
- **Zero before the first go cue:** bins of a trial before its first go bin are predicted 0, as the CO fair template's "zero before the go bin".
- **Trials with no go-cue time:** predicted 0 throughout by both templates, since no reach timing is known. They are scored like every other test trial. Training trials without go cues contribute no reaches.
- **(ii) sector templates:** not run (CHOICE 2).

**Margins and reading (descriptive):**
- A decoder "beats task structure" in a session if its test R² minus (iii)'s has a paired trial-bootstrap 95% CI above 0. Deep decoders use the seed mean, both sides on the same resampled trials (`bootstrap.paired_difference`).
- The margin over (i) is reported next to it, labelled "oracle margin".
- **Go-cue sensitivity** *(fixed at freeze)*: both margins are also reported on the test trials that have go-cue times. On no-go-cue trials the templates predict 0, which favours the decoders.
- **Summary:** "beats task structure in k of 6 sessions", per decoder.
- **Consequence, stated in advance:** (iii) is a much weaker baseline than CO's fair template, which knows the target. RT margins are therefore not comparable with CO's margins over task structure. A CO-like comparison exists only with the oracle, and it is labelled.

## Measures
- **Test R²** per decoder and session, with trial CIs, on all bins and on bins with true speed > 10 cm/s.
- **Margins** over (iii) (headline) and (i) (oracle, labelled), each also on go-cue trials only.
- **Ranking (CHOICE 3: per session, "k of 6", descriptive):** item 9's and item 15's rule, applied per session:
  - 5 time-contiguous blocked-CV folds (`folds.make_folds`; 1.2 s purge; the excluded and held-out masks);
  - Wiener and Kalman at the session's selected settings;
  - GRU and Transformer at the selected sizes, seeds 1–3 (v2; seed means over 3 seeds);
  - "deep > linear" holds in a session if both deep seed means exceed both linear decoders' R² in every fold.
  - Reported as "holds in k of 6 sessions", with no threshold. The Experiment A test-block ordering is reported too.
- **RT robustness (CHOICE 4: descriptive, seeds 1–3):** H1's design on each session's Experiment A split.
  - 50% zeroed random unit loss: 10 draws, drawn as `channel_loss_random` draws them (`DRAW_SEED`, `LOSS_FRACS` order).
  - Scored from 500 bins before the test block (warm start).
  - Kept fraction = lossy R² / clean R², per seed.
  - Seeds 1–3 of GRU, Transformer, GRU+dropout and Transformer+dropout, against Kalman.
  - H1's three parts are computed with the frozen functions (`compare_clean_accuracy`, `compare_with_reference`, 2·SE): plain decoders more accurate when clean, plain decoders more fragile, dropout decoders not more fragile.
  - Reported per session and as "k of 6". It is **descriptive**: an extension of H1's design to a new task, not a test of H1.

## Resampling unit (audit I5)
- The trial is the resampling unit. A trial chains up to 4 reaches, so resampled trials carry different numbers of reaches; this is stated with every CI.
- A reach-level bootstrap is not used: reaches within a trial share holds and are not independent.

## Rule 13 (without duplicates)
- **First step:** the zero-lag synchrony check (`checks/unit_synchrony.py`'s method and thresholds) on each RT session's units that pass the 0.5 Hz filter on its Experiment A training block. Script: `checks/unit_synchrony_rt.py`, writing `checks/unit_synchrony_rt.json`.
- **Drop rule:** item 15's. In each connected cluster of duplicate pairs, keep the unit with the highest training rate and drop the rest.
- **What is repeated:** every headline (template margins, ranking) and RT robustness is repeated without duplicates, with its own retrained models (seeds and folds as above) and the selected settings unchanged.
- A session with no duplicate pair has a rule-13 line identical to its main line, and the run says so.

## Outputs
- `results/random_target.csv`: one row per session × variant × quantity.
- Rows in `results.csv` (experiment "random_target").
- A run adds models to the cache, so frozen rule 12's hook runs the suite.
- **Cache gate:** `tests/test_random_target_cache.py` rebuilds every request independently and checks both ways. It runs before any number is read.

## Cost *(re-estimated at freeze)*
- The draft's 150-model estimate left out the blocked-CV models.
- **Per session:**
  - selection: about 7 models;
  - plain seeds: 10;
  - dropout seeds: 6;
  - blocked CV: 30 (v2);
  - rule 13: another 46 when duplicates exist (v2).
- **In all:** up to about 600 deep models (v2), at about 40–80 s each, so about 7–11 h on CPU.

## Known limits, stated in advance
- Offline; monkey M only; sorted units; cursor velocity.
- **No target positions are recorded.** The only target-aware template is an oracle built from reach endpoints.
- **No-go-cue trials:** 10–18% of rewarded trials have no go-cue times. The templates predict 0 on them, so the all-trials margins favour the decoders; the go-cue-only margins are the check.
- **Scope:** rule 2 reads "center-out sessions only". RT is outside its literal text, and is labelled an extension (scope note, audit I4).
- **Bin weighting:** chained reaches have short holds between them, so the all-bins R² is weighted differently from CO's (fewer near-zero-velocity bins).
- **Session timing:** three sessions precede CO day 0 and three follow it. RT and CO results come from different days.
