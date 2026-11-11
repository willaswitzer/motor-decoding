# Item 28: decoding on random-target sessions — v1 (DRAFT, NOT frozen, nothing run)

Drafted 2026-11-11 for Willa's review (her request: "Draft (do NOT freeze)"). Revised 2026-11-11 (b) with Willa's decision: "use recorded target positions if the trial table has them; an endpoint-inferred template is an oracle and may only appear labelled as such." The raw files record no target positions (below), so the headline baseline is a fair one and the endpoint template appears only as a labelled oracle. Remaining choices are marked **[CHOICE]**. Slug (proposed): `random_target`. Descriptive unless Willa adds a pre-registered rule.

## Question
Every result so far is on center-out (CO) reaching: 8 fixed targets, stereotyped reaches, which is why a no-neural task-structure template scores R² ≈ 0.52 there. Random-target (RT) sessions break that structure. Do the decoder rankings, and the decoders' margin over task structure, hold when targets are not fixed?

## Sessions (monkey M, on disk)
- 6 RT sessions: 2014-01-14, 01-15, 01-16, 02-14, 02-21, 02-24 (the first three before CO day 0, the last three between days +11 and +21).
- The full DANDI 000688 RT list (other monkeys) still needs a read-only listing.
- **Loader:** checked read-only on 2026-11-11. `data.py` loads an RT file unchanged: 2014-01-16 gives 174 rewarded trials and 161 units before filtering. No frozen-rule-11 change is needed.
- **Trial structure** (read-only, 2014-01-16): 198 trials (174 rewarded). Each trial chains up to 4 reaches with one go cue per reach (`go_cue_time_array`, `num_targets` = 4).
- **Recorded target positions: none** (`checks/rt_target_fields.json`, read from the raw NWB files of all 6 sessions, not through `data.py`):
  - No RT file has a `target_corners` column. (CO files do, and `data.py` drops it on load, which is why the first check could not have seen it.)
  - `target_id` is an array with one entry per reach, but every entry in every trial of every session is 1. `target_dir` is π/4 and `target_size` 2 throughout (NaN on some trials).
  - The only behaviour series are cursor position, velocity and acceleration; there is no target series.
  - Target positions can therefore only be inferred from the cursor, e.g. its position at the next go cue (the end of the previous reach). That uses future data at the go cue, so a template built on it is an **oracle** (Willa).

## Decoders and protocol
- The same four decoders (Wiener, Kalman, GRU, Transformer), plus channel dropout 0.5 for the deep decoders.
- Settings re-selected per session on its own validation block (frozen rules 9 and 10), as item 15.
- Within each RT session: the Experiment A protocol (70/15/15 by trial in time order; test block scored on all bins; trial-bootstrap CIs).
- **[CHOICE 1] Training regime:**
  - (a) **within-session** (recommended first): train and test on each RT session. No unit-identity problem.
  - (b) **cross-task transfer:** apply day-0 CO decoders to RT sessions. This has Experiment E's unit-identity problem (different days) and needs E's electrode-pooled input space, so it is best run after E's choice 1.
  - (c) both.

## "Beats task structure" without a fixed target set (decided by Willa's rule)
On CO, the fair template is the training-trial mean velocity for the trial's target, aligned to the go cue. On RT no target is recorded, so:

| Baseline | What it knows | Status | Role |
|---|---|---|---|
| **(iii) Speed-profile template** | Each reach's go-cue time; the training reaches' mean velocity against time since the go cue (no direction, so it averages to about 0 velocity along any axis) | Fair: nothing a real decoder lacks | **Headline baseline**: "beats task structure" is judged against it |
| **(i) Oracle-target template** | As (iii), plus each reach's direction and distance, taken from the cursor position at the next go cue (the reach endpoint): the mean speed profile scaled by distance along the start-to-endpoint direction | **Oracle**: uses the reach endpoint, future data at the go cue | Reported only under the label "oracle-target template (uses the reach endpoint)", never as "task structure" |
| (ii) Oracle direction-sector templates | As (i), with direction binned into 8 sectors and each sector's mean velocity profile | Oracle, as (i) | Optional; reported with (i) if run |
| (iv) Zero | Nothing | Fair | Sanity floor (R² ≈ 0) |

- **Reading:** a decoder "beats task structure" on RT if its test R² minus baseline (iii)'s has a paired trial-bootstrap 95% CI above 0. Its margin over the oracle template (i) is reported next to it, labelled as an oracle margin.
- **Consequence, stated in advance:** (iii) is a much weaker baseline than CO's fair template (which knows the target), so RT margins are not comparable with CO's margins over task structure. The CO-like comparison exists only with the oracle, and is labelled.
- **[CHOICE 2]** Run (ii) as well, or (i) only. Recommended: (i) only.

## Measures
- Test R² per decoder and session (all bins; also bins > 10 cm/s), with trial CIs.
- The decoder − baseline margins for (iii) (headline) and (i) (oracle, labelled).
- The decoder ranking per session (as item 9's "deep > linear").
- **[CHOICE 4]** Whether to add RT robustness (H1's 50% zeroed loss on RT), as a descriptive extension of H1 to a new task.

## Resampling unit and ranking rule (audit I5)
- **Unit of resampling:** the trial. A trial chains up to 4 reaches, so resampled trials carry different numbers of reaches. This is stated with every CI. A reach-level bootstrap is not used: reaches within a trial share a hold and are not independent.
- **[CHOICE 3] Ranking rule:** "deep > linear" per session, as item 9 (both deep decoders above both linear decoders in every one of 5 blocked-CV folds), counted over the 6 sessions; or one pooled test over all 6. Recommended: per session, reported as "k of 6", descriptive, unless Willa fixes a threshold before any RT result.

## Rule 13
The duplicate-unit check (`checks/unit_synchrony.py`) has not been run on RT sessions. It would be run first, and every headline gets a without-duplicates line.

## Cost (first pass, within-session, 6 sessions)
- Size selection (seed 0) plus seeds 1–5 × 4 deep labels × 6 sessions: about 150 models, about 2–3 h.
- Linear fits: minutes.
- Baselines: new code (a template builder for multi-reach trials, with known-answer tests).
- The full suite and cache gates as usual.

## Known limits, stated in advance
- Offline; monkey M only (first pass).
- No target positions are recorded; the only target-aware template is an oracle built from reach endpoints.
- Rule 2 reads "center-out sessions only"; RT is outside its literal text, as item 15 was, and is labelled an extension (audit I4).
- Chained reaches have short holds between them, so the all-bins R² is weighted differently from CO's (fewer near-zero-velocity bins).
- Cross-task transfer depends on Experiment E's input-space choice.
