# Item 28: decoding on random-target sessions — v1 (DRAFT, NOT frozen, nothing run)

Drafted 2026-11-11 for Willa's review (her request: "Draft (do NOT freeze)"). Choices for Willa are marked **[CHOICE]**. Slug (proposed): `random_target`. Descriptive unless Willa adds a pre-registered rule.

## Question
Every result so far is on center-out (CO) reaching: 8 fixed targets, stereotyped reaches, which is why a no-neural task-structure template scores R² ≈ 0.52 there. Random-target (RT) sessions break that structure. Do the decoder rankings, and the decoders' margin over task structure, hold when targets are not fixed?

## Sessions (monkey M, on disk)
- 6 RT sessions: 2014-01-14, 01-15, 01-16, 02-14, 02-21, 02-24 (the first three before CO day 0, the last three between days +11 and +21).
- The full DANDI 000688 RT list (other monkeys) still needs a read-only listing.
- **Loader:** checked read-only on 2026-11-11. `data.py` loads an RT file unchanged: 2014-01-16 gives 174 rewarded trials and 161 units before filtering. No frozen-rule-11 change is needed.
- **Trial structure** (read-only, 2014-01-16): 198 trials (174 rewarded). Each trial chains up to 4 reaches with one go cue per reach (`go_cue_time_array`, `num_targets` = 4).
  - The trial table holds no target positions: `target_id` and `target_dir` are constant (1.0, 0.785).
  - Target positions are therefore not in the file. They can only be inferred from the cursor, for example the cursor position when the next go cue appears (the end of the previous reach).

## Decoders and protocol
- The same four decoders (Wiener, Kalman, GRU, Transformer), plus channel dropout 0.5 for the deep decoders.
- Settings re-selected per session on its own validation block (frozen rules 9 and 10), as item 15.
- Within each RT session: the Experiment A protocol (70/15/15 by trial in time order; test block scored on all bins; trial-bootstrap CIs).
- **[CHOICE 1] Training regime:**
  - (a) **within-session** (recommended first): train and test on each RT session. No unit-identity problem.
  - (b) **cross-task transfer:** apply day-0 CO decoders to RT sessions. This has Experiment E's unit-identity problem (different days) and needs E's electrode-pooled input space, so it is best run after E's choice 1.
  - (c) both.

## "Beats task structure" without a fixed target set **[CHOICE 2]**
On CO, the fair template is the training-trial mean velocity for the trial's target, aligned to the go cue. On RT there is no fixed target set. Candidate no-neural baselines:

| Baseline | What it knows | Fairness | Notes |
|---|---|---|---|
| **(i) Target-vector template** (recommended) | Each reach's go-cue time and its target position, taken as the cursor position at the next go cue (the reach endpoint). Predicts a speed profile (the training reaches' mean speed against time since the go cue, scaled by reach distance) along the start-to-target direction. | A BCI system knows its targets, so target position at the go cue is legitimate task knowledge. Recovering it from the reach endpoint uses future cursor data, so it is labelled "oracle-target". | The closest analogue of CO's fair template. |
| (ii) Direction-sector templates | As (i), but the reach direction is binned into 8 sectors and the sector's mean velocity profile is used. | Same target knowledge as (i) | Mirrors CO's 8 targets; coarser. |
| (iii) Speed-profile-only | Go-cue times and mean speed against time since go cue, but no direction (direction set to the mean, so velocity ≈ 0 on average) | Fully fair (no target knowledge) | A floor: shows how much timing alone explains. |
| (iv) Constant / zero | Nothing | — | R² ≈ 0; a sanity floor. |

- **Proposed reading:** a decoder "beats task structure" on RT if its test R² minus baseline (i)'s has a paired trial-bootstrap 95% CI above 0, with (iii) reported as the fair floor.
- **[CHOICE 3]** Is (i)'s "oracle-target" status acceptable, or must the headline baseline be fully fair, i.e. (iii)?

## Measures
- Test R² per decoder and session (all bins; also bins > 10 cm/s), with trial CIs.
- The decoder − baseline margins for (i) and (iii).
- The decoder ranking per session (as item 9's "deep > linear").
- **[CHOICE 4]** Whether to add RT robustness (H1's 50% zeroed loss on RT), as a descriptive extension of H1 to a new task.

## Rule 13
The duplicate-unit check (`checks/unit_synchrony.py`) has not been run on RT sessions. It would be run first, and every headline gets a without-duplicates line.

## Cost (first pass, within-session, 6 sessions)
- Size selection (seed 0) plus seeds 1–5 × 4 deep labels × 6 sessions: about 150 models, about 2–3 h.
- Linear fits: minutes.
- Baselines: new code (a template builder for multi-reach trials, with known-answer tests).
- The full suite and cache gates as usual.

## Known limits, stated in advance
- Offline; monkey M only (first pass).
- Target positions are inferred from the cursor, not read from the file.
- Chained reaches have short holds between them, so the all-bins R² is weighted differently from CO's (fewer near-zero-velocity bins).
- Cross-task transfer depends on Experiment E's input-space choice.
