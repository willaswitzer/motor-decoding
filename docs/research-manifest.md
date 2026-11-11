# Research Manifest — motor-decoding

<!-- Drafted 2026-11-07 from the repo README and code; CONFIRM items signed off by Willa 2026-11-07. -->

## Authority documents
- `docs/plan.md` — the plan (exported 2026-11-07): source of truth for experiment letters A–J and hypotheses H1–H11. No separate architecture file.
- `README.md` — the pre-registration record: H1–H5 as written 2026-11-07, data version, fixed analysis choices. Before any phase that tests H6–H11 runs, that hypothesis is added to the README, dated. README's experiment table and scope still show the old A–E plan (speech and human data are now in scope); update when H6 is added.

## Plan sync
- `docs/plan.md` is exported from a claude.ai plan doc that also holds the application strategy, which stays out of this repo. Workflow (2026-11-08): Willa edits the claude.ai doc, exports it to `docs/plan.md` (Markdown), and Claude commits it after diffing against the current file and keeping, and listing, anything the export lacks. If Claude changes `docs/plan.md` directly, it tells Willa exactly what changed so she can mirror it in the doc.

## Constraints (recorded 2026-11-07)
- **Disk.** All 22 subject-M CO sessions are already in `data/sub-M` (2.7 GB), so Experiment E is not disk-blocked. The external SSD is needed only for speech data (11.6 GB), NSD, and other monkeys' full session histories; download none of those until Willa has it. FALCON M2 data (`~/falcon-challenge/data`, 6.2 GB) can be re-downloaded and may be deleted to free space. (`docs/plan.md` still says the SSD is needed before Experiment E; Willa is fixing the plan doc and will send the change.)
- **NSD access.** The data access form was submitted 2026-11-07. Experiment I uses subject 1 only: prepared betas, visual ROIs, expdesign and stimuli.
- **Compute.** The laptop CPU covers everything so far. LFADS, foundation models, speech and NSD go to Kaggle (about 30 free GPU h/week) and Colab.

## Phase → slug mapping
Plan renumbered 2026-11-07. Letters live only here and in the decision log/notebook; every committed file name and the `experiment` column of `results.csv` use the slug (research-standards §7).

| Phase | Experiment | Slug(s) |
|---|---|---|
| A | Decoder baselines on day 0 | `baselines`, `output_behavior`, `mlp_control` |
| B | Population dynamics + delay-period target decoding | `dynamics` |
| C | Area2_Bump: sensed vs self-generated | `area2_bump` |
| D | Channel loss within day 0 | `channel_loss_random`, `channel_loss_structured`, `channel_loss_retrain`, `electrode_loss`, `channel_corruption`, `dropout_sweep`, `replication_retrain` |
| E | Cross-day drift | `drift` |
| F | Decoder interpretability | `interpretability`, `impulse_response`, `dropout_mechanism` |
| G | FALCON M2 + M1 | `falcon` |
| H | Speech | `speech` |
| I | NSD fMRI | `nsd_fmri` |
| J | Closed-loop simulator (webcam + synthetic M1) | `closed_loop_sim` |

## Frozen rules
1. Pre-registered hypotheses H1–H5 stand as written on 2026-11-07. Each is reported as supported, not supported or inconclusive, with the numbers, whatever the outcome. Changes go in a dated amendment, never by editing the original text.
2. Data: DANDI 000688 version `0.250122.1735`, subject M, center-out sessions only.
   - **Scope note (logged 2026-11-11, audit I4; wording unchanged):** rule 2 fixes the data for H1–H5 and the monkey M experiments built on them. Work on other subjects or tasks (item 15 on monkeys C and T, item 28 on M's random-target sessions, Experiment E's monkey C replication) is outside its literal text: each runs under its own frozen spec that names its sessions, and is reported as a replication or an extension, never as a test of H1–H5 on monkey M. See the decision-log entry "Scope note on frozen rule 2 (audit I4)".
3. 20 ms bins. Linear decoders get spikes smoothed with a 50 ms Gaussian; deep decoders get raw bins.
   - **Amended (logged 2026-11-08):** every decoder gets the same causally smoothed inputs (50 ms half-Gaussian), so the comparison is fair. See the decision-log entry "Amendment to frozen rule 3: smoothed inputs for all decoders (logged after results)".
4. Rewarded trials only (`result == "R"`).
5. Within a session, trials split 70/15/15 train/validation/test in time order. All model selection uses validation only; test is touched once per model.
6. 5 seeds per condition, reported as mean ± SD.
7. Primary metric: R² on held-out velocity; also correlation per axis and MAE in cm/s.
8. Cross-day experiments train on day 0 (2014-02-03).
9. **Selection seed (standing rule, 2026-11-07):** the seed used for hyperparameter selection is never a reported seed.
10. **Grid rule (standing rule, 2026-11-07):** if the best value is at a grid edge, extend the grid once; stop when the next step gains < 0.01 val R².
11. **Loader freeze (2026-11-08):** `data.py` is read-only. A change requires a dated decision-log entry, the full test suite passing on the changed pipeline, the causality gate (spikes perturbed at bin t change no earlier prediction) passing on the changed pipeline, and a rerun of every result built on it. Unfrozen once on 2026-11-08 for bin-end labels.
12. **Suite after cache growth (2026-11-08):** the full test suite is rerun after any run that adds models to the cache.
13. **Duplicate-unit sensitivity (standing rule, 2026-11-09):** every new headline result is reported with a without-duplicates sensitivity line next to it: the same analysis with one unit dropped from each duplicate pair flagged by `checks/unit_synchrony.py` (the lower-rate member). Phase 1 keeps all units (no reruns), for consistency with the cached models.

## Results
- Every reported number: a row in `results.csv` (via `experiments/common.py::log_result`), with the commit hash.
- Commit the script (and any decoder code it uses) before a full run, so each row's commit hash reproduces it. Adopted 2026-11-07.
- Figures: `figures/`, each regenerated by its experiment script.
- Per-draw raw evaluations: `results/<slug>_draws.csv`.

## Scratch
- `scratch/` for one-off exploration; gitignored.

## Decision log
- Path: `docs/decision-log.md`

## Lab notebook
- Path: `docs/lab-notebook.md`

## Library area
- Path: `~/os/knowledge/library/motor-decoding/`

## Domain sanity questions
- Offline R² on held-out velocity is not closed-loop BCI performance: does any claim go beyond what offline decoding supports?
- Did the deep decoders get a tuning budget comparable to the linear baselines, so the comparison isn't won by effort?
- Can smoothing windows or decoder lag history reach across the train/validation/test boundary?
- Silencing sorted units is not the same as an electrode failing (one electrode can carry several units, and real failures add noise): does the channel-loss simulation match the failure it claims to model?
- Sorted units change identity across days: how is a day-0 decoder's input mapped onto later sessions' units, and does that mapping drive the measured drift?
- Is R² dominated by hold periods (near-zero velocity) rather than reaches?

## Review bar
<!-- Signed off 2026-11-07. Add the per-phase exemplars below when each phase starts, each citation verified and shelved in the library area. -->
- Glaser et al. 2020, "Machine Learning for Neural Decoding" (eNeuro): decoder comparison methodology.
- Gallego et al. 2020, Nature Neuroscience: the source of this dataset; latent-dynamics stability across days.
- Degenhart et al. 2020, Nature Biomedical Engineering: alignment-based BCI stabilization.
- Sussillo et al. 2016, Nature Communications: decoders robust to future neural variability.
- The FALCON benchmark paper (Karpowicz et al.): the evaluation protocol for Experiment E.

Per-phase additions (add when the phase starts):
- B: Kaufman et al. 2014; Churchland et al. 2012.
- C: Chowdhury et al. 2020.
- A/E foundation model: Ye et al. 2025 (NDT3); Azabou et al. (POYO).
- H: Card et al. 2024.
- I: Allen et al. 2022 (NSD).
- J: Cunningham et al. 2011.
