# FALCON M2: drift arms on the benchmark (P-F1) — v3 (FROZEN 2026-11-12): stretch arm (d), "Design 1"

**v3 (2026-11-12, Willa; amends `docs/specs/falcon-m2-v2.md`, frozen, sha256 c21bd9eef0bb, which stays unchanged; every v2 rule not changed here applies).**
- **Frozen before:** any arm-(d) model is trained, the ladder runs, or any test-phase submission is made. Nothing has been trained, built or submitted for arm (d).
- **Willa's decisions at freeze:** the three readings in the draft are confirmed. They are written into the text below (the seed averaging with the ensemble; the adaptation part as the joint base's stand-in calibration data; arm (d)'s result as a descriptive line in claims v20, with the fine-tuning add-on, not part of P-F1).
- **Schedule (Willa):**
  - **2026-11-13 afternoon:** the v2 rebuild and the minival resubmission.
  - **2026-11-13 evening or overnight:** the arm (d) ladder (about 2–3 h).
  - **2026-11-14:** build and minival-verify all four images and record their digests, before arm (a)'s test submission.

## What v3 changes, and what it doesn't
- **Adds** arm (d), a stretch arm built from parts that are each kept only if they help on held-in data (the
  ladder below). It decides nothing: **P-F1 and its verdict rule are unchanged** and read arms (a), (b) and (c)
  only. Arm (d) is reported descriptively, with its held-out R², next to the leaderboard context.
- **Replaces** v1/v2's sentence "No stretch or extra test submission exists, by design". The reason for that
  rule was adaptivity: an entry chosen after seeing (a)–(c)'s test results. Arm (d) is fully specified, its
  selection uses held-in data only, and its image is built (digest recorded) before any test-phase result
  exists. So it is not adaptive to the test set.
  - Every other later entry stays excluded, as before. That includes a tuned (d), another ensemble, a
    "best of" entry, or (d) resubmitted after seeing its score.
- **Submission order** (one each, all reported regardless of outcome): minival (step 1, v2), then test (a),
  (b), (c), then **(d)**.
  - (d)'s image digest is recorded in the decision log before (a) is pushed, and the pushed (d) image must
    match it.
  - The test phase allows 6 submissions a day and 50 a month (EvalAI phase 4599, read 2026-11-12), so four
    test submissions fit.
- **Minival:** used for (d) only to confirm remote = local (the v2 rules, including packaging-only
  resubmission). Never used for choosing.

## Arm (d), all pieces (the full design; the ladder decides which are kept)
1. **10-seed output ensemble.** Seeds 1–10. Each seed runs the full pipeline (base, then fine-tune, then
   normalization), and the 10 velocity outputs are averaged per bin.
2. **Online normalization seeded from each day's calibration statistics.**
   - At reset, the running per-channel mean and SD start from that day's calibration statistics (held-out
     day: its calibration files; held-in day: its calibration files), weighted as n0 bins. Then they are
     updated causally as in arm (b) (Welford, no forgetting, SD floor 1e-3).
   - **n0 grid {250, 1250, ∞}**, where ∞ means no update: static z-scoring with the day's calibration
     statistics, which is arm (c)'s normalization.
   - **Selection:** best mean R² on the simulated held-out days. Ties within 0.01 go to less adaptation, in the
     order ∞ > 1250 > 250.
3. **Joint base.** A base GRU trained on all 7 held-in calibration files plus the 6 held-out calibration
   files, each day's inputs z-scored with that day's own statistics (per-day z-scoring). It is then
   fine-tuned per held-out day as in arm (c), with the selected lr and the same 80/20 split and early
   stopping.
   - Allowed by the FALCON rules: the held-out calibration data are released for supervised use ("the first
     10% of each session is released as the calibration split").
- **Unchanged from (c):** GRU hidden 128 (selected in `select`); fine-tune lr 3e-4 (`ftselect`); causal
  smoothing (SD 2.5 bins); zero hidden state at reset.

## Selection: a fixed ladder on the simulated held-out days (held-in only)
- **The simulated days are v1's secondary setup** (confirmed by Willa at freeze). Each of the 4 folds leaves out one held-in day. Its files'
  first 10% are the adaptation part and the rest is the evaluation part. Inside the ladder:
  - the left-out day's adaptation part stands in for "that day's calibration data";
  - the "joint base" is trained on the other 3 days' files plus the left-out day's adaptation parts, with
    per-day z-scoring.
- **Start:** arm (c) as run in `cv` (seeds 1–5, averaged).
- **Steps, in this fixed order:** + ensemble, then + seeded normalization (with its selected n0), then + joint
  base. Each is added to the current state.
- **A piece stays only if** it gains **≥ 0.01** mean R² over the current state, **and** the **paired block
  bootstrap's 95% lower bound** of that gain is **> 0**.
  - The bootstrap is v1's secondary method: 50-bin blocks within each day, days fixed, 2,000 resamples,
    bootstrap seed 0.
  - If a piece fails, the ladder moves to the next piece from the unchanged state.
- **"Seeds 1–5 averaged" (confirmed by Willa at freeze):** a non-ensemble state is scored as the mean over
  seeds 1–5 of each seed's R², as in `cv`. Once the ensemble is kept, a state is scored as one 10-seed
  ensemble (seeds 1–10). The ensemble step itself compares the 10-seed ensemble with the seed-1–5 mean of
  single models.
- **Fallback:** if no piece is kept, arm (d) is the 10-seed ensemble of arm (c) (Willa).
- **Held-in tags at test:**
  - **Joint base kept:** held-in days use the joint base, with their own day's statistics and the selected
    normalization.
  - **Joint base not kept:** held-in days use (c)'s base, as in (c).
- **Rule 13:** the ladder is repeated without duplicate channels as a local line beside each step (not
  deciding). The test submission uses all channels, as in v1.

## Packaging (v2 rules)
- numpy < 2 and a slim CPU base.
- Weights shipped as exports (state_dict plus JSON statistics), gated against the cached models to 1e-6 on the
  local minival.
- Up to 10 seeds × (1 base + 4 day fine-tunes) = 50 small GRUs (hidden 128, well under 1 MB each).
- A tag → day map checked at build time (13 tags, 8 days).
- **Latency:** 10 GRU steps per bin. Locally that is about 10 × arm (c)'s 0.003 normalized latency, so about
  0.03 (estimate). The leaderboard's M2 entries run 0.011–0.92.

## Compute (estimate from tonight's timings: about 25 s per hidden-128 GRU on about 85k bins with early stopping; about 5 s per fine-tune)
- **Ladder, all channels:**
  - seeds 6–10 for the fold bases and fine-tunes: 20 + 20 models, about 10 min;
  - seeded normalization: no training; 3 n0 × 10 seeds × 4 folds of offline normalization, about 5–10 min;
  - joint bases: 10 seeds × 4 folds = 40 models plus 40 fine-tunes, about 25 min;
  - bootstrap: a few minutes.
- **Ladder without duplicates (rule 13):** about the same again, about 40 min.
- **Final models:** at most 10 joint (or (c)) bases on all files, about 6 min, plus 40 day fine-tunes, about
  4 min.
- **Gates and checks:** rule-12 full suites after each stage that adds models (about 10–15 min each, likely
  3 stages); the export gate; local minival.
- **Image:** build, about 15–30 min, under emulation as before.
- **In all:** about 2–3 h of CPU, in a slot Willa approves, plus the image build.

## Context: the live leaderboard (read 2026-11-12 through EvalAI's API; not part of any decision)
- **M2 test split, held-out R² mean (18 entries):**
  - top FSS entry 0.595 (team NoahZhang, "M2 FSS");
  - NDT2 Multi Oracle 0.585 and RNN Oracle 0.560 (FALCON baseline team);
  - **APST 0.423**: a preprint, arXiv 2609.39080, ICASSP 2027 submission, not peer-reviewed; its abstract
    reports 0.42 on M2;
  - Wiener Filter Oracle 0.257;
  - Wiener Filter Static 0.060;
  - RNN ZS −0.067.
- **Comparison:** arms (a)–(d) are compared against these live entries only. Paper-table baselines are not
  quoted, because none could be verified.

## Reporting
- **Arm (d):** reported with its held-out R², the ladder's kept pieces and their gains (with and without
  duplicates), and its normalized latency.
- **Claims:** arm (d)'s result enters claims v20 as a descriptive line, with the fine-tuning add-on (Willa).
  It is never part of P-F1's verdict.
