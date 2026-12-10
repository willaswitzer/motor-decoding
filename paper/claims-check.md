# Claims check: paper/main.tex (drift-thread preprint draft)

First checked 2026-12-07 against `main.tex` at 0c3c37a; the text Willa's fixes changed was re-checked against `main.tex` at d633192 (section "Re-check after Willa's fixes", at the end). Sources of truth:
- claims v21 (`docs/specs/phase1-claims-wording-v21.md`, sha256 2c6ecbba624d), which carries v19's E bullets (2e0629b7152f) and v20's FALCON bullets (83154478b686) unchanged;
- the claims ledger (`docs/claims-ledger.md`, generated from v21);
- the specs (E v3 bd73afe781e7, FALCON M2 v1 204f36f59e6a and v3 15237b73b670, J v1 85f8bdac2aa6);
- both decision logs;
- `closed-loop-sim/docs/deviations-j.md` (613073a, 294153e36be2…).

No claims file or spec was edited. Every fix below was made in the paper.

## Result

- **Numbers: 1007 of 1007 numeric tokens checked; 1005 occur as exact strings in a source, 2 are roundings.** The automated pass is `paper/trace_numbers.py --expected 1007`; its output, with the source matched per token, is `paper/trace_numbers.csv` (committed 257b3bd).
  - The 2 roundings are the day-508 G4 range "0.594–1.195". They are rounded to 3 decimals from `closed-loop-sim/checks/encoding_known_answer_day508.json` (ratios 0.5939…, 1.1952…).
  - **Erratum, commit message 0c3c37a:** it says the day-508 G4 range is "quoted unrounded from the check file". That is wrong: 0.594 and 1.195 are 3-decimal roundings of the check file's values, and the paper marks them as such (Table 1, †). History is not rewritten; this note is the correction.
- The automated pass only shows that each number occurs somewhere in a source. Small numbers such as 0.59 or 2 match by coincidence, so **the manual pass below is the actual check**. It maps each claim sentence and its numbers to the claims line, or other source, where they appear in the same sense.
- **Claim sentences: every result sentence maps to a claims v21 bullet** (ledger rows 38–44 for the drift thread, the other rows for the supplement), or to a spec, decision-log entry, deviation or committed output, as listed below.
- **Stronger than the claims: 9 found, all fixed in the paper** (section "Found and fixed"). **1 interpretive sentence remains, flagged for Willa** (section "Left for Willa").

## Manual trace, by section

| main.tex location | What it says | Source (same sense) | Status |
|---|---|---|---|
| Abstract, E | H4 supported, 4 of 4, same without duplicates; H5 CCA 0.61 [0.47, 0.73] straddles 0.5, inconclusive; without duplicates 0.59 [0.46, 0.72]; re-centering 0.50 [0.35, 0.63], post hoc; "most of CCA's recovery here is re-centering" | v21 H4 and H5 bullets (ledger 38, 39) | exact |
| Abstract, FALCON | a 0.037 < b 0.244 < c 0.324; P-F1 supported; one submission per arm, no interval | v21 P-F1 bullet (ledger 40) | exact |
| Abstract, J | simulated activity; one participant who is the author; gates failed; H11a estimation only (no late-day model qualified); H11b estimation only (power < 0.80); fixed 0.503 [0.461, 0.543]; adaptive 0.354 [0.276, 0.432]; "adaptive stable" not met; offline differences (two of three resolved by both intervals); no closed-loop difference resolved | v21 H11a, H11b and limitations bullets (ledger 42–44); H11b's reason from J spec "Frozen values", Modes line | exact; H11b reason fixed (see F1) |
| Abstract, last sentence | no generalization beyond animal, participant, simulator | v21 J never lines; Everything bullet | exact |
| Introduction | Gallego: long-term stability (title); CCA alignment on each day's own neurons | refs.bib record; E spec v3 header ("Gallego et al. (2020) fit each day's PCA on that day's own neurons"; "CCA (Gallego et al.)") | fixed (F6); content per the E spec, the paper not re-read this session |
| Introduction | Degenhart: stabilized a BCI by aligning low-dimensional spaces | refs.bib record (title) | title only |
| Introduction | FALCON scores few-shot / test-time-adaptive decoders on held-out days with hidden labels | FALCON spec v1, quoted rules; v21 P-F1 bullet ("hidden labels") | exact |
| Introduction | Cunningham built a closed-loop human simulator for investigating feedback control in BMIs | refs.bib record (title) | fixed (F3); title only |
| Methods, Process | H4 and H5 README wording 2026-11-07 written before any cross-day read; P-F1 registered before training, dated README amendment, outside H1–H8; J spec frozen before first session; claims hashes | v19 header; v20 header and P-F1 bullet; J spec header; `shasum` of the claims files (2e0629b7152f, 83154478b686, 2c6ecbba624d) | exact |
| Methods, Process | AI coding assistant (Claude Code) wrote and ran much of the code | deviation 8 ("Claude saw the key"); decision logs | factual; **wording for Willa** (see "Left for Willa") |
| Methods, Data | DANDI 000688 v0.250122.1735; day 0 2014-02-03; 70/15/15 split in time order; 20 ms; cursor velocity (no hand series); electrode pooling; 75 channels at ≥ 0.5 Hz; distinct decoder family | manifest rules 2–8; E spec v3 "Input space"; v21 Offline-only and Everything bullets | exact |
| Methods, Data, N | 96 threshold-crossing channels; 2 finger velocities; 7 held-in files on 4 days; 6 held-out on 4 days; 2 to 27 days | FALCON spec v1 "Data"; v21 P-F1 bullet | exact |
| Methods, E | 19 later sessions, days +14 to +508; 2 excluded (no PMd array, spec v2); early 6 (14–32), late 11 (462–508); K(d); H4 rule (CI below 0; ≥ 3 of 4) | E spec v3 Sessions and Decision rules; v21 H4 bullet | exact |
| Methods, E, H5 | 10 M1 + 15 PMd PCs; PC Wiener decides; n_cal = floor(0.1 n_train); day-d PCA on own channels (v3 correction); −200 to +800 ms pairing; CCA decides, Procrustes reported; R = mean gain / mean drop; gates; bounds ≥ 0.5 / < 0.5 | E spec v3 H5 sections | exact; gate sentence fixed (F7) |
| Methods, E, intervals | 2,000 resamples; sessions within group, then trials; day 0 once per resample; seeds averaged | E spec v3 "Intervals" | exact |
| Methods, E, duplicates | highest-rate unit kept per cluster, dropped before pooling | E spec v3 "Rule 13" | exact |
| Methods, FALCON | hidden 128 (CV, selection seed 0), seed 1 submitted; n0 = 250 fixed; lr 3e-4 | FALCON spec v1; `results/falcon_m2_selection.json` (hidden choice 128; lr choice 0.0003) | exact (selection json is a committed result file) |
| Methods, FALCON rule | ≥ 0.01 both steps; "same order, below the meaningful gap"; not supported if either ≤ 0; one submission per arm; (c) resubmission | FALCON spec v1 verdict rule; v21 P-F1 bullet | exact |
| Methods, arm (d) | registered before any test score (v3); 10-seed ensemble; n0 = 1250 seeded from each day's calibration statistics; joint base | v21 arm (d) bullet | exact |
| Methods, J | simulated; webcam ≈ 30 fps; MediaPipe, landmark 5 (index MCP), one-euro; GLM on velocity and speed + AR(1) latent by FA; position term (and acceleration on day 508); recording days not calendar days; guard (speed clip; 1.5× monkey max); 8 targets, 1.5 cm radius, 0.5 s hold, 10 s timeout; one participant, the author; ethics | J spec §2, Frozen values, header; terms from the committed gate json files (`terms`: day 0 ['pos'], day 508 ['acc','pos']) | exact; position/acceleration terms added from the gate files (the spec design lists velocity and speed only) |
| Methods, J gates | G1–G5 definitions; first run failed 4 of 5; G1 and G3 revised before the freeze; test block used a second time; one round; no late-day model qualified (508 fails G5; 463 fails G2, G3); H11a estimation only before any human session; H11b power best 0.478, 32 per block | J spec §8.1, Known limits, Frozen values; J decision log lines 32, 43–45, 239–250, 322–337 | exact |
| Methods, J designs | S1 first; S2–S7 three day-0 and three day-508, random order; S8 learning check; 3-minute calibration; fixed and adaptive velocity Kalman; 4 blocks × 24, ABBA/BAAB; mean log T, failures at 10 s; slope on log10(1+day); δ = log(1.15)/log10(509) ≈ 0.0516; "adaptive stable" = bootstrap 90% upper bound < δ; H11b C1–C3, ABCCBA, 32 per block; offline R² on last 25% of calibration; score −mean log T | J spec Frozen values, §4, §5; J decision log 2026-11-11 entries (lines 103–120); v21 H11a and H11b bullets | exact |
| Methods, J intervals | runs of 4, sessions resampled, 10,000 resamples, percentile; t intervals df 5 and df 2; H11b conditional on C1–C3 | J spec Frozen values; v21 H11a and H11b bullets | exact |
| Methods, J blinding | codes; key written at schedule time, sha256 committed, sealed; imperfect; broken once | J spec J-15 (§5); v21 limitations (4); deviation 8 | exact |
| Table 1 (gates) | per-day values and pass/fail | Day 0 first run: J DL line 32. Day 0 re-check: J DL lines 239–246 and J spec Known limits. Day 463: J DL line 330. Day 508 G1 and G5: v21 limitations. Day 508 G2, G3, G4 values: day-508 gate json (status in J DL line 322) | exact, except day-508 G2/G3/G4 values (3-decimal roundings of the json; marked † in the table) |
| Results, E | H4 numbers; late K below 0; r = −0.90; survival underestimates turnover; H5 numbers; Procrustes 0.14 [−0.47, 0.67]; budget 12–13 trials in 9 of 11; our design | v21 H4 and H5 bullets | exact |
| Results, E | "Both gates passed" | E report `docs/overnight-report-2026-11-11c.md` line 7 (feasibility 0 of 11; drop lower bound 0.64 > 0.05) | exact; source is the E report, not the claims |
| Fig 2, Fig 3 captions | descriptions of committed figures | figure footers (`experiments/paper_figures.py` outputs); v21 H4/H5 | exact |
| Results, FALCON | P-F1 numbers, steps, SDs; local check with and without duplicates; test without duplicates not scored; arm (d) 0.442, SD 0.071, latency 0.098; no rank | v21 P-F1 and arm (d) bullets; `results/falcon_m2_submissions.csv` | exact |
| Results, H11a | all slopes, CIs, ×3.90, ×2.61; δ; "adaptive stable" not met; learning check | v21 H11a bullet | exact |
| Results, H11b | all differences and CIs; Spearman 0.50; swap not established; "opposite order" flag (deviation 15); no ranking | v21 H11b bullet | exact |
| Fig 5, Fig 6 captions | panel descriptions; sign flip on the right panel of Fig 6 | J figures.md (a); figures.md (b) note "signs flipped for display" | exact |
| Post hoc, E | re-centering 0.50 [0.35, 0.63], without duplicates 0.49 [0.34, 0.62]; CCA − re-centering +0.10 [−0.002, +0.22], without duplicates +0.10 [−0.005, +0.22]; upper bound; H4 robustness | v21 H5 and H4 bullets (main values); without-duplicates values from the motor-decoding lab notebook entry "Experiment E post hoc checks", which repeats the E report's post hoc section | main values exact; **without-duplicates values are from the notebook and report, not the claims** (v21 gives no without-duplicates line for the post hoc control) |
| Post hoc, J | guard 10.6–27.7% vs 1.2–2.9%; GRU 12.0% (Wiener 6.1, Kalman 3.0); fixed 16.7%, adaptive 11.9%; corrective-movement sentence | v21 J limitations (1) | exact |
| Discussion, P1 | b − a +0.207 > c − b +0.080; local check numbers; re-centering vs CCA numbers; "re-centering does most of CCA's work"; P-F1 replicates E's arm order | v21 P-F1 and H5 bullets ("most of CCA's recovery here is re-centering"; "a benchmark replication of Experiment E's arm order") | numbers exact; "normalization accounts for most of the gain from (a) to (c)" **interpretive** (see "Left for Willa") |
| Discussion, P2 | adaptive 0.354, lower bounds above δ; difference 0.149; saturation caveat; "does not show that refitting cannot stabilize a real BCI" | v21 H11a bullet and J limitations (0), (1) | exact; sentence removed (F5) |
| Discussion, P3 | offline separated, closed loop not; swap not established; no ranking | v21 H11b bullet | exact |
| Discussion, settle | monkey C 53 CO sessions, pre-registered before any C cross-day number; 7 and 3 sessions; df 2; a simulator that passes its gates | E spec v3 "Monkey C"; v21 J bullets | exact (proposals, not claims) |
| Limitations, E / FALCON / J | every item | v21 H4, H5, P-F1, arm (d), J limitations bullets; E spec v3 Known limits (behaviour drift; fine-tuning not run); J spec Known limits and §10 (no hold or planning structure; J Kalman R² 0.12 vs 0.41; task rules; position term; normalization; kinematics; blinding) | exact; nothing trimmed (all of v21 limitations (0)–(7) are present) |
| Limitations, "no without-duplicates line for J" | J's frozen claims carry none | v21 J bullets (none given) | factual; **rule-13 gap for Willa** |
| Table S1 (claims) | every pre-registered claim, status, outcome, hashes | ledger rows 1, 3, 14, 15, 22, 23, 33, 34, 38–43; spec hashes from the ledger and `shasum` | exact |
| Supplement S1 (guard), S2 (usability, session means) | all table values | J `results/figures/figures.md` (a0bc4ce), sections (a), (c), (d) | exact |
| Supplement S3 (15 deviations) | paraphrase of each item | deviations-j.md items 1–15 | faithful paraphrase; commit/decision-log citations omitted (the file holds them) |
| Supplement S4 (A–D, F, item 28) | every number and sentence | v21 Ranking, Absolute R², H1, Replication, H2, H3, Duplicate units, H6, Experiment B, H8, H7, Retraining, Electrode-level loss, Channel corruptions, Experiment F, item 28 bullets; Lebedev from docs/library.md row L14 | exact; Lebedev sentence fixed (F8) |
| Supplement S5 (reproduction) | commits, scripts, flags | handoff (E commits); argparse of `experiments/drift.py`, `experiments/drift_posthoc.py`, `experiments/falcon_m2.py`, `falcon/pf1_verdict.py` docstring; J `analysis/final.py` and `analysis/figures.py` argparse; J commit messages f85f489, a0bc4ce | exact |

## Found and fixed (paper changed; claims unchanged)

F1–F5, F8 and F9 were fixed before the draft was first committed (382d7e5). F6 and F7 were fixed in 0c3c37a.

- **F1 Abstract.** The draft said "The simulator failed … its fidelity gates, so J is estimation only". That is wrong for H11b, which is estimation only because its power was below 0.80 (J spec). Now each part gave its own reason. (2026-12-07: the reasons were cut from the abstract to meet the 1,900-character limit; it now says only that both are estimation only with no verdict, and Methods gives each reason.)
- **F2 Abstract.** The draft said "Offline R² separated the three decoders". That is stronger than v21: GRU − Kalman is resolved only by the bootstrap. Now: "differed … (two of the three differences resolved by both intervals)".
- **F3 Introduction.** The draft said "closed-loop human simulators driven by a user's own movements have been proposed (Cunningham 2011)". Only the bibliographic record was read, and the content is NOT YET VERIFIED in v21's Kalman bullet. Now the sentence states only what the title says.
- **F4 Discussion.** The draft called FALCON vs E "a parallel, not a replication". That contradicts v20 ("a benchmark replication of Experiment E's arm order"). Now P-F1 is called a replication of the arm order, and only the side-by-side step sizes are called a parallel.
- **F5 Discussion.** Removed an unsupported sentence linking H11a's slowdown to day 508's G5 failure ("consistent with … less decodable signal"). No claim supports the link.
- **F6 Introduction.** The draft said "latent population dynamics during a fixed reaching task … stable … aligned with CCA". It is now limited to the verified title and the E spec's statements about Gallego et al.
- **F7 Methods, H5.** The gate sentence was garbled ("must cover at least 6 of 8 targets (or more than a third … fail)"). It is now restated as the frozen rule.
- **F8 Supplement B.** "Lebedev et al. show that such rotations can arise from …" was stronger than library L14's verified quote. It now reports what they observed and says the alternative was not tested here.
- **F9 Discussion heading.** The draft said "Most of the measured gain from cheap fixes came from renormalizing the inputs". That generalizes beyond the claims (E's claim is about CCA versus re-centering; FALCON has no "most"). Now "Normalization gave the larger measured gain", with the point-estimate and no-interval caveat. (2026-12-07, Willa: heading now "The two drift-arm settings"; see the re-check.)

## Left for Willa (not stronger than a claim, but not a claims sentence)

1. ~~**Discussion: "so on these point estimates normalization accounts for most of the gain from (a) to (c)".**~~ Resolved 2026-12-07: removed at Willa's request (see the re-check).
2. **E post hoc without-duplicates lines** (0.49 [0.34, 0.62]; +0.10 [−0.005, +0.22]). They come from the notebook and E report, not the claims, which give no without-duplicates line for the post hoc control. They are kept because rule 13 asks for them.
3. **"Both gates passed" (H5)** comes from the E report, not the claims.
4. **Rule 13 gap for J.** The frozen J claims carry no without-duplicates line for H11a or H11b. The J spec §8.4 plans an offline rule-13 line for H11b's offline R². The paper says the line is missing and does not supply one.
5. **AI-assistance sentence** in Methods (Process) and limitation (4). The wording is mine; arXiv and journal policies on disclosure vary.

## "Never" lines: checked

Each line was checked against the full text of main.tex.
- No verdict on H11a or H11b. They are described as "estimation only", "neither supported nor not supported".
- No "adaptive is stable". It is stated three times that the description was not met.
- No closed-loop decoder ranking. H11b says so explicitly, and the Fig 6 caption says the plot's positions are not a ranking.
- No FALCON rank or leaderboard comparison. The leaderboard numbers allowed in v20 as context (FSS 0.595, NDT2 0.585) are left out on purpose.
- No CI or significance claim for FALCON test scores. The across-session SDs are labelled as not uncertainty.
- No "alignment recovers most of the drift".
- No cause named for the E drop.
- No generalization beyond the simulator, this participant or one animal.
- "beats task structure" on random-target sessions is not cited.
- GRU > transformer is not claimed. The ordering in the Absolute R² line is stated only as numbers.
- Post hoc results are labelled \posthoc{} in the text, captions and supplement.

## Re-check after Willa's fixes (2026-12-07; main.tex at d633192)

**Numbers.** `paper/trace_numbers.py --expected 1062` (count stated before the run; the script now also reads `paper/abstract-arxiv.txt`) checked 1062 of 1062 tokens: 1028 in main.tex, 34 in the plain-text abstract. 2 are untraced as exact strings, the same two roundings as before (0.594, 1.195). Output: `paper/trace_numbers.csv` (7eb19de).

**Changed sentences, traced by hand:**
- **Abstract.** "rules fixed in advance, with every later change dated and disclosed" and "is shown to generalize": Willa's wording. All numbers are unchanged from the checked draft; "(two of three differences resolved by both intervals)" is v21 (F2). The estimation-only reasons were cut (see F1). `abstract-arxiv.txt` has the same text in ASCII (R^2, log10, hyphens): 1827 characters (limit 1900).
- **Methods, encoding model.** "optional hand-acceleration and position terms … selected per recording day on validation likelihood jointly with the kinematic lead τ and history length": closed-loop-sim decision log, 2026-11-11 "J-19 option (c), one round (Willa)" ("selected on validation Poisson likelihood jointly with τ and L"); code 014aec6 (2026-11-11 16:01), after the first gate run e305c43 (15:41). Day 0, position only, τ 6 bins, k 10: decision log "J-19 re-check" ("validation selected the position term (not acceleration), L = 20, τ = 6 bins … k = 10"), model 53130e1, `checks/encoding_known_answer.json` (terms ["pos"], tau 6, k 10). Day 508, acceleration and position, τ 4, k 4: model commit 3e2a0a5 ("terms acc+pos, L=20, tau=4, k=4"), `checks/encoding_known_answer_day508.json` (terms ["acc","pos"], tau 4, k 4). k is the number of shared AR(1) latents (`sim/encoding.py` docstring).
- **"before the freeze or any human session".** Freeze c980ef2 is 2026-11-13 00:02. The first recorded session with a person was the smoke test on 2026-11-12 (b9f7009, record 5292b9f), then pilot P1 the same day; both day-0 and day-508 models were built on 2026-11-11 (53130e1 19:48, 3e2a0a5 23:27). The 2026-11-11 lab-notebook entry describes only simulated-user dry runs.
- **J limitation, structure confound.** The model differences are the ones above. "the freeze commit (c980ef2) makes the decision log up to the freeze part of the spec": c980ef2's commit message ("the decision log up to this commit is part of the spec"). The spec text itself does not say this, so the sentence cites the commit. The confound statement is an inference from the design (H11a contrasts day 0 with day 508 only), not a claims sentence; it weakens, never strengthens, the J results.
- **Not a deviation, no abstract clause.** The terms were not added after the freeze, and the procedure that added them is logged (decision log, 2026-11-11). Willa's conditions for an abstract clause or a deviation 16 are not met. One nuance: the day-508 *outcome* of the selection (that acceleration was chosen) is recorded in the model commit message 3e2a0a5 and the gate json, not in a decision-log entry; the decision log mentions only day 0's selection.
- **Known-limit bullet.** The J spec's "driven by velocity and speed only" (spec, J-3) does not mention the position and acceleration terms; the paper now says so in a parenthesis.
- **Discussion, FALCON.** "+0.207" and "+0.080": v20. "Each is a difference between single submissions with no interval": v20's one-submission-per-arm wording. "P-F1 replicates E's arm order": v20 ("a benchmark replication of Experiment E's arm order"). "The step sizes are not comparable … not a contradiction": Willa's wording; no claim compares step sizes. "accounts for most of the gain" removed.
- **Discussion, H11b.** "offline R² separated the decoders" was stronger than v21 (GRU − Kalman is resolved only by the bootstrap): F10, fixed to "differed … (two of the three differences resolved by both intervals)".
- **Author line.** "Willa Switzer, Independent researcher", no email.

**Stronger than the claims, found in the re-check: 1 (F10 above), fixed in the paper.** No claims file or spec was edited.


## Re-check after claims v22 (2026-12-07; main.tex at 1605c93)

- **Numbers:** `trace_numbers.py --expected 1064` (claims v22 added as a source): 1064 of 1064 checked, the same 2 roundings untraced (b6f75e7).
- **J limitation, structure confound:** now cites claims v22, J limitations item (8) (sha256 cbf4128e6296); "not in the frozen limitations" removed. The paragraph's content matches item (8): the terms, τ 6 vs 4 bins, 10 vs 4 latent factors, selection by validation likelihood before the freeze and any session, and "fixed − adaptive removes only structure effects common to both decoders".
- **Introduction:** "Offline accuracy is not closed-loop performance" → "Offline accuracy need not predict closed-loop performance" (Willa). Weaker than before; no claim is stated.
- **Table S1 caption:** v22 listed as current; ledger regenerated from v22 with rows unchanged (b0d2bd7).


## Re-check after claims v23 (2026-12-09; main.tex at 5213628)

Sources of truth added: claims v23 (`docs/specs/phase1-claims-wording-v23.md`, sha256 8fd90ab9c083; ledger rows 40–42 for E-C) and the E-C spec (`docs/specs/experiment-e-c-v1.md`, sha256 d57bc6e08057). No claims file or spec was edited.

- **Numbers:** `trace_numbers.py --expected 1305` (claims v23 first, spec E-C v1 added): 1305 of 1305 checked, the same 2 roundings untraced (0.594, 1.195; output committed 088b1fa). Every E-C number was also checked by hand against v23 below.
- **Compile:** Tectonic 0.17.0 from 088b1fa on a clean tree: 25 pages (main text and references pp. 1–18, supplement pp. 19–25); 6 figures, 6 tables; 0 undefined references; 0 overfull boxes (232c17a).
- **arXiv abstract:** 1,896 characters with the trailing newline (limit 1,900).

| main.tex location | What it says | Source (same sense) | Status |
|---|---|---|---|
| Abstract, E-C | Monkey C (E-C, pre-registered): H4 replicated (4 of 4); H5 inconclusive (0.52 [0.40, 0.66]); same without duplicates | v23 H4-on-C and H5-on-C bullets (ledger 40, 41): both verdicts identical without duplicates | exact |
| Abstract, edits to fit | "an interval that straddles" → "straddling"; "the same without duplicate units" → "same without duplicates"; "In a post hoc control," → "Post hoc,"; "no closed-loop difference between them" → "no closed-loop difference"; "its animal" → "its animals" | wording only; no number or verdict changed | weaker or equal |
| Process | E-C spec d57bc6e08057 frozen before any C cross-day number; worded as in v23, which carries v22 except two sentences | v23 header; decision log 2026-12-08 (spec freeze) and 2026-12-09 (v23 freeze) | exact |
| Methods, E-C | day-0 rule (≥ 150 rewarded trials, ≥ 50 units after the filter), 2013-10-03, first CO session; 47 channels; exclusion rules, none fired, 52 sessions, days +19 to +1114; window rule; early 14–32 (4, days 19–29); late 522–568 (5, days 522–532); 10 M1 PCs; 42–72 calibration trials; full recalibration on day 0 and 9 window sessions; replication rule; H5 own verdict; descriptive lines pre-declared; M1-only duplicate check | spec E-C v1 (Day 0, Exclusions, Windows, Applied to monkey C, What counts as replicated, Decisions at the freeze); v23 limitations bullet (47 channels) | exact |
| Results, H4 on C | 4 of 4; day-0 R² four values with CIs; all eight mean contrasts with CIs; late K below 0; r = −0.52; never pooled | v23 H4-on-C bullet | exact |
| Results, H5 on C | inconclusive, own verdict; gates; drop 0.85 [0.73, 1.07] / 0.79 [0.64, 1.05]; R 0.52 [0.40, 0.66] / 0.47 [0.30, 0.65]; contains M's 0.61, descriptive | v23 H5-on-C bullet | exact |
| Results, E-C descriptive | medians (eight, Wiener without duplicates includes 0); Procrustes 0.39 / 0.26; capped 13 trials CCA 0.48 / 0.44, Procrustes 0.45 / 0.34; 7–8 targets | v23 H4-on-C and H5-on-C bullets | exact |
| Results, E-C re-centering | 0.49 [0.42, 0.59] / 0.47 [0.35, 0.63]; CCA − re-centering +0.032 [−0.041, +0.107] / −0.003 [−0.079, +0.092], not resolved from 0; upper bound; never "adds nothing" or "most of the drift" | v23 H5-on-C bullet | exact |
| Discussion, alignment | M: "most of CCA's recovery here is re-centering"; C: re-centering 0.49 [0.42, 0.59] against CCA 0.52 [0.40, 0.66], CCA − re-centering +0.032 [−0.041, +0.107], not resolved from 0; in neither animal is CCA − re-centering resolved from 0 | v19/v22 H5 (E) bullet (M wording); v23 H5-on-C bullet (C numbers) | exact; fixed 2026-12-09 at 703914a (Willa): "in both animals re-centering does most of alignment's recovery" removed, as v23 does not say "most" for C |
| Discussion, further animals | E-C ran; H4 replicated, H5 inconclusive again; "two animals are not a population"; H5 straddles 0.5 in both | v23 E-C bullets | exact; the population sentence is a weaker, interpretive caveat |
| Limitations, E monkey C item | "Monkey M only (monkey C: see Section 5.2)" | v23 H4 (Experiment E) bullet, updated sentence | exact |
| Limitations, E-C | one more animal; 47 of 96; 4 and 5 sessions; 24 test trials; late window by rule; electrode identity unverifiable; 42–72-trial budget; day 0 not unseen; deviation 1 | v23 E-C limitations bullet and H5-on-C bullet's limits; decision log 2026-12-09 (deviation 1); `checks/e_rebuild_diff.csv` | exact |
| Limitations, across the thread | "one animal per setting … except H4 and H5, which rest on two (M and C), never pooled" | v23 E-C bullets | exact |
| Table S1 | two E-C rows; v23 in caption; ledger rows 40, 41 (E-C) and 43–46 (FALCON M2, J) | `docs/claims-ledger.md` generated from v23 (rebuilt in 5213628) | exact |
| Data availability | monkeys M and C: DANDI 000688, same version | spec E-C v1 (Sessions) | exact |

**Stronger than the claims: 0 found.** **Flagged for Willa: 1** (the Discussion's "most" for monkey C, above); fixed at 703914a with wording inside the claims. After the fix: trace 1305 of 1305 (same 2 roundings untraced; `trace_numbers.csv` unchanged), compile from 703914a 25 pages, 0 undefined references, 0 overfull boxes.


## Re-check after claims v24 (2026-12-09; main.tex at 5230116)

Sources of truth added: claims v24 (`docs/specs/phase1-claims-wording-v24.md`, sha256 d09e1640366e; ledger row 48 for J-S) and the J-S spec (`closed-loop-sim/docs/specs/experiment-js-v2.md`, sha256 56cb8d3bd028). No claims file or spec was edited.

- **Numbers:** `trace_numbers.py --expected 1406` (claims v24 first, spec J-S v2 added; expected count stated in advance from the diff, 1305 + 122 − 21): 1406 of 1406 checked, the same 2 roundings untraced (0.594, 1.195; output committed c8ee7d0). All 95 numeric tokens in the J-S Results and Limitations subsections match claims v24.
- **Compile:** Tectonic 0.17.0 from c8ee7d0 on a clean tree (built outside the repo, then copied in): 26 pages (was 25); 0 undefined references; 0 overfull boxes. The underfull-box warnings are all in the unchanged Reproduction section (long `\texttt` paths).
- **arXiv abstract:** unchanged, 1,896 characters with the trailing newline (limit 1,900). J-S was not added: it does not fit in the 4 characters left without cutting text, and Willa's rule was to add it only if it fit without cutting a verdict.

| main.tex location | What it says | Source (same sense) | Status |
|---|---|---|---|
| Results, J-S (Section "Experiment J-S") | design (logged hand-mode blocks S2–S8 replayed offline; day × structure; existing cells J's stored models; fixed Kalman stored, adaptive refit on the first 75%); estimation only, offline R² primary; no re-estimation of H11a, nothing in acquisition time; MC check failed at R = 80, ‡ = flagged, interval understates uncertainty | v24 J-S bullet (ledger 48); spec J-S v2 (Design, Decoders) | exact |
| Results, J-S numbers | structure effects (4), total change (2), recording effects (4), shares (6), each with its CI and ‡; "exceeds" with the identity sentence; bootstrap and R = 80 description | v24 J-S bullet: 16 of 16 estimands identical, every ‡ as in the bullet | exact |
| Discussion, J paragraph | "In the offline decomposition J-S, the structure difference did not account for the decline: day 508's structure raised offline R² at both recording days, opposite in sign to the total change"; J-S does not re-estimate H11a and says nothing in acquisition time | v24 J-S bullet (structure effects positive at both days, opposite to the total change; limits (2), (3)) | exact in sense; "did not account for the decline" is Willa's wording, read as the structure effect's sign being opposite to the total change |
| Limitations, J-S | scope; items 1–8 (offline, not acquisition time, H11a not re-decided, one pair and one fit per cell, 7 blocks 15–17 trials, gates fail in every cell with the new cells' numbers, MC 38 of 52 at R = 80, K1 tolerance set after the diagnosis) | v24 J-S bullet, limits (1)–(8) | exact |
| Limitations, J confound paragraph | points to J-S; does not re-estimate or re-decide H11a | v24 J limitation (8), added sentence | exact |
| Table S1 caption | v24 d09e1640366e current; ledger from v24; rows 40–47 unchanged (checked by script against the v23 ledger: rows 1–47 identical headings) | `docs/claims-ledger.md` generated from v24 (187860c) | exact |

**Stronger than the claims: 0 found.** No J-S row was added to Table S1 (not requested); the Reproduction section does not list J-S.

### Follow-up: Table S1 row and Reproduction (2026-12-09; main.tex at 0135922)
- **Table S1:** a J-S row (registered, spec v1 frozen before any J-S outcome; estimation only; v2's K1 tolerance set after the diagnosis; no verdict; structure effect positive at both days for both decoders, opposite in sign to the total change, fixed −0.353 [−0.373, −0.333]‡, adaptive −0.381 [−0.407, −0.359]‡; claims v24, spec J-S v2, estimands.json, ledger 48). Source: v24 J-S bullet and ledger row 48; exact.
- **Reproduction:** Experiment J-S's closed-loop-sim commands, each with the commit it ran at and its output commit; all six were checked against the `git_head` (clean) recorded in each output file.
- **Numbers:** `trace_numbers.py --expected 1416` (1406 + 10 added, stated in advance): 1416 of 1416 checked; untraced 3 = the 2 known roundings and `0564482`, an all-digit commit hash (the commit `js_fit` ran at; it equals `git_head` in `closed-loop-sim/checks/js_convergence.json`, which is not a trace source). Output committed a99de55.
- **Compile:** Tectonic 0.17.0 from a99de55, clean tree, built outside the repo: 26 pages; 0 undefined references; 0 overfull boxes; underfull-box warnings only in the Reproduction list.
- **Stronger than the claims: 0.**

## Re-check after claims v25 (2026-12-10; main.tex at e13b543)

Source of truth added: claims v25 (`docs/specs/phase1-claims-wording-v25.md`, sha256 f78cd1ed046c; ledger row 49 for D-TC; Published results moved from row 49 to 50, cited nowhere in the paper or README). No claims file or spec was edited.

- **Numbers:** `trace_numbers.py --expected 1456` (claims v25 added first; expected count stated in advance from the diff, 1416 + 40): 1456 of 1456 checked; untraced 3, the same as before (0.594, 1.195, `0564482`). All D-TC tokens trace to claims v25 (the ledger for "ledger 49"). Output committed 930db3c.
- **Compile:** Tectonic 0.17.0 from 930db3c on a clean tree, built outside the repo: 26 pages; 0 undefined references; 0 overfull boxes; underfull-box warnings only in the Reproduction list.
- **arXiv abstract:** unchanged (D-TC adds no verdict).

| main.tex location | What it says | Source (same sense) | Status |
|---|---|---|---|
| Supplement A–D, F and item 28, intro sentence | the D-TC item is threshold crossings and finger velocity, quoted from claims v25 | v25 D-TC bullet (Limits) | exact |
| Supplement, D-TC item | FALCON M2 held-in, monkey N, one file, 37 test trials, 96 threshold-crossing channels, finger velocity; quoted "not testable … Kalman 0.175 [−0.017, 0.307], below 0.20 (without duplicates 0.172 [−0.023, 0.306]), so no H1 rule was applied"; other decoders' clean R² descriptive, no ranking claim beyond the numbers, 37-trial CIs with coverage untested; quoted H2 not testable | v25 D-TC bullet (ledger 49) | exact; "transformer"/"GRU with dropout" spelled as in the paper's prose, values identical |
| Table S1, D-TC row | pre-registered replication of H1 (spec frozen before any D-TC decoding); not testable under the floor, Kalman 0.175 [−0.017, 0.307] < 0.20, without duplicates 0.172, no rule applied; claims v25, spec D-TC v1 b725c9fdda47, ledger 49 | v25 D-TC bullet; ledger row 49 status | exact |
| Table S1 caption | v25 f78cd1ed046c current, carries v24 unchanged and adds the D-TC bullet (ledger 49); ledger generated from v25 | v25 header; `docs/claims-ledger.md` from v25 (e13b543) | exact |

**Stronger than the claims: 0.** No H1 verdict, kept-fraction or robustness statement, or "deep decoders are robust on threshold crossings" appears for D-TC.

## Re-check after claims v26 (2026-12-10; main.tex at 15ce0fb)

Source of truth added: claims v26 (`docs/specs/phase1-claims-wording-v26.md`, sha256 5b35c35d32a2; ledger row 50 for H1-W; Published results moved from row 50 to 51, cited nowhere in the paper or README). No claims file or spec was edited.

- **Numbers:** `trace_numbers.py --expected 1534` (claims v26 added first; expected count stated in advance from the diff, 1456 + 87 added − 9 removed): 1534 of 1534 checked; untraced 3, the same as before (0.594, 1.195, `0564482`). All H1-W tokens trace to claims v26 (one caption token to the ledger). Output committed 267942b.
- **Compile:** Tectonic 0.17.0 from 267942b on a clean tree, built outside the repo: 27 pages (26 before; the H1-W item and the Table S1 row); 0 undefined references; 0 overfull boxes; underfull-box warnings only in the Reproduction list.
- **arXiv abstract:** unchanged (H1-W is supplement-only).

| main.tex location | What it says | Source (same sense) | Status |
|---|---|---|---|
| Supplement A–D, F and item 28, intro sentence | the D-TC and H1-W items are threshold crossings and finger velocity, quoted from claims v25 and v26 | v25 D-TC bullet and v26 H1-W bullet (Limits) | exact |
| Supplement, H1-W item | disclosure (designed after v1's floor failure; reference chosen using v1's clean scores, Kalman 0.175 < 0.20, Wiener 0.325; no channel-loss number at the freeze); not a replication of H1; quoted verdict "supported on Run1 … (all channels; also without duplicates)"; floor on the reference (Wiener 0.325 [0.241, 0.393], lowest deep 0.416); accuracy +0.218, +0.096 (2·SE 0.010, 0.015); plain −0.152 (0.124) [−0.215, −0.074], −0.185 (0.116) [−0.244, −0.095]; dropout +0.038 (0.124) [−0.025, +0.149], +0.023 (0.133) [−0.047, +0.178]; without duplicates +0.228, +0.108; −0.172 [−0.228, −0.115], −0.213 [−0.270, −0.120]; +0.048, +0.005 with CIs including 0; kept fractions 0.479, 0.327, 0.294, 0.517, 0.502; Run2 descriptive, never pooled, not evidence for H1-W, plain part inside 2·SE (−0.228 vs 0.247; −0.125 vs 0.180), trial CIs exclude 0 with all channels and include 0 without duplicates, dropout part +0.151 [+0.063, +0.355], +0.099 [+0.038, +0.184] | v26 H1-W bullet | exact (Run2's dropout 2·SE and without-duplicates values, Kalman's kept fraction and Run2's floor and accuracy part are in the claims but omitted here for length) |
| Table S1, H1-W row | pre-registered (spec v2 frozen before any channel-loss number); designed after v1's floor failure, reference from v1's clean scores (disclosed); supported on Run1 (all channels; also without duplicates); Run2 descriptive, never deciding; claims v26, spec D-TC v2 5c2aa6cb27fe, ledger 50 | v26 H1-W bullet; ledger row 50 status | exact |
| Table S1 caption | v26 5b35c35d32a2 current, carries v25 unchanged except two sentences in the D-TC bullet (pointer; Never item scoped to D-TC v1), adds the H1-W bullet (ledger 50); ledger generated from v26 | v26 header; `docs/claims-ledger.md` from v26 (15ce0fb) | exact |
| Discussion, "What would settle", H1-W item | H1-W decided on one session of monkey N (37 test trials); on Run2 (descriptive) the plain part did not clear 2·SE; further pre-registered sessions and animals needed before reading H1-W beyond Run1 | v26 H1-W bullet (Limits; Run2) | exact for the facts; the "would be needed" is a recommendation, weaker than the claims |

**Stronger than the claims: 0.** No "H1 replicated on threshold crossings", no H1 verdict from D-TC v2, no pooling of Run1 and Run2, and Run2 is never called evidence for H1-W. The D-TC (v1) item still states no kept-fraction or robustness result, consistent with its Never item now scoped to D-TC v1.
