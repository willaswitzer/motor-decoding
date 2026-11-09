# Item 15: same-protocol replication on monkeys C and T — v1

Frozen once cited (decision log 2026-11-09), with Willa's choices. Fixed before any replication result (only session selection, checksums, metadata and the duplicate check have run).

**Sessions (rule fixed before any metadata was read; `checks/item15_session_selection.json`):** per monkey, the earliest CO session with ≥ 150 rewarded trials and ≥ 50 units after the 0.5 Hz filter.
- **Monkey C:** sub-C_ses-CO-20131003 (159 rewarded trials; 68 units after the filter, all M1; no PMd array).
- **Monkey T:** sub-T_ses-CO-20130821 (164 rewarded trials; 57 units: 4 M1, 53 PMd). Skipped: 2013-08-19 (144 rewarded trials).
- **Monkey J:** excluded; none of its 3 CO sessions has ≥ 50 units after the filter (33, 17, 19).
All files match DANDI 000688 version 0.250122.1735's published SHA-256 and load in the frozen data.py unchanged (same schema as monkey M: cursor kinematics, bin-end labels, the same causal pipeline).

**What each monkey can test (decided from the metadata, before any result):**
- Deep > linear ranking: C and T.
- H1 (silent random loss, frozen rule): C and T.
- H3 and H6 Part 2 (M1 vs PMd per unit): neither. C has no PMd array; T has 4 M1 units (item 13 needs 34). Stated as not testable, not as failed.
- (Out of the minimal scope: H2, H6 Part 1, Experiment B.)

**Settings:** re-selected on each monkey's own validation split by Experiment A's procedure: the Experiment A split (70/15/15 by trial, in time order); Wiener lags {25, 30, 40} × α {1e2 … 1e7}; Kalman (state pva) lag {0, 2, 4, 6} × q_scale {0.01, 0.03, 0.1, 1} × r_shrink {0, 0.5}; GRU hidden {128, 256, 512}; Transformer d_model {32, 64, 128}; deep sizes chosen with seed 0 (frozen rule 9), frozen rule 10 at grid edges (extend while the gain ≥ 0.01 val R²); the selected validation scores are logged (closing the gap noted 2026-11-08). Channel-dropout variants keep Experiment A's scheme (per-chunk rate ~U(0, 0.5), dead units zeroed). Seeds 1–5 reported.

**Testability floor (fixed 2026-11-09, before any result):** H1 and the ranking are testable in a monkey only if both linear decoders' clean test R² ≥ 0.20 and every deep decoder's ≥ 0.30 (Experiment A test block, seed mean). Below that, the result is reported as "not testable: decoding too weak for kept-fraction ratios", with the numbers, not as pass or fail: kept fractions divide by clean R² and become unstable near zero, and T is about 93% PMd.

**Ranking (pre-specified, as item 9's rule):** "deep > linear" replicates in a monkey if both deep decoders' seed-mean R² exceed both linear decoders' R² in every one of 5 time-contiguous blocked-CV folds (`folds.make_folds` on that session; 1.2 s purge; excluded and held-out masks). The Experiment A test-block R² with a trial-bootstrap CI is also reported.

**H1 (frozen rule, unchanged):** applied to each monkey's Experiment A split exactly as on monkey M (`experiments/channel_loss_random.py`'s rule: accuracy part, plain-fragility part, dropout part; 50% zeroed random loss, 10 draws with that session's own DRAW_SEED use, seeds 1–5; kept fraction vs Kalman; the frozen SE). **On monkeys C and T this is a pre-registered test: the rule is fixed before any of their results exist, unlike on monkey M, where it was written after seeds 0–4 were seen.** Reported per monkey; the summary is "holds in k of n monkeys", with each monkey's arrays listed next to its result (C: M1 only; T: 4 M1, 53 PMd). The same reporting applies to the ranking.

**Rule 13 (without duplicates):** both sessions contain duplicate pairs (`checks/unit_synchrony_item15.json`: C 14 M1 pairs, T 4 PMd pairs), and in C they form clusters (e.g. units 50, 52, 53, 54 are mutual duplicates). Rule generalized from "drop the lower-rate member of each pair" (monkey M's pairs were disjoint): keep the highest-rate unit of each connected cluster of duplicate pairs, drop the rest (identical to the old rule for disjoint pairs). C: 68 → 59 units; T: 57 → 53. Every headline number (ranking, H1's three parts) gets a without-duplicates line; the without-duplicates run retrains its own models.

**Experiment E candidate (noted, not in this spec):** monkey C has 53 CO sessions from 2013-10-03 to 2016-10-21 (about 3 years), the natural dataset for the cross-day hypotheses (H4, H5).

**Runtime estimate:** per monkey, selection ≈ 10 min, seeds 1–5 of 4 deep decoders ≈ 15 min, channel-loss scoring ≈ 15 min, blocked CV ≈ 30 min; doubled for the without-duplicates lines: about 2–2.5 h per monkey, 4–5 h in all.

**Known limits, stated in advance:** one session per monkey; offline; sorted units; cursor kinematics; C's and T's arrays differ from M's (C M1 only, T almost all PMd), so a replication tests the protocol on different areas as well as different animals.
