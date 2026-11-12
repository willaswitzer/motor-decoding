# Report, 2026-11-12 (a): item 28, decoding on random-target sessions

Spec `docs/specs/item28-random-target-v3.md` (frozen; v3 committed c35940c before the run). Code c35940c; outputs 4e398f3 (`results/random_target.csv`, rows in `results.csv`). Monkey M, 6 random-target (RT) sessions. **Every result is descriptive:** no hypothesis is tested, and no verdict on H1–H8 changes.

## Headline (descriptive)
- **"Beats task structure (iii)" is uninformative on RT sessions and must not be cited as a result.** The speed-profile template (iii), the spec's headline baseline, scores test R² −0.005 to +0.003 in all 6 sessions. Averaging velocity vectors over reaches in random directions cancels them out. "Beats task structure" therefore reduces to "test R² above 0". Every decoder meets it in 6 of 6 sessions, which says nothing beyond that.
  - **This is a spec shortfall:** the spec expected (iii) to be a weak baseline ("a much weaker baseline than CO's fair template"), not an empty one.
- **The informative comparisons are the oracle-template margins and the deep > linear ranking.**
  - **Ranking:** "deep > linear in every fold" (5 blocked-CV folds) holds in **6 of 6** sessions. **Without duplicates: 6 of 6.**
  - **Oracle-template margins** (the oracle uses the reach endpoint, which is future data at the go cue): sessions where the decoder − oracle CI is above 0.

| Decoder | All test trials | Go-cue trials only | Without duplicates (all / go-cue) |
|---|---|---|---|
| GRU | 6 of 6 | 6 of 6 | 6 / 6 |
| GRU+dropout | 6 of 6 | 6 of 6 | 6 / 6 |
| Transformer | 6 of 6 | 5 of 6 | 6 / **6** |
| Transformer+dropout | 5 of 6 | 5 of 6 | 5 / 5 |
| Wiener | 5 of 6 | 4 of 6 | 5 / 4 |
| Kalman | 2 of 6 | 1 of 6 (CI below 0 in 3) | 2 / 1 (below 0 in 3) |

  The one count that changes without duplicates is Transformer, go-cue trials, on 2014-02-21: +0.029 [−0.009, 0.073] → +0.040 [0.002, 0.085].
- **RT robustness** (H1's design at 50% zeroed unit loss, seeds 1–3; an extension, not a test of H1): H1's three parts hold in **5 of 6** sessions. **Without duplicates: 5 of 6.** The exception is 2014-02-14 (below).

## Limits first
- **The fair baseline is empty** (above). With no recorded target positions, the only target-aware comparison is the oracle template. It uses future data, so it is labelled and is not "task structure".
- **No-go-cue trials:** 0–6 of the 25–33 test trials per session have no go-cue times. Both templates predict 0 on them, which favours the decoders. The go-cue-only scope is the check, and the counts drop there for Wiener, Kalman and Transformer.
- **Scope:** offline; monkey M only; sorted units; cursor velocity. RT is outside rule 2's literal text ("center-out sessions only"), so it is an extension (audit I4). Three sessions precede CO day 0 and three follow it.
- **Resampling:** the trial is the unit, and resampled trials carry different numbers of reaches (up to 4).
- **Bin weighting:** chained reaches have short holds, so the all-bins R² is weighted differently from CO's.
- **Small test blocks:** 25–33 trials per session.

## Per session (all units; test block, all test trials)

| Session | Units | Test trials (no go cue) | GRU | Transformer | Wiener | Kalman | Oracle template | Ranking | Robustness, 3 parts |
|---|---|---|---|---|---|---|---|---|---|
| 2014-01-14 | 153 | 33 (5) | 0.859 | 0.808 | 0.793 | 0.640 | 0.600 | holds | all hold |
| 2014-01-15 | 153 | 33 (3) | 0.866 | 0.840 | 0.806 | 0.740 | 0.607 | holds | all hold |
| 2014-01-16 | 154 | 26 (6) | 0.862 | 0.814 | 0.819 | 0.703 | 0.509 | holds | all hold |
| 2014-02-14 | 113 | 26 (5) | 0.819 | 0.775 | 0.718 | 0.523 | 0.469 | holds | plain not more fragile |
| 2014-02-21 | 119 | 28 (3) | 0.824 | 0.769 | 0.767 | 0.561 | 0.610 | holds | all hold |
| 2014-02-24 | 115 | 25 (0) | 0.860 | 0.810 | 0.785 | 0.756 | 0.739 | holds | all hold |

- **Test-block ordering:** GRU is top in every session (tied with GRU+dropout on 02-21, 0.824). Wiener beats Kalman in 6 of 6.
- **Rule 13:** duplicate pairs exist in 01-15, 01-16 and 02-21 (2 units dropped in each, own retrained models). 01-14, 02-14 and 02-24 have none, so their without-duplicates lines equal the main lines by construction. Two per-session test R² values change by more than 0.01: GRU+dropout on 01-15 (0.850 → 0.837) and Transformer+dropout on 02-21 (0.781 → 0.792). Every other change is within 0.01.

## Flagged
- **Kalman vs the oracle:** on go-cue trials the oracle template beats Kalman in 3 of 6 sessions (01-14 −0.073 [−0.115, −0.024]; 02-14 −0.090 [−0.179, −0.006]; 02-21 −0.195 [−0.243, −0.147]). This echoes CO, where Kalman scores below the fair template.
- **2014-02-24:** no test trial lacks go cues. The oracle is strongest here (0.739), and the margins are smallest: the oracle-margin CI includes 0 for Wiener (+0.045 [−0.018, 0.106]), Kalman (+0.017 [−0.047, 0.073]) and Transformer+dropout (+0.034 [−0.009, 0.080]).
- **2014-02-14, robustness:** the plain decoders are not more fragile than Kalman. Kept fraction minus Kalman's: GRU +0.048 (2·SE 0.121), Transformer +0.007 (2·SE 0.143). Kalman keeps only 0.443, the lowest of the six sessions. This session has the fewest units (113). The other two parts hold: plain decoders more accurate when clean (GRU − Kalman +0.297, 2·SE 0.007), and dropout decoders not more fragile.
- **Disclosure:** during the run a progress check showed the robustness-part and ranking lines for 01-14, 02-14 and 02-21 before the outputs were committed (decision log, 3fe1bad). Item 28's rules were frozen in v3 before the run, so no decision was affected. Those lines match the committed outputs.

## Gates
- **Cache gate** after the run: 17 passed (`test_random_target_cache`, `test_cache_wiring`, `test_model_cache`).
- **Rule-12 suite**, run inside the script after the run: 327 passed, 0 skipped, 0 failing (`scratch/suite-logs/suite-20261112-110632.log`, HEAD c35940c; dirty paths: only item 28's two output files).

## The 6 tests that earlier suites skipped
- **Which:** the six cases of `tests/test_random_target_cache.py::test_random_target_cache_matches_the_requests_both_ways`, one per RT session (`day` = 20140114, 20140115, 20140116, 20140214, 20140221, 20140224). The module skips them while `results/random_target.csv` does not exist (line 48, "item 28 has not been run"). Earlier suites ran before item 28 wrote that file (for example `suite-20261111-231908.log`: 321 passed, 6 skipped, of 327); the in-script suite ran after it (327 passed, of 327).
- **What each asserts**, for its session, with every request rebuilt independently of `random_target.py` from the spec, `checks/unit_synchrony_rt.json` and the selection rows:
  1. every cached model in `models/ses-RT-<day>` is one that item 28 requests;
  2. every model the spec needs is cached: the seed-0 selection models at each scored size, GRU and Transformer seeds 1–5 and the dropout variants' seeds 1–3 in both variants, and GRU and Transformer seeds 1–5 in each of the 5 blocked-CV folds wherever the session passed the testability floor;
  3. each model's path matches its request and it loads;
  4. each logged selection validation R² equals its seed-0 model's stored val_r2 (within 5e-5).
- **Each fails on a deliberately wrong input** (check run 2026-11-12 against corrupted copies of `results/random_target.csv` in the session scratchpad; nothing in the repo changed). For every session, two corruptions were run, and all 12 failed as required; the uncorrupted file passed.
  - (a) the selected GRU size's validation R² changed by +0.01 fails assertion 4. Example, 2014-01-14: `('selection GRU 512', 0.8571462631225586, 0.8671)`, the stored val_r2 against the corrupted log.
  - (b) the selected GRU size changed to 999 (never trained) fails assertion 1: "cached models no item 28 request names: [('GRU', '0903ee7a252a'), …]".
