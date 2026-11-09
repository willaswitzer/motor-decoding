# Overnight report, 2026-11-09

## Verdicts and limits first
- **H1 under blocked CV (descriptive; the frozen verdict stays on the Experiment A block): holds in 5/5 folds and over the pooled whole session.** Pooled kept-fraction minus Kalman, 182-trial CIs: GRU −0.223 [−0.240, −0.205], Transformer −0.250 [−0.266, −0.232], GRU+dropout +0.225 [+0.201, +0.252], Transformer+dropout +0.170 [+0.147, +0.194]. Conditional on the trained fold models; per-fold ranges in `results/h1_blocked_cv_summary.csv`.
- **No verdict changed.** Everything else that ran is post hoc and descriptive:
  - **Window-matched thinning:** both equal-rate margins shrink and keep their sign. H3 M1 − PMd: Wiener +0.191 (frozen +0.297), Kalman +0.169 (+0.273), trial CIs above 0. H6 PMd − M1: +0.108 (+0.131), positive in 10/10 draws.
  - **Duplicate units (new limit):** PMd has 8 cross-electrode duplicate pairs (16 units, 77–95% of spikes coincident at zero lag); M1 has none. Without them, both as-recorded comparisons move by at most 0.02: H3 +0.371 to +0.407 (frozen +0.375 to +0.423), H6 −0.004 (frozen −0.018).
- **New limit, wording waits for Willa: the labels are the displayed cursor, not the hand.** The NWB file says "Cursor position (x, y) on the screen", has no hand series, gives no hand-to-cursor gain, and records no display latency; all 22 CO files agree. Claims v10 (lines 13, 19), the frozen H6 v2 spec (lines 5, 13) and README (lines 3, 8, 49) say "hand".
- **Provenance:** 28/28 NWB files match DANDI 000688 version 0.250122.1735's published SHA-256. A clean clone with an environment built only from `requirements.lock` regenerates the Wiener clean test R² exactly (0.5778846740722656).

## Stopped on (needs Willa)
1. **"Hand" → "cursor" wording.** A claims v11 plus changes to frozen spec text (H6 v2's "hand velocity" control and "before the hand moves"). Proposed: "predict the recorded cursor velocity (the on-screen cursor driven by the hand; the file records no hand series or display latency)", and "cursor-velocity control". Nothing edited.
2. **Whether the duplicate PMd units change anything beyond the as-recorded checks.** The thinned analyses (H3, H6 verdicts) and Experiment A/D all include them. The sensitivity check suggests little effect; rerunning a frozen analysis without them would re-decide nothing but needs your call.

## What ran, in order (all on clean trees; rule-12 suite after every run that added models)
| Step | Result | Commits |
|---|---|---|
| H1 under blocked CV (50 dropout fold models) | holds 5/5 + pooled; hook suite passed (148) | 05a8cf4 (code), 8add4ae (results) |
| Merged plan.md | export + 3 kept items (header repo-only; note and Cunningham mirrored) | 33687c1 |
| Independent velocity check | every comparison named; cursor_vel IS a central difference of cursor_pos at 10 ms (1.6e-10); earlier ~4e-7 / 1.61 = label vs cursor_vel, 0.046 / 1.69 = label vs a finite difference at an unrecorded step (~5 ms) | 5c0c28b, 8a74dfe |
| Fold-model count | 50 plain fold models, each class × seed × fold once, no overlap with Experiment A | 5c0c28b, 8a74dfe |
| docs/backlog-status.md | 86 rows from the transcript record + git log; builder committed | e9e69af, 00a874f |
| Window-matched thinning (post hoc) | see above | 544cd04 |
| Provenance | DANDI version verified by checksum; lockfile; fresh clone reproduces exactly | 9270dbb, 5cac24c and following |
| Unit quality | no sorting-quality fields; 8 PMd duplicate pairs; dedup rule fixed before the rerun | c21e841 |
| Duplicate sensitivity (post hoc, 100 models) | see above; hook suite passed (149) | 99a9c75, ac330e8 |
| Cursor-label check | cursor, not hand; no latency (a keyword bug that read "delayed reaching" as latency was caught and fixed) | cursor_label_check commits |
| docs/claims-ledger.md | 30 claims: status, date, spec/entry, commit, evidence; all cited commits verified | 00a874f |

Final state: full suite 149 passed; decision-log lint 0 failures; tree clean.

## Not started
- The rest of Experiment B (not in last night's queue).
- The phase 2→3 /ml-engineer audit and readability batch B (scheduled at that boundary).
