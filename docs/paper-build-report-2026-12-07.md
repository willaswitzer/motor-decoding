# Morning report: drift-thread preprint draft (overnight 2026-12-07)

## Update, 2026-12-07 afternoon: Willa's paper fixes

**Compiled: `paper/main.pdf`, 23 pages** (main text and references pp. 1–16, supplement pp. 17–23). It was compiled with Tectonic 0.17.0, installed with Homebrew, from 7eb19de on a clean tree, and committed in db394dc. Every figure (1–6) and table (1, S1–S5) is present, all 6 references resolve (0 undefined), and there are 0 overfull boxes. The main text is longer than the ~10 pages aimed for, partly because each figure sits on its own float page.

- **Encoding-model terms.** The position term (day 0) and the acceleration and position terms (day 508) came from a validation selection that Willa added on 2026-11-11 (J-19 option (c), closed-loop-sim decision log; code 014aec6). The models were built that day (53130e1, 3e2a0a5), before the freeze (c980ef2, 2026-11-13) and before any human session (first: the smoke test, 2026-11-12). This is not a deviation and needs no abstract clause. H11a's day contrast does confound model structure (terms, lead τ 6 vs 4 bins, latent factors k 10 vs 4) with recording day; this is now stated in the J limitations, Discussion and Methods. Nuance: day 508's selection outcome is recorded in commit 3e2a0a5 and the gate json, not in a decision-log entry.
- **Abstract:** both replacements made. 1827 plain-text characters; `paper/abstract-arxiv.txt` (ASCII, no macros).
- **Discussion:** arm order replicates E; the step sizes are not comparable and not a contradiction; +0.207 and +0.080 with the no-interval caveat; "accounts for most of the gain" removed. The re-check also found "offline R² separated the decoders" (F10) and fixed it.
- **Author:** "Willa Switzer, Independent researcher", no email. DANDI keeps the four-author field. Title unchanged.
- **Trace:** 1062 of 1062 tokens (main.tex and the arXiv abstract), 2 untraced roundings as before (7eb19de). `claims-check.md` has the re-check and an erratum for 0c3c37a's commit message (history not rewritten).

The sections below are the overnight report, with resolved items marked.


**(Overnight; superseded by the update above.) The full draft is written and committed, but no PDF exists: no TeX is installed** (no pdflatex, tectonic or latexmk). The claims check found 9 sentences stronger than their claims, and all 9 are fixed in the paper; no claims file was changed. All 6 citations are verified, with no [VERIFY] left. There are 5 open items for you below. I did not push, did not make anything public, did not touch EvalAI or the token, did not edit any frozen spec or claims file, and deleted nothing committed. The tree is clean. `~/closed-loop-sim` was only read; it was clean at 613073a at the start and the end.

## What was made (all under `paper/`, committed as I went)

| File | What it is | Commit |
|---|---|---|
| `figures/make_figures.py` | Draws Fig 1 (schematic) and Fig 4 (FALCON M2 test bars from `results/falcon_m2_submissions.csv`, the 4 counted entries only). Copies Figs 2, 3, 5 and 6 unchanged. Committed before it was run. | 0f1401c |
| `figures/*.png`, `figures/SOURCES.sha256` | Output of the run on a clean tree. The copies were verified with `checks/verify_checksums.py … --expected 4`: checked 4 of 4, all match. | a6e46a7 |
| `main.tex`, `refs.bib` | The draft: abstract, Introduction, Methods, Results, Discussion, Limitations, data availability, then the Supplement. The Supplement holds Table S1 (every pre-registered claim), the guard breakdown, usability, H11a session means, all 15 deviations, A–D/F/item 28 in brief, and reproduction. | 382d7e5, 0c3c37a |
| `trace_numbers.py`, `trace_numbers.csv` | The claims-check helper: every number in main.tex looked up in the sources, with the count asserted. Run on a clean tree: checked 1007 of 1007. | 0e46b92, 0c3c37a (script); 257b3bd (output) |
| `claims-check.md` | Sentence-level trace, the fixes, and the items left for you. | this commit |
| `REPORT.md` (moved to `docs/paper-build-report-2026-12-07.md` on 2026-12-07) | This report. | this commit |

**PDF: not compiled, because no TeX is installed.** In its place I ran a structural lint:
- braces balance;
- every `\begin` has its `\end`;
- every `\ref` has a `\label` and every `\cite` key is in refs.bib;
- all 6 figure files exist;
- no math macro is used outside math mode.

LaTeX errors are still possible until it is compiled. Length is about 6,000 words of main text with 6 figures and Table 1, which I estimate at 10–11 pages at 11 pt with 1 in margins (not measured), plus a supplement of about 2,700 words and 5 tables. Compile with `pdflatex main && bibtex main && pdflatex main && pdflatex main` in `paper/`. Installing TeX would be your call (e.g. `brew install tectonic`).

**Figure and table mapping.**
- Fig 1 schematic; Fig 2 `drift_k_by_day`; Fig 3 `drift_h5_recovery`; Fig 4 FALCON bars; Fig 5 `fig_h11a`; Fig 6 `fig_h11b`.
- Table 1: gates G1–G5 by day. It covers day 0's first run and its re-check, day 463 and day 508, and notes the G1/G3 revision after the first run and the day-508 G1 failure (in the decision log, not the spec).
- Table 2 (in the Supplement as Table S1, labelled `tab:claims`): every pre-registered claim, cited by claims, spec and ledger hash.

## Claims check

- **Numbers:** 1007 of 1007 numeric tokens checked. 1005 occur as exact strings in a source; 2 (the day-508 G4 range 0.594–1.195) are 3-decimal roundings of the committed gate file and are marked † in Table 1. Matching a string is not the same as matching its meaning, so the manual sentence trace in `claims-check.md` is the real check.
- **Claim sentences:** every result sentence maps to a v21 bullet (ledger rows 38–44 for the drift thread) or to a named spec, decision-log entry, deviation or committed output.
- **Stronger than the claims: 9 found, all fixed in the paper.** The main ones:
  - The abstract implied the gate failures made H11b estimation only; its reason is power below 0.80.
  - "Offline R² separated the three decoders" overstated v21: one of the three differences is resolved only by the bootstrap.
  - The Cunningham sentence went beyond what was verified.
  - "A parallel, not a replication" contradicted v20's "benchmark replication of E's arm order".
  - "Most of the gain from cheap fixes came from normalizing" generalized beyond the claims.
- **"Never" lines:** all respected (list at the end of `claims-check.md`). The leaderboard numbers that v20 allows as context (FSS 0.595, NDT2 0.585) are left out; no rank, no comparison.

## Citations: 6 verified, 0 [VERIFY]

Each was checked on 2026-12-07 against a fetched record, with nothing filled from memory. Details are in the comments in `refs.bib`.

| Reference | Verified against | Notes |
|---|---|---|
| Cunningham et al. 2011, J Neurophysiol 105(4):1932–1949 | Europe PMC record (PMID 20943945); publisher 403, Crossref 429 | **Only the record was read, not the paper.** It is cited only for what its title says. v21's Kalman bullet still marks its content claim NOT YET VERIFIED, and the paper does not use that claim. |
| Gallego et al. 2020, Nat Neurosci 23(2):260–270 | Europe PMC record; library row L16 | The CCA-on-own-neurons statement comes from the E spec, not a re-read of the paper. |
| Degenhart et al. 2020, Nat Biomed Eng 4(7):672–685 | Crossref | — |
| Karpowicz et al. 2024, "Few-shot Algorithms for Consistent Neural Decoding (FALCON) Benchmark", NeurIPS 37, pp. 76578–76615; bioRxiv 10.1101/2024.09.15.613126 | Crossref (both records; same 22 authors) | The title is not the one in some of our docs. The NeurIPS track is not confirmed by the record, so it is not stated. |
| Lebedev et al. 2019, Sci Rep 9:18978 | Crossref; full text read earlier (library L14) | Used only in Supplement B. |
| DANDI 000688 v0.250122.1735 | DANDI API metadata (`citation` field) and DataCite | The bib follows DANDI's citation field (Perich, Miller, Azabou, Dyer 2025). DataCite lists only Perich and Miller as creators. You may want to choose. |

The supplement names jPCA, TME surrogates and LFADS without citing them, because I only had verified records for the six above. Library rows L10–L12 hold verified sources if you want them cited.

## Decisions for Willa

1. **Scope:** drift thread only (E, FALCON M2, J), with A–D, F and item 28 as a short supplement (your default, applied). Table S1 also lists H1–H3 and H6–H8 and the two pre-specified predictions, so the table holds every pre-registered claim.
2. **Author line** *(resolved 2026-12-07: "Independent researcher", no email)*: sole author "Willa Switzer". Affiliation and contact are a placeholder; no email address was put in the file. Do you want an advisor or anyone acknowledged? There is no Acknowledgements section yet.
3. **Making things public** *(2026-12-07: the paper now names github.com/willaswitzer/motor-decoding and closed-loop-sim, "public on release"; motor-decoding pushed to a private GitHub repo; nothing public)*: both repos and all FALCON submissions are private, and the paper says so. Nothing was changed.
   - The Data/code availability statement and the reproduction section will need updating if you make the repos public.
4. **arXiv endorser:** a first-time arXiv submitter may need an endorser for the chosen category (e.g. q-bio.NC). I did not check the current rule or look into who could endorse; both are yours.
5. **AI-assistance disclosure:** the draft says Claude Code wrote and ran much of the code. It has to say so, because deviation 8 (the key exposure) involves the assistant. Please check the wording against the policy of wherever you submit.
6. **The "most of FALCON's gain" sentence** *(resolved 2026-12-07: removed)*: kept as you framed it, with point-estimate and no-interval caveats. v20 has no "most" sentence, so cut it if you want the paper strictly inside the claims wording.
7. **No leaderboard numbers at all** (v20 would allow them as context). I left them out under your "no FALCON rank" line.
8. **Fig 4 shows the across-session SD as text, not error bars,** so it cannot be read as a CI.
9. **Rule 13 for J:** the frozen J claims have no without-duplicates line. The paper says so and does not supply one. Adding one would need a new J analysis and a claims version.
10. **Title** (long, scope in the title), and the **date line** "Draft, 7 December 2026".

Defaulted without asking:
- I wrote nothing in `docs/`, including no decision-log entry, because the task said "write everything under paper/". The decisions are recorded here and in `claims-check.md`.
- The H5 "both gates passed" sentence and the E post hoc without-duplicates lines are kept, citing the E report and notebook (see "Not sure of").

## Not sure of

- **Sources outside your list.** A few numbers come from committed files that are not claims, specs, decision logs or deviations:
  - the E report (H5 "both gates passed");
  - the lab notebook and E report (the post hoc re-centering without-duplicates values, 0.49 [0.34, 0.62] and +0.10 [−0.005, +0.22]);
  - `results/falcon_m2_selection.json` (hidden 128, lr 3e-4);
  - the J gate json files (day-508 G2/G3/G4 values; the GLM's position and acceleration terms);
  - J `figures.md` (all supplement tables).
  
  All are committed outputs, but you may want them in the claims, or out of the paper.
- **J encoding model description** *(resolved 2026-12-07; see the update)*. The spec's design says a GLM on velocity and speed. The committed models list position (and, for day 508, acceleration) terms. I describe both; please check that this matches what was actually fit.
- **Housekeeping slips:**
  - Commit 0c3c37a's message says the day-508 G4 range is "unrounded". It is rounded to 3 decimals. The paper and `claims-check.md` are correct; the message was not amended.
  - Before the final trace run I removed `paper/trace_numbers.csv` from my first run. It was uncommitted, stale and my own output, and was then regenerated and committed at 257b3bd. No committed file was deleted.
- ~~**Not verified by compiling:** layout, float placement and page count.~~ Compiled 2026-12-07 (see the update).
