# Morning report, 2026-11-11 (b): the overnight queue

Everything ran in order, with no overlapping runs and no repo writes during any run (drafts were staged in the scratchpad). Each result spec was frozen before its first number. Willa pre-approved the freezes for this queue; the spec drafts she asked for are not frozen.

## Limits that apply to everything below
- Offline decoding; sorted units; monkey M, day 0 (one session, 28 test trials, or 182 under blocked CV), except where stated.
- Every result is descriptive. No pre-registered hypothesis (H1–H11) was tested or re-decided overnight.
- Correlations across differently trained models (the mechanism test) are confounded by the training scheme.
- The literature numbers are not like-for-like with ours (see 4).

## Results

**1. Dropout mechanism: SUPPORTED, read with care.** (`docs/overnight-report-2026-11-11a.md`)
- **Prediction, fixed in advance:** channel-dropout GRUs spread reliance across units more evenly than the plain GRU, increasing with the rate.
- **Result:** the participation ratio of per-unit sensitivity rises from 80 (of 100 units) to 88–90 at every rate. Every rate passes both the seed-level and the trial-bootstrap test, and the rule's slope is positive.
- **But the rise is a step:** it is flat across rates 0.25–0.9, and the slope comes from the plain-to-0.25 jump.
- **The spread is in sustained, not same-bin, sensitivity.** It is largest when units are weighted by how much zeroing moves them: participation ratio 46 → 70; top-10 share 0.37 → 0.25.
- **Link to robustness:** across the 30 trained model-seeds, the participation ratio correlates with kept fraction at 50% loss, Spearman 0.55 [0.20, 0.80]. Post hoc, the dead-weighted ratio correlates at 0.82 [0.56, 0.93].
- **Rule 13:** the same.
- **With the impulse test:** dropout does not make the GRU integrate longer; it makes it rely more evenly on its units.

**2. Items 22, 23, 37 (output lag, hold jitter, gain).** (`docs/overnight-report-2026-11-11b.md`) Under blocked CV:
- **Lag** is negligible for every decoder: −1 to +2 bins.
- **Hold jitter:** every decoder moves while the cursor is still. RMS speed is 2.5–2.7× the true RMS for the deep decoders (about 1.3 vs 0.51 cm/s), 3.7× for Kalman and 4.5× for Wiener.
- **Gain:** every decoder shrinks velocity during movement. Slope of decoded on true: deep 0.69–0.78, Wiener 0.46, Kalman 0.32.
- **Channel dropout** changes little.
- **Rule 13:** the same.
- **Run history:** the first run stopped on a lookup bug before writing anything, and was fixed and rerun.

**3. Item 10, MLP control: BLOCKED, no result.**
- The width selection ran: 512 was selected, since 1024 gained under 0.01, by rule 10.
- 15 models were trained, but my script pickled them as `__main__.MLPDecoder`, so they cannot be loaded.
- The rule-12 suite then failed 2 tests (log `scratch/suite-logs/suite-20261110-230107.log`):
  - `tests/test_cache_wiring.py::test_every_cached_model_is_the_one_its_experiment_requests`
  - `tests/test_mlp_control_cache.py::test_every_request_is_cached_and_loads`
- Every repair rewrites or deletes cached model files, which needs your OK, so `models/` is untouched and nothing was scored. **The full suite fails until this is resolved.**

**4. Literature comparison.** (`docs/literature-comparison.md`; library L1, L16, L17)
- **No published number matches our setup like-for-like.**
- **The closest is POYO (Azabou et al. 2023)** on the same dataset. Our day-0 session is in its training data. But it scores R² only during reaches, uses 10 ms bins and a 70/10/20 split of unstated order, and evaluates other monkeys' held-out sessions: Monkey T CO, Wiener 0.64, GRU 0.80, MLP 0.86, POYO 0.92.
- **Glaser et al. 2020** (different recording, 50 ms bins, contiguous 10-fold CV): LSTM 0.88 vs Wiener 0.78. It also finds the feedforward network "almost as well as the LSTM".
- **Gallego et al. 2020** gives decoding R² in figures only.
- **Ordering:** Glaser and POYO agree with our ordering (nonlinear > Wiener).

**5. Foundation-model feasibility** (outside the repo env).
- **POYO+** (`pytorch_brain` 0.1.0) runs a CPU forward pass on dummy data at random initialization (0.01 s). It has no pretrained-weight loader, so pretrained POYO+ is untested.
- **NDT3** cannot run here: it pins a CUDA-only torch, and imports `flash_attn`, which won't build on macOS. It needs a Linux/CUDA machine or code patches. Its checkpoints are CC-BY-NC.

## Drafts for your review
- **Claims v18 DRAFT** (`docs/specs/phase1-claims-wording-v18.md`): adds the mechanism, output behaviour and literature bullets.
  - v17 was already frozen when you asked to add these to it, so they are in v18.
  - The MLP is excluded (no result).
- **Fig 4 robustness DRAFT** (`figures/fig4_robustness_draft.png`): six panels from committed results; rendered and checked for overlaps.
  - (a) random loss;
  - (b) retraining at 50%;
  - (c) the 3-monkey gap closed;
  - (d) electrode vs matched unit loss;
  - (e) the worst corruptions;
  - (f) the dropout-rate trade-off.

  The accepted H1 three-monkey panel is not in the draft. The accepted Fig 4 is unchanged.
- **Experiment E spec DRAFT** (`docs/specs/experiment-e-drift-v1.md`): H4/H5 quoted exactly; the unit-identity options with costs; draft decision rules; monkey C as the later replication.
- **Item 28 spec DRAFT** (`docs/specs/item28-random-target-v1.md`):
  - the loader handles random-target files unchanged (checked read-only);
  - the files hold no target positions;
  - four candidate task-structure baselines.

## Audit
Phase 2→3 Mode 4 audit, fresh context (`docs/audit-phase2-2026-11-11.md`; read-only, at f020afe; HEAD unchanged; throwaway clones deleted; `models/` untouched).

- **Verdict: FAIL.**
  - Failed: mutation (4), claim→run (5) and readability (7). Spec↔code (1) failed narrowly.
  - Passed: gates (2), technique (3) and ablations (6).
- **Reproduction:** every number re-run reproduced exactly.
  - 24 of 24 sampled retrain rows (max |diff| 0).
  - `channel_loss_random` draws and H1 CSVs byte-identical.
  - 240 bracketed intervals in v17, v18 and the reports match committed files.
  - Full suite: 248 passed and 2 failed (the known MLP bug).
- **Findings: 1 High, 4 Medium, 6 Low, 5 Info.**
  - **High.** The MLP repair options, safest first:
    - a narrow class remap in `model_cache.py`'s loader;
    - re-pickling in place with bit-identity checks;
    - fixing the script and retraining (about 6 min).

    `MLPDecoder.params()` hashes the whole of `mlp_control.py`, so any edit to that file, the fix included, changes all 15 cache keys. The audit also found 10 corruption-augmented models fragile in a related way, and suggests `save_model` refuse `__main__` classes.
  - **Medium:**
    - No test covers the functions that decide the phase-2 verdicts (impulse, mechanism, replication and electrode decision rules). Four planted bugs survived the suite; changing `and` to `or` at `impulse_response.py:197` would flip v17's impulse reading. The current code is correct, and both readings re-derive by hand.
    - **A count error in frozen v16/v17:** "18 of 21 under the trial-only CI" should be **19 of 21** (verified: 13/14 all units + 6/7 rule 13). The same error is in v18, the decision log, the notebook and the handoff. The headline (0 of 21 under the joint interval) is unaffected.
    - The Experiment E draft measures recovery against full recalibration, while H5's frozen wording says "half of the cross-day drop" (measured from day 0). It also leaves day-0 normalization unstated, and does not test H4's first clause ("falls as days elapse").
    - The MLP spec's "training rows only" gate passes a planted all-rows mutant.
  - **Low:**
    - v18 drops the mechanism prediction's "increasing with the dropout rate" clause.
    - The suite log records a run that skipped 43 of 44 files as a "full suite run".
    - Entries dated 2026-11-11 were committed on 2026-11-10 (my dating error).
    - Small literature-comparison slips.
    - Phase-2 code readability: 184 conditional expressions and 216 comprehensions against the standard.
  - **Fig 4 draft:** each panel plots what it says, except that panel (d)'s footer "curves overlap" is not true for Kalman at 50–75%.
- **Readability batch B:** the proof plan is written in the audit (byte-identical reproduction, same-seed refit including the corruption-augmented GRU, two new non-transitive override entries). Do it after the MLP fix.

## Decisions for you
1. **MLP repair** (needed before the suite passes again):
   - (a) re-pickle the 15 cached MLP files in place: weights unchanged, keys unchanged, originals backed up first;
   - or (b) delete them and retrain after moving `MLPDecoder` into an imported module. Retraining takes about 30 min.

   Then score the MLP and add it to v18.
2. **Claims v18:** freeze as drafted, or edit first?
3. **Fig 4:** accept the robustness draft? Restore the H1 three-monkey panel (as a 7th panel, or a separate figure)?
4. **Experiment E,** choices 1–7, most importantly the input space for H4:
   - electrode-pooled (recommended), or day-0 PCs;
   - the H4 and H5 decision rules;
   - when to download monkey C.
5. **Item 28,** choices 1–4, most importantly whether the headline baseline may use reach endpoints as target positions ("oracle-target"), or must be fully fair.
6. **Foundation model:** whether to pursue NDT3 on a CUDA machine, or start from POYO+ (pretrained weights to locate).
7. **Audit findings:** which to fix, in what order. The audit recommends first:
   - the MLP repair;
   - tests for the verdict-deciding functions;
   - the 19-of-21 correction, which needs a claims version, since v16 and v17 are frozen.
8. **Dates:** correct the 2026-11-11 labels on the work done 2026-11-10 (v17 header, decision-log entries, specs, reports), or leave them with a note.
