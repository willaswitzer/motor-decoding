# Trial-level uncertainty and blocked CV (backlog items 9, 11, 34) — v1

Frozen once cited (decision log 2026-11-08, after Willa confirmed the purge, the coverage threshold and the chunk fix). Fixed before any bootstrap or fold result. These intervals are reported next to the frozen H1 and H2 verdicts and never re-decide them.

**Data:** day 0, bin-end labels, 182 rewarded trials, 20 ms bins (about 283 bins per trial).

## Part A — bootstrap CIs on the Experiment A test block (items 11, 34)

**Resampling unit:** the 28 test trials (Experiment A test block, trials 154–181). 2,000 resamples with replacement, fixed seed (0, a resampling seed, not a model seed). In each resample, R² is recomputed on the pooled bins of the resampled trials (a trial drawn twice counts twice). CI = 2.5th–97.5th percentiles.

**Deep decoders, primary interval:** per resample, the R² of each of seeds 1–5 is computed and averaged; the CI is on this seed-mean R². It covers test-trial sampling only and is reported next to the seed SD (ddof = 1), with the ratio of CI width to seed SD. **Secondary interval (labelled secondary):** each resample also draws 5 seeds from {1–5} with replacement and averages those, so trials and seeds are resampled jointly.

**Coverage:** every R² in the phase-1 write-up: Wiener, Kalman, GRU, Transformer, GRU+dropout, Transformer+dropout (clean test R², all bins and > 10 cm/s), and the fair and oracle templates.

**Paired CIs on differences** (both sides use the same resampled trials in every resample):
1. GRU − Wiener, clean, all test bins.
2. GRU − GRU+dropout at 50% zeroed loss: per resample, each side's R² is averaged over the channel-loss draws and seeds 1–5; the draws' predictions are recomputed from cached models (no training).
3. GRU − fair template on test bins after the go cue with true speed > 10 cm/s (post hoc, 515 bins; 0.874 vs 0.883).
4. H2 effect-size bound: for each decoder and bank, the same-array effect from `channel_loss_structured`, with the upper end of its CI reported, so a "not supported" bank reads as "effect below X".

**Bootstrap coverage gate (run and reported before any real CI):** simulated test sets at our size: 28 trials, 283 bins per trial, 8 targets (3–4 trials each), true velocity from a smooth per-target profile plus trial-level variation, and decoder error with within-trial autocorrelation and a per-trial offset, scaled so the population R² is about 0.78. The true value is the R² on 2,000 simulated trials from the same generator. 1,000 simulated test sets, each with the 2,000-resample percentile CI; coverage = fraction containing the true value, with its binomial SE. If coverage is below 90%, the measured coverage is printed next to every CI in this spec; the method is not changed after seeing it.

## Part B — blocked 5-fold CV (item 9; also H6's folds)

**Folds:** the 182 trials in time order, cut into 5 contiguous blocks: trials 0–36, 37–73, 74–109, 110–145, 146–181 (`np.array_split`).

**Per test fold k:** validation (early stopping only) is the 27 trials (15% of 182) immediately before fold k; for fold 1, the 27 trials immediately after it. Training is every remaining trial.

**Purge:** training and validation bins less than 1.2 s (60 bins) after the end of any block that is not their own are dropped. 1.2 s = the longest input history (Transformer window 50 bins = 1.0 s) plus the causal smoothing kernel (4 SD = 10 bins = 200 ms); Wiener's history is 40 bins + 10 = 1.0 s. Test bins are never dropped (their history reaching back into training data is ordinary online decoding).

**Training chunks:** a GRU or Transformer training chunk may contain only training bins and inter-trial gap bins outside the purge; it may not contain any validation, test or purged bin. This needs the `chunk_starts` change listed under "Code preconditions". Likewise, Kalman's state-transition fit uses only (t, t+1) pairs where both bins are training bins and adjacent in time, and no Wiener or Kalman training row's lag window reaches an excluded bin.

**Refit per fold on that fold's training bins only:** the 0.5 Hz unit filter, the z-scoring of inputs and targets (already inside every decoder's `fit`, from the training mask), and Wiener's and Kalman's fits.

**Decoders and settings:** Wiener, Kalman, GRU, Transformer; Experiment A's selected settings kept, no per-fold re-selection; deep decoders seeds 1–5. No dropout variants. Metric: test R² on all fold bins (primary) and on bins > 10 cm/s.

**Rule (stated in advance):** the frozen claim "deep > linear" holds under blocked CV if, in every fold, both deep decoders' seed-mean R² exceed both linear decoders' R². The full order GRU > Transformer > Wiener > Kalman is reported descriptively, with per-pair fold counts (e.g. GRU > Transformer in k of 5 folds). No verdict on GRU vs Transformer.

**Overlaps stated in advance:** Experiment A's settings were selected on validation trials 127–153: 19 of them (127–145) lie in fold 4's test block, and 8 (146–153) in fold 5's. Fold 5 also contains the whole Experiment A test block (trials 154–181), so fold 5's result is not independent of the reported Experiment A numbers. Folds 1–3 never contributed to selection as validation data.

## Code preconditions (each a checkpointed piece)

1. `decoders/rnn.py::chunk_starts` takes the set of excluded bins (validation, test, purge). A unit test on a synthetic mask with a gap requires that no chunk contains an excluded bin and fails on the current function. With the Experiment A masks it must return exactly the current starts (bit-identity check on cached models; existing cache entries kept through `docs/source-overrides.json`, as in batch A). The same piece audits every fit that pairs consecutive bins or stacks lags (Kalman's transition pairs; Wiener and Kalman lag stacking): a synthetic gapped mask, a test that fails on a mutant, and bit-identity on the Experiment A masks.
2. Fold construction test: folds disjoint, contiguous, covering every trial; train, validation and test never overlap; no training or validation bin within 60 bins after another block; no training chunk containing an excluded bin.
3. Bootstrap known-answer test (the coverage gate above) and a paired-bootstrap test (identical sides give a zero-width CI at 0).

**Known limits, stated in advance:** one session; the trial bootstrap ignores dependence between neighbouring trials; 5 folds of about 36 trials each are small.
