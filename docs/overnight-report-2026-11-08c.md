# Overnight report — 2026-11-08 (c): bin-end labels applied; pre-run gate failed, stopped

**Outcome:**

- The patch is applied and `data.py` is re-frozen.
- The archive is done.
- **The full test suite on the patched pipeline failed (2 tests), so I stopped before any rerun**, per the overnight rules.
- I did not fix or loosen a test, and did not retry with changes.
- After two failed hypotheses on the main failure, I stopped diagnosing (timebox rule).
- No rerun ran, so no verdict was computed. Nothing was deleted.

## 1. Done

- `4cc00ff`: decision-log entry "Loader freeze made explicit; unfrozen once for bin-end labels"; frozen rule 11 (loader freeze, including the causality gate) and rule 12 (rerun the suite after cache growth) in the manifest. Committed before the patch.
- **Patch applied:** `chmod u+w data.py`, then `patch data.py scratch/data_py_patch/bin_end_labels.patch`, then `chmod a-w data.py`.
  - `data.py` is read-only again: `-r--r--r--`, 9011 bytes, modified Nov 8 04:02.
  - It is byte-identical to the reviewed patched copy (`cmp`).
  - The new data cache `…_bin20ms_bin_end.npz` was built on first load. The old bin-center cache files stay unused.
- **Archive:**
  - All 1,514 rows of `results.csv` were bin-center. They are now in `results/archive_bin_center.csv`: 12 baselines, 528 channel_loss_random, 968 channel_loss_structured, 6 raw_input_sensitivity. `results.csv` holds only its header.
  - The 26 bin-center models and their sidecars (52 files) are in `scratch/models_bin_center/ses-CO-20140203/`. `models/` is empty.

## 2. Uncommitted working-tree state (left as is for your review)

```
 M data.py                      (bin-end patch, re-frozen)
 M results.csv                  (header only; rows archived)
 M tests/test_cache_wiring.py   (empty-cache handling + new round-trip test)
?? results/archive_bin_center.csv
?? tests/test_data_causality.py (new real-pipeline causality gate, rule 11)
```

Per the plan, committing waits for the suite to pass. This report is the only commit tonight after `4cc00ff`.

## 3. The two failures

Full suite on the patched pipeline: most tests pass, 2 fail.

**Passing tests worth naming:**

- the new round-trip wiring test (`GRU_52e712297f85.pt`, target spec `{'label_time': 'bin_end', 'variables': ['vx', 'vy']}`)
- "session is in the bin-end regime"
- "no counted spike falls after its bin's label time": re-counted NWB spikes reproduce data.py's counts exactly, and the latest counted spike is 0.000 ms relative to its label time
- all synthetic causality and leakage gates
- the quick-run isolation test

### Failure 1 — `test_cache_wiring.py::test_request_that_differs_from_the_stored_model_raises`

`FileNotFoundError: …/models/ses-CO-20140203/GRU_52e712297f85.json`

The test assumes a real cached seed-1 GRU exists. The archive emptied the cache. I had pre-emptively handled the same empty-cache assumption in its neighbor test, and missed this one. It is a test assumption, not a cache fault. Not fixed.

### Failure 2 — `test_data_causality.py::test_real_spikes_perturbed_at_bin_t_change_no_earlier_prediction` (GRU only)

Real day-0 spikes were perturbed by +5 at bin 61,823 and run through data.py's arrays, causal smoothing and a small one-epoch GRU (hidden 16). Results:

- **Wiener:** max change before bin t = 0.0; at bin t = 4.90. Passes.
- **GRU:** max change before bin t = **9.5×10⁻⁷**; at bin t = 4.11. Fails the exact-equality requirement.

Diagnosis, with no code changed:

| check | result |
|---|---|
| Features before bin t identical (smoothing is causal) | yes |
| H1: the change is confined to the perturbed bin's 5000-bin prediction block | **ruled out.** 50,490 earlier bins changed, from bin 0 to 61,822, mostly outside block 60000–64999. |
| H2: thread partitioning of the batched input projection | **ruled out.** The same with 1 thread. |
| Control: the same unperturbed input predicted twice | **not identical** |

**What it means.**

- On real-size input, this freshly trained GRU's `predict` is not bit-reproducible run to run, at about 1e-6.
- The earlier-bin changes are that run-to-run noise. They are unrelated to the perturbation, which moves bin t by 4.1, about 10⁶ times more.
- This is not evidence of a causality leak.
- It does show that a gate assumption is too strong at real scale: bit-exact repeat prediction. The synthetic predict-twice test only checked a 12,000-bin session at hidden 8.

**Not yet explained (a third hypothesis, so I stopped to ask).** The 24-model migration found `predict` bit-identical on all 67,631 day-0 bins for the cached models at hidden 256. That was loaded models. This was a freshly trained model in the same process. A first-call kernel-selection path in the CPU RNN backend, or denormals, would fit, but neither is tested.

**Relevance to committed results.** Run-to-run noise of about 1e-6 is far below the 4-decimal precision of every committed row. It is consistent with all the exact reproductions so far: the migration, both verification reruns, and 9/9 raw-bin checks.

## 4. Options for the morning (your call; nothing applied)

1. **Causality gate design.**
   - **(a) Compare against a repeat:** predict the unperturbed input twice. Require the earlier-bin change under perturbation to be no larger than the repeat-to-repeat difference, and the change at bin t to be order 1. This keeps the gate exact where the decoder is exact (Wiener 0.0).
   - **(b) Find and remove the nondeterminism first** (the third hypothesis; for example `torch.use_deterministic_algorithms(True)`, or flushing denormals), then keep exact equality.
   - **(c) A tolerance:** for example 1e-5. That is simplest, but a weaker statement.
2. **Failure 1:** make `test_request_that_differs_from_the_stored_model_raises` build its own model in a temporary cache, like the new round-trip test. Then it does not depend on what is cached.
3. Then: suite → commit (data.py patch, archive, tests) → reruns A → random → structured under `caffeinate`, with the H1/H2 stop conditions. About 1.5–2 h. The template baseline still waits for your checkpoint review.

## 5. Commits tonight

- `4cc00ff` — rules 11–12 and the unfreeze entry, before the patch.
- This report.
