# Overnight report — 2026-11-08 (b): bin-end label fix

**Outcome: the reruns did not happen.** `data.py` turned out to be read-only, and I did not override that. Everything that does not depend on `data.py` is built, tested and committed. Once the patch below is applied, the rest of the plan is ready to launch. No verdict was computed tonight. No result in `results.csv`, `results/` or `figures/` changed, and nothing was deleted.

## 1. The blocker: `data.py` is read-only

```
-r--r--r--@ 1 willaswitzer  staff  8149 Nov  7 19:44 data.py
modified Nov  7 19:44:50 2026 | status changed (chmod) Nov  7 19:46:50 2026
```

- **It is the only read-only file in the repo.** Write permission was removed at 19:46 on Nov 7. That was two minutes after the file's last edit, and before the first Experiment A run (19:51).
- **I read that as a deliberate freeze of the loader**, set when the project started. You approved this exact change tonight. But removing a protection someone set on purpose, with you asleep, is a decision for you. So I did not run `chmod`, and I did not work around the freeze by any other route.

**The change is prepared as a patch, not applied:** `scratch/data_py_patch/bin_end_labels.patch` (67 lines, shown in section 6). It does four things:

- samples velocity and position at bin **ends** (`edges[1:]`)
- keeps trial membership on bin centers
- adds `LABEL_TIME = "bin_end"` and a `label_time` field to every session dict
- puts the label time in the data-cache filename, so a stale bin-center cache cannot load

**Checked on a patched copy, using `load_session` directly so no cache was written:**

- Spikes, `trial_ids` and bin times are identical to the current loader.
- `label_time` is `bin_end`.
- Velocity equals the bin-end sample to within 9×10⁻¹⁰ cm/s, on 10 of 135,262 values. That gap is float rounding between `edges[1:]` and `centers + bin/2`, which differ by 2×10⁻¹³ s.

**To apply it in the morning:**

```bash
chmod u+w data.py
patch data.py scratch/data_py_patch/bin_end_labels.patch
chmod a-w data.py        # restore the freeze
```

Then tell me to continue. Steps 3 and 5 of the plan (archive, then reruns) are ready to go.

## 2. Done tonight

| commit | what |
|---|---|
| `134e2b2` | **Label regime everywhere.** Every row records `params["label_time"]`. `read_results` refuses rows that mix regimes, and rows from a regime other than the one `data.py` produces. The cache key's target spec names `label_time` for every regime except bin-center, so a bin-center model can never load for a bin-end request. Readers updated: `baselines_gru`, `baselines_transformer`, `raw_input_sensitivity`. `checks/bin_timing.py` now checks the session's labels against its own regime. New `tests/test_label_regime.py` (6 tests). |
| `c727520` | **Wiring-test fix, flagged in section 3.** |
| `e9d4cc4` | **`experiments/baselines_fixed_config.py`.** Experiment A at its selected settings (no re-selection), seeds 1–5, scored and timed as the original A scripts. Deep models go through the cache, so the channel-loss reruns reuse them. |
| `0f9acab` | **Template baselines (item 27), code and tests.** Built per the rule in `8ef14d7`. New `tests/test_template_baseline.py` (7 tests). **Not run for real.** |

Full test suite at `0f9acab`: **66 passed.**

**Quick checks.** Both ran on today's bin-center data, wrote only to `scratch/quick/`, and are not results:

- **`baselines_fixed_config --quick`** (seed 1, models trained fresh in `scratch/quick/models`). Wiener 0.5820, Kalman 0.4313, GRU 0.7657 and Transformer 0.6930 are identical to the committed seed-1 Experiment A rows, per-axis R² included. Rows record `label_time: bin_center`. `results.csv` and the real model cache are unchanged.
- **`template_baseline --quick`.** It covered 127 training trials, 28 test trials and 7,408 test bins, the same test bins as the decoders. It had 0 onset fallbacks, and 831 and 1,601 test bins above 10 and 5 cm/s. It wrote 6 rows, all with finite R² and tagged `bin_center`, and printed the "QUICK RUN: NOT A RESULT" prefix. **I am not quoting its R² values.** They come from bin-center labels, and you asked to review the checkpoint before the real baseline runs.

## 3. Things you should know

1. **A test was failing before tonight's work, and I fixed it in its own commit (`c727520`).** `tests/test_cache_wiring.py` hard-coded 24 smoothed sidecars. It failed once `raw_input_sensitivity` (`9dc1b62`) legitimately cached 2 raw-input models. I had not rerun the full suite after that run. It was a wrong assumption in the test, not a cache or loading fault. The fix requests each cached model with the configuration its experiment would use, and passes 26/26: 24 smoothed and 2 raw. It touches only the test file, so you can review or revert it on its own.
2. **Two small fixes to my own new code before committing it:**
   - A test premise was wrong: one `PROFILE` bin exceeds 5 cm/s, not two.
   - Synthetic bins with zero variance made R² divide by zero.
   
   I also made `template_baseline.score` skip movement-only subsets with fewer than 2 bins, rather than compute metrics on an empty set. All of this is in `0f9acab`.
3. **Not done, because it depends on the patch:**
   - Archiving the bin-center rows to `results/archive_bin_center.csv` and the 26 models to `scratch/models_bin_center/`. Doing it before the data switch would leave `results.csv` empty while every session is still bin-center.
   - The A → random → structured reruns.
   - The decision-log entry for the label fix. The draft is below.

## 4. Ready to run after the patch (about 2.5–3 hours unattended)

1. Archive the rows and models; run the full test suite on the patched pipeline; commit.
2. Launch under `caffeinate -i`:
   - `baselines_fixed_config` trains all 20 deep models (4 decoders × seeds 1–5) under bin-end labels.
   - `channel_loss_random` reuses those models and computes the H1 verdict.
   - `channel_loss_structured` computes the H2 verdict.
3. Report per-seed new vs old R² after each run. **Stop if H1 or H2 changes.**
4. The template baseline waits for your checkpoint review.

## 5. Decision-log draft for the label fix (not written tonight)

> ## 2026-11-08 — Kinematics labeled at bin ends (strict causality); Experiment A settings kept
> - **Decision:** `data.py` samples velocity and position at bin ends, so no spike in a bin falls after its labeled time. Experiment A's selected settings are kept; they were selected on validation with bin-center labels. Bin-center rows are moved to `results/archive_bin_center.csv`, and the 26 bin-center models to `scratch/models_bin_center/`. Every new row records `label_time`, readers refuse mixed regimes, and the cache key names the regime.
> - **Alternatives:** Keeping bin-center labels with a logged bias is rejected: the deep-decoder effect was not resolved by one seed, and the application claims strict causality. Re-selecting hyperparameters on the new labels is rejected: selection used validation only, and keeping it isolates the label change. A half-bin shift is rejected in favor of bin-end sampling, which is exact.
> - **Rationale:** Bin-center labels let each bin use up to 10 ms of future spikes (item 31). Linear decoders lose < 0.005 R² at bin-end labels; the deep-decoder effect is measured by the rerun (seeds 1–5, new vs old).
> - **Reference:** None — judgment call (correctness of the project's own data pipeline). Evidence: `checks/bin_timing.py`, decision log 2026-11-08 item-31 Findings.
> - **Revisit if:** the rerun changes an H1 or H2 verdict.

## 6. The patch

See `scratch/data_py_patch/bin_end_labels.patch`. The full diff:

```diff
@@ -21,6 +21,13 @@
 BIN = 0.02  # seconds
+# Kinematics are sampled at each bin's END: a bin counts spikes over [start, end), so the
+# label at the end time is never earlier than any spike the decoder sees for that bin
+# (strict causality). Until 2026-11-08 labels were sampled at bin centers, which let each
+# bin use up to 10 ms of spikes after its labeled time (decision log, item 31). The label
+# time is part of the data-cache name and of every session dict, so the two regimes can
+# never be mixed.
+LABEL_TIME = "bin_end"
@@ -79,14 +86,15 @@
     edges = np.arange(t0, t1, bin_size)
     centers = edges[:-1] + bin_size / 2
+    label_times = edges[1:]          # bin ends: see LABEL_TIME
-    velocity = np.stack([np.interp(centers, vel_t[ok], vel[ok, k]) for k in range(2)],
+    velocity = np.stack([np.interp(label_times, vel_t[ok], vel[ok, k]) for k in range(2)],
-    position = np.stack([np.interp(centers, pos_t[okp], pos[okp, k]) for k in range(2)],
+    position = np.stack([np.interp(label_times, pos_t[okp], pos[okp, k]) for k in range(2)],
@@ -96,10 +104,11 @@
-        "velocity": velocity,            # [T, 2] cm/s
-        "position": position,            # [T, 2] cm, cursor position
+        "velocity": velocity,            # [T, 2] cm/s, sampled at bin ends (LABEL_TIME)
+        "position": position,            # [T, 2] cm, cursor position, at bin ends
-        "t": centers.astype(np.float64), # [T]   seconds, bin centers
+        "t": centers.astype(np.float64), # [T]   seconds, bin centers (trial membership)
+        "label_time": LABEL_TIME,        # when velocity/position are sampled within a bin
@@ -113,7 +122,8 @@
-    tag = f"{path.stem}_bin{int(bin_size * 1000)}ms"
+    # The label time is in the cache name, so a cache built under another regime never loads.
+    tag = f"{path.stem}_bin{int(bin_size * 1000)}ms_{LABEL_TIME}"
@@ -121,6 +131,7 @@
             s["session"], s["bin_size"] = path.stem, bin_size
+            s["label_time"] = LABEL_TIME
             return s
```
