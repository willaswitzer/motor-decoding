# Item 10: MLP control (nonlinearity vs recurrence) — v1

Fixed 2026-11-11 with Willa's design and reading (her message of 2026-11-11), before any MLP was trained; frozen once cited (decision log, "MLP control: spec frozen"). Willa pre-approved freezing for this queue. Slug: `mlp_control`. Descriptive comparison with a reading fixed in advance; no pre-registered hypothesis.

**Question.** The GRU beats Wiener by about 0.2 R² on monkey M (Experiment A). Is that mostly nonlinearity, or mostly recurrence (memory beyond Wiener's 40-bin window)? A feedforward network given exactly Wiener's input separates the two.

**Data:**
- Monkey M, day 0, the Experiment A split, the 100 filtered units (rule 13: 92), causal 50 ms smoothing.
- Scored like Experiment A: full-session prediction, the 28-trial test block, all test bins.

**Input:** exactly Wiener's.
- The causal lag stack of 40 bins × N units (`decoders.linear.lagged`, zero-padded before the session start).
- Each lagged column is z-scored with its training-row mean and SD, as `WienerDecoder` does.

**Network** (`experiments/mlp_control.py`, `MLPDecoder`; `decoders/` is not touched):
- 2 hidden layers of width h, ReLU, dropout 0.2 after each, then a linear 2-output layer.
- The target is z-scored velocity; the loss is MSE on training rows.
- AdamW (lr 1e-3, weight decay 1e-4), batches of 256 random training rows, an epoch being one pass over the training rows.
- Early stopping on validation R² (patience 8, max 100 epochs); the best epoch is kept.
- These settings mirror the GRU's training (Experiment A) where they apply. They are fixed, not tuned.

**Width selection (frozen rules 9 and 10):**
- h ∈ {64, 128, 256, 512}, trained with seed 0 (never reported), on validation R².
- If the best width is at a grid edge: double (or halve) while validation R² gains ≥ 0.01 (as item 15's size selection).
- The selected width is used for every reported model, including rule 13.

**Models:**
- Seeds 1–5 at the selected width, on all units and on the 92 units without duplicates.
- With the 4–6 selection models, 14–16 new models.
- **Comparators** (cached or deterministic):
  - Experiment A's GRU, seeds 1–5;
  - Wiener (Experiment A settings);
  - rule 13: Experiment F's deduplicated GRU and Wiener on the 92 units.

**Measures:**
- R² on the test block (seed mean for MLP and GRU) with a 95% trial-bootstrap CI: 2,000 resamples of the 28 trials, `bootstrap.interval`.
- Paired differences on the same resampled trials (`bootstrap.paired_difference`): MLP − Wiener and MLP − GRU.
- Share of the GRU's advantage recovered: (MLP − Wiener) / (GRU − Wiener), with its trial-bootstrap CI (ratio per resample).
- Also reported:
  - R² on bins with true speed > 10 cm/s;
  - the MLP's parameter count and multiply-adds per step (as item 18), next to the GRU's.

**Reading (fixed now; Willa).** "≈" means the paired difference's 95% trial CI includes 0.

| Outcome | Reading |
|---|---|
| MLP ≈ GRU and MLP clearly above Wiener | the GRU's advantage is **mostly nonlinearity** |
| MLP ≈ Wiener and MLP clearly below GRU | the GRU's advantage is **mostly recurrence** |
| MLP clearly between both | **both contribute**; the share recovered is reported |
| MLP ≈ both | **unresolved** (intervals too wide) |
| MLP clearly above GRU, or clearly below Wiener | stated as found, outside the four readings |

- The all-unit reading decides. Rule 13 gives the same reading on the 92 units, reported next to it.

**Gates:**
- **Known-answer tests** (`tests/test_mlp_control.py`):
  - the MLP's batch lag stack equals `lagged` exactly;
  - the standardization uses training rows only (mutant: all rows);
  - on synthetic data from a known linear map, the MLP reaches validation R² > 0.9;
  - the reading function returns the right reading for each of its cases.
- **Before training:** the script's request list equals the cache gate's independent rebuild, for the selection models (`tests/test_mlp_control_cache.py`).
- **After training:** the rule-12 full suite (logged), then, before any number is read:
  - the MLP cache gate (both ways, sizes from the committed selection file);
  - `tests/test_cache_wiring.py`, taught the new unit set;
  - `tests/test_model_cache.py`.
- **Reproduction:**
  - the GRU and Wiener test-block R² must reproduce `results.csv` "baselines" rows (4 decimals);
  - the rule-13 comparators must reproduce the retrain run's rule-13 clean R² within 2e-4 (warm start there).

**Runtime (estimate):** each MLP trains in about 1–3 min on CPU (about 47k training rows × 4,000 inputs); about 16 models, so about 30–45 min, plus the suite.

**Outputs** (from `experiments/mlp_control.py`):
- `results/mlp_control_selection.json`: written by the training run.
- `results/mlp_control.csv`
- `figures/mlp_control.png`

**Known limits, stated in advance:**
- One session (monkey M), 28 test trials.
- The MLP sees 40 bins (800 ms) of history, Wiener's selected window, while the GRU's memory is unbounded. "Recurrence" here means memory beyond 800 ms together with the recurrent parameterization; the two are not separated.
- The MLP's capacity and regularization are not tuned beyond width.
- A worse MLP could reflect optimization, not architecture.
- Seed 0 is used only for width selection.
