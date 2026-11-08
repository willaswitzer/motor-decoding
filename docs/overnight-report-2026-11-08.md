# Overnight report — 2026-11-08: cache piece 3 (migration, wiring, verification)

**Outcome: piece 3 is verified. Every check passed.** I fixed nothing, retried nothing and deleted nothing. I started nothing beyond piece 3.

## 1. Migration: per-model checks

Script: `checks/migrate_model_cache.py`. Summary: `checks/model_cache_migration.json`. Run with torch 2.15.0, numpy 2.5.4, 4 threads.

Each of the 24 old files went through four checks:

- **(a) Key.** The model's own stored settings give the same cache key that `get_model` requests.
- **(b) Seed.** The model's seed attribute equals the seed in the file name.
- **(c) Weights.** The model was saved under its hashed name and reloaded through `load_model` with `get_model`'s exact request. Every weight tensor is identical.
- **(d) Predictions.** Predictions on the full day-0 session (67,631 bins) are identical (`np.array_equal`).

Source fingerprints: `fe7d033893c8` = 581bf36's `decoders/` (seeds 0–4); `b1e64b7bb117` = current `decoders/`, unchanged since 9b07da5 and therefore equal to 6a986b6's (seed 5).

| model | seeds | trained source | same key | weights | predictions |
|---|---|---|---|---|---|
| GRU | 0–4 | fe7d033893c8 | yes ×5 | 6/6 ×5 | identical ×5 |
| GRU | 5 | b1e64b7bb117 | yes | 6/6 | identical |
| GRU+dropout | 0–4 | fe7d033893c8 | yes ×5 | 6/6 ×5 | identical ×5 |
| GRU+dropout | 5 | b1e64b7bb117 | yes | 6/6 | identical |
| Transformer | 0–4 | fe7d033893c8 | yes ×5 | 31/31 ×5 | identical ×5 |
| Transformer | 5 | b1e64b7bb117 | yes | 31/31 | identical |
| Transformer+dropout | 0–4 | fe7d033893c8 | yes ×5 | 31/31 ×5 | identical ×5 |
| Transformer+dropout | 5 | b1e64b7bb117 | yes | 31/31 | identical |

Result: 24 of 24 pass. `models/ses-CO-20140203/` now holds 24 hashed `.pt` files plus 24 `.json` sidecars. **The 24 old files are in `scratch/models_old/`, not deleted**, as instructed. They are waiting for your approval.

## 2. Verification reruns from the migrated cache

Both reruns ran under `caffeinate -i` through `checks/verify_run.py`. That wrapper is not committed (see section 6). It imports each experiment, re-points its rows, draws CSV, verdict CSV and figure to `scratch/verify/`, then calls the normal `start_run` (clean tree required) and `run`. The comparison output is in `scratch/verify/comparison.txt`.

- **Cache misses: 0 in both runs.** No `trained` line appears in either log, so every deep model loaded from the migrated cache. That includes the 20 seed 0–4 models, which loaded through the ledger override.
- **`results.csv`, `results/` and `figures/` were not touched.** Their checksums before and after match.
- **Rows carry `3e9ba05`, without `-dirty`.**

| run | committed rows (commit) | verify rows | compared on | mismatches | missing | extra |
|---|---|---|---|---|---|---|
| channel_loss_random | 264 (5e23796) | 264 | 14 columns (all but timestamp, commit) | 0 | 0 | 0 |
| channel_loss_structured | 968 (6a986b6) | 968 | 14 columns | 0 | 0 | 0 |

The full output files also match the committed versions:

- `channel_loss_random_draws.csv`, `channel_loss_random_h1.csv`, `channel_loss_structured_draws.csv` and `channel_loss_structured_h2.csv` are byte-identical to `results/`.
- `channel_loss_random.png` and `channel_loss_structured.png` are byte-identical to `figures/`.
- The verdict lines are unchanged: H1 supported (all three parts) and H2 not supported (0/6 decoders).

## 3. Ledger entry (`docs/source-overrides.json`)

```json
{
  "from_source": "fe7d033893c8",
  "to_source": "b1e64b7bb117",
  "from_code": "581bf36 decoders/",
  "to_code": "decoders/ since 9b07da5 (unchanged at 6a986b6)",
  "reason": "Refactors proven bit-identical: silence_units (bcf3492) and chunk_starts/chunk_loss (9b07da5); same-seed fits give bit-identical weights to the original code.",
  "evidence": [
    "decision log 2026-11-07: silence_units refactor bit-identical (bcf3492)",
    "decision log 2026-11-07: chunk_starts/chunk_loss refactor bit-identical (9b07da5)",
    "decision log 2026-11-08: 581bf36's code reproduces the cached seed-1 models (2c6b216)"
  ],
  "applies_to": "the 20 deep models of seeds 0-4 in models/ses-CO-20140203, migrated 2026-11-08"
}
```

The plan said to log this override in the decision log as well. I did not write that entry tonight, because your instructions allow committing only the migration code, the wiring code and the ledger. Here is the draft for you to approve:

> ## 2026-11-08 — Cache migration and source override for the 20 seed 0–4 models
> - **Decision:** The model cache is keyed by full configuration (experiments/model_cache.py). All 24 cached deep models are migrated to hashed names. Seeds 0–4 are recorded as trained under 581bf36's decoders (fe7d033893c8). Seed 5 is recorded under the current decoders (b1e64b7bb117). One ledger override, fe7d033893c8 → b1e64b7bb117, lets the 20 older models load under the current code.
> - **Alternatives:** Retraining all 20 under the current code is rejected, because the refactors are proven bit-identical and retraining would only cost time. Recording the 20 under the current source with no override is rejected, because it misstates the code that trained them.
> - **Rationale:** The silence_units and chunk_starts/chunk_loss refactors give bit-identical same-seed fits. 581bf36's code reproduces the cached seed-1 models bit for bit; seeds 0, 2–4 are inferred from the same code and deterministic path. Every migrated model keeps its weights and its day-0 predictions exactly. Both experiment reruns reproduce their committed rows exactly from the migrated cache (264/264 and 968/968, 0 mismatches).
> - **Reference:** checks/migrate_model_cache.py; checks/model_cache_migration.json; docs/source-overrides.json; commit 3e9ba05.
> - **Revisit if:** decoders/ changes again (the new source would need its own override or a retrain).

## 4. Commits

Commits from the cache work:

- `03a1daa`: piece 1, clean-tree guard
- `4c0d5f5`: piece 2, configuration-keyed cache with training-data identity
- `a8f300a`: piece 1b, quick runs go to scratch/quick/, with the "QUICK RUN: NOT A RESULT" prefix
- `3e9ba05`: **piece 3, made tonight**. It contains the get_model wiring (`channel_loss_random.py`, `channel_loss_structured.py`), the migration script and summary (`checks/`), and the ledger (`docs/source-overrides.json`). The full test suite (41 tests) passed before this commit.

No other commit was made tonight. No decision rule, hypothesis text, README, plan or results file was changed.

## 5. Things you should know (nothing failed)

1. **The migration summary is in `checks/`, not `results/`.** The script first wrote it to `results/model_cache_migration.json`. I moved it to `checks/model_cache_migration.json` and changed the script's path to match before committing, so that `results/` stayed unchanged under your rule 5.
2. **The verification wrapper `checks/verify_run.py` is not committed.** That follows your "commit only the migration/wiring code and the ledger" instruction. If you want the verification to be rerunnable from the repo, it could go in `checks/`.
3. **This report is not committed.** Your rule 5 limited commits to the code and the ledger, so the working tree is dirty with this one file.
4. **Other files left in place:**
   - The 581bf36 worktree is still at `scratch/worktree_581bf36`, with a `data` symlink. It can be removed with `git worktree remove scratch/worktree_581bf36` once you no longer need it.
   - `scratch/verify/` holds the verification outputs and logs.
5. **One earlier error of mine, reported at the time:** I predicted 1,056 structured rows. The correct count is 968, because there are 22 decoder–seed combinations, not 24.

## 6. Waiting on you

- Approval to delete `scratch/models_old/`, the 24 old-name files.
- Whether to write the decision-log entry above, and whether to commit this report and `checks/verify_run.py` (as `checks/verify_run.py`).
- Then piece 4: tests for the guard, quick routing and cache wiring. After that come the raw-bin check and the decision-log backfill.
