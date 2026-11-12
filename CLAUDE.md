# motor-decoding — working rules for Claude

Read first, every session: `docs/handoff.md` (current state), `docs/research-manifest.md` (frozen rules 1–13), and the latest entry in `docs/lab-notebook.md`. Decisions go in `docs/decision-log.md` (append only; `checks/decision_log_format.py` lints it).

## Standing rules (Willa, 2026-11-09)

**Wait for Willa's OK before:**
- freezing a spec (including a claims version), or changing a frozen spec;
- changing a recorded verdict;
- modifying `data.py` (also frozen rule 11) or any decoder code that cached models depend on;
- deleting anything (files, cached models, results rows, branches).

**May proceed without a checkpoint:** descriptive or post hoc work, checks, and docs. Label it as descriptive or post hoc wherever it is reported; it never re-decides a verdict.

**Reports** lead with the verdicts and the limits, then the details.

**Rule 13:** every headline result gets a without-duplicates line next to it (the same analysis with the duplicate units dropped; manifest rule 13).

**Cache and tests:**
- Run the cache test before reading any new model's numbers (`tests/test_model_cache.py`, `tests/test_cache_wiring.py`, and the experiment's own gate where one exists, e.g. `tests/test_replication_cache.py`).
- Run the full suite (`.venv/bin/python -m pytest -q`) after any run that adds models to the cache (manifest rule 12).

**During a run:** no repo writes. Results must come from committed code on a clean tree, so commit the script first, then run, then commit the outputs.
- "Run" includes training, scoring, checks and full-suite runs. Drafts and docs (reports, specs, claims drafts, the notebook, the handoff) are repo writes too: stage them outside the repo (the session scratchpad) until the run ends and its outputs are committed, then copy them in (Willa, 2026-11-10, after the v16 draft was edited during item 12's post-scoring suite).

**Suite logs:** every full-suite run writes `scratch/suite-logs/suite-<timestamp>.log` automatically (repo-root `conftest.py` → `checks/suite_log.py`: HEAD, dirty paths, counts, and every failing test's name and report). Every notebook or report line about a suite run cites its log file and names any failing tests (Willa, 2026-11-10).

**Verification steps count what they checked (Willa, 2026-11-12):** every verification step (checksums, hash checks, file-count checks, test selections) asserts the number of items it checked and fails if that number is zero or differs from the expected count, stated in advance. Never let a pipe or `|| true` hide its exit code. For sha256 manifests use `checks/verify_checksums.py MANIFEST ROOT --expected N` (tested in `tests/test_verify_checksums.py`). For test selections, check the collected count (e.g. `-k` or a file list that collects 0 tests is a failure, not a pass).

**Before every commit:** check `git status` and that HEAD matches the last commit you saw. If HEAD moved, stop and tell Willa: another session may be writing to the repo.

**Pre-commit hook:** `.githooks/pre-commit` runs the decision-log lint on the staged log, the claims-ledger and lint tests, and a compile check of staged `.py` files, and blocks the commit on any failure (install per clone: `git config core.hooksPath .githooks`). Never bypass it with `--no-verify`.
