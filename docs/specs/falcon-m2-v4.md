# FALCON M2: drift arms on the benchmark (P-F1) — v4 (FROZEN 2026-11-13): phase tags with shared layers

**v4 (2026-11-13, Willa; amends `docs/specs/falcon-m2-v3.md`, frozen, sha256 15237b73b670, which stays unchanged; every v1–v3 rule not changed here applies).**
- **Frozen before:** any arm image built under v4, any v4 minival submission, and any test-phase submission. No test-phase submission exists.
- **Packaging only.** Nothing here changes a model, an export, a selection, a prediction, P-F1 or its verdict rule, or arm (d)'s ladder.
- **Replaces** the withdrawn auto-phase design (decision log 2026-11-13, "one image per arm for both phases"). That design read the phase from the mounted data. Minival submissions 589690, 589691, 589692 and 589699 showed the minival environment mounts both `m2/eval/` and `m2/minival/`, so the phase cannot be read that way. All four failed without a score and are reported as failed attempts.

## Images: one build per arm, two phase tags
- **One build per arm** from `falcon/Dockerfile.m2`, a multi-stage file:
  - stage `arm` holds every file: code, exports and manifest. It sets no `PHASE`, and its command fails at start if `PHASE` is unset, so the untagged build cannot run either phase.
  - stages `minival` and `test` are each `FROM arm` plus one `ENV PHASE=minival` or `ENV PHASE=test`. They add no file layer.
- The three targets are built back to back from one build context with the same builder, tagged `falcon-m2-<arm>:<commit>`, `…-minival` and `…-test`.
- `falcon/run_m2.py` takes `--phase minival|test` only (`auto` is removed). It still prints the data listing (names only) to its log.

## The check (`falcon/check_phase_tags.py`), before any push
- It reads `docker image inspect` for the `arm`, `minival` and `test` tags of one arm and **fails unless the only difference is PHASE**:
  - **Layers:** the three `RootFS.Layers` lists are identical, with the same nonzero count.
  - **Environment:** the minival tag's environment is the `arm` tag's plus `PHASE=minival`, and the test tag's is the `arm` tag's plus `PHASE=test`. No other variable is added, removed or changed.
  - **Every other config field** (command, entrypoint, working directory, labels, user, ports, volumes, shell, stop signal, health check) and the OS and architecture (`linux/amd64`) are equal across the three.
- It prints the number of layers and config fields it compared and fails if either is zero.
- **Recorded per arm** (`results/falcon_m2_phase_tags.json` and the decision log):
  - both image IDs (config digests) and the shared layer-digest list;
  - the minival tag's pushed registry digest from the EvalAI push log.
- **At test time:** the check is rerun on the same local tags, the test tag's image ID must equal the recorded one, and its pushed digest is recorded. The minival-verified image and the test image then run the same files, differing only in `PHASE`.

## Minival (amends v2 and v3)
- Each arm's **minival tag** is pushed to minival once, for the remote = local check: the remote Held In R² must equal the native local score (`results/falcon_m2_minival.json` for (a)–(c), `results/falcon_m2_arm_d.json` for (d)) to 3 decimals. Each submission's visibility is read back and set private if needed.
- **Every attempt is reported.** A packaging-only failure may be resubmitted (v2), within EvalAI's limits (10 per day on minival).
- Minival is held-in data and is never used for choosing.

## Unchanged
- One test submission per arm, in the order (a), (b), (c), then (d). Each is made only on Willa's go, after that arm's minival check passes.
- The resubmit-once rule for test submissions that fail before scoring. Every rule and number of P-F1.
