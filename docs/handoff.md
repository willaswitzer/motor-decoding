# Handoff — 2026-11-09

## Status
- **Phase 1 and Experiments B, C, H8 and item 15 are done.** Verdicts: H1 supported (monkey M; replicates in 2 of 2 additional monkeys, C and T, pre-registered there); H2 not supported; H3 supported (confounded by movement-period firing rate); H6 supported (Part 2 only at equal rate); H7 supported with both qualifiers; H8 not supported. Ranking (both deep > both linear in every blocked-CV fold) holds on M, C and T.
- **Item 15 trial CIs (descriptive)** are committed: `checks/replication_kept_fraction_cis.json` (all 16 point differences reproduced `results/replication.csv`), coverage gate at 24 trials 0.936 (`checks/bootstrap_coverage_24.json`). C's narrow plain-fragility passes are resolved at the trial level (GRU [−0.25, −0.07], transformer [−0.23, −0.13]; without duplicates [−0.27, −0.06], [−0.35, −0.13]). The one dropout CI that includes 0: T transformer+dropout without duplicates, +0.011 [−0.015, +0.060].
- **Claims:** v13 is the latest FROZEN version. v14 (`docs/specs/phase1-claims-wording-v14.md`) is a DRAFT for Willa's review, not cited. The claims ledger is generated from v14 and its header says so.
- Limits that apply to everything: offline; sorted units; one session per monkey (~24 test trials on C and T, 28 on M's test block); cursor velocity (H7: hand velocity, monkey Han).

## Pending work, in order
1. **Review and freeze v14** (Willa). Freezing = a decision-log entry citing it with its sha256; then regenerate the ledger (`checks/build_claims_ledger.py`) so its header drops the DRAFT note.
2. **Experiment F** (`docs/plan.md:78`): probes on the GRU hidden state (target, position, speed, trial phase), GRU fixed points, a sparse autoencoder on the transformer, probes before vs after channel-dropout training. H8 (the CCA part of F) is done. A spec is needed first (see open decisions).
3. At the phase 2→3 boundary: the scheduled fresh-context /ml-engineer audit, together with readability batch B (`docs/backlog-status.md`).
4. Backlog not started: item 35 (provenance table), item 37 (decoder gain), the timing/shape split (post hoc), the GRU fold-1 validation carry-over note for the CV write-up, the rest of Experiment B.

## Open decisions (Willa)
- **v14 wording on dropout.** "Dropout keeps more than Kalman" is true at the trial-CI level for every variant except T transformer+dropout without duplicates. Against the rule's own 2·SE, transformer+dropout's margin is below 2·SE three times (C without duplicates +0.102 vs 0.111; T +0.106 vs 0.120; T without duplicates +0.011 vs 0.117). v14 states both; keep, trim, or reword.
- **Experiment F scope.** Is F descriptive only, or does it get a pre-registered hypothesis (README must list it, dated, before it runs)? Which models (monkey M's Experiment A seeds 1–5; also C and T?), which held-out data the probes are scored on, and whether the sparse autoencoder stays in scope (`docs/plan.md:95` lists it as droppable).
- **Experiment E dataset.** Monkey C's 53 CO sessions (2013-10 to 2016-10) are a candidate alongside monkey M's 22; the SSD constraint (manifest) applies to anything not yet on disk.
