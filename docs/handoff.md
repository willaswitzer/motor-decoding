# Handoff — 2026-11-09

## Status
- **Phase 1 and Experiments B, C, H8 and item 15 are done.** Verdicts: H1 supported (monkey M; replicates in 2 of 2 additional monkeys, C and T, pre-registered there); H2 not supported; H3 supported (confounded by movement-period firing rate); H6 supported (Part 2 only at equal rate); H7 supported with both qualifiers; H8 not supported. Ranking (both deep > both linear in every blocked-CV fold) holds on M, C and T.
- **Claims:** v14 is FROZEN (`docs/specs/phase1-claims-wording-v14.md`, sha256 59ac66f2bccb; decision log 2026-11-09, "Claims wording v14 frozen"), with the dropout 2·SE parenthetical kept as written. The ledger is regenerated from v14.
- **Experiment F spec:** `docs/specs/experiment-f-interpretability-v1.md` passed its checkpoint (Willa's choices recorded: rule 13 by retraining GRU and GRU+dropout on the 92 deduplicated units; monkey M only). Not yet frozen: waiting on the Sussillo & Barak 2013 PDF (Willa) for library row L15. Descriptive; no verdicts beyond H8.
- **Monkey M H1 trial CIs** (descriptive; `checks/h1_kept_fraction_trial_cis_m.json`, 28 test trials, all 4 differences reproduced): GRU −0.230 [−0.278, −0.186], Transformer −0.247 [−0.287, −0.211], GRU+dropout +0.202 [+0.147, +0.272], Transformer+dropout +0.173 [+0.103, +0.251].
- Limits that apply to everything: offline; sorted units; one session per monkey (~24 test trials on C and T, 28 on M's test block); cursor velocity (H7: hand velocity, monkey Han).

## Pending work, in order
1. **Freeze Experiment F** once Willa supplies the Sussillo & Barak 2013 PDF: read it, fill L15 with a verbatim quote, cite the spec in the decision log. Then train the 10 deduplicated GRUs (cache test, then full suite, rule 12) and run F.
   - F1: linear probes on the GRU hidden state (target, position, speed, trial phase), fit on training trials and scored on test trials; trained GRU, GRU+dropout and an untrained GRU, seeds 1–5, same spikes. "Learned" only if it clearly exceeds the untrained control (> 2·SE paired by seed AND the trial CI excludes 0).
   - F2: fixed points (Sussillo & Barak 2013) of the trained GRU under mean input; the same on the untrained GRU; a known-answer gate first.
   - F3: sparse autoencoder on the transformer's activations, time-boxed to ~2 h; "nothing interpretable at this size" is an acceptable outcome.
   - Rule 13 line on the headline numbers.
2. **Figures 1–4** (revised drafts, awaiting Willa's review; example trial from `results/example_trial.csv`, rule fixed in `experiments/example_trial.py`): `figures/fig1_decoders.png`, `fig2_dynamics.png`, `fig3_area2.png`, `fig4_channel_loss.png`, from `experiments/paper_figures.py` (shared style `experiments/figure_style.py`), drawn only from committed results.
4. **Experiment E (plan later):** primary on monkey M, as H4/H5 are worded; monkey C's 53 CO sessions (2013-10 to 2016-10) as the replication afterwards.
5. At the phase 2→3 boundary: the scheduled fresh-context /ml-engineer audit, with readability batch B (`docs/backlog-status.md`).
6. Backlog not started: item 35 (provenance table), item 37 (decoder gain), the timing/shape split (post hoc), the GRU fold-1 validation carry-over note for the CV write-up, the rest of Experiment B.

## Open decisions (Willa)
- Figures 1–4: review the revised drafts.
- C/T task template per fold is not computed (Figure 1c–d says so); compute it only if wanted.
