# Lab notebook — motor-decoding

One entry per session. Format: research-standards §5.

## 2026-11-07 — Project organization, structured channel loss rerun, raw-bin sensitivity check
<!-- In progress; Did/Why/Learned are filled at session end. -->
- **Did:** (session in progress)
- **Why:** (session in progress)
- **Learned:** (session in progress)
- **Next:**
  - Report H3 from the structured-loss rerun's anywhere-random control. The old-script run already showed it: every M1 bank is worse than random loss of the same size, every PMd bank is better or tied, and whole-array M1 loss costs 0.19–0.42 R² more than random. Those rows came from an uncommitted script and were set aside in `scratch/`. The rerun reproduces them under commit ed103a5. H2 waits for the same-array control.
  - Next phase: B (dynamics + delay-period target decoding). Add H6 to README, dated, before any B run.
  - Open: `docs/plan.md` asks for joint position/velocity/acceleration decoding (6 outputs) in A. It also asks for two more fixes in D: retraining on surviving units, and latent-model imputation. Neither is built yet.
  - Open: bring `experiments/channel_loss_structured.py` (v2, from zip) and the rest of `decoders/rnn.py` up to research-code-standards after H2 is reported.
  - Open: README fixed-choices still says raw bins for deep decoders; dated rule-3 note pending (step 6).
  - Open: no `requirements.txt`; README's install line lists only dandi and pynwb (missing torch, numpy, matplotlib, pytest).
