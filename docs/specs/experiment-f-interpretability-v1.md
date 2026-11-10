# Experiment F: what the decoders learned — v1

DRAFT for Willa's checkpoint (2026-11-09; not cited, so not frozen). Descriptive: no verdicts beyond H8, which is already decided (`docs/specs/h8-gru-latents-v1.md`; not supported). No new hypothesis is added to the README, because nothing here is a pre-registered test. Fixed before any F result exists. Plan: `docs/plan.md:78`. Slug: `interpretability`.

**Data and models (monkey M, day 0, bin-end labels, the Experiment A split: 127 training, 27 validation, 28 test trials, in time order):**
- **Trained GRU:** Experiment A's cached GRU (hidden 256, seeds 1–5; seed 0 never reported, frozen rule 9).
- **GRU+dropout:** the cached channel-dropout GRU from `experiments/channel_loss_random.py` (hidden 256, per-chunk unit dropout ~U(0, 0.5), seeds 1–5).
- **Untrained GRU:** H8's control, unchanged: same architecture and input z-scoring, random initialization with torch seeds 1–5, no training, driven by the same spikes.
- **Transformer (sparse autoencoder only):** Experiment A's cached transformer (d_model 64, 2 layers, window 50 bins).
- Hidden states are read exactly as H8 reads them: the GRU run statefully over the whole session on its causal-smoothed inputs, as `predict` does. No model is trained except the probes, the sparse autoencoders, and the rule-13 models below.

## F1: linear probes on the GRU hidden state
- **Variables (per 20 ms bin):** target (8 classes; scored on bins from target onset to trial end, since earlier bins carry no target information); cursor position (x, y); cursor speed (|velocity|); trial phase (4 classes: before target onset; delay, target onset to go cue; reaction, go cue to movement onset; movement, movement onset to trial end. Movement onset as `template_baseline.movement_onset_bin`, the definition B1/B2 use).
- **Probes:** ridge regression for position and speed; multinomial logistic regression (L2) for target and phase. Fit on each model's own states on the training trials. The one regularization strength per probe is chosen on the validation trials, from a fixed grid (10⁻³ to 10⁴, factors of 10), per model and seed. Scored once on the 28 test trials.
- **Metrics:** R² (position: the mean over x and y; speed); balanced accuracy (target: chance 0.125; phase: chance 0.25).
- **Comparisons:** trained − untrained and GRU+dropout − untrained (paired by seed); GRU+dropout − GRU (paired by seed: "what robustness training changes"). Reference, descriptive: the same probe on the GRU's own input (the 100 causal-smoothed units), to show what a linear read of the inputs already gives.
- **"Learned" (fixed now):** a probe result counts as learned only if it clearly exceeds the untrained control: the paired difference (trained − untrained, mean over seeds 1–5) exceeds 2·SE (SE = SD of the 5 paired differences / √5), AND its 95% trial-bootstrap CI (2,000 resamples of the 28 test trials, seed-mean difference; `experiments/bootstrap.py`) excludes 0. Otherwise it is reported as "not distinguishable from an untrained GRU", with the numbers. The same test is applied to GRU+dropout. GRU+dropout − GRU is reported with its CI and no label.
- **Known leak, stated in advance:** the GRUs were trained on the training trials, so their states there are in-sample. The probe itself is scored on held-out test trials.

## F2: fixed points (Sussillo & Barak 2013)
- **Input:** the mean input. The GRU's inputs are z-scored with training-bin means, so the mean training input is the zero vector in z-space. Fixed points are of the autonomous map h → F(h, ū), ū = 0.
- **Search:** minimize q(h) = ½‖F(h, ū) − h‖² (one GRU step) from 1,000 initial states sampled from the training-trial trajectories (plus Gaussian noise, SD 0.01× the state SD per unit), with L-BFGS in float64 until q < 10⁻¹⁰ or 2,000 iterations. Fixed point: q < 10⁻⁸. Slow point: 10⁻⁸ ≤ q < 10⁻⁴. Candidates closer than 10⁻³ (relative to the trajectory scale) are merged.
- **Reported per model and seed (trained GRU and untrained GRU; GRU+dropout as a descriptive addition):** the number of fixed and slow points; for each, the eigenvalues of the Jacobian ∂F/∂h; stability (all |λ| < 1); the number of slow modes (|λ| > 0.95); complex pairs among the slow modes and their rotation frequency, angle(λ) / (2π · 0.02 s); the decoded velocity at each fixed point (the trained readout); and the share of trajectory variance (test trials) lying in the span of the slow eigenvectors at the fixed point nearest the trajectory mean. Descriptive: the slow-mode frequencies are set next to the GRU's jPCA frequency (1.2–1.3 Hz; H8's rotational clause) and the untrained GRU's (1.0–1.1 Hz).
- **Gate (known answer, before day-0 use):** the finder recovers the fixed points and eigenvalues of a 2-unit linear system and a 3-bit flip-flop GRU trained for the test; it must recover every planted fixed point with eigenvalues within 10⁻⁴.

## F3: sparse autoencoder on the transformer (time-boxed, ~2 h)
- **Activations:** the 64-d final-token output of the transformer's encoder after its LayerNorm (the vector the readout sees), per bin. Seed 1 is primary; seeds 2–5 only if the time box allows.
- **SAE:** one hidden layer, 8× expansion (512 features), ReLU, L1 penalty on feature activations, decoder columns constrained to unit norm, trained on training-trial bins, L1 coefficient chosen on validation bins from a fixed grid of 5 values (the largest giving ≥ 90% variance explained).
- **Reported:** variance explained, mean L0 (active features per bin), dead features (never active on training bins), and the transformer's test R² when its activations are replaced by the SAE reconstruction (on test bins).
- **"Interpretable" (fixed now):** a live feature is interpretable if, on test bins, one task variable explains ≥ 50% of its activation variance (η² for target or phase; R² of a linear fit for speed or for velocity direction as cos/sin). The count of interpretable features is set next to the count from the same SAE recipe on an untrained transformer's activations (seed 1), as a reference. "Nothing interpretable at this size" is an acceptable outcome. If the time box runs out, that is reported with whatever was finished.

## Rule 13 (without duplicates)
Headline numbers (F1's probe results and F2's fixed-point counts and slow-mode frequencies) get a without-duplicates line: the same analysis on the 92 units without the 8 duplicate PMd units (`checks/unit_synchrony.json`). This needs new models. Proposed: GRU and GRU+dropout retrained at Experiment A settings on the 92 units (seeds 1–5; 10 models, cached with a set spec marked "deduplicated"), and the untrained control on 92 units. Then the cache test, and the full suite (rule 12), before any of their numbers are read. F3 has no rule-13 line (time-boxed, no headline number).

## Outputs
`results/interpretability_probes.csv`, `results/interpretability_fixed_points.csv`, `results/interpretability_sae.csv`, and one figure (`figures/interpretability.png`), each regenerated by `experiments/interpretability.py`.

## Known limits, stated in advance
One session, one monkey; offline; linear probes show linearly decodable information, not use by the model; fixed points of the autonomous map under mean input describe the dynamics near that input only, and the GRU is input-driven during reaches; the SAE is small and time-boxed.

## Open choices for the checkpoint
1. Rule 13: retrain the 10 models on 92 units (above), or keep the trained GRUs and drop only the duplicate inputs (cheaper, but the GRU would then see inputs it was not trained on).
2. Whether to also run F1 on monkeys C and T (cached models exist; descriptive).
3. Library: Sussillo & Barak 2013 could not be read (publisher 403, no open copy found; `docs/library.md` L15). F2's method follows the paper as commonly cited, but the row must be read and verified before freezing: a PDF is needed.
