# Experiment B, rest: population dynamics, latent model and target-decoding time course — v1

DRAFT, not yet cited: frozen only once a decision-log entry cites it with its SHA-256, after Willa confirms the choices marked †. Fixed before any Experiment B analysis below is run. H6 (the delay-period target hypothesis) is already decided (`docs/specs/h6-delay-target-v2.md`); nothing here re-decides it.

**What this is:** the remaining Experiment B items in `docs/plan.md` ("variance explained by PCA dimension; jPCA on trial-averaged, condition-aligned rates around movement onset; one latent-dynamics model fit to single trials, with velocity decoded from the latent factors; plot [target-decoding] accuracy against time from target onset"). None has a pre-registered hypothesis: all are **descriptive**, with no verdicts. Their outputs feed Experiment F (H8: the GRU's hidden state vs these latent factors), which gets its own spec.

**Common to all:** day 0; bin-end labels; the decoded/plotted kinematic is the recorded cursor (claims v11); the 100 units passing the Experiment A 0.5 Hz training-bin filter (34 M1, 66 PMd); rewarded trials; 20 ms bins. Conditions = the 8 targets. Movement onset = `template_baseline.movement_onset_bin` (first bin after the go bin above 15% of the trial's peak speed after the go cue). **Rule 13:** every headline number below is reported with a without-duplicates line (one unit dropped per flagged pair, `checks/unit_synchrony.json`).

## B1 — PCA variance by dimension
- Input: trial-averaged rates per condition (causal 50 ms half-Gaussian smoothing, as every decoder), aligned to movement onset, window † −500 ms to +500 ms, soft-normalized per unit (rate / (range + 5 Hz), Churchland et al. 2012), cross-condition mean subtracted.
- † Trials: Experiment A training trials only (keeps the test block untouched for B3), or all trials.
- Output: cumulative variance explained vs dimension, for M1, PMd and all units; dimensions needed for 50/80/90%.

## B2 — jPCA (rotational structure)
- Input: as B1, window † −50 ms to +150 ms around movement onset (Churchland et al. 2012's window relative to onset), projected onto the top 6 PCs.
- Fit: dX/dt ≈ M X by least squares, (i) unconstrained M, (ii) skew-symmetric M_skew; jPC plane = the eigenvector pair of M_skew with the largest imaginary eigenvalues.
- Output: R²(M_skew) / R²(M) (the share of the dynamics that is rotational), the rotation frequency of the top jPC plane, the jPC-plane trajectories coloured by target; M1 and PMd separately and together.
- Null († choice): (a) tensor-maximum-entropy surrogates (Elsayed & Cunningham 2017; the standard control: surrogate data with the same per-time, per-unit and per-condition covariance), 100 surrogates, report the percentile of the real R² ratio; (b) a cheaper condition-shuffle null (which preserves less structure); (c) no null, descriptive only. Recommended: (a).

## B3 — latent-dynamics model on single trials, velocity from the factors
- † Model: (a) LFADS via `lfads-torch` (adds Lightning and its dependencies to the lockfile; CPU or Apple MPS); (b) a small sequential VAE written here (bidirectional GRU encoder → initial condition, GRU generator, linear factors, Poisson rates; LFADS's core without its controller), trained on CPU/MPS. Recommended: (b), with the LFADS-specific pieces it omits stated (controller / inferred inputs, coordinated dropout).
- Data: Experiment A split (70/15/15 by trial, in time order); segments † = each trial from target onset −200 ms to the trial end (variable length), raw 20 ms counts; trained on training trials, early-stopped on validation reconstruction (Poisson log-likelihood), fixed settings († latent factors 20, generator 128 units, initial-condition dimension 64) not searched beyond a validation check that the model beats a smoothed-rate baseline in held-out log-likelihood.
- Inference is non-causal (the encoder sees the whole trial), so B3 is a **description of latent structure, not a causal decoder**; it is not compared with Experiment A's decoders as one.
- Velocity from the factors: ridge regression (alpha chosen on validation) from the factors to cursor velocity, test R² on the test block (all bins and > 10 cm/s), next to ridge on the smoothed rates of the same bins (same non-causal footing: current-bin smoothed rates, centred kernel) as the reference.
- Seeds: 1–5 (seed 0 for the validation check only, frozen rule 9).

## B4 — target-decoding accuracy against time from target onset
- Windows: 100 ms, stepped every 50 ms, from target onset −200 ms to target onset + 1,000 ms († and a second alignment: go cue −600 ms to go +300 ms), mean raw rate per unit in each window.
- Decoder: multinomial logistic regression exactly as H6 (C on each fold's validation trials, frozen rule 10 with the classifier caveat), item 9's blocked-CV folds pooled over all trials; a window is scored only on trials whose delay covers it (trials with the go cue inside the window are dropped for that window under the target-onset alignment, so post-go movement cannot leak in), with the count shown.
- Unit sets: all units; M1 (34) vs PMd as recorded (10 unmatched 34-unit draws) and at equal firing rate (item 13's thinned pairs, rates matched within each window per the window-matched variant).
- Output: accuracy vs time with 95% trial-bootstrap CIs; chance 12.5% and the majority-class rate drawn; the cursor-velocity control per window. No verdict.

**References to verify before freezing (library rows needed):** Churchland et al. 2012 (jPCA, soft-normalization, window); Elsayed & Cunningham 2017 (TME null); Pandarinath et al. 2018 (LFADS); Sedler & Pandarinath (lfads-torch).

**Runtime estimate:** B1, B2 seconds (TME null: minutes); B4 minutes (logistic per window); B3: 5 seeds × a small model on ~127 training trials, about 10–30 min on CPU (option b).

**Known limits, stated in advance:** one session; offline; sorted units (with 8 duplicate PMd pairs); trial-averaged analyses use few trials per condition (13–19 training trials per target); B3's latents are inferred non-causally.
