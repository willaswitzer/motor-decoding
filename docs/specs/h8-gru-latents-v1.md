# H8: does the trained GRU's hidden state recover the population's latent dynamics? — v1

DRAFT, not yet cited: frozen only once a decision-log entry cites it with its SHA-256, after Willa confirms the choices marked †. Fixed before any CCA is computed.

**Hypothesis (plan, H8):** "The trained GRU's hidden state recovers the population's latent dynamics: its leading canonical correlations with the Experiment B latent factors exceed 0.8, and its dynamics show the rotational structure jPCA finds." Amended 2026-11-09 (README, dated line): the "> 0.8" criterion cannot stand alone, because in-sample CCA between a 256-dimensional state and 20 factors is inflated by dimensionality, and because a randomly initialized recurrent network driven by the same spikes also tracks population activity.

**Factor-quality note (stated in advance):** the Experiment B latent factors (B3, LFADS, `results/experiment_b_lfads.csv`) beat the strongest valid held-out baseline (the time-smoothed training PSTH) by only about 0.011 Poisson log-likelihood per bin (−0.232 vs −0.243; barely more than a constant rate, −0.245; decision log 2026-11-09). A CCA comparison against these factors may therefore be weakly informative, and a null result here may reflect the factors rather than the GRU.

**Data:** day 0, bin-end labels; the B3 segments (94 bins from the first bin at or after target onset − 200 ms) of all 182 rewarded trials; item 9's blocked 5-fold CV folds over those trials.

**The three state sets compared with the LFADS factors (20 dims; B3 day-0 models, seeds 1–5):**
- **Trained GRU:** Experiment A's GRU (hidden 256, cached models, seeds 1–5), run statefully over the whole session on its causal-smoothed inputs exactly as `predict` does; its hidden state at the segment bins.
- **Untrained-GRU control:** the same architecture with the same input z-scoring, randomly initialized (torch seeds 1–5, no training), driven by the same spikes; its hidden state at the same bins.
- **PCA reference (descriptive):** the top 20 PCs of the causal-smoothed rates of the same 100 units (the GRU's own inputs), PCA fit on each fold's training trials. † Alternative: centred-smoothed rates (the same non-causal footing as the LFADS factors). Recommended: causal, since the comparison is about what the GRU's inputs already contain.

**Cross-validated CCA (all three sets identical):** for each fold k: on the training trials' segment bins, each side is reduced by PCA to † D = 20 dimensions (the factors' own dimensionality; limits CCA's dimensionality inflation for the 256-d state), then CCA is fit; the canonical weights are applied to the held-out fold's bins, and the held-out canonical correlations are the correlations of the projected variates there. Predictions are pooled over folds (held-out variates concatenated over all 182 trials, one correlation per canonical component).

**Statistic:** † "leading canonical correlations" = (a) the first held-out canonical correlation ρ1; (b) the mean of the top 3; (c) the mean of the top 6 (the jPCA dimensionality, B2). Recommended: (c), so the claim covers a multi-dimensional latent space rather than one direction.

**Pairing and SE:** each GRU seed s (trained and untrained) is compared with each LFADS seed 1–5 and the statistic averaged over LFADS seeds, giving one value per GRU seed. Effect = mean over GRU seeds of (trained − untrained), paired by seed; SE = sample SD of the paired differences (ddof 1) / √5.

**Decision rule (fixed 2026-11-09, Willa):** H8 is supported only if the held-out statistic for the trained GRU exceeds 0.8 AND exceeds the untrained-GRU control by more than 2·SE. Otherwise not supported. The PCA reference is reported descriptively, next to it: if the trained GRU matches PCA of smoothed rates as well as it matches the LFADS factors, the factors add nothing.

**The rotational clause († choice):** the plan's H8 also says the GRU's "dynamics show the rotational structure jPCA finds". (a) Descriptive only: jPCA (B2's pipeline and TME null) on the trained GRU's condition-averaged hidden states, reported without a verdict; (b) part of the rule (e.g. rotational share above the TME null's 95th percentile); (c) dropped from H8. Recommended: (a); it was not part of the decision rule Willa fixed, and (b) would add a rule after the hypothesis text was amended.

**Rule 13:** a without-duplicates line: the same CCA against the day0dedup LFADS factors (seeds 1–5), with the untrained control and PCA on the 92 units; the trained GRU is unchanged (it was trained on all units).

**Known limits, stated in advance:** one session; offline; LFADS factors are inferred non-causally while the GRU state is causal, so perfect correspondence is not expected; the factors are weak (above); the trained GRUs were selected and trained on the Experiment A split, so their hidden states on Experiment A training trials are in-sample for the GRU (the CCA itself is cross-validated across trials).
