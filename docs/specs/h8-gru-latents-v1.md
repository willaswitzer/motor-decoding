# H8: does the trained GRU's hidden state recover the population's latent dynamics? — v1

Frozen once cited (decision log 2026-11-09), with Willa's choices. Fixed before any CCA is computed.

**Hypothesis (plan, H8):** "The trained GRU's hidden state recovers the population's latent dynamics: its leading canonical correlations with the Experiment B latent factors exceed 0.8, and its dynamics show the rotational structure jPCA finds." Amended 2026-11-09 (README, dated line): the "> 0.8" criterion cannot stand alone, because in-sample CCA between a 256-dimensional state and 20 factors is inflated by dimensionality, and because a randomly initialized recurrent network driven by the same spikes also tracks population activity.

**Factor-quality note (stated in advance):** the Experiment B latent factors (B3, LFADS, `results/experiment_b_lfads.csv`) beat the strongest valid held-out baseline (the time-smoothed training PSTH) by only about 0.011 Poisson log-likelihood per bin (−0.232 vs −0.243; barely more than a constant rate, −0.245; decision log 2026-11-09). A CCA comparison against these factors may therefore be weakly informative, and a null result here may reflect the factors rather than the GRU.

**Data:** day 0, bin-end labels; the B3 segments (94 bins from the first bin at or after target onset − 200 ms).

**Leakage and the primary split:** the trained GRUs (Experiment A) and the LFADS factors (B3) were both fit on the Experiment A training trials. PRIMARY: the PCA reductions and the CCA are fit on the Experiment A training trials (127) and the canonical correlations are scored on the 28 Experiment A TEST trials, which neither model saw. SECONDARY (labelled "models saw these trials"): item 9's blocked 5-fold CV over all 182 trials, pooled; its held-out folds 1–4 contain trials both models trained on.

**The three state sets compared with the LFADS factors (20 dims; B3 day-0 models, seeds 1–5):**
- **Trained GRU:** Experiment A's GRU (hidden 256, cached models, seeds 1–5), run statefully over the whole session on its causal-smoothed inputs exactly as `predict` does; its hidden state at the segment bins.
- **Untrained-GRU control:** the same architecture with the same input z-scoring, randomly initialized (torch seeds 1–5, no training), driven by the same spikes; its hidden state at the same bins. Checked so the control is not trivially weak: the fraction of hidden-unit values with |h| > 0.99 (saturation) and the state variance (collapse) are reported for trained and untrained states alike.
- **PCA reference (descriptive):** the top 20 PCs of the CENTRED-smoothed rates (Gaussian, SD 2.5 bins, both directions; the same non-causal footing as the LFADS factors) of the same 100 units, PCA fit on the training trials. Causal-smoothed rates are not used: the GRU is driven by them, so the comparison would be near-circular.

**Held-out CCA (all three sets identical):** on the fitting trials' segment bins, each side is reduced by PCA to D = 20 dimensions (the factors' own dimensionality; limits CCA's dimensionality inflation for the 256-d state), then CCA is fit; the canonical weights are applied to the held-out bins, and the held-out canonical correlations are the correlations of the projected variates there. Primary: fit on Experiment A training trials, scored on the 28 test trials. Secondary: per blocked fold, pooled over all 182 trials.

**Statistic:** "leading canonical correlations" = the mean of the top 6 held-out canonical correlations (the jPCA dimensionality, B2), so the claim covers a multi-dimensional latent space rather than one direction. ρ1 to ρ6 are also reported.

**Pairing and SE:** each GRU seed s (trained and untrained) is compared with each LFADS seed 1–5 and the statistic averaged over LFADS seeds, giving one value per GRU seed. Effect = mean over GRU seeds of (trained − untrained), paired by seed; SE = sample SD of the paired differences (ddof 1) / √5.

**Decision rule (fixed 2026-11-09, Willa):** H8 is supported only if the held-out statistic for the trained GRU exceeds 0.8 AND exceeds the untrained-GRU control by more than 2·SE. Otherwise not supported. The PCA reference is reported descriptively, next to it: if the trained GRU matches PCA of smoothed rates as well as it matches the LFADS factors, the factors add nothing.

**The rotational clause (descriptive only):** the plan's H8 also says the GRU's "dynamics show the rotational structure jPCA finds". It is reported without a verdict: B2's pipeline (onset-aligned condition averages on Experiment A training trials, −40 to +160 ms, soft normalization, top 6 PCs, jPCA, 100 TME surrogates with the moment-match gate) applied to the trained GRU's hidden states, per seed.

**Rule 13:** a without-duplicates line: the same CCA against the day0dedup LFADS factors (seeds 1–5), with the untrained control and PCA on the 92 units; the trained GRU is unchanged (it was trained on all units).

**Known limits, stated in advance:** one session; offline; LFADS factors are inferred non-causally while the GRU state is causal, so perfect correspondence is not expected; the factors are weak (above); the trained GRUs were selected and trained on the Experiment A split, so their hidden states on Experiment A training trials are in-sample for the GRU (the CCA itself is cross-validated across trials).
