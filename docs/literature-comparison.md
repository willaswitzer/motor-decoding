# Literature comparison: published decoding on DANDI 000688 and matched center-out data

Compiled 2026-11-11 (Willa's request). Every number below is quoted verbatim from the source, with its setup. A number is never compared with ours without its setup next to it. Sources were read via web fetch (Gallego, POYO) or from the paper's PDF (Glaser), and are logged in `docs/library.md` (L1, L16, L17).

**Our setup, for reference:**
- Monkey M, DANDI 000688, session 2014-02-03 (center-out).
- 20 ms bins; causal 50 ms half-Gaussian smoothing.
- Cursor velocity at bin end.
- Time-ordered 70/15/15 trial split within the session; R² = mean over the 2 axes of 1 − SSE/SST, on all test bins.
- Results: GRU 0.776, Transformer 0.724, Wiener 0.578, Kalman 0.429 (seed means, 28-trial test block). Blocked 5-fold CV: GRU 0.748, Transformer 0.700, Wiener 0.545, Kalman 0.412.

## 1. Glaser et al. 2020, eNeuro (L1)
- **Data:** "monkeys moved a manipulandum that controlled a cursor on a screen (Glaser et al., 2018), and we aimed to decode the x and y velocity of the cursor." "The 21 minute recording from motor cortex contained 164 neurons." The task is that of Glaser et al. 2018 (a PMd study of conditional probability coding; not read here, so the exact task and area are unconfirmed).
- **Bins and history:** "Data were put into 50 ms bins. We used 700 ms of neural activity (the concurrent bin and 13 bins before)".
- **Split:** "we used 10-fold cross-validation. For each fold, we split the data into a training set (80% of data), a contiguous validation set (10% of data), and a contiguous testing set (10% of data)."
- **Metric:** fraction of variance accounted for; "The reported R2 values are the average across the x and y components of velocity or position."
- **Tuning:** hyperparameters by "Bayesian optimization" on the validation set.
- **Numbers (motor cortex taken as the first of three datasets; our inference, see below):** "the LSTM decoder explained >40% of the unexplained variance from a Wiener filter (R2's of 0.88, 0.86, 0.62 vs. 0.78, 0.75, 0.35)." The sentence does not say which pair is motor cortex; taking the datasets in the paper's order (an inference, corrected 2026-11-11 per audit L4c), motor cortex is LSTM 0.88 vs Wiener 0.78. Other decoders appear only in Fig. 4. Also: "the feedforward neural network did almost as well as the LSTM in all brain areas."
- **Comparability: low on absolute R², moderate on the ranking.**
  - Different dataset: not DANDI 000688 as far as stated (164 neurons, 21 minutes).
  - 50 ms bins (ours 20 ms), and no smoothing stated (ours: causal 50 ms).
  - Contiguous 10-fold CV with Bayesian-optimized tuning (ours: a time-ordered single split, small grids).
  - The same R² definition (axis-averaged).
  - The ranking (recurrent > linear; feedforward NN nearly as good as LSTM) is the comparable part. It bears directly on our item 10 MLP control.

## 2. Gallego et al. 2020, Nature Neuroscience (L16)
- **Data:** the same lab and task family as DANDI 000688: "All six of the monkeys performed a similar two-dimensional center-out task"; "Monkeys CL and M had dual implants in PMd and M1". Multiunit threshold crossings, not sorted units: "we used the multiunit activity recorded on each electrode".
- **Decoder:** "All decoders were standard Wiener filters", on neural activity or on CCA-aligned latent dynamics (PCA, "m=10 for M1").
- **Bins:** "Gaussian kernel (s.d.: 50 ms) to the binned square-root-transformed firings (bin size: 30 ms)"; "three bins of recent spiking history, for a total of 90 ms."
- **Target:** hand velocity: "We took the derivative of the endpoint position to compute the endpoint velocity."
- **Window:** "a window starting 120 ms before movement onset and ending 420 ms after movement onset."
- **Split:** "a six-fold cross-validation procedure"; "the corresponding trials were shuffled".
- **Metric:** "We built separate decoders to predict X and Y hand velocities; as their performances were similar, we report their mean."
- **Numbers:** within-day decoding R² values are in figures only (Fig. 5); no decoding R² is stated in the text. Text numbers such as "0.93 ± 0.03" are CCA similarity, not R².
- **Comparability: same lab, task and possibly animal; no quotable decoding number.**
  - Multiunit inputs, 30 ms bins, possibly non-causal smoothing, a 90 ms history, a movement-only window and shuffled 6-fold CV all differ from ours.
  - Its cross-day method (CCA alignment of latent dynamics) is the main reference for Experiment E.

## 3. Azabou et al. 2023, POYO, NeurIPS (L17)
- **Data:** DANDI 000688 itself. Table 1, "Perich et al.": "4" individuals, "117" sessions, tasks "CO, RT", regions "M1, PMd".
  - Single-session models were trained on "100 different recording sessions acquired from three nonhuman primates (Monkey C, Monkey M, Monkey Ja)".
  - Table 5 lists "Monkey M, CO, 2014/02/03", our day-0 session, as the unit re-identification session, and App. C.2 says that session "was already seen during pre-training" (§3.3 pretrains on all 100 single-session sessions of monkeys C, M and Ja). So it is in POYO's training data, as claims v18 says (corrected 2026-11-11 per audit L4a; this line said "for unit re-identification only").
- **Inputs:** spike tokens, no bins (POYO). Baselines: "we use a 10 ms binning rate for the neural data and behavior".
- **Target:** "hand velocity" (manipulandum; cursor vs hand not specified). "We do not resample or process the velocity timeseries."
- **Split:** "For every session, we holdout 20% of the trials for testing, and 10% for validation." Random vs time-ordered is not stated.
- **Metric window (center-out):** "we report the decoding score during the reaching movement (only when the trial is completed successfully)". Axis averaging is not stated.
- **Numbers:**
  - Table 2 (held-out sessions; mean ± SD over sessions):

    | Method | Monkey C CO (2) | Monkey T CO (6) |
    |---|---|---|
    | Wiener Filter | 0.8860 ± 0.0149 | 0.6387 ± 0.0283 |
    | GRU | 0.9308 ± 0.0257 | 0.8041 ± 0.0232 |
    | MLP | 0.9498 ± 0.0119 | 0.8577 ± 0.0242 |
    | POYO-[Single-session] | 0.9682 ± 0.0111 | 0.9194 ± 0.0185 |
    | POYO-mp + Finetune | 0.9708 ± 0.0116 | 0.9379 ± 0.0193 |

  - Across 100 training sessions: "an average R2 of 0.9347 on CO".
- **Comparability: same dataset; numbers not comparable as stated.**
  - Their R² is computed only during reaching on successful trials. Ours covers all test bins, holds included. Reach-only R² is higher because holds add near-zero-velocity bins that decoders jitter on (our item 23: 2.4–4.9× true RMS at rest on the test block, 2.5–4.5× under blocked CV; scoring labelled 2026-11-11 per audit L4b). Our moving-bin R² (> 10 cm/s) is the closer analogue: GRU 0.847 [blocked CV, pooled].
  - 10 ms bins for their baselines vs our 20 ms.
  - A 70/10/20 trial split of unstated ordering vs our time-ordered 70/15/15.
  - Their monkeys C and T sessions are not ours: their C and T are held-out sets of 2 and 6 sessions; ours are single item 15 sessions.
  - Their baselines' tuning budgets differ (Appendix C.3: validation-selected hyperparameters).
  - One qualitative point carries over: in POYO's from-scratch baselines, MLP > GRU > Wiener on these monkeys, consistent with Glaser's "feedforward ... almost as well as the LSTM".

## What can and cannot be said
- No published number matches our setup closely enough to be put next to ours as a like-for-like comparison. The closest is POYO's, on the same dataset, but it is scored on reach-only bins with a different split and bin size.
- Glaser and POYO agree with ours on the ordering: nonlinear decoders (GRU, LSTM, MLP) beat a Wiener filter on motor cortex velocity. Gallego compared only Wiener filters.
- Both Glaser and POYO report feedforward networks close to or above recurrent ones. That is a prior for item 10 (the MLP control), not a test of it.
- Not found (searched, not exhaustive): any paper reporting R² for monkey M's 2014-02-03 session specifically. FALCON M1/M2 and NLB MC_Maze use other datasets and are left for Experiment G.
