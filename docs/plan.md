Note (2026-12-07): this is the original project plan of 2026-11-07, kept as written and superseded. It describes plans, not results; several planned experiments (including human and speech decoding) were not run. Results are stated only in the frozen claims files (current: docs/specs/phase1-claims-wording-v22.md).

# Side Project Plan: Robust Motor Decoding Across Channel Loss and Days

Nov 7, 2026 · @Willa

Exported from the plan doc (https://claude.ai/artifact/C3AshqJjWGKWK4w6bo1csU) on 2026-11-09 (previous export 2026-11-07). The doc is the living version; this file is the repo's dated copy. Kept from the previous repo copy because the export lacks them: this header, the dated plan-change note under the schedule, and the Cunningham 2011 line in the references.

## The project

Build decoders that map neural activity to movement, plans, sensation and speech. Measure how they fail under real implant conditions (channel loss within a day, drift across days) and what recovers the loss. Open them up to see what they learned, and close the loop with a real-time decoder run on myself. Working title: **What neural decoders learn, how they fail, and what brings them back.**

Two changes from the original plan in the Neuroengineer doc:

1. **Primary dataset is the Perich/Miller long-term reaching recordings (DANDI 000688), not NLB MC\_Maze.** MC\_Maze is one session, so it cannot answer the drift-across-days question. DANDI 000688 has three monkeys recorded over weeks to months on the same center-out task, with hand kinematics: baselines, population dynamics, deep decoders, channel loss and real cross-day drift all come from one dataset.
2. **The leaderboard is FALCON, not NLB.** The NLB EvalAI challenge ended in January 2026 and its test labels are now public, so there is no live NLB score to cite. FALCON (NeurIPS 2024, Pandarinath lab) benchmarks exactly your question: decoding on new days with little or no recalibration data, and accepts submissions indefinitely. Your cross-day method gets a real number next to published baselines.

The project has four strands on one shared codebase:

1. **Decoding and robustness** on the 000688 recordings, the spine (Experiments A, D, E, G).
2. **Breadth of states and outputs:** preparatory plans, somatosensory feedback, EMG, speech and visual fMRI (B, C, G, H, I).
3. **Interpretability:** what the trained decoders learned, using methods from LLM research (F).
4. **Closed loop:** a real-time decoder run as a pre-registered self-experiment (J).

Every experiment ends in a figure, and the whole project is presented as a recorded talk, a poster and a workshop paper.

## Datasets and benchmarks

All are public; the DANDI sets are NWB files loadable with `pynwb` or the dataset's own tools. Links checked 2026-11-07.

| Dataset | Role in the project | What it contains | Why it fits | Link |
| --- | --- | --- | --- | --- |
| Perich/Miller long-term reaching (DANDI 000688) | Spine: baselines, dynamics, preparatory state, channel loss, cross-day drift, interpretability (A, B, D, E, F) | Three macaques, M1 and PMd Utah arrays, center-out reaching with an instructed delay, sessions across weeks to months, 2D hand kinematics; 111 files, 12.3 GiB | Only public monkey reaching set with enough days to measure real drift; the data behind Gallego et al. 2020 | [DANDI 000688](https://dandiarchive.org/dandiset/000688) |
| Area2\_Bump (DANDI 000127) | Sensory states (C) | One macaque, somatosensory area 2, delayed center-out reaches, with bumps from the manipulandum during the center hold on some trials; 1.8 GB | Sensed movement (bumps) and self-generated movement (reaches) in the same recording | [DANDI 000127](https://dandiarchive.org/dandiset/000127) |
| FALCON M2 and M1 (DANDI 000953 and siblings) | Benchmark (G) | M2: one monkey, finger position toward cued targets. M1: monkey reach-and-grasp with EMG output from many muscles. Held-in sessions for training, held-out sessions with a small calibration split | Live leaderboard built for few-shot recalibration; M1 adds a multi-dimensional output | [FALCON datasets](https://snel-repo.github.io/falcon/datasets), [codepack](https://github.com/snel-repo/falcon-challenge), [EvalAI](https://eval.ai/web/challenges/challenge-page/2319/overview) |
| Speech neuroprosthesis (Card et al. 2024) and Brain-to-Text '25 | Speech decoding (H) | A man with ALS, 256 intracortical electrodes in left ventral precentral gyrus, attempted speech; about 11.6 GB. Brain-to-Text '25 is a Kaggle competition on intracortical speech data, scored by word error rate | Speech is the posting's other decoding domain; ties to your ALS work at Eigen Bio | [Dryad](https://datadryad.org/stash/dataset/doi:10.5061/dryad.dncjsxm85), [Brain-to-Text '25](https://uw-madison-datascience.github.io/ML-X-Nexus/Projects/ML-Marathon/Brain-to-Text.html) |
| Natural Scenes Dataset (NSD) | Human fMRI and visual states (I) | 8 people, 7T fMRI at 1.8 mm, 9,000 to 10,000 natural scenes over 30 to 40 weekly sessions; on AWS S3 under the NSD terms and conditions | The standard dataset for decoding and reconstructing seen images | [NSD on AWS](https://registry.opendata.aws/nsd) |
| NLB MC\_Maze (DANDI 000128) | Optional: classic single-session jPCA figure | One session, M1 and PMd, delayed maze reaching, 108 conditions | Canonical jPCA and LFADS dataset; test labels public since Jan 2026 | [NLB datasets](https://neurallatents.github.io/datasets) |

FALCON M2 goes first because finger position is closest to the hand-velocity decoders already built; M1 follows for the EMG output. FALCON H1 (human reach-and-grasp) waits for summer. The pretrained foundation models (NDT3, POYO+) are tools, not datasets, and are listed under Tooling.

Confirmed in Phase 1: the 000688 electrodes table has no array positions, so spatial channel loss uses connector banks (three per array) and whole arrays. All 22 monkey M sessions are already on disk (data/sub-M, 2.7 GB), so Experiments A to F are not disk-limited. An external drive (or Colab with Google Drive) is needed for the speech data (11.6 GB), NSD and the other monkeys' full histories.

## Project design

**Question:** what do decoders of movement, plans, sensation and speech learn from the brain, which ones degrade gracefully when channels are lost or the recording drifts, and how much of the loss can a cheap fix recover without a full recalibration?

**Hypotheses to pre-register** (1 to 5 are in the repo README, dated 2026-11-07; add each later one to the README, dated, before its experiment runs, as you did for the fly perturbations):

1. Deep decoders (GRU, transformer) are more accurate on clean data but more fragile at 50% random channel loss, unless trained with channel dropout.
2. Losing a connector bank or a whole array hurts more than random loss of the same number of units, because it removes a correlated chunk of the population.
3. M1 carries more velocity information per unit than PMd.
4. Cross-day drift grows with days elapsed: the drop is larger for days 462 to 508 than for days 14 to 32.
5. Procrustes or CCA alignment on the leading PCs recovers at least half of the cross-day drop while using at most 10% of the trials a full recalibration would need.
6. The reach target can be decoded from delay-period activity before the hand moves, and PMd carries more target information per unit than M1 during the delay, the reverse of hypothesis 3.
7. Somatosensory area 2 separates sensed from self-generated movement: bump versus reach is classifiable from the first 100 ms after movement onset, and a velocity decoder trained on reaches loses accuracy on bumps.
8. The trained GRU's hidden state recovers the population's latent dynamics: its leading canonical correlations with the Experiment B latent factors exceed 0.8, and its dynamics show the rotational structure jPCA finds.
9. A pretrained foundation model (NDT3 or POYO+) fine-tuned on day 0 loses less accuracy across days than a GRU trained from scratch.
10. Language-model rescoring cuts speech word error rate by at least half relative to phoneme decoding alone.
11. In a closed-loop simulator run on myself, an adaptive decoder keeps target-acquisition time stable across days while a fixed decoder's time rises, and offline R² ranks the decoders differently from closed-loop performance.

**Setup, common to all experiments**

- Sorted units in 20 ms bins (the 000688 files have no threshold crossings), smoothed with a causal 50 ms half-Gaussian; every decoder gets the same inputs. Smoothing is our choice (Glaser et al. 2020 use unsmoothed, z-scored counts), so the main channel-loss result is also checked on raw bins, where it holds. Units firing under 0.5 Hz in training are dropped.
- Targets: 2D hand velocity as the headline number; position, velocity and acceleration decoded jointly (6 outputs) by every decoder from Phase 3 (Phase 1 decodes 2D velocity only); the reach target (8 classes) from the delay period; EMG for FALCON M1; phonemes and words for speech; image embeddings for fMRI.
- Splits: by trial, 70/15/15 train/validation/test within a session, in time order; all model selection on validation only. Report mean ± SD over seeds 1–5; seed 0 chose the settings and is never reported. Velocity is labeled at bin ends, so no prediction uses spikes from after the time it predicts.
- Metrics: R² on held-out velocity, plus correlation per axis and mean absolute error in cm/s; accuracy for target classification; word error rate for speech; identification accuracy for fMRI.
- Every decoder is causal, and latency per 20 ms bin is measured on CPU, since an implant decodes online.

**Experiment A: decoder baselines on day 0 (done except the foundation model).** Wiener filter (800 ms history), steady-state Kalman filter tracking position, velocity and acceleration, GRU (256 units), small causal transformer (d\_model 64, 1 s window), and a pretrained foundation model (NDT3 or POYO+) fine-tuned on the same training trials. Test R² on seeds 1–5 (seed 0 chose the settings and isn't reported), velocity labeled at bin ends so no prediction uses future spikes: GRU 0.776 ± 0.013, transformer 0.724 ± 0.029, Wiener 0.578, Kalman 0.429, timed streaming, one 20 ms bin at a time on one CPU thread: Kalman 2 µs, Wiener 8 µs, GRU 29 µs, transformer 234 µs (it recomputes its 1 s window every bin; no key/value cache was built). A no-neural baseline that knows only the target and the go cue (the target's average reach, aligned to the go cue) scores 0.515, so the GRU's lead over task structure alone is 0.26 (95% CI 0.18 to 0.35, bootstrap over the 28 test trials). Test-trial sampling moves R² 2 to 9 times more than the training seed does, so seed SDs understate the uncertainty. Blocked 5-fold cross-validation over the whole session (contiguous folds, purged boundaries) gives lower whole-session numbers, because the final 15% was an easier block: GRU 0.748 \[0.729, 0.763\], transformer 0.700, Wiener 0.545, Kalman 0.412, fair template 0.520 (95% CIs over all 182 trials). Both deep decoders beat both linear decoders in all 5 folds. The GRU leads the template by +0.227 \[0.200, 0.256\] over the whole session; Wiener's lead (+0.025 \[−0.008, +0.059\]) isn't resolved, though it's positive in every fold. On moving bins (above 10 cm/s) the GRU reaches 0.862 against 0.652; after the go cue it matches a template given each trial's true movement onset (0.835 against 0.838). The linear baselines were re-checked at their grid edges and did not improve. Joint position, velocity and acceleration decoding (6 outputs) is scheduled for Phase 3; the Phase 1 numbers are 2D velocity only.

**Experiment B: population dynamics and preparatory state.** Variance explained by PCA dimension; jPCA on trial-averaged, condition-aligned rates around movement onset to show the rotational structure M1 is known for; one latent-dynamics model (LFADS via `lfads-torch`, or a small sequential VAE) fit to single trials, with velocity decoded from the latent factors. Then the internal state before movement: in the instructed delay (target shown, go cue roughly 0.6 to 1.3 s later, hand still), decode which of the 8 targets is coming with regularized logistic regression and a small GRU classifier (chance 12.5%). Compare M1 with PMd (hypothesis 6) and plot accuracy against time from target onset.

**Experiment C: sensed versus self-generated movement (Area2\_Bump).** Somatosensory area 2 during active reaches and during bumps the manipulandum applies to the arm. Classify bump versus reach from population activity, test whether a velocity decoder trained on reaches transfers to bumps (hypothesis 7), and set the result beside Experiment B: M1 and PMd carry the plan before movement, area 2 carries the sensed movement after it.

**Experiment D: channel loss within a session (Phase 1 done: H1 supported, H2 not supported).** For each decoder trained on all units, silence 10, 25, 50, 75 and 90% of units at test time, (i) at random and (ii) by connector bank or whole array, with 10 draws per level shared across decoders. Two failure modes: dead channels read zero and the decoder isn't told, or they are known and filled with their training mean. Fixes: channel-dropout training for the deep decoders, retraining on surviving units (upper bound; Phase 2), and a latent-space decoder with missing units imputed through the latent model (Phase 3). Output: R² against fraction lost, one curve per decoder and fix. Phase 1 results (day 0, seeds 1–5): with half the units silently reading zero, the plain GRU kept 24% of its clean R², the Kalman filter 47% and the GRU trained with channel dropout 68% (hypothesis 1 supported, under a decision rule written down after seeing seeds 0–4 and logged as post hoc; when the decoder is told which units are dead, the gaps shrink to the noise line). No decoder met the pre-registered rule for bank loss being worse than random loss within the same array (hypothesis 2 not supported; 5 of 36 decoder × bank tests cleared the noise screen, no decoder more than 2 of 6; a post hoc control drawing only from units outside the bank gives the same verdict), with the caveat that banks are wiring groups of unknown spatial layout. Losing all of M1 hurt more than losing the same number of random units, and losing all of PMd hurt less (evidence for hypothesis 3).

**Experiment E: drift across days.** Train on day 0 and test on all 21 later sessions (days 14 to 508) without retraining; plot R² against days elapsed, for velocity and for the delay-period target. Fixes: full recalibration (upper bound), fine-tuning on 5, 10 and 20% of the new day's trials, Procrustes or CCA alignment of the new day's PCs onto day 0 (Gallego et al. 2020), unsupervised alignment with no new behavior labels, and the pretrained foundation model (hypothesis 9). Output: fraction of the drop recovered against calibration data used.

**Experiment F: what the decoders learned.** Interpretability methods from LLM research, applied to the trained decoders: linear probes on the GRU hidden state for target, position, speed and trial phase; fixed-point analysis of the GRU (Sussillo and Barak 2013) to find the dynamics it implements; CCA between GRU hidden states and the Experiment B latent factors (hypothesis 8); a sparse autoencoder on the transformer's activations to find interpretable features; and the same probes before and after channel-dropout training, to see what robustness changes inside the model.

**Experiment G: FALCON benchmark, M2 then M1.** Package the best Experiment E method as a FALCON decoder, score it on M2's held-out few-shot split and submit it to EvalAI. Then M1, whose output is EMG from many muscles at once. Record leaderboard positions and the gap to published baselines.

**Experiment H: speech decoding.** On the Card et al. 2024 data (256 electrodes, attempted speech, a man with ALS), train a GRU or transformer that maps neural activity to phoneme probabilities with CTC loss, decode words with an n-gram language model, then rescore candidate sentences with an LLM (hypothesis 10). Report word error rate against the Brain-to-Text '25 baseline.

**Experiment I: visual states in human fMRI (NSD).** Decode what a person is seeing from visual cortex with a linear map onto pretrained image embeddings (CLIP), then reconstruct the seen images with a pretrained diffusion model conditioned on the decoded embeddings. Report identification accuracy by visual area. This is human fMRI analysis and sensory decoding, not fMRI experimental design.

**Experiment J: a closed-loop simulator, run on myself.** An online prosthesis simulator after [Cunningham et al. 2011](https://pesquisa.bvsalud.org/portal/resource/es/mdl-20943945): a laptop webcam tracks my hand (MediaPipe), an encoding model fit to the 000688 data turns the hand movement into synthetic M1 activity, and a decoder reads that activity to move a cursor to targets every 20 ms, so I steer through the decoder and correct its errors as a BCI user does. No hardware beyond the webcam. Pre-register a within-subject design: fixed versus adaptive decoder (online recalibration, as in Experiment E), sessions on several days, with target-acquisition time and path efficiency as outcomes (hypothesis 11). Also run the Experiment A decoders in the loop to test whether better offline R² means better closed-loop control; Cunningham et al. found offline and closed-loop tuning disagree. I am the only participant; testing other people needs ethics approval through a lab or course. The neural activity is simulated, and the write-up says so.

## Phase plan

The project runs in five phases from November 2026 to April 2027, part-time once spring term starts in January. The robustness spine (A, D, E) comes first because the application updates depend on it. Each phase ends with a deliverable worth having on its own, and a cut line that says what to drop if it runs over.

| Phase | Dates | Experiments | Deliverable (worth having alone) | Cut line if behind |
| --- | --- | --- | --- | --- |
| 1 | Nov 7 to 30 | Setup, A, D; apply | Experiment A done; channel-loss curves; **Neuralink application submitted** | None; the application goes out regardless |
| 2 | Dec 1 to 21 | bootstrap CIs and blocked CV (before B); B, C, F; D fix: retrain on surviving units; D: electrode-level loss and corruptions | Dynamics figure with the delay-period result; area 2 sensed-versus-self-generated result; decoder interpretability figure; first update to Neuralink | Replace LFADS with GPFA or PCA plus a GRU; drop the sparse autoencoder |
| 3 | Dec 22 to Jan 11 (holiday pace) | E, G, foundation model; 6-output decoding (A); latent imputation (D) | Cross-day drift curves with every fix, including the foundation model; FALCON M2 and M1 scores; second update | Drop the unsupervised alignment and FALCON M1 |
| 4 | Jan 12 to Feb 28 (spring term) | J, I | Closed-loop simulator built, self-experiment run and analyzed; NSD decoding and reconstruction figure | Drop the image reconstruction, keep the linear decoding |
| 5 | Mar 1 to Apr 30 | H; write-up and talk | Speech decoder with word error rate; recorded 10-minute talk; workshop paper submitted; poster | Drop the LLM rescoring, keep the n-gram decode |

*Plan change 2026-11-08 (phase-1 review, audit finding 4):* three plan items had no code at the end of phase 1. Retraining on surviving units (the channel-loss upper bound) moves to phase 2, next to the channel-loss work. Joint position/velocity/acceleration decoding (6 outputs, Experiment A) and the latent-model imputation fix (Experiment D, which needs phase 2's latent-dynamics model from B) are deferred to phase 3. Phase 1 results are 2-output (vx, vy) only. See the decision log.

Submit the NSD data access form in December, so phase 4 starts on time; the closed-loop simulator needs only the laptop webcam. Anything left after April (the FALCON H1 human submission, a bioRxiv preprint) waits for summer.

## Tooling and compute

The linear decoders, the GRU, the transformer and the closed-loop software run on a laptop. LFADS, the foundation models, speech decoding and NSD reconstruction want a GPU: free Colab or Kaggle GPUs cover most of it, and speech training may need Colab Pro. Data outgrows the laptop disk only with speech, NSD or other monkeys' full histories.

| Need | Tool | Note |
| --- | --- | --- |
| Download data | `dandi` CLI (`pip install dandi`); AWS CLI for NSD | `dandi download` per session to keep disk use small; NSD's S3 bucket lists with `--no-sign-request` |
| Read NWB files | `pynwb`, or `nwbwidgets` to browse | Units table gives spike times per unit and electrode; trials table gives target, timing and the delay; `behavior` module gives hand position |
| Linear decoders, PCA, Procrustes, CCA | `numpy`, `scipy`, `scikit-learn` | Wiener filter is ridge on lagged bins; steady-state Kalman is about 100 lines of numpy |
| jPCA | `jPCA` Python package (Bantin port of Churchland's MATLAB) | Needs trial-averaged, condition-aligned rates around movement onset |
| Deep decoders | `PyTorch` | GRU trained on 2 s chunks; causal transformer on a 1 s window; both support channel-dropout training |
| Foundation models | `torch_brain` (POYO+); NDT3 code and weights on Hugging Face | Fine-tune on day 0, then test across days and under channel loss |
| Latent model | `lfads-torch` (Sedler and Pandarinath) | Fallback: GPFA from `elephant`, or a small sequential VAE of your own |
| Interpretability | PyTorch hooks; a fixed-point finder; `scikit-learn` CCA; a small sparse autoencoder you write | Same probes on clean and dropout-trained models |
| Speech | PyTorch CTC loss; an n-gram language model (KenLM); an open LLM for rescoring | Start from the Brain-to-Text baseline code |
| fMRI | `nibabel`, `nilearn`; CLIP; a pretrained diffusion model | Work on one subject's visual cortex first |
| Closed loop | Laptop webcam with MediaPipe hand tracking; an encoding model fit to 000688; `pygame` for the cursor task | A 20 ms loop in Python is fast enough; webcam frames arrive every 33 ms at 30 fps, so interpolate hand position between frames |
| Benchmark submission | `falcon-challenge` codepack | Already installed; local scoring needs all minival sessions |
| Experiment tracking | `results.csv` (one row per run) and one script per experiment | Enough to keep 5 seeds × many conditions straight |
| Figures | `matplotlib`, one shared style | Same fonts and colors across every figure |

Start the repo with one `data.py` that turns any session into `(spike_counts[T, N], velocity[T, 2], trial_ids[T])` arrays. Every experiment then reads those arrays and never touches NWB again, which is what keeps the later experiments fast.

## Deliverables

Ten figures, a repo, a workshop paper, a recorded talk and a poster. A reviewer should get the whole story from the figures alone.

| Figure | Shows | Experiment | Posting line it covers |
| --- | --- | --- | --- |
| 1 | Decoded versus true hand velocity for one trial; test R² and latency per decoder, including the foundation model | A | Neural decoding of movement; modern ML |
| 2 | PCA variance curve, jPCA plane colored by reach direction, latent factors; target-decoding accuracy through the delay, M1 versus PMd | B | Population dynamics; internally-generated states |
| 3 | Bump versus reach classification in area 2; how a reach-trained velocity decoder does on bumps | C | Sensory states |
| 4 | R² against fraction of units lost, random and bank or array loss, zeroed and imputed; fixes as dashed lines | D | Scientific method; real-implant thinking |
| 5 | R² against days since training, with recalibration, fine-tuning, alignment and foundation-model curves; inset of fraction recovered against calibration data used | E | Limited-data recalibration (offline) |
| 6 | GRU fixed points and probes; CCA between decoder states and neural latents; sparse-autoencoder features | F | Interpretability; manifold analysis |
| 7 | FALCON M2 and M1 leaderboard positions; decoded versus recorded EMG | G | Comparable numbers; multi-dimensional outputs |
| 8 | Word error rate for phonemes only, n-gram and LLM rescoring; example decoded sentences | H | Speech decoding; LLMs |
| 9 | Seen versus reconstructed images; identification accuracy by visual area | I | Human fMRI analysis; sensory states |
| 10 | Target-acquisition time across days, fixed versus adaptive decoder, in closed loop; closed-loop performance against offline R² per decoder | J | Closed-loop BCI; designing and running an experiment |

**Repo** (public, MIT): `README.md` with the pre-registered hypotheses and the headline numbers, `data.py`, `decoders/`, `experiments/` with one script per experiment that regenerates its figure, `figures/`, `results.csv`, and an `environment.yml`. Tag a release when the write-up is done.

**Write-up** (a workshop paper of about four pages, PDF in the repo): question, data, methods and results; the figures; one paragraph connecting this to your fly error budget, since both measure how errors in the input propagate through a model of the brain. Submit to a NeurIPS or COSYNE workshop, then post to bioRxiv.

**Presenting.** Record a 10-minute talk on the results (slides plus screen recording) and link it in the README and in the Neuralink updates; present a poster at a student symposium. The talk is direct evidence for the posting's "present results" responsibility.

**Two-sentence version** for the resume and the application: "Built decoders mapping monkey and human intracortical activity to movement, plans, sensation and speech, and measured how they fail under channel loss and cross-day drift; \[method\] recovers \[X\]% of the drift loss with \[Y\]% of the recalibration data. Interpreted what the decoders learned, ran a pre-registered closed-loop simulator experiment on myself, and ranked \[Z\] on FALCON."

## Mapping back to the Neuralink posting

The project turns most of the posting into something a reviewer can check. What stays out of reach is live NHP electrophysiology and designing an fMRI study; the closed loop is real, with a human in it, but its neural activity is simulated.

| Posting line | Was | After the project | Evidence |
| --- | --- | --- | --- |
| Map neural correlates of sensory and internally-generated states | Gap | Met | Delay-period plans in M1 and PMd (B); sensed movement in area 2 (C); seen images in human fMRI (I) |
| ML architectures for complex, multi-dimensional outputs | Gap | Met | 6-output kinematics (A); EMG from many muscles (G); phoneme sequences to text (H); image reconstruction (I) |
| Design, execute, interpret and communicate experiments | Gap | Partial | Closed-loop self-experiment designed, pre-registered and run (J); NHP and fMRI data analyzed, not collected |
| Present results | Partial | Met | Recorded talk, poster, workshop paper |
| Scientific method (required) | Strong | Stronger | Pre-registered hypotheses, 5 seeds, held-out test, cut lines kept |
| Python for data analysis (required) | Strong | Stronger | Public repo with one script per experiment |
| Modern ML: LLMs, LLM interpretability, generative models | Gap | Met, with one limit | LLM rescoring of decoded speech (H); interpretability methods applied to decoders (F); latent models and diffusion (B, I). No research on LLM internals |
| Population dynamics and manifold analysis | Gap | Met | Figures 2 and 6; manifold alignment as the drift fix |
| Neural decoding, movement or speech | Gap | Met | Figures 1, 4, 5, 8; FALCON scores |
| Human fMRI design, execution and analysis | Gap | Partial: analysis only | NSD decoding and reconstruction (I) |
| In-vivo NHP electrophysiology and/or closed-loop BCI | Partial | Partial | A real closed loop with a human in it, driven by simulated neural activity (J); recorded NHP data analyzed, not collected |

**What it cannot show, said plainly.** The monkey and human recordings are other people's data, analyzed offline. Offline R² predicts closed-loop performance poorly, so the intracortical work is offline decoding with limited-data recalibration, the problem closed-loop systems face; the one closed loop (J) puts you in the loop but drives the decoder with simulated neural activity. The project does not show live NHP electrophysiology or fMRI study design. If asked, say so directly, then point to the experimental work you have done: cryo-EM structure work (Structure, 2025), a new Drosophila strain, ALS research at Eigen Bio, and the pre-registered self-experiment here.

**Application answers.** The "exceptional ability" question wants 3 to 4 examples with numbers. Draft them now with brackets and fill them in as phases finish:

1. Built causal GRU and transformer decoders for monkey motor cortex reaching: GRU test R² 0.78 ± 0.01 on hand velocity (5 seeds, excluding the seed used to choose settings; strictly causal, labels at bin ends), against 0.58 for a Wiener filter, 0.43 for a Kalman filter and 0.52 for a no-neural baseline that knows only the target and the go cue, at 30 µs per 20 ms bin on a laptop CPU.
2. Measured decoder robustness: with half the channels silently dead, channel-dropout training kept 68% of the GRU's clean R², against 24% without it and 47% for a Kalman filter; \[method\] recovered \[Z\]% of the cross-day drop using \[W\]% of the recalibration data; ranked \[N\] on the FALCON M2 benchmark.
3. Quantified how connectome reconstruction errors propagate into whole-brain fly emulation across 148 perturbations on three connectomes; identified neurotransmitter mislabels at about 12% of neurons as the binding constraint.
4. Co-authored a cryo-EM structure paper (Chang et al., Structure, 2025) as a high school intern.

Examples 2 and 3 are the same skill, measuring how input errors propagate through a model of a brain, applied to two very different systems. Say that in the cover letter and in the interview; it is the story nobody else will have.

**Timing.** Apply now, in November. The form takes about an hour and does not depend on the preprint. Lead with examples 1, 3 and 4 (example 1 already has real numbers) and describe example 2 as in progress. Send short updates as results land: channel loss and the delay-period result in late December, drift and FALCON in January. Neuralink hires on a rolling basis, so Summer 2027 slots can fill before a December application; the project still makes the interview stronger whenever it comes.

## Risks and fallbacks

| Risk | How likely | Fallback |
| --- | --- | --- |
| Spreading thin across ten experiments | High | The spine (A, D, E) and its figures come first; every other experiment has a cut line in the phase plan |
| Laptop disk fills (000688, speech data and NSD together) | High | External drive before speech, NSD or other monkeys' full histories; run speech and NSD in Colab with data on Google Drive |
| `lfads-torch` setup or training fights you | Medium | GPFA from `elephant` or PCA plus a GRU on the PCs; the dynamics figure still gets made |
| Cross-day sessions in 000688 have very different units | High; that is the point | Work in latent space (PCA to a fixed dimension) for the alignment fixes; decoders that need fixed inputs get retrained only in the upper-bound condition |
| Foundation model code is hard to adapt to 000688 | Medium | Use whichever of NDT3 or POYO+ installs cleanly; if neither does in two days, report the GRU with dropout as the best robust decoder |
| Speech decoding needs more GPU time than free tiers give | Medium | Colab Pro for a month; start from the Brain-to-Text baseline code; cut the LLM rescoring before the decoder |
| NSD access or download is slow | Medium | Submit the access form in December; work on one subject's visual cortex only |
| Webcam hand tracking too jittery for smooth cursor control | Medium | Smooth the tracked position and start with one axis; the fixed-versus-adaptive comparison still holds with coarse control |
| FALCON harness or EvalAI submission takes too long | Medium | Report the local FALCON score from their evaluation code and submit later |
| Fly preprint runs into December | Medium | Phase 2 is the easiest to compress; the application is already out, so a slip only delays an update |

The one risk with no fallback is not finishing. A finished spine (A, D, E) with its figures beats all ten experiments done at 80%.

## Sources

- [FALCON datasets page](https://snel-repo.github.io/falcon/datasets), [FALCON overview](https://snel-repo.github.io/falcon), [FALCON paper, bioRxiv 2024](https://www.biorxiv.org/content/10.1101/2024.09.15.613126v2), [EvalAI challenge](https://eval.ai/web/challenges/challenge-page/2319/overview), [falcon-challenge codepack](https://github.com/snel-repo/falcon-challenge)
- [DANDI 000688: long-term motor and premotor recordings during reaching in monkeys](https://dandiarchive.org/dandiset/000688); the data behind Gallego et al., Nature Neuroscience 2020, and Safaie et al., Nature 2023
- [Neural Latents Benchmark datasets](https://neurallatents.github.io/datasets), [nlb\_tools repo](https://github.com/neurallatents/nlb_tools) (notes the test labels became public in January 2026 with the end of the EvalAI challenge)
- [Neuralink careers](https://neuralink.com/careers/#open-roles), [Neuroengineer Intern posting](https://neuralink.com/careers/apply?gh_jid=7483748003)
- [DANDI 000127: Area2\_Bump](https://dandiarchive.org/dandiset/000127); [Neural Latents Benchmark '21 paper](https://arxiv.org/pdf/2109.04463)
- [Card et al. 2024 speech neuroprosthesis data on Dryad](https://datadryad.org/stash/dataset/doi:10.5061/dryad.dncjsxm85); [Brain-to-Text '25 overview](https://uw-madison-datascience.github.io/ML-X-Nexus/Projects/ML-Marathon/Brain-to-Text.html)
- [Natural Scenes Dataset on the AWS Registry of Open Data](https://registry.opendata.aws/nsd)
- [A Generalist Intracortical Motor Decoder (NDT3), bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.02.02.634313.full.pdf); [NDT3 on Hugging Face](https://huggingface.co/joel99/ndt3/blob/main/README.md?code=true); [POYO+ in torch\_brain](https://torch-brain.readthedocs.io/en/stable/_modules/torch_brain/models/poyo_plus.html)
- [Cunningham et al. 2011, J Neurophysiol](https://pesquisa.bvsalud.org/portal/resource/es/mdl-20943945)
- The original analysis this plan builds on: Neuroengineer Side Project: Decoding Under Channel Loss (your earlier doc)
