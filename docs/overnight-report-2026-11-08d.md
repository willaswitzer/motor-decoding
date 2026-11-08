# Overnight report — 2026-11-08 (d): bin-end reruns complete; verdicts unchanged

**Outcome: all three reruns completed on bin-end labels. Both verdicts are unchanged:** H1 is supported and H2 is not supported. The full test suite passed before the reruns and after each one (70/70 every time). The template baseline was not run; it waits for your review.

## 1. Sequence and commits

| commit | what |
|---|---|
| `722e58a` | Everything that was waiting: the bin-end `data.py` (unfrozen once under rule 11, then re-frozen), the archive (1,514 bin-center rows to `results/archive_bin_center.csv`), the real-pipeline causality gate using option (a), the self-contained wiring tests, the quick-mode model-cache fix, the determinism Finding, and notebook item 32 plus the open question. This was committed **before** the final suite run, because `test_quick_isolation` tests HEAD; the suite then passed on this commit, 70/70. |
| `aa024b3` | `checks/rerun_bin_end.sh`, the driver, committed before launch. |
| `037c8c4` | Experiment A on bin-end labels, seeds 1–5. The driver committed it. |
| `f919cce` | Random channel loss on bin-end labels. H1 unchanged. The driver committed it. |
| `4eff1a2` | Structured channel loss on bin-end labels. H2 unchanged. The driver committed it. |
| this commit | The label-fix decision-log entry, `checks/compare_label_regimes.py`, the notebook update, and this report. |

**Driver log** (`scratch/rerun_bin_end/driver.log`):

- A: 04:27–04:34. Trained 10 plain deep models.
- random: 04:39–05:00. Trained 10 dropout models.
- structured: 05:05–05:46. Trained 0 models.
- A full suite after each run: 70 passed (rule 12).
- All done at 05:51.

The cache now holds 20 models and their 20 sidecars. `data.py` is read-only.

## 2. Verdicts (bin-end, seeds 1–5)

**H1 supported, all three parts:**

- Clean R² minus Kalman's: GRU +0.347 (2·SE 0.012); Transformer +0.295 (0.025).
- Kept fraction at 50% zeroed loss, minus Kalman's: GRU −0.230 (0.114); Transformer −0.247 (0.135); GRU+dropout +0.202 (0.100); Transformer+dropout +0.173 (0.087).
- Secondary measures, with no verdict: absolute drop minus Kalman's is GRU +0.362, Transformer +0.334, GRU+dropout +0.025, Transformer+dropout +0.026. In imputed mode, kept fraction minus Kalman's is GRU −0.033 (0.030), Transformer −0.054 (0.048), GRU+dropout +0.061, Transformer+dropout +0.065.

**H2 not supported (0/6 decoders):**

- Zeroed mode, same-array control: positive banks per decoder are Wiener 2/6, Kalman 1/6, GRU 1/6, GRU+dropout 1/6, Transformer 0/6, Transformer+dropout 0/6.
- The largest effect is Wiener M1-B, +0.111 (2·SE 0.046).
- Every deep-decoder effect is at most +0.055 (GRU M1-B, below its 0.091 threshold). ~~Only one clears 2·SE: GRU+dropout M1-B, +0.049 (0.044).~~ **[corrected 2026-11-08, audit finding 5: Two deep-decoder banks clear their 2·SE threshold: GRU PMd-C (+0.021, 2·SE 0.013) and GRU+dropout M1-B (+0.049, 0.044).]**

## 3. Per-seed comparison, old vs new

Old is bin-center; new is bin-end. Source: `checks/compare_label_regimes.py`.

**Experiment A, clean test R²:**

| decoder | seed | old | new | change |
|---|---|---|---|---|
| Wiener | — | 0.5820 | 0.5779 | −0.0041 |
| Kalman | — | 0.4313 | 0.4285 | −0.0028 |
| GRU | 1 / 2 / 3 / 4 / 5 | 0.7657 / 0.7856 / 0.7770 / 0.7617 / 0.7797* | 0.7870 / 0.7822 / 0.7801 / 0.7534 / 0.7766 | +0.021 / −0.003 / +0.003 / −0.008 / −0.003 |
| Transformer | 1 / 2 / 3 / 4 / 5 | 0.6930 / 0.6856 / 0.7351 / 0.7174 / 0.7155* | 0.7038 / 0.6850 / 0.7379 / 0.7553 / 0.7365 | +0.011 / −0.001 / +0.003 / +0.038 / +0.021 |

\*Seed 5 had no old Experiment A row. Its old value comes from channel_loss_random's clean row, which is the same model.

**Headline, mean ± SD over seeds 1–5:**

- GRU: 0.774 → **0.776 ± 0.013**
- Transformer: 0.709 → **0.724 ± 0.029**
- Wiener: 0.582 → **0.578**
- Kalman: 0.431 → **0.429**

The ranking GRU > Transformer > Wiener > Kalman is unchanged.

**Random channel loss, mean change new − old over seeds 1–5:**

| decoder | clean | 50% zeroed | 50% imputed |
|---|---|---|---|
| Wiener | −0.0041 | −0.0028 | −0.0026 |
| Kalman | −0.0028 | −0.0014 | −0.0012 |
| GRU | +0.0019 | −0.0023 | +0.0015 |
| GRU+dropout | −0.0033 | −0.0061 | −0.0045 |
| Transformer | +0.0144 | −0.0118 | +0.0127 |
| Transformer+dropout | −0.0020 | −0.0019 | −0.0029 |

The per-seed values are in `scratch/compare_label_regimes.out`, or regenerate them with the script.

**Interpretation:**

- The linear decoders have no training noise. They show the true cost of removing the future spikes: 0.003–0.004 R².
- Every deep model was retrained, so its change mixes the label effect with seed variance.
  - The dropout models drop slightly and consistently: GRU+dropout on all 5 seeds, Transformer+dropout on 4 of 5, with one tied.
  - The plain models change in mixed directions. For example, Transformer seed 1 at 50% zeroed went from 0.174 to 0.090, while seed 4 went from 0.172 to 0.201.
- There is no evidence that the deep decoders exploited the 10 ms of future spikes more than the linear ones.

## 4. Flags for you

1. **The application text quotes GRU 0.78 ± 0.01.** On bin-end labels, seeds 1–5, it is **0.776 ± 0.013**. To two decimals that is 0.78 ± 0.01, so the quoted figure still holds at that precision; to three decimals it is 0.776 ± 0.013. On bin-center labels, seeds 1–5, it was 0.774 ± 0.010. (Notebook item 8, marked FLAG.)
2. **Some findings logged earlier describe the archived bin-center rows.** These are the H1 and H2 Findings, the raw-bin Finding, and the dropout imputed-vs-zeroed Finding. They are still accurate for those rows. The bin-end numbers above support the same conclusions. The decision log is append-only, so I have not edited them. New bin-end Findings for H1 and H2 are drafted in section 5.
3. **Not rerun on bin-end labels:** the raw-bin sensitivity check (`results/raw_input_sensitivity.csv` is bin-center). The figures in `figures/` for channel loss are now bin-end; the baselines figures are still bin-center. `figures/baselines_*.png` predate the regime change and come from the original selection scripts.
4. **The 2 warnings in each suite run** come from tests that exercise empty or degenerate data on purpose. They were not investigated further tonight.

## 5. Decision-log drafts (not written; for your approval)

> ## 2026-11-08 — Finding: H1 supported on bin-end labels (seeds 1–5)
> - **Decision:** All three parts hold against the PVA Kalman. Clean R²: GRU +0.347 (2·SE 0.012), Transformer +0.295 (0.025). Kept fraction at 50% zeroed: GRU −0.230 (0.114), Transformer −0.247 (0.135), GRU+dropout +0.202 (0.100), Transformer+dropout +0.173 (0.087). The verdict and the sizes match the bin-center result.
> - **Alternatives:** Not applicable (result).
> - **Rationale:** Same pre-set rule (entry "H1 decision rule"), now on strictly causal labels. Headline clean R², seeds 1–5: GRU 0.776 ± 0.013, Transformer 0.724 ± 0.029.
> - **Reference:** `results/channel_loss_random_h1.csv`; `results.csv` experiment `channel_loss_random`, commit f919cce.
> - **Revisit if:** the bootstrap CIs (item 11) or electrode-level loss (item 16) disagree.

> ## 2026-11-08 — Finding: H2 not supported on bin-end labels
> - **Decision:** 0 of 6 decoders have at least 5 of 6 banks above 2 SE against the same-array control in zeroed mode. The largest effect is Wiener M1-B, +0.111. Every deep-decoder effect is at most +0.055; ~~only GRU+dropout M1-B (+0.049, 2·SE 0.044) clears its threshold~~ **[corrected: Two deep-decoder banks clear their 2·SE threshold: GRU PMd-C (+0.021, 2·SE 0.013) and GRU+dropout M1-B (+0.049, 0.044).]**
> - **Alternatives:** Not applicable (result).
> - **Rationale:** Same pre-set rule (entry "H2 decision rule"); the result and the connector-bank caveat match the bin-center Finding.
> - **Reference:** `results/channel_loss_structured_h2.csv`; `results.csv` experiment `channel_loss_structured`, commit 4eff1a2.
> - **Revisit if:** electrode-level loss (item 16) or another session shows within-array effects.

## 6. Waiting on you

- **The template baseline**: code `0f9acab`, the rule in `8ef14d7`. It is ready to run on bin-end labels once you have reviewed the checkpoint.
- **The two Finding drafts above.**
- **The application number** (flag 1).
