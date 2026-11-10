# Report, 2026-11-10 (e): item 18, parameters and multiply-adds per 20 ms step

Code eb896a0, results e691813 (`results/params_macs.csv`, `results/params_macs.json`). Descriptive; no verdict. Monkey M, day 0 models (all cached; Wiener and Kalman refit at Experiment A settings).

## Limits first
- **Definitions** (fixed before running):
  - MACs are multiply-adds inside matrix products for one online step (one new 20 ms bin), as each decoder is implemented. FLOPs ≈ 2 × MACs.
  - Elementwise work is excluded: z-scoring, biases, nonlinearities, layer norms, softmax and the causal mask.
  - Parameters are the weights used at inference. Normalization constants are listed separately.
- **Latency is one machine:** Apple M3 (8 cores), macOS 15.0, Python 3.12.1, torch 2.15.0, numpy 2.5.4; single-threaded (torch threads 1, BLAS thread variables 1); batch of one. Machine load was not controlled. One GRU+augmented repeat reached 44.7 µs (an outlier; the median is 26.0 µs).
- **Offline, not on-device:** timings are CPU timings on a laptop, not on an implant or embedded processor.
- **Gate passed:** every analytic count equals the counted one, for all 18 rows (all variants, both unit pools). Deep parameters were counted on every seed's loaded model. MACs were counted with torch's FLOP counter over each decoder's own `predict` (200 bins). The transformer's fused attention fast path was switched off for counting, and its output was checked to equal the fast path's. Wiener and Kalman MACs were counted with a counting array substituted into their own `predict`.

## Per decoder (100 units)

| Decoder | Architecture | Parameters | Normalization constants | MACs per step | Latency per step, median (range) | Committed latency (aa024b3) |
|---|---|---|---|---|---|---|
| Kalman | steady state, PVA (6 states) | 642 | 200 | 636 | 1.9 µs (1.9–1.9) | 1.97 µs |
| Wiener | 40 lags | 8,002 | 8,000 | 8,000 | 7.8 µs (7.8–8.3) | 7.93 µs |
| GRU (plain and every training variant) | hidden 256, 1 layer | 275,458 | 204 | 273,920 | 25.5–26.0 µs | 29.37 µs |
| Transformer (plain and +dropout) | d 64, 2 layers, 4 heads, window 50, FF 128 | 76,866 | 204 | 4,243,200 | 237.6 µs (plain), 246.0 µs (+dropout) | 233.15 µs |

**Training variants change nothing at inference.** Channel dropout at 0.25, 0.5, 0.75 and 0.9, and corruption-augmented training, act during training only. Every GRU variant has the same 275,458 parameters and 273,920 MACs, and the same latency to within timing noise (25.5–26.0 µs medians). The same holds for the Transformer and Transformer+dropout.

**Rule 13 (92 units):**
- Wiener: 7,362 parameters, 7,360 MACs, 7.6 µs.
- Kalman: 594 parameters, 588 MACs, 2.0 µs.
- GRU, every variant: 269,314 parameters, 267,776 MACs, 25.1–25.7 µs.
- No Transformer line (no deduplicated model).

## Reading (descriptive)
- **Every decoder fits a 20 ms bin easily on this CPU.** The slowest, the Transformer, uses about 1.2% of the bin (0.24 ms).
- **The Transformer has the fewest parameters of the deep decoders but the most compute:** 15× the GRU's MACs with 28% of its parameters. As implemented it recomputes its whole 50-bin window at every step.
  - Streaming with a key-value cache would need about 84,864 MACs per step (analytic only; not implemented or verified), about 50× fewer.
  - Its latency is about 9× the GRU's rather than 15×, consistent with batched window matmuls being more efficient per MAC than the GRU's single-vector step.
- **Rates and memory, as arithmetic only** (not a hardware claim; Willa, 2026-11-10):
  - At 50 steps per second (20 ms bins), the GRU needs 273,920 × 50 ≈ 14 million multiply-adds per second (13.7 M).
  - Its 275,458 weights take ≈ 1.1 MB at 4 bytes each (fp32), or ≈ 275 KB at 1 byte each (int8).
  - The int8 figure does not include quantization scales, and nothing about int8 accuracy was tested.
- **Kalman is the cheapest:** about 640 MACs and about 2 µs.
- **Size versus accuracy:** the GRU's accuracy and robustness advantages (claims v16) cost about 430× Kalman's per-step compute. It is still about 26 µs per step.
- **Re-measured latencies agree with the committed ones:**
  - Kalman, Wiener and Transformer: within 2%.
  - GRU: 26.0 vs 29.4 µs. Different session load and library versions are plausible causes; not investigated.
  - The committed rows did not record the CPU. These do.

## Outputs
- `results/params_macs.csv`: per variant and decoder: parameters (analytic and counted), normalization constants, MACs (analytic and counted), the counted ops, the transformer's KV-cache MACs (analytic), and latency median, min and max, next to the committed latency.
- `results/params_macs.json`: machine, library versions, thread settings and the definitions.
