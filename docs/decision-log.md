# Decision log — motor-decoding

Append-only. Format: research-standards §4. Phase letters follow the mapping in `docs/research-manifest.md`.

## 2026-11-07 — Finding: dropout-trained decoders do worse with imputed channels than zeroed ones
- **Decision:** At 50% random loss, GRU+dropout scores R² 0.47 with imputed dead channels and 0.51 with zeroed ones. Transformer+dropout scores 0.44 imputed and 0.46 zeroed. Plain GRU and plain Transformer show the reverse: imputation helps them.
- **Alternatives:** Not applicable (result).
- **Rationale:** Channel-dropout training sets dead channels to zero spikes. A channel filled with its training mean is therefore unlike any input seen in training. This cause is likely but not tested. Working rule: train for the failure mode you expect at deployment.
- **Reference:** `results.csv`, experiment `channel_loss_random`, commit 18ea999 (script `experiments/channel_loss_random.py`).
- **Revisit if:** a decoder trained with mean-imputed dropout does not reverse the gap.
