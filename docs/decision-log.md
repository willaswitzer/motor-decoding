# Decision log — motor-decoding

Append-only. Format: research-standards §4. Phase letters follow the mapping in `docs/research-manifest.md`.

## 2026-11-07 — Finding: dropout-trained decoders do worse with imputed channels than zeroed ones
- **Decision:** At 50% random loss, GRU+dropout scores R² 0.47 with imputed dead channels and 0.51 with zeroed ones. Transformer+dropout scores 0.44 imputed and 0.46 zeroed. Plain GRU and plain Transformer show the reverse: imputation helps them.
- **Alternatives:** Not applicable (result).
- **Rationale:** Channel-dropout training sets dead channels to zero spikes. A channel filled with its training mean is therefore unlike any input seen in training. This cause is likely but not tested. Working rule: train for the failure mode you expect at deployment.
- **Reference:** `results.csv`, experiment `channel_loss_random`, commit 18ea999 (script `experiments/channel_loss_random.py`).
- **Revisit if:** a decoder trained with mean-imputed dropout does not reverse the gap.

## 2026-11-07 — Finding: the silence_units refactor leaves deep-decoder training bit-identical
- **Decision:** Commit bcf3492 moves channel dropout out of `GRUDecoder.fit` into `silence_units`. Short same-seed fits before and after give bit-identical weights. GRU with unit dropout 0.5 matches on 6/6 tensors. GRU without dropout matches on 6/6. Transformer with unit dropout 0.5 matches on 19/19.
- **Alternatives:** Not applicable (result).
- **Rationale:** The check uses synthetic Poisson spikes (3000 bins × 20 units), 3 epochs, seed 0, and `torch.equal` on every `state_dict` tensor. The refactor keeps the same random calls in the same order. So the cached models and the committed baselines and channel_loss_random results still match the current code.
- **Reference:** Commit bcf3492 message. The check script stays untracked in `scratch/refactor_check/`.
- **Revisit if:** `silence_units` or the batch loop in `GRUDecoder.fit` changes again.
