# Runtime, memory and restoration

Training used the existing NVIDIA RTX 3070 CUDA 12.8 stack with FP16
autocast and gradient scaling. Both arms used the historical seed.
The initial weight state digests match. Optimizers and schedulers
started fresh. CUDA/cuDNN kernels can vary across drivers or library
versions. Fixed seeds and deterministic cuDNN settings do not
establish bit-identical reruns across environments.

| Arm | Training seconds | Peak allocated VRAM | Peak reserved VRAM | Updates | Skips |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 | 199.8 | 2.09 GiB | 2.22 GiB | 1302 | 0 |
| Q2 | 200.3 | 2.09 GiB | 2.24 GiB | 1302 | 0 |

The [optimizer update log](optimizer_updates.csv) records the executed
learning-rate trajectory, loss and skipped-update indicator per group.

### Matched inference

| Checkpoint | Documents (s) | Query encoding (s) | Score and sort (s) | Peak allocated VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: |
| epoch0_shared | 20.33 | 3.55 | 1.29 | 0.44 |
| Q1_epoch1 | 20.10 | 1.59 | 0.66 | 0.44 |
| Q1_epoch2 | 20.08 | 1.59 | 0.64 | 0.44 |
| Q1_epoch3 | 20.21 | 1.59 | 0.65 | 0.44 |
| Q2_epoch1 | 20.20 | 1.55 | 0.68 | 0.44 |
| Q2_epoch2 | 20.23 | 1.55 | 0.63 | 0.44 |
| Q2_epoch3 | 20.96 | 1.57 | 0.64 | 0.44 |
| phase3b | 20.58 | 4.75 | 1.90 | 0.44 |

Ranking process peak CPU working set was 1.83 GiB.
Fused scoring peaked at 1.54 GiB. These process-level
measurements include libraries and archive buffers.

The frozen Phase 3B entry encodes three representations and the
shared epoch-zero entry encodes two. Trained entries encode one each.
These timings exclude lexical reranking because BM25 results are reused.
Each checkpoint's matrix contains 12,312 × 384 float32 vectors
(18,911,360 bytes including the NumPy header).
Epoch-zero checkpoint files are 133,521,432 bytes and completed
checkpoint files are approximately 399,385,639 bytes with
optimizer and scheduler state. Encoder architecture and width are unchanged.

### Restore and verify

Use the checkpoint path in [checkpoint_manifest.json](checkpoint_manifest.json)
and verify SHA-256 before loading. Reconstruct the BGE architecture and tokenizer
from the hashed original local snapshot in [training_config.json](training_config.json).
Load the verified checkpoint's model_state on CPU through torch.load with
weights_only=True and then set eval mode. For a matched replay, use the
document matrix with the same checkpoint hash in
[candidate_freeze.json](candidate_freeze.json). Verify its file checksum
and the separate dense order checksums. To regenerate these files, run
rank.py against the verified checkpoints. The historical best checkpoint
path appears in the earlier provenance audit.

Production adoption in Phase 3D.8 would package a verified weights-only
encoder, pin its archive and manifest hashes, and key ranking and vector
caches by weights, tokenizer, catalog, backend and query template. The
provider response cache still requires exact request identity when
rankings change. No production migration was performed.
