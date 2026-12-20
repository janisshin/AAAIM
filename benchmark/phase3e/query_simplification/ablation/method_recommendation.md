# Recommendation

Use P1 without ChEBI as the shared lexical arm in Phase 3E.2. The BM25 audit found
0 indexed accessions, 0 queries with score changes and
0 with Top-10 order changes after removal.

Identifier-free Q2 yielded 380 fewer truncated validation queries and
15 additional fully visible canonical names. With the existing encoder, dense Recall@10
changed by +0.52 pp (paired 95% interval -2.00 pp to +1.37 pp).
Fused Recall@10 changed by -0.10 pp reaction-micro and -0.11 pp cluster-macro. The corresponding
95% intervals were -0.75 pp to +0.00 pp and -0.32 pp to +0.00 pp.
Cluster-macro recall improved in 0 clusters and fell in 1.
The per-reference losses in reaction_regressions.csv are the prespecified regression cases to carry into Phase 3E.2.
Keep production P1/Q2 pending that review.

## Proposed matched Phase 3E.2 protocol

Start the original-Q2 and identifier-free-Q2 arms from the same pinned BGE-small-en-v1.5 initialization.
Use the frozen 3,466 catalog-positive training pairs from 3,497 training reactions, identical example order and
negative draws (two BM25 hard and one random). Match Phase 3D.7c with physical batch 4, accumulation 2, learning
rate 2e-5, seed 20260909, temperature .02, clipping 1.0, 131 warmup steps and 434 optimizer steps per epoch for three
epochs. Keep the 256-token limit and the archived mixed-precision training configuration. Generate matching document
embeddings per checkpoint and compare all epochs including epoch 0. Reuse the same lexical query, catalog,
RRF and frozen validation selection hierarchy. Freeze rankings before scoring. Retain A0 and the Phase 3E.1
identifier-free arm as off-the-shelf comparators.

The archived Q2_epoch2 passed a SHA-256 check, strict model-state load and local
tokenizer forward pass. Its checkpoint-matched document matrix also passed checksum, shape and finite-value checks.
Re-score the comparator with the shared lexical variant and matched evaluation settings as needed.
