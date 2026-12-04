# Frozen Phase 3D.7c execution protocol

The preliminary split audit at `6f7e453` is preserved. This run uses
the original assigned training population of 3,497 reactions and all
3,466 catalog-positive examples across 21 clusters. The unchanged
969-reaction validation cohort is the checkpoint-selection population.
This cohort previously informed Phase 3B checkpoint and Phase 3D.7b
representation decisions. The 1,350-reaction held-out payloads are
sealed. No additional internal split is used.

Train Q1 and Q2 independently from the original local BGE-small
revision `5e62ea33e012fda8c02802b906664c915ebd1bb1`. Use the frozen
Phase 3D.7b strings and the shared verified historical positive and
negative pairs. Preserve the historical objective, 256-token limit,
seed 20260909, AdamW 2 × 10⁻⁵, gradient clipping 1.0, four examples
per batch, two-batch accumulation, FP16 autocast and scaling, and
10% warmup across 1,302 groups over three epochs. Save epoch zero
and each completed epoch with hashes. Load no validation labels
into the training stage.

Use frozen P1 BM25 as primary and P0 as sensitivity. Compute dense
embeddings for each changed checkpoint over the frozen full catalog.
Use the existing document text, L2-normalized first token pooling,
dot product, Top 100 per component, RRF k=60 and catalog accession
tie-breaking. Use CUDA float32 for matched comparison inference,
with TF32 disabled. One shared matrix is permitted for the identical
independent epoch-zero weights. Phase 3B's frozen selected weights are
also evaluated with Q0, Q1 and Q2. Keep the separately archived
historical lexical baseline separate.

Freeze ranking files before opening validation labels. Choose each
arm's checkpoint independently from epochs 0–3 using the following
unrounded keys in order:

1. Highest P1 cluster-macro fused Recall@10.
2. Fewest P1 fused Top-10 losses against the same arm's epoch zero.
3. Highest P1 reaction-micro fused Recall@10.
4. Highest dense MRR.
5. Earlier epoch.

All 969 validation rows count toward primary metrics. Report a
catalog-positive-only diagnostic, model and cluster macro measures,
paired cluster bootstrap estimates, and the prespecified information
retention and EC strata. May–Sershen remains a development case study
with 15 positives and seven separate no-match rows. No provider calls,
hyperparameter tuning, or production integration are included.
