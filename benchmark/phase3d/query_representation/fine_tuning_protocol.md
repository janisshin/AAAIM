# Proposed Phase 3D.7c training protocol

The 3,497 permitted training reactions span 21 clusters. The earlier
training pipeline had 3,466 catalog-positive rows. Use the existing cluster
assignments and regenerate the usable count after applying the fixed
partition. The label-free proposed split assigns 732 reactions in four
whole clusters to internal development and 2,765 reactions in 17 clusters
to fit. One development cluster contains 702 reactions, so report
cluster-macro and the canonical-enriched subset alongside micro results.
The 969 validation reactions remain outside fitting, mining for training
and checkpoint selection.
[Proposed cluster split](proposed_training_split.json)

Initialize from the verified Phase 3B selected epoch-1 weights and
tokenizer. Evaluate this checkpoint under Q2 before training and retain
its Q1 predictions as the current-representation control. Start a fresh
optimizer and schedule. Keep the original document template and 256-token
limit. Use all accepted, cataloged reaction IDs as positives. Keep
explicit negatives disjoint from positives and exclude EC/KO sibling
reactions under the existing ambiguous-negative policy.

Reuse the initial BM25 hard-negative lists where the original mining
query, catalog and eligibility match byte for byte. Changing only the
dense serialization does not invalidate a fixed lexical negative set.
Verify the fit/dev split and mining provenance first, and regenerate
lists whose source identities differ or if dense negatives are
introduced in a separately reviewed extension. Keep the seeded random
negative rule fixed.

The historical recipe used multi-positive contrastive log-sum-exp loss
with temperature 0.02, two lexical hard negatives and one seeded random
negative, AdamW at 2 × 10⁻⁵, physical batch size 4, accumulation 2,
mixed precision, norm clipping at 1.0, and 10% warmup over three epochs.
These settings are an initial replication recipe. Recompute steps from
the usable fit rows. Compare epoch 0 against the prespecified checkpoints
using internal development fused Recall@10 under fixed P1 BM25 as the
primary criterion. Use cluster-macro Recall@10, dense MRR and reference
losses as secondary criteria with deterministic ties favoring the earlier
checkpoint. Report P0 as the conservative control. Freeze the choice
before evaluating the external validation split.

Re-encode all 12,312 catalog documents with each compared checkpoint
whose weights changed. Preserve checkpoint, tokenizer, query, catalog
and matrix hashes. The historical three-epoch run on an RTX 3070 took
202 seconds for training and 62 seconds for ranking, with approximately
2.1 GiB peak allocated and 2.2 GiB peak reserved VRAM. With 2,765 fit
rows, similar hardware and batch settings, plan on minutes per run and
roughly 3–4 GiB available VRAM for headroom. This phase measured CPU
retrieval and did not execute training or GPU profiling.
