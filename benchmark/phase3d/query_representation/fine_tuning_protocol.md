# Proposed Phase 3D.7c training protocol

**Superseded for execution.** The user subsequently chose the original
3,497-reaction training and 969-reaction validation partitions.
See the [frozen execution protocol](fine_tuning/training_protocol.md).
The preliminary split proposal below is retained for traceability.

Revised after the [split and checkpoint audit](training_split_audit/README.md).
The original Phase 3D.7b protocol is preserved at commit `9543c3e`, and its
original 732-row development assignment remains in
[proposed_training_split.json](proposed_training_split.json).

### Population and initialization

Use the proposed 13 fit clusters (1,771 assigned, 1,743 catalog-positive)
and eight internal development clusters (1,726 assigned, 1,723 catalog-positive).
Development includes two long-query clusters. Its largest cluster
accounts for 45.9% of its reactions, compared with 95.9% in the first
proposal. It consumes 49.7% of all usable examples, above the initial
15–25% preference, and retains 661 canonical-enriched examples in fit.
[Recommended split](training_split_audit/recommended_training_split.json)

Initialize the Q1 and Q2 arms independently from the same original
pretrained `BAAI/bge-small-en-v1.5` revision
`5e62ea33e012fda8c02802b906664c915ebd1bb1`, using the audited local cache.
Q2 is the compact candidate. Q1 is the appended comparator. Use a fresh
optimizer and schedule in both arms. Keep the Phase 3B selected epoch-1
checkpoint as a frozen Q1/Q2 operational comparator. It previously
trained on 1,723 of the proposed internal development reactions.
[Initialization recommendation](training_split_audit/initialization_recommendation.md)

### Examples and training

Use all accepted cataloged reaction IDs as positives. Construct one
shared fit-only set of explicit negatives for both representations.
Reuse historical fit-query negatives only after demonstrating that
the fixed lexical mining query, catalog, exclusions and seed reproduce
the recorded choices for that query. Regenerate changed lists from fit
queries only. Exclude accepted positives and ambiguous EC/KO siblings
for each query. Do not use development or external validation queries
or labels in training negative mining. Catalog documents may still
overlap across partitions.

Keep the original document template and 256-token budget. Start from the
historical multi-positive contrastive log-sum-exp objective with
temperature 0.02, two BM25 negatives and one seeded random negative,
AdamW at 2 × 10⁻⁵, physical batch size 4, accumulation 2, mixed
precision, norm clipping at 1.0 and 10% warmup. Run at most three
epochs per arm and recompute the schedule for 1,743 usable fit rows.

### Checkpoint selection and reporting

Include epoch 0 and rank checkpoints by cluster-macro fused Recall@10
under P1. Break ties by fewer losses against the same arm's epoch 0,
then reaction-micro fused Recall@10, dense MRR and earlier epoch.
Report per-cluster, canonical-enriched and truncated cases, dense
Recall@10 and P0 sensitivity. Re-encode all 12,312 catalog documents
for each checkpoint with changed weights. Pin the weights, tokenizer,
queries, catalog and document-matrix hashes.
[Detailed selection policy](training_split_audit/checkpoint_selection_policy.md)

Freeze selections before evaluating the 969 external validation
reactions. They were used in historical Phase 3B checkpoint selection
and Phase 3D.7b representation comparison. They remain outside this
phase's partition construction, fit, mining and checkpoint selection.
The held-out split remains the final independent evaluation.

The historical RTX 3070 three-epoch run used 3,466 usable training
examples, 202 seconds for training and 62 seconds for ranking, and
roughly 2.1 GiB allocated / 2.2 GiB reserved peak VRAM. Plan for
minutes per arm and 3–4 GiB available VRAM with comparable settings.
Runtime varies with the larger internal ranking population and
document re-encoding. No training or GPU dry run was performed in
the audit.
