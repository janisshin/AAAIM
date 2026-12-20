# Proposed goals.md updates

Under Phase 3E.1, mark the offline ablation complete. Record the verified A0 reproduction, identical BM25
scores and rankings, and the reduction from 421 to 41 truncated validation queries. Note that fused validation
Recall@10 changed from 950/969 to 949/969. Keep the published Phase 3E.1 branch artifacts as the source.

Under Phase 3E.2, mark the matched training and offline evaluation complete. Report T3 selected epoch 1,
validation fused Recall@10 950/969, cluster macro 88.34%,
and May–Sershen fused Recall@1 15/15 and Recall@10 15/15.
Record the recommended configuration and repeated validation use. Preserve the held-out seal.
Recommend retaining the production Phase 3B weights, with identifier-free P1 and identifier-free Q2 as the
integration candidate. Record the positive Top-1 results and the cluster concentration and no-EC sensitivity
that limit the case for replacing the checkpoint.

Set Phase 3E.3 selector evidence enrichment as the next experimental task after review. Keep live selection behind
its existing separate execution approval and budget.
