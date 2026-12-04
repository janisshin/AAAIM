# Prespecified internal checkpoint selection

Use P1 BM25 with unchanged lexical and RRF settings. Compare epoch 0
and the prespecified training epochs for each arm on the same 1,723
usable internal-development reactions. Freeze rankings before joining
the internal development references. Select using these exact criteria
in order:

1. Highest **cluster-macro fused Recall@10**, weighting each of the eight development clusters equally.
2. Fewest fused Top-10 references lost from that arm's epoch 0.
3. Highest reaction-micro fused Recall@10.
4. Highest dense MRR.
5. Earliest epoch, including epoch 0.

Use unrounded scores for comparisons. Reaction-micro remains valuable
for reporting aggregate behavior, but the two long clusters account
for 86.6% of development rows. A micro-only hierarchy would largely
measure those two sources. Cluster-macro guards against that while
allowing small clusters to influence selection. Report the per-cluster
counts so readers can see where a few reactions drive a change.

Report dense Recall@10 and dense MRR, fused Top-10 recovery and loss
counts, and performance on canonical-enriched and Q2-truncated
reactions alongside the selection score. The canonical-enriched
subset is predeclared from the Q2 evidence and applied to both arms.
Report P0 as a conservative sensitivity comparison. These diagnostics
do not change the hierarchy. Freeze the checkpoint choices before
evaluating the 969 external validation reactions. Training, negative
mining and checkpoint selection use no external validation or held-out
payloads.
