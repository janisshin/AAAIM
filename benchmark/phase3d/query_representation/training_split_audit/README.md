# Phase 3D.7c preliminary split and checkpoint audit

This audit begins at `9543c3e` on
`benchmark/phase3d/query_representation`. It uses the frozen training
assignments, Phase 3D availability and truncation metadata, and the
reconstructed historical Phase 3B training examples. Candidate splits
were designed without retrieval scores or external validation labels.

| Development candidate | Fit usable | Development usable | Dev clusters / models | Largest dev cluster | Canonical enriched dev | Q2-truncated dev |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 2,735 | 731 | 4 / 4 | 95.9% | 58 | 661 |
| Inside 15–25% size band | 2,600 | 866 | 12 / 18 | 70.0% | 787 | 84 |
| Smaller and balanced | 3,186 | 280 | 11 / 17 | 22.5% | 213 | 0 |
| **Two long-query clusters** | **1,743** | **1,723** | **8 / 13** | **45.9%** | **205** | **1,403** |

The original rule required four complete clusters and minimized the
combined difference from 20% of the reaction count and 20% of the
canonical-enriched count. It had no cluster-concentration penalty.
Seventeen clusters have 63 reactions or fewer and together have just
349 reactions. The 702-row cluster brought development close to the
size target, leaving three small clusters to fill the remainder. Its
development set has a median Q2 length of 442 tokens and 7.9%
canonical-name coverage. The full training medians and proportions
are 229 tokens and 24.8% respectively. The original development
population was heavily shifted toward a single long-query regime.

All 1,539 Q2-truncated training reactions lie in four clusters of
606–1,047 reactions. An approximately 15–25% development split
must include a large cluster, and the smallest large cluster has
606 rows. The two-long-cluster candidate exceeds the preferred size
band while avoiding dependence on a single cluster and preserving
long-query coverage. Smaller and balanced is a valid option for
short reactions, with no direct evidence about truncation behavior.

### Proposed split

Use two long-query clusters plus six smaller clusters in development.
This leaves 1,771 fit reactions, including 1,743 catalog-positive
examples, in 13 clusters. Development contains 1,726 assigned reactions,
including 1,723 usable, in eight clusters. The held-in fit side retains
661 of 866 canonical-enriched training reactions and 136 of 1,539
Q2-truncated reactions. Development is still shifted toward long inputs.
Its median Q2 input is 417 tokens versus 184 in fit. Eligible EC
coverage is 91.6% versus 61.3%, and canonical-name coverage is
11.9% versus 37.3%. The fit/dev imbalance is an explicit trade-off
for sampling two independent long-query clusters. Interpret the
checkpoint decision with both cluster-level and length-stratified results.

The deterministic comparison evaluates four candidates. The size-band
option minimizes the largest dev cluster's share among candidates
with one large cluster and four to eleven small clusters. The smaller
option targets 280 usable reactions among seven to eleven small
clusters, requires at least 80 canonical-enriched rows and caps the
largest share at 30%. The two-long option considers two large clusters
each with at least 50% Q2 truncation plus six small clusters. It
minimizes the largest development cluster share while keeping at least
1,700 usable fit examples, 120 canonical-enriched development examples
and half the canonical-enriched examples in fit. There are no
model or cluster intersections. Reported complexity is the audited
chemical-participant proxy and untruncated Q0/Q2 token distributions.

- [Cluster inventory](cluster_inventory.csv) and [partition profiles and differences](partition_comparison.csv)
- [Candidate clusters](candidate_partitions.json) and [proposed split](recommended_training_split.json)
- [Checkpoint exposure](checkpoint_exposure_audit.md) and [exposure counts](checkpoint_exposure_summary.csv)
- [Initialization](initialization_recommendation.md), [checkpoint-selection policy](checkpoint_selection_policy.md), and [revised training protocol](../fine_tuning_protocol.md)
- [Recorded provenance](provenance.json) and [historical rebuild](historical_rebuild.json)

### Reproduce

From the primary reviewed checkout, use the existing AAAIM environment.
The audit requires the previously cached original snapshot and the
verified local Phase 3B checkpoints to regenerate the provenance record.

```powershell
$audit = 'benchmark/integration_worktrees/phase3d_query_representation/benchmark/phase3d/query_representation/training_split_audit'
& .\aaaim\Scripts\python.exe "$audit/run_audit.py" rebuild .
& .\aaaim\Scripts\python.exe "$audit/run_audit.py" compare .
& .\aaaim\Scripts\python.exe -m pytest "$audit/test_audit.py" -q
```

`rebuild` reconstructs the historical training pairs using the original
BM25, negative-selection code and seeded configuration, with inputs
limited to training. `compare` creates the split and exposure tables
from the verified rebuild and pinned Phase 3D metadata. No weights were
loaded into an encoder, training was not run, and the sealed held-out
payloads were not decoded.
