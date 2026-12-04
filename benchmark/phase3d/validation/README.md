# Phase 3D.5b frozen retrieval evaluation

The original fused baseline reproduced at **923/969 (95.25%) exact Recall@10**. Conservative Hybrid B/A reached **940/969 (97.01%)**, recovering 17 references and retaining all original hits. Metadata-assisted Shared AC and Hybrid BC/A both reached **950/969 (98.04%)**. The EC comparison conditions on existing model-local annotations of uncertain historical provenance.

## Conservative metabolite enrichment

| Configuration | RRF Recall@1 | Recall@5 | Recall@10 | Full MRR | Recovered / lost vs original baseline |
|---|---:|---:|---:|---:|---:|
| Baseline | 87.62% | 93.70% | 95.25% | 0.9036 | 0 / 0 |
| Shared A | 88.75% | 94.94% | 96.80% | 0.9150 | 17 / 2 |
| Shared B | 89.06% | 94.63% | 96.08% | 0.9157 | 8 / 0 |
| Shared AB | 89.47% | 95.05% | 96.80% | 0.9196 | 17 / 2 |
| Hybrid B/A | 89.37% | 95.36% | 97.01% | 0.9199 | 17 / 0 |

Against Shared AB, Hybrid B/A recovered four and lost two (+0.21 percentage points, pointwise cluster-bootstrap 95% interval 0.00 to 1.56). Against the archived baseline, Shared A's +1.55 points had a pointwise 95% interval of +0.12 to +11.75. Hybrid B/A gained in four clusters and lost none at the cluster level. Ten of its 17 additional hits came from the cluster anchored at BIOMD0000000602, and four from the BIOMD0000000042 cluster. All eight gains for Shared B came from the 0602 cluster. See the [paired results](paired_comparisons.csv) and [paired cluster and model results](paired_group_results.csv).

## Metadata-assisted EC enrichment

| Configuration | RRF Recall@1 | Recall@5 | Recall@10 | Full MRR | Recovered / lost vs original baseline |
|---|---:|---:|---:|---:|---:|
| Baseline, reused | 87.62% | 93.70% | 95.25% | 0.9036 | 0 / 0 |
| Shared A, reused | 88.75% | 94.94% | 96.80% | 0.9150 | 17 / 2 |
| Hybrid B/A, reused | 89.37% | 95.36% | 97.01% | 0.9199 | 17 / 0 |
| Shared C | 89.16% | 96.59% | 97.94% | 0.9251 | 27 / 1 |
| Shared AC | 90.20% | 96.90% | 98.04% | 0.9310 | 28 / 1 |
| Hybrid BC/A | 90.30% | 96.49% | 98.04% | 0.9317 | 29 / 2 |

Shared C gained +2.68 points against Baseline (pointwise 95% interval +0.47 to +15.43). Shared AC recovered 14 and lost two against Shared A (+1.24 points, +0.29 to +6.41). Hybrid BC/A recovered 13 and lost three against Hybrid B/A (+1.03 points, 0.00 to +5.38). Between Hybrid BC/A and Shared AC, one recovery and one loss cancel out (0.00 points, −0.77 to +0.50). Shared AC gained in eight of 12 clusters relative to the original baseline and lost in one. The 0602 and 0042 clusters supplied 18 of its 27 net gains. Model and cluster macro results are available alongside reaction-micro results.

Associations and labels come from the existing model inputs under the approved evidence policy. Native model records verified **934 validation reactions** with supplied EC claims, all classified as uncertain. No target-derived claim was confirmed by the available evidence. A separate label-gated evaluator joined permitted references only after candidate freeze. The full validation denominator contains 10 rows with no accepted reference in the frozen catalog. All valid exact reference IDs were considered for each row. A 163-row pilot report is included as secondary evidence. The 3,497 train keys were checked for development scope and metadata integrity, with one synthetic-prefix rendering check per training cluster. They were not scored as a generalization set.

## Baseline and ranking artifacts

The isolated preflight reconstructed all 969 query strings, verified asset digests, reproduced every archived BM25 top-100 ranking, reconstructed all archived RRF permutations from both archived components, and reproduced the historical metrics at the reported precision. The fresh CPU/float32 diagnostic reproduced 925 of 969 dense top-ten orders and 940 of 969 fused top-ten orders. No original Top-10 reference outcome changed for any method in that diagnostic. Historical dense rankings used CUDA autocast float16. Backend and precision are plausible sources of the order drift. The frozen evaluation preserves archived component prefixes for unchanged historical reaction queries and uses fresh CPU ranks for newly enriched queries. Component ranks beyond the archival cutoff use the remaining fresh CPU ordering. The full-catalog RRF tail keeps identifier ordering for zero-score candidates. [Baseline verification](baseline_verification.json) · [Provenance](provenance.json) · [Frozen EC ledger](ec_provenance_ledger.csv)

Query and ranking inputs are in [queries.jsonl.gz](queries.jsonl.gz), [rankings.npz](rankings.npz), and [ranking_index.jsonl.gz](ranking_index.jsonl.gz). The NPZ stores one ordered array of KEGG IDs and arrays of zero-indexed catalog positions for BM25, dense and RRF. The matching JSONL index gives each reaction/configuration's ranking row in each array. All byte-identical component query texts had identical top-100 orders, including archived repeats across reactions. [Ranking freeze and checksums](ranking_freeze.json) pins the artifacts used for the label join. [Run configuration](config.json)

The measured ranking stage used the verified local CPU embeddings. Baseline component checks took about 49 seconds total for 951 distinct queries per component. New BM25 and dense ranking took about 28 and 30 seconds for 1,317 and 1,285 distinct queries, respectively. Unique fusion pairs took about 3 seconds. Startup was about six seconds. The candidate freeze was written about two minutes after configuration freeze on this machine with the embedding cache. See [runtime measurements](runtime_analysis.csv) and [query lengths and truncation](query_length_analysis.csv).

## Results and reproduction

- [Metrics, including the pilot](metrics.csv), [reaction results](reaction_level_results.csv), [model results](model_level_results.csv), [cluster results](cluster_level_results.csv), and [stratified results](stratified_results.csv).
- [Paired reaction changes](paired_reaction_results.csv), [top-ten component and fusion transitions](fusion_transitions.csv), and [cluster bootstrap intervals](statistical_uncertainty.json).
- [EC and fusion error analysis](error_analysis.md) and [method recommendation](method_recommendation.md).
- PNG and editable SVG figures for [Recall@10](figures/recall_at_10.svg), [early ranks](figures/early_ranks.svg), [paired transitions](figures/paired_recoveries_losses.svg), [cluster changes](figures/cluster_changes.svg), and [query enrichment coverage](figures/conditional_coverage.svg).

From repository root, use the local AAAIM Python environment. The same verified encoder and document cache used in this run are required.

```powershell
$exp = 'benchmark/phase3d/validation'
& .\aaaim\Scripts\python.exe "$exp/run.py"
& .\aaaim\Scripts\python.exe "$exp/evaluate.py"
& .\aaaim\Scripts\python.exe "$exp/figures.py"
& .\aaaim\Scripts\python.exe -m unittest discover -s $exp -v
```
