# Cook–Antotate quantitative reaction annotation evaluation

On the 49 transformations with an independently supported KEGG reference, grounded Qwen selection matched **48/49 (97.96%)**. Accepting RRF rank one matched **46/49 (93.88%)** on the same frozen evidence. The paired difference was **+4.08 percentage points**, with three gains and one loss. The two-sided exact McNemar p-value was **0.625**.

## Scope and populations

The primary prediction source was the corrected Phase 3D baseline `cook-antotate-phase3d-reg001-reuse-v1`. The sealed Prompt 14B.2 reference CSV and evidence define the scoring set. The historical retrieval and selection records were checked through the corrected baseline's lineage. The evaluation preserves all 94 rows in original model order.

| Population | Reactions | Use |
|---|---:|---|
| Strict reference-evaluable transformations | 49 | Primary retrieval and exact-match selection metrics |
| Unresolved biochemical transformations | 8 | Annotation coverage and descriptive outcomes |
| Verified modeling sinks | 37 | Deterministic structural filter evaluation |
| All eligible biochemical transformations | 57 | Annotation coverage and response statuses |

Strict reference coverage was 49/57 (85.96%) among eligible transformations. Plausible identifiers for the eight unresolved reactions remain descriptive. Reference construction predates comparison with predictions. No reference or prediction was revised.

## Frozen retrieval performance

Recall counts reactions whose first accepted identifier falls within each rank cutoff. MRR@10 averages reciprocal rank over all 49 reactions and assigns zero to a miss within the first ten. BM25 and dense rankings each retain 100 candidates per reaction. The complete stored RRF ranking is the union of the two frozen component lists and varies from 130 to 196 candidates within the strict population. Only the first ten RRF candidates were given to Qwen. No rankings were recomputed.

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Absent at 10 | Absent at complete frozen depth |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 lexical | 27/49 (55.10%) | 40/49 (81.63%) | 43/49 (87.76%) | 45/49 (91.84%) | 0.7004 | 4 | 0 |
| Fine-tuned bi-encoder dense | 47/49 (95.92%) | 49/49 (100.00%) | 49/49 (100.00%) | 49/49 (100.00%) | 0.9796 | 0 | 0 |
| RRF hybrid | 46/49 (93.88%) | 49/49 (100.00%) | 49/49 (100.00%) | 49/49 (100.00%) | 0.9660 | 0 | 0 |

| Method | First correct reference rank × count |
|---|---|
| BM25 | 1 × 27, 2 × 12, 3 × 1, 4 × 2, 5 × 1, 7 × 2, 36 × 1, 45 × 2, 60 × 1 |
| Dense | 1 × 47, 2 × 2 |
| RRF | 1 × 46, 2 × 2, 3 × 1 |

The descriptive 95% Wilson intervals for Recall@10 are 80.81–96.78% for BM25 and 92.73–100.00% for both dense and RRF. The [aggregate JSON](reaction_evaluation_results.json) contains the intervals at each depth. [Figure 1](reaction_evaluation_figures/figure1_retrieval_recall.svg)

## Selection and paired comparison

| Metric | Fraction | Percent | 95% Wilson interval |
|---|---:|---:|---:|
| Exact-match accuracy over strict references | 48/49 | 97.96% | 89.31–99.64% |
| Selection precision among valid strict answers | 48/49 | 97.96% | 89.31–99.64% |
| Annotation coverage over strict references | 49/49 | 100.00% | 92.73–100.00% |
| Conditional accuracy given an RRF top-ten reference hit | 48/49 | 97.96% | 89.31–99.64% |
| Annotation coverage across all eligible transformations | 57/57 | 100.00% | 93.69–100.00% |
| RRF rank-one exact-match accuracy | 46/49 | 93.88% | 83.48–97.90% |

The strict population produced 49 valid selections, of which 48 were correct and one was incorrect. All 57 eligible transformations produced valid selections, including all eight unresolved reactions. Neither population had an explicit biological abstention, invalid response, or provider/runtime failure. The unresolved predictions carry no correctness or abstention-appropriateness judgment. [Figure 2](reaction_evaluation_figures/figure2_selection_accuracy.svg)

| Retrieval-only outcome | Qwen correct | Qwen incorrect | Total |
|---|---:|---:|---:|
| RRF rank one correct | 45 | 1 | 46 |
| RRF rank one incorrect | 3 | 0 | 3 |
| **Total** | **48** | **1** | **49** |

The exact two-sided McNemar calculation uses the binomial distribution over the four discordant pairs, with three gains and one loss. This estimates the observed contribution of the frozen selection stage on this model and reference set. Reactions share species, pathways, and in some cases chemical equations, so independence is uncertain. The Wilson intervals are descriptive, and the paired p-value provides limited evidence about a repeatable advantage. The nonsignificant difference does not establish equivalence. [Figure 3](reaction_evaluation_figures/figure3_paired_gains_losses.svg)

## Preliminary attribution and deterministic exclusions

| Mutually exclusive outcome | Strict reactions |
|---|---:|
| Correct final annotation | 48 |
| Accepted reference absent from RRF top ten | 0 |
| Accepted reference retrieved, wrong candidate selected | 1 |
| Accepted reference retrieved, LLM abstained | 0 |
| Accepted reference retrieved, response invalid or execution failed | 0 |
| **Total** | **49** |

The one mismatch occurred during selection with the accepted reference available. The private row-level CSV and sealed artifact retain the competing accessions, accepted rank, selected rank, component membership, species evidence, EC and relevant frozen evidence. Terminal response status is recorded separately from failure attribution. Detailed species-to-reaction error analysis is reserved for Prompt 15. [Figure 4](reaction_evaluation_figures/figure4_outcome_attribution.svg)

The filter excluded all **37/37** verified modeling sinks. It missed zero sinks and excluded zero biochemical transformations. Every excluded row had `exchange_skipped` status, a blank predicted KEGG ID, and unset biological abstention. Relative to the historical all-row condition, the policy removes 37 retrieval requests and 37 LLM requests. This structural result has its own denominator. [Figure 5](reaction_evaluation_figures/figure5_population_flow.svg)

## Reproducibility and publication

The evaluator verifies the frozen file checksums, canonical prediction seals, parent lineage, population order and per-row bindings before scoring. It rereads the private CSV and sealed artifact, aggregates the CSV again and checks the retrieval, paired and attribution totals through independent calculations. Before-and-after hashes matched for 1,191 protected files. All 14 software tests passed, including metric and integrity checks and the focused tests for the reference and baseline. The aggregate records input hashes, the private evaluation seal and the serialized output hashes.

The ignored local directory `staged/_prompt14c_private/` contains `reaction-evaluation.csv`, `reaction-evaluation-sealed.json`, and `unresolved-reaction-outcomes.md`. The last file records all eight unresolved rows with plausible identifiers, frozen predictions and runtime statuses. Only aggregate outputs and figure files are published. The figure manifest binds all PNG and SVG files to the aggregate JSON.

From the dedicated worktree, run `../../../aaaim/Scripts/python.exe -B benchmark/cook_antotate/staged/prompt14c_evaluate.py --verify` to recheck the existing evaluation without writes. Without `--verify`, the standard-library evaluator creates the result files if they do not already exist. Run `../../../aaaim/Scripts/python.exe -B benchmark/cook_antotate/staged/prompt14c_figures.py` to regenerate the figures from the aggregate with Matplotlib. No inference or retrieval took place in this checkpoint.
