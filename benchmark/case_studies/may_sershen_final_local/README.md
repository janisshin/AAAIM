# May–Sershen final local reaction case study

The two models each received one request on every eligible reaction, using the same frozen production evidence and historically supported model-specific output handling. The supplied species annotations were reviewed before this study. The study did not repeat species inference.

## Final results

| Measure | Qwen constrained JSON | MetaboLLM MCQA |
| --- | ---: | ---: |
| Fused Recall@1 / @5 / @10 | 15/15 / 15/15 / 15/15 | 15/15 / 15/15 / 15/15 |
| Correct selections on positives | 14/15 | 15/15 |
| Incorrect selections on positives | 1 | 0 |
| Appropriate no-match abstentions | 0/7 | 2/7 |
| Incorrect selections on no-match | 7 | 5 |
| Abstentions on positives | 0 | 0 |
| Response-contract violations | 0 | 0 |
| Operational failures | 0 | 0 |
| Overall correct | 14/22 | 17/22 |
| Annotation precision | 63.6% | 75.0% |
| Annotation coverage | 100.0% | 90.9% |
| Response compliance | 22/22 | 22/22 |
| Input / output tokens | 86,051 / 8,606 | 86,249 / 64 |
| Preparation, load and execution | 916.3 s | 70.9 s |

## Historical context

| Run | Retrieval and output mechanism | Correct positives | Appropriate abstentions | Overall correct |
| --- | --- | ---: | ---: | ---: |
| Original archived GPT-6.1-terra | Original BM25+dense RRF, original TARGET, provider structured JSON | 6/15 | 7/7 | 13/22 |
| Collaborator Phase 3D GPT report, run 1 | Biological retrieval enrichment, original TARGET, provider JSON | 12/15 | 7/7 | 19/22 |
| Collaborator Phase 3D GPT report, runs 2 and 3 each | Same reported workflow | 11/15 | 7/7 | 18/22 |
| Prior Phase 3E.3 Qwen S4 | T1 and S4, prompted JSON without grammar | 14/15 | 0/7 | 14/22 |
| Prior Phase 3E.3 MetaboLLM S4 | T1 and S4, prompted JSON without grammar | 13/15 | 0/7 | 13/22 |
| Final Phase 3E Qwen | T1 and S4, Cook positional JSON grammar | 14/15 | 0/7 | 14/22 |
| Final Phase 3E MetaboLLM | T1 and shared S4 evidence, historical MCQA | 15/15 | 2/7 | 17/22 |

The original GPT trace had six positive references offered. The Phase 3D collaborator reports recorded 15 offered and three noncompliant attempted abstentions per run. The later raw traces were unavailable. Retrieval, prompts, checkpoints and output mechanisms vary across the historical results. They are descriptive comparisons and do not isolate a model effect.

## Package contents

The [publication record](PUBLICATION.md) identifies the branch ancestry and
checksums. The [production PR summary](production_pr_summary.md) is separate
from the results, as is the [proposed roadmap update](proposed_goals_update.md).

- [Methods](METHODS.md) · [Biological interpretation](biological_interpretation.md) · [Reproducibility](REPRODUCIBILITY.md)
- [Aggregate metrics](aggregate_metrics.csv) · [Paired reaction outcomes](reaction_comparison.csv) · [Qwen](qwen_reaction_results.csv) · [MetaboLLM](metabollm_reaction_results.csv)
- [Retrieval rankings and evidence](retrieval_evidence.json) · [Retrieval metrics](retrieval_metrics.csv) · [Retrieval figure](figures/retrieval.pdf) · [Selection and abstention figure](figures/selection_outcomes.pdf)
- [Raw responses](raw_inference_responses.json) · [Response validation](response_validation.json) · [Execution manifest](execution_manifest.json) · [Checksums](artifact_checksums.json)
- [Qwen prediction SBML](MaySershenTBME2016_qwen_predicted.xml) · [MetaboLLM prediction SBML](MaySershenTBME2016_metabollm_predicted.xml) · [Reviewed species](final_species.csv)
