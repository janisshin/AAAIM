## figure_01_retrieval

Exact-reference Recall@K for all eight frozen configurations. Validation and held-out populations remain separate; every eligible reaction remains in the denominator. Any semicolon-separated accepted reference counts as a hit. Curves are descriptive; pointwise cluster intervals appear in Table 3. R8 was fixed for selection before held-out analysis.

## figure_02_retrieval_ablations

Paired differences in Recall@10 with pointwise 95% cluster-bootstrap percentile intervals (10,000 replicates, seed 20260902). Positive favors the first method. Text gives point [lower, upper] in percentage points. R4−R3 is the matched encoder comparison; enrichment-era comparisons can include execution changes and are configuration comparisons. R8−R6/R7 uses the corresponding fixed component rankings. Intervals are not simultaneous and no hypothesis tests were performed.

## figure_03_strict_accuracy

Strict end-to-end accuracy on every reaction, with counts and 95% pointwise cluster-bootstrap intervals. The dashed line is the frozen R8 top-ten exact-reference ceiling, not a general ceiling on biological annotation. Invalid responses are failures, not abstentions. Retrieval top-1 has no LLM output-compliance classification.

## figure_04_precision_coverage

Strict precision and coverage; both axes begin at zero. Horizontal and vertical segments show pointwise 95% cluster-bootstrap intervals. MetaboLLM JSON precision is conditional on very few contract-valid answers and must be read together with its low coverage. These are operational configurations, not isolated training-stage effects.

## figure_05_output_reliability

Top: strict primary and frozen relaxed supplementary JSON accuracy. Relaxed processing reuses the same responses and is not production performance. Bottom: strict valid-response and primary failure-stage proportions over all reactions. Stages are exclusive; detailed schema/semantic diagnostics can overlap (Supplement S3). MCQA uses its letter contract; JSON schema compliance is not applicable to MCQA.

## figure_06_paired_outcomes

Paired strict selector outcomes against frozen R8 top-1. Cells show count / retrieval-row denominator and row percentage; color is row-normalized from 0% to 100%. Corrected retrieval errors are the bottom-left cell. Net gain subtracts all losses from previously correct retrieval, including abstention and failure. Relaxed panels, when shown, are supplementary.

## figure_07_opportunity_outcomes

Strict selector outcomes within three mutually exclusive R8 opportunity bins. Each bar denominator is printed below it; interior labels give counts for segments at least 6% wide, with all counts in Table S3. Reference-absent cases cannot be exact-reference successes under candidate-constrained selection, but missing reference is not proof all candidates are biologically invalid. Failure can occur within any bin and is not added again to reference absence.

## figure_08_efficiency

Measured runtime versus strict accuracy and elapsed-run throughput. Top uses summed per-request generation duration; bottom uses first-to-last-event elapsed time and includes every request, including failures. Model loading is excluded from both scopes. JSON allowance is 2,048 tokens versus 16 for MCQA, with different prompts and response lengths; speed is a complete-configuration comparison. Token labels are actual output totals. No GPT measurements are available.

## supplement_S1_heterogeneity

Aggregate counts of original clusters and models with higher, equal or lower strict accuracy than frozen R8 top-1. Counts come directly from the unchanged descriptive summaries in Table S2. Individual group points, identifiers, sizes and correctness records are withheld from publication. Reaction-weighted estimates, macro summaries, concentration statistics and scientific interpretations are unchanged. These descriptive group counts are not independent tests.

## supplement_S2_abstention

Strict valid abstention rates, with explicit subgroup numerators/denominators and cluster-bootstrap intervals. Reference absence is an exact-label property, not a judgment of biological invalidity. Malformed responses are failures. Zero-denominator bootstrap replicates are excluded from conditional percentile estimation and counted in Table 6.

## supplement_S3_failure_diagnostics

Post-inference diagnostics of frozen strict failures. Schema loc/type categories come from the unchanged production schema applied to saved responses; semantic categories come from saved validator results. Multiple errors can occur in one response, so totals are not exclusive failure counts. No new scoring or recovery rule is applied.

## supplement_S4_mcqa_compliance

MetaboLLM MCQA parser compliance under its frozen A–K contract. An optional period is explicitly allowed; period normalization is a subset of approved responses, not a separate exclusive class. Exact-letter counts are therefore much lower than approved-format counts. JSON-specific schema compliance is not applicable.

## supplement_S5_fusion_all_metrics

R8 minus enriched BM25 (R6) for all frozen metrics with paired cluster intervals. R6 has higher held-out point estimates on all five metrics; some paired intervals include zero. This does not authorize changing the frozen R8 selection input or selecting a new pipeline retrospectively.

## supplement_S6_relaxed_paired

Paired relaxed selector outcomes against frozen R8 top-1. Cells show count / retrieval-row denominator and row percentage; color is row-normalized from 0% to 100%. Corrected retrieval errors are the bottom-left cell. Net gain subtracts all losses from previously correct retrieval, including abstention and failure. Relaxed panels, when shown, are supplementary.
