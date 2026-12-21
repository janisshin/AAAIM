# Publication figure and table index

Reuse the existing PNG and editable SVG assets. The figure labels below are proposed manuscript labels. Captions use the frozen aggregate artifacts, which remain the quantitative source of record.

## Figure 1 · Species coverage funnel

**Placement** Main. **Population** All 101 source species.

Stage outputs across the automated workflow. Normalization returned 101 records, 56 had candidates and 54/101 (53.47%) had an activated annotation.

**Limitations** Stage availability measures coverage. The funnel does not score correctness.

[PNG](../staged/prompt13_figures/figure1_coverage_funnel.png) · [SVG](../staged/prompt13_figures/figure1_coverage_funnel.svg) · [Underlying aggregate](../staged/species_evaluation_results.json)

## Figure 2 · Paired rank-one and grounded Qwen reaction accuracy

**Placement** Main. **Population** 49 strict reactions.

Exact-match accuracy on identical frozen evidence was 46/49 (93.88%) at RRF rank one and 48/49 (97.96%) with Qwen. Error bars show descriptive 95% Wilson intervals.

**Limitations** Unresolved transformations and structural exclusions are outside the accuracy denominator.

[PNG](../staged/reaction_evaluation_figures/figure2_selection_accuracy.png) · [SVG](../staged/reaction_evaluation_figures/figure2_selection_accuracy.svg) · [Underlying aggregate](../staged/reaction_evaluation_results.json)

## Figure S1 · Species retrieval cross-reference recall

**Placement** Supplement. **Population** A 35 and B 50 mapped species.

Recall@1/3/5/10 under unique and any-mapping conditions, with empty candidate lists retained in each denominator.

**Limitations** The conditions overlap. The retrieval target is a cross-reference proxy.

[PNG](../staged/prompt13_figures/figure2_retrieval_recall.png) · [SVG](../staged/prompt13_figures/figure2_retrieval_recall.svg) · [Underlying aggregate](../staged/species_evaluation_results.json)

## Figure S2 · Species candidate selection contribution

**Placement** Supplement. **Population** A unique and B any-mapping, candidate-bearing subsets.

In all paired candidate-bearing cases, agreement moved from 17/29 (58.62%) to 18/29 (62.07%) in A and 29/43 (67.44%) to 30/43 (69.77%) in B. The LLM-only subsets omit bypasses.

**Limitations** Matched comparisons are descriptive and do not establish biological improvement.

[PNG](../staged/prompt13_figures/figure3_selection_contribution.png) · [SVG](../staged/prompt13_figures/figure3_selection_contribution.svg) · [Underlying aggregate](../staged/species_evaluation_results.json)

## Figure S3 · Final species agreement and recovery

**Placement** Supplement. **Population** A 35 and B 50 mapped species, with output-conditioned subsets.

Final agreement was 18/27 (66.67%) in A and 30/41 (73.17%) in B among activated evaluable outputs. Recovery over all mapped references was 18/35 (51.43%) and 30/50 (60.00%).

**Limitations** The two panels use different denominators.

[PNG](../staged/prompt13_figures/figure4_final_agreement.png) · [SVG](../staged/prompt13_figures/figure4_final_agreement.svg) · [Underlying aggregate](../staged/species_evaluation_results.json)

## Figure S4 · Observable species failure stages

**Placement** Supplement. **Population** A 17 and B 20 without final agreement.

Exclusive earliest observable attribution for mapped species without agreeing final outputs, including routing, retrieval and selection.

**Limitations** Normalization contributors can overlap. The bars do not identify causal effects.

[PNG](../staged/prompt13_figures/figure5_failure_attribution.png) · [SVG](../staged/prompt13_figures/figure5_failure_attribution.svg) · [Underlying aggregate](../staged/species_evaluation_results.json)

## Figure S5 · Reaction retrieval by method and depth

**Placement** Supplement. **Population** 49 strict reactions.

Frozen lexical, dense and fused Recall@1/3/5/10. Dense and hybrid retrieval hit 49/49 (100.00%) at ten; BM25 hit 45/49 (91.84%).

**Limitations** Recall is evidence availability. A top-ten miss is distinct from a miss in the complete stored ranking.

[PNG](../staged/reaction_evaluation_figures/figure1_retrieval_recall.png) · [SVG](../staged/reaction_evaluation_figures/figure1_retrieval_recall.svg) · [Underlying aggregate](../staged/reaction_evaluation_results.json)

## Figure S6 · Paired reaction gains and losses

**Placement** Supplement. **Population** 49 paired strict reactions.

Relative to RRF rank one, Qwen gained 3 matches and lost 1. The exact two-sided McNemar p-value was 0.625.

**Limitations** Few discordant pairs and potentially dependent reactions limit inference.

[PNG](../staged/reaction_evaluation_figures/figure3_paired_gains_losses.png) · [SVG](../staged/reaction_evaluation_figures/figure3_paired_gains_losses.svg) · [Underlying aggregate](../staged/reaction_evaluation_results.json)

## Figure S7 · Reaction outcome and failure attribution

**Placement** Supplement. **Population** 49 strict reactions.

Final correctness and exclusive observed failure stages. The accepted reference was offered in every scored case, with 1 incorrect choice after retrieval.

**Limitations** This describes the observed stage. It does not attribute a biochemical cause.

[PNG](../staged/reaction_evaluation_figures/figure4_outcome_attribution.png) · [SVG](../staged/reaction_evaluation_figures/figure4_outcome_attribution.svg) · [Underlying aggregate](../staged/reaction_evaluation_results.json)

## Figure S8 · Structural and reference population flow

**Placement** Supplement. **Population** 94 audit rows.

Model rows divide into 37 deterministic exclusions and 57 eligible transformations. The eligible subset includes 49 supported references and 8 unresolved reference cases.

**Limitations** Excluded sinks are not biological abstentions, and unresolved cases are not scored.

[PNG](../staged/reaction_evaluation_figures/figure5_population_flow.png) · [SVG](../staged/reaction_evaluation_figures/figure5_population_flow.svg) · [Underlying aggregate](../staged/reaction_evaluation_results.json)

## Figure S9 · Retrieval and selection by chemical evidence availability

**Placement** Supplement. **Population** 49 strict reactions across disjoint evidence strata.

Frozen retrieval hits and selections grouped by missing or mapping-disagreeing species evidence. RRF retrieved 27/27 affected strict references and Qwen selected 26/27.

**Limitations** Group sizes differ. The stratification does not manipulate upstream inputs.

[PNG](../staged/integrated_error_analysis_figures/supplement1_stratified_reaction_performance.png) · [SVG](../staged/integrated_error_analysis_figures/supplement1_stratified_reaction_performance.svg) · [Underlying aggregate](../staged/integrated_error_analysis_results.json)

## Figure S10 · Species-to-reaction evidence coverage

**Placement** Supplement. **Population** 57 eligible reactions on the incidence panel and 49 strict reactions downstream.

Among 286 chemical participant incidences, 151 agree by mapping, 31 disagree, 14 lack an activated annotation, and 90 are activated but unevaluable. All 57 catalyst incidences lack activated chemical IDs.

**Limitations** Participant incidences repeat species across reactions. Outcome denominators refer to scored reactions.

[PNG](../staged/integrated_error_analysis_figures/supplement2_species_to_reaction_evidence.png) · [SVG](../staged/integrated_error_analysis_figures/supplement2_species_to_reaction_evidence.svg) · [Underlying aggregate](../staged/integrated_error_analysis_results.json)

## Tables

| Identifier and placement | Purpose and caption | Population | Source | Limitation |
|---|---|---|---|---|
| T1 · Main | Species retrieval and final agreement across unique and any mapping. | A 35, B 50. | [Final report](FINAL_CASE_STUDY_REPORT.md#species-annotation-results) · [Species aggregate](../staged/species_evaluation_results.json) | Mapped and activated denominators differ. |
| T2 · Main | Lexical, dense and fused reaction retrieval performance and full-depth misses. | 49 strict reference transformations. | [Final report](FINAL_CASE_STUDY_REPORT.md#reaction-annotation-results) · [Reaction aggregate](../staged/reaction_evaluation_results.json) | Frozen list membership is not selection correctness. |
| ST1 · Supplement | Earliest observable species-stage attribution. | A 17, B 20 without agreeing final output. | [Final report](FINAL_CASE_STUDY_REPORT.md#species-annotation-results) · [Species aggregate](../staged/species_evaluation_results.json) | Proxy-based failure stages do not establish biological causes. |
| ST2 · Supplement | Paired rank-one and selection contingency table. | 49 paired reactions. | [Final report](FINAL_CASE_STUDY_REPORT.md#reaction-annotation-results) · [Reaction aggregate](../staged/reaction_evaluation_results.json) | Four-way counts are descriptive within one model. |
| ST3 · Supplement | Reaction correctness stratified by chemical evidence availability. | 57 eligible and 49 scored. | [Final report](FINAL_CASE_STUDY_REPORT.md#integrated-error-analysis) · [Integrated aggregate](../staged/integrated_error_analysis_results.json) | Different group sizes and chemical dependence limit inference. |
