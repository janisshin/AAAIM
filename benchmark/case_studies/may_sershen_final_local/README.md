# May–Sershen revised local case study

This is the final REG-002 local May–Sershen publication. It uses reviewed species recommendations and the assessment-model corrections. All 22 reactions are inventoried. REG-002 excluded v20 (47 ATP → Biomass) before query construction, leaving 21 eligible reactions and 42 local requests. The exclusion did not count as an LLM abstention or a correct prediction.

| Measure | Qwen constrained JSON | MetaboLLM MCQA |
| --- | ---: | ---: |
| Reference-positive selections | 14/15 | 14/15 |
| Appropriate no-match abstentions | 0/6 | 2/6 |
| Overall correct | 14/21 | 16/21 |
| Response compliance | 21/21 | 21/21 |

BM25 Recall@1/5/10 was 11/15, 12/15 and 15/15. Dense recall was 9/15, 13/15 and 15/15. Fused recall was 15/15 at each cutoff. The retained ranks and evidence match the previous publication.

REG-002 matches the case-insensitive substring `biomass` in reaction ID or name or in reactant/product species ID or name. The rule can exclude a genuine reaction whose metadata mentions biomass. The retrieval figures describe this case study only.

| Matched metric on the same 21 reactions | Historical | Updated |
| --- | ---: | ---: |
| Qwen correct positives | 14/15 | 14/15 |
| Qwen appropriate no-match abstentions | 0/6 | 0/6 |
| Qwen overall correct | 14/21 | 14/21 |
| MetaboLLM correct positives | 15/15 | 14/15 |
| MetaboLLM appropriate no-match abstentions | 2/6 | 2/6 |
| MetaboLLM overall correct | 17/21 | 16/21 |

Both models previously assigned R00086 to v20. Removing that row affects the denominator independently of changes in selector behavior. Neither model gained a correct outcome on the retained set. MetaboLLM introduced a positive abstention on v19 and retained its appropriate abstention on v21. Qwen changed its incorrect v21 prediction from R07182 to R00700. Both still incorrectly selected R00086 on v22. Both matched the v6 reference, where the omitted cofactor precludes demonstrating cofactor discrimination.

The explicit artificial-sink instruction expresses the intended annotation policy. Full response compliance coexisted with no-match errors, and this run showed no improvement in matched-case correctness. The comparison is descriptive and development-informed. It establishes neither independent generalization nor a statistical improvement.

- [Methods](METHODS.md) and [reproduction](REPRODUCIBILITY.md)
- [All 22 reactions](reaction_inventory.csv), [per-model Qwen](qwen_reaction_results.csv) and [MetaboLLM](metabollm_reaction_results.csv), [paired previous versus revised](paired_reaction_comparison.csv)
- [Aggregate metrics](aggregate_metrics.csv), [historical matched-set metrics](historical_matched_metrics.csv), [correctness transitions](correctness_transitions.csv), and [biological review](BIOLOGICAL_INTERPRETATION.md)
- [Evidence and rankings](retrieval_evidence.json), [raw responses](raw_inference_responses.json), [validation records](response_validation.json), and [execution manifest](execution_manifest.json)
- [Retrieval figure](figures/retrieval.pdf), [outcome figure](figures/selection_outcomes.pdf), [Qwen SBML](MaySershenTBME2016_qwen_predicted.xml), [MetaboLLM SBML](MaySershenTBME2016_metabollm_predicted.xml), and [checksums](artifact_checksums.json)
- [Publication record](PUBLICATION.md), [manifest](publication_manifest.json), [artifact inventory](proposed_publication_inventory.md), and [offline verifier](verify_publication.py)
