# May–Sershen failure audit

The reviewed assessment SBML, original submitted SBML, species CSV, lab report, prediction table and raw evidence trace are available under benchmark/case_studies/may_sershen_retrieval_ablation/inputs in the primary checkout. The local raw trace contains 22 calls, six selections and 16 accepted abstentions, with gpt-6.1-terra, low reasoning, 2,048 output tokens and default tier. It predates the later three-repeat report. In this older run all four focal cases were accepted abstentions. v3, v4 and v6 cite missing matching evidence, and v13 cites an incomplete participant match. This is different retrieval evidence and the responses are historical context.

The roadmap records the later collaborator narrative of 12/15, 11/15 and 11/15 correct selections, seven appropriate no-match abstentions per run, no wrong selected identifier and three noncompliant attempted abstentions per run. The raw responses and exact returned statuses of those three later runs were unavailable in the local reviewed bundle or the upstream PR conversation accessible for this audit. Their response-by-response v13 differences and support lists therefore remain unverified.

| Case | Verified assessment input and T1 alternatives | Interpretation to prespecify |
| --- | --- | --- |
| v3 | ICIT <=> AKG. Modifier species EC1p1p1p42_1 supplies EC 1.1.1.42 through its identifier. R00267 is rank 1 and R00709 rank 5. | NADP and NAD alternatives differ in the catalog. The equation omits the cofactor. The local EC is soft differentiation evidence. |
| v4 | ICIT <=> AKG. Modifier species EC1p1p1p42_2 supplies EC 1.1.1.42 through its identifier. R00267 rank 1 and R00709 rank 5. | Same ambiguity as v3, with a distinct entity identifier. |
| v6 | SUCCSAL <=> SUCC. Modifier EC1p2p1p16 supplies EC 1.2.1.16. Both R00713 (rank 1) and R00714 (rank 2) contain EC 1.2.1.16. | The reference uses the NAD-dependent variant. The encoded equation has neither cofactor and this EC does not distinguish the two. Preserve a separate SBML-only defensibility assessment for abstention. |
| v13 | GLX + NADH <=> GLY + NAD. Modifier EC1p4p1p10 supplies EC 1.4.1.10. R00365 is rank 1. | The simplified model omits ammonia in the candidate equation. Record repeat stability and separate reference agreement from a defensible insufficiency judgment. |

The received model listed these EC-bearing species as reactants. The reviewed assessment moved their references to modifiers. In this run their ECs originate in the identifiers, with no CVTerm required. They are structural modifiers of uncertain historical provenance. The serializer sends neither the manuscript assignments nor this audit to inference.

An abstention with nonempty supporting_evidence_ids violates the existing validator with the message “abstention must not select evidence.” Tests reproduce the rule with synthetic data. A noncompliant attempt is separate from a valid but reference-missing abstention, a wrong valid selection, and an operational failure. No later raw response is inferred from these examples.

