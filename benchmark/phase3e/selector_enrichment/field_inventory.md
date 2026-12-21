# Selector field inventory

| Destination | Model-local fields | Candidate fields and audit |
| --- | --- | --- |
| BM25 P1, Phase 3E.3 T1 | Encoded equation and direction, coefficients, participant names and species IDs, direct KEGG compound IDs, admissible mapped KEGG compounds, eligible reaction-local EC with compact association, no serialized ChEBI accession | Production biochemical-regex tokenizer and BM25 k1 1.2, b 0.75 |
| Dense Q2, Phase 3E.3 T1 | Encoded equation and direction, coefficients, compact participant names and IDs, direct KEGG compound IDs, admissible canonical names where Q2 serialization supports them, no serialized ChEBI accession | Phase 3B epoch-1 checkpoint, CLS/L2, 256-token truncation, exact checkpoint-matched document vectors |
| Existing selector TARGET, S0 | Redacted original equation with original species IDs, coefficients and direction and the original participant text with names, IDs and admitted direct ChEBI/KEGG compound identifiers | JSON object with one query field. The original TARGET omits canonical enrichment, mapped compound enrichment, local EC suffix, raw annotation URIs and provenance. |
| Selector EVIDENCE, S0–S4 | Candidate list independent of TARGET serialization | evidence_id, kegg_id, fused_rank, fused_score, bm25_rank, trained_biencoder_rank, name, definition, equation, enzyme, rclass, brite. Missing component Top-100 ranks are null. Candidate enzyme is a catalog description. |
| Internal records | Reviewed species annotations, conflicts and source metadata, extracted participant role/stoichiometry/compartment, canonical results, mapped alternatives, EC source/association/qualifier/uncertain origin/eligibility and raw annotation or entity data | Full payloads, source/catalog/checkpoint/query identities, ordered candidates, digest, provider response and usage when available, validation or failure status |

Reaction-local EC used in lexical retrieval never becomes enriched TARGET evidence in S0. A candidate EC field describes a catalog reaction and cannot establish the enzyme associated with the target. S3 and S4 explicitly serialize eligible target EC claims with structural association, preserving the distinction.

