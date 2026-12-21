# Selector variants and contrasts

S0 uses the byte-equivalent output of grounded.provider_payload with the reviewed native TARGET and the frozen T1 candidate list. S1 applies exactly the Phase 3E.1 accession-removal function to the original TARGET. S2 adds a deterministic species-ID-keyed list of canonical names already accepted by the existing extractor. Original participant names, IDs and direct admissible KEGG compound identifiers remain. S3 adds distinct eligible reaction-local EC/source/association tuples. For a species-associated claim, it also includes the corresponding species ID. The EC header indicates unverified historical origin. S3 uses the same system instructions as S0.

S4 uses the S3 TARGET and adds this sentence group to the production system instruction.

> When abstaining, set abstain to true, predicted_kegg_id and selected_evidence_rank to null, and supporting_evidence_ids to an empty list. Give a nonempty abstention_reason and reasoning_summary. Abstain when the supplied evidence cannot distinguish the candidates.

No schema, candidate, decoding setting or response repair changes. The arm comparisons are S0–S1, S1–S2, S2–S3, S3–S4, and S0–S4. For reactions without relevant enrichment, adjacent arms can have identical wire bodies. The plan still assigns independent requests.

