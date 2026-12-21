# Existing grounded selector

The executable control uses the production provider_payload helper with the original build_queries TARGET and the exact T1 evidence for the reaction. The system directs the model to use supplied TARGET and EVIDENCE only, identify the selected rank and cite the corresponding evidence ID, and abstain when evidence is insufficient. The current instruction leaves the null fields and empty support list implicit.

The Responses SDK locally serializes a strict GroundedAnnotation JSON schema. The endpoint is OpenAI /v1/responses with gpt-6.1-terra, low reasoning, a 2,048-token output ceiling, default service tier, store=false, and an empty tool list. The earlier local collaborator trace verifies these request parameters and observed returned model identity under its historical retrieval. Account access, returned identity, and routing for the new run remain untested.

Production checks completion status, provider errors, incomplete output, exact model identity, refusal, and missing response text. It parses strict typed JSON then verifies uniqueness and existence of supporting IDs, candidate ID/rank agreement, selection support and the reason fields. Contract violations stay evidence_noncompliant and produce no accepted answer. Production emits one attempt per eligible reaction and uses an SDK client with retries disabled. Exceptions become provider errors. The production API writes coverage and usage artifacts and has no persistent selector spend guard or live result cache.

The production request digest covers the complete canonicalized wire-body object. Production also records a cache key based on that full payload under the rrf-grounded-request-v1 schema. The retrieval query digest separately covers both serializers, chemistry provenance, ranking configuration and retrieval resource identity. Local scores, model details and raw response usage are separately audited. Identical repeat bodies retain the same payload hash while receiving distinct experiment-, arm-, repeat- and reaction-bound execution IDs. No prior cached responses can complete a new repeat.

Phase 3E.3 reuses production serialization for S0 and response classification for every arm. The experimental target, authorization and evaluation code lives only under this benchmark directory.

