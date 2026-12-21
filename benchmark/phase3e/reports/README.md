# Phase 3E.4 final integration and offline verification

This report records the original 22-reaction offline integration freeze.
For the final REG-002 behavior and 21-reaction local evaluation, see the
[implementation report](REG002_IMPLEMENTATION_REPORT.md) and
[execution report](REG002_MAY_EXECUTION_REPORT.md). The
[final PR summary](proposed_pull_request.md) covers the complete branch.

The default grounded reaction workflow uses T1 retrieval, S3 biological TARGET
evidence, and the S4 clarification of the existing JSON abstention contract.
The production response schema, strict semantic validation, provider backend and
public options remain in place.

The isolated implementation branch started from fork main
`540c8399b14214897c34743a4be4fb60b3a6220c` and synchronized with upstream main
`ba906649e201096bbad6a9b5ab0d7b581af847ec` in merge
`b8291e0b2734fbd9ad07460fc32a5d1f17f3a179`. Upstream PR #28 contributes REG-001
`2764143`. Research artifacts were published separately at
`7e44b74500e2908ce8531038b6fd73c92ba7463a` on
`benchmark/phase3e/query_simplification`. The 42 execution-artifact checksums
and all four Phase 3E.2 research checkpoint checksums verified. The historical
selector study's [reporting correction](https://github.com/janisshin/AAAIM/blob/7e44b74500e2908ce8531038b6fd73c92ba7463a/benchmark/phase3e/selector_enrichment/reporting_correction.md)
distinguishes strict successes from diagnostic intended IDs and keeps the
finished 220-response ledger intact.

## Evidence inventory

| Destination | Serialized fields |
| --- | --- |
| BM25 P1 | Original equation, direction, coefficients, original participant names and IDs, admissible direct and mapped KEGG compound IDs, eligible local EC. |
| Dense Q2 | Original equation, direction and coefficients, compact original participant descriptions, eligible canonical names, admissible direct KEGG compound IDs. |
| Selector TARGET | Original equation, direction, coefficients, participant names and IDs, direct KEGG compound IDs, canonical names by participant, and local EC claims with source and structural association. |
| Ordered EVIDENCE | Evidence ID, KEGG ID, fused rank and rounded score, BM25 and dense ranks, name, definition, equation, enzyme, RCLASS, BRITE. |
| Sidecar | Original serialization, complete resolved species and EC records, ambiguity/conflict flags, alternatives, resource and serializer versions, query and complete-request digests, raw response and status where available. |

The three serialized query/target views omit literal ChEBI accessions. Chemical
resolution still uses admissible ChEBI internally. TARGET and dense Q2 omit
newly mapped compounds. EC eligibility is shared with P1 and confirmed
target-derived claims are excluded. Association and uncertain historical origin
are explicit. Candidate EC is catalog evidence. Model-local EC can inform a
selection and does not verify catalysis or impose an EC agreement gate.
The development reference projections and manuscript labels remain evaluation-only.

## Retrieval, payload and SSX parity

The replay rebuilt validation from the frozen 969-row evidence projection and
May from the reviewed SBML and species table. It used the current production
serializers, BM25, CPU query encoder, dense ranker, fusion and evidence builder
with the checksum-verified checkpoint-matched document matrix. The replay did
not rebuild that matrix. Versioned catalog, checkpoint, tokenizer and chemical
resource hashes are in [resource_manifest.json](resource_manifest.json).

| Metric | Frozen T1 | Replay |
| --- | ---: | ---: |
| Validation BM25 Recall@10 | 944/969 | 944/969 |
| Validation dense Recall@10 | 916/969 | 916/969 |
| Validation fused Recall@10 | 949/969 | 949/969 |
| Validation dense truncations | 41/969 | 41/969 |
| May fused Recall@1 | 15/15 | 15/15 |
| May fused Recall@10 | 15/15 | 15/15 |

All 991 BM25 and dense query pairs matched byte for byte, with the pinned
tokenizers and all archived dense token counts matching. The complete 12,312
saved ranks per component per reaction and the 200 saved fused ranks matched
at every position. The 22 May EVIDENCE lists matched the frozen lists including
all ranks, scores, field values and order. All 22 rendered inputs match S3,
and the final system instructions exactly match S4. The underlying species
table and EC resource digests are pinned. [Retrieval replay](retrieval_parity.json)
and [per-reaction payload parity](may_payload_parity.json) contain the checks.

Both the original and assessment SBML retain all 22 reactions when
`include_exchange_reactions=False`. All seven reviewed no-match rows are
two-sided. Public regression fixtures confirm that empty-reactant and
empty-product reactions skip retrieval and provider dispatch by default.
Explicit inclusion restores them through the same path. No additional
categories are filtered. [May SSX result](may_ssx.json)

## API and request identity

Regression fixtures cover reaction-only and combined annotation, DataFrame and
CSV inputs, missing canonical or mapping resources, absent and conflicting
annotations, ambiguity, eligible and excluded EC evidence, output tables and
SBML writing. Mocked provider fixtures exercise valid selection and abstention,
invalid ID, rank mismatch, missing fields, support on abstention, malformed
JSON, and provider failure statuses. Existing signatures, schema, validation,
output status meanings and server-side transport remain in place. The
sidecar gains original-query and TARGET-version fields and the metrics identify
the serializer versions.

The regression run passed 156 tests, including the installed encoder fixture,
with one optional full-catalog matrix rebuild skipped and one dependency
deprecation warning. The exact-ranking replay above exercised the full catalog
using its already verified matrix. [Regression suite and reproduction](regression.md)

The request digest hashes the complete serialized provider body. TARGET,
instructions and ordered EVIDENCE each change the digest independently.
Resources and the retrieval serialization have a separate provenance digest.
Across historical May records, all 22 S0-to-S4 request identities differ,
and all 22 S3-to-S4 identities differ from the instruction change alone.
The original 22-call May trace also differs on all 22 complete bodies and
candidate evidence lists. These checks used existing archived bodies.
Production emits a cache key from the complete body without looking up
or reusing historical responses. The local plans bind prompt text and rendered
tokens, candidate order, model configuration, and grammar or option map.
Output histories from the prompted-JSON local study and archived provider
runs are inapplicable to these new local identities.

## Interpretation and publication

Qwen tied at 14/22 strict correct outcomes for S3 and S4, with 22/22 fully
compliant in both. MetaboLLM increased from 1/22 to 17/22 fully compliant.
Both models had 0/7 valid reviewed no-match abstentions in both arms. The
clarification exposes existing JSON requirements and leaves the biological
abstention limitation unresolved.

The published 969/1,350 benchmark used its earlier R8 retrieval and original
TARGET. It evaluated Qwen JSON, MetaboLLM JSON, and MetaboLLM MCQA.
Cook–Antotate validated constrained Qwen JSON on a separate case study.
The historical results retain their original attribution. This integration
produced retrieval and software verification, and the
[44-request local case-study plan](may_local_plan.md) awaits review.
