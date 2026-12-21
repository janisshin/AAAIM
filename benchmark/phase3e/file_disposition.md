# Exhaustive Phase 3E file disposition

Verified fork main vs feature contains 56 changed paths. Upstream main vs feature contains 33. Fork main vs upstream main contains 29, six of which overlap the Phase 3E change set. The 33 rows below and the 23 inherited-only rows account for every path in the fork-relative diff. There are no renamed or deleted paths in the original diffs.

| Original path | Upstream diff | Fork diff | Role | Purpose, dependency or consolidation | Disposition |
| --- | --- | --- | --- | --- | --- |
| `.github/workflows/reaction-regression.yml` | M | A | CI | REG-001/002 CPU gating invokes the explicit tests. The upstream job is the baseline. | PR 4 |
| `core/reaction/grounded.py` | M | M | Production | Public request, TARGET version and skip status. Runtime entry, strict validator and cache remain in place. | PR 2 metadata; PR 3 prompt; PR 4 reasons |
| `core/reaction/query_enrichment.py` | M | M | Production | Serializes selected retrieval queries and selector TARGET. Used by species evidence. | PR 1 retrieval; PR 2 TARGET |
| `core/reaction/species_evidence.py` | M | M | Production | Builds reaction queries and performs pre-query SSX filtering. Used by grounded annotation. | PR 2 TARGET; PR 4 filter |
| `docs/phase3e_final/.gitattributes` | A | A | Research execution or verification | Byte-preservation rules for historical outputs. The archive has its own byte-preservation rule. No production dependency. | reports/source.gitattributes |
| `docs/phase3e_final/README.md` | A | A | Redundant or superseded documentation | Original integration inventory and verification narrative. Consolidate the continuing API contract into the API guide. No production dependency. | reports/README.md |
| `docs/phase3e_final/REG002_AND_CASE_STUDY_PLAN.md` | A | A | Research execution or verification | Historical step plan and authorization record. No runtime dependency. No production dependency. | reports/REG002_AND_CASE_STUDY_PLAN.md |
| `docs/phase3e_final/REG002_IMPLEMENTATION_REPORT.md` | A | A | Research execution or verification | Historical implementation decision and scope. Consolidate policy and compatibility into the API guide. No production dependency. | reports/REG002_IMPLEMENTATION_REPORT.md |
| `docs/phase3e_final/REG002_MAY_EXECUTION_REPORT.md` | A | A | Research execution or verification | Run receipt and scored case-study history. Published science has its own results branch. No production dependency. | reports/REG002_MAY_EXECUTION_REPORT.md |
| `docs/phase3e_final/REG002_REGRESSION_REPORT.md` | A | A | Research execution or verification | Historical test receipt. Coverage remains executable in the production test suite and CI. No production dependency. | reports/REG002_REGRESSION_REPORT.md |
| `docs/phase3e_final/UPDATED_MAY_SERSHEN_PREFLIGHT.md` | A | A | Research execution or verification | Narrative receipt of offline eligibility and query replay. Its supporting JSON is archived. No production dependency. | reports/UPDATED_MAY_SERSHEN_PREFLIGHT.md |
| `docs/phase3e_final/UPDATED_SELECTOR_INSTRUCTIONS.md` | A | A | Research execution or verification | Historical comparison of exact prompts and signatures. Runtime source holds the authoritative instruction. No production dependency. | reports/UPDATED_SELECTOR_INSTRUCTIONS.md |
| `docs/phase3e_final/may_input_manifest.json` | A | A | Research execution or verification | Input hashes for the historical preflight and local case-study workflow. No production dependency. | manifests/may_input_manifest.json |
| `docs/phase3e_final/may_local_manifest.json` | A | A | Research execution or verification | Historical 44-request freeze, binds the two compressed request files and source digests. No production dependency. | manifests/may_local_manifest.json |
| `docs/phase3e_final/may_local_plan.md` | A | A | Redundant or superseded documentation | Superseded 44-request execution preparation and resource sizing. No production dependency. | reports/may_local_plan.md |
| `docs/phase3e_final/may_local_runtime_resources.json` | A | A | Research execution or verification | Pinned historical runner, tokenizer dependencies and model identities for local execution. No production dependency. | manifests/may_local_runtime_resources.json |
| `docs/phase3e_final/may_payload_parity.json` | A | A | Research execution or verification | Historical per-reaction frozen payload parity receipt. No production dependency. | verification/may_payload_parity.json |
| `docs/phase3e_final/may_shared_evidence.json` | A | A | Research execution or verification | Frozen candidates and TARGET for the historical preparation and audit. No production dependency. | verification/may_shared_evidence.json |
| `docs/phase3e_final/may_ssx.json` | A | A | Research execution or verification | Historical 22-reaction eligibility result before REG-002. No production dependency. | verification/may_ssx.json |
| `docs/phase3e_final/metabolm_mcqa.requests.jsonl.gz` | A | A | Research execution or verification | Historical frozen MCQA requests, consumed by the 44-request preparation/runner. No production dependency. | requests/metabolm_mcqa.requests.jsonl.gz |
| `docs/phase3e_final/proposed_pull_request.md` | A | A | Redundant or superseded documentation | Superseded description for the monolithic PR. Future titles and descriptions belong with the PRs. No production dependency. | reports/proposed_pull_request.md |
| `docs/phase3e_final/qwen_constrained_json.requests.jsonl.gz` | A | A | Research execution or verification | Historical frozen constrained JSON requests, consumed by the 44-request preparation/runner. No production dependency. | requests/qwen_constrained_json.requests.jsonl.gz |
| `docs/phase3e_final/reg002_may_local_manifest.json` | A | A | Research execution or verification | 42-request prerelease freeze digest and resource/configuration bindings. No production dependency. | manifests/reg002_may_local_manifest.json |
| `docs/phase3e_final/reg002_may_verification.json` | A | A | Research execution or verification | REG-002 eligibility, saved-evidence parity and changed request identities. No production dependency. | verification/reg002_may_verification.json |
| `docs/phase3e_final/regression.md` | A | A | Research execution or verification | Original regression command and results. Continuing coverage remains in tests/CI; user guidance consolidates in the API guide. No production dependency. | reports/regression.md |
| `docs/phase3e_final/resource_manifest.json` | A | A | Research execution or verification | Pinned research retrieval replay hashes and resource settings. Runtime uses its own release verification. No production dependency. | manifests/resource_manifest.json |
| `docs/phase3e_final/retrieval_parity.json` | A | A | Research execution or verification | Saved ranking replay receipt, not a runtime ranking input. No production dependency. | verification/retrieval_parity.json |
| `docs/rrf_grounded_api.md` | M | M | API documentation | Supported options and concise method policy for users. Existing usage links depend on this path. | PRs 1?4, updated incrementally |
| `goals.md` | M | M | Maintainer history | Planning and results history duplicates archive references and is not a runtime dependency. Keep the synchronized base version in the PRs. | Archive final feature version |
| `scripts/prepare_phase3e_may_local.py` | A | A | Research execution or verification | Case-study-only request freeze preparation; imports the verification helper and historical local tooling. No production dependency. | scripts/prepare_phase3e_may_local.py |
| `scripts/verify_phase3e_integration.py` | A | A | Research execution or verification | Historical offline ranking/evidence replay and helper imported by the two other research scripts. No production dependency. | scripts/verify_phase3e_integration.py |
| `scripts/verify_reg002_may.py` | A | A | Research execution or verification | Case-study-specific offline May and request digest verification; imports the other two archival scripts. No production dependency. | scripts/verify_reg002_may.py |
| `tests/test_public_rrf_grounded.py` | M | M | Regression test | Public offline regression suite protects output representations, request identity and SSX. CI selects regression cases from it. | PRs 1?4 with protected behavior |

## Inherited-only changes

| Path | Fork-to-upstream status | Purpose and disposition |
| --- | --- | --- |
| `benchmark/HUMAN_UNIPROT_REFERENCE_COMPARISON.md` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `benchmark/scripts/build_human_uniprot_alias_reference.py` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `core/annotation_workflow.py` | M | Inherited upstream runtime, evaluation or dependency support. Retain in review base, zero incremental change. |
| `core/database_search.py` | M | Inherited upstream runtime, evaluation or dependency support. Retain in review base, zero incremental change. |
| `data/uniprot/human_alias_enriched/manifest.json` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `data/uniprot/human_alias_enriched/names2uniprot_tax9606.lzma` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `data/uniprot/human_alias_enriched/uniprot2label_tax9606.lzma` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `data/uniprot/human_alias_enriched/uniprot2names_tax9606.lzma` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `data/uniprot/names2uniprot_tax3702.lzma` | M | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `data/uniprot/uniprot2names_tax3702.lzma` | M | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `docs/README.md` | M | Inherited public workflow guidance. Retain in review base, zero incremental change. |
| `requirements.txt` | M | Inherited upstream runtime, evaluation or dependency support. Retain in review base, zero incremental change. |
| `tests/.DS_Store` | M | Inherited tracked Finder metadata. Retain in review base, untrack only in independent hygiene branch. |
| `tests/test_annotate_target.py` | M | Inherited upstream workflow or validation regression/fixture. Retain in review base, zero incremental change. |
| `tests/test_arabidopsis_prr_retrieval.py` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `tests/test_auto_complex_components.py` | M | Inherited upstream workflow or validation regression/fixture. Retain in review base, zero incremental change. |
| `tests/test_uniprot_reference_variant.py` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `tests/test_validation.py` | M | Inherited upstream workflow or validation regression/fixture. Retain in review base, zero incremental change. |
| `tests/useCase/build_arabidopsis_reference.py` | A | Existing upstream reference tooling, data, or regression coverage. Retain in review base, zero incremental change. |
| `tests/useCase/context/MODEL2512170002_reference_sources.json` | A | Inherited case-study readiness/context. Retain in review base, zero incremental change. |
| `tests/useCase/reports/MaySershenTBME2016_readiness.md` | A | Inherited case-study readiness/context. Retain in review base, zero incremental change. |
| `tests/useCase/run_biomodel_usecase.py` | M | Inherited upstream workflow or validation regression/fixture. Retain in review base, zero incremental change. |
| `utils/evaluation.py` | M | Inherited upstream runtime, evaluation or dependency support. Retain in review base, zero incremental change. |
