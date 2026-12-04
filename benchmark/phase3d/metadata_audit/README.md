# Phase 3D.5a metadata and leakage audit

## Audit review revision dated 2026-12-03

The revised protocol prespecifies a **conservative metabolite regime** and a separate **metadata-assisted EC regime**. The original finding of zero independently established local ECs still applies to the strict provenance question. Existing model-local EC claims yield **2,667 development and 934 validation candidate rows** for the assisted regime. All 934 validation cases have native reaction EC CV terms. The audit confirmed zero claims as target-derived from the evidence inspected. Unknown provenance remains documented, and any documented derivation is excluded before execution. Both regimes condition on curated species identities. [Revised evidence policy](admissible_evidence_policy.md) · [Revised protocol and contrasts](proposed_evaluation_protocol.md) · [Original proposal](revisions/initial/proposed_evaluation_protocol.md)

| Regime | Configuration | Development with added evidence | Validation with added evidence |
|---|---|---:|---:|
| Conservative | Baseline | 0 / 3,497 | 0 / 969 |
| Conservative | Shared A | 866 / 3,497 | 167 / 969 |
| Conservative | Shared B | 35 / 3,497 | 45 / 969 |
| Conservative | Shared AB | 866 / 3,497 | 168 / 969 |
| Conservative | Hybrid B/A | 866 / 3,497 | 168 / 969 |
| Metadata-assisted | Shared C | 2,667 / 3,497 | 934 / 969 |
| Metadata-assisted | Shared AC | 3,285 / 3,497 | 944 / 969 |
| Metadata-assisted | Hybrid BC/A | 3,285 / 3,497 | 944 / 969 |

Counts show additions to either retriever before truncation and query deduplication. The revised CSV gives per-component counts. In validation, 3,900 of 4,035 audited baseline chemical participant occurrences had display text different from their species ID. All 4,035 had an existing ChEBI or direct KEGG identity. The 26 validation rows without an identity-bearing occurrence had no participant occurrence counted under the audit's chemical proxy. In development, 15,091 of 15,118 counted occurrences already had an identity. A resolved canonical label repeated baseline display text on 117 validation and 770 development occurrences. Among occurrences with a single accepted ChEBI, the local map lacked an exact mapping for 32 of 512 validation and 1,630 of 3,111 development occurrences. Explicit ambiguity and unsupported identities are separate categories. [Revised coverage](revised_metadata_coverage.csv) · [Original coverage](metadata_coverage_summary.csv)

Both revised regimes are feasible with existing retrieval assets after approval and baseline preflight. Plan approximately 10–20 minutes for conservative validation and 15–30 minutes for both regimes on a comparable CPU. Keep ACE behind separate approval for a pinned nomenclature source and authorization for its intended use. Four checked active EC labels agree between KEGG and the May–Sershen SIB table. KEGG legacy-status coverage remains unresolved. No databases were acquired and Phase 3D.5b was not run. [Source investigation](enzyme_source_review.md) · [Held-out exposure and safeguards](held_out_exposure.md)

The original audit findings follow. The revised regime definitions supersede the initial protocol recommendation. May–Sershen remains separate exploratory evidence that independently supplied ECs can improve retrieval on a sparsely annotated model. Its gains do not establish generalization across this benchmark.

The audit rebuilt all 969 frozen validation queries exactly. It found new permissible metabolite context in 168 validation reactions (17.3%) and no EC evidence satisfying the proposed primary provenance rule. The EC rule is conservative because reaction-level annotations coexist with curated reference links and the source of their EC assignments has not been independently established. Therefore this benchmark currently supports a metabolite-enrichment comparison. The ACE comparison cannot estimate the incremental value of enzyme names.

## Frozen scope and baseline

Phase 1 `phase1-v1` defines the model corpus, source checksums, exclusions, cluster assignments and multi-ID reference convention. Phase 2's `benchmark-phase2-v1` freeze supplies the reconciled reaction benchmark underlying the Phase 3 assignment manifest. Use the existing `splits.csv` as authority for all reaction and cluster memberships. The audit covered the 3,497 train reactions from 29 models in 21 clusters for development checks, and all 969 validation reactions from 18 models in 12 clusters. There is no separate development split. Held-out assignments are only needed to enforce exclusion. The 163-case Phase 3C pilot is a stratified subset of validation. [Phase 1 manifest](../../data/VERSION.json) · [Phase 2 manifest](../../PHASE2_MANIFEST.json) · [Phase 3B fusion configuration](../../phase3/phase3b_fusion/config.json) · [Phase 3C configuration](../../phase3/phase3c_validation/config.json)

The authoritative baseline builder is `phase3-retrieval-query-v1` in the historical Phase 3 retrieval runner. It uses the frozen normalized equation, ordered participant IDs, names, and directly supplied ChEBI/KEGG compound fields. The public arbitrary-model adapter uses a different entry point and inputs. The historical Phase 3C runner replayed the frozen Phase 3B rankings for the pilot. SHA verification passed for the validation query archive, both component rankings, full-catalog fused ranking, pilot sample, catalog, inference ZIP and the 47 allowlisted SBML files. The 969 validation queries reproduced exactly when selectively projected from the historical input tables. This establishes feasibility of the archived baseline replay. A fresh run of the rankers and a score replay are deferred to Phase 3D.5b. The historical full-validation exact fused Recall@10 is 95.25%. [Provenance](benchmark_provenance.json) · [Historical report](../../phase3/phase3b_fusion/REPORT.md)

The selected encoder is fine-tuned BGE-small-en-v1.5 epoch 1, with the bundled tokenizer, 256-token limit, CLS pooling and L2 normalization. BM25 uses the historical biochemical regex tokenizer with k1=1.2 and b=0.75. RRF is equal-weight, k=60 over two top-100 lists with ascending KEGG ID for ties, and a deterministic zero-score tail. The retrieval-baselines embedding cache belongs to BGE-M3 at 512 tokens and is incompatible. The May–Sershen selected-encoder CPU embedding cache is available as a candidate for later reuse after document serialization and precision verification. Historical training validation ranking was on CUDA. See the [proposed protocol](proposed_evaluation_protocol.md) for verification gates and approximate runtime.

## New permissible enrichment

| Field or caveat | Development | Full validation |
|---|---:|---:|
| A, new canonical name | 866/3,497 | 167/969 |
| B, new mapped compound ID | 35/3,497 | 45/969 |
| C, permissible reaction-local EC | 0/3,497 | 0/969 |
| E, permissible class name | 0/3,497 | 0/969 |
| No new permissible information | 2,631/3,497 | 801/969 |
| Uncertain EC evidence | 2,667/3,497 | 934/969 |
| Informative reaction name by heuristic, audit only | 3,223/3,497 | 931/969 |

Development has 831 A-only and 35 AB rows. Validation has 123 A-only, one B-only and 44 AB rows. Direct KEGG compound evidence already appears in 14,901/15,118 development chemical participant occurrences and 3,855/4,035 validation occurrences. These denominators count participant roles and exclude explicitly identified protein/enzyme reactants. New canonical names cover 2,316 and 376 occurrences. New compound IDs cover 87 and 153. Missing exact mappings affect 1,630/3,111 and 32/512 occurrences with a single supported ChEBI. The coverage table separates source availability from newly admissible text and includes uncertainty, ambiguous mappings, notes, modifiers, protein evidence, GPR, pathway, formula, charge and compartment counts by split, model and cluster. Charge and formula counts use explicit native fields. Cross-compartment participation is a transport proxy. [Reaction audit](metadata_availability.csv) · [Participant audit](participant_metadata.csv) · [Coverage](metadata_coverage_summary.csv)

May–Sershen is atypical for this comparison. It had 20/22 local EC-coded enzyme associations and gained 18/22 EC-derived names, no baseline KEGG compound IDs, and generic unnamed reactions. In the frozen validation benchmark direct KEGG compounds are common, reaction names are commonly informative by the heuristic, and nearly all observed EC claims reside in reaction CV terms without documented independent source. The case study also used hand-reviewed species recommendations, whereas this benchmark conditions on pre-existing curated species identities. A comparable frozen predicted-species artifact for the full eligible population was not verified. No new species predictions are proposed.

## Review decision

The local KEGG reaction assets can supply a label-blind EC-to-KO label glossary, but do not supply standardized EC names or reliable obsolete status. A dedicated KEGG ENZYME extraction is a viable future option, contingent on eligible EC provenance and verified transfer coverage. No new nomenclature database was downloaded. [Source comparison](enzyme_source_review.md) · [Mapping hashes](mapping_resource_manifest.json) · [EC audit table](enzyme_name_mappings.csv)

The initial proposal's ACE and AC had identical effective queries under its restrictive EC assumptions. The revised regimes are described above. No Phase 3D.5b scored run was attempted. The protocol and configuration remain proposals. [Evidence policy](admissible_evidence_policy.md) · [Leakage audit](leakage_audit.md) · [Proposed protocol](proposed_evaluation_protocol.md) · [Proposed config](proposed_config.json)

Reproduce with the repository Python environment.

```powershell
& .\aaaim\Scripts\python.exe benchmark/phase3d/metadata_audit/audit.py
& .\aaaim\Scripts\python.exe benchmark/phase3d/metadata_audit/test_audit.py -v
& .\aaaim\Scripts\python.exe benchmark/phase3d/metadata_audit/revision_coverage.py
```
