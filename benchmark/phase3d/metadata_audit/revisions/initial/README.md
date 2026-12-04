# Phase 3D.5a metadata and leakage audit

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

All four configuration definitions can be represented, but ACE is identical to AC under the current policy. AC reduces to A and Hybrid 2 supplies B to BM25 and A to the bi-encoder. Review whether to approve a narrower metabolite-only validation or pursue independent provenance for the EC assignments before approving an enzyme-name comparison. No Phase 3D.5b scored run was attempted. The protocol and configuration remain proposals. [Evidence policy](admissible_evidence_policy.md) · [Leakage audit](leakage_audit.md) · [Proposed protocol](proposed_evaluation_protocol.md) · [Proposed config](proposed_config.json)

Reproduce with the repository Python environment.

```powershell
& .\aaaim\Scripts\python.exe benchmark/phase3d/metadata_audit/audit.py
& .\aaaim\Scripts\python.exe benchmark/phase3d/metadata_audit/test_audit.py -v
```
