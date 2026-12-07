# Cook–Antotate — Prompt 13 species annotation evaluation

Completed December 7, 2026 (America/Los_Angeles). This is a practical application evaluation of the frozen automated baseline using published species annotations and AAAIM’s existing database cross-references. No prediction was corrected.

**54/101 species (53.47%) have activated annotations.** Among evaluable final annotations, cross-reference agreement is **18/27 (66.67%)** for unique mappings and **30/41 (73.17%)** for any mapped identifier. Recovery across the full corresponding reference populations is **18/35 (51.43%)** and **30/50 (60.00%)**. These are precision-like agreement and recall-like recovery measures, not adjudicated biological precision/recall.

## Scope, frozen lineage and reference independence

The approved starting commit was `14ee766635754740fe8fc7a555922848a138f8a3` on `benchmark/cook-antotate-case-study`. Existing primary aaaim Python 3.12.10 and libSBML 5.21.1 were used. S001 still contains 101 species, 94 reactions and one compartment. S004/S005 checksums match the original inventory; their full structural correspondence and all species annotation assertions agree. Published reference populations were constructed without reading frozen candidate identifiers, then sealed before species scoring.

Canonical seals, serialized checksums, approvals, journals and exact population order were verified through Prompt 8 normalization, Prompt 9 retrieval (including its intermediate parent), Prompt 10A ranking, Prompt 10B identity support, Prompt 10C qualifiers, Prompt 11 handoff, Prompt 11-R retrieval and Prompt 12B selection. The protected reaction selection was checked for integrity and was **not used in species agreement scoring**. All prior predictions and evaluation preparation remain unchanged.

Reference mapping seal: `c53402bf35ced66bec24b5a7509957685f23134cd12033e1df677e9fa6bc75e0`. Serialized SHA-256: `bf14452bdc778dcf1e3663f86c774614836ea4ce581f0bcda9ed70faf2237595`.

Evaluation artifact seal: `131bea3dbaa521a27e327b041c113e409593d6cf1389c24ba6ba573a49822473`. Serialized SHA-256: `ea89d4a5331b316e52e25a1416e191a26024d51549805e7cad99617984545d28`.

Detailed evaluation artifacts are local under `staged/_prompt13_private/`; the complete source lineage and hashes are in [aggregate results](species_evaluation_results.json).

## Mapping semantics and populations

The repository `data/kegg/chebi_to_kegg_map.lzma` snapshot last changed at `92d22ceffaf2e5293c1aa5f895e7c3801df803a8`, SHA-256 `5fad31bca2b45cdb6017836ac8c313d35f3d83e36db177a7b0b2b9ad2cb4528f`. It is a dictionary with 16,957 string keys and list values. The existing loader and canonical merge utility yield 17,048 unique direct ChEBI–KEGG compound edges over 15,970 KEGG compounds. Reversal preserves all one-to-many options, normalizes identifier forms and deduplicates edges. No ontology expansion, name inference, replacement resource or drug/glycan-to-compound rewriting was used.

| Reference status | All model species | Established chemical-like references |
|---|---:|---:|
| Unique ChEBI mapping | 35 | 32 |
| Multiple ChEBI mappings | 15 | 15 |
| Unmapped compound | 1 | 1 |
| Unsupported drug/glycan namespace | 12 | 12 |
| No published reference | 38 | 0 |
| Total | 101 | 60 |

There are 63 published species assertions: 51 compound, 11 drug and one glycan. The three additional published carrier-bound states all have unique mappings and are reported separately; their granularity is not collapsed into free chemical groups or whole proteins. Condition A includes exactly one mapping (35 species). Condition B uses the complete mapping set for all 50 mapped species. A is nested within B, not an independent sample. Eligibility comes from published references and the established Phase 1 classifications, never from Qwen’s predicted type. Exclusion counts/reasons are recorded per condition in JSON.

## Full mapped-population retrieval recall

| Condition | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Empty lists |
|---|---:|---:|---:|---:|---:|
| A: unique, all | 17/35 (48.57%) | 23/35 (65.71%) | 23/35 (65.71%) | 23/35 (65.71%) | 6/35 |
| B: any mapping, all | 29/50 (58.00%) | 37/50 (74.00%) | 37/50 (74.00%) | 37/50 (74.00%) | 7/50 |
| A: chemical-like subset | 17/32 (53.12%) | 23/32 (71.88%) | 23/32 (71.88%) | 23/32 (71.88%) | 4/32 |
| B: chemical-like subset | 29/47 (61.70%) | 37/47 (78.72%) | 37/47 (78.72%) | 37/47 (78.72%) | 5/47 |

Empty lists remain misses. Short lists use all available candidates, without padding. Any number of matching identifiers counts as one species hit.

## Retrieval conditional on a nonempty candidate list

| Condition | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|
| A: unique, all | 17/29 (58.62%) | 23/29 (79.31%) | 23/29 (79.31%) | 23/29 (79.31%) |
| B: any mapping, all | 29/43 (67.44%) | 37/43 (86.05%) | 37/43 (86.05%) | 37/43 (86.05%) |
| A: chemical-like subset | 17/28 (60.71%) | 23/28 (82.14%) | 23/28 (82.14%) | 23/28 (82.14%) |
| B: chemical-like subset | 29/42 (69.05%) | 37/42 (88.10%) | 37/42 (88.10%) | 37/42 (88.10%) |

First matching ranks: A has 17 at rank 1, five at rank 2 and one at rank 3; B has 29 at rank 1, seven at rank 2 and one at rank 3. All first hits occur at ranks 1–3. Thus 23/35 A species and 37/50 B species have a hit anywhere in the top ten. These are cross-reference-based retrieval recalls, not curated biological exact-match recalls.

## Ranking versus retrieval rank one

Globally, 45 provisional selections came from LLM ranking and 11 from deterministic single-candidate bypass. There were no new selection calls.

| Condition / comparison | Paired n | Both agree | Ranking only | Rank-one only | Neither | Net change |
|---|---:|---:|---:|---:|---:|---:|
| A: unique, all / including bypasses | 29 | 17 | 1 | 0 | 11 | 1 |
| A: unique, all / LLM-ranked only | 22 | 11 | 1 | 0 | 10 | 1 |
| B: any mapping, all / including bypasses | 43 | 28 | 2 | 1 | 12 | 1 |
| B: any mapping, all / LLM-ranked only | 33 | 19 | 2 | 1 | 11 | 1 |
| A: chemical-like subset / including bypasses | 28 | 17 | 1 | 0 | 10 | 1 |
| A: chemical-like subset / LLM-ranked only | 21 | 11 | 1 | 0 | 9 | 1 |
| B: chemical-like subset / including bypasses | 42 | 28 | 2 | 1 | 11 | 1 |
| B: chemical-like subset / LLM-ranked only | 32 | 19 | 2 | 1 | 10 | 1 |

Including bypasses, A agreement changes from 17/29 to 18/29 (one proxy improvement, zero regressions); B changes from 29/43 to 30/43 (two improvements, one regression). For actual LLM-ranked species only, A changes from 11/22 to 12/22 and B from 20/33 to 21/33. Deterministic bypass agreements are 6/7 under A and 9/10 under B. Conditional on a mapped identity being present in retrieval, provisional recovery is 18/23 (78.26%) under A and 30/37 (81.08%) under B. Missing provisional outputs and full-population recovery are retained separately. These paired, overlapping comparisons do not demonstrate a general biological accuracy improvement.

## Identity support, qualifier assessment and final annotation

Identity support retained 54 of 56 provisional identities: ten deterministic clear-label decisions and 44 modeled supports; two modeled units remained unresolved. Both unresolved identities disagree with their unique published cross-references, so they are evaluable under A and B; neither was mapping-agreeing or unevaluable. They were not regenerated. This proxy result does not independently establish whether the support decisions were biologically correct.

| Condition | Provisional agreement / outputs | Supported agreement / outputs | Final agreement / outputs | Final full-population recovery | Final coverage |
|---|---:|---:|---:|---:|---:|
| A: unique, all | 18/29 (62.07%) | 18/27 (66.67%) | 18/27 (66.67%) | 18/35 (51.43%) | 27/35 (77.14%) |
| B: any mapping, all | 30/43 (69.77%) | 30/41 (73.17%) | 30/41 (73.17%) | 30/50 (60.00%) | 41/50 (82.00%) |
| A: chemical-like subset | 18/28 (64.29%) | 18/27 (66.67%) | 18/27 (66.67%) | 18/32 (56.25%) | 27/32 (84.38%) |
| B: chemical-like subset | 30/42 (71.43%) | 30/41 (73.17%) | 30/41 (73.17%) | 30/47 (63.83%) | 41/47 (87.23%) |

A loses two disagreeing outputs (18/29 becomes 18/27) and B likewise (30/43 becomes 30/41). Agreeing identity counts and full-population recovery do not change. Under A, deterministic support retains 4/4 agreeing identities; modeled support retains 14 agreeing among 23 outputs, from 14/25. Under B, deterministic support retains 5/5; modeled support retains 25 agreeing among 36 outputs, from 25/38. Qualifier assignment and handoff introduce no further identity loss or change.

All 54 activated ordinary chemical-like assertions have the same formal `is` label as their published reference (54/54). This is descriptive relationship-label agreement, including assertions whose identifier mapping is unavailable; it is not biological qualifier validation. Three carrier-bound states are qualifier-unevaluable, six chemical-like references lack activated annotations, and 38 species lack published references. A cross-reference identity match does not prove qualifier correctness.

## Coverage and special reference strata

| Population | Activated coverage |
|---|---:|
| all species | 54/101 (53.47%) |
| published | 54/63 (85.71%) |
| unpublished | 0/38 (0.00%) |
| A unique all | 27/35 (77.14%) |
| B any all | 41/50 (82.00%) |
| A unique chemical | 27/32 (84.38%) |
| B any chemical | 41/47 (87.23%) |
| predicted chemical | 54/61 (88.52%) |
| predicted protein | 0/36 (0.00%) |
| predicted gene | 0/3 (0.00%) |
| predicted unknown | 0/1 (0.00%) |

All 54 activated annotations are among the 63 published-reference species. Thirteen activated annotations fall outside identifier-agreement scoring: 12 unsupported drug/glycan references and one unmapped compound. They are visible in the review and coverage totals, not counted as errors or as agreement-denominator members.

Among the 15 multiple-mapping references: retrieval hits 14/15 at k≥3; 14 receive final annotations and 12 agree (12/14; 85.71%), recovering 12/15 (80.00%). The paired ambiguous stratum contains one improvement and one regression (net zero). None of the three carrier-bound states has a retrieval hit or activated annotation; one had a provisional, proxy-disagreeing identity that support did not retain. Carrier-bound final agreement among outputs is unavailable (0 denominator), while reference recovery and coverage are 0/3. No granularity equivalence was asserted.

## Stage availability and agreement funnels

The all-species funnel is 101 input → 101 normalization outputs → 56 candidate-bearing species → 56 provisional identities → 54 supported → 54 qualifier-assessed → 54 activated. Predicted types are 61 chemicals, 36 proteins, three genes and one unknown. Missing final outputs comprise 39 taxonomy-blocked primary routes, five chemical retrieval misses, two unresolved identities and one unknown type. These are distinct from cross-reference disagreement.

### A: unique, all

| Stage | Population | With output | Agreement / hit | Disagreement / no hit | Missing output |
|---|---:|---:|---:|---:|---:|
| normalization | 35 | 35/35 (100.00%) | N/A | N/A | 0 |
| retrieval_top10 | 35 | 29/35 (82.86%) | 23 | 6 | 6 |
| retrieval_rank_one | 35 | 29/35 (82.86%) | 17 | 12 | 6 |
| provisional_ranking | 35 | 29/35 (82.86%) | 18 | 11 | 6 |
| identity_support | 35 | 27/35 (77.14%) | 18 | 9 | 8 |
| qualifier_assessment | 35 | 27/35 (77.14%) | 18 | 9 | 8 |
| final_activated | 35 | 27/35 (77.14%) | 18 | 9 | 8 |
### B: any mapping, all

| Stage | Population | With output | Agreement / hit | Disagreement / no hit | Missing output |
|---|---:|---:|---:|---:|---:|
| normalization | 50 | 50/50 (100.00%) | N/A | N/A | 0 |
| retrieval_top10 | 50 | 43/50 (86.00%) | 37 | 6 | 7 |
| retrieval_rank_one | 50 | 43/50 (86.00%) | 29 | 14 | 7 |
| provisional_ranking | 50 | 43/50 (86.00%) | 30 | 13 | 7 |
| identity_support | 50 | 41/50 (82.00%) | 30 | 11 | 9 |
| qualifier_assessment | 50 | 41/50 (82.00%) | 30 | 11 | 9 |
| final_activated | 50 | 41/50 (82.00%) | 30 | 11 | 9 |

Normalization provides names/types, not database identities: identifier agreement is N/A. A retrieval top-ten hit is a list-membership event, not selection of a single identity. Every funnel numerator, denominator, percentage and output semantic is retained in JSON.

## Preliminary observable attribution

| Earliest observable stage | A: without final agreement (n=17) | B: without final agreement (n=20) |
|---|---:|---:|
| mapped identity absent from top10 | 6 | 6 |
| mapped identity retrieved not selected | 5 | 7 |
| no supported retrieval route | 1 | 1 |
| primary route taxonomy blocked | 1 | 1 |
| retrieval returned no candidates | 4 | 5 |

Categories are exclusive and sum to the stated failure-population denominators. Support removes two already proxy-disagreeing provisional identities, so neither is attributed as loss of a previously agreeing identity. Qualifier/handoff loss is zero. One established chemical-like reference has a predicted unknown type, flagged as a possible contributor. Name/database-coverage concerns and carrier granularity are overlapping review flags, not established causes. Detailed biological error analysis remains Prompt 15.

## Verification, figures and reproducibility

The applicable software suite passed **259 tests** (including 21 new evaluation tests), with two optional identity probes skipped and two optional CPU encoder/full-catalog probes deselected. Independent verification reconstructed every metric from the locked references and frozen predictions, checked direct primary numerators separately, and verified the full 101-row review and figure source data. All **2411 prior files** remained unchanged. Inference calls: zero; retrieval calls: zero; Qwen weights were not loaded. No dependency, security setting, production code, mapping, prediction or model export was changed.

| Figure | PNG | Editable vector SVG |
|---|---|---|
| 1. Coverage funnel | [PNG](prompt13_figures/figure1_coverage_funnel.png) | [SVG](prompt13_figures/figure1_coverage_funnel.svg) |
| 2. Retrieval cross-reference recall | [PNG](prompt13_figures/figure2_retrieval_recall.png) | [SVG](prompt13_figures/figure2_retrieval_recall.svg) |
| 3. Paired selection contribution | [PNG](prompt13_figures/figure3_selection_contribution.png) | [SVG](prompt13_figures/figure3_selection_contribution.svg) |
| 4. Final agreement and recovery | [PNG](prompt13_figures/figure4_final_agreement.png) | [SVG](prompt13_figures/figure4_final_agreement.svg) |
| 5. Preliminary attribution | [PNG](prompt13_figures/figure5_failure_attribution.png) | [SVG](prompt13_figures/figure5_failure_attribution.svg) |

All five plots were visually inspected; PNGs are 320 dpi. Aggregate figure source data is `prompt13_figures/aggregate_source.json`; generation code is `prompt13_figures.py` (Matplotlib 3.11.2). Detailed biological records remain local in `_prompt13_private/species-evaluation-review.csv` (all 101 source-ordered species), `reference-mapping-frozen.json` and `species-evaluation-frozen.json`.

Use the existing primary `aaaim/Scripts/python.exe` directly. From this worktree, `benchmark/cook_antotate/staged/prompt13_verify.py` reproduces and checks the existing evaluation without inference; `prompt13_figures.py` regenerates plots from aggregate data. `prompt13_reference.py` and `prompt13_evaluate.py` create exclusive new outputs in a fresh evaluation workspace and refuse to overwrite frozen artifacts. Original local source models and frozen input artifacts are required; they are not redistributed.

## Interpretation and revised practical case-study plan

Published annotations may be incomplete; database links can differ in stereochemistry, protonation, chemical class or granularity. A unique mapping is not an independently verified equivalence. Multiple mappings deliberately broaden agreement. Unpublished species and unsupported/unmapped references are not confirmed negatives. Zero denominators are unavailable, not zero accuracy. Conditions overlap and paired comparisons reuse species; they were not pooled or treated as independent samples. No biological precision, recall, accuracy or general ranking benefit is claimed.

The revised [roadmap](../roadmap.md) frames Cook–Antotate as a practical end-to-end application. The automated baseline through Prompt 12B remains primary. Independent reaction benchmark construction is not a required deliverable. Remaining checkpoints are Prompt 14A review preparation, Prompt 14B prediction-visible user review (accept/reject/correct/uncertain), Prompt 15 error analysis, and Prompt 16 publication figures/results, separate automated/reviewed model exports and reproducibility archive. Historical independent-review decisions and Potential Upstream Improvements remain preserved.

Prompt 14A has not begun. Stop here pending explicit approval.
