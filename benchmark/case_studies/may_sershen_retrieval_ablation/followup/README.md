# Phase 3D follow-up on May–Sershen retrieval

Shared ACE and Hybrids 1 and 2 placed all 15 reviewed references at rank one with reciprocal rank fusion (RRF). Shared AC placed 13 first and all 15 in the top five. These exploratory results cover one model and 13 distinct reference IDs across 15 rows.

## Input audit and methods

The follow-up verified all 33 files listed in the original artifact manifest plus the asset hashes in the original provenance. It reused the original 22 reactions, reviewed species identities, exact KEGG reference IDs, catalog, epoch-1 bi-encoder, document and query templates, tokenizer, and BM25 settings. RRF still uses equal weights, the first 100 entries from each component, and k = 60. The run froze candidates before reading the reference table. The seven rows without accepted matches are excluded from recall and rank summaries.

Both SBML files have zero explicit reaction names, descriptive reaction IDs, or reaction annotations across all 22 reactions. Their reaction IDs are generic v1 through v22. The enzyme species and modifiers also have zero explicit names or protein annotations. The original enzyme associations appear as reactants on 20 rows. The same associations appear as modifiers in the assessment file.

D therefore adds text to zero rows. D equals Baseline, DE equals E, ACD equals AC, and ACDE equals ACE. E adds an accepted enzyme name from the independent [ENZYME nomenclature database](https://enzyme.expasy.org/) on 18 rows. Twelve rows use an active original EC and six use a unique published transfer. Two rows carry a deleted EC and two lack a local EC, so E and ACE fall back to Baseline and AC on those rows. The transfer destinations and exact labels are frozen in [enzyme_names.csv](enzyme_names.csv). These are enzyme class labels derived from the SBML codes, with no protein-level identity asserted. The query adds the accepted name as a separate line, preserving the existing names, IDs, EC strings and stoichiometry. Neither the reference KEGG reaction nor any database reaction cross-reference enters query construction. See [metadata_availability.csv](metadata_availability.csv).

All shared queries and fusion pairs in the brief were evaluated. Exploratory 1 gives BM25 AC and the bi-encoder ACE to isolate enzyme-name enrichment on the dense side relative to shared AC. Exploratory 2 gives BM25 ACE and the bi-encoder A to pair enzyme-name lexical context with a compact dense query. Archived component lists are reused per reaction when the query matches, including the D aliases. Only 34 distinct new query strings required ranking. Single-query encoding checks reproduced all 22 archived AC dense top tens and 21 of 22 top hundreds. For v1, positions 31 and 32 differed. Reported AC results use the verified archived list. The run used the repository virtual environment with Torch and Transformers available from its base installation, and used digest-verified original document embeddings. See [provenance.json](provenance.json).

## Retrieval results

| Configuration | RRF @1 | RRF @5 | RRF @10 | MRR | Median rank | Dense tokens, median / max | Truncated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline / D | 1/15 | 5/15 | 6/15 | 0.1654 | 25 | 65.5 / 94 | 0 |
| A | 12/15 | 13/15 | 13/15 | 0.8378 | 1 | 129.5 / 188 | 0 |
| AC / ACD | 13/15 | 15/15 | 15/15 | 0.9333 | 1 | 156.5 / 214 | 0 |
| E / DE | 6/15 | 12/15 | 13/15 | 0.5394 | 3 | 84 / 112 | 0 |
| ACE / ACDE | 15/15 | 15/15 | 15/15 | 1.0000 | 1 | 176 / 230 | 0 |
| Shared ABC | 11/15 | 14/15 | 15/15 | 0.8429 | 1 | 201 / 308 | 7 |
| Hybrid 1, ABC / A | 15/15 | 15/15 | 15/15 | 1.0000 | 1 | 129.5 / 188 | 0 |
| Hybrid 2, BC / A | 15/15 | 15/15 | 15/15 | 1.0000 | 1 | 129.5 / 188 | 0 |
| Hybrid 3, AB / A | 11/15 | 15/15 | 15/15 | 0.8333 | 1 | 129.5 / 188 | 0 |
| Hybrid 4, ABC / AC | 14/15 | 15/15 | 15/15 | 0.9556 | 1 | 156.5 / 214 | 0 |
| Hybrid 5, AC / A | 13/15 | 15/15 | 15/15 | 0.9333 | 1 | 129.5 / 188 | 0 |
| Exploratory 1, AC / ACE | 13/15 | 15/15 | 15/15 | 0.9333 | 1 | 176 / 230 | 0 |
| Exploratory 2, ACE / A | 15/15 | 15/15 | 15/15 | 1.0000 | 1 | 129.5 / 188 | 0 |

The two rank-one gains from AC to ACE occur on v3 and v4, which share the same expected KEGG ID. These two rows each move from rank two to rank one. E alone improves RRF recall@10 over Baseline from 6/15 to 13/15 by recovering eight misses and losing v2. It raises dense recall@10 to 15/15 and BM25 recall@10 to 6/15. ACE raises dense recall@10 from AC’s 14/15 to 15/15 and improves BM25 and dense MRR. All nine enriched configurations in the fusion pair comparison recover the nine original misses and preserve the original six RRF hits. The CSV includes recall@20 and @50, full-rank MRR and median rank, paired gains and losses against Baseline and AC, and query lengths for each applicable method. Full-rank RRF scores retain the original identifier-sorted zero-score tail convention. See [metrics.csv](metrics.csv) and [reaction_level_results.csv](reaction_level_results.csv).

For A alone, v3 and v4 have dense rank 2 and BM25 rank 568. The BM25 contribution is zero, and the dense contribution is 1/62. RRF puts both at rank 30. Every prespecified hybrid brings both into the top three. In Hybrid 2, BM25 ranks both first and the dense component ranks both second. Standalone E introduces one new fusion exclusion on v2, where dense rank 10 drops to fused rank 24. No tested hybrid excludes a positive reference from the fused top ten. See [fusion_error_analysis.md](fusion_error_analysis.md).

The seven no-match rows still retrieve plausible and unrelated candidates. For v15 and v17, ACE moves a quinone-associated reaction to the top even though the model rows are simplified half-reactions. For v20, ACE prioritizes ATP hydrolysis for an artificial biomass sink. The leading v18 candidates include additional substrates absent from the model. v21 and v22 have neither enzyme-label enrichment nor a reviewed reaction match, and their candidates illustrate that ligand overlap can dominate sink queries. Inspect all candidates in [no_match_candidates.jsonl](no_match_candidates.jsonl) and examples in [no_match_review.md](no_match_review.md).

The warm, single-query runtime samples for 34 new texts had median latencies of about 27 ms for BM25 and 21 ms for the bi-encoder on this machine. This excludes loading the model, building the index and computing document embeddings. Archived configurations were replayed, so there is no comparable end-to-end runtime measurement for them. See [retrieval_runtime.csv](retrieval_runtime.csv).

## Candidates for frozen development and validation

1. Keep the Phase 3C-compatible Baseline as the reference for paired retrieval comparisons.
2. Keep shared AC as the leading prior shared representation. Its evidence comes from accepted metabolite identities and original model-local ECs.
3. Evaluate shared ACE as the distinct shared representation. It raised early ranks here without truncation. Preserve official transfer provenance and track candidate changes on rows without a reviewed match.
4. Evaluate Hybrid 2 with BC for BM25 and A for the bi-encoder. It tied Hybrid 1 and ACE on rank one and MRR, used fewer BM25 tokens than Hybrid 1 on this case, and avoids dependency on derived enzyme names. Report performance by metadata availability and token budget.

The two early-rank gains for ACE involve duplicate chemistry. A transferred enzyme class can be broader or more specific than the process modeled by an SBML row. The v16 mapping to NADH oxidase is an equation-level reference, and v19 ATP synthase is represented by a simplified KEGG equation. Those reference limitations carry over from the original experiment. The results measure retrieval only and leave generalization, metadata coverage across models, and downstream selection or abstention accuracy unresolved.

## Outputs and reproduction

- Configuration and evidence: [config.json](config.json), [provenance.json](provenance.json), [queries.jsonl](queries.jsonl), and [rankings.jsonl](rankings.jsonl).
- Recall figures: [shared queries](figures/recall_1.svg) and [fusion pairs](figures/recall_2.svg).
- Reference-rank heatmaps: [shared queries](figures/reference_ranks_1.svg) and [fusion pairs](figures/reference_ranks_2.svg). All four figures are editable SVGs.

Run from the repository root with the existing AAAIM Python environment. The script uses the verified local assets and the frozen EC label table. The base Python installation supplies Torch and Transformers if they are unavailable in the virtual environment.

```powershell
$followup = 'benchmark/case_studies/may_sershen_retrieval_ablation/followup'
& .\aaaim\Scripts\python.exe "$followup/run_followup.py"
& .\aaaim\Scripts\python.exe "$followup/report_followup.py"
& .\aaaim\Scripts\python.exe "$followup/test_followup.py" -v
```
