# Cook–Antotate case study

## Scientific objective

Cook and colleagues published a kinetic model of central metabolism in an *Escherichia coli* cell-free lysate with an unannotated Antimony input and independently usable annotated supplements. Its explicit equations, compact enzyme-pool identifiers, and mix of biochemical reactions and modeling drains make it a practical test of annotating a supplied model. The study measures stage coverage, recovery against published mappings, and strict reaction-identifier matching using the actual automated species handoff. It complements AAAIM's broader reaction benchmarks by following one model across the entire annotation chain. The earlier May–Sershen study measured reaction annotation with manually reviewed species identities. Cook–Antotate retains automated species identities and their missing values. This workflow comparison does not isolate an experimental treatment, establish independent held-out status, or estimate performance on other models. [Cook et al., source article and supplements](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014227) · [May–Sershen protocol account](../setup_report.md#3-recovered-maysershen-workflow)

## Model and input separation

The model has 101 species, 94 reaction rows, 1 compartment, 893 parameters, 287 rules, 100 initial assignments and 0 events. Source inventory categories were 60 ordinary or class-level chemical-like species, 3 protein-bound chemical states, and 38 enzyme pools with unresolved single-protein versus complex composition. These categories describe the source. They differ from the automated normalization labels. The 94 rows consist of 57 biochemical transformations and 37 one-sided enzyme degradation sinks.

S001, the unannotated Antimony supplement, supplied all model-specific prediction information. Its derived SBML retained the source IDs, species and reaction structure, and contained 0 native annotation resources. S004 annotated Antimony and S005 annotated SBML were reserved for evaluation. The audit found matching participants, stoichiometry, modifiers, reversibility, kinetics, rules, and other model structure across representations. The reference copies contained 63 species identity links (51 compound, 11 drug, 1 glycan) and 0 reaction reference links. Published study context identifies the lysate source, while the input model itself supplies no supported taxonomy. That distinction matters for organism-dependent lookup. [Source and structural audit](../metadata_audit/phase1_report.md) · [Original publication and supplements](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014227)

## Methods

The local condition used plain Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554` with 4-bit NF4 double quantization, BF16 computation and KV cache, and greedy constrained generation. Generation used an RTX 3070 with an isolated LLGuidance runtime. The model normalized source entities and classified their types. Case-study adapters used fixed-order exact-ID response arrays for applicable stages, validating expected IDs and rejecting incomplete or invalid responses. Production direct lookup retrieved chemical candidates in ChEBI and used taxonomy-dependent protein or gene routes only when supported. The candidate depth was 10. Multi-candidate lists were ranked provisionally by Qwen. Single-candidate lists used a deterministic bypass. Identity support retained clear-label cases and used a modeled support decision for others. Qualifier assessment preceded handoff, which activated supported whole-species chemical identities with validated `is` qualifiers. Blank rows preserved missing identities without introducing reviewed replacements.

The corrected reaction baseline applies production REG-001 to one-sided source or sink reactions. The staged runner explicitly opts out of including them and retains excluded rows for audit. Eligible reactions use source equations and the frozen automated handoff. The production lexical representation adds eligible compound and EC evidence. The compact dense query incorporates canonical participant labels where available. BM25 and the archived fine-tuned bi-encoder each contribute up to 100 ranks. Equal-weight reciprocal rank fusion uses constant 60 and presents the first 10 candidates to Qwen. Grounded selection binds a candidate accession to its offered rank and requires its support record, or permits an explicit abstention. Strict JSON, original schema, strengthened schema, and application checks enforce response shape and evidence consistency.

The case study uses production parsing, search, enrichment, fusion, and the corrected eligibility predicate. The local Qwen transport, exact-ID schemas, stage gates, and persistence and reuse checks are case-study adapters. To establish the corrected baseline, the study verified eligibility, unchanged queries and resources, candidate order and contents, prompt and candidate-schema bindings, and final historical selection records. It reused 57 equivalent eligible selections and generated 0 new predictions. It did not repeat inference.

Species identities were evaluated as agreement through a frozen direct KEGG-compound–ChEBI cross-reference. Condition A includes exactly one mapped identifier and condition B allows any mapped identifier. Empty lists remain in recall denominators. Unresolved, unsupported, or unmapped reference identities contribute to appropriate coverage statistics. Independent reaction references were constructed from original model equations, published participant identifiers, model-implied ECs, and the complete frozen catalog. Exact stoichiometry, orientation and documented identity bridges governed assignment, with complex-component EC evidence considered where applicable. Unresolved chemical distinctions were left unassigned. Reaction metrics use exact accepted KEGG accessions only. [Supplementary methods](SUPPLEMENTARY_METHODS.md)

## Species annotation results

Normalization returned 101 outputs for 101 species, classified as 61 chemical, 36 protein, 3 gene, and 1 unknown. Candidate lists were available for 56 species. All 56 provisional choices comprise 45 Qwen rankings and 11 deterministic bypasses. Identity support kept 54 of the provisional identities, including 10 deterministic and 44 modeled supports. It left 2 explicitly unresolved. Qualifiers were assigned for 54 supported identities. Agreement with the published formal `is` relationship was 54/54 (100.00%) among comparable activated labels. This records label agreement. Final annotation coverage was **54/101 (53.47%)**.

**Table T1. Species retrieval and final cross-reference agreement.** Conditions are nested. Fractions use the full mapped population for recall and recovery, and only activated evaluable outputs for final agreement.

| Population | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Final agreement | Full-population recovery |
|---|---:|---:|---:|---:|---:|---:|
| Unique mapping (35) | 17/35 (48.57%) | 23/35 (65.71%) | 23/35 (65.71%) | 23/35 (65.71%) | 18/27 (66.67%) | 18/35 (51.43%) |
| Any mapping (50) | 29/50 (58.00%) | 37/50 (74.00%) | 37/50 (74.00%) | 37/50 (74.00%) | 30/41 (73.17%) | 30/50 (60.00%) |

Among candidate-bearing mapped species, including deterministic bypasses, rank-one to provisional agreement changed from 17/29 (58.62%) to 18/29 (62.07%) in A and from 29/43 (67.44%) to 30/43 (69.77%) in B. This corresponds to 1 gain and 0 losses in A and 2 gains and 1 loss in B. Among cases actually ranked by Qwen, the respective changes were 11/22 (50.00%) to 12/22 (54.55%) and 20/33 (60.61%) to 21/33 (63.64%). Both identity-support removals were already discordant under the frozen mapping proxy, and qualifier assessment and handoff produced no further identity loss. Missing activations include 39 taxonomy-blocked routes, 5 chemical candidate-list misses, 2 unresolved identities and the unknown type. A cross-reference increase among retained outputs can reflect removal of discordant rows rather than recovery of additional mapped identities.

**Table ST1. Earliest observable species-stage attribution.** Counts are within the mapped species without final agreement. The categories describe where a disagreement or missing output first appeared.

| Observation | Unique (17) | Any (20) |
|---|---:|---:|
| Mapped identity absent from candidate list | 6 | 6 |
| Mapped identity retrieved but not selected | 5 | 7 |
| No supported retrieval route | 1 | 1 |
| Taxonomy blocked the primary route | 1 | 1 |
| Retrieval ran and returned no candidates | 4 | 5 |

## Reaction annotation results

The corrected filter excluded 37 confirmed sinks with 0 missed and 0 incorrectly excluded transformations. Relative to the historical all-row workflow, eligibility eliminates 37 retrieval requests and 37 selection requests. Structural exclusions carried no selected identifiers and no LLM abstention designation. Of 57 eligible transformations, strict reference coverage was 49/57 (85.96%). The 8 unresolved cases remained eligible and contribute to coverage only.

**Table T2. Reaction retrieval over 49 strict references.** Full depth refers to the saved component lists or stored fused union. Qwen saw only the first 10 fused candidates.

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | Absent at ten | Absent at full frozen depth |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 27/49 (55.10%) | 40/49 (81.63%) | 43/49 (87.76%) | 45/49 (91.84%) | 0.7004 | 4 | 0 |
| Fine-tuned dense | 47/49 (95.92%) | 49/49 (100.00%) | 49/49 (100.00%) | 49/49 (100.00%) | 0.9796 | 0 | 0 |
| RRF hybrid | 46/49 (93.88%) | 49/49 (100.00%) | 49/49 (100.00%) | 49/49 (100.00%) | 0.9660 | 0 | 0 |

Exact-match selection accuracy was **48/49 (97.96%)**, with precision among valid answers **48/49 (97.96%)**, strict coverage **49/49 (100.00%)**, and accuracy conditional on an RRF top-ten reference hit **48/49 (97.96%)**. Eligible annotation coverage was **57/57 (100.00%)**, with 0 biological abstentions, 0 invalid responses and 0 provider or runtime failures. Failure attribution found 0 top-ten reference misses and 1 incorrect selection despite evidence availability. There were 0 abstentions and 0 invalid or failed responses with the correct candidate retrieved.

**Table ST2. Paired exact-match outcomes for 49 strict reactions.** Rank one and Qwen share the same frozen fused evidence.

| Retrieval rank one | Qwen correct | Qwen incorrect |
|---|---:|---:|
| Correct | 45 | 1 |
| Incorrect | 3 | 0 |

Accepting RRF rank one achieved 46/49 (93.88%), versus 48/49 (97.96%) for Qwen. The difference was +4.08 percentage points. Descriptive Wilson intervals were 83.48–97.90% and 89.31–99.64%, respectively. The two-sided exact McNemar test on 4 discordant pairs yielded p = 0.625. The model contains related reactions and repeated equations, so independence is uncertain. The observed difference provides limited evidence about a repeatable effect and cannot establish equivalence.

## Integrated error analysis

**Table ST3. Strict outcomes within upstream evidence categories.** Chemical participant groups use missing or cross-reference-disagreeing activated evidence, with mapping-unevaluable identities kept separate from disagreements. Only the strict subset contributes to correctness.

| Chemical evidence status | Eligible | Strict | BM25 top-ten hit | RRF top-ten hit | Qwen exact match |
|---|---:|---:|---:|---:|---:|
| No missing or observed disagreement | 22 | 22 | 21/22 (95.45%) | 22/22 (100.00%) | 22/22 (100.00%) |
| Missing only | 9 | 7 | 7/7 (100.00%) | 7/7 (100.00%) | 6/7 (85.71%) |
| Disagreement only | 23 | 18 | 15/18 (83.33%) | 18/18 (100.00%) | 18/18 (100.00%) |
| Both | 3 | 2 | 2/2 (100.00%) | 2/2 (100.00%) | 2/2 (100.00%) |

Missing species identities and mapping disagreements are observable upstream limitations. Of strict reactions with either issue, RRF retrieved the reference in 27/27 and Qwen matched 26/27. Model symbols, other usable identifiers and complete candidate equations remained informative. Earlier normalization synonyms and the enriched retrieval strings were separate from what Qwen saw. No controlled intervention established the effect of upstream identity errors on downstream performance. The lexical component missed 4 accepted references at its top-ten cutoff while dense and hybrid evidence recovered them. This is a ranking-depth difference in this model, with no causal attribution to species annotation.

Grounded selection gained 3 strict matches by choosing candidates with the full substrate or product context. For example, it selected the D-lactate dehydrogenase record over a pyrimidine reaction that shared the NADH/NAD context. It also distinguished pyruvate-water dikinase from ATP hydrolysis by retaining the pyruvate and phosphoenolpyruvate participants. [D-lactate dehydrogenase](https://www.kegg.jp/entry/R00704) · [Pyruvate-water dikinase](https://www.kegg.jp/entry/R00199)

In the remaining discordant case, Qwen lost 1 match when the model's S-prefixed acetolactate symbol supported a more stereochemically specific candidate than the published, unspecified compound identifier. Both records had the same directionality and stoichiometry. The symbol and absent activated product ID may have influenced selection. They do not establish the cause. The unresolved group includes protonation, bicarbonate versus carbon dioxide, stereochemistry and cofactor distinctions. Plausible identifiers or observed agreement with them do not resolve those discrepancies. [Integrated analysis](../staged/integrated_error_analysis_report.md) · [Unspecified KEGG record](https://www.kegg.jp/entry/R00006) · [S-specific reaction](https://www.kegg.jp/entry/R00226)

When strict rows were grouped by identical reversible catalyst-free equations, there were 41 groups, with 39 matching dense rank one, 38 matching RRF rank one and 40 matching Qwen. That supplementary sensitivity preserves the direction of the descriptive result. It does not remove dependence among chemically related transformations.

## Discussion

The pipeline produces auditable evidence and can preserve complete annotation coverage for eligible reactions despite incomplete participant identification. Strong candidate retrieval constrains the selector's problem, and a deterministic structural gate avoids processing obvious drains. Species provision is more limited. Missing taxonomy blocks organism-dependent routes, and names, class-level concepts, protonation, or ambiguous cross-references can leave even small molecules unresolved. The downstream gate prevented unresolved or invalid identities from being activated, but it could not verify biological identity. Reaction candidate overlap can also encourage an over-specific selection or the wrong cofactor family.

Local execution makes this configuration auditable and avoids API dependence. Its bounded context, hardware and native-runtime requirements, and constrained generation add portability costs. Schema conformance establishes valid responses and candidate provenance, while biochemical correspondence still requires appropriate reference evidence. The model is a single related network, species agreement is a mapping proxy, and strict reaction references cover a subset of its transformations. The prior registry audit examined 75 model entries without establishing that this case and its relatives were absent from training. Results support a single-model application account rather than a general improvement claim. [Overlap audit](../metadata_audit/overlap_evidence.json)

## Reproducibility and availability

The canonical branch is [benchmark/cook-antotate-case-study](https://github.com/janisshin/AAAIM/tree/benchmark/cook-antotate-case-study). The historical selection, corrected baseline, reference, evaluation and integrated analysis are anchored by commits `14ee766`, `10aadd6`, `cb264ec`, `7ccaa33`, and `0567e46`. The primary artifact `cook-antotate-phase3d-reg001-reuse-v1` has byte SHA-256 `0d52a6baa71aeebb1806faf495d19a165de6f92941ba6ae644f860c9ed94e364` and canonical seal `12d2cf79717e7dbe987b3d14490ab203885090cbe397fd48a1c0193b30011a8c`. The archived model and dependency hashes, public aggregates, read-only scripts, and private artifacts are listed in the [reproducibility manifest](../reproducibility_manifest.json) and [archive manifest](../ARCHIVE_MANIFEST.md). Public figures and tables are indexed [here](FIGURE_AND_TABLE_INDEX.md). The private archive is required to independently reproduce row-level joins and metrics. A clean relocated runtime and fresh numerical inference repeatability remain unverified.
