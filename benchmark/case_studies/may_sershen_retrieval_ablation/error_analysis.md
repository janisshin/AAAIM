# Reaction-level error analysis

All expected references are present in the frozen catalog. Absence from the top ten is a ranking failure, not a catalog absence. The nine original missed rows represent seven distinct chemical reference IDs. Explanations below use controlled query interventions; residual chemical incompleteness is observed from reference definitions after retrieval and is not automatically proven to cause a remaining ranking failure.

## Paired outcomes

| Condition | BM25 R@10 | Bi-encoder R@10 | RRF R@10 | RRF change | Original nine recovered | Original six lost |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 13.3% | 53.3% | 40.0% | +0.0 pp | 0 | 0 |
| A | 80.0% | 100.0% | 86.7% | +46.7 pp | 7 | 0 |
| B | 93.3% | 60.0% | 93.3% | +53.3 pp | 8 | 0 |
| C | 93.3% | 40.0% | 93.3% | +53.3 pp | 8 | 0 |
| AB | 100.0% | 93.3% | 100.0% | +60.0 pp | 9 | 0 |
| AC | 86.7% | 93.3% | 100.0% | +60.0 pp | 9 | 0 |
| BC | 100.0% | 40.0% | 100.0% | +60.0 pp | 9 | 0 |
| ABC | 100.0% | 93.3% | 100.0% | +60.0 pp | 9 | 0 |

## v3: ICIT <=> AKG → R00267

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 9146 | 568 | 1 | 1 | 2 | 4 | 1 | 1 |
| biencoder | 849 | 2 | 1411 | 893 | 3 | 2 | 1478 | 6 |
| rrf | 404 | 30 | 1 | 2 | 2 | 2 | 2 | 2 |

RRF enters the top ten with single enrichments: B, C; combined enrichments: AB, AC, BC, ABC.
Neither baseline component retrieved the reference in its top ten, so this baseline miss cannot be explained solely by fusion suppression of a component top-ten hit.
The single-factor recoveries support contributions from missing supported compound identifiers; missing reaction-local enzyme context. They do not establish a unique biological cause or generalize beyond this query representation.
At least one component has a top-ten hit that RRF suppresses under: A.
Reference participants omitted by model: NADP+, CO2, NADPH, H+. NADP-dependent reference is supported by original EC 1.1.1.42; substrate/product equation alone cannot establish cofactor specificity. Paper explicitly omits NADP/NADPH.

Catalog definition: `Isocitrate + NADP+ <=> 2-Oxoglutarate + CO2 + NADPH + H+`.

Original query:

```text
Equation: ICIT <=> AKG
Participants: ICIT [species=ICIT; ChEBI=CHEBI:30887]; AKG [species=AKG; ChEBI=CHEBI:16810]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## v4: ICIT <=> AKG → R00267

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 9146 | 568 | 1 | 1 | 2 | 4 | 1 | 1 |
| biencoder | 849 | 2 | 1411 | 601 | 3 | 2 | 1301 | 6 |
| rrf | 404 | 30 | 1 | 1 | 2 | 2 | 2 | 2 |

RRF enters the top ten with single enrichments: B, C; combined enrichments: AB, AC, BC, ABC.
Neither baseline component retrieved the reference in its top ten, so this baseline miss cannot be explained solely by fusion suppression of a component top-ten hit.
The single-factor recoveries support contributions from missing supported compound identifiers; missing reaction-local enzyme context. They do not establish a unique biological cause or generalize beyond this query representation.
At least one component has a top-ten hit that RRF suppresses under: A.
Reference participants omitted by model: NADP+, CO2, NADPH, H+. Duplicate chemistry of v3 with distinct enzyme variable; not an independent reaction identity.

Catalog definition: `Isocitrate + NADP+ <=> 2-Oxoglutarate + CO2 + NADPH + H+`.

Original query:

```text
Equation: ICIT <=> AKG
Participants: ICIT [species=ICIT; ChEBI=CHEBI:30887]; AKG [species=AKG; ChEBI=CHEBI:16810]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## v5: AKG <=> SUCCSAL → R00272

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 1732 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| biencoder | 205 | 1 | 212 | 193 | 1 | 1 | 220 | 1 |
| rrf | 410 | 1 | 1 | 4 | 1 | 1 | 5 | 1 |

RRF enters the top ten with single enrichments: A, B, C; combined enrichments: AB, AC, BC, ABC.
Neither baseline component retrieved the reference in its top ten, so this baseline miss cannot be explained solely by fusion suppression of a component top-ten hit.
The single-factor recoveries support contributions from missing canonical-name lexical/semantic context; missing supported compound identifiers; missing reaction-local enzyme context. They do not establish a unique biological cause or generalize beyond this query representation.
Reference participants omitted by model: CO2. Decarboxylation is compressed to AKG-to-SUCCSAL in SBML.

Catalog definition: `2-Oxoglutarate <=> Succinate semialdehyde + CO2`.

Original query:

```text
Equation: AKG <=> SUCCSAL
Participants: AKG [species=AKG; ChEBI=CHEBI:16810]; SUCCSAL [species=SUCCSAL; ChEBI=CHEBI:16265]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## v6: SUCCSAL <=> SUCC → R00713

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 10254 | 2 | 13 | 2 | 8 | 1 | 1 | 1 |
| biencoder | 36 | 1 | 194 | 123 | 1 | 1 | 395 | 1 |
| rrf | 71 | 1 | 27 | 4 | 2 | 1 | 2 | 1 |

RRF enters the top ten with single enrichments: A, C; combined enrichments: AB, AC, BC, ABC.
Neither baseline component retrieved the reference in its top ten, so this baseline miss cannot be explained solely by fusion suppression of a component top-ten hit.
The single-factor recoveries support contributions from missing canonical-name lexical/semantic context; missing reaction-local enzyme context. They do not establish a unique biological cause or generalize beyond this query representation.
Reference participants omitted by model: NAD+, H2O, NADH, H+. Original EC supports NAD-dependent reference, but SBML omits the entire cofactor pair.

Catalog definition: `Succinate semialdehyde + NAD+ + H2O <=> Succinate + NADH + H+`.

Original query:

```text
Equation: SUCCSAL <=> SUCC
Participants: SUCCSAL [species=SUCCSAL; ChEBI=CHEBI:16265]; SUCC [species=SUCC; ChEBI=CHEBI:30031]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## v7: SUCC + FAD <=> FUM + FADH2 → R00408

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 36 | 9 | 1 | 44 | 1 | 12 | 9 | 4 |
| biencoder | 4 | 1 | 4 | 5 | 1 | 1 | 4 | 1 |
| rrf | 14 | 1 | 2 | 15 | 1 | 1 | 4 | 1 |

RRF enters the top ten with single enrichments: A, B; combined enrichments: AB, AC, BC, ABC.
Baseline biencoder already retrieved the reference in its top ten, while RRF did not: direct evidence of fusion suppressing a component hit.
The single-factor recoveries support contributions from missing canonical-name lexical/semantic context; missing supported compound identifiers. They do not establish a unique biological cause or generalize beyond this query representation.
At least one component has a top-ten hit that RRF suppresses under: Baseline, C.
Reference participants omitted by model: none. FAD equation matches reference chemistry; original EC 1.3.99.1 is obsolete. No updated EC is supplied to queries.

Catalog definition: `Succinate + FAD <=> FADH2 + Fumarate`.

Original query:

```text
Equation: SUCC + FAD <=> FUM + FADH2
Participants: SUCC [species=SUCC; ChEBI=CHEBI:30031]; FAD [species=FAD; ChEBI=CHEBI:16238]; FUM [species=FUM; ChEBI=CHEBI:29806]; FADH2 [species=FADH2; ChEBI=CHEBI:17877]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## v10: ICIT <=> GLX + SUCC → R00479

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 9839 | 3 | 3 | 1 | 1 | 1 | 1 | 1 |
| biencoder | 4937 | 1 | 3867 | 2409 | 1 | 1 | 3383 | 1 |
| rrf | 588 | 1 | 8 | 5 | 1 | 1 | 2 | 1 |

RRF enters the top ten with single enrichments: A, B, C; combined enrichments: AB, AC, BC, ABC.
Neither baseline component retrieved the reference in its top ten, so this baseline miss cannot be explained solely by fusion suppression of a component top-ten hit.
The single-factor recoveries support contributions from missing canonical-name lexical/semantic context; missing supported compound identifiers; missing reaction-local enzyme context. They do not establish a unique biological cause or generalize beyond this query representation.
Reference participants omitted by model: none. Exact metabolite transformation; GLX and SUCC have no exact mapping in the supplied ChEBI-to-KEGG resource.

Catalog definition: `Isocitrate <=> Succinate + Glyoxylate`.

Original query:

```text
Equation: ICIT <=> GLX + SUCC
Participants: ICIT [species=ICIT; ChEBI=CHEBI:30887]; GLX [species=GLX; ChEBI=CHEBI:36655]; SUCC [species=SUCC; ChEBI=CHEBI:30031]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## v11: ICIT <=> GLX + SUCC → R00479

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 9839 | 3 | 3 | 1 | 1 | 1 | 1 | 1 |
| biencoder | 4937 | 1 | 3867 | 3099 | 1 | 1 | 3773 | 1 |
| rrf | 588 | 1 | 8 | 4 | 1 | 1 | 2 | 1 |

RRF enters the top ten with single enrichments: A, B, C; combined enrichments: AB, AC, BC, ABC.
Neither baseline component retrieved the reference in its top ten, so this baseline miss cannot be explained solely by fusion suppression of a component top-ten hit.
The single-factor recoveries support contributions from missing canonical-name lexical/semantic context; missing supported compound identifiers; missing reaction-local enzyme context. They do not establish a unique biological cause or generalize beyond this query representation.
Reference participants omitted by model: none. Duplicate chemistry of v10 with distinct enzyme variable; not an independent reaction identity.

Catalog definition: `Isocitrate <=> Succinate + Glyoxylate`.

Original query:

```text
Equation: ICIT <=> GLX + SUCC
Participants: ICIT [species=ICIT; ChEBI=CHEBI:30887]; GLX [species=GLX; ChEBI=CHEBI:36655]; SUCC [species=SUCC; ChEBI=CHEBI:30031]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## v12: GLX + ACCOA <=> MAL + COA → R00472

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 474 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| biencoder | 22 | 1 | 7 | 35 | 1 | 2 | 17 | 1 |
| rrf | 50 | 1 | 1 | 3 | 1 | 1 | 1 | 1 |

RRF enters the top ten with single enrichments: A, B, C; combined enrichments: AB, AC, BC, ABC.
Neither baseline component retrieved the reference in its top ten, so this baseline miss cannot be explained solely by fusion suppression of a component top-ten hit.
The single-factor recoveries support contributions from missing canonical-name lexical/semantic context; missing supported compound identifiers; missing reaction-local enzyme context. They do not establish a unique biological cause or generalize beyond this query representation.
Reference participants omitted by model: H2O. Reverse KEGG orientation accepted; GLX lacks an exact compound mapping.

Catalog definition: `(S)-Malate + CoA <=> Acetyl-CoA + H2O + Glyoxylate`.

Original query:

```text
Equation: GLX + ACCOA <=> MAL + COA
Participants: GLX [species=GLX; ChEBI=CHEBI:36655]; ACCOA [species=ACCOA; ChEBI=CHEBI:15351]; MAL [species=MAL; ChEBI=CHEBI:30797]; COA [species=COA; ChEBI=CHEBI:15346]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## v13: GLX + NADH <=> GLY + NAD → R00365

| Method | Baseline | A | B | C | AB | AC | BC | ABC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 170 | 7 | 7 | 6 | 6 | 6 | 6 | 6 |
| biencoder | 6 | 1 | 4 | 8 | 1 | 1 | 7 | 1 |
| rrf | 25 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

RRF enters the top ten with single enrichments: A, B, C; combined enrichments: AB, AC, BC, ABC.
Baseline biencoder already retrieved the reference in its top ten, while RRF did not: direct evidence of fusion suppressing a component hit.
The single-factor recoveries support contributions from missing canonical-name lexical/semantic context; missing supported compound identifiers; missing reaction-local enzyme context. They do not establish a unique biological cause or generalize beyond this query representation.
At least one component has a top-ten hit that RRF suppresses under: Baseline.
Reference participants omitted by model: H2O, ammonia, H+. Reference is reverse-oriented glycine dehydrogenase chemistry. Model omits nitrogen substrate; nearby glycolate chemistry is a confounder. GLY is reviewed glycine, not glycolate.

Catalog definition: `Glycine + H2O + NAD+ <=> Glyoxylate + Ammonia + NADH + H+`.

Original query:

```text
Equation: GLX + NADH <=> GLY + NAD
Participants: GLX [species=GLX; ChEBI=CHEBI:36655]; NADH [species=NADH; ChEBI=CHEBI:16908]; GLY [species=GLY; ChEBI=CHEBI:15428]; NAD [species=NAD; ChEBI=CHEBI:15846]
```

Every enriched query and addition is stored verbatim in queries.jsonl; all 24 paired ranks and entry/exit flags are in reaction_level_results.csv.

## Previously successful retrievals

| Condition | Lost original RRF hits | Recovered original misses |
|---|---|---|
| Baseline | none | none |
| A | none | v5, v6, v7, v10, v11, v12, v13 |
| B | none | v3, v4, v5, v7, v10, v11, v12, v13 |
| C | none | v3, v4, v5, v6, v10, v11, v12, v13 |
| AB | none | v3, v4, v5, v6, v7, v10, v11, v12, v13 |
| AC | none | v3, v4, v5, v6, v7, v10, v11, v12, v13 |
| BC | none | v3, v4, v5, v6, v7, v10, v11, v12, v13 |
| ABC | none | v3, v4, v5, v6, v7, v10, v11, v12, v13 |

## What to evaluate next

Use these case-study outcomes to nominate query representations for a separately versioned Phase 3 evaluation, preserving the existing frozen benchmark. Compare component retrievers and RRF, including paired losses, rather than promoting the best case-study condition into production. Evaluate provenance-preserving canonical names and exact compound mapping, explicit reaction-local EC context, and metadata placement under the existing token limit as distinct hypotheses. Do not tune the case study repeatedly and treat its best result as confirmatory evidence. Missing mapping coverage and enzyme-versus-equation reference ambiguity need independent review.
