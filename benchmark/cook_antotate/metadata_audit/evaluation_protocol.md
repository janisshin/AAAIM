# Proposed evaluation denominators

Prompt 3 scope update: all 101 species are attempted via established AUTO
normalization/classification. The historical eligibility categories below are
descriptive, not an annotation allowlist or a reason to skip ambiguous species.
Use all-101 attempt/operational coverage alongside explicitly accepted reference
subsets. Independent reaction reference curation is deferred and does not block
reaction annotation. Active staging/evaluation controls are in `../staged/`.

No annotation performance has been calculated. All candidate, selection and
end-to-end metrics remain pending. Selection requires explicit model and
configuration approval even for free/local models.

| Population | Total | Proposed eligibility | Published references | Direct AAAIM-target references |
| --- | ---: | ---: | ---: | ---: |
| Ordinary/class-level chemical-like species | 60 | 60 | 60 | 0 ChEBI |
| Protein-bound chemical states | 3 | Ambiguous, review separately | 3 | 0 ChEBI/UniProt |
| Enzyme pools | 38 | Ambiguous protein versus complex and taxon | 0 | 0 |
| Biochemical transformations | 57 | 57 | 0 | 0 KEGG reaction |
| Enzyme degradation sinks | 37 | Excluded from exact KEGG identity, retain in coverage/review | 0 | 0 |

No definite single-protein or protein-complex identity is established from
S001. The 38 catalytic pools are one unresolved set, not 38 confirmed proteins
plus 38 confirmed complexes. No general species is classified as definitively
non-annotatable; 41 are deferred pending type/identity review. QH2/Ubiquinone
are chemical-class pools among the eligible 60 and require class-level review.
The three carrier-bound states are distinct from free chemical groups and
whole proteins; do not force one annotation granularity.

S004 publishes 51 KEGG compound, 11 KEGG drug and one KEGG glycan identifiers,
one per annotated species. No ChEBI, UniProt, gene or KEGG reaction references
are present. All agree with S005; agreement is not biological validation.
For the 60 eligible chemicals, 48 references are KEGG compounds and 12 are
drug/glycan identifiers. Local ChEBI-to-KEGG crossreferences yield candidates
for 50 of all 63 referenced states (35 single and 15 multiple); 13 have none.
Among the 60 eligible chemicals, 47 have mapping candidates. These are
evaluation-only crossreferences, not accepted truth and not species inputs.
The 35 single mappings also require chemical/protonation/granularity review.
Drug/glycan codes must not be rewritten to compound codes based on names.

Current strict ChEBI species reference denominator: **0**. Current strict KEGG
reaction reference denominator: **0**. Proposed common-namespace crossreference
denominator after review: up to **47** eligible chemicals, explicitly reporting
mapping coverage and exclusions. A crossreference agreement metric can compare
predicted ChEBI candidates mapped into the original KEGG compound namespace;
label it separately from exact ChEBI identity. Additional biological review is
required to create accepted species identities, reaction positives or legitimate
no-match references. Missing reference is unknown, not negative.

For any frozen accepted reference set G_i and candidate ranking C_i:

- Recall@k = mean[at least one accepted reference in first k candidates],
  k=1,3,5,10, over eligible reference-positive entities. This follows
  `benchmark/scripts/phase3_retrieval.py`'s best accepted-reference rank.
- Report n at each depth. If the established species retriever returns only
  top 3, Recall@5/@10 are unavailable unless a separately approved top-10
  collection is made; do not pad missing ranks or change depth silently.
- Final reference recall = correct selected identities / eligible positive
  references. Final answered precision = correct / answered on the explicitly
  adjudicated scoring subset. Unknown-reference predictions are unscored,
  not automatically incorrect. Call precision biological only with adequate
  validity review, and disclose any unreviewed answered cases.
- Coverage = entities with a valid final selected identity / eligible entities;
  report model-wide coverage separately. Retrieval candidate coverage is a
  different quantity and must not be labeled annotation coverage.
- Abstention rate = explicit biological abstentions / eligible attempts.
  Invalid/schema/provider errors and missing execution are separate rates.
- Retrieval failure = positive references absent from frozen top 10 / eligible
  reference-positive entities, with operational retrieval failures separate.
- Conditional selection failure = retrieved positive-reference cases without
  a correct final selection / retrieved positive-reference cases. Break out
  wrong choice, explicit abstention and invalid/operational failures.
- End-to-end reference recall uses all eligible positives and preserves the
  species-to-reaction prediction dependency. No reviewed-species arm is run.

For protein/complex components, ranks operate on biological identities, not
accession rows; use the existing `identity_rank` and per-component contract.
No valid reference denominator is presently available for those categories.
No-match precision/abstention appropriateness requires explicit adjudication.
Report zero-denominator metrics as unavailable, never zero accuracy.
