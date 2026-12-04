# Retrieval separation and automated handoff

No retrieval or selection was run. Findings below come from source inspection
of the selected base `eccd71ef`, with no annotation algorithm changes.

## Species retrieval before selection

The lower-level `core/database_search.py:get_species_recommendations_direct`
accepts species IDs, an explicit synonym dictionary, database, taxon and top-k.
It returns `Recommendation` records containing parallel candidate IDs, labels,
scores, taxa, identity ranks and component fields (`core/data_types.py`). The
search itself does not call an LLM. Given S001-only names, its results can be
serialized, hashed and frozen independently. CHEBI direct search is CPU-based
and uses tracked dictionaries, without a vector index.

However, `annotate_model`/`annotate_single_model` does not expose a retrieval-only
species mode. Its direct/RAG path first calls LLM normalization, then searches,
then may rank and predict qualifiers. `audit_to` captures normalization and
retrieval rows but does not stop before selection. `dry_run` supports grounded
reactions only and still runs dense retrieval. Setting top_k equal to n_return
does not suppress the normalization LLM and must not promote candidates to
selected species. The amendment does not authorize a normalization model.

A source-name-only call to the existing lower-level direct search is technically
available without algorithm changes, but differs from the historical normalized
species workflow. Before Phase 2A, approve either that explicit retrieval
condition or an approved normalization model/stage with an orchestration stop.
No wrapper or alternate retrieval algorithm has been implemented here.

## Frozen species candidates and selection

`core/annotation_workflow.py:rank_species_annotations_with_llm` accepts an
already constructed recommendation DataFrame, model context and explicit model
configuration. It can rank a frozen table without rerunning database search.
The table should preserve id, type, display_name, annotation, annotation_label,
match_score, identity, tax_id, component_id/name/type, candidate_rank and
identity_rank where present, plus S001-only normalization/query provenance.
`_generate_recommendation_table` assembles that representation from
`Recommendation` objects. Freeze the complete objects as well as readable rows
so later stage boundaries cannot lose identity/taxon/component information.

The ranker has behaviors incompatible with silently treating its entire return
as approved model selections: units with <=n_return choices pass through,
source-exact matches can bypass the LLM, and `_fallback_identity_rows` uses
retrieval order on absent/invalid responses. Those choices must be explicitly
distinguished from model selections. The approved protocol forbids automatic
substitution of top-ranked retrieval candidates. An orchestration guard must
mark unselected, invalid and fallback cases as missing/failed, preserving raw
responses and per-unit selection status. The ranker's aggregate validation
events do not establish reliable selection provenance for every returned row.
Do not run this ranker unguarded or claim the approved workflow is turnkey.

Proposed approval item: a case-study-only stage runner that calls existing
search/provider/parser functions, freezes candidate objects, and fails closed
for missing/invalid selections, without changing ranking formulas, prompts or
checkpoint settings. If the current functions cannot expose the needed status,
submit a narrow implementation proposal before changing pipeline code. Such
changes are neither implemented nor approved in Phase 1.

## Species identities to final Phase 3D retrieval

`annotate_model(annotate='reactions', species_recommendations_df=selected_df,
reaction_method='rrf_grounded', reaction_resources=...)` supports an automated
handoff. `core/reaction/species_evidence.py:species_evidence` reads id and
annotation, with optional identity_status, qualifier, qualifier_status and
component_id. Only accepted whole-species chemical identities feed chemical
enrichment. Components/hasPart, non-is relationships, unsupported identities,
qualifier abstentions and contradictory identities are excluded. Legacy tables
without identity_status are treated as legacy_unassessed, not verified truth.

Supply only genuine selected rows, retaining blank id/annotation rows for
abstained/missing S001 species. Empty supplied identities suppress native
fallback for that species; missing table species fall back to SBML CVTerms,
which are absent in derived S001. Every species remains in the reaction
equation by ID even without a chemical identity. Protein/complex accessions
do not become KEGG compounds. No manual species review or reference correction
is technically required. Future use must maintain that separation.

Use separate stages, not `annotate='both'`, which runs species inference and
reaction selection without the intervening approval stops. Final P1/Q2
retrieval can be invoked through existing `build_queries` and `ReactionRetriever`
functions, but only in Phase 3A after approved species selection.

## Model-specific representation limitations

S001 encodes enzyme pools such as `eEC2721`/`hEC11137` as substrates/products,
often unchanged on both sides. Production P1 extraction recognizes structured
`EC2p7p2p1...` variables, dotted EC markers or EC CVTerms. These undelimited
eEC/hEC IDs do not match that pattern; S001 has no dotted EC CVTerms or
reaction names. No P1 EC suffix will be inferred from them. They remain
participants in the original query and provider context. Do not infer missing
digits, move pools to modifiers, or import S004 labels to improve retrieval.
This limitation is a reportable evaluation outcome, not authorization to fix it.

Reaction candidate freeze is likewise possible at lower-level retrieval,
while public `annotate_grounded` recomputes retrieval before invoking selection.
It supports injected retriever/transport objects, but no complete supported
case-study frozen-replay runner is present. A later orchestration proposal must
verify exact frozen candidate bytes and prevent retrieval/model calls crossing
approval gates. Historical frozen-request benchmark runners are examples,
not ready-to-run Cook entry points.
