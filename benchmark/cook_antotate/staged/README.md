# Staged Cook–Antotate runner

Preparation only. No Cook normalization/classification inference, retrieval or
selection has run. **No LLM is approved.** All 101 S001 species are in scope;
Phase 1 categories are descriptive, not an execution allowlist.

`runner.py` defines stage boundaries; `production_adapter.py` calls unchanged
AAAIM functions. The adapter never calls `annotate_model` or `annotate='both'`.
Each command performs exactly one stage and returns. There is no run-all command.

| Command | Existing functions | Output kind | LLM approval |
| --- | --- | --- | --- |
| normalize | `model_info.format_prompt`; `_query_structured_normalization`; `_preserve_source_names` | normalization | Required, including classification |
| retrieve-species | `_search_databases`; `_generate_recommendation_table` | species_retrieval | No LLM allowed |
| freeze-species | Lossless artifact sealing | species_frozen | No LLM allowed |
| select-species | `rank_species_annotations_with_llm`; optional `assess_species_identity_support`, `predict_species_qualifiers` | species_selected | Required, including associated calls |
| retrieve-reactions | `species_evidence.build_queries`; final `ReactionRetriever.retrieve` | reactions_retrieval | No LLM allowed; dense inference needs later execution authorization |
| freeze-reactions | Lossless artifact sealing | reactions_frozen | No LLM allowed |
| select-reactions | `provider_payload`; `execute_payload`; `classify_response` | reactions_selected | Required |

## Inputs, plans and approval binding

Use the primary repository's `aaaim/Scripts/python.exe`, even from this worktree.
The prediction input is only the verified local S001-derived SBML. Its SHA-256
is hard-pinned; annotated S004/S005 cannot be substituted. The normalization
adapter also rejects annotated SBML. Downstream stages accept only a matching
stage kind, source checksum, code fingerprint and intact canonical payload
checksum. Reference/ground-truth fields are rejected in prediction payloads.
This is an accidental-contamination/integrity check, not a cryptographic
attestation that arbitrary user-authored JSON originated from AAAIM.

An LLM approval binds stage, exact model/configuration, source checksum,
upstream artifact checksum and source/adapter hashes. A nonempty user
authorization record and `approved: true` are required. The committed
`normalization.approval.proposed.json` has **approved=false** and grants no
permission. Actual authorization files belong in ignored `_approvals/`, after
explicit user approval in conversation. No selection approval is transferable
to normalization, another model, changed input or changed code.

From this worktree, a plan-only command (no model execution) is:

```powershell
$py = 'C:\Users\janis\Documents\software_projects\janisshin\AAAIM\aaaim\Scripts\python.exe'
$stage = 'benchmark/cook_antotate/staged'
& $py "$stage/runner.py" plan --config "$stage/normalization.proposed.json"
```

The actual entry syntax, **only after a separate approval**, is:

```powershell
& $py "$stage/runner.py" normalize --config "$stage/normalization.proposed.json" --approval "$stage/_approvals/normalization.json" --execute --out "$stage/_runs/normalization.json"
```

This command has not been run with an approved configuration. `--execute`
alone is insufficient. All stage outputs must remain in ignored `_runs/`;
existing outputs are never overwritten. A later stage uses `--input` pointing
to the exact prior artifact and its own `--config`. For selection planning,
use `plan --plan-stage species_selection` (or `reaction_selection`) with the
exact frozen artifact; no model has yet been selected for those plans.

Normalization proposed fields are in `normalization.proposed.json`. Species
retrieval configuration is `species_retrieval.json`. Selection config must
explicitly specify model, output-token limit, application/SDK retry budgets, n_return,
whether to run identity support/qualifiers, effort, and whether to accept valid
deterministic bypasses. Reaction selection instead specifies reasoning_effort
and requires the existing zero-retry transport. Unknown configuration fields
are rejected rather than silently ignored.

## Species normalization and classification

AUTO classification and synonyms are produced together, using unchanged
`SYSTEM_PROMPT_AUTO`, `format_prompt(..., structured_output=True, context=True)`
and `aaaim_entity_normalization` schema. Types are chemical/protein/gene/complex/
unknown; physical complexes retain typed chemical/protein/gene components.
Each chunk must return every original species ID exactly once. Source-name
preservation is retained for chemicals. No raw-ID-only retrieval condition is
implemented. Empty names remain UNK; unsupported/ambiguous outputs are not
manually forced into a category. Invalid structured output gets the established
single semantic repair. Failed chunks remain represented as failed/unknown
without inventing synonyms, rather than dropping their species.

Normalizing all 101 with chunks of 25 means five ordinary requests, at most ten
semantic attempts, and at most 90 HTTP attempts under two application retries
and the existing two SDK retries. The approval checks the SDK default rather
than silently ignoring its nested retries. Requests, responses, repair events
and available usage are preserved locally; individual SDK retry usage may be
unavailable on failed calls.
The stage cannot invoke retrieval, ranking or qualifiers.

## Species retrieval and taxonomy guard

The established direct search accepts top_k=10; chemicals retain ChEBI. AUTO
routes proteins to UniProt, genes to NCBI Gene and physical-complex components
to their established databases. Existing validation, source-fidelity, exact
match route correction, chemistry filters, identity grouping and tie behavior
are unchanged. Protein top_k counts biological identities, so multiple tied
taxon/accession rows can exceed ten. Complex depths are per component.

Production defaults unknown taxonomy to human/mouse. A temporary, scoped
adapter intercepts `_search_one_database`: taxon-dependent UniProt/NCBI Gene
searches with no supplied taxonomy return existing empty Recommendation objects
and an explicit `unknown_taxonomy_no_default_assumed` event. It does not search
the default organisms. Established chemical alternative-route validation and
chemical components can still proceed. All original species, and unmatched
components, remain visible. This is a documented execution guard; it is not a
new biological classification rule, database substitution or retrieval formula.
S001 gives no taxonomy, so the reviewed config keeps tax_id=null.

Retrieval stages block provider entry points. Freeze retains normalized names,
types, components, all Recommendation fields, full table rows, candidate IDs,
labels, ranks/scores, identity/taxonomy/component metadata, route events,
database assignments, resource byte hashes, versions, config, source checksum,
parent digest and output digest. Candidate files are not annotations.

## Selection provenance and primary handoff

Temporary instrumentation observes existing parsers and `_fallback_identity_rows`
without rewriting their behavior. Each unit is labeled `llm_selected`,
`deterministic_bypass`, `explicit_abstention`, `retrieval_order_fallback`,
`provider_runtime_failure` or `unsupported`. Invalid-response causes and
provider failures are preserved separately from fallback origin. Production
returned rows remain in the audit, including fallbacks. A later successful
repair is distinguished from failed output.

Primary handoff accepts genuine, approved selections; valid deterministic
bypasses require their own explicit config flag within the approved selection
contract. They remain labeled as bypasses, never LLM decisions. Retrieval-order
fallbacks, invalid outputs and provider failures are excluded. Associated
identity/qualifier stages run only if explicitly enabled in the same approval;
identity unresolved/qualifier abstentions and unavailable-response qualifier
fallbacks cannot become accepted primary identities. Original fields and
reasons remain visible. Other deterministic qualifier defaults retain their
production rule labels. Their biological appropriateness is not invented here.

Unaccepted species receive blank identity rows. Existing species_evidence
contract filters whole-species is relationships and supported identities;
hasPart/component IDs do not become whole-species chemical evidence. S001
has no native identifiers to backfill missing predictions. Neither manual
corrections nor S004/S005 links enter the handoff.

Reaction retrieval uses the original S001 target plus automated handoff with
unchanged P1/Q2, selected epoch-1 encoder, CPU float32/batch64, frozen catalog,
top-100 components, equal-weight RRF k=60 and ten final candidates. It does
not require reaction references and therefore can annotate all 94 reactions
in later authorized phases. S001 enzyme-code extraction limitations remain.

## Evaluation-only process

`prepare_evaluation.py` exports namespace-preserving crossreferences from the
digest-pinned local ChEBI-to-KEGG snapshot and an empty adjudication template.
Its output and reference CSV stay outside prediction stages. `evaluate.py`
consumes only frozen species candidates, Phase 1's S004-primary/S005-checked
reference table, evaluation-only mapping and explicit adjudication decisions.

It retains original prediction/reference IDs and distinguishes direct matches,
accepted crossreference-supported matches, confirmed nonmatching decisions,
missing/ambiguous crossreferences, missing published references and review
cases. A database link alone does not become equivalence. Only explicitly
accepted reference-positive entities enter Recall@1/3/5/10 denominators; empty
denominators or insufficient requested depth produce unavailable metrics.
Missing crossreferences are not automatically errors. A future crossreference
adjudication file is evaluation preparation, never species correction input.
Selection/end-to-end metrics remain pending. No reaction accuracy denominator
exists yet; independent reaction reference curation is deferred, without
blocking subsequent reaction annotation or operational/coverage reporting.

## Tests and limits

Tests use synthetic species, mocked providers/search dictionaries, and unchanged
production function definitions loaded from source into synthetic dependency
namespaces. They do not invoke Cook retrieval or inference. The complete core
package passed a separate network-blocked import-only probe; importing is not
an end-to-end runtime or provider compatibility test. No package was installed.

Run:

```powershell
& $py -m pytest "$stage/test_runner.py" -q -p no:cacheprovider --basetemp "$stage/_test_tmp" --junitxml="$stage/test_results.xml"
```

See `preparation_report.md`, `normalization_estimate.json`,
`runtime_assessment.json`, `test_results.xml` and `algorithm_manifest.json`.
No algorithm/prompt/checkpoint edits, model-specific normalization rules,
new training or configuration tuning were made. Instrumentation is scoped to
one CLI process; it restores function bindings and is not a supported concurrent
in-process production service. Approval metadata is a record of a user's
authorization, not a mechanism for the runner to grant itself permission.
