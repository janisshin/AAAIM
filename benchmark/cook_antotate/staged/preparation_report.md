# Staged pipeline preparation report — December 4, 2026

Preparation and synthetic testing only. No Cook model inference, normalization
response generation, retrieval or selection occurred. Request prompts were
rendered locally only to estimate size; no generated labels or candidates
exist. No packages, environments or weights were installed or downloaded.
No production source, prompts, ranking formulas or frozen benchmarks changed.

## Implementation

`runner.py` provides independent normalization/classification, species retrieval,
species freeze, species selection/associated qualifiers, reaction retrieval,
reaction freeze and reaction selection commands. `production_adapter.py` invokes
existing AAAIM functions and observes parser/bypass/fallback behavior. See the
stage/function table and commands in `README.md`. Approval contracts bind exact
config, model, source SBML checksum, frozen input checksum and code hashes.
The proposed approval file is false; no normalization or selector is approved.

All 101 S001 species are attempted through established AUTO normalization.
The 60/3/38 Phase 1 categories are retained as historical inventory, not an
allowlist. Chemical, protein, gene and typed-complex branches remain as in
AAAIM. Protein-bound states/enzyme pools are not forced into a new category;
normalization can return supported types/components or unknown/UNK. Failed
chunks and empty/unsupported paths retain their original species IDs.

## Established normalization and recommendation

Entry points: `core/model_info.py:format_prompt`,
`core/annotation_workflow.py:_query_structured_normalization`,
`_normalization_response_format`, `_parse_structured_normalization`,
`_preserve_source_names`, and `core/llm_interface.py:get_system_prompt` /
`query_llm_message`. Prompt: `utils/constants.py:SYSTEM_PROMPT_AUTO` plus
`format_prompt` AUTO structured instructions; schema:
`aaaim_entity_normalization` in `_normalization_response_format`. Classification
and names/components are returned in the same response. One bounded semantic
repair is existing behavior. Empty names become UNK, rather than guessed IDs.

Established default is `gpt-4o-mini`. Historical May–Sershen used
`gpt-5-mini-2025-08-07`. **Recommended normalization only:** explicitly pin
`gpt-4o-mini-2024-07-18`, AUTO, structured validation, S001 context and source
fidelity; chunks=25, output limit=4096 per request, max logical requests=10,
application retries=2 and existing SDK retries=2 (both in the approval contract).
No temperature/reasoning override is introduced; these
are existing Chat Completions defaults. This matches the existing species
transport/schema family without introducing another local model integration.
It is a preparation recommendation, not an accuracy claim or execution approval.

OpenAI documents this snapshot's structured-output support and standard token
prices of $0.15/M input and $0.60/M output. It is deprecated with shutdown
January 14, 2027; the historical GPT-5-mini snapshot shuts down December 11,
2026. Reassess and approve another exact configuration if execution is deferred;
do not silently migrate. [Model](https://developers.openai.com/api/docs/models/gpt-4o-mini),
[structured output](https://developers.openai.com/api/docs/guides/structured-outputs),
[deprecation dates](https://developers.openai.com/api/docs/deprecations).

Compatible `gpt*` identifiers can be configured through the current species
transport, and existing OpenRouter routes remain code-supported. Account/model
availability and output quality were not tested. Local Qwen/MetaboLLM species
normalization has no established adapter here and would need another approved
integration; no such model is recommended by analogy to reaction experiments.
Normalization and species/reaction selection now have independent configuration
and approval contracts. No selector is inherited from normalization.

## Requests, token estimate and cost

Existing source-only prompt rendering for five chunks (25+25+25+25+1) produced
5,943–9,904 approximate input tokens including system/schema text, using
characters/5 to characters/3 rather than an unavailable exact tokenizer.
Planning output range: 4,000–10,000 tokens total. Estimated ordinary cost:
**$0.0033–$0.0075**, without cache discounts. At most ten semantic attempts and
90 HTTP attempts under nested application/SDK retries give an illustrative high
retry scenario of about **$0.248**, not a guaranteed bill or enforced dollar cap.
Repair prompts, tokenizer behavior and provider retry billing can differ.
`normalization_estimate.json` records the arithmetic and official source links.
No API/model-list call was made and no account quota was tested.

## Retrieval, freezing and selection guard

Direct species search already accepts top_k=10. Chemical identities remain
ChEBI; proteins/gene/components retain UniProt/NCBI Gene and existing grouping.
The source-level synthetic dictionary test confirms ten candidates without
changing ranking. Identity ranks can group multiple accessions/taxa and complex
depth applies per component. Full Recommendation objects and readable rows,
normalized queries/types/components, ranks/scores, taxon and routing metadata,
resource hashes/versions, config, source hash and output hashes survive freeze.

S001 taxonomy is unknown. A scoped guard returns existing empty Recommendation
objects for taxon-dependent searches instead of allowing production's implicit
human/mouse default. This keeps unsupported species/components represented,
while established chemical routes remain available. No organism is inferred
from eEC/hEC prefixes or references.

Selection consumes a matching frozen artifact. Existing bypasses, genuine
selections, abstentions, invalid-response fallbacks, unsupported units and
provider/runtime failures remain separately auditable. Invalid/fallback rows
cannot enter the accepted handoff. Valid deterministic bypasses may enter only
if explicitly enabled in the later approved selection config, always labeled.
Associated identity support/qualifier prediction uses the same approved species
selection model only when explicitly enabled; unavailable-response qualifier
defaults are excluded from accepted handoff. Other existing qualifier rules
remain visible. Blank identity rows retain unannotated species.

Final reaction retrieval uses unchanged P1/Q2 and original S001 plus actual
AAAIM species selections; it needs no published reaction annotations. All 94
reactions remain available for annotation. Independent reaction ground-truth
curation is deferred. There is no reference-derived species correction arm.

## Evaluation separation

Predictions stay in original ChEBI/UniProt/NCBI Gene/KEGG reaction namespaces.
`prepare_evaluation.py` prepares a verified external crossreference catalog for
evaluation only; `evaluate.py` joins frozen candidates to S004-primary/S005-
checked published references. Direct matches, adjudicated crossreference matches,
explicit nonmatches, missing/ambiguous mappings, missing published references
and review cases are distinct. No database crossreference alone proves biological
equivalence; no missing map is automatically an error. Accepted reference
populations must be explicit before Recall@1/3/5/10 is available. Selection
and end-to-end metrics remain pending, as do reaction accuracy metrics without
references. Operational and coverage reporting remains possible later.

## Runtime and reproducibility

The current required `aaaim` environment **already imports the complete core
package successfully** with network connections blocked. Earlier Phase 0/1
missing-package lists included libraries not required for these early stages.
Normalization/classification/direct species retrieval require Python 3.12,
libSBML, Antimony, NumPy, pandas, RapidFuzz, OpenAI, requests, dotenv, Pydantic,
tqdm and ChromaDB (the last is imported eagerly even for direct lookup).
All are present; direct search needs no downloaded embedding model or GPU.
Import success is not provider compatibility or actual retrieval validation.

Torch, Transformers and safetensors are later reaction-retrieval requirements;
local selectors additionally need PEFT, accelerate, bitsandbytes and a compatible
GPU stack. They remain absent from required `aaaim`, and are not needed to
prepare or call the early API/direct-search stages. No replacement environment
was created or used. Recommended non-disruptive solution: retain existing
`aaaim` and its recorded installed early-stage versions (`runtime_assessment.json`
and `requirements-species-current.txt`); approve early execution separately.
Before reaction/local-selector work, propose a targeted shared-environment
dependency change with version-conflict checks and approval. Do not blindly
install historical training/local-selector requirements into concurrent work.

## Tests, deviations and remaining approvals

The synthetic suite covers independent stages; wrong/missing approvals; exact
config/code/input binding; all 101 synthetic species; failed normalization;
unknown taxonomy; top-10 production search with fixture dictionaries; lossless
freeze and tamper detection; frozen-only selection; production parser/ranker
fallbacks/bypasses; provider failures; qualifier-failure rejection; namespace/
crossreference distinctions; reference-file rejection; and unchanged production
source. The public CLI rejects the committed unapproved plan before importing
production or reading the actual model. Tests use unchanged source function
definitions with synthetic dependencies to avoid actual model retrieval.
The final machine-readable result is in `test_results.xml`.

Final run: **32 passed**, zero failures/errors/skips. One installed AnyIO pytest
plugin emits a pytest-10 migration warning; it does not affect the checks.

Narrow differences from high-level production: separate stop/freeze commands;
unknown-taxonomy empty-result guard; failed chunks retained as unknown; provenance
instrumentation; explicit acceptance of valid bypasses; rejection of invalid/
fallback handoff identities; and associated qualifier-failure guard. No production
code changes were necessary. No raw-identifier-only condition is implemented.

Remaining decisions: explicit approval of the proposed normalization model and
configuration; later independent species-selection and reaction-selection
models/configurations (including ancillary qualifier and bypass policy); reviewed
evaluation crossreference equivalences; and approval before later dependency
installation. No immediate package installation is needed for early stages.
Stop here: preparation does not authorize any actual normalization or retrieval.
