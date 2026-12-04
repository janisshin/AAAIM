# Selection implementations and readiness

No selection model is approved. This is local implementation/asset inventory,
not a recommendation, live provider check or execution authorization. Exact
identifiers below are historical/configured values, not claims of current API
availability. `selection_asset_inventory.json` records local files, required
environment versions and hashes of inspected external experiment scripts.

## Species: chemicals, proteins and complexes

All three use `core/annotation_workflow.py:rank_species_annotations_with_llm`,
default `gpt-4o-mini` (`utils/constants.py:GPT_MINI_MODEL`). Complex selection
operates per typed component, retaining identity/taxon groups; it does not
establish a whole-complex accession. Chemicals target ChEBI, proteins UniProt
or NCBI Gene according to configuration, and typed complexes route components
to the allowed databases. Protein/complex suitability on S001 is unresolved:
EC pool IDs provide no taxon, accession or subunit composition. The direct
gene/protein search defaults to human/mouse tax IDs 9606/10090, which must not
silently stand in for an unknown organism. Existing snapshots include human,
mouse and rat UniProt; NCBI Gene covers additional taxa.

`core/llm_interface.py` routes `gpt*` model names through OpenAI chat completions,
and `meta-llama*`/`openrouter/*` names through OpenRouter. Existing configured
example alternative is `meta-llama/llama-3.3-70b-instruct:free`. The species
model argument is configurable without changing algorithm code within these
routes, subject to schema/token compatibility and approval. There is no
verified exact Qwen OpenRouter selector ID in the inspected case base. Direct
`Qwen/...` or `MetaboLLM/...` names fail the supported model-prefix dispatch;
there is no native local species-model runner. A new route/transport would
require an approved integration, not merely setting the model string.

Historical May–Sershen species calls configured `gpt-5-mini-2025-08-07`,
direct ChEBI search and top 3 candidates / one returned identity. That
chemical-only reviewed case does not validate protein/complex performance
or approve that model here. No matched species selection benchmark result
for standalone Qwen or MetaboLLM was found in the inspected source/reports.
MetaboLLM's local card describes metabolomics/biochemical knowledge, not an
established ChEBI/UniProt/complex candidate-selection contract. Species
suitability remains unverified even if chemistry knowledge is relevant.

Frozen DataFrames can be given to the ranker, but the bypass/fallback behavior
in `species_reaction_handoff.md` requires a guarded, separately approved
orchestration design. API execution needs keys, OpenAI/requests/Pydantic and
compatible structured-output behavior; no local GPU is needed for an API
selector. Local Qwen/MetaboLLM would need a compatible transport, prompt/schema
validation and runtime stack. No species inference was attempted.

## Reaction GPT implementation

`core/reaction/grounded.py:provider_payload`, `execute_payload`,
`classify_response` and `annotate_grounded` implement strict grounded selection.
The base defaults are `gpt-6.1-terra`, low reasoning, 2048 output tokens,
service tier default, store false, tools empty and no automatic SDK retries.
These defaults are historical behavior only; this case manifest marks both
selection models null/unapproved. An explicit `llm_model` can select an API
model without changing retrieval. Output must pass the same strict schema,
candidate/support checks and response-model equality check. No snapshot
revision of the GPT aliases is pinned in code; model availability is untested.

Historical frozen Phase 3C validation uses `gpt-5.6-terra` with low reasoning
and 2048 output tokens, 163 reactions. Its recorded exact end-to-end result
is 102/163; this is neither conditional selection accuracy nor a prediction
for Cook final Phase 3D. The original May run used `gpt-6.1-terra` and selected
six matching IDs; its reviewed species inputs and older retrieval differ.
Provider-body construction and response classification are separable, but a
Cook frozen-request runner still needs approval and request-byte validation.

## Local Qwen and MetaboLLM implementations

The primary checkout contains separate experiments outside the selected base:

- `benchmark/scripts/phase3c_metabolm_comparison.py`, especially
  `MetaboLLMRunner`, `parse_annotation_selection_policy`, scoring/report helpers.
- `benchmark/scripts/phase3c_metabolm_sft.py` and
  `benchmark/phase3/metabolm_grounded_sft/LOADING.md`, `selected_checkpoint.json`.
- `benchmark/scripts/phase3c_metabolm_model2507280001.py`, an arbitrary-model
  reaction-evidence application, not a species selector.

Pinned base: `Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554`.
Pinned adapter: `MetaboLLM/MetaboLLM-Qwen3-4B` at
`13deefb4762ac259b35bd61a5701c7abd50b02b0`.
Both snapshot directories exist in the primary checkout beneath
`benchmark/phase3/metabolm_grounded_comparison/_hf_cache/hub/` with base shards
and adapter weights. File presence and sizes were checked, not complete
selector-weight integrity or runtime loadability. These are not available as
a wired selector in the dedicated case base. Standalone Qwen is the MetaboLLM
base, not a separately demonstrated matched standalone-Qwen comparison here.
The continued SFT adapter is local
`benchmark/phase3/metabolm_grounded_sft/_checkpoints/epoch_1`; its files exist.
No further training is authorized or proposed.

Historical inference used CUDA, unmerged LoRA, 4-bit NF4/double quantization,
bfloat16 compute, greedy decoding, max_new_tokens=512 and chunked prefill=512.
The runner uses prompted JSON and its own local chat template rather than
OpenAI constrained Responses outputs. It calls snapshot_download when loading,
so it must not be invoked as a harmless availability probe. Existing cached
assets do not authorize network/model loading. The script requires CUDA and
refuses CPU substitution.

Recorded results in `benchmark/phase3/metabolm_grounded_comparison/REPORT.md`
on the frozen 163-case pilot:

| System/policy | Exact end-to-end | Valid answered | Abstentions | Interpretation |
| --- | ---: | ---: | ---: | --- |
| GPT-5.6-terra | 102/163 | 124/163 | 39 | Historical API baseline |
| MetaboLLM, optional-confidence/rank-repair policy | 115/163 | 161/163 | 0 | Relaxed schema; 15 ranks repaired; not strict GPT protocol parity |
| MetaboLLM, strict GPT schema | 18/163 | 24/163 | — | 137 schema-invalid; confidence often missing |
| Continued task-SFT MetaboLLM | 113/163 | 158/163 | 0 | Exploratory validation; bounded adaptation, no abstention benefit |

The last row is from `metabolm_grounded_sft/REPORT.md`; it does not justify
fine-tuning or adopting a checkpoint here. No results were independently
rerun. Relaxed parsing cannot be silently substituted for the approved AAAIM
reaction validator. The local adapter is historically demonstrated for frozen
reaction candidates, but adopting its transport/parser in Cook would need a
concrete approved integration and policy decision. It is not a drop-in GPT ID.

## Hardware and dependency limitations

The RTX 3070 has 8 GB VRAM. Historical comparison reports about 5.07 GB peak
VRAM and about 7,061 seconds total recorded latency for 163 reactions. It used
512 new tokens because the full 2048-token budget with long prompts exceeded
8 GB without chunked prefill. These measurements do not certify another
prompt population or configuration. ~16 GB host RAM and GPU contention also
matter; no feasibility inference was run.

The required shared `aaaim` environment is missing Torch, Transformers,
safetensors, accelerate, PEFT and bitsandbytes (exact package presence is in
the JSON inventory). Existing `_metabolm_env` is historical and was not used,
because AGENTS.md requires `aaaim`. The historical requirements file is
`benchmark/requirements-metabolm.txt`; it pins Transformers 5.17.0, PEFT 0.21.2,
accelerate 1.10.1 and bitsandbytes 0.48.1 and references CUDA Torch installation.
The encoder inference pin is Transformers 5.16.1. This shared-environment
version conflict needs a targeted compatibility plan, not a blind install.
No package changes occurred.

Changing among compatible GPT API IDs is a configuration action after approval;
adding local Qwen/MetaboLLM to species or reaction workflow requires integration
and validator/provenance checks. Both free and paid models require explicit
approval at Phase 2B/3B before any selection run. Recommendations, cost estimates
and live availability checks are deferred to those checkpoints.
