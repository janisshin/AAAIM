# Cook–Antotate roadmap — revised execution gates

Prompt 5 and its amendment (December 4, 2026): integrate the pinned plain-Qwen
transport for all five generative call sites. **Formal execution is paused
until the user explicitly approves the final quantization configuration.**
The first NF4 formal attempt was interrupted without a completed batch or
frozen artifact; retain its private journal. See the [execution and hardware
report](staged/qwen_execution_report.md). The recommendation is one consistent
NF4 profile, based on the measured INT8 context/headroom penalty. When
separately approved, S001 normalization must use unchanged AUTO prompts,
chunks of 25, 4,096 generated
tokens, at most ten attempts including semantic repairs, and no backend retries.
Stop for review before species retrieval. No later stage is authorized and
the previous GPT-6 Luna execution plan remains suspended.

Prompt 4 assessment (December 4, 2026): **suspended the GPT-6 Luna execution plan**.
Assess plain `Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554` as the sole generative model for
normalization/classification, species selection, identity support, qualifiers
and reaction selection. The prior GPT-4o-mini proposal is historical and was
never approved. The [local feasibility report](local_qwen_feasibility/report.md)
records the proposed exact-prompt, strict-schema transport and open checkpoint,
context, runtime and validation questions. That assessment alone did not
authorize implementation or execution.

Prompt 3 update (December 4, 2026): case-study-only staged orchestration and
established AUTO normalization/classification are approved methods. Attempt
all 101 S001 species wherever supported; Phase 1 categories are descriptive,
not an allowlist. Raw-identifier-only retrieval is not approved or implemented.
No normalization or selection LLM was approved at that point.
`roadmap_phase1.md` preserves the pre-preparation roadmap. See `staged/README.md`.

Historical authority: the user's Amendment to Prompt 2, December 4, 2026. No
`cook_antotate_roadmap_v2.md` was found in the supplied model or case-study
directory. This revision implements that amendment. `roadmap_phase0.md`
preserves the original approved roadmap byte for byte; the original
model-directory roadmap remains unchanged. Differences are intentional
phase subdivision, corrected input roles and selection approval gates.

## Objective and fixed scope

Evaluate the established AAAIM pipeline, chemical species, single proteins,
protein complexes and reactions wherever applicable. Evaluation only: final
Phase 3D reaction retrieval only, no Phase 3C comparison, optimization,
fine-tuning, prompt tuning, retrieval changes or frozen-benchmark changes.
Preserve originals and unrelated work.

S001 is the sole source of model-specific prediction information. S004 is the
primary evaluation reference; S005 is the secondary reference. Neither may
enrich, correct or inform predictions, synonyms, queries or selection prompts.
Established external databases/catalogs remain permitted. Primary reaction
evaluation uses actual AAAIM-selected species identities, with no manually
corrected or ground-truth species substitutions.

No species or reaction selection model is approved for execution. Explicit user approval
of the exact model/configuration is required for paid/API and free/local
models. Defaults and historical runs are not approval. Retrieval candidates
are not annotations and must not be promoted by top-rank fallback.

## Phases

| Phase | Work and deliverables | Gate |
| --- | --- | --- |
| 0 — complete | Repository setup and protocol recovery | S005 input-role error corrected in Phase 1 |
| 1 — complete | Inventory, reference preparation, mappings, conversion, eligibility, leakage, handoff and selector inventory | Stop for review; execution blockers recorded |
| Preparation — complete | Staged runner, all-101 AUTO normalization plan, taxonomy/selection guards, isolated evaluation and synthetic tests | No actual inference/retrieval; no models approved |
| Local feasibility and integration | Verify checkpoint and isolated runtime; implement and software-test strict local Qwen interfaces; compare NF4 and INT8 on hardware only | Report and stop for final quantization approval |
| 2A normalization | Established species normalization/classification of all 101 with sealed output | Paused by Prompt 5 amendment; explicit final-config approval required; stop again before retrieval |
| 2A retrieval | Independent species top-10 retrieval and lossless candidate freeze | Separate execution authorization required; no selection |
| 2B | Review frozen species retrieval, exact downstream prompt sizes and local configuration | STOP for retrieval review and explicit species selection model/configuration approval |
| 2C | Approved species selection and associated identity support/qualifiers on frozen candidates; preserve abstentions, invalid/fallback cases and evidence | No top-rank substitution; STOP for species annotation and automated handoff review |
| 3A | Final Phase 3D P1/Q2 reaction retrieval using S001 and automated species selections; freeze candidates | Preserve the frozen fine-tuned bi-encoder; no reference corrections or curated-species arm; no selection |
| 3B | Review frozen reaction retrieval and strict selector payload/context compatibility | STOP for retrieval review and explicit reaction selection model/configuration approval |
| 3C | Approved reaction selection on frozen candidates | Approval required for local and API models |
| 4 | End-to-end performance evaluation with explicit denominators | Predictions required; report unavailable metrics for missing references |
| 5 | Error analysis: retrieval, conditional selection, unknown references and legitimate no-match | Biological review; no pipeline optimization |
| 6 | Annotated model copy, human-readable tables, structure/annotation validation and report | Preserve original and existing annotations; review additions/conflicts |
| 7 | Reproducibility documentation, commits, checksums, dependencies, costs and archive-ready artifacts | Dedicated-branch commit/push authorized; no force-push/main merge; restricted-input redistribution remains unapproved |

Report Recall@1/3/5/10 wherever candidate depth and accepted references support
them. Freeze retrieval outputs before selection. Final precision/recall,
coverage, abstention, conditional selection failure and end-to-end metrics
remain pending until approved selection runs exist. Missing annotation is
unknown, not a negative reference; published references require review.

Execute one phase at a time, report findings and stop at its review gate.
Do not install dependencies or download models without approval. Any needed
pipeline modification requires a concrete proposal and approval first.
Independent reaction ground-truth curation is deferred; absence of published
reaction annotations does not prevent later annotation/operational reporting.
Preparation does not authorize retrieval, normalization inference or selection.
