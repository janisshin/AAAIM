# Cook–Antotate roadmap — revised execution gates

Prompt 8 completed the separately sealed [fixed-order exact-ID normalization
experiment](staged/exact_id_normalization_report.md). All 101 S001 rows passed
application validation; 100 have known types. The 51 jointly accepted rows
matched Prompt 6, whose seal and raw artifacts are unchanged. The exact-ID
condition is recommended for species retrieval, but it is not designated the
new primary condition and **no retrieval or selection is authorized**.

Prompt 7 completed the [offline normalization failure audit](staged/normalization_failure_audit.md).
The Prompt 6 seal is unchanged. All seven responses were structurally valid;
four failed exact-ID application validation. This decision point preceded the
separate Prompt 8 authorization above.

Prompt 6 (December 4, 2026): the user approved one final plain-Qwen **NF4**
configuration for the formal pipeline and authorized a fresh run of
**S001 normalization and classification only**. See its
[formal run report](staged/qwen_normalization_report.md): all 101 rows were
sealed, with 51 accepted and 50 retained as failed/unknown. Stop for review
before species retrieval; no downstream stage is authorized. The GPT-6 Luna
execution plan remains suspended.

Prompt 5 and its amendment are historical: the plain-Qwen transport was
integrated, and the original NF4 attempt was interrupted without a completed
batch or frozen artifact. Its private journal is retained separately; the
[hardware comparison](staged/qwen_execution_report.md) motivated the NF4
decision on measured GPU headroom, not annotation quality.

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
| Local feasibility and integration — complete | Verified checkpoint and isolated runtime; implemented and software-tested strict local Qwen interfaces; compared NF4 and INT8 on hardware only | Prompt 6 approved final NF4, not downstream execution |
| 2A normalization — complete | Prompt 6 sealed all 101 S001 rows: 51 accepted, 50 failed/unknown | Review semantic failure coverage before authorizing retrieval |
| 2A normalization failure audit — complete | Prompt 7 verified and replayed all seven attempts offline; documented ID errors, repair limits, whole-batch losses and downstream exposure | Historical review gate; Prompt 8 authorized only the exact-ID experiment |
| 2A exact-ID experiment — complete | Separate seal: 101 accepted, 100 known type, five initial successes, no repairs; baseline unchanged | Review condition choice and explicitly authorize species retrieval before execution |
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
