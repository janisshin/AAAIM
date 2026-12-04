# Cook–Antotate roadmap — revised execution gates

Prompt 3 update (December 4, 2026): case-study-only staged orchestration and
established AUTO normalization/classification are approved methods. Attempt
all 101 S001 species wherever supported; Phase 1 categories are descriptive,
not an allowlist. Raw-identifier-only retrieval is not approved or implemented.
No normalization or selection LLM is approved. `roadmap_phase1.md` preserves
the pre-preparation roadmap. Preparation/testing is complete; actual execution
remains pending explicit normalization-model approval. See `staged/README.md`.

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

No species or reaction selection model is approved. Explicit user approval
of the exact model/configuration is required for paid/API and free/local
models. Defaults and historical runs are not approval. Retrieval candidates
are not annotations and must not be promoted by top-rank fallback.

## Phases

| Phase | Work and deliverables | Gate |
| --- | --- | --- |
| 0 — complete | Repository setup and protocol recovery | S005 input-role error corrected in Phase 1 |
| 1 — complete | Inventory, reference preparation, mappings, conversion, eligibility, leakage, handoff and selector inventory | Stop for review; execution blockers recorded |
| Preparation — complete | Staged runner, all-101 AUTO normalization plan, taxonomy/selection guards, isolated evaluation and synthetic tests | No actual inference/retrieval; no models approved |
| 2A | Established species normalization/classification of all 101, then independent top-10 retrieval/evaluation and candidate freeze | Explicit exact normalization-model/config approval before LLM calls; no selection |
| 2B | Species selection model assessment, exact versions, compatibility, hardware and cost | STOP for explicit model/configuration approval |
| 2C | Approved species selection on frozen candidates; preserve abstentions, invalid/fallback cases and evidence | Approval required; no top-rank substitution |
| 3A | Final Phase 3D P1/Q2 reaction retrieval/evaluation using S001 and automated species selections; freeze candidates | No reference corrections or curated-species arm; no selection |
| 3B | Reaction selection model assessment, frozen-payload compatibility, versions, hardware and cost | STOP for explicit model/configuration approval |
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
