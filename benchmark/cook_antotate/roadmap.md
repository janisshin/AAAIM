# Cook–Antotate roadmap — revised execution gates

**Current checkpoint: Prompt 16D added portable archival verification. Worktree cleanup is on hold.**

The [final report](manuscript/FINAL_CASE_STUDY_REPORT.md), [manuscript draft](manuscript/MANUSCRIPT_CASE_STUDY_DRAFT.md),
[supplementary methods](manuscript/SUPPLEMENTARY_METHODS.md), and
[publication index](manuscript/FIGURE_AND_TABLE_INDEX.md) use the frozen
species and corrected reaction results throughout. The
[quantitative claims ledger](manuscript/QUANTITATIVE_CLAIMS_LEDGER.csv)
traces the reported numbers to their sources.

The [archive manifest](ARCHIVE_MANIFEST.md) records the verified private
archive and publication boundaries. The [artifact inventory](artifact_inventory.json)
and [reproducibility manifest](reproducibility_manifest.json) map the retained
data, code and dependencies. The [cleanup plan](repository_cleanup_plan.md)
is conditional on separate approval and successful restoration checks.
The owner waived the second private backup. Retain the worktree through
author review and until the six unreadable paths have been inventoried,
the final checkpoint has been tagged, and removal has been explicitly
approved. [Archival verification](FINAL_ARCHIVAL_VERIFICATION.md)

The [integrated analysis](staged/integrated_error_analysis_report.md) examined
the four discordant comparisons and joined all 57 eligible reactions to the
frozen species evidence. The RRF top ten hit all 27 strict references with
missing or mapping-disagreeing chemical evidence, and Qwen selected 26 of
those references. The single strict selection disagreement concerned
stereochemical specificity. Prompt 16 publication packaging remains separate.

The [reaction evaluation](staged/reaction_evaluation_report.md) scored 49
strict reference transformations. RRF rank one matched 46 and grounded
Qwen selection matched 48, with three paired gains and one loss. All 57
eligible transformations received an annotation. The eight unresolved cases
contributed to coverage only. The 37 verified sinks were evaluated separately
as deterministic structural exclusions.

The [corrected Phase 3D baseline](staged/corrected_reaction_baseline_report.md)
is now primary for reaction evaluation and manuscript reporting. It retains all
94 audit rows, with 37 deterministic structural exclusions and verified reuse
of all 57 eligible reaction predictions. The pre-REG-001 Prompt 11-R and 12B
freezes remain the historical experiment for reproducibility.

The [reference construction report](staged/reaction_reference_construction_report.md)
records 49 supported KEGG matches among 57 transformations, eight unresolved
transformations, and 37 verified modeling sinks that the restored upstream
REG-001 default would exclude before retrieval and selection. The frozen
Cook–Antotate run predates the restored filter and remains the historical
baseline.
Reference construction used the original equations, published model annotations,
model-implied EC numbers and the full frozen KEGG reaction catalog. The
row-level reference and evidence remain local. Prompt 14C reports reaction accuracy.

The [offline reviewer preparation report](staged/reaction_review_preparation_report.md)
records the verified source-ordered dataset of 94 reactions and the separate
all-pending initial state. The local reviewer displays the original S001 model,
the automated species handoff and the frozen KEGG evidence. It supports
explicit progress export/import and complete review export. This checkpoint
prepared the interface and used synthetic fixtures to test decisions.

Cook–Antotate is now an approved practical end-to-end application case study:
what a computational biologist encounters when submitting an unannotated
model to AAAIM. Prompt 14B.3 establishes the primary reaction baseline while
retaining the historical automated prediction freezes. Main objectives are coverage, agreement with published
species annotations, retrieval/selection contributions, realistic
post-annotation quality review, manual curation requirements, biological and
computational limitations, and local execution feasibility.

Prompt 13 evaluated the existing published species annotations using the
unchanged AAAIM KEGG–ChEBI cross-reference resource. Final agreement among
evaluated annotations is 18/27 (66.67%) for unique mappings and 30/41 (73.17%)
for any mapped identifier. Full mapped-population recovery is 18/35 (51.43%)
and 30/50 (60.00%); all-species annotation coverage is 54/101 (53.47%). These
are database cross-reference proxies, not independent biological precision,
recall or accuracy. All prior predictions remain unchanged. See the
[species evaluation report](staged/species_evaluation_report.md),
[aggregate results](staged/species_evaluation_results.json) and
[five preliminary figures](staged/prompt13_figures/aggregate_source.json).
No inference, retrieval, manual mapping adjudication, prediction correction
or model export was executed in Prompt 13.

## Approved practical evaluation and remaining checkpoints

| Checkpoint | Scope | Status / gate |
|---|---|---|
| Automated execution through Prompt 12B | Normalization, retrieval, ranking, support, qualifiers, accepted species handoff, recovered reaction retrieval and grounded reaction selection | Complete and frozen; preserve the automated baseline |
| Prompt 13 — species annotation evaluation | Published species annotations and existing database cross-reference mapping; coverage, paired ranking comparison and preliminary attribution | Complete; 259 software tests passed; no prediction changes |
| Prompt 14A — reaction review preparation | Offline interactive reviewer for all 94 proposed annotations, sealed dataset, JSON progress and export validator | Complete. All actual decisions remain pending |
| Prompt 14B — end-user reaction review | Prediction-visible accept, reject, correct or uncertain outcomes | Explicit approval required; post-annotation user review, not a blinded independent benchmark |
| Prompt 14B.2 — source-based KEGG reaction reference | Original model equations, published species annotations, model-implied ECs and full KEGG catalog, with independent sink verification | Complete; 94 reference rows, 49 supported identifiers and eight unresolved transformations. Accuracy evaluation is a later checkpoint |
| Prompt 14B.3 — corrected primary reaction baseline | Integrate REG-001, verify structural exclusion and reuse equivalent eligible predictions | Complete; 37 structural exclusions, 57 verified reused predictions, zero new retrieval or inference |
| Prompt 14C — reaction evaluation | Evaluate the corrected baseline against the separately constructed reaction reference | Complete. Strict Qwen exact-match accuracy 48/49 and RRF rank-one accuracy 46/49. All 37 modeling sinks were structurally excluded |
| Prompt 15 — error analysis | Species-to-reaction evidence, paired selection changes, unresolved references and equation-group sensitivity | Complete. Verified analysis of frozen outputs, with no retrieval, inference or adjudication |
| Prompt 16A — archival preparation | Canonical publication, verified private archive, provenance, recovery and cleanup plan | Complete. Retain worktree through manuscript work |
| Prompt 16B — manuscript preparation | Final report, manuscript draft, supplementary methods, figure and table index, and verified claims ledger | Complete. Author review remains |
| Prompt 16C — cleanup decision | Verify publication, private archival recovery and relocated evaluation | Archive and results verified. Historical verifier portability and final preflight remain open. The second backup was waived. Removal requires separate approval. |
| Prompt 16D — portable archival verification | Verify saved results from a detached checkout and resolve the ignored-directory inventory | Portable verification implemented. Six ignored paths remain unreadable. Tagging and removal remain on hold. |

Prompt 14B.2 authorizes a source-based KEGG reaction reference for this model.
Its unresolved chemistry remains available for adjudication. The practical
end-user review remains a separate checkpoint, and this reference construction
does not authorize reaction accuracy calculation. The old candidate-blind
reviewer remains archived.
Historical decisions, reference limitations and all Potential Upstream
Improvements below are retained as history. Nothing here reclassifies
cross-references as accepted biological equivalences or makes a reaction
accuracy claim. Future user-reviewed outcomes must remain distinct from the
unchanged automated baseline.

### Completed Prompt 12B automated execution
The approved pinned local Qwen/NF4 positional-support condition completed once
on all 94 frozen reactions, preserving source order and all ten candidates.
There were **94 valid selections, zero abstentions, zero invalid responses,
zero runtime failures and zero interrupted/unexecuted requests**: 57/57
transformations and 37/37 degradation sinks selected. No repair, retry,
fallback, retrieval recomputation, species rerun or annotated-model export
occurred. This is automated selection coverage, not biological accuracy.

The [reaction selection report](staged/reaction_selection_report.md) and
[aggregate results](staged/prompt12b_evidence/results.json) record 240 unique
software test passes, fresh matching tokenizer/grammar fingerprints, all 94
independently verified raw/terminal checkpoints, and unchanged prior artifacts.
The single execution segment took 36.90 minutes, with 293,238 input / 28,753
output tokens and peak allocated/reserved GPU memory 3,570.08/5,614 MiB.
Selections by RRF rank: 85 at rank 1, four at rank 2, three at rank 3, two at
rank 5. All 37 sinks selected their respective top-ranked candidate; 23 chose
the recurring retrieval top candidate. These are descriptive model behaviors.

Local freeze:
`staged/_prompt12b_private/formal/reaction-selection-frozen.json`.
Canonical seal:
`d8e523782aefe4c9a8cb24dbfa4146cc925d95725797784edc15b6ad5fca2c31`.
Serialized SHA-256:
`b3e43863187be6aaab8d2fcceba6531c37f2026c17b490f404aa9245382ccf43`.

Prompt 12B adopted the tested positional-support grammar and authorized
continuation only for untouched requests after verified interruption resolution.
Completed or interrupted requests must never be regenerated automatically;
persisted raw data and final aggregation can be recovered without inference.
No continuation was needed. Independent species equivalences and accepted
reaction positives remain zero; biological accuracy and reaction recall are
unavailable. Next work requires explicit approval for independent reference
preparation/evaluation, abstention adjudication and error attribution. Preserve
the complete automated lineage; do not export an annotated model yet.

### Completed Prompt 12A preparation
The [reaction selection feasibility report](staged/reaction_selection_feasibility_report.md)
records tokenizer-only verification of the full 94 frozen grounded requests.
With production instructions and all ten candidates unchanged, inputs span
1,601–4,816 tokens; the 2,048 output reserve yields 3,649–6,864 combined,
with at least 1,328 tokens of headroom under 8,192. An isolated adapter
renders requests without retrieval. Original and candidate-specific
LLGuidance grammars retain valid selection and abstention. Exclusive
response checkpoints and readback after induced sealing failure were
verified on software fixtures. Recommend Prompt 12B use the verified plain
Qwen/NF4 profile, one frozen reaction per request, 8,192/2,048 limits,
and zero repairs or retries. The recommended positional-support grammar
matches offered ID/rank pairs and requires the selected evidence in any
support-array position. Adoption, interruption policy, and execution
require explicit approval. Independent reaction recall remains unavailable;
formal selection, reference evaluation and error analysis are pending.

### Completed Prompt 11-R recovery
The single authorized recovery persisted and independently verified all 94
reaction records (57 biochemical transformations, 37 degradation sinks).
The [reaction retrieval recovery report](staged/reaction_retrieval_recovery_report.md)
records the unchanged scientific configuration, 94 validated checkpoints,
and seal `e7a9f14afa9b5fdb5cfb189a7bd0900b42de0abdb5ba417dddcd1d6bc4175c65`.
The local freeze is `staged/_runs/prompt11-reaction-retrieval-recovery-v1/reactions-frozen.json`;
serialized SHA-256 `b3dc5a5f2998e61a43b4dc705137c1fc0465c9d24f4e92009986d5beaf3422da`.
All 94 records have ten usable grounded evidence entries; selection is not
authorized. No further retrieval is authorized. The original Prompt 11
attempt remains a computation with failed persistence, not a freeze.

Persist validated intermediate results during expensive computations, and
exercise final serialization and sealing during preflight. Computation alone
is insufficient if the results cannot be recovered and verified. Prompt 11-R
made these changes only in the case-study adapter and did not change science
or the reference isolation guard.

### Historical Prompt 11 attempt
Prompt 11 superseded the historical handoff/retrieval stops below. All 101
species were preserved and the 54 supported, qualifier-valid chemical
identities activated. Handoff: `staged/_runs/prompt11-species-handoff/accepted-species-handoff.json`,
seal `5cb6c49b52759b1fbc56b4e0a60935a6b8ea3599ff90f47c52e33f79517fb87a`.
The full evidence accounting matched: 57 reactions with some evidence, 37
without, 0 complete, 272/380 participant incidences (272/343 transformations).

Fresh exact-ranking parity passed both synthetic fixtures and all 22 existing
May verification Top-100 BM25/dense/RRF orders. Main and opt-in tests covered
211 unique passed cases. The final production P1 BM25 + Q2 epoch-1 BGE-small
CPU float32 condition ran once: batch maximum 64, max 256 CLS/L2, depth 100
each, equal RRF k=60, final ten; all 94 reactions (57 transformations, 37 sinks).
The journal reports ten candidates for each, but final sealing rejected the
technical `resources.reference_runtime` key under the existing isolation guard.
In-memory candidate arrays were not persisted and were lost on process exit.
**The original run has no valid reaction freeze or reaction artifact seal.**
All 101 protected prior files and production source remained
unchanged. Five new persistence regressions pass (216 unique passed tests total).

See the [handoff report](staged/species_handoff_report.md),
[retrieval failure report](staged/reaction_retrieval_report.md) and
[historical recovery proposal](staged/prompt11_recovery_proposal.md).
Prompt 11-R subsequently approved and applied the case-study persistence
patch and ran the same condition once. The failed attempt, original contract
and valid handoff were preserved. No generative inference, selection, annotation assignment,
reference-assisted prediction, ablation or production changes occurred.
Independent species and reaction adjudication remains pending; reaction
Recall@1/3/5/10 is unavailable (accepted-positive denominator zero).
The valid freeze now exists; reaction selection stays blocked until tokenizer-only
context/schema/grammar assessment is complete and configuration is explicitly
approved. Qwen is proposed, not approved. End-to-end evaluation and error
analysis remain pending.

### Completed Prompt 10C checkpoint
The guarded low-effort qualifier run completed after fresh production preflight
and all 83 unique applicable tests passed. Two initial requests (30 + 24 groups)
produced **54 valid LLM `is` assignments**, with no repairs, unavailable modeled
decisions, failures or application adjustments. All 101 species remain:
54 qualified supported identities, two identity-unresolved and 45 without a
provisional identity. Production source and all 95 protected prior files are
unchanged. The new assessment seal is
`eeb7ed1aa75cc4b1ea5467e586e91e3dadb0cb9c8319238637d505299926cb25`.
See the [qualifier report](staged/species_qualifier_report.md),
[aggregate results](staged/prompt10c_evidence/results.json) and
[completion verification](staged/prompt10c_evidence/completion.json).
Potential production chemical evidence remains 54 species, 57/94 reactions
with some evidence, 37/94 with none, 0/94 completely covered and 272/380
participant incidences: no qualifier-attributable coverage change. These are
read-only availability counts, not retrieval or biological accuracy results.
Independent candidate-blind reference review remains pending; no high-effort
inference, partial primary acceptance, upstream PR, handoff activation or
reaction retrieval/selection occurred. The next checkpoint requires explicit
handoff and retrieval approval.

### Prompt 10C authorization and preserved primary condition
The user approved only the 54 identity-supported provisional annotations, logical
batches 30 + 24, existing pinned Qwen/NF4/BF16/LLGuidance runtime, 8,192 combined /
4,096 output tokens, two initial / four total attempts, one existing semantic
repair per batch and no backend retries. A case-study adapter will preserve
production grouping, scientific instructions, rules and valid application
adjustments, while marking failed modeled qualifiers unavailable separately
from retained supported identities. Full preflight/regression must pass before
model weights load. High-effort inference, primary partial-response recovery,
general production changes, upstream PRs, final handoff and reaction execution
remain unapproved. Independent biological review remains pending.

Prompt 10B-R3 and identity-only Prompt 10B are complete.
After the user-reported manual disabling of Smart App Control, the same
libSBML 5.21.1 binary loads and S001 parses. Dependencies, algorithm/checkpoint
fingerprints and all frozen parents remain unchanged. Fresh actual production
preflight matched all ten expected batches and budgets; all 60 unique staged
tests passed across the full suite and opt-in Prompt 10B command. Ten formal
requests completed, no repairs/failures: **54 supported provisional identities,
two explicit unresolved, 45 without a provisional identity**, preserving all
101 species and 94 reactions. The intermediate identity freeze is not a final
accepted annotation or an automatic reaction handoff.

See [identity results](staged/identity_support_report.md),
[environment recovery](environment_recovery/resume_r3/report.md), and
[post-run preservation](environment_recovery/resume_r3/completion_verification.json).
Tokenizer-only qualifier sizing recommends low effort, logical batches 30 + 24,
fixed-order exact row IDs, two initial / four total attempts, and explicit
unavailable-response handling. This configuration and its guarded qualifier
adapter received explicit approval in Prompt 10C subject to successful testing
and preflight. **STOP after Prompt 10C before handoff**; no
reaction retrieval or selection is authorized. Independent reference review
remains pending and no biological-accuracy claim is made.

## Historical recovery gates through Prompt 10B-R2

At the earlier checkpoint Prompt 10B-R remained **blocked before formal inference**. Read-only diagnostics
found the same libSBML native failure inside and outside the agent sandbox:
WinError 4551 and Code Integrity signing/policy events 3033/3077. Package versions
and frozen parents remain unchanged. No remediation or inference was performed.
The [recovery report](environment_recovery/report.md) requests an ordinary-user
PowerShell comparison and policy-compliant remediation review. Stop before any
package/security/environment change; successful native/context recovery, fresh
production preflight and the complete staged regression suite are still required
before the approved identity-only run can resume. No qualifier/reaction run is
authorized.

Recovery follow-up: the user reproduced the same import block in ordinary
PowerShell. It is not specific to agent execution. `CiTool.exe -lp -json`
initially returned access denied. The user then approved administrator-run
read-only diagnostics: [policy identification](environment_recovery/policy_report.md)
confirmed Smart App Control's active `VerifiedAndReputableDesktop` base as the
direct blocker. No remediation is authorized; inference remains stopped pending
further approval. No package or security-policy change occurred.

Prompt 10B-R2 [supported remediation assessment](environment_recovery/remediation_options/report.md)
is complete. Eight current Windows native artifacts from PyPI/conda-forge
(5.21.1, 5.21.2, 5.22.0) are unsigned. Microsoft provides a Smart App Control
submission route; an unsent draft is prepared. WSL2/RTX 3070 is a documented
contingency requiring a new approved environment, portability changes and full
validation. No submission, remediation or inference is authorized or performed.

Prompt 10A completed [exact-ID species ranking](staged/species_ranking_report.md):
45 Qwen selections and 11 approved single-candidate bypasses are frozen as
**provisional**, not accepted annotations. The candidate-blind offline
reference reviewer remains available independently; equivalence decisions
are pending. Prompt 10B approved low-effort identity support with five-unit
case-study batching and positional exact-ID decoding. The
[identity support checkpoint](staged/identity_support_report.md) was blocked
by a Windows libSBML load restriction until R3. Its execution and freeze are
now complete as recorded above. Qualifier assignment remains the next
separately gated inference stage. No reaction stage is authorized.

Prompt 9 designated Prompt 8 exact-ID normalization as the **primary
condition**, preserving the Prompt 6 baseline. The [species retrieval
report](staged/species_retrieval_report.md) records the verified top-10
candidate freeze: 56 of 101 species have candidates, all ChEBI. Reference
recall is unavailable pending independent cross-reference adjudication.
Selection sizing was completed before the separate Prompt 10A ranking approval.

Prompt 8 completed the separately sealed [fixed-order exact-ID normalization
experiment](staged/exact_id_normalization_report.md). All 101 S001 rows passed
application validation; 100 have known types. The 51 jointly accepted rows
matched Prompt 6, whose seal and raw artifacts are unchanged. The experiment
itself did not authorize retrieval or selection.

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

Prompt 10A approved local Qwen for the completed ranking checkpoint; Prompt 10B
approved the identity-only condition above. Explicit approval of each further execution and exact configuration is required
for API and local models. Defaults and historical runs are not approval.
Retrieval candidates and provisional ranking results are not annotations;
retrieval-order fallback is diagnostic only.

## Historical phase framework

The following original phases and gates are retained for protocol history.
Later prompt approvals supersede earlier stops. Remaining phases 4–7 and
independent-reference prerequisites are superseded by the practical Prompt
13–16 checkpoints above; they are not additional mandatory benchmark work.

| Phase | Work and deliverables | Gate |
| --- | --- | --- |
| 0 — complete | Repository setup and protocol recovery | S005 input-role error corrected in Phase 1 |
| 1 — complete | Inventory, reference preparation, mappings, conversion, eligibility, leakage, handoff and selector inventory | Stop for review; execution blockers recorded |
| Preparation — complete | Staged runner, all-101 AUTO normalization plan, taxonomy/selection guards, isolated evaluation and synthetic tests | No actual inference/retrieval; no models approved |
| Local feasibility and integration — complete | Verified checkpoint and isolated runtime; implemented and software-tested strict local Qwen interfaces; compared NF4 and INT8 on hardware only | Prompt 6 approved final NF4, not downstream execution |
| 2A normalization — complete | Prompt 6 sealed all 101 S001 rows: 51 accepted, 50 failed/unknown | Review semantic failure coverage before authorizing retrieval |
| 2A normalization failure audit — complete | Prompt 7 verified and replayed all seven attempts offline; documented ID errors, repair limits, whole-batch losses and downstream exposure | Historical review gate; Prompt 8 authorized only the exact-ID experiment |
| 2A exact-ID experiment — complete | Separate seal: 101 accepted, 100 known type, five initial successes, no repairs; baseline unchanged | Prompt 9 designated this the primary condition |
| 2A retrieval — complete | Direct top-10 and verified lossless S001 candidate freeze; 56/101 candidate-bearing | No changes to taxonomy, retrieval, or frozen data |
| 2B retrieval review — complete; reference adjudication pending | Candidate-blind queue; no accepted target equivalences; exact unbatched selection sizing | STOP for independent mapping review and explicit selection configuration/attempt/bypass approval |
| 2C.1 species ranking — complete | Prompt 10A positional exact-ID ranking and frozen provisional choices; candidate-blind review evidence prepared independently | No accepted annotation, support or qualifier inference |
| 2C.2 identity support — complete | R3 verified unchanged native/runtime/frozen inputs, passed fresh production preflight and all 60 unique tests; ten requests sealed 54 supported / two unresolved identities, preserving 45 missing identities | Intermediate freeze only; independent biological review pending; STOP before qualifiers |
| 2C.3 qualifier assignment and authorized handoff — complete | Prompt 10C: 54 valid modeled `is` qualifiers, all 101 species sealed; Prompt 11: distinct accepted-species handoff activated with 47 explicitly unannotated | Automated validation acceptance only; independent biological review pending |
| 3A original attempt — failed; preserved | One final P1/Q2 CPU condition computed all 94; final metadata sealing failed and candidate arrays were lost | Historical failure; recovery subsequently approved separately |
| 3A authorized recovery — complete | Prompt 11-R persisted and independently verified all 94 reaction retrieval records under the identical scientific condition | Complete freeze retained; no further retrieval authorized |
| 3B — complete | Prompt 12A verified all 94 frozen prompts, context limits, positional-support grammar and response persistence | Prompt 12B approved the pinned Qwen condition and interruption policy |
| 3C — complete | Prompt 12B: 94/94 valid selections, frozen and independently verified; no repairs, retries or interruptions | STOP before new biological evaluation/experiments; no accuracy claim without independent references |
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

## Conditional high-effort qualifier experiment

Low effort is the approved primary Prompt 10C condition. A future high-effort
comparison requires independent biological evidence of qualifier-specific
errors or limitations that added model/reaction context could plausibly address.
Preserve the frozen low-effort baseline and use the same eligible population
for a matched comparison; separate qualifier errors from upstream normalization,
retrieval, ranking and identity-support errors. A diagnostically chosen subset
is exploratory and cannot establish population performance. No high-effort
inference is approved now; token fit alone is not a biological justification.

## Potential Upstream Improvements — persistent future work

**A. Exact-ID constrained decoding.** Generalize the case-study fixed-order
positional schemas to applicable normalization, ranking, identity-support and
qualifier stages. Motivation: avoid dropped, duplicated, reordered or invented
entity IDs. Prior case-study evidence includes exact-ID normalization/ranking,
the completed Prompt 10B run, qualifier schema probes and the completed
Prompt 10C two-response / 54-group exact-ID qualifier run.
Provider/backend support for prefixItems/const/cardinality/EOS must be tested;
unsupported constraints must fail explicitly. Retain independent strict JSON,
original schema and application validation, and test invalid IDs, duplicates,
missing rows, ordering, malformed JSON, types/properties and premature EOS.

**B. Explicit unavailable qualifier status.** The original production species
annotation implementation was authored by Luna (`lunastarr`); preserve that
attribution. Current behavior can set `is`, `default_is`, `predicted` when
modeled responses fail, conflating missing inference with an established
relationship. Proposed behavior retains supported identity separately and
marks the qualifier unavailable, while preserving genuine deterministic rules
and valid-response application adjustments. Prompt 10C implements this only
in its case-study transport/acceptance guard by tracking successful whole-batch
validation, not by matching the rule label alone. Potential downstream effects
include reduced apparent coverage and exclusion of unavailable/component/non-
identity evidence; production readers that default blank qualifiers to `is`
need an explicit unavailable/abstention contract. Required tests cover rule and
adjustment preservation, failed fallback suppression, identity retention,
eligibility, bounded repair, batch continuation and downstream exclusions.
Prepare the general behavior change for Luna's review in a **separate future
PR**; no general implementation change or upstream PR is approved here.

**C. Partial-response recovery.** Investigate reference-blind row-level recovery
separately from the primary whole-batch policy. Require reliable strict parsing,
unique expected IDs, independent row/schema/application validation, unambiguous
entity association and distinct attempt/source provenance. Response-wide
corruption or ambiguous IDs can prevent recovery; never splice initial and
repair outputs silently. Prompt 10C may audit rejected responses but cannot
promote their rows. Automatic recovery is a future methodological change
requiring approval, regression tests and validation before comparing outcomes.

**D. Candidate-bound grounded reaction decoding.** Separately review a
reusable schema builder for the supplied candidate/rank pairs, support IDs
and abstention shape. Prompt 12A measured feasibility with no selection
inference. Preserve all scientifically valid decisions and independent
syntax, original schema and application checks. This is future work, not
an upstream implementation or PR approval.

**D. Candidate-specific positional-support proposal.** Prompt 12B
adopted the case-study grammar that binds offered reaction IDs to evidence
ranks and requires the selected evidence ID at any valid support-array
position. It preserves the production seven-field wire format and all
production-valid values in canonical field order. Generalizing this approach
requires separate upstream review/approval, backend compatibility tests,
prompt-preservation checks, valid selection/abstention representability and
EOS tests. Keep strict parsing, original/strengthened schema validation and
production application checks, including duplicate support and explanation
semantics. Grammar compliance is not scientific correctness. No general
production implementation or upstream PR was created in this checkpoint.

**Additional future work.** Review immediate checkpoint persistence for long-running
production stages, including validated readback after an interrupted or failed seal.
Investigate reaction abstention behavior under limited evidence and the effect of
missing taxonomy on protein and gene routes. Preserve source provenance and require
separate approval for changes or experiments.

## Separate future production workstream: exact-ID decoding

Generalize fixed-order, exact-ID constrained decoding into a reusable AAAIM
capability on a **separate implementation branch and pull request**. Propose
a reusable dynamic schema-generation utility and exact-ID constraints for
species normalization. Investigate existing array formats for species
ranking, identity support and qualifier assignment. Prompt 10A's case-study
ranking and Prompt 10B's completed identity run plus tokenizer-only qualifier
schema probes are case-study evidence; the reusable production feature is not implemented. Verify backend-specific
schema compatibility, handle unsupported constraints explicitly, and retain
independent structural and semantic checks. Add regression tests and evaluate
on additional existing benchmark inputs while preserving historical run
reproducibility. The long-term goal is default enforcement where technically
supported and scientifically appropriate. This is planning only; Prompt 9
does not authorize production implementation or a benchmark change.
