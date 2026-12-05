# Cook–Antotate roadmap — revised execution gates

**Current checkpoint: Prompt 10B-R3 and identity-only Prompt 10B are complete.**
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
adapter require separate approval. **STOP before qualifier inference**; no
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

## Phases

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
| 2C.3 qualifier assignment — subsequent, gated | Use separately frozen identity support outcomes only | Separate approval; STOP before automated handoff and reaction retrieval |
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
