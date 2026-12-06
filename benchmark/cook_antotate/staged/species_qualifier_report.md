# Prompt 10C — species qualifier assignment

December 5, 2026, America/Los_Angeles. Starting checkpoint:
`83e54fef2c8c9bd11fccb831b87c96c234ead38d`.

**Prompt 10C is complete: 54/54 eligible identities received valid LLM `is`
qualifiers, with no unavailable modeled decisions, repairs or failures.**
Both raw and final qualifier distributions are all `is`; no application
adjustments were needed. All 101 species and 94 reactions remain accounted
for. The new artifact is a completed qualifier assessment, **not an activated
species handoff or independently verified biological accuracy**.

The user approved the primary **low-effort** qualifier condition for exactly
54 identity-supported provisional identities, subject to fresh production
preflight and regression tests. No high-effort inference, upstream production
change/PR, primary partial-response recovery, final species handoff or reaction
execution is authorized. Formal outcomes and freeze verification are recorded
below.

## Environment and frozen inputs

The exact primary `aaaim/Scripts/python.exe` environment was retained. libSBML
distribution/native version 5.21.1 imports successfully and S001 parses with
101 species / 94 reactions. Native SHA-256 remains
`15f32998ec7285320b06d031be7586f969a78a22b2d5ede1161401e3837dd62a`.
All approved runtime/species dependency versions, checkpoint/tokenizer/decoder
and relevant algorithm fingerprints passed. No dependency, environment,
security-setting or model-file change was made. As documented in R3, decoder
access and formal execution use the same interpreter outside the agent sandbox;
no UAC elevation or ACL change was used.

| Frozen parent | Canonical seal |
| --- | --- |
| Primary normalization | `1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830` |
| Species retrieval | `b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4` |
| Provisional ranking | `c5c54ce12ffe5d3333a52f1e953912740a9f7137681dad8997b1c96b742b92f5` |
| Supported provisional identities | `e2125a5ce1c94a407956d79000ce8a9adcdb2c054b58ada601f9d8e8cb6e1fce` |

The identity parent serialized SHA-256 remains
`c7a2883bdcad3cf1c21e5c1ea2fb19dbc2ad35aaa83069f9c77090cec3dd9915`.
Earlier serialized checksums and approval/journal/review lineage also validate.
The guard inventoried 95 existing protected files, including prediction,
approval, journal, evaluation and prior fixture records; it verifies exact
before/after equality. Earlier prediction stages were not rerun.

Population retained: **101 total; 54 qualifier-eligible supported identities,
two explicit identity-unresolved and 45 without a provisional identity**.
Among the 54 eligible, 43 originated in Qwen ranking and 11 in single-candidate
bypass; 44 had modeled identity support and ten deterministic clear-label
support. Candidate identities and retrieval ranks remain unchanged.
[Verification and gate evidence](prompt10c_evidence/verification.json).

## Guarded implementation and attribution

`core/qualifier_workflow.py`, the scientific production implementation authored
by Luna (`lunastarr`), is unchanged. The case-study
[qualifier adapter](prompt10c_qualifiers.py) executes the same function bytecode,
defaults and scientific globals, replacing only its provider/parser hooks in
an isolated function namespace. It does not invoke the combined species
workflow or a reaction workflow.

Existing instructions, low-effort context, grouping by species/component/
identity/namespace, selected identifiers, default 30-group batching,
deterministic rules, valid-response application adjustments, qualifier vocabulary
and one-repair loop are preserved. Positional `prefixItems`/`row_id` constants
and exact cardinality constrain generation without appending schema text or
new biological instructions to prompts. Every complete accepted response must
pass strict JSON parsing, the original schema, strengthened schema and unchanged
production `_parse_decisions` parser.

The guard tracks successful modeled decisions by batch and ordered group.
A genuine deterministic `default_is` rule and a valid-response adjustment to
`is` remain available. A failed modeled batch's production fallback
(`is` / `default_is` / `predicted`) is intercepted and replaced in the new
artifact by an empty qualifier, explicit unavailable status/category and failed
validation provenance. Supported identity is retained separately. No unavailable
decision becomes an accepted `is` assertion.

Incomplete output or eligible application-validation failure can enter the
existing one-repair loop, using the actual error text. Every real repair is
re-tokenized before generation; over-budget repairs are recorded and skipped.
An exhausted or blocked recoverable batch remains unavailable while the other
independent batch can proceed. A runtime/hardware/integrity failure or a complete
output contradicting the enforced decoder schema stops execution. The guard
does not weaken acceptance or change batch/output limits to recover failures.

## Fresh preflight and full regression

The [bound configuration](prompt10c_qualifier_config.json) binds the identity
parent, all earlier parent seals/checksums, unchanged algorithm/runtime,
case-study adapter/test source hashes, ordered assessment groups and actual
prompt/message/rendered/original/exact schema hashes.

Fresh production construction confirmed **zero deterministic qualifier cases,
54 modeled groups and ordered batches 30 + 24**. The source instructions,
selected identifiers, complete rendered text and token counts match the prior
tokenizer-only feasibility condition; archived prompts were comparison evidence,
not replacement production inputs.

| Batch | Groups | Input tokens | Full output reserve | Combined | Headroom |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 30 | 2,699 | 4,096 | 6,795 | 1,397 |
| 2 | 24 | 2,173 | 4,096 | 6,269 | 1,923 |

Both actual exact-ID schemas passed token-mask/EOS probes for all `is`, all
`isVersionOf`, all `hasPart` and mixed responses. Negative probes covered
incorrect/duplicate/missing/unexpected/reordered IDs, cardinality, invalid
qualifiers, missing fields, types, extra properties, malformed/duplicate-key/
invalid-constant/trailing JSON and premature EOS. Independent validation and
the production parser were exercised as well. [Fresh manifest](prompt10c_evidence/preflight.json).

The full seven-file staged suite passed **81 tests**, with the two existing
explicit private-input opt-in skips. The separate five-test Prompt 10B opt-in
suite passed both skips as well: **all 83 unique tests passed**, including
23 new Prompt 10C cases. One unrelated anyio pytest deprecation warning remains.
New fixtures cover eligibility, tied grouping, deterministic rules, valid
adjustments, strict schemas/application parsing, unavailable fallback suppression,
raw failed-response preservation, bounded/error-text repairs, blocked repairs,
independent-batch continuation, systemic stops, prior-parent preservation,
no partial promotion, reference-addition rejection and qualifier-only isolation.
No software test or preflight generated biological model responses.
[JUnit](prompt10c_evidence/regression.xml), [opt-in log](prompt10c_evidence/identity_optin_tests.log).

## Approved formal condition

Plain `Qwen/Qwen3-4B-Instruct-2507`, revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, no LoRA; NF4 double quantization;
BF16 computation/KV cache; RTX 3070; greedy SDPA; inference batch one;
512-token computational prefill chunks; isolated LLGuidance 1.9.1; 8,192 combined
tokens / 4,096 generated tokens per request; minimum 6,144 MiB free before
loading; no offload or truncation; two initial / four total logical attempts;
one semantic repair per batch; zero automatic backend retries. Logical batch
sizes 30 and 24 are distinct from inference batch size one.

## Independent review and methodological boundaries

The existing candidate-blind reference queue contains its private review
evidence and HTML reviewer; no completed independent adjudication export was
available. Existing reference/evaluation artifacts were preserved and never
entered qualifier prompts or repairs. Biological accuracy remains **unavailable**.
Identity support, qualifier completion, response validity and coverage are not
biological accuracy. Model reasons are reported only as model-stated rationales.

Any high-effort comparison requires independent evaluation identifying
qualifier-specific problems plausibly helped by additional S001 model/reaction
context, separated from upstream normalization/retrieval/ranking/identity errors.
Preserve this primary low-effort freeze and the same eligible 54-group population
for a matched comparison. A selected diagnostic subset is exploratory, not a
population comparison. No high-effort inference was run.

The roadmap's persistent **Potential Upstream Improvements** section records
exact-ID decoding generalization, explicit unavailable qualifier status and
reference-blind partial-response recovery. General production changes require
a separate future PR for Luna's review, retaining her authorship attribution.
No upstream PR was opened and no production species annotation source changed.

## Formal outcomes and provenance

| Population | Denominator | Available `is` | `isVersionOf` | `hasPart` | Unavailable modeled qualifier |
| --- | ---: | ---: | ---: | ---: | ---: |
| All represented species | 101 | 54 (53.47%) | 0 | 0 | 0 |
| Eligible supported identities | 54 | 54 (100%) | 0 | 0 | 0 |
| Original Qwen selection | 43 | 43 (100%) | 0 | 0 | 0 |
| Original single-candidate bypass | 11 | 11 (100%) | 0 | 0 | 0 |
| Previously modeled identity support | 44 | 44 (100%) | 0 | 0 | 0 |
| Previously deterministic identity support | 10 | 10 (100%) | 0 | 0 | 0 |
| Original retrieval rank one | 49 | 49 (100%) | 0 | 0 | 0 |
| Original retrieval rank two | 4 | 4 (100%) | 0 | 0 | 0 |
| Original retrieval rank four | 1 | 1 (100%) | 0 | 0 | 0 |

All 54 eligible rows have effective type chemical. Qualifier provenance is
**54 valid LLM decisions**, zero deterministic qualifier assignments, zero
valid-response adjustments and zero failed-response default promotions. The
ten rows with deterministic **identity support** still required modeled
qualifier assessment; these are separate stages.

The other 47 species have no qualifier for upstream reasons: **two identity-
unresolved (1.98% of 101)** and **45 without a provisional identity (44.55%)**.
They are preserved explicitly rather than counted as new qualifier inference
failures. Thus 47/101 (46.53%) lack a qualifier overall, while 0/54 eligible
modeled qualifier decisions are unavailable. There are no non-`is` or
unavailable model-stated reasons to summarize. No reference claim follows
from the model choosing the default relationship for every eligible row.
[Full aggregate strata and telemetry](prompt10c_evidence/results.json).

## Execution, validity and recovery audit

Two initial requests completed with EOS. **Two of two** passed original-schema,
strengthened exact-ID and production application validation; completed-response
exact-ID compliance was **2/2 (100%)**. Semantic repairs, blocked repairs,
automatic backend retries, failed responses and operational failures were all
zero. Both raw responses remain in the private execution journal.

Every formal response passed; **no failed-response recovery audit was necessary**.
The separate exploratory audit implementation and synthetic fixtures distinguish
strict parsing failures, duplicate/unknown associations, row validity and
response-wide requirements, and never accept or merge partial rows. No
primary partial-response acceptance occurred. The unavailable/continuation guard
was verified by software fixtures but was not exercised by a failed formal
batch in this run.

| Measurement | Batch 1 | Batch 2 | Total / maximum |
| --- | ---: | ---: | ---: |
| Logical groups | 30 | 24 | 54 |
| Input tokens | 2,699 | 2,173 | 4,872 |
| Output tokens | 1,126 | 1,124 | 2,250 |
| Attempt seconds | 89.168 | 67.593 | 156.761 |
| Prefill seconds | 1.914 | 0.875 | 2.789 |
| Decode seconds | 77.610 | 66.695 | 144.305 |
| Generation seconds | 79.525 | 67.570 | 147.094 |
| Full-reserve combined budget | 6,795 | 6,269 | maximum 6,795 |
| Full-reserve headroom | 1,397 | 1,923 | minimum 1,397 |

Overall run wall time was **172.823 seconds**, including the run's repeated
verification/preflight; model loading took **9.431 seconds** and is included
in the first attempt measurement. Free GPU memory before loading was **7,114
MiB**, above the 6,144 minimum. Peak PyTorch allocated/reserved memory was
**3,311.99 / 4,376 MiB**. These allocator values are not total GPU occupancy.
No runtime or decoder anomaly occurred during formal inference. There is no
measured efficiency or accuracy comparison against high effort or another
batch/model configuration.

Post-run verification used the same outside-sandbox context as formal execution.
The sandbox could enumerate only 87 of the 95 protected files; outside the
sandbox the complete 95-file digest matches the preflight/approval/freeze proof
exactly. This visibility difference is not an artifact change. Aggregate
analysis is run through `prompt10c_evidence/analyze.py`, which supplies explicit
repository/staged import paths; an initial direct CLI invocation lacked those
paths. The bound adapter, analysis module, tests and scientific source bytes
were retained unchanged after approval. No generation was repeated to resolve
these post-run analysis invocation/context issues.

## Sealed qualifier-assessed artifact

Private artifact:
`staged/_runs/prompt10c-qualifiers/qualifier-assessed-species.json`.
Kind: `species_qualifier_assessed_provisional`; parent seal is the unchanged
Prompt 10B identity freeze. It contains all 101 species, copied normalized
identity/type and retrieval/selection/identity-support provenance, frozen
candidate order/rank, qualifier eligibility, raw/final qualifier and provenance,
availability/validation/failure fields and future-handoff eligibility. Every
row still has `accepted_annotation=false` and `handoff_authorized=false`.

- Canonical seal: `eeb7ed1aa75cc4b1ea5467e586e91e3dadb0cb9c8319238637d505299926cb25`.
- Serialized SHA-256: `ebefaaa39dcbd350c2b54e960f731b4efe4cd363410e3967e8006e33a9331d44`.
- Local 101-row review: `staged/_runs/prompt10c-qualifiers/qualifier-review.csv`.
- Review SHA-256: `60eecd8a3433411254ec9b8c7e5b5218aa9046222af09b859997a57c8805d5c3`.

The separate private approval, journal and actual ordered group/prompt sidecar
remain under ignored `_approvals/` and `_runs/`. All earlier protected inputs,
candidate orders, selected ranks, supported/unresolved statuses and evaluation
artifacts remain unchanged. [Completion proof](prompt10c_evidence/completion.json).

## Potential reaction evidence — inspection only

The read-only inspection calls the existing production `species_evidence`
eligibility routine on unchanged S001 and an in-memory all-101-species audit
table. It does not call `build_queries`, create query text, retrieve candidates,
select reactions, write SBML annotations or export/activate a handoff. Supplying
all species prevents fallback to source SBML annotations. For unavailable
qualifiers the audit maps status to production `abstain`, because that reader
otherwise defaults a blank relationship to `is`; supported identity is retained
separately. That mapping was not needed for any available formal qualifier here.

Production eligibility requires a recognized chemical identifier, supported
identity and whole-species `is` assertion, excluding component/`hasPart`,
non-identity relationships, explicit abstention and conflicts. All **54**
supported/qualified identities are potentially eligible. **47** are excluded
for unchanged upstream reasons: two unresolved identities and 45 without a
provisional identity. Qualifier-specific exclusions are **zero**.

| S001 stratum | Reactions | With potential evidence | Without | Complete participant evidence | Participant incidences | Eligible incidences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All reactions | 94 | 57 | 37 | 0 | 380 | 272 |
| Biochemical transformations | 57 | 57 | 0 | 0 | 343 | 272 |
| Enzyme degradation sinks | 37 | 0 | 37 | 0 | 37 | 0 |

Incidences count unique reactant/product species per reaction and exclude
modifiers. All-reaction incidence coverage is **272/380 (71.58%)**. The other
incidences remain three explicitly identity-unresolved and 105 without a
provisional identity. No reaction has evidence for every participant, including
its unannotated catalytic/enzyme participants. The pre-existing 57/37 strata
were confirmed from S001-only structure and kdeg sink formulas, not reference
annotations.

Compared with Prompt 10B, qualifier-attributable changes are **zero** eligible
species, zero reactions with evidence and zero eligible incidences. These are
potential evidence counts, not retrieval performance or authorization to use
the new artifact as active reaction input.

## Next checkpoint and remaining limitations

Prompt 10C is complete and all required gates passed. Recommend review of this
sealed assessment and an explicit next approval defining whether/how to freeze
the final accepted-species handoff and begin the approved Phase 3D retrieval
condition. No reaction-ready handoff has been created or activated. Independent
reference adjudication is still needed for biological accuracy, and it is the
evidence gate for proposing a justified high-effort comparison. The low-effort
freeze must remain the matched baseline.

The 47 upstream missing/unresolved identities remain limitations of the current
primary condition; qualifiers did not repair or substitute them. This single
run's perfect completion/validity does not establish biological correctness or
generalize the guard's failure behavior beyond tested fixtures. **Stop before
handoff activation, reaction retrieval and reaction selection.**
