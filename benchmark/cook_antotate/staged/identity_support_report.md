# Cook–Antotate — Prompt 10B identity support checkpoint

## Completed Prompt 10B identity-only assessment

Prompt 10B-R3 restored native loading with the **same libSBML binary and package
versions**, after the user reported manually disabling Smart App Control.
Fresh production preflight and the full applicable regression suite passed.
The approved formal identity run completed: **54 supported provisional
identities, two explicit unresolved identities, and 45 species with no
provisional identity**, retaining all 101 species. No qualifier or reaction
inference ran and no intermediate identity was promoted to a final annotation.

These are support decisions under the approved method, **not independently
verified biological accuracy**. The original blocked checkpoint remains in Git
history (`6e09f89`, `e3bea6e`, `5d70d71`) and is reproduced below as historical
context. The current result supersedes its execution-status statements.

### Recovery, frozen parents and verification

Both libSBML imports and S001 parsing succeeded under the exact primary
`aaaim/Scripts/python.exe`, CPython 3.12.10 / AMD64. Distribution/native version
is 5.21.1 and native SHA-256 remains
`15f32998ec7285320b06d031be7586f969a78a22b2d5ede1161401e3837dd62a`.
All runtime/species dependency versions, checkpoint/runtime manifests and
fingerprinted algorithm source files remain unchanged. No package replacement,
environment migration, Microsoft submission, agent security change or model
download occurred. Disabling Smart App Control is a **user-reported setting
change**; restored native loading is independently observed. The security
context therefore differs even though binary/scientific fingerprints do not.

An initial sandbox-only LLGuidance metadata access failure caused 53 passes,
two skips and five setup errors. Reading the identical isolated installation
outside the sandbox passed its pinned 1.9.1 wheel/RECORD/native checks. The
entire suite then passed **58 tests with two explicit opt-in skips**; all five
Prompt 10B tests, including those two skips, passed in the separate opt-in run.
Thus **all 60 unique tests passed** before formal execution. No ACL, package,
validation guard or scientific configuration was modified to obtain that pass.

Fresh production preflight rebuilt actual S001 context, unchanged scientific
instructions and exact ordered assessment membership, and checked original and
strengthened schemas, LLGuidance masks, structural and application validation.
There were ten deterministic clear-label cases and 46 modeled units, grouped
as nine five-unit batches plus one singleton. Actual input tokens were
`1749, 1561, 1486, 2753, 2190, 3227, 2197, 2259, 1091, 416`.
The maximum initial combined budget was **7,323** with the full 4,096 output
reserve, leaving 869 under the 8,192 limit. All prompt/message/rendered/schema
and ordered-unit hashes are in the [fresh preflight](../environment_recovery/resume_r3/fresh_production_preflight.json)
and [bound identity configuration](prompt10b_identity_config.json).

All 160 frozen retrieval candidates, 56 provisional choices, candidate order,
selected ranks and original provenance remain unchanged. All **47 prior run
and approval files** retain their pre-run byte digests, including prediction,
evaluation and candidate-blind review records. Three parent seals remain:

- Normalization: `1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830`.
- Retrieval: `b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4`.
- Provisional ranking: `c5c54ce12ffe5d3333a52f1e953912740a9f7137681dad8997b1c96b742b92f5`.

See [recovery verification](../environment_recovery/resume_r3/report.md),
[resume gate](../environment_recovery/resume_r3/resume_gate.json),
[full-suite JUnit](../environment_recovery/resume_r3/staged_regression_outside.xml)
and [post-run preservation check](../environment_recovery/resume_r3/completion_verification.json).

### Supported and unresolved outcomes

| Population / provenance | Denominator | Supported | Explicit unresolved | Operational / validation failure |
| --- | ---: | ---: | ---: | ---: |
| All represented species | 101 | 54 (53.47%) | 2 | 0 |
| Provisional identities | 56 | 54 (96.43%) | 2 (3.57%) | 0 |
| Modeled assessment units | 46 | 44 (95.65%) | 2 | 0 |
| Deterministic clear-label support | 10 | 10 | 0 | 0 |
| Original Qwen selection origin | 45 | 43: eight deterministic + 35 modeled | 2 | 0 |
| Original single-candidate bypass origin | 11 | 11: two deterministic + nine modeled | 0 | 0 |

The other **45/101** have no provisional identity: 39 taxonomy-blocked, five
attempted with no candidates and one unknown classification. These are retained
as missing earlier-stage identities, not counted as modeled abstentions or
new identity-validation failures. No alternative candidate replaced either
unresolved identity.

Both unresolved decisions came from original Qwen selections at retrieval rank
one. Post-hoc summaries of the model-stated reasons are one abbreviated-name /
specific-state ambiguity and one entity-versus-moiety / missing-context
ambiguity. Those explanations can themselves be mistaken; they are not verified
biological errors. Detailed reasons, notes and selected identities remain local.

Support by original rank was 49/51 at rank one, 4/4 at rank two and 1/1 at rank
four. All five non-first-rank choices were retained and supported. For lists
with a tied top score, 27/28 were supported, versus 27/28 for the others. These
are descriptive strata of this single run, not independent performance trials
or evidence of biological accuracy. Independent candidate-blind reference
adjudication remains pending; no accepted review export or new accuracy score
was created. [Aggregate outcomes and attempt telemetry](../environment_recovery/resume_r3/identity_results.json).

### Frozen intermediate and computational measurements

Private artifact: `staged/_runs/prompt10b-identity/identity-supported-provisional.json`.
Kind: `species_identity_supported_provisional`, parent = the unchanged ranking
seal. Local 101-row review table: `staged/_runs/prompt10b-identity/identity-review.csv`.
Fresh formal approval and raw execution journal remain under ignored
`staged/_approvals/` and `staged/_runs/`. They are not published.

- Canonical seal: `e2125a5ce1c94a407956d79000ce8a9adcdb2c054b58ada601f9d8e8cb6e1fce`.
- Serialized SHA-256: `c7a2883bdcad3cf1c21e5c1ea2fb19dbc2ad35aaa83069f9c77090cec3dd9915`.
- Local review SHA-256: `99a4b647b7abbc77213cea83a77fb0b4c5ddfa30c8b1885cda85bd1e0588a9c2`.

Ten initial requests completed with EOS, **zero repairs, zero automatic retries,
zero operational failures and zero context-blocked repairs**. All ten responses
passed the original schema, exact-ID positional schema and unchanged production
application parser; exact-ID compliance among completed requests was 10/10.

| Measurement | Observed value |
| --- | ---: |
| Run wall time, including its fresh verification/preflight | 270.186 s |
| Model load time | 8.992 s |
| Input / output tokens | 18,929 / 3,999 |
| Free GPU memory before loading | 7,114 MiB (required >=6,144) |
| Peak PyTorch allocated memory | 3,266.69 MiB |
| Peak PyTorch reserved memory | 4,236 MiB |

Per-attempt prefill/decode/generation timing, token counts, memory and validation
statuses are in the aggregate results. Allocated/reserved memory are PyTorch
allocator measurements, not total device occupancy. This is one local run;
there is no measured comparison against a 20-unit or different-model condition.

Scientific/inference settings remained low effort, existing deterministic
rules, fixed-order exact-ID decoding, base `Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554`, no LoRA, NF4 double quantization,
BF16 compute/cache, RTX 3070, inference batch one, greedy SDPA, 512-token prefill
chunks, isolated LLGuidance 1.9.1, no offload/truncation, 8,192 combined / 4,096
output tokens, one permitted semantic repair per batch, and ten-initial /
twenty-total attempt ceilings. Repair prompts would be re-tokenized and blocked
if over budget; none was needed.

### Tokenizer-only Prompt 10C recommendation — approval required

Exactly **54 supported provisional identities** are eligible for future
qualifier assessment: 43 original Qwen selections and 11 bypass selections.
The two unresolved identities and all 45 without provisional identities stay
excluded from qualifier inference, while remaining in 101-species accounting.
Existing production rules produced **no deterministic qualifier cases** among
these 54; all 54 form modeled qualifier groups.

| Effort | Production default grouping | Full combined budgets | Sizing-only fitting alternative |
| --- | --- | --- | --- |
| Low | 30 + 24 groups; 2,699 / 2,173 input tokens | 6,795 / 6,269 | Default 30 fits; minimum initial headroom 1,397 |
| High | 30 + 24 groups; 7,498 / 7,201 input tokens | 11,594 / 11,297: over budget | Fixed size nine fits six batches; maximum combined 7,647, minimum headroom 545 |

For the proposed low-30 and high-nine groupings, actual ordered row-ID schemas
compiled under LLGuidance. Every proposed batch passed four valid enum/mixed
fixtures, seven invalid ID/order/cardinality/type/property fixtures, independent
schema validation and the existing qualifier parser. No model or qualifier
decision was generated. An illustrative existing repair suffix gives low-effort
input counts 2,714 / 2,188, leaving 1,382 / 1,908 tokens of headroom; it is not
a bound on actual future error text. [Sizing and grammar evidence](../environment_recovery/resume_r3/qualifier_feasibility.json).

Recommend **low effort, default 30-group logical batches (30 + 24), fixed-order
row-ID constraints and both independent validators**, keeping the same pinned
Qwen/runtime, 4,096 output reserve, 8,192 combined limit, batch one and existing
deterministic qualifier rules. Propose two initial / four total logical attempts,
at most one existing semantic repair per batch and zero automatic backend
retries. Re-tokenize every actual repair and do not generate over-budget repairs.
Tokenizer fit does not establish generated-output completeness or quality.

Before execution, obtain explicit Prompt 10C approval and a reviewed guarded
qualifier adapter/manifest. Preserve `is`, `isVersionOf`, `hasPart` semantics,
selected identifiers and ordered groups. Keep valid deterministic rules and
application adjustments distinct from the production fallback that labels a
failed/unavailable request as `qualifier= is`, `qualifier_rule=default_is`,
`qualifier_status=predicted`. The latter must remain visibly unavailable and
must not be promoted as an accepted annotation. This guard is a proposed next
stage, not a modification implemented in Prompt 10B. No automatic handoff is
approved.

### Potential reaction evidence and remaining gates

All **94 reactions** remain accounted for. For unique reactant/product species
per reaction (modifiers excluded), 57 reactions have some supported participant
identity and 37 have none; **zero** have all participants supported. Across
380 participant incidences, 272 are identity-supported, three explicitly
identity-unresolved and 105 have no provisional identity. These counts describe
potential evidence before qualifier assignment, not accepted reaction inputs.

For species classified as chemical in normalization or effective retrieval
typing (same counts here), there are 54 supported, two unresolved provisional
and five without a provisional identity. Of 94 reactions, 57 touch a supported
chemical, three touch an unresolved provisional chemical, and 12 touch an
unresolved or missing chemical; these incidence sets can overlap. The 40 other
missing species (39 taxonomy-blocked, one unknown classification) remain in
the full accounting. No reaction retrieval was run, and no prediction was
replaced with manually reviewed or ground-truth identities.

Prompt 10B is complete. Remaining gates are explicit qualifier configuration /
adapter approval, independent reference adjudication for biological accuracy,
and subsequent approval for automated handoff and Phase 3D reaction retrieval.
Reference review does not prevent reporting these operational/support outcomes.
**Stop before qualifier inference.**

## Archived pre-recovery checkpoint (historical)

The following records the earlier blocked state; its zero-attempt and pending
sizing statements are historical and superseded by the completed results above.

**Prompt 10B-R recovery update:** the same libSBML block was reproduced in normal
agent execution and an approved out-of-sandbox import diagnostic. WinError 4551
and Code Integrity events 3033/3077 identify the native extension's signing/policy
failure. Version 5.21.1 and all pinned package versions still match; the binary
matches its installed RECORD. No package/security changes or formal inference
occurred. All three parent seals/byte hashes, 101 species and 56 provisional
identities remain unchanged. See the [recovery report](../environment_recovery/report.md)
for evidence, limitations, the ordinary-PowerShell diagnostic and approval gate.
Fresh production preflight and the full staged suite remain required; archived
checks below are historical evidence only.

The user also confirmed the same failure in ordinary PowerShell. A read-only
CiTool policy listing was initially access-denied. Subsequently approved
administrator inspection confirmed Smart App Control's active base policy as
the direct blocker; see [policy findings](../environment_recovery/policy_report.md).
The restriction is not agent-specific. No remediation or formal execution has
occurred; both remain stopped pending further approval.

Prompt 10B-R2 investigated [supported remediation options](../environment_recovery/remediation_options/report.md).
The installed native file matches the official PyPI 5.21.1 wheel; all eight
inspected current PyPI/conda-forge Windows artifacts are unsigned. Microsoft
Smart App Control review is the recommended next approval; WSL2 needs a new
runtime/portability decision. No submission, installation, package-code execution
or inference occurred.

**Blocked before formal inference.** Windows Application Control denied loading
the installed `libsbml._libsbml` native extension in the required `aaaim`
environment. The production context could not be rebuilt, and the staged suite
could not finish. No Qwen weights were loaded for inference, no requests went
to the model, and no new formal approval, execution journal, identity freeze,
species review CSV, or accepted annotation was produced. The last prediction
artifact remains Prompt 10A's provisional ranking. The machine-readable
[preflight results](prompt10b_preflight_results.json) distinguish verified
historical inputs from the unexecuted assessment.

## Frozen inputs and assessment population

- S001 SHA-256: `9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`.
- Primary normalization: seal `1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830`,
  serialized SHA-256 `c73bcf2d7ea866c57b31d3ed0727bd2025f86c5519b00bff0deda681a71f5873`.
- Frozen species retrieval: seal `b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4`,
  serialized SHA-256 `bdda206a2a19b6ac947dcc2a270434eb9c630f59a96ada224e36d3ceb5e93c51`.
- Provisional ranking: seal `c5c54ce12ffe5d3333a52f1e953912740a9f7137681dad8997b1c96b742b92f5`,
  serialized SHA-256 `6ce999020d2890de669987fe3dca5da91886c863ffcac7b32f389fd22d0832fa`.

The verifier checked canonical and serialized fingerprints, the retrieval
execution intermediate between normalization and freeze, the embedded primary
predictions, ordered population, ranking approval and journal, and sealed
candidate membership. It confirmed **101 species and 56 unchanged provisional
identities** (45 Qwen selections and 11 single-candidate bypasses). Each
selected row retains its exact frozen candidate and original retrieval rank.
The other 45 species have no provisional identity. The prediction checks reject
evaluation-only fields; no reference content was used to form prompts. No prior
prediction, approval, validation, journal, or reference artifact was rewritten.

Prompt 10A's low-effort production sizing trace recorded 10 deterministic
clear-label cases (8 Qwen, 2 bypass) and 46 modeled cases (37 Qwen, 9 bypass).
These are **historical sizing counts**, not newly reassessed Prompt 10B
outcomes. A fresh run of the production routine is required to confirm them.

## Implementation and software-only evidence

The case-study checkpoint uses a private copy of the fingerprinted production
identity function with just the pending-loop step and slice width changed
from 20 to five. Production defaults, model-context construction, deterministic
guards, scientific prompts, statuses, and application parser are unchanged.
Five-unit *logical* batches are separate from inference batch size one.
Smaller batches fit the context but may change predictions through changed
batch composition; no biological or efficiency comparison with the unexecuted
20-unit condition is available.

The adapter strengthens `aaaim_identity_support` with `prefixItems`, a
`unit_id` constant at each position, exact min/max length, and no trailing
items. `supported` and `unresolved` both remain available; `reason` and `note`
remain strings. Whole-document validation rejects duplicate keys, invalid
constants and trailing documents. Accepted responses must pass both schemas
and the unchanged production parser. The existing single repair uses the same
ordered batch and schema. An over-budget repair is not generated; a decoder
defect or runtime stop requiring review does not trigger a retry.

The pinned Qwen checkpoint, tokenizer, runtime and isolated LLGuidance 1.9.1
installation passed fingerprint verification without loading model weights.
All ten exact-ID schemas compiled and passed positive and negative tokenizer
probes using the checksum-verified Prompt 10A sizing archive. They accepted
complete all-supported, all-unresolved and mixed forms, and rejected incorrect
IDs/order/cardinality, premature EOS, missing/invalid fields and forbidden
properties. The archived regrouping reproduced **1,749 / 1,561 / 1,486 /
2,753 / 2,190 / 3,227 / 2,197 / 2,259 / 1,091 / 416** input tokens.
With the full 4,096 reserve, the largest combined budget is **7,323**
(**869** tokens of headroom). This verifies the archive repack, not fresh
production prompt construction.

The checkpoint calls identity support directly, without invoking the combined
species-selection workflow. Software fixtures verify ordered batching, request
isolation and rejection of an over-budget repair. The full staged suite was
attempted: excluding an inaccessible stale `_test_tmp` directory let pytest
reach setup, where the libSBML import blocked all 56 existing tests. No
formal inference was attempted on the strength of the archive probes alone.

## Outcomes and downstream gates

There are no Prompt 10B support rates, unresolved categories, per-attempt
telemetry or artifact checksums to report. Zero attempts is not zero supported
identities. Support stratification, model-stated reasons, and supported chemical
participant availability across the 94 S001 reactions remain unavailable until
a full identity freeze exists. The analysis script refuses to run without one.
An identity freeze remains intermediate and cannot be used for reaction retrieval.

The candidate-blind reviewer remains unchanged at
`staged/_runs/prompt10a-reference-only/reviewer.private.html`. No adjudicated
export was supplied or accepted. Reference review remains independent and
its absence is not the inference blocker.

Qualifier inspection found a default batch of 30 groups, keyed by species,
component, biological identity and identifier namespace. Low effort includes
species and selected-ID details; high effort adds model notes and relevant
reactions. Existing rules cover explicit states and degradation, whole
complexes versus known components, and the retention of original qualifiers.
`rows[].row_id`, `qualifier`, and `reason` fit the same positional-schema
approach in principle. The vocabulary is `is`, `isVersionOf`, and `hasPart`.
Identity-unresolved rows abstain, but an unavailable modeled qualifier can
fall back to `is`, with `qualifier_rule=default_is` and
`qualifier_status=predicted`. A separate rule also normalizes unsupported
relationship choices to `is`. Preserve those paths separately: a valid
deterministic rule or an application adjustment after a valid response is
not the same as a default after a failed request.

Recommendation for Prompt 10C, **pending sizing and approval**: use only
identity-supported provisional rows; preserve deterministic qualifier rules,
test ordered exact-ID constraints for the actual qualifier schema, and treat
unavailable decisions as unavailable rather than accepted `is` annotations.
Use tokenizer-only low/high effort sizing to choose the largest fixed
ordered batch that leaves reasonable repair headroom. There is no measured
batch size or approved qualifier configuration yet. No qualifier or reaction
inference ran.

## Resume and reproduce

From the dedicated worktree, use the existing `aaaim` interpreter and run
`staged/test_prompt10b_identity.py --archived-grammar -v` and
`staged/prompt10b_identity.py --preflight` (paths relative to
`benchmark/cook_antotate`). Resolve the installed libSBML load restriction in
that environment, then rerun the full staged suite and actual production
preflight. Bind the resulting manifest before an explicit formal execution;
the archived metrics file is **not** a substitute approval contract. After
the identity freeze, run `staged/prompt10b_analysis.py` and
`staged/prompt10b_qualifier_sizing.py`. Review unresolved reason categories
locally against the actual responses and publish only aggregate counts.
Stop before qualifier inference.
