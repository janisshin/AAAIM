# Cook–Antotate — Prompt 10B identity support checkpoint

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
