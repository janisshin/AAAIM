# Prompt 10B-R3 recovery verification

**Complete:** ten initial identity requests, no repairs/failures; 54 supported
provisional identities, two explicit unresolved, 45 without provisional identity.
The sealed intermediate, local review table, telemetry and tokenizer-only
qualifier feasibility assessment are complete. No qualifier/reaction inference
or final annotation promotion occurred.

Starting commit: `5d70d71`; same dedicated case-study branch/worktree.
The user reports manually disabling Smart App Control on their personal
computer. The agent did not change Windows policy, security settings, file
permissions, packages or Python environments, and did not submit any file to
Microsoft. R3 did not independently enumerate the current Smart App Control
setting. It directly verified the resulting native-loading behavior.

## Verified environment and artifact recovery

- Primary interpreter: existing `AAAIM/aaaim/Scripts/python.exe`, CPython
  3.12.10, Windows AMD64. No migration or replacement environment.
- Distribution and native libSBML version: **5.21.1**. Both `libsbml` and
  `libsbml._libsbml` import successfully; S001 parses without error-severity
  diagnostics and has **101 species / 94 reactions**.
- Native SHA-256 remains
  `15f32998ec7285320b06d031be7586f969a78a22b2d5ede1161401e3837dd62a`.
  It matches the blocked checkpoint, installed RECORD and separately inspected
  official PyPI 5.21.1 extension. No package replacement was required.
- Every package version in `qwen_runtime.json`, all dependencies in
  `requirements-species-current.txt`, and all code/file hashes in
  `algorithm_manifest.json` match. The checkpoint and runtime manifest bytes
  are unchanged. LLGuidance's pinned isolated wheel/RECORD/native import
  checks pass outside the agent sandbox.
- All three frozen parent serialized checksums and canonical seals validate;
  **101 represented species, 160 frozen candidates, 56 provisional identities,
  45 Qwen selections and 11 deterministic single-candidate bypasses** are
  unchanged. Frozen byte equality and the existing input verifier preserve
  candidate ordering, exact membership, original selected ranks and provenance.
- A private before-run digest inventory covers all **47** pre-existing files
  under staged `_runs/` and `_approvals/`, plus the production protected-input
  verifier. Post-run preservation is recorded with the final identity results.

[Environment evidence](environment_verification.json),
[resume gate and authorization](resume_gate.json).

## Execution-context distinction

The first R3 native/S001 check passed inside the sandbox. However, the initial
fresh identity preflight and five regression setups could not read the
isolated decoder's `llguidance-1.9.1.dist-info/METADATA`. Direct reading produced
PermissionError/Access denied. `importlib.metadata` exposed an installed
distribution with null Name/Version, causing the existing fail-closed decoder
check to report `The exact isolated LLGuidance distribution is required`.

The same unchanged installation passes the fingerprint and native-import
checks outside the agent sandbox, using the exact same interpreter. No ACL
modification, UAC elevation, package change, validation bypass or algorithm
change was used. The successful preflight, regression and formal execution
therefore use that outside-sandbox process context. This tool-access distinction
is documented separately from the previously confirmed Smart App Control block.

The initial failed [sandbox suite record](staged_regression.xml) is retained:
53 passed, two opt-in skips, five setup errors. No formal contract or generation
was created on the strength of that attempt.

## Fresh production preflight and regression

The [fresh preflight manifest](fresh_production_preflight.json) was built by
the existing `prompt10b_identity.py --preflight` from real S001 production
context. The existing routine checked exact ordered unit/candidate membership,
unchanged scientific instructions/context against the historical sizing trace,
both schemas, independent validation and actual LLGuidance positive/negative
token-mask probes for each of the ten newly built batches. Archived prompts
were comparison evidence, not the production-context source.

Low-effort deterministic preprocessing produced **10 clear-label supported
units** (eight Qwen-selected, two bypass-selected) and **46 modeled units**
(37 Qwen-selected, nine bypass-selected). Batch sizes are nine fives and one
singleton. Actual input token counts:

`1749, 1561, 1486, 2753, 2190, 3227, 2197, 2259, 1091, 416`.

Every request reserves the full 4,096-token output allowance. Maximum combined
initial budget is **7,323**, leaving **869** tokens of headroom under 8,192.
Per-batch ordered-unit, prompt/message/rendered and original/strengthened
schema hashes are recorded in the manifest. The fresh configuration was bound
only after the gates passed; the runner independently reconstructs and compares
it again before creating formal approval/journal artifacts.

The full applicable staged suite ran all six test files with a fresh private
pytest temp directory and no pytest cache: **58 passed, two skipped**, zero
failures/errors. The two skipped tests require an explicit private-input opt-in;
the standalone `test_prompt10b_identity.py --archived-grammar -v` then passed
**all five tests**, including both skipped checks. Across both commands all
**60 unique tests passed**. One unrelated anyio pytest deprecation warning was
reported. [Full successful JUnit record](staged_regression_outside.xml),
[five-test opt-in output](prompt10b_optin_tests.log).

Tests cover existing normalization/retrieval/ranking behavior, five-unit
batching, deterministic preprocessing, exact-ID schema masks, structural and
application validation, bounded repair/context limits, identity-only dispatch
and reference isolation. No regression command generated a model response.

## Scientific and environmental interpretation

No formal identity-support inference occurred during the earlier blocked
attempts or the R3 verification/preflight/tests. The first formal R3 generation
is the first Prompt 10B model request. Qualifier/reaction inference remains
unapproved and unexecuted. Supported identities remain intermediate provisional
decisions, not final accepted annotations or independently verified accuracy.

The scientific/inference configuration and native/package/checkpoint bytes are
unchanged, but the security context is different by the user's reported choice.
Document that distinction when reproducing the experiment. A host retaining
the previous Smart App Control enforcement may still block this same unsigned
extension. Restoration here does not establish portability or recommend the
security-setting change for other research machines. The R2 Microsoft submission
draft remains unsent; no trust-review result is claimed.

Formal outcomes, freeze checksums, telemetry and the tokenizer-only Prompt 10C
recommendation are reported in the updated
[identity support checkpoint](../../staged/identity_support_report.md).

The [post-run verification](completion_verification.json) confirms all 47 prior
run/approval files and protected scientific/runtime inputs remained unchanged,
including evaluation/reference-review artifacts. The 101-species / 94-reaction
accounting and all ten successful identity-only attempts were checked against
the actual artifact and journal. All 60 unique tests passed before inference;
no scientific code was changed afterward. New diagnostics and reports only
were added. The former blocked attempt produced no formal model requests.
