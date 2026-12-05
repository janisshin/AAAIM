# Cook–Antotate — Prompt 10A species candidate ranking

## Executive summary

The one exact-ID Qwen request reached EOS and passed both schemas and the
unchanged application validator. It yielded **45 provisional Qwen
selections**; the unchanged single-candidate path yielded **11 provisional
bypasses**. All **101** species remain represented, and **56** are eligible
for identity support. There were no explicit abstentions, invalid units,
repairs, or diagnostic fallbacks. These are not final annotations.

The candidate-blind offline reference reviewer is ready; no mapping has
been accepted. The next gated stage, identity support, **does not fit**
with the existing 20-unit batches and 4,096-token reserve in either effort
setting. A separately approved five-unit low-effort condition is a
measured option. No identity or qualifier inference ran.

## Frozen inputs and ranking contract

The primary normalization seal was
`1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830`.
The candidate freeze seal was
`b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4`
(serialized SHA-256 `bdda206a2a19b6ac947dcc2a270434eb9c630f59a96ada224e36d3ceb5e93c51`).
The checkpoint wrapper verified the canonical lineage, serialized files,
S001 (`9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`),
production hashes, configuration, local database hashes and candidate rows.
All 101 species and all 160 ordered candidates remain represented.

The unchanged production ranker determined the approved population for
`n_return=1`: **45** multi-candidate units and **149** representative
choices in one prompt, **11** single-candidate deterministic bypasses,
and **45** empty units. No source-exact bypass was triggered. Bypasses
are provisional and remain subject to the next identity-support stage.
The [separate manifest](prompt10a_ranking_config.json) binds these inputs,
the ordered unit and candidate digests, original and strengthened schemas,
prompt hashes, checkpoint, runtime, policies, and code. Neither
normalization nor retrieval reran.

The same local Qwen profile was verified: plain
`Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554`, no LoRA, NF4 double
quantization, BF16 computation and KV cache, single RTX 3070, greedy
batch-1 generation, SDPA and 512-token computational prefill chunks.
LLGuidance 1.9.1, 8,192 combined tokens, 6,144 MiB minimum free before
loading, 4,096 generated tokens, zero automatic backend retries, no
offload or truncation. One application-level repair is retained, subject
to the same entire-prompt context check.

## Exact-ID scope and software verification

The [ranking-only adapter](prompt10a_rank.py) applies Prompt 8's
positional-array approach to `aaaim_candidate_ranking`, parameterized
for an array and its deterministic ID field. Prompt 8's signed code is
untouched. Each original row schema gets its position-specific `id`
constant; `prefixItems`, equal `minItems`/`maxItems`, and `items: false`
enforce original order, exact coverage and uniqueness. The canonical
strengthened schema is **9,475 bytes**. `selected_ids` keeps the original
string-array schema, maximum one identity, and valid empty abstention.
In particular, candidate IDs are *not* newly enumerated in the grammar.

The actual 45-unit grammar passed LLGuidance token-mask checks with the
pinned tokenizer. Software checks covered missing, duplicate, foreign,
out-of-order and extra rows; premature EOS; missing fields; wrong types;
two selected identities; and ordered mixtures of single choices and empty
abstentions. A fixture with an unoffered candidate was structurally valid
and rejected by the unchanged application validator. Completed output
passes strict independent JSON validation against **both** schemas before
that validator. A fixture also exercised unchanged repair and verified
that the direct ranker does not invoke downstream workflows.

The case-study entry point directly calls the production ranker, not
the combined `select_species` path. Its local provider rejects any
non-ranking stage. The resulting artifact is deliberately not the
runner's `species_selected` artifact type and contains no accepted
handoff rows. No identity support inference, qualifier inference, final
annotation, source model update or reaction work was performed.

## Independent reference review

Open the **local** offline reviewer at
`staged/_runs/prompt10a-reference-only/reviewer.private.html` (relative
to the case directory). It uses the original candidate-blind Prompt 9
queue, checksum-verified S004/S005 reference materials and pinned local
ChEBI evidence. It does not open candidate lists, predictions, ranking
explanations or selection artifacts. S004 is the primary published
reference; S005 adds consistency and original species/reaction-role context.
The page can accept multiple options, reject an equivalence, defer a
decision, or mark an entry unsupported. Decisions require rationale.
Export JSON before closing; the page does not store progress. The export
includes the reviewer, date, evidence digests, original namespaces and
per-option decisions. No decisions were entered or imported into scoring.

The reviewer contains **63** references: **35** unique but unverified,
**15** ambiguous, **one** unmapped compound, and **12** unsupported
namespaces. Three carrier-bound entries also require granularity review.
All 65 option instances have local labels, synonyms and a
hydrogen-independent formula snapshot; 61 have at least one structure
field. The shortened formula is not a full formula or protonation check.
Local full KEGG definitions and full ChEBI definitions were not available;
the reviewer marks missing evidence as unavailable. Where names, reference
context, and structures are insufficient, defer rather than infer
equivalence. No resource was downloaded, no mapping was accepted, and
recall remains unavailable. Source details and decisions stay private;
only the [review aggregate](prompt10a_reference_review.json) is published.

## Ranking outcome and performance

The [aggregate results](prompt10a_ranking_results.json) record one logical
attempt, one EOS response, one response valid under both structural
schemas, and one application-valid response. All **45/45** expected IDs
appeared once in request order. No repair, repair-budget failure, schema
failure, invalid/failed unit, operational failure or fallback was observed.
An actual repair would be built by the production ranker and re-tokenized
in full; the 448-token initial margin does not guarantee that it would fit.

| Outcome | Species |
|---|---:|
| Provisional Qwen selections | 45 |
| Explicit Qwen abstentions | 0 |
| Approved provisional single-candidate bypasses | 11 |
| Invalid/failed ranking units; diagnostic fallback rows | 0; 0 |
| Blocked primary taxonomy route, no candidates | 39 |
| Chemical retrieval attempted, no candidates | 5 |
| Unknown classification, no supported route | 1 |
| Total eligible for identity support | 56 |
| Remaining unresolved | 45 |

Qwen selection coverage was 45/45 ranked (100%) and 45/101 overall
(44.55%). Including bypasses, provisional coverage was 56/101 (55.45%).
Original retrieval ranks of the 45 Qwen choices: **rank 1: 40; rank 2: 4;
rank 3: 0; ranks 4–5: 1; ranks 6–10: 0**. The 11 bypasses were rank 1
and are excluded from that distribution. Qwen selected a non-first
candidate in **5/45 (11.11%)**. All 28 top-score-tied units were ranked
by Qwen, none bypassed. All 28 chose a candidate with the tied leading
score; four (**14.29%**) chose a tied alternative to the first result.
Neither departure from the first retrieval result nor candidate
availability establishes biological correctness.

The initial prompt matched Prompt 9 exactly: **3,648 input + 4,096 reserve
= 7,744**, with **448** tokens of margin. It generated **1,465 tokens**
including EOS, for 5,113 tokens actually used. Scientific user-prompt
SHA-256:
`46ddd9fc2e80b81025943eec0cb84df97b2dc3db1783243a8dc00bf1f9b498ea`;
rendered SHA-256:
`553e158798d32365f26ee2ca28e8a74ff9435a05d40dc130d023aeae5db057df`;
strengthened schema SHA-256:
`7c593cfadcda86df50a15b0d458182168ce736dfbd9c2ac7d388d4b02cd23ea3`.

| Measurement | Ranking attempt 1 |
|---|---:|
| Grammar compilation and matcher setup | 43.46 ms |
| Prefill / decode | 2.16 s / 125.81 s |
| Generation including prefill | 127.97 s |
| Model load / attempt including load | 9.07 s / 137.25 s |
| End-to-end wall time, including preflight and writes | 154.82 s |
| GPU free before load / after load / after attempt | 7,114 / 4,494 / 1,023 MiB |
| Peak allocated / reserved GPU memory | 3,564 / 5,874 MiB |

Prompt 8's normalization peak was 3,411/5,076 MiB allocated/reserved.
This request had a different prompt, grammar, and task; the higher
observed peak does not isolate a cause or imply a matched comparison.

## Provisional freeze

Local path: `staged/_runs/prompt10a-species-ranking/provisional.json`
relative to the case directory. Canonical seal
`c5c54ce12ffe5d3333a52f1e953912740a9f7137681dad8997b1c96b742b92f5`;
serialized SHA-256
`6ce999020d2890de669987fe3dca5da91886c863ffcac7b32f389fd22d0832fa`.
The human-readable `ranking-review.csv` is in the same directory
(SHA-256 `acebf16545de07d464d22d1dede436018858823bd1a42c416f2b3e152f2095e6`).
The freeze binds the candidate parent and approved run manifest; every
provisional row points to an unchanged candidate object and preserves the
original retrieval rank. The journal and CSV were independently checked.
Prior baseline, primary normalization, retrieval and evaluation artifacts
remain unchanged. Provisional rows have not been used as reaction evidence.

## Identity support feasibility and Prompt 10B gate

The existing implementation assesses one group per species/component/
identity, with separate unit IDs as needed for multiple identity groups.
Here there is one selected ChEBI identity per eligible species. It batches
pending units in groups of up to 20, permits one existing repair, and
leaves unavailable decisions `unresolved`. The output schema accepts
`supported` or `unresolved`, a reason and a note; internal table statuses
also include `not_applicable`. Existing deterministic paths cover missing
or original-only candidates, source/model evidence for components, and
guards for terminal degradation, abstract variables, isoform specificity
and unsupported subunits. Low effort also skips first-provider review for
a clear source-label match. No deterministic unresolved/excluded units
occurred in this provisional population. High effort sends those clear
matches for review too; pending groups retain the same contextual fields.

In the original **low** mode, 10 identities take the deterministic
clear-label supported path (eight Qwen-origin and two bypass-origin);
**46** request modeled assessment (37 Qwen-origin, nine bypass).
**High** mode requests all **56** (45 Qwen-origin, 11 bypass). These
are tokenizer-only observations of the existing implementation with a
local provider fixture; no support decisions from that fixture were
retained and no identities were accepted.

| Effort, batch | Units | Exact input | Output reserve | Combined | Margin to 8,192 |
|---|---:|---:|---:|---:|---:|
| Low 1 | 20 | 7,024 | 4,096 | 11,120 | −2,928 |
| Low 2 | 20 | 9,348 | 4,096 | 13,444 | −5,252 |
| Low 3 | 6 | 1,333 | 4,096 | 5,429 | +2,763 |
| High 1 | 20 | 6,312 | 4,096 | 10,408 | −2,216 |
| High 2 | 20 | 9,862 | 4,096 | 13,958 | −5,766 |
| High 3 | 16 | 6,720 | 4,096 | 10,816 | −2,624 |

Recommendation: **approve low effort with a case-study-only five-unit
identity batch size** if retaining the existing deterministic
clear-label path is acceptable. A sizing-only repack of the existing
46 units, in order, preserves the prompt template and all row context.
It yields ten batches with inputs **1,749 / 1,561 / 1,486 / 2,753 /
2,190 / 3,227 / 2,197 / 2,259 / 1,091 / 416** and a largest combined
budget of **7,323**, leaving at least **869** initial tokens. This is a
proposed change to identity batching, not an implemented setting or a
guarantee that a repair will fit. Keep the 4,096 reserve and approved
8,192 cap, verify actual repair budgets, and bind effort, grouping,
limits and the frozen ranking parent in the next approval.

Exact-ID enforcement is feasible in principle using positional constants
on `units[].unit_id`, preserving `status`, `reason`, and `note` and
independently checking both schemas and the production parser. The actual
identity grammar must be compiled and tested separately. Do not execute
qualifier assignment under an identity approval; it remains a subsequent
checkpoint. Reference mapping adjudication can proceed independently,
and must not alter any frozen prediction artifact.

## Reproducibility

The staged regression suite passed **56 tests**. The separate offline
reviewer JavaScript compiled in the installed local runtime; the embedded
payload parsed with all 63 entries. From the dedicated worktree, use the
existing `aaaim` interpreter and run `prompt10a_analysis.py` or
`prompt10a_reference_review.py` without flags to reproduce safe aggregates.
`--write-private` writes new ignored review artifacts and does not
overwrite existing output. `prompt10a_rank.py --preflight` verifies the
constraints without loading model weights; do not rerun the formal
ranking. Only code, tests, hashes and aggregate results are published.
