# Cook–Antotate — Prompt 7 normalization failure audit

## Executive summary

The frozen Prompt 6 baseline remains **51 accepted rows and 50 failed-batch
fallback rows**, with all 101 S001 species represented. All seven responses
finished at an accepting EOS and passed independent JSON Schema validation.
Three passed application validation. The other four failed because their IDs
did not match the requested set exactly once, not because of malformed JSON,
truncation, a runtime failure, or a separately detected component error.

Batch 3 initially returned one structurally valid row for every target, then
appended 18 rows for 17 non-target IDs. Batch 4 omitted the same four targets
twice. Neither repair restored a usable batch. These are different failure
modes, so either restricting IDs to the target set or forcing the row count
alone is insufficient.

**Recommendation:** retain the seal as the formal baseline and pause before
retrieval. If the goal is to assess the pipeline without losing half its
normalization coverage to ID bookkeeping, separately authorize a condition
that tests exact-ID decoding in the existing array shape, with the original
prompts, chunks, and independent validators. Do not recover rejected rows or
treat a coverage gain as biological correctness.

## 1. Per-attempt accounting and whole-batch rejection

All counts below are exact string matches. Unexpected counts are distinct
IDs, with occurrence counts in parentheses. “Eligible once” means a requested
ID occurred exactly once and its row passed the row schema. “Lost” is how many
such rows were discarded by the batch validator. Coverage is per attempt, not
pooled across attempts.

| Batch/attempt | Requested | Returned / unique | Requested once / duplicated / missing | Unexpected IDs (rows) | Duplicate ID multiplicities | Schema-valid rows / document | Application valid | Tokens in / out | Eligible once / lost / hypothetical coverage |
|---|---:|---:|---:|---:|---|---|---|---:|---:|
| 1 initial | 25 | 25 / 25 | 25 / 0 / 0 | 0 (0) | — | 25 / pass | Pass | 2,138 / 1,593 | 25 / 0 / 100% |
| 2 initial | 25 | 25 / 25 | 25 / 0 / 0 | 0 (0) | — | 25 / pass | Pass | 2,559 / 1,437 | 25 / 0 / 100% |
| 3 initial | 25 | 43 / 42 | 25 / 0 / 0 | 17 (18) | One unexpected ×2 | 43 / pass | Fail | 2,502 / 2,993 | 25 / 25 / 100% |
| 3 repair | 25 | 37 / 37 | 21 / 0 / 4 | 16 (16) | — | 37 / pass | Fail | 2,689 / 1,706 | 21 / 21 / 84% |
| 4 initial | 25 | 21 / 21 | 21 / 0 / 4 | 0 (0) | — | 21 / pass | Fail | 2,107 / 1,513 | 21 / 21 / 84% |
| 4 repair | 25 | 22 / 21 | 20 / 1 / 4 | 0 (0) | One requested ×2 | 22 / pass | Fail | 2,169 / 2,062 | 20 / 20 / 80% |
| 5 initial | 1 | 1 / 1 | 1 / 0 / 0 | 0 (0) | — | 1 / pass | Pass | 727 / 306 | 1 / 0 / 100% |

The validator replay reproduced the exact logged errors, including the lists
and their order. For the four rejected attempts, the direct requested-ID
coverage losses (missing or non-unique targets) were 0, 4, 4 and 5; whole-batch
rejection separately discarded 25, 21, 21 and 20 individually eligible rows.
Batch 3 initial still had a direct ID-compliance error: it supplied 18 extra
rows. All individually eligible rows also passed the row-local component-name
check. The counts measure eligibility under a hypothetical policy, not
annotation quality; even the initial 25/25 in Batch 3 is not biological
validation. No rejected row was reused, merged, or rescued.

## 2. Unexpected-ID sources and output order

- **Batch 3 initial:** 13 of 17 distinct unexpected IDs were exact S001 IDs
  from later batches and occurred in the actual broader prompt context outside
  the target line. The four others were absent from the source and exact
  supplied prompt, but each was one edit from some S001 ID; only one was one
  edit from a current target. These are possible identifier variants, not
  demonstrated substitutions. No unexpected ID matched an S001 display
  name or a returned normalized name under case-insensitive exact comparison.
- **Batch 3 repair:** all 16 unexpected IDs were repeated from the initial
  response and were visible in the repair error message. Thirteen also
  occurred in the original broader model context and belonged to later
  batches. The other three had no exact S001 match, but had one-edit neighbors
  in S001; one had a one-edit neighbor on the current target list. No
  normalized-name substitution was identified by the same check.
- In the initial response, all 18 unexpected rows began at position **26**,
  after the 25 target rows. The unexpected duplicate was at positions 40 and
  43. In the repair, all 16 began at position **22**, after the 21 target
  rows. Exact context matches and this tail pattern are consistent with
  expanding the scope to contextual species. They do not prove why the model
  did so or whether seeing the error list caused repetition. No other batch
  returned an unexpected ID.

## 3. Missing and duplicate IDs

Batch 3 repair lost the final four targets (positions 22–25), all present in
the wider context. They each used 8 characters and 7 standalone tokenizer
tokens, and each was two edits from its nearest other target. Batch 4 omitted
the same four targets in both attempts, at request positions 14–18 (not
necessarily contiguous), while still returning later targets. Three of these
four IDs appeared in the broader context. Batch 4 repair duplicated the
fourth target at response positions 4 and 6; that is an early repetition, not
a late-output failure.

The missing IDs in both batches begin with an `eEC`/`hEC`-style prefix, a
spelling proxy for enzyme-pool-like IDs, not a biological label. All Batch 4
targets share that pattern. There the missing and once-returned groups had
overlapping character length (7–8), standalone tokenizer length (6–7), and
nearest-neighbor edit distance (1–3) in both attempts. The omitted IDs had
no leading underscore or other non-alphanumeric formatting. Successful
Batch 2 included an ID of 38 characters/18 standalone tokens; the longest ID
or token count alone does not explain omission. Successful Batches 1, 2 and
5 kept target order. Among IDs returned exactly once, the inversion counts
were 2→0 for Batch 3 and 2→18 for Batch 4; ordering was not a validity
requirement.

Extra IDs clustered late in the longest response, but omissions also
occurred in shorter responses and the requested duplicate was early. Both
failed batches ended below the 4,096-token cap. Batch composition, context,
spelling and response length are confounded in this small sample; no
causal inference is warranted.

## 4. Semantic repair

The byte-verified repair renders retain the entire original user prompt,
including the full ordered target list and context, append the literal
validator error, then ask for every requested ID exactly once and adherence
to the schema. Batch 3's feedback listed the extra IDs and the duplicated
ID; Batch 4's listed the four missing IDs. Neither feedback replaced the
original prompt. Each failed batch got one actual repair; a final validation
error event is not a second repair.

- **Batch 3:** Removed one unexpected ID and the duplicate occurrence of a
  different unexpected ID. Repeated the other 16 unexpected IDs, added no
  new unexpected IDs, and omitted four previously correct **IDs**. Eligible
  rows fell from 25 to 21.
- **Batch 4:** Recovered none of the four omissions, and newly duplicated one
  previously once-returned target. No new or repeated unexpected IDs.
  Eligible rows fell from 21 to 20.

The feedback identified the right failures but did not compel set compliance.
The exact repetition in Batch 3 makes feedback-induced copying plausible,
but the audit cannot separate that from repeated exposure to the same
original context. No repair policy was modified.

## 5. What the current contract enforces

1. **Token masks:** the local adapter compiles the existing AUTO schema in
   LLGuidance 1.9.1, masks invalid next tokens, and accepts EOS only for a
   completed document. The schema requires a closed root object with an
   `entities` array and string `reason`. Each closed row requires string
   `id`, enum `entity_type` (`chemical`, `protein`, `gene`, `complex`,
   `unknown`), string-array `names`, and array `components`. Components are
   closed typed objects with names and only chemical/protein/gene types.
   The backend fixes object key order; that is not species row order.
2. **Independent structure:** the existing strict JSON parse rejects duplicate
   object keys and non-JSON numeric constants, then validates the same schema
   with Draft 2020-12. Neither layer requires target membership, a specific
   array length, uniqueness of the `id` value across rows, target coverage or
   row ordering. The prompt's alias count guidance is also not a schema cap.
3. **Application semantics:** AAAIM enforces exact ID membership, coverage
   and uniqueness without requiring row order. It also checks usable names
   on typed components, handles component-bearing rows as effective
   complexes, and maps applicable empty names to `UNK`. None of these
   structural or application checks establishes the biological identity or
   correctness of a name.

The duplicate errors were repeated values across separate array entries,
not duplicate keys within a JSON object. The three enforcement layers
therefore agree: the four rejected documents are structurally valid and
application-invalid.

## 6. Stronger decoding: compatibility assessment only

The [tagged 1.9.1 support list](https://github.com/guidance-ai/llguidance/blob/v1.9.1/docs/json_schema.md),
[compiler](https://github.com/guidance-ai/llguidance/blob/v1.9.1/parser/src/json/schema.rs)
and [grammar reference](https://github.com/guidance-ai/llguidance/blob/v1.9.1/parser/src/lark/README.md)
were inspected. No proposed schema or grammar was implemented, compiled or
run. Keep both post-generation validation layers in any experiment.

- **A — dynamic `id` enum:** documented support. Would prevent all extra IDs
  observed here, but allows missing and duplicate targets. Local dynamic
  schema binding leaves the row wire shape intact but changes decoder
  choices; in particular, a wrong free-form ID could become a wrong-label
  row under an allowed ID. Cost is a per-batch grammar and an ID branch at
  each row; decoder/runtime effect unmeasured.
- **B — exact array length:** documented `minItems` and `maxItems` support.
  Prevents under- or over-length *completed* arrays, but not duplicates,
  unexpected IDs or omissions offset by replacements. Even combined with A,
  a repeat can displace a target. Dynamic length changes decoding, not the
  wire format. It can eliminate runaway extra rows or force more output
  tokens; neither latency nor completeness at the token cap is guaranteed.
- **C — unordered exact coverage:** Draft 2020-12 can theoretically intersect
  per-ID `contains` requirements with `minContains: 1` and `maxContains: 1`
  and/or an exact length. Those `contains` keywords are not implemented by
  the tagged converter; strict mode rejects unimplemented keys. Even if
  supported, `uniqueItems` compares entire rows, not their projected IDs.
  A bespoke stateful decoder could remove emitted IDs and allow completion
  only when the unused set is empty. Enumerating all exact unordered subsets
  in a static grammar can require up to `2^25` membership states, so that is
  not a practical default. A stateful approach is a significant implementation
  and validation change; runtime and exact tokenizer/grammar integration
  are unverified. Forcing coverage does not guarantee labels attach to the
  right species.
- **D — fixed order or ID-keyed output:** `prefixItems` plus a per-position
  ID `const`, an exact length and no trailing items can enforce exact
  coverage in request order. This retains the existing array and parser
  shape, but adds a generation-order requirement the original method did
  not have. A closed object with all requested keys required can also
  enforce coverage and unique known keys under 1.9.1's fixed property
  order, but changes the wire contract and needs a mapping step before the
  existing parser. Both use a grammar that grows with batch size without
  the unordered subset explosion. Neither has measured latency; both can
  still hit the output cap, produce a wrong row for a correct key, predict
  unknown, or fail later biological and component checks.

## 7. Remedy comparison

Call counts below exclude repairs. Formal normalization used five initial
calls plus two repairs in about 14m28s including load and overhead. Each
smaller batch still carries the model context, so repeated prefills matter;
these call counts are not runtime estimates in minutes.

| Option | Addresses / leaves unresolved | Method, effort and runtime implications |
|---|---|---|
| Retain frozen results | Preserves observed workflow and all failures; restores no coverage | No normalization changes or additional calls. Existing condition; retrieval still requires approval. |
| Chunk 10 | Fewer IDs to track per response; context leakage, duplicates and omissions remain possible | Small configuration/orchestration change, 11 initial calls; likely more repeated prefills, less cross-target grouping; same underlying model context. Separate condition. |
| Chunk 5 | Reduces tracking burden further; no exact-ID guarantee | Small configuration change, 21 initial calls and further context repetition. Less joint target grouping; separate condition. |
| Per species | Removes multi-target omission/order ambiguity, not wrong IDs or failed generation | Higher orchestration cost and 101 initial calls; likely largest repeated-prefill cost and no joint target grouping. Model context need not be removed. Separate condition. |
| Strong exact-ID constraints | Can enforce the observed bookkeeping requirements for completed output; no biological or completion guarantee | Moderate effort for positional arrays, higher for stateful arbitrary order. Same prompt/context and five initial calls; per-batch grammar overhead and runtime unmeasured. Changes the decoding condition. |
| Per-row acceptance | Reduces secondary losses from whole-batch rejection; no fix for missing, repeated or mislabeled IDs | Moderate validator/provenance redesign including ambiguous-row/repair policy. No prompt context change or necessary added calls. Separate condition; no retroactive reuse. |
| Changed repair feedback | Could target repetition of prior mistakes or persistent omissions; still cannot guarantee ID compliance | Low-to-moderate prompt/control-flow change; preserves model context if original prompt is retained, but changes feedback/context budget. Runtime depends on additional or changed repair work. Separate condition. |

None of these alternatives has been tested for biological accuracy. If
authorized, start with the positional-array candidate as the smallest
wire-compatible option that targets both failure modes. Check decoder
compatibility and token budgets first; track exact-ID compliance, operational
failures, application acceptance and biological evaluation separately.
Keep the baseline and any experimental arm under independent approvals and
seals. Chunking, row-level acceptance and repair changes each need their
own decision rather than being bundled into the first experiment.

## 8. Downstream consequences of the unchanged seal

- AUTO retrieval routes the **50 failed rows and one model-predicted
  unknown** to empty recommendations and does not search for them. The
  latter differs in provenance, not routing. They remain represented.
  The staged adapter passes the frozen normalized names and effective
  types; it does not promote original source names or raw IDs to fallback
  search queries for these 51 unknowns. Established source-name ChEBI
  prioritization is scoped to the ChEBI route, not a rescue path for unknowns.
- The remaining 50 known-type rows (48 chemical, 2 protein) can enter
  routed retrieval, which is an upper bound on species candidate coverage,
  not a prediction that all 50 get candidates. The case adapter blocks
  UniProt/NCBI Gene without an established taxon. Existing cross-database
  revalidation can accept a different route on a strictly better exact match;
  it does not route unknowns. No taxon or database result was inferred here.
- The handoff preserves unresolved S001 species without accepted identifiers.
  Phase 3D only receives usable compound identity evidence where a valid
  whole-species `is` selection exists. Missing annotations can reduce this
  evidence; raw reaction equations, names, IDs and the P1/Q2 context still
  remain. Direct structure counts show **93 of 94** reactions include at
  least one failed-normalization reactant or product (also 93 for any
  unknown). This is exposure, not a count of lost compound IDs or rank
  degradations. All **94** reactions remain represented; no reaction was
  scored or searched.
- Conditional retrieval or selection metrics among rows able to advance can
  look stronger than end-to-end coverage. For an eligible reference-positive
  species with no candidates the retrieval hit is zero, not an item to drop
  from the accepted-positive denominator. Likewise, a missing annotation
  contributes no true positive to end-to-end recall. Unknown/unaccepted
  reference evidence is not a known negative. Without looking at evaluation
  references, the number of eligible positives within the 51 unknowns,
  any recall/precision change, and actual reaction effects are unknown.
  Report stage coverage and conditional success separately from full-population
  outcomes in any authorized later evaluation.

## Reproducibility and review gate

From the dedicated worktree, using the existing Windows `aaaim` interpreter,
run the following with a new ignored output directory each time:

```powershell
& ..\..\..\aaaim\Scripts\python.exe -B benchmark/cook_antotate/staged/audit_normalization.py --out benchmark/cook_antotate/staged/_runs/prompt7-review
```

The [aggregate JSON](normalization_failure_audit.json) contains the public
diagnostic counts and input fingerprints. Private diagnostics include exact
reconstructed rendered prompts, missing IDs, duplicate multiplicities,
response positions, context membership, repair mentions, and edit-distance
neighbors. These stay under `staged/_runs/`; no rendered prompts, raw model
rows, source IDs, review CSVs or reference data are published here.

The replay checks the canonical Prompt 6 seal
`ae16fc8a9f2cb061493c9e019b787bc9ac581ae1e2b9307ab4d5cd7c5dab4e33`,
S001 and production code fingerprints, sealed/journal raw-response equality,
the review CSV, and the checkpoint tokenizer and chat-template hashes. It
matches all seven rendered hashes, schema/message hashes and input token
counts, and replays the original independent and application validators with
Python network access denied. Output token counts come from the original
generation journal, not retokenizing the decoded continuation. Protected
artifacts, approvals, both journals and S001 were byte-identical before
and after replay. Nine targeted tests passed (normalization schema/parser,
failed-batch retention, immutable freeze, independent JSON validation and
network denial). No model weights were loaded and no inference, retrieval,
reference access or evaluation was performed.

The cause of individual spelling variants and omissions is not established.
The effectiveness, latency and biological consequences of stronger
constraints remain to be tested. The choice is now between authorizing
retrieval on the unchanged seal with explicit coverage limitations, and
authorizing a separate normalization experiment. Neither is authorized by
this audit.
