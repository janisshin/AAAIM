# Cook–Antotate — Prompt 12A grounded reaction selection feasibility

**Preparation only.** All 94 complete prompts fit the proposed 8,192-token
combined budget with 2,048 tokens reserved for output. LLGuidance accepts both
the production schema and a candidate-bound alternative on the pinned Qwen
tokenizer. No Qwen weights were loaded and no selection responses were
generated. Reaction selection and adoption of any stronger grammar require
separate approval.

## Frozen inputs and environment

The existing `aaaim` interpreter and libSBML 5.21.1 passed verification.
S001 (`9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`)
contains 101 species and 94 reactions. Prior canonical lineage, serialized
fingerprints and all 94 retrieval checkpoint proofs were revalidated.

- Species handoff seal `5cb6c49b52759b1fbc56b4e0a60935a6b8ea3599ff90f47c52e33f79517fb87a`;
  serialized SHA-256 `6093a26bfd981420b89087948ed3afc8f7fcad4f7d445ab755ee2d8e9423b6c0`.
- Prompt 11-R retrieval seal `e7a9f14afa9b5fdb5cfb189a7bd0900b42de0abdb5ba417dddcd1d6bc4175c65`;
  serialized SHA-256 `b3dc5a5f2998e61a43b4dc705137c1fc0465c9d24f4e92009986d5beaf3422da`.

The retrieval contains 57 biochemical transformations and 37 degradation
sinks, with 100 BM25, 100 dense and ten final RRF entries per reaction.
All 940 final records retain original order, evidence rank, ID, score,
component provenance and catalog fields. The failed Prompt 11 computation
remains separate from the successful [Prompt 11-R freeze](reaction_retrieval_recovery_report.md).
Original journals, approvals, and evaluation records were not modified.

The checkpoint shard files, revision, index, tokenizer and chat template
were fingerprinted against the [pinned checkpoint](qwen_checkpoint.json);
package versions and the isolated LLGuidance 1.9.1 wheel matched the
[runtime manifest](qwen_runtime.json). This verifies stored identity,
not new GPU performance. Recommended eventual loading is plain
`Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`,
NF4 double quantization, BF16 computation and KV cache, greedy, SDPA,
prefill chunks of 512, batch one, no truncation or CPU/disk offload, and
at least 6,144 MiB free before loading on the RTX 3070.

## Production mapping and selection-only adapter

Production `core/reaction/grounded.py` couples `build_queries`, retrieval,
`provider_payload`, validation, one provider attempt, and export in
`annotate_grounded`. Prior retrieval froze the production query constructed
from S001 and the accepted species evidence, and the production top ten
from `evidence_for`. The case-study adapter uses the original query and
ordered `selection_candidates` directly. It does not call `build_queries`,
the retriever, the high-level workflow or the exporter. Supplemental
species evidence and retrieval metadata remain bound via the retrieval
seal; they are not appended to the scientific prompt.

`provider_payload` captures the existing SDK body without a client or
network; `reaction_request` maps `instructions` to the Qwen system
message and `input` to the user message. The latter is exactly the
production `TARGET` query and `EVIDENCE` JSON for all ten candidates in
frozen order. It retains all 12 visible fields, including names,
definitions, equations, enzyme, reaction class and BRITE. The base chat
template adds the assistant generation prefix. Schema text, extra
scientific instructions, retrieval-enriched search strings and provider
reasoning controls do not enter the chat. The historical MetaboLLM work
shared the pinned Qwen base; its adapter weights are not part of this
condition. The existing local Qwen integration already supplies the
reaction request/response transport and independent JSON validation.

## Exact tokenizer sizing

Rendered input tokens (min / median / mean / p90 / p95 / max):

- All 94: **1,601 / 3,423.5 / 3,119.6 / 4,368.1 / 4,420.4 / 4,816**.
  Combined range **3,649–6,864**; 94 fit, zero exceed, minimum headroom **1,328**.
- Transformations (57): **3,114 / 3,709 / 3,816.4 / 4,389.2 / 4,476.2 / 4,816**.
  Combined range **5,162–6,864**; 57 fit, zero exceed, minimum headroom **1,328**.
- Sinks (37): **1,601 / 2,088 / 2,046.1 / 2,324.4 / 2,476.8 / 2,625**.
  Combined range **3,649–4,673**; 37 fit, zero exceed, minimum headroom **3,519**.

Total input: **293,238** tokens. The cap allows **192,512** generated
tokens across 94 one-reaction requests. The two longest requests (source
ordinals 29 and 48) are transformations: 4,553 tokens of evidence versus
160 for `TARGET`; candidate evidence dominates length. Separately encoded
segments use 91 instruction tokens on every request, 36–238 target
tokens, 1,462–4,553 evidence tokens and a residual of 12 tokens for
template overhead and token-boundary effects. Full rendered counts, not
segment sums or dense-query lengths, govern admissibility.
See [aggregate distributions and anonymous longest prompts](prompt12a_results.json).

## Schema and application semantics

The production schema has seven required fields and no additional
properties. `abstain` is boolean; `predicted_kegg_id` is an `R` plus five
digits or null; `selected_evidence_rank` is integer 1–10 or null;
`supporting_evidence_ids` is an array of up to ten strings; `confidence` is
a number in [0,1]; `reasoning_summary` is a string; `abstention_reason` is a
string or null. Strict Pydantic parsing does not coerce incompatible types.

`classify_response` checks transport completion, model, refusal/empty
answer and schema before applying semantics. Support IDs must be unique
and supplied. Selection must match the paired candidate/rank and include
the selected evidence ID; no nonblank abstention reason is allowed on a
selection. Abstention requires both selection fields null, empty
support, and a nonblank abstention reason. Both outcomes require a
nonblank reasoning summary, with no different confidence interval for
abstention. An empty or whitespace-only selection abstention reason
remains valid as it is in production. No semantic repair or fallback is
performed; the SDK client explicitly disables retries. The local
adapter separately records malformed JSON, schema failure, membership or
evidence inconsistency, output exhaustion, context rejection, runtime
failure and unexecuted reactions. None count as biological abstention.

## Grammar comparison

Both A (original structural schema) and B (ten paired selection branches
plus one abstention branch) compiled warning-free for every frozen reaction.
Each passed 2,820 typed/semantic fixture comparisons, 376 strict
malformed/duplicate/constant checks, and token-mask and EOS probes on
valid selection and abstention paths. Fixtures covered all ranks, foreign
ID, wrong or out-of-range rank, foreign or mismatched support, malformed
abstention, missing/type/extra fields, and confidence bounds.

B additionally enforces frozen ID–rank pairing, permitted support IDs,
nonempty selection support and the null/empty abstention shape with a
nonempty explanation. Neither A nor B is a substitute for strict JSON,
independent schema validation or the unmodified application validator.
Both conditions rejected reverse object-key serialization on all 94 probes:
the same values remain expressible in canonical field order. The support
array itself retains arbitrary order. A valid abstention and every tested
valid selection outcome remain representable. Neither decoding condition
determines biological correctness or suitable scientific confidence.

Median grammar compile-plus-matcher setup was 4.81 ms for A and
38.70 ms for B; B is 9,886 compact schema bytes per reaction with eleven
branches. `contains`, `uniqueItems`, and the two combined were not
accepted in the direct warning-free schema probes. Production meaning
for whitespace-only text, a selection's absent/blank abstention reason,
and unique support remains an independent application check.

The [positional support variant](prompt12a_positional_support_results.json)
also passed all **94/94** candidate populations and all 2,820 typed and
376 strict-JSON fixture comparisons. Instead of `contains`, it permits
the selected evidence ID at any of ten positions using nested `anyOf`
and `prefixItems`. It rejects missing selected support without forcing
it to be first, disallowing other offered support IDs, or restricting
the length of otherwise valid support. This adds 100 array alternatives;
median setup was **246 ms**, 66,136 compact schema bytes per reaction.
It still admits duplicate support and some invalid explanations, which
the production validator rejects. Both usable B variants preserve all
production-valid response values in schema field order; no stronger
condition was adopted during preparation.

## Immediate persistence and recovery

The case-study helper has no inference entry point and accepts only
software-fixture runs in Prompt 12A. It binds parent seal/checksum,
configuration, ordered request/evidence and both schema fingerprints.
A write-ahead start marker precedes any eventual provider call; a
terminal response is written exclusively with raw text, generation stop
and usage/telemetry, validation and classification. Each record is
flushed, canonically digested, and independently checked against its
serialized SHA-256. A start without a response is interrupted, no start
is unexecuted, and a response without a proof halts for review rather
than being regenerated. Mismatched contracts and corrupt records fail
closed.

Software fixtures roundtripped a valid selection, valid abstention,
invalid JSON, and a runtime failure into a distinct fixture-only seal.
An induced final-seal failure triggered the unchanged reference isolation
guard; all four terminal records remained readable. Tests cover exclusive
writes, changed parent, interrupted/unexecuted states and checksum failure.
Propose for Prompt 12B: never silently retry a started request or
regenerate a completed record. On systemic stop preserve all records and
explicitly account for untouched reactions. Allow readback and resealing
from verified records without model calls; any resumption that would
start new or interrupted requests requires a stated policy and approval.

The final [software-only regression suite](prompt12a_regression.xml)
passed 219 tests. A separate five-test tokenizer-only identity check
covered two additional unique cases, for **221 unique passes**. The
optional CPU encoder and full-catalog probes were excluded from the final
suite. An earlier regression command inadvertently enabled the legacy
CPU BGE encoder fixture on its six fixture texts; that run is not used as
passing evidence. It did not load Qwen, retrieve Cook candidates, or
execute selection.

## Execution estimate and gate

At 10–12 generated tokens/s (prior ranking measured roughly 11.6) and
an assumed 128–512 output tokens/request, budget roughly **20–85 minutes**
for 94 requests, allowing about 2–5 minutes for prefill, setup and
persistence. Sustaining 10–12 tokens/s through the full output cap
would take approximately **4.5–5.4 hours** including overhead; this is a
scenario, not a deadline or bound. Previous NF4 hardware probing at 8,192
combined measured 4,165/4,740 MiB allocated/reserved with 2,330 MiB free;
prior formal ranking at a 7,744-token reserve measured 3,564/5,874 MiB
peak allocated/reserved. Different input lengths, generated output,
allocator state and concurrent GPU use can change these numbers. No
reaction selection latency or GPU memory was measured in this checkpoint.

Independent adjudication remains pending (zero accepted species
equivalences and zero accepted positive reaction references).
Recall@1/3/5/10 is unavailable, and degradation sinks are not verified
negatives. No S004/S005 reference answers informed the transport, sizing,
or grammar.

## Recommended Prompt 12B configuration — not authorized

Use the pinned plain Qwen NF4 profile above with the unmodified grounded
prompt and response wire format on all 94 reactions, in original source
order. Use only their frozen top ten, one reaction per request and batch
one, with 8,192 combined and 2,048 output tokens; no repair, retry or
fallback. Preserve explicit abstention, independent original and
strengthened schema validation and the production classifier. Recommend
the tested **positional-support B variant** because it enforces the
candidate/rank match, selected support inclusion and the abstention
shape without adding scientific restrictions or tokens to the prompt.
The simpler B variant and the original schema remain alternatives if the
user does not approve the stronger condition.

Require an explicit Prompt 12B approval binding the final runtime,
adapter, private prompt and candidate digests, chosen grammar and
interruption policy. Extend the fixture-only writer into the approved
execute path only at that gate, and confirm the free-memory guard at
load time. Never automatically rerun a completed or interrupted response.
No new GPU/model-loading test is needed for tokenizer feasibility; any
separate hardware probe would require authorization. Rerun
`prompt12a.py` and `prompt12a_support_probe.py` only in a fresh preparation
workspace or after archiving their exclusive output paths; they do not
perform inference.
