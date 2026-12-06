# Cook–Antotate — Prompt 12B grounded reaction selection

Checkpoint completed December 6, 2026 (America/Los_Angeles).

**Execution status: complete.** The approved pinned local Qwen condition produced 94 valid selections and 0 valid explicit abstentions from 94 frozen reactions. Results were independently read back and validated. These are automated outcomes, not independently verified biological identities.

## Approved condition and unchanged scientific input

Starting commit: `33dd192b45191fecb0ab8492cb74cf9dda8517e0`. Model: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`, plain weights without an adapter. NF4 double quantization, BF16 computation and KV cache, RTX 3070, SDPA, greedy decoding, prefill chunks 512, one frozen reaction per request and batch one. Context limit 8,192; output reserve 2,048; no input truncation or CPU/disk offload.

The exact production system instructions and TARGET/EVIDENCE rendering were preserved. All ten frozen candidates and all production-visible catalog fields retained their original order. No retrieval, species re-execution, scientific prompt rewriting, reference-assisted prediction, extra context, threshold tuning or annotation export occurred. No repairs, backend retries, alternative conditions or automatic fallback choices were used.

## Frozen parents and fresh gates

S001 SHA-256: `9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`. The existing aaaim Python 3.12.10 environment and libSBML 5.21.1 passed verification; S001 still contains 101 species and 94 reactions. All earlier parent seals, retrieval checkpoint proofs, approvals, journals and evaluation records remained unchanged.

Accepted species handoff seal: `5cb6c49b52759b1fbc56b4e0a60935a6b8ea3599ff90f47c52e33f79517fb87a`; serialized SHA-256: `6093a26bfd981420b89087948ed3afc8f7fcad4f7d445ab755ee2d8e9423b6c0`.

Frozen Prompt 11-R retrieval seal: `e7a9f14afa9b5fdb5cfb189a7bd0900b42de0abdb5ba417dddcd1d6bc4175c65`; serialized SHA-256: `b3dc5a5f2998e61a43b4dc705137c1fc0465c9d24f4e92009986d5beaf3422da`.

Fresh tokenizer and grammar checks matched all 94 Prompt 12A prompt, rendered input, candidate, original-schema and positional-schema fingerprints. Total input: **293,238 tokens**; input range 1,601–4,816, median 3,423.5. Maximum full allocation 6,864; minimum headroom 1,328. All positional grammars compiled and passed selection/abstention, candidate-mask and EOS probes. Model/checkpoint, tokenizer/chat template, packages and isolated LLGuidance 1.9.1 fingerprints matched.

The full software run passed 238 tests; five opt-in identity checks covered two additional unique cases, for **240 unique passes**. Two optional CPU BGE/full-catalog probes were explicitly deselected. Synthetic fixtures roundtripped selection, abstention, invalid JSON and runtime failure; all survived induced final-seal failure. Tests also cover strict independent validators, every selected-support array position, interrupted/untouched continuation, exclusive writes, missing-proof recovery, corrupt checksums and model-free aggregation. No biological preflight generation occurred.

## Execution and validity

| Measure | All | Transformations | Degradation sinks |
|---|---:|---:|---:|
| Population | 94 | 57 | 37 |
| Requests attempted | 94 | 57 | 37 |
| Terminal records | 94 | 57 | 37 |
| Completed with EOS | 94 | 57 | 37 |
| Valid responses | 94 | 57 | 37 |
| Valid selections | 94 | 57 | 37 |
| Valid explicit abstentions | 0 | 0 | 0 |
| Invalid responses | 0 | 0 | 0 |
| Runtime failures | 0 | 0 | 0 |
| Output exhausted | 0 | 0 | 0 |
| Context rejected | 0 | 0 | 0 |
| Interrupted | 0 | 0 | 0 |
| Unexecuted | 0 | 0 | 0 |

Each table column uses its population as the full denominator; schema compliance uses terminal records as its denominator. Explicit abstention is separate from invalid, incomplete, interrupted and operational outcomes. Selection coverage is not accuracy.

| Validation layer | Passed / terminal records |
|---|---:|
| Strict JSON | 94/94 |
| Original schema | 94/94 |
| Positional-support schema | 94/94 |
| Production application validation | 94/94 |

## Candidate ranks, provenance and supporting evidence

| RRF rank | All selections | Transformation selections | Sink selections |
|---|---:|---:|---:|
| 1 | 85 | 48 | 37 |
| 2 | 4 | 4 | 0 |
| 3 | 3 | 3 | 0 |
| 4 | 0 | 0 | 0 |
| 5 | 2 | 2 | 0 |
| 6 | 0 | 0 | 0 |
| 7 | 0 | 0 | 0 |
| 8 | 0 | 0 | 0 |
| 9 | 0 | 0 | 0 |
| 10 | 0 | 0 | 0 |

Nine of 94 selections differ from the RRF top candidate. Choosing another rank is not evidence of improved correctness. Selected-candidate component membership: 90 in both component lists, four BM25-only, and zero dense-only. All 57 transformation selections were present in both components; the sink selections comprised 33 in both and four BM25-only.

The selected evidence ID is included in 94/94 valid selections. Every selection cited exactly one supporting evidence record. There were zero duplicate-support, candidate–rank pairing or other evidence-consistency failures.

Candidate–rank pairing, offered support and selected-support inclusion are grammar-enforced. Strict parsing, original/strengthened schema validation and the unmodified production application validator remain independent. Duplicate support and invalid explanations remain application checks. Structural compliance does not establish scientific sufficiency.

## Confidence and model-stated explanations

Confidence below is model-reported, uncalibrated and not a probability of biological correctness.

| Population / outcome | n | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|---:|
| all / selected | 94 | 0.95 | 0.985 | 0.9821 | 0.9999 |
| all / abstained | 0 | — | — | — | — |
| biochemical_transformation / selected | 57 | 0.95 | 0.98 | 0.9818 | 0.99 |
| biochemical_transformation / abstained | 0 | — | — | — | — |
| enzyme_degradation_sink / selected | 37 | 0.95 | 0.985 | 0.9826 | 0.9999 |
| enzyme_degradation_sink / abstained | 0 | — | — | — | — |

Overlapping keyword diagnostics of the model’s own explanations (counts are not adjudicated findings):

| Theme | Selections | Abstentions |
|---|---:|---:|
| insufficient or missing evidence | 14 | 0 |
| mismatch or incompatibility | 2 | 0 |
| degradation or modeling behavior | 0 | 0 |
| equation or stoichiometry | 80 | 0 |
| participants or substrates products | 67 | 0 |
| enzyme or ec evidence | 25 | 0 |

## Degradation sinks

Among 37 sinks, 37 received valid selections and 0 explicit abstentions. 23 selections chose the recurring retrieval top candidate, which appeared at rank one in 23/37 sink retrieval lists. Rank, confidence, provenance and explanation diagnostics are separated in the aggregate JSON. No sink filter or forced abstention was used. These outcomes are not true/false positives or negatives without independent adjudication.

All 37 sink selections chose RRF rank one. Inspection of sampled model-stated
explanations found references to top rank or generic equation structure, in
some cases alongside acknowledgment of missing direct participant mappings.
The transformation samples instead emphasized participant/equation agreement,
stoichiometry, directionality and enzyme/class evidence. These are summaries
of sampled model explanations, not independently established biological
findings or a causal analysis. The full keyword counts above are reproducible
descriptive diagnostics; broad terms such as “lack” can describe rejected
alternatives as well as missing target evidence. Independent adjudication is
still necessary, including review of the sinks’ absent eligible chemical
participant identities.

## Measured computation

Model loading took 7.71 seconds. Total execution-segment wall time was 2,214.014 seconds (36.90 minutes), including segment preparation/loading. The measured time falls within the prior 20–85 minute planning range; that estimate was not an execution deadline.

Measured input/output tokens: **293,238 / 28,753**. Peak per-request allocated/reserved GPU memory: **3,570.08 / 5,614 MiB**. Request latency including persistence ranged from 11.77 to 39.31 seconds (median 22.86; mean 23.29). Decode throughput ranged from 10.54 to 20.34 tokens/s (median 13.91; mean 14.59). Total persistence/validation overhead was 5.294 seconds.

| Measurement | Transformations (57) | Sinks (37) |
|---|---:|---:|
| Input tokens | 217,534 | 75,704 |
| Output tokens | 18,425 | 10,328 |
| Median request latency, seconds | 26.45 | 17.48 |
| Mean decode throughput, tokens/s | 12.91 | 17.18 |

The GPU was the expected RTX 3070 with driver 610.88 and 7,114 MiB free before loading, exceeding the required 6,144 MiB.

Per-stratum prefill, decode, grammar setup, latency, output lengths, memory and token distributions are retained in the aggregate results; raw per-request telemetry remains local. Hardware records verify the expected driver/GPU, pre-load headroom, NF4/BF16 profile and absence of adapters/offload. Generated-token counts include the terminal EOS token. No paid API calls occurred.

## Persistence, continuation and frozen artifact

Execution segments: 1. Interrupted/unexecuted: 0/0. Completed requests were not regenerated; repairs and automatic retries were zero. A write-ahead marker preceded each generation. Raw output and completion metadata were flushed exclusively before classification, with separate canonical and serialized proofs. The final artifact was built from verified checkpoint readback.

Local final artifact: `staged/_prompt12b_private/formal/reaction-selection-frozen.json`.

Canonical seal: `d8e523782aefe4c9a8cb24dbfa4146cc925d95725797784edc15b6ad5fca2c31`.

Serialized SHA-256: `b3e43863187be6aaab8d2fcceba6531c37f2026c17b490f404aa9245382ccf43`.

Ordered checkpoint digest: `24420cdbf62951b550d1bbfccaa02235393896ce05101cc44a6214c4bfa34fdb`.

Approval contract SHA-256: `c0ba20f022b55675a7e5e4396a0a21e4d3aaf7427f9e7d50fe19f6dfb2925e61`. Independent verification covered 94 terminal records, all raw/terminal byte checksums, prompt/evidence/schema bindings, complete ordered population, parent lineage and repeated classification from saved raw data. The private 94-reaction review is `staged/_prompt12b_private/reaction-selection-review.csv`. Full prompts, predictions and journals remain private.

## Independent evaluation and next checkpoint

The accepted reaction-positive denominator remains **zero**, as do accepted species namespace equivalences. Retrieval Recall@1/3/5/10 and biological selection accuracy are **unavailable**, not zero. Candidate agreement, response validity, confidence and the model’s own explanations are not ground truth. S004/S005 remained evaluation-only and supplied no prediction information.

The complete automated lineage is available for subsequent evaluation: normalization, species retrieval/ranking, identity support, qualifiers, accepted handoff, component retrieval, frozen RRF evidence and grounded selection outcomes. Remaining work requires independent species namespace/granularity review, reaction-positive/no-match adjudication, reference-supported retrieval/selection/end-to-end metrics, abstention assessment and error attribution. No new adjudication methodology or annotated-model export was executed.

Potential reusable improvement: candidate-specific positional support can enforce offered ID–rank pairs and selected-evidence inclusion at any support-array position while preserving the production wire format. It does not replace application validation. General upstream adoption requires a separate implementation review and approval.

Evidence: [preflight](prompt12b_evidence/preflight.json), [regression](prompt12b_evidence/regression.json), [approval manifest](prompt12b_evidence/approval_manifest.json), [complete aggregate results](prompt12b_evidence/results.json), [independent final verification](prompt12b_evidence/final_verification.json). Stop here; another biological evaluation or experimental checkpoint requires explicit approval.
