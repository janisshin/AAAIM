# Full local validation results

Validation/development performance only. Benchmark exact matching is not independent biological adjudication.

| Configuration | Analysis | C/N | C/H | A | F |
|---|---|---:|---:|---:|---:|
| metabolm_mcqa | strict | 904/969 | 904/950 | 968 | 0 |
| qwen_json | strict | 889/969 | 889/950 | 943 | 26 |
| qwen_json | relaxed | 896/969 | 896/950 | 955 | 14 |
| metabolm_json | strict | 38/969 | 38/950 | 42 | 927 |
| metabolm_json | relaxed | 908/969 | 908/950 | 967 | 2 |

Strict comparisons to retrieval top-1:

- metabolm_mcqa: 904/969 exact matches (93.29%); +25 exact matches versus top-1 (+2.58%); 0/969 technical failures, including model-output compliance failures.
- qwen_json: 889/969 exact matches (91.74%); +10 exact matches versus top-1 (+1.03%); 26/969 technical failures, including model-output compliance failures.
- metabolm_json: 38/969 exact matches (3.92%); -841 exact matches versus top-1 (-86.79%); 927/969 technical failures, including model-output compliance failures.

Actual resources and token usage:

- metabolm_mcqa: 0.72 hours from first to last attempt event; 4068302 input tokens, 2905 output tokens; 4.85 GiB peak reserved GPU memory.
- qwen_json: 8.75 hours from first to last attempt event; 4331870 input tokens, 312075 output tokens; 8.20 GiB peak reserved GPU memory.
- metabolm_json: 9.36 hours from first to last attempt event; 4331870 input tokens, 241827 output tokens; 7.59 GiB peak reserved GPU memory.

The frozen retrieval top-1 baseline is 879/969. The top-ten exact-reference ceiling is 950/969.
Strict prompted JSON outcomes retain parsing/schema/semantic failures in primary denominators.
Relaxed JSON diagnostics remain supplementary. MCQA uses the approved optional-period parser.
Differences between MCQA and JSON include the response protocol and output allowance; they do not isolate model capability.
Matched Qwen/MetaboLLM JSON prompts support a comparison under the pinned shared-backbone adapter configuration.
All metrics and paired tables with explicit denominators are in [aggregate_metrics.json](aggregate_metrics.json); individual reaction records are excluded.
Aggregate runtime, token usage and resource measurements are in [runtime_resources.csv](runtime_resources.csv). Raw responses and attempt histories remain local and are excluded from publication.
No held-out evaluation, paid GPT calls, training, retrieval reruns or protocol optimization occurred.
GPT checkpoint selection and subsequent inference remain deferred pending further approval.


## Aggregate tables and reproducibility

- [Strict metrics](strict_metrics.csv) and [supplementary relaxed metrics](relaxed_metrics.csv), with numerators, denominators and values.
- [Outcome counts](outcome_counts.csv), [paired retrieval top-1 tables](paired_top1.csv), [exclusive failure breakdowns](failure_breakdown.csv), and [validation-layer compliance](validation_compliance.csv).
- [MCQA compliance](mcqa_compliance.csv), [relaxed recovery operations](relaxed_recovery_summary.json), and [runtime/resources](runtime_resources.csv).
- [Pinned configuration identifiers and inference settings](configurations.json), [source artifact identities](source_artifact_checksums.json), and [publication checksums](checksums.json).

These are the original frozen validation/development reactions (N=969), excluding May–Sershen cases by exact membership. H=950 have any exact accepted reference in the ten candidates; 19 do not. All semicolon-separated accepted references are eligible exact matches. Reactions whose accepted reference is absent remain in primary denominators. Absence of an exact reference does not establish biological invalidity.

Let C denote correct valid selections, A all valid non-abstaining selections, B_present/B_absent valid abstentions with/without an exact reference in the ten candidates, and F technical failures. Metrics are C/H conditional accuracy, C/N end-to-end accuracy, C/A precision, A/N coverage, B_present/H, B_absent/(N-H), and F/N. Counts accompany rates; undefined values are NA in CSV and null in JSON. C cannot exceed H. Every reaction has one terminal outcome. The paired tables cross retrieval top-1 correctness with valid correct selection, valid incorrect selection, valid abstention, or technical failure; both group and full-population denominators are reported. Net exact-match change is (C−879)/969.

Generation, parsing, schema and semantic compliance are separate. Exclusive primary failure precedence is generation, parsing, schema, then semantic. A token limit or other non-EOS stop is a generation-layer failure under the frozen policy, distinct from an infrastructure failure. Infrastructure failure counts were zero in all three runs. Qwen JSON's 26 strict failures comprise 4 generation-layer failures and 22 semantic failures. MetaboLLM JSON's 927 comprise 1 generation-layer failure, 921 schema failures, and 5 semantic failures. No invalid completed output was regenerated.

Both JSON models receive identical rendered prompts, strict seven-field AAAIM schema validation and equivalent greedy generation settings. No missing field repair or decoder schema constraint is applied in strict scoring. MCQA strips whitespace and accepts one uppercase A–K with one optional period; A–J map to the unchanged ten candidates and K is abstention. Exact single-letter compliance was 2/969, optional-period compliance 969/969, and punctuation normalization 967/969. The parser refinement was approved after technical smoke generations and before full validation. No JSON-specific confidence or rationale was fabricated for MCQA.

Relaxed JSON diagnostics retain the previously frozen historical recovery policy: fenced/embedded JSON extraction when needed, documented nullable/support defaults, missing/null confidence support, historical Pydantic coercion, and rank repair only when predicted ID and supplied support agree. They never replace strict primary outcomes. The supplementary policy operates under the pinned current Pydantic and does not assert identical historical runtime versions. Recovery operation counts can overlap within a response. Strict-to-relaxed recoverable response counts and remaining failures are recorded in the recovery summary.

All configurations use the shared pinned quantized Qwen backbone, with the MetaboLLM adapter disabled for Qwen and enabled unmerged for MetaboLLM. Settings preserve batch one, NF4 double quantization, BF16 compute, native tokenizer/chat template, SDPA, 512-token chunked prefill, dynamic KV cache, seed zero, greedy decoding and a 16,384-token logical context budget. JSON output allowance is 2,048 tokens for both models; MCQA allowance is 16. Complete target/evidence content and candidate order were preserved without input truncation. The selector receives the original target, independently of enriched retrieval queries. Ten evidence records remain fixed.

Model/configuration revisions and model-file hashes appear in configurations.json. Base production source is cbc3675843600d33ad7d28568078cb4d06bae848; the authorized uncommitted selection implementation is identified by its run-identity SHA-256 in aggregate_metrics.json. These hashes identify local artifacts; raw requests, responses, checkpoints, weights and reference-label files are intentionally not included. The candidate package identity remains 5c00678ce3ce681657ace1b44c858d4e1132ddf95381ebd1e22fe65ed8faa059.

Execution was sequential: MetaboLLM MCQA, Qwen JSON, then MetaboLLM JSON. Wall times cover first-to-last reaction attempt events and exclude initial model loading. GPU measurements are PyTorch-reported allocator peaks in bytes, not an independent physical VRAM measurement. Runtime and throughput reflect this local execution, not a hardware-independent performance comparison. The GPU was an RTX 3070; CUDA runtime was 12.8. No machine identifiers or unrelated environment inventory are published.

The pre-inference gate passed 40 selection tests and 106 public regression tests (2 optional tests deselected). Interrupted attempts without a durable response are eligible for regeneration with full attempt history; saved/completed responses are never regenerated, and recorded runtime failures are not silently retried. The full runs had zero interrupted attempts. A final checksum-assembly permission error occurred only after all inference and evaluation finished; checksum finalization was subsequently repaired without rerunning inference or changing results.

Publication contains aggregate validation findings only. No raw responses, complete requests, per-reaction outcomes, reference-label files, model weights, checkpoints, full environment inventories, local personal paths, or credentials are included. The original local artifacts remain unchanged. No inference was performed during publication preparation. GPT model selection remains deferred.
