# Cook–Antotate — Prompt 6 formal Qwen normalization

December 4, 2026 · Starting commit `bfd2f10bcb8ac594c2fb16a8143f0ed391be7ceb`.
Formal run ID: `prompt6-qwen-nf4-normalization`

Prompt 6 approved one NF4 profile for the formal pipeline and authorized
execution of **S001 normalization and classification only**. All later stages
remain gated, including species retrieval. The earlier Prompt 5 attempt is
historical: its approval is superseded; its interrupted attempt is neither a
failure nor a biological abstention and contributes nothing to this run.

## Profile and rationale

Plain `Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554`, no LoRA. 4-bit NF4 with double
quantization; BF16 compute and KV cache; a single RTX 3070 (`cuda:0`), batch 1,
greedy decoding, SDPA and 512-token computational prefill chunks. LLGuidance
1.9.1 constrains output using the original JSON Schema; the unchanged AAAIM
semantic validator remains authoritative for application acceptance. The
combined context ceiling is 8,192 tokens, with a 6,144 MiB pre-load GPU
free-memory floor. No offload, prompt truncation or automatic retries.
AUTO model context and source fidelity are unchanged. Chunks are
25/25/25/25/1, each with a 4,096 generated-token ceiling; at most ten logical
calls including the existing bounded semantic repairs. The runtime
re-tokenizes each actual repair before generation and enforces the same
combined limit.

The [historical hardware comparison](qwen_execution_report.md) measured
2,530 MiB NF4 versus 4,211 MiB INT8 model storage and 2,330 versus 501 MiB
free at an 8,192-token constrained hardware probe. NF4 also reached the
12,288-token hardware target, which is not an approved production context.
The justification is memory headroom and consistent pipeline configuration,
not superior biological accuracy. No new quantization comparison was run.

## Preflight and provenance

- The new Prompt 6 authorization used a fresh private approval and a fresh
  run path. The canonical contract digest is unchanged because the bound
  stage, inputs, code and exact configuration are unchanged:
  `ace17b1c9cde015c16aaefb6f154f08f220232c74add4ccd0a146a7594ea35a8`.
  The new user authorization and run ID distinguish it from Prompt 5.
- The [checkpoint manifest](qwen_checkpoint.json), [runtime manifest](qwen_runtime.json),
  [stage configuration](normalization.qwen.json) and
  [algorithm manifest](algorithm_manifest.json) were unchanged. The runner
  re-verified the three exact publisher-pinned shards, their safetensors
  headers/index linkage, tokenizer/template, package versions and isolated
  LLGuidance wheel before model load. It used the cached snapshot under
  offline flags and Python socket egress denial.
- The sole model-specific input was checksum-verified unannotated S001 SBML:
  `9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`.
  No S004/S005 reference was read for this run. The same 44 staged and local
  Qwen software tests passed, with one pre-existing AnyIO deprecation warning.
  The software tests did not perform model inference.
- Exact initial input counts were **2,138 / 2,559 / 2,502 / 2,107 / 727**
  tokens. Adding the full output allowance gives **6,234 / 6,655 / 6,598 /
  6,203 / 4,823** tokens, all within 8,192. The runner verified all five
  budgets before dispatching the first call.
- The model loaded in **9.10 s**. GPU free memory was **7,114 MiB before**
  and **4,494 MiB after** loading. After-load allocated/reserved memory was
  **2,554/2,594 MiB**, and load peaks were **2,591/2,594 MiB**. These
  are PyTorch memory figures, not system-wide memory ceilings.

## Execution results

The runner completed all five batches and sealed all **101** original S001
species. **51** rows passed application normalization; **50** rows were
retained as failed/unknown under the established whole-batch fallback. This
is a completed run with semantic failures, not 101 successful normalizations.
The first batch was accepted as part of this run and not repeated.

| Batch | Attempt | Input / output tokens | Prefill / decode s | Attempt s | Peak allocated / reserved MiB | Semantic outcome |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 (25) | Initial | 2,138 / 1,593 | 1.66 / 104.43 | 115.33 | 3,293 / 4,296 | Passed |
| 2 (25) | Initial | 2,559 / 1,437 | 0.99 / 98.51 | 99.51 | 3,347 / 4,674 | Passed |
| 3 (25) | Initial | 2,502 / 2,993 | 1.05 / 240.33 | 241.39 | 3,638 / 7,182 | ID mismatch: 17 unexpected, 1 distinct duplicate |
| 3 (25) | Repair | 2,689 / 1,706 | 1.15 / 129.38 | 130.54 | 3,423 / 7,182 | ID mismatch: 4 missing, 16 unexpected |
| 4 (25) | Initial | 2,107 / 1,513 | 0.88 / 97.66 | 98.55 | 3,271 / 7,182 | ID mismatch: 4 missing |
| 4 (25) | Repair | 2,169 / 2,062 | 0.89 / 144.78 | 145.67 | 3,394 / 7,182 | ID mismatch: 4 missing, 1 distinct duplicate |
| 5 (1) | Initial | 727 / 306 | 0.33 / 17.43 | 17.76 | 2,767 / 7,182 | Passed |

Totals: **14,891 input / 11,610 output tokens** over seven calls (five
initial, two permitted repairs). Output counts include EOS. All seven
attempts reached EOS and independently passed the exact JSON Schema.
Three passed semantic validation; the four ID-mismatch responses were
rejected rather than salvaged by discarding extra rows or accepting partial
coverage. Both repairs fit the approved envelope at **6,785** and **6,265**
combined tokens with the full output reserve. No automatic retries, context
overflow, OOM or other operational failure occurred.

The command completed in **14 min 28 s wall time**, including startup,
preflight and artifact writes. The sum of attempt times was **14 min 09 s**
(including model load in the first attempt); generation alone was
**13 min 59 s**. The highest PyTorch peaks were **3,638 MiB allocated /
7,182 MiB reserved**. CUDA free memory was reported as 0 MiB at several
post-attempt snapshots with reservations held, despite no allocation failure.
This observed reservation pressure is relevant to future stages; it does not
justify raising the existing context limit.

## Classification and artifact verification

| Retained AUTO type | All 101 rows | Of 51 semantically accepted rows |
| --- | ---: | ---: |
| Chemical | 48 | 48 |
| Protein | 2 | 2 |
| Gene | 0 | 0 |
| Complex | 0 | 0 |
| Unknown | 51 | 1 |

The unknown count includes **one model-returned unknown** (`UNK`) from a
valid batch and **50 failed-batch fallback rows**, also `UNK`. Do not treat
these categories as equivalent. There is no separate per-row ambiguity
label in the workflow; aliases and class predictions are not evidence of
validated identity. No reference-based adjudication or manual correction was
made. Per-species names, synonyms, typed component fields and status/repair
details are in the private review CSV, not this publication.

- Frozen JSON: `staged/_runs/prompt6-qwen-nf4-normalization.json`
- Canonical artifact seal: `ae16fc8a9f2cb061493c9e019b787bc9ac581ae1e2b9307ab4d5cd7c5dab4e33`
- Serialized JSON file SHA-256: `c43353b917991dbe572de2603724e3de25db7efb3108a8dc4b241d44e240bb5c`
- Human-readable CSV: `staged/_runs/prompt6-qwen-nf4-normalization.species.csv`
  (SHA-256 `89d1df6aedc9801ad18b47455263842107a0e7e777b7d048cbef7553a6b976f9`)

Paths are relative to `benchmark/cook_antotate/`. Independent verification
matched the canonical seal and algorithm/source fingerprints, confirmed that
the initial normalization artifact has no upstream parent, and matched every
JSON and CSV row to the 101 unique S001 IDs in source order. The Prompt 5
journal's file checksum was unchanged. The Prompt 6 journal, raw responses,
private approval, summary CSV and source model remain untracked and unpublished.

## Next gate

Species retrieval did not run. It requires separate execution authorization
and review of this run's **51 accepted / 50 failed** normalization coverage.
The 50 failed cases must remain represented; the existing failure handling
is not permission to repair them manually, rerun batches, or substitute
evaluation-derived identifiers. No change was made to species retrieval,
its taxonomy guard, or final Phase 3D P1/Q2. The exact unbatched species
selection context cannot be sized until candidates exist, and Phase 3D CPU
encoder parity with the current runtime remains a later check. No later
stage inherits this approval.
