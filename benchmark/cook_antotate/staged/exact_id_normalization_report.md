# Cook–Antotate — Prompt 8 exact-ID normalization experiment

## Executive summary

The fixed-order condition accepted **101/101** rows on the initial attempts,
versus **51/101** in the frozen baseline even after repair. All five
experimental responses reached EOS and passed both schemas and the unchanged
application validator. There were no missing, unexpected, duplicate or
out-of-order IDs, repairs, incomplete generations, or operational failures.
All **51** baseline-accepted predictions matched exactly, and all **50**
previously rejected species now have accepted, known-type predictions.
This establishes improved normalization coverage on S001, not improved
biological accuracy. Keep both seals and recommend the exact-ID condition
for retrieval **only after explicit approval**.

## Design and controls

Prompt 8 evaluates whether target IDs fixed to their original request order
prevent the non-target, missing and repeated IDs seen in the [Prompt 7 audit](normalization_failure_audit.md).
The original [Prompt 6 normalization condition](qwen_normalization_report.md)
remains sealed and separate. The experiment controls for the input model,
initial prompts, model context, request order, chunking, and normalization
policies, not for the sequence of generated tokens. A forced ID can change
the subsequent prediction even if the free-form baseline returned the same ID.

- Exact cached `Qwen/Qwen3-4B-Instruct-2507`, revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`, with no LoRA. 4-bit NF4 with
  double quantization, BF16 computation and BF16 KV cache, greedy batch-1
  generation, SDPA and 512-token computational prefill chunks on a single
  RTX 3070. LLGuidance 1.9.1; combined limit 8,192; pre-load free-memory
  floor 6,144 MiB. No new quantization comparison, offload or truncation.
- Identical AUTO structured normalization using only checksum-verified S001,
  exact 25/25/25/25/1 batch order and membership, the same tokenizer and
  template, original source fidelity and validators, at most 4,096 generated
  tokens per call; one existing semantic repair per batch, at most ten calls,
  and zero automatic backend retries. Repair, when needed, uses the same
  batch grammar and the original workflow's error feedback; a generated
  repair prompt is checked against the unchanged combined context ceiling.
- The [separate manifest](prompt8-qwen-nf4-exact-id.config.json) binds the
  original schema, strict schema for each batch, ordered IDs by digest,
  original message and render digests, code, algorithm, checkpoint/runtime
  manifest and S001 fingerprints, and the original seal as comparison
  provenance. No prior predictions or failure findings are given to Qwen.

## Constraint and verification

The [experiment adapter](exact_id_normalization.py) deep-copies the existing
normalization schema. It replaces the homogeneous `entities.items` row rule
with ordered `prefixItems`, where each row is an exact copy of the original
row schema plus an `id` `const`. It sets `minItems` and `maxItems` to the
batch size and `items: false` to prohibit trailing rows. This preserves
the wire format, object keys, allowed classes (including unknown), names,
typed components and explanatory fields. The model still predicts those
fields. The adapter does not add scientific prompt text.

LLGuidance applies the stronger schema at token generation. Its completed
output is independently checked against that schema and the original
Draft 2020-12 schema, with the original strict JSON parsing. The unchanged
AAAIM parser then enforces the application requirements. A completed
response failing the tighter schema is treated as an enforcement defect,
not silently retried under weaker constraints.

Preflight verified checkpoint shards, linkage, tokenizer/template and
pinned offline runtime; tokenizer-only mask tests compiled the actual
schemas for all five batches and exercised ordered fixtures, invalid IDs,
duplicates, reordering, missing or additional rows, premature EOS, invalid
types, missing fields and extra properties. Separate fixtures checked
subschema preservation, unknowns, empty names, typed components and the
unchanged semantic rejection of nameless components. The 50 staged/decoder
tests passed, and the separate paired-comparison fixture passed. The first
actual Qwen generation was the first formal S001 experimental batch,
not a synthetic biology benchmark.

All five initial rendered prompt hashes, message hashes and input counts
matched Prompt 6. Input tokens: **2,138 / 2,559 / 2,502 / 2,107 / 727**;
full input plus 4,096 output allowance: **6,234 / 6,655 / 6,598 / 6,203 /
4,823**. Operational stop handling, including the adapter's stop when an
entire batch has no completed response after repair, is unchanged.

## Comparison rules

In the offline comparison, only the 51 application-accepted baseline rows
enter the paired analysis. The 50 failed baseline rows are assessed
separately for experimental acceptance and known type; rejected baseline
predictions are never promoted to paired predictions. Type agreement
distinguishes the raw row class from the effective class after parsing.
Primary name is the first retained name after ordinary processing (including
source fidelity). Its conservative comparison applies case-folding plus
trim/collapse of whitespace, with no punctuation edit or alias mapping.
Synonyms compare exact-string sets, ignoring order and duplicates; Jaccard
is intersection divided by union, with two empty sets defined as 1. `UNK`
is preserved as the literal retained sentinel. Components compare
type/name-set pairs ignoring order but preserving component multiplicity,
among jointly accepted rows with components in at least one condition.
No reference or LLM adjudication is used. Agreement and acceptance do not
measure biological accuracy.

## Reliability and coverage

The two conditions attempted 101 species in five initial batches. Both used
the same whole-batch policy. The baseline's three initial successes
remained its only successful batches after repair; the experimental
condition required no repair.

| Metric | Prompt 6 baseline | Prompt 8 exact ID |
|---|---:|---:|
| Total logical attempts | 7 | 5 |
| Schema-valid responses | 7/7 (100%) | 5/5 (100%; both schemas) |
| Semantically valid initial responses | 3/5 (60%) | 5/5 (100%) |
| Semantically valid responses, all attempts | 3/7 (42.86%) | 5/5 (100%) |
| Accepted batches after repair policy | 3/5 (60%) | 5/5 (100%) |
| Exact ordered IDs, initial responses | 3/5 (60%) | 5/5 (100%) |
| Exact ordered IDs, all completed responses | 3/7 (42.86%) | 5/5 (100%) |
| Accepted rows, initial responses | 51/101 (50.50%) | 101/101 (100%) |
| Accepted rows, after repair policy | 51/101 (50.50%) | 101/101 (100%) |
| Known-type accepted rows, final | 50/101 (49.50%) | 100/101 (99.01%) |
| Failed fallback rows | 50/101 (49.50%) | 0/101 (0%) |
| Model-predicted unknown | 1 | 1 |
| Accepted chemical / protein / gene / complex | 48 / 2 / 0 / 0 | 61 / 36 / 3 / 0 |
| Unexpected / missing / duplicated IDs | 33 / 12 / 2 | 0 / 0 / 0 |
| Semantic repair attempts | 2 | 0 |
| Incomplete generations / operational failures | 0 / 0 | 0 / 0 |
| Total input / output tokens | 14,891 / 11,610 | 10,033 / 6,909 |
| Wall time | 14m 28s | 8m 08s |
| Peak allocated / reserved GPU MiB | 3,638 / 7,182 | 3,411 / 5,076 |

ID-error totals sum distinct IDs within each completed attempt (the same ID
can contribute in two attempts). Baseline set-once compliance ignoring order
also was 3/7; enforcing the order did not itself exclude any otherwise
successful baseline response. In Batch 3 the exact-ID document contained
only the 25 targets, with no appended non-target tail. In Batch 4 all 25
target IDs occurred exactly once, including the four repeatedly omitted in
Prompt 6. There was no decoder/schema incompatibility, context overflow,
OOM, other runtime failure, non-ID semantic rejection or observed
enforcement defect. The one model-predicted unknown is valid and unchanged.

## Paired prediction agreement

All **51/51** baseline-accepted species were also accepted under exact ID;
**0** were accepted only in the baseline. Raw type, effective type, exact
primary name, case/whitespace-adjusted primary name, and exact synonym set
each agreed on **51/51 (100%)**. Mean and median synonym Jaccard were both
**1.00**. No pair had typed components, so component agreement is not
applicable. There were zero known-to-unknown or unknown-to-known transitions:
48 chemical, two protein and one unknown remained in the same class.
There are no representative disagreements to show: the three jointly
accepted batch responses were byte-identical, including explanatory text.
This does not establish that the constraint could never change a biological
prediction on a different batch, model or run.

Of the 50 baseline fallback rows, **50/50** now have an accepted prediction
and **50/50** have a known type (13 chemical, 34 protein and three gene).
These are new accepted predictions, not paired disagreements with rejected
baseline rows and not reference-validated identities.

## Per-attempt runtime and GPU memory

All five experimental calls reached EOS and passed both schemas and
application validation. Output token counts include EOS. The baseline
per-attempt numbers, including both repairs, are in the
[formal baseline report](qwen_normalization_report.md) and the
[aggregate comparison](exact_id_normalization_comparison.json).

| Batch | Baseline initial in/out | Exact ID in/out | Matcher setup ms | Prefill / decode s | Attempt s | Peak allocated / reserved MiB | Free before / after MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,138 / 1,593 | 2,138 / 1,593 | 48.3 | 1.50 / 100.31 | 110.99 | 3,293 / 4,296 | 4,494 / 2,774 |
| 2 | 2,559 / 1,437 | 2,559 / 1,437 | 48.7 | 0.99 / 97.09 | 98.14 | 3,347 / 4,674 | 2,774 / 2,396 |
| 3 | 2,502 / 2,993 | 2,502 / 1,824 | 47.0 | 0.99 / 127.65 | 128.69 | 3,411 / 5,076 | 2,396 / 1,994 |
| 4 | 2,107 / 1,513 | 2,107 / 1,749 | 47.1 | 0.86 / 109.79 | 110.70 | 3,317 / 5,076 | 1,994 / 1,994 |
| 5 | 727 / 306 | 727 / 306 | 3.2 | 0.32 / 16.64 | 16.97 | 2,767 / 5,076 | 1,994 / 1,994 |

Model load took **8.95 s** versus **9.10 s**. CUDA free memory was
**7,114 MiB before** and **4,494 MiB after** loading in both runs.
Experimental load used 2,554/2,594 MiB allocated/reserved after load
(load peaks 2,591/2,594). Experimental generation totaled about **456 s**,
including **4.66 s** of measured prefill. The first attempt's elapsed time
includes model load. Matcher setup includes schema checking, compilation and
matcher construction; no equivalent baseline matcher timer was logged, and
per-token mask overhead was not isolated from decoding. The reported wall
time includes the formal run's preflight and output writes, not the separate
software test run or comparison.

The experiment was about **6m 20s shorter**. It omitted two repair calls,
generated 4,701 fewer output tokens overall, and shortened the previously
overlong Batch 3. Batch 4's initial call instead grew by 236 output tokens
and took longer (110.70 s versus 98.55 s). Peak reserved memory was lower
overall, while Batch 4's initial allocated peak rose from about 3,271 to
3,317 MiB alongside its longer output. Allocator reservations are
process-history dependent. These observations do not establish that the
stronger grammar makes decoding faster per token, reduces memory at matched
length, or permits an increased context limit.

## Downstream readiness and recommendation

The exact-ID condition supplies **100** known-type rows potentially
eligible for routed retrieval (baseline **50**) and one unknown with no
supported retrieval route (baseline one unknown plus 50 failed). A known
type does not guarantee a candidate. The existing taxonomy guard still
applies to UniProt/NCBI Gene, including the added protein and gene
predictions; no organism assumption or candidate search was made.

All **94** reactions remain represented. Direct S001 reactant/product
incidence changed from **93 to 0** reactions with at least one failed row
and from **93 to 0** with at least one unknown row. The single remaining
unknown is not a reactant/product in these reactions. A larger pool of
known-type participants is an opportunity for usable species-derived
evidence, not a demonstration of valid identifiers or better reaction
ranking. Actual recall, annotation correctness and reaction effects remain
unmeasured. Species-selection prompt lengths are still unknown until
candidates are frozen, and Phase 3D CPU encoder parity remains a later
check.

Recommend authorizing species retrieval on the separately sealed exact-ID
condition: it directly resolves the observed bookkeeping failures while
preserving all previously accepted outputs on this model. Retain the
baseline for comparison. This audit does not designate a new primary
condition, authorize retrieval, or justify generalizing to other inputs.

## Freeze and reproducibility

Paths are relative to `benchmark/cook_antotate/`.

- Experimental JSON: `staged/_runs/prompt8-qwen-nf4-exact-id.json`.
- Canonical seal: `1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830`.
- Serialized SHA-256: `c73bcf2d7ea866c57b31d3ed0727bd2025f86c5519b00bff0deda681a71f5873`.
- Review CSV: `staged/_runs/prompt8-qwen-nf4-exact-id.species.csv`;
  SHA-256 `d7201c416ee7a701d34079c671ce9d06d9a5c80e1234a75e1c4344e28b9f4045`.
- Fresh private approval contract SHA-256:
  `3934e1c8febcf5e38c9902541f3b578ecb1b3d79d3044696fbbe3fc6679a24c7`.
- Experimental manifest canonical digest:
  `c643917a4bf0934fc79be743c67a1595838f6775f9dacc3d1b7f0b63d89c5fee`.

The baseline seal remains
`ae16fc8a9f2cb061493c9e019b787bc9ac581ae1e2b9307ab4d5cd7c5dab4e33`.
The runner checked protected baseline files, approvals, journals and
failure-audit artifacts before and after the experiment. The comparison
revalidates both serialized artifacts, journals, review CSV rows, all 101
IDs, the experimental schema per attempt, and initial render parity.
Only the code, manifest and aggregate results are published; the
per-species CSV, comparisons, prompt text, raw outputs and source stay local.
No reference input, retrieval, selection, or end-to-end evaluation was run.

From the dedicated worktree, `--preflight` on `exact_id_normalization.py`
prints the fingerprinted manifest without loading Qwen. The `--execute`
entry point refuses to overwrite an existing run, approval, journal, or
review file. To regenerate the safe aggregate from existing local
artifacts without model inference:

```powershell
& ..\..\..\aaaim\Scripts\python.exe -B benchmark/cook_antotate/staged/compare_exact_id_normalization.py
```
