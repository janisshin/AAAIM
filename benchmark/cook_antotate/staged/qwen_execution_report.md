# Cook–Antotate — Prompt 5 local Qwen integration and normalization

December 4, 2026 · starting commit `56d439971d4f903fab0b68fb64023468f16370dc`

This is the historical Prompt 5 integration and hardware assessment. See the
[Prompt 6 normalization report](qwen_normalization_report.md) for the later
approved NF4 profile and formal run disposition.

Prompt 5 initially authorized case-study-local integration, isolated dependency
provisioning and S001 normalization/classification. The amendment paused formal
execution pending a pipeline-wide quantization decision and authorized separate
hardware-only probes. The original NF4 run was stopped during the first formal
25-species attempt. **No batch finished and no normalization artifact was
frozen.** The private journal was preserved untouched. Do not reuse the original
approval or silently restart. No separate synthetic biological inference
benchmark was constructed, and no retrieval, downstream inference or evaluation
was run. GPT-6 Luna remains suspended.

**Prompt 5 recommendation: keep NF4 for the entire formal condition.** It retained
2,330 MiB free at 8,192 combined tokens, versus 501 MiB with INT8, and reached
12,288 in the hardware probe. Neither profile is guaranteed to fit the eventual
unbatched species selection request. Formal normalization was paused at this
review gate.

## Checkpoint verification

Loaded only the plain base `Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554`, the same checkpoint that underlay the
historical MetaboLLM experiments. No LoRA, adapter tokenizer config, model
substitution or download. The [checkpoint manifest](qwen_checkpoint.json)
pins all runtime files and their SHA-256 digests, including tokenizer,
configuration, generation configuration, embedded chat template and shard
index. Revision-pinned Hugging Face API metadata supplied independent LFS
sizes/digests and Git blob IDs; the cached files matched them. The worktree
loader resolves the exact snapshot and re-verifies bytes offline before
loading. On this Windows cache, the shards are regular files in the exact
revision directory, not symlinks to separate `blobs/` entries. Their verified
content identities establish the linkage; the loader also checks content
addressing if a cache uses symlinks.

| Weight file | Verified bytes | Verified SHA-256 |
| --- | ---: | --- |
| `model-00001-of-00003.safetensors` | 3,957,900,840 | `75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6` |
| `model-00002-of-00003.safetensors` | 3,987,450,520 | `0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1` |
| `model-00003-of-00003.safetensors` | 99,630,640 | `7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d` |

The headers account for **all 398 indexed BF16 tensors**, with contiguous
offsets and a verified end-of-file for each shard. Their payloads sum to
8,044,936,192 bytes; headers/prefixes add 45,808 bytes, for 8,044,982,000 file
bytes. The published index's `metadata.total_size` is 8,045,591,552 bytes:
655,360 bytes more than stored tensor data and therefore 609,552 bytes more
than total file bytes. The mismatch is in the publisher's aggregate index
metadata, not a local truncation, missing tensor or corruption. The specific
upstream calculation producing the aggregate was not established.

## Inference, decoding and environment

- **Approved configuration:** one RTX 3070 (`cuda:0`), 4-bit NF4 with double
  quantization, BF16 computation and BF16 KV, batch 1, greedy, caching on,
  SDPA with computational prefill chunks of 512, pinned EOS `[151645,151643]`
  and pad `151643`. No prompt truncation and no CPU/disk inference offload.
  The local safety envelope requires full input + output ≤8,192 tokens and
  ≥6,144 MiB free before loading for this configuration; it is not a general
  maximum-context claim. NF4 permits substantially smaller GPU weight
  residency and matches the historical loading strategy. Its annotation
  accuracy relative to full precision was not evaluated.
- **Decoder:** LLGuidance `1.9.1` was selected over XGrammar `0.2.9` and LM
  Format Enforcer `0.11.3`. Both alternatives have Windows-compatible wheels,
  but add `apache-tvm-ffi` or `interegular`, respectively. LLGuidance's single
  Windows ABI-compatible wheel has no extra dependencies and passed local
  token-mask acceptance/rejection tests for all five unmodified AAAIM schemas
  on the pinned Qwen tokenizer. Tests cover nested structures, strict required
  and additional fields, enums, `maxItems`, reaction nullable fields, integer
  and numeric intervals, ID pattern, and a local `$ref` fixture. It was not
  necessary to install or benchmark the other candidates.
- **Provisioning:** required `aaaim` Python 3.12.10 used throughout. The only
  added package was the [hash-pinned PyPI LLGuidance wheel](requirements-local-qwen.txt),
  SHA-256 `8aaa55958adb4871016700e9140543ccbd9d6b5136d0a1756a114af706cc50c1`,
  installed with `--no-deps --require-hashes` to `staged/_local_deps/` only.
  The loader checks its version, origin and installed files. No shared package
  changed. The [runtime manifest](qwen_runtime.json) records the existing package
  baseline, including Torch `2.7.1+cu128`, Transformers `5.17.0`, bitsandbytes
  `0.48.1`, accelerate `1.10.1`, safetensors `0.8.0`, and driver observed
  `610.88`. Before weights were opened, the runtime passed CUDA availability,
  BF16 support and an isolated bitsandbytes NF4 linear-kernel probe. The formal
  load checks quantization, placement and attention; inference checks cache dtype.
- **Transport only:** `local_qwen.py` applies the base chat template to the
  existing system/user messages, without schema text in the prompt. LLGuidance
  masks disallowed next tokens and EOS until a schema document is complete.
  Independent whole-document JSON Schema validation rejects malformed JSON,
  duplicate keys, extra/missing fields and non-JSON constants. The original
  application parsers retain ID membership, entity coverage, rank/evidence,
  and biological checks. The species message/text bridges feed existing
  semantic repairs and deterministic guards; the reaction bridge retains the
  existing Responses classifier, with zero retry/repair and separate
  operational statuses. Unrestricted decoding is never a fallback. Model
  execution uses explicit local paths, HF offline flags and Python socket
  egress denial; no provider credentials are needed.
- **Approval and testing:** the initial normalization approval bound S001, exact profile,
  checkpoint/runtime digests, code and algorithm hashes, 25/25/25/25/1 batch
  sizes, 4,096 tokens, five ordinary calls and at most ten attempts including
  existing semantic repairs. Automatic backend and SDK retries are both zero.
  The amendment supersedes that run approval. Independent species- and
  reaction-selection approvals remain closed.
  Software suite: **44 passed**, one pre-existing AnyIO pytest deprecation
  warning. Existing synthetic checks preserve downstream guards, abstentions,
  candidate restrictions and artifact/reference isolation; exact local schemas,
  EOS, context, identity and transport were checked without synthetic LLM
  inference. No `core/`, `utils/`, Phase 3D algorithm, prompt or retrieval
  configuration changed.

## Interrupted formal run

The checksum-verified unannotated S001 was the only model-specific prediction
input, and neither evaluation source was consulted. The five exact rendered
inputs measured **2,138 / 2,559 / 2,502 / 2,107 / 727** tokens. With the
4,096-token reserve, the largest initial budget was 6,655 combined tokens.
The loader took **9.19 s**, with **7,114 MiB free before load** and **4,494 MiB
free after**. At the end of loading PyTorch reported **2,554 MiB allocated /
2,594 MiB reserved**; peak load allocations were **2,591 / 2,594 MiB**.

The amendment arrived after the first `attempt_start` and before any
`attempt_complete`. The process was stopped without deleting or overwriting
any artifact. No committed continuation, generated token count, semantic/schema
outcome, repair or completed batch is available. That is an interrupted
execution, not a normalization failure or biological abstention. There are
no classification counts or representative normalization outputs and no
frozen artifact path/checksum. The ignored journal remains at
`staged/_runs/prompt5-qwen-normalization.journal.jsonl`.

## Measured hardware comparison

The [hardware probe](qwen_hardware_probe.py) instantiates the verified plain
checkpoint sequentially in separate processes, with the same single-GPU
placement, PyTorch/Transformers version, BF16 model dtype/KV, cache, SDPA and
512-token computational prefill chunks. INT8 uses bitsandbytes `Linear8bitLt`,
threshold 6.0, no FP16 master weights and no CPU offload. This Windows build
ran the standalone NF4 and INT8 kernel checks and both model probes. The INT8
kernel warns that it casts BF16 activations to FP16 *for activation quantization*;
the smoke kernel returned BF16 and the full-model KV check confirmed BF16.
This is not equivalent to NF4's `bnb_4bit_compute_dtype=bfloat16`.

Each probe prefills a fixed, non-biological token stream and then greedily
decodes 16 tokens under the exact AAAIM normalization schema with LLGuidance.
No scientific prompt text or reference model was used. The input receives
`target−16` tokens so the measured activation and KV shapes correspond closely
to the combined target length. All five measured probes reached the
intentional 16-token stop; this is a timing/memory observation, not a document
completion, model validity or biology test. The RTX 3070 had 8,191.5 MiB
CUDA-visible total and 7,114 MiB free before each load.

| Measured quantity (MiB unless noted) | INT8 | NF4 |
| --- | ---: | ---: |
| Quantized weight storage | 3,465.0 | 1,732.5 |
| Unquantized parameter storage | 742.2 | 742.2 |
| Quantization metadata storage | 4.2 | 55.2 |
| Total inventoried model storage (incl. negligible model buffers) | 4,211.5 | 2,530.0 |
| After-load allocated / reserved | 4,212.7 / 4,382 | 2,554.4 / 2,594 |
| Peak load allocated / reserved | 4,283.2 / 4,382 | 2,591.5 / 2,594 |
| GPU free after load | 2,730 | 4,494 |
| Weight load time (s, excludes verification/imports) | 9.94 | 8.73 |

Storage counts unique live CUDA tensor storages, including scales/codebooks
held outside parameters. They are distinct from Torch allocated/reserved,
which include runtime allocations and allocator headroom. The difference
between reserved and allocated at the load instant was about 169 MiB for
INT8 and 40 MiB for NF4. Device free memory is measured separately and can
change with the desktop, driver and other processes. The theoretical
all-weight 8-bit and 4-bit floors (~3.75 GiB and ~1.87 GiB) omit both the
unquantized layers and quantization/runtime overhead; use measured values.

| Profile | Combined tokens (input + output) | Prefill s | Decode s | Total generation s | Peak allocated / reserved MiB | Free after probe MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INT8 | 4,096 (4,080 + 16) | 2.65 | 2.71 | 5.37 | 5,023 / 5,352 | 1,575 |
| INT8 | 8,192 (8,176 + 16) | 4.46 | 3.53 | 7.99 | 5,823 / 6,528 | 501 |
| INT8 | 12,288 | — | — | — | Skipped: forecast 7,616 MiB vs 7,062 MiB available before the extra 512 MiB margin | — |
| NF4 | 4,096 (4,080 + 16) | 2.42 | 1.26 | 3.67 | 3,364 / 3,616 | 3,454 |
| NF4 | 8,192 (8,176 + 16) | 3.91 | 2.12 | 6.03 | 4,165 / 4,740 | 2,330 |
| NF4 | 12,288 (12,272 + 16) | 6.88 | 3.15 | 10.04 | 4,967 / 6,244 | 715 |
| NF4 | 16,384 | — | — | — | Skipped: forecast 7,332 MiB vs 7,070 MiB available before the extra 512 MiB margin | — |

INT8 16,384 and both 24,576 targets were not attempted after the earlier
headroom cutoff. No OOM was provoked or observed. `Free after probe` is the
device query after generation with allocator reservations still held, not a
logged minimum throughout generation. The guard projects growth from the
last measured reserved peak using BF16 KV and up to two FP32 math-SDPA score
workspaces, with a separate 512 MiB margin; it is conservative, not a measured
proof that a skipped target cannot execute.

BF16 KV cost is the **same for both**: `2 × 36 × 8 × 128 × 2 = 147,456`
bytes/token at batch 1. Estimated KV alone for 4,096 / 8,192 / 12,288 /
16,384 / 24,576 is 576 / 1,152 / 1,728 / 2,304 / 3,456 MiB. This excludes
attention workspaces and allocator reserve, and does not change with
weight bit width. Measured peaks include prefill and short decode together.
Longer actual continuations at the same final length can fragment the
allocator differently. Repeated inputs do not sample real INT8 activation
outliers, and one pass per size is not a robust throughput benchmark. NF4
was faster in these short shared-size probes; full case-study runtime is
unmeasured.

Practically, **8,192 is borderline for INT8** and the largest measured target
for it. **NF4 had comfortable measured margin at 8,192 and only 715 MiB free
at 12,288**. The latter is a hardware observation, not an approved production
limit; the exact proposed normalization profile still fails closed at 8,192.
Neither longer-sequence fit nor annotation quality can be inferred from these
probes. INT8's more finely represented weights and higher-precision outlier
path can reduce some quantization error in principle. NF4's blockwise
nonuniform representation and quantized scales introduce different rounding
error. No numerical fidelity or downstream biological accuracy comparison was
performed; the recommendation is about context margin and reproducibility.

### Fit across the established pipeline

| Generative stage | Context evidence (includes proposed output reserve) | INT8 | NF4 |
| --- | --- | --- | --- |
| Normalization and classification | Largest measured first request: 2,559 + 4,096 = 6,655; repairs can be longer | Plausible, but narrower headroom; full decode untested | Fits the tested 8,192 envelope; formal result pending |
| Species candidate selection | One unbatched request. Earlier planning scenario ~2–18k input plus up to ~4k output, not a bound | Substantial risk above the borderline 8k probe | Better margin, but could still exceed 12k; **actual length unknown until species retrieval/freeze** |
| Identity support | ≤20 pending units/batch; earlier ~2–8k input plus proposed ≤4k output | Larger batches may exceed the measured envelope | More plausible, conditional on actual selected rows and measured repair budgets |
| Qualifier prediction | ≤30 groups/batch; earlier low effort ~2–5k input, high ~4–12k+, plus proposed ≤4k output | Even low effort may approach the measured limit; high effort risky | Better margin; high-effort or dense grouped evidence may exceed measured headroom |
| Reaction selection | Full ten evidence records, earlier ~5–12k input plus 2,048 output | Longer inputs unlikely to leave enough measured headroom | More plausible; upper tail may exceed measured 12k and must be preflighted after freeze |

NF4 retains about 1.64 GiB more model-storage headroom and is consistent with
the historical MetaboLLM experiment's quantization (but not its LoRA or
reported accuracy). Do not assign different quantization per stage. Do not
truncate, partition or remove candidates. If a later exact payload exceeds
the validated envelope, stop for a separate context/hardware decision rather
than changing scientific batching. Real species-selection lengths cannot be
determined until species retrieval is authorized and frozen.

## Readiness and next decision

The five local interfaces are implemented and covered by software tests.
There is **no completed actual scientific model response** for any of them.
Direct species retrieval uses the existing local assets and unchanged taxonomy
guard, but requires both a completed normalization artifact and separate
authorization. The frozen Phase 3D CPU float32/batch64 encoder and P1/Q2
remain unchanged; CPU encoder fixture/ranking parity still needs an authorized
check against the current Torch/Transformers package versions, which differ
from the final integration replay. No encoder or retrieval test was run here.

The roadmap stops at **explicit approval of one final quantization profile
before formal normalization**. The old private approval is superseded, its
contract retained for audit. No interrupted result may be overwritten,
silently rerun, counted as a failure or mixed into a later formal run. After
approval, any new formal run must use a fresh path and the same exact prompt,
chunk and repair policies. No downstream stage gains approval from this review.
