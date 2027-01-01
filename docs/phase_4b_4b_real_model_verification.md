# Phase 4B.4B — Bounded real-model verification

Starting checkpoint: `feature/native-local-llm-provider` at `3bc213370930a79f75b237bdc9f68c3dc92fb558`.

This run verified AAAIM's public `LocalLLM` interface against the existing Qwen3-4B-Instruct-2507 snapshot and the historical CUDA `aaaim` environment. No models were downloaded, no packages were installed, and no existing Python environment was modified. PathwayAnnotator was not changed.

## Runtime compatibility and checkpoint identity

| Item | Observed |
| --- | --- |
| Interpreter | `C:\Users\janis\Documents\software_projects\janisshin\AAAIM\aaaim\Scripts\python.exe`, Python 3.12.10 |
| PyTorch | 2.7.1+cu128, CUDA available, device `cuda:0` |
| Transformers / Accelerate / bitsandbytes | 5.17.0 / 1.10.1 / 0.48.1 |
| jsonschema | 4.26.0, already present in the `aaaim` venv |
| LLGuidance | 1.9.1, native import succeeded. The package is **not** installed in the `aaaim` venv. This process imported the already-present archive copy at `Cook-Antotate-private-archive-0567e46\payload\case-study-worktree\benchmark\cook_antotate\staged\_local_deps`. |
| GPU | NVIDIA GeForce RTX 3070, 8192 MiB, compute capability 8.6, driver 610.88, BF16 supported without emulation |
| Checkpoint | `benchmark/phase3/metabolm_grounded_comparison/_hf_cache/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554` |
| Revision | `refs/main` and snapshot directory both `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Checkpoint contents | `Qwen3ForCausalLM`, `torch_dtype=bfloat16`, no stored `quantization_config`, no adapter, chat template present, three safetensors shards totaling 8,044,982,000 bytes |

`transformers` 5.17.0 accepts `prefill_chunk_size` through generation configuration. Direct species retrieval loaded the worktree ChEBI dictionaries with `lzma`/`pickle`. `compress_pickle`, `lxml`, and `openpyxl` are absent from the historical venv and were not required for this check.

Free GPU memory immediately before the verification process was 6,349 MiB by `nvidia-smi`. After PyTorch initialized, the process observed 7,114 MiB free on `cuda:0`.

## Real-model checks

One `LocalLLM` session was constructed with the intended PathwayAnnotator settings and reused for all three checks:

```python
LocalLLM(
    checkpoint,
    device="cuda:0",
    quantization="nf4",
    max_new_tokens=1024,
    max_total_tokens=8192,
    prefill_chunk_size=512,
)
```

The model loaded as `Qwen3ForCausalLM` on `cuda:0` with bitsandbytes quantization.

| Check | Result | Evidence |
| --- | --- | --- |
| Plain-text generation | Pass | Prompt asked for the word `pong`. Output was `pong`. Usage: 15 input / 2 output tokens. |
| Structured generation | Pass | JSON schema required `{"status":"ok","value":<integer>}`. Output was `{"status": "ok", "value": 7}` and validated with Draft 2020-12. Generation used one logits processor. All 13 masking steps received CUDA `torch.Tensor` scores (`cuda:0`, `torch.float32`). `prefill_chunk_size=512`, `max_new_tokens=1024`, greedy decoding. |
| Direct species annotation | Pass | `annotate_model(..., annotate="species", method="direct")` on the synthetic one-species SBML fixture `docs/phase_4b_4b_glucose_species.xml`. One local request, 717 input / 73 output tokens. Returned three grounded ChEBI rows. |

Independent identity for the fixture species `glucose` was established from the local ChEBI clean-name dictionary before inference: `glucose` maps to `CHEBI:4167` (D-glucopyranose), `CHEBI:42758` (aldehydo-D-glucose), and `CHEBI:17234` (glucose). Annotation returned exactly those three identifiers, with `CHEBI:17234` present at rank 3. Default `top_k=3` and `n_return=3` skipped LLM ranking. The rows used AAAIM's normal predicted-only status and grounding fields. No metrics error was recorded.

Machine-readable evidence is in `docs/phase_4b_4b_results.json`. The runner is `scripts/phase_4b_4b_real_model_verification.py`.

## Offline execution and GPU memory

The verification process set Hugging Face offline flags, removed hosted API keys, and blocked `socket` connect/DNS calls. The recorded network-attempt list is empty. All three checks used `local/cdbee75f17c01a7cc42f958dc650907174af0554`. No hosted fallback occurred.

| Stage | Allocated | Reserved | Peak allocated | Device free |
| --- | --- | --- | --- | --- |
| Before load | 0.0 MiB | 0.0 MiB | 0.0 MiB | 7,114.0 MiB |
| After plain-text generation | 2,562.5 MiB | 2,646.0 MiB | 2,614.7 MiB | 4,426.0 MiB |
| After structured generation | 2,562.5 MiB | 2,650.0 MiB | 2,615.8 MiB | 4,422.0 MiB |
| After species annotation | 2,562.5 MiB | 2,830.0 MiB | 2,755.8 MiB | 4,240.0 MiB |

Peak allocated memory was 2,755.8 MiB, well inside the 8,192 MiB device. `nvidia-smi` reported 1,670 MiB used before the process and 1,652 MiB used after process exit, so the verification process released its GPU allocations.

The full session completed in 25.76 seconds.

## Corrections

No implementation defect was found. No source correction or regression test was required. The intended runtime configuration was not changed.

## Confirmed PathwayAnnotator runtime configuration

The following `LocalLLM` settings loaded and generated successfully on the existing GPU:

- `device="cuda:0"`
- `quantization="nf4"`
- `max_new_tokens=1024`
- `max_total_tokens=8192`
- `prefill_chunk_size=512`

PathwayAnnotator should continue to pass a `LocalLLM` instance as `llm_model` to species-only `method="direct"` annotation.

## Remaining blockers

None for this bounded real-model verification.

Operational prerequisite for later integration: structured decoding requires an importable LLGuidance install. The historical `aaaim` venv used here does not contain LLGuidance; this run reused an already-present 1.9.1 archive copy without installing anything. A later PathwayAnnotator runtime must be able to import LLGuidance, or structured requests will fail closed.

This checkpoint is submitted for independent review.
