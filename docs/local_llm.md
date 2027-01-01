# Native local inference for species annotation

Pass a `core.local_llm.LocalLLM` instance as `llm_model` to
`core.annotation_workflow.annotate_model` with `annotate="species"` and
`method="direct"`. This is the Python interface for PathwayAnnotator. The same
instance can be passed to multiple calls in one process. It loads its tokenizer and
model on the first LLM request and keeps them for subsequent requests. Generation
is serialized within each session. The call returns the usual recommendations and
metrics, including local token counts in `metrics["llm_usage"]` on success.

## Optional runtime dependencies

Use a Python environment that already runs AAAIM. The hosted LLM providers need
no additional packages for this feature. The local provider uses the Transformers
version in `requirements.txt` and a PyTorch build for your platform. Install
PyTorch using the [official installation selector](https://pytorch.org/get-started/locally/).
Choose a CUDA-enabled build for NVIDIA GPU inference. AAAIM's existing retrieval
dependencies may already supply these packages.

For CUDA NF4, install Accelerate and bitsandbytes compatible with your PyTorch
build, CUDA runtime, and OS. For structured output (`validation=True` or a stage
that requests a JSON schema, such as LLM-based qualifier prediction), install
LLGuidance and jsonschema. Plain-text requests can run with PyTorch and
Transformers alone.

```sh
python -m pip install accelerate bitsandbytes
python -m pip install "llguidance>=1.9.1,<2" jsonschema
```

## Example with an existing Qwen snapshot

`model_path` is the directory containing the model's `config.json`, safetensors
weights (including all shards and the index for a sharded model), and tokenizer
files with a chat template. Use a full decoder-only checkpoint for an architecture
built into Transformers. Use a model directory you trust.

```python
from core.annotation_workflow import annotate_model
from core.local_llm import LocalLLM

local = LocalLLM(
    "/path/to/Qwen3-4B-Instruct-2507/snapshot",
    device="cuda:0",
    quantization="nf4",
    max_total_tokens=8192,
    prefill_chunk_size=512,
)
result = annotate_model(
    "model.xml",
    llm_model=local,
    annotate="species",
    method="direct",
    max_entities=1,
    max_completion_tokens=1024,
)
recommendations, metrics = result
```

## Device, generation, and offline behavior

- `device="cpu"` is the default and loads unquantized weights in FP32.
  `device="cuda"` selects `cuda:0`. Use `cuda:N` to select one specific
  GPU. Unquantized CUDA uses the checkpoint's dtype.
- `quantization="nf4"` applies 4-bit NF4 with double quantization and BF16
  compute on a single BF16-capable NVIDIA GPU. It uses SDPA and a dynamic
  cache with no CPU or disk offload. `quantization=None` is the default.
- Generation is greedy. `max_new_tokens` sets the default output budget per
  request (1,024 by default). `max_completion_tokens` overrides it for an
  annotation run. The full prompt and reserved output must fit the configured
  `max_total_tokens` and the model context limit, where available. AAAIM
  passes the full prompt through the tokenizer's chat template. For larger
  models or prompts, reduce `chunk_size`, `ranking_chunk_size`, or the output
  budget to fit. `prefill_chunk_size` is optional and requires a Transformers
  model and runtime that support chunked prefill.
- The LLM loader reads local files with remote model code disabled. Local
  requests require no API credentials, hosted inference, or automatic model
  downloads. Direct species search uses the existing local ontology resources.
  Local mode is limited to direct species annotation. RAG and reaction modes
  are outside the local provider's scope.
- Structured requests use token masking against the requested JSON schema.
  Malformed structured output goes through the existing validation and repair
  paths. AAAIM still checks candidate grounding and applies abstention. Provider
  failures are reported through the workflow's existing error or logging paths.

The offline tests exercise the species workflow and verify loading options,
response handling, and hosted-provider routing with mocked inference. Phase
4B.4B recorded a bounded real-model check for Qwen3-4B-Instruct-2507 NF4 in
[phase_4b_4b_real_model_verification.md](phase_4b_4b_real_model_verification.md).
