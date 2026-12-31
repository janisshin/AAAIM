"""Optional in-process Transformers chat inference for species annotation."""

import json
import re
from importlib import import_module
from pathlib import Path
from threading import Lock


class LocalInferenceError(RuntimeError):
    """A local model could not be loaded or could not complete inference."""


def _require(package):
    try:
        return import_module(package)
    except (ImportError, OSError) as exc:
        raise LocalInferenceError(
            f"Local inference requires a working installation of {package}: {exc}"
        ) from exc


class LocalLLM:
    """A lazy local chat session. Pass the instance as ``llm_model`` to AAAIM."""

    def __init__(self, model_path: str | Path, *, device: str = "cpu",
                 quantization: str | None = None, max_new_tokens: int = 1024,
                 max_total_tokens: int | None = None, prefill_chunk_size: int | None = None):
        if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device):
            raise ValueError("Local device must be 'cpu', 'cuda', or 'cuda:N'")
        if quantization not in (None, "nf4"):
            raise ValueError("Local quantization must be None or 'nf4'")
        if quantization == "nf4" and device == "cpu":
            raise ValueError("Local NF4 inference requires a CUDA device with BF16 support")
        _check_token_limit(max_new_tokens, "max_new_tokens")
        if max_total_tokens is not None:
            _check_token_limit(max_total_tokens, "max_total_tokens")
        if prefill_chunk_size is not None:
            _check_token_limit(prefill_chunk_size, "prefill_chunk_size")
        self._path = Path(model_path).expanduser().resolve()
        self._device = "cuda:0" if device == "cuda" else device
        self._quantization = quantization
        self._max_new_tokens = max_new_tokens
        self._max_total_tokens = max_total_tokens
        self._prefill_chunk_size = prefill_chunk_size
        self._model = None
        self._schema_tokenizer = None
        self._lock = Lock()

    def __str__(self):
        return f"local/{self._path.name}"

    def _load(self):
        config_path = self._path / "config.json"
        if not config_path.is_file() or not any(self._path.glob("*.safetensors")):
            raise LocalInferenceError(
                f"Local model directory {self._path} must contain config.json and safetensors weights"
            )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("quantization_config") or (self._path / "adapter_config.json").exists():
            raise LocalInferenceError("Local inference requires a full, unquantized checkpoint")

        torch = _require("torch")
        options = {"local_files_only": True, "trust_remote_code": False}
        model_options = {"use_safetensors": True, "dtype": torch.float32,
                         "attn_implementation": "sdpa"}
        if self._device.startswith("cuda:"):
            index = int(self._device.split(":")[1])
            if not torch.cuda.is_available() or index >= torch.cuda.device_count():
                raise LocalInferenceError(f"CUDA device {self._device} is unavailable to PyTorch")
            model_options["dtype"] = "auto"
        transformers = _require("transformers")
        if self._quantization == "nf4":
            with torch.cuda.device(self._device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise LocalInferenceError(f"Local NF4 requires BF16 support on {self._device}")
            _require("accelerate")
            _require("bitsandbytes")
            model_options.update(
                device_map={"": self._device}, dtype=torch.bfloat16,
                quantization_config=transformers.BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                ),
            )

        tokenizer = transformers.AutoTokenizer.from_pretrained(str(self._path), **options)
        if not tokenizer.chat_template:
            raise LocalInferenceError(f"Local tokenizer at {self._path} needs a chat template")
        model = transformers.AutoModelForCausalLM.from_pretrained(
            str(self._path), **options, **model_options
        )
        if self._quantization is None:
            model = model.to(self._device)
        self._torch, self._tokenizer, self._model = torch, tokenizer, model.eval()

    def _schema_decoder(self, schema):
        llguidance = _require("llguidance")
        validator = _require("jsonschema").Draft202012Validator(schema)
        if self._schema_tokenizer is None:
            eos = self._model.generation_config.eos_token_id
            if eos is None:
                eos = self._tokenizer.eos_token_id
            self._schema_tokenizer = _require("llguidance.hf").from_tokenizer(
                self._tokenizer, n_vocab=self._model.config.get_text_config().vocab_size,
                eos_token=eos,
            )
        matcher = llguidance.LLMatcher(
            self._schema_tokenizer, llguidance.LLMatcher.grammar_from_json_schema(schema),
        )
        if matcher.is_error() or matcher.get_grammar_warnings():
            raise LocalInferenceError("Local structured decoder rejected the requested JSON schema")
        return matcher, validator

    def _generate(self, messages, limit, response_format):
        rendered = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self._tokenizer(rendered, add_special_tokens=False, truncation=False, return_tensors="pt")
        prompt_tokens = inputs.input_ids.shape[-1]
        context_limit = getattr(self._model.config.get_text_config(), "max_position_embeddings", None)
        if self._max_total_tokens is not None:
            context_limit = min(context_limit or self._max_total_tokens, self._max_total_tokens)
        if context_limit and prompt_tokens + limit > context_limit:
            raise LocalInferenceError(
                f"Local context limit {context_limit} tokens exceeded by {prompt_tokens} input "
                f"and {limit} reserved output tokens. Reduce the request size or output limit."
            )
        inputs = inputs.to(self._device)
        options = dict(max_new_tokens=limit, do_sample=False, num_beams=1, use_cache=True,
                       cache_implementation="dynamic", return_dict_in_generate=False,
                       temperature=None, top_k=None, top_p=None)
        if self._prefill_chunk_size is not None:
            options["prefill_chunk_size"] = self._prefill_chunk_size

        validator = None
        if response_format and response_format["type"] != "text":
            if response_format["type"] != "json_schema":
                raise LocalInferenceError("Local inference supports text and json_schema response formats")
            matcher, validator = self._schema_decoder(response_format["json_schema"]["schema"])

            def mask_next(input_ids, scores):
                # Each greedy generation step contributes one continuation token to the matcher.
                if input_ids.shape[-1] > prompt_tokens and not matcher.consume_token(int(input_ids[0, -1])):
                    raise LocalInferenceError("Local decoder generated a token outside the requested schema")
                packed = bytearray(matcher.compute_bitmask())
                if matcher.is_error() or not any(packed):
                    raise LocalInferenceError("Local structured decoder could not produce a token mask")
                bits = self._torch.frombuffer(packed, dtype=self._torch.uint8).to(scores.device)
                shifts = self._torch.arange(8, device=scores.device, dtype=self._torch.uint8)
                keep = ((bits[:, None] >> shifts) & 1).flatten()[:scores.shape[-1]]
                return scores.masked_fill(keep == 0, float("-inf"))

            options["logits_processor"] = [mask_next]

        with self._torch.inference_mode():
            output = self._model.generate(**inputs, **options)
        continuation = output[0, prompt_tokens:].tolist()
        text = self._tokenizer.decode(
            continuation, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        if validator is not None:
            try:
                if not validator.is_valid(json.loads(text)):
                    text = ""
            except json.JSONDecodeError:
                text = ""
        return text, prompt_tokens, len(continuation)

    def complete(self, messages, *, max_completion_tokens=None, response_format=None, usage_callback=None):
        """Generate an assistant message using AAAIM's chat transport contract."""
        limit = self._max_new_tokens if max_completion_tokens is None else max_completion_tokens
        _check_token_limit(limit, "max_completion_tokens")
        with self._lock:
            if self._model is None:
                try:
                    self._load()
                except LocalInferenceError:
                    raise
                except Exception as exc:
                    raise LocalInferenceError(f"Could not load local model {self._path} on {self._device}: {exc}") from exc
            try:
                text, prompt_tokens, output_tokens = self._generate(messages, limit, response_format)
            except LocalInferenceError:
                raise
            except Exception as exc:
                raise LocalInferenceError(f"Local inference failed for {self} on {self._device}: {exc}") from exc
        if usage_callback is not None:
            usage_callback({"model": str(self), "input_tokens": prompt_tokens,
                            "output_tokens": output_tokens, "total_tokens": prompt_tokens + output_tokens})
        return {"role": "assistant", "content": text}


def _check_token_limit(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"Local {name} must be a positive integer")
