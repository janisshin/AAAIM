"""Offline provider and public species workflow coverage with fake inference."""

import json
import socket
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from core import llm_interface, local_llm
from core.annotation_workflow import annotate_model, rank_species_annotations_with_llm
from core.local_llm import LocalInferenceError, LocalLLM


MODEL_FILE = Path(__file__).parent / "test_models" / "BIOMD0000000190.xml"
MESSAGES = [{"role": "user", "content": "Test"}]


@pytest.fixture
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Local inference attempted network access or hosted dispatch")

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(socket.socket, "connect", unexpected)
    monkeypatch.setattr(socket.socket, "connect_ex", unexpected)
    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(llm_interface, "OpenAI", unexpected)
    monkeypatch.setattr(llm_interface.requests, "post", unexpected)


class FakeInputs(dict):
    def __init__(self):
        self.input_ids = np.array([[1, 2, 3]])
        super().__init__(input_ids=self.input_ids)
        self.to = Mock(return_value=self)


@pytest.fixture
def runtime(tmp_path, monkeypatch, offline):
    path = tmp_path / "checkpoint"
    path.mkdir()
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "model.safetensors").touch()
    tokenizer = Mock(return_value=FakeInputs())
    tokenizer.apply_chat_template.return_value = "rendered"
    tokenizer.decode.return_value = 'SAM: "S-adenosyl-L-methionine"'
    model = Mock()
    model.to.return_value = model.eval.return_value = model
    model.config.get_text_config.return_value = SimpleNamespace(max_position_embeddings=8192, vocab_size=8)
    model.generation_config.eos_token_id = [6, 7]
    model.generate.return_value = np.array([[1, 2, 3, 4, 5]])
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=model)),
        BitsAndBytesConfig=Mock(),
    )
    torch = SimpleNamespace(
        float32="float32", bfloat16="bfloat16", inference_mode=nullcontext,
        cuda=SimpleNamespace(is_available=Mock(return_value=True), device_count=lambda: 1,
                             device=Mock(return_value=nullcontext()),
                             is_bf16_supported=Mock(return_value=True)),
    )
    modules = {"torch": torch, "transformers": transformers,
               "accelerate": object(), "bitsandbytes": object()}

    def import_mock(name):
        if name not in modules:
            raise ModuleNotFoundError(name)
        return modules[name]

    imports = Mock(side_effect=import_mock)
    monkeypatch.setattr(local_llm, "import_module", imports)
    return SimpleNamespace(path=path, model=model, tokenizer=tokenizer, torch=torch,
                           transformers=transformers, modules=modules, imports=imports)


def annotate(tmp_path, provider, **kwargs):
    return annotate_model(
        str(MODEL_FILE), llm_model=provider, species_ids=["SAM"], context=False,
        save_to=str(tmp_path / "annotation"), n_return=1, **kwargs,
    )


def test_public_species_workflow_reuses_local_model(runtime, tmp_path):
    provider = LocalLLM(runtime.path, max_new_tokens=32)
    runtime.imports.assert_not_called()
    runtime.tokenizer.decode.side_effect = [runtime.tokenizer.decode.return_value, "SAM: CHEBI:15414"] * 2
    for limit in (None, 16):
        result = annotate(tmp_path, provider, max_completion_tokens=limit)
        rows, metrics = result
        assert rows.loc[rows["id"] == "SAM", "annotation"].tolist() == ["CHEBI:15414"]
        assert metrics["llm_usage"]["requests"] == 2
        assert metrics["llm_usage"]["input_tokens"] == 6
        assert metrics["llm_usage"]["output_tokens"] == 4
        assert metrics["llm_usage"]["models"] == ["local/checkpoint"]
        assert runtime.model.generate.call_args.kwargs["max_new_tokens"] == (limit or 32)
    runtime.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
        str(runtime.path), local_files_only=True, trust_remote_code=False,
    )
    runtime.transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
        str(runtime.path), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype="float32", attn_implementation="sdpa",
    )
    runtime.model.to.assert_called_once_with("cpu")
    runtime.tokenizer.decode.assert_called_with([4, 5], skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)


def test_historical_nf4_parameters(runtime):
    provider = LocalLLM(runtime.path, device="cuda:0", quantization="nf4",
                        max_total_tokens=8192, prefill_chunk_size=512)
    answer = llm_interface.query_llm_message_with_history(MESSAGES, model=provider)
    assert answer == {"role": "assistant", "content": runtime.tokenizer.decode.return_value}
    runtime.tokenizer.apply_chat_template.assert_called_once_with(
        MESSAGES, tokenize=False, add_generation_prompt=True,
    )
    runtime.transformers.BitsAndBytesConfig.assert_called_once_with(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype="bfloat16",
    )
    options = runtime.transformers.AutoModelForCausalLM.from_pretrained.call_args.kwargs
    assert options["device_map"] == {"": "cuda:0"}
    assert options["dtype"] == "bfloat16"
    assert options["local_files_only"] is True
    runtime.model.to.assert_not_called()
    generation = runtime.model.generate.call_args.kwargs
    assert generation["cache_implementation"] == "dynamic"
    assert generation["prefill_chunk_size"] == 512
    assert generation["do_sample"] is False


@pytest.fixture
def structured_runtime(runtime):
    matcher = Mock()
    matcher.is_error.return_value = False
    matcher.get_grammar_warnings.return_value = []
    matcher_class = Mock(return_value=matcher)
    validator_class = Mock()
    validator_class.return_value.is_valid.return_value = True
    runtime.modules.update({
        "llguidance": SimpleNamespace(LLMatcher=matcher_class),
        "llguidance.hf": SimpleNamespace(from_tokenizer=Mock()),
        "jsonschema": SimpleNamespace(Draft202012Validator=validator_class),
    })
    return matcher_class, validator_class


def test_structured_species_repair_and_candidate_grounding(runtime, structured_runtime, tmp_path):
    matcher_class, validator_class = structured_runtime
    normalization = json.dumps({"entities": [{"id": "SAM", "entity_type": "chemical",
                                              "names": ["S-adenosyl-L-methionine"], "components": []}],
                                "reason": ""})
    runtime.tokenizer.decode.side_effect = [
        "malformed JSON", normalization,
        '{"units": [{"id": "SAM", "selected_ids": ["CHEBI:9999999"]}]}',
        '{"units": [{"id": "SAM", "selected_ids": ["CHEBI:15414"]}]}',
    ]
    rows, metrics = annotate(tmp_path, LocalLLM(runtime.path), validation=True, force_ranking=True)
    assert rows.loc[rows["id"] == "SAM", "annotation"].tolist() == ["CHEBI:15414"]
    assert metrics["llm_usage"]["requests"] == 4
    assert matcher_class.call_count == 4
    assert validator_class.call_count == 4
    runtime.modules["llguidance.hf"].from_tokenizer.assert_called_once_with(
        runtime.tokenizer, n_vocab=8, eos_token=[6, 7],
    )
    assert callable(runtime.model.generate.call_args.kwargs["logits_processor"][0])
    messages = runtime.tokenizer.apply_chat_template.call_args_list
    assert "prior structured response failed" in messages[1].args[0][-1]["content"]
    assert "9999999" in messages[3].args[0][-1]["content"]


def test_structured_ranking_abstention(runtime, structured_runtime):
    runtime.tokenizer.decode.return_value = '{"units": [{"id": "SAM", "selected_ids": []}]}'
    candidates = pd.DataFrame([{"id": "SAM", "display_name": "SAM", "annotation": "CHEBI:15414",
                                "annotation_label": "S-adenosyl-L-methionine"}])
    rows = rank_species_annotations_with_llm(
        str(MODEL_FILE), candidates, llm_model=LocalLLM(runtime.path), validation=True, force_ranking=True,
    )
    assert rows.empty


def test_structured_decoder_masks_scores_and_consumes_continuation(runtime, structured_runtime):
    matcher_class, _ = structured_runtime
    matcher = matcher_class.return_value
    matcher.compute_bitmask.return_value = bytes([0b00010000])
    runtime.torch.uint8 = np.uint8
    runtime.torch.frombuffer = lambda *args, **kwargs: SimpleNamespace(
        to=lambda device: np.frombuffer(*args, **kwargs)
    )
    runtime.torch.arange = lambda count, device, dtype: np.arange(count, dtype=dtype)
    runtime.tokenizer.decode.return_value = "{}"

    def generate(input_ids, logits_processor, **kwargs):
        mask_next, = logits_processor
        scores = Mock(shape=(1, 8), device="cpu")
        mask_next(input_ids, scores)
        mask, value = scores.masked_fill.call_args.args
        assert mask.tolist() == [True, True, True, True, False, True, True, True]
        assert value == float("-inf")
        matcher.consume_token.assert_not_called()
        output = np.array([[1, 2, 3, 4]])
        mask_next(output, scores)
        matcher.consume_token.assert_called_once_with(4)
        return output

    runtime.model.generate.side_effect = generate
    response = llm_interface.query_llm_message_with_history(
        MESSAGES, model=LocalLLM(runtime.path),
        response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
    )
    assert response["content"] == "{}"


def test_missing_local_model(tmp_path, offline):
    with pytest.raises(LocalInferenceError, match="config.json and safetensors"):
        llm_interface.query_llm_message_with_history(MESSAGES, model=LocalLLM(tmp_path / "missing"))


def test_incomplete_checkpoint_reports_the_loader_error(runtime):
    runtime.transformers.AutoModelForCausalLM.from_pretrained.side_effect = OSError("missing shard")
    with pytest.raises(LocalInferenceError, match="Could not load local model .*missing shard"):
        llm_interface.query_llm_message_with_history(MESSAGES, model=LocalLLM(runtime.path))


@pytest.mark.parametrize("missing", ["torch", "transformers", "accelerate", "bitsandbytes"])
def test_missing_optional_dependency(runtime, missing):
    del runtime.modules[missing]
    provider = LocalLLM(runtime.path, device="cuda", quantization="nf4")
    with pytest.raises(LocalInferenceError, match=f"installation of {missing}"):
        llm_interface.query_llm_message_with_history(MESSAGES, model=provider)


def test_missing_structured_dependency(runtime):
    with pytest.raises(LocalInferenceError, match="installation of llguidance"):
        llm_interface.query_llm_message_with_history(
            MESSAGES, model=LocalLLM(runtime.path),
            response_format={"type": "json_schema", "json_schema": {"schema": {}}},
        )


def test_unavailable_device(runtime):
    runtime.torch.cuda.is_available.return_value = False
    with pytest.raises(LocalInferenceError, match="CUDA device cuda:0 is unavailable"):
        llm_interface.query_llm_message_with_history(MESSAGES, model=LocalLLM(runtime.path, device="cuda"))
    runtime.transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()


def test_context_limit_rejects_instead_of_truncating(runtime):
    provider = LocalLLM(runtime.path, max_total_tokens=4, max_new_tokens=2)
    with pytest.raises(LocalInferenceError, match="context limit 4 tokens exceeded"):
        llm_interface.query_llm_message_with_history(MESSAGES, model=provider)
    runtime.model.generate.assert_not_called()


def test_generation_failure_uses_existing_workflow_error(runtime, tmp_path):
    runtime.model.generate.side_effect = RuntimeError("simulated generation failure")
    rows, metrics = annotate(tmp_path, LocalLLM(runtime.path))
    assert rows.empty
    assert "Local inference failed" in metrics["error"]
    assert "simulated generation failure" in metrics["error"]


@pytest.mark.parametrize("options", [{"method": "rag"}, {"annotate": "reactions"}, {"annotate": "both"}])
def test_unsupported_annotation_modes_fail_before_dispatch(runtime, tmp_path, options):
    with pytest.raises(ValueError, match="species-only annotation with method='direct'"):
        annotate(tmp_path, LocalLLM(runtime.path), **options)
    runtime.imports.assert_not_called()


def test_hosted_dispatch_remains_independent(monkeypatch):
    def unexpected_import(name):
        pytest.fail(f"Hosted dispatch imported {name} through the local provider")

    monkeypatch.setattr(local_llm, "import_module", unexpected_import)
    openai = Mock()
    openai.return_value.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OpenAI answer"))],
    )
    monkeypatch.setattr(llm_interface, "OpenAI", openai)
    assert llm_interface.query_llm_message_with_history(MESSAGES)["content"] == "OpenAI answer"
    assert openai.return_value.chat.completions.create.call_args.kwargs["model"] == "gpt-4o-mini"

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    post = Mock()
    post.return_value.status_code = 200
    post.return_value.json.return_value = {
        "choices": [{"message": {"content": "OpenRouter answer", "reasoning_details": [{"id": "r1"}]}}],
    }
    monkeypatch.setattr(llm_interface.requests, "post", post)
    answer = llm_interface.query_llm_message_with_history(MESSAGES, model="openrouter/example")
    assert answer == {"role": "assistant", "content": "OpenRouter answer", "reasoning_details": [{"id": "r1"}]}
    assert post.call_args.kwargs["json"]["messages"] == MESSAGES
    openai.assert_called_once()
