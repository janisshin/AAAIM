"""Case-study-only local transport. Imports perform no CUDA or model work."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import socket
import struct
import sys
from time import perf_counter
from unittest.mock import patch

from runner import digest, file_sha


HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def manifests():
    return tuple(json.loads((HERE / name).read_text(encoding="utf-8"))
                 for name in ("qwen_checkpoint.json", "qwen_runtime.json"))


def contract_options(stage):
    checkpoint, runtime = manifests()
    return {"revision": REVISION, "checkpoint_sha256": digest(checkpoint),
            "runtime_sha256": digest(runtime), "max_semantic_repairs": 0 if stage == "reaction_selection" else 1}


def snapshot_path(repo):
    return (repo.parents[2] / "benchmark/phase3/metabolm_grounded_comparison/_hf_cache/hub"
            / "models--Qwen--Qwen3-4B-Instruct-2507/snapshots" / REVISION)


def verify_checkpoint(snapshot, manifest):
    if (manifest["model"], manifest["revision"], snapshot.name) != (MODEL, REVISION, REVISION):
        raise ValueError("Wrong checkpoint or snapshot revision")
    cache = snapshot.parents[1]
    allowed_docs = {".gitattributes", "LICENSE", "README.md"}
    if set(p.name for p in snapshot.iterdir()) - manifest["files"].keys() - allowed_docs:
        raise ValueError("Unexpected files in the Qwen snapshot")
    linked = {}
    for name, spec in manifest["files"].items():
        file = snapshot / name
        blob_id = spec.get("git_blob", spec["sha256"])
        if not file.is_file() or file.stat().st_size != spec["size"]:
            raise ValueError(f"Checkpoint size or presence mismatch: {name}")
        if file.is_symlink() and file.resolve() != (cache / "blobs" / blob_id).resolve():
            raise ValueError(f"Unexpected checkpoint blob linkage: {name}")
        if file_sha(file) != spec["sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {name}")
        if "git_blob" in spec:
            git_id = hashlib.sha1(f"blob {spec['size']}\0".encode() + file.read_bytes()).hexdigest()
            if git_id != spec["git_blob"]:
                raise ValueError(f"Checkpoint Git blob mismatch: {name}")
        linked[name] = "verified_blob_link" if file.is_symlink() else "verified_snapshot_file"
    config = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
    if hashlib.sha256(config["chat_template"].encode()).hexdigest() != manifest["chat_template_sha256"]:
        raise ValueError("Chat-template hash mismatch")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
    files = set(index["weight_map"].values())
    if files != {name for name in manifest["files"] if name.endswith(".safetensors")}:
        raise ValueError("Indexed shard set mismatch")
    actual, tensor_bytes, header_bytes = {}, 0, 0
    for name in sorted(files):
        with (snapshot / name).open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            if size > 1_000_000:
                raise ValueError("Unexpected safetensors header size")
            header = json.loads(stream.read(size))
        end = 0
        for start, stop, key, dtype in sorted((*item["data_offsets"], key, item["dtype"])
                                             for key, item in header.items() if key != "__metadata__"):
            if start != end or stop <= start or dtype != "BF16" or key in actual:
                raise ValueError("Unexpected safetensors tensor layout")
            actual[key], end = name, stop
        if end + size + 8 != manifest["files"][name]["size"]:
            raise ValueError("Safetensors offsets do not account for the whole shard")
        tensor_bytes += end
        header_bytes += size + 8
    if (actual != index["weight_map"] or len(actual) != manifest["tensor_count"]
            or tensor_bytes != manifest["stored_tensor_bytes"] or header_bytes != manifest["header_bytes"]
            or index["metadata"]["total_size"] != manifest["index_tensor_bytes"]):
        raise ValueError("Safetensors header and index layout differ from verified revision")
    return {"file_linkage": linked, "tensor_count": len(actual), "stored_tensor_bytes": tensor_bytes,
            "header_bytes": header_bytes, "index_tensor_bytes": manifest["index_tensor_bytes"]}


def decoder(runtime):
    target = HERE / "_local_deps"
    installed = list(metadata.distributions(name="llguidance", path=[str(target)]))
    expected = runtime["decoding"]
    if (len(installed) != 1 or installed[0].version != expected["version"]
            or metadata.packages_distributions().get("llguidance")):
        raise RuntimeError("The exact isolated LLGuidance distribution is required")
    dist = installed[0]
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    if direct.get("archive_info", {}).get("hashes", {}).get("sha256") != expected["wheel_sha256"]:
        raise RuntimeError("The isolated wheel does not match the pinned wheel hash")
    # Check installed executable files against the wheel's RECORD, not just its version.
    import base64
    # Pip on Windows can leave duplicate slash/backslash RECORD rows; only the
    # original wheel entries contain hashes.
    package_files = {f.as_posix().replace("\\", "/"): f.hash for f in (dist.files or ())
                     if f.as_posix().replace("\\", "/").startswith("llguidance/") and f.hash}
    actual_files = {f.relative_to(target).as_posix() for f in (target / "llguidance").rglob("*")
                    if f.is_file() and "__pycache__" not in f.parts}
    if set(package_files) != actual_files or "llguidance/_lib.pyd" not in package_files:
        raise RuntimeError("Isolated wheel RECORD lacks the decoder binary")
    for file, hash_info in package_files.items():
        if hash_info.mode != "sha256":
            raise RuntimeError(f"Unhashed decoder file: {file}")
        path = dist.locate_file(file)
        if (not path.resolve().is_relative_to(target.resolve()) or
                base64.urlsafe_b64encode(bytes.fromhex(file_sha(path))).decode().rstrip("=") != hash_info.value):
            raise RuntimeError(f"Decoder installed file changed: {file}")
    with patch.object(sys, "path", [str(target), *sys.path]):
        import llguidance
        from llguidance.hf import from_tokenizer
    if sys.modules["llguidance.hf"].__file__ is None or not Path(llguidance.__file__).resolve().is_relative_to(target):
        raise RuntimeError("Decoder was not imported from the isolated wheel")
    return llguidance, from_tokenizer


@contextmanager
def offline():
    """Block Python socket egress, and force the HF libraries into offline mode."""
    def deny(*args, **kwargs):
        raise PermissionError("Network disabled for local Qwen execution")

    with (patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                                 "TRANSFORMERS_OFFLINE": "1", "ANONYMIZED_TELEMETRY": "False"}),
          patch.object(socket.socket, "connect", deny),
          patch.object(socket.socket, "connect_ex", deny),
          patch.object(socket, "getaddrinfo", deny)):
        yield


class Journal:
    """Exclusive append-only raw local record (survives a failed formal run)."""
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8"):
            pass
        self.path = path

    def __call__(self, event, **data):
        with self.path.open("a", encoding="utf-8", newline="\n") as out:
            out.write(json.dumps({"event": event, **data}, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())


class OperationalFailure(RuntimeError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def validate_json(text, schema):
    from jsonschema import Draft202012Validator

    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("Duplicate JSON object key")
            obj[key] = value
        return obj

    def reject_constant(value):
        raise ValueError(f"Non-JSON numeric constant: {value}")

    value = json.loads(text, object_pairs_hook=unique, parse_constant=reject_constant)
    error = next(Draft202012Validator(schema).iter_errors(value), None)
    if error is not None:
        raise ValueError(f"JSON Schema {error.validator} violation at {list(error.absolute_path)}")
    return value


def species_messages(prompt, developer_prompt, entity_type, system_prompt):
    return [{"role": "system", "content": system_prompt(entity_type) if developer_prompt is None else developer_prompt},
            {"role": "user", "content": prompt}]


def reaction_request(body):
    output = body["text"]["format"]
    if (body["model"] != MODEL or body["tools"] != [] or body["store"] is not False
            or output["type"] != "json_schema" or output["strict"] is not True):
        raise ValueError("Unexpected grounded request contract")
    return ([{"role": "system", "content": body["instructions"]}, {"role": "user", "content": body["input"]}],
            output["schema"], body["max_output_tokens"])


def reaction_envelope(record):
    terminal = record["stop"]
    status = ("completed" if terminal == "eos" else "incomplete" if terminal == "length" else "failed")
    # Enforce independent JSON Schema validation even in cases where the existing Pydantic
    # validator might parse non-JSON extensions or accept duplicate object keys.
    invalid = terminal == "eos" and record["schema_status"] != "valid"
    return {"local": True, "local_stop": terminal, "model": MODEL, "status": status, "usage": record["usage"],
            "incomplete_details": "local output token limit" if status == "incomplete" else None,
            "error": terminal if status == "failed" else None,
            "output": [{"type": "message", "status": status, "content": [
                {"type": "output_text", "text": "invalid JSON schema output" if invalid else record["raw"] or ""}]}]}


def generation_stop(tokens, eos, complete):
    if tokens and tokens[-1] in eos:
        if not complete:
            raise RuntimeError("EOS was not preceded by a complete schema document")
        return "eos"
    return "length"


class QwenSession:
    """One lazy verified model, shared by every generative call in a stage."""
    def __init__(self, repo, config, journal, stage):
        self.config, self.journal = config, journal
        self.checkpoint, self.runtime = manifests()
        self.serving = self.runtime["inference"]
        self.path, self.model = snapshot_path(repo), None
        self.attempts = []
        if config["model"] != MODEL or config["local_qwen"] != contract_options(stage):
            raise PermissionError("Local runtime/checkpoint differ from the approved configuration")

    def prepare(self):
        if sys.platform != self.runtime["platform"] or platform.python_version() != self.runtime["python"]:
            raise RuntimeError("Wrong Python platform or version")
        for name, version in self.runtime["packages"].items():
            if metadata.version(name) != version:
                raise RuntimeError(f"Unapproved package version: {name}")
        proof = verify_checkpoint(self.path, self.checkpoint)
        from transformers import AutoTokenizer

        self.ll, wrap = decoder(self.runtime)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True, trust_remote_code=False)
        self.vocab = json.loads((self.path / "config.json").read_text(encoding="utf-8"))["vocab_size"]
        self.eos = self.serving["eos_token_ids"]
        self.ll_tokenizer = wrap(self.tokenizer, n_vocab=self.vocab, eos_token=self.eos)
        self.journal("preflight", checkpoint=proof, runtime=self.runtime, contract=self.config)

    def encode(self, messages, output_limit):
        if ([m["role"] for m in messages] != ["system", "user"]
                or not all(isinstance(m["content"], str) for m in messages)):
            raise ValueError("Expected the existing text system/user message pair")
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(rendered, add_special_tokens=False, truncation=False, return_tensors="pt")
        count = enc.input_ids.shape[-1]
        if count + output_limit > self.serving["max_total_tokens"]:
            raise OperationalFailure("context_overflow", f"Full input {count} + output {output_limit} exceed approved context")
        return rendered, enc, count

    def matcher(self, schema):
        from jsonschema import Draft202012Validator

        Draft202012Validator.check_schema(schema)
        grammar = self.ll.LLMatcher.grammar_from_json_schema(schema)
        matcher = self.ll.LLMatcher(self.ll_tokenizer, grammar, log_level=0)
        if matcher.is_error() or matcher.get_grammar_warnings():
            raise RuntimeError("Decoder rejected or warned about an exact schema")
        return matcher

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig

        if (not torch.cuda.is_available() or torch.cuda.device_count() != 1
                or torch.cuda.get_device_name(0) != self.serving["gpu"] or not torch.cuda.is_bf16_supported()
                or not hasattr(GenerationConfig(), "prefill_chunk_size")):
            raise RuntimeError("Approved CUDA GPU, BF16 or chunked prefill unavailable")
        before = self.memory(torch)
        if before["free"] < self.serving["minimum_free_before_load_mib"]:
            raise OperationalFailure("insufficient_gpu_headroom", f"Not enough free GPU memory: {before['free']:.0f} MiB")
        self.journal("load_start", memory=before)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        import bitsandbytes as bnb

        layers = [m for m in self.model.modules() if isinstance(m, bnb.nn.Linear4bit)]
        if (self.model.config._attn_implementation != "sdpa" or not self.model.is_loaded_in_4bit
                or self.model.config.dtype != torch.bfloat16 or
                any(p.device != torch.device("cuda:0") for p in self.model.parameters()) or
                any(b.device != torch.device("cuda:0") for b in self.model.buffers()) or
                hasattr(self.model, "peft_config") or
                not layers or not all(m.compute_dtype == torch.bfloat16
                        and m.weight.quant_state.quant_type == "nf4" and m.weight.quant_state.nested
                        for m in layers)):
            raise RuntimeError("Loaded model does not match approved quantization, dtype, device or attention")
        torch.cuda.synchronize()
        self.journal("load_complete", seconds=perf_counter() - start, memory=self.memory(torch))

    @staticmethod
    def memory(torch):
        free, total = torch.cuda.mem_get_info()
        mib = 1024**2
        return {key: value / mib for key, value in {
            "free": free, "total": total, "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(), "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved()}.items()}

    def generate(self, messages, schema, output_limit, *, logical_stage):
        import torch

        attempt = len(self.attempts) + 1
        record = {"attempt": attempt, "logical_stage": logical_stage, "model": MODEL, "revision": REVISION,
                  "messages_sha256": digest(messages), "schema_sha256": digest(schema),
                  "schema_status": "not_validated", "raw": None, "usage": {}, "stop": "runtime_failure"}
        self.attempts.append(record)
        self.journal("attempt_start", **record)
        start = perf_counter()
        observed_tokens = []
        try:
            rendered, enc, count = self.encode(messages, output_limit)
            record.update(rendered_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                          usage={"input_tokens": count, "output_tokens": 0})
            match = self.matcher(schema)
            self.load()
            enc = enc.to(self.serving["device"])
            torch.cuda.reset_peak_memory_stats()
            record["memory_before"] = self.memory(torch)
            shifts = torch.arange(8, device=self.serving["device"], dtype=torch.uint8)
            ticks = {}

            def mask_next(input_ids, scores):
                position = input_ids.shape[-1] - count
                if position == 0:
                    torch.cuda.synchronize()
                    ticks["first_token"] = perf_counter()
                elif position != len(observed_tokens) + 1:
                    raise RuntimeError("Unexpected speculative or batched decoding")
                else:
                    token = int(input_ids[0, -1].item())
                    observed_tokens.append(token)
                    if not match.consume_token(token):
                        raise RuntimeError("Decoder accepted a token outside the permitted grammar")
                packed = bytearray(match.compute_bitmask())
                if match.is_error() or not any(packed) or scores.shape != (1, self.vocab):
                    raise RuntimeError("No compatible constrained decoding mask")
                keep = (torch.frombuffer(packed, dtype=torch.uint8).to(scores.device)[:, None] >> shifts) & 1
                return scores.masked_fill(keep.reshape(1, -1)[:, :self.vocab] == 0, float("-inf"))

            def verify_kv(module, args, outputs):
                layers = outputs.past_key_values.layers
                if (len(layers) != self.model.config.num_hidden_layers or any(
                        tensor.dtype != torch.bfloat16 or tensor.device != torch.device("cuda:0")
                        for layer in layers for tensor in (layer.keys, layer.values))):
                    raise RuntimeError("Cache is not entirely BF16 on the approved GPU")
                hook.remove()

            with torch.inference_mode():
                hook = self.model.register_forward_hook(verify_kv)
                try:
                    generation_start = perf_counter()
                    output = self.model.generate(
                        **enc, do_sample=False, use_cache=True, cache_implementation="dynamic",
                        max_new_tokens=output_limit, prefill_chunk_size=self.serving["prefill_chunk_size"],
                        eos_token_id=self.eos, pad_token_id=self.serving["pad_token_id"],
                        logits_processor=[mask_next], temperature=None, top_k=None, top_p=None)
                    torch.cuda.synchronize()
                    end = perf_counter()
                finally:
                    hook.remove()
            ids = output[0, count:].tolist()
            if ids[:-1] != observed_tokens:
                raise RuntimeError("Decoder continuation audit does not match generated tokens")
            raw = self.tokenizer.decode(ids[:-1] if ids and ids[-1] in self.eos else ids,
                                        skip_special_tokens=False, clean_up_tokenization_spaces=False)
            record.update(raw=raw, usage={"input_tokens": count, "output_tokens": len(ids)},
                          prefill_seconds=ticks["first_token"] - generation_start,
                          decode_seconds=end - ticks["first_token"],
                          generation_seconds=end - generation_start, memory_after=self.memory(torch))
            record["stop"] = generation_stop(ids, self.eos, match.is_accepting())
            if record["stop"] == "eos":
                try:
                    validate_json(raw, schema)
                    record["schema_status"] = "valid"
                except ValueError as exc:
                    record.update(schema_status="invalid", error=str(exc))
        except torch.cuda.OutOfMemoryError as exc:
            record.update(stop="out_of_memory", error=str(exc), memory_after=self.memory(torch))
        except OperationalFailure as exc:
            record.update(stop=exc.status, error=str(exc))
        except Exception as exc:
            record.update(stop="runtime_failure", error=f"{type(exc).__name__}: {exc}")
        finally:
            if record["raw"] is None and observed_tokens:
                record["raw"] = self.tokenizer.decode(observed_tokens, skip_special_tokens=False,
                                                      clean_up_tokenization_spaces=False)
                record["usage"]["output_tokens"] = len(observed_tokens)
            record["seconds"] = perf_counter() - start
            self.journal("attempt_complete", **record)
        return record

    def species(self, *, as_message, system_prompt, logical_stage, prompt, developer_prompt=None,
                model, entity_type="chemical", max_completion_tokens, response_format, usage_callback=None,
                max_retries=0):
        if model != MODEL or max_retries != 0 or response_format["type"] != "json_schema":
            raise PermissionError("Unapproved species transport configuration")
        spec = response_format["json_schema"]
        if spec["strict"] is not True:
            raise ValueError("Require the original strict schema")
        messages = species_messages(prompt, developer_prompt, entity_type, system_prompt)
        record = self.generate(messages, spec["schema"], max_completion_tokens, logical_stage=logical_stage)
        if usage_callback:
            usage_callback({"model": MODEL, "local": True, **record["usage"]})
        if record["stop"] not in {"eos", "length"}:
            raise OperationalFailure(record["stop"], record.get("error", record["stop"]))
        # Empty transport content reaches the existing parse-error/repair path; the
        # untouched raw continuation and exact failure remain in the private journal.
        text = record["raw"] if record["schema_status"] == "valid" else ""
        return {"role": "assistant", "content": text} if as_message else text

    def reaction(self, body):
        messages, schema, limit = reaction_request(body)
        return reaction_envelope(self.generate(messages, schema, limit, logical_stage="reaction_selection"))


def normalization_summary(artifact, path):
    fields = ("id", "source_name", "entity_type", "names", "components", "normalization_status",
              "reason", "repair_status")
    entities = artifact["payload"]["entities"]
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for key in artifact["payload"]["population"]:
            row = entities[key]
            writer.writerow({**row, "id": key, "names": json.dumps(row["names"], ensure_ascii=False),
                             "components": json.dumps(row["components"], ensure_ascii=False)})
