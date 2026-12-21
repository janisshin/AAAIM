"""Prepare Phase 3E.3a/b plans and run only a bounded local smoke test."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")

from evaluate import response_status
from ledger import load_plan
from prepare import dump_jsonl, grounded, read, require, retrieval, save, write_csv

BASE = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER = "MetaboLLM/MetaboLLM-Qwen3-4B"
ADAPTER_REV = "13deefb4762ac259b35bd61a5701c7abd50b02b0"
ADAPTER_WEIGHTS_SHA256 = "76cb687e8b02c8d5efbe87f2468218e775d7fc8215b459c78b31237173bdc70e"
CACHE = Path("benchmark/phase3/metabolm_grounded_comparison/_hf_cache/hub")
COOK = Path("benchmark/integration_worktrees/cook_antotate/benchmark/cook_antotate/staged")
SETTINGS = {"qwen": {"max_new_tokens": 2048, "pad_token_id": 151643, "eos_token_id": [151645, 151643]},
            "metabollm": {"max_new_tokens": 512}}
CONTEXT = 8192
COMMON = {"do_sample": False, "prefill_chunk_size": 512, "use_cache": True, "num_beams": 1}


def snapshot(primary, model, revision):
    return primary / CACHE / ("models--" + model.replace("/", "--")) / "snapshots" / revision


def verify(primary):
    base = snapshot(primary, BASE, BASE_REV)
    adapter = snapshot(primary, ADAPTER, ADAPTER_REV)
    pinned = read(primary / COOK / "qwen_checkpoint.json")
    assert (pinned["model"], pinned["revision"]) == (BASE, BASE_REV)
    for name, info in pinned["files"].items():
        path = base / name
        assert path.stat().st_size == info["size"]
        require(path, info["sha256"])
    history = primary / "benchmark/phase3/metabolm_grounded_comparison/generation_settings_delta.json"
    historical = read(history)["metabolm"]
    assert (historical["base"], historical["base_revision"], historical["model"], historical["adapter_revision"]) == (
        BASE, BASE_REV, ADAPTER, ADAPTER_REV)
    assert historical["generation"] == {"do_sample": False, "max_new_tokens": 512, "prefill_chunk_size": 512,
                                         "temperature": None, "top_p": None}
    config = read(adapter / "adapter_config.json")
    assert config["base_model_name_or_path"] == BASE and config["peft_type"] == "LORA"
    files = ("adapter_config.json", "adapter_model.safetensors", "chat_template.jinja",
             "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    adapter_hashes = {name: retrieval.sha256(adapter / name) for name in files}
    if adapter_hashes["adapter_model.safetensors"] != ADAPTER_WEIGHTS_SHA256:
        raise ValueError("Cached MetaboLLM weights differ from the locally frozen comparator")
    return base, adapter, {"base": BASE, "base_revision": BASE_REV, "base_files": pinned["files"],
        "expected_base_chat_template_sha256": pinned["chat_template_sha256"],
        "adapter": ADAPTER, "adapter_revision": ADAPTER_REV, "adapter_files_observed_sha256": adapter_hashes,
        "adapter_lora_rank": config["r"], "adapter_lora_alpha": config["lora_alpha"],
        "historical_metabollm_config_sha256": retrieval.sha256(history)}


def messages(body):
    schema = json.dumps(grounded.GroundedAnnotation.model_json_schema(), sort_keys=True, ensure_ascii=False)
    return [{"role": "system", "content": body["instructions"] +
             "\nReturn only one JSON object matching this schema:\n" + schema},
            {"role": "user", "content": body["input"]}]


def encode(tokenizer, body):
    rendered = tokenizer.apply_chat_template(messages(body), tokenize=False, add_generation_prompt=True)
    tokens = tokenizer(rendered, add_special_tokens=False, truncation=False, return_tensors="pt")
    return rendered, tokens


def local_classify(text, evidence, at_limit):
    if at_limit:
        return ("incomplete", None, ["generation budget exhausted"])
    envelope = {"status": "completed", "model": "gpt-6.1-terra", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": text}]}]}
    # The envelope is only the production validator input. Raw provenance separately names the local model.
    return response_status(envelope, evidence)


def freeze_model(model_key, tokenizer, plan, architecture, out):
    rendered_by_payload = {}
    records = []
    limit = SETTINGS[model_key]["max_new_tokens"]
    for row in plan:
        digest = row["payload_sha256"]
        if digest not in rendered_by_payload:
            prompt, tokens = encode(tokenizer, row["body"])
            rendered_by_payload[digest] = (hashlib.sha256(prompt.encode()).hexdigest(), tokens["input_ids"].shape[-1])
        chat_sha, length = rendered_by_payload[digest]
        assert messages(row["body"])[1]["content"] == row["body"]["input"]
        execution_id = grounded.digest({"scope": "phase3e3-local-v1", "model_key": model_key,
            "source_unit": row["execution_id"], "chat_sha256": chat_sha, "generation": SETTINGS[model_key] | COMMON})
        records.append({"execution_id": execution_id, "source_unit": row["execution_id"],
            "reaction_id": row["reaction_id"], "arm": row["arm"], "repeat": row["repeat"],
            "sequence": row["sequence"], "candidate_sha256": row["candidate_sha256"],
            "payload_sha256": digest, "chat_sha256": chat_sha, "prompt_tokens": length, "output_budget": limit,
            "fits": length + limit <= min(architecture, CONTEXT)})
    assert len(records) == len({r["execution_id"] for r in records}) == 330
    path = out / f"{model_key}_plan.jsonl.gz"
    dump_jsonl(path, records)
    write_csv(out / f"{model_key}_token_lengths.csv", records)
    return records, retrieval.sha256(path)


def load_model(base, adapter, torch):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    before, _ = torch.cuda.mem_get_info()
    if before / 2**20 < 6144:
        raise RuntimeError(f"Free GPU memory {before / 2**20:.0f} MiB is below the 6,144 MiB preflight floor")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
        quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa")
    if not model.is_loaded_in_4bit:
        raise RuntimeError("4-bit model was not loaded")
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
        assert model.active_adapters == ["default"]
    return model.eval()


def smoke(key, base, adapter, tokenizer, rows, source, evidence, torch):
    if not all(r["fits"] for r in rows):
        raise ValueError("Context bound exceeded; evidence will not be truncated")
    started = perf_counter()
    model = load_model(base, adapter, torch)
    load_s = perf_counter() - started
    results = []
    max_prompt = max((r for r in rows if r["repeat"] == 1), key=lambda r: r["prompt_tokens"])
    contrast = next(r for r in rows if r["reaction_id"] == "v3" and r["arm"] == "S0" and r["repeat"] == 1)
    for row in (contrast, max_prompt):
        _, tensors = encode(tokenizer, source[row["source_unit"]]["body"])
        assert tensors["input_ids"].shape[-1] == row["prompt_tokens"]
        tensors = {name: tensor.to(model.device) for name, tensor in tensors.items()}
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        options = COMMON | SETTINGS[key]
        if key == "metabollm":
            options["pad_token_id"] = tokenizer.eos_token_id
        with torch.inference_mode():
            generated = model.generate(**tensors, **options)
        torch.cuda.synchronize()
        suffix = generated[0, row["prompt_tokens"]:]
        output = tokenizer.decode(suffix, skip_special_tokens=True)
        status, parsed, errors = local_classify(output, evidence[row["reaction_id"]]["evidence"],
                                                 len(suffix) >= row["output_budget"])
        results.append({**row, "smoke_only": True, "raw_text": output, "status": status, "errors": errors,
                        "parsed": parsed, "output_tokens": len(suffix), "seconds": perf_counter() - start,
                        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20})
        print(key, row["reaction_id"], row["arm"], status, f"{results[-1]['seconds']:.1f}s", flush=True)
    return results, load_s


def run(primary, smoke_models):
    from transformers import AutoTokenizer
    import torch
    import gc

    out = HERE
    base, adapter, resource = verify(primary)
    manifest, rows, evidence = load_plan(HERE.parent)
    source = {row["execution_id"]: row for row in rows}
    architecture = read(base / "config.json")["max_position_embeddings"]
    resource.update({"tools": {name: version(name) for name in ("torch", "transformers", "peft",
                   "bitsandbytes", "accelerate", "tokenizers")}, "architecture_context": architecture,
                   "phase3e3_combined_context_cap": CONTEXT, "provider_attempts": 0,
                   "gpu": torch.cuda.get_device_name(0), "base_snapshot": str(base), "adapter_snapshot": str(adapter)})
    save(out / "verified_models.json", resource)
    metadata = {"source_gpt_plan_sha256": manifest["plan_sha256"], "candidate_sha256": manifest["candidate_sha256"],
        "models": {}, "smoke_excluded": True, "primary_requests_executed": 0, "paid_requests_executed": 0,
        "sampling_seed": None, "decoding": "greedy, schema prompted; strict post-generation validation"}
    previous_path = out / "local_plan_manifest.json"
    previous = read(previous_path) if previous_path.exists() else None
    prepared = {}
    for key, tok_dir in (("qwen", base), ("metabollm", adapter)):
        tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True, trust_remote_code=False)
        template = hashlib.sha256(tok.chat_template.encode()).hexdigest()
        if key == "qwen":
            assert template == resource["expected_base_chat_template_sha256"]
        plan, digest = freeze_model(key, tok, rows, architecture, out)
        metadata["models"][key] = {"units": len(plan), "suggested_one_repeat_units": 110,
            "chat_template_sha256": template, "tokenizer_reported_max_length": tok.model_max_length,
            "min_prompt_tokens": min(r["prompt_tokens"] for r in plan),
            "max_prompt_tokens": max(r["prompt_tokens"] for r in plan),
            "fit_count": sum(r["fits"] for r in plan), "plan_sha256": digest, "generation": COMMON | SETTINGS[key]}
        prepared[key] = (tok, plan)
        if previous is not None and key not in smoke_models:
            earlier = previous["models"][key]
            assert earlier["plan_sha256"] == digest
            metadata["models"][key] = earlier
    save(out / "local_plan_manifest.json", metadata)
    for key, (tok, plan) in prepared.items():
        if key not in smoke_models:
            continue
        print(f"Loading {key} for two smoke requests.", flush=True)
        try:
            results, load_s = smoke(key, base, adapter if key == "metabollm" else None,
                                     tok, plan, source, evidence, torch)
            dump_jsonl(out / f"{key}_smoke.jsonl.gz", results)
            durations = [r["seconds"] for r in results]
            metadata["models"][key].update(load_seconds=load_s, smoke_count=len(results),
                 smoke_seconds=durations, smoke_status=[r["status"] for r in results],
                 peak_allocated_mib=max(r["peak_allocated_mib"] for r in results),
                 peak_reserved_mib=max(r["peak_reserved_mib"] for r in results),
                 estimated_hours_330=[(load_s + 330 * t) / 3600 for t in (min(durations), max(durations))],
                 estimated_hours_110=[(load_s + 110 * t) / 3600 for t in (min(durations), max(durations))])
        except (RuntimeError, ValueError, OSError, ImportError) as error:
            metadata["models"][key]["smoke_blocker"] = str(error)
            print(key, "smoke blocked", str(error), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        save(out / "local_plan_manifest.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("--smoke-model", choices=SETTINGS, required=True)
    arg = parser.parse_args()
    run(arg.primary.resolve(), {arg.smoke_model})

