"""Freeze the two May–Sershen local request sets without loading generation weights."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
from importlib import metadata, util
import json
from pathlib import Path
import sys

from verify_phase3e_integration import WORKTREES, csv_rows, grounded, read, require, retrieval, write
from core.reaction.query_enrichment import without_chebi


def write_requests(path, requests):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mtime=0) as stream:
        for request in requests:
            stream.write(grounded.canonical(request) + b"\n")


def load_mcqa_validator(path):
    spec = util.spec_from_file_location("historical_mcqa_validator", path)
    validator = util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    return validator


def check_mcqa_parser(validator, evidence):
    for position, row in enumerate(evidence):
        result = validator.strict(chr(65 + position) + ".", evidence, format="mcqa")
        assert result["status"] == "selected"
        assert result["parsed"]["predicted_kegg_id"] == row["kegg_id"]
        assert result["parsed"]["selected_evidence_rank"] == row["fused_rank"]
    assert validator.strict("K", evidence, format="mcqa")["status"] == "abstained"
    for malformed in ("k", "R00001", "K because uncertain", "A,"):
        assert validator.strict(malformed, evidence, format="mcqa")["primary_failure"] == "parsing"


def prepare(root, out):
    cook = root / WORKTREES / "cook_antotate/benchmark/cook_antotate/staged"
    benchmark = root / WORKTREES / "results_generation/benchmark/results_generation"
    sys.path.insert(0, str(cook))
    from local_qwen import QwenSession, offline
    from prompt12a import raw_fixture, samples
    from prompt12a_support_probe import positional_support_schema

    shared = read(out / "may_shared_evidence.json")
    assert len(shared) == 21
    assert {row["reaction_id"] for row in shared} == {f"v{i}" for i in range(1, 23) if i != 20}
    if (out / "may_local_manifest.json").exists():
        raise FileExistsError("Choose a fresh preflight output directory")
    shared.sort(key=lambda row: int(row["reaction_id"][1:]))
    cook_preflight = read(cook / "prompt12b_evidence/preflight.json")
    # Carry model/decoder settings. The historical execution approval is specific to Cook.
    qwen_config = {name: cook_preflight["configuration"][name] for name in
                   ("model", "local_qwen", "max_output_tokens", "context", "batch", "repairs", "retries", "grammar")}
    mcqa_path = benchmark / "selection_v1/manifests/metabolm_mcqa.config.json"
    mcqa_config = read(mcqa_path)
    assert grounded.digest(mcqa_config) == "3606e4e517e6c18e4ba19c97b7e5127efa6c8595ccb71e12d64aaae3524a2197"
    validator_path = benchmark / "selection_v1/validation.py"
    require(validator_path, mcqa_config["validation_source_sha256"])
    validator = load_mcqa_validator(validator_path)
    prompt_path = benchmark / "local_preflight_v1/prompt_format_proposals.json"
    historical_system = read(prompt_path)["mcqa_system"]
    frozen_validation_request = benchmark / "selection_v1/manifests/metabolm_mcqa.requests.jsonl"
    with frozen_validation_request.open(encoding="utf-8") as stream:
        retained = json.loads(stream.readline())
        assert retained["messages"][0]["content"] == historical_system
        assert retained["configuration_sha256"] == grounded.digest(mcqa_config)
    for name, version in mcqa_config["dependencies"].items():
        assert metadata.version(name) == version, name
    resources = read(benchmark / "local_preflight_v1/model_resources.json")
    assert (resources["base_revision"], resources["adapter_revision"]) == (
        mcqa_config["backbone_revision"], mcqa_config["adapter_revision"])
    assert [(item["role"], Path(item["path"]).name, item["bytes"], item["sha256"]) for item in resources["files"]] == [
        (item["role"], item["file"], item["bytes"], item["sha256"]) for item in mcqa_config["model_resources"]]
    for item in resources["files"]:
        path = Path(item["path"])
        assert path.stat().st_size == item["bytes"]
        require(path, item["sha256"])

    source_names = ("local_qwen.py", "prompt12a.py", "prompt12a_support_probe.py", "prompt12b.py",
                    "qwen_checkpoint.json", "qwen_runtime.json", "prompt12b_evidence/preflight.json")
    from transformers import AutoTokenizer
    limits = mcqa_config["generation_config"]
    assert limits["max_new_tokens"] == 16 and mcqa_config["logical_context_budget"] == 16384
    original = grounded.GroundedAnnotation.model_json_schema()
    qwen, mcqa = [], []
    match_checks = Counter()
    with offline():
        session = QwenSession(cook.parents[2], qwen_config, lambda *a, **k: None, "reaction_selection")
        session.prepare()
        # The historical MCQA freezer uses the base tokenizer with the shared template.
        tokenizer = AutoTokenizer.from_pretrained(session.path, local_files_only=True, trust_remote_code=False)
        assert retrieval.sha256(session.path / "tokenizer.json") == mcqa_config["tokenizer_sha256"]
        assert sha256(tokenizer.chat_template.encode()).hexdigest() == mcqa_config["chat_template_sha256"]
        for row in shared:
            rid, target, evidence = row["reaction_id"], row["target"], row["evidence"]
            grounded.validate_evidence(evidence)
            assert row["evidence_sha256"] == grounded.digest(evidence)
            assert row["target_sha256"] == grounded.digest(target)
            assert without_chebi(target) == target
            binding = {k: row[k] for k in ("reaction_id", "target_sha256", "evidence_sha256")}
            messages = [{"role": "system", "content": grounded.SYSTEM_INSTRUCTIONS},
                        {"role": "user", "content": grounded.render_input(target, evidence)}]
            schema = positional_support_schema(original, evidence)
            rendered, encoded, size = session.encode(messages, qwen_config["max_output_tokens"])
            for name, accept in (("valid_rank_1", True), ("valid_rank_10", True), ("valid_abstain", True),
                                 ("wrong_rank", False), ("missing_selected_support", False),
                                 ("invalid_abstain_support", False)):
                matcher = session.matcher(schema)
                tokens = session.tokenizer.encode(raw_fixture(samples(evidence)[name][0]), add_special_tokens=False)
                assert bool(matcher.consume_tokens(tokens) and matcher.is_accepting()) == accept, (rid, name)
                match_checks[name] += 1
            request = {**binding, "configuration": "qwen_constrained_json",
                       "messages": messages, "rendered_prompt_sha256": sha256(rendered.encode()).hexdigest(),
                       "input_token_ids_sha256": grounded.digest(encoded.input_ids[0].tolist()),
                       "input_tokens": size, "output_limit": qwen_config["max_output_tokens"],
                       "original_schema": original, "positional_schema": schema,
                       "configuration_sha256": grounded.digest(qwen_config)}
            qwen.append({**request, "request_sha256": grounded.digest(request)})
            options = [dict(option_letter=chr(65 + i), **item) for i, item in enumerate(evidence)]
            assert [{k: v for k, v in item.items() if k != "option_letter"} for item in options] == evidence
            user = ("TARGET\n" + json.dumps({"query": target}, sort_keys=True, ensure_ascii=False)
                    + "\nOPTIONS\n" + json.dumps(options, sort_keys=True, ensure_ascii=False)
                    + "\nK: Abstain (insufficient evidence).")
            messages = [{"role": "system", "content": historical_system + " " + grounded.ARTIFICIAL_SINK_INSTRUCTION},
                        {"role": "user", "content": user}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
            assert len(ids) + limits["max_new_tokens"] <= mcqa_config["logical_context_budget"]
            check_mcqa_parser(validator, evidence)
            request = {**binding, "configuration": "metabolm_mcqa", "messages": messages,
                       "rendered_prompt_sha256": sha256(rendered.encode()).hexdigest(),
                       "input_token_ids_sha256": grounded.digest(ids), "input_tokens": len(ids),
                       "output_limit": limits["max_new_tokens"],
                       "mcqa_mapping": {option["option_letter"]: option["kegg_id"] for option in options},
                       "abstention_option": "K", "configuration_sha256": grounded.digest(mcqa_config)}
            mcqa.append({**request, "request_sha256": grounded.digest(request)})
        assert session.model is None and not session.attempts
    comparison = {}
    for name, config, rows, forecast, context in (
        ("qwen_constrained_json", qwen_config, qwen, 7.71 + len(qwen) * 23.29, qwen_config["context"]),
        ("metabolm_mcqa", mcqa_config, mcqa, len(mcqa) * float(next(r for r in
            csv_rows(benchmark / "publication_v1/runtime_resources.csv") if r["configuration"] == "metabolm_mcqa"
        )["wall_seconds_first_to_last_event"]) / 969, mcqa_config["logical_context_budget"]),
    ):
        assert len({r["request_sha256"] for r in rows}) == 21
        request_path = out / f"{name}.requests.jsonl.gz"
        write_requests(request_path, rows)
        comparison[name] = {"requests": len(rows), "request_file": request_path.name,
                            "request_file_sha256": retrieval.sha256(request_path),
                            "configuration_sha256": grounded.digest(config),
                            "total_input_tokens": sum(r["input_tokens"] for r in rows),
                            "input_tokens_min": min(r["input_tokens"] for r in rows),
                            "input_tokens_max": max(r["input_tokens"] for r in rows),
                            "output_tokens_per_request": rows[0]["output_limit"],
                            "minimum_context_headroom": min(context - r["input_tokens"] - r["output_limit"] for r in rows),
                            "historical_latency_scaled_seconds": round(forecast, 1)}
    runtime_path = out / "may_local_runtime_resources.json"
    write(runtime_path, {
        "qwen_constrained_json": {"historical_completion_commit": "14ee766635754740fe8fc7a555922848a138f8a3",
            "checkpoint": session.checkpoint, "runtime": session.runtime, "configuration": qwen_config,
            "historical_source_sha256": {name: retrieval.sha256(cook / name) for name in source_names}},
        "metabolm_mcqa": {"historical_publication_commit": "ba1576697bc3ddcb349f5272b1d73352c17bc7f3",
            "historical_execution_base_commit": mcqa_config["code_implementation_commit"],
            "configuration": mcqa_config, "prompt_source_sha256": retrieval.sha256(prompt_path),
            "parser_source_sha256": retrieval.sha256(validator_path)}})
    write(out / "may_local_manifest.json", {"execution_authorized": False, "total_requests": 42, "eligible_reactions": 21,
          "passes_per_model": 1, "shared_evidence_sha256": retrieval.sha256(out / "may_shared_evidence.json"),
          "source_inputs_sha256": retrieval.sha256(out / "may_input_manifest.json"),
          "retrieval_resource_manifest_sha256": retrieval.sha256(out / "resource_manifest.json"),
          "runtime_resource_manifest_sha256": retrieval.sha256(runtime_path),
          "models": comparison, "qwen_grammar_fixture_counts": dict(match_checks),
          "mcqa_mapping_probes_per_letter": 21, "model_generations": 0})
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.primary.resolve(), args.output.resolve())
