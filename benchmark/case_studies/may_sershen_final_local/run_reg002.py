from pathlib import Path
import sys
ROOT=Path.cwd()
PACKAGE=ROOT / "benchmark/integration_worktrees/may_sershen_results/benchmark/case_studies/may_sershen_final_local"
sys.path.insert(0,str(ROOT / "benchmark/integration_worktrees/phase3e_final/scripts"))
"""Verify and execute the frozen May case study using the two historical local runners."""
import argparse
import gc
import hashlib
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import pandas as pd

from verify_phase3e_integration import (
    CASE, MAY, PHASE, TREE, WORKTREES, build_queries, checked_rankings, csv_rows, grounded,
    matrix_retriever, read, records, replay, require, retrieval, write,
)

COMMIT = "292bda7bc082fb38508e4588c9fe6fdf15cc518e"
MODELS = ("qwen_constrained_json", "metabolm_mcqa")
PLAN = ROOT / "_rrf_grounded_work/reg002_may_preflight"
IDS = [f"v{i}" for i in range(1, 23) if i != 20]


def verify_plan(root):
    head = subprocess.check_output(["git", "-C", str(TREE), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise ValueError(f"Expected finalized production commit {COMMIT}, found {head}")
    status = subprocess.check_output(["git", "-C", str(TREE), "status", "--porcelain", "--", "core", "docs/phase3e_final"],
                                     text=True)
    if status:
        raise ValueError("Finalized production code or plan differs from the frozen commit")
    require(PLAN / "reg002_may_verification.json", retrieval.sha256(TREE / "docs/phase3e_final/reg002_may_verification.json"))
    require(PLAN / "may_local_manifest.json", retrieval.sha256(TREE / "docs/phase3e_final/reg002_may_local_manifest.json"))
    manifest = read(PLAN / "may_local_manifest.json")
    assert manifest["total_requests"] == 42 and manifest["eligible_reactions"] == 21 and not manifest["execution_authorized"]
    for name, field in (("may_input_manifest.json", "source_inputs_sha256"),
                        ("may_shared_evidence.json", "shared_evidence_sha256"),
                        ("resource_manifest.json", "retrieval_resource_manifest_sha256"),
                        ("may_local_runtime_resources.json", "runtime_resource_manifest_sha256")):
        require(PLAN / name, manifest[field])
    for name, sha in read(PLAN / "may_input_manifest.json").items():
        if name.startswith((CASE / "inputs").as_posix()):
            require(root / name, sha)
    runtime = read(PLAN / "may_local_runtime_resources.json")
    shared = {r["reaction_id"]: r for r in read(PLAN / "may_shared_evidence.json")}
    if set(shared) != set(IDS):
        raise ValueError("Unexpected May population")
    for row in shared.values():
        grounded.validate_evidence(row["evidence"])
        if grounded.digest(row["target"]) != row["target_sha256"] or grounded.digest(row["evidence"]) != row["evidence_sha256"]:
            raise ValueError("Shared record hash mismatch")
    selection = root / WORKTREES / "results_generation/benchmark/results_generation/selection_v1"
    cook = root / WORKTREES / "cook_antotate/benchmark/cook_antotate/staged"
    qwen = runtime[MODELS[0]]
    meta = runtime[MODELS[1]]
    for name, sha in qwen["historical_source_sha256"].items():
        require(cook / name, sha)
    implementation = read(selection / "implementation_manifest.json")
    for name in ("backend.py", "checkpoint.py", "validation.py"):
        require(selection / name, implementation["files"][name])
    require(selection / "validation.py", meta["parser_source_sha256"])
    prompt = selection.parent / "local_preflight_v1/prompt_format_proposals.json"
    require(prompt, meta["prompt_source_sha256"])
    system = read(prompt)["mcqa_system"] + " " + grounded.ARTIFICIAL_SINK_INSTRUCTION
    for name, version in meta["configuration"]["dependencies"].items():
        if metadata.version(name) != version:
            raise ValueError(f"Historical MetaboLLM package changed: {name}")
    inventory = read(selection.parent / "local_preflight_v1/model_resources.json")
    if [{"role": row["role"], "file": Path(row["path"]).name, "bytes": row["bytes"], "sha256": row["sha256"]}
        for row in inventory["files"]] != meta["configuration"]["model_resources"]:
        raise ValueError("Historical MetaboLLM inventory drift")
    for row in inventory["files"]:
        require(Path(row["path"]), row["sha256"])
    old = read(PACKAGE / "may_local_manifest.json")
    assert read(PACKAGE / "may_local_runtime_resources.json") == runtime
    previous_requests = {}
    for model in MODELS:
        previous_file = PACKAGE / old["models"][model]["request_file"]
        require(previous_file, old["models"][model]["request_file_sha256"])
        previous_requests[model] = {row["reaction_id"]: row for row in records(previous_file)}
    requests = {}
    for model in MODELS:
        info = manifest["models"][model]
        require(PLAN / info["request_file"], info["request_file_sha256"])
        source = records(PLAN / info["request_file"])
        config = runtime[model]["configuration"]
        if grounded.digest(config) != info["configuration_sha256"]:
            raise ValueError("Runtime configuration hash changed")
        if len(source) != info["requests"] or [r["reaction_id"] for r in source] != IDS:
            raise ValueError("Unexpected request population or order")
        requests[model] = []
        for original in source:
            stored = {k: v for k, v in original.items() if k != "request_sha256"}
            if (grounded.digest(stored) != original["request_sha256"] or stored["configuration"] != model
                    or stored["configuration_sha256"] != info["configuration_sha256"]):
                raise ValueError("Request hash or runtime configuration mismatch")
            prior = previous_requests[model][stored["reaction_id"]]
            assert original["request_sha256"] != prior["request_sha256"] and stored["messages"][1] == prior["messages"][1]
            assert stored["messages"][0]["content"] == prior["messages"][0]["content"] + " " + grounded.ARTIFICIAL_SINK_INSTRUCTION
            row = shared[stored["reaction_id"]]
            verify_request(stored, row, system, info["output_tokens_per_request"])
            journal = {**stored, "configuration_id": model, "model_id": MAY,
                       "frozen_request_sha256": original["request_sha256"]}
            requests[model].append({**journal, "request_sha256": grounded.digest(journal)})
    return manifest, runtime, shared, requests, cook, selection


def verify_request(request, row, mcqa_system, limit):
    if any(request[k] != row[k] for k in ("target_sha256", "evidence_sha256")) or request["output_limit"] != limit:
        raise ValueError("Request evidence or output budget changed")
    target, evidence = row["target"], row["evidence"]
    if request["configuration"] == MODELS[0]:
        system = grounded.SYSTEM_INSTRUCTIONS
        user = grounded.render_input(target, evidence)
        if request["original_schema"] != grounded.GroundedAnnotation.model_json_schema():
            raise ValueError("Production schema drift")
    else:
        system = mcqa_system
        options = [dict(option_letter=chr(65 + i), **item) for i, item in enumerate(evidence)]
        user = ("TARGET\n" + json.dumps({"query": target}, sort_keys=True, ensure_ascii=False)
                + "\nOPTIONS\n" + json.dumps(options, sort_keys=True, ensure_ascii=False)
                + "\nK: Abstain (insufficient evidence).")
        if (request["mcqa_mapping"] != {item["option_letter"]: item["kegg_id"] for item in options}
                or request["abstention_option"] != "K"):
            raise ValueError("MCQA mapping drift")
    if request["messages"] != [{"role": "system", "content": system}, {"role": "user", "content": user}]:
        raise ValueError("Rendered biological input differs from the shared evidence")


def verify_retrieval(root, shared, out):
    receipt = read(PLAN / "reg002_may_verification.json")
    assert receipt["reference_positive_rank1_matches"] == 15
    assert receipt["eligible_reviewed_no_match"] == ["v14", "v15", "v17", "v18", "v21", "v22"]
    historical = read(PACKAGE / "artifact_checksums.json")
    require(PACKAGE / "retrieval_evidence.json", historical["retrieval_evidence.json"])
    saved = {r["reaction_id"]: r for r in read(PACKAGE / "retrieval_evidence.json")}
    reviewed = pd.read_csv(root / CASE / "inputs/final_species.csv", dtype=str).fillna("")
    reviewed["annotation"] = reviewed.reaction_input_annotation.where(reviewed.reaction_input == "yes", "")
    record = {}
    for name in ("MaySershenTBME2016.xml", "MaySershenTBME2016_reaction_assessment.xml"):
        native = build_queries(root / CASE / "inputs" / name, reviewed, include_exchange_reactions=False)
        skipped = {row["reaction_id"]: row["exclusion_reason"] for row in native if row.get("exchange_skipped")}
        assert len(native) == 22 and skipped == {"v20": "biomass"}
        assert set(row["reaction_id"] for row in native if not row.get("exchange_skipped")) == set(IDS)
        record[name] = {"total": 22, "eligible": len(IDS), "exclusions": skipped}
    output = []
    for row in native:
        rid = row["reaction_id"]
        if rid == "v20":
            output.append(row | {"reaction_equation": "47 ATP => Biomass"})
            continue
        old = saved[rid]
        assert all(grounded.canonical(v) == grounded.canonical(old[k]) for k, v in row.items())
        assert row["query"] == shared[rid]["target"] and old["evidence"] == shared[rid]["evidence"]
        output.append(old)
    write(out / "retrieval_evidence.json", output)
    write(out / "retrieval_verification.json", {"models": record, "uses_saved_rankings": True,
        "saved_rank_one_matches_from_verified_preflight": 15, "retained_evidence_parity": 21})


def qwen_runner(cook, config, requests):
    from local_qwen import QwenSession
    from prompt12a_support_probe import positional_support_schema
    from prompt12b_persistence import classify

    session = QwenSession(cook.parents[2], config, lambda *a, **k: None, "reaction_selection")
    session.prepare()

    def infer(request):
        raw = session.generate(request["messages"], request["positional_schema"], request["output_limit"],
                               logical_stage="reaction_selection")
        return {"transport": raw, "raw_response": raw["raw"], "generation_success": raw["stop"] == "eos",
                "runtime_failure": raw["stop"] not in {"eos", "length"}}

    def validate(request, result, evidence):
        if "transport" not in result:
            return {"status": "provider_error", "answer": None, "errors": [result.get("error")]}
        raw = result["transport"]
        answer = classify(raw, request["original_schema"], evidence, request["positional_schema"])
        if raw["stop"] == "eos" and (raw["rendered_sha256"] != request["rendered_prompt_sha256"]
                                     or raw["usage"]["input_tokens"] != request["input_tokens"]):
            raise ValueError("Qwen runtime prompt drift")
        return answer

    for request, evidence in requests:
        rendered, encoded, count = session.encode(request["messages"], request["output_limit"])
        if (positional_support_schema(request["original_schema"], evidence) != request["positional_schema"]
                or hashlib.sha256(rendered.encode()).hexdigest() != request["rendered_prompt_sha256"]
                or grounded.digest(encoded.input_ids[0].tolist()) != request["input_token_ids_sha256"]
                or count != request["input_tokens"]):
            raise ValueError("Qwen frozen runtime binding drift")
        session.matcher(request["positional_schema"])
    return session, infer, validate


def mcqa_runner(config):
    from backend import Backend
    from validation import strict

    backend = Backend(config)

    def infer(request):
        return backend({**request, **{key: config[key] for key in ("generation_config", "forward_options", "seed")}})

    def validate(request, result, evidence):
        parsed = strict(result.get("raw_response"), evidence, "mcqa", result["generation_success"], result.get("error"))
        if parsed["status"] == "selected":
            answer = parsed["parsed"]
            if answer["predicted_kegg_id"] != request["mcqa_mapping"][answer["letter"]]:
                raise ValueError("MCQA runtime mapping drift")
        return parsed

    return infer, validate


def run_requests(store, requests, infer, validate, shared, process):
    # Never re-dispatch an uncertain attempt even though the generic journal
    # also supports recovery policies for other experiments.
    if store.uncertain():
        raise RuntimeError("An interrupted request is recorded; stop for review without another attempt.")

    def check(request, result):
        rid = request["reaction_id"]
        return {"strict": validate(request, result, shared[rid]["evidence"])}

    process(store, requests, infer, check)


def main(root, out, execute, chosen):
    manifest, runtime, shared, requests, cook, selection = verify_plan(root)
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(cook), str(selection)]
    from checkpoint import Store, exclusive, process
    from local_qwen import offline
    import torch

    with exclusive(out / "gpu.lock"), offline():
        verify_retrieval(root, shared, out)
        retrieval.load_encoder.cache_clear()
        gc.collect()
        if not execute:
            session, _, _ = qwen_runner(cook, runtime[MODELS[0]]["configuration"],
                                         [(r, shared[r["reaction_id"]]["evidence"]) for r in requests[MODELS[0]]])
            assert session.model is None and not session.attempts
            print("Verified native May retrieval and both plans; Qwen grammar compiled without generation.")
            return
        timing_path = out / "execution_timing.json"
        timing = read(timing_path) if timing_path.is_file() else {}
        for model in (chosen,):
            start = perf_counter()
            identity = {"finalized_production_commit": COMMIT, "model": model,
                        "model_request_file": manifest["models"][model]["request_file_sha256"],
                        "configuration_sha256": manifest["models"][model]["configuration_sha256"],
                        "shared_evidence_sha256": manifest["shared_evidence_sha256"],
                        "runtime_manifest_sha256": manifest["runtime_resource_manifest_sha256"]}
            store = Store(out / f"{model}.sqlite", identity, requests[model])
            try:
                if store.status().get("completed") == 21:
                    continue
                config = runtime[model]["configuration"]
                if model == MODELS[0]:
                    session, infer, validate = qwen_runner(cook, config,
                        [(r, shared[r["reaction_id"]]["evidence"]) for r in requests[model]])
                    session.load()
                else:
                    session = None
                    infer, validate = mcqa_runner(config)
                loaded = perf_counter()
                run_requests(store, requests[model], infer, validate, shared, process)
                if store.status() != {"completed": 21} or not store.verify():
                    raise ValueError("Incomplete May case-study journal")
                timing[model] = {"prepare_and_load_seconds": loaded - start, "terminal_seconds": perf_counter() - loaded}
                write(timing_path, timing)
                del session, infer, validate
            finally:
                store.close()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execute", action="store_true", help="Execute the frozen 44-request local case study.")
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    main(args.primary.resolve(), args.output.resolve(), args.execute, args.model)
