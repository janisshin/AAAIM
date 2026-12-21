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

COMMIT = "2ca3097f2871e03b8c29a9c33b3c0fab522061b1"
MODELS = ("qwen_constrained_json", "metabolm_mcqa")
PLAN = TREE / "docs/phase3e_final"


def verify_plan(root):
    head = subprocess.check_output(["git", "-C", str(TREE), "rev-parse", "HEAD"], text=True).strip()
    if head != COMMIT:
        raise ValueError(f"Expected finalized production commit {COMMIT}, found {head}")
    status = subprocess.check_output(["git", "-C", str(TREE), "status", "--porcelain", "--", "core", "docs/phase3e_final"],
                                     text=True)
    if status:
        raise ValueError("Finalized production code or plan differs from the frozen commit")
    manifest = read(PLAN / "may_local_manifest.json")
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
    if set(shared) != {f"v{i}" for i in range(1, 23)}:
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
    system = read(prompt)["mcqa_system"]
    for name, version in meta["configuration"]["dependencies"].items():
        if metadata.version(name) != version:
            raise ValueError(f"Historical MetaboLLM package changed: {name}")
    inventory = read(selection.parent / "local_preflight_v1/model_resources.json")
    if [{"role": row["role"], "file": Path(row["path"]).name, "bytes": row["bytes"], "sha256": row["sha256"]}
        for row in inventory["files"]] != meta["configuration"]["model_resources"]:
        raise ValueError("Historical MetaboLLM inventory drift")
    for row in inventory["files"]:
        require(Path(row["path"]), row["sha256"])
    requests = {}
    for model in MODELS:
        info = manifest["models"][model]
        require(PLAN / info["request_file"], info["request_file_sha256"])
        source = records(PLAN / info["request_file"])
        config = runtime[model]["configuration"]
        if grounded.digest(config) != info["configuration_sha256"]:
            raise ValueError("Runtime configuration hash changed")
        if len(source) != info["requests"] or [r["reaction_id"] for r in source] != [f"v{i}" for i in range(1, 23)]:
            raise ValueError("Unexpected request population or order")
        requests[model] = []
        for original in source:
            stored = {k: v for k, v in original.items() if k != "request_sha256"}
            if (grounded.digest(stored) != original["request_sha256"] or stored["configuration"] != model
                    or stored["configuration_sha256"] != info["configuration_sha256"]):
                raise ValueError("Request hash or runtime configuration mismatch")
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
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(8)
    threadpool_limits(limits=4, user_api="blas")
    resource = read(PLAN / "resource_manifest.json")
    worker = matrix_retriever(root, {k: v for k, v in resource.items()
                                    if k not in {"chemical_resources", "ranking", "document_matrix_sha256"}},
                             resource["document_matrix_sha256"])
    research = root / WORKTREES / "phase3e" / PHASE / "query_simplification"
    rows, ranks = checked_rankings(research / "fine_tuning", "may")
    lengths = {(r["model_id"], r["reaction_id"]): int(r["modified_tokens"])
               for r in csv_rows(research / "ablation/tokenization_diagnostics.csv") if r["model_id"] == MAY}
    source = root / CASE / "inputs"
    model = source / "MaySershenTBME2016_reaction_assessment.xml"
    species = pd.read_csv(source / "final_species.csv", dtype=str).fillna("")
    species["annotation"] = species.reaction_input_annotation.where(species.reaction_input == "yes", "")
    native = build_queries(model, species, include_exchange_reactions=False)
    if len(native) != 22 or any(row.get("exchange_skipped") for row in native):
        raise ValueError("REG-001 eligibility drift")
    projected = {(MAY, r["reaction_id"]): (r["original_query"], r["query_enrichment"]["bm25_query"],
                                          r["query_enrichment"]["dense_query"]) for r in native}
    orders, report = replay("may", rows, ranks, projected, lengths, worker)
    if report["ranking_differences"]:
        raise ValueError("May T1 ranking parity failed")
    exported = []
    for row in native:
        rid = row["reaction_id"]
        bm25, dense, fused = orders[MAY, rid]
        evidence = retrieval.evidence_for(worker.catalog, bm25, dense)
        if (row["query"] != shared[rid]["target"] or evidence != shared[rid]["evidence"]
                or row["query_enrichment"]["resources"] != resource["chemical_resources"]):
            raise ValueError(f"Final native evidence drift: {rid}")
        exported.append({**row, "bm25_top100": bm25, "dense_top100": dense,
                         "fused_top10": fused, "evidence": evidence})
    write(out / "retrieval_evidence.json", exported)
    write(out / "retrieval_verification.json", {**report, "eligible": 22, "provider_calls": 0})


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
    for key in store.uncertain():
        store.resolve_as_failure(key, "May paired study allows exactly one attempt per request")

    def check(request, result):
        rid = request["reaction_id"]
        return {"strict": validate(request, result, shared[rid]["evidence"])}

    process(store, requests, infer, check)


def main(root, out, execute):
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
        for model in MODELS:
            start = perf_counter()
            identity = {"finalized_production_commit": COMMIT, "model": model,
                        "model_request_file": manifest["models"][model]["request_file_sha256"],
                        "configuration_sha256": manifest["models"][model]["configuration_sha256"],
                        "shared_evidence_sha256": manifest["shared_evidence_sha256"],
                        "runtime_manifest_sha256": manifest["runtime_resource_manifest_sha256"]}
            store = Store(out / f"{model}.sqlite", identity, requests[model])
            try:
                if store.status().get("completed") == 22:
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
                if store.status() != {"completed": 22} or not store.verify():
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
    args = parser.parse_args()
    main(args.primary.resolve(), args.output.resolve(), args.execute)
