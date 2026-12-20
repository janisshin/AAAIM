"""Verify Phase 3D.7c inputs and train only the identifier-free Q2 arm."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import importlib.util
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ABLATION = HERE.parent / "ablation"
sys.path.insert(0, str(ABLATION))
from run_ablation import ACCESSION, TREE, archived, dump_jsonl, get_key, read, require, retrieval, save, without_chebi

CACHE = HERE / "_artifacts"
RESEARCH = Path("benchmark/integration_worktrees/phase3d_query_representation/benchmark/phase3d/query_representation")


def archive_inputs(primary, archive):
    require(archive / "artifact_manifest.csv", read(archive / "archive_verification.json")["archive_manifest_sha256"])
    with (archive / "artifact_manifest.csv").open(encoding="utf-8", newline="") as stream:
        inventory = {r["relative_to_primary"]: r for r in csv.DictReader(stream)}
    return primary / RESEARCH, inventory


def historical_module(research):
    path = research / "fine_tuning/train.py"
    spec = importlib.util.spec_from_file_location("phase3d_archived_training", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup(primary):
    import torch
    import benchmark.scripts
    benchmark.scripts.__path__.insert(0, str(primary / "benchmark/scripts"))
    from benchmark.scripts import phase3_biencoder as h

    source = Path(h.__file__)
    assert source.is_relative_to(TREE) or source.is_relative_to(primary)
    assert torch.cuda.is_available(), "The existing AAAIM CUDA runtime is unavailable"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return h, torch


def prepare(primary, archive):
    h, torch = setup(primary)
    research, inventory = archive_inputs(primary, archive)
    historical_path = research / "fine_tuning"
    provenance = read(historical_path / "provenance.json")
    require(Path(h.__file__), provenance["historical_training_script_sha256"])
    for file in ("training_config.json", "negative_sampling_verification.json",
                 "training_population_manifest.json", "candidate_freeze.json"):
        require(historical_path / file, provenance[file.replace(".", "_").replace("_json", "") + "_sha256"])
    original_config = read(historical_path / "training_config.json")
    legacy = historical_module(research)
    # The archival verifier emits copies of its checks. Redirect these writes to this experiment.
    CACHE.mkdir(exist_ok=True)
    with patch.object(legacy, "save", side_effect=lambda path, data: save(CACHE / path.name, data)):
        cfg, local, original, docs = legacy.inputs(primary, h)
    assert asdict(cfg) == original_config["historical_hyperparameters"]
    assert read(CACHE / "training_config.json") == original_config
    population = read(CACHE / "training_population_manifest.json")
    assert population == read(historical_path / "training_population_manifest.json")
    assert read(CACHE / "negative_sampling_verification.json") == read(historical_path / "negative_sampling_verification.json")
    assert len(docs) == 12312 and list(docs) == sorted(docs)
    examples = [{**row, "query": without_chebi(row["query"])} for row in original["Q2"]]
    h.assert_train_only(examples)
    h.assert_no_kegg_leakage([row["query"] for row in examples], where="Phase 3E.2 identifier-free Q2")
    assert not any(ACCESSION.search(row["query"]) for row in examples)
    archived_checkpoints = read(historical_path / "checkpoint_manifest.json")
    candidate = read(historical_path / "candidate_freeze.json")
    require(historical_path / "checkpoint_manifest.json", candidate["checkpoint_manifest_sha256"])
    verified = {}
    for epoch in range(4):
        ckpt = next(r for r in archived_checkpoints["checkpoints"] if r["arm"] == "Q2" and r["epoch"] == epoch)
        assert ckpt["training_example_sha256"] == population["ordered_example_sha256_by_arm"]["Q2"]
        entry = next(r for r in candidate["entries"] if r["label"] == ("epoch0_shared" if epoch == 0 else f"Q2_epoch{epoch}"))
        ranking = next(r for r in entry["representations"] if r["query_mode"] == "Q2")
        items = {"checkpoint": (ckpt["path"], ckpt["sha256"]), "matrix": (entry["matrix_path"], entry["matrix_sha256"]),
                 "dense_ranking": (ranking["dense_rank_path"], ranking["dense_rank_sha256"])}
        verified[str(epoch)] = {kind: {"path": str(archived(primary, archive,
            (historical_path / name).relative_to(primary), digest, inventory)), "sha256": digest}
            for kind, (name, digest) in items.items()}
    ablation = read(ABLATION / "provenance.json")
    for name, digest in read(ABLATION / "ranking_freeze.json")["sha256"].items():
        require(ABLATION / name, digest)
        assert ablation["sha256"][name] == digest
    save(HERE / "resource_manifest.json", {"production_checkpoint": read(ABLATION / "resource_manifest.json")["identity"],
         "archived_q2_epochs": verified, "original_snapshot": original_config["initialization"],
         "historical_script_sha256": provenance["historical_training_script_sha256"],
         "historical_candidate_freeze_sha256": provenance["candidate_freeze_sha256"],
         "phase3e1_ranking_freeze_sha256": retrieval.sha256(ABLATION / "ranking_freeze.json")})
    save(HERE / "training_config.json", {**original_config, "arm_query_templates": ["Q2_no_chebi"],
         "grad_scaler_initial_scale": 128, "optimizer": "AdamW",
         "objective": "Historical multi-positive contrastive log-sum-exp with archived false-negative handling",
         "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)})
    save(HERE / "training_data_verification.json", {**population,
         "negative_sampling": read(CACHE / "negative_sampling_verification.json"),
         "identifier_free_dataset_sha256": h.stable_hash(examples),
         "multiple_positive_count": sum(len(r["positive_ids"]) > 1 for r in examples),
         "changed_queries": sum(a["query"] != b["query"] for a, b in zip(original["Q2"], examples)),
         "serializer_source_sha256": ablation["source_sha256"]["run_ablation.py"],
         "held_out_payload_accessed": False})
    require(ABLATION / "run_ablation.py", ablation["source_sha256"]["run_ablation.py"])
    dump_jsonl(CACHE / "training_queries.jsonl.gz", (
        {"model_id": r["model_id"], "reaction_id": r["reaction_id"], "cluster_id": r["cluster_id"],
         "Q2": original_row["query"], "Q2_no_chebi": r["query"]} for original_row, r in zip(original["Q2"], examples)))
    print("Verified archived checkpoints, all 3,466 examples, 10,398 negatives and the 1,302-group schedule.", flush=True)
    return h, torch, cfg, local, docs, examples, legacy, archived_checkpoints


class TokenCounter:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.padded = Counter()
        self.calls = 0

    def __call__(self, texts, **kwargs):
        data = self.tokenizer(texts, **kwargs)
        self.padded["query" if self.calls % 2 == 0 else "document"] += data["input_ids"].numel()
        self.calls += 1
        return data


def train(primary, archive):
    from transformers import AutoModel, AutoTokenizer

    h, torch, cfg, local, docs, examples, legacy, archived_checkpoints = prepare(primary, archive)
    h._seed_everything(cfg.seed)
    device = torch.device("cuda")
    tokenizer = TokenCounter(AutoTokenizer.from_pretrained(local, local_files_only=True))
    model = AutoModel.from_pretrained(local, local_files_only=True).to(device)
    initial_hash = legacy.weight_hash(model)
    assert initial_hash == archived_checkpoints["initial_weights_sha256"]["Q2"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    schedule = h._linear_schedule(optimizer, warmup_steps=cfg.warmup_steps, total_steps=cfg.max_optimizer_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=128.)
    assert not optimizer.state and schedule.last_epoch == 0
    state = {"completed_epoch": 0, "active_epoch": None, "update_group_cursor": 0, "optimizer_step": 0,
             "examples_processed": 0}
    dataset = h.stable_hash(examples)
    target = CACHE / "training"
    checkpoints = target / "_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    epoch0 = checkpoints / "epoch_0.pt"
    if not epoch0.exists():
        h.save_checkpoint(epoch0, model=model, optimizer=optimizer, scheduler=schedule, scaler=scaler,
                          state=state, config=cfg, dataset_hash=dataset)
    start = perf_counter()
    records, logs, metrics = [], [], []
    for epoch in range(cfg.epochs + 1):
        file = checkpoints / f"epoch_{epoch}.pt"
        if epoch:
            info = target / f"training_metrics_epoch_{epoch}.json"
            if info.exists():
                measured = read(info)
                require(file, measured["checkpoint"]["sha256"])
                state = h.load_checkpoint(file, model=model, optimizer=optimizer, scheduler=schedule,
                                          scaler=scaler, config=cfg, dataset_hash=dataset)
            else:
                if file.exists():
                    raise RuntimeError(f"Incomplete epoch metadata for {file}")
                tokenizer.padded.clear()
                tokenizer.calls = 0
                measured, state = h.train_one_full_epoch(
                    examples, cfg, epoch=epoch, model=model, tokenizer=tokenizer, device=device,
                    optimizer=optimizer, scheduler=schedule, scaler=scaler, state=state,
                    out=target, docs=docs, dataset_hash=dataset)
                assert tokenizer.calls == 2 * sum(len(group) for group in h.full_epoch_layout(len(examples), cfg, epoch))
                measured["padded_tokens"] = dict(tokenizer.padded)
                save(info, measured)
            assert all(math.isfinite(r["mean_loss"]) for r in measured["loss_trajectory"])
            logs.extend(measured["loss_trajectory"])
            metrics.append({k: v for k, v in measured.items() if k not in ("loss_trajectory", "learning_rate_trajectory")})
            print(f"Epoch {epoch}: loss {measured['mean_training_loss']:.5f}, "
                  f"{measured['training_seconds']:.1f}s, {measured['skipped_optimizer_updates']} skipped", flush=True)
        records.append({"epoch": epoch, "path": file.relative_to(HERE).as_posix(),
                        "bytes": file.stat().st_size, "sha256": retrieval.sha256(file)})
        save(HERE / "checkpoint_manifest.json", {"initial_weights_sha256": initial_hash,
             "training_dataset_sha256": dataset, "checkpoints": records})
    assert state["examples_processed"] == cfg.epochs * len(examples)
    with (HERE / "training_log.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in logs:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    save(HERE / "training_runtime.json", {"epochs": metrics, "this_invocation_seconds": perf_counter() - start})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    operation = prepare if args.verify_only else train
    operation(args.primary.resolve(), args.archive.resolve())

