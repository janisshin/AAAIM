"""Run the two frozen Phase 3D.7c arms with the historical training loop."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
REP = HERE.parent
AUDIT = REP / "training_split_audit"
ARMS = ("Q1", "Q2")
HIERARCHY = ("p1_fused_cluster_macro_recall_at_10", "fewest_p1_fused_top10_losses_vs_epoch_0",
             "p1_fused_reaction_micro_recall_at_10", "dense_mrr", "earlier_epoch")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen input mismatch: {path}")


def key(row):
    return row["model_id"], row["reaction_id"]


def jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def table(name, data):
    columns = list(data[0])
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def setup(root):
    # Use the AAAIM interpreter with the previously installed Phase 3B CUDA stack.
    sys.path[:0] = [str(root / "benchmark/phase3/_phase3b_env/Lib/site-packages"), str(root)]
    from benchmark.scripts import phase3_biencoder as historical
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The existing Phase 3B CUDA runtime is unavailable")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return historical, torch


def peak_working_set():
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("peak", "working", "peak_paged", "paged",
                                                 "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

    data = Counters()
    data.cb = ctypes.sizeof(data)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    read_counters = ctypes.windll.psapi.GetProcessMemoryInfo
    read_counters.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    return int(data.peak) if read_counters(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb) else None


def inputs(root, historical):
    full = root / "benchmark/phase3/phase3b_full"
    old_cfg = read(full / "full_training_config.json")
    cfg = historical.full_training_config()
    assert asdict(cfg) == old_cfg["configuration"] and cfg.hash == old_cfg["config_hash"]
    rep = read(REP / "config.json")
    frozen = read(AUDIT / "historical_rebuild.json")
    audit = read(AUDIT / "provenance.json")
    require(REP / "queries.jsonl.gz", rep["frozen_inputs"]["queries.jsonl.gz"])
    require(REP / "representation.py", rep["frozen_inputs"]["representation.py"])
    require(AUDIT / "historical_training_pairs.jsonl.gz", frozen["historical_training_pairs_sha256"])
    assert read(full / "dataset_manifest.json")["dataset_sha256"] == frozen["dataset_sha256"]
    snapshot = audit["original_pretrained_snapshot"]
    directory = root / snapshot["local_directory"]
    for file, checksum in snapshot["files"].items():
        require(directory / file, checksum)
    require(historical.retrieval.CATALOG, read(REP / "provenance.json")["catalog_sha256"])
    # The split manifest is key-only metadata. No validation/test payload is opened.
    splits = root / "benchmark/phase3/splits.csv"
    assert historical.sha256_portable(splits) == audit["split_manifest_sha256_portable"]
    with splits.open(encoding="utf-8-sig", newline="") as stream:
        assignments = {key(r): r["cluster_id"] for r in csv.DictReader(stream) if r["split"] == "train"}
    assert len(assignments) == 3497 and len(set(assignments.values())) == 21
    pairs = list(jsonl(AUDIT / "historical_training_pairs.jsonl.gz"))
    assert len(pairs) == 3466
    assert historical.stable_hash([key(r) for r in pairs]) == frozen["ordered_example_keys_sha256"]
    assert set(assignments) - {key(r) for r in pairs} == {tuple(k) for k in frozen["excluded_keys"]}
    docs = {d["kegg_id"]: d["text"] for d in historical.retrieval.load_catalog()}
    neg_sources = Counter()
    for row in pairs:
        assert assignments[key(row)] == row["cluster_id"] and row["positive_ids"]
        historical.validate_negative_list(row)
        assert Counter(n["source"] for n in row["negatives"]) == {"bm25": 2, "random": 1}
        assert set(row["positive_ids"]) <= docs.keys()
        for n in row["negatives"]:
            assert n["kegg_id"] in docs and not historical.is_equivalent(
                n["kegg_id"], row["positive_ids"], "brite_orthology")
            neg_sources[n["source"]] += 1
    q = {(key(r), r["mode"]): r["text"] for r in jsonl(REP / "queries.jsonl.gz")
         if r["split"] == "train" and r["mode"] in ARMS}
    assert set(q) == {(k, m) for k in assignments for m in ARMS}
    examples = {m: [{**r, "split": "train", "query": q[key(r), m]} for r in pairs] for m in ARMS}
    for items in examples.values():
        historical.assert_train_only(items)
        historical.assert_no_kegg_leakage([r["query"] for r in items], where="Phase 3D.7c training")
    schedule = {str(epoch): historical.full_epoch_layout(len(pairs), cfg, epoch) for epoch in range(1, 4)}
    assert all(Counter(i for g in layout for b in g for i in b) == Counter(range(len(pairs)))
               for layout in schedule.values())
    steps = sum(map(len, schedule.values()))
    assert steps == cfg.max_optimizer_steps == 1302 and cfg.warmup_steps == 131
    config = {"historical_hyperparameters": asdict(cfg), "arm_query_templates": list(ARMS),
              "initialization": snapshot, "optimizer_updates_per_epoch": list(map(len, schedule.values())),
              "total_optimizer_groups": steps, "order_sha256": historical.stable_hash(schedule),
              "selection_hierarchy": list(HIERARCHY), "selection_scope": "969 frozen validation reactions",
              "epoch_zero_eligible": True, "training_protocol_sha256": sha(HERE / "training_protocol.md"),
              "query_archive_sha256": sha(REP / "queries.jsonl.gz"), "evaluation_device": "cuda",
              "evaluation_precision": "float32, TF32 off", "evaluation_batch": 64,
              "no_internal_split": True, "no_held_out_payload_access": True}
    save(HERE / "training_config.json", config)
    save(HERE / "training_population_manifest.json", {
        "assigned": 3497, "usable": len(pairs), "clusters": sorted(set(assignments.values())),
        "cluster_assigned_counts": dict(sorted(Counter(assignments.values()).items())),
        "cluster_usable_counts": dict(sorted(Counter(r["cluster_id"] for r in pairs).items())),
        "excluded_no_catalog_positive": frozen["excluded_keys"],
        "split_manifest_portable_sha256": audit["split_manifest_sha256_portable"],
        "ordered_keys_sha256": frozen["ordered_example_keys_sha256"],
        "ordered_example_sha256_by_arm": {m: historical.stable_hash(e) for m, e in examples.items()}})
    save(HERE / "negative_sampling_verification.json", {
        "count": sum(neg_sources.values()), "by_source": dict(neg_sources),
        "historical_example_sha256": frozen["dataset_sha256"],
        "verified_training_pairs_sha256": frozen["historical_training_pairs_sha256"],
        "accepted_positives_preserved": True, "pairwise_positive_and_EC_KO_overlap_rechecked": True,
        "validation_used_for_mining": False, "regenerated": False})
    return cfg, directory, examples, docs


def weight_hash(model):
    digest = hashlib.sha256()
    for key_name, value in sorted(model.state_dict().items()):
        digest.update(key_name.encode() + b"\0")
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train(root, only=None):
    historical, torch = setup(root)
    from transformers import AutoModel, AutoTokenizer
    cfg, local, examples, docs = inputs(root, historical)
    chosen = tuple(only) if only else ARMS
    device = torch.device("cuda")
    checkpoint_manifest = []
    metrics = []
    initial_hashes = {}
    for arm in ARMS:
        output = HERE / "_checkpoints" / arm
        output.mkdir(parents=True, exist_ok=True)
        if arm not in chosen:
            continue
        historical._seed_everything(cfg.seed)
        tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
        model = AutoModel.from_pretrained(local, local_files_only=True).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
        scheduler = historical._linear_schedule(optimizer, warmup_steps=cfg.warmup_steps,
                                                total_steps=cfg.max_optimizer_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=128.)
        assert not optimizer.state and scheduler.last_epoch == 0
        dataset_hash = historical.stable_hash(examples[arm])
        state = {"completed_epoch": 0, "active_epoch": None, "update_group_cursor": 0, "optimizer_step": 0,
                 "examples_processed": 0}
        initial = weight_hash(model)
        fresh = {"initial_weights_sha256": initial, "fresh_optimizer": True, "scheduler_initial_epoch": 0,
                 "snapshot_files": read(HERE / "training_config.json")["initialization"]["files"]}
        initial_hashes[arm] = initial
        if len(initial_hashes) == 2:
            assert len(set(initial_hashes.values())) == 1
        init_file = output / "initialization.json"
        if init_file.exists():
            assert read(init_file) == fresh
        else:
            save(init_file, fresh)
        epoch0 = output / "_checkpoints/epoch_0.pt"
        if not epoch0.exists():
            historical.save_checkpoint(epoch0, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                                       state=state, config=cfg, dataset_hash=dataset_hash)
        latest = output / "_checkpoints/latest.pt"
        if latest.exists():
            state = historical.load_checkpoint(latest, model=model, optimizer=optimizer, scheduler=scheduler,
                                               scaler=scaler, config=cfg, dataset_hash=dataset_hash)
            if state["completed_epoch"] != cfg.epochs or state.get("active_epoch") is not None:
                raise RuntimeError("Incomplete arm found; replay it from epoch zero in a clean run directory")
        checkpoint_manifest.append(record_checkpoint(epoch0, arm, 0, dataset_hash))
        for epoch in range(1, cfg.epochs + 1):
            path = output / f"training_metrics_epoch_{epoch}.json"
            if epoch <= state["completed_epoch"]:
                measured = read(path)
            else:
                measured, state = historical.train_one_full_epoch(
                    examples[arm], cfg, epoch=epoch, model=model, tokenizer=tokenizer, device=device,
                    optimizer=optimizer, scheduler=scheduler, scaler=scaler, state=state,
                    out=output, docs=docs, dataset_hash=dataset_hash)
                print(f"{arm} epoch {epoch}: {measured['mean_training_loss']:.5f} loss, "
                      f"{measured['training_seconds']:.1f}s, {measured['skipped_optimizer_updates']} skipped", flush=True)
            metrics.append({"arm": arm, **{k: measured[k] for k in ("epoch", "mean_training_loss", "examples_processed_epoch",
                "optimizer_updates_epoch", "optimizer_updates_total", "skipped_optimizer_updates",
                "training_seconds", "peak_allocated_vram_bytes", "peak_reserved_vram_bytes")},
                "lr_first_update": measured["learning_rate_trajectory"][0],
                "lr_last_update": measured["learning_rate_trajectory"][-1]})
            checkpoint = output / f"_checkpoints/epoch_{epoch}.pt"
            require(checkpoint, measured["checkpoint"]["sha256"])
            checkpoint_manifest.append(record_checkpoint(checkpoint, arm, epoch, dataset_hash))
        assert state["examples_processed"] == 3 * len(examples[arm])
        del model, optimizer, scheduler, scaler
        torch.cuda.empty_cache()
        table("training_metrics.csv", metrics)
        save(HERE / "checkpoint_manifest.json", {"initial_weights_sha256": initial_hashes, "checkpoints": checkpoint_manifest})


def record_checkpoint(path, arm, epoch, dataset):
    return {"arm": arm, "epoch": epoch, "path": path.relative_to(HERE).as_posix(),
            "bytes": path.stat().st_size, "sha256": sha(path), "training_example_sha256": dataset}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reviewed_checkout", type=Path)
    args = ap.parse_args()
    train(args.reviewed_checkout.resolve())
