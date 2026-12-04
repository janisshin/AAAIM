"""Full-catalog matched CUDA float32 inference. No validation labels are read."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import gzip
import json

from train import ARMS, HERE, REP, jsonl, key, peak_working_set, read, require, save, setup, sha

MAY = "May-Sershen"


def encode(model, tokenizer, texts, batch, torch):
    vectors = []
    with torch.inference_mode():
        for pos in range(0, len(texts), batch):
            data = tokenizer(texts[pos:pos + batch], padding=True, truncation=True,
                             max_length=256, return_tensors="pt")
            output = model(**{k: t.to("cuda") for k, t in data.items()}).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(output, p=2, dim=1))
    return torch.cat(vectors)


def fixed_lexical(ec_tree):
    folder = ec_tree / "benchmark/phase3d/ec_eligibility"
    recorded = read(folder / "provenance.json")
    phase = read(REP / "provenance.json")
    require(folder / "component_rankings.npz", phase["phase3d7a_ranking_sha256"])
    require(folder / "queries.jsonl.gz", phase["phase3d7a_queries_sha256"])
    require(folder / "ranking_index.jsonl.gz", recorded["frozen_files"]["ranking_index.jsonl.gz"])
    lexical = {(key(r), r["policy"]): r for r in jsonl(folder / "ranking_index.jsonl.gz") if r["policy"] in {"P0", "P1"}}
    prior_queries = {(key(r), r["policy"]): r["bm25_sha256"] for r in jsonl(folder / "queries.jsonl.gz")
                     if r["policy"] in {"P0", "P1"}}
    return folder, lexical, prior_queries


def run(root, ec_tree):
    h, torch = setup(root)
    import numpy as np
    from transformers import AutoModel, AutoTokenizer

    cfg = read(HERE / "training_config.json")
    require(HERE / "training_protocol.md", cfg["training_protocol_sha256"])
    require(REP / "queries.jsonl.gz", cfg["query_archive_sha256"])
    rep = read(REP / "provenance.json")
    require(h.retrieval.CATALOG, rep["catalog_sha256"])
    checkpoints = read(HERE / "checkpoint_manifest.json")
    assert len(checkpoints["checkpoints"]) == 8 and len(set(checkpoints["initial_weights_sha256"].values())) == 1
    records = {(r["arm"], r["epoch"]): r for r in checkpoints["checkpoints"]}
    folder, lexical, prior_queries = fixed_lexical(ec_tree)
    queries = defaultdict(dict)
    keys = {}
    for r in jsonl(REP / "queries.jsonl.gz"):
        if r["split"] not in {"validation", MAY} or r["mode"] not in {"Q0", *ARMS}:
            continue
        k = key(r)
        queries[r["mode"]][k] = r["text"]
        for policy in ("P0", "P1"):
            assert r["fixed_bm25_sha256"][policy] == prior_queries[k, policy]
        keys[k] = {"model_id": k[0], "reaction_id": k[1], "split": r["split"], "cluster_id": r["cluster_id"],
                   "P0_BM25_index": lexical[k, "P0"]["bm25_index"], "P1_BM25_index": lexical[k, "P1"]["bm25_index"],
                   "P1_has_ec": bool(lexical[k, "P1"]["eligible_ecs"])}
    val_count = sum(r["split"] == "validation" for r in keys.values())
    assert val_count == 969 and len(keys) == 991 and all(q.keys() == keys.keys() for q in queries.values())
    with np.load(folder / "component_rankings.npz") as prior:
        prior_catalog = prior["ids"].tolist()
    documents = h.retrieval.load_catalog()
    ids = [d["kegg_id"] for d in documents]
    assert ids == prior_catalog
    texts = [d["text"] for d in documents]
    ordered = sorted(keys)
    out = HERE / "_rankings"
    mats = HERE / "_embeddings"
    out.mkdir(exist_ok=True)
    mats.mkdir(exist_ok=True)
    with (out / "keys.jsonl.gz").open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as gz:
        for k in ordered:
            gz.write((json.dumps(keys[k], separators=(",", ":")) + "\n").encode())
    original = root / cfg["initialization"]["local_directory"]
    for filename, checksum in cfg["initialization"]["files"].items():
        require(original / filename, checksum)
    require(REP / "encoder_inputs.jsonl.gz", read(REP / "config.json")["frozen_inputs"]["encoder_inputs.jsonl.gz"])
    tokenizer = AutoTokenizer.from_pretrained(original, local_files_only=True)
    seen = set()
    for row in jsonl(REP / "encoder_inputs.jsonl.gz"):
        if row["split"] == "train" or row["mode"] not in queries:
            continue
        obs = tokenizer(queries[row["mode"]][key(row)], truncation=True, max_length=256)
        assert all(obs[field] == vals for field, vals in row["input"].items())
        seen.add((key(row), row["mode"]))
    assert len(seen) == 3 * len(keys)
    phase_b = read(root / "benchmark/phase3/phase3b_full/selected_checkpoint.json")["selected_checkpoint"]
    snapshot = root / phase_b["path"]
    require(snapshot, phase_b["sha256"])
    jobs = [("epoch0_shared", records["Q1", 0], ARMS), *
            [(f"{arm}_epoch{i}", records[arm, i], (arm,)) for arm in ARMS for i in (1, 2, 3)],
            ("phase3b", {"sha256": phase_b["sha256"]}, ("Q0", *ARMS))]
    manifest = []
    for label, checkpoint, modes in jobs:
        timer = perf_counter()
        local_file = snapshot if label == "phase3b" else HERE / checkpoint["path"]
        require(local_file, checkpoint["sha256"])
        model = AutoModel.from_pretrained(original, local_files_only=True)
        model.load_state_dict(torch.load(local_file, map_location="cpu", weights_only=True)["model_state"])
        model = model.to(device="cuda", dtype=torch.float32).eval()
        torch.cuda.reset_peak_memory_stats()
        start_docs = perf_counter()
        matrix = encode(model, tokenizer, texts, cfg["evaluation_batch"], torch)
        doc_array = matrix.cpu().numpy()
        docs_time = perf_counter() - start_docs
        matrix_path = mats / f"{label}.npy"
        np.save(matrix_path, doc_array)
        distance_runtime = []
        for mode in modes:
            start = perf_counter()
            input_texts = [queries[mode][k] for k in ordered]
            distinct = list(dict.fromkeys(input_texts))
            index = {q: i for i, q in enumerate(distinct)}
            vectors = encode(model, tokenizer, distinct, cfg["evaluation_batch"], torch)
            torch.cuda.synchronize()
            encode_runtime = perf_counter() - start
            tick = perf_counter()
            scores = torch.mm(vectors, matrix.T).cpu().numpy()
            order = np.argsort(-scores, axis=1, kind="stable")[np.asarray([index[q] for q in input_texts])]
            order = order.astype(np.uint16)
            del scores, vectors
            elapsed_score = perf_counter() - tick
            dest = out / f"{label}_{mode}.npz"
            np.savez_compressed(dest, ids=np.array(ids), order=order)
            distance_runtime.append({"query_mode": mode, "dense_rank_sha256": sha(dest),
                "dense_rank_path": dest.relative_to(HERE).as_posix(), "unique_query_texts": len(distinct),
                "query_encode_seconds": encode_runtime, "score_sort_seconds": elapsed_score})
        manifest.append({"label": label, "checkpoint_sha256": checkpoint["sha256"],
            "matrix_sha256": sha(matrix_path), "matrix_path": matrix_path.relative_to(HERE).as_posix(),
            "matrix_bytes": matrix_path.stat().st_size, "matrix_dtype": "float32", "shape": list(matrix.shape),
            "document_reencoding_seconds": docs_time, "total_seconds": perf_counter() - timer,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(), "representations": distance_runtime})
        print(f"Frozen {label}: documents {docs_time:.1f}s, "
              f"{sum(r['query_encode_seconds'] for r in distance_runtime):.1f}s query encoding.", flush=True)
        del model, matrix, doc_array
        torch.cuda.empty_cache()
    save(HERE / "candidate_freeze.json", {
        "training_config_sha256": sha(HERE / "training_config.json"),
        "catalog_sha256": rep["catalog_sha256"], "checkpoint_manifest_sha256": sha(HERE / "checkpoint_manifest.json"),
        "lexical_component_sha256": sha(folder / "component_rankings.npz"),
        "lexical_index_sha256": sha(folder / "ranking_index.jsonl.gz"),
        "ordered_keys_sha256": sha(out / "keys.jsonl.gz"), "evaluation_device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "document_template": cfg["historical_hyperparameters"]["document_template"],
        "dtype": "float32", "tf32": False, "validated_query_count": val_count,
        "may_query_count": len(keys) - val_count, "token_tensor_parity_rows": len(seen),
        "rank_process_peak_cpu_working_set_bytes": peak_working_set(), "entries": manifest})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reviewed_checkout", type=Path)
    cli.add_argument("ec_worktree", type=Path)
    args = cli.parse_args()
    run(args.reviewed_checkout.resolve(), args.ec_worktree.resolve())
