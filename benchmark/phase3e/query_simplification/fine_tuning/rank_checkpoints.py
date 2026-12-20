"""Freeze validation or selected-checkpoint May rankings without reference labels."""
import argparse
import lzma
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np

from train_identifier_free import ABLATION, CACHE, HERE, TREE, archive_inputs, setup
from run_ablation import CASE, MAY, dump_jsonl, get_key, jsonl, read, require, retrieval, save, without_chebi
from evaluate_ablation import load_rankings
from resources import peak_working_set

POLICIES = ("P1", "P0")
METHODS = ("bm25", "dense", "rrf")


def no_ec(lexical):
    return lexical.partition("\nReaction enzymes: ")[0]


def fuse(bm25, dense, n):
    depth = retrieval.CONFIG["component_depth"]
    weights = 1 / (retrieval.CONFIG["rrf_k"] + np.arange(1, depth + 1))
    scores = np.zeros(n)
    scores[bm25[:depth]] += weights
    scores[dense[:depth]] += weights
    return np.argsort(-scores, kind="stable").astype(np.uint16)


def encode(model, tokenizer, texts, torch):
    vectors = []
    with torch.inference_mode():
        for pos in range(0, len(texts), 64):
            inputs = tokenizer(texts[pos:pos + 64], padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
            output = model(**{k: v.to("cuda") for k, v in inputs.items()}).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(output, p=2, dim=1))
    return torch.cat(vectors)


def verify_matrix(array, n):
    assert array.shape == (n, 384) and array.dtype == np.float32 and np.isfinite(array).all()
    assert np.allclose(np.linalg.norm(array, axis=1), 1, atol=2e-6)


def load_model(checkpoint, source, torch):
    from transformers import AutoConfig, AutoModel

    model = AutoModel.from_config(AutoConfig.from_pretrained(source, local_files_only=True))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"], strict=True)
    return model.to(device="cuda", dtype=torch.float32).eval()


def rank_new(epoch, queries, docs, ids, source, tokenizer, torch, stage):
    record = next(r for r in read(HERE / "checkpoint_manifest.json")["checkpoints"] if r["epoch"] == epoch)
    checkpoint = HERE / record["path"]
    require(checkpoint, record["sha256"])
    clock = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(checkpoint, source, torch)
    matrix_file = CACHE / f"t3_epoch{epoch}_documents.npy"
    matrix_manifest = matrix_file.with_suffix(".json")
    expected = {"checkpoint_sha256": record["sha256"], "catalog_sha256": retrieval.CATALOG_SHA256,
                "tokenizer_sha256": retrieval.sha256(source / "tokenizer.json"),
                "document_template": retrieval.CONFIG["document_template"], "dtype": "float32",
                "tf32": False, "pooling": "cls", "normalization": "l2", "batch_size": 64}
    docs_time = 0
    if stage == "validation" and not matrix_manifest.exists():
        start = perf_counter()
        matrix = encode(model, tokenizer, docs, torch)
        array = matrix.cpu().numpy()
        verify_matrix(array, len(ids))
        docs_time = perf_counter() - start
        np.save(matrix_file, array)
        save(matrix_manifest, {**expected, "sha256": retrieval.sha256(matrix_file), "shape": list(array.shape)})
    else:
        manifest = read(matrix_manifest)
        assert all(manifest[k] == v for k, v in expected.items())
        require(matrix_file, manifest["sha256"])
        array = np.load(matrix_file, allow_pickle=False)
        verify_matrix(array, len(ids))
        matrix = torch.as_tensor(array, device="cuda")
    start = perf_counter()
    text = [r["Q2_no_chebi"] for r in queries]
    unique = {query: i for i, query in enumerate(dict.fromkeys(text))}
    query_vectors = encode(model, tokenizer, list(unique), torch)
    torch.cuda.synchronize()
    query_seconds = perf_counter() - start
    start = perf_counter()
    similarities = torch.mm(query_vectors, matrix.T).cpu().numpy()
    assert np.isfinite(similarities).all()
    orders = np.argsort(-similarities, axis=1, kind="stable")[[unique[q] for q in text]].astype(np.uint16)
    timing = {"epoch": epoch, "document_seconds": docs_time, "query_seconds": query_seconds,
              "score_sort_seconds": perf_counter() - start, "total_seconds": perf_counter() - clock,
              "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(),
              "matrix_manifest": matrix_manifest.relative_to(HERE).as_posix()}
    return orders, timing


def rank(primary, archive, stage):
    from transformers import AutoTokenizer

    begin = perf_counter()
    selection_digest = None
    _, torch = setup(primary)
    research, _ = archive_inputs(primary, archive)
    candidate = read(research / "fine_tuning/candidate_freeze.json")
    assert (candidate["dtype"], candidate["tf32"]) == ("float32", False)
    manifest = read(HERE / "resource_manifest.json")
    source = primary / manifest["original_snapshot"]["local_directory"]
    for name, digest in manifest["original_snapshot"]["files"].items():
        require(source / name, digest)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    freeze = read(ABLATION / "ranking_freeze.json")
    for name, digest in freeze["sha256"].items():
        require(ABLATION / name, digest)
    queries = list(jsonl(ABLATION / "queries.jsonl.gz"))
    index = list(jsonl(ABLATION / "ranking_index.jsonl.gz"))
    keys = [get_key(r) for r in index]
    assert keys == [get_key(r) for r in queries]
    subset = [i for i, r in enumerate(index) if r["population"] == (MAY if stage == "may" else stage)]
    queries = [queries[i] for i in subset]
    assert len(queries) == (22 if stage == "may" else 969)
    for row in queries:
        assert without_chebi(row["Q2"]) == row["Q2_no_chebi"]
        row["P0_no_chebi"] = no_ec(row["P1_no_chebi"])
    ec_queries = TREE / "benchmark/phase3d/ec_eligibility/queries.jsonl.gz"
    require(ec_queries, read(research / "provenance.json")["phase3d7a_queries_sha256"])
    archived_p0 = {get_key(row): without_chebi(row["bm25"]) for row in jsonl(ec_queries) if row["policy"] == "P0"}
    assert all(archived_p0[get_key(row)] == row["P0_no_chebi"] for row in queries)
    with np.load(ABLATION / "rankings.npz", allow_pickle=False) as original:
        ids = original["ids"].tolist()
        assert [tuple(k) for k in original["keys"]] == keys
        baseline = load_rankings(original)
        assert np.array_equal(baseline["A0_bm25"], baseline["A1_bm25"])
        bm_a = baseline["A1_bm25"][subset]
        t0 = baseline["A1_dense"][subset]
        t1 = baseline["A3_dense"][subset]
        expected_t0 = baseline["A1_rrf"][subset]
        expected_t1 = baseline["A3_rrf"][subset]
    del baseline
    catalog_path = TREE / "data/kegg/kegg_reaction_features.lzma"
    require(catalog_path, retrieval.CATALOG_SHA256)
    with lzma.open(catalog_path, "rb") as stream:
        catalog = pickle.load(stream)
    assert ids == sorted(catalog) and len(ids) == 12312
    docs = [retrieval.document_text(kid, catalog[kid]) for kid in ids]
    bm = retrieval.BM25([{"kegg_id": kid, "text": text} for kid, text in zip(ids, docs)],
                        k1=retrieval.CONFIG["bm25_k1"], b=retrieval.CONFIG["bm25_b"])
    position = {kid: i for i, kid in enumerate(ids)}
    start = perf_counter()
    stored_no_ec = {}
    bm_b = []
    for row, order in zip(queries, bm_a):
        text = row["P0_no_chebi"]
        if text == row["P1_no_chebi"]:
            bm_b.append(order)
        else:
            if text not in stored_no_ec:
                stored_no_ec[text] = [position[kid] for kid in bm.rank(text, len(ids))]
            bm_b.append(stored_no_ec[text])
    bm_b = np.asarray(bm_b, dtype=np.uint16)
    lexical_time = perf_counter() - start
    arrays = {"P1_bm25": bm_a, "P0_bm25": bm_b, "T0_dense": t0, "T1_dense": t1}
    times = []
    epochs = range(4) if stage == "validation" else [2]
    for epoch in epochs:
        recorded = manifest["archived_q2_epochs"][str(epoch)]
        matrix = recorded["matrix"]
        require(Path(matrix["path"]), matrix["sha256"])
        verify_matrix(np.load(matrix["path"], allow_pickle=False, mmap_mode="r"), len(ids))
        dense = recorded["dense_ranking"]
        require(Path(dense["path"]), dense["sha256"])
        with np.load(dense["path"], allow_pickle=False) as stored:
            assert ids == stored["ids"].tolist() and stored["order"].shape == (991, 12312)
            arrays[f"T2_e{epoch}_dense"] = stored["order"][subset]
    archived_queries = {get_key(row): row["text"] for row in jsonl(research / "queries.jsonl.gz")
                        if row["mode"] == "Q2" and row["split"] == (MAY if stage == "may" else stage)}
    assert all(archived_queries[get_key(row)] == row["Q2"] for row in queries)
    if stage == "may":
        selection_path = HERE / "checkpoint_selection.json"
        selected = read(selection_path)
        require(HERE / "ranking_freeze_validation.json", selected["validation_freeze_sha256"])
        for name, digest in read(ABLATION / "resource_manifest.json")["native_input_sha256"].items():
            require(primary / CASE / name, digest)
        selection_digest = retrieval.sha256(selection_path)
        epochs = [selected["selected_epoch"]]
    else:
        epochs = range(4)
    for epoch in epochs:
        arrays[f"T3_e{epoch}_dense"], timing = rank_new(epoch, queries, docs, ids, source, tokenizer, torch, stage)
        times.append(timing)
        print(f"Frozen {stage} T3 epoch {epoch}: {timing['total_seconds']:.1f}s", flush=True)
    for name in [k.removesuffix("_dense") for k in arrays if k.endswith("_dense")]:
        for policy in POLICIES:
            arrays[f"{name}_{policy}_rrf"] = np.stack([
                fuse(a, b, len(ids)) for a, b in zip(arrays[f"{policy}_bm25"], arrays[f"{name}_dense"])])
    assert np.array_equal(arrays["T0_P1_rrf"], expected_t0)
    assert np.array_equal(arrays["T1_P1_rrf"], expected_t1)

    # Save full dense and lexical orders, and a complete positive-score fusion prefix.
    # The rest of a fused order is the catalog-ordered complement.
    fused_prefix_n = 2 * retrieval.CONFIG["component_depth"]
    ranking_path = CACHE / f"{stage}_rankings.npz"
    np.savez_compressed(ranking_path, ids=ids, **{
        name: values[:, :fused_prefix_n] if name.endswith("_rrf") else values for name, values in arrays.items()})
    query_path = CACHE / f"{stage}_queries.jsonl.gz"
    index_path = HERE / f"{stage}_ranking_index.jsonl.gz"
    dump_jsonl(query_path, queries)
    dump_jsonl(index_path, ({"row": i, **{k: query[k] for k in ("model_id", "reaction_id", "cluster_id", "population")}}
                            for i, query in enumerate(queries)))
    save(HERE / f"ranking_freeze_{stage}.json", {"stage": stage, "query_count": len(queries),
         "checkpoint_selection_sha256": selection_digest,
         "catalog_sha256": retrieval.CATALOG_SHA256, "saved_component_depth": len(ids), "fused_prefix_depth": fused_prefix_n,
         "fusion_tail": "Append all catalog indices absent from prefix in ascending order.",
         "sha256": {path.relative_to(HERE).as_posix(): retrieval.sha256(path)
                    for path in (ranking_path, query_path, index_path)},
         "shared_lexical": "Phase 3E.1 A1 verified P1 without ChEBI",
         "no_ec_lexical": "P0 removes the eligible reaction-enzyme suffix, retaining mapped compounds",
         "document_matrices": {r["matrix_manifest"]: retrieval.sha256(HERE / r["matrix_manifest"]) for r in times}})
    save(CACHE / f"{stage}_ranking_runtime.json", {"seconds": perf_counter() - begin, "new_checkpoints": times,
         "p0_bm25_seconds": lexical_time, "p0_queries_ranked": len(stored_no_ec),
         "cpu_peak_working_set_bytes": peak_working_set()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("stage", choices=("validation", "may"))
    args = parser.parse_args()
    rank(args.primary.resolve(), args.archive.resolve(), args.stage)

