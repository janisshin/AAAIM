"""Offline replay of the frozen validation and May Phase 3E artifacts."""
import argparse
from collections import Counter
import csv
import gzip
import json
import lzma
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

from core.reaction import grounded, retrieval
from core.reaction.species_evidence import build_queries

PHASE = Path("benchmark/phase3e")
CASE = Path("benchmark/case_studies/may_sershen_retrieval_ablation")
WORKTREES = Path("benchmark/integration_worktrees")
MAY = "May-Sershen"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def require(path, sha):
    if retrieval.sha256(path) != sha:
        raise ValueError(f"Frozen digest mismatch: {path}")


def key(row):
    return row["model_id"], row["reaction_id"]


def matrix_retriever(root, identity, matrix_sha):
    # Reuse the checkpoint-matched matrix with the production query encoder and rankers.
    encoder = root / CASE / "_cache/encoder"
    catalog = TREE / "data/kegg/kegg_reaction_features.lzma"
    archive = root / "benchmark/dist/aaaim-phase3b-selected-epoch1-inference.zip"
    matrix = root / WORKTREES / "phase3d_enrichment/benchmark/phase3d/final_integration/_cache/production_documents.npy"
    for path, field in ((archive, "archive_sha256"), (catalog, "catalog_sha256"),
                        (encoder / "archive_manifest.json", "manifest_sha256"),
                        (encoder / "model.safetensors", "checkpoint_sha256"),
                        (encoder / "tokenizer.json", "tokenizer_sha256"),
                        (encoder / "tokenizer_config.json", "tokenizer_config_sha256")):
        require(path, identity[field])
    retrieval.verify_model_dir(encoder)
    require(matrix, matrix_sha)
    worker = object.__new__(retrieval.ReactionRetriever)
    worker.resources = retrieval.RetrievalResources(str(catalog), str(encoder))
    with lzma.open(catalog, "rb") as stream:
        worker.catalog = pickle.load(stream)  # Verified catalog bytes.
    worker.ids = sorted(worker.catalog)
    worker.bm25 = retrieval.BM25([{"kegg_id": rid, "text": retrieval.document_text(rid, worker.catalog[rid])}
                                 for rid in worker.ids])
    worker.model, worker.tokenizer = retrieval.load_encoder(str(encoder))
    worker.embeddings = np.load(matrix, allow_pickle=False)
    assert worker.embeddings.shape == (12312, 384) and worker.embeddings.dtype == np.float32
    worker.provenance = {**identity, "document_matrix_sha256": matrix_sha}
    return worker


def checked_rankings(fine, cohort):
    freeze = read(fine / f"ranking_freeze_{cohort}.json")
    for artifact, sha in freeze["sha256"].items():
        require(fine / artifact, sha)
    queries = records(fine / f"_artifacts/{cohort}_queries.jsonl.gz")
    index = records(fine / f"{cohort}_ranking_index.jsonl.gz")
    assert list(map(key, queries)) == list(map(key, index))
    assert len(queries) == freeze["query_count"]
    return queries, fine / f"_artifacts/{cohort}_rankings.npz"


def replay(cohort, queries, rankings, projected, lengths, worker):
    differences, significant, ordered = [], [], {}
    depth = retrieval.CONFIG["component_depth"]
    positions = {rid: i for i, rid in enumerate(worker.ids)}
    count = Counter()
    with np.load(rankings, allow_pickle=False) as arrays:
        assert arrays["ids"].tolist() == worker.ids
        for i, row in enumerate(queries):
            k = key(row)
            baseline, bm25, dense = projected[k]
            assert (baseline, bm25, dense) == (row["equation_participants"], row["P1_no_chebi"], row["Q2_no_chebi"]), k
            size = len(worker.tokenizer(dense, truncation=False, verbose=False)["input_ids"])
            assert size == lengths[k], k
            count["truncated"] += size > retrieval.CONFIG["max_length"]
            bm_ids = worker.bm25.rank(bm25, len(worker.ids))
            dense_ids = worker.dense_ranking(worker.encode([dense])[0], len(worker.ids))
            fused = retrieval.fusion([bm_ids[:depth], dense_ids[:depth]], worker.ids,
                                     k=retrieval.CONFIG["rrf_k"])
            ordered[k] = (bm_ids[:depth], dense_ids[:depth], fused[:10])
            methods = (("bm25", "P1_bm25", bm_ids, depth),
                       ("dense", "T1_dense", dense_ids, depth),
                       ("fused", "T1_P1_rrf", fused, 10))
            for method, name, actual, production_depth in methods:
                expected = arrays[name][i]
                observed = np.asarray([positions[rid] for rid in actual[:len(expected)]])
                mismatch = np.flatnonzero(expected != observed)
                count[f"{method}_saved_positions_compared"] += len(expected)
                if mismatch.size:
                    first = int(mismatch[0])
                    record = {"model_id": k[0], "reaction_id": k[1], "method": method,
                              "differing_positions": mismatch.size, "first_rank": first + 1,
                              "frozen_id": worker.ids[expected[first]], "replay_id": worker.ids[observed[first]],
                              "top10_changed": bool(first < 10), "top100_changed": bool(first < 100)}
                    differences.append(record)
                    if first < production_depth:
                        significant.append(record)
            if (i + 1) % 100 == 0:
                print(f"{cohort}: replayed {i + 1}/{len(queries)}", flush=True)
    return ordered, {"query_parity": len(queries), "token_length_parity": len(queries), **count,
                     "ranking_differences": differences, "production_depth_differences": significant}


def main(root, research, out):
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(8)
    threadpool_limits(limits=4, user_api="blas")
    out.mkdir(parents=True, exist_ok=True)
    selector = research / PHASE / "selector_enrichment"
    query = research / PHASE / "query_simplification"
    fine = query / "fine_tuning"
    manifest = read(selector / "resource_manifest.json")
    worker = matrix_retriever(root, manifest["encoder_identity"], manifest["document_matrix_sha256"])
    # Rebuild the validation inputs from the reviewed metadata projection using
    # the production serializers. Import this helper only after production core.
    sys.path.insert(0, str(research / "benchmark/phase3d/final_integration"))
    from replay import projection

    validation, validation_ranks = checked_rankings(fine, "validation")
    may, may_ranks = checked_rankings(fine, "may")
    allowed = {key(r): r["cluster_id"] for r in validation}
    assert len(allowed) == 969 and not any(k[0] == MAY for k in allowed)
    q0 = {key(r): r["equation_participants"] for r in validation}
    hashes = read(root / "benchmark/phase3d/validation/ranking_freeze.json")["files"]
    projected, chemistry, _, _ = projection(root, q0, allowed, hashes)
    assert chemistry == manifest["chemical_resources"]
    lengths = {key(r): int(r["modified_tokens"])
               for r in csv_rows(query / "ablation/tokenization_diagnostics.csv")}
    inputs = root / CASE / "inputs"
    for name, sha in manifest["native_input_sha256"].items():
        require(root / CASE / name, sha)
    original = inputs / "MaySershenTBME2016.xml"
    assessment = inputs / "MaySershenTBME2016_reaction_assessment.xml"
    reviewed = pd.read_csv(inputs / "final_species.csv", dtype=str).fillna("")
    reviewed["annotation"] = reviewed.reaction_input_annotation.where(reviewed.reaction_input == "yes", "")
    original_gate = build_queries(original, include_exchange_reactions=False)
    assessed = build_queries(assessment, reviewed, include_exchange_reactions=False)
    assert len(original_gate) == len(assessed) == 22
    assert not any(r.get("exchange_skipped") for r in original_gate + assessed)
    may_projected = {(MAY, r["reaction_id"]): (r["original_query"], r["query_enrichment"]["bm25_query"],
                                              r["query_enrichment"]["dense_query"]) for r in assessed}
    # Scoring labels are evaluation-only, loaded after retrieval and payload construction.
    may_ordered, may_report = replay("may", may, may_ranks, may_projected, lengths, worker)

    frozen_candidates = {r["reaction_id"]: r["evidence"]
                         for r in records(selector / "candidate_evidence.jsonl.gz")}
    frozen = {(r["reaction_id"], r["arm"]): r for r in records(selector / "request_plan.jsonl.gz")
              if r["repeat"] == 1}
    shared, parity = [], []
    for row in assessed:
        rid = row["reaction_id"]
        bm_ids, dense_ids, fused = may_ordered[MAY, rid]
        evidence = retrieval.evidence_for(worker.catalog, bm_ids, dense_ids)
        assert [e["kegg_id"] for e in evidence] == fused and evidence == frozen_candidates[rid]
        assert row["query_enrichment"]["resources"] == manifest["chemical_resources"]
        rendered = grounded.render_input(row["query"], evidence)
        s3, s4 = (frozen[rid, arm]["body"] for arm in ("S3", "S4"))
        assert rendered == s3["input"] == s4["input"] and grounded.SYSTEM_INSTRUCTIONS == s4["instructions"]
        shared.append({"reaction_id": rid, "target": row["query"], "evidence": evidence,
                       "target_sha256": grounded.digest(row["query"]), "evidence_sha256": grounded.digest(evidence)})
        parity.append({"reaction_id": rid, "s3_target_and_evidence_equal": True, "s4_system_equal": True,
                       "chemical_provenance_equal": True,
                       "historical_s0_s4_complete_id_changed": frozen[rid, "S0"]["payload_sha256"] !=
                                                              frozen[rid, "S4"]["payload_sha256"]})
    write(out / "may_shared_evidence.json", shared)
    write(out / "may_payload_parity.json", {"per_reaction": parity, "count": len(parity)})
    labels_path = root / CASE / "reaction_level_results.csv"
    labels = {(MAY, r["reaction_id"]): set(filter(None, r["expected_kegg_ids"].split(";")))
              for r in csv_rows(labels_path) if r["condition"] == "Baseline" and r["method"] == "rrf"}
    assert labels.keys() == may_ordered.keys() and sum(map(bool, labels.values())) == 15
    paths = (original, assessment, inputs / "final_species.csv", labels_path)
    write(out / "may_input_manifest.json",
          {path.relative_to(root).as_posix(): retrieval.sha256(path) for path in paths})
    write(out / "resource_manifest.json", {**worker.provenance, "chemical_resources": chemistry,
                                          "ranking": retrieval.CONFIG})
    write(out / "may_ssx.json", {"include_exchange_reactions": False, "original_eligible": len(original_gate),
                                "assessment_eligible": len(assessed), "reviewed_no_match_eligible": 7,
                                "provider_requests_prepared": 0, "provider_attempts": 0})
    validation_ordered, report = replay("validation", validation, validation_ranks, projected, lengths, worker)
    validation_refs = root / WORKTREES / "results_generation/benchmark/results_generation/_controlled/validation_v1/references.jsonl"
    validation_labels = {key(r): set(r["ground_truth_kegg_all"].split(";")) for r in records(validation_refs)}
    assert validation_labels.keys() == validation_ordered.keys()
    for orders, refs, cohort_report in ((validation_ordered, validation_labels, report),
                                        (may_ordered, labels, may_report)):
        for idx, method in enumerate(("bm25", "dense", "fused")):
            cohort_report[f"{method}_hits_at_10"] = sum(bool(refs[k].intersection(order[idx][:10]))
                                                        for k, order in orders.items())
        cohort_report["fused_hits_at_1"] = sum(order[2][0] in refs[k] for k, order in orders.items())
        cohort_report["reference_positives"] = sum(map(bool, refs.values()))
    write(out / "retrieval_parity.json", {"validation": report, "may": may_report})
    expected = (944, 916, 949, 41, 15, 15)
    actual = (report["bm25_hits_at_10"], report["dense_hits_at_10"], report["fused_hits_at_10"], report["truncated"],
              may_report["fused_hits_at_1"], may_report["fused_hits_at_10"])
    assert actual == expected, (expected, actual)
    assert not report["production_depth_differences"] and not may_report["production_depth_differences"]
    print(f"Verified metrics: {actual}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("research", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.primary.resolve(), args.research.resolve(), args.output.resolve())
