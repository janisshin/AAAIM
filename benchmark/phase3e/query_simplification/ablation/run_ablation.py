"""Replay the Phase 3D.8 control before ranking the Phase 3E.1 ablation."""
import argparse
from collections import Counter
import gzip
import json
import lzma
import os
from pathlib import Path
import pickle
import platform
import re
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[3]
sys.path[:0] = [str(TREE), str(TREE / "benchmark/phase3d/final_integration")]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

import numpy as np
import pandas as pd

from replay import CASE, MAY, METHODS, get_key, jsonl, projection, references, require
from resources import configure, identity, peak_working_set, read, retrieval, save

FINAL = TREE / "benchmark/phase3d/final_integration"
CASE_FILES = ("inputs/MaySershenTBME2016_reaction_assessment.xml", "inputs/final_species.csv")
TAGS = ("archive/phase3d-may-sershen", "archive/phase3d-query-representation",
        "archive/phase3d-final-implementation")
ACCESSION = re.compile(r"(?<![A-Za-z0-9])CHEBI[:_]\d+(?![A-Za-z0-9])", re.I)
CH_FIELD = r"ChEBI=CHEBI:\d+(?:,CHEBI:\d+)*"
ONLY_FIELD = re.compile(r" \[" + CH_FIELD + r"\]")
LEADING_FIELD = re.compile(r"(\[)" + CH_FIELD + r"; ")
LATER_FIELD = re.compile(r"; " + CH_FIELD + r"(?=; |\])")


def without_chebi(text, *, return_positions=False):
    """Drop serialized accessions and empty annotation fields."""
    positions = list(range(len(text))) if return_positions else None
    for pattern, preserve in ((ONLY_FIELD, 0), (LEADING_FIELD, 1), (LATER_FIELD, 0), (ACCESSION, 0)):
        if positions is not None:
            for match in reversed(list(pattern.finditer(text))):
                del positions[match.start() + preserve:match.end()]
        text = pattern.sub(r"\1" if preserve else "", text)
    return (text, positions) if return_positions else text


def dump_jsonl(path, rows):
    with path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mtime=0) as zipped:
        for row in rows:
            zipped.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))


def archived(primary, archive, relative, expected, inventory):
    source = primary / relative
    entry = inventory[relative.as_posix()]
    if entry["sha256"] != expected:
        raise ValueError(f"Archive inventory disagrees with pinned manifest for {relative}")
    require(archive / entry["archive_path"], expected)
    if source.exists():
        require(source, expected)
        return source
    return archive / entry["archive_path"]


def worker_from_archive(primary, archive, inventory):
    resources, current = identity(primary)
    historical = read(FINAL / "resource_manifest.json")
    versions = {name: [historical["identity"][name], current[name]]
                for name in ("torch", "transformers", "numpy")}
    for name, value in historical["identity"].items():
        if name not in versions and current[name] != value:
            raise ValueError(f"Resource identity discrepancy for {name}")
    relative = Path("benchmark/integration_worktrees/phase3d_enrichment/benchmark/phase3d/"
                    "final_integration/_cache/production_documents.npy")
    matrix = archived(primary, archive, relative, historical["matrix_sha256"], inventory)
    worker = object.__new__(retrieval.ReactionRetriever)
    worker.resources = resources
    with lzma.open(resources.catalog_path, "rb") as stream:
        worker.catalog = pickle.load(stream)
    worker.ids = sorted(worker.catalog)
    worker.bm25 = retrieval.BM25([{"kegg_id": kid, "text": retrieval.document_text(kid, worker.catalog[kid])}
                                  for kid in worker.ids], k1=retrieval.CONFIG["bm25_k1"], b=retrieval.CONFIG["bm25_b"])
    worker.model, worker.tokenizer = retrieval.load_encoder(resources.encoder_dir, resources.device)
    worker.embeddings = np.load(matrix, allow_pickle=False)
    worker.provenance = {**retrieval.CONFIG, **current}
    assert len(worker.ids) == 12312
    assert worker.embeddings.shape == (12312, 384) and worker.embeddings.dtype == np.float32
    return worker, {**historical, "identity": current, "runtime_versions_historical_and_current": versions,
                    "matrix_path": str(matrix), "encoder_path": resources.encoder_dir,
                    "catalog_path": resources.catalog_path}


def control_queries(primary, research, worker, output):
    sys.path.extend([str(primary), str(primary / "benchmark/phase3d/metadata_audit")])
    import audit
    from core import annotate_model

    validation = primary / "benchmark/phase3d/validation"
    split = primary / "benchmark/phase3/splits.csv"
    assert audit.sha(split, True) == read(validation / "provenance.json")["verified_frozen_assets"][
        "benchmark/phase3/splits.csv"]
    allowed = {get_key(r): r["cluster_id"] for r in audit.scope(split) if r["split"] == "validation"}
    cfg = read(research / "config.json")
    for file in ("queries.jsonl.gz", "encoder_inputs.jsonl.gz"):
        require(research / file, cfg["frozen_inputs"][file])
    frozen = {(get_key(r), r["mode"]): r["text"] for r in jsonl(research / "queries.jsonl.gz")
              if r["split"] in {"validation", "may_sershen", "May-Sershen", "case_study"} or get_key(r)[0] == MAY}
    expected_p1 = TREE / "benchmark/phase3d/ec_eligibility/queries.jsonl.gz"
    require(expected_p1, read(research / "provenance.json")["phase3d7a_queries_sha256"])
    p1 = {get_key(r): r["bm25"] for r in jsonl(expected_p1) if r["policy"] == "P1"}
    queries, chemistry, _, _ = projection(primary, {k: frozen[k, "Q0"] for k in allowed},
                                           allowed, read(validation / "ranking_freeze.json")["files"])
    assert chemistry == read(FINAL / "resource_manifest.json")["chemical_resources"]
    native_hashes = read(TREE / "benchmark/phase3d/integration/provenance.json")["may_inputs_sha256"]
    model, reviewed = (primary / CASE / f for f in CASE_FILES)
    require(model, native_hashes[0])
    require(reviewed, native_hashes[1])
    frame = pd.read_csv(reviewed, dtype=str).fillna("")
    frame["annotation"] = frame.reaction_input_annotation.where(frame.reaction_input == "yes", "")

    def forbidden(*args, **kwargs):
        raise AssertionError("Provider transport is forbidden")

    result = annotate_model(str(model), annotate="reactions", reaction_resources=worker.resources,
                            species_recommendations_df=frame, reaction_retriever=worker, dry_run=True,
                            reaction_transport=forbidden, save_to=str(output / "_native" / "may"))
    assert result.metrics["provider_attempts"] == 0 and len(result.reaction_evidence) == 22
    for row in result.reaction_evidence:
        evidence = row["query_enrichment"]
        queries[MAY, row["reaction_id"]] = row["query"], evidence["bm25_query"], evidence["dense_query"]

    saved = {get_key(r): r for r in jsonl(research / "encoder_inputs.jsonl.gz")
             if r["mode"] == "Q2" and get_key(r) in queries}
    assert len(allowed) == 969 and set(saved) == set(queries) == set(p1)
    failures = []
    lengths = {}
    for key, (q0, bm, dense) in queries.items():
        effective = worker.tokenizer(dense, truncation=True, max_length=256, return_offsets_mapping=True,
                                     return_special_tokens_mask=True, verbose=False)
        archived_row = saved[key]
        checks = {
            "q0": q0 == frozen[key, "Q0"], "p1": bm == p1[key], "q2": dense == frozen[key, "Q2"],
            "inputs": all(effective[name] == value for name, value in archived_row["input"].items()),
            "offsets": [list(span) for span in effective["offset_mapping"]] == archived_row["offset_mapping"],
            "special_tokens": effective["special_tokens_mask"] == archived_row["special_tokens_mask"],
        }
        if not all(checks.values()):
            failures.append({"key": key, "failed": [name for name, value in checks.items() if not value]})
        lengths[key] = len(worker.tokenizer(dense, truncation=False, verbose=False)["input_ids"])
    parity = {"checked": len(queries), "failures": failures,
              "validation_truncated": sum(lengths[key] > 256 for key in allowed),
              "validation_canonical_entries": sum(name.startswith("canonical:") for key in allowed
                                                   for name in saved[key]["fields"]),
              "validation_canonical_fully_visible": sum(name.startswith("canonical:") and status == "full"
                                                         for key in allowed for name, status in saved[key]["fields"].items())}
    save(output / "baseline_verification.json", {"status": "query_parity", **parity})
    if failures:
        raise ValueError("Substantive A0 query or tokenizer discrepancies. See baseline_verification.json.")
    return queries, allowed, parity, native_hashes


def rank_pairs(worker, queries, keys, previous=None, previous_queries=None):
    names = {kid: i for i, kid in enumerate(worker.ids)}
    results = {method: np.empty((len(keys), len(names)), np.uint16) for method in METHODS}
    depth = retrieval.CONFIG["component_depth"]
    times = Counter()
    for row, key in enumerate(keys):
        _, lexical, dense = queries[key]
        start = perf_counter()
        if previous is not None and lexical == previous_queries[key][1]:
            bm = [worker.ids[i] for i in previous["bm25"][row]]
        else:
            bm = worker.bm25.rank(lexical, len(names))
        times["bm25"] += perf_counter() - start
        start = perf_counter()
        if previous is not None and dense == previous_queries[key][2]:
            dn = [worker.ids[i] for i in previous["dense"][row]]
        else:
            dn = worker.dense_ranking(worker.encode([dense])[0], len(names))
        times["dense"] += perf_counter() - start
        start = perf_counter()
        fused = retrieval.fusion([bm[:depth], dn[:depth]], worker.ids, k=retrieval.CONFIG["rrf_k"])
        times["rrf"] += perf_counter() - start
        for method, order in zip(METHODS, (bm, dn, fused)):
            results[method][row] = [names[kid] for kid in order]
        if (row + 1) % 250 == 0:
            print(f"Ranked {row + 1}/{len(keys)}", flush=True)
    return results, dict(times)


def ranks_for(order, targets):
    if not targets:
        return 0
    matches = np.flatnonzero(np.isin(order, list(targets)))
    return int(matches[0] + 1) if len(matches) else 0


def verify_baseline(worker, ordered, allowed, truth, results, parity, output):
    lookup = {kid: i for i, kid in enumerate(worker.ids)}
    targets = [{lookup[kid] for kid in truth[key] if kid in lookup} for key in ordered]
    valid = [i for i, key in enumerate(ordered) if key in allowed]
    may = [i for i, key in enumerate(ordered) if key[0] == MAY and truth[key]]
    ranks = {method: [ranks_for(row, target) for row, target in zip(results[method], targets)]
             for method in METHODS}
    clusters = pd.Series([0 < ranks["rrf"][i] <= 10 for i in valid]).groupby(
        [allowed[ordered[i]] for i in valid]).mean()
    actual = {"validation": len(valid), "catalog_positive": sum(bool(targets[i]) for i in valid),
              **{f"{m}_recall10_hits": sum(0 < ranks[m][i] <= 10 for i in valid) for m in METHODS},
              "rrf_cluster_macro_recall10_percent": round(100 * clusters.mean(), 2),
              **{f"may_rrf_recall{n}_hits": sum(0 < ranks["rrf"][i] <= n for i in may) for n in (1, 5, 10)},
              "may_reference_reactions": len(may), "may_no_match_reactions": len(ordered) - len(valid) - len(may),
              **{k: v for k, v in parity.items() if k.startswith("validation_")}}
    expected = dict(validation=969, catalog_positive=959, bm25_recall10_hits=944, dense_recall10_hits=911,
                    rrf_recall10_hits=950, rrf_cluster_macro_recall10_percent=84.54, may_rrf_recall1_hits=14,
                    may_rrf_recall5_hits=15, may_rrf_recall10_hits=15, may_reference_reactions=15,
                    may_no_match_reactions=7, validation_truncated=421, validation_canonical_entries=376,
                    validation_canonical_fully_visible=361)
    with np.load(FINAL / "production_top100.npz", allow_pickle=False) as old:
        assert list(map(tuple, old["keys"])) == ordered and list(old["ids"]) == worker.ids
        differences = {m: {"top10_order_changed": int(np.any(old[m][:, :10] != results[m][:, :10], axis=1).sum()),
                           "top100_order_changed": int(np.any(old[m] != results[m][:, :100], axis=1).sum())}
                       for m in METHODS}
    status = "passed" if expected == actual else "failed"
    save(output / "baseline_verification.json", {"status": status, "query_and_tokenizer_parity": parity,
         "expected": expected, "actual": actual, "historical_rank_differences": differences})
    if status != "passed":
        raise ValueError("A0 metrics differ from Phase 3D.8. See baseline_verification.json.")


def run(primary, archive, output, baseline_only):
    import csv
    import subprocess

    start = perf_counter()
    configure()
    output.mkdir(parents=True, exist_ok=True)
    (output / "_native").mkdir(exist_ok=True)
    require(archive / "artifact_manifest.csv", read(archive / "archive_verification.json")["archive_manifest_sha256"])
    with (archive / "artifact_manifest.csv").open(encoding="utf-8", newline="") as stream:
        inventory = {row["relative_to_primary"]: row for row in csv.DictReader(stream)}
    research = primary / "benchmark/integration_worktrees/phase3d_query_representation/benchmark/phase3d/query_representation"
    worker, manifest = worker_from_archive(primary, archive, inventory)
    control, allowed, parity, native_hashes = control_queries(primary, research, worker, output)
    manifest.update(archive_manifest_path=str(archive / "artifact_manifest.csv"),
                    archive_manifest_sha256=retrieval.sha256(archive / "artifact_manifest.csv"),
                    archive_tags={tag: subprocess.check_output(["git", "rev-parse", tag + "^{}"],
                                                               cwd=TREE, text=True).strip() for tag in TAGS},
                    native_input_sha256=dict(zip(CASE_FILES, native_hashes)),
                    frozen_split_sha256=retrieval.sha256(primary / "benchmark/phase3/splits.csv"))
    save(output / "resource_manifest.json", manifest)
    ordered = sorted(control)
    plain = [{"model_id": key[0], "reaction_id": key[1], "cluster_id": allowed.get(key, MAY),
              "equation_participants": control[key][0], "P1": control[key][1], "Q2": control[key][2]}
             for key in ordered]
    dump_jsonl(output / "_native/a0_queries.jsonl.gz", plain)
    print("A0 queries and tokenizer inputs match the archived replay. Ranking control.", flush=True)
    baseline, timings = rank_pairs(worker, control, ordered)
    rank_file = output / "_native/a0_rankings.npz"
    query_file = output / "_native/a0_queries.jsonl.gz"
    np.savez_compressed(rank_file, ids=worker.ids, keys=ordered, **baseline)
    save(output / "_native/a0_freeze.json", {p.name: retrieval.sha256(p) for p in (rank_file, query_file)})
    truth = references(primary, allowed)
    verify_baseline(worker, ordered, allowed, truth, baseline, parity, output)
    print("A0 reproduced all historical gates.", flush=True)
    if not baseline_only:
        from evaluate_ablation import evaluate
        evaluate(primary, output, worker, ordered, allowed, control, baseline, timings, start, research, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--baseline-only", action="store_true")
    options = parser.parse_args()
    run(options.primary.resolve(), options.archive.resolve(), options.output.resolve(), options.baseline_only)

