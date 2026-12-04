"""Freeze fusion and evaluate only the 969 validation and 22 reviewed May rows."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import csv
import gzip
import json
import lzma
import sys

import numpy as np
import pandas as pd

from rank import MAY, fixed_lexical
from train import ARMS, HERE, HIERARCHY, REP, jsonl, key, peak_working_set, read, require, save, sha, table

KS = (1, 5, 10, 20, 50)
METHODS = ("dense", "rrf")
HIST = "Historical_Phase3B"


def fused_order(bm25, dense, n):
    scores = np.zeros(n)
    weights = 1.0 / (60 + np.arange(1, 101))
    scores[bm25[:100]] += weights[:len(bm25[:100])]
    scores[dense[:100]] += weights[:len(dense[:100])]
    return np.argsort(-scores, kind="stable").astype(np.uint16)


def select(m):
    return max(m, key=lambda r: (r["cluster_macro"], -r["lost_vs_epoch0"],
               r["reaction_micro"], r["dense_mrr"], -r["epoch"]))


def read_labels(root, validation_keys):
    sys.path[:0] = [str(root), str(root / "benchmark/phase3d/metadata_audit")]
    import audit
    from benchmark.scripts.phase3_common import parse_kegg_ids
    split = root / "benchmark/phase3/splits.csv"
    split_sha = read(HERE / "training_population_manifest.json")["split_manifest_portable_sha256"]
    assert audit.sha(split, True) == split_sha
    assert validation_keys == {key(r) for r in audit.scope(split) if r["split"] == "validation"}
    models = {k[0] for k in validation_keys}
    # The first-column model allowlist is enforced before decoding mixed payloads.
    labels = {}
    for r in audit.mixed_csv(root / "benchmark/data/reactions.csv", models,
                             ["model_id", "reaction_id", "ground_truth_kegg_all"]):
        k = key(r)
        if k in validation_keys:
            assert k not in labels
            labels[k] = set(parse_kegg_ids(r["ground_truth_kegg_all"]))
    assert set(labels) == validation_keys
    case = root / "benchmark/case_studies/may_sershen_retrieval_ablation/reaction_level_results.csv"
    with case.open(encoding="utf-8-sig", newline="") as stream:
        may = {(MAY, r["reaction_id"]): set(filter(None, r["expected_kegg_ids"].split(";")))
               for r in csv.DictReader(stream) if r["condition"] == "Baseline" and r["method"] == "rrf"}
    assert len(may) == 22 and sum(bool(v) for v in may.values()) == 15
    return labels | may


def archive(root, ec_tree):
    cfg = read(HERE / "training_config.json")
    freeze = read(HERE / "candidate_freeze.json")
    require(HERE / "training_config.json", freeze["training_config_sha256"])
    require(HERE / "checkpoint_manifest.json", freeze["checkpoint_manifest_sha256"])
    assert tuple(cfg["selection_hierarchy"]) == HIERARCHY
    keyfile = HERE / "_rankings/keys.jsonl.gz"
    require(keyfile, freeze["ordered_keys_sha256"])
    keys = list(jsonl(keyfile))
    assert len(keys) == 991 and len({key(r) for r in keys}) == 991
    folder, _, _ = fixed_lexical(ec_tree)
    require(folder / "component_rankings.npz", freeze["lexical_component_sha256"])
    require(folder / "ranking_index.jsonl.gz", freeze["lexical_index_sha256"])
    with np.load(folder / "component_rankings.npz") as stored:
        ids = stored["ids"].tolist()
        lexical = stored["bm25"][:, :100].copy()
    position = {kid: i for i, kid in enumerate(ids)}
    n = len(ids)
    ranks = {}
    full_fusion = {}
    for item in freeze["entries"]:
        require(HERE / item["matrix_path"], item["matrix_sha256"])
        for rep in item["representations"]:
            label = item["label"]
            q = rep["query_mode"]
            name = f"{q}_epoch0" if label == "epoch0_shared" else f"Phase3B_{q}" if label == "phase3b" else label
            path = HERE / rep["dense_rank_path"]
            require(path, rep["dense_rank_sha256"])
            with np.load(path) as data:
                assert data["ids"].tolist() == ids and data["order"].shape == (991, 12312)
                ranks[name] = data["order"]
            for p in ("P0", "P1"):
                full_fusion[name, p] = np.stack(
                    [fused_order(lexical[r[p + "_BM25_index"]], dense, n) for r, dense in zip(keys, ranks[name])])
    assert len(ranks) == 11
    previous = REP.parent / "integration/frozen_top100.jsonl.gz"
    require(previous, read(REP / "provenance.json")["phase3d6_candidate_sha256"])
    hist = {}
    for _, preset, k, _, orders in jsonl(previous):
        if preset == "baseline":
            item = tuple(k) if isinstance(k, list) else (MAY, k)
            hist[item] = orders
    assert {key(r) for r in keys} == hist.keys()
    # Use the actual Phase 3B archived validation rankings. The historical
    # May configuration comes from the reviewed Phase 3D.6 replay instead.
    historical_paths = ("benchmark/phase3/retrieval_baselines/rankings_bm25.jsonl",
        "benchmark/phase3/phase3b_full/rankings_epoch_1.jsonl",
        "benchmark/phase3/phase3b_fusion/rankings_bm25_trained_epoch1_rrf.jsonl.xz")
    historical_hashes = read(root / "benchmark/phase3d/validation/provenance.json")["verified_frozen_assets"]
    historical_components = []
    for rel in historical_paths:
        path = root / rel
        require(path, historical_hashes[rel])
        opener = lzma.open if path.suffix == ".xz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            current = {key(r): r["ranked_ids"] for r in map(json.loads, stream)}
        assert set(current) == {key(r) for r in keys if r["split"] == "validation"}
        historical_components.append(current)
    for k in historical_components[0]:
        hist[k] = [item[k] for item in historical_components]
    ranks[HIST] = np.array([[position[i] for i in hist[key(r)][1]] for r in keys], dtype=np.uint16)
    historic_fused = []
    for r, dense in zip(keys, ranks[HIST]):
        lists = hist[key(r)]
        complete = fused_order(np.array([position[i] for i in lists[0]]), dense, n)
        assert [ids[i] for i in complete[:len(lists[2])]] == lists[2]
        historic_fused.append(complete)
    full_fusion[HIST, "Historical"] = np.stack(historic_fused)
    # Freeze concrete fused prefixes as well as the exact rule and components
    # needed to reconstruct the zero-score tail before loading labels.
    out = HERE / "_rankings/fused_top100.npz"
    np.savez_compressed(out, ids=np.asarray(ids),
                        **{name + "_" + p: matrix[:, :100] for (name, p), matrix in full_fusion.items()})
    save(HERE / "fusion_freeze.json", {
        "candidate_freeze_sha256": sha(HERE / "candidate_freeze.json"),
        "fusion_sha256": sha(out), "fused_prefix_path": out.relative_to(HERE).as_posix(),
        "historical_may_candidate_sha256": sha(previous),
        "historical_validation_rankings_sha256": {name: historical_hashes[name] for name in historical_paths},
        "rrf_k": 60,
        "component_depth": 100, "full_order_tail": "ascending catalog ID for zero-score ties",
        "historical_dense_mrr_depth": 100, "matched_dense_and_fused_mrr_depth": len(ids)})
    # No reference labels have been accessed to construct any ranking above.
    labels = read_labels(root, {key(r) for r in keys if r["split"] == "validation"})
    return keys, labels, ranks, full_fusion, ids


def rank_of(order, target):
    if not target:
        return None
    targets = np.flatnonzero(np.isin(order, target))
    return int(targets[0]) + 1 if len(targets) else None


def hit(rank, k=10):
    return rank is not None and rank <= k


def summarize(members, scored, name, policy, method):
    data = [scored[k, name, policy] for k in members]
    vals = pd.DataFrame([{"model": r["model_id"], "cluster": r["cluster_id"],
                          **{f"recall_at_{cut}": hit(r[f"{method}_rank"], cut) for cut in KS},
                          "mrr": 1.0 / r[f"{method}_rank"] if r[f"{method}_rank"] else 0} for r in data])
    fields = [f"recall_at_{n}" for n in KS] + ["mrr"]
    return {"reaction_micro": vals[fields].mean().to_dict(),
            "model_macro": vals.groupby("model")[fields].mean().mean().to_dict(),
            "cluster_macro": vals.groupby("cluster")[fields].mean().mean().to_dict()}


def scores(keys, labels, dense, fused, ids):
    scored = {}
    doc_ids = {kid: i for i, kid in enumerate(ids)}
    for (name, p), rank in fused.items():
        component = dense[name]
        for r, d, f in zip(keys, component, rank):
            k = key(r)
            target_ids = [doc_ids[kid] for kid in labels[k] if kid in doc_ids]
            packet = {**r, "configuration": name, "policy": p, "expected": "|".join(sorted(labels[k])),
                      "catalog_positive": bool(target_ids), "dense_rank": rank_of(d, target_ids),
                      "rrf_rank": rank_of(f, target_ids), "dense_top10": "|".join(ids[i] for i in d[:10]),
                      "rrf_top10": "|".join(ids[i] for i in f[:10])}
            scored[k, name, p] = packet
    return scored


def get_cohorts(keys, scored):
    retention = defaultdict(dict)
    with (REP / "truncation_audit.csv").open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["split"] == "validation" and r["mode"] in ARMS:
                retention[key(r)][r["mode"]] = r
    cohorts = defaultdict(list)
    for row in keys:
        if row["split"] != "validation":
            continue
        k = key(row)
        q1, q2 = retention[k]["Q1"], retention[k]["Q2"]
        tests = {"all": True, "catalog_positive": scored[k, "Q1_epoch0", "P1"]["catalog_positive"],
                 "canonical_enriched": int(q1["canonical_entries"]) > 0,
                 "no_new_canonical_names": not int(q1["canonical_entries"]),
                 "Q1_truncated": q1["truncated"] == "True", "Q2_truncated": q2["truncated"] == "True",
                 "Q2_retains_additional_canonical": int(q2["canonical_full"]) > int(q1["canonical_full"]),
                 "short_Q1_at_most_128": int(q1["untruncated_tokens"]) <= 128,
                 "medium_Q1_129_to_256": 128 < int(q1["untruncated_tokens"]) <= 256,
                 "long_Q1_above_256": int(q1["untruncated_tokens"]) > 256,
                 "P1_EC_enriched": row["P1_has_ec"], "P1_no_EC": not row["P1_has_ec"]}
        for kind, include in tests.items():
            if include:
                cohorts[kind].append(k)
    assert len(cohorts["all"]) == 969
    return cohorts


def measure(cohorts, scored, settings):
    records = []
    for cohort, group in cohorts.items():
        for name, p in settings:
            for method in METHODS:
                for agg, m in summarize(group, scored, name, p, method).items():
                    records.append({"cohort": cohort, "configuration": name, "policy": p, "method": method,
                                    "aggregation": agg, "n": len(group),
                                    "mrr_depth": 100 if name == HIST and method == "dense" else 12312, **m})
    return records


def paired(keys, scored, settings, cohort):
    clusters, groups = np.unique([scored[k, "Q1_epoch0", "P1"]["cluster_id"] for k in keys], return_inverse=True)
    draw = (np.random.default_rng(37).integers(0, len(clusters), (10000, len(clusters))) if len(clusters) > 1 else None)
    size = np.bincount(groups)
    records = []
    for before, after, p in settings:
        for method in METHODS:
            early = np.array([hit(scored[k, before, p][method+"_rank"]) for k in keys], dtype=int)
            late = np.array([hit(scored[k, after, p][method+"_rank"]) for k in keys], dtype=int)
            delta = late - early
            c = np.bincount(groups, weights=delta)
            cm = c / size
            micro = np.quantile(c[draw].sum(1) / size[draw].sum(1), [.025, .975]) if draw is not None else (None, None)
            macro = np.quantile(cm[draw].mean(1), [.025, .975]) if draw is not None else (None, None)
            records.append({"cohort": cohort, "before": before, "after": after, "policy": p, "method": method,
                            "n": len(keys), "recovered": int((delta == 1).sum()), "lost": int((delta == -1).sum()),
                            "delta_micro": delta.mean(), "delta_cluster_macro": cm.mean(),
                            "micro_ci_low": micro[0], "micro_ci_high": micro[1],
                            "macro_ci_low": macro[0], "macro_ci_high": macro[1],
                            "clusters_better": int((c > 0).sum()), "clusters_worse": int((c < 0).sum())})
    return records


def main(root, ec_tree):
    t = perf_counter()
    keys, labels, dense, fused, ids = archive(root, ec_tree)
    scored = scores(keys, labels, dense, fused, ids)
    cohorts = get_cohorts(keys, scored)
    val = cohorts["all"]
    selection = {}
    for arm in ARMS:
        items = []
        for epoch in range(4):
            name = f"{arm}_epoch{epoch}"
            rr = summarize(val, scored, name, "P1", "rrf")
            den = summarize(val, scored, name, "P1", "dense")
            lost = sum(hit(scored[k, f"{arm}_epoch0", "P1"]["rrf_rank"]) and
                       not hit(scored[k, name, "P1"]["rrf_rank"]) for k in val)
            items.append({"configuration": name, "epoch": epoch, "cluster_macro": rr["cluster_macro"]["recall_at_10"],
                          "lost_vs_epoch0": lost, "reaction_micro": rr["reaction_micro"]["recall_at_10"],
                          "dense_mrr": den["reaction_micro"]["mrr"]})
        selection[arm] = {"selected": select(items), "epochs": items}
    save(HERE / "checkpoint_selection.json", {"hierarchy": list(HIERARCHY), "selection": selection,
                                              "data_scope": "969 frozen validation reactions"})
    q1, q2 = (selection[m]["selected"]["configuration"] for m in ARMS)
    table("validation_metrics.csv", measure({"all": val, "catalog_positive": cohorts["catalog_positive"]}, scored, fused))
    table("stratified_metrics.csv", measure({k: v for k, v in cohorts.items() if k not in {"all", "catalog_positive"}},
                                           scored, fused))
    per_cluster, per_model = defaultdict(list), defaultdict(list)
    for k in val:
        per_cluster[scored[k, q1, "P1"]["cluster_id"]].append(k)
        per_model[k[0]].append(k)
    table("per_cluster_metrics.csv", measure(per_cluster, scored, fused))
    table("per_model_metrics.csv", measure(per_model, scored, fused))
    comparison_jobs = [(a, b, p) for p in ("P0", "P1") for a, b in (
        ("Q1_epoch0", q1), ("Q2_epoch0", q2), ("Q1_epoch0", "Q2_epoch0"), (q1, q2),
        ("Phase3B_Q0", q1), ("Phase3B_Q0", q2), ("Phase3B_Q1", q1), ("Phase3B_Q1", q2),
        ("Phase3B_Q2", q2), ("Phase3B_Q1", "Phase3B_Q2"))]
    table("paired_comparisons.csv", [r for cohort, group in cohorts.items()
          for r in paired(group, scored, comparison_jobs, cohort)])
    may_pos = [k for k in labels if k[0] == MAY and labels[k]]
    may_rows = [r for (k, name, p), r in scored.items() if k[0] == MAY and
                (name in {q1, q2, "Phase3B_Q0", "Phase3B_Q1", "Phase3B_Q2", HIST})]
    assert len(may_pos) == 15 and sum(k[0] == MAY and not v for k, v in labels.items()) == 7
    table("may_sershen_results.csv", may_rows)
    table("may_sershen_metrics.csv", measure({"reviewed_positive": may_pos}, scored,
          [(name, p) for name, p in fused if name in {q1, q2, "Phase3B_Q0", "Phase3B_Q1", "Phase3B_Q2", HIST}]))
    table("reaction_level_results.csv", [r for (k, name, p), r in scored.items() if k[0] != MAY])
    transitions = []
    for k in val:
        for a, b, p in comparison_jobs:
            if p != "P1":
                continue
            r0, r1 = scored[k, a, p], scored[k, b, p]
            for m in METHODS:
                if hit(r0[m+"_rank"]) != hit(r1[m+"_rank"]):
                    transitions.append({"model_id": k[0], "reaction_id": k[1], "cluster_id": r0["cluster_id"],
                        "before": a, "after": b, "method": m, "reference": r0["expected"],
                        "rank_before": r0[m+"_rank"], "rank_after": r1[m+"_rank"],
                        "outcome": "recovered" if hit(r1[m+"_rank"]) else "lost"})
    table("top10_transitions.csv", transitions)
    provenance = {"base_commit": "6f7e453ba1e71cefcf92948fb1f3341901b5a820",
        "roadmap_commit": "1a270c7a3e4c79555786d87970231633bca3cf2e",
        "training_config_sha256": sha(HERE / "training_config.json"),
        "historical_training_script_sha256": read(REP / "training_split_audit/provenance.json")["historical_script_sha256"],
        "training_population_manifest_sha256": sha(HERE / "training_population_manifest.json"),
        "negative_sampling_verification_sha256": sha(HERE / "negative_sampling_verification.json"),
        "candidate_freeze_sha256": sha(HERE / "candidate_freeze.json"),
        "fusion_freeze_sha256": sha(HERE / "fusion_freeze.json"),
        "validation_n": 969, "catalog_positive_validation_n": len(cohorts["catalog_positive"]),
        "may_positives": 15, "may_no_match": 7, "held_out_payload_decoded": False,
        "validation_labels_read_after_candidate_freeze": True, "bootstrap_unit": "frozen validation cluster",
        "bootstrap_draws": 10000, "bootstrap_seed": 37, "live_llm_calls": 0,
        "evaluation_seconds": perf_counter() - t, "evaluation_peak_cpu_working_set_bytes": peak_working_set()}
    save(HERE / "provenance.json", provenance)
    print(f"Selected {q1} and {q2} across 969 validation rows; May regression scored.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reviewed_checkout", type=Path)
    ap.add_argument("ec_worktree", type=Path)
    args = ap.parse_args()
    main(args.reviewed_checkout.resolve(), args.ec_worktree.resolve())
