"""Score only frozen, checksum-verified candidates against permitted labels."""
import argparse
import csv
import json
import lzma
import pickle
import statistics
from collections import defaultdict

import numpy as np

from run import (AUDIT, HERE, METHODS, PHASE, ROOT, audit, csv_out, key, load_jsonl,
                 read_csv, save, sha)
from benchmark.scripts.phase3_common import parse_kegg_ids
from benchmark.scripts.phase3_retrieval import CATALOG

KS = (1, 3, 5, 10, 20, 50)
HIST_NAMES = dict(bm25="bm25", biencoder="trained_biencoder_epoch1", rrf="bm25_trained_epoch1_rrf")


def permitted():
    provenance = audit.read_json(HERE / "provenance.json")
    path = PHASE / "splits.csv"
    assert audit.sha(path, True) == provenance["verified_frozen_assets"][path.relative_to(ROOT).as_posix()]
    selected = {key(r): r for r in audit.scope(path) if r["split"] == "validation"}
    assert len(selected) == 969
    return selected


def truth_for(keys):
    models = {k[0] for k in keys}
    rows = {}
    for row in audit.mixed_csv(ROOT / "benchmark/data/reactions.csv", models,
                               ["model_id", "reaction_id", "ground_truth_kegg_all"]):
        k = key(row)
        if k in keys:
            assert k not in rows
            refs = sorted(set(parse_kegg_ids(row["ground_truth_kegg_all"])))
            assert refs
            rows[k] = refs
    assert rows.keys() == keys
    return rows


def first_rank(permutation, allowed_pos):
    if not allowed_pos:
        return None
    hits = np.flatnonzero(np.isin(permutation, allowed_pos))
    return int(hits[0]) + 1 if len(hits) else None


def summarize(ranks):
    valid = [r for r in ranks if r is not None]
    n = len(ranks)
    return {"n": n, **{f"recall_at_{k}": sum(x <= k for x in valid) / n for k in KS},
            "mrr": sum(1/x for x in valid) / n, "mrr_at_10": sum(1/x for x in valid if x <= 10) / n,
            "median_reference_rank": statistics.median([r or float("inf") for r in ranks])}


def baseline_gate():
    freeze = audit.read_json(HERE / "baseline_freeze.json")
    assert sha(HERE / "_baseline.npz") == freeze["rankings_sha256"]
    if freeze["archive_fusion_permutations_exact"] != 969:
        raise ValueError("Archived full fusion ordering changed")
    allowed = permitted()
    keys = list(map(tuple, freeze["keys"]))
    assert len(keys) == len(set(keys)) and set(keys) == set(allowed)
    archive = audit.read_json(PHASE / "phase3b_fusion/metrics_by_method.json")["methods"]
    with np.load(HERE / "_baseline.npz") as store:
        ids = store["ids"].tolist()
        pos = {kid: i for i, kid in enumerate(ids)}
        # Baseline candidate artifacts and keys are already checked.
        truth = truth_for(set(allowed))
        check = {}
        for m, method_name in HIST_NAMES.items():
            frozen, fresh = store[f"frozen_{m}"], store[f"fresh_{m}"]
            labels = [[pos[x] for x in truth[k] if x in pos] for k in keys]
            old_r = [first_rank(v, y) for v, y in zip(frozen, labels)]
            new_r = [first_rank(v, y) for v, y in zip(fresh, labels)]
            archived_metrics, fresh_metrics = summarize(old_r), summarize(new_r)
            for metric in ("recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10", "mrr_at_10"):
                expected = archive[method_name][metric + "_exact"]["reaction_micro"]
                if abs(archived_metrics[metric] - expected) > 0.00000051:
                    raise ValueError(f"Archived baseline metric differs: {m}, {metric}")
            check[m] = {"archived_metrics": archived_metrics, "fresh_cpu_metrics": fresh_metrics,
                        "top10_order_exact": int(np.all(frozen[:, :10] == fresh[:, :10], axis=1).sum()),
                        "top100_order_exact": int(np.all(frozen[:, :100] == fresh[:, :100], axis=1).sum()),
                        "top10_reference_status_changes": sum(bool(a and a <= 10) != bool(b and b <= 10)
                                                              for a,b in zip(old_r, new_r)),
                        "top10_reference_status_changes_by_key": [list(k) for k,a,b in zip(keys,old_r,new_r)
                                     if bool(a and a <= 10) != bool(b and b <= 10)]}
    result = {"archive_exact_metrics_pass": True, "query_exact": 969, "archive_fusion_full_exact": 969,
              "fresh_discrepancy_context": "Original dense ranker used CUDA autocast float16; fresh diagnostic uses CPU float32 and fixed portable checkpoint/document embeddings. Backend and precision differ. Archive prefixes remain authoritative for byte-identical baseline rows.",
              "methods": check, "label_scope": "validation only"}
    save("baseline_verification.json", result)
    print("Archived metrics reproduced. Fresh RRF top-10 status changes:",
          check["rrf"]["top10_reference_status_changes"], flush=True)
    # No changes to historical BM25 and no material degradation of the primary
    # comparison from fresh CPU scores. Preserve archives regardless.
    if check["bm25"]["top100_order_exact"] != 969:
        raise ValueError("Unexpected BM25 drift")
    if check["rrf"]["top10_reference_status_changes"] > 4:
        raise ValueError("Fresh RRF differs in more than four top-ten reference outcomes; review baseline verification before further retrieval")


def evaluate():
    freeze = audit.read_json(HERE / "ranking_freeze.json")
    for name, expected in freeze["files"].items():
        if sha(HERE / name) != expected:
            raise ValueError(f"Frozen artifact mismatch: {name}")
    cfg = audit.read_json(HERE / "config.json")
    allowed = permitted()
    queries = {(key(r), r["fields"]): r for r in load_jsonl(HERE / "queries.jsonl.gz")}
    index = list(load_jsonl(HERE / "ranking_index.jsonl.gz"))
    assert all(key(r) in allowed for r in index) and len(index) == 11 * 969
    assert len({(r["regime"], r["configuration"], key(r)) for r in index}) == len(index)
    audit_rows = {key(r): r for r in read_csv(AUDIT / "metadata_availability.csv")
                  if r["split"] == "validation" and key(r) in allowed}
    pilot = {key(r) for r in read_csv(PHASE / "pilot_sample.csv")}
    assert len(pilot) == 163 and pilot <= allowed.keys()
    truth = truth_for(set(allowed))
    with np.load(HERE / "rankings.npz") as loaded:
        ids = loaded["ids"].tolist()
        ranks = {m: loaded[m] for m in METHODS}
    positions = {kid: i for i, kid in enumerate(ids)}
    targets = {k: [positions[r] for r in y if r in positions] for k, y in truth.items()}
    score_cache = {}
    results, top_sets, groups = [], {}, defaultdict(list)
    for r in index:
        k = key(r)
        row_meta = audit_rows[k]
        b, d = (queries[k,r[f"{m}_fields"]] for m in METHODS[:2])
        for m in METHODS:
            variant = r[m+"_index"]
            perm = ranks[m][variant]
            cache_key = k, m, variant
            if cache_key not in score_cache:
                score_cache[cache_key] = first_rank(perm, targets[k])
            ref_rank = score_cache[cache_key]
            bm_rank = b["added"] if m in ("bm25","rrf") else ""
            de_rank = d["added"] if m in ("biencoder","rrf") else ""
            row = {**r, "method": m, "cluster_id": allowed[k]["cluster_id"], "reference_rank": ref_rank,
                   "top10": bool(ref_rank and ref_rank <= 10), "reference_ids": "|".join(truth[k]),
                   "reference_in_catalog": bool(targets[k]), "pilot": k in pilot,
                   "actual_added": "".join(sorted(set(bm_rank + de_rank))),
                   "available": "".join(f for f in "ABC" if queries[k,f]["added"]),
                   "bm25_tokens": b["bm25_tokens"], "dense_tokens": d["wordpiece_tokens"],
                   "dense_truncated": d["truncated"], "dense_fields_lost": "|".join(d["fully_truncated_fields"]),
                   "dense_fields_partial": "|".join(d["partially_truncated_fields"]),
                   "participant_count_proxy": int(row_meta["chemical_participants_proxy"]),
                   "missing_identity": row_meta["missing_identity"] == "True",
                   "ambiguous": row_meta["ambiguous_identity_or_mapping"] == "True",
                   "top1_candidate": ids[int(perm[0])]}
            results.append(row)
            group = r["regime"], r["configuration"], m
            groups[group].append(row)
            top_sets[group,k] = set(perm[:10].tolist())
    csv_out("reaction_level_results.csv", results)
    metrics, models, clusters, strata, lengths = [], [], [], [], []
    for group, rows in groups.items():
        regime, name, method = group
        tags = dict(regime=regime, configuration=name, method=method)
        met = summarize([r["reference_rank"] for r in rows])
        met.update(model_macro_recall_at_10=statistics.mean(
            statistics.mean(r["top10"] for r in rows if r["model_id"] == model)
            for model in sorted({r["model_id"] for r in rows})),
            cluster_macro_recall_at_10=statistics.mean(
            statistics.mean(r["top10"] for r in rows if r["cluster_id"] == cl)
            for cl in sorted({r["cluster_id"] for r in rows})))
        metrics.append({**tags, "population": "all_validation", **met})
        pilot_metrics = summarize([r["reference_rank"] for r in rows if r["pilot"]])
        metrics.append({**tags, "population": "phase3c_pilot", **pilot_metrics,
                        "model_macro_recall_at_10": "", "cluster_macro_recall_at_10": ""})
        for dimension, output in (("model_id", models), ("cluster_id", clusters)):
            for value in sorted({r[dimension] for r in rows}):
                output.append({**tags, dimension: value, **summarize([r["reference_rank"] for r in rows if r[dimension] == value])})
        predicates = {"query_changed": lambda r: bool(r["actual_added"]),
                      "missing_identity": lambda r:r["missing_identity"],
                      "ambiguous_identity_or_mapping": lambda r:r["ambiguous"],
                      "dense_truncated": lambda r:r["dense_truncated"],
                      **{f"available_{f}": lambda r,f=f: f in r["available"] for f in "ABC"}}
        for condition, predicate in predicates.items():
            for flag in (True, False):
                ranks_group = [r["reference_rank"] for r in rows if predicate(r) == flag]
                if ranks_group:
                    strata.append({**tags, "stratum": condition, "value": flag, **summarize(ranks_group)})
        for condition, classify in (
            ("participants", lambda r: "0–2" if r["participant_count_proxy"] <= 2 else "3–5" if r["participant_count_proxy"] <= 5 else "6+"),
            ("dense_token_count", lambda r: "≤128" if r["dense_tokens"] <= 128 else "129–256" if r["dense_tokens"] <= 256 else ">256")):
            for value in sorted({classify(r) for r in rows}):
                strata.append({**tags, "stratum": condition, "value": value,
                               **summarize([r["reference_rank"] for r in rows if classify(r) == value])})
        if method == "rrf":
            for field in ("bm25_tokens","dense_tokens"):
                values = [r[field] for r in rows]
                lengths.append({**tags, "field": field, "n":len(values), "median":float(np.median(values)),
                                "p90":float(np.quantile(values,.9)), "p95":float(np.quantile(values,.95)),
                                "max":max(values), "n_truncated":sum(r["dense_truncated"] for r in rows) if field=="dense_tokens" else 0,
                                **{f"{f}_{kind}":sum(f in r[f"dense_fields_{kind}"].split("|") for r in rows) if field=="dense_tokens" else 0
                                   for f in "ABC" for kind in ("partial","lost")}})
    csv_out("metrics.csv", metrics)
    csv_out("model_level_results.csv", models)
    csv_out("cluster_level_results.csv", clusters)
    csv_out("stratified_results.csv", strata)
    csv_out("query_length_analysis.csv", lengths)
    paired_analysis(groups, cfg, top_sets, targets, ids, ranks)


def paired_analysis(groups, cfg, top_sets, targets, ids, ranks):
    cluster_ids = sorted({r["cluster_id"] for rows in groups.values() for r in rows})
    assert len(cluster_ids) == 12
    bootstrap = cfg["bootstrap"]
    draws = np.random.default_rng(bootstrap["seed"]).integers(0,12,(bootstrap["replicates"],12))
    output, details, subgroup, uncertainty, component_patterns = [], [], [], [], []
    for regime, spec in cfg["regimes"].items():
        for current, control in spec["paired_comparisons"]:
            for method in METHODS:
                left, right = (groups[regime,name,method] for name in (current,control))
                assert [key(r) for r in left] == [key(r) for r in right]
                tag = dict(regime=regime, configuration=current, control=control, method=method)
                down, up, lost, gained, same, better_hit = 0,0,0,0,0,0
                changes = defaultdict(list)
                overlap = []
                for a,b in zip(left,right):
                    pre, post = b["reference_rank"], a["reference_rank"]
                    p, q = pre or 1000000, post or 1000000
                    better_hit += a["top10"] and b["top10"] and q < p
                    up += q < p
                    down += q > p
                    same += p == q
                    entered = a["top10"] and not b["top10"]
                    exited = b["top10"] and not a["top10"]
                    gained += entered
                    lost += exited
                    delta = int(a["top10"]) - int(b["top10"])
                    changes[a["cluster_id"]].append(delta)
                    lhs,rhs = top_sets[(regime,current,method),key(a)],top_sets[(regime,control,method),key(a)]
                    ov = len(lhs & rhs)
                    overlap.append(ov / len(lhs | rhs))
                    details.append({**tag,"model_id":a["model_id"],"reaction_id":a["reaction_id"],"cluster_id":a["cluster_id"],
                                    "rank_before":pre,"rank_after":post,"recovered":entered,"lost":exited,"rank_improved":q<p,
                                    "rank_worsened":q>p,"top10_overlap":ov})
                net = gained-lost
                size = np.array([len(changes[x]) for x in cluster_ids])
                sums = np.array([sum(changes[x]) for x in cluster_ids])
                samples = sums[draws].sum(axis=1)/size[draws].sum(axis=1)
                low,high = np.quantile(samples,[.025,.975])
                for dimension in ("model_id", "cluster_id", "comparison_input_changed"):
                    items = defaultdict(list)
                    for a,b in zip(left,right):
                        label = a[dimension] if dimension != "comparison_input_changed" else (
                            str(a[f"{method}_index"] != b[f"{method}_index"]))
                        items[label].append(int(a["top10"])-int(b["top10"]))
                    for label, deltas in sorted(items.items()):
                        subgroup.append({**tag,"level":dimension,"group":label,"n":len(deltas),
                                         "recovered":deltas.count(1),"lost":deltas.count(-1),"net":sum(deltas),
                                         "delta_pp":100*sum(deltas)/len(deltas)})
                output.append({**tag,"n":len(left),"recovered":gained,"lost":lost,"net":net,"delta_pp":100*net/len(left),
                               "rank_improved":up,"rank_worsened":down,"rank_identical":same,
                               "already_top10_rank_improved":better_hit,"mean_top10_jaccard":statistics.mean(overlap),
                               "ci95_low_pp":100*low,"ci95_high_pp":100*high,
                               "clusters_positive":int((sums>0).sum()),"clusters_negative":int((sums<0).sum())})
                uncertainty.append({**tag,"estimate":net/len(left),"pointwise_95_ci":[float(low),float(high)],
                                    "clusters":dict(zip(cluster_ids,map(int,sums)))})
            from collections import Counter
            patterns = Counter()
            for l,r,b,d in zip(groups[regime,current,"rrf"], groups[regime,control,"rrf"],
                               groups[regime,current,"bm25"], groups[regime,current,"biencoder"]):
                if l["top10"] and not r["top10"]:
                    patterns["recovered_both_components" if b["top10"] and d["top10"] else
                             "recovered_bm25_supported" if b["top10"] else
                             "recovered_dense_supported" if d["top10"] else "recovered_fusion_only"] += 1
                elif r["top10"] and not l["top10"]:
                    patterns["lost_fusion_suppressed" if b["top10"] or d["top10"] else "lost_neither_component"] += 1
                if not l["top10"] and (b["top10"] or d["top10"]):
                    patterns["all_fusion_suppressed"] += 1
            for kind in ("recovered_both_components", "recovered_bm25_supported", "recovered_dense_supported",
                         "recovered_fusion_only", "lost_fusion_suppressed", "lost_neither_component", "all_fusion_suppressed"):
                component_patterns.append({"regime":regime,"configuration":current,"control":control,
                                           "pattern":kind,"count":patterns[kind]})
    csv_out("paired_comparisons.csv",output)
    csv_out("paired_reaction_results.csv",details)
    csv_out("paired_group_results.csv",subgroup)
    csv_out("fusion_transitions.csv",component_patterns)
    save("statistical_uncertainty.json",{"procedure":bootstrap,"results":uncertainty})
    write_ec_diagnostics(groups,targets,ids,ranks)


def write_ec_diagnostics(groups,targets,ids,ranks):
    with lzma.open(CATALOG,"rb") as handle:
        catalog = pickle.load(handle)
    known_ecs = defaultdict(set)
    import re
    for kid,f in catalog.items():
        for code in re.findall(audit.EC,f.get("ENZYME") or ""):
            known_ecs[code].add(kid)
    local = defaultdict(set)
    for row in read_csv(HERE/"ec_provenance_ledger.csv"):
        if row["split"]=="validation" and row["eligible_assisted"]=="True":
            local[key(row)].add(row["ec"])
    diagnostics=[]
    for current, control in (("Shared C","Baseline"),("Shared AC","Shared A"),("Hybrid BC/A","Hybrid B/A")):
        left,right = (groups["metadata_assisted",name,"rrf"] for name in (current,control))
        component = {m:{key(r):r for r in groups["metadata_assisted",current,m]} for m in METHODS[:2]}
        for a,b in zip(left,right):
            k=key(a)
            p,q=b["reference_rank"],a["reference_rank"]
            if not local[k] or p==q:
                continue
            ec=local[k]
            targets_ids={ids[i] for i in targets[k]}
            candidate=a["top1_candidate"]
            diagnostics.append({"configuration":current,"control":control,"model_id":k[0],"reaction_id":k[1],
                "supplied_ec":"|".join(sorted(ec)),"rank_before":p,"rank_after":q,
                "lost_top10":b["top10"] and not a["top10"],"recovered_top10":a["top10"] and not b["top10"],
                "catalog_reference_shares_ec":any(targets_ids & known_ecs[x] for x in ec),
                "first_candidate_shares_ec":any(candidate in known_ecs[x] for x in ec),
                "any_supplied_ec_links_multiple_catalog_reactions":any(len(known_ecs[x])>1 for x in ec),
                "any_supplied_ec_absent_from_catalog":any(not known_ecs[x] for x in ec),
                "dense_truncated":a["dense_truncated"],"dense_C_lost": "C" in a["dense_fields_lost"].split("|"),
                "bm25_reference_rank":component["bm25"][k]["reference_rank"],"dense_reference_rank":component["biencoder"][k]["reference_rank"],
                "fusion_suppressed_top10":not a["top10"] and any(component[m][k]["top10"] for m in METHODS[:2]),
                "reference_ids":a["reference_ids"],"first_candidate":candidate,
                "first_candidate_definition":catalog[candidate].get("DEFINITION","")})
    if diagnostics:
        csv_out("ec_diagnostics.csv",diagnostics)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",action="store_true")
    args=parser.parse_args()
    baseline_gate() if args.baseline else evaluate()
