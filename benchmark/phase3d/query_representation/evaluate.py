"""Score only after verifying the sealed query, tensor and candidate archives."""
from collections import defaultdict
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from run import HERE, MAY, MODES, Inputs, engine, gate, jsonl, key, load_rankings, read, require, rows, table

KS = (1, 5, 10, 20, 50)
METHODS = ("dense", "rrf")


def truth(inputs):
    from benchmark.scripts.phase3_common import parse_kegg_ids
    models = {k[0] for k in inputs.val_keys}
    positives = {key(r): set(parse_kegg_ids(r["ground_truth_kegg_all"]))
                 for r in inputs.audit.mixed_csv(inputs.root / "benchmark/data/reactions.csv", models,
                                                  ["model_id", "reaction_id", "ground_truth_kegg_all"])
                 if key(r) in inputs.val_keys}
    assert positives.keys() == inputs.val_keys and all(positives.values())
    may = {(MAY, r["reaction_id"]): set(filter(None, r["expected_kegg_ids"].split(";")))
           for r in rows(inputs.case / "reaction_level_results.csv") if r["condition"] == "Baseline" and r["method"] == "rrf"}
    assert len(may) == 22 and sum(bool(v) for v in may.values()) == 15
    return positives | may


def hit(rank, cutoff=10):
    return rank is not None and rank <= cutoff


def assess(inputs):
    cfg = gate()
    prov = read(HERE / "provenance.json")
    require(HERE / "config.json", prov["config_sha256"])
    for name, checksum in prov["frozen_rankings"].items():
        require(HERE / name, checksum)
    index = list(jsonl(HERE / "ranking_index.jsonl.gz"))
    assert len(index) == 991 * 8
    assert {key(r) for r in index if r["split"] == "validation"} == inputs.val_keys
    ids, _, bm = load_rankings(inputs)
    with np.load(HERE / "dense_rankings.npz") as store:
        assert store["ids"].tolist() == ids
        dense = store["dense"]
    positions = {kid: i for i, kid in enumerate(ids)}
    fused, reverse = {}, {}
    for b, d in {(r["lexical_index"], r["dense_index"]) for r in index}:
        order = engine.fusion([[ids[i] for i in rank[:100]] for rank in (bm[b], dense[d])], ids)
        fused[b, d] = np.asarray([positions[k] for k in order], np.uint16)
    baseline_file = inputs.integration / "frozen_top100.jsonl.gz"
    require(baseline_file, prov["phase3d6_candidate_sha256"])
    previous = {(tuple(k) if isinstance(k, list) else (MAY, k), preset): ranks
                for _, preset, k, _, ranks in jsonl(baseline_file)
                if preset in {"baseline", "hybrid-b-a", "hybrid-bc-a"}}
    archived_baseline_candidate = {}
    for r in index:
        if r["mode"] == "Q0" and r["lexical_policy"] == "P0":
            k = key(r)
            archived_baseline_candidate[k] = engine.fusion(
                [previous[k, "baseline"][0], [ids[i] for i in dense[r["dense_index"]][:100]]], ids)[:100]
    # Both current and comparison candidates are now fixed.
    labels = truth(inputs)
    scored, no_match = {}, []
    for r in index:
        k, mode, p = key(r), r["mode"], r["lexical_policy"]
        b, d = r["lexical_index"], r["dense_index"]
        references = [positions[kid] for kid in labels[k] if kid in positions]
        pair = {**r, "expected": "|".join(sorted(labels[k]))}
        for method, idx, order in (("bm25", b, bm[b]), ("dense", d, dense[d]), ("rrf", (b, d), fused[b, d])):
            rank_id = method, idx
            if rank_id not in reverse:
                inv = np.empty(len(ids), dtype=np.uint16)
                inv[order] = np.arange(1, len(ids) + 1, dtype=np.uint16)
                reverse[rank_id] = inv
            pair[f"{method}_rank"] = int(reverse[rank_id][references].min()) if references else None
            pair[f"{method}_top10"] = "|".join(ids[i] for i in order[:10])
        scored[k, mode, p] = pair
        if not labels[k]:
            no_match.append(pair)
    checks = []
    for k in sorted(labels):
        def first(order):
            return next((i for i, kid in enumerate(order, 1) if kid in labels[k]), None)
        for label, preset, actual in (
            ("archived_original_BM25_with_fresh_Q0", "baseline", archived_baseline_candidate[k]),
            ("P0_Q1", "hybrid-b-a", [ids[i] for i in fused[
                scored[k, "Q1", "P0"]["lexical_index"], scored[k, "Q1", "P0"]["dense_index"]]][:100]),
            ("P1_Q1", "hybrid-bc-a", [ids[i] for i in fused[
                scored[k, "Q1", "P1"]["lexical_index"], scored[k, "Q1", "P1"]["dense_index"]]][:100]),
        ):
            before = previous[k, preset][2]
            checks.append({"model_id": k[0], "reaction_id": k[1], "replay": label,
                           "top10_exact": actual[:10] == before[:10], "top100_exact": actual == before,
                           "old_rank": first(before), "fresh_rank": first(actual),
                           "top10_status_changed": hit(first(before)) != hit(first(actual))})
    table("phase3d6_fusion_parity.csv", checks)
    table("may_no_match_candidates.csv", no_match)
    table("reaction_level_results.csv", scored.values())
    return cfg, labels, scored


def strata(audit):
    q1 = audit["Q1"]
    recovered = (audit["Q2"]["canonical_full"] > q1["canonical_full"] or
                 audit["Q3"]["canonical_full"] > q1["canonical_full"] or
                 audit["Q2"]["original_full"] > q1["original_full"] or
                 audit["Q3"]["original_full"] > q1["original_full"])
    return {"all": True, "canonical_names": q1["canonical_entries"] > 0,
            "no_new_names": q1["canonical_entries"] == 0, "originally_truncated": q1["originally_truncated"],
            "newly_truncated_by_appending": q1["newly_truncated_by_appending"], "compact_retains_extra_fields": recovered}


def summary(audit):
    measurement = defaultdict(list)
    for k, modes in audit.items():
        for cohort, include in strata(modes).items():
            if include:
                for mode, r in modes.items():
                    measurement[r["split"], cohort, mode].append(r)
    output = []
    for (split, cohort, mode), group in measurement.items():
        frame = pd.DataFrame(group)
        row = {"split": split, "cohort": cohort, "mode": mode, "n": len(frame)}
        for column in ("untruncated_tokens", "effective_tokens", "removed_tokens"):
            for statistic in ("median", "mean", "max"):
                row[f"{column}_{statistic}"] = getattr(frame[column], statistic)()
        for column in ("originally_truncated", "newly_truncated_by_appending", "worsened_by_appending", "truncated", "budget_managed"):
            row[column] = int(frame[column].sum())
        for prefix in ("original", "canonical"):
            for field in ("full", "partial", "lost"):
                row[f"{prefix}_{field}"] = int(frame[f"{prefix}_{field}"].sum())
            count = sum(row[f"{prefix}_{x}"] for x in ("full", "partial", "lost"))
            row[f"{prefix}_retained_fraction"] = row[f"{prefix}_full"] / count if count else None
        row["all_canonical_lost_reactions"] = int(((frame.canonical_entries > 0) &
                                                   (frame.canonical_lost == frame.canonical_entries)).sum())
        row["partial_canonical_reactions"] = int((frame.canonical_partial > 0).sum())
        output.append(row)
    return output


def measures(keys, cohort, population, scores, cfg):
    metrics, comparisons = [], []
    groups = np.unique([scores[k, "Q0", "P0"]["cluster_id"] for k in keys], return_inverse=True)[1]
    cluster_n = groups.max() + 1
    draw = (np.random.default_rng(cfg["bootstrap_seed"]).integers(
        0, cluster_n, (cfg["bootstrap_draws"], cluster_n)) if cluster_n > 1 else None)
    for policy in ("P0", "P1"):
        for method in METHODS:
            frames = {}
            for mode in MODES:
                records = [scores[k, mode, policy] for k in keys]
                ranks = [r[f"{method}_rank"] for r in records]
                frame = pd.DataFrame([{"model": k[0], "cluster": r["cluster_id"], "rank": rank,
                    **{f"recall_at_{n}": hit(rank, n) for n in KS}, "mrr": 1/rank if rank else 0}
                    for k, r, rank in zip(keys, records, ranks)])
                frames[mode] = frame
                cols = [f"recall_at_{n}" for n in KS] + ["mrr"]
                for aggregation, vals in (("reaction_micro", frame[cols].mean()),
                                           ("model_macro", frame.groupby("model")[cols].mean().mean()),
                                           ("cluster_macro", frame.groupby("cluster")[cols].mean().mean())):
                    metrics.append({"population": population, "cohort": cohort, "policy": policy, "mode": mode,
                                    "method": method, "aggregation": aggregation, "n": len(frame),
                                    "models": frame.model.nunique(), "clusters": cluster_n, **vals.to_dict()})
            for base, revised in (("Q0", "Q1"), ("Q0", "Q2"), ("Q0", "Q3"), ("Q1", "Q2"), ("Q1", "Q3"), ("Q2", "Q3")):
                early, late = (frames[m].recall_at_10.to_numpy(dtype=int) for m in (base, revised))
                delta = late - early
                by_cluster = np.bincount(groups, weights=delta)
                size = np.bincount(groups)
                cm = by_cluster / size
                micro_ci = np.quantile(by_cluster[draw].sum(1) / size[draw].sum(1), [.025, .975]) if draw is not None else (None, None)
                macro_ci = np.quantile(cm[draw].mean(1), [.025, .975]) if draw is not None else (None, None)
                comparisons.append({"population": population, "cohort": cohort, "policy": policy, "method": method,
                    "base": base, "mode": revised, "n": len(keys), "recovered": int((delta > 0).sum()),
                    "lost": int((delta < 0).sum()), "delta_micro": delta.mean(), "delta_cluster_macro": cm.mean(),
                    "micro_ci_low": micro_ci[0], "micro_ci_high": micro_ci[1], "macro_ci_low": macro_ci[0],
                    "macro_ci_high": macro_ci[1], "clusters_better": int((by_cluster > 0).sum()),
                    "clusters_worse": int((by_cluster < 0).sum()), "clusters_unchanged": int((by_cluster == 0).sum())})
    return metrics, comparisons


def diagnostics(scored, labels):
    info = {(key(r), r["mode"]): r for r in jsonl(HERE / "encoder_inputs.jsonl.gz") if r["split"] != "train"}
    output = []
    for (k, mode, policy), r in scored.items():
        if mode not in {"Q2", "Q3"} or not labels[k]:
            continue
        before = scored[k, "Q1", policy]
        changes = [f"{method}@{n}:{'recovered' if hit(r[f'{method}_rank'], n) else 'lost'}"
                   for method in METHODS for n in KS if hit(r[f"{method}_rank"], n) != hit(before[f"{method}_rank"], n)]
        if not changes:
            continue
        old, new = (info[k, v]["fields"] for v in ("Q1", mode))
        gained = [f for f in old if old[f] != "full" and new[f] == "full"]
        lost = [f for f in old if old[f] == "full" and new[f] != "full"]
        output.append({**{f: r[f] for f in ("model_id", "reaction_id", "split", "mode", "lexical_policy", "expected")},
                       "changes": "|".join(changes), "gained_full_fields": "|".join(gained), "lost_full_fields": "|".join(lost),
                       "hypothesis_group": "retention_changed" if gained or lost else "same_measured_field_coverage",
                       "Q1_tensor_sha256": before["tensor_sha256"], "candidate_tensor_sha256": r["tensor_sha256"],
                       **{f"{side}_{m}_rank": x[f"{m}_rank"] for side, x in (("Q1", before), ("candidate", r))
                          for m in ("bm25", "dense", "rrf")}})
    return output


def main(inputs):
    cfg, labels, scored = assess(inputs)
    data = defaultdict(dict)
    for r in pd.read_csv(HERE / "truncation_audit.csv").to_dict("records"):
        data[key(r)][r["mode"]] = r
    table("information_retention_summary.csv", summary(data))
    val, may = sorted(inputs.val_keys), sorted(k for k, v in labels.items() if k[0] == MAY and v)
    metrics, pairs = [], []
    for population, keys in (("validation", val), (MAY, may)):
        for cohort in strata(data[keys[0]]):
            subset = [k for k in keys if strata(data[k])[cohort]]
            if subset:
                m, p = measures(subset, cohort, population, scored, cfg)
                metrics.extend(m)
                pairs.extend(p)
    table("metrics.csv", metrics)
    table("paired_comparisons.csv", pairs)
    table("regression_diagnostics.csv", diagnostics(scored, labels))
    runtime = []
    for (pop, mode, policy) in sorted({(r["split"], r["mode"], r["lexical_policy"]) for r in scored.values()}):
        cohort = [r for r in scored.values() if (r["split"], r["mode"], r["lexical_policy"]) == (pop, mode, policy)]
        enc = sum(r["dense_seconds"][0] for r in cohort if isinstance(r["dense_seconds"], list))
        dot = sum(r["dense_seconds"][1] for r in cohort if isinstance(r["dense_seconds"], list))
        reused_s = sum(r["dense_seconds"] for r in cohort if not isinstance(r["dense_seconds"], list))
        bm, f = (sum(r[col] for r in cohort) for col in ("lexical_seconds", "fusion_seconds"))
        runtime.append({"population": pop, "mode": mode, "lexical_policy": policy, "n": len(cohort),
                        "new_dense_encoding_seconds": enc, "new_dot_product_and_sort_seconds": dot,
                        "reused_dense_seconds_combined": reused_s, "lexical_seconds": bm, "fusion_seconds": f,
                        "retrieval_seconds_estimated": bm + enc + dot + reused_s + f})
    table("retrieval_runtime.csv", runtime)
    print("Scored and verified validation and case-study candidates.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reviewed_checkout", type=Path)
    ap.add_argument("ec_worktree", type=Path)
    args = ap.parse_args()
    main(Inputs(args.reviewed_checkout.resolve(), args.ec_worktree.resolve()))
