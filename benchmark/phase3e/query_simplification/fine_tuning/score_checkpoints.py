"""Score verified ranking freezes and select T3 before reading May references."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from train_identifier_free import ABLATION, CACHE, HERE, RESEARCH
from run_ablation import CASE, MAY, get_key, jsonl, ranks_for, read, require, retrieval, save
from report_ablation import PRIMARY, VALUES, md, summaries, table
from rank_checkpoints import METHODS, POLICIES

SEED = 37
DRAWS = 10000
PRIMARY_PAIRS = (("T0", "T1"), ("T2", "T3"), ("T1", "T3"), ("T0", "T3"))
HIERARCHY = ("cluster_macro_recall_at_10", "fewest_lost_vs_epoch_zero",
             "reaction_micro_recall_at_10", "dense_mrr_saved_depth", "earlier_epoch")


def select(rows):
    return max(rows, key=lambda r: (r["cluster_macro"], -r["lost_vs_epoch0"], r["reaction_micro"],
                                    r["dense_mrr"], -r["epoch"]))


def check_freeze(stage):
    target = HERE / f"ranking_freeze_{stage}.json"
    frozen = read(target)
    assert frozen["stage"] == stage
    for file, digest in {**frozen["sha256"], **frozen["document_matrices"]}.items():
        require(HERE / file, digest)
    return frozen


def validation_truth(primary, keys):
    sys.path.extend([str(primary), str(primary / "benchmark/phase3d/metadata_audit")])
    import audit
    from benchmark.scripts.phase3_common import parse_kegg_ids

    split = primary / "benchmark/phase3/splits.csv"
    assert audit.sha(split, True) == read(HERE / "training_data_verification.json")["split_manifest_portable_sha256"]
    assert keys == {get_key(r) for r in audit.scope(split) if r["split"] == "validation"}
    wanted = {}
    for row in audit.mixed_csv(primary / "benchmark/data/reactions.csv", {k[0] for k in keys},
                               ["model_id", "reaction_id", "ground_truth_kegg_all"]):
        key = get_key(row)
        if key in keys:
            assert key not in wanted
            wanted[key] = set(parse_kegg_ids(row["ground_truth_kegg_all"]))
    assert wanted.keys() == keys
    return wanted


def may_truth(primary, keys):
    from replay import rows

    source = primary / CASE / "reaction_level_results.csv"
    wanted = {(MAY, r["reaction_id"]): set(filter(None, r["expected_kegg_ids"].split(";")))
              for r in rows(source) if r["condition"] == "Baseline" and r["method"] == "rrf"}
    assert set(wanted) == keys and len(wanted) == 22 and sum(map(bool, wanted.values())) == 15
    return wanted


def load_stage(stage):
    frozen = check_freeze(stage)
    queries = list(jsonl(CACHE / f"{stage}_queries.jsonl.gz"))
    index = list(jsonl(HERE / f"{stage}_ranking_index.jsonl.gz"))
    assert len(queries) == frozen["query_count"] and [get_key(q) for q in queries] == [get_key(r) for r in index]
    assert len({get_key(q) for q in queries}) == len(queries)
    with np.load(CACHE / f"{stage}_rankings.npz", allow_pickle=False) as stream:
        ids = stream["ids"].tolist()
        arrays = {a: stream[a] for a in stream.files if a != "ids"}
    return queries, ids, arrays


def prefix_rank(order, targets, n, fused):
    rank = ranks_for(order, targets)
    if rank or not targets or not fused:
        return rank
    best = min(targets)
    return len(order) + best + 1 - int((order < best).sum())


def order_for(arrays, configuration, policy, method, i):
    if method == "bm25":
        return arrays[f"{policy}_bm25"][i]
    if method == "dense":
        return arrays[f"{configuration}_dense"][i]
    return arrays[f"{configuration}_{policy}_rrf"][i]


def score(queries, ids, arrays, truth, arms, policies=POLICIES):
    reverse = {kid: i for i, kid in enumerate(ids)}
    data = []
    cuts = (1, 5, 10, 20, 50)
    for i, query in enumerate(queries):
        key = get_key(query)
        accepted = truth[key]
        targets = {reverse[r] for r in accepted if r in reverse}
        for policy in policies:
            for name, arm in arms.items():
                for method in METHODS:
                    order = order_for(arrays, arm, policy, method, i)
                    baseline = order_for(arrays, "T0", policy, method, i)
                    rank = prefix_rank(order, targets, len(ids), method == "rrf")
                    overlap = len(set(order[:10]) & set(baseline[:10]))
                    data.append(dict(row=i, model_id=key[0], reaction_id=key[1], cluster_id=query["cluster_id"],
                                     configuration=name, policy=policy, method=method, rank=rank,
                                     catalog_positive=bool(targets), accepted_references="|".join(sorted(accepted)),
                                     mrr_at_10=1 / rank if 0 < rank <= 10 else 0.,
                                     mrr_saved_depth=1 / rank if rank else 0.,
                                     overlap_at_10=overlap / 10, top10_membership_changed=overlap < 10,
                                     top10_order_changed=bool(np.any(order[:10] != baseline[:10])),
                                     **{f"recall_at_{n}": int(0 < rank <= n) for n in cuts}))
    return pd.DataFrame(data)


def select_stage(primary):
    queries, ids, arrays = load_stage("validation")
    archived = primary / RESEARCH / "fine_tuning"
    candidate = read(archived / "candidate_freeze.json")
    source_keys = archived / "_rankings/keys.jsonl.gz"
    require(source_keys, candidate["ordered_keys_sha256"])
    assert [get_key(q) for q in queries] == [get_key(r) for r in jsonl(source_keys) if r["split"] == "validation"]
    truth = validation_truth(primary, {get_key(q) for q in queries})
    epoch_arms = {"T0": "T0", **{f"T{arm}_e{e}": f"T{arm}_e{e}" for arm in (2, 3) for e in range(4)}}
    data = score(queries, ids, arrays, truth, epoch_arms, policies=["P1"])
    t0 = data[(data.configuration == "T0") & (data.method == "rrf")]
    assert len(t0) == 969 and int(t0.catalog_positive.sum()) == 959
    metrics = summaries(data)
    table(HERE, "checkpoint_metrics.csv", metrics[metrics.configuration != "T0"])
    records = []
    base = data[(data.configuration == "T3_e0") & (data.method == "rrf")].set_index("row").recall_at_10
    for epoch in range(4):
        name = f"T3_e{epoch}"
        rrf = data[(data.configuration == name) & (data.method == "rrf")].set_index("row")
        dense = data[(data.configuration == name) & (data.method == "dense")]
        records.append(dict(epoch=epoch, cluster_macro=rrf.groupby("cluster_id").recall_at_10.mean().mean(),
                            lost_vs_epoch0=int(((base == 1) & (rrf.recall_at_10 == 0)).sum()),
                            reaction_micro=rrf.recall_at_10.mean(), dense_mrr=dense.mrr_saved_depth.mean()))
    chosen = select(records)
    save(HERE / "checkpoint_selection.json", {"selected_epoch": chosen["epoch"], "selected": chosen, "epochs": records,
         "hierarchy": list(HIERARCHY), "validation_reactions": len(t0), "may_used": False,
         "archived_comparator": "Q2_epoch2", "validation_freeze_sha256": retrieval.sha256(
             HERE / "ranking_freeze_validation.json")})
    print(f"Selected identifier-free epoch {chosen['epoch']} on validation only.", flush=True)


def paired(frame, matrices, arms):
    result = []
    clusters = sorted(frame.cluster_id.unique())
    draw = np.random.default_rng(SEED).integers(len(clusters), size=(DRAWS, len(clusters)))
    for policy in POLICIES:
        for before, after in PRIMARY_PAIRS:
            for method in METHODS:
                early, late = (frame[(frame.policy == policy) & (frame.configuration == x) &
                                     (frame.method == method)].set_index("row").sort_index() for x in (before, after))
                delta = late[PRIMARY] - early[PRIMARY]
                group = delta.groupby(early.cluster_id)
                summed, sizes = group.sum().loc[clusters].to_numpy(), group.size().loc[clusters].to_numpy()
                means = summed / sizes[:, None]
                model_groups = delta.groupby([early.cluster_id, early.model_id]).mean().groupby(level=0)
                model_sum = model_groups.sum().loc[clusters].to_numpy()
                model_n = model_groups.size().loc[clusters].to_numpy()
                a = np.asarray([order_for(matrices, arms[before], policy, method, i)[:10] for i in early.index])
                b = np.asarray([order_for(matrices, arms[after], policy, method, i)[:10] for i in early.index])
                intersection = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
                for j, metric in enumerate(PRIMARY):
                    changes = delta[metric]
                    for weighting, estimate, sample in (
                        ("reaction_micro", changes.mean(), summed[:, j][draw].sum(axis=1) / sizes[draw].sum(axis=1)),
                        ("model_macro", model_sum[:, j].sum() / model_n.sum(),
                         model_sum[:, j][draw].sum(axis=1) / model_n[draw].sum(axis=1)),
                        ("cluster_macro", means[:, j].mean(), means[:, j][draw].mean(axis=1)),
                    ):
                        lo, hi = np.quantile(sample, [.025, .975])
                        result.append(dict(policy=policy, before=before, after=after, method=method, metric=metric,
                                           aggregation=weighting, delta=estimate, ci_lower=lo, ci_upper=hi,
                                           recovered=int((changes > 0).sum()), lost=int((changes < 0).sum()),
                                           clusters_better=int((means[:, j] > 0).sum()),
                                           clusters_worse=int((means[:, j] < 0).sum()),
                                           mean_candidate_overlap_at_10=intersection.mean() / 10,
                                           top10_membership_changed=int((intersection < 10).sum()),
                                           top10_order_changed=int(np.any(a != b, axis=1).sum())))
    return pd.DataFrame(result)


def regressions(queries, ids, matrices, truth, arms, diagnostic):
    reverse = {kid: n for n, kid in enumerate(ids)}
    columns = ["model_id", "reaction_id", "cluster_id"]
    rows = []
    for i, q in enumerate(queries):
        accepted = truth[get_key(q)]
        info = diagnostic.loc[get_key(q)].to_dict()
        for before, after in PRIMARY_PAIRS:
            for ref in sorted(accepted & reverse.keys()):
                target = {reverse[ref]}
                ranks = {f"{side}_{m}_rank": prefix_rank(order_for(matrices, arms[name], "P1", m, i),
                                                        target, len(ids), m == "rrf")
                         for side, name in (("before", before), ("after", after)) for m in METHODS}
                a = 0 < ranks["before_rrf_rank"] <= 10
                b = 0 < ranks["after_rrf_rank"] <= 10
                focal = get_key(q) == ("BIOMD0000000211", "vGPDH")
                if a == b and not focal:
                    continue
                rows.append({**{c: q[c] for c in columns}, **info, "before": before, "after": after,
                             "reference": ref, "accepted_references": "|".join(sorted(accepted)), **ranks,
                             "transition": "unchanged" if a == b else "recovered" if b else "lost",
                             "before_dense_query": q["Q2" if before in ("T0", "T2") else "Q2_no_chebi"],
                             "after_dense_query": q["Q2" if after in ("T0", "T2") else "Q2_no_chebi"],
                             "shared_bm25_query": q["P1_no_chebi"]})
    return pd.DataFrame(rows)


def report_results(primary):
    start = perf_counter()
    selected = read(HERE / "checkpoint_selection.json")
    require(HERE / "ranking_freeze_validation.json", selected["validation_freeze_sha256"])
    require(HERE / "checkpoint_selection.json", check_freeze("may")["checkpoint_selection_sha256"])
    arms = {"T0": "T0", "T1": "T1", "T2": "T2_e2", "T3": f"T3_e{selected['selected_epoch']}"}
    queries, ids, arrays = load_stage("validation")
    case, case_ids, case_arrays = load_stage("may")
    assert case_ids == ids
    archived = primary / RESEARCH / "fine_tuning"
    source_keys = archived / "_rankings/keys.jsonl.gz"
    require(source_keys, read(archived / "candidate_freeze.json")["ordered_keys_sha256"])
    assert [get_key(q) for q in case] == [get_key(r) for r in jsonl(source_keys) if r["split"] == MAY]
    val_truth = validation_truth(primary, {get_key(q) for q in queries})
    case_truth = may_truth(primary, {get_key(q) for q in case})
    val = score(queries, ids, arrays, val_truth, arms)
    case_data = score(case, ids, case_arrays, case_truth, arms)
    assert len(val_truth) == 969 and int(val[(val.configuration == "T0") & (val.policy == "P1") &
                                             (val.method == "rrf")].catalog_positive.sum()) == 959
    primary_val = val[val.policy == "P1"]
    metrics = summaries(primary_val)
    table(HERE, "validation_metrics.csv", metrics)
    table(HERE, "per_model_metrics.csv", summaries(primary_val, "model_id"))
    table(HERE, "per_cluster_metrics.csv", summaries(primary_val, "cluster_id"))
    for field, report in (("model_id", "per_model_changes.csv"), ("cluster_id", "per_cluster_changes.csv")):
        by_group = []
        for before, after in PRIMARY_PAIRS:
            arm_rows = [primary_val[primary_val.configuration == arm].set_index(["row", "method"]).sort_index()
                        for arm in (before, after)]
            previous, current = arm_rows
            delta = current[PRIMARY] - previous[PRIMARY]
            delta["recovered_top10"] = (delta.recall_at_10 == 1).astype(int)
            delta["lost_top10"] = (delta.recall_at_10 == -1).astype(int)
            delta[field] = current[field]
            group = delta.groupby([field, delta.index.get_level_values("method")])
            means = group[PRIMARY].mean().add_prefix("delta_")
            counts = group[["recovered_top10", "lost_top10"]].sum()
            by_group.append(means.join(counts).join(group.size().rename("n")).reset_index().assign(
                before=before, after=after))
        table(HERE, report, pd.concat(by_group, ignore_index=True))
    table(HERE, "ec_sensitivity_metrics.csv", pd.concat([
        summaries(val[val.policy == policy]).assign(policy=policy) for policy in POLICIES], ignore_index=True))
    pairs = paired(val, arrays, arms)
    table(HERE, "paired_comparisons.csv", pairs)
    table(HERE, "validation_reference_ranks.csv", val)
    diagnostic = pd.read_csv(ABLATION / "tokenization_diagnostics.csv").set_index(["model_id", "reaction_id"])
    errors = regressions(queries, ids, arrays, val_truth, arms, diagnostic)
    table(HERE, "reaction_regressions.csv", errors)
    case_primary = case_data[case_data.policy == "P1"].copy()
    table(HERE, "may_sershen_metrics.csv", pd.concat([
        summaries(case_data[(case_data.policy == policy) & (case_data.accepted_references != "")]).assign(policy=policy)
        for policy in POLICIES], ignore_index=True))
    case_primary["cohort"] = np.where(case_primary.accepted_references == "", "reviewed_no_match", "reviewed_matches")
    case_primary["top10"] = ["|".join(ids[j] for j in order_for(case_arrays, arms[r.configuration],
                                                               "P1", r.method, r.row)[:10])
                             for r in case_primary.itertuples()]
    table(HERE, "may_sershen_regressions.csv", case_primary.join(diagnostic, on=["model_id", "reaction_id"],
                                                                rsuffix="_diagnostic"))
    candidate_changes = []
    case_ranks = case_primary.set_index(["configuration", "method", "row"])
    for before, after in PRIMARY_PAIRS:
        for method in METHODS:
            for i, query in enumerate(case):
                a = case_ranks.loc[before, method, i]
                b = case_ranks.loc[after, method, i]
                shared = len(set(a.top10.split("|")) & set(b.top10.split("|")))
                candidate_changes.append(dict(model_id=query["model_id"], reaction_id=query["reaction_id"],
                                              cohort=a.cohort, before=before, after=after, method=method,
                                              before_reference_rank=a["rank"], after_reference_rank=b["rank"],
                                              overlap_at_10=shared / 10, membership_changed=shared < 10,
                                              order_changed=a.top10 != b.top10))
    table(HERE, "may_sershen_candidate_changes.csv", candidate_changes)
    from report_fine_tuning import publish
    publish(primary, selected, metrics, pairs, errors, case_primary, diagnostic, start)
    save(HERE / "ranking_freeze.json", {stage: {"path": f"ranking_freeze_{stage}.json", "sha256": retrieval.sha256(
         HERE / f"ranking_freeze_{stage}.json")} for stage in ("validation", "may")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("stage", choices=("select", "report"))
    a = p.parse_args()
    (select_stage if a.stage == "select" else report_results)(a.primary.resolve())

