"""Read-only cluster and historical exposure audit; never executes an encoder."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import subprocess
import sys
from unittest.mock import patch

import pandas as pd

HERE = Path(__file__).resolve().parent
REP = HERE.parent
RECOMMENDED = "two_long_clusters"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Frozen input changed: {path}")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def table(name, records):
    pd.DataFrame(records).to_csv(HERE / name, index=False, lineterminator="\n")


def key(row):
    return row["model_id"], row["reaction_id"]


class Inputs:
    def __init__(self, root):
        self.root = root
        folder = root / "benchmark/phase3d/metadata_audit"
        sys.path[:0] = [str(root), str(folder)]
        import audit as scoped
        from benchmark.scripts import phase3_biencoder as historical
        self.scope = scoped
        self.historical = historical
        self.full = root / "benchmark/phase3/phase3b_full"
        self.meta = folder / "metadata_availability.csv"
        self.phase3b = read(self.full / "dataset_summary.json")
        self.manifest = read(self.full / "dataset_manifest.json")
        self.config = read(self.full / "full_training_config.json")
        self.selection = read(self.full / "selected_checkpoint.json")
        self.intake = read(REP / "config.json")
        split = root / "benchmark/phase3/splits.csv"
        assert scoped.sha(split, True) == self.phase3b["source_digests"]["benchmark/phase3/splits.csv"]
        self.training = {key(r): r for r in scoped.scope(split) if r["split"] == "train"}
        assert len(self.training) == 3497 and len({r["cluster_id"] for r in self.training.values()}) == 21
        val_prov = read(root / "benchmark/phase3d/validation/provenance.json")
        require(self.meta, val_prov["audit_projections_sha256"][self.meta.name])
        for name in ("queries.jsonl.gz", "truncation_audit.csv"):
            require(REP / name, self.intake["frozen_inputs"][name])
        # The catalog contains document records, independent of the held-out assignments.
        require(historical.retrieval.CATALOG, self.phase3b["source_digests"]["data/kegg/kegg_reaction_features.lzma"])
        assert self.manifest["dataset_sha256"] == self.phase3b["dataset_sha256"]


def training_labels(inputs):
    """Frame excluding non-training models before decoding the mixed source."""
    selected = {k[0] for k in inputs.training}
    requested = ["model_id", "reaction_id", "ground_truth_kegg_all"]
    labels = {}
    for row in inputs.scope.mixed_csv(inputs.root / "benchmark/data/reactions.csv", selected, requested):
        k = key(row)
        if k in inputs.training:
            assert k not in labels
            labels[k] = inputs.historical.parse_kegg_ids(row["ground_truth_kegg_all"])
    assert labels.keys() == inputs.training.keys() and all(labels.values())
    return labels


def rebuild(inputs, labels):
    h = inputs.historical
    q0 = {key(r): r["text"] for r in jsonl(REP / "queries.jsonl.gz") if r["split"] == "train" and r["mode"] == "Q0"}
    assert q0.keys() == inputs.training.keys()
    records = []
    for k, text in sorted(q0.items()):
        eq, _, participant = text.partition("\nParticipants:")
        record = {**inputs.training[k], "reaction_equation": eq.removeprefix("Equation:").strip(),
                  "substrate_names": "", "product_names": "", "query_text": "",
                  "participant_evidence": participant.strip(), "positive_ids": labels[k]}
        assert h.retrieval.query_text(record | {"positive_ids": []}) == text
        records.append(record)
    # Historical builder's source digest report would otherwise read complete
    # mixed files. Use the declared historical values here and verify the
    # independently rebuilt full example digest instead.
    historical_digests = inputs.phase3b["source_digests"]
    with patch.object(h, "load_training_rows", return_value=pd.DataFrame(records)), patch.object(
            h, "sha256_portable", side_effect=lambda path: historical_digests[path.relative_to(inputs.root).as_posix()]):
        cfg = inputs.config["configuration"]
        examples, summary, negatives = h.build_training_examples(bm25_hard_negatives=cfg["bm25_hard_negatives"],
            random_negatives=cfg["random_negatives"], seed=cfg["seed"])
    assert summary["dataset_sha256"] == inputs.manifest["dataset_sha256"], summary["dataset_sha256"]
    assert negatives == read(inputs.full / "negative_summary.json")
    assert summary["excluded_no_catalog_positive"] == inputs.phase3b["excluded_no_catalog_positive"]
    assert len(examples) == 3466
    run = read(inputs.full / "training_metrics_epoch_1.json")
    layout = h.full_epoch_layout(len(examples), h.full_training_config(), epoch=1)
    assert Counter(i for group in layout for batch in group for i in batch) == Counter(range(len(examples)))
    assert run["examples_processed_epoch"] == 3466 and run["skipped_optimizer_updates"] == 0
    selected = inputs.selection["selected_checkpoint"]
    assert selected["epoch"] == 1 and selected["dataset_hash"] == summary["dataset_sha256"]
    assert selected["sha256"] == run["checkpoint"]["sha256"]
    require(inputs.root / selected["path"], selected["sha256"])
    require(inputs.root / run["checkpoint"]["path"], selected["sha256"])
    with (HERE / "historical_training_pairs.jsonl.gz").open("wb") as raw, gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", mtime=0) as out:
        for ex in examples:
            row = {k: ex[k] for k in ("model_id", "reaction_id", "cluster_id", "positive_ids", "negatives")}
            out.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
    freeze = {"dataset_sha256": summary["dataset_sha256"], "n_examples": len(examples),
              "ordered_example_keys_sha256": h.stable_hash([key(x) for x in examples]),
              "historical_training_pairs_sha256": sha(HERE / "historical_training_pairs.jsonl.gz"),
              "checkpoint_sha256": selected["sha256"], "epoch_updates": len(layout), "skipped_updates": 0,
              "excluded_keys": [key(r) for r in summary["excluded_no_catalog_positive"]]}
    save("historical_rebuild.json", freeze)
    print("Rebuilt all 3,466 examples and 10,398 negatives; exact historical dataset digest verified.", flush=True)


def inventory(inputs, labels, examples):
    assert set(examples) <= set(inputs.training)
    data = {k: {"model_id": k[0], "reaction_id": k[1], "cluster_id": r["cluster_id"],
                "usable": k in examples} for k, r in inputs.training.items()}
    for row in rows(REP / "truncation_audit.csv"):
        if row["split"] != "train" or row["mode"] not in {"Q0", "Q2"}:
            continue
        r = data[key(row)]
        stem = row["mode"].lower()
        r[f"{stem}_truncated"] = row["truncated"] == "True"
        r[f"{stem}_tokens"] = int(row["untruncated_tokens"])
        r["canonical"] = int(row["canonical_entries"]) > 0
    for row in rows(inputs.meta):
        if row["split"] != "train":
            continue
        record = data[key(row)]
        assert record["cluster_id"] == row["cluster_id"]
        record["participants"] = int(row["chemical_participants_proxy"])
        record["ec_local_metadata"] = bool(json.loads(row["model_ec_evidence"]))
        record["ec_phase3d_enabled"] = False
        record["genome_scale"] = inputs.training[key(row)]["is_genome_scale"] == "True"
    ledger_file = inputs.root / "benchmark/phase3d/validation/ec_provenance_ledger.csv"
    val_freeze = read(ledger_file.parent / "ranking_freeze.json")
    require(ledger_file, val_freeze["files"][ledger_file.name])
    for row in rows(ledger_file):
        if row["split"] == "train" and row["eligible_assisted"] == "True":
            data[key(row)]["ec_phase3d_enabled"] = True
    unavailable = {tuple(k) for k in read(HERE / "historical_rebuild.json")["excluded_keys"]}
    assert set(data) - set(examples) == unavailable
    assert set(data) == set(labels)
    return pd.DataFrame(data.values())


def descriptive(frame):
    values = {"reactions": len(frame), "usable": int(frame.usable.sum()),
              "models": frame.model_id.nunique(), "clusters": frame.cluster_id.nunique(),
              "canonical_usable": int((frame.canonical & frame.usable).sum())}
    for column in ("canonical", "q0_truncated", "q2_truncated", "ec_local_metadata",
                   "ec_phase3d_enabled", "genome_scale"):
        values[column] = int(frame[column].sum())
        values[f"{column}_fraction"] = frame[column].mean()
    for column in ("participants", "q0_tokens", "q2_tokens"):
        for label, q in (("p10", .1), ("median", .5), ("p90", .9)):
            values[f"{column}_{label}"] = frame[column].quantile(q)
        values[f"{column}_mean"] = frame[column].mean()
    largest = frame.cluster_id.value_counts().iloc[0]
    values.update(largest_cluster_reactions=int(largest), largest_cluster_share=largest / len(frame))
    return values


def choose_partitions(frame, original):
    """Prespecified whole-cluster alternatives, optimized with metadata only."""
    grouped = frame.groupby("cluster_id").agg(n=("usable", "size"), usable=("usable", "sum"),
        canonical=("canonical", "sum"), long=("q2_truncated", "sum"))
    stats = grouped.to_dict("index")
    all_keys = sorted(stats)
    n = len(frame)
    usable_total = int(frame.usable.sum())
    canonical_total = int(frame.canonical.sum())
    small = [k for k in all_keys if stats[k]["n"] < 100]
    large = sorted(set(all_keys) - set(small))
    small_sets = [(combo, tuple(sum(stats[k][f] for k in combo) for f in ("n", "usable", "canonical", "long")))
                  for size in range(4, 12) for combo in combinations(small, size)]
    balanced, band, long = [], [], []
    for cluster_keys, totals in small_sets:
        count, usable, names, _ = totals
        if len(cluster_keys) >= 7 and 220 <= usable <= 340 and names >= 80:
            largest = max(stats[k]["n"] for k in cluster_keys) / count
            if largest <= .30:
                balanced.append(((abs(usable - 280), largest, -names, cluster_keys), cluster_keys))
        for big in large:
            both = tuple(sorted((*cluster_keys, big)))
            count_with = count + stats[big]["n"]
            usable_with = usable + stats[big]["usable"]
            if .15 <= usable_with / usable_total <= .25:
                band.append(((stats[big]["n"] / count_with, abs(usable_with / usable_total - .20),
                              -names, both), both))
        if len(cluster_keys) != 6:
            continue
        for bigs in combinations(large, 2):
            if any(stats[k]["long"] / stats[k]["n"] < .5 for k in bigs):
                continue
            both = tuple(sorted((*cluster_keys, *bigs)))
            count_with = count + sum(stats[k]["n"] for k in bigs)
            usable_with = usable + sum(stats[k]["usable"] for k in bigs)
            names_with = names + sum(stats[k]["canonical"] for k in bigs)
            if usable_total - usable_with >= 1700 and names_with >= 120 and canonical_total - names_with >= .5 * canonical_total:
                long.append(((max(stats[k]["n"] for k in bigs) / count_with,
                              -names_with, abs(count_with / n - .20), both), both))
    return {
        "original": tuple(sorted(original)),
        "size_band": min(band)[1],
        "balanced_smaller": min(balanced)[1],
        "two_long_clusters": min(long)[1],
    }


def exposure(keys, labels, examples):
    eval_set = set(keys)
    positives = defaultdict(set)
    negatives = defaultdict(set)
    for k, ex in examples.items():
        for doc in ex["positive_ids"]:
            positives[doc].add(k)
        for neg in ex["negatives"]:
            negatives[neg["kegg_id"]].add(k)
    union = set().union(*(set(labels[k]) for k in keys))
    other_pos = {doc for k in keys for doc in labels[k] if positives[doc] - {k}}
    outside_pos = {i for i in union if positives[i] - eval_set}
    outside_neg = {i for i in union if negatives[i] - eval_set}
    return {"rows": len(keys), "historical_query_exposure": sum(k in examples for k in keys),
            "distinct_accepted_ids": len(union), "distinct_ids_historical_positive": sum(bool(positives[i]) for i in union),
            "distinct_ids_positive_on_another_query": len(other_pos),
            "distinct_ids_historical_negative": sum(bool(negatives[i]) for i in union),
            "distinct_ids_positive_outside_partition_side": len(outside_pos),
            "distinct_ids_negative_outside_partition_side": len(outside_neg),
            "rows_any_historical_positive_doc": sum(any(positives[i] for i in labels[k]) for k in keys),
            "rows_any_historical_negative_doc": sum(any(negatives[i] for i in labels[k]) for k in keys),
            "rows_positive_doc_seen_on_another_query": sum(any(positives[i] - {k} for i in labels[k]) for k in keys),
            "rows_positive_doc_seen_outside_partition_side": sum(bool(set(labels[k]) & outside_pos) for k in keys),
            "rows_negative_doc_seen_outside_partition_side": sum(bool(set(labels[k]) & outside_neg) for k in keys)}


def verify_assignment(fit, dev):
    if set(fit.cluster_id) & set(dev.cluster_id) or set(fit.model_id) & set(dev.model_id):
        raise ValueError("A model or cluster crosses the partition")


def checkpoint_cache(inputs):
    init = read(inputs.full / "initialization.json")
    path = inputs.root / init["cache"] / "models--BAAI--bge-small-en-v1.5" / "snapshots" / init["revision"]
    mirror = inputs.full / "_model_cache" / "models--BAAI--bge-small-en-v1.5" / "snapshots" / init["revision"]
    expected = ("config.json", "model.safetensors", "special_tokens_map.json", "tokenizer.json",
                "tokenizer_config.json", "vocab.txt")
    if not all((path / name).is_file() for name in expected):
        raise FileNotFoundError(f"Pinned original snapshot incomplete: {path}")
    files = {name: sha(path / name) for name in expected}
    mirrors = all((mirror / name).is_file() and sha(mirror / name) == checksum for name, checksum in files.items())
    return {"model": init["model"], "revision": init["revision"], "local_directory": path.relative_to(inputs.root).as_posix(),
            "files": files, "full_run_cache_matches": mirrors,
            "verification": "Verified all previously cached file bytes against the duplicate local snapshot; no model instantiated."}


def compare(inputs, labels):
    freeze = read(HERE / "historical_rebuild.json")
    require(HERE / "historical_training_pairs.jsonl.gz", freeze["historical_training_pairs_sha256"])
    assert freeze["dataset_sha256"] == inputs.manifest["dataset_sha256"]
    examples = {key(r): r for r in jsonl(HERE / "historical_training_pairs.jsonl.gz")}
    assert len(examples) == freeze["n_examples"]
    frame = inventory(inputs, labels, examples)
    clusters = [{"cluster_id": c, **descriptive(g), "model_ids": "|".join(sorted(set(g.model_id)))}
                for c, g in frame.groupby("cluster_id")]
    table("cluster_inventory.csv", clusters)
    original = read(REP / "proposed_training_split.json")["dev_clusters"]
    chosen = choose_partitions(frame, original)
    candidates, results, coverage = {}, [], []
    for name, dev_ids in chosen.items():
        df_dev = frame[frame.cluster_id.isin(dev_ids)]
        df_fit = frame[~frame.cluster_id.isin(dev_ids)]
        verify_assignment(df_fit, df_dev)
        candidates[name] = {"development_clusters": list(dev_ids), "fit_clusters": sorted(set(df_fit.cluster_id))}
        summaries = {}
        for label, data in (("fit", df_fit), ("development", df_dev)):
            summaries[label] = descriptive(data)
            results.append({"partition": name, "side": label, **summaries[label]})
            coverage.append({"partition": name, "side": label, **exposure(
                list(zip(data.model_id, data.reaction_id)), labels, examples)})
        results.append({"partition": name, "side": "development_minus_fit",
                        **{col: summaries["development"][col] - summaries["fit"][col]
                           for col in summaries["fit"]}})
    table("partition_comparison.csv", results)
    table("checkpoint_exposure_summary.csv", coverage)
    save("candidate_partitions.json", candidates)
    save("recommended_training_split.json", {"partition": RECOMMENDED, **candidates[RECOMMENDED],
         "prospective_only": True, "external_validation_excluded_from_fit_mining_and_selection": True})
    tracked = ("dataset_manifest.json", "dataset_summary.json", "full_training_config.json", "negative_summary.json",
               "initialization.json", "selected_checkpoint.json", "training_metrics_epoch_1.json", "metrics_epoch_1.json")
    save("provenance.json", {
        "start_commit": "9543c3e6245e8ceca2bf1368ab709368e5d72987",
        "historical_script_sha256": sha(Path(inputs.historical.__file__)),
        "historical_script_git_commit": subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", "benchmark/scripts/phase3_biencoder.py"], cwd=inputs.root,
            text=True).strip(),
        "historical_report_sha256": {name: sha(inputs.full / name) for name in tracked},
        "split_manifest_sha256_portable": inputs.phase3b["source_digests"]["benchmark/phase3/splits.csv"],
        "original_proposed_split_sha256": sha(REP / "proposed_training_split.json"),
        "frozen_phase3d7b_inputs": inputs.intake["frozen_inputs"],
        "training_metadata_sha256": sha(inputs.meta), "historical_rebuild": freeze,
        "selected_training_checkpoint": inputs.selection["selected_checkpoint"],
        "original_pretrained_snapshot": checkpoint_cache(inputs),
        "assigned_train_reactions": 3497, "train_clusters": 21,
        "historical_external_validation_checkpoint_selection": 969,
        "external_validation_payload_decoded_this_audit": False, "held_out_payload_decoded": False,
        "new_downloads": False, "training_executed": False, "live_llm_calls": 0})
    print("Wrote candidate, inventory and exact exposure tables.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rebuild", "compare"])
    parser.add_argument("reviewed_checkout", type=Path)
    args = parser.parse_args()
    inputs = Inputs(args.reviewed_checkout.resolve())
    {"rebuild": rebuild, "compare": compare}[args.stage](inputs, training_labels(inputs))
