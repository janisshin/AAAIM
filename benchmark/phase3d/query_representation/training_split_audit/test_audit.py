"""Test exposure units, group isolation, and consistency of the sealed audit outputs."""
import pandas as pd
import pytest

from run_audit import HERE, RECOMMENDED, choose_partitions, exposure, jsonl, read, require, verify_assignment


@pytest.mark.parametrize("fit_row,dev_row", [
    (("m1", "c1"), ("m1", "c2")),
    (("m1", "c1"), ("m2", "c1")),
])
def test_reject_shared_clusters_and_models(fit_row, dev_row):
    fit, dev = [pd.DataFrame([r], columns=["model_id", "cluster_id"]) for r in (fit_row, dev_row)]
    with pytest.raises(ValueError, match="crosses"):
        verify_assignment(fit, dev)


def test_exposure_distinguishes_identity_and_document_roles():
    a, b, c = ("m1", "a"), ("m2", "b"), ("m3", "c")
    labels = {a: ["R00001"], b: ["R00001"], c: ["R00002", "R00003"]}
    examples = {
        a: {"positive_ids": ["R00001"], "negatives": [{"kegg_id": "R00002"}]},
        b: {"positive_ids": ["R00001"], "negatives": []},
    }
    found = exposure([a, c], labels, examples)
    assert found["historical_query_exposure"] == 1
    assert found["distinct_ids_historical_positive"] == 1
    assert found["distinct_ids_historical_negative"] == 1
    assert found["distinct_ids_positive_on_another_query"] == 1
    assert found["distinct_ids_positive_outside_partition_side"] == 1
    assert found["distinct_ids_negative_outside_partition_side"] == 0


def test_partitions_reproduce_from_inventory():
    aggregates = pd.read_csv(HERE / "cluster_inventory.csv")
    records = []
    for row in aggregates.itertuples():
        for i in range(row.reactions):
            records.append({"cluster_id": row.cluster_id, "usable": i < row.usable,
                            "canonical": i < row.canonical, "q2_truncated": i < row.q2_truncated})
    frame = pd.DataFrame(records)
    original = read(HERE.parent / "proposed_training_split.json")["dev_clusters"]
    frozen = read(HERE / "candidate_partitions.json")
    assert {k: list(v) for k, v in choose_partitions(frame, original).items()} == {
        k: v["development_clusters"] for k, v in frozen.items()}
    for split in frozen.values():
        assert not set(split["development_clusters"]) & set(split["fit_clusters"])
        assert set(split["development_clusters"] + split["fit_clusters"]) == set(aggregates.cluster_id)
    assert frame[frame.cluster_id.isin(frozen["balanced_smaller"]["development_clusters"])].q2_truncated.sum() == 0


def test_frozen_rebuild_and_recommendation():
    freeze = read(HERE / "historical_rebuild.json")
    path = HERE / "historical_training_pairs.jsonl.gz"
    require(path, freeze["historical_training_pairs_sha256"])
    pairs = list(jsonl(path))
    assert len(pairs) == freeze["n_examples"] == 3466
    assert sum(len(r["negatives"]) for r in pairs) == 10398
    assert len({r["cluster_id"] for r in pairs}) == 21
    candidates = read(HERE / "candidate_partitions.json")
    recommended = read(HERE / "recommended_training_split.json")
    assert recommended["partition"] == RECOMMENDED
    assert recommended["development_clusters"] == candidates[RECOMMENDED]["development_clusters"]
