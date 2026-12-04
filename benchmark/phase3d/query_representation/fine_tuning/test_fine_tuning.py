"""Selection, RRF and reproducibility checks without a training or provider call."""
import numpy as np
import pytest

from evaluate import fused_order, rank_of, select
from train import HERE, HIERARCHY, REP, read, require


def test_rrf_requires_consistent_catalog_tie_break_and_depth():
    a = np.arange(110)
    b = a[::-1]
    combined = fused_order(a, b, 110)
    weights = {i: 0.0 for i in a}
    for ranking in (a, b):
        for rank, kid in enumerate(ranking[:100], 1):
            weights[kid] += 1 / (60 + rank)
    expected = sorted(a, key=lambda i: (-weights[i], i))
    assert combined.tolist() == expected


def test_no_catalog_reference_is_a_miss():
    assert rank_of(np.arange(10), []) is None
    assert rank_of(np.arange(10), [12]) is None
    assert rank_of(np.arange(10), [3, 1]) == 2


@pytest.mark.parametrize("patch,expected", [
    ({"cluster_macro": .89}, 0),
    ({"cluster_macro": .91, "lost_vs_epoch0": 20}, 1),
    ({"lost_vs_epoch0": 1, "reaction_micro": .99}, 0),
    ({"reaction_micro": .91}, 1),
    ({"dense_mrr": .91}, 1),
    ({}, 0),
])
def test_selection_hierarchy_includes_epoch_zero(patch, expected):
    base = dict(epoch=0, cluster_macro=.9, lost_vs_epoch0=0, reaction_micro=.9, dense_mrr=.9)
    challenger = {**base, "epoch": 1, **patch}
    assert select([challenger, base])["epoch"] == expected


def test_frozen_training_config_and_shared_negatives():
    cfg = read(HERE / "training_config.json")
    assert tuple(cfg["selection_hierarchy"]) == HIERARCHY
    assert cfg["optimizer_updates_per_epoch"] == [434, 434, 434]
    assert cfg["historical_hyperparameters"]["warmup_steps"] == 131
    require(REP / "queries.jsonl.gz", cfg["query_archive_sha256"])
    require(HERE / "training_protocol.md", cfg["training_protocol_sha256"])
    population = read(HERE / "training_population_manifest.json")
    assert population["assigned"] == 3497 and population["usable"] == 3466
    assert len(population["clusters"]) == 21
    negative = read(HERE / "negative_sampling_verification.json")
    assert negative["by_source"] == {"bm25": 6932, "random": 3466}
    assert not negative["regenerated"] and not negative["validation_used_for_mining"]


def test_completed_outputs_if_present():
    if not (HERE / "provenance.json").exists():
        pytest.skip("Complete both arms and the offline ranking and scoring stages")
    manifest = read(HERE / "checkpoint_manifest.json")
    assert len(set(manifest["initial_weights_sha256"].values())) == 1
    assert {(r["arm"], r["epoch"]) for r in manifest["checkpoints"]} == {
        (arm, epoch) for arm in ("Q1", "Q2") for epoch in range(4)}
    freeze = read(HERE / "candidate_freeze.json")
    assert freeze["token_tensor_parity_rows"] == 2973
    assert freeze["validated_query_count"] == 969
    provenance = read(HERE / "provenance.json")
    require(HERE / "candidate_freeze.json", provenance["candidate_freeze_sha256"])
    assert provenance["validation_labels_read_after_candidate_freeze"]
    assert provenance["held_out_payload_decoded"] is False
