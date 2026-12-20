"""Regression checks for matched training, ranking freezes and selection."""
import numpy as np
import pandas as pd
import pytest

from train_identifier_free import ABLATION, CACHE, HERE
from rank_checkpoints import fuse, no_ec, verify_matrix
from score_checkpoints import check_freeze, load_stage, prefix_rank, select
from run_ablation import get_key, jsonl, read, require, without_chebi


def test_phase3e1_published_control_and_paired_results():
    original = pd.read_csv(ABLATION / "validation_metrics.csv")
    hits = original[original.aggregation == "reaction_micro"].pivot(index="configuration", columns="method",
                                                                     values="hits_at_10")
    assert hits.bm25.tolist() == [944, 944, 944, 944]
    assert hits.dense.tolist() == [911, 911, 916, 916]
    assert hits.rrf.tolist() == [950, 950, 949, 949]
    assert pd.read_csv(ABLATION / "bm25_score_changes.csv").empty
    diagnostic = pd.read_csv(ABLATION / "tokenization_diagnostics.csv").query("population == 'validation'")
    assert (diagnostic.original_truncated.sum(), diagnostic.modified_truncated.sum()) == (421, 41)
    assert (diagnostic.canonical_full_original.sum(), diagnostic.canonical_full_modified.sum()) == (361, 376)
    case = pd.read_csv(ABLATION / "may_sershen_metrics.csv").query(
        "method == 'rrf' and aggregation == 'reaction_micro'").set_index("configuration")
    assert list(case.hits_at_1) == [14, 14, 15, 15] and list(case.hits_at_10) == [15] * 4


def test_training_parity_and_identical_serializer():
    verified = read(HERE / "training_data_verification.json")
    config = read(HERE / "training_config.json")
    negatives = verified["negative_sampling"]
    assert (verified["assigned"], verified["usable"], len(verified["clusters"])) == (3497, 3466, 21)
    assert negatives["by_source"] == {"bm25": 6932, "random": 3466}
    assert negatives["accepted_positives_preserved"] and not negatives["regenerated"]
    assert verified["multiple_positive_count"] == 65 and not verified["held_out_payload_accessed"]
    assert config["optimizer_updates_per_epoch"] == [434, 434, 434]
    assert config["historical_hyperparameters"]["warmup_steps"] == 131
    assert config["order_sha256"] == "0798c1d4a2c7aa30b45180a5789585753df816a4b9548aee2af8b38ca3188dfe"
    training = list(jsonl(CACHE / "training_queries.jsonl.gz"))
    assert len(training) == len({get_key(row) for row in training}) == 3466
    for row in [*training, *jsonl(ABLATION / "queries.jsonl.gz")]:
        assert row["Q2_no_chebi"] == without_chebi(row["Q2"])
    assert no_ec("Mapped compounds: X C00001\nReaction enzymes: EC=1.2.3.4") == "Mapped compounds: X C00001"


@pytest.mark.parametrize(("overrides", "expected"), [
    ({"cluster_macro": .80}, 1),
    ({"lost_vs_epoch0": 0}, 1),
    ({"reaction_micro": .99}, 1),
    ({"dense_mrr": .97}, 1),
    ({}, 0),
])
def test_checkpoint_selection_hierarchy(overrides, expected):
    old = dict(epoch=0, cluster_macro=.75, lost_vs_epoch0=1, reaction_micro=.95, dense_mrr=.91)
    new = {**old, "epoch": 1, **overrides}
    assert select([old, new])["epoch"] == expected


def test_fusion_prefix_reconstructs_reference_rank():
    order = np.arange(300, dtype=np.uint16)
    rolled = np.roll(order, 150)
    fused = fuse(rolled, rolled, len(order))
    prefix = fused[:200]
    for wanted in ({5, 211}, {82}, {299}, {0, 210}, set()):
        rank = next((i for i, ref in enumerate(fused, 1) if ref in wanted), 0)
        assert prefix_rank(prefix, wanted, len(order), True) == rank


def test_validation_freeze_and_checkpoint_document_compatibility():
    frozen = check_freeze("validation")
    assert frozen["query_count"] == 969 and len(frozen["document_matrices"]) == 4
    checks = read(HERE / "checkpoint_manifest.json")["checkpoints"]
    assert len({r["sha256"] for r in checks}) == 4
    for epoch, record in enumerate(checks):
        checkpoint = HERE / record["path"]
        require(checkpoint, record["sha256"])
        file = CACHE / f"t3_epoch{epoch}_documents.npy"
        info = read(file.with_suffix(".json"))
        assert info["checkpoint_sha256"] == record["sha256"]
        require(file, info["sha256"])
        verify_matrix(np.load(file, allow_pickle=False, mmap_mode="r"), 12312)
    q, ids, arrays = load_stage("validation")
    with np.load(ABLATION / "rankings.npz", allow_pickle=False) as archive:
        from evaluate_ablation import load_rankings
        index = {tuple(key): i for i, key in enumerate(archive["keys"])}
        original = load_rankings(archive)
        np.testing.assert_array_equal(arrays["P1_bm25"], original["A1_bm25"][[index[get_key(r)] for r in q]])
        assert ids == archive["ids"].tolist()


def test_may_selection_and_denominators():
    selection = read(HERE / "checkpoint_selection.json")
    assert not selection["may_used"]
    require(HERE / "ranking_freeze_validation.json", selection["validation_freeze_sha256"])
    assert check_freeze("may")["query_count"] == 22
    frame = pd.read_csv(HERE / "validation_reference_ranks.csv")
    control = frame.query("policy == 'P1' and configuration == 'T0' and method == 'rrf'")
    assert len(control) == 969 and control.catalog_positive.sum() == 959
    for arm in ("T0", "T1", "T2", "T3"):
        case = pd.read_csv(HERE / "may_sershen_regressions.csv").query("configuration == @arm and method == 'rrf'")
        assert case.cohort.value_counts().to_dict() == {"reviewed_matches": 15, "reviewed_no_match": 7}

