import pytest

import prompt14c_evaluate as evaluation
from runner import MODEL_SHA256, seal


def test_first_acceptable_rank_and_ten_truncation():
    assert evaluation.first_rank(["R00004", "R00002", "R00001"], {"R00001", "R00002"}) == 2
    assert evaluation.first_rank(["R00004"], {"R00001"}) is None
    rows = [{"reference_ranks": {"rrf": rank}, "candidate_depths": {"rrf": 20}} for rank in (1, 2, 11, None)]
    metrics = evaluation.retrieval_metrics(rows, "rrf")
    assert [scores["numerator"] for scores in metrics["recall"].values()] == [1, 2, 2, 2]
    assert metrics["mrr_at_10"]["value"] == pytest.approx(0.375)
    assert metrics["top10_absent"] == 2
    assert metrics["full_frozen_depth_absent"] == 1


@pytest.mark.parametrize(("gain", "loss", "p"), [(0, 0, 1), (3, 1, .625), (0, 5, .0625), (2, 2, 1)])
def test_exact_mcnemar(gain, loss, p):
    assert evaluation.exact_mcnemar(gain, loss) == p
    assert evaluation.exact_mcnemar(loss, gain) == p


def test_wilson_endpoints_and_zero_denominator():
    assert evaluation.proportion(0, 0)["wilson_95_percent"] is None
    assert evaluation.proportion(10, 10)["wilson_95_percent"] == pytest.approx([72.24672, 100])
    assert evaluation.proportion(0, 10)["wilson_95_percent"] == pytest.approx([0, 27.75328])
    with pytest.raises(ValueError, match="Invalid proportion"):
        evaluation.proportion(4, 3)


def test_failure_attribution_preserves_earliest_observed_stage():
    for outcome in evaluation.OUTCOMES:
        assert evaluation.attribute(False, False, outcome) == "absent_from_top10"
    assert evaluation.attribute(True, True, "llm_selection") == "correct_final"
    assert evaluation.attribute(False, True, "llm_selection") == "retrieved_incorrect_selection"
    assert evaluation.attribute(False, True, "llm_biological_abstention") == "retrieved_llm_abstention"
    assert evaluation.attribute(False, True, "provider_or_runtime_failure") == "retrieved_invalid_or_execution_failure"


def test_integrity_rejects_altered_bytes_and_parent(tmp_path, monkeypatch):
    relative = "sealed.json"
    path = tmp_path / relative
    path.write_bytes(b"original")
    monkeypatch.setattr(evaluation, "HERE", tmp_path)
    monkeypatch.setitem(evaluation.INPUTS, "fixture", (relative, evaluation.file_sha(path)))
    assert evaluation.checked_input("fixture") == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Input byte checksum differs"):
        evaluation.checked_input("fixture")
    artifact = seal("fixture", MODEL_SHA256, {"sample": True}, algorithm_sha256="algorithm", parent_sha256="parent")
    assert evaluation.check_envelope(artifact, "fixture", "algorithm", "parent", artifact["sha256"]) == {"sample": True}
    with pytest.raises(ValueError, match="Seal or parent mismatch"):
        evaluation.check_envelope(artifact, "fixture", "algorithm", "changed", artifact["sha256"])
    artifact["payload"]["sample"] = False
    with pytest.raises(ValueError, match="checksum mismatch"):
        evaluation.check_envelope(artifact, "fixture", "algorithm", "parent", artifact["sha256"])


def test_noncontiguous_or_duplicate_frozen_ranks_are_rejected():
    with pytest.raises(ValueError, match="Noncontiguous"):
        evaluation.rank_candidates([{"kegg_id": "R00001", "rank": 3}])
    with pytest.raises(ValueError, match="duplicate"):
        evaluation.rank_candidates([{"kegg_id": "R00001", "rank": 1}, {"kegg_id": "R00001", "rank": 2}])
