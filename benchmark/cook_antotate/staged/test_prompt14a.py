"""Software-only review tests. All simulated decisions use synthetic records."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt14a import PRIVATE, EVIDENCE, make_html, protected
from prompt14a_validate import FLAGS, initial_state, counts, validate_review, read_json, descriptive_summary
from runner import digest, file_sha


def fixture():
    candidates = [{"kegg_id": f"R{i:05d}", "fused_rank": i, "equation": "<script>throw 1</script>",
                   "evidence_id": f"E{i:02d}", "bm25_rank": i} for i in range(1, 11)]
    body = {"schema": "cook-reaction-review-dataset-v1", "case_study": "software-fixture", "source_sha256": "s",
            "retrieval_seal": "r", "selection_seal": "p", "reactions": [
                {"id": f"fixture{i}", "ordinal": i, "stratum": "biochemical_transformation",
                 "source": {"equation": "a => b", "participants": []}, "candidates": candidates,
                 "selection": {"predicted_kegg_id": "R00001", "selected_evidence_rank": 1,
                               "supporting_evidence_ids": ["E01"]}} for i in range(1, 5)]}
    return body | {"sha256": digest(body)}


def test_all_outcomes_revision_and_roundtrip(tmp_path):
    from runner import write_new
    data = fixture()
    old = deepcopy(data)
    review = initial_state(data)
    assert validate_review(data, review)["pending"] == 4
    for row, status in zip(review["rows"], ("accept", "reject", "correct", "uncertain"), strict=True):
        row.update(status=status, justification="Synthetic review", flags=list(FLAGS[:2]))
        if status == "correct":
            row["replacement"] = "R99999"
    review["counts"] = counts(review["rows"])
    review["kind"] = "completed"
    path = tmp_path / "review.json"
    write_new(path, review)
    assert validate_review(data, read_json(path))["correct"] == 1
    assert descriptive_summary(data, review)["correction_origin_counts"] == {"outside_top_ten": 1}
    review["rows"][2]["replacement"] = "R00002"
    assert validate_review(data, review)["correct"] == 1
    assert descriptive_summary(data, review)["correction_origin_counts"] == {"inside_top_ten": 1}
    assert data == old


@pytest.mark.parametrize("edit", [
    {"status": "other"}, {"status": "accept"}, {"status": "correct", "justification": "fixture"},
    {"status": "correct", "justification": "fixture", "replacement": "R00001"},
    {"status": "correct", "justification": "fixture", "replacement": "Rxyz"},
    {"status": "accept", "justification": "fixture", "replacement": "R00002"},
    {"original_prediction": "R00002"}, {"flags": [FLAGS[0], FLAGS[0]]},
])
def test_invalid_decisions(edit):
    data = fixture()
    review = initial_state(data)
    review["rows"][0].update(edit)
    if review["rows"][0]["status"] != "other":
        review["counts"] = counts(review["rows"])
    with pytest.raises(ValueError):
        validate_review(data, review)


@pytest.mark.parametrize("change", ["missing", "duplicate", "seal", "schema", "counts", "completed"])
def test_incompatible_exports(change):
    data = fixture()
    review = initial_state(data)
    if change == "missing":
        review["rows"].pop()
    if change == "duplicate":
        review["rows"][1] = review["rows"][0]
    if change == "seal":
        review["selection_seal"] = "wrong"
    if change == "schema":
        review["schema"] = "old"
    if change == "counts":
        review["counts"]["pending"] = 1
    if change == "completed":
        review["kind"] = "completed"
    with pytest.raises(ValueError):
        validate_review(data, review)


def test_corrupt_json(tmp_path):
    path = tmp_path / "review.json"
    path.write_text('{"kind": "progress", "kind": "completed"}', encoding="utf-8")
    with pytest.raises(ValueError):
        read_json(path)


def test_script_escaping_and_offline_policy():
    data = fixture()
    html = make_html(data, initial_state(data))
    assert "<script>throw 1</script>" not in html
    assert "\\u003cscript>throw 1" in html
    assert "connect-src 'none'" in html and "<script src=" not in html


def test_real_bundle_immutable_and_pending():
    data = read_json(PRIVATE / "review-dataset.json")
    state = read_json(PRIVATE / "initial-review.json")
    proof = read_json(EVIDENCE)
    assert validate_review(data, state) == {"pending": 94, "accept": 0, "reject": 0, "correct": 0, "uncertain": 0}
    assert len(data["reactions"]) == 94 and [r["ordinal"] for r in data["reactions"]] == list(range(1, 95))
    assert [r["stratum"] for r in data["reactions"]].count("enzyme_degradation_sink") == 37
    for row in data["reactions"]:
        assert "status" not in row
        assert len(row["candidates"]) == 10
        assert digest(row["candidates"]) == row["provenance"]["request"]["ordered_evidence_sha256"]
        assert row["candidates"][row["selection"]["selected_evidence_rank"] - 1]["kegg_id"] == row["selection"]["predicted_kegg_id"]
        for p in row["source"]["participants"]:
            assert not p["used_as_identity_evidence"] or p["automated"]["activated"]
    assert data["sha256"] == proof["dataset_seal"]
    assert file_sha(PRIVATE / "review-dataset.json") == proof["dataset_serialized_sha256"]
    assert file_sha(PRIVATE / "reviewer/index.html") == proof["html_sha256"]
    assert digest(protected()) == proof["protected_inventory_sha256"]


def test_prompt13_historical_inventory_preserved():
    # Prompt 13's exact directory equality was a same-checkpoint assertion.
    # This checkpoint adds files, so verify every original file by its pinned bytes.
    from prompt13_common import PRIVATE as previous
    snapshot = read_json(previous / "protected-before.json")
    assert snapshot
    assert all(file_sha(Path(path)) == sha for path, sha in snapshot.items())
