"""Pure software checks; actual tokenizer probes run via prompt12a.py."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt11r import full_fixture
from prompt12a import ABSTAIN, CONFIG, FROZEN, REPO, TokenizerOnly, answer, raw_fixture, strengthened, transport
from prompt12a_persistence import Checkpoints, classified, request_binding
from runner import MODEL_SHA256, file_sha


@pytest.fixture
def prepared(monkeypatch):
    from core.reaction import grounded, retrieval

    record = full_fixture()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("This path must never retrieve, annotate, export or execute")

    monkeypatch.setattr(grounded, "build_queries", forbidden)
    monkeypatch.setattr(grounded, "execute_payload", forbidden)
    monkeypatch.setattr(grounded, "annotate_grounded", forbidden)
    monkeypatch.setattr(retrieval.ReactionRetriever, "retrieve", forbidden)
    monkeypatch.setattr(retrieval.ReactionRetriever, "encode", forbidden)
    monkeypatch.setattr(retrieval, "fusion", forbidden)
    return record


def event(raw=None, stop="eos"):
    return {"raw": raw, "stop": stop, "usage": {"input_tokens": 100, "output_tokens": 30 if raw else 0},
            "telemetry": {"prefill_seconds": 0.1, "generation_seconds": 0.2, "peak_reserved_mib": None}}


def test_frozen_only_render_and_no_execution(prepared):
    messages, original, target, visible = transport(prepared)
    assert messages[1]["content"] == target + visible
    assert all(e["kegg_id"] in visible for e in prepared["selection_candidates"])
    assert original["additionalProperties"] is False
    assert CONFIG["context"] - CONFIG["max_output_tokens"] == 6144
    bad = deepcopy(prepared)
    bad["selection_candidates"].reverse()
    with pytest.raises(ValueError):
        transport(bad)
    session = TokenizerOnly(REPO, CONFIG, None, "reaction_selection")
    for fn in (session.load, session.generate):
        with pytest.raises(PermissionError):
            fn()


def test_validation_layers(prepared):
    _, original, _, _ = transport(prepared)
    evidence = prepared["selection_candidates"]
    spec = strengthened(original, evidence)
    valid = answer(evidence[0])
    fixtures = [
        (raw_fixture(valid), "selected"), (raw_fixture(ABSTAIN), "abstained"),
        ('{"abstain":false,"abstain":false}', "invalid_json"),
        ('{"confidence":Infinity}', "invalid_json"), ("{", "invalid_json"),
        (raw_fixture(valid | {"extra": True}), "schema_invalid"),
        (raw_fixture(valid | {"selected_evidence_rank": 10}), "candidate_schema_invalid"),
        (raw_fixture(valid | {"supporting_evidence_ids": ["E10"]}), "evidence_noncompliant"),
        (raw_fixture(valid | {"supporting_evidence_ids": ["E01", "E01"]}), "evidence_noncompliant"),
    ]
    for text, expected in fixtures:
        result = classified(event(text), original, evidence, spec)
        assert result["status"] == expected
        assert (result["answer"] is not None) == (expected in {"selected", "abstained"})
    assert classified(event("{", "length"), original, evidence)["status"] == "incomplete"
    assert classified(event(None, "context_overflow"), original, evidence)["status"] == "context_budget_rejected"
    assert classified(event(None, "runtime_failure"), original, evidence)["status"] == "provider_error"
    foreign = classified(event(raw_fixture(valid | {"predicted_kegg_id": "R99999"})), original, evidence, spec)
    assert foreign["semantic_diagnostics"] == ["candidate_membership"]


def test_selection_persistence_roundtrip_and_recovery(prepared, tmp_path):
    messages, original, _, _ = transport(prepared)
    evidence = prepared["selection_candidates"]
    candidate = strengthened(original, evidence)
    requests = [request_binding(reaction_id=f"software-only-{i}", messages=messages, rendered="fixture",
                                original=original, candidates=evidence, input_tokens=100,
                                candidate_schema=candidate) for i in range(1, 5)]
    contract = {"configuration": CONFIG, "retrieval_parent_sha256": FROZEN[0], "retrieval_serialized_sha256": FROZEN[1],
                "requests": requests, "software_fixture": True}
    path = tmp_path / "fixture"
    with pytest.raises(ValueError, match="not enabled"):
        Checkpoints(path, contract | {"software_fixture": False}, create=True)
    assert not path.exists()
    cp = Checkpoints(path, contract, create=True)
    cp.start(1)
    assert cp.read(1)["status"] == "interrupted" and cp.read(2)["status"] == "unexecuted"
    with pytest.raises(FileExistsError):
        cp.start(1)
    args = {"model_sha": MODEL_SHA256, "algorithm_sha": "1"*64}
    with pytest.raises(ValueError, match="Interrupted"):
        cp.aggregate(path / "interrupted.json", **args)
    records = [event(raw_fixture(answer(evidence[0]))), event(raw_fixture(ABSTAIN)), event("{"),
               event(None, "runtime_failure")]
    for i, record in enumerate(records, 1):
        if i > 1:
            cp.start(i)
        saved = cp.finish(i, record, original, evidence, candidate)
        assert saved["record"]["transport"] == record
    resume = Checkpoints(path, contract)
    with pytest.raises(ValueError, match="parent mismatch"):
        Checkpoints(path, contract | {"retrieval_parent_sha256": "wrong"})
    with pytest.raises(ValueError, match="cannot be started"):
        resume.start(1)
    with pytest.raises(ValueError, match="Evaluation-only"):
        resume.aggregate(path / "induced.json", extra={"ground_truth": True}, **args)
    assert [resume.read(i)["record"]["validation"]["status"] for i in range(1, 5)] == [
        "selected", "abstained", "invalid_json", "provider_error"]
    final = path / "software-fixture.json"
    proof = resume.aggregate(final, **args)
    assert proof["records"] == 4 and file_sha(final) == proof["serialized_sha256"]
    with pytest.raises(FileExistsError):
        resume.aggregate(final, **args)
    _, response, _ = resume.paths(2)
    with response.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="serialized checksum"):
        resume.read(2)
