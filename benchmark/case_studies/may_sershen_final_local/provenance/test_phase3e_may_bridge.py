"""Offline execution-bridge fixtures. No model or retrieval weights are loaded."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

TREE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TREE / "scripts"))
from run_phase3e_may_local import MODELS, PLAN, read, records, run_requests, verify_request
from verify_phase3e_integration import grounded


@pytest.mark.parametrize("model", MODELS)
def test_frozen_payload_detects_drift(model):
    shared = {r["reaction_id"]: r for r in read(PLAN / "may_shared_evidence.json")}
    request = records(PLAN / f"{model}.requests.jsonl.gz")[0]
    system = request["messages"][0]["content"]
    verify_request(request, shared[request["reaction_id"]], system, request["output_limit"])
    request = deepcopy(request)
    request["messages"][1]["content"] += "\nUnexpected prose."
    with pytest.raises(ValueError, match="shared evidence"):
        verify_request(request, shared[request["reaction_id"]], system, request["output_limit"])


def test_journal_validates_and_never_repeats_uncertain_requests(tmp_path):
    selection = (TREE.parent / "results_generation/benchmark/results_generation/selection_v1")
    sys.path.append(str(selection))
    from checkpoint import Store, process

    rows = [{"configuration_id": MODELS[0], "model_id": "fixture", "reaction_id": f"v{i}"} for i in range(1, 4)]
    requests = [{**row, "request_sha256": grounded.digest(row)} for row in rows]
    shared = {row["reaction_id"]: {"evidence": []} for row in rows}
    calls = []

    def infer(request):
        calls.append(request["reaction_id"])
        return {"raw_response": "fixture", "generation_success": True}

    def validate(request, raw, evidence):
        assert raw["raw_response"] == "fixture" and not evidence
        return {"status": "evidence_noncompliant", "answer": None}

    store = Store(tmp_path / "fixture.sqlite", {"simulation": True}, requests)
    try:
        store.start(requests[0])  # An interrupted prior response has unknown dispatch state.
        store.start(requests[1])
        store.capture(requests[1], {"raw_response": "fixture", "generation_success": True})
        run_requests(store, requests, infer, validate, shared, process)
        run_requests(store, requests, infer, validate, shared, process)
        assert calls == ["v3"]
        assert store.status() == {"completed": 3}
        assert store.verify()
        assert store.db.execute("SELECT count(*) FROM events WHERE payload LIKE '%resolved_as_generation_failure%'").fetchone()[0] == 1
    finally:
        store.close()
