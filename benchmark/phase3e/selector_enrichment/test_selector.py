"""Offline selector tests using the frozen plan and synthetic responses."""
from copy import deepcopy
import json

import pytest

from evaluate import metrics, predictions, response_status
from ledger import load_plan, record, reserve, usage_cost
from prepare import ARMS, HERE, MODEL, grounded, payload, target


@pytest.fixture(scope="module")
def freeze():
    return load_plan(HERE)


def test_freeze_parity_and_repeat_ids(freeze):
    _, plan, cases = freeze
    assert len(plan) == 330 and len(cases) == 22
    assert all(r["body"]["model"] == MODEL and r["body"]["tools"] == [] for r in plan)
    assert {r["repeat"] for r in plan} == {1, 2, 3}
    for case in cases.values():
        ident = case["reaction_id"]
        expected = grounded.provider_payload(case["query"], case["evidence"])
        assert payload(case, case["evidence"], "S0") == expected
        for arm in ARMS:
            copies = [r for r in plan if r["reaction_id"] == ident and r["arm"] == arm]
            assert len({r["payload_sha256"] for r in copies}) == 1
            assert len({r["execution_id"] for r in copies}) == 3
            assert all(r["body"] == payload(case, case["evidence"], arm) for r in copies)
        a, b = (payload(case, case["evidence"], arm) for arm in ("S3", "S4"))
        assert a.pop("instructions") != b.pop("instructions")
        assert a == b


def test_native_evidence_and_serialization(freeze, monkeypatch):
    import openai

    monkeypatch.setattr(openai, "OpenAI", lambda *a, **k: pytest.fail("Unexpected network client"))
    row = freeze[2]["v3"]
    before = deepcopy(row)
    assert "CHEBI:" in target(row, "S0")
    assert all("CHEBI:" not in target(row, arm) for arm in ARMS[1:])
    assert "Canonical names" in target(row, "S2")
    assert '"association":"modifier"' in target(row, "S3")
    assert "EC1p1p1p42_1" in target(row, "S3") and "1.1.1.42" in target(row, "S3")
    assert "Mapped compounds" not in target(row, "S3")
    assert payload(row, row["evidence"], "S4") == payload(row, row["evidence"], "S4")
    assert before == row


def test_missing_conflicting_and_multiple_claims(freeze):
    row = deepcopy(freeze[2]["v3"])
    enrich = row["query_enrichment"]
    claim = enrich["ec_claims"][0]
    row["query"] += "\nDirect marker [species=test; KEGG-compound=C00001]"
    enrich["participants"] = [
        {"species_id": "empty", "canonical": "", "stoichiometry": 1, "ambiguous": False, "conflict": False},
        {"species_id": "ambiguous", "canonical": "excluded-a", "stoichiometry": 1, "ambiguous": True, "conflict": False},
        {"species_id": "conflict", "canonical": "excluded-b", "stoichiometry": 1, "ambiguous": False, "conflict": True}]
    enrich["ec_claims"] = [
        {**claim, "ec": "2.1.1.1", "source": "reaction_cvterm"},
        {**claim, "ec": "2.2.2.2", "source": "modifier_cvterm", "associated_id": "mod_x"},
        {**claim, "ec": "3.3.3.3", "provenance": "confirmed_target_derived"},
        {**claim, "ec": "4.4.4.4", "source": "unrelated_model", "eligible_assisted": False}]
    result = target(row, "S3")
    assert "KEGG-compound=C00001" in result
    assert "Canonical names" not in result
    assert '"association":"reaction"' in result and '"association":"modifier"' in result
    assert "mod_x" in result and "2.1.1.1" in result and "2.2.2.2" in result
    assert "3.3.3.3" not in result and "4.4.4.4" not in result
    enrich["ec_claims"] = []
    assert "Reaction-associated EC" not in target(row, "S3")


def response(**changes):
    value = {"abstain": True, "predicted_kegg_id": None, "selected_evidence_rank": None,
             "supporting_evidence_ids": [], "confidence": .5, "reasoning_summary": "Insufficient distinction",
             "abstention_reason": "Key information absent", **changes}
    return {"model": MODEL, "status": "completed", "output": [
        {"type": "message", "content": [{"type": "output_text", "text": json.dumps(value)}]}]}


@pytest.mark.parametrize(("mode", "expected"), [("valid", "abstained"), ("support", "evidence_noncompliant"),
    ("selected", "selected"), ("id", "evidence_noncompliant"), ("rank", "evidence_noncompliant"),
    ("malformed", "schema_invalid"), ("provider", "provider_error"), ("reason", "evidence_noncompliant")])
def test_response_contract(freeze, mode, expected):
    evidence = freeze[2]["v3"]["evidence"]
    chosen = {"abstain": False, "predicted_kegg_id": evidence[0]["kegg_id"], "selected_evidence_rank": 1,
              "supporting_evidence_ids": ["E01"], "abstention_reason": None}
    if mode == "provider":
        raw = {"status": "failed", "model": MODEL}
    else:
        changes = {"valid": {}, "support": {"supporting_evidence_ids": ["E01"]}, "selected": chosen,
                   "id": {**chosen, "predicted_kegg_id": "R99999"}, "rank": {**chosen, "selected_evidence_rank": 2},
                   "malformed": {"abstain": "true"}, "reason": {"abstention_reason": ""}}
        raw = response(**changes[mode])
    assert response_status(raw, evidence)[0] == expected


def test_budget_restart_scope_and_failure(tmp_path, freeze):
    manifest, plan, _ = freeze
    path = tmp_path / "ledger.sqlite"
    first, second = plan[:2]
    authorization = {"approved": True, "scope": "phase3e3-may-v1", "plan_sha256": manifest["plan_sha256"],
                     "cap_micro_usd": first["pessimistic_micro_usd"]}
    with pytest.raises(PermissionError):
        reserve(path, HERE, {**authorization, "scope": "phase5"}, first["execution_id"])
    with pytest.raises(PermissionError):
        reserve(path, HERE, {**authorization, "plan_sha256": "different"}, first["execution_id"])
    assert reserve(path, HERE, authorization, first["execution_id"]) == first["body"]
    with pytest.raises(ValueError, match="Duplicate"):
        reserve(path, HERE, authorization, first["execution_id"])
    record(path, first["execution_id"], "transport_error", None, 0.01)
    with pytest.raises(ValueError, match="Budget exhausted"):
        reserve(path, HERE, authorization, second["execution_id"])


def test_cost_cache_breakdown():
    raw = {"usage": {"input_tokens": 100, "output_tokens": 20, "input_tokens_details": {
        "cached_tokens": 10, "cache_write_tokens": 30, "cache_write_tokens_details": {"ttl_12h_tokens": 10}}}}
    assert usage_cost(raw) == 210.5


def test_pending_and_wrong_model_stop_next_attempt(tmp_path, freeze):
    manifest, plan, _ = freeze
    path = tmp_path / "model_guard.sqlite"
    a, b = plan[:2]
    approval = {"approved": True, "scope": "phase3e3-may-v1", "plan_sha256": manifest["plan_sha256"],
                "cap_micro_usd": a["pessimistic_micro_usd"] + b["pessimistic_micro_usd"]}
    reserve(path, HERE, approval, a["execution_id"])
    with pytest.raises(ValueError, match="unresolved"):
        reserve(path, HERE, approval, b["execution_id"])
    record(path, a["execution_id"], "response", {"model": "unapproved-model"}, 0.1)
    with pytest.raises(ValueError, match="Budget exhausted"):
        reserve(path, HERE, approval, b["execution_id"])


def test_synthetic_reporting_preserves_failures(freeze):
    _, plan, evidence = freeze
    ids = sorted(evidence)
    refs = {rid: ([evidence[rid]["evidence"][0]["kegg_id"]] if i < 15 else []) for i, rid in enumerate(ids)}
    request = plan[0]
    records = {request["execution_id"]: {"outcome": "response", "raw": json.dumps(response(
        supporting_evidence_ids=["E01"])), "measured": None, "reserve": 13, "elapsed": 0.1}}
    rows = predictions([request], evidence, refs, records)
    assert rows[0]["status"] == "evidence_noncompliant"
    assert metrics(rows)["n"] == 1 and metrics(rows)["abstention_compliance"] == 0


def test_complete_report_runs_locally_with_no_provider(monkeypatch, tmp_path, freeze):
    import sqlite3
    import openai
    from evaluate import report

    monkeypatch.setattr(openai, "OpenAI", lambda *a, **k: pytest.fail("Unexpected provider client"))
    manifest, plan, evidence = freeze
    refs = {rid: ([evidence[rid]["evidence"][0]["kegg_id"]] if i < 15 else [])
            for i, rid in enumerate(sorted(evidence))}
    key, ledger, output = (tmp_path / name for name in ("references.json", "synthetic.db", "report"))
    key.write_text(json.dumps(refs), encoding="utf-8")
    # Populate a synthetic completed ledger without any authorization or transport.
    with sqlite3.connect(ledger) as db:
        db.execute("CREATE TABLE plan(scope TEXT, digest TEXT)")
        db.execute("INSERT INTO plan VALUES (?, ?)", ("phase3e3-may-v1", manifest["plan_sha256"]))
        db.execute("CREATE TABLE units(id TEXT, reserve INTEGER, outcome TEXT, raw TEXT, elapsed REAL, measured REAL)")
        db.executemany("INSERT INTO units VALUES (?, ?, ?, ?, ?, ?)",
                       [(r["execution_id"], r["pessimistic_micro_usd"], "response", json.dumps(response()), 0.1, None)
                        for r in plan])
    report(HERE, ledger, key, output)
    assert (output / "selection_and_compliance.pdf").is_file()
    assert len((output / "per_reaction_predictions.csv").read_text().splitlines()) == 331
    assert (output / "method_review.md").is_file()

