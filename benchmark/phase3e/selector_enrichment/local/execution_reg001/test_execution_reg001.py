"""Regression tests for local inference accounting, with no model calls."""
import sqlite3
from contextlib import closing

import pytest

from evaluate_local import raw_diagnostic, scored_rows, summarize, comparisons
from execute_local import PINS, result_shell, persist, setup_db
from ledger import load_plan
from preflight import verified_plan
from prepare_local import HERE


def test_ledger_binding_and_immutable_terminal_row(tmp_path):
    with closing(sqlite3.connect(tmp_path / "run.sqlite")) as db:
        setup_db(db, "qwen", {"scope": "a"})
        setup_db(db, "qwen", {"scope": "a"})
        with pytest.raises(ValueError, match="does not match"):
            setup_db(db, "qwen", {"scope": "b"})
        with db:
            db.execute("INSERT INTO results VALUES (1,'id','now',NULL)")
        persist(db, 1, {"status": "schema_invalid"})
        with pytest.raises(ValueError, match="already completed"):
            persist(db, 1, {"status": "selected"})


def test_incomplete_intent_preserved_without_repair():
    row = {"status": "incomplete", "termination": "generation_limit", "errors": [],
           "raw_text": '{"abstain": false, "predicted_kegg_id":"R00267",'}
    intent, raw, issues = raw_diagnostic(row)
    assert intent == "select" and raw["predicted_kegg_id"] == "R00267"
    assert issues == ["generation_limit"]


def test_synthetic_220_population_and_primary_denominators(tmp_path, monkeypatch):
    import evaluate_local
    _, _, evidence = load_plan(HERE.parent)
    primary = HERE.parents[6]
    ids = sorted(evidence)
    refs = {rid: {evidence[rid]["evidence"][0]["kegg_id"]} if i < 15 else set() for i, rid in enumerate(ids)}
    records = []
    for key in PINS:
        for row in verified_plan(primary, key):
            record = result_shell(row, key, {"test": True}, "now")
            record.update(status="schema_invalid", termination="eos", errors=["missing abstention_reason"],
                          raw_text='{"abstain":true}', seconds=1, output_tokens=2)
            records.append(record)
    scored = scored_rows(records, evidence, refs)
    assert len(scored) == 220 and all(r["outcome"] == "schema_invalid" for r in scored)
    assert all(r["raw_intent"] == "abstain" for r in scored)
    metrics = summarize(scored)
    all_rows = [r for r in metrics if r["population"] == "all"]
    assert len(all_rows) == 10
    assert all(r["n"] == 22 and r["positive"] == 15 and r["no_match"] == 7 and
               r["schema_invalid"] == 22 and r["correct_outcomes"] == 0 and
               r["attempted_abstentions"] == 22 and r["exchange_skipped"] == 0 for r in all_rows)
    details, paired = comparisons(scored)
    assert len(details) == 330 and len(paired) == 15
    monkeypatch.setattr(evaluate_local, "OUT", tmp_path)
    evaluate_local.figure_set(scored, metrics, paired)
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == 6

