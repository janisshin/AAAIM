"""REG-001 preflight regressions on the reviewed May model."""
import libsbml
import pytest

from preflight import (HERE, MODELS, NATIVE, account, build, eligible_evidence,
                       gated_queries, requests_for, reviewed_inputs, verified_plan)
from ledger import load_plan
from prepare import grounded, jsonl, retrieval

PRIMARY = HERE.parents[6]


def test_actual_may_preflight_reuses_evidence_without_inference(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Preflight must reuse archived candidates and never perform inference")

    monkeypatch.setattr(retrieval.BM25, "rank", forbidden)
    monkeypatch.setattr(retrieval.ReactionRetriever, "encode", forbidden)
    monkeypatch.setattr(retrieval.ReactionRetriever, "dense_ranking", forbidden)
    monkeypatch.setattr(retrieval, "fusion", forbidden)
    monkeypatch.setattr(grounded, "execute_payload", forbidden)
    counts = build(PRIMARY, tmp_path)
    assert counts["exchange_skipped"] == 0
    assert (counts["eligible_reference_positive"], counts["eligible_no_match"]) == (15, 7)
    assert counts["total_local_requests"] == 220
    assert len((tmp_path / "exchange_skip_ledger.csv").read_text().splitlines()) == 1
    for model in MODELS:
        rows = verified_plan(PRIMARY, model, tmp_path)
        assert len(rows) == 110
        assert len({r["reaction_id"] for r in rows}) == 22
        assert all(len({r["candidate_sha256"] for r in rows if r["reaction_id"] == rid}) == 1
                   for rid in {r["reaction_id"] for r in rows})


def test_one_sided_may_copy_never_looks_up_skipped_candidate(tmp_path, monkeypatch):
    case, frame = reviewed_inputs(PRIMARY)
    document = libsbml.readSBMLFromFile(str(case / "inputs" / NATIVE[1]))
    reaction = document.getModel().getReaction("v22")
    while reaction.getNumProducts():
        reaction.removeProduct(0)
    copy = tmp_path / "one_sided_may.xml"
    assert libsbml.writeSBMLToFile(document, str(copy))
    _, source, stored = load_plan(HERE.parent)

    class Spy(dict):
        def __getitem__(self, rid):
            assert rid != "v22", "Skipped before any evidence lookup"
            return super().__getitem__(rid)

    queries = gated_queries(copy, frame)
    eligible, skipped = eligible_evidence(queries, Spy(stored))
    assert len(eligible) == 21 and [row["reaction_id"] for row in skipped] == ["v22"]
    assert sum(value for key, value in skipped[0].items() if key.endswith("_calls")) == 0
    dispatch = {r["execution_id"]: r for r in source}
    for key in MODELS:
        rows = requests_for(eligible, dispatch, jsonl(HERE.parent / "local" / f"{key}_plan.jsonl.gz"), "test", key)
        assert len(rows) == 105 and all(r["reaction_id"] != "v22" for r in rows)

    candidate_keys = {q["query_enrichment"]["bm25_query"]: rid for rid, q in queries.items() if rid in eligible}
    interacted = []

    class FrozenRetriever:
        def retrieve(self, bm25, *, dense_query=None):
            rid = candidate_keys[bm25]
            assert dense_query == queries[rid]["query_enrichment"]["dense_query"]
            interacted.append(rid)
            return stored[rid]["evidence"]

    def forbidden(*args, **kwargs):
        pytest.fail("No selector transport in dry run")

    result = grounded.annotate_grounded(copy, species_recommendations_df=frame, retriever=FrozenRetriever(),
                                       transport=forbidden, dry_run=True)
    assert set(interacted) == set(eligible) and len(interacted) == 21
    assert result.metrics["coverage"]["status_counts"] == {"planned": 21, "exchange_skipped": 1}
    assert result.metrics["provider_attempts"] == 0
    skip = next(a for a in result.reaction_evidence if a["reaction_id"] == "v22")
    assert not {"evidence", "provider_payload", "retrieval_query_sha256"} & skip.keys()
    ledger = {"eligible": eligible, "skipped": ["v22"]}
    scored = [{"reaction_id": rid, "correct_outcome": False, "outcome": "operational_failure"} for rid in eligible]
    assert account(scored, ledger) == {"selector_n": 21, "selector_correct_outcomes": 0, "pipeline_n": 22,
                                      "exchange_skipped": 1, "pipeline_correct_outcomes": 1}


def test_refuses_a_plan_when_rechecked_sbml_marks_a_skip(monkeypatch):
    from preflight import gated_queries as original

    def changed(path, recommendations=None):
        queries = original(path, recommendations)
        queries["v22"] = {"reaction_id": "v22", "exchange_skipped": True}
        return queries

    monkeypatch.setattr("preflight.gated_queries", changed)
    with pytest.raises(ValueError, match="gate disagrees"):
        verified_plan(PRIMARY, "qwen")

