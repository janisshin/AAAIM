"""Focused checks of the label boundary, enrichment, and evaluation contracts."""
import importlib.util
import json
from pathlib import Path

import pytest

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("may_ablation", HERE / "run_experiment.py")
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def species_row(sid="S", identity="CHEBI:1", accepted=True):
    return {"id": sid, "annotation": "CHEBI:9", "reaction_input_annotation": identity,
            "reaction_input": "yes" if accepted else "no", "review_status": "correct"}


def test_reviewed_identity_used_and_ambiguous_mapping_preserved():
    rows = experiment.enrich_species([species_row()], {"1": "accepted identity", "9": "rejected identity"}, {"CHEBI:1": ["C00002", "C00001", "C00002"]})
    assert rows[0]["canonical_name"] == "accepted identity"
    assert rows[0]["kegg_compound_ids"] == "C00001;C00002"
    assert rows[0]["mapping_status"] == "one_to_many_unresolved"


def test_withheld_identity_never_enriched():
    row = experiment.enrich_species([species_row(accepted=False)], {"1": "hidden"}, {"CHEBI:1": ["C00001"]})[0]
    assert row["accepted_reaction_input"] == row["canonical_name"] == row["kegg_compound_ids"] == ""


def test_missing_mapping_not_inferred_from_name():
    row = experiment.enrich_species([species_row()], {"1": "succinate"}, {})[0]
    assert row["canonical_name"] == "succinate"
    assert row["mapping_status"] == "missing"
    assert row["kegg_compound_ids"] == ""


def test_invalid_compound_mapping_fails_closed():
    with pytest.raises(ValueError, match="Invalid compound mapping"):
        experiment.enrich_species([species_row()], {}, {"CHEBI:1": ["R00001"]})


@pytest.mark.parametrize("sid,expected", [("EC1p1p1p42_1", "1.1.1.42"), ("EC1p6p5p3etc_2", "1.6.5.3"), ("Gn1p1p1p42", None)])
def test_original_ec_variable_parser(sid, expected):
    match = experiment.EC_RE.match(sid)
    assert (".".join(match.groups()) if match else None) == expected


def test_reference_rank_handles_alternatives_and_absent_catalog_id():
    assert experiment.reference_rank(["R00001", "R00002", "R00003"], ["R00003", "R00002"]) == 2
    assert experiment.reference_rank(["R00001"], ["R99999"]) is None


def test_frozen_queries_preserve_baseline_and_original_metadata():
    queries = [json.loads(x) for x in (HERE / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(queries) == 22 * 8
    assert len({(x["reaction_id"], x["condition"]) for x in queries}) == 176
    for row in queries:
        assert row["query"].startswith(row["original_query"])
        if row["condition"] == "Baseline":
            assert row["query"] == row["original_query"]
        if "A" not in row["condition"] or row["condition"] == "Baseline":
            assert not row["canonical_names_added"]
        if "B" not in row["condition"] or row["condition"] == "Baseline":
            assert not row["compound_ids_added"]
        if "C" not in row["condition"]:
            assert not row["ec_numbers_added"]
        assert row["truncated"] == (row["wordpiece_tokens_including_special"] > 256)
        assert not experiment.re.search(r"\bR\d{5}\b", row["query"])
        assert not any(row["baseline_compound_ids"].values())
    assert any(x["truncated"] for x in queries)


def test_ec_metadata_is_reaction_local_and_keeps_original_ec():
    queries = [json.loads(x) for x in (HERE / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    by_key = {(x["reaction_id"], x["condition"]): x for x in queries}
    assert by_key["v3", "C"]["ec_numbers_added"] == ["1.1.1.42"]
    assert by_key["v14", "C"]["ec_numbers_added"] == ["1.6.5.3"]
    assert by_key["v19", "C"]["ec_numbers_added"] == ["3.6.3.14"]
    assert by_key["v21", "C"]["ec_numbers_added"] == []
    assert by_key["v22", "C"]["ec_numbers_added"] == []
    assert "7.1.2.2" not in by_key["v19", "C"]["query"]


def test_query_builder_has_no_reaction_reference_input():
    import inspect
    assert list(inspect.signature(experiment.build_conditions).parameters) == ["baseline_rows", "model", "enrichment"]
    assert list(inspect.signature(experiment.enrich_species).parameters) == ["rows", "labels", "mapping"]
    source = inspect.getsource(experiment.main)
    assert source.index('write_jsonl(HERE / "queries.jsonl"') < source.index('references =')
    assert source.index('write_jsonl(unscored_path, ranked)') < source.index('references =')


def test_reproduced_results_and_metrics_are_consistent():
    path = HERE / "rankings.jsonl"
    if not path.exists():
        pytest.skip("Run retrieval experiment before checking result artifacts")
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 22 * 8 * 3
    for row in rows:
        assert len(row["ranked_ids"]) == len(set(row["ranked_ids"])) == 100
        if row["reference_rank"] and row["reference_rank"] <= 100:
            assert row["ranked_ids"][row["reference_rank"] - 1] in row["expected_kegg_ids"]
    metrics = experiment.compute_metrics(rows)
    assert len(metrics) == 24
    baseline = next(x for x in metrics if x["condition"] == "Baseline" and x["method"] == "rrf")
    assert baseline["recall_at_10"] == 6 / 15
    for row in metrics:
        assert row["n_reference_positive"] == 15
        assert row["recall_at_1"] <= row["recall_at_5"] <= row["recall_at_10"] <= row["recall_at_20"] <= row["recall_at_50"]
        assert row["delta_recall_at_10"] == pytest.approx((row["recovered_vs_method_baseline"] - row["lost_vs_method_baseline"]) / 15)
    checks = json.loads((HERE / "baseline_reproduction.json").read_text())
    assert checks["queries_exact"] and checks["fused_top10_all_exact"] and checks["archived_component_ranks_all_exact"]
