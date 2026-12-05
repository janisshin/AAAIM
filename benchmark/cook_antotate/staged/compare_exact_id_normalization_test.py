"""Pairing is restricted to accepted baseline predictions."""
from compare_exact_id_normalization import agreement


def test_pairing_excludes_rejected_rows_and_preserves_distinctions():
    def row(kind, names, status="normalized", components=()):
        return {"entity_type": kind, "names": names, "normalization_status": status, "components": components}

    old = {"a": row("chemical", ["A compound", "alias"]), "b": row("unknown", ["UNK"]),
           "c": row("unknown", ["UNK"], "failed")}
    new = {"a": row("chemical", ["a  compound", "alias"]), "b": row("unknown", ["UNK"], "failed"),
           "c": row("protein", ["P"])}
    original_raw = {"a": {"entity_type": "chemical"}, "b": {"entity_type": "unknown"}}
    experiment_raw = {"a": {"entity_type": "chemical"}, "c": {"entity_type": "protein"}}
    result, pairs = agreement(old, new, original_raw, experiment_raw)
    assert [r["id"] for r in pairs] == ["a", "b"]
    assert result["both_accepted"]["n"] == result["baseline_only"] == 1
    assert result["primary_equal"]["n"] == 0
    assert result["primary_case_space_equal"]["n"] == 1
    assert result["exact_synonyms_equal"]["n"] == 0
    assert result["synonym_jaccard_mean"] == 0.3333
    assert result["component_agreement"]["percent"] is None
    assert result["formerly_failed_now_known"]["n"] == 1
