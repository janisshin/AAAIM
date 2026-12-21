import pytest

from prompt15_analysis import GROUPS, availability_group, equation_key, pair, performance, species_status


@pytest.mark.parametrize(("picked", "mapped", "expected"), [
    ("CHEBI:1", ["CHEBI:1", "CHEBI:2"], "mapping_agrees"),
    ("CHEBI:3", ["CHEBI:1"], "mapping_disagrees"),
    ("", ["CHEBI:1"], "no_activated_annotation"),
    ("CHEBI:3", [], "activated_but_mapping_unevaluable"),
    ("", [], "no_activated_annotation"),
])
def test_species_proxy_classification(picked, mapped, expected):
    assert species_status({"final_id": picked, "mapped_chebi_ids": mapped}) == expected


def test_availability_does_not_treat_unevaluable_as_disagreement():
    assert availability_group(["activated_but_mapping_unevaluable", "mapping_agrees"]) == GROUPS[0]
    assert availability_group(["no_activated_annotation"]) == GROUPS[1]
    assert availability_group(["mapping_disagrees"]) == GROUPS[2]
    assert availability_group(["mapping_disagrees", "no_activated_annotation"]) == GROUPS[3]


def test_equation_group_preserves_stoichiometry_and_ignores_reversible_orientation():
    key = equation_key([{"A": "2", "B": "1"}, {"C": "1"}])
    assert equation_key([{"C": "1.0"}, {"B": "1", "A": "2"}]) == key
    assert equation_key([{"A": "1", "B": "1"}, {"C": "1"}]) != key


def test_paired_counts_and_sign():
    rows = [{"reaction_id": str(i), "correct": {"a": a, "b": b}}
            for i, (a, b) in enumerate([(True, True), (False, True), (False, True), (True, False), (False, False)])]
    result = pair(rows, "a", "b")
    assert [result[k] for k in ("both_correct", "second_only_correct", "first_only_correct", "neither_correct")] == [1, 2, 1, 1]
    assert result["second_minus_first_percentage_points"] == 20


def test_unresolved_cannot_enter_performance_denominator():
    result = performance([{"population": "unresolved", "correct": None}])
    assert result["eligible"] == result["unresolved"] == 1
    assert result["strict"] == result["llm_final"]["denominator"] == 0
    assert result["rrf_top10"]["percent"] is None
