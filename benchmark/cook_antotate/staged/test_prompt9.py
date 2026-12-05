"""Synthetic contract tests; no database search, model loading or reference access."""
import json

from prompt9_analysis import coverage
from prompt9_evaluation import build_queue


def test_coverage_separates_primary_block_from_cross_route_attempt():
    rows = [
        {"candidate_count": 2, "attempted_database": "chebi", "primary_blocked": False,
         "taxonomy_blocks": {"uniprot": "missing"}, "alternative_used": False, "status": "candidates"},
        {"candidate_count": 0, "attempted_database": "chebi", "primary_blocked": True,
         "taxonomy_blocks": {"uniprot": "missing"}, "alternative_used": False, "status": "taxonomy_blocked"},
        {"candidate_count": 0, "attempted_database": None, "primary_blocked": False,
         "taxonomy_blocks": {}, "alternative_used": False, "status": "unknown_classification"},
    ]
    result = coverage(rows)
    assert result["all_coverage"]["denominator"] == 3
    assert result["conditional_coverage"]["denominator"] == 2
    assert result["primary_route_taxonomy_blocked"] == 1
    assert result["any_route_taxonomy_blocked"] == 2
    assert result["attempted_no_candidates_all"] == 1
    assert coverage([])["conditional_coverage"]["percent"] is None


def test_reference_queue_keeps_namespaces_and_does_not_accept_unique_mapping():
    def published(sid, scope, accession, options):
        return {"s001_id": sid, "namespace": scope, "original_identifier": accession,
                "chebi_crossreference_candidates": json.dumps(options), "primary_source": "S004",
                "secondary_source": "S005", "accepted_reference_status": "published_unverified",
                "original_uri": "https://example.invalid", "qualifier": "is", "s005_agrees": "True",
                "s004_reference_name": "fixture", "review_reason": "unreviewed"}

    refs = [published("a", "kegg.compound", "C00000", ["CHEBI:1"]),
            published("b", "kegg.drug", "D00000", [])]
    eligibility = {k: {"prediction_eligibility": "eligible", "category": "chemical"} for k in ("a", "b")}
    queue = build_queue(refs, eligibility, {"CHEBI:1": ["kegg.compound:C00000"]})
    assert [r["mapping_status"] for r in queue] == ["unique_unverified", "namespace_unsupported"]
    assert not any(r["accepted_reference_denominator"] for r in queue)
    assert queue[1]["published_identifier"] == "D00000"
