"""Local plans retain the frozen study input and output validation."""
import pytest

from prepare_local import CONTEXT, HERE, SETTINGS, local_classify, messages
from ledger import load_plan
from prepare import grounded, jsonl, read, require


def test_both_local_plans_bind_exact_frozen_cases_and_settings():
    frozen, source, cases = load_plan(HERE.parent)
    manifest = read(HERE / "local_plan_manifest.json")
    assert manifest["source_gpt_plan_sha256"] == frozen["plan_sha256"]
    assert manifest["candidate_sha256"] == frozen["candidate_sha256"]
    assert manifest["primary_requests_executed"] == manifest["paid_requests_executed"] == 0
    compare = {}
    for model, entry in manifest["models"].items():
        path = HERE / f"{model}_plan.jsonl.gz"
        require(path, entry["plan_sha256"])
        local = list(jsonl(path))
        assert len(local) == len({r["execution_id"] for r in local}) == 330
        assert len([r for r in local if r["repeat"] == 1]) == 110
        assert len({(r["reaction_id"], r["arm"]) for r in local}) == 110
        assert entry["generation"]["do_sample"] is False
        compare[model] = {r["execution_id"] for r in local}
        for before, after in zip(source, local):
            assert after["source_unit"] == before["execution_id"]
            assert after["candidate_sha256"] == before["candidate_sha256"]
            assert after["payload_sha256"] == before["payload_sha256"]
            assert after["prompt_tokens"] + SETTINGS[model]["max_new_tokens"] <= CONTEXT
            user = messages(before["body"])[1]["content"]
            expected = grounded.render_input("", cases[before["reaction_id"]]["evidence"])
            assert user.split("\nEVIDENCE\n", 1)[1] == expected.split("\nEVIDENCE\n", 1)[1]
    assert compare["qwen"].isdisjoint(compare["metabollm"])


@pytest.mark.parametrize(("text", "limit", "status"), [
    ('{"abstain":true,"predicted_kegg_id":null,"selected_evidence_rank":null,'
     '"supporting_evidence_ids":[],"confidence":0.6,"reasoning_summary":"Unclear","abstention_reason":"Ambiguous"}',
     False, "abstained"),
    ('{"abstain":true,"predicted_kegg_id":null,"selected_evidence_rank":null,'
     '"supporting_evidence_ids":["E01"],"confidence":0.6,"reasoning_summary":"Unclear","abstention_reason":"Ambiguous"}',
     False, "evidence_noncompliant"),
    ('example {"abstain":true}', False, "schema_invalid"),
    ('{"abstain":true}', True, "incomplete"),
])
def test_no_extraction_or_response_repair(text, limit, status):
    assert local_classify(text, [], limit)[0] == status

