"""Case-study checkpoint and schema tests without model inference."""
import json

import pandas as pd
import pytest

from test_local_qwen import session
from local_qwen import validate_json
from prompt10a_rank import CONFIG, RankingSession, decoder_probe, positional_schema


def test_positional_ranking_retains_original_chooser(session):
    from core import annotation_workflow as w

    original = w._ranking_response_format(1)["json_schema"]["schema"]
    ids = ["unit1", "unit2"]
    schema = positional_schema(original, "units", "id", ids)
    baseline = original["properties"]["units"]["items"]
    for sid, row in zip(ids, schema["properties"]["units"]["prefixItems"], strict=True):
        assert row == baseline | {"properties": baseline["properties"] | {"id": {"type": "string", "const": sid}}}
    decoder_probe(session, schema, ids, {"unit1": {"CHEBI:1"}, "unit2": {"CHEBI:2"}}, w)
    with pytest.raises(ValueError, match="Duplicate JSON"):
        validate_json('{"units":[],"units":[]}', schema)


def test_production_repair_and_no_downstream(monkeypatch):
    from core import annotation_workflow as w, identity_support, qualifier_workflow
    from core.reaction import species_evidence

    def forbidden(*args, **kwargs):
        pytest.fail("Downstream code called")

    monkeypatch.setattr(identity_support, "assess_species_identity_support", forbidden)
    monkeypatch.setattr(qualifier_workflow, "predict_species_qualifiers", forbidden)
    monkeypatch.setattr(species_evidence, "build_queries", forbidden)
    queries = []

    def reply(prompt, **kwargs):
        queries.append((prompt, kwargs))
        return json.dumps({"units": [{"id": "test", "selected_ids": ["CHEBI:999"] if len(queries) == 1 else []}]})

    monkeypatch.setattr(w, "query_llm", reply)
    frame = pd.DataFrame([{"id": "test", "type": "chemical", "annotation": f"CHEBI:{i}",
                           "annotation_label": f"sample {i}", "match_score": 1.0, "identity_rank": i}
                          for i in (1, 2)])
    events = []
    result = w.rank_species_annotations_with_llm("unused", frame, n_return=1, validation=True, validation_events=events)
    assert result.empty
    assert len(queries) == 2 and queries[1][0].startswith(queries[0][0])
    assert "not present in candidate pool" in queries[1][0]
    assert events[-1]["kind"] == "structured_output_valid"
    assert not CONFIG["identity_support"] and not CONFIG["qualifiers"] and not CONFIG["handoff"]


def test_transport_rejects_non_ranking_stage():
    handle = object.__new__(RankingSession)
    with pytest.raises(ValueError, match="Ranking-only"):
        handle.species(logical_stage="identity_support", as_message=False)
