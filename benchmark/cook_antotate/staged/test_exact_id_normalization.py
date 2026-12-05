"""Software-only checks for the Prompt 8 condition."""
from copy import deepcopy
import json

import pytest

from test_local_qwen import accepts, session
from exact_id_normalization import ExactRunner, exact_schema, positional_probe
from local_qwen import validate_json
from runner import digest


def original_schema():
    from core import annotation_workflow as w
    from utils.constants import EntityType

    return w._normalization_response_format(EntityType.AUTO)["json_schema"]["schema"]


def test_positional_schema_is_a_restriction(session):
    base = original_schema()
    before = deepcopy(base)
    ids = ["ATP", "Pyr", "GSH"]
    schema = exact_schema(base, ids)
    assert base == before
    other = deepcopy(schema)
    array = other["properties"]["entities"]
    for row, sid in zip(array.pop("prefixItems"), ids, strict=True):
        assert row["properties"]["id"].pop("const") == sid
        assert row == base["properties"]["entities"]["items"]
    assert array.pop("minItems") == array.pop("maxItems") == len(ids)
    assert array.pop("items") is False
    array["items"] = base["properties"]["entities"]["items"]
    assert other == base
    positional_probe(session, schema, ids)


def test_component_and_unknown_policy_unchanged(session):
    from core import annotation_workflow as w
    from utils.constants import EntityType

    base = original_schema()
    ids = ["ATP", "Pyr"]
    strong = exact_schema(base, ids)
    doc = {"entities": [
        {"id": "ATP", "entity_type": "unknown", "names": [], "components": []},
        {"id": "Pyr", "entity_type": "protein", "names": [],
         "components": [{"type": "protein", "names": ["example"]}]}], "reason": ""}
    raw = json.dumps(doc)
    assert accepts(session, strong, doc)
    assert validate_json(raw, base) == validate_json(raw, strong) == doc
    names, types, _, _ = w._parse_structured_normalization(raw, ids, EntityType.AUTO)
    assert names["ATP"] == ["UNK"]
    assert types == {"ATP": "unknown", "Pyr": "complex"}
    doc["entities"][1]["components"][0]["names"] = []
    assert accepts(session, strong, doc)
    with pytest.raises(ValueError, match="component without names"):
        w._parse_structured_normalization(json.dumps(doc), ids, EntityType.AUTO)


@pytest.mark.parametrize("ids", [[], ["x", "x"], [""]])
def test_reject_invalid_approved_population(ids):
    with pytest.raises(ValueError):
        exact_schema(original_schema(), ids)


def test_experiment_approval_is_isolated():
    from exact_id_normalization import HERE, load_json

    config = load_json(HERE / "normalization.qwen.json")
    runner = ExactRunner(None, ".", "source", "algorithm")
    runner.manifest = {"condition": "original"}
    contract = runner.contract("normalization", config)
    approval = {"approved": True, "user_authorization": "test", "contract_sha256": digest(contract)}
    assert runner.approval("normalization", config, None, approval) == contract
    runner.manifest = {"condition": "another"}
    with pytest.raises(PermissionError, match="Approval"):
        runner.approval("normalization", config, None, approval)
    with pytest.raises(PermissionError, match="only"):
        runner.contract("species_selection", config)
