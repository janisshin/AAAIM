"""Software-only local transport and exact-schema checks; no model inference."""
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import local_qwen as q
from runner import Runner, digest


@pytest.fixture(scope="module")
def session():
    from transformers import AutoTokenizer

    checkpoint, runtime = q.manifests()
    session = q.QwenSession(REPO, {
        "model": q.MODEL, "local_qwen": q.contract_options("normalization"),
    }, lambda *args, **kwargs: None, "normalization")
    with q.offline():
        session.ll, wrap = q.decoder(runtime)
        config = json.loads((session.path / "config.json").read_text())
        session.tokenizer = AutoTokenizer.from_pretrained(session.path, local_files_only=True, trust_remote_code=False)
        session.eos = runtime["inference"]["eos_token_ids"]
        session.ll_tokenizer = wrap(session.tokenizer, n_vocab=config["vocab_size"], eos_token=session.eos)
    return session


def actual_schemas():
    from core import annotation_workflow as w, identity_support, qualifier_workflow
    from core.reaction.grounded import provider_payload

    return [f["json_schema"]["schema"] for f in (
        w._normalization_response_format(), w._ranking_response_format(1),
        identity_support._response_format(), qualifier_workflow._qualifier_response_format(),
    )] + [provider_payload("target", [], model=q.MODEL)["text"]["format"]["schema"]]


def accepts(session, schema, value):
    matcher = session.matcher(schema)
    ids = session.tokenizer.encode(json.dumps(value), add_special_tokens=False)
    return matcher.consume_tokens(ids) and matcher.is_accepting()


def test_actual_schema_documents_and_mask(session):
    schemas = actual_schemas()
    docs = [
        {"entities":[{"id":"s","entity_type":"complex","names":[],
                      "components":[{"type":"protein","names":["example"]}]}],"reason":""},
        {"units":[{"id":"s","selected_ids":[]}]},
        {"units":[{"unit_id":"s","status":"unresolved","reason":"insufficient","note":"test"}]},
        {"rows":[{"row_id":"0","qualifier":"is","reason":""}]},
        {"abstain":False,"predicted_kegg_id":"R12345","selected_evidence_rank":1,
         "supporting_evidence_ids":["E01"],"confidence":0.5,"reasoning_summary":"test","abstention_reason":None},
    ]
    for schema, doc in zip(schemas, docs, strict=True):
        assert q.validate_json(json.dumps(doc), schema) == doc
        assert accepts(session, schema, doc)
        assert not accepts(session, schema, doc | {"extra": "not permitted"})
        first = next(iter(doc))
        assert not accepts(session, schema, {k:v for k,v in doc.items() if k != first})
        matcher = session.matcher(schema)
        ids = session.tokenizer.encode(json.dumps(doc), add_special_tokens=False)
        for token in ids:
            mask = matcher.compute_bitmask()
            assert mask[token // 8] >> (token % 8) & 1
            assert not any(mask[id // 8] >> (id % 8) & 1 for id in session.eos)
            assert matcher.consume_token(token)
        assert matcher.is_accepting()
        mask = matcher.compute_bitmask()
        assert all(mask[id // 8] >> (id % 8) & 1 for id in session.eos)
    assert not accepts(session, schemas[0], {"entities":[dict(docs[0]["entities"][0],entity_type="other")],"reason":""})
    assert not accepts(session, schemas[1], {"units":[{"id":"s","selected_ids":["a","b"]}]})
    assert not accepts(session, schemas[2], {"units":[dict(docs[2]["units"][0],status="other")]})
    assert not accepts(session, schemas[3], {"rows":[dict(docs[3]["rows"][0],qualifier="other")]})
    for changes in ({"selected_evidence_rank":11}, {"selected_evidence_rank":1.5},
                    {"confidence":1.1}, {"confidence":-0.1}, {"predicted_kegg_id":"X12345"},
                    {"supporting_evidence_ids":["E01"]*11}):
        assert not accepts(session, schemas[4], docs[4] | changes)
    assert accepts(session, schemas[4], docs[4] | {"abstain":True,"predicted_kegg_id":None,
        "selected_evidence_rank":None,"supporting_evidence_ids":[],"abstention_reason":"insufficient"})
    ref = {"type":"object","properties":{"n":{"$ref":"#/$defs/N"}},"required":["n"],
           "additionalProperties":False,"$defs":{"N":{"type":"integer","minimum":1,"maximum":2}}}
    assert accepts(session, ref, {"n":1})
    assert not accepts(session, ref, {"n":3})


def test_unchanged_chat_roles_and_limits(session):
    messages = q.species_messages("user", None, "auto", lambda t: "system: " + t)
    text, _, count = session.encode(messages, 4096)
    assert text == "<|im_start|>system\nsystem: auto<|im_end|>\n<|im_start|>user\nuser<|im_end|>\n<|im_start|>assistant\n"
    with pytest.raises(q.OperationalFailure, match="Full input"):
        session.encode(messages, session.serving["max_total_tokens"] - count + 1)
    with pytest.raises(ValueError, match="message pair"):
        session.encode([{"role":"developer","content":"not supported"},messages[1]], 4096)
    assert q.generation_stop([21,151645], session.eos, True) == "eos"
    assert q.generation_stop([21], session.eos, True) == "length"
    with pytest.raises(RuntimeError, match="complete schema"):
        q.generation_stop([151643], session.eos, False)


@pytest.mark.parametrize("text", ['{"x":1,"x":1}', '{"x":NaN}', '{"x":1}text', '{}', '{"x":1,"y":1}'])
def test_independent_json_validation(text):
    schema = {"type":"object","properties":{"x":{"type":"number"}},"required":["x"],"additionalProperties":False}
    with pytest.raises(ValueError):
        q.validate_json(text, schema)


def test_reaction_exact_prompt_limits_and_classification():
    from core.reaction import grounded

    evidence = [{key: None for key in grounded.VISIBLE_FIELDS} |
                {"fused_rank":i,"evidence_id":f"E{i:02}","kegg_id":f"R{i:05}"} for i in range(1,11)]
    body = grounded.provider_payload("target", evidence, model=q.MODEL, reasoning_effort="none")
    messages, schema, cap = q.reaction_request(body)
    assert messages == [{"role":"system","content":grounded.SYSTEM_INSTRUCTIONS},
                        {"role":"user","content":grounded.render_input("target", evidence)}]
    assert schema == body["text"]["format"]["schema"] and cap == 2048
    valid = {"abstain":True,"predicted_kegg_id":None,"selected_evidence_rank":None,
             "supporting_evidence_ids":[],"confidence":0.5,"reasoning_summary":"review","abstention_reason":"absent"}
    seen = []
    def generate(m, s, c, **kwargs):
        seen.append((m,s,c,kwargs))
        return {"stop":"eos","schema_status":"valid","raw":json.dumps(valid),"usage":{}}
    mock = SimpleNamespace(generate=generate)
    raw = q.QwenSession.reaction(mock, body)
    assert len(seen) == 1 and grounded.classify_response(raw, evidence, q.MODEL)[0] == "abstained"
    raw["model"] = "some-other-model"
    assert grounded.classify_response(raw, evidence, q.MODEL)[0] == "provider_error"
    for stop, status in (("length","incomplete"),("out_of_memory","provider_error"),("context_overflow","provider_error")):
        raw = q.reaction_envelope({"stop":stop,"schema_status":"not_validated","raw":None,"usage":{}})
        assert raw["local_stop"] == stop and grounded.classify_response(raw, evidence, q.MODEL)[0] == status
    raw = q.reaction_envelope({"stop":"eos","schema_status":"invalid","raw":json.dumps(valid),"usage":{}})
    assert grounded.classify_response(raw, evidence, q.MODEL)[0] == "schema_invalid"
    bad = valid | {"abstain":False,"selected_evidence_rank":1,"predicted_kegg_id":"R99999",
                   "supporting_evidence_ids":["E01"],"abstention_reason":None}
    raw = q.reaction_envelope({"stop":"eos","schema_status":"valid","raw":json.dumps(bad),"usage":{}})
    assert grounded.classify_response(raw, evidence, q.MODEL)[0] == "evidence_noncompliant"


def test_approval_scope_and_exact_config():
    runner = Runner(None,"ignored","S001","algorithms")
    config = json.loads((HERE / "normalization.qwen.json").read_text())
    contract = runner.contract("normalization", config)
    approval = {"approved":True,"user_authorization":"software test","contract_sha256":digest(contract)}
    assert runner.approval("normalization", config, None, approval) == contract
    for changes in ({"model":"other"}, {"provider_max_retries":1}, {"chunk_size":24},
                    {"local_qwen":config["local_qwen"] | {"revision":"other"}}):
        with pytest.raises(ValueError):
            runner.approval("normalization",config | changes,None,approval)
    other = {k:v for k,v in config.items() if k not in {"chunk_size","context","source_fidelity","entity_type","validation"}}
    other |= {"reasoning_effort":"none","local_qwen":q.contract_options("reaction_selection")}
    with pytest.raises(PermissionError):
        runner.approval("reaction_selection",other,{"sha256":"different frozen input"},approval)


def test_offline_denies_connection():
    with q.offline(), socket.socket() as sock:
        with pytest.raises(PermissionError, match="Network disabled"):
            sock.connect(("127.0.0.1",1))
        with pytest.raises(PermissionError, match="Network disabled"):
            sock.connect_ex(("127.0.0.1",1))


def test_species_aliases_route_locally_and_retrieval_cannot_generate():
    from production_adapter import ProductionAPI

    calls = []

    def remote(*args, **kwargs):
        raise AssertionError("Remote provider reached")

    def local(**request):
        calls.append(request)
        return {"role":"assistant","content":"{}"} if request["as_message"] else "{}"

    api = object.__new__(ProductionAPI)
    api.local_qwen = SimpleNamespace(species=local)
    api.llm = SimpleNamespace(get_system_prompt=lambda entity_type: f"system {entity_type}")
    api.w = SimpleNamespace(query_llm_message=remote, query_llm=remote, _parse_structured_ranking=lambda *a: {},
                           _fallback_identity_rows=lambda *a: None)
    api.identity = SimpleNamespace(query_llm=remote)
    api.qualifier = SimpleNamespace(query_llm=remote)
    config = json.loads((HERE / "normalization.qwen.json").read_text())
    opts = {"model":q.MODEL, "max_completion_tokens":4096, "response_format":{"type":"json_schema"}}
    with api.boundaries(config) as audit:
        assert api.w.query_llm_message("original normalizer","normalizer system",**opts)["content"] == "{}"
        assert api.w.query_llm("original selector",**opts) == "{}"
        assert api.identity.query_llm("original identity",developer_prompt="identity system",**opts) == "{}"
        assert api.qualifier.query_llm("original qualifier",developer_prompt="qualifier system",**opts) == "{}"
    assert [r["logical_stage"] for r in calls] == [
        "normalization","species_selection","identity_support","qualifier_prediction"]
    assert [r["developer_prompt"] for r in calls] == [
        "normalizer system",None,"identity system","qualifier system"]
    assert all(r["max_retries"] == 0 for r in calls)
    assert all(r["status"] == "returned" for r in audit["requests"])
    with api.boundaries(), pytest.raises(PermissionError):
        api.w.query_llm_message("forbidden",**opts)


def test_hardware_forecast_preserves_headroom():
    from qwen_hardware_probe import predicted_peak

    assert predicted_peak(8192, 4000) > predicted_peak(4096, 4000)
    assert predicted_peak(16384, 2600, (12288, 6000)) >= 6000 + 4096 * (144 / 1024 + 0.125)
