"""Software-only tests of the single approved formal selection condition."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from local_qwen import MODEL, REVISION, validate_json
from prompt11r import full_fixture
from prompt12a import ABSTAIN, answer, raw_fixture, transport
from prompt12a_persistence import request_binding
from prompt12a_support_probe import positional_support_schema
from prompt12b import CONFIG, selection_only
import prompt12b_persistence as p
from runner import MODEL_SHA256, digest, file_sha


def event(doc=None, *, raw=None, stop='eos'):
    return {'raw': raw_fixture(doc) if doc is not None else raw, 'stop': stop, 'model': MODEL, 'revision': REVISION,
            'usage': {'input_tokens': 100, 'output_tokens': 30}, 'telemetry': {'software_fixture': True}}


def fixture(tmp_path, n=1, *, formal=False):
    row = full_fixture()
    messages, original, _, _ = transport(row)
    evidence = row['selection_candidates']
    schema = positional_support_schema(original, evidence)
    requests = [request_binding(reaction_id=f'software_{i}', messages=messages, rendered='software fixture', original=original,
        candidates=evidence, input_tokens=100, candidate_schema=schema) for i in range(n)]
    contract = {'configuration': CONFIG, 'retrieval_parent_sha256': 'a' * 64, 'retrieval_serialized_sha256': 'b' * 64,
                'requests': requests, 'software_fixture': not formal}
    cp = p.SelectionCheckpoints(tmp_path / 'fixture', contract, create=True)
    return cp, original, evidence, schema


@pytest.mark.parametrize('kind,status', [('selected', 'selected'), ('abstained', 'abstained'), ('invalid', 'invalid_json'), ('runtime', 'provider_error')])
def test_full_roundtrip_survives_induced_final_failure(tmp_path, kind, status):
    cp, original, evidence, schema = fixture(tmp_path)
    data = {'selected': event(answer(evidence[0])), 'abstained': event(ABSTAIN),
            'invalid': event(raw='{'), 'runtime': event(stop='runtime_failure')}
    cp.start(1)
    saved = cp.finish(1, data[kind], original, evidence, schema)
    assert saved['record']['validation']['status'] == status
    assert cp.read_raw(1)['transport'] == data[kind]
    with pytest.raises(ValueError, match='Evaluation-only'):
        cp.aggregate(cp.path / 'induced.json', model_sha=MODEL_SHA256, algorithm_sha='c' * 64, extra={'ground_truth': True})
    restored = p.SelectionCheckpoints(cp.path, cp.contract)
    assert restored.read(1) == saved
    proof = restored.aggregate(cp.path / 'final.json', model_sha=MODEL_SHA256, algorithm_sha='c' * 64)
    assert proof['completion'] == 'complete' and proof['serialized_sha256'] == file_sha(cp.path / 'final.json')
    with pytest.raises(ValueError, match='cannot be'):
        restored.start(1)


def test_raw_survives_classification_failure_and_missing_proof(tmp_path, monkeypatch):
    cp, original, evidence, schema = fixture(tmp_path)
    cp.start(1)
    cp.save_raw(1, event(answer(evidence[0])))
    assert cp.read(1)['status'] == 'raw_pending'
    actual = p.classify
    with monkeypatch.context() as m:
        m.setattr(p, 'classify', lambda *a: (_ for _ in ()).throw(OSError('induced classification failure')))
        with pytest.raises(OSError):
            cp.recover(1, original, evidence, schema)
    saved = cp.recover(1, original, evidence, schema)
    assert saved['record']['validation']['status'] == 'selected'
    cp.paths(1)[2].unlink()
    assert cp.recover(1, original, evidence, schema)['proof'] == saved['proof']


def test_untouched_continuation_never_regenerates_interrupted_or_completed(tmp_path):
    cp, original, evidence, schema = fixture(tmp_path, n=3)
    cp.start(1); cp.finish(1, event(ABSTAIN), original, evidence, schema)
    cp.start(2)
    assert [cp.read(i)['status'] for i in (1, 2, 3)] == ['terminal', 'interrupted', 'unexecuted']
    called = []
    for i in range(1, 4):
        if cp.read(i)['status'] == 'unexecuted':
            called.append(i)
            cp.start(i); cp.finish(i, event(answer(evidence[0])), original, evidence, schema)
    assert called == [3]
    proof = cp.aggregate(cp.path / 'incomplete.json', model_sha=MODEL_SHA256, algorithm_sha='c' * 64)
    assert proof['completion'] == 'incomplete' and proof['records'] == 3
    with pytest.raises(FileExistsError):
        cp.start(2)


def test_corruption_and_parent_change_fail_closed(tmp_path):
    cp, original, evidence, schema = fixture(tmp_path)
    cp.start(1); cp.finish(1, event(ABSTAIN), original, evidence, schema)
    with pytest.raises(ValueError, match='contract mismatch'):
        p.SelectionCheckpoints(cp.path, cp.contract | {'retrieval_parent_sha256': 'wrong'})
    with cp.raw_paths(1)[0].open('ab') as f:
        f.write(b'\n')
    with pytest.raises(ValueError, match='checksum'):
        cp.read(1)


@pytest.mark.parametrize('position', range(10))
def test_selected_support_may_appear_at_every_position(position):
    row = full_fixture()
    _, original, _, _ = transport(row)
    evidence = row['selection_candidates']
    schema = positional_support_schema(original, evidence)
    doc = answer(evidence[0])
    others = [e['evidence_id'] for e in evidence[1:]]
    doc['supporting_evidence_ids'] = others[:position] + ['E01'] + others[position:]
    raw = raw_fixture(doc)
    validate_json(raw, original); validate_json(raw, schema)
    assert p.classify(event(doc), original, evidence, schema)['status'] == 'selected'


def test_independent_application_rules_and_failure_categories(tmp_path):
    _, original, evidence, schema = fixture(tmp_path)
    doc = answer(evidence[0])
    duplicate = p.classify(event(doc | {'supporting_evidence_ids': ['E01', 'E01']}), original, evidence, schema)
    assert duplicate['candidate_schema'] and duplicate['status'] == 'evidence_noncompliant'
    assert 'duplicate_support' in duplicate['evidence_diagnostics']
    foreign = p.classify(event(doc | {'predicted_kegg_id': 'R99999'}), original, evidence, schema)
    assert foreign['candidate_schema'] is False and 'candidate_membership_failure' in foreign['evidence_diagnostics']
    for stop, expected in (('length', 'incomplete'), ('context_overflow', 'context_budget_rejected'), ('runtime_failure', 'provider_error')):
        assert p.classify(event(stop=stop), original, evidence, schema)['status'] == expected
    assert p.classify(event(ABSTAIN) | {'model': 'wrong'}, original, evidence, schema)['status'] == 'provider_error'


def test_frozen_only_execution_guard_and_unchanged_scientific_prompt():
    from core.reaction import retrieval, grounded
    row = full_fixture()
    before = deepcopy(row)
    with selection_only():
        messages, original, _, _ = transport(row)
        for fn in (retrieval.load_encoder, retrieval.ReactionRetriever, grounded.execute_payload, grounded.build_queries):
            with pytest.raises(PermissionError, match='Prompt 12B forbids'):
                fn()
    assert row == before and messages[0]['content'] == grounded.SYSTEM_INSTRUCTIONS
    assert messages[1]['content'].startswith('TARGET\n') and '\nEVIDENCE\n' in messages[1]['content']
    assert 'prefixItems' not in messages[1]['content'] and 'anyOf' not in messages[1]['content']


def test_formal_fingerprint_mismatch_is_preserved_not_selected(tmp_path):
    cp, original, evidence, schema = fixture(tmp_path, formal=True)
    cp.start(1)
    saved = cp.finish(1, event(answer(evidence[0])), original, evidence, schema)
    assert not saved['record']['validation']['transport_fingerprints_valid']
    assert saved['record']['validation']['status'] == 'provider_error'
    assert saved['record']['validation']['answer'] is None
