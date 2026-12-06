"""Synthetic software/acceptance fixtures only; no biological model generation."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from core import qualifier_workflow as module
import prompt10c_qualifiers as q
from local_qwen import validate_json
from runner import digest


def frame(n=31):
    return pd.DataFrame([{'id': f's{i}', 'display_name': f'metabolite {i}', 'annotation': f'CHEBI:{i+1}',
                         'annotation_label': f'chemical {i}', 'identity': f'id{i}', 'type': 'chemical',
                         'identity_status': 'supported', 'status': 'recommended', 'component_id': '', 'qualifier': ''}
                        for i in range(n)])


class Session:
    def __init__(self, outcomes=None, overbudget=False):
        self.outcomes = list(outcomes or [])
        self.records, self.events = [], []
        self.overbudget = overbudget
        self.tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **_: messages[1]['content'],
            encode=lambda rendered, **_: range(4097 if self.overbudget and 'Previous response was invalid:' in rendered else 40))

    def journal(self, event, **info):
        self.events.append((event, deepcopy(info)))

    def generate(self, messages, schema, limit, *, logical_stage):
        assert limit == 4096 and logical_stage == 'qualifier_assignment'
        ids = [p['properties']['row_id']['const'] for p in schema['properties']['rows']['prefixItems']]
        outcome = self.outcomes.pop(0) if self.outcomes else 'is'
        stop = outcome if outcome in {'length', 'runtime_failure', 'out_of_memory'} else 'eos'
        raw = '{"rows":[' if stop == 'length' else json.dumps(q.fixture(ids, outcome if stop == 'eos' else 'is'))
        record = {'attempt': len(self.records) + 1, 'stop': stop, 'raw': raw, 'schema_status': 'valid'}
        self.records.append(record)
        return record


def slots_for(table, session):
    slots = []
    original = module._qualifier_response_format()['json_schema']['schema']

    def capture(prompt, **options):
        groups = json.loads(prompt.split('\nRows:\n', 1)[1])
        ids = [g['row_id'] for g in groups]
        messages = q.species_messages(prompt, options['developer_prompt'], 'chemical', lambda _: '')
        exact = q.positional_schema(original, 'rows', 'row_id', ids)
        source = table.to_dict('records')
        members = {g['row_id']: [i for i, row in enumerate(source)
                   if q.group_key(module, row) == q.group_key(module, source[int(g['row_id'])])] for g in groups}
        public = {'batch': len(slots) + 1, 'input_tokens': 40, 'combined_budget': 4136,
                  'messages_sha256': digest(messages), 'rendered_sha256': q.sha256(prompt.encode()).hexdigest(),
                  'schema_sha256': digest(exact)}
        slots.append({'prompt': prompt, 'system': messages[0], 'ids': ids, 'groups': groups,
                      'members': members, 'schema': exact, 'public': public})
        return json.dumps(q.fixture(ids))

    q.production(module, table, capture, module._parse_decisions)
    return slots, original


def run(table, session, parser=None):
    slots, original = slots_for(table, session)
    target = module if parser is None else SimpleNamespace(_parse_decisions=parser, _qualifier_response_format=module._qualifier_response_format)
    dispatch = q.Dispatcher(target, session, slots, original)
    assessed = q.production(module, table, dispatch.provider, dispatch.parse)
    return q.guarded_rows(assessed, slots, dispatch), dispatch, assessed


def test_eligibility_retains_supported_identity_only():
    rows = {str(i): {'identity_status': status, 'eligible_for_qualifier': eligible,
                    'provisional_candidate': candidate} for i, (status, eligible, candidate) in enumerate([
        ('supported', True, {'id': 'a'}), ('unresolved', False, {'id': 'b'}),
        ('not_applicable', False, None), ('supported', False, {'id': 'c'})])}
    original = deepcopy(rows)
    assert list(q.eligible_rows(rows)) == ['0']
    assert rows == original


@pytest.mark.parametrize('value', ['is', 'isVersionOf', 'hasPart', 'mixed'])
def test_valid_llm_and_valid_application_adjustments(value):
    session = Session([value])
    rows, dispatch, assessed = run(frame(3), session)
    assert all(r['qualifier'] == 'is' and r['qualifier_status'] == 'available' for r in rows.values())
    for r in rows.values():
        assert r['qualifier_provenance'] == ('valid_llm_decision' if r['raw_qualifier'] == 'is' else 'valid_application_adjustment')
    assert dispatch.calls[0]['application_valid'] is True
    assert len(session.records) == 1


def test_deterministic_rules_and_genuine_default_is_preserved():
    table = frame(5)
    table.loc[0, 'display_name'] = 'activated molecule'
    table.loc[1, 'display_name'] = 'degraded molecule'
    table.loc[2, ['type', 'component_id']] = ['complex', 'component']
    table.loc[3, 'type'] = 'complex'
    table.loc[4, ['status', 'qualifier']] = ['original', 'isVersionOf']
    session = Session()
    rows, dispatch, _ = run(table, session)
    assert [rows[i]['qualifier'] for i in range(5)] == ['isVersionOf', 'is', 'hasPart', 'is', 'isVersionOf']
    assert all(r['qualifier_provenance'] == 'valid_deterministic_rule' for r in rows.values())
    assert rows[3]['qualifier_rule'] == 'default_is'
    assert not session.records and not dispatch.calls


def test_grouped_tied_accessions_keep_one_decision():
    table = frame(2)
    table.loc[1, ['id', 'identity']] = table.loc[0, ['id', 'identity']].values
    rows, dispatch, _ = run(table, Session())
    assert len(dispatch.slots) == 1 and dispatch.slots[0]['ids'] == ['0']
    assert rows[0]['qualifier_row_id'] == rows[1]['qualifier_row_id'] == '0'
    assert all(r['qualifier_status'] == 'available' for r in rows.values())


def test_exhausted_batch_unavailable_continues_other_batch_and_preserves_raw():
    table = frame()
    original = table.copy(deep=True)
    session = Session(['length', 'length', 'is'])
    rows, dispatch, assessed = run(table, session)
    assert [c['repair'] for c in dispatch.calls] == [False, True, False]
    assert all(rows[i]['qualifier_status'] == 'unavailable' and not rows[i]['qualifier'] for i in range(30))
    assert rows[30]['qualifier_status'] == 'available'
    assert all(r['identity_status'] == 'supported' for r in table.to_dict('records'))
    assert assessed.loc[0, 'qualifier'] == 'is' and assessed.loc[0, 'qualifier_rule'] == 'default_is'
    assert len(session.records) == 3 and session.records[0]['raw'] == '{"rows":['
    pd.testing.assert_frame_equal(table, original)


def test_actual_overbudget_repair_not_generated_other_batch_continues():
    session = Session(['length', 'is'], overbudget=True)
    rows, dispatch, _ = run(frame(), session)
    assert len(session.records) == 2
    assert dispatch.calls[1]['outcome'] == 'repair_context_blocked' and dispatch.calls[1]['generation_attempt'] is None
    assert rows[0]['qualifier_failure'] == 'repair_context_blocked' and rows[30]['qualifier_status'] == 'available'


def test_production_application_failure_receives_one_actual_error_repair():
    calls = []
    def parser(raw, expected):
        calls.append(raw)
        if len(calls) == 1:
            raise ValueError('synthetic application error')
        return module._parse_decisions(raw, expected)
    rows, dispatch, _ = run(frame(2), Session(['is', 'is']), parser)
    assert len(dispatch.calls) == 2 and dispatch.calls[1]['repair']
    assert dispatch.calls[0]['failure_category'] == 'application_validation'
    assert all(r['qualifier_status'] == 'available' for r in rows.values())


@pytest.mark.parametrize('failure', ['runtime_failure', 'out_of_memory'])
def test_systemic_failure_stops_without_retry(failure):
    session = Session([failure, 'is'])
    with pytest.raises(q.Stop):
        run(frame(), session)
    assert len(session.records) == 1


def test_decoder_contract_violation_is_systemic_not_partial_acceptance():
    session = Session()
    def generate(*args, **kwargs):
        record = {'attempt': 1, 'stop': 'eos', 'raw': json.dumps(q.fixture(['unexpected'])), 'schema_status': 'valid'}
        session.records.append(record)
        return record
    session.generate = generate
    with pytest.raises(q.Stop):
        run(frame(2), session)
    assert len(session.records) == 1


def test_exact_schema_and_strict_json_independent_of_production_parser():
    original = module._qualifier_response_format()['json_schema']['schema']
    exact = q.positional_schema(original, 'rows', 'row_id', ['b', 'a'])
    valid = json.dumps(q.fixture(['b', 'a']))
    assert validate_json(valid, original) and validate_json(valid, exact)
    for invalid in [json.dumps(q.fixture(['a', 'b'])), json.dumps(q.fixture(['b', 'b'])),
                    json.dumps(q.fixture(['b'])), '{"rows":[],"rows":[]}', '{"rows":NaN}', valid + valid, valid[:-1]]:
        with pytest.raises(ValueError):
            validate_json(invalid, exact)


def test_wrong_expected_application_membership_is_systemic():
    session = Session()
    slots, original = slots_for(frame(2), session)
    dispatch = q.Dispatcher(module, session, slots, original)
    options = {'model': q.MODEL, 'developer_prompt': slots[0]['system']['content'],
               'max_completion_tokens': 4096, 'response_format': module._qualifier_response_format()}
    raw = dispatch.provider(slots[0]['prompt'], **options)
    with pytest.raises(q.Stop):
        dispatch.parse(raw, {'other'})


@pytest.mark.parametrize('forbidden', ['retrieve species', 'rank species', 'identity support', 'reaction retrieval', 'reaction selection', 'Reference annotations: secret'])
def test_qualifier_only_dispatch_rejects_other_stages_and_reference_additions(forbidden):
    session = Session()
    slots, original = slots_for(frame(1), session)
    dispatch = q.Dispatcher(module, session, slots, original)
    with pytest.raises(q.Stop):
        dispatch.provider(slots[0]['prompt'] + forbidden)
    assert not session.records


def test_parent_and_output_preservation_and_upstream_statuses():
    table = frame(1)
    parent_rows = {
        's0': {'identity_status': 'supported', 'eligible_for_qualifier': True, 'provisional_candidate': table.iloc[0].to_dict()},
        's1': {'identity_status': 'unresolved', 'eligible_for_qualifier': False, 'provisional_candidate': {'annotation': 'CHEBI:2'}},
        **{f's{i}': {'identity_status': 'not_applicable', 'eligible_for_qualifier': False, 'provisional_candidate': None} for i in range(2, 101)}}
    before = deepcopy(parent_rows)
    frozen = {'normalization': {'entities': {sid: {'names': []} for sid in parent_rows}}}
    ranked = {'entities': {sid: {'retrieval_status': 'fixture', 'candidate_order': []} for sid in parent_rows}}
    session = Session(['length', 'length'])
    slots, original = slots_for(table, session)
    dispatch = q.Dispatcher(module, session, slots, original)
    assessed = q.production(module, table, dispatch.provider, dispatch.parse)
    result = q.output_rows(frozen, ranked, {'entities': parent_rows}, table, assessed, slots, dispatch)
    assert len(result) == 101 and parent_rows == before
    assert result['s0']['identity_status'] == 'supported' and result['s0']['qualifier_status'] == 'unavailable'
    assert result['s1']['qualifier_status'] == 'upstream_identity_unresolved'
    assert result['s2']['qualifier_status'] == 'no_upstream_provisional_identity'
    assert not any(r['accepted_annotation'] or r['handoff_authorized'] for r in result.values())


def test_exploratory_partial_recovery_never_accepts_or_merges_attempts():
    from prompt10c_analysis import partial_audit
    schema = module._qualifier_response_format()['json_schema']['schema']['properties']['rows']['items']
    valid = q.fixture(['one', 'two'])
    valid['rows'][1]['qualifier'] = 'invalid'
    audit = partial_audit(json.dumps(valid), ['one', 'two'], schema)
    assert audit['potentially_recoverable_rows'] == 1 and audit['independent_field_valid_rows'] == 1
    assert audit['uniquely_identifiable_expected_rows'] == 2 and not audit['primary_promotion']
    duplicate = q.fixture(['one', 'one'])
    audit = partial_audit(json.dumps(duplicate), ['one', 'two'], schema)
    assert audit['potentially_recoverable_rows'] == 0 and audit['ambiguous_or_invalid_associations'] == 2
    reordered = partial_audit(json.dumps(q.fixture(['two', 'one'])), ['one', 'two'], schema)
    assert reordered['potentially_recoverable_rows'] == 2 and not reordered['exact_order_and_cardinality']
    for raw in ('{"rows":[', '{"rows":[],"rows":[]}', '{"rows":NaN}', '[]'):
        audit = partial_audit(raw, ['one', 'two'], schema)
        assert not audit['reliably_parsed'] and audit['potentially_recoverable_rows'] == 0
