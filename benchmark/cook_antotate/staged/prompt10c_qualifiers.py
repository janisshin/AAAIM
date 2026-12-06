"""Case-study-only qualifier transport/acceptance guard; production code is unchanged.

Scientific qualifier/grouping/application implementation: Luna (lunastarr),
core/qualifier_workflow.py. This adapter supplies verified local transport and
separates unsuccessful modeled responses from that implementation's default-is.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import csv
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
from time import perf_counter
from types import FunctionType

from audit_normalization import check, load_json
from local_qwen import MODEL, REVISION, Journal, QwenSession, contract_options, offline, species_messages, validate_json
from prompt10a_rank import positional_schema
from prompt10b_identity import OUT as IDENTITY, RUN as IDENTITY_RUN, protected as previous, verify_inputs
from prompt10b_analysis import analyze as identity_analysis
from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, seal, validate, write_new

RUN = HERE / '_runs/prompt10c-qualifiers'
OUT = RUN / 'qualifier-assessed-species.json'
APPROVAL = HERE / '_approvals/species-qualifiers.prompt10c.json'
MANIFEST = HERE / 'prompt10c_qualifier_config.json'
PARENT = 'e2125a5ce1c94a407956d79000ce8a9adcdb2c054b58ada601f9d8e8cb6e1fce'
PARENT_BYTES = 'c7a2883bdcad3cf1c21e5c1ea2fb19dbc2ad35aaa83069f9c77090cec3dd9915'
EXPECTED = [2699, 2173]
OUTPUT_LIMIT = 4096
CONFIG = {'model': MODEL, 'local_qwen': contract_options('species_selection'), 'effort': 'low',
          'logical_batch_size': 30, 'max_completion_tokens': OUTPUT_LIMIT, 'max_initial_requests': 2,
          'max_logical_requests': 4, 'semantic_repairs_per_batch': 1,
          'provider_max_retries': 0, 'sdk_max_retries': 0,
          'acceptance': 'whole_batch_original_and_exact_schema_and_production_parser',
          'unavailable_policy': 'retain_supported_identity_no_qualifier_no_promotion',
          'partial_response_promotion': False, 'handoff_authorized': False}


class Stop(BaseException):
    """Systemic/integrity failure: bypass production's recoverable exception loop."""


class Recoverable(ValueError):
    """Validity failure eligible for the unchanged one-repair application loop."""


def protected():
    roots = (HERE / '_runs', HERE / '_approvals')
    result = previous()
    for root in roots:
        for path in root.rglob('*'):
            if path.is_file() and not path.is_relative_to(RUN) and path != APPROVAL:
                result[str(path)] = file_sha(path)
    for name in ('prompt10b_identity_config.json', 'qwen_checkpoint.json', 'qwen_runtime.json', 'algorithm_manifest.json'):
        result[str(HERE / name)] = file_sha(HERE / name)
    return result


def verify_parents():
    import libsbml
    import libsbml._libsbml as native
    check(metadata.version('python-libsbml') == libsbml.getLibSBMLDottedVersion() == '5.21.1', 'libSBML version drift')
    check(file_sha(Path(native.__file__)) == '15f32998ec7285320b06d031be7586f969a78a22b2d5ede1161401e3837dd62a', 'libSBML binary drift')
    manifest = load_json(HERE / 'algorithm_manifest.json')
    check(all(file_sha(REPO / p) == value for p, value in manifest['files'].items()), 'Approved algorithm fingerprint drift')
    runtime = load_json(HERE / 'qwen_runtime.json')
    check(all(metadata.version(p) == v for p, v in runtime['packages'].items()), 'Runtime dependency drift')
    for line in (HERE / 'requirements-species-current.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            name, wanted = line.split('==')
            check(metadata.version(name) == wanted, 'Species dependency drift')
    frozen, ranked, _ = verify_inputs()
    identity_analysis()  # Full approval, journal, review-table and freeze lineage; no inference/reference answers.
    check(file_sha(IDENTITY) == PARENT_BYTES and load_json(IDENTITY)['sha256'] == PARENT, 'Identity parent drift')
    artifact = load_json(IDENTITY)
    parent = validate(artifact, 'species_identity_supported_provisional', MODEL_SHA256, manifest_hash := artifact['algorithm_sha256'])
    check(manifest_hash == load_json(HERE / 'prompt10b_identity_config.json')['algorithm_sha256'], 'Identity algorithm lineage')
    rows = parent['entities']
    check(len(rows) == len(parent['population']) == 101 and
          Counter(r['identity_provenance'] for r in rows.values()) == {
              'llm_supported': 44, 'deterministic_clear_label_supported': 10,
              'explicit_llm_unresolved': 2, 'no_provisional_identity': 45}, 'Identity population drift')
    selected = eligible_rows(rows)
    check(Counter(r['selection_origin'] for r in selected.values()) == {'llm_selected': 43, 'single_candidate_bypass': 11}, 'Eligible origin drift')
    check(len([r for r in frozen['rows'] if r.get('annotation')]) == 160, 'Frozen candidate drift')
    from prompt10b_identity import S001
    doc = libsbml.readSBMLFromFile(str(S001))
    check(doc.getModel() is not None and doc.getModel().getNumSpecies() == 101 and
          doc.getModel().getNumReactions() == 94 and not any(doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
          for i in range(doc.getNumErrors())), 'S001 parse/structure drift')
    return frozen, ranked, parent


def eligible_rows(rows):
    return {sid: r for sid, r in rows.items() if r['identity_status'] == 'supported'
            and r['eligible_for_qualifier'] and r['provisional_candidate'] is not None}


def frame_for(rows):
    import pandas as pd
    return pd.DataFrame([r['provisional_candidate'] | {'identity_status': r['identity_status']}
                         for r in eligible_rows(rows).values()])


def production(module, frame, provider, parser):
    # Identical production function bytecode/defaults/globals except its two transport hooks.
    fn = module.predict_species_qualifiers
    copy = FunctionType(fn.__code__, dict(fn.__globals__, query_llm=provider, _parse_decisions=parser), fn.__name__, fn.__defaults__, fn.__closure__)
    copy.__kwdefaults__ = fn.__kwdefaults__
    from prompt10b_identity import S001
    return copy(frame, model_file=str(S001), llm_model=MODEL, effort='low', max_completion_tokens=OUTPUT_LIMIT)


def group_key(module, row):
    text = module._text
    annotation = text(row.get('annotation', ''))
    return (text(row.get('id', '')), text(row.get('component_id', '')),
            (text(row.get('identity', '')) or annotation).upper(), annotation.split(':', 1)[0].upper())


def fixture(ids, qualifier='is'):
    vocabulary = ['is', 'isVersionOf', 'hasPart']
    return {'rows': [{'row_id': sid, 'qualifier': vocabulary[i % 3] if qualifier == 'mixed' else qualifier,
                      'reason': 'schema fixture'} for i, sid in enumerate(ids)]}


def probe(session, module, original, exact, ids):
    def tokens(document):
        return session.tokenizer.encode(json.dumps(document), add_special_tokens=False)
    for value in ('is', 'isVersionOf', 'hasPart', 'mixed'):
        document = fixture(ids, value)
        raw = json.dumps(document)
        validate_json(raw, original)
        validate_json(raw, exact)
        check(list(module._parse_decisions(raw, set(ids))) == ids, 'Qualifier parser membership drift')
        matcher = session.matcher(exact)
        for token in tokens(document):
            mask = matcher.compute_bitmask()
            check(not any(mask[t // 8] >> (t % 8) & 1 for t in session.eos), 'Premature qualifier EOS')
            check(mask[token // 8] >> (token % 8) & 1 and matcher.consume_token(token), 'Valid qualifier token rejected')
        check(matcher.is_accepting(), 'Qualifier completion rejected')
        mask = matcher.compute_bitmask()
        check(all(mask[t // 8] >> (t % 8) & 1 for t in session.eos), 'Qualifier EOS rejected')
    good = fixture(ids)
    invalid = [{'rows': good['rows'][:-1]}, {'rows': good['rows'] + good['rows'][:1]}]
    for key, value in [('row_id', 'unexpected'), ('qualifier', 'invalid'), ('reason', 1), ('extra', True)]:
        bad = deepcopy(good)
        bad['rows'][0][key] = value
        invalid.append(bad)
    bad = deepcopy(good)
    del bad['rows'][0]['reason']
    invalid.append(bad)
    if len(ids) > 1:
        invalid += [{'rows': list(reversed(good['rows']))}, {'rows': [good['rows'][0], good['rows'][0], *good['rows'][2:]]}]
    for document in invalid:
        matcher = session.matcher(exact)
        check(not (matcher.consume_tokens(tokens(document)) and matcher.is_accepting()), 'Invalid qualifier grammar accepted')
        try:
            validate_json(json.dumps(document), exact)
        except ValueError:
            pass
        else:
            raise Stop('Independent qualifier validator accepted invalid fixture')
    raw = json.dumps(good)
    for malformed in ('{"rows":[],"rows":[]}', '{"rows":NaN}', raw + raw, raw[:-1]):
        matcher = session.matcher(exact)
        bad_tokens = session.tokenizer.encode(malformed, add_special_tokens=False)
        check(not (matcher.consume_tokens(bad_tokens) and matcher.is_accepting()), 'Malformed qualifier grammar accepted')
        try:
            validate_json(malformed, exact)
        except ValueError:
            pass
        else:
            raise Stop('Malformed qualifier JSON accepted')


def collect(module, frame, session):
    slots = []
    original = module._qualifier_response_format()['json_schema']['schema']
    source = frame.reset_index(drop=True).to_dict('records')

    def capture(prompt, **options):
        try:
            groups = json.loads(prompt.split('\nRows:\n', 1)[1])
            ids = [r['row_id'] for r in groups]
            check(options['model'] == MODEL and options['max_completion_tokens'] == OUTPUT_LIMIT and
                  options['response_format'] == module._qualifier_response_format(), 'Qualifier wire configuration drift')
            members = {}
            for group in groups:
                index = int(group['row_id'])
                check(source[index]['id'] == group['species_id'], 'Qualifier species association drift')
                key = group_key(module, source[index])
                indexes = [i for i, row in enumerate(source) if group_key(module, row) == key]
                check([source[i]['annotation'] for i in indexes] == [r['id'] for r in group['selected_identifiers']], 'Selected identifiers drift')
                members[group['row_id']] = indexes
            messages = species_messages(prompt, options['developer_prompt'], 'chemical', lambda _: '')
            rendered, _, count = session.encode(messages, OUTPUT_LIMIT)
            exact = positional_schema(original, 'rows', 'row_id', ids)
            probe(session, module, original, exact, ids)
            public = {'batch': len(slots) + 1, 'groups': len(ids), 'ordered_groups_sha256': digest(groups),
                      'ordered_row_ids_sha256': digest(ids), 'scientific_prompt_sha256': sha256(prompt.encode()).hexdigest(),
                      'messages_sha256': digest(messages), 'rendered_sha256': sha256(rendered.encode()).hexdigest(),
                      'original_schema_sha256': digest(original), 'schema_sha256': digest(exact),
                      'input_tokens': count, 'max_output_tokens': OUTPUT_LIMIT, 'combined_budget': count + OUTPUT_LIMIT,
                      'headroom': 8192 - count - OUTPUT_LIMIT}
            slots.append({'prompt': prompt, 'system': messages[0], 'ids': ids, 'groups': groups,
                          'members': members, 'schema': exact, 'public': public})
            return json.dumps(fixture(ids))
        except Exception as exc:
            raise Stop(f'Fresh qualifier preflight failed: {exc}') from exc

    sized = production(module, frame, capture, module._parse_decisions)
    covered = [i for slot in slots for members in slot['members'].values() for i in members]
    check([len(s['ids']) for s in slots] == [30, 24] and covered == list(range(54)), 'Qualifier population/group order drift')
    check([s['public']['input_tokens'] for s in slots] == EXPECTED, 'Fresh qualifier token-count drift')
    historical = load_json(HERE.parent / 'environment_recovery/resume_r3/qualifier_feasibility.json')['modes'][0]['production_batches']
    check(all(slot['public']['rendered_sha256'] == old['rendered_sha256'] and
              slot['public']['messages_sha256'] == old['messages_sha256'] for slot, old in zip(slots, historical, strict=True)), 'Fresh scientific qualifier prompt drift')
    check(len(sized) == 54 and set(sized.qualifier_rule) == {'llm'}, 'Unexpected deterministic qualifier population')
    return slots, original


class Dispatcher:
    def __init__(self, module, session, slots, original):
        self.module, self.session, self.slots, self.original = module, session, slots, original
        self.calls, self.accepted, self.current, self.last_error = [], {}, None, ''

    def provider(self, prompt, **options):
        matches = []
        for slot in self.slots:
            if prompt == slot['prompt']:
                matches.append((slot, False))
            if self.last_error and prompt == slot['prompt'] + f'\nPrevious response was invalid: {self.last_error}. Return each row exactly once.':
                matches.append((slot, True))
        if len(matches) != 1 or len(self.calls) >= 4:
            raise Stop('Unapproved qualifier prompt or logical attempt budget')
        slot, repair = matches[0]
        batch = slot['public']['batch']
        if repair:
            if not self.calls or self.calls[-1]['batch'] != batch or self.calls[-1]['repair'] or batch in self.accepted:
                raise Stop('Unapproved qualifier repair order')
        elif batch != 1 + sum(not c['repair'] for c in self.calls):
            raise Stop('Unapproved qualifier initial request order')
        messages = species_messages(prompt, options.get('developer_prompt'), 'chemical', lambda _: '')
        if (options.get('model') != MODEL or options.get('max_completion_tokens') != OUTPUT_LIMIT or
                options.get('response_format') != self.module._qualifier_response_format() or messages[0] != slot['system']):
            raise Stop('Qualifier role/schema/model configuration mismatch')
        rendered = self.session.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        count = len(self.session.tokenizer.encode(rendered, add_special_tokens=False, truncation=False))
        record = {'batch': batch, 'groups': len(slot['ids']), 'repair': repair, 'input_tokens': count,
                  'combined_budget': count + OUTPUT_LIMIT, 'headroom': 8192 - count - OUTPUT_LIMIT,
                  'messages_sha256': digest(messages), 'rendered_sha256': sha256(rendered.encode()).hexdigest(),
                  'schema_sha256': digest(slot['schema']), 'generation_attempt': None,
                  'original_valid': None, 'strengthened_valid': None, 'application_valid': None}
        if not repair and any(record[k] != slot['public'][k] for k in ('input_tokens', 'combined_budget', 'messages_sha256', 'rendered_sha256', 'schema_sha256')):
            raise Stop('Actual qualifier initial request differs from approval')
        self.calls.append(record)
        self.current = (record, slot)
        if record['headroom'] < 0:
            record['outcome'] = 'repair_context_blocked' if repair else 'initial_context_blocked'
            self.session.journal('qualifier_transport', **record)
            if not repair:
                raise Stop('Initial qualifier context overflow')
            self.fail('repair_context_blocked', 'Qualifier repair exceeds the approved context')
        try:
            response = self.session.generate(messages, slot['schema'], OUTPUT_LIMIT, logical_stage='qualifier_assignment')
        except Exception as exc:
            raise Stop(f'Systemic qualifier transport failure: {exc}') from exc
        record.update(generation_attempt=response['attempt'], outcome=response['stop'])
        if response['stop'] == 'length':
            self.fail('incomplete_response', 'Incomplete qualifier response')
        if response['stop'] != 'eos':
            self.session.journal('qualifier_transport', **record)
            raise Stop(f'Untrustworthy qualifier runtime: {response["stop"]}')
        try:
            validate_json(response['raw'], self.original)
            record['original_valid'] = True
            validate_json(response['raw'], slot['schema'])
            record['strengthened_valid'] = True
        except ValueError as exc:
            # A complete result that violates the enforced grammar makes later generation untrustworthy.
            record['failure_category'] = 'systemic_decoder_validation_mismatch'
            self.session.journal('qualifier_transport', **record)
            raise Stop(f'Completed qualifier result violates enforced schema: {exc}') from exc
        if response.get('schema_status') != 'valid':
            raise Stop('Backend and independent qualifier schema results disagree')
        self.session.journal('qualifier_transport', **record)
        return response['raw']

    def fail(self, category, message):
        record, _ = self.current
        record['failure_category'], record['validation_error'] = category, message
        self.last_error = message
        self.session.journal('qualifier_unavailable_attempt', **record)
        raise Recoverable(message)

    def parse(self, raw, expected):
        record, slot = self.current
        if expected != set(slot['ids']):
            raise Stop('Qualifier application expected-membership mismatch')
        try:
            parsed = self.module._parse_decisions(raw, expected)
        except (ValueError, KeyError, TypeError) as exc:
            record['application_valid'] = False
            self.fail('application_validation', str(exc))
        record['application_valid'] = True
        self.accepted[record['batch']] = parsed
        self.session.journal('qualifier_application', batch=record['batch'], repair=record['repair'], valid=True)
        return parsed


def guarded_rows(assessed, slots, dispatch):
    """Distinguish genuine default-is adjustments/rules from failed modeled fallbacks."""
    output = assessed.to_dict('records')
    mapped = {}
    for slot in slots:
        batch = slot['public']['batch']
        for row_id, indexes in slot['members'].items():
            parsed = dispatch.accepted.get(batch, {}).get(row_id)
            calls = [c for c in dispatch.calls if c['batch'] == batch]
            for index in indexes:
                check(index not in mapped, 'Ambiguous qualifier group membership')
                row = output[index]
                if parsed is not None:
                    check(row['qualifier_status'] == 'predicted', 'Production application did not apply valid modeled decision')
                    provenance = 'valid_application_adjustment' if row['qualifier'] != parsed['qualifier'] else 'valid_llm_decision'
                    mapped[index] = {'qualifier': row['qualifier'], 'raw_qualifier': parsed['qualifier'],
                        'qualifier_rule': row['qualifier_rule'], 'qualifier_reason': row['qualifier_reason'],
                        'raw_qualifier_reason': parsed['reason'], 'qualifier_status': 'available',
                        'qualifier_provenance': provenance, 'qualifier_validation': 'both_schemas_and_production_parser_valid',
                        'qualifier_failure': None, 'qualifier_batch': batch, 'qualifier_row_id': row_id}
                else:
                    check(calls and row['qualifier_rule'] == 'default_is' and row['qualifier'] == 'is', 'Unexpected unavailable production fallback')
                    mapped[index] = {'qualifier': '', 'raw_qualifier': '', 'qualifier_rule': 'unavailable_modeled_response',
                        'qualifier_reason': calls[-1].get('validation_error', ''), 'raw_qualifier_reason': '',
                        'qualifier_status': 'unavailable', 'qualifier_provenance': 'unavailable_after_failed_request',
                        'qualifier_validation': 'not_accepted', 'qualifier_failure': calls[-1].get('failure_category', 'validation_failure'),
                        'qualifier_batch': batch, 'qualifier_row_id': row_id}
    for index, row in enumerate(output):
        if index in mapped:
            continue
        available = row.get('qualifier_status') in {'retained', 'predicted'} and row.get('qualifier') in {'is', 'isVersionOf', 'hasPart'}
        mapped[index] = {'qualifier': row.get('qualifier', '') if available else '', 'raw_qualifier': '',
                        'qualifier_rule': row.get('qualifier_rule', ''), 'qualifier_reason': row.get('qualifier_reason', ''),
                        'raw_qualifier_reason': '', 'qualifier_status': 'available' if available else 'unavailable',
                        'qualifier_provenance': 'valid_deterministic_rule' if available else 'not_applicable',
                        'qualifier_validation': 'production_deterministic_rule' if available else 'not_applicable',
                        'qualifier_failure': None, 'qualifier_batch': None, 'qualifier_row_id': None}
    return mapped


def output_rows(frozen, ranked, parent, frame, assessed, slots, dispatch):
    assessed_rows = guarded_rows(assessed, slots, dispatch)
    by_species = {str(row['id']): assessed_rows[i] for i, row in enumerate(frame.to_dict('records'))}
    result = {}
    for sid, old in parent['entities'].items():
        qualifier = by_species.get(sid)
        if qualifier is None:
            status = 'upstream_identity_unresolved' if old['identity_status'] == 'unresolved' else 'no_upstream_provisional_identity'
            qualifier = {'qualifier': '', 'raw_qualifier': '', 'qualifier_rule': status, 'qualifier_reason': '',
                         'raw_qualifier_reason': '', 'qualifier_status': status, 'qualifier_provenance': status,
                         'qualifier_validation': 'not_applicable', 'qualifier_failure': None,
                         'qualifier_batch': None, 'qualifier_row_id': None}
        result[sid] = deepcopy(old) | {'normalization': deepcopy(frozen['normalization']['entities'][sid]),
            'retrieval_status': ranked['entities'][sid]['retrieval_status'],
            'frozen_candidate_order': deepcopy(ranked['entities'][sid]['candidate_order']),
            'qualifier_eligible': sid in by_species, **qualifier,
            'eligible_for_future_accepted_species_handoff': qualifier['qualifier_status'] == 'available' and old['identity_status'] == 'supported',
            'accepted_annotation': False, 'handoff_authorized': False}
    check(len(result) == 101, 'Qualifier output population drift')
    return result


def execute(call):
    check(Path(sys.executable).resolve() == (REPO.parents[2] / 'aaaim/Scripts/python.exe').resolve(), 'Use the primary aaaim interpreter')
    sys.path.insert(0, str(REPO))
    before = protected()
    started, journal = perf_counter(), None
    try:
        with offline():
            frozen, ranked, parent = verify_parents()
            from core import qualifier_workflow as module
            frame = frame_for(parent['entities'])
            check(list(frame.id) == list(eligible_rows(parent['entities'])), 'Ordered eligible species/selected-candidate association drift')
            events = []
            session = QwenSession(REPO, CONFIG, lambda event, **info: events.append((event, info)), 'species_selection')
            session.prepare()
            slots, original = collect(module, frame, session)
            manifest = {'run_id': RUN.name, 'config': CONFIG, 'model_sha256': MODEL_SHA256,
                        'identity_parent_seal': PARENT, 'identity_parent_serialized_sha256': PARENT_BYTES,
                        'prior_parent_fingerprints': {k: v for k, v in load_json(HERE / 'prompt10b_identity_config.json').items()
                            if k in ('primary_normalization_seal', 'frozen_retrieval_seal', 'ranking_seal',
                                     'primary_normalization_serialized_sha256', 'frozen_retrieval_serialized_sha256', 'ranking_serialized_sha256')},
                        'algorithm_sha256': load_json(IDENTITY)['algorithm_sha256'],
                        'eligible_population_sha256': digest(list(eligible_rows(parent['entities']))),
                        'protected_before_sha256': digest(before), 'protected_before_count': len(before),
                        'all_species': 101, 'supported_eligible': 54, 'unresolved': 2, 'no_provisional': 45,
                        'deterministic_qualifiers': 0, 'modeled_groups': 54,
                        'batches': [s['public'] for s in slots],
                        'code_sha256': {p: file_sha(HERE / p) for p in ('prompt10c_qualifiers.py', 'prompt10c_analysis.py', 'test_prompt10c.py',
                            'local_qwen.py', 'prompt10b_identity.py', 'prompt10b_analysis.py', 'prompt10a_rank.py', 'runner.py')},
                        'production_qualifier_sha256': file_sha(REPO / 'core/qualifier_workflow.py'),
                        'boundary': {'high_effort': False, 'partial_acceptance': False, 'handoff': False, 'reaction_execution': False}}
            if not call:
                print(json.dumps(manifest, indent=2))
                return
            check(load_json(MANIFEST) == manifest, 'Qualifier approval manifest drift')
            check(not RUN.exists() and not APPROVAL.exists(), 'Refusing to overwrite Prompt 10C run')
            journal = Journal(RUN / 'journal.jsonl')
            session.journal = journal
            for event, info in events:
                journal(event, **info)
            write_new(APPROVAL, {'approved': True, 'contract': manifest, 'contract_sha256': digest(manifest),
                                 'user_authorization': 'Prompt 10C: low-effort 30+24 qualifiers only, explicit unavailable guard'})
            write_new(RUN / 'prompts-and-membership.private.json', [
                {k: s[k] for k in ('prompt', 'system', 'ids', 'groups', 'members', 'schema')} for s in slots])
            journal('qualifier_approved', contract_sha256=digest(manifest))
            dispatch = Dispatcher(module, session, slots, original)
            assessed = production(module, frame, dispatch.provider, dispatch.parse)
            check(sum(not c['repair'] for c in dispatch.calls) == 2 and len(dispatch.calls) <= 4, 'Qualifier attempt accounting')
            rows = output_rows(frozen, ranked, parent, frame, assessed, slots, dispatch)
            payload = {'population': parent['population'], 'entities': rows, 'approval_sha256': digest(manifest),
                       'logical_attempts': dispatch.calls, 'generation_attempts': session.attempts,
                       'completed_assessment_not_handoff': True, 'handoff_authorized': False}
            artifact = seal('species_qualifier_assessed_provisional', MODEL_SHA256, payload,
                            parent_sha256=PARENT, algorithm_sha256=manifest['algorithm_sha256'])
            write_new(OUT, artifact)
            review = RUN / 'qualifier-review.csv'
            with review.open('x', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['id', *next(iter(rows.values()))])
                writer.writeheader()
                for sid, row in rows.items():
                    writer.writerow({'id': sid, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()}})
            check(validate(load_json(OUT), artifact['kind'], MODEL_SHA256, manifest['algorithm_sha256']) == payload, 'Qualifier freeze integrity')
            proof = {'canonical_seal': artifact['sha256'], 'serialized_sha256': file_sha(OUT), 'review_sha256': file_sha(review),
                     'wall_seconds': round(perf_counter() - started, 3), 'protected_before_sha256': digest(before),
                     'prior_artifacts_preserved': len(before)}
            journal('qualifiers_frozen', **proof)
            write_new(RUN / 'freeze-proof.json', proof)
            print(json.dumps(proof))
    except Stop as exc:
        if journal:
            journal('qualifiers_stopped', reason=str(exc))
        raise SystemExit(str(exc)) from exc
    finally:
        check(protected() == before, 'Prior frozen/approval/journal/evaluation artifact changed')


if __name__ == '__main__':
    check(sys.argv[1:] in (['--preflight'], ['--execute']), 'Explicit --preflight or --execute required')
    execute(sys.argv[1:] == ['--execute'])
