"""Post-freeze tokenizer/schema diagnostics only; never load a model or infer qualifiers."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1] / 'staged'
REPO = HERE.parents[3]
PRIMARY = HERE.parents[6]
assert Path(sys.executable).resolve() == (PRIMARY / 'aaaim/Scripts/python.exe').resolve()
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(REPO))
import prompt10b_qualifier_sizing as sizing
from local_qwen import species_messages, validate_json
from prompt10b_identity import CONFIG, IdentitySession, MODEL, OUTPUT_LIMIT, offline
from prompt10a_rank import positional_schema
from runner import digest, write_new


def main():
    captured = []

    def messages(prompt, *args, **kwargs):
        value = species_messages(prompt, *args, **kwargs)
        captured.append(value)
        return value

    with offline(), patch.object(sizing, 'species_messages', messages):
        result = sizing.sizes()
        from core import qualifier_workflow as module
        session = IdentitySession(REPO, CONFIG, lambda *args, **kwargs: None, 'species_selection')
        session.prepare()
        original = module._qualifier_response_format()['json_schema']['schema']
        cursor = 0
        probes = []
        for mode in result['modes']:
            current = captured[cursor:cursor + len(mode['production_batches'])]
            cursor += len(current)
            rows = [row for message in current for row in json.loads(message[1]['content'].split('\nRows:\n', 1)[1])]
            plan = mode['sizing_only_recommendation']
            if not plan:
                probes.append({'effort': mode['effort'], 'status': 'no fitting proposed modeled batch'})
                continue
            size = plan['logical_batch_size']
            records = []
            for index, start in enumerate(range(0, len(rows), size)):
                batch = rows[start:start + size]
                ids = [row['row_id'] for row in batch]
                schema = positional_schema(original, 'rows', 'row_id', ids)
                qualifiers = sorted(module.QUALIFIERS)
                valid = {'rows': [{'row_id': sid, 'qualifier': qualifiers[i % len(qualifiers)],
                                   'reason': 'tokenizer-only schema fixture'} for i, sid in enumerate(ids)]}

                def tokens(document):
                    return session.tokenizer.encode(json.dumps(document, ensure_ascii=False), add_special_tokens=False)

                valid_docs = [valid] + [{'rows': [row | {'qualifier': q} for row in valid['rows']]} for q in qualifiers]
                for document in valid_docs:
                    raw = json.dumps(document, ensure_ascii=False)
                    validate_json(raw, original)
                    validate_json(raw, schema)
                    assert set(module._parse_decisions(raw, set(ids))) == set(ids)
                    matcher = session.matcher(schema)
                    assert matcher.consume_tokens(tokens(document)) and matcher.is_accepting()
                invalid = [ {'rows': valid['rows'][:-1]}, {'rows': valid['rows'] + valid['rows'][:1]} ]
                for key, value in [('row_id', 'unexpected'), ('qualifier', 'invalid'), ('reason', 1), ('extra', True)]:
                    bad = deepcopy(valid)
                    bad['rows'][0][key] = value
                    invalid.append(bad)
                if len(ids) > 1:
                    invalid.append({'rows': list(reversed(valid['rows']))})
                for document in invalid:
                    matcher = session.matcher(schema)
                    assert not (matcher.consume_tokens(tokens(document)) and matcher.is_accepting())
                    try:
                        validate_json(json.dumps(document), schema)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError('Independent schema accepted invalid fixture')
                prefix = current[0][1]['content'].split('\nRows:\n', 1)[0] + '\nRows:\n'
                user = prefix + json.dumps(batch, ensure_ascii=False)
                initial_messages = [current[0][0], {'role': 'user', 'content': user}]
                rendered, _, count = session.encode(initial_messages, OUTPUT_LIMIT)
                assert count == plan['batches'][index]['input_tokens']
                repair = [current[0][0], {'role': 'user', 'content': user + '\nPrevious response was invalid: missing qualifier decisions. Return each row exactly once.'}]
                repair_rendered = session.tokenizer.apply_chat_template(repair, tokenize=False, add_generation_prompt=True)
                repair_count = len(session.tokenizer.encode(repair_rendered, add_special_tokens=False, truncation=False))
                records.append({'batch': index + 1, 'groups': len(ids), 'ordered_row_ids_sha256': digest(ids),
                    'schema_sha256': digest(schema), 'original_schema_sha256': digest(original),
                    'rendered_sha256': sha256(rendered.encode()).hexdigest(), 'input_tokens': count,
                    'valid_fixture_forms': len(valid_docs), 'rejected_fixture_forms': len(invalid),
                    'illustrative_repair_input_tokens': repair_count,
                    'illustrative_repair_headroom': 8192 - OUTPUT_LIMIT - repair_count})
            probes.append({'effort': mode['effort'], 'logical_batch_size': size,
                           'exact_id_grammar_and_independent_validation': 'pass', 'batches': records})
        assert cursor == len(captured)
    result['positional_schema_probes'] = probes
    result['scope'] = 'Tokenizer/grammar fixtures only; no generated qualifier decisions, no model load, no annotation output'
    result['repair_note'] = 'Illustrative error suffix only. Every real repair must be re-tokenized; long actual errors may overflow.'
    result['recommended_configuration_is_approved'] = False
    write_new(HERE / 'qualifier_feasibility.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
