"""Aggregate-only qualifier results and reference-blind failed-response audit."""
from collections import Counter, defaultdict
import json
from statistics import mean

from audit_normalization import check, load_json
from local_qwen import validate_json
from prompt10c_qualifiers import APPROVAL, IDENTITY, MANIFEST, OUT, PARENT, RUN, verify_parents
from runner import MODEL_SHA256, digest, file_sha, validate


def fraction(n, denominator):
    return {'n': n, 'denominator': denominator, 'percent': round(100 * n / denominator, 2) if denominator else None}


def distribution(rows):
    rows = list(rows)
    available = [r for r in rows if r['qualifier_status'] == 'available']
    return {'n': len(rows), 'available': fraction(len(available), len(rows)),
            'qualifiers': {q: fraction(sum(r['qualifier'] == q for r in available), len(rows)) for q in ('is', 'isVersionOf', 'hasPart')},
            'unavailable_qualifier': fraction(sum(r['qualifier_eligible'] and r['qualifier_status'] != 'available' for r in rows), len(rows)),
            'unavailable_eligible': sum(r['qualifier_eligible'] and r['qualifier_status'] != 'available' for r in rows),
            'by_status': dict(Counter(r['qualifier_status'] for r in rows)),
            'by_provenance': dict(Counter(r['qualifier_provenance'] for r in rows)),
            'raw_valid_qualifiers': dict(Counter(r['raw_qualifier'] for r in available if r['raw_qualifier']))}


def partial_audit(raw, expected, row_schema):
    """Exploratory counts only: never return/accept/recombine recovered decisions."""
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError('Duplicate JSON key')
            out[key] = value
        return out
    result = {'expected_groups': len(expected), 'returned_rows': None, 'uniquely_identifiable_expected_rows': 0,
              'independent_field_valid_rows': 0, 'valid_qualifier_value_rows': 0,
              'ambiguous_or_invalid_associations': None, 'potentially_recoverable_rows': 0,
              'primary_promotion': False, 'combined_across_attempts': False}
    try:
        doc = json.loads(raw, object_pairs_hook=unique,
                         parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Invalid JSON constant')))
        rows = doc['rows']
        if not isinstance(rows, list):
            raise ValueError('rows is not an array')
    except (ValueError, KeyError, TypeError):
        return result | {'reliably_parsed': False, 'reason': 'Unparseable/ambiguous response-wide structure; no prefix salvage or recovery claim'}
    from jsonschema import Draft202012Validator
    validator = Draft202012Validator(row_schema)
    counts = Counter(r.get('row_id') for r in rows if isinstance(r, dict) and isinstance(r.get('row_id'), str))
    unique_expected = lambda r: isinstance(r, dict) and isinstance(r.get('row_id'), str) and r['row_id'] in expected and counts[r['row_id']] == 1
    field_valid = lambda r: isinstance(r, dict) and validator.is_valid(r)
    result.update(reliably_parsed=True, returned_rows=len(rows),
                  uniquely_identifiable_expected_rows=sum(unique_expected(r) for r in rows),
                  independent_field_valid_rows=sum(field_valid(r) for r in rows),
                  valid_qualifier_value_rows=sum(isinstance(r, dict) and r.get('qualifier') in ('is', 'isVersionOf', 'hasPart') for r in rows),
                  ambiguous_or_invalid_associations=sum(not unique_expected(r) for r in rows),
                  potentially_recoverable_rows=sum(unique_expected(r) and field_valid(r) for r in rows),
                  exact_order_and_cardinality=[r.get('row_id') if isinstance(r, dict) else None for r in rows] == list(expected),
                  top_level_fields_valid=set(doc) == {'rows'},
                  reason='Unique expected IDs with independently valid fields are exploratory candidates only; response-wide order/cardinality/structure and primary whole-batch policy still apply')
    return result


def reaction_evidence(rows):
    import libsbml
    import pandas as pd
    from core.reaction.species_evidence import species_evidence
    from prompt10b_identity import S001
    document = libsbml.readSBMLFromFile(str(S001))
    model = document.getModel()
    # In-memory audit table only. Every species is supplied, preventing SBML annotation fallback.
    # Production blank qualifiers default to is; abstain explicitly vetoes unavailable modeled qualifiers.
    table = pd.DataFrame([{'id': sid, 'annotation': (r['provisional_candidate'] or {}).get('annotation', ''),
                          'identity_status': r['identity_status'], 'qualifier': r['qualifier'],
                          'component_id': (r['provisional_candidate'] or {}).get('component_id', ''),
                          'qualifier_status': 'predicted' if r['qualifier_status'] == 'available' else 'abstain'}
                         for sid, r in rows.items()])
    evidence = species_evidence(model, table)
    eligible = {sid for sid, item in evidence.items() if item['chebi'] or item['kegg_compound']}
    supported = {sid for sid, r in rows.items() if r['eligible_for_qualifier']}
    reason = Counter()
    for sid, r in rows.items():
        if sid in eligible:
            continue
        if r['identity_status'] == 'unresolved':
            reason['upstream_identity_unresolved'] += 1
        elif not r['provisional_candidate']:
            reason['no_provisional_identity'] += 1
        elif r['qualifier_status'] != 'available':
            reason['qualifier_unavailable'] += 1
        else:
            reason.update(item['exclusion_reason'] for item in evidence[sid]['records'] if item['exclusion_reason'])
    sides, transformations, sinks = [], [], []
    for reaction in model.getListOfReactions():
        participants = {ref.getSpecies() for ref in [*reaction.getListOfReactants(), *reaction.getListOfProducts()]}
        sides.append(participants)
        # S001-only structural confirmation of the pre-existing 57/37 strata.
        sink = reaction.getNumProducts() == 0 and reaction.getNumReactants() == 1 and reaction.isSetKineticLaw() and 'kdeg' in libsbml.formulaToL3String(reaction.getKineticLaw().getMath()).lower()
        (sinks if sink else transformations).append(participants)
    check(len(sides) == 94 and len(transformations) == 57 and len(sinks) == 37, 'Reaction stratum accounting drift')
    def metrics(participants):
        return {'reactions': len(participants), 'with_evidence': sum(bool(p & eligible) for p in participants),
                'without_evidence': sum(not (p & eligible) for p in participants),
                'complete_participant_evidence': sum(bool(p) and p <= eligible for p in participants),
                'participant_incidences': sum(len(p) for p in participants),
                'eligible_participant_incidences': sum(len(p & eligible) for p in participants)}
    baseline = {'supported_species': 54, 'with_identity_evidence': 57, 'without_identity_evidence': 37,
                'complete_participant_evidence': 0, 'participant_incidences': 380,
                'supported_participant_incidences': 272, 'unresolved_incidences': 3, 'no_provisional_incidences': 105}
    check(len(supported) == 54 and sum(bool(p & supported) for p in sides) == 57 and
          sum(len(p & supported) for p in sides) == 272, 'Prompt 10B evidence baseline drift')
    return {'scope': 'Potential production whole-species chemical evidence; in-memory audit only; no queries or activated handoff',
            'species_eligible': len(eligible), 'species_excluded': len(rows) - len(eligible),
            'exclusion_reasons': dict(reason), 'supported_species_excluded_by_qualifiers': len(supported - eligible),
            'all_reactions': metrics(sides), 'biochemical_transformations': metrics(transformations), 'enzyme_degradation_sinks': metrics(sinks),
            'prompt10b_baseline': baseline,
            'qualifier_attributable_delta': {'species': len(eligible) - 54,
                'reactions_with_evidence': metrics(sides)['with_evidence'] - 57,
                'participant_incidences': metrics(sides)['eligible_participant_incidences'] - 272},
            'unavailable_audit_mapping': 'Stored unavailable status maps to production abstain for this read-only audit; identity support is preserved'}


def analyze():
    _, _, parent = verify_parents()
    manifest, approval, artifact = load_json(MANIFEST), load_json(APPROVAL), load_json(OUT)
    proof = load_json(RUN / 'freeze-proof.json')
    data = validate(artifact, 'species_qualifier_assessed_provisional', MODEL_SHA256, manifest['algorithm_sha256'])
    check(artifact['parent_sha256'] == PARENT and artifact['sha256'] == proof['canonical_seal'] and
          file_sha(OUT) == proof['serialized_sha256'] and file_sha(RUN / 'qualifier-review.csv') == proof['review_sha256'], 'Qualifier freeze lineage')
    check(approval['approved'] and approval['contract'] == manifest and digest(manifest) == data['approval_sha256'] == approval['contract_sha256'], 'Qualifier approval lineage')
    check(all(file_sha(MANIFEST.parent / p) == value for p, value in manifest['code_sha256'].items()), 'Qualifier code changed after approval')
    rows = data['entities']
    check(list(rows) == data['population'] == parent['population'] and len(rows) == 101, 'Qualifier population lineage')
    check(all(all(rows[sid][key] == value for key, value in old.items()) for sid, old in parent['entities'].items()), 'Qualifier stage changed identity parent values')
    check(not data['handoff_authorized'] and all(not r['handoff_authorized'] and not r['accepted_annotation'] for r in rows.values()), 'Unauthorized handoff/promotion')
    journal = [json.loads(s) for s in (RUN / 'journal.jsonl').read_text(encoding='utf-8').splitlines()]
    check([{k: v for k, v in e.items() if k != 'event'} for e in journal if e['event'] == 'attempt_complete'] == data['generation_attempts'], 'Qualifier raw journal mismatch')
    check(journal[-1] == {'event': 'qualifiers_frozen', **proof}, 'Qualifier final journal mismatch')
    eligible = [r for r in rows.values() if r['qualifier_eligible']]
    attempts = {a['attempt']: a for a in data['generation_attempts']}
    private = load_json(RUN / 'prompts-and-membership.private.json')
    from core import qualifier_workflow as module
    row_schema = module._qualifier_response_format()['json_schema']['schema']['properties']['rows']['items']
    failed_audits, public_attempts = [], []
    for logical in data['logical_attempts']:
        generated = attempts.get(logical['generation_attempt'], {})
        public_attempts.append({k: v for k, v in logical.items() if k != 'validation_error'} | {
            k: generated.get(k) for k in ('usage', 'seconds', 'prefill_seconds', 'decode_seconds', 'generation_seconds', 'memory_before', 'memory_after')})
        if generated and not logical['application_valid']:
            failed_audits.append({'batch': logical['batch'], 'repair': logical['repair'], 'attempt': generated['attempt'],
                                 'failure_category': logical.get('failure_category'),
                                 **partial_audit(generated['raw'], private[logical['batch'] - 1]['ids'], row_schema)})
    load = next((e for e in journal if e['event'] == 'load_complete'), {})
    for_record = lambda name: {str(value): distribution(r for r in eligible if r[name] == value)
                               for value in sorted({r[name] for r in eligible}, key=str)}
    return {'freeze': proof, 'all_species': distribution(rows.values()), 'eligible': distribution(eligible),
            'identity_unresolved': sum(r['identity_status'] == 'unresolved' for r in rows.values()),
            'no_provisional_identity': sum(r['provisional_candidate'] is None for r in rows.values()),
            'future_handoff_eligible_not_authorized': sum(r['eligible_for_future_accepted_species_handoff'] for r in rows.values()),
            'by_selection_origin': for_record('selection_origin'), 'by_identity_support_origin': for_record('identity_provenance'),
            'by_retrieval_rank': for_record('original_retrieval_rank'), 'by_entity_type': for_record('effective_type'),
            'by_qualifier_provenance': for_record('qualifier_provenance'),
            'performance': {'initial_requests': sum(not a['repair'] for a in data['logical_attempts']),
                'semantic_repair_requests': sum(a['repair'] and a['generation_attempt'] is not None for a in data['logical_attempts']),
                'blocked_repairs': sum(a.get('outcome') == 'repair_context_blocked' for a in data['logical_attempts']),
                'generated_attempts': len(attempts), 'successful_responses': sum(a['application_valid'] is True for a in data['logical_attempts']),
                'failed_generated_responses': sum(a['generation_attempt'] is not None and a['application_valid'] is not True for a in data['logical_attempts']),
                'original_schema_valid': sum(a['original_valid'] is True for a in data['logical_attempts']),
                'exact_id_schema_valid': sum(a['strengthened_valid'] is True for a in data['logical_attempts']),
                'application_valid': sum(a['application_valid'] is True for a in data['logical_attempts']),
                'input_tokens': sum(a['usage']['input_tokens'] for a in attempts.values()),
                'output_tokens': sum(a['usage']['output_tokens'] for a in attempts.values()),
                'load_seconds': load.get('seconds'), 'wall_seconds': proof['wall_seconds'],
                'total_generation_seconds': sum(a.get('generation_seconds', 0) for a in attempts.values()),
                'peak_allocated_mib': max((a['memory_after']['peak_allocated'] for a in attempts.values() if 'memory_after' in a), default=None),
                'peak_reserved_mib': max((a['memory_after']['peak_reserved'] for a in attempts.values() if 'memory_after' in a), default=None),
                'attempts': public_attempts},
            'partial_response_recovery': {'necessary': bool(failed_audits), 'audits': failed_audits,
                                        'primary_partial_acceptance': False},
            'potential_reaction_evidence': reaction_evidence(rows),
            'independent_biological_accuracy': 'unavailable; candidate-blind review remains pending',
            'boundary': {'high_effort_inference': False, 'reaction_execution': False, 'handoff_authorized': False}}


if __name__ == '__main__':
    print(json.dumps(analyze(), indent=2))
