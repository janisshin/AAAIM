"""Score immutable species predictions only after candidate-blind reference freezing."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

from audit_normalization import check, load_json
import prompt13_common as c
import prompt13_reference as ref
from prompt13_metrics import agrees, condition, failure, first_rank, ratio, qualifier_comparison
from runner import MODEL_SHA256, digest, file_sha, validate, write_new

RESULTS = c.HERE / 'species_evaluation_results.json'


def predictions(reference):
    """Reaction artifacts are integrity-checked, then discarded from scoring inputs."""
    import prompt12b as b
    import prompt9_retrieval as p9
    import prompt10a_rank as p10a
    import prompt10b_identity as p10b
    import prompt10c_qualifiers as p10c
    import prompt11_handoff as handoff
    with c.evaluation_only():
        b.a.verified()  # all earlier approvals, journals, retrieval checkpoint proofs and source lineage
        b.preservation()
        checkpoints = b.SelectionCheckpoints(b.RUN, b.contract())
        selection = load_json(b.FINAL)
        algorithm = selection['algorithm_sha256']
        selected = validate(selection, 'reaction_selection_frozen', MODEL_SHA256, algorithm)
        check(selection['sha256'] == 'd8e523782aefe4c9a8cb24dbfa4146cc925d95725797784edc15b6ad5fca2c31'
              and file_sha(b.FINAL) == 'b3e43863187be6aaab8d2fcceba6531c37f2026c17b490f404aa9245382ccf43'
              and selected['completion'] == 'complete' and len(selected['requests']) == 94
              and selected['requests'] == [checkpoints.read(i) for i in range(1, 95)], 'Protected reaction selection drift')
        paths = [p9.NORMALIZATION, p9.RETRIEVED, p9.FROZEN, p10a.FILENAME, p10b.OUT, p10c.OUT, handoff.OUT, b.a.retrieval.OUT, b.FINAL]
        artifacts = [load_json(p) for p in paths]
        data = [validate(a, a['kind'], MODEL_SHA256, algorithm) for a in artifacts]
        expected_parents = [None] + [a['sha256'] for a in artifacts[:-1]]
        check([a['parent_sha256'] for a in artifacts] == expected_parents, 'Complete automated parent chain mismatch')
        norm, _, retrieved, ranked, identity, qualified, accepted, _, _ = data
        population = reference['population']
        check(all(z['population'] == population for z in (norm, ranked, identity, qualified, accepted))
              and retrieved['normalization']['population'] == population, 'Frozen species population/order mismatch')
        expected = [(p9.SEAL, p9.FILE), (None, None), (p10a.FREEZE_SEAL, p10a.FREEZE_BYTES),
                    (p10b.PARENT, p10b.PARENT_BYTES), (p10c.PARENT, p10c.PARENT_BYTES),
                    (handoff.PARENT, handoff.PARENT_BYTES), (b.a.HANDOFF[0], b.a.HANDOFF[1]),
                    (b.a.FROZEN[0], b.a.FROZEN[1]), (selection['sha256'], file_sha(b.FINAL))]
        for p, a, (seal, serialized) in zip(paths, artifacts, expected, strict=True):
            check(seal is None or a['sha256'] == seal and file_sha(p) == serialized, 'Expected frozen seal/serialized checksum mismatch')
        lineage = [{'stage': a['kind'], 'canonical_seal': a['sha256'], 'serialized_sha256': file_sha(p),
                    'parent_sha256': a['parent_sha256'], 'model_sha256': a['model_sha256'], 'algorithm_sha256': a['algorithm_sha256']}
                   for p, a in zip(paths, artifacts, strict=True)]
        candidates = defaultdict(list)
        for row in retrieved['rows']:
            if row.get('annotation'):
                candidates[row['id']].append(row['annotation'])
        active = {r['id']: r for r in accepted['handoff_rows']}
        joined = []
        for original in reference['references']:
            row = dict(original)
            sid = row['species_id']
            n, r, i, q, h = (z['entities'][sid] for z in (norm, ranked, identity, qualified, accepted))
            identifiers = [ref.chebi(cid) for cid in candidates[sid]]
            check(identifiers == r['candidate_order'] and len(identifiers) <= 10
                  and len(identifiers) == len(set(identifiers)), 'Frozen candidate list order/identity mismatch')
            chosen = ref.chebi(r['provisional_candidate']['annotation']) if r['provisional_candidate'] else ''
            check(not chosen or chosen in identifiers, 'Provisional identifier not retrieved')
            supported = chosen if i['identity_status'] == 'supported' else ''
            qualifier_id = supported if q['qualifier_status'] == 'available' else ''
            final = ref.chebi(active[sid]['annotation']) if active[sid]['accepted_annotation'] else ''
            check(not final or final == chosen == supported == qualifier_id, 'Frozen downstream identity substitution')
            flags = []
            if row['phase1_chemical_eligible'] and n['entity_type'] != 'chemical':
                flags.append('reference_chemical_like_predicted_nonchemical_possible_contributor')
            if row['carrier_bound']:
                flags.append('carrier_bound_granularity_requires_separate_interpretation')
            if n['entity_type'] == 'unknown':
                flags.append('unknown_normalization_type')
            if row['mapped_chebi_ids'] and n['entity_type'] == 'chemical' and (not identifiers or not any(x in row['mapped_chebi_ids'] for x in identifiers)):
                flags.append('name_or_database_coverage_requires_review_not_established_cause')
            row.update(normalized_names=n['names'], predicted_type=n['entity_type'], normalization_output=n['normalization_status'] != 'failed',
                candidates=identifiers, rank_one_id=identifiers[0] if identifiers else '', provisional_id=chosen,
                selection_origin=r['origin'], identity_status=i['identity_status'], identity_provenance=i['identity_provenance'],
                supported_id=supported, qualifier_id=qualifier_id, qualifier_status=q['qualifier_status'],
                final_qualifier=active[sid]['qualifier'] if final else '', final_id=final, diagnostic_flags=flags)
            row['first_matching_rank'] = first_rank(row)
            row['recall_hits'] = {str(k): any(x in row['mapped_chebi_ids'] for x in identifiers[:k]) if row['mapped_chebi_ids'] else None for k in (1, 3, 5, 10)}
            row['final_agreement'] = agrees(row, final) if row['mapped_chebi_ids'] else None
            row['failure_attribution'] = failure(row)
            row['qualifier_comparison'], row['qualifier_label_agrees'] = qualifier_comparison(row)
            row['evaluation_limitations'] = [row['mapping_meaning']]
            if row['mapping_status'] in {'missing_reference', 'unsupported_namespace', 'unmapped_compound'}:
                row['evaluation_limitations'].append(row['mapping_status'] + '_not_confirmed_negative_or_error')
            if row['mapping_status'] == 'multiple':
                row['evaluation_limitations'].append('any_mapping_broadens_agreement_criterion')
            if row['carrier_bound']:
                row['evaluation_limitations'].append('carrier_bound_identity_not_equivalent_to_free_group_or_whole_protein')
            joined.append(row)
        counts = {'species': len(joined), 'normalized': sum(r['normalization_output'] for r in joined),
            'predicted_types': dict(Counter(r['predicted_type'] for r in joined)),
            'candidate_bearing': sum(bool(r['candidates']) for r in joined), 'candidate_records': sum(len(r['candidates']) for r in joined),
            'provisional': sum(bool(r['provisional_id']) for r in joined), 'supported': sum(bool(r['supported_id']) for r in joined),
            'qualified': sum(bool(r['qualifier_id']) for r in joined), 'activated': sum(bool(r['final_id']) for r in joined),
            'selection_origins': dict(Counter(r['selection_origin'] for r in joined)),
            'identity_provenance': dict(Counter(r['identity_provenance'] for r in joined))}
        check(counts['species'] == counts['normalized'] == 101 and counts['predicted_types'] == {'chemical': 61, 'protein': 36, 'gene': 3, 'unknown': 1}
              and counts['candidate_bearing'] == counts['provisional'] == 56 and counts['candidate_records'] == 160
              and counts['supported'] == counts['qualified'] == counts['activated'] == 54
              and counts['selection_origins']['llm_selected'] == 45 and counts['selection_origins']['single_candidate_bypass'] == 11,
              'Unexpected frozen pipeline counts')
        return joined, counts, lineage


def summarize(rows, counts):
    groups = {
        'A_unique_all': [r for r in rows if r['unique_mapping_eligible']],
        'B_any_all': [r for r in rows if r['any_mapping_eligible']],
        'A_unique_chemical': [r for r in rows if r['unique_mapping_eligible'] and r['phase1_chemical_eligible']],
        'B_any_chemical': [r for r in rows if r['any_mapping_eligible'] and r['phase1_chemical_eligible']],
        'multiple_mappings': [r for r in rows if r['mapping_status'] == 'multiple'],
        'carrier_bound_mapped': [r for r in rows if r['carrier_bound'] and r['any_mapping_eligible']]}
    check({k: len(v) for k, v in groups.items()} == {'A_unique_all': 35, 'B_any_all': 50, 'A_unique_chemical': 32,
        'B_any_chemical': 47, 'multiple_mappings': 15, 'carrier_bound_mapped': 3}, 'Scoring population drift')
    conditions = {k: condition(v) for k, v in groups.items()}
    for name, data in conditions.items():
        excluded = Counter()
        included_ids = {r['species_id'] for r in groups[name]}
        for row in rows:
            if row['species_id'] in included_ids:
                continue
            if name.endswith('_chemical') and not row['phase1_chemical_eligible']:
                reason = 'outside_established_chemical_like_population'
            elif name in {'multiple_mappings', 'carrier_bound_mapped'}:
                reason = 'outside_named_reference_stratum'
            else:
                reason = row['mapping_status']
            excluded[reason] += 1
        data['eligibility'] = {'definition': name, 'source': 'published references and established Phase 1 eligibility, not predicted type',
            'included': len(included_ids), 'excluded': len(rows)-len(included_ids), 'exclusion_reasons': dict(excluded)}
    coverage_groups = {'all_species': rows, 'published': [r for r in rows if r['published']],
        'unpublished': [r for r in rows if not r['published']], **groups,
        **{'predicted_' + t: [r for r in rows if r['predicted_type'] == t] for t in ('chemical', 'protein', 'gene', 'unknown')}}
    coverage = {k: ratio(sum(bool(r['final_id']) for r in v), len(v)) for k, v in coverage_groups.items()}
    funnel = [{'stage': label, **ratio(count, len(rows))} for label, count in
        [('input', 101), ('normalization_output', counts['normalized']), ('retrieval_candidate_bearing', counts['candidate_bearing']),
         ('provisional_selection', counts['provisional']), ('identity_supported', counts['supported']),
         ('qualifier_assessed', counts['qualified']), ('activated_annotation', counts['activated'])]]
    unresolved = [r for r in rows if r['identity_status'] == 'unresolved']
    removed_status = Counter('unevaluable' if not r['mapped_chebi_ids'] else 'mapping_agreeing' if agrees(r, r['provisional_id']) else 'mapping_disagreeing' for r in unresolved)
    qualifier_rows = [r for r in rows if r['qualifier_label_agrees'] is not None]
    return {'conditions': conditions, 'annotation_coverage': coverage, 'all_species_funnel': funnel,
        'pipeline_counts': counts, 'unresolved_identity_proxy_status': dict(removed_status),
        'removed_without_evaluable_mapping': sum(not r['mapped_chebi_ids'] for r in unresolved),
        'qualifier_comparison': {'comparable_label_agreement': ratio(sum(r['qualifier_label_agrees'] for r in qualifier_rows), len(qualifier_rows)),
            'by_status': dict(Counter(r['qualifier_comparison'] for r in rows)),
            'comparison': 'descriptive relationship-label agreement for established chemical-like whole-species references; carrier-bound states excluded',
            'biological_qualifier_correctness': None, 'crossreference_match_proves_qualifier_correctness': False},
        'non_evaluable_reference_populations': {status: {'species': sum(r['mapping_status'] == status for r in rows),
            'activated': sum(r['mapping_status'] == status and bool(r['final_id']) for r in rows)}
            for status in ('missing_reference', 'unsupported_namespace', 'unmapped_compound')},
        'metric_interpretation': 'database cross-reference agreement; not adjudicated biological precision/recall/accuracy',
        'statistical_scope': 'nested, overlapping conditions; paired comparisons; no independent pooling or significance claim'}


def evaluate():
    c.setup()
    reference = c.read_evaluation(ref.OUT, 'species_reference_mapping', ref.PROOF)
    c.preservation()
    rows, counts, lineage = predictions(reference['payload'])
    results = summarize(rows, counts)
    payload = {'population': reference['payload']['population'], 'rows': rows,
               'reference_mapping_parent_sha256': reference['sha256'], 'metrics': results,
               'prediction_lineage': lineage, 'prediction_identifiers_modified': False}
    artifact = c.evaluation_seal('species_crossreference_evaluation', payload)
    path = c.PRIVATE / 'species-evaluation-frozen.json'
    write_new(path, artifact)
    proof = {'canonical_seal': artifact['sha256'], 'serialized_sha256': file_sha(path)}
    write_new(c.PRIVATE / 'evaluation-freeze-proof.json', proof)
    c.read_evaluation(path, 'species_crossreference_evaluation', c.PRIVATE/'evaluation-freeze-proof.json')
    with (c.PRIVATE / 'species-evaluation-review.csv').open('x', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    public = results | {'reference_mapping_freeze': load_json(ref.PROOF), 'evaluation_freeze': proof,
        'prediction_lineage': lineage, 'mapping_resource_sha256': c.MAPPING_SHA,
        'code_sha256': {p: file_sha(c.HERE/p) for p in ('prompt13_common.py', 'prompt13_reference.py', 'prompt13_metrics.py', 'prompt13_evaluate.py')},
        'private_review_table_sha256': file_sha(c.PRIVATE/'species-evaluation-review.csv'),
        'protected_files_preserved': len(c.protected()), 'protected_inventory_sha256': digest(c.protected()),
        'inference_calls': 0, 'retrieval_calls': 0, 'qwen_weights_loaded': False, 'prediction_changes': False,
        'reaction_selection_used_for_species_scoring': False}
    c.preservation()
    write_new(RESULTS, public)
    print(json.dumps({'conditions': {k: {'retrieval': v['retrieval']['recall'], 'ranking': v['ranking'], 'final': v['final'],
        'paired': v['paired_with_bypasses'], 'attribution': v['failure_attribution']} for k, v in results['conditions'].items()},
        'coverage': results['annotation_coverage'], 'identity_removed': results['unresolved_identity_proxy_status'],
        'freeze': proof}, indent=2))


if __name__ == '__main__':
    evaluate()
