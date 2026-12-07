"""Pure species-level cross-reference metrics; never changes predictions/mappings."""
from collections import Counter


def ratio(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator,
            'proportion': numerator / denominator if denominator else None,
            'percent': round(100 * numerator / denominator, 4) if denominator else None}


def agrees(row, identifier):
    return bool(identifier) and identifier in row['mapped_chebi_ids']


def first_rank(row):
    return next((i for i, cid in enumerate(row['candidates'], 1) if agrees(row, cid)), None)


def qualifier_comparison(row):
    status = ('carrier_bound_granularity_unevaluable' if row['carrier_bound'] else
        'missing_published_reference' if not row['published'] else 'no_activated_annotation' if not row['final_id'] else
        'comparable_relationship_label' if row['phase1_chemical_eligible'] and row['published_qualifier'] in {'is', 'isVersionOf', 'hasPart'} else 'unevaluable_relationship_scope')
    same = row['final_qualifier'] == row['published_qualifier'] if status == 'comparable_relationship_label' else None
    return status, same


def stage(rows, field):
    outputs = [r for r in rows if r[field]]
    hits = sum(agrees(r, r[field]) for r in outputs)
    return {'population': len(rows), 'with_output': len(outputs), 'agreement': hits,
            'disagreement': len(outputs) - hits, 'missing_output': len(rows) - len(outputs),
            'agreement_among_outputs': ratio(hits, len(outputs)), 'full_population_recovery': ratio(hits, len(rows)),
            'coverage': ratio(len(outputs), len(rows))}


def retrieval(rows):
    available = [r for r in rows if r['candidates']]
    matched = [first_rank(r) for r in rows]
    hits = {str(k): sum(rank is not None and rank <= k for rank in matched) for k in (1, 3, 5, 10)}
    return {'population': len(rows), 'with_candidates': len(available), 'empty_candidates': len(rows)-len(available),
            'recall': {k: ratio(v, len(rows)) for k, v in hits.items()},
            'conditional_recall': {k: ratio(v, len(available)) for k, v in hits.items()},
            'matching_anywhere_top10': hits['10'],
            'first_matching_rank': {str(k): matched.count(k) for k in range(1, 11)},
            'no_match_top10': sum(rank is None for rank in matched)}


def paired(rows, *, llm_only=False):
    population = [r for r in rows if not llm_only or r['selection_origin'] == 'llm_selected']
    pairs = [r for r in population if r['rank_one_id'] and r['provisional_id']]
    outcome = Counter()
    for row in pairs:
        a, b = agrees(row, row['rank_one_id']), agrees(row, row['provisional_id'])
        outcome['both_agree' if a and b else 'provisional_only_agrees' if b else 'rank_one_only_agrees' if a else 'neither_agrees'] += 1
    counts = {k: outcome[k] for k in ('both_agree', 'provisional_only_agrees', 'rank_one_only_agrees', 'neither_agrees')}
    counts.update(population=len(population), paired_species=len(pairs))
    # Paired comparisons use the same species; populations are not independent.
    baseline = counts['both_agree'] + counts['rank_one_only_agrees']
    ranked = counts['both_agree'] + counts['provisional_only_agrees']
    return counts | {'rank_one_agreement': ratio(baseline, len(pairs)), 'provisional_agreement': ratio(ranked, len(pairs)),
                     'improved_cases': counts['provisional_only_agrees'], 'worsened_cases': counts['rank_one_only_agrees'],
                     'net_agreement_change': ranked - baseline,
                     'net_change_percentage_points': 100 * (ranked - baseline) / len(pairs) if pairs else None}


def failure(row):
    """Earliest observable stage under the cross-reference proxy, not biological causation."""
    if not row['mapped_chebi_ids']:
        return 'unevaluable_reference'
    if agrees(row, row['final_id']):
        return 'final_agreement'
    if not row['candidates']:
        if row['selection_origin'] == 'taxonomy_blocked':
            return 'primary_route_taxonomy_blocked'
        if row['selection_origin'] in {'unknown_classification', 'unsupported_other'}:
            return 'no_supported_retrieval_route'
        return 'retrieval_returned_no_candidates'
    if first_rank(row) is None:
        return 'mapped_identity_absent_from_top10'
    if not agrees(row, row['provisional_id']):
        return 'mapped_identity_retrieved_not_selected'
    if not row['supported_id']:
        return 'mapping_agreeing_identity_removed_by_support'
    if not row['qualifier_id'] or not row['final_id']:
        return 'qualifier_or_handoff_exclusion'
    return 'other_or_unresolved'


def condition(rows):
    provisional, supported = stage(rows, 'provisional_id'), stage(rows, 'supported_id')
    removed = [r for r in rows if r['provisional_id'] and not r['supported_id']]
    kinds = {'deterministic': [r for r in rows if r['identity_provenance'] == 'deterministic_clear_label_supported'],
             'modeled': [r for r in rows if r['identity_provenance'] in {'llm_supported', 'explicit_llm_unresolved'}]}
    attribution = Counter(failure(r) for r in rows if not agrees(r, r['final_id']))
    retrieval_data = retrieval(rows)
    funnel = [{'stage': 'normalization', 'population': len(rows), 'with_output': sum(r['normalization_output'] for r in rows),
               'agreement': None, 'disagreement': None, 'missing_output': sum(not r['normalization_output'] for r in rows),
               'semantics': 'name/type output; database identifier agreement not applicable'},
              {'stage': 'retrieval_top10', 'population': len(rows), 'with_output': retrieval_data['with_candidates'],
               'agreement': retrieval_data['matching_anywhere_top10'],
               'disagreement': retrieval_data['with_candidates']-retrieval_data['matching_anywhere_top10'],
               'missing_output': retrieval_data['empty_candidates'], 'semantics': 'species-level reference hit in list, not selected identity'}]
    for label, key in [('retrieval_rank_one', 'rank_one_id'), ('provisional_ranking', 'provisional_id'),
                       ('identity_support', 'supported_id'), ('qualifier_assessment', 'qualifier_id'), ('final_activated', 'final_id')]:
        funnel.append({'stage': label, **stage(rows, key), 'semantics': 'single identity cross-reference agreement'})
    for item in funnel:
        item['output_availability'] = ratio(item['with_output'], item['population'])
        item['agreement_over_population'] = ratio(item['agreement'], item['population']) if item['agreement'] is not None else None
    return {'population': len(rows), 'retrieval': retrieval_data, 'rank_one': stage(rows, 'rank_one_id'),
            'ranking': provisional, 'ranking_origins': {origin: stage([r for r in rows if r['selection_origin'] == origin], 'provisional_id')
                for origin in ('llm_selected', 'single_candidate_bypass')},
            'conditional_selection_when_reference_retrieved': stage([r for r in rows if first_rank(r) is not None], 'provisional_id'),
            'paired_with_bypasses': paired(rows), 'paired_llm_only': paired(rows, llm_only=True),
            'identity_support': {'before': provisional, 'after': supported,
                'unresolved': sum(r['identity_status'] == 'unresolved' for r in rows),
                'removed_agreeing': sum(agrees(r, r['provisional_id']) for r in removed),
                'removed_disagreeing': sum(not agrees(r, r['provisional_id']) for r in removed),
                'by_provenance': {k: {'population': len(v), 'before': stage(v, 'provisional_id'), 'after': stage(v, 'supported_id')} for k, v in kinds.items()}},
            'qualifiers': stage(rows, 'qualifier_id'), 'final': stage(rows, 'final_id'),
            'normalization_type_diagnostics': dict(Counter(r['predicted_type'] for r in rows)),
            'funnel': funnel, 'failure_attribution': {'denominator': len(rows) - stage(rows, 'final_id')['agreement'],
                'categories': dict(attribution), 'meaning': 'mutually exclusive observable proxy failure stage; not established biological error/causation'},
            'overlapping_flags': dict(Counter(flag for r in rows for flag in r['diagnostic_flags']))}
