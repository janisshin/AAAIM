"""Independently check counts and reproduce the evaluation without prediction execution."""
import csv
import json
import sys
import xml.etree.ElementTree as ET

from audit_normalization import check, load_json
import prompt13_common as c
import prompt13_reference as ref
from prompt13_evaluate import RESULTS, predictions, summarize
from runner import digest, file_sha, write_new


def verify():
    c.setup()
    c.preservation()
    reference = c.read_evaluation(ref.OUT, 'species_reference_mapping', ref.PROOF)
    artifact = c.read_evaluation(c.PRIVATE/'species-evaluation-frozen.json', 'species_crossreference_evaluation', c.PRIVATE/'evaluation-freeze-proof.json')
    with c.evaluation_only():
        from core.database_search import load_chebi2kegg_dict
        check(file_sha(c.MAPPING) == c.MAPPING_SHA, 'Mapping resource changed')
        inverse, _ = ref.inverse_mapping(load_chebi2kegg_dict())
        for row in reference['payload']['references']:
            expected = inverse.get(row['published_identifier'], []) if row['published_namespace'] == 'kegg.compound' else []
            check(row['mapped_chebi_ids'] == expected, 'Locked reference mapping differs from resource')
        rows, counts, lineage = predictions(reference['payload'])
    result = load_json(RESULTS)
    recomputed = summarize(rows, counts)
    check(recomputed == artifact['payload']['metrics'] and all(result[k] == v for k, v in recomputed.items()), 'Aggregate reproduction mismatch')
    check(rows == artifact['payload']['rows'] and lineage == result['prediction_lineage']
          and artifact['payload']['reference_mapping_parent_sha256'] == reference['sha256'], 'Evaluation join/lineage mismatch')
    check(all(file_sha(c.HERE/n) == sha for n, sha in result['code_sha256'].items()), 'Bound evaluation code changed')
    check(counts['selection_origins'] == {'llm_selected': 45, 'single_candidate_bypass': 11,
          'taxonomy_blocked': 39, 'attempted_no_candidates': 5, 'unknown_classification': 1}, 'Expected origin counts')
    # Independently count the primary metrics rather than trusting summaries.
    for name in ('A_unique_all', 'B_any_all', 'A_unique_chemical', 'B_any_chemical'):
        group = [r for r in rows if (r['unique_mapping_eligible'] if name.startswith('A') else r['any_mapping_eligible'])
                 and (not name.endswith('_chemical') or r['phase1_chemical_eligible'])]
        observed = result['conditions'][name]
        available = sum(bool(r['candidates']) for r in group)
        for k in (1, 3, 5, 10):
            hits = sum(bool(set(r['candidates'][:k]) & set(r['mapped_chebi_ids'])) for r in group)
            for key, den in (('recall', len(group)), ('conditional_recall', available)):
                m = observed['retrieval'][key][str(k)]
                check(m['numerator'] == hits and m['denominator'] == den and m['proportion'] == (hits/den if den else None), 'Independent recall count mismatch')
        for key, field in (('ranking', 'provisional_id'), ('qualifiers', 'qualifier_id'), ('final', 'final_id')):
            with_output = sum(bool(r[field]) for r in group)
            matches = sum(bool(r[field]) and r[field] in r['mapped_chebi_ids'] for r in group)
            check(observed[key]['with_output'] == with_output and observed[key]['agreement'] == matches
                  and observed[key]['disagreement'] == with_output-matches and observed[key]['missing_output'] == len(group)-with_output,
                  'Independent stage counts mismatch')
        attribution = observed['failure_attribution']
        check(sum(attribution['categories'].values()) == attribution['denominator'] == len(group)-observed['final']['agreement'], 'Attribution categories are not exclusive/exhaustive')
    with (c.PRIVATE/'species-evaluation-review.csv').open(encoding='utf-8-sig', newline='') as source:
        review = list(csv.DictReader(source))
    check([r['species_id'] for r in review] == reference['payload']['population'] and len(review) == 101, 'Private review population/order mismatch')
    check(file_sha(c.PRIVATE/'species-evaluation-review.csv') == result['private_review_table_sha256'], 'Private review changed')
    suite = ET.parse(c.EVIDENCE/'regression.xml').getroot().find('testsuite').attrib
    check(int(suite['failures']) == int(suite['errors']) == 0, 'Software regression failures')
    figures = load_json(c.EVIDENCE/'figures.json')
    figure_data = load_json(c.FIGURES/'aggregate_source.json')
    check(figure_data['conditions'] == result['conditions'] and figure_data['all_species_funnel'] == result['all_species_funnel']
          and figure_data['evaluation_results_sha256'] == file_sha(RESULTS), 'Figure source aggregates differ from evaluation')
    check(file_sha(c.HERE/'prompt13_figures.py') == figures['figure_code_sha256'], 'Figure implementation changed')
    for name, proof in figures['figures'].items():
        for extension in ('png', 'svg'):
            check(file_sha(c.FIGURES/(name+'.'+extension)) == proof[extension+'_sha256'], 'Figure checksum mismatch')
    check(reference['payload']['prediction_payloads_read'] is False, 'Reference independence flag')
    c.preservation()
    report = {'status': 'verified_reproducible_crossreference_evaluation', 'reference_freeze': load_json(ref.PROOF),
        'evaluation_freeze': load_json(c.PRIVATE/'evaluation-freeze-proof.json'), 'results_sha256': file_sha(RESULTS),
        'all_101_review_rows_verified': True, 'complete_prediction_lineage_verified': True,
        'independent_primary_metric_counts_verified': True, 'reference_mapping_frozen_before_prediction_reads': True,
        'mapped_options_unchanged_and_not_selected_by_prediction': True,
        'mapping_snapshot_sha256': c.MAPPING_SHA, 'protected_files_unchanged': len(c.protected()),
        'protected_inventory_sha256': digest(c.protected()), 'regression': dict(suite),
        'regression_junit_sha256': file_sha(c.EVIDENCE/'regression.xml'), 'figures_verified': 5,
        'inference_calls': 0, 'retrieval_calls': 0, 'qwen_weights_loaded': False,
        'prediction_changes': False, 'manual_mapping_adjudication': False,
        'verification_source_sha256': file_sha(__file__)}
    target = c.EVIDENCE/'verification.json'
    if target.exists():
        check(load_json(target) == report, 'Previously verified metadata differs')
    else:
        write_new(target, report)
    print(json.dumps({'status': report['status'], 'protected_files_unchanged': report['protected_files_unchanged'],
                      'tests': int(suite['tests'])-int(suite['skipped']), 'inference_calls': 0, 'retrieval_calls': 0}))


if __name__ == '__main__':
    verify()
