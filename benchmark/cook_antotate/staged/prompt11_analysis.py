"""Post-freeze, aggregate-only diagnostics; never retrieves or selects candidates."""
from collections import Counter
import json
from statistics import mean, median

from audit_normalization import check, load_json
import prompt11_handoff as handoff
import prompt11_retrieval as audit
import prompt11_run as run
from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, validate, write_new


def spread(values):
    values = list(values)
    return {'n': len(values), 'min': min(values), 'median': median(values), 'mean': mean(values), 'max': max(values)} if values else {'n': 0}


def summarize(rows):
    n = len(rows)
    final = [e for r in rows for e in r.get('selection_candidates', [])]
    query = [r['diagnostics'] for r in rows]
    ranks = lambda r, key: [x['kegg_id'] for x in r.get(key, [])]
    overlap = lambda depth: [len(set(ranks(r, 'bm25')[:depth]) & set(ranks(r, 'dense')[:depth])) for r in rows]
    sides = [r['query']['species_evidence'] for r in rows]
    eligible = lambda v: bool(v['chebi'] or v['kegg_compound'])
    status = Counter(r['status'] for r in rows)
    ties = {}
    for key in ('bm25', 'dense', 'rrf'):
        adjacent = 0
        reactions = 0
        for r in rows:
            found = 0
            for left, right in zip(r.get(key, []), r.get(key, [])[1:]):
                if left['score'] == right['score']:
                    check(left['kegg_id'] < right['kegg_id'], 'Non-deterministic score tie')
                    found += 1
            adjacent += found
            reactions += bool(found)
        ties[key] = {'reactions_with_adjacent_ties': reactions, 'equal_score_adjacent_pairs': adjacent,
                     'resolution': 'KEGG identifier ascending'}
    return {'denominator': n, 'statuses': dict(status),
        'successful': sum(r['status'].startswith('successful_') for r in rows),
        'nonempty_bm25': sum(bool(r.get('bm25')) for r in rows),
        'nonempty_dense': sum(bool(r.get('dense')) for r in rows),
        'nonempty_fused': sum(bool(r.get('selection_candidates')) for r in rows),
        'ten_fused': sum(len(r.get('selection_candidates', [])) == 10 for r in rows),
        'short_fused': sum(0 < len(r.get('selection_candidates', [])) < 10 for r in rows),
        'empty_fused': sum(not r.get('selection_candidates') for r in rows),
        'operational_failure': status['operational_failure'], 'validation_failure': status['validation_failure'],
        'unexecuted': status['unexecuted'], 'bm25_depth': spread(len(r.get('bm25', [])) for r in rows),
        'dense_depth': spread(len(r.get('dense', [])) for r in rows),
        'component_top100_overlap': spread(overlap(100)), 'component_top10_overlap': spread(overlap(10)),
        'top1_component_agreement': sum(ranks(r, 'bm25')[:1] == ranks(r, 'dense')[:1] for r in rows),
        'fused_top1_equals_bm25_top1': sum(r['selection_candidates'][0]['kegg_id'] == ranks(r, 'bm25')[0] for r in rows if r.get('selection_candidates')),
        'fused_top1_equals_dense_top1': sum(r['selection_candidates'][0]['kegg_id'] == ranks(r, 'dense')[0] for r in rows if r.get('selection_candidates')),
        'fused_candidate_denominator': len(final),
        'fused_from_both': sum(e['bm25_rank'] is not None and e['trained_biencoder_rank'] is not None for e in final),
        'fused_bm25_only': sum(e['bm25_rank'] is not None and e['trained_biencoder_rank'] is None for e in final),
        'fused_dense_only': sum(e['bm25_rank'] is None and e['trained_biencoder_rank'] is not None for e in final),
        'bm25_ranks_in_final': spread(e['bm25_rank'] for e in final if e['bm25_rank'] is not None),
        'dense_ranks_in_final': spread(e['trained_biencoder_rank'] for e in final if e['trained_biencoder_rank'] is not None),
        'bm25_rank_histogram': dict(sorted(Counter(e['bm25_rank'] for e in final if e['bm25_rank'] is not None).items())),
        'dense_rank_histogram': dict(sorted(Counter(e['trained_biencoder_rank'] for e in final if e['trained_biencoder_rank'] is not None).items())),
        'ranking_ties': ties,
        'zero_bm25_component_scores': sum(e['score'] == 0 for r in rows for e in r.get('bm25', [])),
        'reactions_some_chemical_evidence': sum(any(eligible(v) for v in s.values()) for s in sides),
        'reactions_no_chemical_evidence': sum(not any(eligible(v) for v in s.values()) for s in sides),
        'reactions_complete_chemical_evidence': sum(bool(s) and all(eligible(v) for v in s.values()) for s in sides),
        'participant_incidences': sum(len(s) for s in sides),
        'eligible_participant_incidences': sum(sum(eligible(v) for v in s.values()) for s in sides),
        'query_diagnostics': {key: spread(q[key] for q in query) for key in ('sparse_chars', 'sparse_terms', 'dense_chars', 'dense_tokens_untruncated', 'dense_tokens_used')},
        'dense_truncated': sum(q['dense_truncated'] for q in query),
        'canonical_enriched_reactions': sum(q['canonical_participants'] > 0 for q in query),
        'canonical_participant_incidents': sum(q['canonical_participants'] for q in query),
        'compound_enriched_reactions': sum(q['compound_enriched_participants'] > 0 for q in query),
        'compound_participant_incidents': sum(q['compound_enriched_participants'] for q in query),
        'ec_claims': sum(q['ec_claims'] for q in query), 'ec_eligible_claims': sum(q['ec_eligible'] for q in query),
        'ec_enriched_reactions': sum(q['ec_eligible'] > 0 for q in query),
        'timing_seconds': {k: {'sum': sum(r['timing'][k] for r in rows if 'timing' in r),
                                **spread(r['timing'][k] for r in rows if 'timing' in r)}
                           for k in ('bm25_s', 'dense_encode_s', 'dense_rank_s', 'fusion_s', 'total_s')}}


def analyze():
    audit.setup()
    before = handoff.protected()
    parent, accepted = handoff.load_handoff()
    artifact = load_json(run.OUT)
    data = validate(artifact, 'reactions_frozen', MODEL_SHA256, parent['algorithm_sha256'])
    manifest, signed, proof = load_json(run.MANIFEST), load_json(run.APPROVAL), load_json(run.RUN / 'freeze-proof.json')
    check(digest(before) == manifest['prior_inventory_sha256'], 'Prior scientific files changed')
    check(signed['approved'] and signed['contract'] == manifest and signed['contract_sha256'] == digest(manifest) == data['approval_sha256'], 'Retrieval contract drift')
    check(artifact['parent_sha256'] == parent['sha256'] == manifest['species_handoff_seal'], 'Reaction parent lineage drift')
    check(artifact['sha256'] == proof['canonical_seal'] and file_sha(run.OUT) == proof['serialized_sha256']
          and file_sha(run.RUN / 'reaction-retrieval-review.csv') == proof['review_sha256'], 'Frozen output integrity failure')
    check(all(file_sha(HERE / p) == sha for p, sha in manifest['code_sha256'].items()), 'Bound case-study implementation changed')
    check(all(file_sha(REPO / p) == sha for p, sha in data['resources']['source_sha256'].items()), 'Production source changed')
    rows = data['reactions']
    check(data['status'] == 'complete' and len(rows) == len(data['population']) == len(set(data['population'])) == 94, 'Incomplete formal experiment')
    check(digest(data['population']) == manifest['source_reaction_population_sha256'], 'Source reaction population/order mismatch')
    from core.reaction.grounded import validate_evidence, render_input, GroundedAnnotation
    from types import SimpleNamespace
    catalog_ids = {e['kegg_id'] for r in rows for k in ('bm25', 'dense') for e in r[k]}
    for row in rows:
        result = {'bm25': [e['kegg_id'] for e in row['bm25']], 'dense': [e['kegg_id'] for e in row['dense']],
                  'evidence': row['selection_candidates'], 'fusion_order': [e['kegg_id'] for e in row['rrf']]}
        check(run.validate_result(SimpleNamespace(ids=catalog_ids), result) == row['status'], 'Frozen status/candidate provenance mismatch')
        validate_evidence(row['selection_candidates'])
        check(digest(row['query']) == row['query_hashes']['query_record_sha256'], 'Query construction drift')
        check(len(render_input(row['query']['query'], row['selection_candidates'])) > 0, 'Missing grounded input context')
    counts = Counter(r['stratum'] for r in rows)
    check(dict(counts) == manifest['strata'], 'Reaction strata drift')
    summaries = {'all': summarize(rows), **{key: summarize([r for r in rows if r['stratum'] == key]) for key in counts}}
    sink = [r for r in rows if r['stratum'] == 'enzyme_degradation_sink']
    top1 = Counter(r['selection_candidates'][0]['kegg_id'] for r in sink)
    lists = Counter(tuple(e['kegg_id'] for e in r['selection_candidates']) for r in sink)
    sink_diagnostics = {'denominator': len(sink), 'unique_top1_identities': len(top1), 'max_top1_frequency': max(top1.values()),
        'unique_ordered_top10_lists': len(lists), 'max_identical_top10_list_frequency': max(lists.values()),
        'catalog_text_word_matches_in_370_final_records': {word: sum(word in (e['name'] + ' ' + e['definition']).lower() for r in sink for e in r['selection_candidates'])
            for word in ('degradation', 'hydrolysis', 'oxidation', 'reduction', 'transfer', 'kinase')},
        'biological_correctness': 'unadjudicated; structural sink status is not a verified negative', 'ablation_or_filter_run': False}
    # Evaluation-only metadata is read after the sealed prediction results exist.
    # Never parse either annotated reference model in prediction execution.
    protocol = HERE.parent / 'metadata_audit/evaluation_protocol.md'
    check('Current strict KEGG\nreaction reference denominator: **0**' in protocol.read_text(encoding='utf-8'), 'Evaluation protocol denominator changed; independent review required')
    reference_review = load_json(HERE / 'prompt10a_reference_review.json')
    check(reference_review['accepted_equivalences'] == 0, 'Species reference review status changed')
    evaluation = {'accepted_reaction_positive_denominator': 0, 'accepted_species_equivalences': 0,
                  'recall': {str(k): {'value': None, 'denominator': 0, 'status': 'unavailable_no_independent_accepted_positive_references'} for k in (1, 3, 5, 10)},
                  'accuracy_precision_specificity': None, 'unknowns_are_not_negatives': True,
                  'protocol_sha256': file_sha(protocol), 'reference_review_sha256': file_sha(HERE / 'prompt10a_reference_review.json')}
    readiness = {'frozen_records_valid_for_existing_grounded_evidence_contract': 94,
                 'context_and_complete_catalog_evidence_available_without_retrieval': True,
                 'response_schema_sha256': digest(GroundedAnnotation.model_json_schema()),
                 'existing_selector_requires_exactly_ten': True, 'short_or_empty_cases_observed': 0,
                 'short_empty_policy': 'preserve retrieval outcomes; existing grounded validator rejects non-ten lists; obtain adapter/policy approval before selection',
                 'proposed_model': 'same pinned local Qwen from earlier species stages; not approved for reaction selection',
                 'qwen_weights_loaded': False, 'selection_executed': False, 'selection_handoff_active': False,
                 'remaining': ['tokenizer-only complete scientific prompt and evidence context sizing',
                               'grounded response schema and exact-ID/evidence-rank grammar validation',
                               'approve frozen-candidate transport adapter and scientific prompt mapping',
                               'approve reasoning effort, quantization/runtime, token limits, batching, repair limits, and failure/abstention policy']}
    report = {'handoff': load_json(handoff.RUN / 'freeze-proof.json'), 'reaction_freeze': proof,
              'reaction_parent_seal': artifact['parent_sha256'], 'population_summaries': summaries,
              'sink_diagnostics': sink_diagnostics, 'evaluation': evaluation, 'selection_readiness': readiness,
              'prior_files_preserved': len(before), 'prior_inventory_sha256': digest(before),
              'generative_calls': 0, 'production_source_modified': False,
              'performance': {'formal_wall_seconds': proof['wall_seconds'], 'formal_initialization': data['initialization'],
                              'query_construction_seconds': data['query_construction_s'],
                              'formal_peak_working_set_bytes': data['peak_process_working_set_bytes'],
                              'fresh_document_encoding_and_parity_seconds': load_json(audit.EVIDENCE / 'cpu_parity.json')['total_seconds']},
              'analysis_source_sha256': file_sha(__file__)}
    check(handoff.protected() == before, 'Analysis changed prior artifacts')
    write_new(audit.EVIDENCE / 'results.json', report)
    print(json.dumps({'freeze': proof, 'all': summaries['all'], 'sink': sink_diagnostics, 'performance': report['performance']}, indent=2))


def failure_report():
    """Report observed execution evidence without reconstructing lost candidates."""
    audit.setup()
    before = handoff.protected()
    parent, accepted = handoff.load_handoff()
    manifest = load_json(run.MANIFEST)
    signed = load_json(run.APPROVAL)
    check(signed['approved'] and signed['contract'] == manifest and signed['contract_sha256'] == digest(manifest), 'Approval drift')
    check(digest(before) == manifest['prior_inventory_sha256'], 'Earlier artifacts changed')
    check(all(file_sha(HERE / p) == sha for p, sha in manifest['code_sha256'].items()), 'Executed code changed')
    check(not run.OUT.exists(), 'Failure report must not replace a completed freeze')
    queries = load_json(run.QUERY_DIR / 'queries.private.json')
    check(len(queries) == 94 and [r['query_hashes'] for r in queries] == [{key: q[key] for key in ('original_query_sha256', 'sparse_query_sha256', 'dense_query_sha256', 'query_record_sha256')} for q in manifest['queries']], 'Persisted preflight queries differ from contract')
    journal_path = run.RUN / 'journal.jsonl'
    journal = [json.loads(line) for line in journal_path.read_text(encoding='utf-8').splitlines()]
    completed = {r['reaction_id']: r for r in journal if r['event'] == 'reaction_completed'}
    started = [r['reaction_id'] for r in journal if r['event'] == 'reaction_started']
    check(started == [r['query']['reaction_id'] for r in queries] and len(completed) == 94, 'Journal population/order mismatch')
    check(all(r['status'] == 'successful_with_candidates' and r['candidates'] == 10 for r in completed.values()), 'Unexpected journal result')
    resource_keys = [k for k in manifest['resource_identity'] if k.lower().startswith(('reference', 'ground_truth', 'reviewed_species'))]
    check(resource_keys == ['reference_runtime'], 'Unexpected isolation failure cause')
    summaries = {}
    for stratum in ('all', 'biochemical_transformation', 'enzyme_degradation_sink'):
        rows = queries if stratum == 'all' else [r for r in queries if r['stratum'] == stratum]
        eligible = lambda v: bool(v['chebi'] or v['kegg_compound'])
        sides = [r['query']['species_evidence'] for r in rows]
        diagnostics = [r['diagnostics'] for r in rows]
        summaries[stratum] = {'denominator': len(rows), 'journal_reported_successful_with_ten': len(rows),
            'frozen_candidate_records_available': 0,
            'bm25_dense_nonempty_and_overlap': None, 'fused_component_contributions': None,
            'ranking_ties_and_scores': None, 'sink_candidate_repetition_and_catalog_patterns': None,
            'candidate_analysis_status': 'unavailable_candidates_not_persisted_before_seal_failure',
            'reactions_some_chemical_evidence': sum(any(eligible(v) for v in s.values()) for s in sides),
            'reactions_no_chemical_evidence': sum(not any(eligible(v) for v in s.values()) for s in sides),
            'complete_chemical_evidence': sum(bool(s) and all(eligible(v) for v in s.values()) for s in sides),
            'participant_incidences': sum(len(s) for s in sides),
            'eligible_participant_incidences': sum(sum(eligible(v) for v in s.values()) for s in sides),
            'query_diagnostics': {key: spread(q[key] for q in diagnostics) for key in ('sparse_chars', 'sparse_terms', 'dense_chars', 'dense_tokens_untruncated', 'dense_tokens_used')},
            'dense_truncated': sum(q['dense_truncated'] for q in diagnostics),
            'canonical_enriched_reactions': sum(q['canonical_participants'] > 0 for q in diagnostics),
            'canonical_participant_incidences': sum(q['canonical_participants'] for q in diagnostics),
            'compound_enriched_reactions': sum(q['compound_enriched_participants'] > 0 for q in diagnostics),
            'compound_participant_incidences': sum(q['compound_enriched_participants'] for q in diagnostics),
            'ec_claims': sum(q['ec_claims'] for q in diagnostics), 'ec_eligible_claims': sum(q['ec_eligible'] for q in diagnostics),
            'timing_seconds': {k: {'sum': sum(completed[r['query']['reaction_id']]['timing'][k] for r in rows),
                **spread(completed[r['query']['reaction_id']]['timing'][k] for r in rows)}
                for k in ('bm25_s', 'dense_encode_s', 'dense_rank_s', 'fusion_s', 'total_s')}}
    protocol = HERE.parent / 'metadata_audit/evaluation_protocol.md'
    check('Current strict KEGG\nreaction reference denominator: **0**' in protocol.read_text(encoding='utf-8'), 'Evaluation status changed')
    report = {'status': 'formal_retrieval_executed_but_freeze_failed_no_rerun',
        'failure': {'phase': 'final_artifact_seal', 'exception': 'ValueError: Evaluation-only data is forbidden in prediction artifacts',
                    'triggering_key': 'payload.resources.reference_runtime',
                    'meaning': 'historical CPU runtime metadata key rejected by the existing prefix guard; no Cook ground-truth ingestion detected',
                    'persistence_defect': 'candidate rankings/scores existed in process memory only; process exited without saving them'},
        'handoff': load_json(handoff.RUN / 'freeze-proof.json'),
        'retrieval_contract_sha256': digest(manifest), 'retrieval_journal_sha256': file_sha(journal_path),
        'reaction_artifact_path': str(run.OUT.relative_to(REPO)).replace('\\', '/'),
        'reaction_artifact_exists': False, 'reaction_artifact_seal': None, 'reaction_serialized_sha256': None,
        'queries_private_sha256': file_sha(run.QUERY_DIR / 'queries.private.json'),
        'population_summaries': summaries,
        'parity': {'passed': True, 'report_sha256': file_sha(audit.EVIDENCE / 'cpu_parity.json')},
        'performance': {'initialization': journal[0]['initialization'], 'query_construction_s': journal[0]['query_construction_s'],
                        'fresh_encoding_and_parity_seconds': load_json(audit.EVIDENCE / 'cpu_parity.json')['total_seconds'],
                        'formal_peak_memory': None, 'formal_total_wall_seconds': None},
        'evaluation': {'accepted_reaction_positive_denominator': 0, 'accepted_species_equivalences': 0,
            'recall': {str(k): {'value': None, 'denominator': 0, 'reason': 'no_independently_accepted_positive_references'} for k in (1, 3, 5, 10)},
            'sinks_are_not_verified_negatives': True, 'protocol_sha256': file_sha(protocol)},
        'selection_readiness': {'blocked': True, 'reason': 'no sealed candidate artifact', 'proposed_model': 'same local Qwen; no selection approval',
            'qwen_weights_loaded': False, 'generative_calls': 0, 'selection_handoff_active': False,
            'existing_grounded_validator_requires_exactly_ten': True,
            'remaining': ['approved retrieval recovery and successful freeze', 'tokenizer-only full context sizing', 'grounded schema and exact-ID/evidence-rank grammar validation', 'frozen-candidate transport and prompt mapping approval', 'execution, tokens, batching, effort, quantization, repair and abstention decisions']},
        'prior_files_preserved': len(before), 'prior_inventory_sha256': digest(before),
        'production_source_changed': False, 'rerun_executed': False, 'generative_calls': 0,
        'recovery_implementation_applied': False, 'recovery_approval_required': True,
        'analysis_source_sha256': file_sha(__file__)}
    check(handoff.protected() == before, 'Failure analysis changed prior artifacts')
    write_new(audit.EVIDENCE / 'failure_results.json', report)
    write_new(run.RUN / 'failure.json', {'status': report['status'], 'failure': report['failure'],
        'original_journal_sha256': report['retrieval_journal_sha256'], 'rerun_executed': False})
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--failure-report']:
        failure_report()
    elif not sys.argv[1:]:
        analyze()
    else:
        raise SystemExit('Use --failure-report or no arguments for a completed freeze')
