"""Verify and summarize the recovery freeze without retrieving or selecting candidates."""
from collections import Counter
import json

from audit_normalization import check, load_json
from prompt11_analysis import summarize
import prompt11_handoff as handoff
from prompt11_recovery import prediction_resources, read_checkpoints, read_frozen
import prompt11_run as run
import prompt11r as recovery
from runner import HERE, MODEL_SHA256, digest, file_sha, write_new


def analyze():
    import lzma
    import pickle
    from core.reaction.grounded import GroundedAnnotation, render_input, validate_evidence

    recovery.preservation()
    parent, _ = handoff.load_handoff()
    manifest, signed, proof = map(load_json, (run.MANIFEST, run.APPROVAL, run.RUN / 'freeze-proof.json'))
    artifact, data = read_frozen(run.OUT, model_sha256=MODEL_SHA256, algorithm_sha256=parent['algorithm_sha256'],
                                 parent_sha256=parent['sha256'], serialized_sha256=proof['serialized_sha256'])
    check(signed['approved'] is True and signed['contract'] == manifest and
          signed['contract_sha256'] == digest(manifest) == data['approval_sha256'], 'Approval lineage')
    check(file_sha(handoff.OUT) == manifest['species_handoff_serialized_sha256'] and
          parent['sha256'] == manifest['species_handoff_seal'], 'Handoff checksum')
    check(all(file_sha(HERE / n) == h for n, h in manifest['code_sha256'].items()), 'Approved code changed')
    check(run.audit.source_resources() == manifest['resource_identity'], 'Approved resource identity changed')
    check(recovery.gates(manifest['resource_identity']) == manifest['recovery_gate'], 'Recovery gate fingerprints')
    check(data['resources'] == prediction_resources(manifest['resource_identity']) and
          artifact['sha256'] == proof['canonical_seal'] and proof['independent_readback_validated'] is True and
          file_sha(run.RUN / 'reaction-retrieval-review.csv') == proof['review_sha256'], 'Artifact proof or resources')
    check(data['status'] == 'complete' and data['generative_calls'] == 0 and not data['selection_handoff_authorized'],
          'Recovery completion boundary')
    _, _, _, inventory = handoff.source()
    population = [r['entity_id'] for r in inventory]
    rows = read_checkpoints(run.RUN, population)
    check(population == data['population'] and len(rows) == len(set(population)) == proof['checkpoint_count'] == 94 and
          digest(population) == manifest['source_reaction_population_sha256'] and rows == data['reactions'] and
          digest(rows) == proof['ordered_checkpoint_records_sha256'], 'Complete checkpoint and frozen population')
    journal_path = run.RUN / 'journal.jsonl'
    journal = [json.loads(line) for line in journal_path.read_text(encoding='utf-8').splitlines()]
    recorded = [{k: v for k, v in j.items() if k != 'event'} for j in journal if j['event'] == 'reaction_checkpoint']
    check(recorded == [load_json(run.RUN / 'reaction-checkpoints' / f'{i:03d}.proof.json') for i in range(1, 95)] and
          [j['reaction_id'] for j in journal if j['event'] == 'reaction_completed'] == population and
          journal[-1] == {'event': 'retrieval_frozen', **proof}, 'Checkpoint journal differs')
    with lzma.open(run.audit.CATALOG, 'rb') as stream:
        catalog = pickle.load(stream)  # independently SHA-256 verified above
    catalog_fields = ('name', 'definition', 'equation', 'enzyme', 'rclass', 'brite')
    ready = 0
    for r, q in zip(rows, manifest['queries'], strict=True):
        check(digest(r['reaction_id']) == q['reaction_id_sha256'] and
              all(q[k] == v for k, v in (r['query_hashes'] | r['diagnostics']).items()), 'Frozen query contract drift')
        check(all(e['kegg_id'] in catalog for k in ('bm25', 'dense', 'rrf') for e in r[k]), 'Candidate outside catalog')
        for e in r['selection_candidates']:
            check(all(e[k] == str(catalog[e['kegg_id']].get(k.upper()) or '') for k in catalog_fields),
                  'Persisted catalog evidence mismatch')
        if len(r['selection_candidates']) == 10:
            validate_evidence(r['selection_candidates'])
            check(len(render_input(r['query']['query'], r['selection_candidates'])) > 0, 'Missing grounded context')
            ready += 1
    strata = Counter(r['stratum'] for r in rows)
    check(dict(strata) == manifest['strata'] == {'biochemical_transformation': 57, 'enzyme_degradation_sink': 37},
          'Frozen strata drift')
    by_stratum = {'all': summarize(rows), **{s: summarize([r for r in rows if r['stratum'] == s]) for s in strata}}
    sinks = [r for r in rows if r['stratum'] == 'enzyme_degradation_sink']
    lists = Counter(tuple(e['kegg_id'] for e in r['selection_candidates']) for r in sinks)
    tops = Counter(r['selection_candidates'][0]['kegg_id'] for r in sinks if r['selection_candidates'])
    original_config = load_json(HERE / 'prompt11_retrieval_config.json')
    original = load_json(run.audit.EVIDENCE / 'failure_results.json')
    old_journal = HERE / '_runs/prompt11-reaction-retrieval/journal.jsonl'
    check(file_sha(old_journal) == original['retrieval_journal_sha256'] and original['reaction_artifact_exists'] is False,
          'Original failed execution proof changed')
    same = {key: manifest[key] == original_config[key] for key in ('config', 'queries', 'query_manifest_sha256',
                'source_reaction_population_sha256', 'strata', 'species_handoff_seal', 'document_matrix_sha256')}
    check(all(same.values()), 'Recovery differed from original condition')
    protocol = HERE.parent / 'metadata_audit/evaluation_protocol.md'
    check('Current strict KEGG\nreaction reference denominator: **0**' in protocol.read_text(encoding='utf-8') and
          load_json(HERE / 'prompt10a_reference_review.json')['accepted_equivalences'] == 0, 'Independent evaluation status changed')
    report = {'status': 'persisted_and_independently_validated', 'freeze': proof,
              'handoff_seal': parent['sha256'], 'population_summaries': by_stratum,
              'checkpoint_journal_sha256': file_sha(journal_path), 'protected_files': len(recovery.protected()),
              'sink_diagnostics': {'denominator': len(sinks), 'unique_top1': len(tops),
                  'max_top1_frequency': max(tops.values(), default=0), 'unique_ordered_top10': len(lists),
                  'max_identical_top10_frequency': max(lists.values(), default=0),
                  'catalog_text_word_matches': {w: sum(w in (e['name'] + ' ' + e['definition']).lower()
                      for r in sinks for e in r['selection_candidates']) for w in
                      ('degradation', 'hydrolysis', 'oxidation', 'reduction', 'transfer', 'kinase')},
                  'not_verified_negatives': True},
              'performance': {'formal_wall_seconds': proof['wall_seconds'], 'initialization': data['initialization'],
                  'query_construction_s': data['query_construction_s'], 'peak_working_set_bytes': data['peak_process_working_set_bytes'],
                  'fresh_parity_s': load_json(recovery.PARITY)['total_seconds']},
              'original_comparison': {'condition_and_query_digests_equal': same,
                  'original_computations_reported_successful': original['population_summaries']['all']['journal_reported_successful_with_ten'],
                  'original_candidate_arrays_available': False, 'candidate_level_comparison_possible': False,
                  'original_timing': {s: v['timing_seconds'] for s, v in original['population_summaries'].items()}},
              'evaluation': {'accepted_reaction_positive_denominator': 0, 'accepted_species_equivalences': 0,
                  'recall': {str(k): None for k in (1, 3, 5, 10)}, 'protocol_sha256': file_sha(protocol)},
              'selection_readiness': {'validated_full_evidence_records': ready, 'population': len(rows),
                  'grounded_schema_sha256': digest(GroundedAnnotation.model_json_schema()), 'selection_authorized': False,
                  'selection_executed': False, 'remaining': ['tokenizer-only context sizing', 'schema and exact-ID grammar checks',
                      'candidate transport and prompt mapping', 'explicit configuration and execution approval']}}
    recovery.preservation()
    return report


if __name__ == '__main__':
    run.audit.setup()
    report = analyze()
    write_new(recovery.EVIDENCE / 'results.json', report)
    print(json.dumps({key: report[key] for key in ('status', 'freeze', 'selection_readiness')}))
