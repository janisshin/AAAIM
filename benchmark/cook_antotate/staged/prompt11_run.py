"""Cook retrieval-only gate and frozen artifact; uses final production components."""
from collections import Counter
import csv
from dataclasses import asdict
import json
import lzma
from pathlib import Path
import pickle
import sys
from time import perf_counter

from audit_normalization import check, load_json
from local_qwen import Journal
import prompt11_handoff as handoff
import prompt11_retrieval as audit
from runner import HERE, MODEL_SHA256, digest, file_sha, seal, validate, write_new
from prompt11_recovery import prediction_resources, checkpoint, read_checkpoints, read_frozen
import prompt11r as recovery

RUN = HERE / '_runs/prompt11-reaction-retrieval-recovery-v1'
OUT = RUN / 'reactions-frozen.json'
APPROVAL = HERE / '_approvals/prompt11-recovery-v1.reaction-retrieval.json'
MANIFEST = HERE / 'prompt11_retrieval_recovery_v1_config.json'
QUERY_DIR = HERE / '_runs/prompt11-query-preflight-recovery-v1'


def require_parity(report):
    check(report.get('passed') is True and report.get('fixture_passed') is True and report.get('parity_cases') == 22
          and all(report['matches'].get(k + '_top100') == 22 for k in ('bm25', 'dense', 'rrf')),
          'CPU parity is not established under the existing exact-ranking criterion; approval required before formal retrieval')


def cached_worker(resources):
    """Same verified-cache reconstruction pattern as final integration replay.py.

Only this task's fresh production-encoded matrix is accepted, never the old
reference matrix. Model/lexical methods remain the production implementation.
"""
    import numpy as np
    import torch
    from core.reaction import retrieval
    metadata = load_json(audit.PRIVATE / 'matrix-manifest.json')
    check(metadata['resources'] == resources, 'Fresh matrix resource/runtime identity drift')
    matrix = audit.PRIVATE / 'documents.npy'
    check(file_sha(matrix) == metadata['matrix_sha256'], 'Fresh document matrix digest mismatch')
    started = perf_counter()
    worker = object.__new__(retrieval.ReactionRetriever)
    worker.resources = retrieval.RetrievalResources(str(audit.CATALOG), str(audit.ENCODER), device='cpu', batch_size=64)
    with lzma.open(audit.CATALOG, 'rb') as stream:
        worker.catalog = pickle.load(stream)  # catalog bytes already SHA-256 checked by source_resources
    check(len(worker.catalog) == 12312, 'Catalog population mismatch')
    worker.ids = sorted(worker.catalog)
    docs = [{'kegg_id': kid, 'text': retrieval.document_text(kid, worker.catalog[kid])} for kid in worker.ids]
    check(digest(docs) == metadata['corpus_sha256'], 'BM25/document corpus identity mismatch')
    worker.bm25 = retrieval.BM25(docs)
    index_hash = digest({'lengths': worker.bm25.lengths, 'idf': {k: float(v) for k, v in sorted(worker.bm25.idf.items())},
                         'postings': dict(sorted(worker.bm25.postings.items()))})
    check(index_hash == metadata['index_sha256'], 'BM25 index digest mismatch')
    load_start = perf_counter()
    worker.model, worker.tokenizer = retrieval.load_encoder(str(audit.ENCODER), 'cpu')
    load_end = perf_counter()
    check(all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in worker.model.parameters()), 'Encoder is not CPU float32')
    worker.embeddings = np.load(matrix)
    check(worker.embeddings.shape == (12312, 384) and worker.embeddings.dtype == np.float32, 'Fresh matrix shape/dtype mismatch')
    worker.provenance = load_json(audit.EVIDENCE / 'cpu_parity.json')['current_configuration']
    return worker, {'initialization_s': perf_counter() - started, 'encoder_load_s': load_end - load_start,
                    'fresh_matrix_sha256': file_sha(matrix), 'bm25_corpus_sha256': metadata['corpus_sha256'],
                    'bm25_index_sha256': index_hash, 'fresh_production_matrix_reused': True}


def query_manifest(worker, data, inventory):
    from core.reaction.species_evidence import build_queries
    from core.reaction.retrieval import tokenise
    from prompt10b_identity import S001
    import pandas as pd
    start = perf_counter()
    queries = build_queries(str(S001), pd.DataFrame(data['handoff_rows']))
    mapping = {q['reaction_id']: q for q in queries}
    ids = [r['entity_id'] for r in inventory]
    check(len(mapping) == len(queries) == len(ids) == 94 and set(ids) == set(mapping), 'Production reaction population mismatch')
    public, private = [], []
    for item in inventory:
        q = mapping[item['entity_id']]
        enriched = q['query_enrichment']
        check((enriched['bm25_version'], enriched['dense_version']) == ('phase3d-p1-v1', 'phase3d-q2-v1'), 'Query representation drift')
        dense = enriched['dense_query']
        full = worker.tokenizer(dense, truncation=False, add_special_tokens=True)['input_ids']
        actual = worker.tokenizer([dense], padding=True, truncation=True, max_length=256, return_tensors='pt')
        used = actual['input_ids'][0].tolist()
        diagnostics = {'sparse_chars': len(enriched['bm25_query']), 'sparse_terms': len(tokenise(enriched['bm25_query'])),
                       'dense_chars': len(dense), 'dense_tokens_untruncated': len(full), 'dense_tokens_used': len(used),
                       'dense_truncated': len(full) > 256, 'dense_token_ids_sha256': digest(used),
                       'canonical_participants': sum(bool(p['canonical']) for p in enriched['participants']),
                       'compound_enriched_participants': sum(bool(p['compounds']) for p in enriched['participants']),
                       'ec_claims': len(enriched['ec_claims']),
                       'ec_eligible': sum(c['eligible_assisted'] for c in enriched['ec_claims']),
                       'chemical_evidence_participants': sum(bool(e['chebi'] or e['kegg_compound']) for e in q['species_evidence'].values())}
        check(len(used) <= 256, 'Dense token limit violated')
        hashes = {'original_query_sha256': digest(q['query']), 'sparse_query_sha256': digest(enriched['bm25_query']),
                  'dense_query_sha256': digest(dense), 'query_record_sha256': digest(q)}
        public.append({'reaction_id_sha256': digest(q['reaction_id']), 'stratum': item['category'], **hashes, **diagnostics})
        private.append({'query': q, 'stratum': item['category'], 'query_hashes': hashes, 'diagnostics': diagnostics})
    return public, private, perf_counter() - start


def validate_result(worker, result):
    from core.reaction.grounded import validate_evidence, VISIBLE_FIELDS
    for component in ('bm25', 'dense'):
        ids = result[component]
        check(len(ids) <= 100 and len(ids) == len(set(ids)) and set(ids) <= set(worker.ids), 'Invalid component candidates')
    evidence = result['evidence']
    # The grounded selector requires exactly ten. Preserve genuine short/empty
    # retrieval outcomes here and flag them as not ready for that selector.
    if len(evidence) == 10:
        validate_evidence(evidence)
    else:
        check([e['fused_rank'] for e in evidence] == list(range(1, len(evidence) + 1))
              and [e['evidence_id'] for e in evidence] == [f'E{i:02d}' for i in range(1, len(evidence) + 1)]
              and len({e['kegg_id'] for e in evidence}) == len(evidence)
              and all(set(VISIBLE_FIELDS) <= set(e) for e in evidence), 'Invalid short evidence list')
    union = set(result['bm25']) | set(result['dense'])
    check(len(evidence) <= min(10, len(union)) and all(e['kegg_id'] in union for e in evidence), 'Unretrieved candidate padding')
    expected = [kid for kid in result['fusion_order'] if kid in union][:10]
    check([e['kegg_id'] for e in evidence] == expected, 'Final production candidate order mismatch')
    return 'successful_with_no_candidates' if not evidence else 'successful_with_short_list' if len(evidence) < 10 else 'successful_with_candidates'


def execute(call):
    audit.setup()
    recovery.preservation()
    check(not RUN.exists() and not APPROVAL.exists(), 'Refusing additional formal retrieval')
    before = handoff.protected()
    start, journal = perf_counter(), None
    try:
        with audit.retrieval_only():
            parent, data = handoff.load_handoff()
            _, _, doc, inventory = handoff.source()
            handoff.evidence_check(doc.getModel(), data)
            resources = audit.source_resources()
            current_resources = prediction_resources(resources)
            gate = recovery.gates(resources)
            parity = load_json(recovery.PARITY)
            require_parity(parity)
            check(parity['resource_manifest'] == resources, 'Parity/current retrieval resources differ')
            audit.configure_cpu()
            worker, initialization = cached_worker(resources)
            public, queries, query_seconds = query_manifest(worker, data, inventory)
            records = [{**item, 'reaction_id': item['query']['reaction_id'], 'status': 'unexecuted', 'warnings': []} for item in queries]
            population = [r['reaction_id'] for r in records]
            def envelope(rows, approval_sha, peak):
                return {'population': population, 'reactions': rows, 'status': 'complete',
                        'approval_sha256': approval_sha, 'resources': current_resources,
                        'initialization': initialization, 'query_construction_s': query_seconds,
                        'selection_handoff_authorized': False, 'generative_calls': 0,
                        'peak_process_working_set_bytes': peak}
            manifest = {'stage': 'final_phase3d_reaction_retrieval_only', 'config': audit.CONFIG,
                'run_kind': 'approved_persistence_recovery_v1', 'executions_authorized': 1,
                'recovery_gate': gate,
                'species_handoff_seal': parent['sha256'], 'species_handoff_serialized_sha256': file_sha(handoff.OUT),
                's001_sha256': MODEL_SHA256, 'source_reaction_population_sha256': digest([r['entity_id'] for r in inventory]),
                'strata': dict(Counter(r['category'] for r in inventory)), 'reactions': 94,
                'resource_identity': resources, 'cpu_parity_sha256': file_sha(recovery.PARITY),
                'document_matrix_sha256': initialization['fresh_matrix_sha256'],
                'queries': public, 'query_manifest_sha256': digest(public),
                'code_sha256': {p: file_sha(HERE / p) for p in ('prompt11_run.py', 'prompt11_retrieval.py',
                    'prompt11_handoff.py', 'test_prompt11.py', 'prompt11_recovery.py', 'test_prompt11_recovery.py',
                    'prompt11r.py', 'test_prompt11r.py', 'runner.py')},
                'prior_inventory_sha256': digest(before), 'prior_files': len(before),
                'processing_order': 'S001/inventory order; unchanged production build_queries serialization is keyed by reaction ID',
                'generative_calls_authorized': 0, 'reaction_selection_authorized': False, 'selection_handoff_authorized': False}
            original = load_json(HERE / 'prompt11_retrieval_config.json')
            check(all(manifest[key] == original[key] for key in ('config', 'queries', 'query_manifest_sha256',
                'source_reaction_population_sha256', 'strata', 'species_handoff_seal', 'document_matrix_sha256',
                'resource_identity')), 'Recovery must match the original retrieval condition and queries')
            contract_sha = digest(manifest)
            dry_payload = envelope(records, contract_sha, 0)
            dry = seal('reactions_frozen', MODEL_SHA256, dry_payload,
                       parent_sha256=parent['sha256'], algorithm_sha256=parent['algorithm_sha256'])
            check(digest(validate(json.loads(json.dumps(dry, allow_nan=False)), 'reactions_frozen', MODEL_SHA256,
                                  parent['algorithm_sha256'])) == digest(dry_payload),
                  'Pre-execution persistence envelope roundtrip failed')
            if not call:
                check(not QUERY_DIR.exists(), 'Refusing query-preflight overwrite')
                write_new(QUERY_DIR / 'queries.private.json', queries)
                write_new(MANIFEST, manifest)
                print(json.dumps(manifest, indent=2))
                return
            check(load_json(MANIFEST) == manifest, 'Retrieval approval/preflight drift')
            check(not RUN.exists() and not APPROVAL.exists(), 'Refusing formal retrieval overwrite')
            signed = {'approved': True, 'contract': manifest, 'contract_sha256': contract_sha,
                      'user_authorization': 'Prompt 11-R: one persistence recovery run of the identical P1/Q2 condition across 94 reactions'}
            journal = Journal(RUN / 'journal.jsonl')
            write_new(APPROVAL, signed)
            check(load_json(APPROVAL) == signed, 'Approval readback failed')
            journal('retrieval_approved', contract_sha256=contract_sha, initialization=initialization,
                    query_construction_s=query_seconds)
            index = {kid: i for i, kid in enumerate(worker.ids)}
            for ordinal, record in enumerate(records, 1):
                q = record['query']['query_enrichment']
                journal('reaction_started', reaction_id=record['reaction_id'])
                attempt_start = perf_counter()
                try:
                    result = audit.components(worker, q['bm25_query'], q['dense_query'])
                    record['status'] = validate_result(worker, result)
                    record['bm25'] = [{'kegg_id': kid, 'rank': i, 'score': float(result['bm25_scores'][index[kid]])} for i, kid in enumerate(result['bm25'], 1)]
                    record['dense'] = [{'kegg_id': kid, 'rank': i, 'score': float(result['dense_scores'][index[kid]])} for i, kid in enumerate(result['dense'], 1)]
                    union = set(result['bm25']) | set(result['dense'])
                    record['rrf'] = [{'kegg_id': kid, 'rank': i, 'score': float(result['fusion_scores'][kid]),
                                      'bm25_rank': result['bm25'].index(kid) + 1 if kid in result['bm25'] else None,
                                      'dense_rank': result['dense'].index(kid) + 1 if kid in result['dense'] else None}
                                     for i, kid in enumerate([kid for kid in result['fusion_order'] if kid in union], 1)]
                    record['selection_candidates'] = result['evidence']
                    record['timing'] = result['timing'] | {'total_s': perf_counter() - attempt_start}
                    record['dense_truncated'] = record['diagnostics']['dense_truncated']
                    record['warnings'] = ['dense_truncated_at_production_256_limit'] if record['dense_truncated'] else []
                    record['original_source_reaction_xml'] = doc.getModel().getReaction(record['reaction_id']).toSBML()
                    journal('reaction_checkpoint', **checkpoint(RUN, ordinal, record))
                    journal('reaction_completed', reaction_id=record['reaction_id'], status=record['status'],
                            candidates=len(record['selection_candidates']), timing=record['timing'])
                except Exception as exc:
                    journal('systemic_stop', reaction_id=record['reaction_id'], error_type=type(exc).__name__)
                    raise
            verified_rows = read_checkpoints(RUN, population)
            check(digest(verified_rows) == digest(records) and len(verified_rows) == 94,
                  'Retrieved and persisted populations differ')
            journal('checkpoint_aggregation_verified', count=len(verified_rows), population_sha256=digest(population),
                    ordered_records_sha256=digest(verified_rows))
            payload = envelope(verified_rows, contract_sha, audit.memory_peak())
            artifact = seal('reactions_frozen', MODEL_SHA256, payload, parent_sha256=parent['sha256'], algorithm_sha256=parent['algorithm_sha256'])
            write_new(OUT, artifact)
            serialized = file_sha(OUT)
            restored, restored_payload = read_frozen(OUT, model_sha256=MODEL_SHA256, algorithm_sha256=parent['algorithm_sha256'],
                                                      parent_sha256=parent['sha256'], serialized_sha256=serialized)
            check(restored == artifact and restored_payload == payload, 'Final artifact readback differs')
            review = RUN / 'reaction-retrieval-review.csv'
            with review.open('x', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['reaction_id', 'stratum', 'status', 'top10_kegg', 'bm25_top100', 'dense_top100', 'warnings'])
                writer.writeheader()
                for row in verified_rows:
                    writer.writerow({'reaction_id': row['reaction_id'], 'stratum': row['stratum'], 'status': row['status'],
                        'top10_kegg': json.dumps([r['kegg_id'] for r in row.get('selection_candidates', [])]),
                        'bm25_top100': json.dumps(row.get('bm25', [])), 'dense_top100': json.dumps(row.get('dense', [])),
                        'warnings': json.dumps(row['warnings'])})
            proof = {'canonical_seal': artifact['sha256'], 'serialized_sha256': serialized, 'review_sha256': file_sha(review),
                     'checkpoint_count': len(verified_rows), 'ordered_checkpoint_records_sha256': digest(verified_rows),
                     'independent_readback_validated': True,
                     'wall_seconds': perf_counter() - start, 'status': payload['status'], 'prior_files': len(before)}
            write_new(RUN / 'freeze-proof.json', proof)
            journal('retrieval_frozen', **proof)
            print(json.dumps(proof))
    except Exception as exc:
        if journal:
            journal('recovery_stopped', error_type=type(exc).__name__, checkpoints_retained=True)
        raise
    finally:
        recovery.preservation()
        check(handoff.protected() == before, 'Earlier prediction/approval/journal/evaluation artifacts changed')


if __name__ == '__main__':
    check(sys.argv[1:] in (['--preflight'], ['--execute']), 'Explicit --preflight or --execute required')
    execute(sys.argv[1:] == ['--execute'])
