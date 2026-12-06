"""Prompt 11-R preparation and persistence checks; no Cook retrieval entry point."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import xml.etree.ElementTree as ET

from audit_normalization import check, load_json
import prompt11_handoff as handoff
import prompt11_retrieval as audit
from prompt11_recovery import prediction_resources, checkpoint, read_checkpoints, read_frozen
from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, seal, write_new

START = 'f56bc6715128762dee24cb6f42f6b7e041b90738'
EVIDENCE = HERE / 'prompt11r_evidence'
PRIVATE = HERE / '_runs/prompt11r-preparation'
PARITY = EVIDENCE / 'cpu_parity.json'
REGRESSION = EVIDENCE / 'regression_evidence_final.json'


def protected():
    result = handoff.protected()
    roots = [HERE / '_runs' / p for p in ('prompt11-preflight', 'prompt11-query-preflight',
             'prompt11-reaction-retrieval', 'prompt11-species-handoff')]
    roots.append(audit.EVIDENCE)
    for root in roots:
        for path in root.rglob('*'):
            if path.is_file():
                result[str(path)] = file_sha(path)
    for name in ('_approvals/species-handoff.prompt11.json', '_approvals/reaction-retrieval.prompt11.json',
                 'prompt11_retrieval_config.json', 'reaction_retrieval_report.md', 'species_handoff_report.md',
                 'prompt11_recovery_proposal.md', 'prompt11_recovery_proposal.patch',
                 'prompt11_handoff.py', 'prompt11_retrieval.py', 'test_prompt11.py', 'prompt11_analysis.py', 'prompt11_completion.py'):
        path = HERE / name
        result[str(path)] = file_sha(path)
    return result


def preservation():
    check(load_json(PRIVATE / 'protected-before.json') == protected(), 'Protected originals changed during recovery')


def verify_parents():
    audit.setup()
    check(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == START, 'Unexpected recovery starting commit')
    before = protected()
    with audit.retrieval_only():
        handoff.source()
        artifact, _ = handoff.load_handoff()
        check(artifact['sha256'] == '5cb6c49b52759b1fbc56b4e0a60935a6b8ea3599ff90f47c52e33f79517fb87a'
              and file_sha(handoff.OUT) == '6093a26bfd981420b89087948ed3afc8f7fcad4f7d445ab755ee2d8e9423b6c0', 'Approved handoff changed')
    original = load_json(HERE / 'prompt11_retrieval_config.json')
    for name, sha in original['code_sha256'].items():
        contents = subprocess.check_output(['git', 'show', START + ':benchmark/cook_antotate/staged/' + name], cwd=REPO)
        check(hashlib.sha256(contents).hexdigest() == sha, 'Original executed source unavailable in starting commit')
    check(before == protected(), 'Parent verification mutated originals')
    write_new(PRIVATE / 'protected-before.json', before)
    write_new(EVIDENCE / 'parent_verification.json', {'starting_commit': START, 'protected_files': len(before),
        'protected_inventory_sha256': digest(before), 'handoff_seal': artifact['sha256'],
        'handoff_serialized_sha256': file_sha(handoff.OUT), 'original_failed_attempt_preserved': True,
        'historical_executed_source_verified_in_git': True, 'species_prediction_rerun': False})
    print(json.dumps({'parents_verified': True, 'protected_files': len(before), 'handoff_seal': artifact['sha256']}))


def full_fixture():
    """Synthetic complete candidate arrays; no catalog snapshot or biological query."""
    from core.reaction.retrieval import evidence_for, fusion
    ids = [f'R{i:05d}' for i in range(1, 121)]
    bm, dense = ids[:100], ids[20:]
    catalog = {kid: {key: 'software fixture' for key in ('NAME', 'DEFINITION', 'EQUATION', 'ENZYME', 'RCLASS', 'BRITE')} for kid in ids}
    order = fusion([bm, dense], ids)
    record = {'reaction_id': 'software_fixture', 'stratum': 'software_only', 'status': 'successful_with_candidates',
        'query': {'reaction_id': 'software_fixture', 'reaction_equation': 'fixture_a => fixture_b', 'query': 'software fixture',
                  'species_evidence': {}, 'query_enrichment': {'bm25_query': 'software fixture', 'dense_query': 'software fixture',
                                                              'fixture_tuple': ('software', 'fixture')}},
        'query_hashes': {}, 'diagnostics': {'dense_truncated': False}, 'warnings': [],
        'bm25': [{'kegg_id': kid, 'rank': i, 'score': float(101 - i)} for i, kid in enumerate(bm, 1)],
        'dense': [{'kegg_id': kid, 'rank': i, 'score': float(1 - i / 200)} for i, kid in enumerate(dense, 1)],
        'rrf': [], 'selection_candidates': evidence_for(catalog, bm, dense),
        'timing': {k: 0.0 for k in ('bm25_s', 'dense_encode_s', 'dense_rank_s', 'fusion_s', 'total_s')},
        'dense_truncated': False, 'original_source_reaction_xml': '<reaction id="software_fixture"/>'}
    for i, kid in enumerate(order, 1):
        br, dr = (bm.index(kid) + 1 if kid in bm else None), (dense.index(kid) + 1 if kid in dense else None)
        record['rrf'].append({'kegg_id': kid, 'rank': i, 'score': (1 / (60 + br) if br else 0) + (1 / (60 + dr) if dr else 0),
                              'bm25_rank': br, 'dense_rank': dr})
    record['query_hashes']['query_record_sha256'] = digest(record['query'])
    return record


def persistence_probe(directory):
    from runner import no_evaluation_data
    resources = prediction_resources(load_json(audit.EVIDENCE / 'cpu_parity.json')['resource_manifest'])
    record = full_fixture()
    proof = checkpoint(directory, 1, record)
    loaded = read_checkpoints(directory, [record['reaction_id']])
    check(digest(loaded) == digest([record]), 'Full synthetic candidate record was not recovered')
    envelope = {'population': [record['reaction_id']], 'reactions': loaded, 'resources': resources,
                'status': 'complete', 'approval_sha256': 'software-only', 'selection_handoff_authorized': False,
                'generative_calls': 0, 'software_only': True}
    no_evaluation_data(envelope)
    frozen = seal('reactions_frozen', MODEL_SHA256, envelope, parent_sha256='a' * 64, algorithm_sha256='b' * 64)
    path = directory / 'software-only-frozen.json'
    write_new(path, frozen)
    sha = file_sha(path)
    restored, data = read_frozen(path, model_sha256=MODEL_SHA256, algorithm_sha256='b' * 64,
                               parent_sha256='a' * 64, serialized_sha256=sha)
    check(restored == frozen and data == envelope, 'Software-only final artifact roundtrip mismatch')
    induced = False
    try:
        seal('reactions_frozen', MODEL_SHA256, envelope | {'reference_runtime': {}})
    except ValueError:
        induced = True
    check(induced and read_checkpoints(directory, [record['reaction_id']]) == loaded, 'Completed candidates did not survive induced sealing failure')
    return {'software_only': True, 'biological_retrieval_calls': 0, 'bm25_candidates': len(record['bm25']),
        'dense_candidates': len(record['dense']), 'fused_union_candidates': len(record['rrf']), 'selection_candidates': 10,
        'full_arrays_scores_provenance_roundtrip': True, 'checkpoint_proof': proof,
        'artifact_seal': restored['sha256'], 'artifact_serialized_sha256': sha,
        'independent_readback_validated': True, 'induced_final_sealing_failure': induced,
        'completed_checkpoints_survived': True}


def fresh_parity():
    import numpy as np
    import prompt11_run as run
    from core.reaction import retrieval
    start = perf_counter()
    preservation()
    with audit.retrieval_only():
        resources = audit.source_resources()
        old = load_json(audit.EVIDENCE / 'cpu_parity.json')
        run.require_parity(old)
        check(resources == old['resource_manifest'], 'Runtime/resources changed since current matrix generation')
        audit.configure_cpu()
        worker, initialization = run.cached_worker(resources)
        fixture = load_json(audit.ENCODER / 'inference_fixture.json')
        vectors = worker.encode([d['text'] for d in fixture['documents']])
        queries = worker.encode(fixture['queries'])
        ids = [d['id'] for d in fixture['documents']]
        ranks = [[ids[i] for i in sorted(range(len(ids)), key=lambda i: (-float((vectors @ v)[i]), ids[i]))] for v in queries]
        toy = ranks == fixture['expected_rankings']
        archive = audit.REFERENCE / 'production_top100.npz'
        check(file_sha(archive) == old['reference_top100_sha256'], 'Existing parity archive changed')
        z = np.load(archive, allow_pickle=False)
        may = [json.loads(line) for line in (audit.REFERENCE / '_cache/may_public_reaction_evidence.jsonl').read_text(encoding='utf-8').splitlines()]
        lookup = {tuple(key): i for i, key in enumerate(z['keys']) if key[0] == 'May-Sershen'}
        check(len(lookup) == len(may) == 22 and z['ids'].tolist() == worker.ids, 'Parity fixture membership mismatch')
        matches, details = Counter(), []
        for row in may:
            current = audit.components(worker, row['query_enrichment']['bm25_query'], row['query_enrichment']['dense_query'])
            current['rrf'] = retrieval.fusion([current['bm25'], current['dense']], worker.ids)[:100]
            case = {'reaction_id': row['reaction_id']}
            for key in ('bm25', 'dense', 'rrf'):
                target = z['ids'][z[key][lookup[('May-Sershen', row['reaction_id'])]]].tolist()
                case[key + '_membership'] = set(current[key]) == set(target)
                for depth in (10, 100):
                    equal = current[key][:depth] == target[:depth]
                    matches[key + '_top' + str(depth)] += equal
                    case[key + '_top' + str(depth)] = equal
            details.append(case)
        passed = toy and all(matches[k + '_top100'] == 22 for k in ('bm25', 'dense', 'rrf'))
        report = {'passed': passed, 'fixture_passed': toy, 'parity_cases': 22, 'matches': dict(matches),
            'criterion': old['criterion'], 'numerical_tolerance_used': None,
            'resource_manifest': resources, 'current_configuration': worker.provenance,
            'reference_configuration': old['reference_configuration'], 'reference_top100_sha256': file_sha(archive),
            'matrix_sha256': initialization['fresh_matrix_sha256'], 'current_runtime_matrix_reused_unchanged': True,
            'matrix_reencoded': False, 'initialization': initialization, 'total_seconds': perf_counter() - start,
            'generative_calls': 0, 'cook_retrieval_calls': 0, 'details_sha256': digest(details),
            'score_comparison': 'Exact ranked IDs match; historical full dense score arrays unavailable. No numerical tolerance introduced.'}
        write_new(PRIVATE / 'parity-details.private.json', details)
        write_new(PARITY, report)
        run.require_parity(report)
    preservation()
    print(json.dumps({'parity_passed': passed, 'matches': dict(matches), 'seconds': report['total_seconds']}))


def bind_regression():
    suite = ET.parse(EVIDENCE / 'regression.xml').getroot().find('testsuite').attrib
    check(int(suite['failures']) == int(suite['errors']) == 0 and int(suite['skipped']) == 3, 'Full regression not successful')
    token_log = PRIVATE / 'identity-tests.private.log'
    raw_log = token_log.read_bytes()
    contents = raw_log.decode('utf-16' if raw_log.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8')
    check('Ran 5 tests' in contents and 'OK' in contents.splitlines() and 'FAILED' not in contents, 'Opt-in identity regression missing')
    probe = persistence_probe(PRIVATE / 'persistence-probe-final')
    report = {'main_suite': dict(suite), 'main_junit_sha256': file_sha(EVIDENCE / 'regression.xml'),
        'optin_passed': 5, 'optin_additional_unique': 2, 'optin_private_log_sha256': file_sha(token_log),
        'unique_passed': int(suite['tests']) - int(suite['skipped']) + 2,
        'persistence_probe': probe,
        'test_sha256': {name: file_sha(HERE / name) for name in ('test_prompt11.py', 'test_prompt11_recovery.py', 'test_prompt11r.py')},
        'persistence_source_sha256': file_sha(HERE / 'prompt11_recovery.py'), 'run_source_sha256': file_sha(HERE / 'prompt11_run.py'),
        'orchestration_sha256': file_sha(__file__)}
    write_new(REGRESSION, report)
    print(json.dumps({'unique_tests_passed': report['unique_passed'], 'persistence_probe': probe}, indent=2))


def gates(resources):
    preservation()
    import prompt11_run as run
    parity = load_json(PARITY)
    run.require_parity(parity)
    check(parity['resource_manifest'] == resources, 'Fresh parity resource identity drift')
    tests = load_json(REGRESSION)
    check(file_sha(EVIDENCE / 'regression.xml') == tests['main_junit_sha256'], 'Regression evidence changed')
    check(all(file_sha(HERE / n) == sha for n, sha in tests['test_sha256'].items()), 'Test source changed after regression')
    check(file_sha(HERE / 'prompt11_recovery.py') == tests['persistence_source_sha256']
          and file_sha(HERE / 'prompt11_run.py') == tests['run_source_sha256']
          and file_sha(__file__) == tests['orchestration_sha256'], 'Persistence implementation changed after regression')
    check(tests['persistence_probe']['completed_checkpoints_survived'], 'Persistence roundtrip missing')
    return {'regression_sha256': file_sha(REGRESSION), 'fresh_parity_sha256': file_sha(PARITY),
            'protected_inventory_sha256': digest(protected()), 'protected_files': len(protected())}


if __name__ == '__main__':
    audit.setup()
    check(len(sys.argv) == 2 and sys.argv[1] in ('--verify-parents', '--parity', '--bind-regression'), 'Explicit preparation mode required')
    {'--verify-parents': verify_parents, '--parity': fresh_parity, '--bind-regression': bind_regression}[sys.argv[1]]()
