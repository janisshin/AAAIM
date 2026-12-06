"""Prompt 11-R approved persistence helpers; no retrieval execution entry point."""
from copy import deepcopy
import difflib
import hashlib
import math

from runner import no_evaluation_data, digest, file_sha, write_new, validate
from audit_normalization import check, load_json

CURRENT_RESOURCE_KEYS = ('selected_method', 'case_configuration', 'catalog_sha256', 'archive_sha256',
    'encoder_manifest_sha256', 'encoder_files', 'chemical_resources', 'source_sha256', 'runtime', 'selected_method_sha256')


def prediction_resources(resources):
    """Keep historical CPU comparison metadata in the separate parity report."""
    check(set(resources) == set(CURRENT_RESOURCE_KEYS) | {'reference_runtime'}, 'Unexpected resource schema')
    result = {key: deepcopy(resources[key]) for key in CURRENT_RESOURCE_KEYS}
    no_evaluation_data(result)
    return result


def checkpoint(directory, ordinal, record):
    """Exclusive, immediate per-reaction persistence before final aggregation."""
    no_evaluation_data(record)
    validate_record(record)
    path = directory / 'reaction-checkpoints' / f'{ordinal:03d}.json'
    write_new(path, record)
    check(digest(load_json(path)) == digest(record), 'Checkpoint serialization mismatch')
    proof = {'ordinal': ordinal, 'record_sha256': digest(record), 'serialized_sha256': file_sha(path)}
    write_new(path.with_suffix('.proof.json'), proof)
    check(hashlib.sha256(path.read_bytes()).hexdigest() == proof['serialized_sha256'], 'Independent checkpoint checksum mismatch')
    return proof


def validate_record(record):
    """Validate persisted arrays/provenance, without invoking a retriever."""
    from core.reaction.grounded import VISIBLE_FIELDS, validate_evidence
    no_evaluation_data(record)
    check(record['status'].startswith('successful_'), 'Only completed successful results may be checkpointed')
    components = {}
    for key in ('bm25', 'dense', 'rrf'):
        rows = record[key]
        check([r['rank'] for r in rows] == list(range(1, len(rows) + 1)), 'Invalid persisted ranks')
        check(len({r['kegg_id'] for r in rows}) == len(rows), 'Duplicate persisted candidate')
        check(all(isinstance(r['score'], (float, int)) and math.isfinite(r['score']) for r in rows), 'Nonfinite candidate score')
        check(rows == sorted(rows, key=lambda r: (-r['score'], r['kegg_id'])), 'Persisted candidate order mismatch')
        if key != 'rrf':
            check(len(rows) <= 100, 'Component depth exceeded')
        components[key] = {r['kegg_id']: r for r in rows}
    bm, dense, fused = (components[k] for k in ('bm25', 'dense', 'rrf'))
    check(set(fused) == set(bm) | set(dense), 'Incomplete fused candidate union')
    for kid, row in fused.items():
        br = bm[kid]['rank'] if kid in bm else None
        dr = dense[kid]['rank'] if kid in dense else None
        check((row['bm25_rank'], row['dense_rank']) == (br, dr), 'Component provenance mismatch')
        score = (1 / (60 + br) if br else 0) + (1 / (60 + dr) if dr else 0)
        check(row['score'] == score, 'RRF score provenance mismatch')
    evidence = record['selection_candidates']
    check([e['kegg_id'] for e in evidence] == [r['kegg_id'] for r in record['rrf'][:10]], 'Final candidate membership/order mismatch')
    check(len(evidence) <= 10 and all(set(VISIBLE_FIELDS) <= set(e) for e in evidence), 'Incomplete persisted catalog evidence')
    for i, row in enumerate(evidence, 1):
        r = fused[row['kegg_id']]
        check(row['fused_rank'] == i and row['evidence_id'] == f'E{i:02d}'
              and row['bm25_rank'] == r['bm25_rank'] and row['trained_biencoder_rank'] == r['dense_rank']
              and row['fused_score'] == round(r['score'], 12), 'Final candidate score/rank provenance mismatch')
    if len(evidence) == 10:
        validate_evidence(evidence)
    expected_status = ('successful_with_candidates' if len(evidence) == 10 else
                       'successful_with_short_list' if evidence else 'successful_with_no_candidates')
    check(record['status'] == expected_status, 'Persisted result status mismatch')
    if 'query_hashes' in record:
        check(digest(record['query']) == record['query_hashes']['query_record_sha256'], 'Persisted query digest mismatch')
    return True


def read_checkpoints(directory, population):
    result = []
    root = directory / 'reaction-checkpoints'
    expected = {name for i in range(1, len(population) + 1) for name in (f'{i:03d}.json', f'{i:03d}.proof.json')}
    check({p.name for p in root.glob('*.json')} == expected, 'Checkpoint population incomplete or unexpected')
    for ordinal, sid in enumerate(population, 1):
        path = root / f'{ordinal:03d}.json'
        proof = load_json(path.with_suffix('.proof.json'))
        check(proof['ordinal'] == ordinal and file_sha(path) == proof['serialized_sha256'], 'Checkpoint serialized checksum mismatch')
        record = load_json(path)
        check(record['reaction_id'] == sid and digest(record) == proof['record_sha256'], 'Checkpoint identity/canonical digest mismatch')
        validate_record(record)
        result.append(record)
    return result


def read_frozen(path, *, model_sha256, algorithm_sha256, parent_sha256, serialized_sha256):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == serialized_sha256, 'Independent frozen checksum mismatch')
    artifact = load_json(path)
    payload = validate(artifact, 'reactions_frozen', model_sha256, algorithm_sha256)
    check(artifact['parent_sha256'] == parent_sha256, 'Frozen parent lineage mismatch')
    check(payload['population'] == [r['reaction_id'] for r in payload['reactions']], 'Frozen population/order mismatch')
    for record in payload['reactions']:
        validate_record(record)
    return artifact, payload


def proposal(source):
    """Generate a reviewable patch without applying it to the executed adapter."""
    changes = [
        ("from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, seal, validate, write_new",
         "from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, seal, validate, write_new, no_evaluation_data\nfrom prompt11_recovery import prediction_resources, checkpoint"),
        ("RUN = HERE / '_runs/prompt11-reaction-retrieval'", "RUN = HERE / '_runs/prompt11-reaction-retrieval-recovery-v1'"),
        ("APPROVAL = HERE / '_approvals/reaction-retrieval.prompt11.json'", "APPROVAL = HERE / '_approvals/prompt11-recovery-v1.reaction-retrieval.json'"),
        ("MANIFEST = HERE / 'prompt11_retrieval_config.json'", "MANIFEST = HERE / 'prompt11_retrieval_recovery_v1_config.json'"),
        ("QUERY_DIR = HERE / '_runs/prompt11-query-preflight'", "QUERY_DIR = HERE / '_runs/prompt11-query-preflight-recovery-v1'"),
        ("            resources = audit.source_resources()", "            resources = audit.source_resources()\n            current_resources = prediction_resources(resources)"),
        ("'prompt11_handoff.py', 'test_prompt11.py')", "'prompt11_handoff.py', 'test_prompt11.py', 'prompt11_recovery.py', 'test_prompt11_recovery.py')"),
        ("audit.EVIDENCE / 'retrieval_preflight.json'", "audit.EVIDENCE / 'retrieval_recovery_v1_preflight.json'"),
        ("            complete = True", "            no_evaluation_data({'resources': current_resources, 'reactions': records})\n            complete = True"),
        ("            for record in records:", "            for ordinal, record in enumerate(records, 1):"),
        ("                    journal('reaction_completed',", "                    journal('reaction_checkpoint', **checkpoint(RUN, ordinal, record))\n                    journal('reaction_completed',"),
        ("'resources': resources, 'initialization': initialization", "'resources': current_resources, 'initialization': initialization"),
    ]
    result = source
    for old, new in changes:
        check(result.count(old) == 1, 'Recovery proposal source drift: ' + old)
        result = result.replace(old, new)
    return result, ''.join(difflib.unified_diff(source.splitlines(True), result.splitlines(True),
        fromfile='a/benchmark/cook_antotate/staged/prompt11_run.py', tofile='b/benchmark/cook_antotate/staged/prompt11_run.py'))


if __name__ == '__main__':
    import sys
    from runner import HERE
    check(sys.argv[1:] == ['--write-proposal'], 'Only --write-proposal is supported; no retrieval entry point')
    _, patch = proposal((HERE / 'prompt11_run.py').read_text(encoding='utf-8'))
    (HERE / 'prompt11_recovery_proposal.patch').write_text(patch, encoding='utf-8', newline='\n')
