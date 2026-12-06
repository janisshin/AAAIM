"""Proposed recovery persistence helpers. No retrieval or execution entry point.

These helpers are tested with synthetic records only. Applying the associated
patch and running a second Cook retrieval attempt require explicit approval.
"""
from copy import deepcopy
import difflib

from runner import no_evaluation_data, digest, file_sha, write_new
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
    path = directory / 'reaction-checkpoints' / f'{ordinal:03d}.json'
    write_new(path, record)
    check(digest(load_json(path)) == digest(record), 'Checkpoint serialization mismatch')
    return {'ordinal': ordinal, 'record_sha256': digest(record), 'serialized_sha256': file_sha(path)}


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
