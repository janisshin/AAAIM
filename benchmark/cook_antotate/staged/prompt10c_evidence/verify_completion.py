"""Read-only post-freeze consistency and prior-artifact verification."""
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
REPO = STAGE.parents[2]
PRIMARY = REPO.parents[2]
assert Path(sys.executable).resolve() == (PRIMARY / 'aaaim/Scripts/python.exe').resolve()
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(REPO))
import prompt10c_qualifiers as q
from runner import digest, file_sha, write_new


def main():
    manifest = q.load_json(q.MANIFEST)
    proof = q.load_json(q.RUN / 'freeze-proof.json')
    _, _, parent = q.verify_parents()
    assert digest(q.protected()) == manifest['protected_before_sha256'] == proof['protected_before_sha256']
    assert len(q.protected()) == manifest['protected_before_count'] == proof['prior_artifacts_preserved']
    for name, value in manifest['code_sha256'].items():
        assert file_sha(STAGE / name) == value
    assert file_sha(REPO / 'core/qualifier_workflow.py') == manifest['production_qualifier_sha256']
    data = q.load_json(q.OUT)['payload']
    assert list(data['entities']) == data['population'] == parent['population']
    assert all(all(data['entities'][sid][k] == value for k, value in old.items()) for sid, old in parent['entities'].items())
    assert all(not row['accepted_annotation'] and not row['handoff_authorized'] for row in data['entities'].values())
    calls = data['logical_attempts']
    assert sum(not c['repair'] for c in calls) == 2 and len(calls) <= 4
    assert all(sum(c['repair'] for c in calls if c['batch'] == batch) <= 1 for batch in (1, 2))
    assert all(g['logical_stage'] == 'qualifier_assignment' and g['revision'] == q.REVISION for g in data['generation_attempts'])
    assert all(c['combined_budget'] <= 8192 for c in calls if c['generation_attempt'] is not None)
    with (q.RUN / 'qualifier-review.csv').open(encoding='utf-8-sig', newline='') as stream:
        assert [row['id'] for row in csv.DictReader(stream)] == parent['population']
    journal = [json.loads(s) for s in (q.RUN / 'journal.jsonl').read_text(encoding='utf-8').splitlines()]
    assert next(e for e in journal if e['event'] == 'load_start')['memory']['free'] >= 6144
    # No production source or approved old scientific implementation was changed.
    assert not subprocess.check_output(['git', 'diff', '83e54fe', '--', 'core', 'utils',
        'benchmark/cook_antotate/staged/local_qwen.py', 'benchmark/cook_antotate/staged/prompt10b_identity.py',
        'benchmark/cook_antotate/staged/qwen_runtime.json', 'benchmark/cook_antotate/staged/qwen_checkpoint.json'], cwd=REPO)
    result = {'verified_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'qualifier_assessment_complete_no_handoff_or_reaction_execution',
              'prior_artifacts_preserved': len(q.protected()),
              'all_parent_identity_fields_unchanged': True, 'production_source_unchanged': True,
              'configuration_canonical_sha256': digest(manifest), 'configuration_serialized_sha256': file_sha(q.MANIFEST),
              'approval_serialized_sha256': file_sha(q.APPROVAL), 'journal_sha256': file_sha(q.RUN / 'journal.jsonl'),
              'freeze': proof, 'population': dict(Counter(r['qualifier_status'] for r in data['entities'].values())),
              'formal_generation_count': len(data['generation_attempts']), 'pre_load_free_mib': next(e for e in journal if e['event'] == 'load_start')['memory']['free'],
              'high_effort_inference': False, 'primary_partial_acceptance': False,
              'reaction_execution': False, 'handoff_authorized': False}
    write_new(HERE / 'completion.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
