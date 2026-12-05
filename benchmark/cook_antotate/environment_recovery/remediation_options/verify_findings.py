"""Check diagnostic consistency and protected Git paths; no native/model imports."""
from datetime import datetime, timezone
import json
import subprocess

from audit_pypi import HERE, PRIMARY, sha


def read(name):
    return json.loads((HERE / name).read_text(encoding='utf-8-sig'))


def main():
    pypi, conda, signatures = read('pypi_artifact_audit.json'), read('conda_artifact_audit.json'), read('authenticode_audit.json')
    assert [r['version'] for r in pypi['releases']] == ['5.21.1', '5.21.2', '5.22.0']
    assert len(conda['packages']) == 5 and len(signatures) == 8
    natives = [n for r in pypi['releases'] + conda['packages'] for n in r['native_files']]
    assert len(natives) == 8 and all(n['machine'] == '0x8664' for n in natives)
    assert all(not n['embedded_certificate_present'] and n['certificate_table_bytes'] == 0 for n in natives)
    assert all(s['status'] == 'NotSigned' and s['signer_subject'] is None for s in signatures)
    assert {s['native_sha256'] for s in signatures} == {n['sha256'] for n in natives}
    for n in natives:
        assert sha((HERE / n['diagnostic_path']).read_bytes()) == n['sha256']
    installed = PRIMARY / 'aaaim/Lib/site-packages/libsbml/_libsbml.cp312-win_amd64.pyd'
    assert sha(installed.read_bytes()) == pypi['releases'][0]['native_files'][0]['sha256']
    worktree = HERE.parents[3]
    changed = subprocess.check_output(['git', 'diff', '--name-only', 'e3bea6e', '--'], cwd=worktree).decode().splitlines()
    allowed_docs = {'benchmark/cook_antotate/roadmap.md', 'benchmark/cook_antotate/staged/identity_support_report.md',
                    'benchmark/cook_antotate/environment_recovery/report.md',
                    'benchmark/cook_antotate/environment_recovery/policy_report.md'}
    assert all(p in allowed_docs or p.startswith('benchmark/cook_antotate/environment_recovery/remediation_options/') for p in changed), changed
    ignored = subprocess.run(['git', 'check-ignore', str(HERE / natives[0]['diagnostic_path'])],
                             cwd=worktree, capture_output=True, check=True)
    assert ignored.stdout
    draft = (HERE / 'submission_draft.md').read_text(encoding='utf-8')
    proposed = '\n'.join(line[2:] for line in draft.splitlines() if line.startswith('> '))
    assert len(proposed) < 1900, len(proposed)
    result = {'collected_utc': datetime.now(timezone.utc).isoformat(),
              'artifact_and_signature_consistency': 'pass', 'inspected_unsigned_extensions': 8,
              'installed_native_matches_official_pypi_5211': True,
              'tracked_scientific_code_inputs_configs_frozen_artifacts_unchanged_from': 'e3bea6e',
              'distribution_archives_ignored': True, 'submission_draft_characters': len(proposed),
              'native_or_model_execution': False, 'remediation_implemented': False,
              'evidence_sha256': {n: sha((HERE / n).read_bytes()) for n in [
                  'pypi_artifact_audit.json', 'conda_artifact_audit.json', 'authenticode_audit.json',
                  'channel_survey.json', 'github_release_survey.json', 'host_readiness.json']}}
    (HERE / 'verification.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
