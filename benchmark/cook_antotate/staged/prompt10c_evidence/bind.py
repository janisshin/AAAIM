"""Verify fresh software/production gates and bind the user-approved qualifier run."""
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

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
    manifest = json.loads((HERE / 'preflight.json').read_text(encoding='utf-8-sig'))
    suites = ET.parse(HERE / 'regression.xml').getroot().findall('testsuite')
    tests = {k: sum(int(s.get(k, 0)) for s in suites) for k in ('tests', 'failures', 'errors', 'skipped')}
    assert tests == {'tests': 83, 'failures': 0, 'errors': 0, 'skipped': 2}
    raw = (HERE / 'identity_optin_tests.log').read_bytes()
    text = raw.decode('utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
    assert 'Ran 5 tests' in text and '\nOK' in text
    assert manifest['config'] == q.CONFIG
    assert [b['input_tokens'] for b in manifest['batches']] == [2699, 2173]
    assert [b['groups'] for b in manifest['batches']] == [30, 24]
    assert [b['combined_budget'] for b in manifest['batches']] == [6795, 6269]
    assert manifest['deterministic_qualifiers'] == 0 and manifest['modeled_groups'] == 54
    assert all(file_sha(STAGE / p) == value for p, value in manifest['code_sha256'].items())
    assert digest(q.protected()) == manifest['protected_before_sha256']
    q.verify_parents()
    assert not q.MANIFEST.exists() and not q.APPROVAL.exists() and not q.RUN.exists()
    write_new(q.MANIFEST, manifest)
    verification = {'date_local': '2026-12-05', 'bound_utc': datetime.now(timezone.utc).isoformat(),
                    'starting_commit': '83e54fef2c8c9bd11fccb831b87c96c234ead38d',
                    'authorization': 'User Prompt 10C: formal low-effort 30+24 qualifier inference after passing gates',
                    'libsbml': metadata.version('python-libsbml'),
                    'native_sha256': '15f32998ec7285320b06d031be7586f969a78a22b2d5ede1161401e3837dd62a',
                    'identity_parent': q.PARENT, 'identity_parent_serialized_sha256': q.PARENT_BYTES,
                    'other_parent_fingerprints': manifest['prior_parent_fingerprints'],
                    'population': {'all_species': 101, 'supported': 54, 'unresolved': 2, 'no_provisional': 45,
                                   'supported_qwen_origin': 43, 'supported_bypass_origin': 11},
                    'full_regression': tests, 'passed': 81, 'identity_optin_passed': 5, 'unique_tests_passed': 83,
                    'runtime_manifest_sha256': file_sha(STAGE / 'qwen_runtime.json'),
                    'checkpoint_manifest_sha256': file_sha(STAGE / 'qwen_checkpoint.json'),
                    'production_qualifier_sha256': file_sha(REPO / 'core/qualifier_workflow.py'),
                    'preflight_sha256': file_sha(HERE / 'preflight.json'),
                    'configuration_serialized_sha256': file_sha(q.MANIFEST), 'configuration_canonical_sha256': digest(manifest),
                    'prior_artifact_inventory_sha256': manifest['protected_before_sha256'],
                    'prior_artifact_inventory_count': manifest['protected_before_count'],
                    'execution_context': 'Same primary aaaim interpreter, outside agent sandbox for isolated LLGuidance access',
                    'package_or_environment_changes': False, 'preflight_model_generations': 0,
                    'high_effort_inference_authorized': False, 'reaction_execution_authorized': False,
                    'handoff_authorized': False}
    write_new(HERE / 'verification.json', verification)
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()
