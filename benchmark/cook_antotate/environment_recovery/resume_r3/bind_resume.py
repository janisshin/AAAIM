"""Bind the approved unchanged identity run only after fresh checks pass."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1] / 'staged'
REPO = HERE.parents[3]
PRIMARY = HERE.parents[6]
assert Path(sys.executable).resolve() == (PRIMARY / 'aaaim/Scripts/python.exe').resolve()
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(REPO))
from prompt10b_identity import CONFIG, EXPECTED, MANIFEST, protected, verify_inputs, RUN, APPROVAL
from runner import digest, file_sha, write_new


def main():
    preflight = json.loads((HERE / 'fresh_production_preflight.json').read_text(encoding='utf-8-sig'))
    assert preflight['config'] == CONFIG
    assert [b['input_tokens'] for b in preflight['batches']] == EXPECTED
    assert [b['units'] for b in preflight['batches']] == [5] * 9 + [1]
    assert max(b['combined_budget'] for b in preflight['batches']) == 7323
    assert all(b['max_output_tokens'] == 4096 and b['context_headroom'] >= 869 for b in preflight['batches'])
    suites = ET.parse(HERE / 'staged_regression_outside.xml').getroot().findall('testsuite')
    counts = {k: sum(int(s.get(k, 0)) for s in suites) for k in ('tests', 'failures', 'errors', 'skipped')}
    assert counts == {'tests': 60, 'failures': 0, 'errors': 0, 'skipped': 2}
    raw = (HERE / 'prompt10b_optin_tests.log').read_bytes()
    optin = raw.decode('utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
    assert 'Ran 5 tests' in optin and '\nOK' in optin
    baseline = json.loads((STAGE / '_runs/prompt10br3-checks/protected-before.private.json').read_text())
    assert protected() == baseline
    all_prior = json.loads((STAGE / '_runs/prompt10br3-checks/all-prior-before.private.json').read_text())
    assert all(file_sha(Path(p)) == value for p, value in all_prior.items())
    verify_inputs()
    assert not MANIFEST.exists() and not RUN.exists() and not APPROVAL.exists()
    write_new(MANIFEST, preflight)
    result = {'bound_utc': datetime.now(timezone.utc).isoformat(),
              'authorization': 'User Prompt 10B-R3 resumes the unchanged approved identity-only configuration after verification',
              'fresh_production_context': 'pass; real S001 context, original scientific prompts, exact ordered units, both schemas and LLGuidance probes',
              'preflight_sha256': file_sha(HERE / 'fresh_production_preflight.json'),
              'manifest_sha256': file_sha(MANIFEST), 'manifest_canonical_sha256': digest(preflight),
              'full_suite': counts, 'full_suite_passed': 58, 'optin_prompt10b': {'tests': 5, 'passed': 5},
              'unique_tests_passed_across_both_runs': 60, 'prior_artifacts_preserved': len(all_prior),
              'sandbox_attempt': {'passed': 53, 'skipped': 2, 'errors': 5,
                                  'cause': 'Sandbox denied reading isolated LLGuidance METADATA; unchanged installation passes outside sandbox'},
              'execution_context': 'Same primary aaaim interpreter outside agent sandbox; no UAC, ACL or package changes',
              'pre_generation_model_requests': 0, 'qualifier_inference_authorized': False, 'reaction_inference_authorized': False}
    write_new(HERE / 'resume_gate.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
