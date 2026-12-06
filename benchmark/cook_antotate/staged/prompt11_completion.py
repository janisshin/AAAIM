"""Verify the stopped Prompt 11 checkpoint; never executes retrieval or inference."""
import json
import platform
import struct
import sys
import xml.etree.ElementTree as ET

from audit_normalization import check, load_json
import prompt11_handoff as handoff
import prompt11_retrieval as audit
import prompt11_run as run
from runner import HERE, REPO, digest, file_sha, write_new


def main():
    audit.setup()
    before = handoff.protected()
    with audit.retrieval_only():
        _, _, doc, _ = handoff.source()
        parent, data = handoff.load_handoff()
        handoff.evidence_check(doc.getModel(), data)
        resources = audit.source_resources()
    manifest = load_json(run.MANIFEST)
    failure = load_json(audit.EVIDENCE / 'failure_results.json')
    check(resources == manifest['resource_identity'], 'Resource/runtime changed since formal attempt')
    check(digest(before) == manifest['prior_inventory_sha256'] == failure['prior_inventory_sha256'], 'Prior file inventory changed')
    check(all(file_sha(HERE / p) == sha for p, sha in manifest['code_sha256'].items()), 'Executed adapter/test bytes changed')
    check(file_sha(run.RUN / 'journal.jsonl') == failure['retrieval_journal_sha256'], 'Original journal changed')
    check(not run.OUT.exists() and not (HERE / '_runs/prompt11-reaction-retrieval-recovery-v1').exists(), 'Unexpected reaction freeze or recovery attempt')
    check(load_json(audit.EVIDENCE / 'cpu_parity.json')['passed'], 'Parity failed')
    main_suite = ET.parse(audit.EVIDENCE / 'regression.xml').getroot().find('testsuite').attrib
    recovery_suite = ET.parse(audit.EVIDENCE / 'recovery-tests.xml').getroot().find('testsuite').attrib
    check((int(main_suite['tests']), int(main_suite['failures']), int(main_suite['errors']), int(main_suite['skipped'])) == (212, 0, 0, 3), 'Main test outcome drift')
    check((int(recovery_suite['tests']), int(recovery_suite['failures']), int(recovery_suite['errors'])) == (5, 0, 0), 'Recovery test outcome drift')
    import libsbml
    report = {'status': 'incomplete_waiting_for_explicit_persistence_recovery_approval',
        'python': {'version': platform.python_version(), 'architecture_bits': struct.calcsize('P') * 8,
                   'machine': platform.machine(), 'interpreter': str(sys.executable)},
        'libsbml_version': libsbml.getLibSBMLDottedVersion(),
        's001_population': {'species': 101, 'reactions': 94, 'compartments': 1},
        'prior_files_unchanged': len(before), 'prior_inventory_sha256': digest(before),
        'handoff_seal': parent['sha256'], 'handoff_serialized_sha256': file_sha(handoff.OUT),
        'formal_attempt_count': 1, 'formal_reactions_journaled': 94, 'reaction_freeze_exists': False,
        'reaction_seal': None, 'reaction_serialized_sha256': None,
        'original_journal_sha256': file_sha(run.RUN / 'journal.jsonl'),
        'retrieval_contract_sha256': digest(manifest), 'resources_runtime_unchanged': True,
        'main_regression': {'passed': 209, 'skipped': 3, 'junit_sha256': file_sha(audit.EVIDENCE / 'regression.xml')},
        'identity_optin': {'passed': 5, 'additional_unique_cases': 2, 'command': 'test_prompt10b_identity.py --archived-grammar -v'},
        'final_prompt11_retest': {'passed': 21, 'additional_unique_cases': 0},
        'recovery_regression': {'passed': 5, 'junit_sha256': file_sha(audit.EVIDENCE / 'recovery-tests.xml')},
        'unique_passed_tests': 216, 'recovery_applied': False, 'recovery_attempts': 0,
        'recovery_proposal_sha256': file_sha(HERE / 'prompt11_recovery_proposal.patch'),
        'generative_calls': 0, 'qwen_weights_loaded': False, 'selection_executed': False,
        'production_source_changed': False, 'recovery_approval_required': True,
        'completion_source_sha256': file_sha(__file__)}
    check(handoff.protected() == before, 'Verification mutated prior artifacts')
    write_new(audit.EVIDENCE / 'completion.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
