"""Prompt 12B: frozen-evidence-only grounded selection, with no retrieval path."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch
import xml.etree.ElementTree as ET

from audit_normalization import check, load_json
from local_qwen import MODEL, REVISION, Journal, QwenSession, offline
import prompt12a as a
from prompt12a_support_probe import positional_support_schema
from prompt12a_persistence import request_binding, write_exclusive
from prompt12b_persistence import SelectionCheckpoints
from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, write_new

START = '33dd192b45191fecb0ab8492cb74cf9dda8517e0'
PRIVATE = HERE / '_prompt12b_private'
RUN = PRIVATE / 'formal'
EVIDENCE = HERE / 'prompt12b_evidence'
APPROVAL = PRIVATE / 'approval.json'
FINAL = RUN / 'reaction-selection-frozen.json'
CONFIG = deepcopy(a.CONFIG) | {'execution_authorized': True, 'authorization': 'Prompt 12B',
    'grammar': 'candidate-specific-positional-support',
    'interruption_policy': {'completed': 'never_regenerate', 'interrupted': 'separate_approval_required',
                            'untouched': 'continuation_authorized_after_verified_resolution',
                            'persisted_raw': 'recover_without_inference', 'final_seal': 'reaggregate_without_inference'}}


class TimedSession(QwenSession):
    def encode(self, *args, **kwargs):
        start = perf_counter()
        result = super().encode(*args, **kwargs)
        self.encoding_seconds = perf_counter() - start
        return result

    def matcher(self, *args, **kwargs):
        start = perf_counter()
        result = super().matcher(*args, **kwargs)
        self.grammar_seconds = perf_counter() - start
        return result


def setup():
    a.retrieval.audit.setup()


def protected():
    result = a.protected()
    for root in (a.PRIVATE, HERE / 'prompt11r_evidence'):
        for p in root.rglob('*'):
            if p.is_file():
                result[str(p)] = file_sha(p)
    for name in ('prompt12a.py', 'prompt12a_persistence.py', 'prompt12a_support_probe.py', 'local_qwen.py',
                 'prompt12a_results.json', 'prompt12a_positional_support_results.json', 'prompt12a_regression.xml'):
        result[str(HERE / name)] = file_sha(HERE / name)
    return result


def preservation():
    check(load_json(PRIVATE / 'protected-before.json') == protected(), 'Earlier artifacts changed during Prompt 12B')


@contextmanager
def selection_only():
    """Allow local Qwen forward/generation; forbid retrieval, other stages, export."""
    setup()
    from core import annotation_workflow, identity_support, qualifier_workflow, llm_interface
    from core.reaction import grounded, retrieval, species_evidence
    import libsbml
    def forbidden(*args, **kwargs):
        raise PermissionError('Prompt 12B forbids retrieval, species re-execution, external transport and model export')
    with offline(), ExitStack() as stack:
        for module, names in (
            (retrieval, ('load_retriever', 'load_encoder')),
            (retrieval.ReactionRetriever, ('__init__', 'retrieve', 'encode', 'dense_ranking')),
            (retrieval.BM25, ('rank',)),
            (species_evidence, ('build_queries',)),
            (grounded, ('build_queries', 'load_retriever', 'execute_payload', 'annotate_grounded')),
            (annotation_workflow, ('annotate_model', 'annotate_single_model', 'rank_species_annotations_with_llm')),
            (identity_support, ('assess_species_identity_support',)),
            (qualifier_workflow, ('predict_species_qualifiers',)),
            (llm_interface, ('query_llm', 'query_llm_message')),
            (QwenSession, ('species',)),
            (libsbml, ('writeSBMLToFile',))):
            for name in names:
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, forbidden))
        yield


def source_hashes():
    names = ('prompt12b.py', 'prompt12b_persistence.py', 'test_prompt12b.py', 'local_qwen.py',
             'prompt12a.py', 'prompt12a_persistence.py', 'prompt12a_support_probe.py')
    return {n: file_sha(HERE / n) for n in names}


def fresh_requests(session, rows, *, grammar=False):
    old = load_json(a.PRIVATE / 'sizing.private.json')
    expected = load_json(a.REPORT)
    private, sizes, hashes, outcomes = [], [], [], Counter()
    for ordinal, (row, previous) in enumerate(zip(rows, old, strict=True), 1):
        messages, original, _, _ = a.transport(row)
        evidence = row['selection_candidates']
        spec = positional_support_schema(original, evidence)
        rendered, _, count = session.encode(messages, a.OUTPUT)
        binding = request_binding(reaction_id=row['reaction_id'], messages=messages, rendered=rendered,
            original=original, candidates=evidence, input_tokens=count, candidate_schema=spec)
        check(all(binding[k] == previous[k] for k in ('reaction_id', 'messages_sha256', 'rendered_sha256', 'ordered_evidence_sha256'))
              and count == previous['input'] and binding['original_schema_sha256'] == expected['original_schema_sha256'],
              'Prompt, evidence, original schema or token count differs from Prompt 12A')
        if grammar:
            cases = a.samples(evidence)
            item = cases['missing_selected_support']
            cases['missing_selected_support'] = (item[0], item[1], False, item[3])
            _, result = a.grammar_probe(session, spec, cases, 'B', evidence)
            check(not any(k.startswith(('mask_mismatch:', 'syntax_mask_accepted:')) and v for k, v in result.items()), 'Positional grammar probe discrepancy')
            outcomes.update(result)
        sizes.append({'ordinal': ordinal, 'stratum': row['stratum'], 'input': count,
                      'combined': count + a.OUTPUT, 'headroom': a.CONTEXT - count - a.OUTPUT})
        hashes.append(digest(spec))
        private.append({'binding': binding, 'messages': messages, 'original': original, 'schema': spec,
                        'stratum': row['stratum']})
        if grammar and ordinal % 10 == 0:
            print(json.dumps({'preflight_verified_requests': ordinal}), flush=True)
    check(len(private) == 94 and sum(x['input'] for x in sizes) == 293238
          and max(x['combined'] for x in sizes) == 6864 and min(x['headroom'] for x in sizes) == 1328,
          'Expected complete context sizing changed')
    check(digest(hashes) == load_json(HERE / 'prompt12a_positional_support_results.json')['ordered_schema_digest'], 'Positional schemas differ from Prompt 12A')
    return private, sizes, dict(outcomes)


def prepare():
    setup()
    check(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == START, 'Wrong Prompt 12B starting commit')
    before = protected()
    if (PRIVATE / 'protected-before.json').exists():
        preservation()
    else:
        write_new(PRIVATE / 'protected-before.json', before)
    with selection_only():
        rows, lineage = a.verified()
        session = a.TokenizerOnly(REPO, CONFIG, lambda *args, **kwargs: None, 'reaction_selection')
        session.prepare()
        requests, sizes, grammar = fresh_requests(session, rows, grammar=True)
        check(session.model is None and not session.attempts, 'Preflight invoked inference')
        write_new(PRIVATE / 'requests.private.json', requests)
    report = {'lineage': lineage, 'configuration': CONFIG, 'sizing': sizes, 'total_input_tokens': 293238,
        'maximum_combined': 6864, 'minimum_headroom': 1328, 'requests': 94, 'grammar_probes': grammar,
        'ordered_request_bindings_sha256': digest([r['binding'] for r in requests]),
        'protected_files': len(before), 'protected_inventory_sha256': digest(before),
        'source_sha256': source_hashes(), 'generations': 0, 'weights_loaded': False,
        'qwen_checkpoint_sha256': file_sha(HERE / 'qwen_checkpoint.json'), 'qwen_runtime_sha256': file_sha(HERE / 'qwen_runtime.json')}
    preservation()
    write_new(EVIDENCE / 'preflight.json', report)
    print(json.dumps({'preflight_passed': True, 'requests': 94, 'input_tokens': 293238, 'minimum_headroom': 1328}), flush=True)


def regression_evidence():
    suite = ET.parse(EVIDENCE / 'regression.xml').getroot().find('testsuite').attrib
    check(int(suite['failures']) == int(suite['errors']) == 0, 'Required regression failed')
    log = (PRIVATE / 'identity-tests.private.log').read_text(encoding='utf-8')
    check('Ran 5 tests' in log and '\nOK\n' in log and 'FAILED' not in log, 'Opt-in software identity verification failed')
    report = {'suite': dict(suite), 'junit_sha256': file_sha(EVIDENCE / 'regression.xml'),
        'optin_passed': 5, 'optin_additional_unique': 2,
        'unique_passed': int(suite['tests']) - int(suite['skipped']) + 2,
        'source_sha256': source_hashes(), 'optional_cpu_encoder_and_full_catalog_excluded': True}
    write_new(EVIDENCE / 'regression.json', report)
    print(json.dumps({'unique_passed': report['unique_passed']}))


def contract():
    preflight, regression = load_json(EVIDENCE / 'preflight.json'), load_json(EVIDENCE / 'regression.json')
    check(preflight['source_sha256'] == regression['source_sha256'] == source_hashes(), 'Implementation changed after gates')
    check(file_sha(EVIDENCE / 'regression.xml') == regression['junit_sha256'], 'Test evidence changed')
    requests = load_json(PRIVATE / 'requests.private.json')
    check(digest([r['binding'] for r in requests]) == preflight['ordered_request_bindings_sha256'], 'Prepared requests changed')
    config = CONFIG | {'starting_commit': START, 'source_sha256': source_hashes(),
        'preflight_sha256': file_sha(EVIDENCE / 'preflight.json'), 'regression_sha256': file_sha(EVIDENCE / 'regression.json'),
        's001_sha256': MODEL_SHA256, 'species_handoff': preflight['lineage']['handoff'],
        'model_manifest_sha256': file_sha(HERE / 'qwen_checkpoint.json'), 'runtime_manifest_sha256': file_sha(HERE / 'qwen_runtime.json'),
        'strata': {'biochemical_transformation': 57, 'enzyme_degradation_sink': 37},
        'protected_inventory_sha256': preflight['protected_inventory_sha256']}
    return {'configuration': config, 'retrieval_parent_sha256': a.FROZEN[0], 'retrieval_serialized_sha256': a.FROZEN[1],
            'requests': [r['binding'] for r in requests], 'software_fixture': False}


def bind():
    preservation()
    value = contract()
    write_exclusive(APPROVAL, {'approved': True, 'authorization': 'Prompt 12B', 'contract': value, 'contract_sha256': digest(value)})
    public = deepcopy(value)
    public['requests'] = [{('reaction_id_sha256' if k == 'reaction_id' else k): (digest(v) if k == 'reaction_id' else v)
                           for k, v in r.items()} for r in public['requests']]
    write_new(EVIDENCE / 'approval_manifest.json', {'contract_sha256': digest(value), 'public_contract': public})
    print(json.dumps({'approval_contract': digest(value)}))


def journal_completions():
    """Map WAL-scoped completions to ordinals; never infer a missing response."""
    result = {}
    for path in sorted(RUN.glob('segment-*.jsonl')):
        current = None
        for line in path.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            if item['event'] in {'decoder_integrity_stop', 'transport_integrity_stop'}:
                raise PermissionError('Prior decoder/transport integrity failure requires investigation before further inference')
            if item['event'] == 'request_started':
                current = item['ordinal']
            if item['event'] == 'attempt_complete':
                check(current is not None and current not in result, 'Ambiguous request completion in journal')
                result[current] = {k: v for k, v in item.items() if k != 'event'}
    return result


def execute(*, continuation=False):
    setup()
    preservation()
    value = contract()
    check(load_json(APPROVAL) == {'approved': True, 'authorization': 'Prompt 12B', 'contract': value, 'contract_sha256': digest(value)}, 'Approval mismatch')
    cp = SelectionCheckpoints(RUN, value, create=not continuation)
    segment = 1 + len(list(RUN.glob('segment-*.jsonl')))
    journal = Journal(RUN / f'segment-{segment:02d}.jsonl')
    segment_start = perf_counter()
    with selection_only():
        rows, lineage = a.verified()
        session = TimedSession(REPO, value['configuration'], journal, 'reaction_selection')
        session.prepare()
        requests, _, _ = fresh_requests(session, rows)
        check([r['binding'] for r in requests] == value['requests'], 'Actual execution request differs from approval')
        # Recover classification/proof from verified raw files before any new model call.
        states = []
        pending_journal = journal_completions() if continuation else {}
        for ordinal, request in enumerate(requests, 1):
            raw, raw_proof = cp.raw_paths(ordinal)
            _, response, proof = cp.paths(ordinal)
            if not raw.exists() and ordinal in pending_journal:
                recovered = pending_journal[ordinal]
                check(recovered['messages_sha256'] == request['binding']['messages_sha256']
                      and recovered['schema_sha256'] == request['binding']['candidate_schema_sha256'], 'Journal request identity mismatch')
                recovered['telemetry'] = {'recovered_from_original_journal': True, 'segment': segment}
                cp.save_raw(ordinal, recovered)
                journal('recovered_journal_raw', ordinal=ordinal)
            if raw.exists() and (not response.exists() or not proof.exists()):
                cp.recover(ordinal, request['original'], rows[ordinal-1]['selection_candidates'], request['schema'])
                journal('recovered_existing_raw', ordinal=ordinal)
            states.append(cp.read(ordinal)['status'])
        untouched = [i for i, state in enumerate(states, 1) if state == 'unexecuted']
        journal('segment_start', segment=segment, continuation=continuation, statuses=dict(Counter(states)), untouched=len(untouched))
        if untouched:
            import torch
            before = session.memory(torch)
            check(before['free'] >= 6144, 'Hardware guard: less than 6144 MiB free; no weights loaded')
            driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).strip()
            check(driver == session.serving['driver_observed'], 'GPU driver differs from approved profile')
            journal('hardware_preflight', device=torch.cuda.get_device_name(0), driver=driver, torch_cuda=torch.version.cuda, memory=before)
            session.load()
            write_new(RUN / f'hardware-segment-{segment:02d}.json', {'gpu': torch.cuda.get_device_name(0),
                'driver': driver, 'memory_before': before, 'memory_after_load': session.memory(torch), 'runtime': session.runtime,
                'model': MODEL, 'revision': REVISION, 'no_adapter': not hasattr(session.model, 'peft_config')})
            for ordinal in untouched:
                request, row = requests[ordinal-1], rows[ordinal-1]
                check(cp.read(ordinal)['status'] == 'unexecuted', 'Completed/interrupted request cannot be regenerated')
                rendered, _, count = session.encode(request['messages'], a.OUTPUT)
                check(request_binding(reaction_id=row['reaction_id'], messages=request['messages'], rendered=rendered,
                    original=request['original'], candidates=row['selection_candidates'], input_tokens=count,
                    candidate_schema=request['schema']) == request['binding'], 'Request drift immediately before inference')
                cp.start(ordinal)
                journal('request_started', ordinal=ordinal, segment=segment)
                start = perf_counter()
                transport = session.generate(request['messages'], request['schema'], a.OUTPUT, logical_stage='reaction_selection')
                transport['telemetry'] = {'segment': segment, 'request_seconds': perf_counter() - start,
                    'combined_tokens': sum(transport['usage'].values()),
                    'remaining_headroom': a.CONTEXT - sum(transport['usage'].values()),
                    'grammar_setup_seconds': getattr(session, 'grammar_seconds', None),
                    'encoding_seconds': getattr(session, 'encoding_seconds', None)}
                persist_start = perf_counter()
                cp.save_raw(ordinal, transport)
                saved = cp.recover(ordinal, request['original'], row['selection_candidates'], request['schema'])
                persist_seconds = perf_counter() - persist_start
                journal('request_completed', ordinal=ordinal, segment=segment, status=saved['record']['validation']['status'],
                        proof=saved['proof'], persistence_seconds=persist_seconds)
                print(json.dumps({'completed_ordinal': ordinal, 'stratum': row['stratum'], 'status': saved['record']['validation']['status'],
                    'input_tokens': transport['usage'].get('input_tokens'), 'output_tokens': transport['usage'].get('output_tokens'),
                    'seconds': transport['seconds']}), flush=True)
                if transport['stop'] not in {'eos', 'length'}:
                    journal('systemic_stop', ordinal=ordinal, stop=transport['stop'])
                    break
                if transport['stop'] == 'eos' and (saved['record']['validation']['strict_json'] is not True or
                        saved['record']['validation']['original_schema'] is not True or
                        saved['record']['validation']['candidate_schema'] is not True or transport['schema_status'] != 'valid'):
                    journal('decoder_integrity_stop', ordinal=ordinal)
                    break
                if (not saved['record']['validation']['transport_identity'] or
                        not saved['record']['validation']['transport_fingerprints_valid']):
                    journal('transport_integrity_stop', ordinal=ordinal)
                    break
        states = [cp.read(i)['status'] for i in range(1, 95)]
        complete = all(s == 'terminal' for s in states)
        path = FINAL if complete else RUN / f'reaction-selection-incomplete-segment-{segment:02d}.json'
        proof = cp.aggregate(path, model_sha=MODEL_SHA256, algorithm_sha=load_json(a.retrieval.OUT)['algorithm_sha256'],
            extra={'strata': [r['stratum'] for r in rows], 'segment': segment, 'repairs': 0, 'backend_retries': 0,
                   'annotation_exported': False})
        write_new(RUN / f'freeze-proof-segment-{segment:02d}.json', proof)
        journal('segment_complete', segment=segment, wall_seconds=perf_counter() - segment_start, freeze=proof)
        print(json.dumps({'selection_freeze': proof}), flush=True)
    preservation()


def aggregate_only():
    """Recover/freeze existing records without preparing or loading a Qwen session."""
    from runner import validate
    preservation()
    value = contract()
    cp = SelectionCheckpoints(RUN, value)
    rows, _ = a.verified()
    requests = load_json(PRIVATE / 'requests.private.json')
    for i, (request, row) in enumerate(zip(requests, rows, strict=True), 1):
        raw, _ = cp.raw_paths(i)
        if raw.exists():
            cp.recover(i, request['original'], row['selection_candidates'], request['schema'])
    algorithm = load_json(a.retrieval.OUT)['algorithm_sha256']
    if FINAL.exists():
        artifact = load_json(FINAL)
        data = validate(artifact, 'reaction_selection_frozen', MODEL_SHA256, algorithm)
        check(data['contract_sha256'] == digest(value) and data['requests'] == [cp.read(i) for i in range(1, 95)]
              and artifact['parent_sha256'] == a.FROZEN[0], 'Existing final artifact differs from checkpoints')
        print(json.dumps({'canonical_seal': artifact['sha256'], 'serialized_sha256': file_sha(FINAL), 'inference_calls': 0}))
    else:
        proof = cp.aggregate(FINAL, model_sha=MODEL_SHA256, algorithm_sha=algorithm,
            extra={'strata': [r['stratum'] for r in rows], 'model_free_aggregation': True})
        write_new(RUN / 'freeze-proof-model-free.json', proof)
        print(json.dumps(proof))
    preservation()


if __name__ == '__main__':
    setup()
    check(sys.argv[1:] in (['--preflight'], ['--bind-regression'], ['--bind'], ['--execute'], ['--continue'], ['--aggregate']), 'Explicit Prompt 12B mode required')
    {'--preflight': prepare, '--bind-regression': regression_evidence, '--bind': bind,
     '--execute': execute, '--continue': lambda: execute(continuation=True), '--aggregate': aggregate_only}[sys.argv[1]]()
