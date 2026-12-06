"""Independent readback and aggregate diagnostics; no model or retrieval calls."""
from collections import Counter
import csv
import hashlib
import json
import re
from statistics import mean, median

from audit_normalization import check, load_json
import prompt12b as b
from prompt12b_persistence import SelectionCheckpoints
from prompt12a_support_probe import positional_support_schema
from runner import HERE, MODEL_SHA256, digest, file_sha, validate, write_new


def spread(values):
    values = list(values)
    return {'n': len(values), 'min': min(values), 'median': median(values), 'mean': mean(values), 'max': max(values)} if values else {'n': 0}


THEMES = {
    'insufficient_or_missing_evidence': r'insufficient|not enough|lack|no evidence|limited evidence|cannot.*(?:confirm|determine|establish)',
    'mismatch_or_incompatibility': r'mismatch|not match|does not match|do not match|incompatib|different reaction',
    'degradation_or_modeling_behavior': r'degrad|\bsink\b|model[- ]specific|modeling|modelling|artificial',
    'equation_or_stoichiometry': r'equation|stoichiomet',
    'participants_or_substrates_products': r'participant|substrate|product',
    'enzyme_or_ec_evidence': r'\benzyme|\bec\b|cataly',
}


def summarize(items):
    n = len(items)
    terminals = [r for r in items if r['state'] == 'terminal']
    selected = [r for r in terminals if r['validation']['status'] == 'selected']
    abstained = [r for r in terminals if r['validation']['status'] == 'abstained']
    valid = selected + abstained
    status = Counter(r['validation']['status'] if r['state'] == 'terminal' else r['state'] for r in items)
    ranks = Counter(r['validation']['answer']['selected_evidence_rank'] for r in selected)
    def rate(count, denom):
        return {'count': count, 'denominator': denom, 'fraction': count / denom if denom else None}
    provenance = Counter()
    for r in selected:
        candidate = r['retrieval']['selection_candidates'][r['validation']['answer']['selected_evidence_rank'] - 1]
        key = ('both' if candidate['bm25_rank'] is not None and candidate['trained_biencoder_rank'] is not None else
               'bm25_only' if candidate['bm25_rank'] is not None else 'dense_only')
        provenance[key] += 1
    themes = {}
    for label, group in (('selected', selected), ('abstained', abstained)):
        text = [(r['validation']['answer']['reasoning_summary'] + ' ' + (r['validation']['answer']['abstention_reason'] or '')).lower() for r in group]
        themes[label] = {'denominator': len(group), 'overlapping_keyword_counts': {k: sum(bool(re.search(pattern, t)) for t in text) for k, pattern in THEMES.items()}}
    failures = Counter(r['validation']['failure_category'] for r in terminals if r['validation']['failure_category'])
    diagnostics = Counter(k for r in terminals for k in r['validation'].get('evidence_diagnostics', []))
    result = {'population': n, 'attempted': sum(r['state'] != 'unexecuted' for r in items),
        'terminal_records': len(terminals), 'completed_eos': sum(r['transport']['stop'] == 'eos' for r in terminals),
        'statuses': dict(status), 'valid_responses': len(valid), 'selected': len(selected), 'abstained': len(abstained),
        'invalid_responses': sum(r['validation']['status'] not in {'selected', 'abstained', 'provider_error', 'context_budget_rejected', 'incomplete'} for r in terminals),
        'runtime_failures': sum(r['validation']['status'] == 'provider_error' for r in terminals),
        'interrupted': status['interrupted'], 'unexecuted': status['unexecuted'],
        'output_exhausted': sum(r['transport']['stop'] == 'length' for r in terminals),
        'context_rejected': sum(r['validation']['status'] == 'context_budget_rejected' for r in terminals),
        'failure_categories': dict(failures), 'evidence_failure_diagnostics': dict(diagnostics),
        'layer_compliance': {key: {'passed': sum(r['validation'][key] is True for r in terminals),
            'failed': sum(r['validation'][key] is False for r in terminals),
            'not_applied': sum(r['validation'][key] is None for r in terminals), 'denominator': len(terminals)}
            for key in ('strict_json', 'original_schema', 'candidate_schema')},
        'production_application_compliant': rate(sum(r['validation']['application'] in {'selected', 'abstained'} for r in terminals), len(terminals)),
        'selection_population_rate': rate(len(selected), n), 'abstention_population_rate': rate(len(abstained), n),
        'selection_among_valid': rate(len(selected), len(valid)), 'abstention_among_valid': rate(len(abstained), len(valid)),
        'selected_rrf_ranks': {str(k): ranks[k] for k in range(1, 11)},
        'rank_groups': {'one': ranks[1], 'two_three': ranks[2]+ranks[3], 'four_five': ranks[4]+ranks[5], 'six_ten': sum(ranks[k] for k in range(6, 11))},
        'selected_not_rrf_top1': len(selected) - ranks[1], 'selected_component_provenance': dict(provenance),
        'support_count_selected': spread(len(r['validation']['answer']['supporting_evidence_ids']) for r in selected),
        'selected_support_inclusion': rate(sum(r['retrieval']['selection_candidates'][r['validation']['answer']['selected_evidence_rank']-1]['evidence_id']
            in r['validation']['answer']['supporting_evidence_ids'] for r in selected), len(selected)),
        'model_reported_confidence': {'selected': spread(r['validation']['answer']['confidence'] for r in selected),
                                     'abstained': spread(r['validation']['answer']['confidence'] for r in abstained),
                                     'all_valid': spread(r['validation']['answer']['confidence'] for r in valid)},
        'model_stated_reason_keywords': themes,
        'tokens': {'input': sum(r['transport']['usage'].get('input_tokens', 0) for r in terminals),
                  'output': sum(r['transport']['usage'].get('output_tokens', 0) for r in terminals),
                  'output_distribution': spread(r['transport']['usage'].get('output_tokens', 0) for r in terminals)},
        'latency_seconds': spread(r['transport']['telemetry']['request_seconds'] + r['persistence_seconds'] for r in terminals
                                  if 'request_seconds' in r['transport']['telemetry']),
        'persistence_seconds': {'sum': sum(r['persistence_seconds'] for r in terminals), **spread(r['persistence_seconds'] for r in terminals)},
        'generation_seconds': {'sum': sum(r['transport'].get('generation_seconds', 0) for r in terminals),
                               **spread(r['transport']['generation_seconds'] for r in terminals if 'generation_seconds' in r['transport'])},
        'prefill_seconds': spread(r['transport']['prefill_seconds'] for r in terminals if 'prefill_seconds' in r['transport']),
        'decode_seconds': spread(r['transport']['decode_seconds'] for r in terminals if 'decode_seconds' in r['transport']),
        'decode_tokens_per_second': spread(r['transport']['usage']['output_tokens'] / r['transport']['decode_seconds'] for r in terminals if r['transport'].get('decode_seconds', 0) > 0),
        'grammar_setup_seconds': spread(r['transport']['telemetry']['grammar_setup_seconds'] for r in terminals
                                       if r['transport']['telemetry'].get('grammar_setup_seconds') is not None),
        'peak_allocated_mib': max((r['transport'].get('memory_after', {}).get('peak_allocated', 0) for r in terminals), default=0),
        'peak_reserved_mib': max((r['transport'].get('memory_after', {}).get('peak_reserved', 0) for r in terminals), default=0),
        'stops': dict(Counter(r['transport']['stop'] for r in terminals))}
    return result


def write_report(report):
    summaries = report['population_summaries']
    total = summaries['all']
    proof = report['freeze']
    regression = load_json(b.EVIDENCE / 'regression.json')
    perf = report['performance']
    lines = [
        '# Cook–Antotate — Prompt 12B grounded reaction selection', '',
        f"**Execution status: {report['completion']}.** The approved pinned local Qwen condition produced "
        f"{total['selected']} valid selections and {total['abstained']} valid explicit abstentions from "
        f"{total['population']} frozen reactions. Results were independently read back and validated. "
        'These are automated outcomes, not independently verified biological identities.', '',
        '## Approved condition and unchanged scientific input', '',
        f"Starting commit: `{b.START}`. Model: `Qwen/Qwen3-4B-Instruct-2507`, revision "
        '`cdbee75f17c01a7cc42f958dc650907174af0554`, plain weights without an adapter. '
        'NF4 double quantization, BF16 computation and KV cache, RTX 3070, SDPA, greedy decoding, '
        'prefill chunks 512, one frozen reaction per request and batch one. '
        'Context limit 8,192; output reserve 2,048; no input truncation or CPU/disk offload.', '',
        'The exact production system instructions and TARGET/EVIDENCE rendering were preserved. '
        'All ten frozen candidates and all production-visible catalog fields retained their original order. '
        'No retrieval, species re-execution, scientific prompt rewriting, reference-assisted prediction, '
        'extra context, threshold tuning or annotation export occurred. No repairs, backend retries, '
        'alternative conditions or automatic fallback choices were used.', '',
        '## Frozen parents and fresh gates', '',
        'S001 SHA-256: `9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`. '
        'The existing aaaim Python 3.12.10 environment and libSBML 5.21.1 passed verification; '
        'S001 still contains 101 species and 94 reactions. All earlier parent seals, '
        'retrieval checkpoint proofs, approvals, journals and evaluation records remained unchanged.', '',
        'Accepted species handoff seal: `5cb6c49b52759b1fbc56b4e0a60935a6b8ea3599ff90f47c52e33f79517fb87a`; '
        'serialized SHA-256: `6093a26bfd981420b89087948ed3afc8f7fcad4f7d445ab755ee2d8e9423b6c0`.', '',
        'Frozen Prompt 11-R retrieval seal: `e7a9f14afa9b5fdb5cfb189a7bd0900b42de0abdb5ba417dddcd1d6bc4175c65`; '
        'serialized SHA-256: `b3dc5a5f2998e61a43b4dc705137c1fc0465c9d24f4e92009986d5beaf3422da`.', '',
        'Fresh tokenizer and grammar checks matched all 94 Prompt 12A prompt, rendered input, '
        'candidate, original-schema and positional-schema fingerprints. Total input: **293,238 tokens**; '
        'input range 1,601–4,816, median 3,423.5. Maximum full allocation 6,864; minimum headroom 1,328. '
        'All positional grammars compiled and passed selection/abstention, candidate-mask and EOS probes. '
        'Model/checkpoint, tokenizer/chat template, packages and isolated LLGuidance 1.9.1 fingerprints matched.', '',
        f"The full software run passed {int(regression['suite']['tests'])-int(regression['suite']['skipped'])} tests; "
        f"five opt-in identity checks covered two additional unique cases, for **{regression['unique_passed']} unique passes**. "
        'Two optional CPU BGE/full-catalog probes were explicitly deselected. Synthetic fixtures '
        'roundtripped selection, abstention, invalid JSON and runtime failure; all survived induced '
        'final-seal failure. Tests also cover strict independent validators, every selected-support '
        'array position, interrupted/untouched continuation, exclusive writes, missing-proof recovery, '
        'corrupt checksums and model-free aggregation. No biological preflight generation occurred.', '',
        '## Execution and validity', '',
        '| Measure | All | Transformations | Degradation sinks |', '|---|---:|---:|---:|']
    for label, key in [('Population', 'population'), ('Requests attempted', 'attempted'), ('Terminal records', 'terminal_records'),
        ('Completed with EOS', 'completed_eos'), ('Valid responses', 'valid_responses'), ('Valid selections', 'selected'),
        ('Valid explicit abstentions', 'abstained'), ('Invalid responses', 'invalid_responses'), ('Runtime failures', 'runtime_failures'),
        ('Output exhausted', 'output_exhausted'), ('Context rejected', 'context_rejected'), ('Interrupted', 'interrupted'), ('Unexecuted', 'unexecuted')]:
        lines.append('| ' + label + ' | ' + ' | '.join(str(summaries[s][key]) for s in summaries) + ' |')
    lines += ['', 'Each table column uses its population as the full denominator; schema compliance uses '
        'terminal records as its denominator. Explicit abstention is separate from invalid, incomplete, '
        'interrupted and operational outcomes. Selection coverage is not accuracy.', '',
        '| Validation layer | Passed / terminal records |', '|---|---:|']
    for key, label in [('strict_json', 'Strict JSON'), ('original_schema', 'Original schema'), ('candidate_schema', 'Positional-support schema')]:
        lines.append(f"| {label} | {total['layer_compliance'][key]['passed']}/{total['terminal_records']} |")
    lines += [f"| Production application validation | {total['production_application_compliant']['count']}/{total['terminal_records']} |", '',
        '## Candidate ranks, provenance and supporting evidence', '',
        '| RRF rank | All selections | Transformation selections | Sink selections |', '|---|---:|---:|---:|']
    for rank in range(1, 11):
        lines.append('| ' + str(rank) + ' | ' + ' | '.join(str(summaries[s]['selected_rrf_ranks'][str(rank)]) for s in summaries) + ' |')
    lines += ['', f"{total['selected_not_rrf_top1']}/{total['selected']} selections differ from the RRF top candidate. "
        'Choosing another rank is not evidence of improved correctness. Selected-candidate component membership: '
        + json.dumps(total['selected_component_provenance'], sort_keys=True) + '.', '',
        f"The selected evidence ID is included in {total['selected_support_inclusion']['count']}/{total['selected']} valid selections. "
        f"Supporting-ID counts: {json.dumps(total['support_count_selected'], sort_keys=True)}. "
        f"Evidence-related failure diagnostics: {json.dumps(total['evidence_failure_diagnostics'], sort_keys=True)}.", '',
        'Candidate–rank pairing, offered support and selected-support inclusion are grammar-enforced. '
        'Strict parsing, original/strengthened schema validation and the unmodified production application '
        'validator remain independent. Duplicate support and invalid explanations remain application checks. '
        'Structural compliance does not establish scientific sufficiency.', '',
        '## Confidence and model-stated explanations', '',
        'Confidence below is model-reported, uncalibrated and not a probability of biological correctness.', '',
        '| Population / outcome | n | Min | Median | Mean | Max |', '|---|---:|---:|---:|---:|---:|']
    for group, summary in summaries.items():
        for label, stats in summary['model_reported_confidence'].items():
            if label == 'all_valid':
                continue
            lines.append('| ' + group + ' / ' + label + ' | ' + ' | '.join(str(round(stats[k], 4)) if k in stats else '—' for k in ('n', 'min', 'median', 'mean', 'max')) + ' |')
    lines += ['', 'Overlapping keyword diagnostics of the model’s own explanations (counts are not adjudicated findings):', '',
        '| Theme | Selections | Abstentions |', '|---|---:|---:|']
    for theme in THEMES:
        lines.append(f"| {theme.replace('_', ' ')} | {total['model_stated_reason_keywords']['selected']['overlapping_keyword_counts'][theme]} | "
                     f"{total['model_stated_reason_keywords']['abstained']['overlapping_keyword_counts'][theme]} |")
    sink = report['sink_diagnostics']
    lines += ['', '## Degradation sinks', '',
        f"Among 37 sinks, {summaries['enzyme_degradation_sink']['selected']} received valid selections and "
        f"{summaries['enzyme_degradation_sink']['abstained']} explicit abstentions. "
        f"{sink['selected_recurring_top1']} selections chose the recurring retrieval top candidate, "
        f"which appeared at rank one in {sink['recurring_top1_retrieval_count']}/37 sink retrieval lists. "
        'Rank, confidence, provenance and explanation diagnostics are separated in the aggregate JSON. '
        'No sink filter or forced abstention was used. These outcomes are not true/false positives '
        'or negatives without independent adjudication.', '',
        '## Measured computation', '',
        f"Model loading seconds: {perf['model_load_seconds']}. Total execution-segment wall time: "
        f"{perf['total_segment_wall_seconds']:.3f} seconds ({perf['total_segment_wall_seconds']/60:.2f} minutes). "
        'This includes segment preparation/loading, and is distinct from the prior 20–85 minute planning '
        'estimate; that estimate was not an execution deadline.', '',
        f"Measured input/output tokens: {total['tokens']['input']:,} / {total['tokens']['output']:,}. "
        f"Peak per-request allocated/reserved GPU memory: {total['peak_allocated_mib']:.2f} / {total['peak_reserved_mib']:.2f} MiB. "
        f"Request latency including persistence: {json.dumps(total['latency_seconds'], sort_keys=True)}. "
        f"Decode throughput: {json.dumps(total['decode_tokens_per_second'], sort_keys=True)} tokens/s. "
        f"Persistence/validation overhead: {total['persistence_seconds']['sum']:.3f} seconds.", '',
        'Per-stratum prefill, decode, grammar setup, latency, output lengths, memory and token distributions '
        'are retained in the aggregate results; raw per-request telemetry remains local. Hardware records '
        'verify the expected driver/GPU, pre-load headroom, NF4/BF16 profile and absence of adapters/offload. '
        'Generated-token counts include the terminal EOS token. No paid API calls occurred.', '',
        '## Persistence, continuation and frozen artifact', '',
        f"Execution segments: {perf['execution_segments']}. Interrupted/unexecuted: "
        f"{total['interrupted']}/{total['unexecuted']}. Completed requests were not regenerated; "
        'repairs and automatic retries were zero. A write-ahead marker preceded each generation. '
        'Raw output and completion metadata were flushed exclusively before classification, with '
        'separate canonical and serialized proofs. The final artifact was built from verified checkpoint readback.', '',
        f"Local final artifact: `staged/{report['artifact_path']}`.", '',
        f"Canonical seal: `{proof['canonical_seal']}`.", '',
        f"Serialized SHA-256: `{proof['serialized_sha256']}`.", '',
        f"Ordered checkpoint digest: `{proof['ordered_checkpoint_digest']}`.", '',
        f"Approval contract SHA-256: `{report['selection_contract_sha256']}`. "
        f"Independent verification covered {report['checkpoint_verification']['terminal_records']} terminal records, "
        'all raw/terminal byte checksums, prompt/evidence/schema bindings, complete ordered population, '
        'parent lineage and repeated classification from saved raw data. The private 94-reaction review '
        'is `staged/_prompt12b_private/reaction-selection-review.csv`. Full prompts, predictions and '
        'journals remain private.', '',
        '## Independent evaluation and next checkpoint', '',
        'The accepted reaction-positive denominator remains **zero**, as do accepted species namespace '
        'equivalences. Retrieval Recall@1/3/5/10 and biological selection accuracy are **unavailable**, '
        'not zero. Candidate agreement, response validity, confidence and the model’s own explanations '
        'are not ground truth. S004/S005 remained evaluation-only and supplied no prediction information.', '',
        'The complete automated lineage is available for subsequent evaluation: normalization, species '
        'retrieval/ranking, identity support, qualifiers, accepted handoff, component retrieval, frozen '
        'RRF evidence and grounded selection outcomes. Remaining work requires independent species '
        'namespace/granularity review, reaction-positive/no-match adjudication, reference-supported '
        'retrieval/selection/end-to-end metrics, abstention assessment and error attribution. No new '
        'adjudication methodology or annotated-model export was executed.', '',
        'Potential reusable improvement: candidate-specific positional support can enforce offered '
        'ID–rank pairs and selected-evidence inclusion at any support-array position while preserving '
        'the production wire format. It does not replace application validation. General upstream '
        'adoption requires a separate implementation review and approval.', '',
        'Evidence: [preflight](prompt12b_evidence/preflight.json), [regression](prompt12b_evidence/regression.json), '
        '[approval manifest](prompt12b_evidence/approval_manifest.json), '
        '[complete aggregate results](prompt12b_evidence/results.json). '
        'Stop here; another biological evaluation or experimental checkpoint requires explicit approval.', '']
    target = HERE / 'reaction_selection_report.md'
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))


def analyze():
    b.setup()
    b.preservation()
    contract = b.contract()
    approved = load_json(b.APPROVAL)
    check(approved['approved'] and approved['contract'] == contract and approved['contract_sha256'] == digest(contract), 'Selection approval mismatch')
    cp = SelectionCheckpoints(b.RUN, contract)
    with b.selection_only():
        retrieval_rows, lineage = b.a.verified()
        prepared = load_json(b.PRIVATE / 'requests.private.json')
        records = []
        for i, (request, row) in enumerate(zip(prepared, retrieval_rows, strict=True), 1):
            original = b.a.transport(row)[1]
            schema = positional_support_schema(original, row['selection_candidates'])
            check(digest(schema) == request['binding']['candidate_schema_sha256'] and
                  digest(row['selection_candidates']) == request['binding']['ordered_evidence_sha256'], 'Frozen evidence/schema mismatch')
            state = cp.read(i)
            if state['status'] == 'terminal':
                check(cp.recover(i, original, row['selection_candidates'], schema) == state, 'Independent classification readback mismatch')
            records.append(state)
    paths = [b.FINAL] if b.FINAL.exists() else sorted(b.RUN.glob('reaction-selection-incomplete-segment-*.json'))[-1:]
    check(paths, 'No selection artifact available')
    path = paths[0]
    artifact = load_json(path)
    algorithm = load_json(b.a.retrieval.OUT)['algorithm_sha256']
    data = validate(artifact, 'reaction_selection_frozen', MODEL_SHA256, algorithm)
    check(artifact['parent_sha256'] == b.a.FROZEN[0] and data['requests'] == records
          and data['contract_sha256'] == digest(contract) and data['ordered_checkpoint_digest'] == digest(records)
          and data['population'] == [r['reaction_id'] for r in contract['requests']], 'Final selection lineage/population/readback mismatch')
    proofs = [load_json(p) for p in b.RUN.glob('freeze-proof*.json')]
    proof = next(p for p in proofs if p['canonical_seal'] == artifact['sha256'])
    check(hashlib.sha256(path.read_bytes()).hexdigest() == proof['serialized_sha256'], 'Independent selection artifact byte checksum mismatch')
    journal = [json.loads(line) for p in sorted(b.RUN.glob('segment-*.jsonl')) for line in p.read_text(encoding='utf-8').splitlines()]
    starts = [r['ordinal'] for r in journal if r['event'] == 'request_started']
    check(len(starts) == len(set(starts)), 'A request was started more than once')
    current, backend_starts, backend_completions = None, Counter(), Counter()
    for event in journal:
        if event['event'] == 'request_started':
            current = event['ordinal']
        if event['event'] in {'attempt_start', 'attempt_complete'}:
            check(current is not None, 'Backend inference occurred outside a write-ahead request')
            binding = contract['requests'][current-1]
            check(event['messages_sha256'] == binding['messages_sha256']
                  and event['schema_sha256'] == binding['candidate_schema_sha256']
                  and event['model'] == b.MODEL and event['revision'] == b.REVISION, 'Backend request condition mismatch')
            counter = backend_starts if event['event'] == 'attempt_start' else backend_completions
            counter[current] += 1
    check(all(n == 1 for n in backend_starts.values()) and all(n == 1 for n in backend_completions.values()), 'Repeated backend generation detected')
    if data['completion'] == 'complete':
        check(len(backend_starts) == len(backend_completions) == 94, 'Completed experiment has missing or additional generation calls')
    completed = {r['ordinal']: r for r in journal if r['event'] == 'request_completed'}
    items = []
    for i, (state, row) in enumerate(zip(records, retrieval_rows, strict=True), 1):
        record = state.get('record', {})
        item = {'state': state['status'], 'retrieval': row, 'stratum': row['stratum'],
                'persistence_seconds': completed.get(i, {}).get('persistence_seconds', 0), **record}
        items.append(item)
    summaries = {'all': summarize(items), **{s: summarize([r for r in items if r['stratum'] == s])
        for s in ('biochemical_transformation', 'enzyme_degradation_sink')}}
    sink_rows = [r for r in items if r['stratum'] == 'enzyme_degradation_sink']
    recurring = Counter(r['retrieval']['selection_candidates'][0]['kegg_id'] for r in sink_rows).most_common(1)[0]
    sink_selected = [r for r in sink_rows if r['state'] == 'terminal' and r['validation']['status'] == 'selected']
    sink_diagnostics = {'population': 37, 'recurring_top1_retrieval_count': recurring[1],
        'selected_recurring_top1': sum(r['validation']['answer']['predicted_kegg_id'] == recurring[0] for r in sink_selected),
        'valid_selections': len(sink_selected), 'not_adjudicated_as_positives_or_negatives': True}
    # Private, human-readable review retains every raw response outcome.
    review = b.PRIVATE / 'reaction-selection-review.csv'
    with review.open('x', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=['reaction_id', 'stratum', 'status', 'abstain', 'predicted_kegg_id', 'selected_evidence_rank',
            'supporting_evidence_ids', 'confidence', 'reasoning_summary', 'abstention_reason', 'input_tokens', 'output_tokens'])
        writer.writeheader()
        for row in items:
            validation = row.get('validation', {})
            answer = validation.get('answer') or {}
            writer.writerow({'reaction_id': row['retrieval']['reaction_id'], 'stratum': row['stratum'],
                'status': validation.get('status', row['state']), **answer,
                'supporting_evidence_ids': json.dumps(answer.get('supporting_evidence_ids', [])),
                'input_tokens': row.get('transport', {}).get('usage', {}).get('input_tokens'),
                'output_tokens': row.get('transport', {}).get('usage', {}).get('output_tokens')})
    hardware = [load_json(p) for p in sorted(b.RUN.glob('hardware-segment-*.json'))]
    report = {'completion': data['completion'], 'freeze': proof, 'artifact_path': str(path.relative_to(HERE)).replace('\\', '/'),
        'parent_lineage': lineage, 'selection_contract_sha256': digest(contract), 'population_summaries': summaries,
        'sink_diagnostics': sink_diagnostics, 'hardware': hardware,
        'performance': {'model_load_seconds': [r['seconds'] for r in journal if r['event'] == 'load_complete'],
            'segment_wall_seconds': [r['wall_seconds'] for r in journal if r['event'] == 'segment_complete'],
            'total_segment_wall_seconds': sum(r['wall_seconds'] for r in journal if r['event'] == 'segment_complete'),
            'execution_segments': len(list(b.RUN.glob('segment-*.jsonl'))), 'prior_estimate_minutes': [20, 85]},
        'checkpoint_verification': {'population': 94, 'terminal_records': sum(r['status'] == 'terminal' for r in records),
            'start_markers': len(list(b.RUN.glob('*.started.json'))), 'raw_records': len(list(b.RUN.glob('*.raw.json'))),
            'raw_proofs': len(list(b.RUN.glob('*.raw-proof.json'))), 'classified_records': len(list(b.RUN.glob('*.response.json'))),
            'classified_proofs': len(list(b.RUN.glob('*.proof.json'))), 'independent_classification_replay': True,
            'canonical_and_serialized_checks_passed': True, 'ordered_checkpoint_digest': digest(records),
            'review_serialized_sha256': file_sha(review)},
        'continuation': {'requests_started_more_than_once': False,
            'interrupted': summaries['all']['interrupted'], 'unexecuted': summaries['all']['unexecuted'],
            'backend_generation_calls': sum(backend_starts.values()), 'backend_completion_records': sum(backend_completions.values()),
            'backend_retries': 0, 'semantic_repairs': 0},
        'evaluation': lineage['evaluation'] | {'selection_accuracy': None, 'coverage_is_not_accuracy': True,
            'confidence_is_not_calibrated': True, 'support_compliance_is_not_scientific_sufficiency': True},
        'end_to_end_readiness': {'automated_lineage_available': data['completion'] == 'complete',
            'stages': ['normalization', 'species_retrieval', 'species_ranking', 'identity_support', 'qualifiers',
                       'accepted_species_handoff', 'component_retrieval', 'frozen_rrf', 'grounded_reaction_selection'],
            'remaining': ['independent species namespace/granularity adjudication', 'independent reaction positive/no-match adjudication',
                          'reference-supported recall, precision, conditional and end-to-end accuracy', 'abstention adjudication and error attribution'],
            'new_biological_adjudication_executed': False, 'annotated_model_exported': False},
        'protected_files_unchanged': len(b.protected()), 'protected_inventory_sha256': digest(b.protected()),
        'source_sha256': b.source_hashes(), 'analysis_source_sha256': file_sha(__file__)}
    b.preservation()
    write_new(b.EVIDENCE / 'results.json', report)
    write_report(report)
    print(json.dumps({'completion': report['completion'], 'freeze': proof,
                      'all': summaries['all'], 'sinks': sink_diagnostics, 'performance': report['performance']}, indent=2))


if __name__ == '__main__':
    analyze()
