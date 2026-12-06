"""Approved write-ahead selection persistence; never imports or invokes a model."""
import hashlib

from audit_normalization import check, load_json
from local_qwen import MODEL, REVISION
from prompt12a_persistence import Checkpoints, classified, write_exclusive
from runner import digest, file_sha, no_evaluation_data, seal, validate


def classify(transport, original, evidence, schema):
    result = classified(transport, original, evidence, schema)
    identity = transport.get('model') == MODEL and transport.get('revision') == REVISION
    result['transport_identity'] = identity
    if not identity:
        return result | {'status': 'provider_error', 'answer': None, 'failure_category': 'transport_identity_failure'}
    categories = []
    if result['strict_json'] and result['original_schema']:
        from prompt12a_persistence import strict_json
        doc = strict_json(transport['raw'])
        if len(doc['supporting_evidence_ids']) != len(set(doc['supporting_evidence_ids'])):
            categories.append('duplicate_support')
        offered = {e['kegg_id']: e for e in evidence}
        if not doc['abstain']:
            kid = doc['predicted_kegg_id']
            if kid not in offered:
                categories.append('candidate_membership_failure')
            else:
                if doc['selected_evidence_rank'] != offered[kid]['fused_rank']:
                    categories.append('candidate_rank_failure')
                if offered[kid]['evidence_id'] not in doc['supporting_evidence_ids']:
                    categories.append('selected_support_missing')
        if set(doc['supporting_evidence_ids']) - {e['evidence_id'] for e in evidence}:
            categories.append('foreign_support')
    result['evidence_diagnostics'] = categories
    status = result['status']
    result['failure_category'] = ({'invalid_json': 'invalid_json', 'schema_invalid': 'original_schema_failure',
        'candidate_schema_invalid': 'strengthened_schema_failure', 'incomplete': 'output_budget_exhausted',
        'provider_error': 'runtime_failure', 'context_budget_rejected': 'context_budget_rejection'}.get(status)
        or ('candidate_membership_failure' if 'candidate_membership_failure' in categories else
            'evidence_consistency_failure' if categories else 'production_application_failure')
        if status not in {'selected', 'abstained'} else None)
    # Run the unchanged production classifier with the actual transport identity.
    if transport['stop'] == 'eos' and result['strict_json'] and result['original_schema']:
        from core.reaction.grounded import classify_response
        state, answer, errors = classify_response({'status': 'completed', 'model': transport['model'], 'output': [
            {'type': 'message', 'status': 'completed', 'content': [{'type': 'output_text', 'text': transport['raw']}]}]}, evidence, MODEL)
        check(state == result['application'], 'Production classifier mapping changed')
        result['production_classification'] = state
        result['application_errors'] = errors
    return result


class SelectionCheckpoints(Checkpoints):
    """Raw completion survives classification/proof/final aggregation failures."""
    def __init__(self, path, contract, *, create=False):
        self.path, self.contract, self.contract_sha = path, contract, digest(contract)
        required = {'configuration', 'retrieval_parent_sha256', 'retrieval_serialized_sha256', 'requests', 'software_fixture'}
        check(set(contract) == required and contract['requests'] and
              len({r['reaction_id'] for r in contract['requests']}) == len(contract['requests']), 'Selection contract')
        check(contract['software_fixture'] is True or
              (contract['software_fixture'] is False and contract['configuration']['authorization'] == 'Prompt 12B'), 'Formal approval missing')
        no_evaluation_data(contract)
        target = path / 'contract.json'
        if create:
            path.mkdir(parents=True, exist_ok=False)
            write_exclusive(target, {'contract': contract, 'sha256': self.contract_sha})
        check(load_json(target) == {'contract': contract, 'sha256': self.contract_sha}, 'Checkpoint contract mismatch')

    def raw_paths(self, ordinal):
        self.paths(ordinal)
        return self.path / f'{ordinal:03d}.raw.json', self.path / f'{ordinal:03d}.raw-proof.json'

    def start(self, ordinal):
        check(not any(p.exists() for p in self.raw_paths(ordinal)), 'Existing raw completion cannot be regenerated')
        super().start(ordinal)

    def save_raw(self, ordinal, transport):
        marker, _, _ = self.paths(ordinal)
        check(load_json(marker) == self.header(ordinal), 'Start marker mismatch')
        check({'raw', 'stop', 'usage', 'telemetry', 'model', 'revision'} <= set(transport), 'Incomplete raw transport')
        path, proof = self.raw_paths(ordinal)
        record = self.header(ordinal) | {'transport': transport}
        write_exclusive(path, record)
        write_exclusive(proof, {'record_sha256': digest(record), 'serialized_sha256': file_sha(path)})
        return self.read_raw(ordinal)

    def read_raw(self, ordinal):
        check(load_json(self.paths(ordinal)[0]) == self.header(ordinal), 'Raw start marker mismatch')
        path, proof_path = self.raw_paths(ordinal)
        check(proof_path.exists(), 'Raw completion has no proof; investigate without regeneration')
        proof = load_json(proof_path)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == proof['serialized_sha256'], 'Raw checksum mismatch')
        record = load_json(path)
        check(digest(record) == proof['record_sha256'] and
              all(record[k] == v for k, v in self.header(ordinal).items()), 'Raw contract/digest mismatch')
        no_evaluation_data(record)
        return record

    def recover(self, ordinal, original, evidence, schema):
        """Classify persisted raw data, or repair its missing terminal proof; no generation."""
        raw = self.read_raw(ordinal)
        binding = raw['request']
        check(binding['original_schema_sha256'] == digest(original) and binding['candidate_schema_sha256'] == digest(schema)
              and binding['ordered_evidence_sha256'] == digest(evidence), 'Validation inputs disagree with contract')
        _, response, proof = self.paths(ordinal)
        record = self.header(ordinal) | {'transport': raw['transport'],
            'validation': classify(raw['transport'], original, evidence, schema)}
        transport = raw['transport']
        fingerprints = (self.contract['software_fixture'] or transport['stop'] != 'eos' or
            (transport.get('messages_sha256') == binding['messages_sha256']
             and transport.get('rendered_sha256') == binding['rendered_sha256']
             and transport.get('schema_sha256') == binding['candidate_schema_sha256']
             and transport['usage'].get('input_tokens') == binding['input_tokens']))
        record['validation']['transport_fingerprints_valid'] = bool(fingerprints)
        if not fingerprints:
            record['validation'].update(status='provider_error', answer=None, failure_category='transport_fingerprint_failure')
        if response.exists():
            check(digest(load_json(response)) == digest(record), 'Existing classification is inconsistent with raw response')
        else:
            write_exclusive(response, record)
        expected = {'record_sha256': digest(record), 'serialized_sha256': file_sha(response)}
        if proof.exists():
            check(load_json(proof) == expected, 'Terminal proof mismatch')
        else:
            write_exclusive(proof, expected)
        return self.read(ordinal)

    def finish(self, ordinal, transport, original, evidence, candidate_schema=None):
        self.save_raw(ordinal, transport)
        return self.recover(ordinal, original, evidence, candidate_schema)

    def read(self, ordinal):
        _, response, proof = self.paths(ordinal)
        raw, raw_proof = self.raw_paths(ordinal)
        if raw.exists() and not response.exists():
            self.read_raw(ordinal)
            return {'status': 'raw_pending', 'header': self.header(ordinal)}
        check(not raw_proof.exists() or raw.exists(), 'Orphan raw proof')
        result = super().read(ordinal)
        if result['status'] == 'terminal':
            check(self.read_raw(ordinal)['transport'] == result['record']['transport'], 'Raw/terminal transport mismatch')
        return result

    def aggregate(self, path, *, model_sha, algorithm_sha, extra=None):
        rows = [self.read(i) for i in range(1, len(self.contract['requests']) + 1)]
        check(path.parent == self.path and all(r['status'] != 'raw_pending' for r in rows), 'Recover persisted raw completions before aggregation')
        payload = {'contract_sha256': self.contract_sha, 'requests': rows,
            'population': [r['reaction_id'] for r in self.contract['requests']],
            'software_fixture': self.contract['software_fixture'], 'metadata': extra or {},
            'completion': 'complete' if all(r['status'] == 'terminal' for r in rows) else 'incomplete',
            'ordered_checkpoint_digest': digest(rows)}
        kind = 'reaction_selection_software_fixture' if self.contract['software_fixture'] else 'reaction_selection_frozen'
        artifact = seal(kind, model_sha, payload, parent_sha256=self.contract['retrieval_parent_sha256'], algorithm_sha256=algorithm_sha)
        write_exclusive(path, artifact)
        sha = file_sha(path)
        restored = load_json(path)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == sha and
              validate(restored, kind, model_sha, algorithm_sha) == payload and
              restored['parent_sha256'] == self.contract['retrieval_parent_sha256'], 'Independent aggregate validation failed')
        return {'canonical_seal': artifact['sha256'], 'serialized_sha256': sha,
                'records': len(rows), 'ordered_checkpoint_digest': digest(rows), 'completion': payload['completion']}
