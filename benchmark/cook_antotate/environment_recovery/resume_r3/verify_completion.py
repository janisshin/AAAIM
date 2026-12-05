"""Verify the identity freeze, unchanged parents and aggregate-only derived analysis."""
from collections import Counter
import csv
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1] / 'staged'
REPO = HERE.parents[3]
PRIMARY = HERE.parents[6]
assert Path(sys.executable).resolve() == (PRIMARY / 'aaaim/Scripts/python.exe').resolve()
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(REPO))
from prompt10b_identity import protected, verify_inputs, OUT, RUN, S001, APPROVAL, MANIFEST, EXPECTED
from runner import file_sha, write_new, digest


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    baseline = read(STAGE / '_runs/prompt10br3-checks/protected-before.private.json')
    all_prior = read(STAGE / '_runs/prompt10br3-checks/all-prior-before.private.json')
    assert protected() == baseline
    assert all(file_sha(Path(p)) == wanted for p, wanted in all_prior.items())
    verify_inputs()
    environment = read(HERE / 'environment_verification.json')
    assert metadata.version('python-libsbml') == '5.21.1'
    assert file_sha(PRIMARY / 'aaaim/Lib/site-packages/libsbml/_libsbml.cp312-win_amd64.pyd') == environment['native_sha256']
    assert all(metadata.version(k) == v for k, v in environment['runtime_packages'].items())
    assert all(metadata.version(k) == v for k, v in environment['species_dependency_versions'].items())
    for manifest in ('runtime', 'checkpoint'):
        assert file_sha(STAGE / f'qwen_{manifest}.json') == environment[f'{manifest}_manifest_sha256']
    source = read(STAGE / 'algorithm_manifest.json')
    assert all(file_sha(REPO / p) == wanted for p, wanted in source['files'].items())
    result = read(OUT)
    payload = result['payload']
    assert digest({k: v for k, v in result.items() if k != 'sha256'}) == result['sha256']
    rows = payload['entities']
    assert len(rows) == len(payload['population']) == 101
    assert len(payload['logical_attempts']) == len(payload['generation_attempts']) == 10
    assert [a['input_tokens'] for a in payload['logical_attempts']] == EXPECTED
    assert all(not a['repair'] and a['outcome'] == 'eos' and a['original_valid']
               and a['strengthened_valid'] and a['application_valid'] for a in payload['logical_attempts'])
    assert all(a['logical_stage'] == 'identity_support' and a['stop'] == 'eos'
               and a['usage']['input_tokens'] + 4096 <= 8192 for a in payload['generation_attempts'])
    with (RUN / 'identity-review.csv').open(encoding='utf-8-sig', newline='') as stream:
        assert [r['id'] for r in csv.DictReader(stream)] == payload['population']
    counts = Counter(r['identity_provenance'] for r in rows.values())
    assert counts == {'llm_supported': 44, 'deterministic_clear_label_supported': 10,
                      'explicit_llm_unresolved': 2, 'no_provisional_identity': 45}
    unresolved = [r for r in rows.values() if r['identity_provenance'] == 'explicit_llm_unresolved']
    categories = Counter()
    for row in unresolved:
        text = (row['modeled_reason'] or '').lower()
        if 'moiety' in text or 'functional group' in text:
            categories['entity_scope_or_moiety_context_ambiguity'] += 1
        elif 'ambiguous' in text or 'specific form' in text:
            categories['abbreviated_name_or_state_form_ambiguity'] += 1
        else:
            categories['other_explicit_model_unresolved'] += 1
    import libsbml
    model = libsbml.readSBMLFromFile(str(S001)).getModel()
    supported = {sid for sid, row in rows.items() if row['eligible_for_qualifier']}
    unresolved_ids = {sid for sid, row in rows.items() if row['identity_status'] == 'unresolved'}
    missing = set(rows) - supported - unresolved_ids
    sides = [{ref.getSpecies() for ref in [*reaction.getListOfReactants(), *reaction.getListOfProducts()]}
             for reaction in model.getListOfReactions()]
    coverage = Counter('empty_participant_set' if not s else 'none_supported' if not s & supported
                       else 'all_participants_supported' if s <= supported else 'partially_supported' for s in sides)
    assert len(sides) == sum(coverage.values()) == 94
    incidence = {'participant_scope': 'Unique reactant/product species per reaction; excludes modifiers',
                'all_reactions': 94, 'coverage_counts': dict(coverage),
                'participant_incidences': sum(len(s) for s in sides),
                'supported_participant_incidences': sum(len(s & supported) for s in sides),
                'explicit_unresolved_participant_incidences': sum(len(s & unresolved_ids) for s in sides),
                'no_provisional_participant_incidences': sum(len(s & missing) for s in sides)}
    assert incidence['participant_incidences'] == sum(incidence[k] for k in (
        'supported_participant_incidences', 'explicit_unresolved_participant_incidences', 'no_provisional_participant_incidences'))
    journal = [json.loads(line) for line in (RUN / 'journal.jsonl').read_text(encoding='utf-8').splitlines()]
    load_start = next(e for e in journal if e['event'] == 'load_start')
    assert load_start['memory']['free'] >= 6144
    qualifier = read(HERE / 'qualifier_feasibility.json')
    assert qualifier['eligible'] == 54 and qualifier['excluded_unresolved'] == 2
    assert all(p['exact_id_grammar_and_independent_validation'] == 'pass' for p in qualifier['positional_schema_probes'])
    result = {'verified_utc': datetime.now(timezone.utc).isoformat(), 'status': 'identity_only_complete_stop_before_qualifiers',
              'native_and_dependency_fingerprints_unchanged': True, 'prior_artifacts_preserved': len(all_prior),
              'protected_inputs_unchanged': True, 'scientific_code_and_runtime_manifests_unchanged': True,
              'formal_identity_initial_requests': 10, 'semantic_repairs': 0, 'backend_retries': 0,
              'complete_valid_batches': 10, 'modeled_assessment_units': 46, 'all_species': 101, 'all_reactions': 94,
              'freeze': read(RUN / 'freeze-proof.json'),
              'identity_provenance_counts': dict(counts), 'unresolved_reason_categories': dict(categories),
              'reason_category_scope': 'Post-hoc summary of model-stated reasons; not independently verified biological errors',
              'all_participant_reaction_incidence': incidence, 'free_gpu_before_load_mib': load_start['memory']['free'],
              'identity_approval_sha256': file_sha(APPROVAL), 'identity_manifest_sha256': file_sha(MANIFEST),
              'journal_sha256': file_sha(RUN / 'journal.jsonl'),
              'independent_reference_review': 'Pending; existing candidate-blind review and evaluation artifacts unchanged',
              'qualifier_inference_requests': 0, 'reaction_retrieval_or_selection_requests': 0,
              'supported_identities_are_final_accepted_annotations': False}
    write_new(HERE / 'completion_verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
