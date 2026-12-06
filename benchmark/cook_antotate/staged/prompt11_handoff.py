"""Explicitly authorized all-species handoff, without repeating any prediction."""
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

from audit_normalization import check, load_json
from prompt10c_qualifiers import OUT as QUALIFIED, verify_parents
from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, seal, validate, write_new

PRIMARY = REPO.parents[2]
RUN = HERE / '_runs/prompt11-species-handoff'
OUT = RUN / 'accepted-species-handoff.json'
APPROVAL = HERE / '_approvals/species-handoff.prompt11.json'
EVIDENCE = HERE / 'prompt11_evidence'
PARENT = 'eeb7ed1aa75cc4b1ea5467e586e91e3dadb0cb9c8319238637d505299926cb25'
PARENT_BYTES = 'ebefaaa39dcbd350c2b54e960f731b4efe4cd363410e3967e8006e33a9331d44'


def setup():
    check(Path(sys.executable).resolve() == (PRIMARY / 'aaaim/Scripts/python.exe').resolve(), 'Use primary aaaim')
    sys.path.insert(0, str(REPO))


def protected():
    from prompt10b_identity import protected as before
    result = before()
    for root in (HERE / '_runs', HERE / '_approvals'):
        for path in root.rglob('*'):
            relative = path.relative_to(root)
            if path.is_file() and not relative.parts[0].startswith('prompt11') and not path.name.endswith('.prompt11.json'):
                result[str(path)] = file_sha(path)
    for name in ('prompt10b_identity_config.json', 'prompt10c_qualifier_config.json', 'qwen_runtime.json', 'qwen_checkpoint.json'):
        result[str(HERE / name)] = file_sha(HERE / name)
    return result


def source():
    setup()
    from local_qwen import offline
    from prompt10c_analysis import analyze
    with offline():
        verify_parents()
        analyze()  # Approval/journal/review/source validation, not prediction.
    check(file_sha(QUALIFIED) == PARENT_BYTES and load_json(QUALIFIED)['sha256'] == PARENT, 'Qualifier parent mismatch')
    artifact = load_json(QUALIFIED)
    payload = validate(artifact, 'species_qualifier_assessed_provisional', MODEL_SHA256, artifact['algorithm_sha256'])
    from prompt10b_identity import S001
    import libsbml
    doc = libsbml.readSBMLFromFile(str(S001))
    model = doc.getModel()
    check(model.getNumSpecies() == 101 and model.getNumReactions() == 94 and model.getNumCompartments() == 1, 'S001 population/compartment mismatch')
    check(not any(x.isSetAnnotation() for x in [model, *model.getListOfAllElements()]), 'Annotated model supplied as prediction source')
    inventory = list(csv.DictReader((HERE.parent / 'metadata_audit/reaction_inventory.csv').open(encoding='utf-8-sig', newline='')))
    ids = [r.getId() for r in model.getListOfReactions()]
    check(ids == [r['entity_id'] for r in inventory], 'Reaction source ordering differs from inventory')
    counts = Counter(r['category'] for r in inventory)
    check(counts['biochemical_transformation'] == 57 and sum(counts.values()) == 94, 'Reaction structural strata mismatch')
    check(file_sha(PRIMARY / 'benchmark/case_studies/cook_antotate/pcbi.1014227.s001.txt') ==
          'b32e7e8cfe755aea356dad5df5b8c812c0c04856ddcfb8ef906c6d5c7f5d01e5', 'Original S001 Antimony changed')
    return artifact, payload, doc, inventory


def construct(parent):
    """Only activate exact validated identifiers; every excluded species is supplied blank."""
    from core.reaction.species_evidence import compound_id
    entities, rows, categories = {}, [], Counter()
    for sid in parent['population']:
        old = parent['entities'][sid]
        chosen = old['provisional_candidate']
        accepted = (chosen is not None and old['identity_status'] == 'supported' and old['qualifier_status'] == 'available'
                    and old['qualifier'] == 'is' and old['effective_type'] == 'chemical'
                    and not chosen.get('component_id') and compound_id(chosen['annotation']) is not None
                    and old['eligible_for_future_accepted_species_handoff'])
        if accepted:
            category = 'accepted_supported_chemical_is'
            row = deepcopy(chosen) | {'qualifier': old['qualifier'], 'identity_status': old['identity_status'],
                                     'qualifier_status': 'predicted', 'selection_origin': old['selection_origin'],
                                     'identity_provenance': old['identity_provenance'],
                                     'qualifier_provenance': old['qualifier_provenance'], 'case_guard_status': 'accepted'}
        else:
            category = ('identity_unresolved' if old['identity_status'] == 'unresolved' else
                        {'taxonomy_blocked': 'taxonomy_blocked', 'attempted_no_candidates': 'chemical_retrieval_miss',
                         'unknown_classification': 'unknown_classification'}.get(old['selection_origin'], 'otherwise_ineligible'))
            row = {'id': sid, 'annotation': '', 'type': old['effective_type'], 'component_id': '',
                   'qualifier': '', 'qualifier_status': 'abstain', 'identity_status': old['identity_status'],
                   'selection_origin': old['selection_origin'], 'case_guard_status': 'not_accepted'}
        categories[category] += 1
        row.update(accepted_annotation=accepted, handoff_authorized=True, handoff_outcome=category)
        rows.append(row)
        entities[sid] = deepcopy(old) | {'accepted_annotation': accepted, 'handoff_authorized': True,
                                        'handoff_outcome': category, 'acceptance_meaning': 'automated_policy_not_independent_biological_accuracy'}
    return {'population': list(parent['population']), 'entities': entities, 'handoff_rows': rows,
            'category_counts': dict(categories), 'handoff_authorized': True,
            'reaction_selection_authorized': False}


def evidence_check(model, handoff):
    import pandas as pd
    from core.reaction.species_evidence import species_evidence
    frame = pd.DataFrame(handoff['handoff_rows'])
    check(list(frame.id) == handoff['population'] and len(frame) == len(set(frame.id)) == 101, 'All-species supplied population mismatch')
    check(all(not r['annotation'] and r['qualifier_status'] == 'abstain' for r in handoff['handoff_rows'] if not r['accepted_annotation']), 'Unannotated fallback is not explicitly blocked')
    species = species_evidence(model, frame)
    eligible = {sid for sid, value in species.items() if value['chebi'] or value['kegg_compound']}
    check(eligible == {r['id'] for r in handoff['handoff_rows'] if r['accepted_annotation']}, 'Production whole-species evidence eligibility mismatch')
    check(all(r['source'] == 'recommendation' for value in species.values() for r in value['records']), 'Native SBML annotation fallback')
    sides = [{x.getSpecies() for x in [*r.getListOfReactants(), *r.getListOfProducts()]} for r in model.getListOfReactions()]
    counts = {'eligible_species': len(eligible), 'reactions': len(sides),
              'reactions_with_evidence': sum(bool(s & eligible) for s in sides),
              'reactions_without_evidence': sum(not s & eligible for s in sides),
              'complete_reactions': sum(bool(s) and s <= eligible for s in sides),
              'participant_incidences': sum(len(s) for s in sides),
              'eligible_participant_incidences': sum(len(s & eligible) for s in sides)}
    check(counts == {'eligible_species': 54, 'reactions': 94, 'reactions_with_evidence': 57,
                     'reactions_without_evidence': 37, 'complete_reactions': 0,
                     'participant_incidences': 380, 'eligible_participant_incidences': 272}, 'Handoff evidence accounting drift')
    return counts


def execute(call):
    setup()
    from prompt11_retrieval import retrieval_only
    before = protected()
    try:
        with retrieval_only():
            artifact, parent, doc, inventory = source()
            handoff = construct(parent)
            check(handoff['category_counts'] == {'accepted_supported_chemical_is': 54, 'identity_unresolved': 2,
                'taxonomy_blocked': 39, 'chemical_retrieval_miss': 5, 'unknown_classification': 1}, 'Accepted-species outcome accounting drift')
            counts = evidence_check(doc.getModel(), handoff)
            config = {'stage': 'accepted_species_handoff', 'source_sha256': MODEL_SHA256,
                      'parent_seal': PARENT, 'parent_serialized_sha256': PARENT_BYTES,
                      'population_sha256': digest(parent['population']), 'handoff_rows_sha256': digest(handoff['handoff_rows']),
                      'automated_policy_acceptance_only': True, 'accepted_count': 54, 'unannotated_count': 47,
                      'production_evidence_sha256': file_sha(REPO / 'core/reaction/species_evidence.py'),
                      'code_sha256': file_sha(Path(__file__)), 'test_sha256': file_sha(HERE / 'test_prompt11.py')}
            report = {'configuration': config, 'population': handoff['category_counts'], 'evidence': counts,
                      'prior_files': len(before), 'prior_inventory_sha256': digest(before),
                      'reaction_inventory_sha256': file_sha(HERE.parent / 'metadata_audit/reaction_inventory.csv'),
                      'reaction_source_order_sha256': digest([r['entity_id'] for r in inventory]),
                      'reaction_strata': dict(Counter(r['category'] for r in inventory)),
                      'generative_calls': 0, 'species_prediction_stages_rerun': False,
                      'original_model_overwritten': False, 'independent_biological_accuracy': 'unavailable'}
            if not call:
                print(json.dumps(report, indent=2))
                return
            check(not RUN.exists() and not APPROVAL.exists(), 'Refusing handoff overwrite')
            signed = {'approved': True, 'contract': config, 'contract_sha256': digest(config),
                      'user_authorization': 'Prompt 11 explicitly activates 54 automated validated species identities; all 101 supplied'}
            write_new(APPROVAL, signed)
            handoff['approval_sha256'] = digest(config)
            frozen = seal('species_accepted_handoff', MODEL_SHA256, handoff, parent_sha256=PARENT,
                          algorithm_sha256=artifact['algorithm_sha256'])
            write_new(OUT, frozen)
            review = RUN / 'species-handoff-review.csv'
            with review.open('x', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['id', 'outcome', 'accepted', 'annotation', 'qualifier',
                    'selection_origin', 'identity_status', 'identity_provenance', 'qualifier_provenance', 'original_retrieval_rank', 'normalized_names', 'effective_type'])
                writer.writeheader()
                by_id = {r['id']: r for r in handoff['handoff_rows']}
                for sid, row in handoff['entities'].items():
                    writer.writerow({'id': sid, 'outcome': row['handoff_outcome'], 'accepted': row['accepted_annotation'],
                        'annotation': by_id[sid]['annotation'], 'qualifier': by_id[sid]['qualifier'],
                        'normalized_names': json.dumps(row['normalization']['names']),
                        **{k: row[k] for k in ('selection_origin', 'identity_status', 'identity_provenance', 'qualifier_provenance', 'original_retrieval_rank', 'effective_type')}})
            proof = {'canonical_seal': frozen['sha256'], 'serialized_sha256': file_sha(OUT),
                     'review_sha256': file_sha(review), 'configuration_sha256': digest(config)}
            write_new(RUN / 'freeze-proof.json', proof)
            report['freeze'] = proof
            write_new(EVIDENCE / 'handoff_verification.json', report)
            print(json.dumps(proof))
    finally:
        check(protected() == before, 'Prior scientific/approval/journal/evaluation artifact changed')


def load_handoff():
    artifact = load_json(OUT)
    parent = load_json(QUALIFIED)
    proof = load_json(RUN / 'freeze-proof.json')
    signed = load_json(APPROVAL)
    data = validate(artifact, 'species_accepted_handoff', MODEL_SHA256, parent['algorithm_sha256'])
    check(artifact['parent_sha256'] == PARENT and artifact['sha256'] == proof['canonical_seal']
          and file_sha(OUT) == proof['serialized_sha256'] and file_sha(RUN / 'species-handoff-review.csv') == proof['review_sha256'], 'Handoff freeze integrity mismatch')
    check(signed['approved'] and digest(signed['contract']) == signed['contract_sha256'] == data['approval_sha256'], 'Handoff authorization mismatch')
    check(digest(data['handoff_rows']) == signed['contract']['handoff_rows_sha256'], 'Handoff evidence rows drift')
    check(file_sha(Path(__file__)) == signed['contract']['code_sha256']
          and file_sha(HERE / 'test_prompt11.py') == signed['contract']['test_sha256'], 'Handoff implementation/test drift')
    return artifact, data


if __name__ == '__main__':
    check(sys.argv[1:] in (['--preflight'], ['--activate']), 'Explicit --preflight or --activate required')
    execute(sys.argv[1:] == ['--activate'])
