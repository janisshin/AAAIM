"""Software-only, exact-denominator cross-reference evaluation tests."""
from copy import deepcopy
from pathlib import Path
import sys
import inspect

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt13_common as common
import prompt13_reference as reference
from prompt13_metrics import ratio, retrieval, stage, paired, condition, failure, qualifier_comparison
from runner import file_sha, write_new


def row(candidates=('CHEBI:2', 'CHEBI:1'), chosen='CHEBI:1', *, final=None, origin='llm_selected', supported=True):
    return {'mapped_chebi_ids': ['CHEBI:1'], 'candidates': list(candidates), 'rank_one_id': candidates[0] if candidates else '',
        'provisional_id': chosen, 'supported_id': chosen if supported else '', 'qualifier_id': chosen if supported else '',
        'final_id': (chosen if supported else '') if final is None else final, 'selection_origin': origin,
        'identity_status': 'supported' if supported else 'unresolved', 'identity_provenance': 'llm_supported' if supported else 'explicit_llm_unresolved',
        'normalization_output': True, 'predicted_type': 'chemical', 'diagnostic_flags': [],
        'carrier_bound': False, 'published': True, 'phase1_chemical_eligible': True, 'published_qualifier': 'is', 'final_qualifier': 'is'}


def population():
    return [row(), row(('CHEBI:1', 'CHEBI:2'), 'CHEBI:2'),
            row((), '', origin='taxonomy_blocked', supported=False),
            row(('CHEBI:1',), 'CHEBI:1', origin='single_candidate_bypass', supported=False)]


def test_reverse_multimap_preserves_many_to_many_and_deduplicates():
    inverted, stats = reference.inverse_mapping({'CHEBI:1': ['C00001', 'C00002', 'C00001'], '2': 'C00001', 'chebi:1': 'C00001'})
    assert inverted == {'C00001': ['CHEBI:1', 'CHEBI:2'], 'C00002': ['CHEBI:1']}
    assert stats['normalized_unique_edges'] == 3 and stats['ontology_expansion'] is False


@pytest.mark.parametrize('value,want', [('chebi:1', 'CHEBI:1'), (' 12 ', 'CHEBI:12'), ('https://identifiers.org/chebi/CHEBI:23', 'CHEBI:23')])
def test_chebi_normalization(value, want):
    assert reference.chebi(value) == want


def test_namespace_is_not_reinterpreted():
    assert reference.kegg('http://identifiers.org/kegg/D00001') == ('kegg.drug', 'D00001')
    assert reference.kegg('kegg.glycan:G00001') == ('kegg.glycan', 'G00001')
    with pytest.raises(ValueError):
        reference.kegg('kegg.compound:D00001')
    with pytest.raises(ValueError):
        reference.chebi('chemical name')
    assert reference.inverse_mapping({'CHEBI:1': ['D00001', 'C00001']})[0] == {'C00001': ['CHEBI:1']}


def reference_fixture():
    pop = ['s1', 's2', 's3', 's4']
    pairs = [{'s001_id': sid, 's004_id': sid, 's005_id': sid, 'mapping': 'one_to_one', 'same_structural_record': 'True'} for sid in pop]
    eligibility = {sid: {'category': 'chemical', 'prediction_eligibility': 'eligible'} for sid in pop}
    refs = {'s1': [{'uri': 'https://identifiers.org/kegg/C00001', 'qualifier': 'is'}],
            's2': [{'uri': 'https://identifiers.org/kegg/C00002', 'qualifier': 'is'}],
            's3': [{'uri': 'https://identifiers.org/kegg/D00001', 'qualifier': 'is'}], 's4': []}
    return pop, pairs, eligibility, refs


def test_reference_populations_and_correspondence_are_prediction_independent():
    pop, pairs, eligibility, refs = reference_fixture()
    inverse = {'C00001': ['CHEBI:1'], 'C00002': ['CHEBI:2', 'CHEBI:3']}
    rows = reference.construct(pop, pairs, eligibility, refs, refs, inverse)
    assert [r['mapping_status'] for r in rows] == ['unique', 'multiple', 'unsupported_namespace', 'missing_reference']
    assert rows[1]['mapped_chebi_ids'] == ['CHEBI:2', 'CHEBI:3']
    assert reference.construct(pop, pairs, eligibility, refs, refs, inverse) == rows
    with pytest.raises(ValueError, match='ordering'):
        reference.construct(pop, list(reversed(pairs)), eligibility, refs, refs, inverse)
    changed = deepcopy(refs); changed['s1'][0]['qualifier'] = 'hasPart'
    with pytest.raises(ValueError, match='S004/S005'):
        reference.construct(pop, pairs, eligibility, refs, changed, inverse)
    assert not any(name.startswith(('prompt9', 'prompt10', 'prompt11', 'prompt12')) for name in reference.__dict__)


def test_resource_and_reference_seal_integrity(tmp_path):
    assert file_sha(common.MAPPING) == common.MAPPING_SHA
    artifact = common.evaluation_seal('species_reference_mapping', {'population': ['software'], 'references': []})
    path, proof = tmp_path/'ref.json', tmp_path/'proof.json'
    write_new(path, artifact)
    write_new(proof, {'canonical_seal': artifact['sha256'], 'serialized_sha256': file_sha(path)})
    assert common.read_evaluation(path, 'species_reference_mapping', proof) == artifact
    with path.open('ab') as out:
        out.write(b'\n')
    with pytest.raises(ValueError, match='checksum'):
        common.read_evaluation(path, 'species_reference_mapping', proof)


def test_recall_exact_denominators_empty_and_short_lists():
    result = retrieval(population())
    assert result['recall']['1']['numerator'] == 2 and result['recall']['1']['denominator'] == 4
    assert result['recall']['3']['numerator'] == 3
    assert result['recall']['5'] == result['recall']['10']
    assert result['conditional_recall']['1'] == ratio(2, 3)
    assert result['conditional_recall']['10'] == ratio(3, 3)
    assert result['empty_candidates'] == 1 and result['first_matching_rank']['2'] == 1


def test_multiple_matching_options_count_one_species():
    item = row(); item['mapped_chebi_ids'] = ['CHEBI:1', 'CHEBI:2']
    result = retrieval([item])
    assert result['recall']['1'] == ratio(1, 1) and result['recall']['10'] == ratio(1, 1)


def test_matched_ranking_comparison_and_bypass():
    rows = population()
    result = paired(rows)
    assert [result[k] for k in ('both_agree', 'provisional_only_agrees', 'rank_one_only_agrees', 'neither_agrees')] == [1, 1, 1, 0]
    assert result['paired_species'] == 3 and result['net_agreement_change'] == 0
    assert paired(rows, llm_only=True)['paired_species'] == 2
    assert paired(rows, llm_only=True)['improved_cases'] == 1


def test_support_transitions_and_final_agreement():
    result = condition(population())
    assert result['ranking']['agreement_among_outputs'] == ratio(2, 3)
    assert result['identity_support']['removed_agreeing'] == 1 and result['identity_support']['removed_disagreeing'] == 0
    assert result['identity_support']['after']['agreement_among_outputs'] == ratio(1, 2)
    assert result['final']['full_population_recovery'] == ratio(1, 4)
    assert result['funnel'][0]['agreement'] is None


@pytest.mark.parametrize('change,expected', [
    ({'candidates': [], 'selection_origin': 'taxonomy_blocked'}, 'primary_route_taxonomy_blocked'),
    ({'candidates': [], 'selection_origin': 'unknown_classification'}, 'no_supported_retrieval_route'),
    ({'candidates': [], 'selection_origin': 'attempted_no_candidates'}, 'retrieval_returned_no_candidates'),
    ({'candidates': ['CHEBI:2'], 'provisional_id': 'CHEBI:2'}, 'mapped_identity_absent_from_top10'),
    ({'provisional_id': 'CHEBI:2'}, 'mapped_identity_retrieved_not_selected'),
    ({'supported_id': ''}, 'mapping_agreeing_identity_removed_by_support'),
    ({'qualifier_id': ''}, 'qualifier_or_handoff_exclusion')])
def test_mutually_exclusive_observable_failure_stages(change, expected):
    item = row(final=''); item.update(change)
    assert failure(item) == expected


def test_zero_denominators_and_granularity():
    assert ratio(0, 0)['proportion'] is None
    assert retrieval([])['conditional_recall']['10']['percent'] is None
    item = row()
    assert qualifier_comparison(item) == ('comparable_relationship_label', True)
    item['carrier_bound'] = True
    assert qualifier_comparison(item) == ('carrier_bound_granularity_unevaluable', None)


def test_evaluation_guard_blocks_inference_retrieval_and_export():
    from local_qwen import QwenSession
    from core.reaction import retrieval
    import libsbml
    with common.evaluation_only():
        for fn in (QwenSession.prepare, QwenSession.load, QwenSession.generate, retrieval.load_encoder,
                   retrieval.ReactionRetriever, libsbml.writeSBMLToFile):
            with pytest.raises(PermissionError, match='Prompt 13 prohibits'):
                fn(None)


def test_prior_artifact_preservation():
    common.preservation()
