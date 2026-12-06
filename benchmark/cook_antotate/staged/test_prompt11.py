"""Synthetic retrieval gates; no model generation or reference-assisted prediction."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import libsbml
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import prompt11_handoff as handoff
import prompt11_run as run
import prompt11_retrieval as audit
from core.reaction import retrieval, species_evidence as ev, query_enrichment as enrich


def parent():
    rows = {}
    for i in range(101):
        category = 'supported' if i < 54 else 'unresolved' if i < 56 else 'missing'
        origin = 'qwen' if i < 56 else 'taxonomy_blocked' if i < 95 else 'attempted_no_candidates' if i < 100 else 'unknown_classification'
        rows[f's{i}'] = {'provisional_candidate': {'id': f's{i}', 'annotation': f'CHEBI:{i + 1}', 'type': 'chemical', 'component_id': ''} if i < 56 else None,
            'identity_status': category, 'qualifier_status': 'available' if i < 54 else 'ineligible',
            'qualifier': 'is' if i < 54 else '', 'effective_type': 'chemical', 'selection_origin': origin,
            'eligible_for_future_accepted_species_handoff': i < 54,
            'identity_provenance': 'fixture', 'qualifier_provenance': 'fixture'}
    return {'population': list(rows), 'entities': rows}


def test_handoff_all_species_and_parent_immutable():
    p = parent()
    old = deepcopy(p)
    h = handoff.construct(p)
    assert p == old and h['population'] == p['population']
    assert h['category_counts'] == {'accepted_supported_chemical_is': 54, 'identity_unresolved': 2, 'taxonomy_blocked': 39, 'chemical_retrieval_miss': 5, 'unknown_classification': 1}
    assert all(not r['annotation'] and r['qualifier_status'] == 'abstain' for r in h['handoff_rows'][54:])
    assert not h['reaction_selection_authorized']
    for r in h['handoff_rows'][:54]:
        assert r['annotation'] == p['entities'][r['id']]['provisional_candidate']['annotation']


@pytest.mark.parametrize('change', [dict(identity_status='unresolved'), dict(qualifier_status='unavailable'), dict(qualifier='hasPart'), dict(qualifier='isVersionOf'), dict(eligible_for_future_accepted_species_handoff=False)])
def test_handoff_rejects_ineligible(change):
    p = parent()
    p['entities']['s0'].update(change)
    assert not handoff.construct(p)['handoff_rows'][0]['accepted_annotation']


def test_handoff_rejects_components():
    p = parent()
    p['entities']['s0']['provisional_candidate']['component_id'] = 'subunit'
    assert not handoff.construct(p)['handoff_rows'][0]['accepted_annotation']


def synthetic_model():
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId('fixture')
    c = m.createCompartment(); c.setId('c'); c.setConstant(True)
    for sid in ('a', 'b'):
        s = m.createSpecies(); s.setId(sid); s.setName('unannotated_' + sid); s.setCompartment('c')
        s.setBoundaryCondition(False); s.setHasOnlySubstanceUnits(False); s.setConstant(False)
        s.setMetaId('meta_' + sid)
        term = libsbml.CVTerm(libsbml.BIOLOGICAL_QUALIFIER)
        term.setBiologicalQualifierType(libsbml.BQB_IS); term.addResource('https://identifiers.org/chebi/CHEBI:999')
        s.addCVTerm(term)
    r = m.createReaction(); r.setId('rx'); r.setReversible(False)
    for create, sid in ((r.createReactant, 'a'), (r.createProduct, 'b')):
        ref = create(); ref.setSpecies(sid); ref.setStoichiometry(1); ref.setConstant(True)
    return doc


def test_explicit_missing_blocks_native_fallback_and_preserves_equation(tmp_path):
    doc = synthetic_model()
    frame = pd.DataFrame([{'id': sid, 'annotation': '', 'identity_status': 'missing', 'qualifier_status': 'abstain'} for sid in ('a', 'b')])
    result = ev.species_evidence(doc.getModel(), frame)
    assert all(not row['chebi'] and row['records'][0]['source'] == 'recommendation' for row in result.values())
    assert ev.species_evidence(doc.getModel())['a']['chebi'] == ['CHEBI:999']
    path = tmp_path / 'synthetic.sbml'
    libsbml.writeSBMLToFile(doc, str(path))
    with patch.object(enrich, 'load_chemical_resources', return_value=({}, {}, {})):
        q = ev.build_queries(path, frame)[0]
    assert q['reaction_equation'] == 'a => b'
    assert 'unannotated_a' in q['query'] and 'unannotated_b' in q['query']
    assert '999' not in q['query']


@pytest.mark.parametrize('qualifier,component,status', [('hasPart', '', 'supported'), ('isVersionOf', '', 'supported'), ('is', 'subunit', 'supported'), ('is', '', 'unresolved')])
def test_production_eligibility(qualifier, component, status):
    doc = synthetic_model()
    result = ev.species_evidence(doc.getModel(), pd.DataFrame([{'id': 'a', 'annotation': 'CHEBI:1', 'identity_status': status, 'qualifier': qualifier, 'component_id': component}]))
    assert not result['a']['chebi']


def test_p1_q2_and_ec_eligibility():
    p = enrich.Participant('a', 'reactant', 1, canonical='canonical name', compounds=('C00001',))
    good = enrich.ECClaim('1.2.3.4', 'reaction_id', 'rx', 'source', 'EC1p2p3p4')
    bad = enrich.ECClaim('1.2.-.4', 'reaction_name', 'rx', 'source', 'EC 1.2.-.4')
    blocked = enrich.ECClaim('2.3.4.5', 'reaction_cvterm', 'rx', 'confirmed_target_derived', 'EC 2.3.4.5')
    lexical, dense = enrich.ReactionContext((p,), (good, bad, blocked)).retrieval_queries('Equation: a => b\nParticipants: a [species=a]; b [species=b]')
    assert 'C00001' in lexical and '1.2.3.4' in lexical
    assert '1.2.-.4' not in lexical and '2.3.4.5' not in lexical
    assert 'canonical name' in dense and 'C00001' not in dense
    assert not enrich.EC_VARIABLE.fullmatch('EC1234')


def worker(n=12):
    obj = object.__new__(retrieval.ReactionRetriever)
    obj.ids = [f'R{i:05d}' for i in range(n)]
    obj.catalog = {kid: {'NAME': 'fixture'} for kid in obj.ids}
    obj.bm25 = retrieval.BM25([{'kegg_id': kid, 'text': 'same'} for kid in obj.ids])
    obj.embeddings = np.ones((n, 2), dtype=np.float32)
    obj.encode = lambda texts: np.ones((len(texts), 2), dtype=np.float32)
    return obj


@pytest.mark.parametrize('n,status', [(12, 'successful_with_candidates'), (3, 'successful_with_short_list')])
def test_production_ranking_instrumentation_and_candidate_provenance(n, status):
    w = worker(n)
    result = audit.components(w, 'absent', 'fixture')
    assert result['bm25'] == result['dense'] == w.ids
    assert np.all(result['bm25_scores'] == 0)
    assert run.validate_result(w, result) == status
    assert result['fusion_scores'][w.ids[0]] == 2 / 61
    assert result['evidence'][0]['fused_score'] == round(2 / 61, 12)
    assert result['evidence'][0]['bm25_rank'] == result['evidence'][0]['trained_biencoder_rank'] == 1


def test_equal_rrf_tie_break_and_no_padding():
    assert retrieval.fusion([['R00002'], ['R00001']], ['R00002', 'R00001']) == ['R00001', 'R00002']
    w = worker()
    # Genuine zero-sized component universe: no fabricated catalog tail evidence.
    w.bm25 = retrieval.BM25([{'kegg_id': 'R00001', 'text': ''}])
    with patch.object(audit, 'measured_rank', return_value=([], np.zeros(12))):
        result = audit.components(w, '', '')
    assert not result['evidence']
    assert run.validate_result(w, result) == 'successful_with_no_candidates'


def test_operational_failure_is_not_empty_result():
    w = worker()
    w.encode = lambda _: (_ for _ in ()).throw(OSError('synthetic runtime failure'))
    with pytest.raises(OSError, match='runtime failure'):
        audit.components(w, '', '')


def test_ground_truth_query_rejected():
    with pytest.raises(ValueError, match='answer key'):
        retrieval.query_text({'ground_truth_ids': ['R00001']})


def test_parity_gate_is_strict():
    good = {'passed': True, 'fixture_passed': True, 'parity_cases': 22, 'matches': {k + '_top100': 22 for k in ('bm25', 'dense', 'rrf')}}
    run.require_parity(good)
    for field in ('passed', 'fixture_passed'):
        with pytest.raises((ValueError, RuntimeError, AssertionError)):
            run.require_parity(good | {field: False})
    bad = deepcopy(good); bad['matches']['dense_top100'] = 21
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        run.require_parity(bad)


def test_execution_barriers():
    from core import annotation_workflow
    from core.reaction import grounded
    import transformers
    with audit.retrieval_only():
        for function in (annotation_workflow.annotate_model, grounded.execute_payload, transformers.GenerationMixin.generate):
            with pytest.raises(RuntimeError, match='Prompt 11 forbids'):
                function()


def test_dense_production_tokenization_contract():
    # Check the real encoder path, using a synthetic forward and tokenizer.
    import torch
    calls = []
    w = worker()
    w.resources = retrieval.RetrievalResources('', '', device='cpu', batch_size=64)
    class Tokenizer:
        def __call__(self, texts, **kwargs):
            calls.append((len(texts), kwargs))
            return {'input_ids': torch.ones((len(texts), 256), dtype=torch.long)}
    class Model:
        def __call__(self, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.ones((len(kwargs['input_ids']), 256, 2)))
    w.tokenizer, w.model = Tokenizer(), Model()
    del w.encode
    vectors = w.encode(['long fixture'] * 65)
    assert [n for n, _ in calls] == [64, 1]
    assert all(options == {'padding': True, 'truncation': True, 'max_length': 256, 'return_tensors': 'pt'} for _, options in calls)
    assert vectors.dtype == np.float32 and np.allclose(np.linalg.norm(vectors, axis=1), 1)
