"""Final Phase 3D production retrieval instrumentation; no generative transport.

Catalog/model/enrichment/ranking functions are the unchanged public production
implementation. This module records their scores/provenance and enforces gates.
"""
from collections import Counter
from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from local_qwen import offline
from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, write_new

PRIMARY = REPO.parents[2]
ENCODER = PRIMARY / 'benchmark/case_studies/may_sershen_retrieval_ablation/_cache/encoder'
CATALOG = REPO / 'data/kegg/kegg_reaction_features.lzma'
FINAL = REPO / 'benchmark/phase3d/final_integration'
REFERENCE = PRIMARY / 'benchmark/integration_worktrees/phase3d_enrichment/benchmark/phase3d/final_integration'
EVIDENCE = HERE / 'prompt11_evidence'
PRIVATE = HERE / '_runs/prompt11-preflight'
CONFIG = {'ec_policy': 'P1', 'dense_representation': 'Q2', 'device': 'cpu', 'dtype': 'float32',
          'batch_size': 64, 'cpu_threads': 8, 'blas_threads': 4, 'component_depth': 100,
          'rrf_k': 60, 'top_k': 10, 'max_length': 256, 'pooling': 'cls', 'normalization': 'l2',
          'bm25_k1': 1.2, 'bm25_b': 0.75, 'tie_break': 'KEGG identifier ascending'}


def setup():
    if Path(sys.executable).resolve() != (PRIMARY / 'aaaim/Scripts/python.exe').resolve():
        raise SystemExit('Use the existing primary aaaim interpreter')
    sys.path.insert(0, str(REPO))


@contextmanager
def retrieval_only():
    """Read-only network/transport/generation/write barriers; CPU encoder forwards allowed."""
    setup()
    from core import llm_interface, annotation_workflow, identity_support, qualifier_workflow
    from core.reaction import grounded, annotation_workflow as reaction_workflow
    import transformers
    def forbidden(*args, **kwargs):
        raise RuntimeError('Prompt 11 forbids generative inference, selection, annotation writes and species re-execution')
    with offline(), ExitStack() as stack:
        for module, names in ((llm_interface, ['query_llm', 'query_llm_message']),
                              (annotation_workflow, ['query_llm', 'query_llm_message', 'rank_species_annotations_with_llm', 'annotate_model', 'annotate_single_model', '_generate_recommendation_table']),
                              (identity_support, ['assess_species_identity_support']),
                              (qualifier_workflow, ['predict_species_qualifiers']),
                              (grounded, ['execute_payload', 'annotate_grounded']),
                              (reaction_workflow, ['rank_kegg_annotations_with_llm', 'curate_reactions_kegg_rulebased', 'run_kegg_annotation_workflow_rulebased']),
                              (transformers.GenerationMixin, ['generate'])):
            for name in names:
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, forbidden))
        import libsbml
        stack.enter_context(patch.object(libsbml, 'writeSBMLToFile', forbidden))
        yield


def source_resources():
    setup()
    from core.reaction import retrieval, query_enrichment
    selected = json.loads((FINAL / 'selected_method.json').read_text())
    for key, value in retrieval.CONFIG.items():
        if selected.get(key) != value:
            raise RuntimeError('Final production retrieval configuration conflict: ' + key)
    if (selected['ec_policy'], selected['dense_representation'], selected['bm25_query_version'], selected['dense_query_version']) != (
            'P1', 'Q2', query_enrichment.LEXICAL_QUERY_VERSION, query_enrichment.DENSE_QUERY_VERSION):
        raise RuntimeError('Final P1/Q2 serializer conflict')
    retrieval.verify_model_dir(ENCODER)
    archive = PRIMARY / 'benchmark/dist/aaaim-phase3b-selected-epoch1-inference.zip'
    if file_sha(CATALOG) != retrieval.CATALOG_SHA256 or file_sha(archive) != retrieval.ARCHIVE_SHA256:
        raise RuntimeError('Selected catalog/archive integrity failure')
    _, _, chemical = query_enrichment.load_chemical_resources()
    expected = json.loads((FINAL / 'resource_manifest.json').read_text())
    if chemical != expected['chemical_resources']:
        raise RuntimeError('Canonical enrichment resource fingerprint mismatch')
    files = ['core/reaction/retrieval.py', 'core/reaction/species_evidence.py', 'core/reaction/query_enrichment.py',
             'core/reaction/compact_query.py', 'core/reaction/grounded.py', 'core/reaction/annotation_workflow.py']
    model_files = json.loads((ENCODER / 'archive_manifest.json').read_text())['files']
    return {'selected_method': selected, 'case_configuration': CONFIG,
            'catalog_sha256': file_sha(CATALOG), 'archive_sha256': file_sha(archive),
            'encoder_manifest_sha256': file_sha(ENCODER / 'archive_manifest.json'),
            'encoder_files': {row['path']: row['sha256'] for row in model_files},
            'chemical_resources': chemical, 'source_sha256': {p: file_sha(REPO / p) for p in files},
            'runtime': {name: metadata.version(name) for name in ('torch', 'transformers', 'numpy', 'pandas', 'tokenizers', 'safetensors', 'python-libsbml', 'threadpoolctl')},
            'reference_runtime': expected['identity'], 'selected_method_sha256': file_sha(FINAL / 'selected_method.json')}


def configure_cpu():
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(8)
    threadpool_limits(limits=4, user_api='blas')


def measured_rank(function, *args, **kwargs):
    """Capture the actual production local score array at return; do not recompute it."""
    captured = {}
    code = function.__func__.__code__ if hasattr(function, '__func__') else function.__code__
    previous = sys.getprofile()
    def profile(frame, event, arg):
        if frame.f_code is code and event == 'return' and 'scores' in frame.f_locals:
            captured['scores'] = frame.f_locals['scores'].copy()
    try:
        sys.setprofile(profile)
        ids = function(*args, **kwargs)
    finally:
        sys.setprofile(previous)
    if 'scores' not in captured:
        raise RuntimeError('Production ranking instrumentation no longer matches source')
    return ids, captured['scores']


def components(worker, lexical, dense_text):
    from core.reaction import retrieval
    start = perf_counter()
    bm_ids, bm_scores = measured_rank(worker.bm25.rank, lexical, 100)
    bm_end = perf_counter()
    vector = worker.encode([dense_text])[0]
    encoded = perf_counter()
    dense_ids, dense_scores = measured_rank(worker.dense_ranking, vector, 100)
    ranked = perf_counter()
    captured = {}
    previous = sys.getprofile()
    def profile(frame, event, arg):
        if frame.f_code is retrieval.fusion.__code__ and event == 'return':
            captured['scores'] = dict(frame.f_locals['scores'])
            captured['order'] = list(arg)
    try:
        sys.setprofile(profile)
        evidence = retrieval.evidence_for(worker.catalog, bm_ids, dense_ids)
    finally:
        sys.setprofile(previous)
    if 'scores' not in captured:
        raise RuntimeError('Production fusion instrumentation mismatch')
    # Production complete-catalog fusion has a zero-score tail. Never pad a
    # genuinely short/empty component union with unrelated tail records.
    evidence = [r for r in evidence if r['bm25_rank'] is not None or r['trained_biencoder_rank'] is not None]
    end = perf_counter()
    return {'bm25': bm_ids, 'dense': dense_ids, 'evidence': evidence,
            'bm25_scores': bm_scores, 'dense_scores': dense_scores, 'vector': vector,
            'fusion_scores': captured['scores'], 'fusion_order': captured['order'],
            'timing': {'bm25_s': bm_end - start, 'dense_encode_s': encoded - bm_end,
                       'dense_rank_s': ranked - encoded, 'fusion_s': end - ranked}}


def memory_peak():
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('faults', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('peak', 'working', 'peak_paged', 'paged', 'peak_nonpaged', 'nonpaged', 'pagefile', 'peak_pagefile')]
    data = Counters()
    data.cb = ctypes.sizeof(data)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    fn = ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    return int(data.peak) if fn(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb) else None


def parity():
    import numpy as np
    import torch
    from core.reaction import retrieval
    start = perf_counter()
    resources = source_resources()
    configure_cpu()
    PRIVATE.mkdir(parents=True, exist_ok=False)
    worker = retrieval.ReactionRetriever(retrieval.RetrievalResources(str(CATALOG), str(ENCODER), device='cpu', batch_size=64))
    initialized = perf_counter()
    if worker.embeddings.dtype != np.float32 or worker.embeddings.shape != (12312, 384) or any(
            p.dtype != torch.float32 or p.device.type != 'cpu' for p in worker.model.parameters()):
        raise RuntimeError('Production CPU float32 encoder condition violated')
    matrix = PRIVATE / 'documents.npy'
    np.save(matrix, worker.embeddings)
    corpus = [{'kegg_id': kid, 'text': retrieval.document_text(kid, worker.catalog[kid])} for kid in worker.ids]
    corpus_hash = digest(corpus)
    index_hash = digest({'lengths': worker.bm25.lengths, 'idf': {k: float(v) for k, v in sorted(worker.bm25.idf.items())},
                         'postings': dict(sorted(worker.bm25.postings.items()))})
    fixture = json.loads((ENCODER / 'inference_fixture.json').read_text())
    docs = worker.encode([d['text'] for d in fixture['documents']])
    queries = worker.encode(fixture['queries'])
    ids = [d['id'] for d in fixture['documents']]
    ranks = [[ids[i] for i in sorted(range(len(ids)), key=lambda i: (-float((docs @ v)[i]), ids[i]))] for v in queries]
    toy = ranks == fixture['expected_rankings']
    archive = REFERENCE / 'production_top100.npz'
    freeze = json.loads((REFERENCE / 'candidate_freeze.json').read_text())
    if file_sha(archive) != freeze['production_top100_sha256']:
        raise RuntimeError('Archived CPU candidate freeze integrity failure')
    z = np.load(archive, allow_pickle=False)
    # Authorized existing development-case parity fixture only; no validation/test labels are read.
    may = [json.loads(line) for line in (REFERENCE / '_cache/may_public_reaction_evidence.jsonl').read_text(encoding='utf-8').splitlines()]
    lookup = {tuple(key): i for i, key in enumerate(z['keys']) if key[0] == 'May-Sershen'}
    if len(may) != len(lookup) or len(may) != 22 or z['ids'].tolist() != worker.ids:
        raise RuntimeError('Authorized parity fixture membership/catalog mismatch')
    matches = Counter()
    details = []
    for row in may:
        idx = lookup[('May-Sershen', row['reaction_id'])]
        current = components(worker, row['query_enrichment']['bm25_query'], row['query_enrichment']['dense_query'])
        fused = retrieval.fusion([current['bm25'], current['dense']], worker.ids)[:100]
        record = {'reaction_id': row['reaction_id']}
        for name, values in (('bm25', current['bm25']), ('dense', current['dense']), ('rrf', fused)):
            expected = z['ids'][z[name][idx]].tolist()
            record[name + '_membership_equal'] = set(values) == set(expected)
            record[name + '_ordered_top100_equal'] = values == expected
            record[name + '_ordered_top10_equal'] = values[:10] == expected[:10]
            matches[name + '_top100'] += values == expected
            matches[name + '_top10'] += values[:10] == expected[:10]
        details.append(record)
    reference_matrix = REFERENCE / '_cache/production_documents.npy'
    old_manifest = json.loads((REFERENCE / '_cache/production_documents.json').read_text())
    if file_sha(reference_matrix) != old_manifest['matrix_sha256']:
        raise RuntimeError('Archived CPU document matrix integrity failure')
    old = np.load(reference_matrix)
    passed = toy and all(matches[k + '_top100'] == 22 for k in ('bm25', 'dense', 'rrf'))
    report = {'passed': passed, 'criterion': 'Exact synthetic fixture rankings and exact ordered Top-100 BM25/dense/RRF on the 22 existing May-Sershen CPU verification cases; no new numerical tolerance',
              'criterion_sources': ['encoder/inference_fixture.json: ranking equality is the cross-platform portable check',
                                    'benchmark/phase3d/final_integration/query_parity_report.md: all 22 May Top-100 orders match'],
              'fixture_passed': toy, 'parity_cases': 22, 'matches': dict(matches),
              'reference_configuration': old_manifest['identity'], 'current_configuration': worker.provenance,
              'matrix_sha256': file_sha(matrix), 'reference_matrix_sha256': file_sha(reference_matrix),
              'matrix_byte_equal': file_sha(matrix) == file_sha(reference_matrix),
              'max_absolute_document_vector_difference': float(np.max(np.abs(worker.embeddings - old))),
              'numerical_tolerance_used': None, 'archived_dense_scores_available': False,
              'score_limit': 'Archived component IDs and document vectors exist; full historical dense similarity arrays are not available. RRF scores are rank-determined.',
              'bm25_corpus_sha256': corpus_hash, 'bm25_index_sha256': index_hash,
              'resource_initialization_seconds': initialized - start,
              'total_seconds': perf_counter() - start, 'peak_process_working_set_bytes': memory_peak(),
              'cook_formal_reactions_retrieved': 0, 'generative_calls': 0,
              'resource_manifest': resources, 'reference_top100_sha256': file_sha(archive),
              'details_sha256': digest(details)}
    write_new(PRIVATE / 'parity-details.private.json', details)
    write_new(EVIDENCE / 'cpu_parity.json', report)
    write_new(PRIVATE / 'matrix-manifest.json', {'resources': resources, 'matrix_sha256': file_sha(matrix),
                                               'corpus_sha256': corpus_hash, 'index_sha256': index_hash})
    print(json.dumps({k: report[k] for k in ('passed', 'fixture_passed', 'matches', 'matrix_byte_equal', 'max_absolute_document_vector_difference', 'resource_initialization_seconds')}), flush=True)


if __name__ == '__main__':
    setup()
    if sys.argv[1:] != ['--parity']:
        raise SystemExit('Explicit --parity required')
    with retrieval_only():
        parity()
