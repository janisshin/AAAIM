"""Full candidate-record persistence tests; no biological retrieval."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt11r import full_fixture, persistence_probe
from prompt11_recovery import checkpoint, read_checkpoints, validate_record


def test_full_candidate_checkpoint_final_readback_and_failure_survival(tmp_path):
    proof = persistence_probe(tmp_path)
    assert proof['bm25_candidates'] == proof['dense_candidates'] == 100
    assert proof['fused_union_candidates'] == 120
    assert proof['selection_candidates'] == 10
    assert proof['full_arrays_scores_provenance_roundtrip']
    assert proof['independent_readback_validated']
    assert proof['induced_final_sealing_failure'] and proof['completed_checkpoints_survived']


def test_component_provenance_and_order_validated(tmp_path):
    result = full_fixture()
    checkpoint(tmp_path, 1, result)
    with pytest.raises(ValueError, match='identity/canonical digest'):
        read_checkpoints(tmp_path, ['another_fixture'])
    result['rrf'][0]['bm25_rank'] = 999
    with pytest.raises(ValueError, match='provenance'):
        validate_record(result)
    path = tmp_path / 'reaction-checkpoints/001.json'
    with path.open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError, match='serialized checksum'):
        read_checkpoints(tmp_path, ['software_fixture'])
