"""No inference: persistence regressions for the proposed, unapproved recovery."""
from copy import deepcopy
from pathlib import Path
import sys
import subprocess

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_normalization import load_json
from runner import MODEL_SHA256, seal, validate, no_evaluation_data
from prompt11_recovery import prediction_resources, checkpoint, proposal


def test_actual_preflight_resources_reproduce_original_guard_failure():
    resources = load_json(HERE / 'prompt11_evidence/cpu_parity.json')['resource_manifest']
    with pytest.raises(ValueError, match='Evaluation-only data'):
        seal('reactions_frozen', MODEL_SHA256, {'resources': resources})


def test_current_resource_manifest_roundtrip_keeps_isolation_guard():
    resources = load_json(HERE / 'prompt11_evidence/cpu_parity.json')['resource_manifest']
    original = deepcopy(resources)
    current = prediction_resources(resources)
    assert resources == original and 'reference_runtime' not in current
    frozen = seal('reactions_frozen', MODEL_SHA256, {'resources': current}, algorithm_sha256='synthetic')
    assert validate(frozen, 'reactions_frozen', MODEL_SHA256, 'synthetic')['resources'] == current
    current['ground_truth_ids'] = ['R00001']
    with pytest.raises(ValueError, match='Evaluation-only data'):
        no_evaluation_data(current)


def test_per_reaction_persistence_survives_final_seal_failure(tmp_path):
    record = {'reaction_id': 'synthetic', 'status': 'successful_with_no_candidates', 'selection_candidates': [], 'bm25': [], 'dense': [], 'rrf': []}
    proof = checkpoint(tmp_path, 1, record)
    assert proof['ordinal'] == 1
    with pytest.raises(ValueError):
        seal('reactions_frozen', MODEL_SHA256, {'reference_runtime': {}})
    assert load_json(tmp_path / 'reaction-checkpoints/001.json') == record
    with pytest.raises(FileExistsError):
        checkpoint(tmp_path, 1, record)


def test_checkpoint_rejects_evaluation_content(tmp_path):
    with pytest.raises(ValueError, match='Evaluation-only data'):
        checkpoint(tmp_path, 1, {'reference_model': 'synthetic'})
    assert not list(tmp_path.rglob('*.json'))


def test_proposed_patch_compiles_without_mutating_executed_adapter():
    source = subprocess.check_output(['git', 'show', 'f56bc6715128762dee24cb6f42f6b7e041b90738:benchmark/cook_antotate/staged/prompt11_run.py']).decode('utf-8')
    current = (HERE / 'prompt11_run.py').read_text(encoding='utf-8')
    proposed, patch = proposal(source)
    compile(proposed, 'proposed_prompt11_run.py', 'exec')
    assert (HERE / 'prompt11_run.py').read_text(encoding='utf-8') == current
    assert "'resources': current_resources" in proposed and 'recovery-v1' in proposed
    assert patch.startswith('--- a/') and '@@ -' in patch
    assert "journal('reaction_checkpoint'" in proposed
