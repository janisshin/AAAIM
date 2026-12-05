"""Prompt 10B-R3 native/runtime/frozen-input checks, without model generation."""
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1] / 'staged'
REPO = HERE.parents[3]
PRIMARY = HERE.parents[6]
assert Path(sys.executable).resolve() == (PRIMARY / 'aaaim/Scripts/python.exe').resolve()
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(REPO))

from prompt10b_identity import protected, verify_inputs, S001, MODEL_SHA256
from runner import file_sha, write_new


def main():
    import libsbml
    import libsbml._libsbml as native

    expected_native = '15f32998ec7285320b06d031be7586f969a78a22b2d5ede1161401e3837dd62a'
    assert metadata.version('python-libsbml') == libsbml.getLibSBMLDottedVersion() == '5.21.1'
    assert file_sha(Path(native.__file__)) == expected_native
    assert file_sha(S001) == MODEL_SHA256
    document = libsbml.readSBMLFromFile(str(S001))
    model = document.getModel()
    assert model is not None and model.getNumSpecies() == 101 and model.getNumReactions() == 94
    assert not any(document.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR for i in range(document.getNumErrors()))
    runtime = json.loads((STAGE / 'qwen_runtime.json').read_text())
    assert platform.python_version() == runtime['python'] and sys.platform == runtime['platform']
    actual = {name: metadata.version(name) for name in runtime['packages']}
    assert actual == runtime['packages']
    species_versions = {}
    for line in (STAGE / 'requirements-species-current.txt').read_text().splitlines():
        if line and not line.startswith('#'):
            name, version = line.split('==')
            assert metadata.version(name) == version
            species_versions[name] = version
    algorithm = json.loads((STAGE / 'algorithm_manifest.json').read_text())
    assert all(file_sha(REPO / name) == wanted for name, wanted in algorithm['files'].items())
    frozen, ranked, _ = verify_inputs()
    assert len(ranked['population']) == len(ranked['entities']) == 101
    assert len([row for row in frozen['rows'] if row.get('annotation')]) == 160
    baseline = protected()
    private = STAGE / '_runs/prompt10br3-checks'
    private.mkdir(exist_ok=False)
    all_prior = {str(p): file_sha(p) for root in (STAGE / '_runs', STAGE / '_approvals')
                 for p in root.rglob('*') if p.is_file() and not p.is_relative_to(private)}
    write_new(private / 'protected-before.private.json', baseline)
    write_new(private / 'all-prior-before.private.json', all_prior)
    result = {
        'checked_utc': datetime.now(timezone.utc).isoformat(), 'starting_commit': '5d70d71',
        'interpreter': str(Path(sys.executable)), 'python': platform.python_version(),
        'libsbml_distribution': metadata.version('python-libsbml'),
        'libsbml_native_version': libsbml.getLibSBMLDottedVersion(), 'native_sha256': expected_native,
        'native_import': 'pass', 's001_parse': 'pass', 'species': 101, 'reactions': 94,
        's001_sha256': file_sha(S001), 'runtime_packages': actual, 'species_dependency_versions': species_versions,
        'runtime_manifest_sha256': file_sha(STAGE / 'qwen_runtime.json'),
        'checkpoint_manifest_sha256': file_sha(STAGE / 'qwen_checkpoint.json'),
        'algorithm_manifest_sha256': file_sha(STAGE / 'algorithm_manifest.json'),
        'algorithm_file_hashes_match': True, 'frozen_parent_verification': 'pass',
        'frozen_retrieval_candidates': 160, 'provisional_identities': 56,
        'selection_origins': {'llm_selected': 45, 'single_candidate_bypass': 11},
        'protected_artifact_count': len(baseline), 'all_prior_artifact_count': len(all_prior),
        'user_reported_change': 'User manually disabled Smart App Control; setting not independently enumerated in R3',
        'verified_observation': 'Previously blocked unchanged native extension now loads and parses S001',
        'package_changes_by_agent': False, 'python_migration': False, 'additional_security_changes_by_agent': False,
        'microsoft_submission': False, 'formal_inference_during_blocked_attempts': False,
        'production_context': 'Requires fresh production preflight recorded separately'}
    write_new(HERE / 'environment_verification.json', result)
    print(json.dumps({k: result[k] for k in ('native_import','s001_parse','species','reactions',
          'frozen_retrieval_candidates','provisional_identities','algorithm_file_hashes_match','all_prior_artifact_count')}, indent=2))


if __name__ == '__main__':
    main()
