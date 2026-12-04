"""Reconcile Phase 1 audit metadata into the case manifest; no model execution."""
import json
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = HERE.parent


def main():
    path = CASE / 'manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    if 'staged_runner' in manifest:
        raise SystemExit('Phase 1 manifest updater is historical; use staged/record_preparation.py for preparation metadata')
    inventory = json.loads((HERE/'model_inventory.json').read_text())
    original = inventory['source_files']['S001']
    manifest.update(schema='cook-antotate-phase1-v1', phase=1,
        phase0_input_role_correction='S005 was incorrectly identified as prediction input in Phase 0; S001 alone is prediction source',
        original_model={**original,'filename':'pcbi.1014227.s001.txt',
            'relative_path':'benchmark/case_studies/cook_antotate/pcbi.1014227.s001.txt',
            'source_commit':None,'observed_at_commit':'05118d35e4ea26eaa5acba064a3f0172a4aac617',
            'source_commit_note':'Untracked local input; checkout observation is not source provenance',
            'preserved_in_place':True},
        prediction_inputs={'sole_original':original,'derived_sbml':inventory['conversion'],
                           'allowed_model_specific_information':'S001 only'},
        reference_inputs={k:inventory['source_files'][k] for k in ['S004','S005']},
        state='Phase 1 complete; no annotation, retrieval, selection, inference, installation or download',
        execution_plan='roadmap.md',
        primary_condition='S001 -> species retrieval/freeze -> explicitly approved species selection -> final Phase 3D retrieval/freeze -> explicitly approved reaction selection',
        approved_species_selection_model=None, approved_reaction_selection_model=None,
        selection_approval_required_for=['paid API','free API','local models'],
        manual_reference_corrections_in_primary_condition=False,
        inventory='metadata_audit/model_inventory.json',
        handoff_audit='metadata_audit/species_reaction_handoff.md',
        selector_inventory='metadata_audit/selection_model_inventory.md',
        phase1_report='metadata_audit/phase1_report.md',
        publication={'authorized_remote':'origin','remote_url':'https://github.com/janisshin/AAAIM.git',
            'branch_url':'https://github.com/janisshin/AAAIM/tree/benchmark/cook-antotate-case-study',
            'scope':'Case-study documentation, scripts and scrubbed metadata only; original and derived model files excluded',
            'commit_identity':'Resolve branch HEAD; actual published SHA reported in final response and local ignored publication_receipt.json'})
    if 'selection' in manifest:
        manifest['historical_selection_defaults_unapproved'] = manifest.pop('selection')
    def sha(p):
        with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
    manifest['roadmap'] = {'source':'User Amendment to Prompt 2, December 4, 2026',
        'copy':'roadmap.md','sha256':sha(CASE/'roadmap.md'),
        'original_source_roadmap':manifest['local_source_files'][0],
        'original_preserved_copy':'roadmap_phase0.md',
        'original_copy_sha256':sha(CASE/'roadmap_phase0.md'),
        'source_vs_original_copy_byte_identical':True,
        'substantive_changes':'Correct S001 input role; split retrieval/selection phases; require explicit selection approval for all models'}
    path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
