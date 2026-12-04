"""Verify audit joins, provenance and publication boundaries without inference."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import libsbml

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
WORKTREE = CASE.parents[1]
ROOT = WORKTREE.parents[2]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def rows(name):
    with (HERE/name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    assert Path(sys.executable).resolve() == (ROOT/'aaaim/Scripts/python.exe').resolve()
    inventory = json.loads((HERE/'model_inventory.json').read_text())
    manifest = json.loads((CASE/'manifest.json').read_text())
    checks = {}
    for key,entry in inventory['source_files'].items():
        assert sha(Path(entry['path'])) == entry['sha256']
        checks[key+'_original_unchanged'] = True
    source = ROOT/'benchmark/case_studies/cook_antotate/cook_antotate_roadmap.md'
    assert sha(source) == sha(CASE/'roadmap_phase0.md') == '1234d81be19f640ab740d660ad3ae77c7fe8fedafa68d03bd5bde109eb2d63f7'
    checks['original_roadmap_preserved'] = True
    assert sha(CASE/'roadmap.md') == manifest['roadmap']['sha256']
    assert manifest['approved_species_selection_model'] is None and manifest['approved_reaction_selection_model'] is None
    assert manifest['original_model']['role']=='sole prediction source'
    assert manifest['reference_inputs']['S005']['role']=='secondary reference only'
    checks['manifest_roles_and_approval_gates'] = True
    species,reactions,refs = rows('species_inventory.csv'),rows('reaction_inventory.csv'),rows('reference_annotations.csv')
    assert len(species)==101 and len(reactions)==94 and len(refs)==63
    assert len({r['entity_id'] for r in species})==101 and len({r['entity_id'] for r in reactions})==94
    assert sum(r['eligibility']=='eligible' for r in species)==60
    assert sum(r['eligibility']=='eligible' for r in reactions)==57
    assert sum(r['namespace']=='kegg.compound' for r in refs)==51
    assert all(r['s005_agrees']=='True' for r in refs)
    reference_lines = Path(inventory['source_files']['S004']['path']).read_text(encoding='utf-8').splitlines()
    for r in refs:
        line = reference_lines[int(r['s004_line'])-1]
        assert line.startswith(r['entity_id']+' identity ') and r['original_uri'] in line
    checks['entity_counts_and_reference_line_provenance'] = True
    assert len(rows('evaluation_eligibility.csv'))==195
    for name,n in [('species_id_mapping.csv',101),('reaction_id_mapping.csv',94)]:
        mapping = rows(name)
        assert len(mapping)==n
        assert all(r['s001_id']==r['s004_id']==r['s005_id'] and r['same_structural_record']=='True' for r in mapping)
    comparisons = json.loads((HERE/'structural_comparison.json').read_text())
    assert all(all(v['structural_sections_equal'].values()) for v in comparisons.values())
    assert comparisons['S004_S005']['reference_annotations_equal']
    checks['version_mapping_and_structural_invariants'] = True
    derived = Path(inventory['conversion']['output_path'])
    assert sha(derived)==inventory['conversion']['sha256']
    document = libsbml.readSBMLFromFile(str(derived))
    assert document.getNumErrors()==0
    model = document.getModel()
    assert model.getNumSpecies()==101 and model.getNumReactions()==94
    assert all(not x.isSetAnnotation() and x.getNumCVTerms()==0 for x in [model,*model.getListOfAllElements()])
    checks['derived_input_has_no_reference_annotations'] = True
    ignored = subprocess.check_output(['git','-C',str(WORKTREE),'check-ignore',str(derived)],text=True).strip()
    assert ignored
    changed_pipeline = subprocess.check_output(['git','-C',str(WORKTREE),'diff',
        manifest['base_commit'],'--name-only','--','core','utils','benchmark/scripts','benchmark/phase3'],text=True).strip()
    assert not changed_pipeline
    checks['derived_model_ignored_and_pipeline_unchanged'] = True
    original_status = subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain=v1','--untracked-files=normal'],text=True).strip().splitlines()
    phase0_status = json.loads((CASE/'repository_setup.json').read_text())['original_status']
    assert original_status==phase0_status
    checks['primary_working_copy_status_preserved'] = True
    required = ['model_inventory.json','model_version_comparison.md','species_inventory.csv','reaction_inventory.csv',
        'species_id_mapping.csv','reaction_id_mapping.csv','reference_annotations.csv','evaluation_eligibility.csv',
        'leakage_audit.md','species_reaction_handoff.md','phase1_report.md','selection_model_inventory.md']
    assert all((HERE/p).is_file() for p in required)
    oversized = [str(p.relative_to(CASE)) for p in CASE.rglob('*')
                 if p.is_file() and 'prediction_inputs' not in p.parts and p.stat().st_size>2_000_000]
    assert not oversized
    checks['required_artifacts_present_and_no_large_publishable_files'] = True
    result = {'checks':checks,'all_passed':True,'interpreter':sys.executable,
        'annotation_retrieval_selection_inference_runs':0,
        'scope':'Structural/provenance/publication checks only; no biological validity or runtime inference claimed'}
    (HERE/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
