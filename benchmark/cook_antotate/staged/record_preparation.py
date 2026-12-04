"""Record completed preparation only; never grants execution/model approval."""
import json
import xml.etree.ElementTree as ET
import subprocess
from pathlib import Path
from runner import file_sha, digest

HERE=Path(__file__).resolve().parent
CASE=HERE.parent


def main():
    path=CASE/'manifest.json'
    manifest=json.loads(path.read_text(encoding='utf-8-sig'))
    if any(manifest.get(key) for key in ['approved_normalization_model','approved_species_selection_model','approved_reaction_selection_model']):
        raise SystemExit('Refusing to overwrite approved execution state with preparation metadata')
    manifest.update(state='Staged preparation complete; actual normalization, retrieval and selection not executed',
        annotation_population={'count':101,'source':'All S001 species; Phase 1 categories are descriptive only'},
        raw_identifier_only_condition=False,
        normalization_and_classification_method='Established AAAIM AUTO structured workflow with source context',
        approved_normalization_model=None,approved_species_selection_model=None,approved_reaction_selection_model=None,
        staged_runner={'entry':'staged/runner.py','adapter':'staged/production_adapter.py',
            'documentation':'staged/README.md','report':'staged/preparation_report.md',
            'algorithm_manifest':'staged/algorithm_manifest.json',
            'algorithm_manifest_sha256':digest(json.loads((HERE/'algorithm_manifest.json').read_text())),
            'normalization_proposal':'staged/normalization.proposed.json',
            'approval_proposal':'staged/normalization.approval.proposed.json','any_llm_approved':False,
            'species_retrieval':'staged/species_retrieval.json','candidate_depth':10,
            'taxonomy_policy':'No default human/mouse assumption; blocked taxon-dependent queries remain unannotated',
            'evaluation':'staged/evaluate.py','evaluation_catalog_preparer':'staged/prepare_evaluation.py',
            'test_results':'staged/test_results.xml','runtime':'staged/runtime_assessment.json'},
        execution_gates=['normalization/classification model approval','species selection and associated stages approval',
                         'reaction selection model approval'],
        independent_reaction_reference_curation='deferred; missing reaction references do not block annotation',
        historical_phase1_manifest='manifest_phase1.json')
    if (HERE/'test_results.xml').exists():
        suite=ET.parse(HERE/'test_results.xml').getroot().find('testsuite')
        manifest['staged_runner']['tests']={key:int(suite.attrib[key]) for key in ['tests','failures','errors','skipped']}
    manifest['roadmap']['sha256']=file_sha(CASE/'roadmap.md')
    manifest['roadmap']['current_authority']='User Prompt 3: staged preparation and all-101-species scope'
    manifest['roadmap']['historical_phase1_copy']='roadmap_phase1.md'
    manifest['roadmap']['substantive_changes']='All 101 attempted via established AUTO normalization; staged runner authorized, models remain unapproved'
    path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    source_entries=[manifest['prediction_inputs']['sole_original'],*manifest['reference_inputs'].values()]
    assert all(file_sha(e['path'])==e['sha256'] for e in source_entries)
    algorithm=json.loads((HERE/'algorithm_manifest.json').read_text())
    repo=CASE.parents[1]
    assert all(file_sha(repo/rel)==wanted for rel,wanted in algorithm['files'].items())
    proposed=json.loads((HERE/'normalization.approval.proposed.json').read_text())
    assert proposed['approved'] is False and proposed['contract_sha256']==digest(proposed['contract'])
    assert proposed['contract']['algorithm_sha256']==manifest['staged_runner']['algorithm_manifest_sha256']
    assert not subprocess.check_output(['git','-C',str(repo),'diff','5453670640e09a395bb8142cd35fcac7ed95f16c',
                                       '--name-only','--','core','utils','benchmark/scripts','benchmark/phase3'],text=True).strip()
    checks={'original_model_checksums_preserved':True,'production_and_benchmark_sources_unchanged':True,
            'algorithm_hashes_verified':True,'normalization_approval_false':True,
            'annotation_attempt_scope':101,'actual_llm_or_retrieval_runs':0,
            'test_result':manifest['staged_runner'].get('tests',{}),
            'environment_installations':0,'original_and_phase1_roadmaps_preserved':True}
    (HERE/'preparation_checks.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
