"""Snapshot read-only package/frozen-input checks after the recorded blocked probes.

Does not load libSBML, native libraries, Qwen, tokenizer, or evaluation data.
"""
from pathlib import Path
import importlib.metadata as metadata
import json
import hashlib
import sys
from collections import Counter

from diagnose_libsbml import collect,sha

HERE=Path(__file__).resolve().parent
CASE=HERE.parent
STAGE=CASE/'staged'
REPO=CASE.parents[1]
PRIMARY=REPO.parents[2]


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()


def main():
    assert Path(sys.executable).resolve()==(PRIMARY/'aaaim/Scripts/python.exe').resolve()
    package=collect(False)
    runtime=json.loads((STAGE/'qwen_runtime.json').read_text())
    actual={name:metadata.version(name) for name in runtime['packages']}
    differences={k:{'expected':v,'actual':actual[k]} for k,v in runtime['packages'].items() if actual[k]!=v}
    parents=[
        ('normalization',STAGE/'_runs/prompt8-qwen-nf4-exact-id.json',
         'c73bcf2d7ea866c57b31d3ed0727bd2025f86c5519b00bff0deda681a71f5873',
         '1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830'),
        ('frozen_retrieval',STAGE/'_runs/prompt9-species-primary/frozen.json',
         'bdda206a2a19b6ac947dcc2a270434eb9c630f59a96ada224e36d3ceb5e93c51',
         'b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4'),
        ('provisional_ranking',STAGE/'_runs/prompt10a-species-ranking/provisional.json',
         '6ce999020d2890de669987fe3dca5da91886c863ffcac7b32f389fd22d0832fa',
         'c5c54ce12ffe5d3333a52f1e953912740a9f7137681dad8997b1c96b742b92f5')]
    proofs={}
    ranked=None
    for name,path,wanted_bytes,wanted_seal in parents:
        artifact=json.loads(path.read_text(encoding='utf-8-sig'))
        bytehash=sha(path)
        canonical=digest({k:v for k,v in artifact.items() if k!='sha256'})
        assert bytehash==wanted_bytes and canonical==artifact['sha256']==wanted_seal
        proofs[name]={'path':str(path.relative_to(CASE)),'serialized_sha256':bytehash,
                      'canonical_seal':canonical,'matches_prior_checkpoint':True}
        if name=='provisional_ranking': ranked=artifact['payload']
    selected=[row for row in ranked['entities'].values() if row.get('eligible_for_identity_support')]
    assert len(ranked['population'])==len(ranked['entities'])==101 and len(selected)==56
    origins=dict(Counter(row['origin'] for row in selected))
    assert origins=={'llm_selected':45,'single_candidate_bypass':11}
    s001=CASE/'prediction_inputs/S001_unannotated.sbml'
    source=PRIMARY/'benchmark/case_studies/cook_antotate/pcbi.1014227.s001.txt'
    assert sha(s001)=='9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff'
    assert sha(source)=='b32e7e8cfe755aea356dad5df5b8c812c0c04856ddcfb8ef906c6d5c7f5d01e5'
    public={
        'date_local':'2026-12-04','timezone':'America/Los_Angeles',
        'starting_commit':'6e09f89430f151bef553d86c43926095d47fc213',
        'status':'blocked_by_application_control_no_remediation_or_formal_execution',
        'python':{k:package[k] for k in ['executable','python_version','architecture_bits','platform_machine',
            'sys_prefix','base_prefix','base_executable']},
        'python_libsbml_version':package['python_libsbml_version'],'native_files':package['native_files'],
        'installation':package['installation'],
        'recorded_import_diagnostics':{'contexts':['standard_agent','approved_outside_sandbox_diagnostic'],
            'both_failed':True,'exception':'DLL load failed while importing _libsbml: An Application Control policy has blocked this file.',
            'native_exception':'[WinError 4551] An Application Control policy has blocked this file',
            'winerror':4551,'errno':22,'hresult':'0x800711c7',
            'note':'Observed in this recovery session; snapshot script does not repeat native loading'},
        'ordinary_interactive_powershell':{'source':'User-provided traceback after running the requested diagnostic',
            'status':'failed','exception':'DLL load failed while importing _libsbml: An Application Control policy has blocked this file.',
            'native_winerror_not_separately_captured':True,
            'conclusion':'The observed import block is not specific to agent execution'},
        'policy_inventory_query':{'command':'CiTool.exe -lp -json','operation_result':-2147024891,
            'hresult':'0x80070005','status':'access_denied','read_only':True,
            'administrator_execution_not_attempted':True,'policy_changes':False,
            'scope':'Historical unprivileged checkpoint; see approved_policy_followup for later administrator result'},
        'windows_evidence':{'provider':'Microsoft-Windows-CodeIntegrity','event_ids':[3033,3077],
            'representative_records':[3001,3003],'representative_time_utc':'2026-12-05T03:41:31Z',
            'local_time_description':'December 4, 2026, approximately 7:41 PM PST',
            'finding':'The exact libSBML native extension did not meet Enterprise signing level requirements or violated Code Integrity policy.',
            'authenticode_status':'NotSigned','zone_identifier_stream_present':False,
            'applocker_exe_dll_matching_events':0,'applocker_msi_script_window':'No matching events in inspected two-day window',
            'limits':'Bounded recent-log inspection; not a full policy or transitive-DLL audit'},
        'runtime_package_versions':actual,'differences_from_qwen_runtime':differences,
        'qwen_runtime_manifest_sha256':sha(STAGE/'qwen_runtime.json'),
        'qwen_checkpoint_manifest_sha256':sha(STAGE/'qwen_checkpoint.json'),
        'prior_native_binary_hash_available':False,
        'prior_native_comparison_limit':'Prior manifests record version 5.21.1, not a successful-stage native-extension hash. Installed RECORD matches, but historical byte equality is not established.',
        'frozen_parents':proofs,'population':{'species':101,'provisional':56,'origins':origins},
        'candidate_and_retrieval_rank_preservation':'Exact Prompt 9/10A serialized-byte equality preserves all prior candidate rows, ranks and provenance; no values rewritten.',
        's001':{'source_antimony_sha256':sha(source),'derived_sbml_sha256':sha(s001),'modified':False},
        'fresh_production_preflight':'not run: native load stop condition remains',
        'full_regression_suite':'not rerun: native load stop condition remains; no partial/offline tests substituted',
        'formal_identity_requests':0,'approval_contract_created':False,'formal_journal_created':False,
        'qualifier_or_reaction_inference':False,'package_or_security_changes':False,
        'read_only_package_checks_not_formal_runtime_reapproval':True}
    inventory_path=HERE/'policy_inventory.json'
    if inventory_path.exists():
        inventory=json.loads(inventory_path.read_text(encoding='utf-8-sig'))
        assert inventory['administrator_token'] and inventory['exit_code']==inventory['inventory']['OperationResult']==0
        policies=inventory['inventory']['Policies']
        blocker=next(p for p in policies if p['PolicyID']=='0283ac0f-fff1-49ae-ada1-8a933130cad6')
        assert blocker['IsEnforced'] and blocker['IsSystemPolicy']
        public['approved_policy_followup']={
            'collected_utc':inventory['collected_utc'],'administrator_token':True,
            'inventory_sha256':sha(inventory_path),
            'event_evidence_sha256':sha(HERE/'code_integrity_policy_events.json'),
            'enumerated_policy_count':len(policies),
            'active_policy_ids':[p['PolicyID'] for p in policies if p['IsEnforced']],
            'blocking_policy_guid':blocker['PolicyID'],'blocking_policy_name':blocker['FriendlyName'],
            'attribution_records':[3006,3007,3008],'activation_record':2953,
            'remediation_authorized':False,'inference_stopped':True,'report':'policy_report.md'}
    (HERE/'results.json').write_text(json.dumps(public,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':public['status'],'runtime_differences':differences,
                      'population':public['population'],'frozen_inputs_match':True},indent=2))


if __name__=='__main__':
    main()
