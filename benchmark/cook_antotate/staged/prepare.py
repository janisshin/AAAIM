"""Offline source/runtime/request-size assessment; never calls a model or retriever."""
from pathlib import Path
import importlib.metadata
import importlib.util
import json
import os
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
REPO = CASE.parents[1]
PRIMARY = REPO.parents[2]
sys.path.insert(0,str(REPO))
from runner import file_sha, MODEL_SHA256, Runner, digest


def main():
    if Path(sys.executable).resolve() != (PRIMARY/'aaaim/Scripts/python.exe').resolve():
        raise SystemExit('Use the primary aaaim interpreter')
    paths = sorted([*REPO.joinpath('core').rglob('*.py'),*REPO.joinpath('utils').rglob('*.py')])
    paths += [HERE/name for name in ['runner.py','production_adapter.py']]
    algorithms = {'source_commit':'5453670640e09a395bb8142cd35fcac7ed95f16c',
        'files':{p.relative_to(REPO).as_posix():file_sha(p) for p in paths},
        'scope':'Production source plus case-study execution adapter; byte hashes require a new approval on drift'}
    (HERE/'algorithm_manifest.json').write_text(json.dumps(algorithms,indent=2)+'\n',encoding='utf-8')
    config = {'model':'gpt-4o-mini-2024-07-18','max_completion_tokens':4096,
        'max_logical_requests':10,'provider_max_retries':2,'sdk_max_retries':2,'entity_type':'auto',
        'validation':True,'context':True,'source_fidelity':True,'chunk_size':25}
    retrieval = {'method':'direct','top_k':10,'databases':['chebi','uniprot','ncbigene'],
                 'tax_id':None,'validation':True,'source_fidelity':True}
    for name,value in [('normalization.proposed.json',config),('species_retrieval.json',retrieval)]:
        (HERE/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    contract=Runner(None,'unused',MODEL_SHA256,digest(algorithms)).contract('normalization',config)
    (HERE/'normalization.approval.proposed.json').write_text(json.dumps({
        'approved':False,'contract':contract,'contract_sha256':digest(contract),
        'user_authorization':None},indent=2)+'\n',encoding='utf-8')
    # Directly load the existing metadata formatter without core package initialization.
    # It parses only verified unannotated S001 to measure prompts, not responses.
    spec = importlib.util.spec_from_file_location('_cook_metadata_formatter',REPO/'core/model_info.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from utils.constants import EntityType, SYSTEM_PROMPT_AUTO
    import ast
    tree=ast.parse((REPO/'core/annotation_workflow.py').read_text())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in
               {'_json_schema_response_format','_normalization_response_format'}]
    schema_space={'EntityType':EntityType,'Dict':dict,'Any':object}
    exec(compile(ast.Module(body=functions,type_ignores=[]),'existing_schema','exec'),schema_space)
    schema=schema_space['_normalization_response_format'](EntityType.AUTO)
    model=CASE/'prediction_inputs/S001_unannotated.sbml'
    if file_sha(model)!=MODEL_SHA256:
        raise SystemExit('S001 conversion checksum mismatch')
    ids=module.get_all_species_ids(str(model))
    assert len(ids)==101
    chunks=[]
    for start in range(0,len(ids),25):
        chunk=ids[start:start+25]
        prompt=module.format_prompt(str(model),chunk,EntityType.AUTO,context=True,structured_output=True)
        chars=len(prompt)+len(SYSTEM_PROMPT_AUTO)+len(json.dumps(schema))
        chunks.append({'species_count':len(chunk),'request_text_characters':chars,
                       'estimated_input_tokens_low':round(chars/5),
                       'estimated_input_tokens_high':round(chars/3)})
    low=sum(r['estimated_input_tokens_low'] for r in chunks)
    high=sum(r['estimated_input_tokens_high'] for r in chunks)
    # Official published standard text prices; no cache discount assumed.
    estimate={'normalization_executed':False,'prompt_rendering_only':True,'model_sha256':MODEL_SHA256,
        'species_count':101,'chunks':chunks,'ordinary_requests':5,'max_logical_requests_including_repairs':10,
        'max_http_attempts_with_retries':90,'sdk_max_retries':2,'application_max_retries':2,
        'input_tokens_estimated':[low,high],
        'output_tokens_planning_range':[4000,10000],'max_output_tokens_per_request':4096,
        'standard_prices_usd_per_million':{'input':0.15,'output':0.60},
        'ordinary_cost_planning_usd':[round(low*0.15/1e6+4000*0.60/1e6,6),
                                      round(high*0.15/1e6+10000*0.60/1e6,6)],
        'token_method':'Characters/5 to characters/3 including system/schema; not exact tokenizer counts or provider usage',
        'upper_retry_scenario_usd':round(high*18*0.15/1e6+90*4096*0.60/1e6,6),
        'budget_caveat':'Planning estimate only, not an enforced dollar cap; input lengths, repair overhead and retry billing may differ',
        'source_urls':['https://developers.openai.com/api/docs/models/gpt-4o-mini',
            'https://developers.openai.com/api/docs/guides/structured-outputs',
            'https://developers.openai.com/api/docs/deprecations'],
        'price_checked_local_date':'2026-12-04','model_shutdown_date':'2027-01-14',
        'api_account_availability_tested':False,'approved':False}
    (HERE/'normalization_estimate.json').write_text(json.dumps(estimate,indent=2)+'\n',encoding='utf-8')
    packages={}
    for name in ['python-libsbml','antimony','numpy','pandas','openai','pydantic','python-dotenv','requests',
                 'rapidfuzz','chromadb','tqdm','rdflib','compress-pickle','torch','transformers','safetensors',
                 'sentence-transformers','peft','accelerate','bitsandbytes']:
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]=None
    # Import-only probe: no model arguments, clients or retrievers; network denied.
    def denied(*a,**k): raise RuntimeError('Network forbidden during preparation')
    socket.socket.connect=denied
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    try:
        import core
        import_status={'status':'success','inference_or_retrieval_executed':False}
    except Exception as exc:
        import_status={'status':'failed','error_type':type(exc).__name__,
                       'missing_module':getattr(exc,'name',None),'inference_or_retrieval_executed':False}
    result={'interpreter':sys.executable,'versions':packages,'production_import_only':import_status,
        'environment_modified':False,'network_denied':True,'model_downloads':0,
        'core_imports_chromadb_even_for_direct_search':True}
    (HERE/'runtime_assessment.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    early=['python-libsbml','antimony','numpy','pandas','openai','pydantic','python-dotenv',
           'requests','rapidfuzz','chromadb','tqdm']
    (HERE/'requirements-species-current.txt').write_text(
        '# Installed early-stage snapshot, not authorization to install or modify aaaim.\n'+
        '\n'.join(name+'=='+packages[name] for name in early)+'\n',encoding='utf-8')
    installed={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    (HERE/'environment_versions.json').write_text(json.dumps({'python':sys.version,
        'distributions':dict(sorted(installed.items(),key=lambda p:p[0].lower()))},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'normalization_estimate':estimate,'runtime':result},indent=2))


if __name__=='__main__':
    main()
