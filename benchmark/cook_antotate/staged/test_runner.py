"""Synthetic stages plus unchanged production parser/ranker tests; no Cook execution."""
import ast
import copy
import json
import logging
from pathlib import Path
import re
import socket
import sys
import types
import typing

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from runner import Runner, digest, seal, validate, write_new
from production_adapter import ProductionAPI, rows
from evaluate import compare, evaluate
from prepare_evaluation import namespaced_mapping

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
from utils.constants import EntityType, DatabaseID, SPECIES_ANNOTATION_RANKING_PROMPT

NORM = {'model':'mock-exact-model','max_completion_tokens':4096,'max_logical_requests':10,
        'provider_max_retries':2,'sdk_max_retries':2,'entity_type':'auto','validation':True,'source_fidelity':True,
        'context':True,'chunk_size':25}
RETRIEVE = {'method':'direct','top_k':10,'databases':['chebi','uniprot','ncbigene'],
            'tax_id':None,'validation':True,'source_fidelity':True}
SELECT = {'model':'mock-exact-model','max_completion_tokens':4096,'max_logical_requests':10,
          'provider_max_retries':2,'sdk_max_retries':2,'n_return':1,'predict_qualifiers':False,
          'accept_deterministic_bypass':False,'effort':'low'}


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def denied(*a,**k): raise AssertionError('Network forbidden in synthetic tests')
    monkeypatch.setattr(socket.socket,'connect',denied)


def approval(runner,stage,config,artifact=None):
    return {'approved':True,'user_authorization':'SYNTHETIC TEST ONLY',
            'contract_sha256':digest(runner.contract(stage,config,artifact))}


class FakeAPI:
    def __init__(self): self.calls=[]
    def species_ids(self,model): return ['A','U']
    def normalize(self,model,config):
        self.calls.append('normalize')
        return {'entities':{'A':{'names':['synthetic chemical'],'entity_type':'chemical','components':[]},
                            'U':{'names':['UNK'],'entity_type':'unknown','components':[]}}}
    def retrieve_species(self,model,data,config):
        self.calls.append('retrieve_species')
        return {'entities':data['entities'],'rows':[
            {'id':'A','annotation':'CHEBI:1','annotation_label':'synthetic chemical','candidate_rank':1,
             'identity_rank':1,'tax_id':'','component_id':'','match_score':1.0},
            {'id':'U','annotation':'','candidate_rank':'','component_id':''}],
            'recommendations':[{'id':'A','candidates':['1'],'candidate_names':['synthetic chemical'],
                                'synonyms':['synthetic chemical'],'match_score':[1.0]}]}
    def species_resources(self): return {'data/synthetic':{'sha256':'fixture'}}
    def select_species(self,model,data,config):
        self.calls.append('select_species')
        return {'entities':data['entities'],'units':[
            {'id':'A','origin':'llm_selected','rows':[data['rows'][0]]},
            {'id':'U','origin':'unsupported','rows':[]}]}
    def retrieve_reactions(self,model,handoff,config):
        self.calls.append('retrieve_reactions')
        return {'reactions':[{'query':{'reaction_id':'synthetic_r','query':'synthetic'},'evidence':[]}],
                'handoff_seen':handoff}
    def select_reactions(self,data,config):
        self.calls.append('select_reactions')
        return {'reactions':[]}


@pytest.fixture
def runner(): return Runner(FakeAPI(),'synthetic-model','synthetic-model-sha','synthetic-code-sha')


def frozen_species(runner):
    normalized=runner.normalize(NORM,approval(runner,'normalization',NORM))
    retrieved=runner.retrieve_species(normalized,RETRIEVE)
    return runner.freeze(retrieved,'species')


def test_stage_independence_all_boundaries(runner):
    frozen=frozen_species(runner)
    assert runner.api.calls==['normalize','retrieve_species']
    selected=runner.select_species(frozen,SELECT,approval(runner,'species_selection',SELECT,frozen))
    assert runner.api.calls[-1]=='select_species'
    assert len(selected['payload']['handoff_rows'])==2
    reaction=runner.retrieve_reactions(selected,{})
    assert runner.api.calls[-1]=='retrieve_reactions'
    rf=runner.freeze(reaction,'reactions')
    assert runner.api.calls[-1]=='retrieve_reactions'
    config={k:SELECT[k] for k in ['model','max_completion_tokens','max_logical_requests','provider_max_retries','sdk_max_retries']}
    config['reasoning_effort']='low'
    runner.select_reactions(rf,config,approval(runner,'reaction_selection',config,rf))
    assert runner.api.calls==['normalize','retrieve_species','select_species','retrieve_reactions','select_reactions']


@pytest.mark.parametrize('stage',['normalization','species_selection','reaction_selection'])
def test_unapproved_llm_stages_rejected_before_api(runner,stage):
    artifact=seal('species_frozen' if stage=='species_selection' else 'reactions_frozen',
                  runner.model_sha256,{},algorithm_sha256=runner.algorithm_sha256)
    with pytest.raises(PermissionError):
        if stage=='normalization': runner.normalize(NORM,None)
        elif stage=='species_selection': runner.select_species(artifact,SELECT,None)
        else:
            config={k:SELECT[k] for k in ['model','max_completion_tokens','max_logical_requests','provider_max_retries','sdk_max_retries']}
            config['reasoning_effort']='low'
            runner.select_reactions(artifact,config,None)
    assert runner.api.calls==[]


def test_model_config_input_code_approval_binding(runner):
    authorized=approval(runner,'normalization',NORM)
    changed={**NORM,'model':'another-model'}
    with pytest.raises(PermissionError): runner.normalize(changed,authorized)
    with pytest.raises(ValueError): runner.normalize({'model':'mock'},authorized)
    assert runner.api.calls==[]


def test_lossless_freeze_checksum_immutable_write(runner,tmp_path):
    frozen=frozen_species(runner)
    assert frozen['payload']['rows'][0]['match_score']==1.0
    assert frozen['payload']['normalization']['entities']['U']['entity_type']=='unknown'
    assert frozen['payload']['resources']['data/synthetic']['sha256']=='fixture'
    p=tmp_path/'freeze.json'
    write_new(p,frozen)
    with pytest.raises(FileExistsError): write_new(p,frozen)
    altered=copy.deepcopy(frozen)
    altered['payload']['rows'][0]['annotation']='CHEBI:999'
    with pytest.raises(ValueError): validate(altered,'species_frozen',runner.model_sha256,runner.algorithm_sha256)


def test_candidate_table_freeze_preserves_float_precision():
    score=0.12345678901234567
    frozen_rows=rows(pd.DataFrame([{'id':'A','match_score':score,'tax_id':None}]))
    assert frozen_rows[0]['match_score']==score and frozen_rows[0]['tax_id'] is None


@pytest.mark.parametrize('origin',['retrieval_order_fallback','invalid_response','provider_runtime_failure',
                                   'explicit_abstention','unsupported','deterministic_bypass'])
def test_unaccepted_origins_never_feed_primary_handoff(runner,origin):
    frozen=frozen_species(runner)
    runner.api.select_species=lambda *a:{'entities':frozen['payload']['entities'],
        'units':[{'origin':origin,'rows':[frozen['payload']['rows'][0]]}]}
    selected=runner.select_species(frozen,SELECT,approval(runner,'species_selection',SELECT,frozen))
    assert all(not r['annotation'] for r in selected['payload']['handoff_rows'])
    assert selected['payload']['units'][0]['origin']==origin


def test_explicitly_approved_bypass_stays_labeled(runner):
    frozen=frozen_species(runner)
    runner.api.select_species=lambda *a:{'entities':frozen['payload']['entities'],
        'units':[{'origin':'deterministic_bypass','rows':[frozen['payload']['rows'][0]]}]}
    config={**SELECT,'accept_deterministic_bypass':True}
    result=runner.select_species(frozen,config,approval(runner,'species_selection',config,frozen))
    assert result['payload']['handoff_rows'][0]['selection_origin']=='deterministic_bypass'


def test_qualifier_failure_guard(runner):
    frozen=frozen_species(runner)
    runner.api.select_species=lambda *a:{'entities':frozen['payload']['entities'],
        'units':[{'origin':'llm_selected','rows':[{**frozen['payload']['rows'][0],
                  'case_guard_status':'postselection_failure'}]}]}
    result=runner.select_species(frozen,SELECT,approval(runner,'species_selection',SELECT,frozen))
    assert all(not r['annotation'] for r in result['payload']['handoff_rows'])


def test_reference_and_unfrozen_inputs_rejected(runner):
    with pytest.raises(ValueError): seal('normalization','x',{'reference_annotations':['forbidden']})
    frozen=frozen_species(runner)
    wrong=seal('species_retrieval',runner.model_sha256,frozen['payload'],algorithm_sha256=runner.algorithm_sha256)
    with pytest.raises(ValueError): runner.select_species(wrong,SELECT,None)
    wrong=seal('evaluation_reference',runner.model_sha256,{},algorithm_sha256=runner.algorithm_sha256)
    with pytest.raises(ValueError): runner.retrieve_species(wrong,RETRIEVE)


def workflow_from_source():
    # Execute unchanged function definitions with synthetic dependencies only.
    # This avoids importing heavyweight core.__init__ or missing runtime packages.
    path=REPO/'core/annotation_workflow.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)] +
                      [n for n in tree.body if isinstance(n,ast.FunctionDef)],type_ignores=[])
    w=types.ModuleType('synthetic_workflow')
    w.__dict__.update(vars(typing))
    w.__dict__.update({'pd':pd,'json':json,'re':re,'Path':Path,'logger':logging.getLogger('synthetic'),
        'EntityType':EntityType,'DatabaseID':DatabaseID,
        'SPECIES_ANNOTATION_RANKING_PROMPT':SPECIES_ANNOTATION_RANKING_PROMPT,
        'load_chebi_cleannames_dict':lambda:{},'remove_symbols':lambda x:x,
        'query_llm':lambda *a,**k:'','query_llm_message':lambda *a,**k:None})
    exec(compile(ast.fix_missing_locations(module),str(path),'exec'),w.__dict__)
    return w


def synthetic_adapter(response):
    api=object.__new__(ProductionAPI)
    api.w=workflow_from_source()
    api.w.query_llm=lambda *a,**k:response
    api.info=types.SimpleNamespace(extract_model_info=lambda *a,**k:{})
    api.identity=types.SimpleNamespace(query_llm=lambda *a,**k:None)
    api.qualifier=types.SimpleNamespace(query_llm=lambda *a,**k:None)
    return api


def candidate_rows():
    return [{'id':'A','type':'chemical','display_name':'A','curated_name':'synthetic',
             'annotation':f'CHEBI:{i}','annotation_label':f'label{i}','identity':f'CHEBI:{i}',
             'component_id':'','identity_rank':i,'retrieval_identity_rank':i,
             'candidate_rank':i,'status':'predicted only','qualifier':'is','match_score':1/i}
            for i in [1,2,3]]


def test_unchanged_production_normalization_schema_parser():
    w=workflow_from_source()
    response={'entities':[{'id':'A','entity_type':'complex','names':[],
        'components':[{'type':'protein','names':['synthetic protein']},{'type':'chemical','names':['synthetic ligand']}]},
        {'id':'U','entity_type':'unknown','names':[],'components':[]}],'reason':'fixture'}
    names,types_,_,components=w._parse_structured_normalization(json.dumps(response),['A','U'],EntityType.AUTO)
    assert types_['A']=='complex' and len(components['A'])==2 and names['U']==['UNK']
    with pytest.raises(ValueError): w._parse_structured_normalization(json.dumps(response),['A'],EntityType.AUTO)
    assert w._normalization_response_format(EntityType.AUTO)['json_schema']['strict'] is True


@pytest.mark.parametrize('response,origin',[
    (json.dumps({'units':[{'id':'A','selected_ids':['CHEBI:2']}]}),'llm_selected'),
    (json.dumps({'units':[{'id':'A','selected_ids':[]}]}),'explicit_abstention'),
    ('invalid json','retrieval_order_fallback')])
def test_real_production_ranker_observed_without_algorithm_copy(response,origin):
    api=synthetic_adapter(response)
    result=api.select_species('synthetic',{'rows':candidate_rows(),'entities':{'A':{}}},SELECT)
    assert result['units'][0]['origin']==origin
    assert api.w._parse_structured_ranking.__name__=='_parse_structured_ranking'  # patch restored
    if origin=='llm_selected': assert result['units'][0]['rows'][0]['annotation']=='CHEBI:2'
    if origin=='retrieval_order_fallback':
        assert result['units'][0]['rows'][0]['annotation']=='CHEBI:1'
        assert len(result['audit']['parse_errors'])==2


def test_real_production_bypass_no_provider():
    api=synthetic_adapter('must not be used')
    result=api.select_species('synthetic',{'rows':candidate_rows()[:1],'entities':{'A':{}}},SELECT)
    assert result['units'][0]['origin']=='deterministic_bypass'
    assert result['audit']['requests']==[]


def test_all_101_synthetic_species_normalized_in_five_chunks():
    api=synthetic_adapter('unused')
    ids=[f'S{i:03d}' for i in range(101)]
    api.constants=types.SimpleNamespace(EntityType=EntityType)
    api.species_ids=lambda model:ids
    api.llm=types.SimpleNamespace(get_system_prompt=lambda *a:'synthetic system')
    api.info=types.SimpleNamespace(format_prompt=lambda model,chunk,*a,**k:json.dumps(chunk),
                                   get_species_display_names=lambda *a:{})
    def provider(prompt,*args,**kwargs):
        return {'content':json.dumps({'entities':[{'id':sid,'entity_type':'unknown','names':[],
                                    'components':[]} for sid in json.loads(prompt)],'reason':'synthetic'})}
    api.w.query_llm_message=provider
    result=api.normalize('synthetic',NORM)
    assert len(result['entities'])==101 and len(result['audit']['requests'])==5
    assert all(r['names']==['UNK'] for r in result['entities'].values())


def test_normalization_failed_chunks_are_retained():
    api=synthetic_adapter('unused')
    api.constants=types.SimpleNamespace(EntityType=EntityType)
    api.species_ids=lambda model:['A','U']
    api.llm=types.SimpleNamespace(get_system_prompt=lambda *a:'synthetic system')
    api.info=types.SimpleNamespace(format_prompt=lambda *a,**k:'synthetic',get_species_display_names=lambda *a:{})
    api.w.query_llm_message=lambda *a,**k:{'content':'invalid'}
    result=api.normalize('synthetic',NORM)
    assert set(result['entities'])=={'A','U'}
    assert all(r['normalization_status']=='failed' for r in result['entities'].values())
    assert len(result['audit']['requests'])==2


def test_unknown_taxonomy_blocks_search_not_species_representation():
    from dataclasses import make_dataclass
    Recommendation=make_dataclass('SyntheticRecommendation',[('id',str),('synonyms',list),
                      ('candidates',list),('candidate_names',list),('match_score',list)])
    api=synthetic_adapter('unused')
    api.constants=types.SimpleNamespace(EntityType=EntityType,DatabaseID=DatabaseID)
    api.info=types.SimpleNamespace(extract_model_info=lambda *a,**k:{})
    searched=[]
    def original(ids,names,db,*a,**k):
        searched.append(db)
        return [Recommendation(sid,names[sid],['1'],['fixture'],[1]) for sid in ids]
    api.w._search_one_database=original
    api.w._empty_recommendation=lambda sid,names:Recommendation(sid,names[sid],[],[],[])
    def route(ids,names,**kwargs):
        results=[]
        for sid,db in [('A','chebi'),('P','uniprot')]:
            results.extend(api.w._search_one_database([sid],names,db,'direct',10,None))
        return results,{},{}
    api.w._search_databases=route
    api.w._generate_recommendation_table=lambda model,recs,*a,**k:pd.DataFrame(
        [{'id':r.id,'annotation':'CHEBI:1' if r.candidates else ''} for r in recs])
    normalized={'population':['A','P'],'entities':{'A':{'names':['fixture'],'entity_type':'chemical','components':[]},
                  'P':{'names':['fixture protein'],'entity_type':'protein','components':[]}}}
    result=api.retrieve_species('synthetic',normalized,RETRIEVE)
    assert searched==['chebi']
    assert result['taxonomy_blocks'][0]['id']=='P'
    assert set(result['entities'])=={'A','P'}


def test_unchanged_chebi_search_accepts_top_ten():
    from dataclasses import make_dataclass
    Recommendation=make_dataclass('SyntheticRecommendation',[('id',str),('synonyms',list),
                      ('candidates',list),('candidate_names',list),('match_score',list)])
    source=ast.parse((REPO/'core/database_search.py').read_text())
    function=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='_get_chebi_recommendations_direct')
    space={'Recommendation':Recommendation,'List':list,'load_chebi_cleannames_dict':lambda:{'fixture':[str(i) for i in range(12)]},
           'load_chebi_label_dict':lambda:{},'remove_symbols':lambda x:x}
    tree=ast.Module(body=[function],type_ignores=[])
    exec(compile(tree,'unchanged_database_search','exec'),space)
    rec=space['_get_chebi_recommendations_direct'](['A'],{'A':['fixture']},top_k=10)[0]
    assert len(rec.candidates)==10 and rec.candidates==[str(i) for i in range(10)]


def test_retrieval_boundaries_block_provider_and_restore():
    api=synthetic_adapter('response')
    original=api.w.query_llm
    with api.boundaries():
        with pytest.raises(PermissionError): api.w.query_llm('forbidden',model='mock')
    assert api.w.query_llm is original


def test_approval_cannot_silently_ignore_sdk_retry_configuration():
    api=synthetic_adapter('unused')
    with pytest.raises(ValueError,match='SDK retry default'):
        with api.boundaries({**SELECT,'sdk_max_retries':0}):
            pytest.fail('Unsupported SDK retry configuration entered execution')


def test_production_provider_failure_retained_without_fallback_acceptance():
    api=synthetic_adapter('unused')
    def failure(*a,**k): raise RuntimeError('synthetic provider unavailable')
    api.w.query_llm=failure
    result=api.select_species('synthetic',{'rows':candidate_rows(),'entities':{'A':{}}},SELECT)
    assert result['units'][0]['origin']=='provider_runtime_failure'
    assert result['units'][0]['rows']==[]
    assert result['audit']['requests'][0]['status']=='provider_runtime_failure'


def test_public_cli_unapproved_plan_never_imports_or_runs_production(tmp_path):
    import subprocess
    here=Path(__file__).resolve().parent
    output=here/'_runs/never-executed.json'
    result=subprocess.run([sys.executable,str(here/'runner.py'),'normalize',
        '--config',str(here/'normalization.proposed.json'),
        '--approval',str(here/'normalization.approval.proposed.json'),
        '--execute','--out',str(output)],cwd=REPO,text=True,capture_output=True)
    assert result.returncode!=0 and 'Explicit user approval' in result.stderr
    assert not output.exists()


def test_evaluation_crossreferences_are_never_automatic_truth(runner):
    mapping={'CHEBI:1':['kegg.compound:C00001'],'CHEBI:2':['kegg.compound:C00001','kegg.compound:C00002']}
    assert compare('CHEBI:1','kegg.compound:C00001',mapping)=='requires_biological_review'
    assert compare('CHEBI:1','kegg.compound:C00001',mapping,'equivalent')=='crossreference_supported_match'
    assert compare('CHEBI:3','kegg.compound:C00001',mapping)=='missing_crossreference'
    assert compare('CHEBI:2','kegg.compound:C00001',mapping)=='ambiguous_crossreferences'
    assert compare('CHEBI:1','',mapping)=='missing_published_reference'
    assert compare('CHEBI:1','kegg.drug:D00001',mapping)=='missing_crossreference'
    frozen=frozen_species(runner)
    result=evaluate(frozen,[{'entity_id':'A','namespace':'kegg.compound','original_identifier':'C00001'}],
                    mapping,{'accepted_entities':[],'pair_decisions':{}})
    assert all(v['recall'] is None for v in result['recall_at_k'].values())
    assert frozen['payload']['rows'][0]['annotation']=='CHEBI:1'


def test_evaluation_mapping_preserves_namespaces_and_requires_adjudication():
    raw={'CHEBI:1':['C00001','C00002'],'2':'C00003'}
    assert namespaced_mapping(raw)=={'CHEBI:1':['kegg.compound:C00001','kegg.compound:C00002'],
                                    'CHEBI:2':['kegg.compound:C00003']}
    assert raw['2']=='C00003'


def test_production_sources_equal_phase1_commit():
    import subprocess
    for prefix in ['core','utils','benchmark/scripts','benchmark/phase3']:
        result=subprocess.check_output(['git','-C',str(REPO),'diff','5453670640e09a395bb8142cd35fcac7ed95f16c',
                                       '--name-only','--',prefix],text=True)
        assert not result.strip()
