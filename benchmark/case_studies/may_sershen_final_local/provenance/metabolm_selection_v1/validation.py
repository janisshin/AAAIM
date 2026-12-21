"""Layered strict validation and explicitly separate historical diagnostics."""
from pathlib import Path
from types import SimpleNamespace
from typing import Optional,Any,Sequence
import ast
import json
import re
import hashlib
from pydantic import BaseModel,ConfigDict,Field,ValidationError

HERE=Path(__file__).resolve().parent
WORKTREE=HERE.parents[2]
PRIMARY=WORKTREE.parents[2]


def production():
    source=WORKTREE/'core/reaction/grounded.py'
    nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='GroundedAnnotation'
        or isinstance(n,ast.FunctionDef) and n.name=='classify_response']
    ns={'BaseModel':BaseModel,'ConfigDict':ConfigDict,'Field':Field,'Optional':Optional}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
    return ns['GroundedAnnotation'],ns['classify_response']


def mcqa(raw):
    text=raw.strip()
    exact=bool(re.fullmatch('[A-K]',text))
    approved=bool(re.fullmatch('[A-K]\\.?',text))
    category=None if approved else ('empty' if not text else 'lowercase' if re.fullmatch('[a-k]\\.?',text)
        else 'identifier_instead_of_letter' if re.fullmatch('R[0-9]{5}',text)
        else 'invalid_punctuation' if re.fullmatch('[A-K][.,]+',text) else 'multiple_or_explanatory_or_invalid_letter')
    return {'exact_single_letter':exact,'optional_period_compliant':approved,
        'punctuation_normalized':approved and not exact,'letter':text[0] if approved else None,'invalid_category':category}


def strict(raw,evidence,format='structured',generation_success=True,generation_error=None):
    result={'generation_success':generation_success,'parsing_success':None,'schema_compliant':None,
        'semantic_compliant':None,'primary_failure':None,'status':None,'parsed':None,'errors':[],
        'annotation_correctness':None,'format':format}
    def fail(stage,errors):
        result.update(primary_failure=stage,status='technical_failure',errors=errors)
        return result
    if not generation_success:
        return fail('generation',[generation_error or 'generation/transport incomplete or failed'])
    if not isinstance(raw,str):
        result['parsing_success']=False
        return fail('parsing',['response is not text'])
    if format=='mcqa':
        diagnostic=mcqa(raw);result['mcqa']=diagnostic
        result['parsing_success']=diagnostic['optional_period_compliant']
        if not diagnostic['optional_period_compliant']:
            return fail('parsing',[diagnostic['invalid_category']])
        letter=diagnostic['letter']
        result.update(semantic_compliant=True,status='abstained' if letter=='K' else 'selected',
            parsed={'letter':letter,'abstain':letter=='K'})
        if letter!='K':
            rank=ord(letter)-64
            if len(evidence)!=10 or evidence[rank-1]['fused_rank']!=rank:
                result['semantic_compliant']=False
                return fail('semantic',['invalid frozen candidate mapping'])
            result['parsed'].update(predicted_kegg_id=evidence[rank-1]['kegg_id'],selected_evidence_rank=rank)
        return result
    try:
        # No fenced/substr extraction or normalization in primary scoring.
        json.loads(raw,parse_constant=lambda value:(_ for _ in ()).throw(ValueError('nonfinite JSON constant')))
        result['parsing_success']=True
    except (ValueError,TypeError) as exc:
        result['parsing_success']=False
        return fail('parsing',[str(exc)])
    schema,semantic=production()
    try:
        schema.model_validate_json(raw,strict=True)
        result['schema_compliant']=True
    except ValueError as exc:
        result['schema_compliant']=False
        return fail('schema',[str(exc)])
    envelope={'status':'completed','model':'local-validation','output':[{'type':'message','content':[{'type':'output_text','text':raw}]}]}
    status,parsed,errors=semantic(envelope,evidence,'local-validation')
    result['semantic_compliant']=status in {'selected','abstained'}
    if not result['semantic_compliant']:
        return fail('semantic',errors)
    result.update(status=status,parsed=parsed)
    return result


def relaxed(raw,evidence,generation_success=True):
    """Execute preserved historical policy bodies, never modify strict results."""
    if not generation_success:
        return {'status':'technical_failure','primary_failure':'generation','generation_success':False,
            'operations':[],'reason':'generation failure not recoverable'}
    history=PRIMARY/'benchmark/scripts/phase3c_metabolm_comparison.py'
    old_grounded=PRIMARY/'benchmark/scripts/phase3c_grounded.py'
    class Strip(ast.NodeTransformer):
        def visit_FunctionDef(self,node):
            node.returns=None
            for arg in (*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs):
                arg.annotation=None
            return node
    ns={'json':json,'re':re,'BaseModel':BaseModel,'ConfigDict':ConfigDict,'Field':Field,
        'Optional':Optional,'ValidationError':ValidationError,'Any':Any,'Sequence':Sequence}
    semantic_node=next(n for n in ast.parse(old_grounded.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='validate_grounded_annotation')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[Strip().visit(semantic_node)],type_ignores=[])),str(old_grounded),'exec'),ns)
    ns['grounded']=SimpleNamespace(TOP_K=10,validate_grounded_annotation=ns['validate_grounded_annotation'])
    wanted={'extract_json_object','normalize_local_json_payload','repair_rank_from_id_and_support',
        'parse_annotation_optional_confidence','parse_annotation_selection_policy'}
    nodes=[Strip().visit(n) for n in ast.parse(history.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in wanted
        or isinstance(n,ast.ClassDef) and n.name=='LenientGroundedAnnotation']
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(history),'exec'),ns)
    payload,error=ns['extract_json_object'](raw)
    legacy=ns['parse_annotation_selection_policy'](raw,[SimpleNamespace(**r) for r in evidence])
    operations=[]
    if payload is not None:
        try:
            json.loads(raw)
        except ValueError:
            operations.append({'operation':'historical_json_object_extraction'})
        normalized=ns['normalize_local_json_payload'](payload)
        for field,value in normalized.items():
            if field not in payload:
                operations.append({'operation':'historical_nullable_or_support_default','field':field,'value':value})
        final=legacy.get('annotation') or {}
        for field,value in final.items():
            if field not in normalized:
                operations.append({'operation':'historical_lenient_default','field':field,'value':value})
            elif field!='selected_evidence_rank' and (type(value)!=type(normalized[field]) or value!=normalized[field]):
                operations.append({'operation':'historical_coercion','field':field,'before':normalized[field],'after':value})
        if legacy.get('rank_repaired'):
            operations.append({'operation':'historical_rank_repair_from_predicted_id_and_support',
                'before':payload.get('selected_evidence_rank'),'after':final.get('selected_evidence_rank')})
    annotation=legacy.get('annotation')
    success=legacy['terminal_status']=='succeeded'
    schema_pass=legacy['terminal_status']!='schema_invalid'
    return {'status':('abstained' if annotation['abstain'] else 'selected') if success else 'technical_failure',
        'primary_failure':None if success else 'parsing' if payload is None else 'schema' if not schema_pass else 'semantic',
        'generation_success':True,'parsing_success':payload is not None,'schema_compliant':schema_pass if payload is not None else None,
        'semantic_compliant':success if schema_pass else None,
        'parsed':annotation,'operations':operations,'legacy_result':legacy,'supplementary_only':True,
        'policy_source_sha256':hashlib.sha256(history.read_bytes()).hexdigest(),
        'policy_disclosure':'Historical extraction, nullable/default filling, optional null confidence, coercion and conditional rank repair. Confidence is never numerically fabricated. Historical semantic validator retained.'}
