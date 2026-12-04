"""Narrow call boundaries around unchanged AAAIM functions; no high-level workflow calls.

Temporary instrumentation is serialized, restored in finally, and records the
existing parser/fallback behavior rather than changing prompts or ranking.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import threading
from unittest.mock import patch

import pandas as pd

from runner import file_sha

LOCK = threading.RLock()


def rows(frame):
    # pandas.to_json defaults to 10 decimal digits; a freeze must not round scores.
    records = frame.astype(object).where(frame.notna(),None).to_dict(orient='records')
    return json.loads(json.dumps(records,ensure_ascii=False,allow_nan=False))


class ProductionAPI:
    def __init__(self, repo, *, local_qwen=None):
        self.repo = Path(repo)
        self.local_qwen = local_qwen
        # Lazy: even package imports wait until an explicitly invoked stage.
        self.w = importlib.import_module('core.annotation_workflow')
        self.info = importlib.import_module('core.model_info')
        self.llm = importlib.import_module('core.llm_interface')
        self.identity = importlib.import_module('core.identity_support')
        self.qualifier = importlib.import_module('core.qualifier_workflow')
        self.constants = importlib.import_module('utils.constants')

    def species_ids(self, model):
        import libsbml
        doc = libsbml.readSBMLFromFile(model)
        if doc.getModel() is None or any(doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR for i in range(doc.getNumErrors())):
            raise ValueError('Invalid SBML')
        if any(x.isSetAnnotation() for x in [doc.getModel(),*doc.getModel().getListOfAllElements()]):
            raise ValueError('Annotated/reference model is not a prediction input')
        ids = self.info.get_all_species_ids(model)
        return list(ids)

    @contextmanager
    def boundaries(self, config=None):
        audit = {'requests':[], 'parsed_units':{}, 'fallback_units':[], 'parse_errors':[]}
        local = getattr(self, 'local_qwen', None) if config is not None else None
        if config is not None and local is None:
            from openai import DEFAULT_MAX_RETRIES
            default = 0 if config['model'].startswith(('meta-llama','openrouter/')) else DEFAULT_MAX_RETRIES
            if config['sdk_max_retries'] != default:
                raise ValueError('Approval must match the existing species transport SDK retry default')

        def provider(original, logical_stage, as_message=False):
            def call(*args, **kwargs):
                if config is None:
                    raise PermissionError('LLM invocation from a non-LLM stage is forbidden')
                if kwargs.get('model') != config['model'] or kwargs.get('max_completion_tokens') != config['max_completion_tokens']:
                    raise PermissionError('Unapproved nested model or token configuration')
                if len(audit['requests']) >= config['max_logical_requests']:
                    raise PermissionError('Approved request budget exhausted')
                kwargs['max_retries'] = config['provider_max_retries']
                record = {'prompt':args[0] if args else '',
                    'developer_prompt':args[1] if len(args)>1 else kwargs.get('developer_prompt'),
                    'model':kwargs['model'],'max_completion_tokens':kwargs['max_completion_tokens'],
                    'provider_max_retries':kwargs['max_retries'],'sdk_max_retries':config['sdk_max_retries'],
                    'response_format':kwargs.get('response_format')}
                audit['requests'].append(record)
                try:
                    if local is None:
                        result = original(*args, **kwargs)
                    else:
                        result = local.species(as_message=as_message, logical_stage=logical_stage,
                            system_prompt=self.llm.get_system_prompt, prompt=record['prompt'],
                            developer_prompt=record['developer_prompt'], model=kwargs['model'],
                            entity_type=kwargs.get('entity_type','chemical'),
                            max_completion_tokens=kwargs['max_completion_tokens'],
                            response_format=kwargs['response_format'], usage_callback=kwargs.get('usage_callback'),
                            max_retries=kwargs['max_retries'])
                    record['response'] = result
                    record['status'] = 'returned' if result else 'provider_or_empty_response'
                    return result
                except Exception as exc:
                    record.update(status='provider_runtime_failure',error=type(exc).__name__)
                    raise
            return call

        original_parse = self.w._parse_structured_ranking
        def parse(*args, **kwargs):
            try:
                result = original_parse(*args, **kwargs)
                audit['parsed_units'].update(result)
                return result
            except ValueError as exc:
                audit['parse_errors'].append(str(exc))
                raise

        original_fallback = self.w._fallback_identity_rows
        def fallback(frame, n_return):
            audit['fallback_units'].extend(unit for unit,_ in self.w._ranking_units(frame))
            return original_fallback(frame,n_return)

        with LOCK, ExitStack() as stack:
            for module,name,stage in [(self.w,'query_llm_message','normalization'),
                                      (self.w,'query_llm','species_selection'),
                                      (self.identity,'query_llm','identity_support'),
                                      (self.qualifier,'query_llm','qualifier_prediction')]:
                stack.enter_context(patch.object(module,name,provider(getattr(module,name),stage,
                                                                      name=='query_llm_message')))
            stack.enter_context(patch.object(self.w,'_parse_structured_ranking',parse))
            stack.enter_context(patch.object(self.w,'_fallback_identity_rows',fallback))
            yield audit

    def normalize(self, model, config):
        entity_type = self.constants.EntityType.AUTO
        ids = self.species_ids(model)
        size = config['chunk_size']
        if size < 1:
            raise ValueError('Positive chunk size required')
        entities, chunks, usage, events = {}, [], [], []
        local = getattr(self, 'local_qwen', None)
        system = self.llm.get_system_prompt(entity_type)
        source_names = self.info.get_species_display_names(model)
        requests = []
        for start in range(0,len(ids),size):
            chunk = ids[start:start+size]
            prompt = self.info.format_prompt(model,chunk,entity_type,structured_output=True,context=True)
            if not prompt:
                raise ValueError('No normalization prompt')
            requests.append((chunk,prompt))
        if local is not None:
            from local_qwen import species_messages
            counts = [local.encode(species_messages(prompt,system,entity_type,self.llm.get_system_prompt),
                                   config['max_completion_tokens'])[2] for _,prompt in requests]
            local.matcher(self.w._normalization_response_format(entity_type)['json_schema']['schema'])
            local.journal('normalization_prompt_budgets', input_tokens=counts,
                          output_limit=config['max_completion_tokens'])
        with self.boundaries(config) as audit:
            for index,(chunk,prompt) in enumerate(requests,1):
                attempts_start = len(local.attempts) if local is not None else 0
                events_start = len(events)
                try:
                    message, parsed = self.w._query_structured_normalization(prompt,
                        system,chunk,entity_type,
                        config['model'],config['max_completion_tokens'],usage.append,events)
                    synonyms, types, reason, components = parsed
                    self.w._preserve_source_names(synonyms,source_names,
                        [sid for sid in chunk if types.get(sid)=='chemical' and not components.get(sid)],events)
                    for sid in chunk:
                        entities[sid] = {'names':synonyms[sid],'entity_type':types.get(sid,'unknown'),
                            'components':components.get(sid,[]),'normalization_status':'normalized',
                            'reason':reason}
                    chunks.append({'ids':chunk,'status':'normalized','response':message})
                except Exception as exc:
                    if local is not None:
                        from local_qwen import OperationalFailure
                        calls = local.attempts[attempts_start:]
                        if isinstance(exc, OperationalFailure) or not calls or not any(c['stop']=='eos' for c in calls):
                            local.journal('normalization_stopped', batch=index, status=getattr(exc,'status','failed'),
                                          error_type=type(exc).__name__, validation_events=events[events_start:])
                            raise
                    # Keep every species; never invent raw-ID-only lookup after failure.
                    for sid in chunk:
                        entities[sid] = {'names':['UNK'],'entity_type':'unknown','components':[],
                            'normalization_status':'failed','reason':type(exc).__name__}
                    chunks.append({'ids':chunk,'status':'failed','error':type(exc).__name__})
                if local is not None:
                    repaired = len(local.attempts) - attempts_start > 1
                    for sid in chunk:
                        entities[sid].update(source_name=source_names.get(sid,''),
                            repair_status=('repaired' if chunks[-1]['status']=='normalized' else 'repair_failed')
                                if repaired else 'not_needed')
                    local.journal('normalization_batch', batch=index, status=chunks[-1]['status'],
                                  attempts=[r['attempt'] for r in local.attempts[attempts_start:]],
                                  validation_events=events[events_start:],
                                  entities={sid:entities[sid] for sid in chunk})
        return {'entities':entities,'chunks':chunks,'usage':usage,'events':events,'audit':audit,
                **({'local_attempts':local.attempts} if local is not None else {})}

    def species_resources(self):
        resources = {}
        for folder in ['chebi','uniprot','ncbigene']:
            for path in sorted((self.repo/'data'/folder).glob('*')):
                if path.is_file() and path.suffix in {'.lzma','.gz'}:
                    resources[str(path.relative_to(self.repo))] = {'sha256':file_sha(path),'bytes':path.stat().st_size}
        import importlib.metadata
        versions = {name:importlib.metadata.version(name) for name in
                    ['python-libsbml','antimony','numpy','pandas','rapidfuzz','chromadb','openai','pydantic']}
        return {'files':resources,'versions':versions}

    def retrieve_species(self, model, normalized, config):
        entities = normalized['entities']
        ids = normalized['population']
        synonyms = {sid:r['names'] for sid,r in entities.items()}
        types = {sid:r['entity_type'] for sid,r in entities.items()}
        components = {sid:r['components'] for sid,r in entities.items() if r['components']}
        events, taxonomy_blocks = [], []
        model_info = self.info.extract_model_info(model,ids,'auto')
        original = self.w._search_one_database
        def search(species_list,synonyms_dict,database,method,top_k,tax_id=None,*args,**kwargs):
            if database in {'uniprot','ncbigene'} and not tax_id:
                taxonomy_blocks.extend({'id':sid,'database':database,'reason':'unknown_taxonomy_no_default_assumed'} for sid in species_list)
                return [self.w._empty_recommendation(sid,synonyms_dict) for sid in species_list]
            return original(species_list,synonyms_dict,database,method,top_k,tax_id,*args,**kwargs)
        with self.boundaries(), patch.object(self.w,'_search_one_database',search):
            recommendations, species_db, candidate_db = self.w._search_databases(ids,synonyms,
                entity_type=self.constants.EntityType.AUTO,
                databases=[self.constants.DatabaseID(value) for value in config['databases']],
                method='direct',top_k=10,tax_id=None,entity_type_dict=types,model_info=model_info,
                component_dict=components,validation=True,model_file=model,validation_events=events,source_fidelity=True)
            frame = self.w._generate_recommendation_table(model,recommendations,{},model_info,
                entity_type='auto',database=config['databases'],synonyms_dict=synonyms,
                entity_type_dict=types,species_database=species_db,candidate_databases=candidate_db,
                component_dict=components)
        represented = set(frame['id']) if 'id' in frame else set()
        if set(ids)-represented:
            raise ValueError('Production recommendation table omitted species')
        return {'entities':{sid:{**entities[sid], 'retrieval_type':types.get(sid,'unknown'),
                    'status':'candidates' if any(r.get('annotation') for r in rows(frame[frame.id==sid]))
                             else 'unannotated_no_supported_candidates'} for sid in ids},
            'recommendations':[asdict(r) for r in recommendations],'rows':rows(frame),
            'events':events,'taxonomy_blocks':taxonomy_blocks,
            'species_databases':species_db,'candidate_databases':[[*k,v] for k,v in candidate_db.items()]}

    def select_species(self, model, frozen, config):
        frame = pd.DataFrame(frozen['rows'])
        units, usage, events = [], [], []
        with self.boundaries(config) as audit:
            try:
                selected = self.w.rank_species_annotations_with_llm(model,frame,
                    llm_model=config['model'],n_return=config['n_return'],
                    model_notes=self.info.extract_model_info(model,list(frozen['entities']),'auto').get('model_notes',''),
                    max_completion_tokens=config['max_completion_tokens'],usage_callback=usage.append,
                    validation=True,validation_events=events,source_fidelity=True)
                # Keep fallback/bypass rows in production audit, but never pass invalid rows to support/qualifiers.
                for uid, original in self.w._ranking_units(frame):
                    sid = str(original.iloc[0]['id'])
                    value = original.iloc[0].get('component_id','')
                    comp = '' if pd.isna(value) else str(value)
                    part = selected[selected.id.astype(str)==sid]
                    if 'component_id' in part:
                        part = part[part.component_id.fillna('').astype(str)==comp]
                    parsed = audit['parsed_units'].get(uid)
                    if uid in audit['fallback_units']:
                        origin = 'retrieval_order_fallback'
                    elif parsed is not None:
                        origin = 'llm_selected' if parsed else 'explicit_abstention'
                    elif any(part.annotation.fillna('').astype(str).str.len()):
                        origin = 'deterministic_bypass'
                    else:
                        origin = 'unsupported'
                    units.append({'unit_id':uid,'id':sid,'component_id':comp,'origin':origin,'rows':rows(part),
                        'failure_cause':('provider_runtime_failure' if any(r['status']!='returned' for r in audit['requests'])
                                         else 'invalid_response') if origin=='retrieval_order_fallback' else None})
            except Exception as exc:
                units = [{'unit_id':uid,'id':str(sub.iloc[0]['id']),'origin':'provider_runtime_failure',
                          'rows':[],'failure_cause':type(exc).__name__} for uid,sub in self.w._ranking_units(frame)]
            if config['predict_qualifiers']:
                accepted = [r for u in units if u['origin']=='llm_selected' or
                    (u['origin']=='deterministic_bypass' and config['accept_deterministic_bypass']) for r in u['rows']]
                if accepted:
                    supported = self.identity.assess_species_identity_support(pd.DataFrame(accepted),
                        model_file=model,llm_model=config['model'],effort=config['effort'],
                        max_completion_tokens=config['max_completion_tokens'],usage_callback=usage.append)
                    qualified = self.qualifier.predict_species_qualifiers(supported,model_file=model,
                        llm_model=config['model'],effort=config['effort'],
                        max_completion_tokens=config['max_completion_tokens'],usage_callback=usage.append)
                    for index,row in qualified.iterrows():
                        failed = 'Qualifier response unavailable' in str(row.get('qualifier_reason',''))
                        qualified.at[index,'case_guard_status'] = 'postselection_failure' if failed else 'accepted'
                    for unit in units:
                        if unit['origin'] not in {'llm_selected','deterministic_bypass'}:
                            continue
                        part = qualified[qualified.id.astype(str)==unit['id']]
                        if 'component_id' in part:
                            part = part[part.component_id.fillna('').astype(str)==unit.get('component_id','')]
                        unit['rows'] = rows(part)
        return {'entities':frozen['entities'],'units':units,'production_rows':rows(selected) if 'selected' in locals() else [],
                'audit':audit,'events':events,'usage':usage}

    def retrieve_reactions(self, model, handoff, config):
        from core.reaction.species_evidence import build_queries
        from core.reaction.retrieval import RetrievalResources, ReactionRetriever
        if set(config) != {'catalog_path','encoder_dir','device','batch_size'} or config['device']!='cpu' or config['batch_size']!=64:
            raise ValueError('Pinned CPU float32 batch-64 final Phase 3D resources required')
        with self.boundaries():
            retriever = ReactionRetriever(RetrievalResources(**config))
            queries = build_queries(model,pd.DataFrame(handoff))
            records = []
            for query in queries:
                enrichment = query['query_enrichment']
                records.append({'query':query,'evidence':retriever.retrieve(enrichment['bm25_query'],
                                                                         dense_query=enrichment['dense_query'])})
        return {'reactions':records,'resources':retriever.provenance}

    def select_reactions(self, frozen, config):
        from core.reaction.grounded import provider_payload, execute_payload, classify_response, validate_evidence
        results = []
        for item in frozen['reactions']:
            if len(results) >= config['max_logical_requests']:
                raise PermissionError('Reaction selection request budget exhausted')
            evidence = item['evidence']
            validate_evidence(evidence)
            body = provider_payload(item['query']['query'],evidence,model=config['model'],
                reasoning_effort=config['reasoning_effort'],max_output_tokens=config['max_completion_tokens'])
            if config['provider_max_retries'] != 0 or config['sdk_max_retries'] != 0:
                raise ValueError('Production reaction transport has zero automatic retries')
            try:
                local = getattr(self, 'local_qwen', None)
                raw = local.reaction(body) if local is not None else execute_payload(body)
                status,answer,errors = classify_response(raw,evidence,config['model'])
                if local is not None:
                    local.journal('reaction_validation', status=status, errors=errors,
                                  attempt=local.attempts[-1]['attempt'])
                results.append({'id':item['query']['reaction_id'],'status':status,'answer':answer,
                                'errors':errors,'provider_payload':body,'raw_response':raw})
            except Exception as exc:
                results.append({'id':item['query']['reaction_id'],'status':'provider_runtime_failure',
                                'error':type(exc).__name__,'provider_payload':body})
        return {'reactions':results}
