"""Cook-only stage boundaries. Importing this module performs no AAAIM work."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
REPO = CASE.parents[1]
MODEL_SHA256 = '9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff'
LLM_STAGES = {'normalization', 'species_selection', 'reaction_selection'}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def no_evaluation_data(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower().startswith(('reference', 'ground_truth', 'reviewed_species')):
                raise ValueError('Evaluation-only data is forbidden in prediction artifacts')
            no_evaluation_data(item)
    elif isinstance(value, list):
        for item in value:
            no_evaluation_data(item)


def seal(kind, model_sha256, payload, *, parent_sha256=None, algorithm_sha256=None):
    no_evaluation_data(payload)
    body = {'schema': 'cook-staged-v1', 'kind': kind, 'model_sha256': model_sha256,
            'parent_sha256': parent_sha256, 'algorithm_sha256': algorithm_sha256, 'payload': payload}
    return {**body, 'sha256': digest(body)}


def validate(artifact, kind, model_sha256, algorithm_sha256):
    if set(artifact) != {'schema','kind','model_sha256','parent_sha256','algorithm_sha256','payload','sha256'}:
        raise ValueError('Unexpected artifact fields')
    if artifact['schema'] != 'cook-staged-v1' or artifact['kind'] != kind:
        raise ValueError('Wrong stage input; evaluation/reference files are never prediction inputs')
    if artifact['model_sha256'] != model_sha256 or artifact['algorithm_sha256'] != algorithm_sha256:
        raise ValueError('Model or algorithm provenance mismatch')
    if digest({k:v for k,v in artifact.items() if k != 'sha256'}) != artifact['sha256']:
        raise ValueError('Artifact checksum mismatch')
    no_evaluation_data(artifact['payload'])
    return artifact['payload']


def write_new(path, artifact):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(artifact, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


class Runner:
    def __init__(self, api, model, model_sha256, algorithm_sha256):
        self.api, self.model = api, str(model)
        self.model_sha256, self.algorithm_sha256 = model_sha256, algorithm_sha256

    def contract(self, stage, config, artifact=None):
        if stage not in LLM_STAGES:
            raise ValueError('Not an LLM stage')
        required = {'model','max_completion_tokens','max_logical_requests','provider_max_retries','sdk_max_retries'}
        options = {'normalization':{'entity_type','validation','context','source_fidelity','chunk_size'},
                   'species_selection':{'n_return','predict_qualifiers','accept_deterministic_bypass','effort'},
                   'reaction_selection':{'reasoning_effort'}}
        if 'local_qwen' in config:
            from local_qwen import MODEL, contract_options
            required.add('local_qwen')
            if (config.get('model') != MODEL or config['local_qwen'] != contract_options(stage)
                    or config.get('provider_max_retries') != 0 or config.get('sdk_max_retries') != 0):
                raise ValueError('Require exact local Qwen contract and zero backend retries')
            if stage == 'normalization' and (config.get('chunk_size'), config.get('max_completion_tokens'),
                                             config.get('max_logical_requests')) != (25, 4096, 10):
                raise ValueError('Require the approved local normalization batching, tokens and attempt limit')
            if stage == 'reaction_selection' and config.get('reasoning_effort') != 'none':
                raise ValueError('Cloud reasoning effort is not supported by local Qwen')
        if set(config) != required | options[stage]:
            raise ValueError('Missing or unsupported exact-stage configuration fields')
        if not required <= set(config) or type(config['model']) is not str or not config['model'] or any(
                type(config[name]) is not int for name in ['max_completion_tokens','max_logical_requests','provider_max_retries','sdk_max_retries']) or config['max_completion_tokens'] < 1:
            raise ValueError('Explicit exact model, token limit and request/retry budgets required')
        if config['max_logical_requests'] < 1 or not 0 <= config['provider_max_retries'] <= 5 or config['sdk_max_retries']<0:
            raise ValueError('Invalid request budget')
        return {'stage':stage,'model_sha256':self.model_sha256,'algorithm_sha256':self.algorithm_sha256,
                'input_sha256':artifact['sha256'] if artifact else None,'config':config}

    def approval(self, stage, config, artifact, approval):
        contract = self.contract(stage, config, artifact)
        if not approval or approval.get('approved') is not True or not approval.get('user_authorization'):
            raise PermissionError('Explicit user approval of this exact LLM stage is required')
        if approval.get('contract_sha256') != digest(contract):
            raise PermissionError('Approval does not match exact model/config/input/code')
        return contract

    def _output(self, kind, payload, parent=None):
        return seal(kind, self.model_sha256, payload, parent_sha256=parent['sha256'] if parent else None,
                    algorithm_sha256=self.algorithm_sha256)

    def normalize(self, config, approval):
        self.approval('normalization', config, None, approval)  # before imports/model/provider
        if (config.get('entity_type'), config.get('validation'), config.get('context'),
            config.get('source_fidelity')) != ('auto', True, True, True):
            raise ValueError('Established AUTO structured/context/source-fidelity normalization required')
        if type(config['chunk_size']) is not int or config['chunk_size']<1 or any(type(config[key]) is not bool for key in ['validation','context','source_fidelity']):
            raise ValueError('Invalid normalization batching/flags')
        result = self.api.normalize(self.model, config)
        ids = self.api.species_ids(self.model)
        if sorted(result['entities']) != sorted(ids):
            raise ValueError('Every S001 species must remain represented')
        return self._output('normalization', {**result, 'config':config, 'population':ids,
            'user_authorization':approval['user_authorization']})

    def retrieve_species(self, normalized, config):
        data = validate(normalized, 'normalization', self.model_sha256, self.algorithm_sha256)
        if config != {'method':'direct','top_k':10,'databases':['chebi','uniprot','ncbigene'],
                      'tax_id':None,'validation':True,'source_fidelity':True}:
            raise ValueError('Use the reviewed established top-10 AUTO database configuration')
        result = self.api.retrieve_species(self.model, data, config)
        if sorted(result['entities']) != sorted(data['population']):
            raise ValueError('Retrieval dropped species')
        return self._output('species_retrieval', {**result,'config':config,
            'normalization':data,'resources':self.api.species_resources()}, normalized)

    def freeze(self, artifact, category):
        if category not in {'species','reactions'}:
            raise ValueError('Unknown freeze category')
        data = validate(artifact, category+'_retrieval', self.model_sha256, self.algorithm_sha256)
        # Lossless payload freeze: metadata, complete candidate objects and rows all remain.
        return self._output(category+'_frozen', data, artifact)

    def select_species(self, frozen, config, approval):
        data = validate(frozen, 'species_frozen', self.model_sha256, self.algorithm_sha256)
        self.approval('species_selection', config, frozen, approval)
        for key in ['n_return','predict_qualifiers','accept_deterministic_bypass','effort']:
            if key not in config:
                raise ValueError('Explicit selection/bypass/associated-stage configuration required')
        if type(config['n_return']) is not int or config['n_return']<1 or type(config['predict_qualifiers']) is not bool or type(config['accept_deterministic_bypass']) is not bool or config['effort'] not in {'low','high'}:
            raise ValueError('Invalid species selection configuration')
        result = self.api.select_species(self.model, data, config)
        if sorted(result['entities']) != sorted(data['entities']):
            raise ValueError('Selection dropped unsupported/abstained species')
        accepted = []
        for unit in result['units']:
            origin = unit['origin']
            eligible = origin == 'llm_selected' or (origin == 'deterministic_bypass' and config['accept_deterministic_bypass'])
            if eligible:
                for row in unit['rows']:
                    # Identity/qualifier decisions are preserved, not relabeled as ground truth.
                    if row.get('annotation') and row.get('identity_status','legacy_unassessed') in {'supported','legacy_unassessed'} and row.get('qualifier_status') != 'abstain' and row.get('case_guard_status','accepted')=='accepted':
                        accepted.append({**row,'selection_origin':origin})
        for sid in result['entities']:
            if not any(r['id']==sid for r in accepted):
                accepted.append({'id':sid,'annotation':'','identity_status':'unresolved',
                                 'qualifier':'','qualifier_status':'abstain','selection_origin':'not_accepted'})
        return self._output('species_selected', {**result,'config':config,'handoff_rows':accepted,
            'frozen_candidates_sha256':frozen['sha256'],'user_authorization':approval['user_authorization']}, frozen)

    def retrieve_reactions(self, selected, config):
        data = validate(selected, 'species_selected', self.model_sha256, self.algorithm_sha256)
        result = self.api.retrieve_reactions(self.model, data['handoff_rows'], config)
        return self._output('reactions_retrieval', {**result,'config':config,
            'species_selected_sha256':selected['sha256']}, selected)

    def select_reactions(self, frozen, config, approval):
        data = validate(frozen, 'reactions_frozen', self.model_sha256, self.algorithm_sha256)
        self.approval('reaction_selection', config, frozen, approval)
        result = self.api.select_reactions(data, config)
        return self._output('reactions_selected', {**result,'config':config,
            'frozen_candidates_sha256':frozen['sha256'],'user_authorization':approval['user_authorization']}, frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['plan','normalize','retrieve-species','freeze-species','select-species',
                                         'retrieve-reactions','freeze-reactions','select-reactions'])
    parser.add_argument('--model', default=str(CASE/'prediction_inputs/S001_unannotated.sbml'))
    parser.add_argument('--input')
    parser.add_argument('--config', required=True)
    parser.add_argument('--approval')
    parser.add_argument('--out')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--plan-stage', choices=sorted(LLM_STAGES), default='normalization')
    args = parser.parse_args()
    import sys
    primary = REPO.parents[2]
    if Path(sys.executable).resolve() != (primary/'aaaim/Scripts/python.exe').resolve():
        raise SystemExit('Use the primary repository aaaim/Scripts/python.exe')
    config = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    artifact = json.loads(Path(args.input).read_text(encoding='utf-8-sig')) if args.input else None
    algorithm = json.loads((HERE/'algorithm_manifest.json').read_text())
    for rel,wanted in algorithm['files'].items():
        if file_sha(REPO/rel) != wanted:
            raise SystemExit('Production source drift: '+rel)
    runner = Runner(None,args.model,MODEL_SHA256,digest(algorithm))
    if args.stage == 'plan':
        if args.plan_stage!='normalization' and not artifact:
            raise SystemExit('Selection planning requires the exact frozen candidate artifact')
        if artifact:
            expected = {'species_selection':'species_frozen','reaction_selection':'reactions_frozen'}.get(args.plan_stage)
            validate(artifact,expected,MODEL_SHA256,digest(algorithm))
        contract = runner.contract(args.plan_stage,config,artifact)
        print(json.dumps({'approved':False,'contract':contract,'contract_sha256':digest(contract),
                          'user_authorization':None},indent=2))
        return
    if not args.execute or not args.out:
        raise SystemExit('Execution is opt-in and requires a new --out path')
    if not Path(args.out).resolve().is_relative_to((HERE/'_runs').resolve()):
        raise SystemExit('Stage output must stay in ignored staged/_runs/')
    if Path(args.out).exists():
        raise SystemExit('Refusing to overwrite stage output')
    approval = json.loads(Path(args.approval).read_text(encoding='utf-8-sig')) if args.approval else None
    # All LLM approvals are checked before importing production modules.
    stages = {'normalize':'normalization','select-species':'species_selection','select-reactions':'reaction_selection'}
    if args.stage in stages:
        stage = stages[args.stage]
        if stage != 'normalization':
            validate(artifact, 'species_frozen' if stage == 'species_selection' else 'reactions_frozen',
                     MODEL_SHA256, digest(algorithm))
        runner.approval(stage,config,artifact,approval)
    if args.stage.startswith('freeze-'):
        output = runner.freeze(artifact,args.stage.removeprefix('freeze-'))
    else:
        if file_sha(args.model) != MODEL_SHA256:
            raise SystemExit('Prediction input must be the verified S001 conversion')
        sys.path.insert(0,str(REPO))
        with ExitStack() as stack:
            local = None
            if args.stage in stages and 'local_qwen' in config:
                from local_qwen import Journal, QwenSession, normalization_summary, offline
                stack.enter_context(offline())
                out = Path(args.out).resolve()
                summary = out.with_suffix('.species.csv')
                if args.stage == 'normalize' and summary.exists():
                    raise SystemExit('Refusing to overwrite the normalization summary')
                journal = Journal(out.with_suffix('.journal.jsonl'))
                local = QwenSession(REPO,config,journal,stage)
                journal('run_start', approval_contract_sha256=approval['contract_sha256'],
                        model_sha256=MODEL_SHA256, algorithm_sha256=digest(algorithm))
                try:
                    local.prepare()
                except Exception as exc:
                    journal('preflight_failed', error=f'{type(exc).__name__}: {exc}')
                    raise
            from production_adapter import ProductionAPI
            runner.api = ProductionAPI(REPO,local_qwen=local)
            if args.stage=='normalize': output = runner.normalize(config,approval)
            elif args.stage=='retrieve-species': output = runner.retrieve_species(artifact,config)
            elif args.stage=='select-species': output = runner.select_species(artifact,config,approval)
            elif args.stage=='retrieve-reactions': output = runner.retrieve_reactions(artifact,config)
            else: output = runner.select_reactions(artifact,config,approval)
            write_new(args.out,output)
            if local is not None:
                if args.stage == 'normalize':
                    normalization_summary(output,summary)
                journal('frozen', kind=output['kind'], sha256=output['sha256'])
    if args.stage.startswith('freeze-'):
        write_new(args.out,output)
    print(json.dumps({'kind':output['kind'],'sha256':output['sha256'],'output':args.out}))


if __name__=='__main__':
    main()
