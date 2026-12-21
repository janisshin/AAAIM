"""Lazy GPU backend. Nothing loads/generates unless explicitly invoked by runner."""
import contextlib
import hashlib
import time
import traceback


class Backend:
    def __init__(self,config):
        from pathlib import Path
        import json
        import psutil
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
        from peft import PeftModel
        import os
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
        self.config=config;self.torch=torch
        if not torch.cuda.is_available() or 'RTX 3070' not in torch.cuda.get_device_name(0) or not torch.cuda.is_bf16_supported():
            raise RuntimeError('approved RTX3070/BF16 runtime unavailable')
        if psutil.virtual_memory().available<6*2**30 or torch.cuda.mem_get_info()[0]<5.8*2**30:
            raise RuntimeError('insufficient loading headroom; close unnecessary applications; no process terminated')
        root=Path(__file__).resolve().parent.parent
        inventory=json.loads((root/'local_preflight_v1/model_resources.json').read_text(encoding='utf-8'))
        observed=[{'role':f['role'],'file':Path(f['path']).name,'bytes':f['bytes'],'sha256':f['sha256']} for f in inventory['files']]
        if observed!=config['model_resources'] or inventory['base_revision']!=config['backbone_revision'] or inventory['adapter_revision']!=config['adapter_revision']:
            raise ValueError('runtime resource inventory differs from frozen configuration')
        for f in inventory['files']:
            with open(f['path'],'rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=f['sha256']:
                    raise ValueError('cached model resource changed')
        base=Path(next(f['path'] for f in inventory['files'] if f['role']=='base' and Path(f['path']).name=='config.json')).parent
        adapter=Path(next(f['path'] for f in inventory['files'] if f['role']=='adapter' and Path(f['path']).name=='adapter_config.json')).parent
        torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        self.backbone=AutoModelForCausalLM.from_pretrained(str(base),local_files_only=True,trust_remote_code=False,
            device_map={'':'cuda:0'},dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa',
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16))
        self.model=PeftModel.from_pretrained(self.backbone,str(adapter),is_trainable=False,local_files_only=True,autocast_adapter_dtype=True).eval()
        self.tokenizer=AutoTokenizer.from_pretrained(str(adapter),local_files_only=True,trust_remote_code=False)
        self.layers=[m for m in self.model.modules() if hasattr(m,'lora_A') and hasattr(m,'disable_adapters')]
        if len(self.layers)!=252 or any(m.merged for m in self.layers) or {str(p.device) for p in self.model.parameters()}!={'cuda:0'}:
            raise RuntimeError('adapter/device placement mismatch')

    def __call__(self,request):
        from transformers import GenerationConfig
        from checkpoint import digest
        import psutil
        torch=self.torch
        self.model.set_adapter('default')
        enabled=self.config['adapter_enabled']
        with contextlib.nullcontext() if enabled else self.model.disable_adapter():
            if any(bool(m.disable_adapters)==enabled or m.merged for m in self.layers):
                raise RuntimeError('adapter switch failed')
            text=self.tokenizer.apply_chat_template(request['messages'],tokenize=False,add_generation_prompt=True)
            encoded=self.tokenizer(text,return_tensors='pt',add_special_tokens=False,truncation=False)
            n=encoded.input_ids.shape[-1]
            if hashlib.sha256(text.encode()).hexdigest()!=request['rendered_prompt_sha256'] or digest(encoded.input_ids[0].tolist())!=request['input_token_ids_sha256'] or n!=request['input_tokens']:
                raise ValueError('runtime prompt/token identity mismatch')
            if n+request['generation_config']['max_new_tokens']>16384:
                raise ValueError('context budget exceeded')
            gen=GenerationConfig.from_dict(request['generation_config'])
            if gen.to_dict()!=request['generation_config']:
                raise ValueError('generation settings changed at runtime')
            torch.manual_seed(request['seed']);torch.cuda.manual_seed_all(request['seed'])
            torch.cuda.reset_peak_memory_stats();events=[];pending=[];seen=0
            def pre(module,args,kwargs):
                nonlocal seen
                tokens=kwargs.get('input_ids',args[0] if args else None)
                category='prefill' if seen<n else 'decode'
                if category=='prefill':
                    seen+=tokens.shape[-1]
                start=torch.cuda.Event(enable_timing=True);start.record();pending.append((category,start))
            def post(module,args,kwargs,out):
                category,start=pending.pop();end=torch.cuda.Event(enable_timing=True);end.record();events.append((category,start,end))
            h1=self.backbone.register_forward_pre_hook(pre,with_kwargs=True)
            h2=self.backbone.register_forward_hook(post,with_kwargs=True)
            started=time.perf_counter()
            try:
                with torch.inference_mode():
                    output=self.model.generate(**encoded.to('cuda:0'),generation_config=gen,**request['forward_options'])
                torch.cuda.synchronize();elapsed=time.perf_counter()-started
                ids=output.sequences[0,n:].tolist();raw=self.tokenizer.decode(ids,skip_special_tokens=True)
                eos=gen.eos_token_id if isinstance(gen.eos_token_id,list) else [gen.eos_token_id]
                completed=bool(ids and ids[-1] in eos)
                if seen!=n:
                    raise RuntimeError('complete prompt not observed')
                result={'raw_response':raw,'generation_success':completed,'output_token_ids':ids,'output_tokens':len(ids),
                    'stopping_reason':'eos' if completed else 'token_limit_or_other_stop','total_generation_seconds':elapsed,
                    'prefill_gpu_seconds':sum(a.elapsed_time(b) for c,a,b in events if c=='prefill')/1000,
                    'decode_gpu_seconds':sum(a.elapsed_time(b) for c,a,b in events if c=='decode')/1000,
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                    'ram_available_bytes':psutil.virtual_memory().available,'process_rss_bytes':psutil.Process().memory_info().rss,
                    'effective_configuration_sha256':request['configuration_sha256'],
                    'runtime':{'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,
                        'flash_sdp_enabled':torch.backends.cuda.flash_sdp_enabled(),
                        'memory_efficient_sdp_enabled':torch.backends.cuda.mem_efficient_sdp_enabled(),
                        'math_sdp_enabled':torch.backends.cuda.math_sdp_enabled(),
                        'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
                        'actual_parameter_devices':sorted({str(p.device) for p in self.model.parameters()})}}
                del output
                return result
            except Exception as exc:
                return {'raw_response':None,'generation_success':False,'runtime_failure':True,
                    'error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc(),
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                    'ram_available_bytes':psutil.virtual_memory().available,'process_rss_bytes':psutil.Process().memory_info().rss}
            finally:
                h1.remove();h2.remove()
                del encoded
                torch.cuda.empty_cache()
