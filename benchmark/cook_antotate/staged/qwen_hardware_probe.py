"""Memory/timing-only probes. Never reads SBML or accepts scientific text."""
import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

from local_qwen import HERE, Journal, MODEL, QwenSession, contract_options, offline


TARGETS = (4096, 8192, 12288, 16384, 24576)
NEW_TOKENS = 16
MIB = 1024**2
KV_MIB_PER_TOKEN = 144 / 1024
MATH_SCORE_MIB_PER_TOKEN = 32 * 512 * 4 / MIB
HEADROOM_MIB = 512


def gpu_storage(model, kind):
    """Count unique CUDA tensor storages, including bitsandbytes state."""
    import torch
    import bitsandbytes as bnb

    counted = set()
    sizes = {}

    def add(category, tensor):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
            return
        storage = tensor.untyped_storage()
        address = storage.data_ptr()
        if address and address not in counted:
            counted.add(address)
            sizes[category] = sizes.get(category, 0) + storage.nbytes()

    def nf4_state(state):
        if state is not None:
            for name in ("absmax", "code", "offset"):
                add("quant_metadata", getattr(state, name, None))
            nf4_state(getattr(state, "state2", None))

    for param in model.parameters():
        quant = isinstance(param, (bnb.nn.Params4bit, bnb.nn.Int8Params))
        add("quant_weights" if quant else "unquantized_parameters", param)
    for module in model.modules():
        if kind == "nf4" and isinstance(module, bnb.nn.Linear4bit):
            nf4_state(module.weight.quant_state)
        if kind == "int8" and isinstance(module, bnb.nn.Linear8bitLt):
            for obj in (module.weight, module.state):
                add("quant_weights", getattr(obj, "CB", None))
                add("quant_metadata", getattr(obj, "SCB", None))
    for tensor in model.buffers():
        add("model_buffers", tensor)
    return {key: value / MIB for key, value in sizes.items()}


class Probe(QwenSession):
    def __init__(self, repo, journal, kind):
        # A separate CLI and mock text/token stream; never an approved stage transport.
        super().__init__(repo, {"model": MODEL, "local_qwen": contract_options("normalization")},
                         journal, "normalization")
        self.kind = kind

    def encode(self, messages, output_limit):
        import torch
        from transformers import BatchEncoding

        assert messages == [{"role": "user", "content": "hardware-only token probe"}]
        assert output_limit == NEW_TOKENS and self.target in TARGETS
        # Fixed token IDs and real causal attention shapes. No species prompt, labels,
        # biology, reference data or scientific context changes are involved.
        count = self.target - output_limit
        token = self.tokenizer.encode(" test", add_special_tokens=False)[0]
        ids = torch.full((1, count), token, dtype=torch.long)
        return "hardware-only token probe", BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)}), count

    def load(self):
        if self.model is not None:
            return
        if self.kind == "nf4":
            return super().load()
        import torch
        import bitsandbytes as bnb
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        before = self.memory(torch)
        if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != self.serving["gpu"]
                or not torch.cuda.is_bf16_supported() or before["free"] < 6656):
            raise RuntimeError("INT8 preflight GPU or free-memory envelope mismatch")
        self.journal("load_start", memory=before)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        quant = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0,
                                   llm_int8_has_fp16_weight=False, llm_int8_enable_fp32_cpu_offload=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            quantization_config=quant, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        layers = [module for module in self.model.modules() if isinstance(module, bnb.nn.Linear8bitLt)]
        if (self.model.config._attn_implementation != "sdpa" or self.model.config.dtype != torch.bfloat16
                or not self.model.is_loaded_in_8bit or hasattr(self.model, "peft_config") or not layers
                or any(module.weight.dtype != torch.int8 or module.state.has_fp16_weights for module in layers)
                or any(t.device != torch.device("cuda:0") for t in self.model.parameters())
                or any(t.device != torch.device("cuda:0") for t in self.model.buffers())):
            raise RuntimeError("Unexpected INT8 placement or quantization")
        torch.cuda.synchronize()
        self.journal("load_complete", seconds=perf_counter() - start, memory=self.memory(torch))


def predicted_peak(target, live, past=None):
    """Conservative extrapolation using prior observed reserve when available."""
    kv = target * KV_MIB_PER_TOKEN
    if past is None:
        return live + kv + 2 * target * MATH_SCORE_MIB_PER_TOKEN + 512
    prev_len, prev_reserved = past
    growth = (target - prev_len) * (KV_MIB_PER_TOKEN + 2 * MATH_SCORE_MIB_PER_TOKEN)
    return max(prev_reserved + growth, live + kv + target * MATH_SCORE_MIB_PER_TOKEN + 256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quantization", choices=("nf4", "int8"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo = HERE.parents[2]
    if Path(sys.executable).resolve() != (repo.parents[2] / "aaaim/Scripts/python.exe").resolve():
        raise SystemExit("Use the required aaaim interpreter")
    if not args.out.resolve().is_relative_to((HERE / "_runs").resolve()):
        raise SystemExit("Hardware logs must stay under staged/_runs/")
    journal = Journal(args.out)
    sys.path.insert(0, str(repo))
    with offline():
        import torch
        from core.annotation_workflow import _normalization_response_format

        journal("probe_configuration", quantization=args.quantization, targets=TARGETS,
                decode_token_limit=NEW_TOKENS, scientific_input=False)
        probe = Probe(repo, journal, args.quantization)
        probe.prepare()
        probe.load()
        journal("weight_storage", **gpu_storage(probe.model, args.quantization))
        schema = _normalization_response_format()["json_schema"]["schema"]
        past = None
        for target in TARGETS:
            gc.collect()
            torch.cuda.empty_cache()
            before = probe.memory(torch)
            peak = predicted_peak(target, before["allocated"], past)
            available = before["free"] + before["reserved"]
            if peak + HEADROOM_MIB > available:
                journal("probe_skipped", target=target, forecast_peak_mib=peak,
                        available_mib=available, minimum_headroom_mib=HEADROOM_MIB)
                print(f"{args.quantization} {target}: skipped for headroom ({peak:.0f} + {HEADROOM_MIB} > {available:.0f} MiB)")
                break
            probe.target = target
            record = probe.generate([{"role":"user","content":"hardware-only token probe"}],
                                    schema, NEW_TOKENS, logical_stage="hardware_only")
            keys = ("stop", "usage", "prefill_seconds", "decode_seconds", "generation_seconds", "memory_before", "memory_after")
            journal("probe_result", target=target, **{key: record[key] for key in keys if key in record})
            if record["stop"] not in {"eos", "length"}:
                raise RuntimeError(f"Technical probe failure at {target}: {record['stop']}: {record.get('error')}")
            past = target, record["memory_after"]["peak_reserved"]
            print(f"{args.quantization} {target}: {record['usage']}, prefill {record['prefill_seconds']:.2f} s, "
                  f"decode {record['decode_seconds']:.2f} s, peak reserved {past[1]:.0f} MiB", flush=True)
        journal("probe_finished")


if __name__ == "__main__":
    main()
