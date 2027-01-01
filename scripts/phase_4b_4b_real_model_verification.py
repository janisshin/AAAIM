"""Bounded real-model verification for AAAIM's native LocalLLM provider."""

from __future__ import annotations

import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(
    r"c:\Users\janis\Documents\software_projects\janisshin\AAAIM"
    r"\benchmark\phase3\metabolm_grounded_comparison\_hf_cache\hub"
    r"\models--Qwen--Qwen3-4B-Instruct-2507\snapshots"
    r"\cdbee75f17c01a7cc42f958dc650907174af0554"
)
LLGUIDANCE_DEPS = Path(
    r"C:\Users\janis\Documents\software_projects\janisshin"
    r"\Cook-Antotate-private-archive-0567e46\payload\case-study-worktree"
    r"\benchmark\cook_antotate\staged\_local_deps"
)
FIXTURE = ROOT / "docs" / "phase_4b_4b_glucose_species.xml"
RESULTS = ROOT / "docs" / "phase_4b_4b_results.json"
EXPECTED_GLUCOSE_IDS = {"CHEBI:4167", "CHEBI:42758", "CHEBI:17234"}
PRIMARY_GLUCOSE_ID = "CHEBI:17234"

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("OPENROUTER_API_KEY", None)
os.environ.pop("OPENAI_BASE_URL", None)

sys.path.insert(0, str(ROOT))
if LLGUIDANCE_DEPS.is_dir():
    sys.path.insert(0, str(LLGUIDANCE_DEPS))

NETWORK_ATTEMPTS: list[str] = []


def _blocked(*args, **kwargs):
    NETWORK_ATTEMPTS.append(repr((args, kwargs)))
    raise RuntimeError("Network access blocked during offline LocalLLM verification")


socket.socket.connect = _blocked  # type: ignore[method-assign]
socket.socket.connect_ex = _blocked  # type: ignore[method-assign]
socket.create_connection = _blocked  # type: ignore[assignment]
socket.getaddrinfo = _blocked  # type: ignore[assignment]


def gpu_snapshot():
    import torch

    free, total = torch.cuda.mem_get_info(0)
    return {
        "allocated_mib": round(torch.cuda.memory_allocated(0) / 1024 / 1024, 1),
        "reserved_mib": round(torch.cuda.memory_reserved(0) / 1024 / 1024, 1),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 1024 / 1024, 1),
        "free_mib": round(free / 1024 / 1024, 1),
        "total_mib": round(total / 1024 / 1024, 1),
    }


def main() -> int:
    started = time.time()
    report: dict = {
        "started_unix": started,
        "checkpoint": str(CHECKPOINT),
        "fixture": str(FIXTURE),
        "llguidance_path": str(LLGUIDANCE_DEPS),
        "network_attempts": NETWORK_ATTEMPTS,
        "checks": {},
    }
    try:
        import torch
        from jsonschema import Draft202012Validator
        from core.annotation_workflow import annotate_model
        from core.local_llm import LocalLLM
        import llguidance

        report["runtime"] = {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "bf16": torch.cuda.is_bf16_supported(including_emulation=False),
            "llguidance_file": getattr(llguidance, "__file__", None),
            "llguidance_version": getattr(llguidance, "__version__", None),
        }
        report["gpu_before_load"] = gpu_snapshot()

        local = LocalLLM(
            CHECKPOINT,
            device="cuda:0",
            quantization="nf4",
            max_new_tokens=1024,
            max_total_tokens=8192,
            prefill_chunk_size=512,
        )

        usage = []
        t0 = time.time()
        plain = local.complete(
            [{"role": "user", "content": "Reply with exactly the word pong."}],
            usage_callback=usage.append,
        )
        report["checks"]["plain_text"] = {
            "seconds": round(time.time() - t0, 2),
            "content": plain.get("content"),
            "usage": usage[-1] if usage else None,
            "nonempty": bool(plain.get("content")),
            "gpu": gpu_snapshot(),
        }
        report["gpu_after_load"] = gpu_snapshot()
        report["model_class"] = type(local._model).__name__
        report["model_device"] = str(next(local._model.parameters()).device)
        report["quantization_config"] = getattr(local._model, "quantization_method", None) or str(
            getattr(local._model.config, "quantization_config", None)
        )

        generate_trace = []
        original_generate = local._model.generate

        def traced_generate(*args, **kwargs):
            processors = kwargs.get("logits_processor") or []
            wrapped = []

            def wrap(processor):
                def inner(input_ids, scores):
                    generate_trace.append(
                        {
                            "input_ids_type": type(input_ids).__name__,
                            "input_ids_device": str(getattr(input_ids, "device", None)),
                            "scores_type": type(scores).__name__,
                            "scores_device": str(getattr(scores, "device", None)),
                            "scores_is_tensor": bool(torch.is_tensor(scores)),
                            "scores_dtype": str(getattr(scores, "dtype", None)),
                        }
                    )
                    return processor(input_ids, scores)

                return inner

            for processor in processors:
                wrapped.append(wrap(processor))
            if wrapped:
                kwargs = dict(kwargs)
                kwargs["logits_processor"] = wrapped
            generate_trace.append(
                {
                    "prefill_chunk_size": kwargs.get("prefill_chunk_size"),
                    "max_new_tokens": kwargs.get("max_new_tokens"),
                    "do_sample": kwargs.get("do_sample"),
                    "logits_processor_count": len(processors),
                }
            )
            return original_generate(*args, **kwargs)

        local._model.generate = traced_generate

        schema = {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["ok"]},
                "value": {"type": "integer"},
            },
            "required": ["status", "value"],
            "additionalProperties": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "phase4b_structured", "schema": schema, "strict": True},
        }
        t1 = time.time()
        structured = local.complete(
            [
                {
                    "role": "user",
                    "content": 'Return only JSON with status "ok" and value 7.',
                }
            ],
            response_format=response_format,
            usage_callback=usage.append,
        )
        structured_text = structured.get("content") or ""
        parsed = None
        schema_valid = False
        try:
            parsed = json.loads(structured_text)
            schema_valid = Draft202012Validator(schema).is_valid(parsed)
        except json.JSONDecodeError:
            parsed = None
        tensor_steps = [row for row in generate_trace if row.get("scores_is_tensor")]
        report["checks"]["structured"] = {
            "seconds": round(time.time() - t1, 2),
            "content": structured_text,
            "parsed": parsed,
            "schema_valid": schema_valid,
            "usage": usage[-1] if usage else None,
            "logits_processor_used": any(row.get("logits_processor_count") for row in generate_trace),
            "real_cuda_tensors": bool(tensor_steps)
            and all(
                row["scores_is_tensor"] and str(row["scores_device"]).startswith("cuda")
                for row in tensor_steps
            ),
            "mask_steps": len(tensor_steps),
            "generate_trace_head": generate_trace[:3],
            "gpu": gpu_snapshot(),
        }

        t2 = time.time()
        save_to = ROOT / "docs" / "_phase_4b_4b_annotation"
        result = annotate_model(
            str(FIXTURE),
            llm_model=local,
            annotate="species",
            method="direct",
            entity_type="auto",
            database=["chebi", "ncbigene", "uniprot"],
            max_entities=1,
            max_completion_tokens=1024,
            save_to=str(save_to),
            verbose=False,
        )
        table = result.species_recommendations_df
        metrics = result.metrics
        rows = table.to_dict("records") if table is not None else []
        annotations = [
            str(row.get("annotation", "")).strip().upper()
            for row in rows
            if str(row.get("id", "")).strip() == "glucose"
        ]
        grounded = [ann for ann in annotations if ann in EXPECTED_GLUCOSE_IDS]
        report["checks"]["species_annotation"] = {
            "seconds": round(time.time() - t2, 2),
            "rows": rows,
            "annotations": annotations,
            "grounded_expected": grounded,
            "primary_expected": PRIMARY_GLUCOSE_ID,
            "metrics_error": metrics.get("error") if isinstance(metrics, dict) else None,
            "llm_usage": metrics.get("llm_usage") if isinstance(metrics, dict) else None,
            "gpu": gpu_snapshot(),
            "same_session_loaded": local._model is not None,
        }
        report["usage_records"] = usage
        report["gpu_end"] = gpu_snapshot()
        report["network_attempts"] = NETWORK_ATTEMPTS
        report["elapsed_seconds"] = round(time.time() - started, 2)

        plain_ok = report["checks"]["plain_text"]["nonempty"]
        structured_ok = (
            report["checks"]["structured"]["schema_valid"]
            and report["checks"]["structured"]["real_cuda_tensors"]
            and report["checks"]["structured"]["logits_processor_used"]
        )
        species_ok = bool(grounded) and not report["checks"]["species_annotation"]["metrics_error"]
        offline_ok = not NETWORK_ATTEMPTS
        report["pass"] = {
            "plain_text": plain_ok,
            "structured": structured_ok,
            "species_annotation": species_ok,
            "offline": offline_ok,
        }
        RESULTS.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps(report["pass"], indent=2))
        return 0 if all(report["pass"].values()) else 2
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        report["network_attempts"] = NETWORK_ATTEMPTS
        report["elapsed_seconds"] = round(time.time() - started, 2)
        try:
            report["gpu_end"] = gpu_snapshot()
        except Exception:
            pass
        RESULTS.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(report["error"])
        print(report["traceback"])
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
