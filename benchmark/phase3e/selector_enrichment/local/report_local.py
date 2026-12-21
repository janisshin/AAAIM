"""Render the local preparation report from measured artifacts."""
from prepare_local import HERE, read, require, retrieval, save


def main():
    run = read(HERE / "local_plan_manifest.json")
    models = read(HERE / "verified_models.json")
    table = []
    for key, row in run["models"].items():
        require(HERE / f"{key}_plan.jsonl.gz", row["plan_sha256"])
        if "smoke_count" in row:
            smoke = ", ".join(row["smoke_status"])
            speed = "–".join(f"{t:.1f}" for t in row["smoke_seconds"]) + " s"
            memory = f"{row['peak_allocated_mib']:.0f} / {row['peak_reserved_mib']:.0f} MiB"
            ranges = ["–".join(f"{t:.2f}" for t in row[f"estimated_hours_{n}"]) + " h" for n in (330, 110)]
        else:
            smoke = row.get("smoke_blocker", "pending")
            speed = memory = "—"
            ranges = ["—", "—"]
        table.append(f"| {key} | {row['min_prompt_tokens']}–{row['max_prompt_tokens']} | "
                     f"{row['max_prompt_tokens'] + row['generation']['max_new_tokens']} | "
                     f"{row['fit_count']}/330 | {smoke} | {speed} | {memory} | {' | '.join(ranges)} |")
    readme = f"""# Phase 3E.3a/b local selector preparation

The existing T1 evidence and GPT plan remain frozen. Spending authorization is withheld. No primary local units were executed. Both local model plans point to the exact original payload and candidate digests and preserve all five arms, 22 reactions and three proposed repeats.

## Verified checkpoints

- Plain **{models['base']}**, revision **{models['base_revision']}**, with no adapter. The same plain checkpoint performed the Cook–Antotate Prompt 12B grounded reaction selection. All three weight shards, index and tokenizer files matched the pinned Cook checkpoint manifest. See [historical Qwen grounded run](../../../../../cook_antotate/benchmark/cook_antotate/staged/reaction_selection_report.md).
- **{models['adapter']}**, revision **{models['adapter_revision']}**, with the same verified Qwen base. The local unmerged LoRA has rank {models['adapter_lora_rank']} and alpha {models['adapter_lora_alpha']}. Its observed weight SHA-256 is **{models['adapter_files_observed_sha256']['adapter_model.safetensors']}**. Its source identity matched the historical Phase 3C prediction manifest. This checksum identifies the cached bytes. A separately published adapter weight digest was unavailable for cross-checking.

Both use the existing a aa im Python environment. The package versions, tokenizer hashes and loaded effective template identities are in [verified_models.json](verified_models.json) and [local_plan_manifest.json](local_plan_manifest.json). Both native tokenizers have the same effective chat template digest and produced identical prompt counts. The tokenizer metadata advertises 1,010,000 tokens. The model config records {models['architecture_context']:,} positions. The experiment applies the established practical **8,192-token** combined ceiling and the **6,144 MiB** free-GPU preflight floor.

## Feasibility

| Model | Actual input range | Largest input + reserve | Fit | Strict smoke outcomes | Smoke latency | Peak allocated / reserved GPU | Estimated 330 | Estimated 110 |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
{chr(10).join(table)}

Times include one measured model load plus the observed two-call latency range extrapolated across each workload. This is a planning estimate. Longer generations and other GPU workloads can increase elapsed time and memory. Peak memory is PyTorch allocated/reserved memory during these prompts. Use separate fresh processes for the two models. The first in-process handoff left insufficient free GPU memory for the MetaboLLM preflight. Its attempted load was blocked before generation.

Smoke output files are separate from primary observations. Each smoke model exercised the original v3 arm and the longest rendered prompt. Recorded statuses measure reply compliance only. No references were read for plan construction or smoke classification.

## Review decision

Keep both frozen 330-unit manifests. Recommend 110 fresh generations per model by running only the first complete shuffled block, subject to review. Both historical configurations decode greedily, so no sampling seeds apply. Three identical-input runs can measure backend stability, but do not add independent biological or sampling replicates.

Both models use NF4 with double quantization, BF16 computation, single-query cached greedy SDPA and 512-token computational prefill chunks. The Qwen output budget is 2,048; MetaboLLM uses 512. The sole prompt transport addition is the unconstrained JSON schema instruction. The Qwen historical grammar and retrospective MetaboLLM repair policies are excluded. Raw outputs are passed to strict existing validation.

[Evaluation protocol](evaluation_protocol.md) · [Proposed roadmap](proposed_roadmap_update.md)

Reproduce one bounded smoke in a separate process from the original checkout with the existing interpreter. Pass the local prepare_local.py path, the original checkout as its first argument and either --smoke-model qwen or --smoke-model metabollm. The script does not expose a full-execution mode.
""".replace("a aa im", "aaaim")
    (HERE / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    save(HERE / "artifact_checksums.json", {p.name: retrieval.sha256(p) for p in sorted(HERE.iterdir())
         if p.is_file() and p.name != "artifact_checksums.json"})


if __name__ == "__main__":
    main()

