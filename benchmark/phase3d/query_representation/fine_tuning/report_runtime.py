"""Export small optimizer and inference reports from the local run records."""
import csv

from train import ARMS, HERE, read, table


def gib(value):
    return value / 2**30


def main():
    manifest = read(HERE / "checkpoint_manifest.json")
    inference = read(HERE / "candidate_freeze.json")
    evaluation = read(HERE / "provenance.json")
    update_rows = []
    for arm in ARMS:
        for epoch in (1, 2, 3):
            source = HERE / "_checkpoints" / arm / f"training_metrics_epoch_{epoch}.json"
            obj = read(source)
            update_rows.extend({"arm": arm, **row} for row in obj["loss_trajectory"])
    assert len(update_rows) == 2604
    table("optimizer_updates.csv", update_rows)
    with (HERE / "training_metrics.csv").open(encoding="utf-8", newline="") as stream:
        training = list(csv.DictReader(stream))
    lines = [
        "# Runtime, memory and restoration", "",
        "Training used the existing NVIDIA RTX 3070 CUDA 12.8 stack with FP16",
        "autocast and gradient scaling. Both arms used the historical seed.",
        "The initial weight state digests match. Optimizers and schedulers",
        "started fresh. CUDA/cuDNN kernels can vary across drivers or library",
        "versions. Fixed seeds and deterministic cuDNN settings do not",
        "establish bit-identical reruns across environments.", "",
        "| Arm | Training seconds | Peak allocated VRAM | Peak reserved VRAM | Updates | Skips |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        group = [r for r in training if r["arm"] == arm]
        seconds = sum(float(r["training_seconds"]) for r in group)
        a = max(int(r["peak_allocated_vram_bytes"]) for r in group)
        b = max(int(r["peak_reserved_vram_bytes"]) for r in group)
        updates = sum(int(r["optimizer_updates_epoch"]) for r in group)
        skips = sum(int(r["skipped_optimizer_updates"]) for r in group)
        lines.append(f"| {arm} | {seconds:.1f} | {gib(a):.2f} GiB | {gib(b):.2f} GiB | {updates} | {skips} |")

    lines.extend(["", "The [optimizer update log](optimizer_updates.csv) records the executed",
        "learning-rate trajectory, loss and skipped-update indicator per group.", "",
        "### Matched inference", "",
        "| Checkpoint | Documents (s) | Query encoding (s) | Score and sort (s) | Peak allocated VRAM (GiB) |",
        "| --- | ---: | ---: | ---: | ---: |"])
    for row in inference["entries"]:
        q = sum(r["query_encode_seconds"] for r in row["representations"])
        s = sum(r["score_sort_seconds"] for r in row["representations"])
        lines.append(f"| {row['label']} | {row['document_reencoding_seconds']:.2f} | {q:.2f} | {s:.2f} | "
                     f"{gib(row['peak_gpu_allocated_bytes']):.2f} |")
    cpu_peak = inference["rank_process_peak_cpu_working_set_bytes"]
    eval_peak = evaluation["evaluation_peak_cpu_working_set_bytes"]
    if cpu_peak is not None and eval_peak is not None:
        lines.extend(["", f"Ranking process peak CPU working set was {gib(cpu_peak):.2f} GiB.",
                      f"Fused scoring peaked at {gib(eval_peak):.2f} GiB. These process-level",
                      "measurements include libraries and archive buffers."])
    epoch0 = next(r for r in manifest["checkpoints"] if r["epoch"] == 0)
    trained = next(r for r in manifest["checkpoints"] if r["epoch"] == 1)
    lines.extend(["", "The frozen Phase 3B entry encodes three representations and the",
        "shared epoch-zero entry encodes two. Trained entries encode one each.",
        "These timings exclude lexical reranking because BM25 results are reused.",
        "Each checkpoint's matrix contains 12,312 × 384 float32 vectors",
        f"({inference['entries'][0]['matrix_bytes']:,} bytes including the NumPy header).",
        f"Epoch-zero checkpoint files are {epoch0['bytes']:,} bytes and completed",
        f"checkpoint files are approximately {trained['bytes']:,} bytes with",
        "optimizer and scheduler state. Encoder architecture and width are unchanged.", "",
        "### Restore and verify", "",
        "Use the checkpoint path in [checkpoint_manifest.json](checkpoint_manifest.json)",
        "and verify SHA-256 before loading. Reconstruct the BGE architecture and tokenizer",
        "from the hashed original local snapshot in [training_config.json](training_config.json).",
        "Load the verified checkpoint's model_state on CPU through torch.load with",
        "weights_only=True and then set eval mode. For a matched replay, use the",
        "document matrix with the same checkpoint hash in",
        "[candidate_freeze.json](candidate_freeze.json). Verify its file checksum",
        "and the separate dense order checksums. To regenerate these files, run",
        "rank.py against the verified checkpoints. The historical best checkpoint",
        "path appears in the earlier provenance audit.", "",
        "Production adoption in Phase 3D.8 would package a verified weights-only",
        "encoder, pin its archive and manifest hashes, and key ranking and vector",
        "caches by weights, tokenizer, catalog, backend and query template. The",
        "provider response cache still requires exact request identity when",
        "rankings change. No production migration was performed.", ""])
    (HERE / "runtime_memory_report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
