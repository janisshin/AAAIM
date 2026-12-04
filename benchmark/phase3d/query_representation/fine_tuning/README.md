# Phase 3D.7c matched Q1 and Q2 fine-tuning

Run from the reviewed AAAIM checkout using the existing AAAIM Python
interpreter. The trainer resolves the previously installed CUDA stack
and verified original BGE snapshot from that checkout. Supply the
existing Phase 3D.7a integration worktree for its frozen lexical ranks.
No network or new dependency installation is needed.

```powershell
$exp = 'benchmark/integration_worktrees/phase3d_query_representation/benchmark/phase3d/query_representation/fine_tuning'
$ec = 'benchmark/integration_worktrees/phase3d_enrichment'
& .\aaaim\Scripts\python.exe "$exp/train.py" .
& .\aaaim\Scripts\python.exe "$exp/rank.py" . $ec
& .\aaaim\Scripts\python.exe "$exp/evaluate.py" . $ec
& .\aaaim\Scripts\python.exe "$exp/report_runtime.py"
& .\aaaim\Scripts\python.exe -m pytest "$exp/test_fine_tuning.py" -q
& .\aaaim\Scripts\python.exe "$exp/figures.py" --plot-libs benchmark/case_studies/may_sershen_retrieval_ablation/_plot_libs
```

The training and ranking commands run separately. Ranking requires all
eight recorded epoch artifacts. The scorer verifies each checkpoint's
ranking and embedding checksums and seals the fused ranking prefixes
before it opens the allowlisted validation projection. The 12,312-entry
catalog and full orders are retained for matched MRR. For the historical
baseline, the archived dense order is Top 100 only, so dense MRR is
reported at depth 100. RRF uses the same accession-order zero-score tail
in both cases.

- [Frozen protocol](training_protocol.md), [configuration](training_config.json), [population](training_population_manifest.json), [negative verification](negative_sampling_verification.json)
- [Training metrics](training_metrics.csv), [optimizer updates](optimizer_updates.csv), [checkpoint manifest](checkpoint_manifest.json), [candidate freeze](candidate_freeze.json), [fusion freeze](fusion_freeze.json), [checkpoint selection](checkpoint_selection.json)
- [Validation metrics](validation_metrics.csv), [cluster metrics](per_cluster_metrics.csv), [model metrics](per_model_metrics.csv), [stratified metrics](stratified_metrics.csv), [paired comparisons](paired_comparisons.csv), [reaction-level ranks](reaction_level_results.csv)
- [May–Sershen rows](may_sershen_results.csv), [May–Sershen positive metrics](may_sershen_metrics.csv), [error analysis](error_analysis.md), [method recommendation](method_recommendation.md)
- [Runtime and restoration](runtime_memory_report.md), [provenance](provenance.json)
- Figures as editable SVG and PNG for [training objective](figures/training_curves.svg), [checkpoint performance](figures/checkpoint_performance.svg), [retrieval metrics](figures/retrieval_metrics.svg) and [paired changes](figures/paired_recoveries_losses.svg)

Checkpoint and ranking binaries remain local under the experiment's
ignored `_checkpoints/`, `_embeddings/` and `_rankings/` directories.
Restore from the paths and SHA-256 values in the manifests, or rerun
the frozen protocol against the verified local assets. The current
experiment changes neither production retrieval nor its defaults.
