# Phase 3E.2 matched identifier-free fine-tuning

| Arm | Dense R@10 | Fused R@10 | Fused cluster macro | May fused R@1 | May fused R@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| T0 | 911/969 | 950/969 | 84.54% | 14/15 | 15/15 |
| T1 | 916/969 | 949/969 | 84.43% | 15/15 | 15/15 |
| T2 | 914/969 | 951/969 | 86.39% | 11/15 | 15/15 |
| T3 | 921/969 | 950/969 | 88.34% | 15/15 | 15/15 |

T0 is production Phase 3B with original Q2. T1 is the same encoder with identifier-free Q2. T2 is the archived
Q2 epoch-2 comparator. T3 uses identifier-free Q2 for training and inference and selected epoch 1.
All used Phase 3E.1's verified identifier-free P1 lexical orders. The no-EC sensitivity used P0 with mapped KEGG
compounds. Native May EC was reaction-local admissible evidence whose causal or biochemical provenance can be uncertain.
The sensitivity omits it. Validation has been used repeatedly for method development and checkpoint selection.
The ten validation reactions without a catalog-accepted reference remain in the denominator.
May was evaluated after T3 checkpoint selection. Retrieval is upstream of annotation selection.

## Reproduction and restoration

Run these commands from the original AAAIM checkout, replacing SCRIPT_DIR with the fine_tuning directory in the
isolated worktree. Use the existing archive and follow the companion Phase 3E.1 local artifact instructions.

    & .\aaaim\Scripts\python.exe SCRIPT_DIR/train_identifier_free.py . ../AAAIM-phase3d-archive --verify-only
    & .\aaaim\Scripts\python.exe SCRIPT_DIR/train_identifier_free.py . ../AAAIM-phase3d-archive
    & .\aaaim\Scripts\python.exe SCRIPT_DIR/rank_checkpoints.py . ../AAAIM-phase3d-archive validation
    & .\aaaim\Scripts\python.exe SCRIPT_DIR/score_checkpoints.py . select
    & .\aaaim\Scripts\python.exe SCRIPT_DIR/rank_checkpoints.py . ../AAAIM-phase3d-archive may
    & .\aaaim\Scripts\python.exe SCRIPT_DIR/score_checkpoints.py . report

The ignored _artifacts directory holds checkpoints, matrices, raw frozen queries and rankings. To restore a
copy, preserve these relative paths and verify using Get-FileHash -Algorithm SHA256 and checkpoint_manifest.json,
ranking_freeze_validation.json and ranking_freeze_may.json. Matrix manifests bind the matching checkpoint,
tokenizer, catalog, normalization and inference settings. An RRF archive prefix stores 200 indices. Append its
catalog-ordered complement to recover the full order for MRR. Component arrays preserve the complete orders.

Bootstrap intervals used 10,000 paired cluster draws with seed 37. Micro resampling weights reactions, model macro
weights model means, and cluster macro weights cluster means equally. The archived comparator was scored from
verified CUDA float32 rankings. T0 and T1 reuse verified production CPU rankings. New T3 evaluation used CUDA
float32 with TF32 off, as recorded in Phase 3D.7c. Cross-backend comparisons can differ near numerical ties.

Figures are sourced by loss_curve_source.csv, checkpoint_metrics.csv, validation_metrics.csv,
paired_comparisons.csv and tokenization_diagnostics.csv.
