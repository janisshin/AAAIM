# Phase 3E.1 ChEBI identifier removal

This development ablation applies P1 and Q2 from Phase 3D.8 before optionally removing serialized ChEBI accessions.
A0 uses both originals, A1 removes accessions from P1, A2 removes them from Q2, and A3 removes them from both.

| Configuration | BM25 R@10 / 969 | Dense R@10 / 969 | RRF R@10 / 969 | RRF cluster-macro R@10 |
| --- | ---: | ---: | ---: | ---: |
| A0 | 944 | 911 | 950 | 84.54% |
| A1 | 944 | 911 | 950 | 84.54% |
| A2 | 944 | 916 | 949 | 84.43% |
| A3 | 944 | 916 | 949 | 84.43% |

The validation population includes ten reactions without an accepted catalog reference. This partition was used for prior
method development and checkpoint selection. May–Sershen is a reviewed development case study.

| Configuration | May RRF @1 | May RRF @5 | May RRF @10 |
| --- | ---: | ---: | ---: |
| A0 | 14/15 | 15/15 | 15/15 |
| A1 | 14/15 | 15/15 | 15/15 |
| A2 | 15/15 | 15/15 | 15/15 |
| A3 | 15/15 | 15/15 | 15/15 |

For the seven reviewed no-match reactions, the number of changed ordered RRF Top-10 lists was
A0 0/7, A1 0/7, A2 7/7, A3 7/7 versus A0. These rows describe candidate behavior.

Run both commands from the original checkout using its existing AAAIM environment. Replace WORKTREE_PATH with the
Phase 3E worktree path and ARCHIVE_PATH with the archive directory containing artifact_manifest.csv.

    & .\aaaim\Scripts\python.exe WORKTREE_PATH/benchmark/phase3e/query_simplification/ablation/run_ablation.py . ARCHIVE_PATH
    & .\aaaim\Scripts\python.exe WORKTREE_PATH/benchmark/phase3e/query_simplification/ablation/report_ablation.py . ARCHIVE_PATH

The ranking script reproduces A0 and freezes its artifacts before scoring the baseline gate. The reporting script verifies
the four-configuration freeze before joining labels. All accepted references count, with the first valid rank used for
reaction-level metrics. The reaction regressions record per-reference Top-10 transitions. Reference ranks and candidate
ordering are recoverable from the archives. In rankings.npz, alias_names and alias_targets resolve identical arrays
to shared storage. Full-depth RRF MRR includes the deterministic zero-score tail.

The figure sources are validation_metrics.csv, tokenization_diagnostics.csv, field_retention_summary.csv and
paired_comparisons.csv. Bootstrap intervals use paired draws of whole validation clusters and 10,000 resamples with seed 37.
