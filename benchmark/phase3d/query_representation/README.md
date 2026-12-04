# Phase 3D.7b dense query representation

Branch `benchmark/phase3d/query_representation` starts at the verified Phase
3D.6 implementation `bdbcacef1eedc3c4ab58169921b2f362a3d2d503`. The experiment
reads the Phase 3D.7a EC worktree at
`88cb4a0a674a4a02ad72d810fe53ff5e81dc5fbf` and the case-study roadmap at
`01d7c8c16f55521f2252ade3c111ec6d91289219`. It uses the verified validation
and case-study artifacts and local encoder cache from the primary checkout.
All experiment files are confined to this directory.

### Findings

| Dense query | Validation queries truncated | Canonical entries fully retained | Dense Top 10 | Fused Top 10, P1 | Fused Top 10, P0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q0 · Original | 418/969 | No canonical additions | 893/969 | 945/969 | 930/969 |
| Q1 · Appended | 447/969 | 261/376 | 907/969 | 950/969 | 940/969 |
| Q2 · Integrated | 421/969 | 361/376 | 911/969 | 950/969 | 936/969 |
| Q3 · Token-budgeted | 386/969 | 362/376 | 911/969 | 950/969 | 936/969 |

Use Q2 for the Phase 3D.7c experiment and retain Q1 as the fallback
comparator. Q2 retains substantially more canonical names and maintains
P1 fused Top-10 recall with the existing encoder. Q3 adds one fully
visible canonical entry while retaining fewer original fields. [Recommendation](method_recommendation.md)

### Reproduce and review

- [Frozen rules](representation_specification.md), [configuration](config.json) and [provenance](provenance.json)
- [Per-query truncation audit](truncation_audit.csv), [retention summaries](information_retention_summary.csv) and [actual effective encoder inputs](encoder_inputs.jsonl.gz)
- [Full representation texts](queries.jsonl.gz), [dense ranks](dense_rankings.npz) and [ranking index](ranking_index.jsonl.gz). The index gives the Phase 3D.7a BM25 array position and the current dense array position. Rebuild RRF over the two frozen Top-100 lists. Full order stores integer positions into the ordered frozen catalog.
- [Metrics](metrics.csv), [paired comparisons](paired_comparisons.csv), [per-reaction results](reaction_level_results.csv), [error analysis](error_analysis.md) and [May no-match candidates](may_no_match_candidates.csv)
- [Tokenizer and runtime report](runtime_report.md), [Phase 3D.7c proposal](fine_tuning_protocol.md) and [training split and checkpoint audit](training_split_audit/README.md)
- PNG and editable SVG figures for [token lengths](figures/token_lengths.svg), [truncation](figures/truncation_frequency.svg), [canonical retention](figures/canonical_retention.svg), [Recall@10](figures/recall_at_10.svg) and [paired gains and losses](figures/recoveries_and_losses.svg)

From the reviewed repository root, using the AAAIM environment:

```powershell
$exp = 'benchmark/integration_worktrees/phase3d_query_representation/benchmark/phase3d/query_representation'
$ec = 'benchmark/integration_worktrees/phase3d_enrichment'
& .\aaaim\Scripts\python.exe "$exp/run.py" prepare . $ec
& .\aaaim\Scripts\python.exe "$exp/run.py" rank . $ec
& .\aaaim\Scripts\python.exe "$exp/evaluate.py" . $ec
& .\aaaim\Scripts\python.exe "$exp/development_split.py"
$env:AAAIM_TEST_ENCODER_DIR = (Resolve-Path 'benchmark/case_studies/may_sershen_retrieval_ablation/_cache/encoder').Path
& .\aaaim\Scripts\python.exe -m pytest "$exp/test_representation.py" -q
& .\aaaim\Scripts\python.exe "$exp/figures.py" --plot-libs benchmark/case_studies/may_sershen_retrieval_ablation/_plot_libs
```

The encoder fixture requires the local installed archive used in Phase
3D.6. Matplotlib may also be provided by AAAIM's existing environment.
Preparation and ranking are label-free. Evaluation verifies the freeze
before joining only permitted references. The 3,497 training reactions
are used for diagnostics and the proposed internal split, with no
training retrieval claims. No held-out payloads, paid inference,
fine-tuning, or new databases were used.

Added source files are `representation.py`, `run.py`, `evaluate.py`,
`development_split.py`, `test_representation.py`, and `figures.py`.
The rest of the files in this directory are experiment documentation,
reproducibility records, measured outputs, figures, and line-ending rules
for byte-verified artifacts.
