# Updated May–Sershen offline preflight

Verified implementation `8a93abc721f1a7c189af397a84f51a16f9268cc2` was compared with
the existing published case study at `ddcdf510e2a15601f1cf681d1bd0a601bc556e15`.
The source publication checksums, original SBML, assessment SBML, reviewed
species inputs and evaluation-only labels were verified. Labels were used
only to confirm eligibility counts and matching saved ranks.

| Cohort | Count |
| --- | ---: |
| Total in each SBML | 22 |
| Newly excluded for biomass | 1 |
| Eligible | 21 |
| Reference-positive eligible | 15 |
| Reviewed no-match eligible | 6 |

The only excluded reaction is v20, `47 ATP → Biomass`. The no-match cases
v14, v15, v17, v18, v21 and v22 remain eligible. All 15 positives retain their
saved rank-one matches. Fused Recall@1, @5, and @10 computed from the saved
orders are consequently 15/15. The rule does not remove either Degrade row.

All 21 retained structured query records, including BM25 and dense strings,
local chemistry provenance and selector TARGET, matched the archived native
output. Production evidence construction applied to the saved component
Top-100 ranks reproduced all 21 ordered Top-10 lists and all candidate fields.
It used the unchanged catalog and ranking configuration with no encoder
execution or recalculation of component scores.

| Offline request check | Qwen JSON | MetaboLLM MCQA |
| --- | ---: | ---: |
| Revised requests prepared | 21 | 21 |
| Retained requests with changed identity | 21 | 21 |
| Total prompt tokens | 83,162 | 83,351 |
| Minimum context headroom | 1,172 | 11,387 |

The pinned local checkpoint and adapter files, package identities,
tokenizers, and templates verified. Each Qwen positional grammar compiled
and passed the mocked selection, abstention and negative fixtures. The
MetaboLLM parser accepted the retained A–J options and K abstention using
synthetic responses. Both formats retain their previous generation settings.
The [machine-readable comparison](reg002_may_verification.json) records
per-request identity changes and the [offline manifest](reg002_may_local_manifest.json)
records their hashes. Model generation was never called. The revised
requests are local preflight artifacts without execution authorization.

To reproduce the preflight, run from the primary checkout using a fresh
output directory. The original case-study runner and its archived 44-request
journal remain pinned to the earlier implementation. Future execution must
bind the verified revised implementation and 21-request manifests to a new
run directory. The same model-specific backends and journal design apply.

```powershell
$impl = 'benchmark/integration_worktrees/phase3e_final'
$published = 'benchmark/integration_worktrees/may_sershen_results/benchmark/case_studies/may_sershen_final_local'
& .\aaaim\Scripts\python.exe -B "$impl/scripts/verify_reg002_may.py" . $published _rrf_grounded_work/reg002_may_preflight_recheck
```
