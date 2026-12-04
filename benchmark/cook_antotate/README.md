# Cook–Antotate evaluation case study

**Staged preparation is complete:** [runner and execution gates](staged/README.md),
[preparation report](staged/preparation_report.md). The planned attempt population
is **all 101 S001 species**, using established AAAIM AUTO normalization and
classification before retrieval. The Phase 1 categories below are inventory,
not an allowlist.

**Current state:** the [formal S001 normalization report](staged/qwen_normalization_report.md)
records Prompt 6's exact NF4 profile and sealed result: all 101 rows retained,
51 normalized and 50 failed/unknown. The previous
interrupted attempt and INT8/NF4 comparison are historical
[hardware evidence](staged/qwen_execution_report.md), not part of this run.
The GPT-6 Luna plan remains suspended. Species retrieval and all later
execution require separate authorization.

Phases 0 and 1 are complete. No species or reaction retrieval or selection
has run. **No selection model is approved**, including free/local models.
The [roadmap](roadmap.md) preserves separate retrieval, candidate-freeze and
selection-approval checkpoints.

Correct input roles:

- `pcbi.1014227.s001.txt`: sole source of model-specific prediction information.
- `pcbi.1014227.s004.txt`: primary annotated evaluation reference only.
- `pcbi.1014227.s005.sbml`: secondary annotated evaluation reference only.

All originals remain untracked and unchanged in the primary checkout at
`benchmark/case_studies/cook_antotate/`. S005 was incorrectly called the
annotation input in Phase 0; the manifest and current protocol correct that
error. Derived S001 SBML is kept separately under ignored `prediction_inputs/`.
Its checksum and reproducible conversion command are in the inventory.

The model contains 101 species and 94 reactions. All three versions have
matching audited structure. S001 has no CV annotations; S004/S005 have 63
species reference links (KEGG compound/drug/glycan) and no reaction reference
links. Species eligibility, namespace/mapping limitations and unavailable
reaction performance denominators are explicit in the Phase 1 report.

- [Phase 1 report](metadata_audit/phase1_report.md)
- [Model inventory](metadata_audit/model_inventory.json) and [version comparison](metadata_audit/model_version_comparison.md)
- [Species inventory](metadata_audit/species_inventory.csv), [reaction inventory](metadata_audit/reaction_inventory.csv), [eligibility](metadata_audit/evaluation_eligibility.csv)
- [Reference annotations — evaluation only](metadata_audit/reference_annotations.csv)
- [Evaluation denominators](metadata_audit/evaluation_protocol.md), [leakage audit](metadata_audit/leakage_audit.md)
- [Retrieval/selection separation and handoff](metadata_audit/species_reaction_handoff.md)
- [Selection model inventory](metadata_audit/selection_model_inventory.md)
- [Manifest](manifest.json), [corrected Phase 0 report](setup_report.md), [original roadmap](roadmap_phase0.md)

Dedicated branch: `benchmark/cook-antotate-case-study`; base:
`eccd71efb1987700d98da22069df7c86125db63f`. The worktree is
`benchmark/integration_worktrees/cook_antotate` under the primary repository.
Artifacts use the requested `benchmark/cook_antotate/` path. Final Phase 3D
P1/Q2 retrieval is already integrated; annotation algorithms are unchanged.
The primary condition uses S001 context and actual automated selected species
identities, without May–Sershen's manual species corrections.

The authorized case-study staged runner now separates the existing lower-level
functions, candidate freezes and model approvals. The high-level API remains
unchanged. Invalid/fallback selections cannot enter accepted primary handoff;
valid deterministic bypasses require explicit configuration and retain their
origin labels. Unknown taxonomy never silently invokes human/mouse searches.
GPT defaults remain historical behavior, not approved Cook models. Plain Qwen's
species task quality remains unverified. Missing published reaction
references do not prevent subsequent reaction annotation; independent curation
is deferred. Direct species assets are local; CPU encoder fixture/ranking
parity with the current environment remains to be verified before Phase 3D.

All Python work must use the primary repository's existing
`aaaim/Scripts/python.exe`. Rebuild audit/conversion evidence from its root:

```powershell
& .\aaaim\Scripts\python.exe benchmark/integration_worktrees/cook_antotate/benchmark/cook_antotate/metadata_audit/inventory.py
```

This compiles/inventories S001, extracts reference data separately and refreshes
metadata only. The old `phase0_audit.py` is historical and refuses to overwrite
the corrected manifest. Missing runtime dependencies and reference limitations
must be resolved before relevant future phases. Original/derived models,
weights, credentials and unrelated experiments are excluded from publication.
