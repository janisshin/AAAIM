# Cook–Antotate evaluation case study

Experimental execution and evaluation are complete. The manuscript package is ready for author review and uses the existing frozen results. [Final report](manuscript/FINAL_CASE_STUDY_REPORT.md) · [Manuscript draft](manuscript/MANUSCRIPT_CASE_STUDY_DRAFT.md) · [Supplementary methods](manuscript/SUPPLEMENTARY_METHODS.md) · [Figure and table index](manuscript/FIGURE_AND_TABLE_INDEX.md) · [Quantitative claims ledger](manuscript/QUANTITATIVE_CLAIMS_LEDGER.csv) · [Publication verification](manuscript/publication_verification.json)

The portable verifier reproduces the published analyses from the checksum-verified private archive or a relocated checkout. The owner waived the second backup. Six unreadable ignored directories still block cleanup. [Portable restoration](ARCHIVAL_RESTORE.md) · [Archival verification](FINAL_ARCHIVAL_VERIFICATION.md) · [Ignored-directory inventory](IGNORED_DIRECTORY_INVENTORY.md) · [Archive manifest](ARCHIVE_MANIFEST.md) · [Artifact inventory](artifact_inventory.json) · [Reproducibility manifest](reproducibility_manifest.json) · [Cleanup plan](repository_cleanup_plan.md) · [Roadmap](roadmap.md)

## Results and implementation

- **Primary reaction baseline.** `cook-antotate-phase3d-reg001-reuse-v1` retains 94 audit rows with 37 deterministic exclusions and 57 verified reused predictions. Prompt 11-R and Prompt 12B are the sealed all-94 historical retrieval and selection. An additional local REG-001 rerun is preserved privately as a separate historical artifact. [Corrected baseline](staged/corrected_reaction_baseline_report.md) · [Historical retrieval](staged/reaction_retrieval_recovery_report.md) · [Historical selection](staged/reaction_selection_report.md)
- **Species evaluation.** Prompt 13 reports published-identifier cross-reference agreement and coverage. [Species results](staged/species_evaluation_report.md) · [Species figures](staged/prompt13_figures/)
- **Reaction reference and quantitative evaluation.** Prompt 14B.2 established 49 strict reaction references, with eight unresolved transformations. Prompt 14C compares RRF rank one with frozen grounded Qwen on the strict set and evaluates structural exclusions separately. [Reference method](staged/reaction_reference_construction_report.md) · [Reaction results](staged/reaction_evaluation_report.md) · [Reaction figures](staged/reaction_evaluation_figures/)
- **Integrated error analysis.** Prompt 15 joins the frozen species and reaction records and reports paired changes, evidence availability and equation-group sensitivity. [Analysis](staged/integrated_error_analysis_report.md) · [Supplementary figures](staged/integrated_error_analysis_figures/)
- **Code and protocol.** Case-stage implementations, software regressions, checkpoint configuration, approvals documentation and result generators live under [staged](staged/). Original source setup and inventory are described in the [setup report](setup_report.md), [Phase 1 report](metadata_audit/phase1_report.md), and [historical roadmaps](roadmap_phase0.md).

The dedicated worktree is `benchmark/integration_worktrees/cook_antotate`, on `benchmark/cook-antotate-case-study`. The original model files live under `benchmark/case_studies/cook_antotate` in the primary checkout. S001 supplied prediction context, S004 supplied the primary evaluation annotations, and S005 was secondary reference evidence. The derived unannotated S001 SBML is a private staged input. Raw outputs, detailed references, row-level records, and resource copies are preserved in the sibling archive.

## Verify existing results

Use the primary checkout's existing `aaaim` Python environment. From the dedicated worktree, these commands check the existing files and reproduce aggregate metrics without running models:

```powershell
$casePython = '../../../aaaim/Scripts/python.exe'
& $casePython benchmark/cook_antotate/archive_cook_antotate.py '<private-archive-root>' --verify
& $casePython benchmark/cook_antotate/staged/prompt14b2_reference.py --verify
& $casePython benchmark/cook_antotate/staged/prompt14c_evaluate.py --verify
& $casePython benchmark/cook_antotate/staged/prompt15_analysis.py --verify
```

The archive verifier runs directly against the private copy. The three case-study verifiers expect the documented original input layout. For restoration, use the manifest's `restore_relative_path` without overwriting an existing working tree. Keep publication approvals, artifacts, and credentials separate. Fresh environment or model execution is outside archival verification.
