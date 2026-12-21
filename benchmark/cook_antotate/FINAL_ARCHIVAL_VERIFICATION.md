# Cook–Antotate archival verification and cleanup hold

The private archive passed checksum verification and all archived payload files were restored in an isolated checkout. The new portable verifier reproduces the frozen results and manuscript claims without requiring the original checkout or branch name. Historical entry points retain their original safeguards. Six ignored directories are still inaccessible, so cleanup and the archival tag remain on hold. [Portable restoration](ARCHIVAL_RESTORE.md) · [Ignored-directory inventory](IGNORED_DIRECTORY_INVENTORY.md)

## Canonical publication

The restoration target was manuscript commit `86dea0cc97724a62ba984142100faa16e2ca6852` on `benchmark/cook-antotate-case-study`. A fresh Git remote query and the GitHub API identified that commit and its root tree `4a47488e2b248258de4c3bf94daeaf87fc884782`. All 282 blobs under the case-study directory matched by path, mode, object ID and size. All 26 checkpoint commits listed in the original archive inventory were ancestors. This covers the scripts, tests, published aggregates and figures, reference methodology, historical and corrected baseline records, reproducibility manifests and manuscript. The proposed tag `cook-antotate-case-study-v1` was absent locally and on GitHub. It has not been created. [Canonical branch](https://github.com/janisshin/AAAIM/tree/benchmark/cook-antotate-case-study) · [Manuscript verification receipt](manuscript/publication_verification.json) · [Starting inventory](artifact_inventory.json)

## Private archive and backup

- The primary archive verified **1,311 payload files and 375,969,826 bytes**, with no missing, additional or mismatched payload files. Recomputing all 11 scientific seals confirmed the historical retrieval–selection–baseline lineage. The payload includes original model inputs, frozen species and reaction stages, raw responses and validation records, references, evaluations, integrated analyses, approvals and execution manifests. [Archive manifest](ARCHIVE_MANIFEST.md)
- The archive manifest SHA-256 remains `f454b21d7a7cd1ef0ceddc5c10284e4dabc43c8858802042baa0517ec65191cd`. A separate checksum-verified private supplement holds the four manuscript calculation and review files created after the original archive, totaling 423,592 bytes. Its manifest SHA-256 is `f8be0a1a2659f68c261024c645d64e67d5f74edcbc164299ebd1aa3a5fdf62e6`. The original manifest and archived payload were untouched.
- The owner explicitly waived the second backup. One local archival copy remains, including the manuscript support supplement. Disk or site loss could destroy that copy. The temporary restoration checkout is an expendable test copy.
- The failed initial reaction retrieval did not retain complete candidate arrays. Its surviving records were archived. The recovered retrieval freeze remains the basis of the historical experiment. No newly missing essential artifact was found. [Retrieval recovery report](staged/reaction_retrieval_recovery_report.md)

## Portable verification

`verify_archival.py` checks the original payload and supplement, the restored files when requested, and all published evaluation aggregates and manuscript claims. It checks the frozen REG-001 equivalence records against the original retrieval and selection artifacts and the reaction structure against the S001-derived SBML. It uses the pinned catalog and compound mapping. The portable procedure verifies saved results without re-running the historical tokenization, raw request preparation, retrieval or inference. [Verifier](verify_archival.py) · [Restore and verification commands](ARCHIVAL_RESTORE.md)

## Historical restoration results

The detached checkout used the existing AAAIM Python environment and restored archived inputs into its own case and primary-layout directories. All 1,311 files matched their archived SHA-256 values in the restored layout. Eight were already identical at checkout and 1,303 were copied. The first attempt hit the Windows path-length limit. A shorter temporary path allowed checkout and restoration. Git converted two tracked verification JSON files to CRLF in the temporary checkout. Both were restored from their verified LF Git blobs before checking the manuscript digests.

| Area | Result using restored files | Historical entry point |
|---|---|---|
| Species | Sealed species data and manuscript recount matched. Coverage was 54/101. Published-identifier agreement was 18/27 for unique mappings and 30/41 for any mapping. | `prompt13_verify.py` attempted to read an original absolute model path from the historical inventory. |
| Reaction reference | Rechecked compound and catalog decisions and aggregate counts. All 49 strict, eight unresolved and 37 structural classifications matched. | `prompt14b2_reference.py --verify` rejected the historical protected-files inventory in the relocated layout. |
| Corrected baseline | Verified the 94-row artifact, historical parent seals, and 57 reused selections plus 37 deterministic exclusions. | `prompt14b3_baseline.py --verify` required the named canonical branch, so its full reuse-equivalence procedure did not run in the detached checkout. |
| Reaction evaluation | Reproduced the frozen rows, metrics and paired results. RRF top ten retrieved 49/49 strict references. Rank one matched 46/49 and Qwen matched 48/49, with three gains, one loss and exact McNemar p = 0.625. | `prompt14c_evaluate.py --verify` stopped at its branch and worktree checks. The read-only metric and lineage functions ran separately. |
| Integrated analysis | Reproduced the published aggregate, joined records and archived summaries from the frozen inputs. | `prompt15_analysis.py --verify` stopped at its branch and ancestry checks. The read-only analytical functions ran separately. |
| Manuscript | Rechecked 191 claims at 291 locations, all 24 figure files, and the case package digests. The archived calculation blocks ran without the historical builder checkout guards or the output-writing phase. | The publication builder is pinned to the historical pre-package branch tip. |

Primary baseline byte SHA-256 `0d52a6baa71aeebb1806faf495d19a165de6f92941ba6ae644f860c9ed94e364`. The three principal canonical seals are species evaluation `131bea3dbaa521a27e327b041c113e409593d6cf1389c24ba6ba573a49822473`, corrected baseline `12d2cf79717e7dbe987b3d14490ab203885090cbe397fd48a1c0193b30011a8c`, and reaction evaluation `408931bfd36bca0a9d310f252e3a1f84f1ee8d54020698788bb5c170ef59a4c8`. [Scientific lineage and dependencies](reproducibility_manifest.json)

This establishes frozen-file recovery and reproduction of the listed evaluation outputs. It leaves full portability of the historical verifier commands open. Fresh execution would additionally require the pinned Qwen weight shards, compatible Windows Python and native libraries including libSBML and LLGuidance, the PyTorch/CUDA and GPU configuration, and the pinned encoder and database snapshots. The archive includes the tokenizer, isolated decoder files, encoder and selected database resources. No model weights were loaded and no inference or retrieval ran. [Runtime and resource requirements](reproducibility_manifest.json)

## Worktree disposition

At the preceding checkpoint, all five pre-existing untracked files were checksum-matched to the private archive. Four later files were preserved in the private manuscript supplement. The new read-only inventory resolved 28 directories, including both LLGuidance directories, but six Windows error 5 failures remain. The accessible files needed for verification are preserved. The contents of the six denied paths could not be certified. Both checkouts remain in place. [Ignored-directory inventory](IGNORED_DIRECTORY_INVENTORY.md)

Authors still need to review the biological examples, figure and table numbering, citations and redistribution permissions for source-model and database materials. Possible training overlap remains unresolved. [Publication verification](manuscript/publication_verification.json)

The ignored-directory inventory must be resolved before the final preflight passes. Once the tag and worktree removals are separately approved, the proposed commands from the primary checkout are:

```powershell
git worktree remove benchmark/integration_worktrees/cook_antotate
git worktree remove (Join-Path $env:TEMP 'cook16c/benchmark/wt/r')
```

If Git refuses, stop and inventory the reported files. No removal was attempted.
