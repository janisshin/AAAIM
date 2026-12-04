# Cook--Antotate AAAIM case study --- roadmap

## Objective

Evaluate the established AAAIM pipeline on the local Cook--Antotate biological model, following the May--Sershen case-study workflow wherever applicable. Produce an annotated model, reproducible results, and an assessment of annotation quality. This is an evaluation-only study, not a pipeline optimization experiment.

## Approved scope

-   Reaction pipeline: final Phase 3D configuration only; no Phase 3C comparison.
-   Annotation: chemical species, single proteins, protein complexes, and reactions, wherever applicable.
-   Repository: dedicated branch `benchmark/cook-antotate-case-study` and dedicated worktree.
-   No fine-tuning, prompt optimization, retrieval changes, hyperparameter tuning, or changes to existing frozen benchmarks.
-   Preserve the original model and existing annotations. Do not expose reference answers to the pipeline when evaluating held-out annotations.
-   Proposed artifact directory: `benchmark/cook_antotate/`; reconcile with repository conventions during Phase 0.

## Execution roadmap

### Phase 0 --- Repository setup and protocol recovery

Locate the local model; inspect Git state, worktrees, archive tags, and the May--Sershen workflow. Verify the exact final Phase 3D implementation, configuration, dependencies, database snapshots, model weights and selection settings. Create an isolated branch and worktree from a verified compatible base. Preserve local inputs and record provenance, including commit and input checksum. Identify missing assets and unresolved decisions before running annotation.

Deliverables: branch/worktree, case-study README, roadmap, manifest and setup report.

### Phase 1 --- Model inventory and metadata audit

Inventory species, reactions, compartments, entity types, existing annotations and available metadata. Identify eligible entities, reference annotations, ambiguous cases and non-annotatable entities. Define evaluation subsets and prevent reference leakage. Do not assume missing annotations are negative labels.

Deliverables: inventory, eligibility/reference tables and evaluation protocol.

### Phase 2 --- Species annotation

Run established chemical species, single-protein and protein-complex pipelines where applicable. Preserve candidates, rankings, selections, abstentions (where supported), and run settings. Keep original annotations separate from predictions.

Deliverables: species annotation results and reference-based evaluation where possible.

### Phase 3 --- Reaction retrieval

Run only the verified final Phase 3D retrieval configuration. Follow the established species-to-reaction context workflow. Preserve candidate IDs, ranks, scores, query representations and run provenance. Freeze retrieval outputs before selection.

Deliverables: frozen candidate lists and retrieval metrics where references permit.

### Phase 4 --- Reaction selection

Run the established grounded selection pipeline on frozen retrieval outputs. Record selected identifiers, abstentions, invalid outputs and available request/response evidence, excluding secrets. Record model version and settings. Do not invent confidence scores or reasoning fields if the pipeline does not expose them.

Deliverables: reaction predictions and selection run manifest.

### Phase 5 --- Evaluation and error analysis

Use the approved AAAIM metric definitions and explicit denominators. Report Recall@1, @3, @5 and @10 (at least one accepted reference retrieved for multi-reference queries), precision, recall, coverage, abstention rate and end-to-end performance where applicable. Separate retrieval misses from selection failures conditional on a correct candidate being present. Distinguish legitimate no-match cases, unknown references, ambiguous reactions and invalid outputs. Use biological review where necessary; do not treat unverified predictions as confirmed errors or successes. Document potential training/development overlap before claiming independent generalization. No pipeline optimization.

Deliverables: metric tables, error analysis, reviewable predictions and limitations.

### Phase 6 --- Deliverables

Generate an annotated SBML copy using the established workflow, preserving original annotations and documenting additions or conflicts. Validate model integrity and annotation changes. Produce human-readable species/reaction tables and a concise case-study report.

Deliverables: annotated SBML, annotation tables, validation report and summary.

### Phase 7 --- Documentation and archival

Record commands, commits, configuration, input/output checksums, dependencies, costs where available and limitations. Follow existing artifact storage conventions; avoid committing secrets, restricted inputs or large generated files indiscriminately. Propose an archive tag `archive/cook-antotate-case-study` and obtain approval before remote publication.

Deliverables: reproducibility documentation and archive-ready case study.

## Execution gates

Execute one phase at a time. Report results and blockers before advancing. Phase 0 must establish the actual historical workflow and exact Phase 3D configuration; this roadmap does not assume those details have already been verified. If the model lacks adequate references, report coverage and reviewed biological validity rather than unsupported accuracy estimates. Do not silently substitute a different pipeline or alter the model to improve results.
