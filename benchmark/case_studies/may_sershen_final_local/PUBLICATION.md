# Publication record

The results branch `results/may-sershen-case-study` starts from verified fork
main at `540c8399b14214897c34743a4be4fb60b3a6220c`. It archives the completed
results and reconciles the roadmap. It does not import the unmerged production
implementation, unrelated research, or outstanding worktree changes.

The case study executed the finalized production implementation
`2ca3097f2871e03b8c29a9c33b3c0fab522061b1` on
`feature/phase3e-final-integration`. Its synchronized base is merge
`b8291e0b2734fbd9ad07460fc32a5d1f17f3a179`, with upstream main
`ba906649e201096bbad6a9b5ab0d7b581af847ec` and merged REG-001
`276414364aa6e30ed923e4eed3fd3822f592f8fe`. The Phase 3E.3 research records
remain on their separate branch at `7e44b74500e2908ce8531038b6fd73c92ba7463a`.

The pre-publication check compared all 48 original package files with their
recorded SHA-256 hashes. The [original checksum list](provenance/original_package_checksums.json)
is retained. The publication form updates the README, reproducibility
instructions, and roadmap, and removes one machine-specific path prefix from a
historical example. Scientific tables, evidence, model outputs, figures,
reference labels, and SBML files remain byte-identical. The separate
[publication manifest](publication_manifest.json) identifies these adapted
paths and binds the [published checksums](artifact_checksums.json).

The [offline verifier](verify_publication.py) independently reconciles all
22 paired reactions from the raw validation records, confirms the hash-chained
journals each contain 22 starts, 22 captures and 22 completions, recalculates
retrieval recall from saved ranks, and checks figure data against the results.
It also checks that prediction SBML additions exactly match the valid selections.
The rendered retrieval figure shows BM25 counts 11, 12 and 15, dense counts 9,
13 and 15, and fused counts 15, 15 and 15. In the outcome figure, the positive
panel shows 14 correct and one incorrect for Qwen and 15 correct for MetaboLLM.
The no-match panel shows seven incorrect for Qwen and two appropriate abstentions
plus five incorrect for MetaboLLM. No inference or retrieval rerun is needed.

The archive includes the original and assessment SBML, reviewed species input,
evaluation-only reference projection, per-model and paired results, aggregate
metrics, native retrieval evidence and ordering, raw and validated outputs,
durable journals, checksummed model-specific requests, prediction-only SBML
exports, figure PDFs, PNGs and sources, biological and historical interpretation,
and reproducibility guidance. Model weights, GPU caches, and private host
configuration are outside the archive.
