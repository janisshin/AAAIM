# Reproducibility

From the repository root on the results branch, run:

```powershell
& .\aaaim\Scripts\python.exe -B benchmark/case_studies/may_sershen_final_local/verify_publication.py
```

This offline check uses the standard library, saved package files, and
historical Git blobs from the prior publication commit
`ddcdf510e2a15601f1cf681d1bd0a601bc556e15`. The checkout must retain that
ancestor. The verifier checks the two request manifests, unique starts,
hash-chained journals, response and validation reconciliation, saved ranks,
matched outcomes, figure data, and agreement between valid selections and
each prediction SBML. It does not load any model or recompute retrieval.

The revised run used production commit
`292bda7bc082fb38508e4588c9fe6fdf15cc518e`. The execution, evaluator, and
finalizer scripts are archived as executed, with repository-relative
worktree paths preserved in those source snapshots. They document the
original environment and are not prerequisites for the portable verifier.
Qwen uses the historical Cook runner pinned to
`14ee766635754740fe8fc7a555922848a138f8a3`. The retained
[MetaboLLM source provenance](provenance/metabolm_selection_v1) preserves
its exact historical backend, checkpoint journal and validator. The
[runtime manifest](may_local_runtime_resources.json) pins weights, the
adapter, templates and backend settings, and the
[retrieval manifest](resource_manifest.json) records the frozen retrieval
resources. Weights, GPU caches and workstation configuration are external.
