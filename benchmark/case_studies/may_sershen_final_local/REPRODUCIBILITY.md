# Reproducibility and verification

From the repository root at the published results commit, run the independent
package verifier with the existing AAAIM environment. This check uses only
the standard library and the files in this directory. It does not load
checkpoints, perform retrieval, call a provider or generate new responses.

```powershell
& .\aaaim\Scripts\python.exe -B benchmark/case_studies/may_sershen_final_local/verify_publication.py
```

The verifier compares the published hashes to the original package inventory,
recalculates recall from the saved rankings and evaluation-only references,
reconciles the aggregate and figure counts with the paired outcomes, verifies
the SQLite attempt-chain hashes, and checks which reaction IDs the SBML
exports added. Figure source datasets are in [figures](figures). The
[publication record](PUBLICATION.md) describes the documentation adaptations.

For the original execution, see [Methods](METHODS.md), the
[request manifest](may_local_manifest.json), the
[model runtime manifest](may_local_runtime_resources.json), the
[retrieval resource manifest](resource_manifest.json), and the
[execution manifest](execution_manifest.json). The latter binds the raw
inference seal and records the prediction-only written SBML checksums. Both
journals contain 22 terminal responses.

## Historical runner and bridge identities

- The original execution used the production worktree pinned to
  `2ca3097f2871e03b8c29a9c33b3c0fab522061b1`. The original
  [execution bridge](provenance/run_phase3e_may_local.py),
  [report builder](provenance/report_phase3e_may_local.py),
  [parity helper](provenance/verify_phase3e_integration.py), and
  [bridge tests](provenance/test_phase3e_may_bridge.py) are preserved from the
  original package. They document the original worktree paths, baselines, and
  local resource prerequisites. The standalone verifier above avoids those
  workstation dependencies.
- Qwen used the Cook constrained JSON session and positional grammar. Its
  historical completion commit is
  [`14ee766635754740fe8fc7a555922848a138f8a3`](https://github.com/janisshin/AAAIM/tree/14ee766635754740fe8fc7a555922848a138f8a3/benchmark/cook_antotate/staged).
  The runtime manifest pins the source hashes, plain Qwen checkpoint and
  isolated LLGuidance wheel.
- MetaboLLM used frozen validation configuration
  `3606e4e517e6c18e4ba19c97b7e5127efa6c8595ccb71e12d64aaae3524a2197`
  at historical execution base `cbc3675843600d33ad7d28568078cb4d06bae848`.
  The [historical sources](provenance/metabolm_selection_v1) include the exact
  backend, checkpoint journal, and MCQA validator with measured source
  digests. Its portable inventory lists resource paths relative to an external
  Hugging Face cache. The archived backend expected that inventory with paths
  resolved in the execution environment. Model weights and GPU or tokenizer
  caches are not redistributed.

Historical outputs, input hashes, and evidence stay frozen. Running a new
case study is outside this publication. The case-study result package can be
audited without accessing any other benchmark population.
