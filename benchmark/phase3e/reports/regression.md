# Phase 3E.4 offline checks

The `aaaim` interpreter ran these suites on the isolated implementation
worktree with the verified release encoder supplied by
`AAAIM_TEST_ENCODER_DIR`.

| Suite | Coverage |
| --- | --- |
| `tests/test_public_rrf_grounded.py` | Public grounded workflow, exact selection and abstention contract, fixture encoder, retrieval failures, REG-001, final evidence and digest behavior, result and SBML writes |
| `tests/test_phase3_retrieval.py` | Catalog ranking and deterministic retrieval fixtures |
| `tests/test_annotate_target.py` | Public routing and annotation compatibility |
| `tests/test_validation.py` | Public validation and supported options |

Result: **156 passed, 1 skipped** in 21.70 seconds. The skip is the optional
matrix rebuild smoke test. The warning is AnyIO's pytest alias deprecation.
No production provider or local generation was invoked.

Run the two offline replay and plan builders from the primary checkout with
its existing interpreter. They consume only validation and May data and use
the existing registered worktrees, local encoder and frozen research cache.

```powershell
$implementation = 'benchmark/integration_worktrees/phase3e_final'
$research = 'benchmark/integration_worktrees/phase3e'
$reports = "$implementation/docs/phase3e_final"
& .\aaaim\Scripts\python.exe -B "$implementation/scripts/verify_phase3e_integration.py" . $research $reports
& .\aaaim\Scripts\python.exe -B "$implementation/scripts/prepare_phase3e_may_local.py" . $reports
```

For the regression tests, use the same interpreter from the implementation
worktree and set the encoder directory to the extracted Phase 3B release
snapshot. The historical Qwen preflight also checks that the existing isolated
LLGuidance dependency is readable. Offline verification compares hashes before
loading any trusted retrieval assets.
