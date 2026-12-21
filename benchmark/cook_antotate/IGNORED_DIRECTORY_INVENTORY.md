# Cook–Antotate ignored-directory inventory

The recheck used read-only access outside the tool sandbox. Across the original warning list and the broader recheck, 28 directories were enumerable and six were still denied by Windows. The accessible paths held native runtime files, caches, or outputs under pytest test-case directories. The native artifacts and 60 previously retained test-development files matched the private manifest. The 2,169 accessible unarchived fixture files were in 104 pytest-generated test-case directory names, with no independent historical run directory among them. No new essential file was identified for a private supplement. The existing supplement continues to preserve the four post-archive manuscript support files.

## Enumerated paths

Paths beginning with `_` are relative to `benchmark/cook_antotate/staged/` in the dedicated worktree. The root `.pytest_cache` is relative to the dedicated worktree itself.

| Path | Contents and preservation |
|---|---|
| `.pytest_cache` | Five pytest cache and bookkeeping files, including node IDs and last-failed state. |
| `_local_deps/llguidance` | All 16 native and package files matched the archive. Seven additional Python bytecode files were cache files. |
| `_local_deps/llguidance-1.9.1.dist-info` | All seven distribution metadata files matched the archive. |
| `_local_deps/software-696c62f7` | One synthetic freeze checksum fixture. |
| `_prompt12a_private/regression-final` | 218 generated regression fixtures and outputs. |
| `_prompt12b_private/regression` | 277 generated regression fixtures and outputs. |
| `_prompt12b_private/tests-development-2` | All 60 files matched the archive. |
| `_prompt13_private/regression` | 279 generated regression fixtures and outputs. |
| `_prompt13_private/tests-development` | Two synthetic reference and proof fixtures. |
| `_prompt14a_private/test-final` | 281 generated regression fixtures and outputs. |
| `_prompt14a_private/test-temp` | 281 generated regression fixtures and outputs. |
| `_runs/prompt10a-tests` | One synthetic freeze checksum fixture. |
| `_runs/prompt10br3-checks/pytest-outside` | One synthetic freeze checksum fixture. |
| `_runs/prompt10c-testdata` | One synthetic freeze checksum fixture. |
| `_runs/prompt11-final-tests` | One synthetic SBML fixture. |
| `_runs/prompt11-recovery-tests` | One synthetic persistence checkpoint. |
| `_runs/prompt11-regression-temp` | 197 generated regression fixtures and outputs. |
| `_runs/prompt11-testdata` | One synthetic SBML fixture. |
| `_runs/prompt11r-final-regression-temp` | 204 generated regression fixtures and outputs. |
| `_runs/prompt11r-full-regression-temp` | 204 generated regression fixtures and outputs. |
| `_runs/prompt11r-regression-temp` | Nine synthetic checkpoints, proofs and SBML fixtures. |
| `_runs/prompt11r-verified-regression-temp` | 204 generated regression fixtures and outputs. |
| `_runs/prompt7-pytest-temp` | One synthetic freeze checksum fixture. |
| `_runs/prompt8-pytest-final` | One synthetic freeze checksum fixture. |
| `_runs/prompt8-pytest-temp` | One synthetic freeze checksum fixture. |
| `_runs/prompt9-tests` | One synthetic freeze checksum fixture. |
| `_runs/software-1d7cb172` | One synthetic freeze checksum fixture. |
| `_runs/software-prompt6-7f4c9826` | One synthetic freeze checksum fixture. |

The regression outputs include synthetic SBML, placeholder catalog and ZIP files, response and corruption fixtures, mock checkpoints, and generated CSV/JSON/XML. The test implementations, published regression reports, and sealed scientific records are preserved separately. [Staged tests and reports](staged/) · [Archive inventory](ARCHIVE_MANIFEST.md)

## Paths still denied by Windows

For each path, a read-only enumeration and ACL query returned Windows error 5, **Access is denied**. Names and historical test records indicate pytest scratch locations. The actual contents remain unreadable, so unique-file preservation for these paths remains unverified and blocks cleanup. No permissions or security settings changed.

| Exact path relative to the dedicated worktree | Apparent purpose |
|---|---|
| `benchmark/cook_antotate/staged/_prompt14b3_private/pytest-regression` | Corrected-baseline regression scratch. |
| `benchmark/cook_antotate/staged/_prompt14b3_private/pytest-upstream` | Upstream REG-001 regression scratch. |
| `benchmark/cook_antotate/staged/_prompt14c_private/pytest` | Reaction evaluation regression scratch. |
| `benchmark/cook_antotate/staged/_prompt15_private/pytest` | Integrated analysis regression scratch. |
| `benchmark/cook_antotate/staged/_runs/prompt10br3-checks/pytest-temp` | Environment-recovery regression scratch. |
| `benchmark/cook_antotate/staged/_test_tmp` | Historical general staged regression scratch. |
