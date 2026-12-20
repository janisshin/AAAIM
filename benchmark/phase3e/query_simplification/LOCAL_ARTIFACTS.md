# Phase 3E.1 local artifacts

The original rankings and manifests that contain machine-specific paths are retained in the local Phase 3D archive under phase3e/ablation. The published provenance.json records the original SHA-256 for each file.

From the isolated worktree, copy rankings.npz, resource_manifest.json and q2_comparator_verification.json from that archive folder to benchmark/phase3e/query_simplification/ablation. Check the copied bytes with Get-FileHash -Algorithm SHA256 and compare the digests to provenance.json before running any score or test. For an installation at a different path, use the resource hashes and archive index to locate the equivalent input files. Preserve the archived manifests as evidence of the original run.

The frozen rank arrays use zero-based indices into the ids array. The alias_names and alias_targets arrays resolve identical rankings to shared arrays. The accompanying ranking index establishes row identity.
