"""Verify final artifacts and run the relevant post-inference regression suite."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from execute_local import OUT, PINS, preflight
from prepare import jsonl, read, require, retrieval, save
from render_results import render


def run(primary):
    manifest_path = OUT / "artifact_checksums.json"
    while not manifest_path.is_file():
        time.sleep(30)
    plans, _, _ = preflight(primary)
    manifest = read(manifest_path)
    for name, sha in manifest.items():
        require(OUT / name, sha)
    seal = read(OUT / "inference_freeze.json")
    raw_path = OUT / "raw_inference_records.jsonl.gz"
    require(raw_path, seal["raw_sha256"])
    rows = list(jsonl(raw_path))
    if len(rows) != 220 or len({r["execution_id"] for r in rows}) != 220 or any(r["smoke_only"] for r in rows):
        raise ValueError("Unexpected local primary records")
    for key, planned in plans.items():
        observed = [r for r in rows if r["model_key"] == key]
        if [r["execution_id"] for r in planned] != [r["execution_id"] for r in observed]:
            raise ValueError("Primary execution order was not preserved")
    selector = OUT.parents[1]
    worktree = OUT.parents[4]
    suite = [OUT / "test_execution_reg001.py", selector / "ssx_preflight/test_ssx_preflight.py",
             selector / "test_selector.py", selector / "local/test_local.py",
             worktree / "tests/test_public_rrf_grounded.py", worktree / "tests/test_phase3_retrieval.py"]
    test_dir = selector / "_execution/pytest_after_local_reg001"
    proc = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                           "--basetemp", str(test_dir), "-rs", *map(str, suite)], cwd=primary,
                          text=True, capture_output=True, encoding="utf-8", errors="replace")
    (OUT / "post_inference_tests.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8", newline="\n")
    for name, sha in manifest.items():
        if name != "post_inference_tests.txt":
            require(OUT / name, sha)
    save(OUT / "artifact_verification.json", {"initial_artifact_checksums_verified": len(manifest),
         "primary_terminal_count": 220, "operational_failures": sum(r["status"] == "operational_failure" for r in rows),
         "interrupted": sum(r["status"] == "interrupted" for r in rows), "smoke_included": False,
         "paid_calls": 0, "plan_sha256_by_model": PINS, "pytest_exit_code": proc.returncode})
    render()
    for name, sha in read(manifest_path).items():
        require(OUT / name, sha)
    print(proc.stdout[-2600:], flush=True)
    proc.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    args = parser.parse_args()
    run(args.primary.resolve())

