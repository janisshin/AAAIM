"""Read-only Phase 0 evidence collection; no pipeline imports, inference or network.

Run with the original repository's aaaim/Scripts/python.exe. Writes only JSON
evidence in this case-study directory. Never reads benchmark answer tables.
"""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
ROOT = WORKTREE.parents[2]


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(path):
    return {"path": str(path), "exists": path.is_file(),
            **({"bytes": path.stat().st_size, "sha256": digest(path)} if path.is_file() else {})}


def main():
    existing = HERE / "manifest.json"
    if existing.exists() and json.loads(existing.read_text()).get("phase", 0) >= 1:
        raise SystemExit("Phase 0 evidence is historical. Use metadata_audit/inventory.py; do not overwrite corrected input roles.")
    if Path(sys.executable).resolve() != (ROOT / "aaaim/Scripts/python.exe").resolve():
        raise SystemExit("Use the original repository aaaim interpreter")
    original = ROOT / "benchmark/case_studies/cook_antotate"
    model = original / "pcbi.1014227.s005.sbml"
    packages = ["python-libsbml", "pandas", "numpy", "rapidfuzz", "python-dotenv",
                "rdflib", "antimony", "openai", "requests", "compress-pickle",
                "chromadb", "sentence-transformers", "transformers", "torch",
                "pydantic", "pytest", "tokenizers", "huggingface-hub", "safetensors"]
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    from dotenv import dotenv_values
    keys = ["OPENAI_API_KEY", "OPENAI_BASE_URL"]
    # Only presence booleans are retained. Values never enter output.
    dotenv = dotenv_values(ROOT / ".env", interpolate=False)
    assets = ["benchmark/dist/aaaim-phase3b-selected-epoch1-inference.zip",
              "data/kegg/kegg_reaction_features.lzma", "data/chebi/chebi2label.lzma",
              "data/kegg/chebi_to_kegg_map.lzma"]
    resource_manifest = json.loads((WORKTREE / "benchmark/phase3d/final_integration/resource_manifest.json").read_text())
    expected = [resource_manifest["identity"]["archive_sha256"],
                resource_manifest["identity"]["catalog_sha256"],
                resource_manifest["chemical_resources"]["chebi_labels"]["sha256"],
                resource_manifest["chemical_resources"]["chebi_to_kegg"]["sha256"]]
    asset_records = []
    for rel, wanted in zip(assets, expected):
        for location in [ROOT, WORKTREE]:
            item = record(location / rel)
            item.update(expected_sha256=wanted, verified=item.get("sha256") == wanted)
            asset_records.append(item)
    encoder = ROOT / "benchmark/case_studies/may_sershen_retrieval_ablation/_cache/encoder"
    manifest_path = encoder / "archive_manifest.json"
    encoder_manifest_verified = digest(manifest_path) == resource_manifest["identity"]["manifest_sha256"]
    encoder_entries = []
    if encoder_manifest_verified:
        for entry in json.loads(manifest_path.read_text())["files"]:
            item = record(encoder / entry["path"])
            item["verified"] = item.get("sha256") == entry["sha256"]
            encoder_entries.append(item)
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                       "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        gpu = "not detected"
    evidence = {
        "date_local": "2026-12-04", "timezone": "America/Los_Angeles",
        "python": sys.version, "executable": sys.executable, "versions": versions,
        "torch_importable": importlib.util.find_spec("torch") is not None,
        "api_environment_present": {k: bool(os.environ.get(k)) for k in keys},
        "primary_dotenv_nonempty": {k: bool(dotenv.get(k)) for k in keys},
        "worktree_dotenv_present": (WORKTREE / ".env").is_file(),
        "gpu": gpu, "assets": asset_records,
        "encoder_manifest_verified": encoder_manifest_verified, "encoder_files": encoder_entries,
        "pipeline_imported": False, "inference_runs": 0, "api_calls": 0,
        "limitations": ["Metadata presence is not a successful runtime import or inference check",
                        "API credential validity and model availability were not contacted",
                        "No model inventory or reference labels opened"]}
    (HERE / "readiness.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    setup = {
        "original_branch": git(ROOT, "branch", "--show-current"),
        "original_commit": git(ROOT, "rev-parse", "HEAD"),
        "original_status": git(ROOT, "status", "--porcelain=v1", "--untracked-files=normal").splitlines(),
        "branches": git(ROOT, "branch", "-avv").splitlines(),
        "worktrees": git(ROOT, "worktree", "list", "--porcelain").splitlines(),
        "tags": git(ROOT, "tag", "--list").splitlines(),
        "archive_commits": {tag: git(ROOT, "rev-parse", tag + "^{}") for tag in
                            ["archive/phase3d-may-sershen", "archive/phase3d-final-implementation",
                             "archive/phase3d-query-representation"]}}
    (HERE / "repository_setup.json").write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema": "cook-antotate-phase0-v1", "phase": 0, "date_local": "2026-12-04",
        "original_model": {**record(model), "filename": model.name,
                           "relative_path": model.relative_to(ROOT).as_posix(),
                           "tracked": bool(git(ROOT, "ls-files", "--", str(model))),
                           "source_commit": None,
                           "source_commit_note": "Untracked local input; observing checkout is not model source provenance",
                           "observed_at_commit": setup["original_commit"], "preserved_in_place": True},
        "local_source_files": [record(p) for p in sorted(original.iterdir()) if p.is_file()],
        "case_study_branch": git(WORKTREE, "branch", "--show-current"),
        "worktree": str(WORKTREE), "artifact_directory": str(HERE),
        "base_commit": git(WORKTREE, "rev-parse", "HEAD"),
        "base_ref_at_setup": "origin/main (local remote-tracking ref; no fetch)",
        "pipeline_archive": {"tag": "archive/phase3d-final-implementation",
                             "commit": setup["archive_commits"]["archive/phase3d-final-implementation"]},
        "pipeline_code_diff_archive_to_base": git(WORKTREE, "diff", "archive/phase3d-final-implementation", "HEAD", "--", "core", "utils"),
        "retrieval": json.loads((WORKTREE / "benchmark/phase3d/final_integration/selected_method.json").read_text()),
        "resource_identity": resource_manifest,
        "selection": {"entry_point": "core.reaction.grounded.annotate_grounded",
                      "public_entry_point": "core.annotate_model", "reaction_method": "rrf_grounded",
                      "model": "gpt-6.1-terra", "reasoning_effort": "low", "max_output_tokens": 2048,
                      "service_tier": "default", "store": False, "tools": [], "sdk_max_retries": 0,
                      "temperature": "not supplied", "model_live_availability_verified": False},
        "runtime_interpreter": str(ROOT / "aaaim/Scripts/python.exe"),
        "encoder_existing_path": str(encoder),
        "roadmap": {"source": str(original / "cook_antotate_roadmap.md"),
                    "sha256": digest(original / "cook_antotate_roadmap.md"), "copy": "roadmap.md"},
        "state": "Phase 0 only; no annotation, inference, dependency installation, commit or push",
        "readiness_evidence": "readiness.json", "repository_evidence": "repository_setup.json"}
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model_sha256": manifest["original_model"]["sha256"],
                      "assets_verified": sum(x["verified"] for x in asset_records),
                      "assets_checked": len(asset_records),
                      "encoder_files_verified": all(x["verified"] for x in encoder_entries),
                      "missing_packages": [k for k, v in versions.items() if v is None]}, indent=2))


if __name__ == "__main__":
    main()
