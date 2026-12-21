"""Copy and independently verify the allowlisted, private Cook–Antotate archive."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys


CASE = Path(__file__).resolve().parent
WORKTREE = CASE.parents[1]
PRIMARY = WORKTREE.parents[2]
START = "0567e46ccd9378037fff75e34b00717cd0ef7539"
UPSTREAM = "ba906649e201096bbad6a9b5ab0d7b581af847ec"
BASELINE = "0d52a6baa71aeebb1806faf495d19a165de6f92941ba6ae644f860c9ed94e364"
ARCHIVE_MANIFEST = "archive-manifest.json"
STAGED = CASE / "staged"
STAGE_COMMITS = {
    "phase0_1_input": "5453670", "prompt4_feasibility": "56d4399",
    "prompt5_8_normalization": "48eac56", "prompt7_normalization_audits": "f447e75",
    "prompt9_species_retrieval": "4ea582e", "prompt10a_species_ranking": "3521814",
    "prompt10b_identity": "83e54fe", "prompt10c_qualifiers": "63e15db",
    "prompt11_species_handoff": "f56bc67", "prompt11r_reaction_retrieval": "d2f2c2b",
    "prompt12a_selection_preparation": "33dd192", "prompt12b_historical_selection": "14ee766",
    "prompt13_species_evaluation": "855029a", "prompt14a_reviewer": "88dfb2b",
    "prompt14b2_reaction_reference": "cb264ec", "prompt14b3_corrected_baseline": "10aadd6",
    "prompt14c_reaction_evaluation": "7ccaa33", "prompt15_error_analysis": "0567e46",
    "separate_reg001_rerun": "276414364aa6e30ed923e4eed3fd3822f592f8fe",
    "runtime_and_catalog_resources": START,
}
RUN_GROUPS = {
    "prompt7-audit": "prompt7_normalization_audits", "prompt7-audit-final": "prompt7_normalization_audits",
    "prompt7-audit-published": "prompt7_normalization_audits", "prompt7-audit-verify": "prompt7_normalization_audits",
    "prompt9-species": "prompt9_species_retrieval", "prompt9-species-primary": "prompt9_species_retrieval",
    "prompt9-species-verified": "prompt9_species_retrieval", "prompt10a-species-ranking": "prompt10a_species_ranking",
    "prompt10a-reference-only": "prompt10a_species_ranking", "prompt10b-identity": "prompt10b_identity",
    "prompt10br3-checks": "prompt10b_identity", "prompt10c-qualifiers": "prompt10c_qualifiers",
    "prompt11-species-handoff": "prompt11_species_handoff", "prompt11-preflight": "prompt11r_reaction_retrieval",
    "prompt11-query-preflight": "prompt11r_reaction_retrieval", "prompt11-query-preflight-recovery-v1": "prompt11r_reaction_retrieval",
    "prompt11-reaction-retrieval": "prompt11r_reaction_retrieval",
    "prompt11-reaction-retrieval-recovery-v1": "prompt11r_reaction_retrieval",
    "reg001-ssx-filtered-v1": "separate_reg001_rerun",
}
PRIVATE_GROUPS = {
    "_prompt12a_private": "prompt12a_selection_preparation", "_prompt12b_private": "prompt12b_historical_selection",
    "_prompt13_private": "prompt13_species_evaluation", "_prompt14a_private": "prompt14a_reviewer",
    "_prompt14b2_private": "prompt14b2_reaction_reference", "_prompt14b3_private": "prompt14b3_corrected_baseline",
    "_prompt14c_private": "prompt14c_reaction_evaluation", "_prompt15_private": "prompt15_error_analysis",
}
SKIP_DIRS = {"__pycache__", "matplotlib-cache", ".pytest_cache", "pytest", "pytest-upstream", "pytest-regression",
             "test-final", "test-temp", "tests-development", "regression-final", "regression"}
DENIED_NAMES = {".env", ".env.local", ".git", "credentials", "credentials.json", "secrets.json", "token", "auth.json"}
TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".csv", ".md", ".log", ".xml", ".sbml", ".yaml", ".yml", ".py", ".patch", ".js", ".html"}
SECRET = re.compile(rb"sk-(?:proj-|svcacct-|admin-)?[A-Za-z0-9_-]{24,}|(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_]{22,}|"
                    rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|(?:AKIA|ASIA)[A-Z0-9]{16}")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_files(root):
    """Enumerate real directory entries and fail on unreadable included directories."""
    for entry in sorted(root.iterdir()):
        if entry.name in DENIED_NAMES or entry.name in SKIP_DIRS or entry.name.startswith(("pytest-", "test-")):
            continue
        if entry.is_dir():
            require(not entry.is_symlink() and not entry.is_junction(), f"Unexpected directory link: {entry}")
            yield from group_files(entry)
        elif entry.is_file() and entry.suffix != ".pyc" and entry.name != "figure-check.png":
            yield entry


def archive_inputs():
    result = {}

    def add(path, group, expected=None, short_destination=None):
        require(path.is_file(), f"Required archival input missing: {path}")
        if path.is_relative_to(WORKTREE):
            relative = Path("case-study-worktree") / path.relative_to(WORKTREE)
            allowed = WORKTREE
        else:
            relative = Path("primary-checkout") / path.relative_to(PRIMARY)
            allowed = PRIMARY
        require(path.resolve().is_relative_to(allowed), f"Publication archive source escaped its owner: {path}")
        destination = short_destination or relative.as_posix()
        require(destination not in result, f"Duplicate archival input: {destination}")
        if path.suffix.lower() in TEXT_SUFFIXES:
            require(not SECRET.search(path.read_bytes()), f"Potential credential in allowed input; archive stopped: {relative}")
        checksum = sha(path)
        require(expected is None or checksum == expected, f"Pin mismatch: {relative}")
        result[destination] = {"source": str(path), "restore_relative_path": relative.as_posix(),
                               "bytes": path.stat().st_size, "sha256": checksum,
                               "checkpoint": group, "associated_commit": STAGE_COMMITS[group]}

    def add_group(path, group):
        files = list(group_files(path))
        require(files, f"Archive group is missing or empty: {path}")
        for file in files:
            add(file, group)

    source = PRIMARY / "benchmark/case_studies/cook_antotate"
    inventory = read(CASE / "metadata_audit/model_inventory.json")
    for key, ext in (("S001", "txt"), ("S004", "txt"), ("S005", "sbml")):
        add(source / f"pcbi.1014227.{key.lower()}.{ext}", "phase0_1_input", inventory["source_files"][key]["sha256"])
    add(source / "cook_antotate_roadmap.md", "phase0_1_input")
    ref = read(STAGED / "reaction_reference_construction_results.json")
    add(source / "cook_antotate_preliminary_reaction_annotations.csv", "prompt14b2_reaction_reference", ref["preliminary_csv_sha256"])
    add(source / "cook_antotate_reaction_reference_annotations.csv", "prompt14b2_reaction_reference",
        "f186c6a491f703fde47fe4cf5c45e16baddb0c46f862af2d98a6e3a5028e5202")
    add(CASE / "prediction_inputs/S001_unannotated.sbml", "phase0_1_input",
        "9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff")
    add(CASE / "publication_receipt.json", "phase0_1_input")
    for name in ("audit_metadata.py", "chat_template.txt", "resources.json"):
        add(CASE / "local_qwen_feasibility" / name, "prompt4_feasibility")
    for name, group in RUN_GROUPS.items():
        add_group(STAGED / "_runs" / name, group)
    for path in sorted((STAGED / "_runs").iterdir()):
        if path.is_file() and path.name.startswith(("prompt5-", "prompt6-", "prompt8-")):
            add(path, "prompt5_8_normalization")
    for name, group in PRIVATE_GROUPS.items():
        add_group(STAGED / name, group)
    for path in group_files(STAGED / "_approvals"):
        name = path.name
        group = ("prompt11r_reaction_retrieval" if "reaction-retrieval" in name else
                 "prompt11_species_handoff" if "handoff" in name else
                 "prompt10c_qualifiers" if "qualifier" in name else
                 "prompt10b_identity" if "identity" in name else
                 "prompt10a_species_ranking" if "ranking" in name else
                 "prompt9_species_retrieval" if "retrieval" in name else "prompt5_8_normalization")
        add(path, group)
    add(STAGED / "reg001_rerun.py", "separate_reg001_rerun")
    add(STAGED / "prompt11r_evidence/regression_evidence.json", "prompt11r_reaction_retrieval")
    for name in ("llguidance", "llguidance-1.9.1.dist-info"):
        add_group(STAGED / "_local_deps" / name, "runtime_and_catalog_resources")
    for name in ("aaaim-phase3b-selected-epoch1-inference.zip",
                 "aaaim-phase3b-selected-epoch1-inference.registry.json",
                 "aaaim-phase3b-selected-epoch1-inference.restoration.json"):
        path = PRIMARY / "benchmark/dist" / name
        add(path, "runtime_and_catalog_resources", "3412a3fa546347d8209ab62ca7ef55fb490e148b5f90c25cf33616328a0d0f53"
            if path.suffix == ".zip" else None)
    retrieval = read(STAGED / "prompt11_retrieval_recovery_v1_config.json")
    add_group(PRIMARY / "benchmark/case_studies/may_sershen_retrieval_ablation/_cache/encoder", "runtime_and_catalog_resources")
    for filename, checksum in retrieval["resource_identity"]["encoder_files"].items():
        local = PRIMARY / "benchmark/case_studies/may_sershen_retrieval_ablation/_cache/encoder" / filename
        key = (Path("primary-checkout") / local.relative_to(PRIMARY)).as_posix()
        require(result[key]["sha256"] == checksum, f"Pinned encoder file differs: {filename}")
    for name in ("data/kegg/kegg_reaction_features.lzma", "data/kegg/chebi_to_kegg_map.lzma",
                 "data/chebi/cleannames2chebi.lzma", "data/chebi/chebi2label.lzma",
                 "data/chebi/chebi_shortened_formula.lzma", "data/chebi/chebi_structure_map.json.gz",
                 "data/uniprot/uniprot2label_human+mouse+rat.lzma",
                 "data/ncbigene/ncbigene2label_bigg_organisms_protein-coding_added.lzma"):
        add(WORKTREE / name, "runtime_and_catalog_resources")
    checkpoint = read(STAGED / "qwen_checkpoint.json")
    qwen = PRIMARY / ("benchmark/phase3/metabolm_grounded_comparison/_hf_cache/hub/"
                      "models--Qwen--Qwen3-4B-Instruct-2507/snapshots") / checkpoint["revision"]
    for name, spec in checkpoint["files"].items():
        if not name.endswith(".safetensors"):
            add(qwen / name, "runtime_and_catalog_resources", spec["sha256"], f"resources/qwen-tokenizer/{name}")
    for name in ("LICENSE", "README.md"):
        add(qwen / name, "runtime_and_catalog_resources", short_destination=f"resources/qwen-tokenizer/{name}")
    relative = "case-study-worktree/benchmark/cook_antotate/staged/"
    require(result[relative + "_prompt14b3_private/reaction-baseline-reg001-frozen.json"]["sha256"] == BASELINE,
            "Corrected primary baseline bytes differ")
    reconstructible = {"Qwen_checkpoint_shards": {
        "revision": checkpoint["revision"], "model": checkpoint["model"],
        "recovery_url": f"https://huggingface.co/{checkpoint['model']}/tree/{checkpoint['revision']}",
        "files": {name: {**spec, "locally_present_at_expected_size": (qwen / name).is_file()
                         and (qwen / name).stat().st_size == spec["size"]}
                  for name, spec in checkpoint["files"].items() if name.endswith(".safetensors")}}}
    return result, reconstructible


def verify_archive(root, manifest, originals=False):
    expected = manifest["files"]
    payload = root / "payload"
    actual = {path.relative_to(payload).as_posix() for path in payload.rglob("*") if path.is_file()}
    require(actual == set(expected), "Archive has missing or extra payload files")
    for relative, spec in expected.items():
        archived = payload / relative
        require(archived.resolve().is_relative_to(payload.resolve())
                and archived.stat().st_size == spec["bytes"] and sha(archived) == spec["sha256"],
                f"Archive checksum differs: {relative}")
        if originals:
            source = Path(spec["source"])
            require(source.stat().st_size == spec["bytes"] and sha(source) == spec["sha256"],
                    f"Source checksum changed during archival: {relative}")


def verify_scientific_seals(root):
    staged = root / "payload/case-study-worktree/benchmark/cook_antotate/staged"
    files = (
        "_runs/prompt8-qwen-nf4-exact-id.json",
        "_runs/prompt9-species-primary/frozen.json",
        "_runs/prompt10a-species-ranking/provisional.json",
        "_runs/prompt10b-identity/identity-supported-provisional.json",
        "_runs/prompt10c-qualifiers/qualifier-assessed-species.json",
        "_runs/prompt11-species-handoff/accepted-species-handoff.json",
        "_runs/prompt11-reaction-retrieval-recovery-v1/reactions-frozen.json",
        "_prompt12b_private/formal/reaction-selection-frozen.json",
        "_prompt14b3_private/reaction-baseline-reg001-frozen.json",
        "_prompt13_private/species-evaluation-frozen.json",
        "_prompt14c_private/reaction-evaluation-sealed.json",
    )
    docs = []
    for relative in files:
        artifact = read(staged / relative)
        canonical = json.dumps({k: v for k, v in artifact.items() if k != "sha256"}, ensure_ascii=False,
                               allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        require(hashlib.sha256(canonical).hexdigest() == artifact["sha256"], f"Scientific seal differs: {relative}")
        docs.append(artifact)
    historical_retrieval, historical_selection, corrected, _, evaluated = docs[-5:]
    require(corrected["parent_sha256"] == historical_selection["sha256"]
            and historical_selection["parent_sha256"] == historical_retrieval["sha256"]
            and corrected["payload"]["baseline_id"] == "cook-antotate-phase3d-reg001-reuse-v1"
            and evaluated["lineage"]["baseline_seal"] == corrected["sha256"]
            and [r["reaction_id"] for r in evaluated["rows"]] == corrected["payload"]["population"]
            and len(evaluated["rows"]) == 94 and sha(staged / files[-3]) == BASELINE,
            "Archived corrected baseline and evaluation lineage differ")
    return len(docs)


def summarize(manifest):
    groups = defaultdict(lambda: {"files": 0, "bytes": 0})
    for spec in manifest["files"].values():
        group = groups[spec["checkpoint"]]
        group["files"] += 1
        group["bytes"] += spec["bytes"]
    return {"files": len(manifest["files"]), "payload_bytes": sum(x["bytes"] for x in manifest["files"].values()),
            "groups": dict(sorted(groups.items())), "reconstructible": manifest["reconstructible"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--resume", action="store_true", help="verify and reuse already copied files from an incomplete archive")
    args = parser.parse_args()
    root = args.archive.resolve()
    require(not root.is_relative_to(PRIMARY) and not PRIMARY.is_relative_to(root),
            "Archive must be outside all repository checkout paths")
    path = root / ARCHIVE_MANIFEST
    if args.verify:
        manifest = read(path)
        verify_archive(root, manifest)
    else:
        require(Path(sys.executable).resolve() == (PRIMARY / "aaaim/Scripts/python.exe").resolve(), "Use primary aaaim")
        require(not path.exists() and (not root.exists() or args.resume), "Archive exists; choose a new path or resume an incomplete archive")
        inputs, reconstructible = archive_inputs()
        manifest = {"schema": "cook-antotate-private-archive-v1", "source_commit": START,
                    "reg001_upstream_commit": UPSTREAM, "corrected_baseline_sha256": BASELINE,
                    "dependency_binding": "see the public reproducibility_manifest.json at the case-study path",
                    "files": inputs, "reconstructible": reconstructible}
        require(shutil.disk_usage(root.parent).free > sum(x["bytes"] for x in inputs.values()), "Insufficient archive volume space")
        root.mkdir(exist_ok=args.resume)
        for relative, spec in inputs.items():
            destination = root / "payload" / relative
            if args.resume and destination.exists():
                require(destination.is_file() and destination.stat().st_size == spec["bytes"]
                        and sha(destination) == spec["sha256"], f"Partial archive copy differs: {relative}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Path(spec["source"]).open("rb") as source, destination.open("xb") as out:
                shutil.copyfileobj(source, out, 1024*1024)
        verify_archive(root, manifest, originals=True)
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        require(read(path) == manifest, "Private archive manifest readback differs")
    print(json.dumps({**summarize(manifest), "manifest_sha256": sha(path),
                      "scientific_seals_recomputed": verify_scientific_seals(root),
                      "archive_verified": True}, indent=2))


if __name__ == "__main__":
    main()
