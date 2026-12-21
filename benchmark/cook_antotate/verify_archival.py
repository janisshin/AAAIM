"""Verify frozen Cook–Antotate results without historical execution or inference."""

import argparse
from collections import Counter, defaultdict
from functools import partial
import hashlib
import json
import lzma
from pathlib import Path, PurePosixPath
import pickle
import subprocess
import sys
from unittest.mock import patch
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True

from archival_claims import verify_claims
from archive_cook_antotate import BASELINE, read, require, sha, verify_archive, verify_scientific_seals


CASE = PurePosixPath("benchmark/cook_antotate")
START = "9c567e110f5de05826f1dd1f0dc2795edd2f82aa"
ARCHIVE_SHA = "f454b21d7a7cd1ef0ceddc5c10284e4dabc43c8858802042baa0517ec65191cd"
SUPPLEMENT_SHA = "f8be0a1a2659f68c261024c645d64e67d5f74edcbc164299ebd1aa3a5fdf62e6"


def confined(root, path):
    relative = PurePosixPath(path)
    require(not relative.is_absolute() and ".." not in relative.parts and bool(relative.parts),
            f"Invalid archived relative path: {path}")
    target = root.joinpath(*relative.parts)
    require(target.resolve().is_relative_to(root.resolve()), f"Path leaves its verification root: {path}")
    return target


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def verify_git(repo, case):
    revision = git(repo, "rev-parse", "HEAD").decode().strip()
    history = read(case / "artifact_inventory.json")["local_git_snapshot"]["case_commits"]
    require(len(history) == 26, "Git checkpoint inventory differs")
    commits = [item["sha"] for item in history]
    for ancestor in [START, *commits]:
        require(git(repo, "merge-base", ancestor, revision).decode().strip() == ancestor,
                f"Missing expected ancestor: {ancestor}")
    return revision


def verify_supplement(root):
    path = root / "manifest.json"
    require(sha(path) == SUPPLEMENT_SHA, "Manuscript support manifest checksum differs")
    manifest = read(path)
    files = manifest["files"]
    require(manifest["schema"] == "cook-antotate-private-publication-support-v1"
            and {entry.name for entry in root.iterdir()} == {"manifest.json", *files},
            "Manuscript support supplement inventory differs")
    for name, spec in files.items():
        entry = confined(root, name)
        require(entry.stat().st_size == spec["bytes"] and sha(entry) == spec["sha256"],
                f"Manuscript support file differs: {name}")
    return len(files)


def verify_restored(repo, primary, manifest):
    roots = {"case-study-worktree": repo, "primary-checkout": primary}
    for spec in manifest["files"].values():
        owner, *parts = PurePosixPath(spec["restore_relative_path"]).parts
        entry = confined(roots[owner], PurePosixPath(*parts))
        require(entry.stat().st_size == spec["bytes"] and sha(entry) == spec["sha256"],
                f"Restored file differs: {spec['restore_relative_path']}")
    return len(manifest["files"])


def verify_public_digest(repo, revision, path, expected):
    entry = confined(repo, path)
    content = entry.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        # A Windows checkout can convert a frozen LF Git blob to CRLF.
        blob = git(repo, "show", f"{revision}:{path}")
        require(content.replace(b"\r\n", b"\n") == blob
                and hashlib.sha256(blob).hexdigest() == expected,
                f"Public file checksum differs: {path}")


def verify_reference(staged, primary, resources, ref):
    source = primary / "benchmark/case_studies/cook_antotate"
    catalog = resources / "data/kegg/kegg_reaction_features.lzma"
    with patch.multiple(ref, PRIVATE=staged / "_prompt14b2_private", CATALOG=catalog,
                        PRELIMINARY=source / "cook_antotate_preliminary_reaction_annotations.csv"):
        fields, output, evidence = ref.load_output()
        for name, expected in evidence["sources_sha256"].items():
            require(sha(confined(source, name)) == expected, f"Published reference input differs: {name}")
        expected = json.dumps([fields, output, evidence], sort_keys=True)
        fields, output, evidence = ref.finalize(fields, output, evidence)
        require(json.dumps([fields, output, evidence], sort_keys=True) == expected
                and ref.aggregate(evidence) == read(ref.AGGREGATE)
                and ref.unresolved_report(output, evidence) ==
                (ref.PRIVATE / "unresolved_reactions.md").read_text(encoding="utf-8"),
                "Frozen reference decisions or outputs differ")
    return evidence["counts"]


def verify_species(staged, resources, inputs, checked_sha, integrated, species, reference, metrics):
    _, _, _, _, rows, handoff, public, _, _ = inputs
    mapping = integrated.sealed_species("reference_mapping_freeze", "reference-mapping-frozen.json",
                                        "species_reference_mapping", public)["payload"]
    require(mapping["prediction_payloads_read"] is False, "Species reference independence flag differs")
    for name, expected in public["code_sha256"].items():
        checked_sha(CASE / "staged" / name, expected)
    require(sha(staged / "_prompt13_private/species-evaluation-review.csv") == public["private_review_table_sha256"],
            "Frozen species review table checksum differs")
    resource = resources / "data/kegg/chebi_to_kegg_map.lzma"
    require(sha(resource) == species.c.MAPPING_SHA, "Species mapping snapshot differs")
    with lzma.open(resource, "rb") as source:
        inverse, _ = reference.inverse_mapping(pickle.load(source))
    normalization, _, retrieved, ranked, identity, qualifier = (
        read(staged / path)["payload"] for path in integrated.SPECIES_ANCESTORS)
    candidates = defaultdict(list)
    for record in retrieved["rows"]:
        if record.get("annotation"):
            candidates[record["id"]].append(reference.chebi(record["annotation"]))
    for row, published, accepted in zip(rows, mapping["references"], handoff, strict=True):
        sid = row["species_id"]
        expected_options = inverse.get(published["published_identifier"], []) if (
            published["published_namespace"] == "kegg.compound") else []
        require(published["mapped_chebi_ids"] == expected_options
                and all(row[k] == v for k, v in published.items()), "Species reference mapping differs")
        n, r, i, q = (doc["entities"][sid] for doc in (normalization, ranked, identity, qualifier))
        available = candidates[sid]
        chosen = reference.chebi(r["provisional_candidate"]["annotation"]) if r["provisional_candidate"] else ""
        supported = chosen if i["identity_status"] == "supported" else ""
        assessed = supported if q["qualifier_status"] == "available" else ""
        final = reference.chebi(accepted["annotation"]) if accepted["accepted_annotation"] else ""
        require(sid == accepted["id"] and available == r["candidate_order"]
                and len(available) == len(set(available)) <= 10 and (not chosen or chosen in available)
                and (not final or chosen == supported == assessed == final), "Species candidate lineage differs")
        expected = {
            "normalized_names": n["names"], "predicted_type": n["entity_type"],
            "normalization_output": n["normalization_status"] != "failed", "candidates": available,
            "rank_one_id": available[0] if available else "", "provisional_id": chosen,
            "selection_origin": r["origin"], "identity_status": i["identity_status"],
            "identity_provenance": i["identity_provenance"], "supported_id": supported,
            "qualifier_id": assessed, "qualifier_status": q["qualifier_status"],
            "final_id": final, "final_qualifier": accepted["qualifier"] if final else "",
            "first_matching_rank": metrics.first_rank(row), "failure_attribution": metrics.failure(row),
            "recall_hits": {str(k): bool(set(available[:k]) & set(expected_options)) if expected_options else None
                            for k in (1, 3, 5, 10)},
            "final_agreement": metrics.agrees(row, final) if expected_options else None,
        }
        expected["qualifier_comparison"], expected["qualifier_label_agrees"] = metrics.qualifier_comparison(row)
        require(all(row[k] == v for k, v in expected.items()), "Frozen species evaluation row differs")
    counts = {"species": len(rows), "normalized": sum(r["normalization_output"] for r in rows),
              "predicted_types": dict(Counter(r["predicted_type"] for r in rows)),
              "candidate_bearing": sum(bool(r["candidates"]) for r in rows),
              "candidate_records": sum(len(r["candidates"]) for r in rows),
              "provisional": sum(bool(r["provisional_id"]) for r in rows),
              "supported": sum(bool(r["supported_id"]) for r in rows),
              "qualified": sum(bool(r["qualifier_id"]) for r in rows),
              "activated": sum(bool(r["final_id"]) for r in rows),
              "selection_origins": dict(Counter(r["selection_origin"] for r in rows)),
              "identity_provenance": dict(Counter(r["identity_provenance"] for r in rows))}
    result = species.summarize(rows, counts)
    require(all(public[key] == value for key, value in result.items()), "Species aggregates differ")
    return {"coverage": result["annotation_coverage"]["all_species"],
            "unique_agreement": result["conditions"]["A_unique_all"]["final"]["agreement_among_outputs"],
            "any_agreement": result["conditions"]["B_any_all"]["final"]["agreement_among_outputs"]}


def verify_baseline(case, staged, public_sha, reactions):
    path = reactions.checked_input("baseline")
    require(sha(path) == BASELINE, "Corrected REG-001 baseline bytes differ")
    body = read(path)
    manifest = read(case / "staged/corrected_reaction_baseline_verification.json")
    for name, expected in manifest["reg001"]["integrated_source_sha256"].items():
        public_sha(PurePosixPath(name), expected)
    source = staged.parent / "prediction_inputs/S001_unannotated.sbml"
    require(sha(source) == reactions.MODEL_SHA256, "S001-derived SBML checksum differs")
    model = ET.parse(source).getroot()
    require(not model.findall(".//{*}annotation"), "Prediction model contains annotations")
    structure = read(reactions.checked_input("structural_audit"))
    sbml_reactions = model.findall(".//{*}listOfReactions/{*}reaction")
    require(len(sbml_reactions) == len(structure) == 94, "S001-derived reaction population differs")
    for reaction, item in zip(sbml_reactions, structure, strict=True):
        lhs = len(reaction.findall("./{*}listOfReactants/{*}speciesReference"))
        rhs = len(reaction.findall("./{*}listOfProducts/{*}speciesReference"))
        require((reaction.attrib["id"], lhs, rhs) == (item["reaction_id"], item["reactants"], item["products"])
                and (not lhs or not rhs) == (item["status"] == "exchange_skipped"), "REG-001 structure differs")
    return {"serialized_sha256": BASELINE, "canonical_seal": body["sha256"],
            "structural_exclusions": 37, "historical_selections_reused": 57}


def verify_evaluations(case, staged, resources, checked_sha, reactions, integrated, species, sref, smetrics):
    def checked_input(name):
        relative, expected = reactions.INPUTS[name]
        path = confined(staged, relative)
        require(sha(path) == expected, f"Reaction evaluation input differs: {name}")
        return path

    private = staged / "_prompt14c_private"
    analysis_private = staged / "_prompt15_private"
    with patch.object(reactions, "checked_input", checked_input), patch.multiple(
            integrated, PRIVATE=analysis_private, SPECIES=staged / "_prompt13_private",
            FROZEN_EVALUATION=private / "reaction-evaluation-sealed.json",
            HANDOFF=staged / "_runs/prompt11-species-handoff/accepted-species-handoff.json",
            SPECIES_ANCESTORS=tuple(staged / name for name in integrated.SPECIES_ANCESTORS)):
        inputs = integrated.source_inputs()
        species_result = verify_species(staged, resources, inputs, checked_sha, integrated, species, sref, smetrics)
        rows = inputs[3]
        metrics = reactions.aggregate(rows)
        reactions.independent_checks(rows, metrics)
        require(rows == reactions.csv_read(private / "reaction-evaluation.csv")
                and reactions.unresolved_table(rows) ==
                (private / "unresolved-reaction-outcomes.md").read_text(encoding="utf-8"),
                "Reaction evaluation readback differs")
        baseline = verify_baseline(case, staged, checked_sha, reactions)
        audit, cases, unresolved = integrated.audit_rows(inputs)
        results = read(integrated.RESULTS)
        require(integrated.summarize(audit, cases, unresolved, inputs[6], inputs[7]) == results["analysis"]
                and inputs[8] == results["lineage"], "Integrated aggregates or lineage differ")
        for name, data in {"species-to-reaction-evidence.json": audit, "discordant-selection-cases.json": cases,
                           "unresolved-reference-review.json": unresolved}.items():
            path = analysis_private / name
            require(integrated.digest(read(path)) == integrated.digest(data)
                    and sha(path) == results["verification"]["private_sha256"][name],
                    f"Integrated records differ: {name}")
        for name, text in {"discordant-selection-cases.md": integrated.markdown_cases(cases),
                           "unresolved-reference-review.md": integrated.markdown_unresolved(unresolved)}.items():
            path = analysis_private / name
            require(path.read_text(encoding="utf-8") == text
                    and sha(path) == results["verification"]["private_sha256"][name], f"Integrated report differs: {name}")
    return {"species": species_result, "baseline": baseline,
            "reaction": {"rrf_recall_at_10": metrics["retrieval"]["rrf"]["recall"]["10"],
                         "rrf_rank_one": metrics["paired"]["retrieval_only_accuracy"],
                         "qwen": metrics["selection"]["exact_match_accuracy"],
                         "mcnemar": metrics["paired"]["exact_mcnemar"]},
            "integrated_analysis": "all aggregates, frozen records, and summaries reproduced"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, help="defaults to the manuscript support folder in the archive")
    parser.add_argument("--resources", type=Path, help="root containing data/kegg, defaults to the archived case root")
    parser.add_argument("--primary-inputs", type=Path, help="root containing benchmark/case_studies/cook_antotate")
    parser.add_argument("--verify-restored", action="store_true",
                        help="verify every restored file and use restored data for the evaluation")
    args = parser.parse_args()
    repo, archive = args.repo.resolve(), args.archive.resolve()
    case = repo / CASE
    payload = archive / "payload"
    archived_case = payload / "case-study-worktree"
    supplement = (args.supplement or archive / "private-publication-support-16b").resolve()
    resources = (args.resources or (repo if args.verify_restored else archived_case)).resolve()
    if args.verify_restored and args.primary_inputs is None:
        parser.error("--verify-restored requires --primary-inputs pointing to the restored primary layout")
    primary = (args.primary_inputs or payload / "primary-checkout").resolve()
    staged = (repo if args.verify_restored else archived_case) / CASE / "staged"
    try:
        revision = verify_git(repo, case)
        manifest_path = archive / "archive-manifest.json"
        require(sha(manifest_path) == ARCHIVE_SHA, "Primary archive manifest checksum differs")
        manifest = read(manifest_path)
        verify_archive(archive, manifest)
        seals = verify_scientific_seals(archive)
        total = sum(item["bytes"] for item in manifest["files"].values())
        require(len(manifest["files"]) == 1311 and total == 375969826 and seals == 11, "Archive totals differ")
        supplement_count = verify_supplement(supplement)
        restored = verify_restored(repo, primary, manifest) if args.verify_restored else 0

        sys.path[:0] = [str(case / "staged"), str(repo)]
        import prompt13_evaluate as species
        import prompt13_metrics as smetrics
        import prompt13_reference as sref
        import prompt14b2_reference as ref
        import prompt14c_evaluate as reactions
        import prompt15_analysis as integrated

        checked_sha = partial(verify_public_digest, repo, revision)
        result = verify_evaluations(case, staged, resources, checked_sha, reactions, integrated, species, sref, smetrics)
        result["reference_counts"] = verify_reference(staged, primary, resources, ref)
        result["manuscript"] = verify_claims(case, supplement, checked_sha, reactions)
        result["archive"] = {"files": 1311, "bytes": total, "manifest_sha256": ARCHIVE_SHA,
                             "scientific_seals": seals, "supplement_files": supplement_count,
                             "supplement_manifest_sha256": SUPPLEMENT_SHA, "restored_files": restored}
        result["git_commit"] = revision
        result["scope"] = {"historical_runtime_replay": "not performed", "new_inference": "not performed",
                           "new_retrieval": "not performed",
                           "external_for_fresh_inference": ["pinned Qwen weights", "compatible Python and native libraries",
                                                            "GPU/CUDA runtime", "pinned encoder and catalog resources"]}
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Archival verification failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
