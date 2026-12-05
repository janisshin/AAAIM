"""Prepare candidate-blind Phase 1 reference review after the Prompt 9 freeze."""
from collections import Counter, defaultdict
import csv
import json
import lzma
import pickle
import sys

from audit_normalization import check, load_json
from evaluate import evaluate
from local_qwen import offline
from prepare_evaluation import PINNED, namespaced_mapping
from prompt9_analysis import frozen_data
from prompt9_retrieval import FROZEN, PROOF, REPO, RUN, protected_inputs
from runner import CASE, file_sha, write_new

AUDIT = CASE / "metadata_audit"
PUBLISHED = AUDIT / "reference_annotations.csv"
ELIGIBILITY = AUDIT / "evaluation_eligibility.csv"
MAPPING = REPO / "data/kegg/chebi_to_kegg_map.lzma"
EVAL = RUN / "evaluation-only"
EXPECTED_FREEZE = "b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4"
EXPECTED_FILE = "bdda206a2a19b6ac947dcc2a270434eb9c630f59a96ada224e36d3ceb5e93c51"
PHASE1_HASHES = {
    PUBLISHED: "bb54abb106db3d6d54397db5d7ded34d66e7e039c72829c484a37474c2c08ba6",
    ELIGIBILITY: "481bac8c295ec0e95bfa7fd79715d50233b69b9be1e2ad04d070fb2ad73ea2bc",
}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def build_queue(published, eligibility, mapping):
    """Uses only published records, Phase 1 eligibility and pinned crossreferences."""
    inverted = defaultdict(set)
    for chebi, external in mapping.items():
        for value in external:
            inverted[value].add(chebi)
    queue = []
    for r in published:
        sid = r["s001_id"]
        namespace, identifier = r["namespace"], r["original_identifier"]
        candidates = sorted(inverted[f"{namespace}:{identifier}"])
        check(candidates == sorted(json.loads(r["chebi_crossreference_candidates"])), "Phase 1 crossreference drift")
        status = "unique_unverified" if len(candidates) == 1 else "ambiguous" if candidates else (
            "namespace_unsupported" if namespace != "kegg.compound" else "unavailable")
        phase = eligibility[sid]
        check(r["primary_source"] == "S004" and r["secondary_source"] == "S005"
              and r["accepted_reference_status"] == "published_unverified", "Unexpected reference provenance/status")
        queue.append({"s001_id": sid, "published_namespace": namespace, "published_identifier": identifier,
                      "published_uri": r["original_uri"], "published_qualifier": r["qualifier"],
                      "primary_source": r["primary_source"], "secondary_source": r["secondary_source"],
                      "secondary_agrees": r["s005_agrees"] == "True", "primary_reference_name": r["s004_reference_name"],
                      "phase1_eligibility": phase["prediction_eligibility"], "phase1_category": phase["category"],
                      "crossreference_source": "repository data/kegg/chebi_to_kegg_map.lzma",
                      "crossreference_sha256": PINNED, "chebi_candidates": candidates, "mapping_status": status,
                      "biological_equivalence_independently_established": False,
                      "accepted_reference_denominator": False, "decision": "pending", "accepted_identifiers": [],
                      "review_reason": r["review_reason"]})
    return queue


def main():
    if sys.argv[1:] not in ([], ["--write-private"]):
        raise SystemExit("Use --write-private to save the isolated reference review")
    before = protected_inputs()
    proof = load_json(PROOF)
    seal = proof["file_sha256"]
    check(proof["frozen_sha256"] == EXPECTED_FREEZE and file_sha(FROZEN) == seal == EXPECTED_FILE,
          "A verified candidate freeze is required before accessing references")
    try:
        with offline():
            check(file_sha(MAPPING) == PINNED, "Evaluation-only mapping snapshot checksum mismatch")
            check(all(file_sha(p) == sha for p, sha in PHASE1_HASHES.items()), "Phase 1 evaluation source drift")
            published = [r for r in csv_rows(PUBLISHED) if r["entity_type"] == "species"]
            eligible = {r["entity_id"]: r for r in csv_rows(ELIGIBILITY) if r["entity_type"] == "species"}
            with lzma.open(MAPPING, "rb") as src:
                mapping = namespaced_mapping(pickle.load(src))  # trusted, SHA-256 verified repository snapshot
            queue = build_queue(published, eligible, mapping)
            check(len(queue) == len({r["s001_id"] for r in queue}) == 63 and len(eligible) == 101, "Reference population")
            decision = {"accepted_entities": [], "pair_decisions": {}}
            if sys.argv[1:]:
                EVAL.mkdir(exist_ok=False)
                write_new(EVAL / "mapping-review.private.json", queue)
                with (EVAL / "mapping-review.private.csv").open("x", encoding="utf-8-sig", newline="") as dst:
                    writer = csv.DictWriter(dst, fieldnames=list(queue[0]))
                    writer.writeheader()
                    for row in queue:
                        writer.writerow(row | {"chebi_candidates": json.dumps(row["chebi_candidates"]),
                                               "accepted_identifiers": "[]"})
                write_new(EVAL / "adjudication.pending.json", decision)
            # Candidate scores/order are accessed only after the independent queue is built.
            frozen, data, _ = frozen_data()
            check(set(eligible) == set(data["normalization"]["population"]), "Reference coverage does not match S001")
            check(all(r["s001_id"] == r["entity_id"] for r in published), "Phase 1 one-to-one ID mapping drift")
            results = evaluate(frozen, published, mapping, decision)
            if sys.argv[1:]:
                write_new(EVAL / "candidate-comparisons.private.json", results)
            target_namespaces = {"CHEBI", "UNIPROT", "NCBIGENE"}
            check(not any(r["published_namespace"].upper() in target_namespaces for r in queue), "Revisit direct metrics")
            zero = {str(k): {"n": 0, "recall": None, "status": "no_independently_accepted_reference_positives"}
                    for k in (1, 3, 5, 10)}
            check(all(row["n"] == 0 and row["recall"] is None for row in results["recall_at_k"].values()),
                  "Unaccepted reference was scored")
            reviewed = [r for r in queue if r["phase1_eligibility"] == "eligible"]
            summary = {"freeze_seal": frozen["sha256"], "all_species": len(eligible),
                       "published_species": len(queue), "no_published_species_reference": len(eligible)-len(queue),
                       "secondary_agreement": sum(r["secondary_agrees"] for r in queue),
                       "original_namespaces": dict(sorted(Counter(r["published_namespace"] for r in queue).items())),
                       "mapping_status_all": dict(sorted(Counter(r["mapping_status"] for r in queue).items())),
                       "mapping_status_phase1_eligible_chemical": dict(sorted(Counter(r["mapping_status"] for r in reviewed).items())),
                       "phase1_eligible_chemical": len(reviewed),
                       "independently_accepted_target_equivalences": 0,
                       "recall": {"strict_same_namespace": zero, "crossreference_population": zero,
                                  "conditional_on_nonempty_candidates": zero},
                       "sources": {f.relative_to(REPO).as_posix(): file_sha(f) for f in (PUBLISHED, ELIGIBILITY, MAPPING)},
                       "mapping_scope": "KEGG compound only; no drug/glycan reinterpretation"}
            print(json.dumps(summary, indent=2))
    finally:
        check(file_sha(FROZEN) == seal and protected_inputs() == before,
              "Candidate or normalization artifact changed during reference evaluation")


if __name__ == "__main__":
    main()
