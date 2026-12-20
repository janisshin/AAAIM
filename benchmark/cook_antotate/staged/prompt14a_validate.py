"""Read-only validator for versioned progress and completed review exports."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from audit_normalization import check
from runner import digest

STATUSES = ("pending", "accept", "reject", "correct", "uncertain")
FLAGS = ("Substrate/product identity mismatch", "Missing substrate or product", "Cofactor ambiguity",
         "Stoichiometry mismatch", "Direction or reversibility issue", "Enzyme or EC inconsistency",
         "Granularity or protonation ambiguity", "Incorrect or missing species annotation",
         "Insufficient original model information", "Generic or lumped transformation",
         "Enzyme degradation or modeling-specific process", "Candidate appears unrelated",
         "Alternative candidate appears more appropriate", "No appropriate candidate identified during review", "Other")


def identity(dataset):
    return {k: dataset[k] for k in ("case_study", "source_sha256", "retrieval_seal", "selection_seal")} | {
        "schema": "cook-reaction-review-v1", "dataset_sha256": dataset["sha256"]}


def initial_state(dataset):
    rows = [{"id": r["id"], "original_prediction": r["selection"]["predicted_kegg_id"],
             "status": "pending", "replacement": "", "justification": "", "flags": [],
             "no_match_scope": "", "timestamp": ""} for r in dataset["reactions"]]
    return identity(dataset) | {"kind": "progress", "rows": rows,
        "counts": counts(rows)}


def counts(rows):
    tally = Counter(row["status"] for row in rows)
    return {s: tally[s] for s in STATUSES}


def validate_review(dataset, review):
    check(dataset["schema"] == "cook-reaction-review-dataset-v1"
          and digest({k: v for k, v in dataset.items() if k != "sha256"}) == dataset["sha256"], "Invalid dataset seal or schema")
    expected = initial_state(dataset)
    check(isinstance(review, dict) and set(review) == set(expected)
          and all(review[k] == v for k, v in identity(dataset).items()), "Incompatible export schema or dataset")
    check(review["kind"] in ("progress", "completed"), "Unknown export kind")
    rows = review["rows"]
    check(isinstance(rows, list) and len(rows) == len(expected["rows"]), "Missing or extra reaction rows")
    seen = set()
    for row, original in zip(rows, expected["rows"], strict=True):
        check(isinstance(row, dict) and set(row) == set(original), "Malformed reaction row")
        check(row["id"] == original["id"] and row["id"] not in seen, "Missing, duplicate or reordered reaction")
        seen.add(row["id"])
        check(row["original_prediction"] == original["original_prediction"], "Original prediction changed")
        status, replacement, justification = (row[k] for k in ("status", "replacement", "justification"))
        check(status in STATUSES and all(isinstance(row[k], str) for k in
              ("replacement", "justification", "no_match_scope", "timestamp")), "Invalid review status or field type")
        check(status == "pending" or justification.strip(), "Completed decision requires justification")
        if status == "correct":
            check(re.fullmatch(r"R[0-9]{5}", replacement) and replacement != original["original_prediction"], "Invalid or identical correction accession")
        else:
            check(not replacement, "Unexpected replacement on non-correction outcome")
        flags = row["flags"]
        check(isinstance(flags, list) and all(f in FLAGS for f in flags) and len(set(flags)) == len(flags), "Invalid flags")
    actual = counts(rows)
    check(isinstance(review["counts"], dict) and all(type(n) is int for n in review["counts"].values())
          and review["counts"] == actual, "Inconsistent completion counts")
    check(review["kind"] != "completed" or not actual["pending"], "Completed export contains pending rows")
    return actual


def read_json(path):
    def unique(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), "Duplicate JSON field")
        return result
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def descriptive_summary(dataset, review):
    """For later user review, report counts and proportions without scoring accuracy."""
    validate_review(dataset, review)
    grouped = {}
    flag_counts = Counter()
    replacements = Counter()
    for reaction, row in zip(dataset["reactions"], review["rows"], strict=True):
        grouped.setdefault(reaction["stratum"], []).append(row)
        flag_counts.update(row["flags"])
        if row["status"] == "correct":
            offered = {entry["kegg_id"] for entry in reaction["candidates"]}
            replacements["inside_top_ten" if row["replacement"] in offered else "outside_top_ten"] += 1
    def distribution(rows):
        return {"population": len(rows), "counts": counts(rows),
                "proportions": {s: n / len(rows) if rows else None for s, n in counts(rows).items()}}
    return {"overall": distribution(review["rows"]),
            "by_stratum": {key: distribution(rows) for key, rows in grouped.items()},
            "rejected_or_corrected": review["counts"]["reject"] + review["counts"]["correct"],
            "correction_origin_counts": dict(replacements), "review_flag_counts": dict(flag_counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("--completed", action="store_true")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    review = read_json(args.export)
    dataset = read_json(args.dataset)
    result = validate_review(dataset, review)
    check(not args.completed or review["kind"] == "completed", "Completed export required")
    report = {"kind": review["kind"], "counts": result, "canonical_sha256": digest(review)}
    if args.summary:
        report["descriptive_summary"] = descriptive_summary(dataset, review)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
