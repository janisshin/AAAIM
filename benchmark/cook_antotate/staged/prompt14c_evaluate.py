"""Evaluate sealed reaction artifacts, without importing production or model code."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
from math import comb, sqrt
from pathlib import Path
import re
from statistics import NormalDist
import subprocess
import sys

from runner import HERE, REPO, MODEL_SHA256, digest, file_sha, validate, write_new
from prompt14b2_reference import protected, SOURCE, PRELIMINARY


START = "10aadd606e47cdd977ecaa22392e760d3bb33702"
PRIVATE = HERE / "_prompt14c_private"
BASELINE_ID = "cook-antotate-phase3d-reg001-reuse-v1"
INPUTS = {
    "reference_csv": ("_prompt14b2_private/reaction_reference_annotations.csv",
                      "34f8492f7756846e5f05951ccc46f2bc22159576c9fb3135c8c3b52039df69ca"),
    "reference_evidence": ("_prompt14b2_private/reaction_reference_evidence.json",
                           "c5219e04e71c662da249da0a1259b153231d8587b6126580d220d42ab87eb1ab"),
    "baseline": ("_prompt14b3_private/reaction-baseline-reg001-frozen.json",
                 "0d52a6baa71aeebb1806faf495d19a165de6f92941ba6ae644f860c9ed94e364"),
    "structural_audit": ("_prompt14b3_private/structural-filter-audit.json",
                         "113288ec359586cda5cec59e15413b4bb2302ebaee58cc974b94b3bf438bf50e"),
    "equivalence_audit": ("_prompt14b3_private/eligible-equivalence-audit.json",
                          "692edcfbe601de4ad04b169c482a03f9f1f123188160335dcb4b8abb32bf23e9"),
    "historical_retrieval": ("_runs/prompt11-reaction-retrieval-recovery-v1/reactions-frozen.json",
                             "b3dc5a5f2998e61a43b4dc705137c1fc0465c9d24f4e92009986d5beaf3422da"),
    "historical_selection": ("_prompt12b_private/formal/reaction-selection-frozen.json",
                             "b3e43863187be6aaab8d2fcceba6531c37f2026c17b490f404aa9245382ccf43"),
}
RESULTS = HERE / "reaction_evaluation_results.json"
CSV = PRIVATE / "reaction-evaluation.csv"
SEALED = PRIVATE / "reaction-evaluation-sealed.json"
UNRESOLVED = PRIVATE / "unresolved-reaction-outcomes.md"
FIGURES = HERE / "reaction_evaluation_figures"
METHODS = ("bm25", "dense", "rrf")
KS = (1, 3, 5, 10)
PAIRED = ("both_correct", "llm_only_correct", "retrieval_only_correct", "both_incorrect")
OUTCOMES = ("llm_selection", "llm_biological_abstention", "invalid_model_response", "provider_or_runtime_failure")
FAILURES = ("correct_final", "absent_from_top10", "retrieved_incorrect_selection",
            "retrieved_llm_abstention", "retrieved_invalid_or_execution_failure")
POPULATIONS = {"strict": 49, "unresolved": 8, "structural": 37}
SINK = "confirmed_modeling_sink_structural_exclusion"
GOOD = {"unique_supported_kegg_match", "multiple_supported_kegg_matches"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def identity(reaction_id):
    return bool(re.fullmatch(r"R\d{5}", reaction_id or ""))


def checked_input(name):
    relative, expected = INPUTS[name]
    path = HERE / relative
    require(file_sha(path) == expected, f"Input byte checksum differs: {name}")
    return path


def check_envelope(artifact, kind, algorithm, parent, expected_seal):
    require(artifact["sha256"] == expected_seal and artifact["parent_sha256"] == parent,
            f"Seal or parent mismatch: {kind}")
    return validate(artifact, kind, MODEL_SHA256, algorithm)


def load_inputs():
    paths = {name: checked_input(name) for name in INPUTS}
    manifests = read_json(HERE / "corrected_reaction_baseline_verification.json")
    ref_manifest = read_json(HERE / "reaction_reference_construction_results.json")
    for name, key in (("reference_csv", "reaction_reference_annotations.csv"),
                      ("reference_evidence", "reaction_reference_evidence.json")):
        require(INPUTS[name][1] == ref_manifest["private_deliverable_sha256"][key],
                f"Reference manifest differs: {name}")
    with paths["reference_csv"].open(encoding="utf-8", newline="") as handle:
        reference = list(csv.DictReader(handle))
    evidence = read_json(paths["reference_evidence"])
    baseline = read_json(paths["baseline"])
    historical = manifests["historical_artifacts"]
    selection_seal = historical["selection"]["canonical_seal"]
    retrieval_seal = historical["retrieval"]["canonical_seal"]
    handoff_seal = historical["species_handoff"]["canonical_seal"]
    algorithm = digest(manifests["configuration"])
    corrected = check_envelope(baseline, "reaction_baseline_reg001_frozen", algorithm,
                               selection_seal, manifests["canonical_seal"])
    require(corrected["baseline_id"] == manifests["baseline_id"] == BASELINE_ID
            and corrected["parents"] == historical and corrected["configuration"] == manifests["configuration"]
            and corrected["reg001"] == manifests["reg001"]
            and corrected["configuration"]["include_exchange_reactions"] is False and corrected["new_predictions"] == 0,
            "Corrected baseline provenance differs")
    for name, item in manifests["private_artifacts"].items():
        key = {"baseline": "baseline", "structure": "structural_audit", "equivalence": "equivalence_audit"}[name]
        require(item["sha256"] == INPUTS[key][1], f"Baseline verification manifest differs: {name}")
    structure = read_json(paths["structural_audit"])
    equivalence = read_json(paths["equivalence_audit"])
    require(digest(structure) == corrected["structural_audit_sha256"]
            and digest(equivalence) == corrected["equivalence_audit_sha256"], "Corrected audit seals differ")
    retrieved_doc = read_json(paths["historical_retrieval"])
    selected_doc = read_json(paths["historical_selection"])
    require(historical["retrieval"]["serialized_sha256"] == INPUTS["historical_retrieval"][1]
            and historical["selection"]["serialized_sha256"] == INPUTS["historical_selection"][1],
            "Historical bytes differ from baseline lineage")
    retrieved = check_envelope(retrieved_doc, "reactions_frozen", retrieved_doc["algorithm_sha256"],
                               handoff_seal, retrieval_seal)
    selected = check_envelope(selected_doc, "reaction_selection_frozen", retrieved_doc["algorithm_sha256"],
                              retrieval_seal, selection_seal)
    require(retrieved["approval_sha256"] == historical["retrieval_approval_sha256"]
            and selected["contract_sha256"] == historical["selection_approval_sha256"]
            and selected["completion"] == retrieved["status"] == "complete"
            and digest(selected["requests"]) == historical["selection"]["ordered_checkpoint_digest"],
            "Historical approval or completion differs")
    ids = corrected["population"]
    require(len(ids) == len(set(ids)) == 94
            and ids == retrieved["population"] == selected["population"] == list(evidence["reactions"])
            and ids == [r["reaction_id"] for r in reference] == [r["reaction_id"] for r in corrected["rows"]]
            and ids == [r["reaction_id"] for r in structure] == [r["reaction_id"] for r in retrieved["reactions"]]
            and len(selected["requests"]) == 94 and Counter(evidence["counts"]) == Counter(ref_manifest["counts"]),
            "Reference or prediction population differs")
    eq_ids = [r["reaction_id"] for r in equivalence]
    require(eq_ids == [r["reaction_id"] for r in structure if r["status"] == "eligible"]
            and len(set(eq_ids)) == 57, "Equivalence population differs")
    eq = dict(zip(eq_ids, equivalence, strict=True))
    for i, (ref, row, structural, hret, hsel) in enumerate(zip(
            reference, corrected["rows"], structure, retrieved["reactions"], selected["requests"], strict=True), 1):
        rid = ref["reaction_id"]
        record = evidence["reactions"][rid]
        expected = ref["kegg_reaction_id"].split(";") if ref["kegg_reaction_id"] else []
        require(record["supported_ids"] == expected and all(map(identity, expected))
                and bool(expected) == (ref["reference_status"] in GOOD) and len(set(expected)) == len(expected)
                and record["status"] == ref["reference_status"]
                and record["sink"] == (ref["reference_status"] == SINK)
                and record["sink"] == (ref["reaction_type"] == "enzyme_degradation_sink")
                and record["associated_ec"] == ref["associated_enzyme_ec"] and structural["ordinal"] == i,
                f"Reference or source-ordinal mismatch: {rid}")
        if row["status"] == "exchange_skipped":
            require(structural["status"] == "exchange_skipped" and rid not in eq
                    and row["outcome"] == "deterministic_structural_exclusion"
                    and row["predicted_kegg_id"] is None and row["biological_abstain"] is None
                    and "retrieval" not in row and "selection" not in row
                    and all(v == 0 for v in row["provenance"]["invocations"].values()),
                    f"Structural exclusion payload differs: {rid}")
        else:
            proof = eq[rid]
            prov = row["provenance"]
            require(structural["status"] == "eligible" and prov["origin"] == "verified_historical_reuse"
                    and proof["source_ordinal"] == prov["source_ordinal"] == i
                    and proof["verdict"] == "equivalent"
                    and row["retrieval"] == hret and row["selection"] == hsel
                    and digest(hret) == proof["retrieval_record_sha256"] == prov["retrieval_record_sha256"]
                    and digest(hsel) == proof["selection_checkpoint_sha256"] == prov["selection_checkpoint_sha256"],
                    f"Unverified historical reuse: {rid}")
    lineage = {"baseline_id": BASELINE_ID, "baseline_seal": baseline["sha256"],
               "historical_retrieval_seal": retrieval_seal, "historical_selection_seal": selection_seal,
               "species_handoff_seal": handoff_seal, "upstream_reg001": corrected["reg001"]["upstream_merge_commit"],
               "input_sha256": {name: value[1] for name, value in INPUTS.items()}}
    return reference, evidence["reactions"], corrected["rows"], lineage


def rank_candidates(candidates):
    require([row["rank"] for row in candidates] == list(range(1, len(candidates) + 1)), "Noncontiguous frozen ranks")
    ids = [row["kegg_id"] for row in candidates]
    require(len(ids) == len(set(ids)) and all(map(identity, ids)), "Invalid or duplicate frozen candidates")
    return ids


def first_rank(candidates, accepted):
    return next((i for i, kid in enumerate(candidates, 1) if kid in accepted), None)


def evaluation_rows(reference, evidence, predictions):
    rows = []
    for ref, prediction in zip(reference, predictions, strict=True):
        rid = ref["reaction_id"]
        detail = evidence[rid]
        expected = detail["supported_ids"]
        group = "structural" if detail["sink"] else "strict" if expected else "unresolved"
        skipped = prediction["status"] == "exchange_skipped"
        result = {"reaction_id": rid, "population": group, "reference_classification": ref["reference_status"],
                  "reference_ids": expected, "plausible_ids": sorted(detail.get("focused_review", {})),
                  "model_implied_ec": ref["preliminary_reaction_ec"],
                  "structural_excluded": skipped, "retrieval_status": "exchange_skipped" if skipped else None,
                  "selection_status": prediction["status"], "terminal_outcome": prediction["outcome"],
                  "predicted_kegg_id": prediction["predicted_kegg_id"], "biological_abstain": prediction["biological_abstain"],
                  "candidate_depths": None, "reference_ranks": None, "selected_rank": None,
                  "selected_component_ranks": None, "rrf_rank_one": None, "retrieval_only_correct": None,
                  "llm_correct": None, "failure_attribution": None, "discrepancy_evidence": None}
        if skipped:
            rows.append(result)
            continue
        ret, sel = prediction["retrieval"], prediction["selection"]
        require(sel["status"] == "terminal" and prediction["outcome"] in OUTCOMES, f"Unknown selection outcome: {rid}")
        validation = sel["record"]["validation"]
        answer = validation.get("answer") or {}
        require(validation["status"] == prediction["status"]
                and answer.get("predicted_kegg_id") == prediction["predicted_kegg_id"]
                and answer.get("abstain") == prediction["biological_abstain"], f"Frozen answer mismatch: {rid}")
        ranks = {method: rank_candidates(ret[method]) for method in METHODS}
        require(len(ranks["bm25"]) == len(ranks["dense"]) == 100
                and set(ranks["rrf"]) == set(ranks["bm25"]) | set(ranks["dense"]), f"Frozen component scope: {rid}")
        top = ret["selection_candidates"]
        require(len(top) == 10 and [r["kegg_id"] for r in top] == ranks["rrf"][:10]
                and [r["fused_rank"] for r in top] == list(range(1, 11)), f"Candidate evidence differs: {rid}")
        chosen = answer.get("predicted_kegg_id")
        selected_rank = first_rank(ranks["rrf"][:10], {chosen})
        require((result["terminal_outcome"] == "llm_selection") == (selected_rank is not None)
                and selected_rank == answer.get("selected_evidence_rank"), f"Answer outside evidence: {rid}")
        chosen_components = {method: first_rank(ranks[method], {chosen}) for method in METHODS}
        result.update(retrieval_status=ret["status"], candidate_depths={key: len(value) for key, value in ranks.items()},
                      selected_rank=selected_rank, selected_component_ranks=chosen_components if chosen else None,
                      rrf_rank_one=ranks["rrf"][0])
        if group == "strict":
            found = {key: first_rank(value, set(expected)) for key, value in ranks.items()}
            correct = chosen in expected
            hit = found["rrf"] is not None and found["rrf"] <= 10
            failure = attribute(correct, hit, result["terminal_outcome"])
            result.update(reference_ranks=found, retrieval_only_correct=ranks["rrf"][0] in expected,
                          llm_correct=correct, failure_attribution=failure)
            if chosen and not correct:
                evidence_fields = ("name", "equation", "enzyme", "fused_rank", "bm25_rank", "trained_biencoder_rank")
                result["discrepancy_evidence"] = {
                    "reaction_equation": ret["query"]["reaction_equation"],
                    "species_evidence": ret["query"]["species_evidence"],
                    "ec_claims": ret["query"]["query_enrichment"]["ec_claims"],
                    "chosen_evidence": {k: top[selected_rank - 1][k] for k in evidence_fields},
                    "reference_evidence_in_top10": [{k: c[k] for k in evidence_fields}
                                                   for c in top if c["kegg_id"] in expected],
                    "model_reported_reasoning": answer.get("reasoning_summary"),
                }
        rows.append(result)
    return rows


def attribute(correct, hit, outcome):
    if correct:
        require(hit and outcome == "llm_selection", "A correct selection requires a top-ten hit")
        return FAILURES[0]
    if not hit:
        return FAILURES[1]
    if outcome == "llm_selection":
        return FAILURES[2]
    return FAILURES[3] if outcome == "llm_biological_abstention" else FAILURES[4]


def proportion(k, n):
    require(0 <= k <= n, "Invalid proportion")
    if not n:
        return {"numerator": k, "denominator": n, "percent": None, "wilson_95_percent": None}
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return {"numerator": k, "denominator": n, "percent": 100*p,
            "wilson_95_percent": [100*max(0, center-half), 100*min(1, center+half)]}


def exact_mcnemar(gain, loss):
    n = gain + loss
    return float(min(Fraction(1), Fraction(2 * sum(comb(n, k) for k in range(min(gain, loss) + 1)), 2**n)))


def retrieval_metrics(rows, method):
    histogram = Counter(r["reference_ranks"][method] for r in rows)
    misses = sum(n for rank, n in histogram.items() if rank is None or rank > 10)
    reciprocals = sum((Fraction(n, rank) for rank, n in histogram.items() if rank is not None and rank <= 10), Fraction(0))
    return {
        "recall": {str(k): proportion(sum(histogram[rank] for rank in range(1, k + 1)), len(rows)) for k in KS},
        "mrr_at_10": {"value": float(reciprocals / len(rows)), "sum_reciprocal_rank": str(reciprocals),
                      "denominator": len(rows)},
        "first_correct_rank_histogram": {str(k): histogram[k] for k in sorted(r for r in histogram if r is not None)},
        "top10_absent": misses, "full_frozen_depth_absent": histogram[None],
        "full_frozen_depth_range": [min(r["candidate_depths"][method] for r in rows),
                                    max(r["candidate_depths"][method] for r in rows)],
    }


def outcome_counts(rows):
    counts = Counter(row["terminal_outcome"] for row in rows)
    return {key: counts[key] for key in OUTCOMES}


def aggregate(rows):
    populations = Counter(r["population"] for r in rows)
    require(populations == POPULATIONS and len({r["reaction_id"] for r in rows}) == len(rows) == 94,
            "Population is incomplete or duplicated")
    strict = [r for r in rows if r["population"] == "strict"]
    eligible = [r for r in rows if r["population"] != "structural"]
    hits = [r for r in strict if (r["reference_ranks"]["rrf"] or 0) in range(1, 11)]
    correct = sum(r["llm_correct"] for r in strict)
    counts = outcome_counts(strict)
    answered = counts["llm_selection"]
    pairs = Counter((r["retrieval_only_correct"], r["llm_correct"]) for r in strict)
    both, gain, loss, neither = (pairs[pair] for pair in ((True, True), (False, True), (True, False), (False, False)))
    filter_hits = sum(r["population"] == "structural" and r["structural_excluded"] for r in rows)
    filter_false = sum(r["population"] != "structural" and r["structural_excluded"] for r in rows)
    require(filter_hits == 37 and filter_false == 0, "Corrected primary baseline contains an unexpected filter outcome")
    n = len(strict)
    return {
        "populations": {"total": len(rows), "eligible": len(eligible), **dict(populations),
                        "strict_reference_coverage_among_eligible": proportion(n, len(eligible))},
        "retrieval": {method: retrieval_metrics(strict, method) for method in METHODS},
        "selection": {"exact_match_accuracy": proportion(correct, n),
                      "precision_valid_answers": proportion(correct, answered),
                      "annotation_coverage_strict": proportion(answered, n),
                      "conditional_accuracy_given_top10": proportion(sum(r["llm_correct"] for r in hits), len(hits)),
                      "strict_outcomes": {**counts, "correct_selections": correct, "incorrect_selections": answered-correct},
                      "coverage_all_eligible": proportion(sum(r["terminal_outcome"] == "llm_selection" for r in eligible), len(eligible)),
                      "eligible_terminal_outcomes": outcome_counts(eligible),
                      "unresolved_terminal_outcomes": outcome_counts([r for r in eligible if r["population"] == "unresolved"])},
        "paired": {"retrieval_only_accuracy": proportion(both+loss, n), "llm_accuracy": proportion(both+gain, n),
                   "difference_percentage_points": 100*(gain-loss)/n,
                   "cells": dict(zip(PAIRED, (both, gain, loss, neither), strict=True)),
                   "exact_mcnemar": {"llm_gains": gain, "llm_losses": loss, "discordant": gain+loss,
                                     "two_sided_p_value": exact_mcnemar(gain, loss)}},
        "failure_attribution": {key: sum(r["failure_attribution"] == key for r in strict) for key in FAILURES},
        "structural": {"total": len(rows), "confirmed_modeling_sinks": populations["structural"],
                       "correctly_excluded_sinks": filter_hits, "missed_sinks": populations["structural"]-filter_hits,
                       "incorrectly_excluded_transformations": filter_false, "eligible_transformations": len(eligible)-filter_false,
                       "historical_retrieval_requests_avoided": filter_hits, "historical_llm_requests_avoided": filter_hits},
    }


def independent_checks(rows, metrics):
    strict = [r for r in rows if r["population"] == "strict"]
    require(all(r["llm_correct"] is None and r["failure_attribution"] is None and r["reference_ranks"] is None
                for r in rows if r["population"] != "strict"), "Unscored rows carry correctness data")
    for method in METHODS:
        ranks = [r["reference_ranks"][method] for r in strict]
        direct = [len([rank for rank in ranks if rank is not None and rank <= k]) for k in KS]
        scores = metrics["retrieval"][method]
        require(direct == sorted(direct) == [scores["recall"][str(k)]["numerator"] for k in KS]
                and scores["top10_absent"] == 49-direct[-1] and scores["full_frozen_depth_absent"] == ranks.count(None)
                and abs(scores["mrr_at_10"]["value"] - sum(1/r for r in ranks if r and r <= 10)/49) < 1e-12,
                f"Independent retrieval tally differs: {method}")
    llm = {r["reaction_id"] for r in strict if r["predicted_kegg_id"] in r["reference_ids"]}
    rank_one = {r["reaction_id"] for r in strict if r["rrf_rank_one"] in r["reference_ids"]}
    totals = [len(llm & rank_one), len(llm-rank_one), len(rank_one-llm), 49-len(llm | rank_one)]
    require(list(metrics["paired"]["cells"].values()) == totals and sum(totals) == 49
            and len(llm) == metrics["selection"]["exact_match_accuracy"]["numerator"]
            and sum(metrics["failure_attribution"].values()) == 49
            and metrics["failure_attribution"]["correct_final"] == len(llm)
            and metrics["failure_attribution"]["absent_from_top10"] == metrics["retrieval"]["rrf"]["top10_absent"],
            "Independent paired, selection or attribution tally differs")


def csv_write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: (v if isinstance(v, str) else "" if v is None else json.dumps(v, ensure_ascii=False))
                          for k, v in row.items()} for row in rows)


def csv_read(path):
    encoded = {"reference_ids", "plausible_ids", "structural_excluded", "biological_abstain",
               "candidate_depths", "reference_ranks", "selected_rank", "selected_component_ranks",
               "retrieval_only_correct", "llm_correct", "discrepancy_evidence"}
    nullable_text = {"predicted_kegg_id", "rrf_rank_one", "failure_attribution"}
    with path.open(encoding="utf-8", newline="") as handle:
        return [{k: (json.loads(v) if v else None) if k in encoded else (v or None) if k in nullable_text else v
                 for k, v in row.items()} for row in csv.DictReader(handle)]


def unresolved_table(rows):
    lines = ["# Unresolved reference reactions", "",
             "These eight transformations contribute to annotation coverage. Their prediction correctness is unscored.", "",
             "| Reaction | Reference classification | Plausible KEGG IDs | Frozen prediction | Retrieval status | Selection status |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        if r["population"] == "unresolved":
            values = [r["reaction_id"], r["reference_classification"], ", ".join(r["plausible_ids"]),
                      r["predicted_kegg_id"] or "—", r["retrieval_status"], r["selection_status"]]
            lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check the existing frozen evaluation without writes")
    args = parser.parse_args()
    require(Path(sys.executable).resolve() == (REPO.parents[2] / "aaaim/Scripts/python.exe").resolve(), "Use primary aaaim Python")
    git = lambda *args: subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()
    require(git("branch", "--show-current") == "benchmark/cook-antotate-case-study"
            and git("merge-base", START, "HEAD") == START,
            "Unexpected worktree, branch or starting commit")
    extra = [HERE / path for path, _ in INPUTS.values()] + [PRELIMINARY]
    extra += [SOURCE / name for name in ("pcbi.1014227.s001.txt", "pcbi.1014227.s004.txt", "pcbi.1014227.s005.sbml",
                                        "cook_antotate_reaction_reference_annotations.csv")]
    before = protected(extra)
    references, evidence, predictions, lineage = load_inputs()
    rows = evaluation_rows(references, evidence, predictions)
    metrics = aggregate(rows)
    independent_checks(rows, metrics)
    body = {"schema": "cook-antotate-reaction-evaluation-v1", "lineage": lineage, "rows": rows, "metrics": metrics}
    sealed = {**body, "sha256": digest(body)}
    if not args.verify:
        require(not any(path.exists() for path in (SEALED, CSV, UNRESOLVED, RESULTS)), "Refusing to overwrite evaluation")
        PRIVATE.mkdir(exist_ok=True)
        write_new(SEALED, sealed)
        csv_write(CSV, rows)
        UNRESOLVED.write_text(unresolved_table(rows), encoding="utf-8")
    restored = csv_read(CSV)
    require(restored == rows and read_json(SEALED) == sealed and aggregate(restored) == metrics
            and UNRESOLVED.read_text(encoding="utf-8") == unresolved_table(rows), "Private evaluation readback differs")
    independent_checks(restored, metrics)
    require(protected(extra) == before, "Protected inputs changed")
    public = {"schema": "cook-antotate-reaction-evaluation-aggregate-v1", "starting_commit": START,
              "lineage": lineage, "metrics": metrics, "descriptive_interval": "two-sided 95% Wilson score",
              "verification": {"protected_files": len(before), "protected_manifest_sha256": digest(before),
                               "private_canonical_seal": sealed["sha256"],
                               "private_serialized_sha256": {p.name: file_sha(p) for p in (SEALED, CSV, UNRESOLVED)},
                               "csv_and_seal_readback": True, "independent_metric_checks": True,
                               "inference_invocations": 0, "retrieval_invocations": 0}}
    if args.verify:
        require(read_json(RESULTS) == public, "Published aggregate differs")
    else:
        write_new(RESULTS, public)
    print(json.dumps(public, indent=2))


if __name__ == "__main__":
    main()
