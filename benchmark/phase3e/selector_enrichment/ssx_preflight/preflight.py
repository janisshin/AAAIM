"""Seal an SSX-checked one-repeat plan. This module has no inference entry point."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from ledger import load_plan
from prepare import ARMS, CASE, TREE, grounded, jsonl, read, require, retrieval, save, write_csv
from run_ablation import dump_jsonl
from core.reaction.species_evidence import build_queries, load_model

COMMIT = "ba906649e201096bbad6a9b5ab0d7b581af847ec"
MODELS = ("qwen", "metabollm")
NATIVE = ("MaySershenTBME2016.xml", "MaySershenTBME2016_reaction_assessment.xml")
IMPLEMENTATION = ("core/annotation_workflow.py", "core/reaction/grounded.py",
                  "core/reaction/species_evidence.py")


def code_identity():
    return {name: hashlib.sha256((TREE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in IMPLEMENTATION}


def gated_queries(path, recommendations=None):
    return {q["reaction_id"]: q for q in build_queries(path, recommendations, include_exchange_reactions=False)}


def structure(path):
    document = load_model(path)
    return {r.getId(): {"reaction_name": r.getName(), "reactants": [x.getSpecies() for x in r.getListOfReactants()],
                         "products": [x.getSpecies() for x in r.getListOfProducts()],
                         "modifiers": [x.getSpecies() for x in r.getListOfModifiers()]}
            for r in document.getModel().getListOfReactions()}


def reviewed_inputs(primary):
    import pandas as pd

    case = primary / CASE
    resources = read(HERE.parent / "resource_manifest.json")
    for path, digest in resources["native_input_sha256"].items():
        require(case / path, digest)
    frame = pd.read_csv(case / "inputs/final_species.csv", dtype=str).fillna("")
    frame["annotation"] = frame.reaction_input_annotation.where(frame.reaction_input == "yes", "")
    return case, frame


def eligible_evidence(queries, stored):
    """Apply the production gate before looking up any candidate record."""
    eligible = {}
    skipped = []
    for rid, query in queries.items():
        if query.get("exchange_skipped"):
            if "query" in query or "query_enrichment" in query:
                raise ValueError("Skipped reaction retained retrieval input")
            skipped.append({"reaction_id": rid, "status": "exchange_skipped", "bm25_calls": 0, "dense_calls": 0,
                            "rrf_calls": 0, "selector_calls": 0})
            continue
        frozen = stored[rid]
        for field in ("query", "reaction_equation", "species_evidence", "query_enrichment"):
            if grounded.digest(query[field]) != grounded.digest(frozen[field]):
                raise ValueError(f"Frozen input differs for {rid}: {field}")
        if grounded.digest(frozen["evidence"]) != frozen["candidate_sha256"]:
            raise ValueError(f"Evidence digest mismatch for {rid}")
        eligible[rid] = frozen
    return eligible, skipped


def requests_for(eligible, dispatch, old_rows, gate_sha, key):
    result = []
    for row in old_rows:
        rid = row["reaction_id"]
        if row["repeat"] != 1 or rid not in eligible:
            continue
        source = dispatch[row["source_unit"]]
        if any(source[k] != row[k] for k in ("reaction_id", "arm", "payload_sha256", "candidate_sha256")):
            raise ValueError("Historical request identity changed")
        if row["candidate_sha256"] != eligible[rid]["candidate_sha256"] or not row["fits"]:
            raise ValueError("Candidate or context mismatch")
        identity = {"scope": "phase3e3-local-reg001-v1", "model": key, "gate_sha256": gate_sha,
                    "historical_local_unit": row["execution_id"]}
        result.append({**row, **identity, "execution_id": grounded.digest(identity), "sequence": len(result) + 1})
    expected = {(rid, arm) for rid in eligible for arm in ARMS}
    if len(result) != len(expected) or {(r["reaction_id"], r["arm"]) for r in result} != expected:
        raise ValueError("Incorrect eligible selector coverage")
    return result


def build(primary, out=HERE):
    historical, requests, stored = load_plan(HERE.parent)
    case, frame = reviewed_inputs(primary)
    before, after = (case / "inputs" / name for name in NATIVE)
    q_original = gated_queries(before)
    q_assessed = gated_queries(after, frame)
    if set(q_original) != set(q_assessed) or set(q_assessed) != set(stored):
        raise ValueError("May source population changed")
    eligible, skipped = eligible_evidence(q_assessed, stored)
    full_a, full_b = structure(before), structure(after)
    reference_path = case / "reaction_level_results.csv"
    with reference_path.open(encoding="utf-8-sig", newline="") as stream:
        refs = {r["reaction_id"]: bool(r["expected_kegg_ids"]) for r in csv.DictReader(stream)
                if r["condition"] == "Baseline" and r["method"] == "rrf"}
    if refs.keys() != stored.keys() or sum(refs.values()) != 15:
        raise ValueError("Reviewed May labels differ")
    audit = []
    for rid in sorted(stored, key=lambda r: int(r[1:])):
        fields = {"reaction_id": rid, "reviewed_reference_match": refs[rid],
                  "previous_retrieval_performed": rid in stored,
                  "previous_selector_planned": any(r["reaction_id"] == rid for r in requests),
                  "eligible_for_corrected_selector": rid in eligible}
        for role, records, queries in (("original", full_a, q_original), ("assessment", full_b, q_assessed)):
            record = records[rid]
            for col, val in record.items():
                fields[f"{role}_{col}"] = "|".join(val) if isinstance(val, list) else val
            fields[f"{role}_reactant_count"] = len(record["reactants"])
            fields[f"{role}_product_count"] = len(record["products"])
            fields[f"{role}_classification"] = "exchange_skipped" if queries[rid].get("exchange_skipped") else "eligible"
        audit.append(fields)
    out.mkdir(parents=True, exist_ok=True)
    columns = ["reaction_id", "status", "bm25_calls", "dense_calls", "rrf_calls", "selector_calls"]
    write_csv(out / "exchange_skip_ledger.csv", skipped, columns)
    write_csv(out / "may_structure_audit.csv", audit)
    gate = {"merged_reg001": COMMIT, "include_exchange_reactions": False,
            "implementation_sha256_lf": code_identity(),
            "input_sha256": {name: retrieval.sha256(case / "inputs" / name) for name in NATIVE},
            "eligible": {rid: row["candidate_sha256"] for rid, row in eligible.items()},
            "skipped": [row["reaction_id"] for row in skipped],
            "frozen_candidates_sha256": historical["candidate_sha256"]}
    gate_sha = grounded.digest(gate)
    save(out / "eligibility_gate.json", {"sha256": gate_sha, **gate})
    local = HERE.parent / "local"
    old = read(local / "local_plan_manifest.json")
    dispatch = {r["execution_id"]: r for r in requests}
    settings = {}
    for key in MODELS:
        name = f"{key}_plan.jsonl.gz"
        old_entry = old["models"][key]
        require(local / name, old_entry["plan_sha256"])
        corrected = requests_for(eligible, dispatch, jsonl(local / name), gate_sha, key)
        dest = out / name
        dump_jsonl(dest, corrected)
        times = old_entry["smoke_seconds"]
        run_h = [(old_entry["load_seconds"] + len(corrected) * t) / 3600 for t in (min(times), max(times))]
        settings[key] = {"units": len(corrected), "plan_sha256": retrieval.sha256(dest),
                         "estimated_hours": run_h, "generation": old_entry["generation"],
                         "historical_plan_sha256": old_entry["plan_sha256"]}
    summary = {"gate_sha256": gate_sha, "models": settings, "total_reactions": len(audit),
               "eligible_reference_positive": sum(refs[rid] for rid in eligible),
               "eligible_no_match": sum(not refs[rid] for rid in eligible), "exchange_skipped": len(skipped),
               "total_local_requests": sum(item["units"] for item in settings.values()),
               "historical_paid_plan_sha256": historical["plan_sha256"], "execution_authorized": False}
    save(out / "manifest.json", summary)
    return summary


def verified_plan(primary, key, folder=HERE):
    """The only corrected-plan intake. Re-run REG-001 on SBML before returning units."""
    if key not in MODELS:
        raise ValueError("Unknown model")
    case, frame = reviewed_inputs(primary)
    base, old_requests, stored = load_plan(HERE.parent)
    manifest = read(folder / "manifest.json")
    path = folder / f"{key}_plan.jsonl.gz"
    require(path, manifest["models"][key]["plan_sha256"])
    gate = read(folder / "eligibility_gate.json")
    digest = gate.pop("sha256")
    if (grounded.digest(gate) != digest or digest != manifest["gate_sha256"] or gate["merged_reg001"] != COMMIT
            or gate["include_exchange_reactions"] is not False
            or gate["implementation_sha256_lf"] != code_identity()
            or gate["frozen_candidates_sha256"] != base["candidate_sha256"]):
        raise ValueError("SSX gate seal mismatch")
    for name, sha in gate["input_sha256"].items():
        require(case / "inputs" / name, sha)
    actual = gated_queries(case / "inputs" / NATIVE[1], frame)
    eligible, skips = eligible_evidence(actual, stored)
    if {rid: rec["candidate_sha256"] for rid, rec in eligible.items()} != gate["eligible"] or [
            r["reaction_id"] for r in skips] != gate["skipped"]:
        raise ValueError("SSX gate disagrees with current SBML")
    by_source = {r["execution_id"]: r for r in old_requests}
    old_path = HERE.parent / "local" / f"{key}_plan.jsonl.gz"
    require(old_path, manifest["models"][key]["historical_plan_sha256"])
    exact = requests_for(eligible, by_source, jsonl(old_path), digest, key)
    verified = list(jsonl(path))
    if exact != verified or len(verified) != manifest["models"][key]["units"]:
        raise ValueError("Plan differs from the eligible first repeat")
    return verified


def account(selector_rows, gate):
    """Separate selector denominators from full-pipeline accounting for one arm/model."""
    cases = [r["reaction_id"] for r in selector_rows]
    if len(cases) != len(set(cases)) or set(cases) != set(gate["eligible"]):
        raise ValueError("Expected one terminal selector outcome per eligible reaction")
    if any(r.get("outcome") == "exchange_skipped" for r in selector_rows):
        raise ValueError("SSX skips are not selector outcomes")
    count = sum(r["correct_outcome"] for r in selector_rows)
    skipped = len(gate["skipped"])
    return {"selector_n": len(cases), "selector_correct_outcomes": count,
            "pipeline_n": len(cases) + skipped, "exchange_skipped": skipped,
            "pipeline_correct_outcomes": count + skipped}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    opts = parser.parse_args()
    primary = opts.primary.resolve()
    print(build(primary))
    for key in MODELS:
        verified_plan(primary, key)

