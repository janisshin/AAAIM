"""Freeze a label-free selector request plan from verified T1 evidence."""
import argparse
from collections import Counter
import csv
import gzip
import json
import lzma
from math import ceil
from pathlib import Path
import pickle
import random
import sys

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
QUERY = HERE.parent / "query_simplification"
sys.path[:0] = [str(TREE), str(QUERY / "ablation")]
import numpy as np
import pandas as pd

from core.reaction import grounded, retrieval
from core.reaction.species_evidence import build_queries
from run_ablation import CASE, dump_jsonl, get_key, jsonl, read, require, save, without_chebi

ARMS = ("S0", "S1", "S2", "S3", "S4")
MODEL = "gpt-6.1-terra"
ENDPOINT = "https://api.openai.com/v1/responses"
CLARIFICATION = (" When abstaining, set abstain to true, predicted_kegg_id and selected_evidence_rank to null, "
                 "and supporting_evidence_ids to an empty list. Give a nonempty abstention_reason and "
                 "reasoning_summary. Abstain when the supplied evidence cannot distinguish the candidates.")
SOURCE = {"reaction_cvterm": "reaction annotation", "reaction_name": "explicit EC in reaction name",
          "reaction_id": "explicit EC in reaction identifier", "modifier_cvterm": "SBML modifier annotation",
          "enzyme_variable": "SBML associated species identifier"}
MAX_OUTPUT = 2048
SEED = 20261219
STANDARD = {"uncached_input": 1, "cached_input": .05, "write_30m": 1.25, "write_12h": 2.5, "output": 5}
PRICING = "https://developers.openai.com/api/docs/models/gpt-6.1-terra"


def target(row, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "S0":
        return row["query"]
    query = without_chebi(row["query"])
    enrichment = row["query_enrichment"]
    if arm in ("S2", "S3", "S4"):
        canon = {p["species_id"]: p["canonical"] for p in enrichment["participants"]
                 if p["canonical"] and p["stoichiometry"] is not None and not p["ambiguous"] and not p["conflict"]}
        if canon:
            names = [{"species": s, "name": without_chebi(retrieval.redact(n))} for s, n in sorted(canon.items())]
            query += "\nCanonical names from supplied species annotations\n" + compact(names)
    if arm in ("S3", "S4"):
        claims = {}
        for claim in enrichment["ec_claims"]:
            if not claim["eligible_assisted"] or claim["provenance"] == "confirmed_target_derived":
                continue
            source = claim["source"]
            role = "reaction" if source.startswith("reaction_") else claim["role_label"]
            ec = {"ec": claim["ec"], "source": SOURCE[source], "association": role}
            if role != "reaction":
                ec["species"] = without_chebi(retrieval.redact(claim["associated_id"]))
            claims[compact(ec)] = ec
        if claims:
            query += "\nReaction-associated EC support (historical origin unverified)\n" + compact(
                [claims[k] for k in sorted(claims)])
    return query


def compact(value):
    return grounded.canonical(value).decode("utf-8")


def payload(row, evidence, arm):
    body = grounded.provider_payload(target(row, arm), evidence, model=MODEL, reasoning_effort="low",
                                     max_output_tokens=MAX_OUTPUT)
    if arm == "S4":
        body["instructions"] += CLARIFICATION
    return body


def verify_phase(stage):
    phase = QUERY / "fine_tuning"
    frozen = phase / f"ranking_freeze_{stage}.json"
    require(frozen, read(phase / "ranking_freeze.json")[stage]["sha256"])
    record = read(frozen)
    for name, digest in record["sha256"].items():
        require(phase / name, digest)
    queries = list(jsonl(phase / "_artifacts" / f"{stage}_queries.jsonl.gz"))
    index = list(jsonl(phase / f"{stage}_ranking_index.jsonl.gz"))
    if [get_key(r) for r in queries] != [get_key(r) for r in index]:
        raise ValueError("T1 query order mismatch")
    return phase, queries, record


def evidence_for(catalog, ids, arrays, i):
    depth = retrieval.CONFIG["component_depth"]
    bm = [ids[j] for j in arrays["P1_bm25"][i, :depth]]
    dn = [ids[j] for j in arrays["T1_dense"][i, :depth]]
    records = retrieval.evidence_for(catalog, bm, dn)
    grounded.validate_evidence(records)
    if [e["kegg_id"] for e in records] != [ids[j] for j in arrays["T1_P1_rrf"][i, :10]]:
        raise ValueError("T1 fusion freeze mismatch")
    return records


def may_candidates(primary, catalog):
    phase, frozen, rank_meta = verify_phase("may")
    state = read(QUERY / "ablation/resource_manifest.json")
    case = primary / CASE
    for name, sha in state["native_input_sha256"].items():
        require(case / name, sha)
    species_file = case / "inputs/final_species.csv"
    model_file = case / "inputs/MaySershenTBME2016_reaction_assessment.xml"
    reviewed = pd.read_csv(species_file, dtype=str).fillna("")
    reviewed["annotation"] = reviewed.reaction_input_annotation.where(reviewed.reaction_input == "yes", "")
    model_rows = {r["reaction_id"]: r for r in build_queries(model_file, reviewed)}
    assert len(frozen) == len(model_rows) == 22
    emitted = []
    with np.load(phase / "_artifacts/may_rankings.npz", allow_pickle=False) as arrays:
        ids = arrays["ids"].tolist()
        assert ids == sorted(catalog)
        for i, f in enumerate(frozen):
            row = model_rows[f["reaction_id"]]
            bm25, dense = (row["query_enrichment"][k] for k in ("bm25_query", "dense_query"))
            assert row["query"] == f["equation_participants"]
            assert without_chebi(bm25) == f["P1_no_chebi"] and without_chebi(dense) == f["Q2_no_chebi"]
            ev = evidence_for(catalog, ids, arrays, i)
            emitted.append({**row, "evidence": ev, "candidate_sha256": grounded.digest(ev),
                            "model_id": f["model_id"]})
    return emitted, {"native_input_sha256": state["native_input_sha256"],
                     "chemical_resources": state["chemical_resources"], "retrieval": retrieval.CONFIG,
                     "encoder_identity": state["identity"], "document_matrix_sha256": state["matrix_sha256"],
                     "may_rank_sha256": rank_meta["sha256"]["_artifacts/may_rankings.npz"]}


def historical_calibration(primary):
    source = primary / CASE / "inputs/final_grounded_reaction_evidence.jsonl"
    records = [r for r in jsonl(source) if r.get("response", {}).get("usage")]
    if len(records) != 22:
        raise ValueError("Expected 22 historical records for planning calibration")
    usage = [r["response"]["usage"] for r in records]
    # Approximate the request shape with complete wire-body UTF-8 bytes. The
    # empirical ratio is for estimates only. Reservations use a separate bound.
    ratio = max(r["response"]["usage"]["input_tokens"] / len(grounded.canonical(r["provider_payload"])) for r in records)
    return {"source_sha256": retrieval.sha256(source), "request_count": len(records),
            "calibrated_max_tokens_per_wire_byte": ratio,
            "mean_output_tokens": ceil(sum(r["output_tokens"] for r in usage) / len(usage)),
            "observed_max_output": max(r["output_tokens"] for r in usage),
            "historical_model_ids": sorted({r["response"]["model"] for r in records}),
            "historical_statuses": dict(Counter(r["result"]["status"] for r in records))}


def estimate(body, calibration, extra_bytes=0):
    wire = len(grounded.canonical(body)) + extra_bytes
    estimated = ceil(wire * calibration["calibrated_max_tokens_per_wire_byte"])
    bound = wire + 1024
    return {"wire_bytes": wire, "estimated_input_tokens": estimated, "reserved_input_tokens": bound,
            "expected_micro_usd": estimated + 5 * calibration["mean_output_tokens"],
            "expected_with_30m_write_micro_usd": ceil(estimated * 1.25) + 5 * calibration["mean_output_tokens"],
            "pessimistic_micro_usd": ceil(bound * STANDARD["write_12h"]) + MAX_OUTPUT * STANDARD["output"]}


def make_plan(frozen, calibration):
    order = []
    randomizer = random.Random(SEED)
    for repeat in range(1, 4):
        cycle = [(row, arm) for row in frozen for arm in ARMS]
        randomizer.shuffle(cycle)
        for row, arm in cycle:
            body = payload(row, row["evidence"], arm)
            request_digest = grounded.digest(body)
            identity = {"experiment": "phase3e3-may-v1", "reaction_id": row["reaction_id"],
                        "arm": arm, "repeat": repeat, "payload_sha256": request_digest, "endpoint": ENDPOINT}
            order.append({**identity, "execution_id": grounded.digest(identity), "sequence": len(order) + 1,
                          "candidate_sha256": row["candidate_sha256"], "body": body, **estimate(body, calibration)})
    return order


def pilot_estimate(primary, catalog, calibration):
    phase, frozen, rank_meta = verify_phase("validation")
    sample = primary / "benchmark/phase3/pilot_sample.csv"
    with sample.open(encoding="utf-8-sig", newline="") as stream:
        pilot = {(r["model_id"], r["reaction_id"]): r["sample_id"] for r in csv.DictReader(stream)
                 if r["split"] == "validation"}
    assert len(pilot) == 163
    rows = []
    with np.load(phase / "_artifacts/validation_rankings.npz", allow_pickle=False) as arrays:
        ids = arrays["ids"].tolist()
        assert ids == sorted(catalog)
        for i, row in enumerate(frozen):
            if get_key(row) not in pilot:
                continue
            candidates = evidence_for(catalog, ids, arrays, i)
            base = {"query": row["equation_participants"]}
            s0 = payload(base, candidates, "S0")
            # The selected arm is unknown. Reserve for the complete proposed arm
            # using allowances scaled by visible participants and local EC text.
            participant_n = base["query"].count("[species=")
            ec_text = row["P1"].partition("\nReaction enzymes: ")[2]
            extra = 1024 + 512 * participant_n + 4 * len(ec_text.encode("utf-8"))
            for arm, additional in (("S0", 0), ("selected_arm_bound", extra)):
                rows.append({"sample_id": pilot[get_key(row)], "model_id": row["model_id"],
                             "reaction_id": row["reaction_id"], "arm": arm,
                             "candidate_sha256": grounded.digest(candidates), **estimate(s0, calibration, additional)})
    assert len(rows) == 326
    return rows, {"sample_sha256": retrieval.sha256(sample),
                  "ranking_sha256": rank_meta["sha256"]["_artifacts/validation_rankings.npz"]}


def write_csv(path, records, columns=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns or list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run(primary, out):
    out.mkdir(parents=True, exist_ok=True)
    catalog_path = TREE / "data/kegg/kegg_reaction_features.lzma"
    require(catalog_path, retrieval.CATALOG_SHA256)
    with lzma.open(catalog_path, "rb") as stream:
        catalog = pickle.load(stream)
    assert len(catalog) == 12312
    frozen, resources = may_candidates(primary, catalog)
    calibration = historical_calibration(primary)
    plan = make_plan(frozen, calibration)
    pilot, pilot_identity = pilot_estimate(primary, catalog, calibration)
    assert len(plan) == len({r["execution_id"] for r in plan}) == 330
    for row in frozen:
        s0 = grounded.provider_payload(row["query"], row["evidence"])
        assert s0 == payload(row, row["evidence"], "S0")
        suffix = s0["input"].split("\nEVIDENCE\n", 1)[1]
        assert all(payload(row, row["evidence"], arm)["input"].split("\nEVIDENCE\n", 1)[1] == suffix for arm in ARMS)
    ev_path, plan_path = (out / name for name in ("candidate_evidence.jsonl.gz", "request_plan.jsonl.gz"))
    dump_jsonl(ev_path, frozen)
    dump_jsonl(plan_path, plan)
    write_csv(out / "token_estimates.csv", [{k: v for k, v in row.items() if k != "body"} for row in plan])
    write_csv(out / "validation_followup_token_estimates.csv", pilot)
    save(out / "resource_manifest.json", {**resources, "pilot": pilot_identity, "historical_calibration": calibration})
    save(out / "candidate_freeze.json", {"sha256": retrieval.sha256(ev_path), "cases": len(frozen),
         "candidate_count_each": 10, "verified_parity": True,
         "case_digests": {row["reaction_id"]: row["candidate_sha256"] for row in frozen}})
    save(out / "experiment_config.json", {"arms": list(ARMS), "repeats": 3, "shuffle_seed": SEED,
         "model": MODEL, "endpoint": ENDPOINT, "reasoning_effort": "low", "service_tier": "default",
         "max_output_tokens": MAX_OUTPUT, "store": False, "tools": [], "max_attempts_per_unit": 1,
         "authorization_present": False, "held_out_accessed": False, "provider_attempts": 0})
    def totals(rows):
        summed = {k: sum(row[k] for row in rows) for k in rows[0]
                  if k.endswith("_micro_usd") or k.endswith("_tokens")}
        return {**summed, "units": len(rows), "suggested_cap_usd": ceil(summed["pessimistic_micro_usd"] / 1e6)}
    manifest = {"plan_sha256": retrieval.sha256(plan_path), "candidate_sha256": retrieval.sha256(ev_path),
                "may": totals(plan), "pilot_planning_only": totals(pilot), "pricing_source": PRICING,
                "rates_usd_per_million": STANDARD, "authorization_present": False,
                "max_attempts_per_unit": 1, "distinct_payloads": len({r["payload_sha256"] for r in plan})}
    save(out / "request_plan_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("--output", type=Path, default=HERE)
    a = p.parse_args()
    run(a.primary.resolve(), a.output.resolve())

