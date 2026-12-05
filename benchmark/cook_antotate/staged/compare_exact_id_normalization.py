"""Offline paired comparison. Public aggregate to stdout; row details stay local."""
from collections import Counter
import csv
import json
from statistics import mean, median
import sys

from exact_id_normalization import HERE, MANIFEST, MODEL_SHA256, OUT, ROOT, RUN, SEAL, SOURCE, protected
from audit_normalization import check, load_json
from runner import digest, file_sha, validate, write_new


def rate(n, total):
    return {"n": n, "denominator": total, "percent": round(n * 100 / total, 2) if total else None}


def summarize(path, payload, manifest=None):
    baseline = manifest is None
    journal = [json.loads(line) for line in path.with_suffix(".journal.jsonl").read_text(encoding="utf-8").splitlines()]
    loads = next(r for r in journal if r["event"] == "load_complete")
    start = next(r for r in journal if r["event"] == "load_start")
    finish = journal[-1]
    check(finish["event"] == "frozen" and finish["sha256"] == load_json(path)["sha256"], "Run is not frozen")
    if not baseline:
        check(finish["file_sha256"] == file_sha(path), "Experiment serialized checksum mismatch")
        check(finish["csv_sha256"] == file_sha(path.with_suffix(".species.csv")), "Experiment CSV mismatch")
        started = next(r for r in journal if r["event"] == "run_start")
        check(started["approval_contract_sha256"] == payload["experiment_approval_sha256"]
              and started["manifest_sha256"] == digest(manifest), "Manifest or approval mismatch")
    with path.with_suffix(".species.csv").open(newline="", encoding="utf-8-sig") as src:
        rows = list(csv.DictReader(src))
    check([r["id"] for r in rows] == payload["population"], "Review CSV does not preserve population")
    for row in rows:
        retained = payload["entities"][row["id"]]
        check(all((json.loads(v) if k in {"names", "components"} else v) == retained[k]
                  for k, v in row.items() if k != "id"), "CSV differs from sealed rows")
    local = {t["attempt"]: t for t in payload["local_attempts"]}
    complete = {t["attempt"]: t for t in journal if t["event"] == "attempt_complete"}
    check(local.keys() == complete.keys() and all(all(local[i][k] == v for k, v in r.items() if k != "event")
                                                 for i, r in complete.items()), "Attempt journal mismatch")
    proof = {t["attempt"]: t for t in journal if t["event"] == "exact_id_validation"}
    if not baseline:
        check(proof.keys() == local.keys() and all(all(local[i][k] == v for k, v in r.items() if k != "event")
                                                 for i, r in proof.items()), "Exact-ID validation journal mismatch")
    attempts, raw = [], {}
    for batch in (r for r in journal if r["event"] == "normalization_batch"):
        n = batch["batch"]
        expected = payload["chunks"][n-1]["ids"]
        for i, (ix, evt) in enumerate(zip(batch["attempts"], batch["validation_events"], strict=True)):
            step = local[ix]
            accepted = evt["kind"] == "structured_output_valid"
            structural = step["schema_status"] == "valid"
            ids = None
            if structural:
                entities = json.loads(step["raw"])["entities"]
                ids = [r["id"] for r in entities]
                if accepted:
                    raw.update({r["id"]: r for r in entities})
            observed = set(ids or [])
            if not baseline:
                strong = manifest["batches"][n-1]
                check(step["schema_sha256"] == strong["schema_sha256"] and step["batch"] == n
                      and step["repair"] == bool(i), "Attempt does not match approved batch/schema")
                if not i:
                    check((step["messages_sha256"], step["rendered_sha256"], step["usage"]["input_tokens"]) ==
                          (strong["messages_sha256"], strong["rendered_sha256"], strong["input_tokens"]),
                          "Executed initial prompt differs from approved render")
                if structural:
                    check(ids == expected and step["original_schema_status"] == "valid", "Exact-ID enforcement mismatch")
            attempts.append({"batch": n, "repair": bool(i), "stop": step["stop"], "schema_valid": structural,
                             "original_schema_valid": (structural if baseline else step["original_schema_status"] == "valid"),
                             "semantic_valid": accepted,
                             "missing": len(set(expected) - observed) if ids is not None else None,
                             "unexpected": len(observed - set(expected)) if ids is not None else None,
                             "duplicated": sum(n > 1 for n in Counter(ids).values()) if ids is not None else None,
                             "exact_id_set_once": (observed == set(expected) and len(ids) == len(expected)) if ids is not None else None,
                             "ordered_exact_ids": ids == expected if ids is not None else None,
                             "input": step["usage"].get("input_tokens", 0), "output": step["usage"].get("output_tokens", 0),
                             **{k: round(step[k], 4) if step.get(k) is not None else None for k in (
                                 "grammar_seconds", "prefill_seconds", "decode_seconds", "generation_seconds", "seconds")},
                             **{k: round(step.get("memory_after", {}).get(k, 0), 2) for k in ("peak_allocated", "peak_reserved")},
                             "free_before_mib": round(step["memory_before"]["free"], 2) if "memory_before" in step else None,
                             "free_after_mib": round(step["memory_after"]["free"], 2) if "memory_after" in step else None})
    check(len(attempts) == len(local) and len(payload["chunks"]) == 5, "Incomplete attempt accounting")
    kept = {sid: r for sid, r in payload["entities"].items() if r["normalization_status"] == "normalized"}
    check(set(raw) == set(kept), "Raw accepted prediction accounting")
    types = Counter(r["entity_type"] for r in kept.values())
    return {
        "species": len(payload["population"]), "initial_batches": 5, "attempts": attempts,
        "input_tokens": sum(r["input"] for r in attempts), "output_tokens": sum(r["output"] for r in attempts),
        "schema_valid": rate(sum(r["schema_valid"] for r in attempts), len(attempts)),
        "semantic_initial": rate(sum(r["semantic_valid"] and not r["repair"] for r in attempts), 5),
        "semantic_all_attempts": rate(sum(r["semantic_valid"] for r in attempts), len(attempts)),
        "post_repair_batches_accepted": rate(sum(r["status"] == "normalized" for r in payload["chunks"]), 5),
        "initial_accepted_coverage": rate(sum(len(c["ids"]) for c, a in
            zip(payload["chunks"], [x for x in attempts if not x["repair"]], strict=True) if a["semantic_valid"]), 101),
        "post_repair_accepted_coverage": rate(len(kept), 101),
        "known_type_coverage": rate(len(kept) - types["unknown"], 101),
        "failed_rows": 101 - len(kept), "accepted_types": {t: types[t] for t in ("chemical", "protein", "gene", "complex", "unknown")},
        "repairs": sum(r["repair"] for r in attempts), "incomplete": sum(r["stop"] == "length" for r in attempts),
        "operational": sum(r["stop"] not in {"length", "eos"} for r in attempts),
        "initial_id_compliance": rate(sum(r["ordered_exact_ids"] is True and not r["repair"] for r in attempts),
                                      sum(r["ordered_exact_ids"] is not None and not r["repair"] for r in attempts)),
        "all_id_compliance": rate(sum(r["ordered_exact_ids"] is True for r in attempts),
                                  sum(r["ordered_exact_ids"] is not None for r in attempts)),
        "all_unordered_exact_id_compliance": rate(sum(r["exact_id_set_once"] is True for r in attempts),
                                                sum(r["exact_id_set_once"] is not None for r in attempts)),
        "id_error_totals_completed": {k: sum(r[k] or 0 for r in attempts) for k in ("missing", "unexpected", "duplicated")},
        "peak_allocated_mib": max(r["peak_allocated"] for r in attempts),
        "peak_reserved_mib": max(r["peak_reserved"] for r in attempts),
        "load_seconds": round(loads["seconds"], 3), "load_free_before_mib": round(start["memory"]["free"], 2),
        "load_free_after_mib": round(loads["memory"]["free"], 2),
        "wall_seconds": 868 if baseline else round(finish["wall_seconds"], 3),
    }, raw


def agreement(old, new, old_raw, new_raw):
    def scrub(name):
        return " ".join(name.casefold().split()) if name is not None else None

    def components(values):
        return sorted((kind, sorted(set(names))) for kind, names in values)

    paired = []
    for sid, a in old.items():
        if a["normalization_status"] != "normalized":
            continue
        b = new[sid]
        accepted = b["normalization_status"] == "normalized"
        row = {"id": sid, "experiment_accepted": accepted}
        if accepted:
            p, q = (a["names"] or [None])[0], (b["names"] or [None])[0]
            x, y = set(a["names"]), set(b["names"])
            ca, cb = components(a["components"]), components(b["components"])
            row |= {"raw_type_equal": old_raw[sid]["entity_type"] == new_raw[sid]["entity_type"],
                    "effective_type_equal": a["entity_type"] == b["entity_type"],
                    "primary_equal": p == q, "primary_case_space_equal": scrub(p) == scrub(q),
                    "exact_synonyms_equal": x == y, "shares_synonym": bool(x & y),
                    "synonym_jaccard": len(x & y) / len(x | y) if x | y else 1.0,
                    "components_equal": ca == cb, "has_components": bool(ca or cb),
                    "type_transition": [a["entity_type"], b["entity_type"]],
                    "baseline_primary": p, "experiment_primary": q,
                    "baseline_names": a["names"], "experiment_names": b["names"],
                    "baseline_components": ca, "experiment_components": cb}
        paired.append(row)
    joint = [r for r in paired if r["experiment_accepted"]]
    component_rows = [r for r in joint if r["has_components"]]
    scores = [r["synonym_jaccard"] for r in joint]
    transitions = Counter(" -> ".join(r["type_transition"]) for r in joint)
    rescued = [r for sid, r in new.items() if old[sid]["normalization_status"] == "failed"
               and r["normalization_status"] == "normalized"]
    return {
        "both_accepted": rate(len(joint), len(paired)), "baseline_only": len(paired) - len(joint),
        **{k: rate(sum(r[k] for r in joint), len(joint)) for k in
           ("raw_type_equal", "effective_type_equal", "primary_equal", "primary_case_space_equal", "exact_synonyms_equal")},
        "component_agreement": rate(sum(r["components_equal"] for r in component_rows), len(component_rows)),
        "synonym_overlap_nonempty": rate(sum(r["shares_synonym"] for r in joint), len(joint)),
        "synonym_jaccard_mean": round(mean(scores), 4) if scores else None,
        "synonym_jaccard_median": round(median(scores), 4) if scores else None,
        "effective_type_transitions": dict(sorted(transitions.items())),
        "known_to_unknown": sum(a != "unknown" and b == "unknown" for a, b in
                                (r["type_transition"] for r in joint)),
        "unknown_to_known": sum(a == "unknown" and b != "unknown" for a, b in
                                (r["type_transition"] for r in joint)),
        "formerly_failed_now_accepted": rate(len(rescued), 50),
        "formerly_failed_now_known": rate(sum(r["entity_type"] != "unknown" for r in rescued), 50),
    }, paired


def main():
    import libsbml

    if sys.argv[1:] not in ([], ["--write-private"]):
        raise SystemExit("Run without arguments for aggregate stdout; --write-private also saves row details locally")
    before = protected()
    try:
        algorithm = digest(load_json(HERE / "algorithm_manifest.json"))
        basepath = ROOT / f"{RUN}.json"
        basefile, experiment = load_json(basepath), load_json(OUT)
        old, new = [validate(f, "normalization", MODEL_SHA256, algorithm) for f in (basefile, experiment)]
        check(basefile["sha256"] == new["comparison_baseline_seal"] == SEAL
              and new["experiment_manifest_sha256"] == digest(load_json(MANIFEST))
              and new["config"] == old["config"]
              and new["population"] == old["population"], "Comparison lineage mismatch")
        b, old_raw = summarize(basepath, old)
        e, new_raw = summarize(OUT, new, load_json(MANIFEST))
        pairs, detail = agreement(old["entities"], new["entities"], old_raw, new_raw)
        paired_chunks = [(a, b) for a, b in zip(old["chunks"], new["chunks"], strict=True)
                         if a["status"] == b["status"] == "normalized"]
        pairs["byte_identical_accepted_responses"] = rate(
            sum(a["response"]["content"] == b["response"]["content"] for a, b in paired_chunks), len(paired_chunks))
        model = libsbml.readSBMLFromFile(str(SOURCE)).getModel()
        sides = [{ref.getSpecies() for ref in [*rxn.getListOfReactants(), *rxn.getListOfProducts()]}
                 for rxn in model.getListOfReactions()]
        check(len(sides) == 94, "S001 reaction population mismatch")
        for stats, run in ((b, old), (e, new)):
            failures = {sid for sid, r in run["entities"].items() if r["normalization_status"] == "failed"}
            unknown = {sid for sid, r in run["entities"].items() if r["entity_type"] == "unknown"}
            stats["reaction_exposure"] = {"represented": len(sides),
                "with_failed_participant": sum(bool(side & failures) for side in sides),
                "with_any_unknown_participant": sum(bool(side & unknown) for side in sides)}
        if sys.argv[1:]:
            write_new(OUT.with_suffix(".paired-private.json"), detail)
        print(json.dumps({"baseline": b, "exact_id": e, "agreement": pairs,
             "baseline_seal": SEAL, "experiment_seal": experiment["sha256"], "experiment_file_sha256": file_sha(OUT),
             "experiment_csv_sha256": file_sha(OUT.with_suffix(".species.csv"))}, indent=2))
    finally:
        check(protected() == before, "Protected baseline changed during comparison")


if __name__ == "__main__":
    main()
