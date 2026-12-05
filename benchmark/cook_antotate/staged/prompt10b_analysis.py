"""Publishable aggregates for a completed Prompt 10B run; never print row-level data."""
from collections import Counter, defaultdict
import json

from audit_normalization import check, load_json
from prompt9_analysis import fraction
from prompt10b_identity import APPROVAL, MANIFEST, OUT, PARENT, RUN, S001, verify_inputs
from runner import MODEL_SHA256, digest, file_sha, validate

SUPPORTED = {"deterministic_clear_label_supported", "llm_supported"}
INVALID = {"invalid_or_incomplete", "operational_failure", "repair_context_blocked"}


def summary(rows):
    rows = list(rows)
    n = len(rows)
    counts = Counter(r["identity_provenance"] for r in rows)
    supported = sum(counts[k] for k in SUPPORTED)
    unresolved = sum(r["identity_status"] == "unresolved" for r in rows)
    return {"n": n, "support": fraction(supported, n), "unresolved": fraction(unresolved, n),
            "explicit_llm_unresolved": counts["explicit_llm_unresolved"],
            "deterministically_unresolved_or_excluded": counts["deterministic_unresolved_or_excluded"],
            "invalid_or_failed": sum(counts[k] for k in INVALID),
            "by_provenance": dict(sorted(counts.items()))}


def reaction_availability(rows):
    import libsbml

    doc = libsbml.readSBMLFromFile(str(S001))
    model = doc.getModel()
    check(model is not None, "Missing S001 model")
    sides = [{ref.getSpecies() for ref in [*rxn.getListOfReactants(), *rxn.getListOfProducts()]}
             for rxn in model.getListOfReactions()]
    check(len(sides) == 94 and set().union(*sides) <= rows.keys(), "S001 reaction coverage")
    report = {"all_reactions": len(sides), "participant_scope": "reactants/products (not modifiers)"}
    for label, field in (("normalization_type", "predicted_type"), ("effective_retrieval_type", "effective_type")):
        chemical = {i: r for i, r in rows.items() if r[field] == "chemical"}
        supported = {i for i, r in chemical.items() if r["eligible_for_qualifier"]}
        unresolved = {i for i, r in chemical.items() if r["provisional_candidate"] and i not in supported}
        missing = chemical.keys() - supported - unresolved
        report[label] = {"chemical_supported": len(supported), "chemical_unresolved_provisional": len(unresolved),
                         "chemical_no_provisional": len(missing),
                         "reactions_with_supported_chemical": sum(bool(r & supported) for r in sides),
                         "reactions_with_unresolved_provisional_chemical": sum(bool(r & unresolved) for r in sides),
                         "reactions_with_unresolved_or_missing_chemical": sum(bool(r & (unresolved | missing)) for r in sides),
                         "reactions_without_supported_chemical": sum(not (r & supported) for r in sides)}
    return report


def attempts(result, journal, proof):
    generated = {a["attempt"]: a for a in result["generation_attempts"]}
    by_attempt = []
    for p in result["logical_attempts"]:
        a = generated.get(p["generation_attempt"], {})
        usage = a.get("usage", {})
        out = usage.get("output_tokens")
        # Allowlist fields; raw content and operational error messages stay private.
        by_attempt.append(p | {
            "output_tokens": out, "actual_total_tokens": p["input_tokens"] + out if out is not None else None,
            "exact_ordered_ids": p.get("strengthened_valid"),
            **{key: a.get(key) for key in ("prefill_seconds", "decode_seconds", "generation_seconds", "seconds",
                                          "memory_before", "memory_after")}})
    load = next((e for e in journal if e["event"] == "load_complete"), {})
    summary = {"initial_generated": sum(not r["repair"] and r["generation_attempt"] is not None for r in by_attempt),
               "repairs_generated": sum(r["repair"] and r["generation_attempt"] is not None for r in by_attempt),
               "input_tokens": sum(a["usage"].get("input_tokens", 0) for a in generated.values()),
               "output_tokens": sum(a["usage"].get("output_tokens", 0) for a in generated.values()),
               "load_seconds": load.get("seconds"), "end_to_end_wall_seconds": proof["wall_seconds"],
               "exact_id_compliance_completed": fraction(sum(p.get("strengthened_valid") is True for p in by_attempt),
                                                         sum(p["outcome"] == "eos" for p in by_attempt)),
               "context_blocked_repairs": sum(p["outcome"] == "repair_context_blocked" for p in by_attempt),
               "operational_failures": sum(a["stop"] not in {"length", "eos"} for a in generated.values())}
    for metric in ("peak_allocated", "peak_reserved"):
        summary[f"{metric}_mib"] = max((a["memory_after"][metric] for a in generated.values()
                                         if "memory_after" in a), default=None)
    return {"aggregate": summary, "by_attempt": by_attempt}


def analyze():
    frozen, ranked, _ = verify_inputs()
    ranked_rows = ranked["entities"]
    approval, config = load_json(APPROVAL), load_json(MANIFEST)
    artifact, proof = load_json(OUT), load_json(RUN / "freeze-proof.json")
    result = validate(artifact, "species_identity_supported_provisional", MODEL_SHA256, config["algorithm_sha256"])
    check(artifact["parent_sha256"] == PARENT and artifact["sha256"] == proof["canonical_seal"]
          and file_sha(OUT) == proof["serialized_sha256"]
          and file_sha(RUN / "identity-review.csv") == proof["review_sha256"], "Identity freeze lineage")
    check(approval["approved"] is True and config == approval["contract"] and
          digest(config) == approval["contract_sha256"] == result["approval_sha256"], "Identity approval lineage")
    check(all(file_sha(MANIFEST.parent / p) == want for p, want in config["code_sha256"].items()),
          "Identity implementation fingerprints")
    rows = result["entities"]
    check(list(rows) == result["population"] == ranked["population"], "Identity population lineage")
    for sid, row in rows.items():
        prior = ranked_rows[sid]
        check(row["provisional_candidate"] == prior["provisional_candidate"]
              and row["selection_origin"] == prior["origin"]
              and row["predicted_type"] == prior["predicted_type"]
              and row["effective_type"] == prior["effective_type"], "Identity changed frozen provisional selection")
    journal = [json.loads(line) for line in (RUN / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    check([{k: v for k, v in j.items() if k != "event"} for j in journal if j["event"] == "attempt_complete"]
          == result["generation_attempts"] and journal[-1] == {"event": "identity_frozen", **proof}, "Identity journal")
    provisional = {i: r for i, r in rows.items() if r["provisional_candidate"]}
    origins = {k: summary(r for r in rows.values() if r["selection_origin"] == k)
               for k in sorted({r["selection_origin"] for r in rows.values()})}
    scores = defaultdict(list)
    for r in frozen["rows"]:
        if r.get("annotation"):
            scores[r["id"]].append(r["match_score"])
    ties = {sid for sid, values in scores.items() if values.count(values[0]) > 1}
    by_rank = {rank: summary(r for r in provisional.values() if r["original_retrieval_rank"] == rank)
               for rank in sorted({r["original_retrieval_rank"] for r in provisional.values()})}
    return {
        "freeze": proof, "all_species": summary(rows.values()), "provisional": summary(provisional.values()),
        "modeled": summary(r for r in provisional.values() if r["batch"] is not None),
        "deterministic": summary(r for r in provisional.values() if r["batch"] is None),
        "eligible_for_qualifier": sum(r["eligible_for_qualifier"] for r in rows.values()),
        "by_selection_origin": origins, "by_rank": by_rank,
        "first_rank": summary(r for r in provisional.values() if r["original_retrieval_rank"] == 1),
        "alternative_rank": summary(r for r in provisional.values() if r["original_retrieval_rank"] != 1),
        "top_score_tied": summary(r for i, r in provisional.items() if i in ties),
        "other_score_lists": summary(r for i, r in provisional.items() if i not in ties),
        "performance": attempts(result, journal, proof), "reaction_incidence": reaction_availability(rows),
    }


if __name__ == "__main__":
    if not OUT.exists():
        raise SystemExit("No completed Prompt 10B freeze to analyze.")
    print(json.dumps(analyze(), indent=2))
