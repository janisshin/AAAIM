"""Verify frozen retrieval; produce reference-free coverage and tokenizer-only sizing."""
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

from audit_normalization import check, load_json
from local_qwen import MODEL, manifests, offline, snapshot_path, species_messages
from prompt9_retrieval import (APPROVAL, FROZEN, PROOF, REPO, RETRIEVED, REVIEW, RUN, S001, SEAL,
                               algorithm, protected_inputs, routes, verify_candidates)
from runner import MODEL_SHA256, digest, file_sha, validate, write_new


def frozen_data():
    proof = load_json(PROOF)
    frozen, retrieved = load_json(FROZEN), load_json(RETRIEVED)
    alg = algorithm()
    data = validate(frozen, "species_frozen", MODEL_SHA256, alg)
    check(data == validate(retrieved, "species_retrieval", MODEL_SHA256, alg)
          and frozen["parent_sha256"] == retrieved["sha256"] == proof["retrieval_sha256"]
          and retrieved["parent_sha256"] == SEAL
          and frozen["sha256"] == proof["frozen_sha256"] and file_sha(FROZEN) == proof["file_sha256"]
          and file_sha(REVIEW) == proof["review_sha256"], "Candidate freeze or review differs from sealed run")
    signed = load_json(APPROVAL)
    check(signed["approved"] is True and digest(signed["contract"]) == signed["contract_sha256"]
          == data["execution"]["approval_sha256"] == proof["approval_sha256"]
          and signed["contract"]["normalization_sha256"] == SEAL
          and signed["contract"]["resources"] == data["resources"]
          and signed["contract"]["config"] == data["config"], "Frozen retrieval approval mismatch")
    verify_candidates(data)
    return frozen, data, proof


def fraction(num, den):
    return {"n": num, "denominator": den, "percent": round(100*num/den, 2) if den else None}


def coverage(rows):
    valid = sum(r["candidate_count"] > 0 for r in rows)
    attempted = sum(r["attempted_database"] is not None for r in rows)
    check(valid <= attempted, "Candidates without an actual retrieval route")
    counts = Counter(r["status"] for r in rows)
    return {"species": len(rows), "species_with_supported_route": attempted, "attempted": attempted,
            "with_candidates": valid, "without_candidates": len(rows)-valid,
            "primary_route_taxonomy_blocked": sum(r["primary_blocked"] for r in rows),
            "any_route_taxonomy_blocked": sum(bool(r["taxonomy_blocks"]) for r in rows),
            "alternative_used": sum(r["alternative_used"] for r in rows),
            "taxonomy_blocked_without_candidates": counts["taxonomy_blocked"],
            "attempted_no_candidates_without_primary_block": counts["attempted_no_candidates"],
            "attempted_no_candidates_all": attempted-valid,
            "unknown_classification": counts["unknown_classification"],
            "unsupported_other": counts["unsupported_other"], "operational_failures": 0,
            "all_coverage": fraction(valid, len(rows)), "conditional_coverage": fraction(valid, attempted),
            "candidate_counts": dict(sorted(Counter(r["candidate_count"] for r in rows).items()))}


class PromptCaptured(BaseException):
    """Leave the production ranker at its first provider boundary, before any selection."""


def rank_size(data, n_return):
    import pandas as pd
    from production_adapter import ProductionAPI
    from transformers import AutoTokenizer

    api = ProductionAPI(REPO)
    manifest, runtime = manifests()
    path = snapshot_path(REPO)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        check(file_sha(path / name) == manifest["files"][name]["sha256"], "Tokenizer fingerprint drift")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    check(hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() == manifest["chat_template_sha256"],
          "Unexpected Qwen chat template")
    kwargs = {}
    events, requested, records = [], [], []
    frame = pd.DataFrame(data["rows"])
    context = api.w._species_ranking_context

    def observe(sid, sub):
        requested.append(sid)
        return context(sid, sub)

    def capture(prompt, **options):
        kwargs.update(options, prompt=prompt)
        raise PromptCaptured

    cfg = {"output_limit": 4096, "max_total": runtime["inference"]["max_total_tokens"], "n_return": n_return}
    with patch.object(api.w, "query_llm", capture), patch.object(api.w, "_species_ranking_context", observe):
        try:
            api.w.rank_species_annotations_with_llm(
                str(S001), frame, llm_model=MODEL, n_return=n_return,
                model_notes=api.info.extract_model_info(str(S001), data["normalization"]["population"], "auto").get("model_notes", ""),
                validation=True, source_fidelity=True, validation_events=events, max_completion_tokens=cfg["output_limit"])
        except PromptCaptured:
            pass
    source_exact = {r["species_id"] for r in events if r["kind"] == "source_exact_match_selected"}
    for sid, sub in api.w._ranking_units(frame):
        choices = len(api.w._build_species_annotation_choices(sub).splitlines())
        status = ("no_candidates" if not choices else "rank" if sid in requested else
                  "source_exact_bypass" if sid in source_exact else "count_bypass")
        check(status != "count_bypass" or choices <= n_return, "Unexplained ranking bypass")
        records.append({"unit": sid, "choices": choices, "status": status})
    statuses = Counter(r["status"] for r in records)
    cap = sum(1 if r["status"] == "source_exact_bypass" else min(r["choices"], n_return) for r in records)
    counts = {k: statuses[k] for k in ("rank", "no_candidates", "source_exact_bypass", "count_bypass")}
    check(len(records) == 101 and statuses["rank"] == len(requested) and bool(kwargs) == bool(requested), "Rank sizing coverage")
    stats = cfg | {"unit_counts": counts, "maximum_hypothetical_selected_identities": cap,
                   "identity_batches_upper_bound": ceil(cap/20), "qualifier_batches_upper_bound": ceil(cap/30)}
    if not kwargs:
        return stats, {"units": records}
    limit = kwargs["max_completion_tokens"]
    messages = species_messages(kwargs["prompt"], kwargs.get("developer_prompt"), kwargs["entity_type"], api.llm.get_system_prompt)
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    count = len(tokenizer.encode(rendered, add_special_tokens=False, truncation=False))
    schema = kwargs["response_format"]["json_schema"]["schema"]
    return stats | {"input_tokens": count, "max_output_tokens": limit, "full_budget": count+limit,
                    "fits": count+limit <= cfg["max_total"], "remaining_output_capacity": cfg["max_total"]-count,
                    "messages_sha256": digest(messages), "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                    "schema_sha256": digest(schema),
                    "ranked_choice_lines": sum(r["choices"] for r in records if r["status"] == "rank")}, {
                        "rendered": rendered, "messages": messages, "schema": schema, "units": records}


def main():
    import libsbml

    if sys.argv[1:] not in ([], ["--write-private"]):
        raise SystemExit("Use --write-private to export prompt and route review under the ignored run")
    sys.path.insert(0, str(REPO))
    before = protected_inputs()
    try:
        with offline():
            frozen, data, proof = frozen_data()
            status = routes(data)
            by_type = {key: coverage([r for r in status.values() if r["predicted_type"] == key])
                       for key in ("chemical", "protein", "gene", "complex", "unknown")}
            labels = defaultdict(list)
            for row in data["rows"]:
                if row.get("annotation"):
                    labels[row["id"]].append(row)
            competing = {sid: records for sid, records in labels.items() if len(records) > 1}
            leads = {sid: records for sid, records in competing.items()
                     if sum(r["match_score"] == records[0]["match_score"] for r in records) > 1}
            document = libsbml.readSBMLFromFile(str(S001))
            sides = [{ref.getSpecies() for ref in [*rxn.getListOfReactants(), *rxn.getListOfProducts()]}
                     for rxn in document.getModel().getListOfReactions()]
            check(len(sides) == 94, "S001 reaction coverage")
            phase3 = {"all_reactions": len(sides), "participant_scope": "reactants/products (not modifiers)"}
            for group, key in (("normalization_type", "predicted_type"), ("effective_retrieval_type", "effective_type")):
                available = {sid for sid, r in status.items() if r[key] == "chemical" and r["candidate_count"]}
                missing = {sid for sid, r in status.items() if r[key] == "chemical" and not r["candidate_count"]}
                blocked = {sid for sid, r in status.items() if r["primary_blocked"]}
                phase3[group] = {"chemical_with_candidates": len(available), "chemical_without_candidates": len(missing),
                                 "reactions_with_candidates": sum(bool(side & available) for side in sides),
                                 "reactions_with_chemicals_without_candidates": sum(bool(side & missing) for side in sides),
                                 "reactions_with_taxonomy_blocked_primary_participants": sum(bool(side & blocked) for side in sides),
                                 "reactions_without_potential_chemical_candidates": sum(not(side & available) for side in sides)}
            sizes = [rank_size(data, n) for n in (1, 3)]
            normalized_files = {Path(p).as_posix(): v for p, v in data["resources"]["files"].items()}
            if sys.argv[1:]:
                write_new(RUN / "selection-prompts.private.json", [pair[1] for pair in sizes])
                write_new(RUN / "route-limitations.private.json", {"routes": status, "multiple_candidates": competing,
                          "leading_score_ties": sorted(leads), "validation_events": data["events"]})
            result = {"freeze": proof, "config": data["config"], "primary_normalization_seal": SEAL,
                      "algorithm_sha256": frozen["algorithm_sha256"], "source_sha256": MODEL_SHA256,
                      "coverage": {"overall": coverage(list(status.values())), "by_predicted_type": by_type},
                      "eligibility_notes": {"multiple_candidates": len(competing), "leading_score_ties": len(leads),
                                            "candidate_rows": sum(len(r) for r in labels.values()),
                                            "validation_events": dict(sorted(Counter(x["kind"] for x in data["events"]).items()))},
                      "candidate_files_used": {p: normalized_files[p] for p in data["execution"]["files_opened"]},
                      "resource_inventory_digest": digest(data["resources"]),
                      "inventory_counts": dict(Counter(p.split("/")[1] for p in normalized_files)),
                      "versions": data["resources"]["versions"], "reaction_handoff_potential": phase3,
                      "selection_planning_only": [pair[0] for pair in sizes]}
            print(json.dumps(result, indent=2))
    finally:
        check(protected_inputs() == before, "Protected normalization or audit artifact changed")
        frozen_data()


if __name__ == "__main__":
    main()
