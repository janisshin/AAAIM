"""Verify provisional ranking; size identity-support prompts using local fixtures."""
from collections import Counter, defaultdict
from hashlib import sha256
import csv
import json
import sys
from unittest.mock import patch

from audit_normalization import check, load_json
from local_qwen import MODEL, manifests, offline, snapshot_path, species_messages
from prompt9_analysis import frozen_data, fraction
from prompt10a_rank import APPROVAL, FILENAME, FREEZE_SEAL, MANIFEST, REPO, RUN, S001, protected
from runner import HERE, MODEL_SHA256, digest, file_sha, validate, write_new

PRIOR_EVAL = HERE / "_runs/prompt9-species-primary/evaluation-only"
PRIOR_EVAL_SHA = {
    "adjudication.pending.json": "183141b0b520ce44dfecb5f08e9270292d6869e0d389274f00a9b055feefbc6a",
    "candidate-comparisons.private.json": "a4e19a83addbf24423ff3b88c9f7b2d3a08d9c925c65dcf394fa38df31632d8d",
    "mapping-review.private.csv": "2aee6a4ad687fb47b996ceb30312c724dd4c8a65eef7360df7e5961c151284c7",
    "mapping-review.private.json": "d262a048554485699d56fe847161e4e62c73a630ad08523e17eba3d44990ded2",
}


def verify_prior_evaluation():
    check(all(file_sha(PRIOR_EVAL / p) == want for p, want in PRIOR_EVAL_SHA.items()), "Prior evaluation artifact drift")


def verified():
    frozen, data, _ = frozen_data()
    artifact = load_json(FILENAME)
    ranked = validate(artifact, "species_ranked_provisional", MODEL_SHA256, frozen["algorithm_sha256"])
    proof = load_json(RUN / "freeze-proof.json")
    review = RUN / "ranking-review.csv"
    approved = load_json(APPROVAL)
    check(artifact["parent_sha256"] == FREEZE_SEAL == frozen["sha256"]
          and artifact["sha256"] == proof["canonical_seal"] and file_sha(FILENAME) == proof["serialized_sha256"]
          and file_sha(review) == proof["review_sha256"], "Provisional ranking artifact fingerprint drift")
    check(approved["approved"] is True and approved["contract"] == load_json(MANIFEST)
          and digest(approved["contract"]) == approved["contract_sha256"] == ranked["approval_sha256"],
          "Ranking approval mismatch")
    check(all(file_sha(HERE / p) == want for p, want in approved["contract"]["code_sha256"].items()),
          "Ranking code fingerprint drift")
    check(ranked["population"] == data["normalization"]["population"] == list(ranked["entities"])
          and len(ranked["population"]) == 101, "Missing/reordered species")
    journal = [json.loads(line) for line in (RUN / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    check([{k: v for k, v in j.items() if k != "event"} for j in journal if j["event"] == "attempt_complete"]
          == ranked["generation_attempts"], "Raw journal mismatch")
    check([{k: v for k, v in j.items() if k != "event"} for j in journal
           if j["event"] in {"ranking_structural_validation", "generation_blocked"}] == ranked["logical_attempts"],
          "Attempt proofs differ from journal")
    check(journal[-1] == {"event": "ranking_frozen", **proof}, "Final freeze journal differs")
    with review.open(encoding="utf-8-sig", newline="") as src:
        check([r["id"] for r in csv.DictReader(src)] == ranked["population"], "Review population drift")
    return data, ranked, proof, journal


def rank_summary(data, ranked, proof, journal):
    rows = ranked["entities"]
    frozen = defaultdict(list)
    for r in data["rows"]:
        if r.get("annotation"):
            frozen[r["id"]].append(r)
    check(sum(map(len, frozen.values())) == 160, "Frozen candidate inventory mismatch")
    chosen = []
    tie_ids = set()
    for sid, row in rows.items():
        offered = frozen[sid]
        check(row["candidate_order"] == [r["annotation"] for r in offered], "Frozen candidate ordering drift")
        if offered and sum(r["match_score"] == offered[0]["match_score"] for r in offered) > 1:
            tie_ids.add(sid)
        candidate = row["provisional_candidate"]
        allowed = row["origin"] in {"llm_selected", "single_candidate_bypass"}
        check(allowed == bool(candidate) == row["eligible_for_identity_support"], "Ineligible provisional identity")
        if allowed:
            check(candidate in offered, "Selected row differs from original retrieval")
            chosen.append((sid, row))
    check(len(tie_ids) == 28, "Tie population changed")
    llm = [(sid, r) for sid, r in chosen if r["origin"] == "llm_selected"]
    tied = [(sid, r) for sid, r in llm if sid in tie_ids]
    original_rank = Counter(r["provisional_candidate"]["candidate_rank"] for _, r in llm)
    counts = Counter(r["origin"] for r in rows.values())
    generated = {a["attempt"]: a for a in ranked["generation_attempts"]}
    loaded = next((r for r in journal if r["event"] == "load_complete"), None)
    load_start = next((r for r in journal if r["event"] == "load_start"), None)
    expected_order = [x["id"] for x in json.loads(generated[1]["raw"])["units"]] if (
        generated and generated[1]["schema_status"] == "valid") else None
    expected_digest = load_json(MANIFEST)["ordered_ranking_units_sha256"]
    by_attempt = []
    for p in ranked["logical_attempts"]:
        g = generated.get(p["logical_attempt"])
        structurally_valid = g and g["schema_status"] == "valid"
        ids = [r["id"] for r in json.loads(g["raw"])["units"]] if structurally_valid else None
        exact = digest(ids) == expected_digest if ids is not None else None
        check(not structurally_valid or exact, "Observed decoder ID enforcement defect")
        by_attempt.append(p | {
            "actual_output_tokens": g["usage"].get("output_tokens") if g else None,
            "exact_ordered_ids": exact,
            **{k: g.get(k) if g else None for k in ("prefill_seconds", "decode_seconds", "generation_seconds", "seconds",
                                                    "memory_before", "memory_after")}})
    check(expected_order is None or digest(expected_order) == expected_digest, "Initial prompt IDs differ")
    app_ok = sum(e["kind"] == "structured_output_valid" for e in ranked["application_events"])
    return {"freeze": proof, "species": len(rows), "candidate_bearing": 56, "ordinary_ranking_units": 45,
            "scientific_user_prompt_sha256": sha256(ranked["private_audit"]["requests"][0]["prompt"].encode()).hexdigest(),
            "outcomes": dict(sorted(counts.items())), "provisional_eligible": len(chosen), "unresolved": len(rows)-len(chosen),
            "llm_coverage_all": fraction(len(llm), len(rows)), "llm_coverage_ranked": fraction(len(llm), 45),
            "provisional_coverage": fraction(len(chosen), len(rows)),
            "selected_original_retrieval_rank": {"1": original_rank[1], "2": original_rank[2], "3": original_rank[3],
                                                  "4–5": sum(original_rank[i] for i in (4, 5)),
                                                  "6–10": sum(original_rank[i] for i in range(6, 11))},
            "llm_selected_not_first_retrieved": fraction(len(llm)-original_rank[1], len(llm)),
            "tied_top_score": {"all": len(tie_ids), "llm_ranked": sum(rows[i]["origin"] not in {
                            "single_candidate_bypass", "no_candidates"} for i in tie_ids),
                               "deterministic_bypass": sum(rows[i]["origin"] == "single_candidate_bypass" for i in tie_ids),
                               "llm_selected": len(tied), "explicit_abstention": sum(rows[i]["explicit_abstention"] for i in tie_ids),
                               "llm_selected_at_tied_top_score": sum(
                                   r["provisional_candidate"]["match_score"] == frozen[i][0]["match_score"] for i, r in tied),
                               "llm_selected_not_first": fraction(sum(r["provisional_candidate"]["candidate_rank"] != 1
                                                                      for _, r in tied), len(tied))},
            "diagnostic_fallback_rows": sum(len(r["diagnostic_fallback_rows"]) for r in rows.values()),
            "schema_valid_responses": sum(p.get("strengthened_schema_valid", False) for p in by_attempt),
            "application_valid_responses": app_ok, "attempts": by_attempt,
            "load_seconds": loaded["seconds"] if loaded else None,
            "load_memory_before": load_start["memory"] if load_start else None,
            "load_memory_after": loaded["memory"] if loaded else None}


def identity_sizes(ranked):
    import pandas as pd
    from production_adapter import ProductionAPI
    from transformers import AutoTokenizer

    api = ProductionAPI(REPO)
    checkpoint, runtime = manifests()
    path = snapshot_path(REPO)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        check(file_sha(path / name) == checkpoint["files"][name]["sha256"], "Tokenizer drift")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    check(sha256(tokenizer.chat_template.encode()).hexdigest() == checkpoint["chat_template_sha256"], "Template drift")
    provisional = {sid: r for sid, r in ranked["entities"].items() if r["eligible_for_identity_support"]}
    frame = pd.DataFrame([r["provisional_candidate"] for r in provisional.values()])
    public, private = [], []
    if frame.empty:
        return public, private

    for effort in ("low", "high"):
        batches, captures, seen, pending = [], [], set(), []

        def capture(prompt, **kwargs):
            check(kwargs["model"] == MODEL and kwargs["max_completion_tokens"] == 4096,
                  "Unapproved identity sizing model or output limit")
            items = json.loads(prompt.split("\nRows:\n", 1)[1])
            ids = [item["unit_id"] for item in items]
            check(0 < len(ids) <= 20 and len(set(ids)) == len(ids) and not seen.intersection(ids)
                  and set(ids) <= provisional.keys(), "Unexpected identity assessment group or repair")
            seen.update(ids)
            pending.extend(items)
            messages = species_messages(prompt, kwargs["developer_prompt"], api.constants.EntityType.AUTO, api.llm.get_system_prompt)
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            count = len(tokenizer.encode(rendered, add_special_tokens=False, truncation=False))
            limit = runtime["inference"]["max_total_tokens"]
            budget = count+4096
            batches.append({"batch": len(batches)+1, "units": len(ids), "input_tokens": count, "max_output_tokens": 4096,
                            "combined_budget": budget, "remaining_headroom": limit-budget, "fits": budget <= limit,
                            "ordered_units_sha256": digest(ids), "messages_sha256": digest(messages),
                            "rendered_sha256": sha256(rendered.encode()).hexdigest(),
                            "schema_sha256": digest(kwargs["response_format"]["json_schema"]["schema"]),
                            "origin_counts": dict(Counter(provisional[sid]["origin"] for sid in ids))})
            captures.append({"messages": messages, "rendered": rendered, "ordered_units": ids})
            # A local fixture lets the unchanged function advance to later
            # batches. Pending-row fixture decisions are never retained.
            return json.dumps({"units": [{"unit_id": sid, "status": "unresolved", "reason": "", "note": ""} for sid in ids]})

        with patch.object(api.identity, "query_llm", capture):
            sized = api.identity.assess_species_identity_support(
                frame, model_file=str(S001), llm_model=MODEL, effort=effort, max_completion_tokens=4096)
        deterministic = [{"id": row["id"], "status": row["identity_status"], "reason": row["identity_reason"]}
                         for _, row in sized.iterrows() if row["id"] not in seen]
        check(len(deterministic) + len(seen) == len(provisional), "Identity unit accounting")
        plan = None
        if effort == "low" and captures:
            # Planning only: quantify a possible smaller fixed batch size
            # without changing production, prompts, unit order, or inference settings.
            base = captures[0]["messages"]
            prefix = base[1]["content"].split("\nRows:\n", 1)[0] + "\nRows:\n"
            for size in range(19, 0, -1):
                counts = []
                for start in range(0, len(pending), size):
                    prompt = prefix + json.dumps(pending[start:start+size], ensure_ascii=False)
                    msgs = [base[0], {"role": "user", "content": prompt}]
                    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                    counts.append(len(tokenizer.encode(rendered, add_special_tokens=False, truncation=False)))
                if max(counts)+4096 <= 8192-512:
                    plan = {"proposed_fixed_batch_size": size, "input_tokens": counts, "output_allowance": 4096,
                            "max_combined_budget": max(counts)+4096, "minimum_initial_headroom": 8192-4096-max(counts),
                            "status": "sizing-only; requires separate approval; measure any actual repair"}
                    break
        public.append({"effort": effort, "provisional_identities": len(provisional), "llm_assessment_units": len(seen),
                       "pending_origins": dict(Counter(provisional[sid]["origin"] for sid in sorted(seen))),
                       "deterministic_statuses": dict(sorted(Counter(r["status"] for r in deterministic).items())),
                       "deterministic_reasons": dict(sorted(Counter(r["reason"] for r in deterministic).items())),
                       "batches": batches, "smaller_batch_planning_only": plan})
        private.append({"effort": effort, "prompts": captures, "deterministic_rule_trace": deterministic})
    return public, private


def main():
    if sys.argv[1:] not in ([], ["--write-private"]):
        raise SystemExit("Use --write-private to retain sizing-only prompts locally")
    sys.path.insert(0, str(REPO))
    before = protected()
    verify_prior_evaluation()
    ranking_sha = file_sha(FILENAME)
    try:
        with offline():
            data, ranked, proof, journal = verified()
            measured = rank_summary(data, ranked, proof, journal)
            size, private = identity_sizes(ranked)
            if sys.argv[1:]:
                write_new(RUN / "identity-sizing.private.json", private)
            print(json.dumps({"ranking": measured, "identity_support_tokenizer_only": size}, indent=2))
    finally:
        check(protected() == before and file_sha(FILENAME) == ranking_sha, "Frozen artifact changed during analysis")
        verify_prior_evaluation()


if __name__ == "__main__":
    main()
