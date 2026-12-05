"""Case-study-only ranking checkpoint; no identity, qualifier, or reaction execution."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

from audit_normalization import check, load_json
from local_qwen import MODEL, Journal, QwenSession, contract_options, offline, validate_json
from prompt9_analysis import frozen_data, rank_size
from prompt9_retrieval import (
    APPROVAL as RETRIEVAL_APPROVAL, FROZEN, PROOF, RETRIEVED, REVIEW, RUN as RETRIEVAL_RUN,
    S001, SEAL as PRIMARY_SEAL, primary, protected_inputs, routes,
)
from runner import HERE, MODEL_SHA256, REPO, digest, file_sha, seal, validate, write_new

RUN = HERE / "_runs/prompt10a-species-ranking"
FILENAME = RUN / "provisional.json"
APPROVAL = HERE / "_approvals/species-ranking.prompt10a.json"
MANIFEST = HERE / "prompt10a_ranking_config.json"
FREEZE_BYTES = "bdda206a2a19b6ac947dcc2a270434eb9c630f59a96ada224e36d3ceb5e93c51"
FREEZE_SEAL = "b24195e007a5832dee9682a39460cacea77bd09968d06e5780fb699dc29535b4"
REPAIR = "\n\nThe prior structured response failed application validation: "
CONFIG = {"model": MODEL, "local_qwen": contract_options("species_selection"), "n_return": 1,
          "max_completion_tokens": 4096, "max_logical_requests": 2, "provider_max_retries": 0,
          "sdk_max_retries": 0, "identity_support": False, "qualifiers": False,
          "bypass": "single_candidate_provisional_only", "handoff": False}


def protected():
    paths = (FROZEN, RETRIEVED, REVIEW, PROOF, RETRIEVAL_APPROVAL, RETRIEVAL_RUN / "journal.jsonl")
    return protected_inputs() | {str(p): file_sha(p) for p in paths}


def positional_schema(original, array_key, id_key, ids):
    """Same tuple restriction as Prompt 8, parameterized for other row arrays."""
    check(bool(ids) and all(type(s) is str and s for s in ids) and len(ids) == len(set(ids)), "Invalid ordered IDs")
    schema = deepcopy(original)
    array = schema["properties"][array_key]
    check(set(array) == {"type", "items"} and array["type"] == "array", "Unexpected original array contract")
    row = array.pop("items")
    check(row["properties"][id_key] == {"type": "string"} and id_key in row["required"], "Unexpected original ID rule")
    positional = []
    for sid in ids:
        item = deepcopy(row)
        item["properties"][id_key]["const"] = sid
        positional.append(item)
    array.update(prefixItems=positional, minItems=len(ids), maxItems=len(ids), items=False)
    return schema


def decoder_probe(session, schema, ids, allowed, workflow):
    def tok(doc):
        return session.tokenizer.encode(json.dumps(doc, ensure_ascii=False), add_special_tokens=False)

    rows = [{"id": sid, "selected_ids": [sorted(allowed[sid])[0]] if i % 2 == 0 else []}
            for i, sid in enumerate(ids)]
    doc = {"units": rows}
    matcher = session.matcher(schema)
    for token in tok(doc):
        mask = matcher.compute_bitmask()
        check(mask[token // 8] >> (token % 8) & 1, "Valid ranking token masked")
        check(not any(mask[i // 8] >> (i % 8) & 1 for i in session.eos), "Premature EOS allowed")
        check(matcher.consume_token(token), "Valid ranking token rejected")
    check(matcher.is_accepting(), "Complete ranking not accepting")
    mask = matcher.compute_bitmask()
    check(all(mask[i // 8] >> (i % 8) & 1 for i in session.eos), "Complete ranking EOS masked")
    check(validate_json(json.dumps(doc), schema) == doc, "Independent constrained validator failed")
    check(validate_json(json.dumps(doc), workflow._ranking_response_format(1)["json_schema"]["schema"]) == doc,
          "Independent original validator failed")
    check(len(workflow._parse_structured_ranking(json.dumps(doc), ids, allowed, 1)) == len(ids), "Production parser incompatible")
    invalid = [rows[:-1], [*rows, rows[0]], [rows[1], rows[0], *rows[2:]],
               [rows[0] | {"id": ids[1]}, *rows[1:]], [rows[0] | {"id": "foreign"}, *rows[1:]],
               [rows[0] | {"selected_ids": ["one", "two"]}, *rows[1:]], [{"id": ids[0]}, *rows[1:]],
               [rows[0] | {"selected_ids": "one"}, *rows[1:]]]
    for bad in invalid:
        matcher = session.matcher(schema)
        check(not (matcher.consume_tokens(tok({"units": bad})) and matcher.is_accepting()), "Ranking mask accepted invalid document")
    unoffered = {"units": [rows[0] | {"selected_ids": ["unoffered"]}, *rows[1:]]}
    validate_json(json.dumps(unoffered), schema)
    try:
        workflow._parse_structured_ranking(json.dumps(unoffered), ids, allowed, 1)
    except ValueError as exc:
        check("not present in candidate pool" in str(exc), "Wrong membership failure")
    else:
        raise ValueError("Application accepted an unoffered candidate")


class RankingSession(QwenSession):
    def matcher(self, schema):
        start = perf_counter()
        result = super().matcher(schema)
        self.matcher_seconds = perf_counter() - start
        return result

    def species(self, *, logical_stage, **request):
        check(logical_stage == "species_selection" and request["as_message"] is False, "Ranking-only transport")
        from local_qwen import OperationalFailure
        try:
            return super().species(logical_stage=logical_stage, **request)
        except OperationalFailure:
            # The unchanged parser cannot accept an empty response. It may
            # retain diagnostic fallback but never a provisional identity.
            return ""

    def generate(self, messages, schema, output_limit, *, logical_stage):
        from local_qwen import OperationalFailure
        check(logical_stage == "species_selection" and schema == self.original and output_limit == 4096,
              "Unapproved stage, schema, or output limit")
        base = self.initial
        prompt = messages[1]["content"]
        repair = self.logical_calls == 1
        check(messages[0] == base[0] and self.logical_calls < 2, "Unapproved role or request count")
        check((not repair and messages == base) or (repair and prompt.startswith(base[1]["content"] + REPAIR)
              and prompt.endswith(". Return every unit exactly once and choose only offered IDs.")), "Unexpected ranking prompt")
        self.logical_calls += 1
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        count = len(self.tokenizer.encode(rendered, add_special_tokens=False, truncation=False))
        proof = {"logical_attempt": self.logical_calls, "repair": repair, "messages_sha256": digest(messages),
                 "rendered_sha256": sha256(rendered.encode()).hexdigest(), "input_tokens": count, "max_output_tokens": output_limit,
                 "full_budget": count+output_limit, "schema_sha256": digest(self.constrained)}
        if count + output_limit > self.serving["max_total_tokens"]:
            self.journal("generation_blocked", **proof, status="context_overflow")
            self.proofs.append(proof | {"status": "context_overflow"})
            raise OperationalFailure("context_overflow", "Full ranking prompt plus reserve exceeds approved context")
        if repair and self.attempts and self.attempts[-1]["stop"] not in {"eos", "length"}:
            self.journal("generation_blocked", **proof, status="preceding_operational_failure")
            self.proofs.append(proof | {"status": "preceding_operational_failure"})
            raise OperationalFailure("preceding_operational_failure", "No retry after operational failure")
        self.matcher_seconds = None
        record = super().generate(messages, self.constrained, output_limit, logical_stage=logical_stage)
        original_ok = None
        if record["stop"] == "eos":
            try:
                validate_json(record["raw"], schema)
                original_ok = True
            except ValueError:
                original_ok = False
        proof |= {"status": record["stop"], "original_schema_valid": original_ok,
                  "strengthened_schema_valid": record["schema_status"] == "valid", "matcher_seconds": self.matcher_seconds}
        self.proofs.append(proof)
        self.journal("ranking_structural_validation", **proof)
        if record["stop"] == "eos" and (not original_ok or record["schema_status"] != "valid"):
            # A completed enforcement defect is not a reason to run a different
            # decoder or silently accept a weaker output.
            raise RuntimeError("Completed ranking response failed a structural constraint")
        return record


def prepare(api, session, data):
    import pandas as pd

    stats, private = rank_size(data, 1)
    expected = load_json(HERE / "species_retrieval_results.json")["selection_planning_only"][0]
    check(stats == expected and stats["input_tokens"] == 3648 and stats["full_budget"] == 7744
          and stats["ranked_choice_lines"] == 149, "Prompt 9 exact sizing drift")
    counts = stats["unit_counts"]
    check(counts == {"rank": 45, "no_candidates": 45, "source_exact_bypass": 0, "count_bypass": 11},
          "Unexpected approved population")
    frame = pd.DataFrame(data["rows"])
    units = {r["unit"]: r["status"] for r in private["units"]}
    ids = [sid for sid, state in units.items() if state == "rank"]
    allowed = {sid: set(sub.loc[sub["annotation"].astype(bool), "annotation"]) for sid, sub in api.w._ranking_units(frame)
               if sid in ids}
    check(sum(map(len, allowed.values())) == 149 and all(v for v in allowed.values()), "Frozen choice mismatch")
    session.original, session.initial = private["schema"], private["messages"]
    session.constrained = positional_schema(session.original, "units", "id", ids)
    decoder_probe(session, session.constrained, ids, allowed, api.w)
    session.logical_calls, session.proofs = 0, []
    return stats, frame, units, ids


def provisional(data, units, result, audit, events, proofs):
    from production_adapter import rows

    candidate_rows = {}
    for row in data["rows"]:
        if row.get("annotation"):
            candidate_rows.setdefault(row["id"], []).append(row)
    rank_routes = routes(data)
    fallback = set(audit["fallback_units"])
    accepted = audit["parsed_units"]
    output = {}
    for sid in data["normalization"]["population"]:
        candidates = candidate_rows.get(sid, [])
        returned = rows(result[result["id"] == sid])
        choices = [r for r in returned if r.get("annotation")]
        chosen = None
        diagnostic = []
        if units[sid] == "count_bypass":
            check(len(candidates) == len(choices) == 1, "Unapproved bypass")
            origin = "single_candidate_bypass"
        elif sid in fallback:
            origin = "invalid_or_failed_rank"
            diagnostic = choices
        elif sid in accepted:
            origin = "llm_selected" if accepted[sid] else "explicit_llm_abstention"
            check(len(choices) == bool(accepted[sid]), "Provisional choice shape")
        else:
            check(not choices and units[sid] == "no_candidates", "Unaccounted rank or selection")
            origin = rank_routes[sid]["status"]
        if origin in {"llm_selected", "single_candidate_bypass"}:
            matches = [r for r in candidates if r["annotation"] == choices[0]["annotation"]]
            check(len(matches) == 1, "Production choice missing from original freeze")
            chosen = matches[0]
        validation = ("application_valid" if sid in accepted and sid not in fallback else
                      "application_invalid_or_unavailable" if sid in fallback else "not_applicable")
        output[sid] = {"origin": origin, "validation": validation,
                       "explicit_abstention": origin == "explicit_llm_abstention",
                       "repair_status": ("not_needed" if len(proofs) == 1 else
                                         proofs[-1]["status"] if origin == "invalid_or_failed_rank" else "repaired")
                                        if units[sid] == "rank" else "not_applicable",
                       "failure": {"attempt_outcomes": [p["status"] for p in proofs],
                                   "validation_events": events} if sid in fallback else None,
                       "predicted_type": rank_routes[sid]["predicted_type"],
                       "effective_type": rank_routes[sid]["effective_type"], "retrieval_status": rank_routes[sid]["status"],
                       "names": data["normalization"]["entities"][sid]["names"],
                       "candidate_order": [r["annotation"] for r in candidates], "provisional_candidate": chosen,
                       "eligible_for_identity_support": chosen is not None, "diagnostic_fallback_rows": diagnostic}
    check(len(output) == 101, "Population changed")
    return output


def execute(call):
    if Path(sys.executable).resolve() != (REPO.parents[2] / "aaaim/Scripts/python.exe").resolve():
        raise SystemExit("Use the existing aaaim interpreter")
    sys.path.insert(0, str(REPO))
    before = protected()
    start = perf_counter()
    try:
        with offline():
            from production_adapter import ProductionAPI
            frozen, data, _ = frozen_data()
            check(file_sha(FROZEN) == FREEZE_BYTES and frozen["sha256"] == FREEZE_SEAL, "Frozen retrieval drift")
            api = ProductionAPI(REPO)
            primary(frozen["algorithm_sha256"], api.species_ids(str(S001)))
            check(api.species_resources() == data["resources"], "Retrieval database fingerprint drift")
            if call:
                check(not RUN.exists() and not APPROVAL.exists(), "Refusing to overwrite Prompt 10A")
                journal = Journal(RUN / "journal.jsonl")
            else:
                journal = lambda *a, **k: None
            session = RankingSession(REPO, CONFIG, journal, "species_selection")
            session.prepare()
            stats, frame, units, ids = prepare(api, session, data)
            manifest = {"run_id": RUN.name, "config": CONFIG, "source_sha256": MODEL_SHA256,
                        "primary_normalization_seal": PRIMARY_SEAL, "frozen_retrieval_seal": FREEZE_SEAL,
                        "frozen_retrieval_file_sha256": FREEZE_BYTES, "algorithm_sha256": frozen["algorithm_sha256"],
                        "code_sha256": {p: file_sha(HERE / p) for p in (
                            "prompt10a_rank.py", "prompt9_analysis.py", "production_adapter.py", "local_qwen.py")},
                        "frozen_ordered_candidate_rows_sha256": digest(data["rows"]), "ordered_ranking_units_sha256": digest(ids),
                        "validated_structure": "original and positional schema; unchanged candidate-membership parser",
                        "max_repairs": 1, "execution_excludes": ["identity_support", "qualifier_prediction", "reaction_annotation"],
                        "prompt": stats, "strengthened_schema_sha256": digest(session.constrained),
                        "strengthened_schema_canonical_bytes": len(json.dumps(session.constrained, ensure_ascii=False,
                                                                   separators=(",", ":"), sort_keys=True).encode())}
            if not call:
                print(json.dumps(manifest, indent=2))
                return
            check(load_json(MANIFEST) == manifest, "Approval manifest mismatch")
            approval = {"approved": True, "contract": manifest, "contract_sha256": digest(manifest),
                        "user_authorization": "Prompt 10A: ranking only; signed single-candidate provisional bypass"}
            write_new(APPROVAL, approval)
            check(load_json(APPROVAL) == approval, "Approval serialization mismatch")
            journal("ranking_approved", contract_sha256=approval["contract_sha256"])
            api.local_qwen = session
            events, actual_order = [], []
            original_context = api.w._species_ranking_context

            def observed_context(sid, sub):
                actual_order.append(sid)
                return original_context(sid, sub)

            # Directly call only the production ranker under the established
            # provider/parser/fallback boundary; never call select_species.
            with api.boundaries(CONFIG) as audit, patch.object(api.w, "_species_ranking_context", observed_context):
                result = api.w.rank_species_annotations_with_llm(
                    str(S001), frame, llm_model=MODEL, n_return=1,
                    model_notes=api.info.extract_model_info(str(S001), data["normalization"]["population"], "auto").get("model_notes", ""),
                    max_completion_tokens=4096, validation=True, validation_events=events, source_fidelity=True)
            check(actual_order == ids and session.logical_calls == len(audit["requests"]), "Actual ranking population drift")
            records = provisional(data, units, result, audit, events, session.proofs)
            payload = {"population": data["normalization"]["population"], "entities": records, "approval_sha256": digest(manifest),
                       "logical_attempts": session.proofs, "generation_attempts": session.attempts,
                       "application_events": events, "private_audit": audit}
            artifact = seal("species_ranked_provisional", MODEL_SHA256, payload, parent_sha256=FREEZE_SEAL,
                            algorithm_sha256=frozen["algorithm_sha256"])
            write_new(FILENAME, artifact)
            review = RUN / "ranking-review.csv"
            with review.open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["id", *next(iter(records.values()))])
                writer.writeheader()
                for sid, r in records.items():
                    writer.writerow({"id": sid, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                                                     for k, v in r.items()}})
            check(validate(load_json(FILENAME), "species_ranked_provisional", MODEL_SHA256, frozen["algorithm_sha256"])
                  == payload, "Ranking freeze verification")
            proof = {"canonical_seal": artifact["sha256"], "serialized_sha256": file_sha(FILENAME),
                     "review_sha256": file_sha(review), "wall_seconds": round(perf_counter()-start, 3)}
            journal("ranking_frozen", **proof)
            write_new(RUN / "freeze-proof.json", proof)
            print(json.dumps(proof))
    finally:
        check(protected() == before, "Protected prediction artifacts changed")


if __name__ == "__main__":
    if sys.argv[1:] not in (["--preflight"], ["--execute"]):
        raise SystemExit("Explicit --preflight or --execute required")
    execute(sys.argv[1] == "--execute")
