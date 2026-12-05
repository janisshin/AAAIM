"""Replay Prompt 6 validation from existing artifacts, without model or retrieval calls."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

from local_qwen import manifests, offline, snapshot_path, species_messages, validate_json
from runner import MODEL_SHA256, digest, file_sha, validate

STAGE = Path(__file__).resolve().parent
REPO = STAGE.parents[2]
SOURCE = STAGE.parent / "prediction_inputs/S001_unannotated.sbml"
RUN = "prompt6-qwen-nf4-normalization"
SEAL = "ae16fc8a9f2cb061493c9e019b787bc9ac581ae1e2b9307ab4d5cd7c5dab4e33"
PINNED = {
    f"_runs/{RUN}.json": "c43353b917991dbe572de2603724e3de25db7efb3108a8dc4b241d44e240bb5c",
    f"_runs/{RUN}.journal.jsonl": "980e481b9ff016cf4228c7c76da2ed7991817f30179827757828dc966b687eee",
    f"_runs/{RUN}.species.csv": "89d1df6aedc9801ad18b47455263842107a0e7e777b7d048cbef7553a6b976f9",
    "_runs/prompt5-qwen-normalization.journal.jsonl": "1b65e27c67adcbc6a5b17679ae1a1ca3864f3853618d61cef02a04ba421d806b",
    "_approvals/normalization.qwen.prompt5.json": "c96386c84c5565cde0edbbe05e36d0a09469f51cb95198c2f06b2805149e460a",
    "_approvals/normalization.qwen.prompt6.json": "adf18da7e8597fc568c57031b1eb9a8f491778ab6fea1fcf8dd391b4acd268ce",
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def contains_id(text, sid):
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(sid)}(?![A-Za-z0-9_])", text))


def nearest(sid, ids):
    """Orthographic proximity only; no automatic equivalence or correction."""
    from rapidfuzz.distance import Levenshtein

    return min(((Levenshtein.distance(sid, other), other) for other in ids if other != sid),
               default=(None, None))


def stats(items, key):
    values = [r[key] for r in items if r[key] is not None]
    return {"min": min(values), "median": median(values), "max": max(values)} if values else None


def replay(out, before):
    from jinja2 import Environment
    from jsonschema import Draft202012Validator
    from tokenizers import Tokenizer
    from core import annotation_workflow as w, llm_interface as llm, model_info as info
    from utils.constants import EntityType
    import libsbml

    algorithm = load_json(STAGE / "algorithm_manifest.json")
    for path, sha in algorithm["files"].items():
        check(file_sha(REPO / path) == sha, f"Production fingerprint drift: {path}")
    artifact = load_json(STAGE / f"_runs/{RUN}.json")
    body = validate(artifact, "normalization", MODEL_SHA256, digest(algorithm))
    approval = load_json(STAGE / "_approvals/normalization.qwen.prompt6.json")
    check(artifact["sha256"] == SEAL and artifact["parent_sha256"] is None, "Unexpected formal seal/parent")
    journal = [json.loads(line) for line in (STAGE / f"_runs/{RUN}.journal.jsonl").read_text(encoding="utf-8").splitlines()]
    check(journal[0]["approval_contract_sha256"] == approval["contract_sha256"], "Approval lineage")
    check(journal[-1]["event"] == "frozen" and journal[-1]["sha256"] == SEAL, "Journal seal")
    attempts = [r for r in journal if r["event"] == "attempt_complete"]
    batches = [r for r in journal if r["event"] == "normalization_batch"]
    check([{k: v for k, v in attempt.items() if k != "event"} for attempt in attempts]
          == body["local_attempts"], "Raw attempt mismatch between frozen data and journal")
    declarations = info.get_species_display_names(str(SOURCE))
    ordered = list(declarations)
    check(ordered == body["population"] and len(set(ordered)) == 101, "S001 population/order")
    with (STAGE / f"_runs/{RUN}.species.csv").open(newline="", encoding="utf-8-sig") as src:
        csv_rows = list(csv.DictReader(src))
    check([r["id"] for r in csv_rows] == ordered, "CSV population")
    for row in csv_rows:
        signed = body["entities"][row["id"]]
        check(all((json.loads(value) if key in {"components", "names"} else value) == signed[key]
                  for key, value in row.items() if key != "id"), "CSV row/frozen artifact mismatch")

    checkpoint, _runtime = manifests()
    snapshot = snapshot_path(REPO)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        check(file_sha(snapshot / name) == checkpoint["files"][name]["sha256"], f"Tokenizer integrity: {name}")
    template = load_json(snapshot / "tokenizer_config.json")["chat_template"]
    check(hashlib.sha256(template.encode()).hexdigest() == checkpoint["chat_template_sha256"], "Template integrity")
    jinja = Environment(trim_blocks=True, lstrip_blocks=True).from_string(template)
    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    schema = w._normalization_response_format(EntityType.AUTO)
    obj = schema["json_schema"]["schema"]
    row_validator = Draft202012Validator(obj["properties"]["entities"]["items"])

    repairs = []
    agg = []
    private = []
    owner = {sid: i // 25 + 1 for i, sid in enumerate(ordered)}
    for batch in batches:
        b = batch["batch"]
        expected = ordered[(b - 1) * 25:b * 25]
        earlier_counts = None
        earlier_valid = set()
        earlier_prompt = previous_error = None
        for attempt_id, event in zip(batch["attempts"], batch["validation_events"], strict=True):
            step = attempts[attempt_id - 1]
            req = body["audit"]["requests"][attempt_id - 1]
            check(step["attempt"] == attempt_id and req["response_format"] == schema, "Attempt/schema order")
            check(req["response"]["content"] == step["raw"], "Response copy mismatch")
            check(digest(obj) == step["schema_sha256"], "Schema digest")
            user_prompt = req["prompt"]
            original, marker, feedback = user_prompt.partition("\n\nThe prior structured response failed application validation: ")
            check(bool(marker) == (earlier_counts is not None), "Unexpected repair suffix")
            if marker:
                check(original == earlier_prompt and feedback == f"{previous_error}. Return every requested ID exactly once and obey the schema.", "Repair instructions differ")
            request_line, = re.findall(r"^Species to annotate: (.+)$", original, re.M)
            check(request_line.split(", ") == expected, "Exact requested ID order")
            context, n = re.subn(r"^Species to annotate: .+\n", "", original, flags=re.M)
            check(n == 1, "Request/context segmentation")
            messages = species_messages(user_prompt, req["developer_prompt"], EntityType.AUTO, llm.get_system_prompt)
            check(digest(messages) == step["messages_sha256"], "Chat message digest")
            rendered = jinja.render(messages=messages, add_generation_prompt=True)
            check(hashlib.sha256(rendered.encode()).hexdigest() == step["rendered_sha256"], "Rendered prompt digest")
            check(step["usage"]["input_tokens"] == len(tok.encode(rendered, add_special_tokens=False).ids), "Input token reconciliation")
            parsed = validate_json(step["raw"], obj)
            rows = parsed["entities"]
            check(step["stop"] == "eos" and step["schema_status"] == "valid", "Unexpected structural status")
            counts = Counter(r["id"] for r in rows)
            unique = set(counts)
            missing = [sid for sid in expected if not counts[sid]]
            duplicate = {sid: n for sid, n in counts.items() if n > 1}
            unexpected = unique - set(expected)
            once = {sid for sid in expected if counts[sid] == 1}
            structurally_valid = [row_validator.is_valid(r) for r in rows]
            candidates = {r["id"] for r, valid in zip(rows, structurally_valid)
                          if valid and r["id"] in once}
            row_semantic = {r["id"] for r in rows if r["id"] in candidates and
                            all(any(name.strip() for name in comp["names"]) for comp in r["components"])}
            try:
                w._parse_structured_normalization(step["raw"], expected, EntityType.AUTO)
                error = None
            except ValueError as exc:
                error = str(exc)
            check(error == event.get("error"), "Recorded semantic validator discrepancy")
            check(bool(error) == bool(missing or duplicate or unexpected), "Observed failures not explained by ID accounting")
            check(sum(counts.values()) == len(rows) and len(once) + len(missing) + len(set(expected) & duplicate.keys()) == len(expected), "ID accounting")

            id_detail = []
            all_labels = {name.casefold() for name in declarations.values() if name}
            all_labels.update(name.casefold() for r in rows for name in r["names"])
            for sid in dict.fromkeys([*expected, *counts]):
                requested = sid in expected
                context_hits = len(re.findall(rf"(?<![A-Za-z0-9_]){re.escape(sid)}(?![A-Za-z0-9_])", context))
                distance, neighbor = nearest(sid, expected)
                source_distance, source_neighbor = nearest(sid, ordered) if sid not in owner else (0, sid)
                detail = {
                    "id": sid, "requested_position": expected.index(sid) + 1 if requested else None,
                    "response_positions": [i for i, r in enumerate(rows, 1) if r["id"] == sid],
                    "characters": len(sid), "standalone_id_tokens": len(tok.encode(sid, add_special_tokens=False).ids),
                    "nearest_other_requested_distance": distance, "nearest_other_requested_id": neighbor,
                    "nearest_source_distance": source_distance, "nearest_source_id": source_neighbor,
                    "prefix_heuristic": "enzyme_pool_like" if re.match(r"^[eh]EC", sid, re.I) else "other",
                    "starts_underscore": sid.startswith("_"), "non_alphanumeric": not sid.isalnum(),
                    "source_batch": owner.get(sid), "context_hits": context_hits,
                    "repair_feedback_mentions": contains_id(feedback, sid),
                    "system_mentions": contains_id(messages[0]["content"], sid),
                    "matches_observed_name_casefold": sid.casefold() in all_labels,
                }
                id_detail.append(detail)
            out_details = [r for r in id_detail if r["id"] in unexpected]
            outside_s001 = [r for r in out_details if r["source_batch"] is None]
            ordered_once = [expected.index(r["id"]) + 1 for r in rows if r["id"] in once]
            later_extra = [i for i, r in enumerate(rows, 1) if r["id"] in unexpected]
            requested_stats = {}
            for label, group in (("once", once), ("missing", set(missing)), ("duplicate", set(expected) & duplicate.keys())):
                records = [r for r in id_detail if r["id"] in group]
                if not records:
                    continue
                requested_stats[label] = {
                    "count": len(records), "context_present": sum(bool(r["context_hits"]) for r in records),
                    "enzyme_pool_like": sum(r["prefix_heuristic"] == "enzyme_pool_like" for r in records),
                    "leading_underscore": sum(r["starts_underscore"] for r in records),
                    "non_alphanumeric": sum(r["non_alphanumeric"] for r in records),
                    **{k: stats(records, k) for k in ("characters", "standalone_id_tokens", "requested_position", "nearest_other_requested_distance")},
                }
            agg.append({
                "batch": b, "attempt": attempt_id, "repair": bool(marker), "requested": len(expected),
                "returned_rows": len(rows), "unique_returned_ids": len(unique), "requested_once": len(once),
                "requested_duplicated": len(set(expected) & duplicate.keys()), "missing": len(missing),
                "unexpected_unique": len(unexpected), "unexpected_rows": len(later_extra),
                "duplicate_ids": len(duplicate), "duplicate_multiplicities": sorted(duplicate.values()),
                "schema_valid_rows": sum(structurally_valid), "schema_valid": True, "semantic_valid": error is None,
                "valid_requested_rows": len(candidates), "row_local_semantic_valid": len(row_semantic),
                "discarded_valid_requested_rows": len(candidates) if error else 0,
                "hypothetical_row_coverage_pct": round(100 * len(candidates) / len(expected), 2),
                "input_tokens": step["usage"]["input_tokens"], "output_tokens": step["usage"]["output_tokens"],
                "seconds": round(step["seconds"], 3),
                "unexpected_in_other_source_batch": sum(r["source_batch"] is not None and r["source_batch"] != b for r in out_details),
                "unexpected_in_context": sum(bool(r["context_hits"]) for r in out_details),
                "unexpected_in_feedback": sum(r["repair_feedback_mentions"] for r in out_details),
                "unexpected_matching_observed_name": sum(r["matches_observed_name_casefold"] for r in out_details),
                "outside_s001": len(outside_s001),
                "outside_s001_one_edit_from_requested": sum(r["nearest_other_requested_distance"] == 1 for r in outside_s001),
                "outside_s001_one_edit_from_any_source_id": sum(r["nearest_source_distance"] == 1 for r in outside_s001),
                "unexpected_no_exact_input_match": sum(not r["context_hits"] and not r["repair_feedback_mentions"]
                                                       and not r["system_mentions"]
                                                       and r["source_batch"] is None for r in out_details),
                "first_unexpected_row": min(later_extra, default=None),
                "unexpected_rows_second_half": sum(i > len(rows)//2 for i in later_extra),
                "requested_once_order_inversions": sum(x > y for i, x in enumerate(ordered_once) for y in ordered_once[i+1:]),
                "requested_groups": requested_stats,
            })
            private.append({"attempt": attempt_id, "batch": b, "rendered": rendered, "id_details": id_detail,
                            "validation_error": error, "unexpected_ids": sorted(unexpected), "missing_ids": missing,
                            "duplicate_multiplicities": duplicate})
            if marker:
                missing_before = set(expected) - earlier_counts.keys()
                unexpected_before = earlier_counts.keys() - set(expected)
                repairs.append({
                    "batch": b, "complete_request_repeated": True,
                    "persistent_missing": len(missing_before & set(missing)),
                    "recovered_missing": len(missing_before & once),
                    "newly_missing_previously_once": len(earlier_valid & set(missing)),
                    "newly_duplicated_previously_once": len(earlier_valid & duplicate.keys()),
                    "duplicates_resolved_to_once": sum(earlier_counts[sid] > 1 for sid in once),
                    "unexpected_repeated": len(unexpected_before & unexpected),
                    "unexpected_removed": len(unexpected_before - unexpected),
                    "unexpected_added": len(unexpected - unexpected_before),
                })
            earlier_counts, earlier_valid = counts, once
            earlier_prompt, previous_error = original, error

    doc = libsbml.readSBMLFromFile(str(SOURCE))
    unknown = {sid for sid, row in body["entities"].items() if row["entity_type"] == "unknown"}
    failed = {sid for sid, row in body["entities"].items() if row["normalization_status"] == "failed"}
    # Count participant exposure directly from S001 structure. Do not invoke query
    # building, database lookup, reference join, or evaluation.
    sides = [{ref.getSpecies() for ref in [*rxn.getListOfReactants(), *rxn.getListOfProducts()]}
             for rxn in doc.getModel().getListOfReactions()]
    check(len(sides) == 94 and [r["attempt"] for r in agg] == list(range(1, 8)), "Population")
    result = {
        "formal_seal": SEAL, "source_sha256": MODEL_SHA256, "protected_file_sha256": before,
        "attempts": agg, "repairs": repairs,
        "downstream_structural_exposure": {"reactions": len(sides),
            "with_failed_normalization_participant": sum(bool(x & failed) for x in sides),
            "with_any_unknown_participant": sum(bool(x & unknown) for x in sides)},
        "scope": "Offline retrospective: no inference, retrieval, reference comparison or salvage.",
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, value in (("aggregate.json", result), ("private_diagnostics.json", private)):
        with (out / name).open("x", encoding="utf-8", newline="\n") as dest:
            json.dump(value, dest, indent=2, ensure_ascii=False)
            dest.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory under staged/_runs/")
    args = parser.parse_args()
    out = args.out.resolve()
    private_root = (STAGE / "_runs").resolve()
    check(out != private_root and out.is_relative_to(private_root), "Audit output must remain private")
    before = {name: file_sha(STAGE / name) for name in PINNED}
    check(before == PINNED, "Baseline differs from pre-audit fingerprints")
    check(file_sha(SOURCE) == MODEL_SHA256, "S001 checksum")
    sys.path.insert(0, str(REPO))
    try:
        with offline():
            replay(out, before)
    finally:
        check({name: file_sha(STAGE / name) for name in PINNED} == before, "Baseline changed")
        check(file_sha(SOURCE) == MODEL_SHA256, "S001 changed")
    print("Replayed all seven attempts; protected inputs byte-identical. Private diagnostics and safe aggregate written.")


if __name__ == "__main__":
    main()
