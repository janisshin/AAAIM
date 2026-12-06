"""Verify and render frozen grounded requests; no inference entry point exists."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from statistics import mean, median, quantiles
from time import perf_counter

from audit_normalization import check, load_json
from local_qwen import MODEL, QwenSession, contract_options, offline, reaction_request, validate_json
import prompt11_handoff as handoff
import prompt11_run as retrieval
import prompt11r_analysis as prior
from runner import HERE, REPO, digest, file_sha, write_new

OUTPUT = 2048
CONTEXT = 8192
CONFIG = {"model": MODEL, "local_qwen": contract_options("reaction_selection"), "max_output_tokens": OUTPUT,
          "context": CONTEXT, "batch": 1, "repairs": 0, "retries": 0, "execution_authorized": False}
HANDOFF = ("5cb6c49b52759b1fbc56b4e0a60935a6b8ea3599ff90f47c52e33f79517fb87a",
           "6093a26bfd981420b89087948ed3afc8f7fcad4f7d445ab755ee2d8e9423b6c0")
FROZEN = ("e7a9f14afa9b5fdb5cfb189a7bd0900b42de0abdb5ba417dddcd1d6bc4175c65",
          "b3dc5a5f2998e61a43b4dc705137c1fc0465c9d24f4e92009986d5beaf3422da")
REPORT = HERE / "prompt12a_results.json"
# Earlier exact inventories cover all non-Prompt-11 files in `_runs`.
PRIVATE = HERE / "_prompt12a_private"


class TokenizerOnly(QwenSession):
    def load(self, *_a, **_kw):
        raise PermissionError("Prompt 12A prohibits loading Qwen weights")

    def generate(self, *_a, **_kw):
        raise PermissionError("Prompt 12A prohibits Qwen generation")


def protected():
    result = prior.recovery.protected()
    for base in (HERE / "_runs", HERE / "_approvals"):
        for path in base.rglob("*"):
            if path.is_file() and not path.is_relative_to(PRIVATE):
                result[str(path)] = file_sha(path)
    return result


def verified():
    import libsbml

    summary = prior.analyze()
    check((load_json(handoff.OUT)["sha256"], file_sha(handoff.OUT)) == HANDOFF, "Accepted handoff drift")
    artifact = load_json(retrieval.OUT)
    check((artifact["sha256"], file_sha(retrieval.OUT)) == FROZEN and
          artifact["parent_sha256"] == HANDOFF[0], "Recovered retrieval lineage drift")
    _, _, doc, _ = handoff.source()
    check((doc.getModel().getNumSpecies(), doc.getModel().getNumReactions()) == (101, 94), "S001 population drift")
    rows = artifact["payload"]["reactions"]
    check(all((len(r["bm25"]), len(r["dense"]), len(r["selection_candidates"])) == (100, 100, 10)
              for r in rows) and Counter(r["stratum"] for r in rows) ==
          {"biochemical_transformation": 57, "enzyme_degradation_sink": 37}, "Frozen candidate depths or strata")
    return rows, {"handoff": dict(zip(("seal", "serialized_sha256"), HANDOFF)),
                  "retrieval": dict(zip(("seal", "serialized_sha256"), FROZEN)),
                  "species": 101, "reactions": 94, "checkpoint_proofs": summary["freeze"]["checkpoint_count"],
                  "valid_evidence": summary["selection_readiness"]["validated_full_evidence_records"],
                  "libsbml": libsbml.__version__, "evaluation": summary["evaluation"]}


def transport(row):
    from core.reaction import grounded

    evidence = row["selection_candidates"]
    grounded.validate_evidence(evidence)
    check([e["kegg_id"] for e in evidence] == [e["kegg_id"] for e in row["rrf"][:10]], "Frozen order")
    query = row["query"]["query"]
    body = grounded.provider_payload(query, evidence, model=MODEL, max_output_tokens=OUTPUT)
    messages, original, limit = reaction_request(body)
    target = "TARGET\n" + json.dumps({"query": query}, sort_keys=True, ensure_ascii=False)
    evidence_text = "\nEVIDENCE\n" + json.dumps([{k: e[k] for k in grounded.VISIBLE_FIELDS} for e in evidence],
                                                sort_keys=True, ensure_ascii=False)
    check(messages == [{"role": "system", "content": grounded.SYSTEM_INSTRUCTIONS},
                       {"role": "user", "content": target + evidence_text}]
          and body["input"] == grounded.render_input(query, evidence)
          and limit == OUTPUT and original == grounded.GroundedAnnotation.model_json_schema(), "Grounded mapping drift")
    return messages, original, target, evidence_text


def strengthened(original, evidence, *, contains=False, unique=False):
    """Keep the original fields and branch on exactly one frozen rank/ID or abstention."""
    opts = [e["evidence_id"] for e in evidence]
    branches = []
    for e in evidence:
        branch = deepcopy(original)
        p = branch["properties"]
        p["abstain"] = {"type": "boolean", "const": False}
        p["predicted_kegg_id"] = {"type": "string", "const": e["kegg_id"]}
        p["selected_evidence_rank"] = {"type": "integer", "const": e["fused_rank"]}
        p["supporting_evidence_ids"].update(items={"type": "string", "enum": opts}, minItems=1)
        if contains:
            p["supporting_evidence_ids"]["contains"] = {"const": e["evidence_id"]}
        if unique:
            p["supporting_evidence_ids"]["uniqueItems"] = True
        branches.append(branch)
    branch = deepcopy(original)
    p = branch["properties"]
    p["abstain"] = {"type": "boolean", "const": True}
    p["predicted_kegg_id"] = p["selected_evidence_rank"] = {"type": "null"}
    p["supporting_evidence_ids"]["maxItems"] = 0
    p["abstention_reason"] = {"type": "string", "minLength": 1}
    branches.append(branch)
    return {"anyOf": branches}


def answer(e):
    return {"abstain": False, "predicted_kegg_id": e["kegg_id"], "selected_evidence_rank": e["fused_rank"],
            "supporting_evidence_ids": [e["evidence_id"]], "confidence": 0.625,
            "reasoning_summary": "Software fixture only.", "abstention_reason": None}


ABSTAIN = {"abstain": True, "predicted_kegg_id": None, "selected_evidence_rank": None, "supporting_evidence_ids": [],
           "confidence": 0.0, "reasoning_summary": "Software fixture only.", "abstention_reason": "Fixture abstention."}


def application(raw, evidence):
    from core.reaction.grounded import classify_response

    return classify_response({"status": "completed", "model": MODEL, "output": [
        {"type": "message", "content": [{"type": "output_text", "text": raw}]}]}, evidence, MODEL)


def raw_fixture(doc):
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def samples(evidence):
    a = answer(evidence[0])
    foreign = next(f"R{i:05d}" for i in range(100000) if f"R{i:05d}" not in {e["kegg_id"] for e in evidence})
    return {
        **{f"valid_rank_{i}": (answer(e), True, True, "selected") for i, e in enumerate(evidence, 1)},
        "valid_abstain": (ABSTAIN, True, True, "abstained"),
        "valid_empty_selection_explanation": (a | {"abstention_reason": " \t"}, True, True, "selected"),
        "valid_support_permutation": (a | {"supporting_evidence_ids": [e["evidence_id"] for e in reversed(evidence)]},
                                      True, True, "selected"),
        "foreign": (a | {"predicted_kegg_id": foreign}, True, False, "evidence_noncompliant"),
        "wrong_rank": (a | {"selected_evidence_rank": 10}, True, False, "evidence_noncompliant"),
        "outside_rank": (a | {"selected_evidence_rank": 11}, False, False, "schema_invalid"),
        "foreign_support": (a | {"supporting_evidence_ids": ["E99"]}, True, False, "evidence_noncompliant"),
        "missing_selected_support": (a | {"supporting_evidence_ids": ["E10"]}, True, True, "evidence_noncompliant"),
        "duplicate_support": (a | {"supporting_evidence_ids": ["E01", "E01"]}, True, True, "evidence_noncompliant"),
        "invalid_abstain_rank": (ABSTAIN | {"selected_evidence_rank": 1}, True, False, "evidence_noncompliant"),
        "invalid_abstain_support": (ABSTAIN | {"supporting_evidence_ids": ["E01"]}, True, False, "evidence_noncompliant"),
        "blank_abstain": (ABSTAIN | {"abstention_reason": " \n"}, True, True, "evidence_noncompliant"),
        "empty_abstain": (ABSTAIN | {"abstention_reason": ""}, True, False, "evidence_noncompliant"),
        "blank_reasoning": (a | {"reasoning_summary": " "}, True, True, "evidence_noncompliant"),
        "selection_abstention_reason": (a | {"abstention_reason": "fixture"}, True, True, "evidence_noncompliant"),
        "missing": ({k: v for k, v in a.items() if k != "reasoning_summary"}, False, False, "schema_invalid"),
        "type": (a | {"abstain": "false"}, False, False, "schema_invalid"),
        "extra": (a | {"extra": 0}, False, False, "schema_invalid"),
        "invalid_confidence": (a | {"confidence": 1.5}, False, False, "schema_invalid"),
        "invalid_negative_confidence": (a | {"confidence": -0.5}, False, False, "schema_invalid"),
    }


def accepts(matcher, tokens):
    return matcher.consume_tokens(tokens) and matcher.is_accepting()


def grammar_probe(session, schema, cases, condition, evidence):
    start = perf_counter()
    root = session.matcher(schema)
    timing = perf_counter() - start
    outcomes = Counter()
    for name, (doc, orig, exact, expected_app) in cases.items():
        raw = raw_fixture(doc)
        tokens = session.tokenizer.encode(raw, add_special_tokens=False)
        observed = accepts(root.deep_copy(), tokens)
        want = orig if condition == "A" else exact
        try:
            validate_json(raw, schema)
        except ValueError:
            schema_ok = False
        else:
            schema_ok = True
        check(want == schema_ok and application(raw, evidence)[0] == expected_app,
              f"Independent schema/application fixture changed: {condition}/{name}")
        if observed != want:
            outcomes[f"mask_mismatch:{name}"] += 1
        outcomes["fixtures"] += 1
    for doc in (cases["valid_rank_1"][0], ABSTAIN):
        raw = raw_fixture(doc)
        matcher = root.deep_copy()
        for token in session.tokenizer.encode(raw, add_special_tokens=False):
            mask = matcher.compute_bitmask()
            check(mask[token // 8] >> (token % 8) & 1 and
                  not any(mask[i // 8] >> (i % 8) & 1 for i in session.eos) and matcher.consume_token(token),
                  f"Required path or premature EOS failed: {condition}")
        mask = matcher.compute_bitmask()
        check(matcher.is_accepting() and all(mask[i // 8] >> (i % 8) & 1 for i in session.eos),
              f"Completed document cannot emit EOS: {condition}")
    sample = raw_fixture(cases["valid_rank_1"][0])
    syntax = {"truncated": sample[:-1], "duplicate_key": sample.replace('"abstain":false', '"abstain":false,"abstain":false'),
              "invalid_constant": sample.replace("0.625", "NaN"), "two_documents": sample + sample}
    for name, raw in syntax.items():
        try:
            validate_json(raw, {})
        except ValueError:
            pass
        else:
            raise ValueError(f"Strict JSON failed to reject: {name}")
        if accepts(root.deep_copy(), session.tokenizer.encode(raw, add_special_tokens=False)):
            outcomes[f"syntax_mask_accepted:{name}"] += 1
        outcomes["strict_json_negative_probes"] += 1
    reversed_fields = raw_fixture(dict(reversed(list(cases["valid_rank_1"][0].items()))))
    validate_json(reversed_fields, schema)
    if not accepts(root.deep_copy(), session.tokenizer.encode(reversed_fields, add_special_tokens=False)):
        outcomes["field_order_restricted"] += 1
    return timing, dict(outcomes)


def stats(seq):
    return {"min": min(seq), "max": max(seq), "mean": mean(seq), "median": median(seq),
            "p90": quantiles(seq, n=100, method="inclusive")[89],
            "p95": quantiles(seq, n=100, method="inclusive")[94]}


def assess():
    retrieval.audit.setup()
    before = protected()
    rows, lineage = verified()  # prior evaluation only checks public adjudication status
    entries, private, extended, probed = [], [], {}, {"A": Counter(), "B": Counter()}
    proofs = []
    try:
        with retrieval.audit.retrieval_only():
            session = TokenizerOnly(REPO, CONFIG, lambda event, **info: proofs.append((event, info)), "reaction_selection")
            session.prepare()
            check(session.model is None and session.serving["max_total_tokens"] == CONTEXT, "Tokenizer-only runtime")
            encode = lambda s: session.tokenizer.encode(s, add_special_tokens=False, truncation=False)
            for ordinal, row in enumerate(rows, 1):
                texts, original, target, evidence_text = transport(row)
                rendered = session.tokenizer.apply_chat_template(texts, tokenize=False, add_generation_prompt=True)
                size = len(encode(rendered))
                instruction, target_n, evidence_n = (len(encode(t)) for t in (texts[0]["content"], target, evidence_text))
                evidence = row["selection_candidates"]
                spec = strengthened(original, evidence)
                if ordinal == 1:
                    for name, options in (("contains", {"contains": True}), ("uniqueItems", {"unique": True}),
                                          ("combined", {"contains": True, "unique": True})):
                        try:
                            matcher = session.matcher(strengthened(original, evidence, **options))
                            details = {}
                            for case in ("valid_rank_1", "valid_support_permutation", "missing_selected_support", "duplicate_support"):
                                text = raw_fixture(samples(evidence)[case][0])
                                details[case] = accepts(matcher.deep_copy(), encode(text))
                            extended[name] = details
                        except Exception as exc:
                            extended[name] = f"rejected: {type(exc).__name__}"
                timings = {}
                for condition, schema in (("A", original), ("B", spec)):
                    timing, outcomes = grammar_probe(session, schema, samples(evidence), condition, evidence)
                    probed[condition].update(outcomes)
                    timings[condition] = timing
                entry = {"ordinal": ordinal, "stratum": row["stratum"], "instruction": instruction, "reaction_context": target_n,
                         "candidate_evidence": evidence_n, "template_overhead_and_token_boundaries": size-instruction-target_n-evidence_n,
                         "input": size, "output_reserve": OUTPUT, "combined": size+OUTPUT, "headroom": CONTEXT-size-OUTPUT,
                         "compile_seconds": timings, "candidate_schema_bytes": len(raw_fixture(spec).encode()),
                         "candidate_schema_sha256": digest(spec)}
                entries.append(entry)
                private.append(entry | {"reaction_id": row["reaction_id"], "messages_sha256": digest(texts),
                                        "rendered_sha256": sha256(rendered.encode()).hexdigest(),
                                        "ordered_evidence_sha256": digest(evidence)})
            check(not session.attempts and session.model is None, "Preparation unexpectedly executed inference")
    finally:
        check(before == protected(), "Existing protected artifacts changed")
    groups = {"all": entries, **{s: [r for r in entries if r["stratum"] == s] for s in sorted({r["stratum"] for r in entries})}}
    distributions = {k: {"population": len(v), "fits": sum(r["headroom"] >= 0 for r in v),
                         "over": sum(r["headroom"] < 0 for r in v), "minimum_headroom": min(r["headroom"] for r in v),
                         "total_input_tokens": sum(r["input"] for r in v),
                         **{p: stats([r[p] for r in v]) for p in ("input", "combined", "instruction", "reaction_context",
                                                                 "candidate_evidence", "template_overhead_and_token_boundaries")}}
                     for k, v in groups.items()}
    write_new(PRIVATE / "sizing.private.json", private)
    write_new(REPORT, {"condition": CONFIG, "lineage": lineage, "protected_files": len(before),
                       "protected_inventory_sha256": digest(before), "fingerprint_verification": proofs[0][1],
                       "distributions": distributions, "longest_anonymous": sorted(entries, key=lambda x: -x["input"])[:5],
                       "grammar_fixtures": {k: dict(v) for k, v in probed.items()}, "expanded_constructs": extended,
                       "grammar_setup_seconds": {k: stats([e["compile_seconds"][k] for e in entries]) for k in probed},
                       "candidate_schema_bytes": stats([e["candidate_schema_bytes"] for e in entries]),
                       "ordered_candidate_schema_hashes_sha256": digest([e["candidate_schema_sha256"] for e in entries]),
                       "original_schema": original, "original_schema_sha256": digest(original),
                       "prompt_manifest_sha256": digest(private), "maximum_generated_tokens": len(rows)*OUTPUT,
                       "generative_calls": 0, "qwen_weights_loaded": False})
    print(json.dumps({"distributions": distributions, "grammar": probed, "expanded": extended}))


if __name__ == "__main__":
    assess()
