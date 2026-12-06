"""Test order-independent selected evidence inclusion without `contains`."""
import json

from prompt12a import (
    CONFIG, REPO, HERE, TokenizerOnly, grammar_probe, protected, retrieval, samples, stats,
    strengthened, transport, verified,
)
from runner import digest, write_new


def positional_support_schema(original, evidence):
    schema = strengthened(original, evidence)
    for branch, selected in zip(schema["anyOf"][:-1], evidence, strict=True):
        opts = branch["properties"]["supporting_evidence_ids"]["items"]
        branch["properties"]["supporting_evidence_ids"] = {"anyOf": [
            {"type": "array", "prefixItems": [opts]*i + [{"type": "string", "const": selected["evidence_id"]}],
             "items": opts, "minItems": i+1, "maxItems": 10}
            for i in range(10)
        ]}
    return schema


def run():
    retrieval.audit.setup()
    before = protected()
    rows, _ = verified()
    timings, schema_hashes, sizes = [], [], []
    outcome = {"compiled": 0, "fixtures": 0, "mask_mismatches": {}, "strict_json_negative_probes": 0,
               "field_order_restricted": 0, "first_failure": None}
    try:
        with retrieval.audit.retrieval_only():
            session = TokenizerOnly(REPO, CONFIG, lambda *a, **k: None, "reaction_selection")
            session.prepare()
            for i, row in enumerate(rows, 1):
                evidence = row["selection_candidates"]
                _, original, _, _ = transport(row)
                schema = positional_support_schema(original, evidence)
                cases = samples(evidence)
                a = cases["missing_selected_support"]
                cases["missing_selected_support"] = (a[0], a[1], False, a[3])
                try:
                    elapsed, results = grammar_probe(session, schema, cases, "B", evidence)
                except (RuntimeError, ValueError) as exc:
                    # Do not publish exception text (it could include a frozen identifier).
                    outcome["first_failure"] = {"ordinal": i, "exception": type(exc).__name__}
                    break
                outcome["compiled"] += 1
                for k, v in results.items():
                    if k in outcome:
                        outcome[k] += v
                    else:
                        outcome["mask_mismatches"][k] = outcome["mask_mismatches"].get(k, 0) + v
                timings.append(elapsed)
                schema_hashes.append(digest(schema))
                sizes.append(len(json.dumps(schema, separators=(",", ":"), ensure_ascii=False).encode()))
            assert session.model is None and not session.attempts
    finally:
        assert before == protected()
    result = outcome | {"population": len(rows), "setup_seconds": stats(timings) if len(timings) > 1 else timings,
                        "schema_bytes": stats(sizes) if len(sizes) > 1 else sizes,
                        "ordered_schema_digest": digest(schema_hashes), "generations": 0, "adopted": False}
    write_new(HERE / "prompt12a_positional_support_results.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    run()
