"""Tokenizer-only sizing of the existing qualifier workflow, after a verified identity freeze."""
from collections import Counter
from hashlib import sha256
import json
import sys
from unittest.mock import patch

from audit_normalization import check, load_json
from local_qwen import species_messages
from prompt10b_analysis import analyze
from prompt10b_identity import CONFIG, IdentitySession, MODEL, OUT, OUTPUT_LIMIT, REPO, S001, offline
from runner import digest


def sizes():
    sys.path.insert(0, str(REPO))
    with offline():
        from pandas import DataFrame
        from core import qualifier_workflow

        analyze()  # Require a full sealed run; no response or prompt is printed.
        entities = load_json(OUT)["payload"]["entities"]
        supported = {sid: row for sid, row in entities.items() if row["eligible_for_qualifier"]}
        if not supported:
            return {"eligible": 0, "modes": []}
        frame = DataFrame([r["provisional_candidate"] | {"identity_status": r["identity_status"]}
                           for r in supported.values()])
        session = IdentitySession(REPO, CONFIG, lambda *args, **kwargs: None, "species_selection")
        session.prepare()
        limit = session.serving["max_total_tokens"]

        def measure(msg, n):
            rendered = session.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            tokens = len(session.tokenizer.encode(rendered, add_special_tokens=False, truncation=False))
            return {"groups": n, "input_tokens": tokens, "output_allowance": OUTPUT_LIMIT,
                    "combined": tokens+OUTPUT_LIMIT, "headroom": limit-tokens-OUTPUT_LIMIT,
                    "messages_sha256": digest(msg), "rendered_sha256": sha256(rendered.encode()).hexdigest()}

        modes = []
        for effort in ("low", "high"):
            initial, pending, seen, templates = [], [], set(), []

            def capture(prompt, **options):
                check(options["model"] == MODEL and options["max_completion_tokens"] == OUTPUT_LIMIT and
                      options["response_format"] == qualifier_workflow._qualifier_response_format(), "Qualifier fixture contract")
                prefix, data = prompt.split("\nRows:\n", 1)
                groups = json.loads(data)
                ids = [r["row_id"] for r in groups]
                check(0 < len(ids) <= 30 and len(set(ids)) == len(ids) and not seen.intersection(ids),
                      "Unexpected qualifier group or repair")
                check(all(r["species_id"] in supported for r in groups), "Ineligible qualifier group")
                seen.update(ids)
                pending.extend(groups)
                messages = species_messages(prompt, options["developer_prompt"], "chemical", lambda _: "")
                initial.append(measure(messages, len(ids)))
                templates.append((messages[0], prefix + "\nRows:\n"))
                return json.dumps({"rows": [{"row_id": i, "qualifier": "is", "reason": "sizing fixture"} for i in ids]})

            with patch.object(qualifier_workflow, "query_llm", capture):
                table = qualifier_workflow.predict_species_qualifiers(
                    frame, model_file=str(S001), llm_model=MODEL, effort=effort, max_completion_tokens=OUTPUT_LIMIT)
            modeled = {r["species_id"] for r in pending}
            deterministic = Counter(r["qualifier_rule"] for r in table.to_dict(orient="records") if r["id"] not in modeled)
            check(sum(deterministic.values()) + len(modeled) == len(supported), "Qualifier population accounting")
            check(all(t == templates[0] for t in templates), "Cannot re-pack nonidentical qualifier templates")
            recommendation = None
            for size in range(30, 0, -1) if pending else ():
                system, prefix = templates[0]
                proposed = []
                for start in range(0, len(pending), size):
                    batch = pending[start:start+size]
                    text = prefix + json.dumps(batch, ensure_ascii=False)
                    proposed.append(measure([system, {"role": "user", "content": text}], len(batch)))
                if min(b["headroom"] for b in proposed) >= 512:
                    recommendation = {"logical_batch_size": size, "minimum_initial_headroom": 512, "batches": proposed}
                    break
            modes.append({"effort": effort, "production_batches": initial, "modeled_groups": len(pending),
                          "deterministic_rules": dict(deterministic), "sizing_only_recommendation": recommendation})
        return {"eligible": len(supported),
                "excluded_unresolved": sum(r["identity_status"] == "unresolved" for r in entities.values()),
                "selection_origin": dict(Counter(r["selection_origin"] for r in supported.values())),
                "support_provenance": dict(Counter(r["identity_provenance"] for r in supported.values())),
                "qualifier_vocabulary": sorted(qualifier_workflow.QUALIFIERS), "modes": modes}


if __name__ == "__main__":
    if not OUT.exists():
        raise SystemExit("No completed Prompt 10B freeze; qualifier sizing is deferred.")
    print(json.dumps(sizes(), indent=2))
