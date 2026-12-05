"""Software-only checks. Run directly when native SBML imports are unavailable."""
import ast
from copy import deepcopy
from hashlib import sha256
import json
import sys
from types import SimpleNamespace
import unittest

from local_qwen import validate_json
from prompt10b_identity import (
    BATCH_SIZE, CONFIG, Dispatcher, EXPECTED, HERE, Halt, IdentitySession, MODEL, OUTPUT_LIMIT, RANKED, REPAIR, REPO,
    Repairable,
    digest, fixture, identity_callable, load_json, offline, positional_schema,
    probe, units, verify_inputs,
)


def archived_schema_functions():
    """Extract side-effect-free production functions; no model context is rebuilt here."""
    path = REPO / "core/identity_support.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in {"_response_format", "_parse_response"}]
    from typing import Any, Dict

    env = {"json": json, "Dict": Dict, "Any": Any}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return env["_response_format"]()["json_schema"]["schema"], env["_parse_response"]


def assessment_loop_fixture(pending):
    seen = []
    for start in range(0, len(pending), 20):
        batch = pending[start:start + 20]
        seen.append(_parse_response(query_llm(batch), set(batch)))
    return seen


class IdentityTests(unittest.TestCase):
    def test_batch_adapter_does_not_change_default(self):
        module = SimpleNamespace(assess_species_identity_support=assessment_loop_fixture,
                                 **vars(sys.modules[__name__]))
        pending = list(range(46))
        captured = []

        def capture(batch):
            captured.extend(batch)
            return batch

        adapter = identity_callable(module, capture, lambda raw, expected: len(expected))
        self.assertEqual(adapter(pending), [5] * 9 + [1])
        self.assertEqual(captured, pending)
        default = identity_callable(module, capture, lambda raw, expected: len(expected), 20)
        self.assertEqual(default(pending), [20, 20, 6])

    def test_original_schema_and_application_parser(self):
        original, parse = archived_schema_functions()
        unchanged = deepcopy(original)
        ids = ["beta", "alpha"]
        exact = positional_schema(original, "units", "unit_id", ids)
        replies = fixture(ids)
        raw = json.dumps(replies)
        self.assertEqual(validate_json(raw, original), replies)
        self.assertEqual(validate_json(raw, exact), replies)
        self.assertEqual(list(parse(raw, set(ids))), ids)
        for invalid in ('{"units":[],"units":[]}', '{"units":NaN}', raw + raw):
            with self.assertRaises(ValueError):
                validate_json(invalid, exact)
        with self.assertRaises(ValueError):
            parse(json.dumps(fixture(ids[:1])), set(ids))
        self.assertEqual(original, unchanged)

    @unittest.skipUnless("--archived-grammar" in sys.argv, "Opt-in frozen inputs are private")
    def test_frozen_inputs(self):
        _, ranked, summary = verify_inputs()
        self.assertEqual(len(ranked["population"]), 101)
        self.assertEqual(summary["provisional_eligible"], 56)

    def test_isolated_dispatch_and_bounded_repair(self):
        original, parse = archived_schema_functions()
        schema = positional_schema(original, "units", "unit_id", ["one"])
        wire = {"json_schema": {"schema": original}}
        opts = {"developer_prompt": "identity", "response_format": wire, "model": MODEL,
                "max_completion_tokens": OUTPUT_LIMIT}
        prompt = "identity prompt\nRows:\n[]"
        system = {"role": "system", "content": "identity"}
        text_hash = sha256(prompt.encode()).hexdigest()
        public = {"batch": 1, "messages_sha256": digest([system, {"role": "user", "content": prompt}]),
                  "rendered_sha256": text_hash, "scientific_prompt_sha256": text_hash, "input_tokens": 70,
                  "combined_budget": 70+OUTPUT_LIMIT, "schema_sha256": digest(schema)}
        slots = [{"prompt": prompt, "system": system, "ids": ["one"], "schema": schema, "public": public}]
        events = []
        tokenizer = SimpleNamespace(
            apply_chat_template=lambda messages, **_: messages[1]["content"],
            encode=lambda rendered, **_: range(4097 if rendered.endswith(REPAIR) else 70))
        def generate(messages, spec, limit, *, logical_stage):
            self.assertEqual(logical_stage, "identity_support")
            self.assertEqual(spec, schema)
            self.assertEqual(limit, OUTPUT_LIMIT)
            self.assertEqual(messages[1]["content"], prompt)
            events.append("generated")
            return {"attempt": 1, "stop": "length"}

        session = SimpleNamespace(tokenizer=tokenizer, generate=generate, journal=lambda *_a, **_kw: None)
        dispatch = Dispatcher(SimpleNamespace(_parse_response=parse, _response_format=lambda: wire), session, slots, original)
        for forbidden in ("rank species", "retrieve species", "assign qualifiers", "retrieve reactions",
                          "rank reactions", prompt + "\nReference data"):
            with self.assertRaises(Halt):
                dispatch.provider(forbidden, **opts)
        with self.assertRaises(Repairable):
            dispatch.provider(prompt, **opts)
        with self.assertRaises(Repairable):
            dispatch.provider(prompt + REPAIR, **opts)
        with self.assertRaises(Halt):
            dispatch.provider(prompt + REPAIR, **opts)
        self.assertEqual(events, ["generated"])
        self.assertEqual([p["outcome"] for p in dispatch.calls], ["length", "repair_context_blocked"])
        self.assertEqual(dispatch.parsed, {})

    @unittest.skipUnless("--archived-grammar" in sys.argv, "Opt-in pinned offline grammar check")
    def test_grammar_against_archived_actual_order(self):
        original, parse = archived_schema_functions()
        captured = load_json(RANKED.parent / "identity-sizing.private.json")[0]["prompts"]
        original_hash = load_json(HERE / "prompt10a_ranking_results.json")["identity_support_tokenizer_only"][0]
        items = []
        for row, prior in zip(captured, original_hash["batches"], strict=True):
            self.assertEqual(digest(row["messages"]), prior["messages_sha256"])
            self.assertEqual(digest(original), prior["schema_sha256"])
            self.assertEqual(sha256(row["rendered"].encode()).hexdigest(), prior["rendered_sha256"])
            items.extend(units(row["messages"][1]["content"]))
        self.assertEqual(len(items), 46)
        with offline():
            session = IdentitySession(REPO, CONFIG, lambda *args, **kwargs: None, "species_selection")
            session.prepare()
            system, user = captured[0]["messages"]
            prefix = user["content"].split("\nRows:\n", 1)[0] + "\nRows:\n"
            for index, batch_start in enumerate(range(0, len(items), BATCH_SIZE)):
                batch = items[batch_start:batch_start+BATCH_SIZE]
                ids = [row["unit_id"] for row in batch]
                prompt = prefix + json.dumps(batch, ensure_ascii=False)
                _, _, count = session.encode([system, {"role": "user", "content": prompt}], OUTPUT_LIMIT)
                self.assertEqual(count, EXPECTED[index])
                probe(session, original, positional_schema(original, "units", "unit_id", ids), ids, parse)


if __name__ == "__main__":
    unittest.main(argv=[p for p in sys.argv if p != "--archived-grammar"])
