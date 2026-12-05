"""Prompt 10B identity-only checkpoint, using the checksum-bound production routine."""
import ast
from collections import Counter
import csv
from hashlib import sha256
import inspect
import json
from pathlib import Path
import sys
from time import perf_counter

from audit_normalization import check, load_json
from local_qwen import MODEL, Journal, QwenSession, contract_options, offline, species_messages, validate_json
from prompt10a_analysis import rank_summary, verified, verify_prior_evaluation
from prompt10a_rank import (
    FILENAME as RANKED, FREEZE_BYTES, FREEZE_SEAL, PRIMARY_SEAL, S001,
    positional_schema, protected as earlier,
)
from prompt9_retrieval import FILE as PRIMARY_BYTES, FROZEN, NORMALIZATION, RETRIEVED, primary
from runner import HERE, MODEL_SHA256, REPO, canonical, digest, file_sha, seal, validate, write_new

RUN = HERE / "_runs/prompt10b-identity"
OUT = RUN / "identity-supported-provisional.json"
APPROVAL = HERE / "_approvals/identity-support.prompt10b.json"
MANIFEST = HERE / "prompt10b_identity_config.json"
PARENT = "c5c54ce12ffe5d3333a52f1e953912740a9f7137681dad8997b1c96b742b92f5"
PARENT_BYTES = "6ce999020d2890de669987fe3dca5da91886c863ffcac7b32f389fd22d0832fa"
EXPECTED = [1749, 1561, 1486, 2753, 2190, 3227, 2197, 2259, 1091, 416]
BATCH_SIZE, OUTPUT_LIMIT, MAX_REQUESTS = 5, 4096, 20
REPAIR = "\nReturn every unit exactly once."
CONFIG = {"model": MODEL, "local_qwen": contract_options("species_selection"), "effort": "low",
          "logical_batch_size": BATCH_SIZE, "max_completion_tokens": OUTPUT_LIMIT,
          "max_logical_requests": MAX_REQUESTS, "provider_max_retries": 0, "sdk_max_retries": 0}


def protected():
    verify_prior_evaluation()
    paths = (RANKED, RANKED.parent / "ranking-review.csv", RANKED.parent / "journal.jsonl",
             RANKED.parent / "freeze-proof.json", HERE / "prompt10a_ranking_config.json",
             HERE / "_approvals/species-ranking.prompt10a.json")
    return earlier() | {str(p): file_sha(p) for p in paths}


def verify_inputs():
    check(file_sha(S001) == MODEL_SHA256, "S001 checksum")
    for path, want_seal, want_bytes in ((NORMALIZATION, PRIMARY_SEAL, PRIMARY_BYTES),
                                       (FROZEN, FREEZE_SEAL, FREEZE_BYTES), (RANKED, PARENT, PARENT_BYTES)):
        check(file_sha(path) == want_bytes and load_json(path)["sha256"] == want_seal,
              f"Frozen input checksum: {path.name}")
    data, ranked, prior, prior_journal = verified()
    norm = load_json(NORMALIZATION)
    check(primary(norm["algorithm_sha256"], ranked["population"])["payload"] == data["normalization"],
          "Frozen retrieval does not embed unchanged primary predictions")
    outcome = rank_summary(data, ranked, prior, prior_journal)
    return data, ranked, outcome


def identity_callable(module, provider, parser, batch_size=BATCH_SIZE):
    """Clone the one production function privately; change only loop step and slice width."""
    original = module.assess_species_identity_support
    tree = ast.parse(inspect.getsource(original))
    fn, = tree.body
    check(isinstance(fn, ast.FunctionDef), "Unexpected production identity routine")
    loops = [n for n in fn.body if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
             and isinstance(n.iter.func, ast.Name) and n.iter.func.id == "range"
             and ast.unparse(n.iter) == "range(0, len(pending), 20)"]
    loop, = loops
    check(ast.unparse(loop.target) == "start" and ast.unparse(loop.body[0]) == "batch = pending[start:start + 20]",
          "Identity batch loop changed")
    loop.iter.args[2].value = batch_size
    loop.body[0].value.slice.upper.right.value = batch_size
    env = dict(vars(module), query_llm=provider, _parse_response=parser)
    exec(compile(tree, inspect.getsourcefile(original), "exec"), env)
    return env[fn.name]


def units(prompt, repair=False):
    base = prompt.removesuffix(REPAIR) if repair else prompt
    return json.loads(base.split("\nRows:\n", 1)[1])


def input_messages(prompt, options):
    return species_messages(prompt, options["developer_prompt"], "chemical", lambda _: "")


def fixture(ids, statuses=("supported", "unresolved")):
    return {"units": [{"unit_id": sid, "status": statuses[i % len(statuses)], "reason": "fixture",
                       "note": "fixture note"} for i, sid in enumerate(ids)]}


def probe(session, original, schema, ids, parser):
    def tok(doc):
        return session.tokenizer.encode(json.dumps(doc, ensure_ascii=False), add_special_tokens=False)

    doc = fixture(ids)
    matcher = session.matcher(schema)
    for token in tok(doc):
        mask = matcher.compute_bitmask()
        check(mask[token // 8] >> (token % 8) & 1 and
              not any(mask[i // 8] >> (i % 8) & 1 for i in session.eos), "Identity mask or premature EOS defect")
        check(matcher.consume_token(token), "Valid identity token rejected")
    check(matcher.is_accepting(), "Completed identity document not accepting")
    mask = matcher.compute_bitmask()
    check(all(mask[i // 8] >> (i % 8) & 1 for i in session.eos), "EOS not permitted")
    for valid in (doc, fixture(ids, ("supported",)), fixture(ids, ("unresolved",))):
        raw = json.dumps(valid, ensure_ascii=False)
        validate_json(raw, original)
        validate_json(raw, schema)
        check(set(parser(raw, set(ids))) == set(ids), "Production identity parser incompatible")
        matcher = session.matcher(schema)
        check(matcher.consume_tokens(tok(valid)) and matcher.is_accepting(), "Valid status combination rejected")
    rows = doc["units"]
    bad = [rows[:-1], [*rows, rows[0]], [rows[0] | {"unit_id": "unexpected"}, *rows[1:]],
           [rows[0] | {"status": "invalid"}, *rows[1:]],
           [rows[0] | {"reason": 1}, *rows[1:]],
           [rows[0] | {"extra": True}, *rows[1:]],
           [{k: v for k, v in rows[0].items() if k != "note"}, *rows[1:]]]
    if len(ids) > 1:
        bad += [[rows[1], rows[0], *rows[2:]], [rows[0] | {"unit_id": ids[1]}, *rows[1:]]]
    for child in bad:
        matcher = session.matcher(schema)
        check(not (matcher.consume_tokens(tok({"units": child})) and matcher.is_accepting()),
              "Identity grammar accepted invalid document")


class IdentitySession(QwenSession):
    def matcher(self, schema):
        start = perf_counter()
        result = super().matcher(schema)
        self.matcher_seconds = perf_counter() - start
        return result


class Halt(BaseException):
    """Stop the checkpoint, not a production semantic-repair exception."""


def collect(module, frame, selected, session):
    slots, pending = [], []
    original = module._response_format()["json_schema"]["schema"]

    def capture_checked(prompt, **options):
        batch = units(prompt)
        ids = [r["unit_id"] for r in batch]
        check(options["response_format"] == module._response_format() and options["model"] == MODEL
              and options["max_completion_tokens"] == OUTPUT_LIMIT, "Identity preflight wire contract")
        check(all(r["species_id"] == r["unit_id"] and r["selected_identifiers"] == [
            {"id": selected[r["species_id"]]["provisional_candidate"]["annotation"],
             "name": selected[r["species_id"]]["provisional_candidate"]["annotation_label"]}] for r in batch),
            "Context or frozen provisional candidate changed")
        pending.extend(ids)
        messages = input_messages(prompt, options)
        rendered, _, count = session.encode(messages, OUTPUT_LIMIT)
        spec = positional_schema(original, "units", "unit_id", ids)
        probe(session, original, spec, ids, module._parse_response)
        public = {"batch": len(slots)+1, "units": len(ids), "ordered_units_sha256": digest(ids),
                  "original_schema_sha256": digest(original), "schema_sha256": digest(spec),
                  "schema_bytes": len(canonical(spec)), "scientific_prompt_sha256": sha256(prompt.encode()).hexdigest(),
                  "messages_sha256": digest(messages), "rendered_sha256": sha256(rendered.encode()).hexdigest(),
                  "input_tokens": count, "max_output_tokens": OUTPUT_LIMIT, "combined_budget": count+OUTPUT_LIMIT,
                  "context_headroom": 8192-count-OUTPUT_LIMIT}
        slots.append({"prompt": prompt, "system": messages[0], "ids": ids, "schema": spec, "public": public})
        return json.dumps(fixture(ids, ("unresolved",)))

    def capture(prompt, **options):
        try:
            return capture_checked(prompt, **options)
        except Exception as exc:
            raise Halt(f"Identity preflight failed: {exc}") from exc

    sized = run_identity(module, frame, capture, module._parse_response)
    plan = load_json(HERE / "prompt10a_ranking_results.json")["identity_support_tokenizer_only"][0]
    private = load_json(RANKED.parent / "identity-sizing.private.json")[0]
    old_items = []
    for archived, proof in zip(private["prompts"], plan["batches"], strict=True):
        check(digest(archived["messages"]) == proof["messages_sha256"] and
              digest(original) == proof["schema_sha256"], "Archived identity sizing evidence differs from Prompt 10A")
        old_items.extend(units(archived["messages"][1]["content"]))
    system, archived_user = private["prompts"][0]["messages"]
    prefix = archived_user["content"].split("\nRows:\n", 1)[0]
    check(all(slot["system"] == system and slot["prompt"].split("\nRows:\n", 1)[0] == prefix
              for slot in slots), "Scientific identity instructions differ")
    new_items = [r for slot in slots for r in units(slot["prompt"])]
    check(new_items == old_items and pending == [r["unit_id"] for r in old_items], "Pending order or unchanged context drift")
    deterministic = {r["id"]: r["identity_status"] for r in sized.to_dict("records") if r["id"] not in pending}
    modeled = Counter(selected[i]["origin"] for i in pending)
    clear = Counter(selected[i]["origin"] for i, s in deterministic.items() if s == "supported")
    check(len(set(pending)) == 46 and len(deterministic) == 10 and
          modeled == plan["pending_origins"] == {"llm_selected": 37, "single_candidate_bypass": 9}
          and clear == {"llm_selected": 8, "single_candidate_bypass": 2}, "Production assessment population drift")
    check([s["public"]["input_tokens"] for s in slots] == EXPECTED and
          [len(s["ids"]) for s in slots] == [5]*9+[1], "Five-unit budgets or composition drift")
    return slots, original, deterministic


def run_identity(module, frame, provider, parser):
    return identity_callable(module, provider, parser)(
        frame, model_file=str(S001), llm_model=MODEL, effort="low", max_completion_tokens=OUTPUT_LIMIT)


class Dispatcher:
    def __init__(self, module, session, slots, original):
        self.module, self.session, self.slots, self.original = module, session, slots, original
        self.by_prompt = {s["prompt"]: s for s in slots}
        self.calls, self.parsed, self.current = [], {}, None

    def provider(self, prompt, **options):
        try:
            return self._request(prompt, options)
        except Repairable:
            raise
        except Exception as exc:
            raise Halt(f"Identity transport failure: {exc}") from exc

    def _request(self, prompt, options):
        repair = prompt.endswith(REPAIR)
        base = prompt.removesuffix(REPAIR) if repair else prompt
        slot = self.by_prompt.get(base)
        messages = input_messages(prompt, options)
        require = (slot is not None and messages[0] == slot["system"] and options["model"] == MODEL and
                   options["max_completion_tokens"] == OUTPUT_LIMIT and
                   options["response_format"] == self.module._response_format())
        if not require or len(self.calls) >= MAX_REQUESTS:
            raise Halt("Unapproved identity prompt, role, schema, or request budget")
        batch = slot["public"]["batch"]
        if (repair and (not self.calls or self.calls[-1]["batch"] != batch or self.calls[-1]["repair"]
                        or self.calls[-1]["application_valid"] is True)
                or not repair and batch != 1+sum(not x["repair"] for x in self.calls)):
            raise Halt("Identity dispatch order or repair differs from approval")
        session = self.session
        rendered = session.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        count = len(session.tokenizer.encode(rendered, add_special_tokens=False, truncation=False))
        p = {"batch": batch, "units": len(slot["ids"]), "repair": repair, "messages_sha256": digest(messages),
             "scientific_prompt_sha256": sha256(prompt.encode()).hexdigest(),
             "rendered_sha256": sha256(rendered.encode()).hexdigest(), "input_tokens": count,
             "combined_budget": count+OUTPUT_LIMIT, "headroom": 8192-count-OUTPUT_LIMIT,
             "schema_sha256": digest(slot["schema"]), "generation_attempt": None, "application_valid": None}
        if not repair and any(p[k] != slot["public"][k] for k in (
                "messages_sha256", "rendered_sha256", "scientific_prompt_sha256", "input_tokens",
                "combined_budget", "schema_sha256")):
            raise Halt("Initial rendered identity request differs from the verified manifest")
        self.calls.append(p)
        self.current = (p, slot)
        if p["headroom"] < 0:
            p["outcome"] = "repair_context_blocked" if repair else "initial_context_blocked"
            session.journal("identity_transport", **p)
            if not repair:
                raise Halt("Initial identity prompt exceeded context")
            raise Repairable("Identity repair blocked by approved context")
        session.matcher_seconds = None
        record = session.generate(messages, slot["schema"], OUTPUT_LIMIT, logical_stage="identity_support")
        p.update(generation_attempt=record["attempt"], outcome=record["stop"], matcher_seconds=session.matcher_seconds,
                 original_valid=None, strengthened_valid=None)
        if record["stop"] == "eos":
            try:
                validate_json(record["raw"], self.original)
                p["original_valid"] = True
            except ValueError:
                p["original_valid"] = False
            p["strengthened_valid"] = record["schema_status"] == "valid"
            session.journal("identity_transport", **p)
            if not (p["original_valid"] and p["strengthened_valid"]):
                raise Halt("Completed response failed exact-ID or original structural validation")
            return record["raw"]
        session.journal("identity_transport", **p)
        if record["stop"] == "length":
            raise Repairable("Incomplete identity response")
        raise Halt(f"Operational stop in identity assessment: {record['stop']}")

    def parse(self, raw, expected):
        p, slot = self.current
        if expected != set(slot["ids"]):
            raise Halt("Production parser received a different unit set")
        try:
            parsed = self.module._parse_response(raw, expected)
        except Exception as exc:
            p["application_valid"] = False
            self.session.journal("identity_application", batch=p["batch"], repair=p["repair"], valid=False, error=str(exc))
            raise
        p["application_valid"] = True
        self.session.journal("identity_application", batch=p["batch"], repair=p["repair"], valid=True)
        self.parsed.update(parsed)
        return parsed


class Repairable(ValueError):
    """Transport outcome that may enter the unchanged application repair path."""


def output_rows(ranked, assessed, deterministic, slots, dispatch):
    from production_adapter import rows

    current = {r["id"]: r for r in rows(assessed)}
    by_id = {i: s["public"]["batch"] for s in slots for i in s["ids"]}
    out = {}
    for sid, rank in ranked["entities"].items():
        decision = current.get(sid, {})
        status = decision.get("identity_status", "not_applicable")
        batch = by_id.get(sid)
        calls = [c for c in dispatch.calls if c["batch"] == batch]
        if not rank["eligible_for_identity_support"]:
            origin = "no_provisional_identity"
        elif sid in deterministic:
            check(deterministic[sid] == status, "Deterministic identity status drift")
            origin = "deterministic_clear_label_supported" if status == "supported" else "deterministic_unresolved_or_excluded"
        elif sid in dispatch.parsed:
            origin = "llm_supported" if status == "supported" else "explicit_llm_unresolved"
        else:
            check(calls and status == "unresolved", "Unavailable decision accounting")
            origin = ("repair_context_blocked" if calls[-1]["outcome"] == "repair_context_blocked" else
                      "invalid_or_incomplete")
        chosen = rank["provisional_candidate"]
        if chosen:
            check(decision["annotation"] == chosen["annotation"], "Identity routine replaced selected candidate")
        out[sid] = {"predicted_type": rank["predicted_type"], "effective_type": rank["effective_type"],
                    "selection_origin": rank["origin"], "provisional_candidate": chosen,
                    "original_retrieval_rank": chosen["candidate_rank"] if chosen else None,
                    "identity_status": status, "identity_provenance": origin, "reason": decision.get("identity_reason", ""),
                    "note": decision.get("Note", ""), "modeled_reason": dispatch.parsed.get(sid, {}).get("reason"),
                    "modeled_note": dispatch.parsed.get(sid, {}).get("note"),
                    "assessment_unit": sid if batch else None, "batch": batch,
                    "validation": "application_valid" if sid in dispatch.parsed else "unavailable" if batch else "not_applicable",
                    "repair_status": ("repaired" if sid in dispatch.parsed else calls[-1]["outcome"])
                                     if len(calls) > 1 else "not_needed" if calls else "not_applicable",
                    "failure": [c["outcome"] for c in calls] if calls and sid not in dispatch.parsed else [],
                    "eligible_for_qualifier": status == "supported" and chosen is not None}
    return out


def execute(call):
    if Path(sys.executable).resolve() != (REPO.parents[2] / "aaaim/Scripts/python.exe").resolve():
        raise SystemExit("Use the existing aaaim interpreter")
    sys.path.insert(0, str(REPO))
    before = protected()
    started = perf_counter()
    journal = None
    try:
        with offline():
            import pandas as pd
            _, ranked, _ = verify_inputs()
            from core import identity_support
            selected = {i: r for i, r in ranked["entities"].items() if r["eligible_for_identity_support"]}
            check(Counter(r["origin"] for r in selected.values()) ==
                  {"llm_selected": 45, "single_candidate_bypass": 11}, "Provisional origin coverage")
            frame = pd.DataFrame([r["provisional_candidate"] for r in selected.values()])
            if call:
                check(not RUN.exists() and not APPROVAL.exists(), "Refusing to overwrite Prompt 10B")
            preflight_events = []
            session = IdentitySession(REPO, CONFIG, lambda event, **info: preflight_events.append((event, info)),
                                      "species_selection")
            session.prepare()
            slots, original, deterministic = collect(identity_support, frame, selected, session)
            algorithm = load_json(RANKED)["algorithm_sha256"]
            names = ("prompt10b_identity.py", "prompt10a_rank.py", "prompt10a_analysis.py", "local_qwen.py",
                     "runner.py", "production_adapter.py", "test_prompt10b_identity.py")
            manifest = {"run_id": RUN.name, "config": CONFIG, "source_sha256": MODEL_SHA256, "algorithm_sha256": algorithm,
                        "primary_normalization_seal": PRIMARY_SEAL, "frozen_retrieval_seal": FREEZE_SEAL,
                        "primary_normalization_serialized_sha256": PRIMARY_BYTES,
                        "frozen_retrieval_serialized_sha256": FREEZE_BYTES,
                        "retrieval_stage_seal": load_json(RETRIEVED)["sha256"],
                        "ranking_seal": PARENT, "ranking_serialized_sha256": PARENT_BYTES,
                        "ordered_provisional_sha256": digest([[sid, r["origin"], r["provisional_candidate"]]
                                                               for sid, r in selected.items()]),
                        "deterministic_trace_sha256": digest(deterministic),
                        "batches": [s["public"] for s in slots], "code_sha256": {p: file_sha(HERE / p) for p in names},
                        "policies": {"clear_label_support": "existing production low-effort",
                                     "validation": "both schemas and unchanged production parser",
                                     "repairs_per_batch": 1, "exact_scope": "identity_support_only",
                                     "excludes": ["qualifier_assignment", "ranking", "retrieval", "reaction_annotation"]}}
            if not call:
                print(json.dumps(manifest, indent=2))
                return
            check(load_json(MANIFEST) == manifest, "Identity approval manifest drift")
            journal = Journal(RUN / "journal.jsonl")
            session.journal = journal
            for event, info in preflight_events:
                journal(event, **info)
            signed = {"approved": True, "contract": manifest, "contract_sha256": digest(manifest),
                      "user_authorization": "Prompt 10B: low-effort five-unit exact-ID identity support only"}
            write_new(APPROVAL, signed)
            check(load_json(APPROVAL) == signed, "Identity approval serialization")
            journal("identity_approved", contract_sha256=digest(manifest))
            dispatch = Dispatcher(identity_support, session, slots, original)
            assessed = run_identity(identity_support, frame, dispatch.provider, dispatch.parse)
            check(sum(not c["repair"] for c in dispatch.calls) == 10, "Incomplete identity run")
            entities = output_rows(ranked, assessed, deterministic, slots, dispatch)
            payload = {"population": ranked["population"], "entities": entities, "approval_sha256": digest(manifest),
                       "logical_attempts": dispatch.calls, "generation_attempts": session.attempts}
            result = seal("species_identity_supported_provisional", MODEL_SHA256, payload,
                          parent_sha256=PARENT, algorithm_sha256=algorithm)
            write_new(OUT, result)
            review = RUN / "identity-review.csv"
            with review.open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["id", *next(iter(entities.values()))])
                writer.writeheader()
                for sid, r in entities.items():
                    writer.writerow({"id": sid, **{k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                                                     for k, v in r.items()}})
            check(validate(load_json(OUT), result["kind"], MODEL_SHA256, algorithm) == payload, "Identity freeze integrity")
            proof = {"canonical_seal": result["sha256"], "serialized_sha256": file_sha(OUT),
                     "review_sha256": file_sha(review), "wall_seconds": round(perf_counter()-started, 3)}
            journal("identity_frozen", **proof)
            write_new(RUN / "freeze-proof.json", proof)
            print(json.dumps(proof))
    except Halt as exc:
        if journal:
            journal("identity_stopped", reason=str(exc))
        raise SystemExit(str(exc)) from exc
    finally:
        check(protected() == before, "Prior artifact changed")


if __name__ == "__main__":
    if sys.argv[1:] not in (["--preflight"], ["--execute"]):
        raise SystemExit("Explicit --preflight or --execute required")
    execute(sys.argv[1:] == ["--execute"])
