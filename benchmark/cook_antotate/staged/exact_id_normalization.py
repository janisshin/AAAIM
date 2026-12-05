"""Prompt 8 only: positional normalization, using the existing S001 workflow."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

from audit_normalization import PINNED, RUN, SEAL, SOURCE, check, load_json
from local_qwen import Journal, OperationalFailure, QwenSession, normalization_summary, offline, species_messages, validate_json
from runner import CASE, HERE, MODEL_SHA256, REPO, Runner, digest, file_sha, validate, write_new

RUN_ID = "prompt8-qwen-nf4-exact-id"
ROOT = HERE / "_runs"
OUT = ROOT / f"{RUN_ID}.json"
MANIFEST = HERE / f"{RUN_ID}.config.json"
REPAIR = "\n\nThe prior structured response failed application validation: "
PROTECTED = (
    "normalization.qwen.json", "qwen_checkpoint.json", "qwen_runtime.json", "algorithm_manifest.json",
    "qwen_normalization_report.md", "normalization_failure_audit.json",
    "normalization_failure_audit.md", "audit_normalization.py",
    "_runs/prompt7-audit-published/aggregate.json", "_runs/prompt7-audit-published/private_diagnostics.json",
    "_runs/prompt7-audit-verify/aggregate.json", "_runs/prompt7-audit-verify/private_diagnostics.json",
    "_runs/prompt7-audit/aggregate.json", "_runs/prompt7-audit/private_diagnostics.json",
    "_runs/prompt7-audit-final/aggregate.json", "_runs/prompt7-audit-final/private_diagnostics.json",
)


def exact_schema(original, ids):
    if not ids or any(type(sid) is not str or not sid for sid in ids) or len(set(ids)) != len(ids):
        raise ValueError("Exact-ID batch requires nonempty unique string IDs")
    schema = deepcopy(original)
    entities = schema["properties"]["entities"]
    row = entities.pop("items")
    if row["properties"]["id"] != {"type": "string"} or "id" not in row["required"]:
        raise ValueError("Unexpected original normalization ID schema")
    tuples = []
    for sid in ids:
        positioned = deepcopy(row)
        positioned["properties"]["id"]["const"] = sid
        tuples.append(positioned)
    entities.update(prefixItems=tuples, minItems=len(ids), maxItems=len(ids), items=False)
    return schema


def positional_probe(session, schema, ids):
    """CPU token-mask checks; never call the language model."""
    doc = {"entities": [{"id": sid, "entity_type": "unknown", "names": [], "components": []}
                        for sid in ids], "reason": ""}
    def tokens(value):
        return session.tokenizer.encode(json.dumps(value, ensure_ascii=False), add_special_tokens=False)

    start = perf_counter()
    matcher = session.matcher(schema)
    elapsed = perf_counter() - start
    seq = tokens(doc)
    for token in seq:
        mask = matcher.compute_bitmask()
        check(mask[token // 8] >> (token % 8) & 1, "Valid positional token blocked")
        check(not any(mask[i // 8] >> (i % 8) & 1 for i in session.eos), "Premature EOS allowed")
        check(matcher.consume_token(token), "Valid positional token rejected")
    check(matcher.is_accepting(), "Complete positional document not accepting")
    mask = matcher.compute_bitmask()
    check(all(mask[i // 8] >> (i % 8) & 1 for i in session.eos), "Completed EOS blocked")

    rows = doc["entities"]
    def altered(first):
        return [first, *rows[1:]]
    invalid = [
        rows[:-1], [*rows, rows[0]], altered(rows[0] | {"id": "not_an_approved_id"}),
        altered(rows[0] | {"entity_type": "invalid"}), altered(rows[0] | {"names": [42]}),
        altered({k: v for k, v in rows[0].items() if k != "components"}),
        altered(rows[0] | {"extra": True}),
        altered(rows[0] | {"components": [{"type": "unknown", "names": ["example"]}]}),
    ]
    if len(rows) > 1:
        invalid += [[rows[1], rows[0], *rows[2:]], altered(rows[0] | {"id": ids[1]})]
    for bad in invalid:
        matcher = session.matcher(schema)
        check(not (matcher.consume_tokens(tokens(doc | {"entities": bad})) and matcher.is_accepting()),
              "Decoder accepted an invalid positional document")
    return elapsed


class ExactSession(QwenSession):
    def generate(self, messages, schema, output_limit, *, logical_stage):
        if logical_stage != "normalization" or schema != self.original:
            raise PermissionError("Positional constraint is normalization-only and requires the original schema")
        prompt = messages[1]["content"]
        original, marker, feedback = prompt.partition(REPAIR)
        slot = self.requests.get(original)
        if slot is None or messages[0] != slot["messages"][0] or output_limit != 4096:
            raise PermissionError("Prompt, role, or token limit outside the exact-ID approval")
        batch, constrained = slot["batch"], slot["schema"]
        if marker:
            if (not feedback.endswith(". Return every requested ID exactly once and obey the schema.")
                    or (batch, False) not in self.dispatch):
                raise PermissionError("Unexpected semantic repair request")
        elif batch != 1 + sum(not repair for _, repair in self.dispatch):
            raise PermissionError("Initial batches must run in approved order")
        if (batch, bool(marker)) in self.dispatch:
            raise PermissionError("Unapproved repeated attempt")
        self.dispatch.append((batch, bool(marker)))
        self.grammar_seconds = None
        record = super().generate(messages, constrained, output_limit, logical_stage=logical_stage)
        record.update(batch=batch, repair=bool(marker), grammar_seconds=self.grammar_seconds,
                      original_schema_sha256=digest(schema), original_schema_status="not_validated")
        if record["stop"] == "eos":
            try:
                validate_json(record["raw"], schema)
                record["original_schema_status"] = "valid"
            except ValueError as exc:
                record.update(original_schema_status="invalid", original_schema_error=str(exc))
        proof = {k: record[k] for k in ("attempt", "batch", "repair", "grammar_seconds",
                 "original_schema_sha256", "schema_sha256", "original_schema_status", "schema_status")}
        self.journal("exact_id_validation", **proof)
        if record["stop"] == "eos" and (record["schema_status"], record["original_schema_status"]) != ("valid", "valid"):
            raise OperationalFailure("exact_id_enforcement_defect", "Completed constrained output failed independent structural validation")
        return record

    def matcher(self, schema):
        start = perf_counter()
        result = super().matcher(schema)
        self.grammar_seconds = perf_counter() - start
        return result


class ExactRunner(Runner):
    def contract(self, stage, config, artifact=None):
        if stage != "normalization" or artifact is not None:
            raise PermissionError("Prompt 8 authorizes only independent S001 normalization")
        return super().contract(stage, config) | {"experiment_manifest_sha256": digest(self.manifest)}


def protected():
    paths = {name: file_sha(HERE / name) for name in PINNED.keys() | set(PROTECTED)}
    check({name: paths[name] for name in PINNED} == PINNED, "Protected baseline changed")
    check(file_sha(SOURCE) == MODEL_SHA256, "S001 fingerprint changed")
    return dict(sorted(paths.items()))


def prepare(api, session, baseline):
    ids = api.species_ids(str(SOURCE))
    check(ids == baseline["population"] and len(set(ids)) == 101, "Source population changed")
    auto = api.constants.EntityType.AUTO
    session.original = api.w._normalization_response_format(auto)["json_schema"]["schema"]
    system = api.llm.get_system_prompt(auto)
    session.requests, session.dispatch = {}, []
    batches = []
    initial = [baseline["local_attempts"][i] for i in (0, 1, 2, 4, 6)]
    for batch, (old, chunk, start) in enumerate(zip(initial, baseline["chunks"], range(0, 101, 25), strict=True), 1):
        requested = ids[start:start+25]
        check(requested == chunk["ids"], "Batch membership changed")
        prompt = api.info.format_prompt(str(SOURCE), requested, auto, structured_output=True, context=True)
        messages = species_messages(prompt, system, auto, api.llm.get_system_prompt)
        rendered, _, count = session.encode(messages, 4096)
        rendered_hash = sha256(rendered.encode()).hexdigest()
        check((digest(messages), rendered_hash, count, digest(session.original)) ==
              (old["messages_sha256"], old["rendered_sha256"], old["usage"]["input_tokens"], old["schema_sha256"]),
              "Original schema, prompt, or token count drift")
        constraint = exact_schema(session.original, requested)
        elapsed = positional_probe(session, constraint, requested)
        doc = {"entities": [{"id": sid, "entity_type": "unknown", "names": [], "components": []}
                            for sid in requested], "reason": ""}
        raw = json.dumps(doc)
        validate_json(raw, session.original)
        validate_json(raw, constraint)
        api.w._parse_structured_normalization(raw, requested, auto)
        session.requests[prompt] = {"batch": batch, "messages": messages, "schema": constraint}
        session.journal("positional_probe", batch=batch, matcher_seconds=elapsed)
        batches.append({"batch": batch, "count": len(requested), "ordered_ids_sha256": digest(requested),
                        "schema_sha256": digest(constraint), "messages_sha256": digest(messages),
                        "rendered_sha256": rendered_hash, "input_tokens": count, "max_total_tokens": count+4096})
    return batches


def main():
    if sys.argv[1:] not in (["--execute"], ["--preflight"]):
        raise SystemExit("Use --preflight (no weights loaded) or --execute (Prompt 8 only)")
    execute = sys.argv[1] == "--execute"
    if Path(sys.executable).resolve() != (REPO.parents[2] / "aaaim/Scripts/python.exe").resolve():
        raise SystemExit("Use the existing aaaim interpreter")
    start = perf_counter()
    before = protected()
    config = load_json(HERE / "normalization.qwen.json")
    algorithm = load_json(HERE / "algorithm_manifest.json")
    for rel, want in algorithm["files"].items():
        check(file_sha(REPO / rel) == want, f"Production fingerprint drift: {rel}")
    frozen = load_json(ROOT / f"{RUN}.json")
    baseline = validate(frozen, "normalization", MODEL_SHA256, digest(algorithm))
    check(frozen["sha256"] == SEAL and baseline["config"] == config, "Baseline seal/config drift")
    sys.path.insert(0, str(REPO))
    try:
        with offline():
            from production_adapter import ProductionAPI
            journal_path = OUT.with_suffix(".journal.jsonl")
            csv_path = OUT.with_suffix(".species.csv")
            approval_path = HERE / "_approvals" / f"normalization.{RUN_ID}.json"
            if execute:
                check(not any(p.exists() for p in (OUT, journal_path, csv_path, approval_path)),
                      "Refusing to overwrite or rerun Prompt 8")
            journal = Journal(journal_path) if execute else lambda *args, **kwargs: None
            session = ExactSession(REPO, config, journal, "normalization")
            session.prepare()
            api = ProductionAPI(REPO, local_qwen=session)
            batches = prepare(api, session, baseline)
            public = {"condition": "fixed_order_exact_id", "run_id": RUN_ID, "baseline_seal": SEAL,
                      "source_sha256": MODEL_SHA256, "original_schema_sha256": digest(session.original),
                      "batches": batches, "config": config,
                      "implementation_sha256": {name: file_sha(HERE / name) for name in
                                                ("exact_id_normalization.py", "runner.py", "production_adapter.py", "local_qwen.py")},
                      "algorithm_sha256": digest(algorithm),
                      "protected_public_sha256": {k: v for k, v in before.items() if not k.startswith("_")}}
            if not execute:
                print(json.dumps(public, indent=2))
                return
            check(load_json(MANIFEST) == public, "Published preflight manifest does not match verified execution")
            runner = ExactRunner(api, SOURCE, MODEL_SHA256, digest(algorithm))
            runner.manifest = public
            contract = runner.contract("normalization", config)
            approval = {"approved": True, "user_authorization": "Prompt 8: fixed-order exact-ID S001 normalization only",
                        "contract": contract, "contract_sha256": digest(contract)}
            write_new(approval_path, approval)
            runner.approval("normalization", config, None, load_json(approval_path))
            journal("run_start", approval_contract_sha256=digest(contract), manifest_sha256=digest(public))
            output = runner.normalize(config, approval)
            payload = output["payload"] | {"experiment_manifest_sha256": digest(public),
                                          "comparison_baseline_seal": SEAL,
                                          "experiment_approval_sha256": digest(contract)}
            output = runner._output("normalization", payload)
            write_new(OUT, output)
            normalization_summary(output, csv_path)
            saved = load_json(OUT)
            validate(saved, "normalization", MODEL_SHA256, digest(algorithm))
            check(saved == output and len(saved["payload"]["entities"]) == 101, "Freeze verification")
            journal("frozen", sha256=saved["sha256"], file_sha256=file_sha(OUT), csv_sha256=file_sha(csv_path),
                    wall_seconds=perf_counter()-start)
            print(json.dumps({"seal": saved["sha256"], "file_sha256": file_sha(OUT)}))
    finally:
        check(protected() == before, "Protected artifacts changed during Prompt 8")


if __name__ == "__main__":
    main()
