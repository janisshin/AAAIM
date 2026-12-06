"""Provider-independent response checkpoints; this module cannot generate or retry."""
import hashlib
import json
import os

from audit_normalization import check, load_json
from local_qwen import validate_json
from prompt12a import application, CONTEXT
from runner import digest, file_sha, no_evaluation_data, seal, validate


def strict_json(raw):
    return validate_json(raw, {})


def classified(record, original, evidence, candidate_schema=None):
    """Distinguish transport, syntax, schema, and unchanged application decisions."""
    stop = record["stop"]
    result = {"stop": stop, "strict_json": None, "original_schema": None, "candidate_schema": None,
              "application": None, "answer": None, "application_errors": [], "semantic_diagnostics": []}
    if stop != "eos":
        result["status"] = {"length": "incomplete", "context_overflow": "context_budget_rejected",
                            "runtime_failure": "provider_error"}.get(stop, "provider_error")
        return result
    raw = record["raw"]
    try:
        strict_json(raw)
    except (ValueError, TypeError):
        return result | {"strict_json": False, "status": "invalid_json"}
    result["strict_json"] = True
    try:
        document = validate_json(raw, original)
    except ValueError:
        return result | {"original_schema": False, "status": "schema_invalid"}
    result["original_schema"] = True
    if candidate_schema is not None:
        try:
            validate_json(raw, candidate_schema)
        except ValueError:
            result["candidate_schema"] = False
        else:
            result["candidate_schema"] = True
    state, answer, errors = application(raw, evidence)
    diagnostics = []
    if state == "evidence_noncompliant":
        if not document["abstain"] and document["predicted_kegg_id"] not in {e["kegg_id"] for e in evidence}:
            diagnostics.append("candidate_membership")
        else:
            diagnostics.append("evidence_or_explanation_consistency")
    # Keep production classification and errors even when the experimental
    # schema rejects the document; fail closed if the active schema differs.
    status = "candidate_schema_invalid" if result["candidate_schema"] is False else state
    return result | {"status": status, "application": state,
                     "answer": answer if status in {"selected", "abstained"} else None, "application_errors": errors,
                     "semantic_diagnostics": diagnostics}


def request_binding(*, reaction_id, messages, rendered, original, candidates, input_tokens, candidate_schema=None):
    return {"reaction_id": reaction_id, "messages_sha256": digest(messages),
            "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
            "original_schema_sha256": digest(original), "ordered_evidence_sha256": digest(candidates),
            "candidate_schema_sha256": digest(candidate_schema) if candidate_schema is not None else None,
            "input_tokens": input_tokens}


def write_exclusive(path, record):
    no_evaluation_data(record)
    as_json = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as sink:
        sink.write(as_json)
        sink.flush()
        os.fsync(sink.fileno())


class Checkpoints:
    """One run directory, write-ahead start markers, and immutable terminal records."""
    def __init__(self, path, contract, *, create=False):
        self.path = path
        self.contract = contract
        self.contract_sha = digest(contract)
        required = {"configuration", "retrieval_parent_sha256", "retrieval_serialized_sha256", "requests", "software_fixture"}
        check(set(contract) == required and contract["requests"] and
              len({r["reaction_id"] for r in contract["requests"]}) == len(contract["requests"]), "Selection contract")
        check(contract["software_fixture"] is True, "Formal selection checkpointing not enabled in Prompt 12A")
        file = path / "contract.json"
        if create:
            path.mkdir(parents=True, exist_ok=False)
            write_exclusive(file, {"contract": contract, "sha256": self.contract_sha})
        check(load_json(file) == {"contract": contract, "sha256": self.contract_sha}, "Checkpoint contract or parent mismatch")

    def paths(self, ordinal):
        check(type(ordinal) is int and 1 <= ordinal <= len(self.contract["requests"]), "Checkpoint ordinal")
        base = f"{ordinal:03d}"
        return tuple(self.path / f"{base}.{suffix}.json" for suffix in ("started", "response", "proof"))

    def header(self, ordinal):
        return {"ordinal": ordinal, "contract_sha256": self.contract_sha,
                "retrieval_parent_sha256": self.contract["retrieval_parent_sha256"],
                "retrieval_serialized_sha256": self.contract["retrieval_serialized_sha256"],
                "configuration": self.contract["configuration"], "request": self.contract["requests"][ordinal-1]}

    def start(self, ordinal):
        marker, response, proof = self.paths(ordinal)
        check(not response.exists() and not proof.exists(), "Completed reaction cannot be started again")
        write_exclusive(marker, self.header(ordinal))

    def finish(self, ordinal, transport, original, evidence, candidate_schema=None):
        marker, response, proof = self.paths(ordinal)
        header = self.header(ordinal)
        check(load_json(marker) == header, "Missing or inconsistent start marker")
        binding = header["request"]
        check(binding["original_schema_sha256"] == digest(original) and
              binding["ordered_evidence_sha256"] == digest(evidence) and
              binding["candidate_schema_sha256"] == (digest(candidate_schema) if candidate_schema is not None else None),
              "Terminal response validation inputs disagree with contract")
        if transport["stop"] == "context_overflow":
            check(binding["input_tokens"] + header["configuration"]["max_output_tokens"] > CONTEXT,
                  "Unsubstantiated budget rejection")
        check("raw" in transport and "usage" in transport and "telemetry" in transport, "Incomplete transport audit fields")
        record = header | {"transport": transport,
                           "validation": classified(transport, original, evidence, candidate_schema)}
        write_exclusive(response, record)
        check(digest(load_json(response)) == digest(record), "Response canonical readback")
        write_exclusive(proof, {"record_sha256": digest(record), "serialized_sha256": file_sha(response)})
        return self.read(ordinal)

    def read(self, ordinal):
        marker, response, proof = self.paths(ordinal)
        header = self.header(ordinal)
        if not marker.exists():
            check(not response.exists() and not proof.exists(), "Orphan terminal record")
            return {"status": "unexecuted", "header": header}
        check(load_json(marker) == header, "Start marker mismatch")
        if not response.exists():
            check(not proof.exists(), "Orphan terminal proof")
            return {"status": "interrupted", "header": header}
        check(proof.exists(), "Unverified terminal record (missing proof); preserve for manual review")
        proof_data = load_json(proof)
        check(hashlib.sha256(response.read_bytes()).hexdigest() == proof_data["serialized_sha256"], "Checkpoint serialized checksum mismatch")
        record = load_json(response)
        no_evaluation_data(record)
        check(digest(record) == proof_data["record_sha256"] and all(record[k] == v for k, v in header.items()),
              "Checkpoint canonical digest or contract mismatch")
        return {"status": "terminal", "record": record, "proof": proof_data}

    def aggregate(self, path, *, model_sha, algorithm_sha, extra=None):
        all_rows = [self.read(i) for i in range(1, len(self.contract["requests"]) + 1)]
        # A systemic stop is explicit; never classify missing rows as abstentions.
        check(path.parent == self.path, "Aggregate must stay within the bound run directory")
        check(all(r["status"] == "terminal" for r in all_rows), "Interrupted/unexecuted requests cannot make a complete freeze")
        payload = {"contract_sha256": self.contract_sha, "requests": all_rows, "software_fixture": self.contract["software_fixture"],
                   "metadata": extra or {}}
        # Prompt 12A deliberately cannot emit a formal selection artifact.
        check(self.contract["software_fixture"] is True, "Formal selection aggregation not enabled in Prompt 12A")
        kind = "reaction_selection_software_fixture"
        artifact = seal(kind, model_sha, payload, parent_sha256=self.contract["retrieval_parent_sha256"],
                        algorithm_sha256=algorithm_sha)
        write_exclusive(path, artifact)
        sha = file_sha(path)
        restored = load_json(path)
        check(hashlib.sha256(path.read_bytes()).hexdigest() == sha and restored == artifact and
              validate(restored, kind, model_sha, algorithm_sha) == payload and
              restored["parent_sha256"] == self.contract["retrieval_parent_sha256"], "Aggregate verification failed")
        return {"canonical_seal": artifact["sha256"], "serialized_sha256": sha, "records": len(all_rows)}
