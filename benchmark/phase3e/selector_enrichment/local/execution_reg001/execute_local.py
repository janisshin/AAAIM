"""Execute the authorized single-pass REG-001 local plans, one model per process."""
import argparse
from contextlib import contextmanager, closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_local import (HERE, BASE, BASE_REV, ADAPTER, ADAPTER_REV, CONTEXT, COMMON, SETTINGS,
                           encode, load_model, local_classify, verify)
from ledger import load_plan
from prepare import grounded, jsonl, read, require, retrieval, save

sys.path.insert(0, str(HERE.parent / "ssx_preflight"))
from preflight import (HERE as PREFLIGHT, MODELS, NATIVE, gated_queries, reviewed_inputs, verified_plan)

OUT = HERE / "execution_reg001"
PINS = {"qwen": "e703aa261aea1d129b42d062e11582a868cff5ead8d55d78165aacfdaa7266d7",
        "metabollm": "be4ed20a202a7217b2b00418ab12d73dbca03c4d4299322f5779e38e35cbba7e"}
GATE = "fbc57d816b79909cf56dc9afa4d18d2ffc3818e07f81a85ee9cbd2fc72d2c5b5"
PAID_ARCHIVE = "f68ddd20eb9f25181cf8763cbadb187ad21b721046c1b0e0d657deb17345ca07"


def utc():
    return datetime.now(timezone.utc).isoformat()


def preflight(primary):
    manifest = read(PREFLIGHT / "manifest.json")
    if manifest["gate_sha256"] != GATE or manifest["historical_paid_plan_sha256"] != PAID_ARCHIVE:
        raise ValueError("Gate or source plan differs from the authorized freeze")
    if tuple(manifest[k] for k in ("total_reactions", "eligible_reference_positive", "eligible_no_match",
                                   "exchange_skipped", "total_local_requests")) != (22, 15, 7, 0, 220):
        raise ValueError("Authorized May population differs")
    case, frame = reviewed_inputs(primary)
    memberships = [gated_queries(case / "inputs" / name, frame if i else None) for i, name in enumerate(NATIVE)]
    expected = {f"v{i}" for i in range(1, 23)}
    if any(set(m) != expected or any(q.get("exchange_skipped") for q in m.values()) for m in memberships):
        raise ValueError("REG-001 gate produced a different population before evidence intake")
    for folder, map_filename in ((HERE.parent, "provenance.json"), (HERE, "artifact_checksums.json")):
        hashes = read(folder / map_filename)
        for name, sha in hashes.get("sha256", hashes).items():
            require(folder / name, sha)
    plans = {}
    for key in MODELS:
        if manifest["models"][key]["plan_sha256"] != PINS[key] or manifest["models"][key]["generation"] != COMMON | SETTINGS[key]:
            raise ValueError("Authorized request digest or generation settings differ")
        plans[key] = verified_plan(primary, key)
    ids = [r["execution_id"] for p in plans.values() for r in p]
    if len(ids) != len(set(ids)) or len(ids) != 220 or any(len(p) != 110 for p in plans.values()):
        raise ValueError("Incorrect plan size or duplicate execution units")
    _, sources, evidence = load_plan(HERE.parent)
    source = {s["execution_id"]: s for s in sources}
    for key, plan in plans.items():
        for row in plan:
            request = source[row["source_unit"]]
            if (row["repeat"] != 1 or row["candidate_sha256"] != evidence[row["reaction_id"]]["candidate_sha256"]
                or row["payload_sha256"] != grounded.digest(request["body"])
                or row["prompt_tokens"] + row["output_budget"] > CONTEXT):
                raise ValueError("Payload, candidate or context mismatch")
    return plans, source, evidence


@contextmanager
def process_lock(path):
    import msvcrt
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def setup_db(db, key, identity):
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS binding (model TEXT PRIMARY KEY, identity TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS results (sequence INTEGER PRIMARY KEY, id TEXT UNIQUE, started TEXT, payload TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS sessions (started TEXT PRIMARY KEY, finished TEXT, load_seconds REAL)")
    packed = grounded.canonical(identity).decode("utf-8")
    with db:
        db.execute("INSERT OR IGNORE INTO binding VALUES (?,?)", (key, packed))
        if db.execute("SELECT model,identity FROM binding").fetchall() != [(key, packed)]:
            raise ValueError("Resume ledger does not match the authorized execution context")


def result_shell(row, key, identity, started):
    return {**row, "model_key": key, "model_identity": identity, "started_at": started, "smoke_only": False,
            "input_tokens": row["prompt_tokens"], "output_tokens": None, "raw_text": None, "parsed": None}


def persist(db, sequence, record):
    with db:
        result = db.execute("UPDATE results SET payload=? WHERE sequence=? AND payload IS NULL",
                            (json.dumps(record, ensure_ascii=False, allow_nan=False), sequence))
        if result.rowcount != 1:
            raise ValueError("Unreserved or already completed execution")


def run(primary, key):
    import torch
    from transformers import AutoTokenizer

    plans, source, evidence = preflight(primary)
    base, adapter, identities = verify(primary)
    pinned = read(HERE / "verified_models.json")
    for name, value in identities.items():
        if pinned.get(name) != value:
            raise ValueError(f"Model or tokenizer resource drift: {name}")
    from importlib.metadata import version
    packages = {name: version(name) for name in pinned["tools"]}
    if pinned["tools"] != packages or torch.cuda.get_device_name(0) != pinned["gpu"]:
        raise ValueError("CUDA device or inference packages differ from the verified runtime")
    tok = AutoTokenizer.from_pretrained(adapter if key == "metabollm" else base, local_files_only=True,
                                      trust_remote_code=False)
    template = hashlib.sha256(tok.chat_template.encode()).hexdigest()
    if template != read(HERE / "local_plan_manifest.json")["models"][key]["chat_template_sha256"]:
        raise ValueError("Local tokenizer template drift")
    plan = plans[key]
    cached_tokens = {}
    for row in plan:
        body = source[row["source_unit"]]["body"]
        rendered, tensors = encode(tok, body)
        if hashlib.sha256(rendered.encode()).hexdigest() != row["chat_sha256"] or (
                tensors["input_ids"].shape[-1] != row["prompt_tokens"]):
            raise ValueError("Rendered chat differs from the frozen plan")
        cached_tokens[row["execution_id"]] = tensors
    model_options = COMMON | SETTINGS[key]
    if key == "metabollm":
        model_options["pad_token_id"] = tok.eos_token_id
    identity = {"base": BASE, "base_revision": BASE_REV, "base_files": identities["base_files"],
                "adapter": ADAPTER if key == "metabollm" else None,
                "adapter_revision": ADAPTER_REV if key == "metabollm" else None,
                "adapter_files": identities["adapter_files_observed_sha256"] if key == "metabollm" else None,
                "template_sha256": template, "settings": model_options, "plan_sha256": PINS[key],
                "gate_sha256": GATE, "packages": packages, "gpu": pinned["gpu"],
                "quantization": "NF4 double quantization, BF16 compute, CUDA SDPA"}
    OUT.mkdir(exist_ok=True)
    with process_lock(OUT / "gpu.lock"), closing(sqlite3.connect(OUT / (key + ".sqlite"))) as db:
        setup_db(db, key, identity)
        done = set()
        for seq, rid, started, payload in db.execute("SELECT sequence,id,started,payload FROM results ORDER BY sequence").fetchall():
            row = plan[seq - 1]
            if rid != row["execution_id"]:
                raise ValueError("Ledger does not align to plan sequence")
            if payload is None:
                persist(db, seq, result_shell(row, key, identity, started) | {"status": "interrupted",
                    "errors": ["Prior reservation unresolved on restart; generation may have begun"],
                    "termination": "interrupted", "seconds": None, "finished_at": utc()})
            done.add(seq)
        if len(done) == len(plan):
            print(f"{key}: all 110 terminal records already present.", flush=True)
            return
        session = utc()
        tick = time.perf_counter()
        model = load_model(base, adapter if key == "metabollm" else None, torch)
        load_seconds = time.perf_counter() - tick
        with db:
            db.execute("INSERT INTO sessions VALUES (?,?,?)", (session, None, load_seconds))
        print(f"{key}: verified 110 inputs; model loaded in {load_seconds:.1f}s; {len(done)} already terminal.", flush=True)
        eos = model_options.get("eos_token_id", model.generation_config.eos_token_id)
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        for row in plan:
            seq, rid = row["sequence"], row["execution_id"]
            if seq in done:
                continue
            started = utc()
            with db:
                db.execute("INSERT INTO results VALUES (?,?,?,NULL)", (seq, rid, started))
            tick = time.perf_counter()
            record = result_shell(row, key, identity, started)
            torch.cuda.reset_peak_memory_stats()
            record["start_allocated_mib"] = torch.cuda.memory_allocated() / 2**20
            record["start_reserved_mib"] = torch.cuda.memory_reserved() / 2**20
            try:
                tensors = {n: data.to(model.device) for n, data in cached_tokens[rid].items()}
                with torch.inference_mode():
                    generated = model.generate(**tensors, **model_options)
                torch.cuda.synchronize()
                suffix = generated[0, row["prompt_tokens"]:].tolist()
                raw = tok.decode(suffix, skip_special_tokens=True)
                termination = "eos" if suffix and suffix[-1] in eos else (
                    "generation_limit" if len(suffix) >= row["output_budget"] else "other_stop")
                status, answer, problems = local_classify(raw, evidence[row["reaction_id"]]["evidence"],
                                                           termination == "generation_limit")
                record.update(raw_text=raw, output_tokens=len(suffix), status=status, parsed=answer,
                              errors=problems, termination=termination, output_token_ids=suffix)
                del tensors, generated
            except RuntimeError as error:
                record.update(status="operational_failure", errors=[str(error)], termination="runtime_failure")
                torch.cuda.empty_cache()
            record.update(seconds=time.perf_counter() - tick, finished_at=utc(),
                          peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                          peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
            persist(db, seq, record)
            print(f"{key} {seq}/110 {row['reaction_id']} {row['arm']} {record['status']} {record['seconds']:.1f}s",
                  flush=True)
        with db:
            db.execute("UPDATE sessions SET finished=? WHERE started=?", (utc(), session))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("model", choices=MODELS)
    args = parser.parse_args()
    run(args.primary.resolve(), args.model)

