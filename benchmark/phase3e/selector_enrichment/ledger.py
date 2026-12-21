"""Persistent reservation and response intake for an approved frozen plan.

No provider transport is bundled here. A future authorized adapter would reserve,
send at most once with SDK retries disabled, then record the raw outcome.
"""
from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path

from prepare import ENDPOINT, HERE, MODEL, STANDARD, grounded, jsonl, read, require

SCOPE = "phase3e3-may-v1"


def load_plan(folder=HERE):
    manifest = read(folder / "request_plan_manifest.json")
    path = folder / "request_plan.jsonl.gz"
    require(path, manifest["plan_sha256"])
    candidates = folder / "candidate_evidence.jsonl.gz"
    require(candidates, manifest["candidate_sha256"])
    frozen = {r["reaction_id"]: r for r in jsonl(candidates)}
    plan = list(jsonl(path))
    if len(plan) != 330 or len(frozen) != 22 or len({r["execution_id"] for r in plan}) != len(plan):
        raise ValueError("Invalid request population")
    for i, row in enumerate(plan, 1):
        identity = {k: row[k] for k in ("experiment", "reaction_id", "arm", "repeat", "payload_sha256", "endpoint")}
        evidence = frozen[row["reaction_id"]]
        if (identity["experiment"] != SCOPE or identity["endpoint"] != ENDPOINT
            or row["sequence"] != i or grounded.digest(identity) != row["execution_id"]
            or grounded.digest(row["body"]) != row["payload_sha256"]
            or grounded.digest(evidence["evidence"]) != row["candidate_sha256"]
            or row["body"]["input"].split("\nEVIDENCE\n", 1)[1]
            != grounded.render_input("", evidence["evidence"]).split("\nEVIDENCE\n", 1)[1]):
            raise ValueError("Frozen request identity or candidate evidence mismatch")
    return manifest, plan, frozen


@contextmanager
def locked(path):
    with sqlite3.connect(path, timeout=10, isolation_level=None) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.rollback()
            raise
        else:
            conn.commit()


def reserve(path, folder, authorization, execution_id):
    """Return the exact body once. Any reserved unit remains blocked on restart."""
    folder = Path(folder)
    manifest, plan, _ = load_plan(folder)
    row = next(r for r in plan if r["execution_id"] == execution_id)
    cap = authorization.get("cap_micro_usd")
    ceiling = manifest["may"]["suggested_cap_usd"] * 1_000_000
    if (authorization.get("scope") != SCOPE or authorization.get("plan_sha256") != manifest["plan_sha256"]
        or authorization.get("approved") is not True or type(cap) is not int or not 0 < cap <= ceiling):
        raise PermissionError("Explicit authorization scoped to this plan and cap is required")
    charge = row["pessimistic_micro_usd"]
    with locked(path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS plan(scope TEXT PRIMARY KEY, digest TEXT NOT NULL, cap INTEGER NOT NULL)")
        conn.execute("""CREATE TABLE IF NOT EXISTS units(
            id TEXT PRIMARY KEY, reserve INTEGER NOT NULL, outcome TEXT, raw TEXT, elapsed REAL, measured REAL,
            halt INTEGER NOT NULL DEFAULT 0
        )""")
        config = (SCOPE, manifest["plan_sha256"], cap)
        conn.execute("INSERT OR IGNORE INTO plan VALUES (?, ?, ?)", config)
        if conn.execute("SELECT scope, digest, cap FROM plan").fetchall() != [config]:
            raise ValueError("Ledger already bound to a different authorization")
        if conn.execute("SELECT 1 FROM units WHERE id=?", (execution_id,)).fetchone():
            raise ValueError("Duplicate or unresolved prior reservation")
        used, exceeded, unresolved = conn.execute("""SELECT coalesce(sum(reserve),0),
            coalesce(max(CASE WHEN measured > reserve OR halt = 1 THEN 1 ELSE 0 END),0),
            sum(CASE WHEN outcome IS NULL THEN 1 ELSE 0 END) FROM units""").fetchone()
        if unresolved:
            raise ValueError("A prior reservation is unresolved")
        if exceeded or used + charge > cap:
            raise ValueError("Budget exhausted or a prior response exceeded its reservation")
        position = conn.execute("SELECT count(*) FROM units").fetchone()[0]
        if row["sequence"] != position + 1:
            raise ValueError("Request does not follow the frozen interleaved sequence")
        conn.execute("INSERT INTO units(id, reserve) VALUES (?, ?)", (execution_id, charge))
    return row["body"]


def usage_cost(raw):
    """Microdollars from provider usage, with explicit prompt-cache rates."""
    if not isinstance(raw, dict) or not raw.get("usage"):
        return None
    usage = raw["usage"]
    detail = usage.get("input_tokens_details") or {}
    cached = detail.get("cached_tokens", 0)
    written = detail.get("cache_write_tokens", 0)
    write_12h = (detail.get("cache_write_tokens_details") or {}).get("ttl_12h_tokens", 0)
    total = usage.get("input_tokens")
    output = usage.get("output_tokens")
    quantities = (total, output, cached, written, write_12h)
    if any(type(v) is not int or v < 0 for v in quantities) or cached + written > total or write_12h > written:
        return None
    return ((total - cached - written) * STANDARD["uncached_input"] + cached * STANDARD["cached_input"]
            + (written - write_12h) * STANDARD["write_30m"] + write_12h * STANDARD["write_12h"]
            + output * STANDARD["output"])


def record(path, execution_id, outcome, raw, elapsed):
    if outcome not in ("response", "transport_error"):
        raise ValueError("Invalid terminal outcome")
    measured = usage_cost(raw)
    provider = raw if isinstance(raw, dict) else {}
    model = provider.get("model")
    tier = provider.get("service_tier")
    halt = bool((model is not None and model != MODEL) or (tier is not None and tier != "default")
                or (provider.get("usage") and measured is None))
    with locked(path) as conn:
        updated = conn.execute("""UPDATE units SET outcome=?,raw=?,elapsed=?,measured=?,halt=?
            WHERE id=? AND outcome IS NULL""",
            (outcome, json.dumps(raw, ensure_ascii=False), elapsed, measured, int(halt), execution_id))
        if updated.rowcount != 1:
            raise ValueError("Unknown or already settled reservation")

