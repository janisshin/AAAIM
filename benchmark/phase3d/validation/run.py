"""Prepare and run the approved Phase 3D.5b comparison offline."""
import argparse
import csv
import gzip
import hashlib
import json
import lzma
import os
import pickle
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent / "metadata_audit"
sys.path.insert(0, str(AUDIT))
import audit
from audit import ROOT
from benchmark.scripts import phase3_retrieval as hist

CASE = ROOT / "benchmark/case_studies/may_sershen_retrieval_ablation"
PHASE = ROOT / "benchmark/phase3"
sys.path.insert(0, str(CASE))
from historical_sources import retrieval as engine

METHODS = ("bm25", "biencoder", "rrf")
FORMS = ("", "A", "B", "AB", "C", "AC", "BC")
LOCAL = {"reaction_cvterm": "annotation", "reaction_name": "explicit_name", "reaction_id": "explicit_id"}


def key(row):
    return row["model_id"], row["reaction_id"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def csv_out(name, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(path):
    opener = {".xz": lzma.open, ".gz": gzip.open}.get(path.suffix, open)
    with opener(path, "rt", encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def dump_rows(name, rows):
    path = HERE / name
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())


def safe_index(rows, allowed):
    result = {}
    for row in rows:
        k = key(row)
        if k not in allowed or k in result or row.get("split", "validation") != "validation":
            raise ValueError("Unexpected validation archive key")
        result[k] = row
    if set(result) != set(allowed):
        raise ValueError("Incomplete validation archive")
    return result


def claim_ledger(metadata, verified):
    grouped = defaultdict(list)
    for row in metadata:
        grouped[row["model_id"]].append(row)
    claims = []
    for model, rows in sorted(grouped.items()):
        rel = f"benchmark/models/{model}.xml"
        assert re.fullmatch(r"BIOMD\d{10}", model) and rel in verified
        path = ROOT / rel
        assert not path.is_symlink() and sha(path) == verified[rel]
        if not any(json.loads(r["model_ec_evidence"]) for r in rows):
            continue
        rxns = {audit.attr(n, "id"): n for n in ET.parse(path).getroot().iter()
                if audit.tag(n) == "reaction"}
        for row in rows:
            reaction = rxns[row["reaction_id"]]
            for ec, source, associated, status in json.loads(row["model_ec_evidence"]):
                evidence = []
                if source == "reaction_cvterm":
                    evidence = [{"qualifier": q, "field": "annotation", "ec_resource": uri}
                                for q, uri in audit.resources(reaction)
                                if audit.ecs_from_resources([(q, uri)]) == [ec]]
                elif source in {"reaction_name", "reaction_id"}:
                    field = source.removeprefix("reaction_")
                    raw = audit.attr(reaction, field)
                    if ec in audit.EC_TEXT.findall(raw) or (audit.EC_ID.fullmatch(raw) and
                            ec == ".".join(audit.EC_ID.fullmatch(raw).groups())):
                        evidence = [{"qualifier": "", "field": field, "ec_resource": ""}]
                if not evidence:
                    raise ValueError(f"Claim source could not be verified under approved rules: {key(row)}, {source}")
                for item in evidence:
                    eligible = status in {"permissible", "uncertain"} and re.fullmatch(audit.EC, ec) is not None
                    claims.append({"split": row["split"], "model_id": model, "reaction_id": row["reaction_id"],
                                   "ec": ec, "source": source, "associated_id": associated, **item,
                                   "provenance": {"permissible": "independently_supported",
                                                  "uncertain": "uncertain_provenance",
                                                  "target_derived": "confirmed_target_derived"}[status],
                                   "eligible_assisted": eligible,
                                   "exclusion_reason": "" if eligible else status})
    return claims


def suffixes(participants, claims):
    additions = defaultdict(dict)
    by_reaction = defaultdict(list)
    for row in participants:
        if row["chemical_proxy"] == row["baseline_participant"] == "True" and row["stoichiometry_kind"] != "math":
            by_reaction[key(row)].append(row)
    for k, rows in by_reaction.items():
        for field, label, source, attribute in (
            ("A", "Canonical metabolites", "new_name", "canonical"),
            ("B", "Mapped compounds", "new_compound", "KEGG-compound"),
        ):
            text = [f"{r['species_id']} [{r['role']}; stoichiometry={float(r['stoichiometry_attribute']):g}; {attribute}={r[source]}]"
                    for r in rows if r[source]]
            if text:
                additions[k][field] = label + ": " + "; ".join(text)
    by_reaction.clear()
    for row in claims:
        if row["eligible_assisted"]:
            by_reaction[key(row)].append(row)
    for k, rows in by_reaction.items():
        order = {s: i for i, s in enumerate(LOCAL)}
        rows.sort(key=lambda r: (order[r["source"]], tuple(map(int, r["ec"].split(".")))))
        codes = {r["ec"]: r["source"] for r in reversed(rows)}
        unique = dict.fromkeys(r["ec"] for r in rows)
        additions[k]["C"] = "Reaction enzymes: " + "; ".join(
            f"reaction [role={LOCAL[codes[ec]]}; EC={ec}]" for ec in unique)
    return additions


def make_query(prefix, fields, additions):
    parts, offset = [], len(prefix)
    for field in fields:
        if field in additions:
            line = additions[field]
            parts.append((field, offset + 1, offset + 1 + len(line), line))
            offset += len(line) + 1
    text = prefix + "".join("\n" + item[3] for item in parts)
    hist.assert_no_kegg_leakage(text, where="Phase 3D.5b query")
    return text, parts


def position_permutation(bm, dense, n):
    scores = {}
    for component in (bm, dense):
        for rank, pos in enumerate(component[:100], 1):
            pos = int(pos)
            scores[pos] = scores.get(pos, 0) + 1 / (60 + rank)
    return [*sorted(scores, key=lambda pos: (-scores[pos], pos)),
            *(pos for pos in range(n) if pos not in scores)]


def initialize():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
    import numpy as np
    import torch
    torch.set_num_threads(8)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=4, user_api="blas")
    return np, torch


def prepare():
    np, torch = initialize()
    started = time.perf_counter()
    cfg = audit.read_json(AUDIT / "proposed_config.json")
    cfg.update(phase="3D.5b", execution_authorized=True, output_scope="validation only",
               approval="User’s Phase 3D.5b execution brief, 2026-12-03",
               dtype="float32", device="cpu", batch_size=32, torch_threads=8)
    assert not cfg["enzyme_extension"]["enabled"] and not cfg["database_acquisition_authorized"]
    save("config.json", cfg)
    original = audit.read_json(AUDIT / "benchmark_provenance.json")
    for rel, expected in original["verified"].items():
        file = ROOT / rel
        digest = audit.sha(file, portable=file.suffix in {".txt", ".csv", ".jsonl", ".json"})
        if digest != expected:
            raise ValueError(f"Pinned input changed: {rel}")
    allowed = audit.scope(ROOT / cfg["split_manifest"])
    expected = {key(r): r["split"] for r in allowed}
    allowed_val = {k for k, split in expected.items() if split == "validation"}
    metadata = read_csv(AUDIT / "metadata_availability.csv")
    assert {key(r): r["split"] for r in metadata} == expected and len(metadata) == len(expected)
    participants = read_csv(AUDIT / "participant_metadata.csv")
    assert all(r["split"] == expected[key(r)] for r in participants)
    claims = claim_ledger(metadata, original["verified"])
    csv_out("ec_provenance_ledger.csv", claims)
    additions = suffixes(participants, claims)
    observed = {s: len({key(r) for r in claims if r["split"] == s and r["eligible_assisted"]})
                for s in audit.SPLITS}
    assert observed == {"train": 2667, "validation": 934}
    provenance = {"authorized_config_sha256": sha(HERE / "config.json"),
                  "ledger_sha256": sha(HERE / "ec_provenance_ledger.csv"),
                  "verified_audit_manifest_sha256": sha(AUDIT / "benchmark_provenance.json"),
                  "audit_projections_sha256": {name: sha(AUDIT / name) for name in
                                               ("metadata_availability.csv", "participant_metadata.csv")},
                  "verified_frozen_assets": original["verified"],
                  "allowed_split_key_counts": {s: sum(v == s for v in expected.values()) for s in audit.SPLITS},
                  "assisted_eligible_ec_rows": observed,
                  "verified_claims": {s: sum(r["provenance"] == s for r in claims) for s in
                                      ("independently_supported", "uncertain_provenance", "confirmed_target_derived")},
                  "software": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__},
                  "network_access": False, "held_out_payload_decoded": False}
    save("provenance.json", provenance)
    cases = audit.read_json(CASE / "provenance.json")
    emb = next(p for p in (CASE / "_cache").glob("documents_*.npy") if sha(p) == cases["document_embeddings_sha256"])
    enc = CASE / "_cache/encoder"
    engine.verify_model_dir(enc)
    catalog_path = hist.CATALOG
    with lzma.open(catalog_path, "rb") as stream:
        catalog = pickle.load(stream)
    ids = sorted(catalog)
    docs = [{"kegg_id": i, "text": hist.document_text(i, catalog[i])} for i in ids]
    assert all(d["text"] == engine.document_text(d["kegg_id"], catalog[d["kegg_id"]]) for d in docs)
    assert len(ids) == 12312
    docvec = np.load(emb)
    assert docvec.shape == (12312, 384) and docvec.dtype == np.float32
    setup = engine.RetrievalResources(str(catalog_path), str(enc), batch_size=32)
    instance = object.__new__(engine.ReactionRetriever)
    instance.resources = setup
    instance.model, instance.tokenizer = engine.load_encoder(str(enc), "cpu")
    fixture = audit.read_json(enc / "inference_fixture.json")
    fixture_docs = instance.encode([x["text"] for x in fixture["documents"]])
    fixture_q = instance.encode(fixture["queries"])
    fids = [x["id"] for x in fixture["documents"]]
    assert [[fids[i] for i in np.argsort(-scores, kind="stable")] for scores in fixture_q @ fixture_docs.T] == fixture["expected_rankings"]
    bm25 = hist.BM25(docs, **{"k1": 1.2, "b": 0.75})
    baseline = safe_index(load_jsonl(PHASE / "retrieval_baselines/queries.jsonl"), allowed_val)
    # Rebuild queries through the key-gated historical projection (no answer columns).
    models = {k[0] for k in allowed_val}
    names = {(r["model_id"], r["species_id"]): r["species_name"] for r in audit.mixed_csv(
        ROOT / audit.ROOT_FILES["species_names"], models, ["model_id", "species_id", "species_name"])}
    evidence = defaultdict(lambda: defaultdict(list))
    for r in audit.mixed_csv(ROOT / audit.ROOT_FILES["species_evidence"], models,
                             ["model_id", "species_id", "annotation", "annotation_type"]):
        evidence[r["model_id"], r["species_id"]][r["annotation_type"]].append(r["annotation"])
    rebuilt = {key(r): audit.baseline_row(r["reaction_equation"], r["substrate_names"], r["product_names"],
                                         r["model_id"], names, evidence)
               for r in audit.mixed_csv(ROOT / audit.ROOT_FILES["reaction_text"], models,
                                        ["model_id", "reaction_id", "reaction_equation", "substrate_names", "product_names"])
               if key(r) in allowed_val}
    assert rebuilt == {k: r["query"] for k, r in baseline.items()}
    query_rows = []
    for k in sorted(baseline):
        for fields in FORMS:
            query, parts = make_query(rebuilt[k], fields, additions[k])
            query_rows.append({"model_id": k[0], "reaction_id": k[1], "fields": fields, "query": query,
                               "added": "".join(x[0] for x in parts), "spans": [x[:3] for x in parts]})
    unique = list(dict.fromkeys(r["query"] for r in query_rows))
    tokens = instance.tokenizer(unique, truncation=False, return_offsets_mapping=True, verbose=False)
    lengths = {}
    for q, token_ids, offsets in zip(unique, tokens["input_ids"], tokens["offset_mapping"]):
        n = len(token_ids)
        # Reserve the last retained slot for SEP when truncating right.
        boundary = offsets[254][1] if n > 256 else len(q)
        lengths[q] = n, boundary, len(hist.tokenise(q))
    for row in query_rows:
        n, boundary, bm_tokens = lengths[row["query"]]
        row.update(wordpiece_tokens=n, truncated=n > 256, bm25_tokens=bm_tokens,
                   partially_truncated_fields=[s for s, a, b in row["spans"] if a < boundary < b],
                   fully_truncated_fields=[s for s, a, _ in row["spans"] if a >= boundary])
    dump_rows("queries.jsonl.gz", query_rows)
    provenance.update(queries_sha256=sha(HERE / "queries.jsonl.gz"), embeddings_sha256=sha(emb),
                      encoder_manifest_sha256=sha(enc / "archive_manifest.json"),
                      tokenizer_sha256=sha(enc / "tokenizer.json"),
                      document_text_sha256=hashlib.sha256(json.dumps(docs, ensure_ascii=False).encode()).hexdigest(),
                      development_checks="Verified all 3497 keys and local metadata. Constructed synthetic-prefix checks on one eligible row per training cluster.",
                      startup_seconds=time.perf_counter()-started)
    for cluster in sorted({r["cluster_id"] for r in allowed if r["split"] == "train"}):
        sample = next(r for r in allowed if r["split"] == "train" and r["cluster_id"] == cluster)
        assert make_query("Equation: X => Y", "ABC", additions[key(sample)])[0].startswith("Equation: X => Y")
    save("provenance.json", provenance)
    return np, cfg, instance, bm25, docvec, ids, query_rows, baseline


def rank():
    np, cfg, instance, bm25, embeddings, ids, queries, baseline = prepare()
    allowed = set(baseline)
    pos = {kid: i for i, kid in enumerate(ids)}
    fuse = PHASE / "phase3b_fusion"
    prev = {
        "bm25": safe_index(load_jsonl(PHASE / "retrieval_baselines/rankings_bm25.jsonl"), allowed),
        "biencoder": safe_index(load_jsonl(PHASE / "phase3b_full/rankings_epoch_1.jsonl"), allowed),
        "rrf": safe_index(load_jsonl(fuse / "rankings_bm25_trained_epoch1_rrf.jsonl.xz"), allowed)}
    baseline_keys = sorted(allowed)
    old = {m: np.array([[pos[i] for i in prev[m][k]["ranked_ids"]] for k in baseline_keys], dtype="uint16")
           for m in METHODS}
    assert all(position_permutation(b, d, len(ids)) == f.tolist() for b, d, f in
               zip(old["bm25"], old["biencoder"], old["rrf"]))
    print("All 969 historical fusion permutations reproduced. Computing baseline component ranks.", flush=True)
    lookup = {(key(r), r["fields"]): r for r in queries}
    baseline_texts = [r["query"] for _, r in sorted(baseline.items())]
    timing = []

    def rank_component(texts, method, phase):
        start = time.perf_counter()
        if method == "bm25":
            ranked = np.array([[pos[x] for x in bm25.rank(q, len(ids))] for q in texts], dtype="uint16")
        else:
            qvec = instance.encode(texts)
            ranked = np.concatenate([np.argsort(-(qvec[i:i+32] @ embeddings.T), axis=1, kind="stable").astype("uint16")
                                     for i in range(0, len(qvec), 32)])
        elapsed = time.perf_counter() - start
        timing.append(dict(stage=phase, method=method, queries=len(texts), seconds=elapsed,
                           milliseconds_per_query=elapsed*1000/len(texts)))
        return ranked

    base_cache, fresh = {}, {}
    text_group = list(dict.fromkeys(baseline_texts))
    lookup_idx = {q: i for i, q in enumerate(text_group)}
    for method in METHODS[:2]:
        base_cache[method] = rank_component(text_group, method, "baseline_fresh")
        fresh[method] = base_cache[method][[lookup_idx[q] for q in baseline_texts]]
    assert np.array_equal(fresh["bm25"][:, :100], old["bm25"]), "Material BM25 baseline mismatch"
    fresh["rrf"] = np.array([position_permutation(b,d,len(ids)) for b,d in zip(fresh["bm25"],fresh["biencoder"])], dtype="uint16")
    np.savez_compressed(HERE / "_baseline.npz", ids=np.array(ids), **{f"frozen_{m}": v for m, v in old.items()},
                        **{f"fresh_{m}": v for m, v in fresh.items()})
    save("baseline_freeze.json", {"rankings_sha256": sha(HERE / "_baseline.npz"), "keys": baseline_keys,
                                  "archive_fusion_permutations_exact": 969})
    for m in METHODS:
        print(m, "fresh exact top ten", int(np.all(old[m][:,:10] == fresh[m][:,:10], axis=1).sum()), flush=True)
    # Gate is an isolated process. It reads a validation-only label projection
    # after the baseline candidate file is frozen. This ranker never opens labels.
    import subprocess
    subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--baseline"], check=True)
    paired = []
    for regime, spec in cfg["regimes"].items():
        inherited = cfg["regimes"]["conservative"]["configurations"]
        for name, fields in {**{name: inherited[name] for name in spec.get("reuse_conservative", [])},
                             **spec["configurations"]}.items():
            paired.append((regime, name, fields))
    for method in METHODS[:2]:
        changed = list(dict.fromkeys(lookup[k, fields[method]]["query"] for _, _, fields in paired for k in baseline_keys
                                     if lookup[k, fields[method]]["query"] not in lookup_idx))
        enriched = rank_component(changed, method, "enriched_unique") if changed else np.empty((0,len(ids)), dtype="uint16")
        base_cache[method] = dict(zip(text_group + changed, np.concatenate((base_cache[method], enriched))))
    # Preserve historical component prefix for the same reaction and byte-identical
    # archived query. The fresh nonprefix order supplies the unarchived tail.
    def archived_with_tail(component, tail):
        blocked = set(component.tolist())
        return np.concatenate((component, tail[~np.isin(tail, list(blocked))]))
    baselines_full = {m: [archived_with_tail(c, t) for c,t in zip(old[m],fresh[m])] for m in METHODS[:2]}
    component_cache = [[], []]
    component_index = [{}, {}]
    fusion_cache = {}
    records = []
    for regime, name, fields in paired:
        start = time.perf_counter()
        for i, k in enumerate(baseline_keys):
            indexes = []
            for j, m in enumerate(METHODS[:2]):
                query = lookup[k, fields[m]]["query"]
                identity = ("archived", i) if query == baseline_texts[i] else ("fresh", query)
                if identity not in component_index[j]:
                    component_index[j][identity] = len(component_cache[j])
                    component_cache[j].append(baselines_full[m][i] if identity[0] == "archived" else base_cache[m][query])
                indexes.append(component_index[j][identity])
            pair = tuple(indexes)
            if pair not in fusion_cache:
                fusion_cache[pair] = len(fusion_cache)
            records.append({"regime": regime, "configuration": name, "model_id": k[0], "reaction_id": k[1],
                            "bm25_fields": fields["bm25"], "biencoder_fields": fields["biencoder"],
                            "bm25_index": pair[0], "biencoder_index": pair[1], "rrf_index": fusion_cache[pair]})
        timing.append(dict(stage=name, method="component_reuse_and_pair_index", queries=len(baseline_keys),
                           seconds=time.perf_counter()-start, milliseconds_per_query=""))
    start = time.perf_counter()
    fused = np.array([position_permutation(component_cache[0][b],component_cache[1][d],len(ids))
                      for b,d in fusion_cache], dtype="uint16")
    timing.append(dict(stage="unique_pairs", method="rrf", queries=len(fused), seconds=time.perf_counter()-start,
                       milliseconds_per_query=""))
    np.savez_compressed(HERE / "rankings.npz", ids=np.array(ids), bm25=np.array(component_cache[0]),
                        biencoder=np.array(component_cache[1]), rrf=fused)
    dump_rows("ranking_index.jsonl.gz", records)
    csv_out("runtime_analysis.csv", timing)
    save("ranking_freeze.json", {"files": {n: sha(HERE / n) for n in
         ("rankings.npz", "ranking_index.jsonl.gz", "queries.jsonl.gz", "ec_provenance_ledger.csv", "config.json")},
         "rows": len(records), "unique_full_rankings": {"bm25": len(component_cache[0]),
         "biencoder": len(component_cache[1]), "rrf": len(fused)},
         "component_tail_policy": "Exact archived top 100 for identical historical reaction queries, followed by remaining fresh CPU ranks. Enriched inputs use complete fresh ranks."})
    print("Frozen full candidate rankings, ready for permitted label join.", flush=True)


if __name__ == "__main__":
    rank()
