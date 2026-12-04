"""Offline follow-up to the May–Sershen retrieval ablation."""
import hashlib
import importlib
import importlib.metadata
import json
import lzma
import os
import pickle
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
from run_experiment import ROOT, digest, git, read_csv, write_csv, write_json, write_jsonl, EC_RE

SHARED = {"Baseline": "Baseline", "A": "A", "AC": "AC", "D": "Baseline",
          "E": "E", "DE": "E", "ACD": "AC", "ACE": "ACE", "ACDE": "ACE"}
PAIRS = {
    "Shared baseline": ("Baseline", "Baseline"), "Shared AC": ("AC", "AC"), "Shared ABC": ("ABC", "ABC"),
    "Hybrid 1": ("ABC", "A"), "Hybrid 2": ("BC", "A"), "Hybrid 3": ("AB", "A"),
    "Hybrid 4": ("ABC", "AC"), "Hybrid 5": ("AC", "A"),
    "Exploratory 1": ("AC", "ACE"), "Exploratory 2": ("ACE", "A"),
}
METHODS = ("bm25", "biencoder", "rrf")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def verify():
    manifest = load_json(PARENT / "artifact_manifest.json")["files"]
    provenance = load_json(PARENT / "provenance.json")
    for root, entries in ((PARENT, manifest), (ROOT, provenance["assets"])):
        for item in entries:
            if digest(root / item["path"]) != item["sha256"]:
                raise ValueError(f"Input digest mismatch: {item['path']}")
    return provenance, len(manifest)


def inspect_model(path):
    root = ET.parse(path).getroot()
    ns = {"s": root.tag.split("}")[0][1:]}
    species = {s.attrib["id"]: s for s in root.findall(".//s:species", ns)}
    rows = {}
    for reaction in root.findall(".//s:reaction", ns):
        rid = reaction.attrib["id"]
        enzyme_ids = []
        modifier_ids = []
        for ref in reaction.findall("s:listOfModifiers/*", ns):
            modifier_ids.append(ref.attrib["species"])
        for sid in modifier_ids + [r.attrib["species"] for r in reaction.findall("s:listOfReactants/*", ns)]:
            if EC_RE.match(sid) and sid not in enzyme_ids:
                enzyme_ids.append(sid)
        enzyme_names = [species[sid].get("name") for sid in enzyme_ids if species[sid].get("name")]
        reaction_annotation = reaction.find("s:annotation", ns) is not None
        enzyme_annotation = any(species[sid].find("s:annotation", ns) is not None for sid in set(enzyme_ids + modifier_ids))
        rows[rid] = {"name": reaction.get("name", ""), "generic_id": bool(re.fullmatch(r"v\d+", rid)),
                     "reaction_annotation": reaction_annotation, "enzyme_species_annotation": enzyme_annotation,
                     "enzyme_ids": enzyme_ids, "modifier_ids": modifier_ids, "enzyme_names": enzyme_names}
    return rows


def audit_metadata():
    original = inspect_model(PARENT / "inputs/MaySershenTBME2016.xml")
    assessment = inspect_model(PARENT / "inputs/MaySershenTBME2016_reaction_assessment.xml")
    mapping = {r["original_ec"]: r for r in read_csv(HERE / "enzyme_names.csv")}
    assert original.keys() == assessment.keys() and len(original) == 22
    rows = []
    for rid, row in original.items():
        alternate = assessment[rid]
        assert row["generic_id"] and alternate["generic_id"]
        assert not any(x["name"] or x["reaction_annotation"] or x["enzyme_names"] or x["enzyme_species_annotation"]
                       for x in (row, alternate))
        assert set(row["enzyme_ids"]) == set(alternate["enzyme_ids"])
        ecs = list(dict.fromkeys(".".join(EC_RE.match(sid).groups()) for sid in row["enzyme_ids"]))
        entries = [mapping[ec] for ec in ecs]
        names = list(dict.fromkeys(e["accepted_name"] for e in entries if e["accepted_name"]))
        rows.append({"reaction_id": rid, "original_reaction_name": row["name"],
                     "assessment_reaction_name": alternate["name"], "descriptive_id": False,
                     "original_reaction_annotation": row["reaction_annotation"],
                     "assessment_reaction_annotation": alternate["reaction_annotation"],
                     "original_enzyme_species_ids": " | ".join(row["enzyme_ids"]),
                     "original_modifier_ids": " | ".join(row["modifier_ids"]),
                     "assessment_modifier_ids": " | ".join(alternate["modifier_ids"]),
                     "original_enzyme_species_names": " | ".join(row["enzyme_names"]),
                     "assessment_enzyme_species_names": " | ".join(alternate["enzyme_names"]),
                     "original_enzyme_species_annotation": row["enzyme_species_annotation"],
                     "assessment_enzyme_species_annotation": alternate["enzyme_species_annotation"],
                     "sbml_ec": " | ".join(ecs), "resolved_ec": " | ".join(e["resolved_ec"] for e in entries),
                     "resolution_status": " | ".join(e["status"] for e in entries) or "no_local_ec",
                     "derived_enzyme_name": " | ".join(names),
                     "name_sources": " | ".join(url for e in entries for url in (e["source"], e["transfer_destination_source"]) if url),
                     "D_adds_text": False, "E_adds_text": bool(names)})
    return rows


def metrics(rows, baseline, baseline_ac):
    ranks = [row["reference_rank"] for row in rows]
    hit = {r["reaction_id"] for r in rows if r["reference_rank"] <= 10}
    return {**{f"recall_at_{k}": sum(r <= k for r in ranks) / len(ranks) for k in (1, 5, 10, 20, 50)},
            "mrr": statistics.mean(1 / r for r in ranks), "median_reference_rank": statistics.median(ranks),
            "recovered_vs_baseline": len(hit - baseline), "lost_vs_baseline": len(baseline - hit),
            "recovered_vs_AC": len(hit - baseline_ac), "lost_vs_AC": len(baseline_ac - hit)}


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    # The repo venv owns Python. Its base installation supplies the previously
    # used Torch and Transformers if absent locally.
    sys.path.append(str(Path(sys.base_prefix) / "Lib/site-packages"))
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    provenance, manifest_count = verify()
    cfg = load_json(PARENT / "config.json")
    retrieval = importlib.import_module("historical_sources.retrieval")
    assert all(cfg[k] == v for k, v in retrieval.CONFIG.items())
    depth, k, limit = cfg["component_depth"], cfg["rrf_k"], cfg["max_length"]
    torch.set_num_threads(cfg["threads"])
    encoder = PARENT / "_cache/encoder"
    if not encoder.exists():
        encoder = HERE / "_cache/encoder"
        if not encoder.exists():
            retrieval.install_resources(ROOT / "benchmark/dist/aaaim-phase3b-selected-epoch1-inference.zip", encoder)
    retrieval.verify_model_dir(encoder)
    tokenizer = AutoTokenizer.from_pretrained(str(encoder), local_files_only=True)
    by_rid = {r["reaction_id"]: r for r in audit_metadata()}
    write_csv(HERE / "metadata_availability.csv", list(by_rid.values()))
    old_queries = {(r["reaction_id"], r["condition"]): r for r in load_jsonl(PARENT / "queries.jsonl")}
    query_rows = {}
    for rid, row in by_rid.items():
        for condition in dict.fromkeys([*SHARED, "AB", "BC", "ABC"]):
            variant = SHARED.get(condition, condition)
            base = {"E": "Baseline", "ACE": "AC"}.get(variant, variant)
            old = old_queries[rid, base]
            name = row["derived_enzyme_name"] if variant in ("E", "ACE") else ""
            query = old["query"] + ("\nAssociated enzyme names: " + name if name else "")
            assert not re.search(r"\bR\d{5}\b", query, re.I)
            length = len(tokenizer(query, truncation=False, verbose=False)["input_ids"])
            if not name:
                assert length == old["wordpiece_tokens_including_special"]
            query_rows[rid, condition] = {
                "reaction_id": rid, "condition": condition, "base": base, "query": query,
                "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                "enzyme_name_added": name, "wordpiece_tokens": length,
                "retained_tokens": min(length, limit), "truncated": length > limit,
                "bm25_tokens": len(retrieval.tokenise(query))}
    write_jsonl(HERE / "queries.jsonl", query_rows.values())
    src = ROOT / "data/kegg/kegg_reaction_features.lzma"
    with lzma.open(src, "rb") as stream:
        catalog = pickle.load(stream)
    ids = sorted(catalog)
    # This cache contains label-free full ranks. Fall back to the signed-off
    # top-100 export if the optional cache is missing. Full component metrics
    # can then be recovered post-freeze from the signed-off reference-rank CSV.
    cache_path = PARENT / "_cache/label_free_rankings.jsonl"
    if cache_path.exists():
        assert digest(cache_path) == provenance["label_free_rankings_sha256"]
        archive = load_jsonl(cache_path)
    else:
        archive = [{key: row[key] for key in ("reaction_id", "condition", "method", "query_sha256", "ranked_ids")}
                   for row in load_jsonl(PARENT / "rankings.jsonl")]
    components = {}
    archived_fusion = {}
    for row in archive:
        rid, condition, method = row["reaction_id"], row["condition"], row["method"]
        q = old_queries[rid, condition]
        assert q["query_sha256"] == row["query_sha256"]
        key = (rid, q["query"], method)
        if method == "rrf":
            archived_fusion[rid, condition] = row["ranked_ids"][:depth]
        else:
            # A duplicate text can have small floating-point rank differences
            # across original encoder batches. Keep each archived row intact.
            components.setdefault(key, row["ranked_ids"])
            components[rid, condition, method] = row["ranked_ids"]
    docs = [{"kegg_id": kid, "text": retrieval.document_text(kid, catalog[kid])} for kid in ids]
    start = time.perf_counter()
    bm25 = retrieval.BM25(docs, k1=cfg["bm25_k1"], b=cfg["bm25_b"])
    bm_setup = time.perf_counter() - start
    instance = object.__new__(retrieval.ReactionRetriever)
    instance.resources = retrieval.RetrievalResources(str(src), str(encoder), batch_size=cfg["batch_size"])
    instance.model, instance.tokenizer = retrieval.load_encoder(str(encoder), "cpu")
    embeddings_path = next(iter(PARENT.glob("_cache/documents_*.npy")), None)
    if embeddings_path and digest(embeddings_path) == provenance["document_embeddings_sha256"]:
        embeddings = np.load(embeddings_path)
        embedding_source = "digest-verified initial experiment cache"
    else:
        embeddings = instance.encode([d["text"] for d in docs])
        embedding_source = "regenerated from verified checkpoint and documents"

    def dense_rank(query):
        scores = embeddings @ instance.encode([query])[0]
        return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))]

    # Check the reproduced encoder against all 22 original AC component lists.
    ac_top10_checks = 0
    ac_top100_checks = 0
    ac_top100_differences = []
    for rid in by_rid:
        old = old_queries[rid, "AC"]["query"]
        actual = dense_rank(old)
        expected = components[rid, "AC", "biencoder"]
        ac_top10_checks += actual[:10] == expected[:10]
        ac_top100_checks += actual[:depth] == expected[:depth]
        if actual[:depth] != expected[:depth]:
            ac_top100_differences.append({"reaction_id": rid, "changed_positions": [
                i for i, (a, b) in enumerate(zip(actual[:depth], expected[:depth]), 1) if a != b]})
        assert bm25.rank(old, depth) == components[rid, "AC", "bm25"][:depth]
    assert ac_top10_checks == 22
    unique_queries = dict.fromkeys(row["query"] for row in query_rows.values()
                                  if (row["reaction_id"], row["query"], "bm25") not in components)
    timings = []
    for query in unique_queries:
        for method in ("bm25", "biencoder"):
            key = query, method
            start = time.perf_counter()
            components[key] = bm25.rank(query, len(ids)) if method == "bm25" else dense_rank(query)
            timings.append({"method": method, "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
                            "elapsed_ms": 1000 * (time.perf_counter() - start)})
    write_csv(HERE / "retrieval_runtime.csv", timings)

    fused = {}
    ranked = []

    def component(row, method):
        rid, query = row["reaction_id"], row["query"]
        archived = components.get((rid, query, method))
        if archived is None:
            return components[query, method]
        return components.get((rid, row["base"], method), archived)

    def emit(rid, group, name, left, right, methods):
        qb, qd = query_rows[rid, left], query_rows[rid, right]
        bm, dense = component(qb, "bm25"), component(qd, "biencoder")
        key = tuple(bm[:depth]), tuple(dense[:depth])
        if key not in fused:
            fused[key] = retrieval.fusion([bm[:depth], dense[:depth]], ids, k=k)
        if left == right and (rid, left) in archived_fusion:
            assert fused[key][:depth] == archived_fusion[rid, left]
        for method, ranks in zip(METHODS, (bm, dense, fused[key])):
            if method in methods:
                ranked.append({"reaction_id": rid, "group": group, "configuration": name,
                               "method": method, "bm25_condition": left, "biencoder_condition": right,
                               "bm25_query_sha256": qb["query_sha256"], "biencoder_query_sha256": qd["query_sha256"],
                               "ranked_ids": ranks})

    for rid in by_rid:
        for name in SHARED:
            emit(rid, "shared", name, name, name, METHODS)
        for name, (left, right) in PAIRS.items():
            emit(rid, "exploratory" if name.startswith("Exploratory") else "prespecified",
                 name, left, right, ("rrf",))
    # Freeze candidates before opening the answer table.
    rank_path = HERE / "rankings.jsonl"
    write_jsonl(rank_path, ({**row, "ranked_ids": row["ranked_ids"][:depth]} for row in ranked))
    ranks_digest = digest(rank_path)
    refs = {r["id"]: re.findall(r"R\d{5}", r["correct_annotation"])
            for r in read_csv(PARENT / "inputs/final_grounded_reactions.csv")}
    assert set(refs) == set(by_rid) and sum(bool(v) for v in refs.values()) == 15
    assert all(len(v) <= 1 and all(x in catalog for x in v) for v in refs.values())
    old_ranks = {(r["reaction_id"], r["condition"], r["method"]): int(r["reference_rank"])
                 for r in read_csv(PARENT / "reaction_level_results.csv") if r["reference_rank"]}

    def rank_of(ranking, ref, query_row=None, method=None):
        if not ref:
            return None
        if ref in ranking:
            return ranking.index(ref) + 1
        return old_ranks[query_row["reaction_id"], query_row["base"], method]

    results = []
    for row in ranked:
        rid = row["reaction_id"]
        ref = next(iter(refs[rid]), "")
        qb, qd = (query_rows[rid, row[field]] for field in ("bm25_condition", "biencoder_condition"))
        b, d = (rank_of(component(q, m), ref, q, m)
                for q, m in ((qb, "bm25"), (qd, "biencoder")))
        method = row["method"]
        rank = {"bm25": b, "biencoder": d}.get(method)
        if method == "rrf":
            rank = rank_of(row["ranked_ids"], ref)
        score_b = 1 / (k + b) if b and b <= depth else 0
        score_d = 1 / (k + d) if d and d <= depth else 0
        results.append({**{key: val for key, val in row.items() if key != "ranked_ids"},
                        "expected_kegg_id": ref, "reference_rank": rank,
                        "bm25_reference_rank": b, "biencoder_reference_rank": d,
                        "bm25_rrf_contribution": score_b if ref else None,
                        "biencoder_rrf_contribution": score_d if ref else None,
                        "fused_zero_score_tail": bool(ref and method == "rrf" and not (score_b or score_d)),
                        "bm25_tokens": qb["bm25_tokens"], "biencoder_tokens": qd["wordpiece_tokens"],
                        "biencoder_truncated": qd["truncated"]})
    write_csv(HERE / "reaction_level_results.csv", results)
    grouped = {}
    for row in results:
        key = row["group"], row["configuration"], row["method"]
        grouped.setdefault(key, []).append(row)
    output = []
    for (group, name, method), rows in grouped.items():
        def hits(condition):
            return {r["reaction_id"] for r in grouped["shared", condition, method]
                    if r["reference_rank"] and r["reference_rank"] <= 10}
        output.append({"group": group, "configuration": name, "method": method,
                       "bm25_condition": rows[0]["bm25_condition"], "biencoder_condition": rows[0]["biencoder_condition"],
                       **metrics([r for r in rows if r["expected_kegg_id"]], hits("Baseline"), hits("AC")),
                       "median_bm25_tokens": statistics.median(r["bm25_tokens"] for r in rows) if method != "biencoder" else None,
                       "median_biencoder_tokens": statistics.median(r["biencoder_tokens"] for r in rows) if method != "bm25" else None,
                       "max_biencoder_tokens": max(r["biencoder_tokens"] for r in rows) if method != "bm25" else None,
                       "n_biencoder_truncated": sum(r["biencoder_truncated"] for r in rows) if method != "bm25" else None})
    write_csv(HERE / "metrics.csv", output)
    no_match = []
    for row in ranked:
        if not refs[row["reaction_id"]]:
            no_match.append({**row, "ranked_ids": row["ranked_ids"][:10],
                             "definitions": [catalog[x]["DEFINITION"] for x in row["ranked_ids"][:10]]})
    write_jsonl(HERE / "no_match_candidates.jsonl", no_match)
    write_json(HERE / "config.json", {"parent_config": cfg, "shared_query_equivalences": SHARED,
               "fusion_pairs": PAIRS, "E": "Append accepted ENZYME name for model-local EC or unique official transfer. Ignore deleted entries."})
    write_json(HERE / "provenance.json", {"head": git("rev-parse", "HEAD"), "parent_manifest_verified_files": manifest_count,
               "parent_manifest_sha256": digest(PARENT / "artifact_manifest.json"), "parent_assets": provenance["assets"],
               "parent_retrieval": provenance["archived_retrieval_provenance"], "enzyme_names_sha256": digest(HERE / "enzyme_names.csv"),
               "queries_sha256": digest(HERE / "queries.jsonl"), "rankings_frozen_before_evaluation_sha256": ranks_digest,
               "encoder_ac_top10_exact": ac_top10_checks, "encoder_ac_top100_exact": ac_top100_checks,
               "encoder_ac_top100_differences": ac_top100_differences,
               "document_embeddings_source": embedding_source,
               "new_unique_queries": len(timings) // 2, "bm25_setup_seconds": bm_setup, "archived_retrieval_timing": "not measured comparably",
               "python": sys.executable, "versions": {m: importlib.metadata.version(m) for m in ("torch", "transformers", "numpy", "tokenizers")}})
    print(f"Verified {manifest_count} original artifacts. Ranked {len(timings)//2} new unique queries.")


if __name__ == "__main__":
    main()
