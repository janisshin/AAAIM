"""Offline, label-separated 2x2x2 query ablation of the frozen Phase 3 retriever.

Run from repository root with Python 3.12 (torch, transformers, numpy, pandas).
No production imports, downloads, model training, or LLM calls are performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import lzma
import os
import pickle
import re
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ADAPTER_COMMIT = "509ec09c120570c231de93374d59085b36ee1468"
CONDITIONS = {"Baseline": "", "A": "A", "B": "B", "C": "C", "AB": "AB", "AC": "AC", "BC": "BC", "ABC": "ABC"}
METHODS = ("bm25", "biencoder", "rrf")
EC_RE = re.compile(r"^EC(\d+)p(\d+)p(\d+)p(\d+)(?:_|etc|$)")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8").strip()


def snapshot_adapter():
    """Load only the two pre-Phase-4 adapter modules; never import today's core."""
    folder = HERE / "historical_sources"
    folder.mkdir(exist_ok=True)
    package_name = "_may_sershen_historical"
    package = types.ModuleType(package_name)
    package.__path__ = [str(folder)]
    sys.modules[package_name] = package
    modules = {}
    for name in ("retrieval", "species_evidence"):
        source_path = f"core/reaction/{name}.py"
        source = subprocess.check_output(["git", "show", f"{ADAPTER_COMMIT}:{source_path}"], cwd=ROOT)
        target = folder / f"{name}.py"
        target.write_bytes(source)
        spec = importlib.util.spec_from_file_location(f"{package_name}.{name}", target)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    return modules["retrieval"], modules["species_evidence"]


def extract_inputs():
    destination = HERE / "inputs"
    destination.mkdir(exist_ok=True)
    keep = {"MaySershenTBME2016.xml", "MaySershenTBME2016_reaction_assessment.xml", "final_species.csv", "final_grounded_reactions.csv", "final_grounded_reaction_evidence.jsonl", "MaySershenTBME2016_final.md"}
    with zipfile.ZipFile(ROOT / "MaySershen/AAAIM_MaySershenTBME2016.zip") as z:
        for name in keep:
            (destination / name).write_bytes(z.read(f"AAAIM_MaySershenTBME2016/{name}"))
    return destination


def enrich_species(rows, labels, mapping):
    """Consumes only reviewed species identities, never reaction references."""
    output = []
    for row in rows:
        accepted = row["reaction_input"] == "yes"
        identity = row["reaction_input_annotation"] if accepted else ""
        label = labels.get(identity.removeprefix("CHEBI:"), "") if identity.startswith("CHEBI:") else ""
        values = mapping.get(identity, []) if identity else []
        if isinstance(values, str):
            values = [values]
        compounds = sorted(set(values))
        if any(not re.fullmatch(r"C\d{5}", x) for x in compounds):
            raise ValueError(f"Invalid compound mapping: {identity}: {compounds}")
        output.append({"species_id": row["id"], "original_sbml_name": "", "predicted_annotation": row["annotation"],
            "accepted_reaction_input": identity, "species_review_status": row["review_status"],
            "canonical_name": label, "kegg_compound_ids": ";".join(compounds),
            "mapping_status": "withheld_or_unannotated" if not identity else "missing" if not compounds else "one_to_many_unresolved" if len(compounds) > 1 else "one_to_one",
            "mapping_count": len(compounds), "ambiguity_policy": "retain all exact resource mappings; no hierarchy expansion or reference-guided disambiguation",
            "name_source": "data/chebi/chebi2label.lzma" if label else "",
            "mapping_source": "data/kegg/chebi_to_kegg_map.lzma" if identity else ""})
    return output


def reaction_ec(model, reaction):
    """Only enzyme variables explicitly attached to this reaction; original ECs."""
    found = []
    for role, refs in (("modifier", reaction.getListOfModifiers()), ("reactant", reaction.getListOfReactants())):
        for ref in refs:
            sid = ref.getSpecies()
            match = EC_RE.match(sid)
            if match:
                found.append({"species_id": sid, "role": role, "ec": ".".join(match.groups()), "source": "original SBML enzyme variable identifier"})
    return found


def build_conditions(baseline_rows, model, enrichment):
    """Append independent, role-labelled enrichments, leaving baseline untouched."""
    lookup = {x["species_id"]: x for x in enrichment}
    rows = []
    for base in baseline_rows:
        reaction = model.getReaction(base["reaction_id"])
        local_ec = reaction_ec(model, reaction)
        local = []
        for role, refs in (("reactant", reaction.getListOfReactants()), ("product", reaction.getListOfProducts())):
            for ref in refs:
                local.append({"species_id": ref.getSpecies(), "role": role, "stoichiometry": ref.getStoichiometry()})
        for condition, flags in CONDITIONS.items():
            query = base["query"]
            added_names, added_compounds = [], []
            if "A" in flags:
                for item in local:
                    name = lookup.get(item["species_id"], {}).get("canonical_name", "")
                    if name:
                        added_names.append({**item, "canonical_name": name})
                if added_names:
                    query += "\nCanonical metabolites: " + "; ".join(f"{x['species_id']} [{x['role']}; stoichiometry={x['stoichiometry']:g}; canonical={x['canonical_name']}]" for x in added_names)
            if "B" in flags:
                for item in local:
                    mapped = lookup.get(item["species_id"], {}).get("kegg_compound_ids", "")
                    existing = base["species_evidence"][item["species_id"]]["kegg_compound"]
                    additional = [x for x in mapped.split(";") if x and x not in existing]
                    if additional:
                        added_compounds.append({**item, "kegg_compound_ids": additional})
                if added_compounds:
                    query += "\nMapped compounds: " + "; ".join(f"{x['species_id']} [{x['role']}; stoichiometry={x['stoichiometry']:g}; KEGG-compound={','.join(x['kegg_compound_ids'])}]" for x in added_compounds)
            ecs = sorted({x["ec"] for x in local_ec}) if "C" in flags else []
            if ecs:
                query += "\nReaction enzymes: " + "; ".join(f"{x['species_id']} [{x['role']}; EC={x['ec']}]" for x in local_ec)
            if re.search(r"(?<![A-Za-z0-9])R\d{5}(?!\d)", query):
                raise ValueError("Reaction reference leaked into query")
            rows.append({"reaction_id": base["reaction_id"], "reaction_name": base["display_name"],
                "condition": condition, "reaction_equation": base["reaction_equation"], "original_query": base["query"], "query": query,
                "canonical_names_added": added_names, "compound_ids_added": added_compounds,
                "ec_numbers_added": ecs, "reaction_local_enzyme_provenance": local_ec,
                "baseline_compound_ids": {sid: ev["kegg_compound"] for sid, ev in base["species_evidence"].items()},
                "query_sha256": hashlib.sha256(query.encode()).hexdigest()})
    return rows


def reference_rank(ids, references):
    positions = {kid: i for i, kid in enumerate(ids, 1)}
    return min((positions[x] for x in references if x in positions), default=None)


def compute_metrics(rows):
    """Rows already scored against truth after rankings have been frozen."""
    positives = [x for x in rows if x["reference_positive"]]
    baseline = {(x["reaction_id"], x["method"]): x for x in positives if x["condition"] == "Baseline"}
    archived_hits = {x["reaction_id"] for x in positives if x["condition"] == "Baseline" and x["method"] == "rrf" and x["reference_rank"] <= 10}
    output = []
    for condition in CONDITIONS:
        for method in METHODS:
            subset = [x for x in positives if x["condition"] == condition and x["method"] == method]
            hit = lambda x: x["reference_rank"] is not None and x["reference_rank"] <= 10
            base_hits = sum(hit(baseline[(x["reaction_id"], method)]) for x in subset)
            row = {"condition": condition, "method": method, "n_reference_positive": len(subset)}
            for k in (1, 5, 10, 20, 50):
                row[f"recall_at_{k}"] = sum(x["reference_rank"] is not None and x["reference_rank"] <= k for x in subset) / len(subset)
            row["mrr"] = sum(1 / x["reference_rank"] if x["reference_rank"] else 0 for x in subset) / len(subset)
            row["delta_recall_at_10"] = row["recall_at_10"] - base_hits / len(subset)
            row["recovered_vs_method_baseline"] = sum(hit(x) and not hit(baseline[(x["reaction_id"], method)]) for x in subset)
            row["lost_vs_method_baseline"] = sum(not hit(x) and hit(baseline[(x["reaction_id"], method)]) for x in subset)
            row["recovered_of_original_nine_rrf_misses"] = sum(hit(x) and x["reaction_id"] not in archived_hits for x in subset)
            row["lost_of_original_six_rrf_hits"] = sum(not hit(x) and x["reaction_id"] in archived_hits for x in subset)
            row["rrf_reference_in_zero_score_tail"] = sum(x.get("rrf_zero_score_tail", False) for x in subset) if method == "rrf" else 0
            output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import pandas as pd
    import torch
    started = time.perf_counter()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    retrieval, species_module = snapshot_adapter()
    inputs = extract_inputs()
    archive_rows = [json.loads(x) for x in (inputs / "final_grounded_reaction_evidence.jsonl").read_text().splitlines()]
    archived = {x["reaction_id"]: x for x in archive_rows}
    species_rows = read_csv(inputs / "final_species.csv")
    species_frame = pd.DataFrame(species_rows)
    species_frame["annotation"] = species_frame.apply(lambda x: x["reaction_input_annotation"] if x["reaction_input"] == "yes" else "", axis=1)
    assessment = inputs / "MaySershenTBME2016_reaction_assessment.xml"
    baseline = species_module.build_queries(assessment, species_frame)
    assert len(baseline) == 22
    assert all(x["query"] == archived[x["reaction_id"]]["query"] for x in baseline), "Baseline query mismatch"
    document = species_module.load_model(assessment)
    original_document = species_module.load_model(inputs / "MaySershenTBME2016.xml")
    for reaction in document.getModel().getListOfReactions():
        old = original_document.getModel().getReaction(reaction.getId())
        assert {x["species_id"] for x in reaction_ec(document.getModel(), reaction)} == {x["species_id"] for x in reaction_ec(original_document.getModel(), old)}
    labels_path = ROOT / "data/chebi/chebi2label.lzma"
    mapping_path = ROOT / "data/kegg/chebi_to_kegg_map.lzma"
    with lzma.open(labels_path, "rb") as f:
        labels = pickle.load(f)
    with lzma.open(mapping_path, "rb") as f:
        mapping = pickle.load(f)
    enrichment = enrich_species(species_rows, labels, mapping)
    write_csv(HERE / "species_enrichment.csv", enrichment)
    queries = build_conditions(baseline, document.getModel(), enrichment)
    assert len(queries) == 176
    encoder_dir = HERE / "_cache/encoder"
    encoder_dir.parent.mkdir(exist_ok=True)
    archive_path = ROOT / "benchmark/dist/aaaim-phase3b-selected-epoch1-inference.zip"
    if not encoder_dir.exists():
        retrieval.install_resources(archive_path, encoder_dir)
    retrieval.verify_model_dir(encoder_dir)
    assert digest(archive_path) == retrieval.ARCHIVE_SHA256
    model, tokenizer = retrieval.load_encoder(str(encoder_dir), "cpu")
    model.eval()
    for row in queries:
        length = len(tokenizer(row["query"], truncation=False)["input_ids"])
        row.update({"wordpiece_tokens_including_special": length, "wordpiece_tokens_retained": min(length, 256), "truncated": length > 256,
                    "bm25_tokens": len(retrieval.tokenise(row["query"]))})
    write_jsonl(HERE / "queries.jsonl", queries)
    query_digest = digest(HERE / "queries.jsonl")
    config = {**retrieval.CONFIG, "conditions": CONDITIONS, "methods": METHODS, "device": "cpu", "dtype": "float32",
        "threads": args.threads, "batch_size": args.batch_size, "catalog_documents_unchanged": True,
        "enrichment_policy": "append A canonical names, B exact supported compound mappings, C original reaction-local ECs; preserve baseline prefix",
        "mapping_policy": "exact resource keys only; retain all alternatives; no ancestor or protonation expansion",
        "reference_policy": "original reviewed KEGG IDs; exact accession matching; 15 positive rows and 7 no-accepted-match rows",
        "ranking_storage": "top 100 IDs per method plus full-catalog reference ranks; RRF only uses component top 100",
        "mrr_policy": "full-catalog rank; RRF zero-score tail sorted by KEGG ID as historically specified; tail explicitly flagged",
        "llm_calls": 0, "retraining": False, "seed": 0}
    write_json(HERE / "config.json", config)
    catalog_path = ROOT / "data/kegg/kegg_reaction_features.lzma"
    assert digest(catalog_path) == retrieval.CATALOG_SHA256
    with lzma.open(catalog_path, "rb") as f:
        catalog = pickle.load(f)
    ids = sorted(catalog)
    assert len(ids) == 12312
    docs = [{"kegg_id": kid, "text": retrieval.document_text(kid, catalog[kid])} for kid in ids]
    bm25 = retrieval.BM25(docs, k1=1.2, b=.75)

    def encode(texts):
        vectors = []
        for pos in range(0, len(texts), args.batch_size):
            tokens = tokenizer(texts[pos:pos + args.batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                v = model(**tokens).last_hidden_state[:, 0]
                v = torch.nn.functional.normalize(v, p=2, dim=1)
            vectors.append(v.float().cpu().numpy())
            if len(texts) > 1000 and pos % (args.batch_size * 20) == 0:
                print(f"Encoded {min(pos + args.batch_size, len(texts))}/{len(texts)} documents", flush=True)
        return np.vstack(vectors)

    fixture = json.loads((encoder_dir / "inference_fixture.json").read_text())
    fq = encode(fixture["queries"])
    fd = encode([x["text"] for x in fixture["documents"]])
    fi = [x["id"] for x in fixture["documents"]]
    fixture_ranks = [[fi[i] for i in sorted(range(len(fi)), key=lambda i: (-float((fd @ q)[i]), fi[i]))] for q in fq]
    assert fixture_ranks == fixture["expected_rankings"], "Encoder fixture ranking mismatch"
    embedding_key = hashlib.sha256((retrieval.CATALOG_SHA256 + retrieval.ARCHIVE_SHA256 + str(args.batch_size) + str(args.threads) + transformers_version()).encode()).hexdigest()
    embeddings_path = HERE / f"_cache/documents_{embedding_key}.npy"
    if embeddings_path.exists():
        embeddings = np.load(embeddings_path)
        print("Loaded verified-asset document embedding cache", flush=True)
    else:
        embeddings = encode([x["text"] for x in docs])
        np.save(embeddings_path, embeddings)
    assert embeddings.shape[0] == len(ids)
    query_embeddings = encode([x["query"] for x in queries])
    ranked = []
    checks = []
    for row, vector in zip(queries, query_embeddings):
        bm_ids = bm25.rank(row["query"], len(ids))
        scores = embeddings @ vector
        dense_ids = [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))]
        fused = retrieval.fusion([bm_ids[:100], dense_ids[:100]], ids, k=60)
        if row["condition"] == "Baseline":
            old = archived[row["reaction_id"]]["evidence"]
            checks.append({"reaction_id": row["reaction_id"], "query_exact": True,
                "fused_top10_exact": fused[:10] == [x["kegg_id"] for x in old],
                "bm25_component_ranks_exact": all((bm_ids.index(x["kegg_id"]) + 1 if x["kegg_id"] in bm_ids[:100] else None) == x["bm25_rank"] for x in old),
                "biencoder_component_ranks_exact": all((dense_ids.index(x["kegg_id"]) + 1 if x["kegg_id"] in dense_ids[:100] else None) == x["trained_biencoder_rank"] for x in old),
                "archived_top10": [x["kegg_id"] for x in old], "reproduced_top10": fused[:10]})
        for method, ranking in zip(METHODS, (bm_ids, dense_ids, fused)):
            ranked.append({"reaction_id": row["reaction_id"], "condition": row["condition"], "method": method,
                "query_sha256": row["query_sha256"], "ranked_ids": ranking,
                "rrf_positive_score_ids": sorted(set(bm_ids[:100]) | set(dense_ids[:100])) if method == "rrf" else []})
    # Retrieval above has no reference-table input. Freeze label-free output before evaluation.
    unscored_path = HERE / "_cache/label_free_rankings.jsonl"
    write_jsonl(unscored_path, ranked)
    frozen_digest = digest(unscored_path)
    references = {x["id"]: x for x in read_csv(inputs / "final_grounded_reactions.csv")}
    results, storage = [], []
    for row in ranked:
        ref = references[row["reaction_id"]]
        targets = re.findall(r"R\d{5}", ref["correct_annotation"])
        rank = reference_rank(row["ranked_ids"], targets)
        base = next(x for x in queries if x["reaction_id"] == row["reaction_id"] and x["condition"] == row["condition"])
        result = {"reaction_id": row["reaction_id"], "reaction_name": base["reaction_name"], "reaction_equation": base["reaction_equation"],
            "condition": row["condition"], "method": row["method"], "reference_positive": bool(targets),
            "expected_kegg_ids": ";".join(targets), "reference_in_catalog": all(x in catalog for x in targets) if targets else "not_applicable",
            "reference_rank": rank, "hit_at_10": rank is not None and rank <= 10,
            "rrf_zero_score_tail": bool(targets) and row["method"] == "rrf" and not any(x in row["rrf_positive_score_ids"] for x in targets),
            "original_query": base["original_query"], "query": base["query"],
            "canonical_names_added": json.dumps(base["canonical_names_added"], ensure_ascii=False),
            "compound_ids_added": json.dumps(base["compound_ids_added"]), "ec_numbers_added": ";".join(base["ec_numbers_added"]),
            "wordpiece_tokens": base["wordpiece_tokens_including_special"], "truncated": base["truncated"],
            "reference_review_comment": ref["review_comment"],
            "reference_definition": catalog[targets[0]].get("DEFINITION", "") if targets and targets[0] in catalog else "",
            "reference_equation": catalog[targets[0]].get("EQUATION", "") if targets and targets[0] in catalog else ""}
        results.append(result)
        storage.append({**{k: v for k, v in row.items() if k != "ranked_ids"}, "ranked_ids": row["ranked_ids"][:100],
            "catalog_rank_depth": len(row["ranked_ids"]), "expected_kegg_ids": targets, "reference_rank": rank,
            "reference_positive": bool(targets), "rrf_zero_score_tail": result["rrf_zero_score_tail"]})
    base_map = {(x["reaction_id"], x["method"]): x for x in results if x["condition"] == "Baseline"}
    for row in results:
        old = base_map[row["reaction_id"], row["method"]]
        row["entered_top10_vs_method_baseline"] = row["reference_positive"] and row["hit_at_10"] and not old["hit_at_10"]
        row["left_top10_vs_method_baseline"] = row["reference_positive"] and not row["hit_at_10"] and old["hit_at_10"]
    write_jsonl(HERE / "rankings.jsonl", storage)
    write_csv(HERE / "reaction_level_results.csv", results)
    metrics = compute_metrics(results)
    write_csv(HERE / "metrics.csv", metrics)
    write_json(HERE / "baseline_reproduction.json", {"checks": checks,
        "queries_exact": all(x["query_exact"] for x in checks), "fused_top10_all_exact": all(x["fused_top10_exact"] for x in checks),
        "archived_component_ranks_all_exact": all(x["bm25_component_ranks_exact"] and x["biencoder_component_ranks_exact"] for x in checks),
        "baseline_rrf_recall_at_10": next(x["recall_at_10"] for x in metrics if x["condition"] == "Baseline" and x["method"] == "rrf")})
    paths = [archive_path, catalog_path, labels_path, mapping_path, *inputs.iterdir(), Path(__file__), *sorted((HERE / "historical_sources").glob("*.py")),
        ROOT / "benchmark/scripts/phase3_retrieval.py", ROOT / "benchmark/scripts/phase3b_release.py", ROOT / "benchmark/scripts/phase3c_grounded.py"]
    provenance = {"repository_head": git("rev-parse", "HEAD"), "historical_adapter_commit": ADAPTER_COMMIT,
        "historical_adapter_original_run_commit": "not recorded in supplied archive; this matching adapter is pinned for reproduction",
        "historical_phase3c_introduction": "a45158ca0759183ac08350c5b4459be448b1511f",
        "historical_retrieval_introduction": "0b73760b98920da7f2d2064ccdc26ebdd587e228",
        "archived_retrieval_provenance": archive_rows[0]["retrieval_provenance"], "archived_source_provenance": archive_rows[0]["source_provenance"],
        "assets": [{"path": p.relative_to(ROOT).as_posix(), "sha256": digest(p), "bytes": p.stat().st_size} for p in paths if p.is_file()],
        "encoder_inference_config": json.loads((encoder_dir / "inference_config.json").read_text()),
        "encoder_fixture_rankings_exact": True, "queries_frozen_before_references": True, "queries_sha256": query_digest,
        "label_free_rankings_sha256": frozen_digest, "document_embeddings_sha256": digest(embeddings_path),
        "environment": {"python": sys.version, "executable": sys.executable, **{x: importlib.metadata.version(x) for x in ("torch", "transformers", "numpy", "pandas", "python-libsbml")}},
        "elapsed_seconds": round(time.perf_counter() - started, 2), "network_access": False, "llm_calls": 0,
        "frozen_benchmarks_modified": False, "production_defaults_modified": False}
    write_json(HERE / "provenance.json", provenance)
    print(json.dumps({"seconds": provenance["elapsed_seconds"], "baseline_exact": all(x["fused_top10_exact"] for x in checks),
                      "recall_at_10": {c: {m: next(x["recall_at_10"] for x in metrics if x["condition"] == c and x["method"] == m) for m in METHODS} for c in CONDITIONS}}, indent=2), flush=True)


def transformers_version():
    return importlib.metadata.version("transformers")


if __name__ == "__main__":
    main()
