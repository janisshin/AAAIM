"""Verify REG-002 May eligibility and revised request identities without inference."""
import argparse
import lzma
from pathlib import Path
import pickle
import shutil
import subprocess

import pandas as pd

from prepare_phase3e_may_local import prepare
from verify_phase3e_integration import TREE, build_queries, csv_rows, grounded, read, records, require, retrieval, write

PUBLICATION = "ddcdf510e2a15601f1cf681d1bd0a601bc556e15"
NO_MATCH = {"v14", "v15", "v17", "v18", "v21", "v22"}


def publication_files(package):
    head = subprocess.check_output(["git", "-C", str(package), "rev-parse", "HEAD"], text=True).strip()
    if head != PUBLICATION:
        raise ValueError("Expected the pinned May publication")
    manifest = read(package / "publication_manifest.json")
    require(package / "artifact_checksums.json", manifest["artifact_checksums_sha256"])
    for name, sha in read(package / "artifact_checksums.json").items():
        require(package / name, sha)


def eligibility(package, report):
    reviewed = pd.read_csv(package / "final_species.csv", dtype=str).fillna("")
    reviewed["annotation"] = reviewed.reaction_input_annotation.where(reviewed.reaction_input == "yes", "")
    allowed = {}
    for name in ("MaySershenTBME2016.xml", "MaySershenTBME2016_reaction_assessment.xml"):
        rows = {r["reaction_id"]: r for r in build_queries(package / name, reviewed, include_exchange_reactions=False)}
        skips = {rid: row["exclusion_reason"] for rid, row in rows.items() if row.get("exchange_skipped")}
        assert len(rows) == 22 and skips == {"v20": "biomass"}
        assert NO_MATCH <= rows.keys() - skips.keys()
        assert len(build_queries(package / name, reviewed, include_exchange_reactions=True)) == 22
        report[name] = {"total": len(rows), "eligible": len(rows) - len(skips), "exclusions": skips}
        allowed = {rid: row for rid, row in rows.items() if rid not in skips}
    return allowed


def parity(package, eligible):
    archived = {r["reaction_id"]: r for r in read(package / "retrieval_evidence.json")}
    frozen = {r["reaction_id"]: r for r in read(package / "may_shared_evidence.json")}
    references = {r["reaction_id"]: set(filter(None, r["expected_kegg_ids"].split(";")))
                  for r in csv_rows(package / "evaluation_references.csv")}
    assert references.keys() == archived.keys() == frozen.keys()
    assert {rid for rid in eligible if not references[rid]} == NO_MATCH
    resource = read(package / "resource_manifest.json")
    path = TREE / "data/kegg/kegg_reaction_features.lzma"
    require(path, resource["catalog_sha256"])
    assert resource["ranking"] == retrieval.CONFIG
    with lzma.open(path, "rb") as stream:
        catalog = pickle.load(stream)  # Frozen SHA checked above.
    kept, positives = [], 0
    for rid, row in sorted(eligible.items(), key=lambda item: int(item[0][1:])):
        original = archived[rid]
        assert all(grounded.canonical(value) == grounded.canonical(original[k]) for k, value in row.items()), rid
        candidate = retrieval.evidence_for(catalog, original["bm25_top100"], original["dense_top100"])
        assert candidate == original["evidence"] == frozen[rid]["evidence"]
        assert [e["kegg_id"] for e in candidate] == original["fused_top10"]
        assert resource["chemical_resources"] == row["query_enrichment"]["resources"]
        assert frozen[rid]["target"] == row["query"]
        if references[rid]:
            assert candidate[0]["kegg_id"] in references[rid], rid
            positives += 1
        kept.append(frozen[rid])
    assert positives == 15 and len(kept) == 21
    return kept


def compare_requests(package, out, kept):
    revised, previous = (read(path / "may_local_manifest.json") for path in (out, package))
    assert revised["total_requests"] == 42 and not revised["execution_authorized"] and revised["model_generations"] == 0
    shared = {r["reaction_id"]: r for r in kept}
    report = {}
    for model, cfg in revised["models"].items():
        old_cfg = previous["models"][model]
        assert cfg["configuration_sha256"] == old_cfg["configuration_sha256"]
        current = records(out / cfg["request_file"])
        old = {r["reaction_id"]: r for r in records(package / old_cfg["request_file"])}
        assert set(old) - {r["reaction_id"] for r in current} == {"v20"}
        entries = {}
        for new in current:
            rid = new["reaction_id"]
            prior = old[rid]
            system = prior["messages"][0]["content"] + " " + grounded.ARTIFICIAL_SINK_INSTRUCTION
            assert new["messages"] == [{"role": "system", "content": system}, prior["messages"][1]]
            for field in ("target_sha256", "evidence_sha256", "original_schema", "positional_schema",
                          "mcqa_mapping", "abstention_option", "output_limit"):
                assert new.get(field) == prior.get(field), (rid, field)
            assert new["rendered_prompt_sha256"] != prior["rendered_prompt_sha256"]
            assert new["input_token_ids_sha256"] != prior["input_token_ids_sha256"]
            assert grounded.digest({k: v for k, v in new.items() if k != "request_sha256"}) == new["request_sha256"]
            assert new["request_sha256"] != prior["request_sha256"]
            entries[rid] = {"previous": prior["request_sha256"], "revised": new["request_sha256"]}
            if model == "qwen_constrained_json":
                row = shared[rid]
                body = grounded.provider_payload(row["target"], row["evidence"])
                assert body["instructions"] == system and body["input"] == new["messages"][1]["content"]
                old_body = {**body, "instructions": prior["messages"][0]["content"]}
                cache = lambda value: grounded.digest({"schema": "rrf-grounded-request-v1", "provider_payload": value})
                assert grounded.digest(body) != grounded.digest(old_body) and cache(body) != cache(old_body)
                entries[rid]["provider_request_sha256"] = grounded.digest(body)
                entries[rid]["provider_cache_key"] = cache(body)
        report[model] = {"manifest": cfg, "changed_retained_request_ids": len(entries), "requests": entries}
    return report


def main(primary, package, out):
    publication_files(package)
    report = {"source_publication": PUBLICATION, "retrieval_execution": "saved components only",
              "provider_calls": 0, "local_generations": 0}
    kept = parity(package, eligibility(package, report))
    out.mkdir(parents=True, exist_ok=False)
    write(out / "may_shared_evidence.json", kept)
    for name in ("resource_manifest.json", "may_input_manifest.json"):
        shutil.copyfile(package / name, out / name)
    prepare(primary, out)
    report["reference_positive_rank1_matches"] = 15
    report["retained_target_and_evidence_parity"] = len(kept)
    report["eligible_reviewed_no_match"] = sorted(NO_MATCH)
    report["historical_manifest_sha256"] = retrieval.sha256(package / "may_local_manifest.json")
    report["preflight_manifest_sha256"] = retrieval.sha256(out / "may_local_manifest.json")
    report["local_requests"] = compare_requests(package, out, kept)
    write(out / "reg002_may_verification.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "publication_package", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.primary.resolve(), args.publication_package.resolve(), args.output.resolve())
