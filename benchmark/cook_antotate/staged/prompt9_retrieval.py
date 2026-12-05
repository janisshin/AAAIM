"""Prompt 9 S001 retrieval authorization, execution, and immutable freeze."""
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import lzma
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import runner
from audit_normalization import check, load_json
from exact_id_normalization import MANIFEST as NORMALIZATION_CONFIG, OUT as NORMALIZATION, protected
from local_qwen import Journal, manifests, offline
from runner import HERE, MODEL_SHA256, REPO, digest, file_sha, validate, write_new

S001 = HERE.parent / "prediction_inputs/S001_unannotated.sbml"
RUN = HERE / "_runs/prompt9-species-primary"
RETRIEVED = RUN / "retrieved.json"
FROZEN = RUN / "frozen.json"
REVIEW = RUN / "candidates.csv"
PROOF = RUN / "freeze-proof.json"
APPROVAL = HERE / "_approvals/species-retrieval.prompt9-primary.json"
CONFIG = HERE / "species_retrieval.json"
SEAL = "1f21fdd6b17b47a6229b2fece58681cec0b0f2df0eeae62fac2686a7ba754830"
FILE = "c73bcf2d7ea866c57b31d3ed0727bd2025f86c5519b00bff0deda681a71f5873"
EXPECTED = {"chemical": 61, "protein": 36, "gene": 3, "unknown": 1}
REQUIRED = {f"data/chebi/{name}" for name in (
    "cleannames2chebi.lzma", "chebi2label.lzma", "chebi_shortened_formula.lzma", "chebi_structure_map.json.gz")} | {
    # Recommendation-table construction loads label dictionaries even when
    # the taxonomy guard prevents the corresponding organism-dependent search.
    "data/uniprot/uniprot2label_human+mouse+rat.lzma",
    "data/ncbigene/ncbigene2label_bigg_organisms_protein-coding_added.lzma",
}


def protected_inputs():
    return protected() | {f"exact_id/{p.name}": file_sha(p) for p in (
        NORMALIZATION, NORMALIZATION.with_suffix(".journal.jsonl"), NORMALIZATION.with_suffix(".species.csv"),
        NORMALIZATION_CONFIG, HERE / "_approvals/normalization.prompt8-qwen-nf4-exact-id.json")}


def algorithm():
    value = load_json(HERE / "algorithm_manifest.json")
    for path, want in value["files"].items():
        check(file_sha(REPO / path) == want, f"Production code drift: {path}")
    return digest(value)


def primary(algorithm_sha, ids):
    a = load_json(NORMALIZATION)
    data = validate(a, "normalization", MODEL_SHA256, algorithm_sha)
    contract = load_json(HERE / "_approvals/normalization.prompt8-qwen-nf4-exact-id.json")
    manifest = load_json(NORMALIZATION_CONFIG)
    checkpoint, runtime = manifests()
    check(a["sha256"] == SEAL and file_sha(NORMALIZATION) == FILE and a["parent_sha256"] is None, "Primary seal")
    check(data["experiment_manifest_sha256"] == digest(manifest) ==
          contract["contract"]["experiment_manifest_sha256"], "Primary configuration manifest")
    check(digest(contract["contract"]) == contract["contract_sha256"] == data["experiment_approval_sha256"]
          and contract["approved"] is True, "Primary approval lineage")
    check(data["config"] == manifest["config"] == load_json(HERE / "normalization.qwen.json")
          and data["config"]["local_qwen"]["checkpoint_sha256"] == digest(checkpoint)
          and data["config"]["local_qwen"]["runtime_sha256"] == digest(runtime), "Primary Qwen configuration")
    check(all(file_sha(HERE / name) == want for name, want in manifest["implementation_sha256"].items()),
          "Primary normalization implementation fingerprints")
    rows = data["entities"]
    check(len(set(ids)) == 101 and ids == data["population"] and list(rows) == ids, "Primary species coverage/order")
    check(Counter(r["entity_type"] for r in rows.values()) == EXPECTED
          and all(r["normalization_status"] == "normalized" for r in rows.values()), "Primary classification counts")
    return a


def execute():
    if Path(sys.executable).resolve() != (REPO.parents[2] / "aaaim/Scripts/python.exe").resolve():
        raise SystemExit("Use the existing aaaim interpreter")
    check(not RUN.exists() and not APPROVAL.exists(), "Refusing to overwrite or rerun Prompt 9 retrieval")
    before = protected_inputs()
    started = perf_counter()
    journal = None
    try:
        with offline():
            sys.path.insert(0, str(REPO))
            from production_adapter import ProductionAPI
            api = ProductionAPI(REPO)
            alg = algorithm()
            source = primary(alg, api.species_ids(str(S001)))
            resources = api.species_resources()
            files_by_path = {Path(p).as_posix(): row for p, row in resources["files"].items()}
            check(REQUIRED <= files_by_path.keys(), "Required local ChEBI resources unavailable; no substitution")
            check(any(x.startswith("data/uniprot/") for x in files_by_path)
                  and any(x.startswith("data/ncbigene/") for x in files_by_path), "Configured local resources unavailable")
            settings = load_json(CONFIG)
            contract = {"stage": "species_retrieval", "normalization_sha256": source["sha256"],
                        "model_sha256": MODEL_SHA256, "algorithm_sha256": alg, "config": settings,
                        "resources": resources, "required_files": sorted(REQUIRED),
                        "taxonomy": "no supported S001 taxon; block UniProt and NCBI Gene without taxon",
                        "orchestration_sha256": file_sha(Path(__file__))}
            RUN.mkdir(parents=True, exist_ok=False)
            journal = Journal(RUN / "journal.jsonl")
            write_new(APPROVAL, {"approved": True, "contract": contract, "contract_sha256": digest(contract),
                                 "user_authorization": "Prompt 9: primary exact-ID S001 species retrieval and freeze only"})
            signed = load_json(APPROVAL)
            check(signed["approved"] is True and signed["contract"] == contract
                  and signed["contract_sha256"] == digest(contract), "Retrieval approval mismatch")
            journal("approved", approval_sha256=digest(contract))
            original = ProductionAPI.retrieve_species
            search = api.w._search_one_database
            attempts, files = [], set()

            def observed_search(ids, synonyms, database, method, top_k, tax_id=None, *args, **kwargs):
                check(database == "chebi" and tax_id is None and method == "direct" and top_k == 10,
                      "Unexpected actual search route or parameters")
                try:
                    result = search(ids, synonyms, database, method, top_k, tax_id, *args, **kwargs)
                except Exception:
                    journal("search_failed", ids=ids, database=database)
                    raise
                attempts.extend(dict(id=sid, database=database, tax_id=tax_id, queries=synonyms[sid])
                                for sid in ids)
                return result

            def observe_open(original_open):
                def opened(path, *args, **kwargs):
                    if isinstance(path, (str, Path)):
                        rel = Path(path).resolve().relative_to(REPO).as_posix()
                        check(rel in REQUIRED and file_sha(path) == files_by_path[rel]["sha256"],
                              "Unapproved or changed database resource")
                        files.add(rel)
                    return original_open(path, *args, **kwargs)
                return opened

            def instrumented(self, model, normalized, config):
                check(config == settings and normalized == source["payload"] and file_sha(model) == MODEL_SHA256
                      and self.species_resources() == resources and self.local_qwen is None, "Retrieval contract drift")
                with patch.object(self.w, "_search_one_database", observed_search):
                    result = original(self, model, normalized, config)
                check({"data/chebi/cleannames2chebi.lzma", "data/chebi/chebi2label.lzma"} <= files,
                      "Missing expected direct search dictionaries")
                return result | {"execution": {"approval_sha256": digest(contract),
                                             "attempted_routes": attempts, "files_opened": sorted(files)}}

            def staged(*args):
                with patch.object(sys, "argv", ["runner.py", *map(str, args)]):
                    runner.main()

            with ExitStack() as stack:
                stack.enter_context(patch.object(ProductionAPI, "retrieve_species", instrumented))
                stack.enter_context(patch.object(lzma, "open", observe_open(lzma.open)))
                stack.enter_context(patch.object(gzip, "open", observe_open(gzip.open)))
                staged("retrieve-species", "--input", NORMALIZATION, "--config", CONFIG, "--out", RETRIEVED, "--execute")
            retrieved = load_json(RETRIEVED)
            raw = validate(retrieved, "species_retrieval", MODEL_SHA256, alg)
            check(retrieved["parent_sha256"] == SEAL and raw["resources"] == resources
                  and raw["config"] == settings, "Retrieval lineage or resources changed")
            staged("freeze-species", "--input", RETRIEVED, "--config", CONFIG, "--out", FROZEN, "--execute")
            frozen = load_json(FROZEN)
            data = validate(frozen, "species_frozen", MODEL_SHA256, alg)
            check(data == raw and frozen["parent_sha256"] == retrieved["sha256"], "Freeze not lossless")
            verify_candidates(data)
            route_review(data)
            write_new(PROOF, {"approval_sha256": digest(contract), "retrieval_sha256": retrieved["sha256"],
                             "frozen_sha256": frozen["sha256"], "file_sha256": file_sha(FROZEN),
                             "review_sha256": file_sha(REVIEW), "seconds": round(perf_counter()-started, 3)})
    except Exception as exc:
        if journal is not None:
            journal("stopped", error_type=type(exc).__name__, detail=str(exc))
        raise
    finally:
        check(protected_inputs() == before, "Normalization inputs changed during Prompt 9")


def verify_candidates(data):
    pop = data["normalization"]["population"]
    check(set(pop) == data["entities"].keys() == {r["id"] for r in data["rows"]}, "Population not preserved")
    by_id = {}
    for row in data["rows"]:
        # The table has default relationship/update columns before any selection.
        check(not row.get("selection_origin") and not row.get("qualifier_status")
              and row["status"] in {"", "predicted only"}, "Unexpected selected or pre-existing annotation")
        if row.get("annotation"):
            check(str(row["annotation"]).startswith("CHEBI:") and not row.get("component_id"), "Unexpected candidate route or unit")
            by_id.setdefault(row["id"], []).append(row)
    recs = {r["id"]: r for r in data["recommendations"]}
    check(len(recs) == len(data["recommendations"]) == len(pop), "Ordinary species recommendation coverage")
    for sid, rec in recs.items():
        rows = by_id.get(sid, [])
        ranks = rec["candidate_ranks"] or list(range(1, len(rec["candidates"])+1))
        order = sorted(range(len(ranks)), key=ranks.__getitem__)
        check([r["candidate_rank"] for r in rows] == sorted(set(ranks)) and all(1 <= i <= 10 for i in ranks),
              "Unexpected candidate order or depth")
        check([str(r["annotation"]).removeprefix("CHEBI:") for r in rows] ==
              [str(rec["candidates"][i]).removeprefix("CHEBI:") for i in order], "Candidate ID/order changed")
        check([r["annotation_label"] for r in rows] == [rec["candidate_names"][i] for i in order]
              and [r["match_score"] for r in rows] == [rec["match_score"][i] for i in order],
              "Candidate metadata changed")


def routes(data):
    blocked = {}
    for b in data["taxonomy_blocks"]:
        blocked.setdefault(b["id"], {})[b["database"]] = b["reason"]
    attempts = {r["id"]: r for r in data["execution"]["attempted_routes"]}
    check(len(attempts) == len(data["execution"]["attempted_routes"]), "Repeated ordinary route")
    counts = Counter(r["id"] for r in data["rows"] if r.get("annotation"))
    result = {}
    for sid, r in data["normalization"]["entities"].items():
        predicted = r["entity_type"]
        primary_db = {"chemical": "chebi", "protein": "uniprot", "gene": "ncbigene"}.get(predicted)
        effective = data["species_databases"].get(sid)
        attempted = attempts.get(sid)
        constraints = blocked.get(sid, {})
        status = ("candidates" if counts[sid] else "unknown_classification" if predicted == "unknown"
                  else "taxonomy_blocked" if primary_db in constraints else
                  "attempted_no_candidates" if attempted else "unsupported_other")
        result[sid] = {"predicted_type": predicted, "primary_database": primary_db, "effective_database": effective,
                       "effective_type": data["entities"][sid]["retrieval_type"],
                       "attempted_database": attempted["database"] if attempted else None,
                       "taxonomy_blocks": constraints, "primary_blocked": primary_db in constraints,
                       "alternative_used": bool(effective and effective != primary_db and attempted),
                       "candidate_count": counts[sid], "status": status, "query_names": r["names"]}
    return result


def route_review(data):
    details = routes(data)
    fields = [*data["rows"][0], *("route_" + k for k in next(iter(details.values())))]
    import json
    with REVIEW.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in data["rows"]:
            writer.writerow(r | {"route_" + k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                                 for k, v in details[r["id"]].items()})


if __name__ == "__main__":
    if sys.argv[1:] != ["--execute"]:
        raise SystemExit("Explicit --execute is required for Prompt 9 retrieval")
    execute()
