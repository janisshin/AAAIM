"""Verify the published May package using only Python's standard library."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import xml.etree.ElementTree as ET


PACKAGE = Path(__file__).resolve().parent
MODELS = {"Qwen": ("qwen_constrained_json", "qwen"),
          "MetaboLLM": ("metabolm_mcqa", "metabollm")}
PRODUCTION = "2ca3097f2871e03b8c29a9c33b3c0fab522061b1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def read(name):
    return json.loads((PACKAGE / name).read_bytes())


def csv_rows(name):
    with (PACKAGE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_files():
    manifest = read("publication_manifest.json")
    checksums = read("artifact_checksums.json")
    assert digest((PACKAGE / "artifact_checksums.json").read_bytes()) == manifest["artifact_checksums_sha256"]
    excluded = {"artifact_checksums.json", "publication_manifest.json"}
    assert set(checksums) == {p.relative_to(PACKAGE).as_posix() for p in PACKAGE.rglob("*")
                              if p.is_file() and p.name not in excluded and "__pycache__" not in p.parts}
    for name, expected in checksums.items():
        assert digest((PACKAGE / name).read_bytes()) == expected, name
    original = read("provenance/original_package_checksums.json")
    assert len(original) == 48
    changed = {name for name, sha in original.items() if checksums[name] != sha}
    assert changed == set(manifest["adapted_original_paths"])
    assert manifest["production_commit"] == PRODUCTION
    return len(checksums), len(original) - len(changed)


def verify_retrieval(references):
    evidence = {r["reaction_id"]: r for r in read("retrieval_evidence.json")}
    assert evidence.keys() == references.keys()
    metrics = csv_rows("retrieval_metrics.csv")
    assert metrics == csv_rows("figures/retrieval_figure_data.csv")
    expected = {"BM25": ("bm25_top100", (11, 12, 15)), "Dense": ("dense_top100", (9, 13, 15)),
                "Fused": ("fused_top10", (15, 15, 15))}
    rows = []
    for method, (field, counts) in expected.items():
        for k, count in zip((1, 5, 10), counts, strict=True):
            hits = sum(bool(references[rid] & set(row[field][:k])) for rid, row in evidence.items())
            assert hits == count
            rows.append({"method": method, "k": str(k), "hits": str(hits), "positives": "15"})
    assert rows == metrics
    for row in read("may_shared_evidence.json"):
        native = evidence[row["reaction_id"]]
        assert row["evidence"] == native["evidence"] and row["target"] == native["query"]
        assert digest(canonical(row["evidence"])) == row["evidence_sha256"]
        assert digest(canonical(row["target"])) == row["target_sha256"]


def verify_journal(key, raw, seal):
    with sqlite3.connect((PACKAGE / f"{key}.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        identity, sha = db.execute("SELECT payload,hash FROM meta").fetchone()
        identity = json.loads(identity)
        assert digest(canonical(identity)) == sha and identity == seal["identity"]
        assert identity["finalized_production_commit"] == PRODUCTION
        previous, events = "", Counter()
        for payload, checksum in db.execute("SELECT payload,hash FROM events ORDER BY id"):
            event = json.loads(payload)
            assert event["previous"] == previous and digest(canonical(event)) == checksum
            previous = checksum
            events[event["event"]] += 1
        assert events == {"started": 22, "responded": 22, "completed": 22}
        assert previous == seal["event_chain_tip"]
        for row_key, request_hash, state, data, sha in db.execute("SELECT * FROM responses"):
            rid, data = json.loads(row_key)[-1], json.loads(data)
            assert state == "completed" and digest(canonical(data)) == sha
            assert data == raw[rid] and data["request_sha256"] == request_hash
        assert {json.loads(k)[-1] for k, in db.execute("SELECT key FROM responses")} == set(raw)
    assert digest((PACKAGE / f"{key}.sqlite").read_bytes()) == seal["database_sha256"]


def verify_sbml(ending, selections):
    def reaction_ids(filename):
        root = ET.parse(PACKAGE / filename)
        found = {}
        for reaction in root.findall(".//{*}listOfReactions/{*}reaction"):
            annotations = reaction.find("{*}annotation")
            data = ET.tostring(annotations, encoding="unicode") if annotations is not None else ""
            found[reaction.attrib["id"]] = set(re.findall(r"kegg\.reaction[/:](R\d{5})", data))
        return found

    source = reaction_ids("MaySershenTBME2016_reaction_assessment.xml")
    exported = reaction_ids(f"MaySershenTBME2016_{ending}_predicted.xml")
    assert source.keys() == exported.keys() and len(source) == 22
    assert all(exported[rid] == source[rid] | ({selections[rid]} if rid in selections else set()) for rid in source)


def verify_outcomes(references):
    manifest = read("may_local_manifest.json")
    raw = read("raw_inference_responses.json")
    validation = read("response_validation.json")
    seal = read("inference_seal.json")
    assert seal["total_attempts"] == 44 and seal["provider_calls"] == 0
    assert seal["raw_sha256"] == digest((PACKAGE / "raw_inference_responses.json").read_bytes())
    paired = {r["reaction_id"]: r for r in csv_rows("reaction_comparison.csv")}
    aggregates = {r["model"]: r for r in csv_rows("aggregate_metrics.csv")}
    figures = csv_rows("figures/selection_figure_data.csv")
    expected = {"Qwen": (14, 0, 14, 22), "MetaboLLM": (15, 2, 17, 22)}
    for model, (key, prefix) in MODELS.items():
        config = manifest["models"][key]
        request_file = (PACKAGE / config["request_file"]).read_bytes()
        assert digest(request_file) == config["request_file_sha256"] == seal["models"][key]["identity"]["model_request_file"]
        requests = {r["reaction_id"]: r for r in map(json.loads, gzip.decompress(request_file).splitlines())}
        rows = {r["reaction_id"]: r for r in csv_rows(f"{prefix}_reaction_results.csv")}
        assert references.keys() == paired.keys() == requests.keys() == rows.keys() == raw[key].keys() == validation[key].keys()
        verify_journal(key, raw[key], seal["models"][key])
        counts = Counter()
        cohorts = Counter()
        selections = {}
        for rid, row in rows.items():
            original = requests[rid].copy()
            request_sha = original.pop("request_sha256")
            assert digest(canonical(original)) == request_sha == row["request_sha256"]
            runtime = {**original, "configuration_id": key, "model_id": "May-Sershen",
                       "frozen_request_sha256": request_sha}
            assert digest(canonical(runtime)) == raw[key][rid]["request_sha256"] == row["journal_request_sha256"]
            strict = validation[key][rid]
            assert strict == raw[key][rid]["strict"]
            cohort = "Reference-positive" if references[rid] else "Reviewed no-match"
            if strict["status"] == "selected":
                selected = (strict.get("answer") or strict["parsed"])["predicted_kegg_id"]
                selections[rid] = selected
                outcome = ("correct_positive" if selected in references[rid] else "wrong_positive") if references[rid] else "wrong_no_match"
            else:
                assert strict["status"] == "abstained"
                selected = ""
                outcome = "positive_abstention" if references[rid] else "appropriate_abstention"
            assert selected == row["selected_kegg_id"] == paired[rid][f"{prefix}_selected_kegg_id"]
            assert outcome == row["outcome"] == paired[rid][f"{prefix}_outcome"]
            counts[outcome] += 1
            cohorts[cohort, outcome] += 1
        aggregate = aggregates[model]
        correct = counts["correct_positive"]
        abstained = counts["appropriate_abstention"]
        assert (correct, abstained, correct + abstained, sum(counts.values())) == expected[model]
        assert tuple(int(aggregate[k]) for k in ("correct_positive", "appropriate_abstention",
                                                  "overall_correct", "fully_compliant")) == expected[model]
        for key_name in ("wrong_positive", "wrong_no_match", "positive_abstention",
                         "contract_violation", "operational_failure"):
            assert counts[key_name] == int(aggregate[key_name])
        assert float(aggregate["precision"]) == correct / len(selections)
        assert float(aggregate["coverage"]) == len(selections) / 22
        figure_rows = [r for r in figures if r["model"] == model]
        assert len(figure_rows) == 9
        assert all(cohorts[r["cohort"], r["outcome"]] == int(r["count"]) for r in figure_rows)
        verify_sbml(prefix, selections)


def main():
    assets, identical = verify_files()
    references = {r["reaction_id"]: set(filter(None, r["expected_kegg_ids"].split(";")))
                  for r in csv_rows("evaluation_references.csv")}
    assert len(references) == 22 and sum(map(bool, references.values())) == 15
    verify_retrieval(references)
    verify_outcomes(references)
    print(f"Verified {assets} publication artifacts and {identical}/48 original byte-identical payloads.")
    print("Verified 44 journal events of type started, 22 paired reactions, both figure datasets, and both prediction SBML exports.")
    print("Fused Recall@1/5/10 is 15/15 each; Qwen 14/22 and MetaboLLM 17/22 overall.")


if __name__ == "__main__":
    main()
