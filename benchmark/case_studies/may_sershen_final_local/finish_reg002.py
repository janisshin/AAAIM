"""Describe and independently verify the staged REG-002 evaluation."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import xml.etree.ElementTree as ET


PRODUCTION = "292bda7bc082fb38508e4588c9fe6fdf15cc518e"
PREVIOUS = "ddcdf510e2a15601f1cf681d1bd0a601bc556e15"
NAMES = {"qwen_constrained_json": "Qwen", "metabolm_mcqa": "MetaboLLM"}
ALL = {f"v{i}" for i in range(1, 23)}
ELIGIBLE = ALL - {"v20"}
NO_MATCH = {"v14", "v15", "v17", "v18", "v21", "v22"}
CORRECT = {"correct_positive", "appropriate_abstention"}
SUFFIX = ("Abstain if the target represents an artificial sink, demand, exchange, or bookkeeping reaction rather than "
          "a specific biochemical transformation. This includes reactions that represent unspecified consumption or "
          "production of a species using artificial placeholder participants.")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def canonical(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def json_read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def md(path, lines):
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")


def read_sbml(path):
    return {r.attrib["id"]: set(re.findall(r"kegg\.reaction[/:](R\d{5})", ET.tostring(r, encoding="unicode")))
            for r in ET.parse(path).findall(".//{*}listOfReactions/{*}reaction")}


def classify(raw, expected):
    status = raw["status"]
    if status == "selected":
        selected = (raw.get("answer") or raw["parsed"])["predicted_kegg_id"]
        if not expected:
            return selected, "wrong_no_match"
        return selected, "correct_positive" if selected in expected else "wrong_positive"
    if status == "abstained":
        return "", "positive_abstention" if expected else "appropriate_abstention"
    if raw.get("primary_failure") == "semantic" or status == "evidence_noncompliant":
        return "", "semantic_evidence_violation"
    if raw.get("primary_failure") in {"parsing", "schema"} or status in {
        "schema_invalid", "candidate_schema_invalid", "invalid_json", "empty_response"
    }:
        return "", "schema_format_violation"
    return "", "operational_failure"


def verify(out, package):
    manifest = json_read(out / "execution_manifest.json")
    plans = json_read(out / "may_local_manifest.json")
    old_plan = json_read(package / "may_local_manifest.json")
    raw = json_read(out / "raw_inference_responses.json")
    validation = json_read(out / "response_validation.json")
    seal = json_read(out / "inference_seal.json")
    assert manifest["production_commit"] == PRODUCTION and manifest["historical_publication"] == PREVIOUS
    assert manifest["total_local_attempts"] == 42 and seal["local_attempts"] == 42
    assert manifest["provider_calls"] == seal["provider_calls"] == 0
    assert manifest["excluded_reactions"] == {"v20": "biomass"}
    assert digest((out / "inference_seal.json").read_bytes()) == manifest["inference_seal_sha256"]
    assert digest((out / "raw_inference_responses.json").read_bytes()) == seal["raw_sha256"]
    assert digest((out / "may_local_manifest.json").read_bytes()) == manifest["preflight_manifest_sha256"]
    refs = {r["reaction_id"]: set(filter(None, r["expected_kegg_ids"].split(";")))
            for r in rows(out / "evaluation_references.csv")}
    assert (out / "evaluation_references.csv").read_bytes() == (package / "evaluation_references.csv").read_bytes()
    assert set(refs) == ALL and {rid for rid in refs if not refs[rid]} == NO_MATCH | {"v20"}
    for name in ("MaySershenTBME2016.xml", "MaySershenTBME2016_reaction_assessment.xml", "final_species.csv"):
        assert (out / name).read_bytes() == (package / name).read_bytes(), name
    evidence = {r["reaction_id"]: r for r in json_read(out / "retrieval_evidence.json")}
    earlier = {r["reaction_id"]: r for r in json_read(package / "retrieval_evidence.json")}
    assert set(evidence) == ALL and set(evidence["v20"]) == {
        "reaction_id", "display_name", "exchange_skipped", "exclusion_reason", "reaction_equation"
    }
    assert all(evidence[rid] == earlier[rid] for rid in ELIGIBLE)
    chart = rows(out / "figures/retrieval_figure_data.csv")
    assert chart == rows(out / "retrieval_metrics.csv")
    for row in chart:
        key = {"BM25": "bm25_top100", "Dense": "dense_top100", "Fused": "fused_top10"}[row["method"]]
        assert sum(bool(refs[rid].intersection(evidence[rid][key][:int(row["k"])])) for rid in ELIGIBLE) == int(row["hits"])
        assert int(row["denominator"]) == 15
    paired = {(r["model"], r["reaction_id"]): r for r in rows(out / "paired_reaction_comparison.csv")}
    assert len(paired) == 44
    metrics = {r["model"]: r for r in rows(out / "aggregate_metrics.csv")}
    matched = {(r["model"], r["run"]): r for r in rows(out / "historical_matched_metrics.csv")}
    transition_totals = {r["model"]: r for r in rows(out / "correctness_transitions.csv")}
    old_raw = json_read(package / "raw_inference_responses.json")
    figures = rows(out / "figures/selection_figure_data.csv")
    baseline = read_sbml(out / "MaySershenTBME2016_reaction_assessment.xml")
    for key, display in NAMES.items():
        db_path = out / f"{key}.sqlite"
        meta = seal["models"][key]
        assert meta == manifest["models"][key]
        assert digest(db_path.read_bytes()) == meta["journal_sha256"]
        plan = plans["models"][key]
        prior_plan = old_plan["models"][key]
        reqfile = (out / plan["request_file"]).read_bytes()
        assert digest(reqfile) == plan["request_file_sha256"] == meta["identity"]["model_request_file"]
        assert plan["configuration_sha256"] == prior_plan["configuration_sha256"]
        requests = {r["reaction_id"]: r for r in map(json.loads, gzip.decompress(reqfile).splitlines())}
        old_requests = {r["reaction_id"]: r for r in map(json.loads, gzip.decompress(
            (package / prior_plan["request_file"]).read_bytes()).splitlines())}
        assert set(requests) == ELIGIBLE and set(old_requests) == ALL
        assert set(raw[key]) == set(validation[key]) == ELIGIBLE
        model_rows = {r["reaction_id"]: r for r in rows(out / f"{display.lower()}_reaction_results.csv")}
        assert set(model_rows) == ALL and model_rows["v20"]["outcome"] == "biomass_excluded"
        with sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            event_counts = Counter(json.loads(s)["event"] for s, in db.execute("SELECT payload FROM events"))
            assert event_counts == {"started": 21, "responded": 21, "completed": 21}
            terminals = {json.loads(k)[-1]: json.loads(s) for k, s, in db.execute(
                "SELECT key,payload FROM responses WHERE state='completed'")}
            assert terminals == raw[key]
        counts, cohorts, historic, transitions, selected = Counter(), Counter(), Counter(), Counter(), {}
        for rid, request in requests.items():
            earlier_request = old_requests[rid]
            assert request["messages"][0]["content"] == earlier_request["messages"][0]["content"] + " " + SUFFIX
            assert request["messages"][1] == earlier_request["messages"][1]
            assert request["request_sha256"] != earlier_request["request_sha256"]
            strict = validation[key][rid]
            assert strict == raw[key][rid]["strict"]
            choice, outcome = classify(strict, refs[rid])
            row = model_rows[rid]
            comparison = paired[display, rid]
            assert outcome == row["outcome"] == comparison["updated_outcome"]
            assert choice == row["selected_kegg_id"] == comparison["updated_prediction"]
            previous, old_outcome = classify(old_raw[key][rid]["strict"], refs[rid])
            assert previous == comparison["previous_prediction"] and old_outcome == comparison["previous_outcome"]
            assert (comparison["previous_abstained"] == "True") == (old_raw[key][rid]["strict"]["status"] == "abstained")
            assert (comparison["updated_abstained"] == "True") == (strict["status"] == "abstained")
            transition = ("unchanged_correct" if outcome in CORRECT and old_outcome in CORRECT else
                          "incorrect_to_correct" if outcome in CORRECT else
                          "correct_to_incorrect" if old_outcome in CORRECT else "unchanged_incorrect")
            assert comparison["correctness_transition"] == transition
            transitions[transition] += 1
            historic[old_outcome] += 1
            if choice:
                selected[rid] = choice
            counts[outcome] += 1
            cohorts[row["cohort"], outcome] += 1
        totals = metrics[display]
        assert all(int(totals[outcome]) == n for outcome, n in counts.items())
        assert int(totals["overall_correct"]) == sum(counts[t] for t in CORRECT)
        assert int(totals["eligible"]) == sum(counts.values()) == 21
        assert int(totals["compliant"]) == sum(raw[key][rid]["strict"]["status"] in {"selected", "abstained"} for rid in ELIGIBLE)
        assert all(int(totals[name]) == sum(int(model_rows[rid][name]) for rid in ELIGIBLE)
                   for name in ("input_tokens", "output_tokens"))
        assert all(int(matched[display, "previous_matched"][k]) == n for k, n in historic.items())
        assert int(matched[display, "previous_matched"]["overall_correct"]) == sum(historic[k] for k in CORRECT)
        assert all(int(transition_totals[display][k]) == transitions[k] for k in
                   ("unchanged_correct", "incorrect_to_correct", "correct_to_incorrect", "unchanged_incorrect"))
        assert paired[display, "v20"]["correctness_transition"] == "excluded"
        assert all(int(row["count"]) == cohorts[row["cohort"], row["outcome"]] for row in figures if row["model"] == display)
        predicted = read_sbml(out / f"MaySershenTBME2016_{display.lower()}_predicted.xml")
        assert set(predicted) == set(baseline) == ALL
        assert all(predicted[rid] == baseline[rid] | ({selected[rid]} if rid in selected else set()) for rid in ALL)
    return metrics, list(paired.values())


def describe(out, metrics, paired):
    qwen, meta = (metrics[m] for m in ("Qwen", "MetaboLLM"))
    lines = ["# May–Sershen revised local case study", "",
             "This local staging package contains Steps 5–6. It uses reviewed species recommendations, "
             "including the assessment-model corrections, rather than a new species prediction run. "
             "All 22 reactions are inventoried. REG-002 excluded v20 before query construction, leaving "
             "21 eligible reactions and 42 local requests.", "",
             "| Measure | Qwen constrained JSON | MetaboLLM MCQA |", "| --- | ---: | ---: |"]
    for label, key, denominator in (
        ("Reference-positive selections", "correct_positive", "15"),
        ("Appropriate no-match abstentions", "appropriate_abstention", "6"),
        ("Overall correct", "overall_correct", "21"), ("Response compliance", "compliant", "21"),
    ):
        lines.append(f"| {label} | {qwen[key]}/{denominator} | {meta[key]}/{denominator} |")
    lines += ["", "BM25 Recall@1/5/10 was 11/15, 12/15 and 15/15. Dense recall was 9/15, 13/15 and "
              "15/15. Fused recall was 15/15 at each cutoff. The retained ranks and evidence match the previous publication.",
              "", "The published 22-reaction experiment assigned a candidate to v20 for both models. Excluding that "
              "incorrect row alone changes the historical overall denominators to 14/21 and 17/21. The matched-set "
              "tables compare the updated selectors against those retained historical outcomes.", "",
              "- [Methods](METHODS.md) and [reproduction](REPRODUCIBILITY.md)",
              "- [All 22 reactions](reaction_inventory.csv), [per-model Qwen](qwen_reaction_results.csv) and "
              "[MetaboLLM](metabollm_reaction_results.csv), [paired previous versus revised](paired_reaction_comparison.csv)",
              "- [Aggregate metrics](aggregate_metrics.csv), [historical matched-set metrics](historical_matched_metrics.csv), "
              "[correctness transitions](correctness_transitions.csv), and [biological review](BIOLOGICAL_INTERPRETATION.md)",
              "- [Evidence and rankings](retrieval_evidence.json), [raw responses](raw_inference_responses.json), "
              "[validation records](response_validation.json), and [execution manifest](execution_manifest.json)",
              "- [Retrieval figure](figures/retrieval.pdf), [outcome figure](figures/selection_outcomes.pdf), "
              "[Qwen SBML](MaySershenTBME2016_qwen_predicted.xml), [MetaboLLM SBML](MaySershenTBME2016_metabollm_predicted.xml), "
              "and [checksums](artifact_checksums.json)"]
    md(out / "README.md", lines)

    contexts = {
        "v6": "The assessment equation omits the nicotinamide cofactors. R00713 and R00714 share the local EC 1.2.1.16. "
              "Reference agreement does not demonstrate cofactor discrimination.",
        "v14": "The lumped NADH respiration equation produces protons rather than water. Similar oxygen and NADH operands do not establish identity.",
        "v15": "The incomplete NAD+ reduction half-reaction has no explicit chemically matching donor. H denotes a proton.",
        "v16": "The reviewed water-forming NADH oxidase R10517 matches after scaling and accounting for omitted water and protons. "
               "A peroxide-forming candidate has a different product. The simplified equation does not establish the native enzyme mechanism.",
        "v17": "The NAD-to-NADH half-reaction omits the electron donor and balancing species.",
        "v18": "The lumped proton-producing FADH2/O2 step lacks evidence for a specific biochemical oxidase or unrelated substrate.",
        "v20": "REG-002 excludes ATP-to-Biomass deterministically. It has no revised selector result.",
        "v21": "The proton-to-Degrade equation is a disposal step without a specific transformation or inferred redox partner.",
        "v22": "ATP-to-Degrade is a bookkeeping drain without explicit water, ADP or phosphate. A specific hydrolysis assignment is unsupported.",
    }
    review = {r["reaction_id"]: r["quality_notes"] for r in rows(out / "reference_chemistry_review.csv")}
    evidence = {r["reaction_id"]: r for r in json_read(out / "retrieval_evidence.json")}
    bio = ["# Biological interpretation", "", "The labels distinguish 15 reference-positive reactions from six retained "
           "reviewed no-match cases. v20 is listed separately. The same reviewed species, canonical names, and reaction-local "
           "EC claims were used in both runs. Claims may contextualize abbreviated reaction chemistry, with historical "
           "provenance and ambiguity retained.", "", "## Changed predictions or remaining errors", "",
           "| Reaction | Model | Historical | Updated | Interpretation |", "| --- | --- | --- | --- | --- |"]
    for r in paired:
        rid = r["reaction_id"]
        prior, current = r["previous_prediction"], r["updated_prediction"]
        if (prior == current and r["previous_outcome"] == r["updated_outcome"]
                and r["updated_outcome"] in CORRECT and rid not in NO_MATCH | {"v6", "v19"}):
            continue
        note = contexts.get(rid, review.get(rid, "Use the accepted reference and the saved candidate context."))
        if current and r["updated_outcome"] not in CORRECT:
            option = next(e for e in evidence[rid]["evidence"] if e["kegg_id"] == current)
            note += f" The selected candidate at rank {option['fused_rank']} is {option['definition']}"
        previous_text = f"{prior} ({r['previous_outcome']})" if prior else r["previous_outcome"]
        updated_text = f"{current} ({r['updated_outcome']})" if current else r["updated_outcome"]
        bio.append(f"| {rid} | {r['model']} | {previous_text} | {updated_text} | {note} |")
    bio += ["", "The comparisons are paired, descriptive and development-informed. Each model ran one greedy "
            "pass. The changed prompt does not establish independent generalization, statistical improvement, "
            "or an ability to infer entities the model omits."]
    md(out / "BIOLOGICAL_INTERPRETATION.md", bio)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    metrics, paired = verify(out, args.prior.resolve())
    describe(out, metrics, paired)
    files = {p.relative_to(out).as_posix(): digest(p.read_bytes()) for p in sorted(out.rglob("*"))
             if p.is_file() and p.name != "artifact_checksums.json"}
    (out / "artifact_checksums.json").write_bytes((json.dumps(files, indent=2) + "\n").encode())
    assert all(digest((out / k).read_bytes()) == v for k, v in files.items())
    print(f"Independently verified 42 starts, 44 paired table rows, 22-reaction SBMLs, figure data, and {len(files)} checksums.")


if __name__ == "__main__":
    main()
