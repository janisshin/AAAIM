"""Reconcile the revised local run from the 42 saved responses. Never generate."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import shutil
import sqlite3

from run_reg002 import COMMIT, IDS, MODELS, PACKAGE, PLAN, grounded, read, records, require, retrieval, write
from report_phase3e_may_local import DISPLAY, save_figure, table, text
from core.reaction.species_evidence import load_model
from core.reaction.writer import write_reaction_annotations
import pandas as pd

ALL = [f"v{i}" for i in range(1, 23)]
NO_MATCH = {"v14", "v15", "v17", "v18", "v21", "v22"}
CORRECT = {"correct_positive", "appropriate_abstention"}
OUTCOMES = ("correct_positive", "wrong_positive", "positive_abstention", "appropriate_abstention",
            "wrong_no_match", "schema_format_violation", "semantic_evidence_violation", "operational_failure")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def seal(run, manifest):
    raw, summary = {}, {}
    for model in MODELS:
        info = manifest["models"][model]
        path = run / f"{model}.sqlite"
        frozen = records(PLAN / info["request_file"])
        require(PLAN / info["request_file"], info["request_file_sha256"])
        assert [r["reaction_id"] for r in frozen] == IDS
        binds = {}
        for item in frozen:
            body = {k: v for k, v in item.items() if k != "request_sha256"}
            assert grounded.digest(body) == item["request_sha256"]
            bound = {**body, "configuration_id": model, "model_id": "May-Sershen",
                     "frozen_request_sha256": item["request_sha256"]}
            binds[item["reaction_id"]] = grounded.digest(bound)
        raw[model] = {}
        with sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            identity, sha = db.execute("SELECT payload,hash FROM meta").fetchone()
            identity = json.loads(identity)
            assert grounded.digest(identity) == sha
            assert identity["finalized_production_commit"] == COMMIT
            assert identity["model_request_file"] == info["request_file_sha256"]
            assert identity["configuration_sha256"] == info["configuration_sha256"]
            before, events = "", {}
            for ordinal, (i, payload, checksum) in enumerate(db.execute("SELECT * FROM events ORDER BY id"), 1):
                event = json.loads(payload)
                assert i == ordinal and event["previous"] == before and grounded.digest(event) == checksum
                assert event["event"] in {"started", "responded", "completed"}
                rid = json.loads(event["key"])[-1]
                events.setdefault(rid, []).append(event["event"])
                before = checksum
            assert list(events) == IDS
            assert all(names == ["started", "responded", "completed"] for names in events.values())
            for key, request_hash, state, payload, checksum in db.execute("SELECT * FROM responses"):
                rid = json.loads(key)[-1]
                row = json.loads(payload)
                assert state == "completed" and grounded.digest(row) == checksum
                assert rid not in raw[model] and row["request_sha256"] == request_hash == binds[rid]
                raw[model][rid] = row
        assert set(raw[model]) == set(IDS)
        summary[model] = {"attempts": 21, "captures": 21, "terminals": 21, "chain_tip": before, "identity": identity,
                          "journal_sha256": retrieval.sha256(path)}
    return raw, summary


def evaluate_response(model, rid, expected, raw, request, evidence):
    strict = raw["strict"]
    answer = strict.get("answer") or strict.get("parsed") or {}
    transport = raw.get("transport", {})
    status = strict["status"]
    if status == "selected":
        selected = answer["predicted_kegg_id"]
        rank = answer["selected_evidence_rank"]
        assert evidence[rank - 1]["kegg_id"] == selected
        outcome = ("correct_positive" if selected in expected else "wrong_positive") if expected else "wrong_no_match"
    else:
        selected, rank = "", None
        if status == "abstained":
            outcome = "positive_abstention" if expected else "appropriate_abstention"
        elif status == "evidence_noncompliant" or strict.get("primary_failure") == "semantic":
            outcome = "semantic_evidence_violation"
        elif (status in {"schema_invalid", "candidate_schema_invalid", "invalid_json", "empty_response"}
              or strict.get("primary_failure") in {"parsing", "schema"}):
            outcome = "schema_format_violation"
        else:
            outcome = "operational_failure"
    usage = transport.get("usage", {})
    return {"model": DISPLAY[model], "reaction_id": rid, "status": status, "outcome": outcome,
            "selected_kegg_id": selected, "selected_rank": rank,
            "abstained": status == "abstained", "compliant": status in {"selected", "abstained"},
            "confidence": answer.get("confidence"), "reason": answer.get("abstention_reason"),
            "reasoning_summary": answer.get("reasoning_summary"), "mcqa_letter": answer.get("letter"),
            "request_sha256": request["request_sha256"], "journal_sha256": raw["request_sha256"],
            "input_tokens": usage.get("input_tokens", request["input_tokens"]),
            "output_tokens": usage.get("output_tokens", raw.get("output_tokens", 0)),
            "request_seconds": transport.get("seconds", raw.get("total_generation_seconds", 0)),
            "generation_seconds": transport.get("generation_seconds", raw.get("total_generation_seconds", 0)),
            "termination": transport.get("stop") or raw.get("stopping_reason")}


def summarize(model, rows):
    counts = Counter(r["outcome"] for r in rows)
    assert sum(counts.values()) == 21
    correct = counts["correct_positive"]
    selected = sum(r["status"] == "selected" for r in rows)
    compliance = sum(r["status"] in {"selected", "abstained"} for r in rows)
    return {"model": model, "eligible": 21, "reference_positives": 15, "reviewed_no_match": 6,
            "deterministic_exclusions": 1, "model_reactions": 22,
            **{field: counts[field] for field in OUTCOMES},
            "overall_correct": correct + counts["appropriate_abstention"],
            "overall_accuracy": (correct + counts["appropriate_abstention"]) / 21,
            "positive_accuracy": correct / 15,
            "no_match_accuracy": counts["appropriate_abstention"] / 6,
            "valid_selections": selected, "precision": correct / selected if selected else None,
            "coverage": selected / 21, "compliant": compliance, "compliance": compliance / 21}


def sbml(out, model, predictions):
    assessment = out / "MaySershenTBME2016_reaction_assessment.xml"
    output = out / f"MaySershenTBME2016_{model.lower()}_predicted.xml"
    selected = {r["reaction_id"]: r["selected_kegg_id"] for r in predictions if r["status"] == "selected"}
    assert "v20" not in selected
    frame = pd.DataFrame([{"id": rid, "annotation": "KEGG:" + kid, "qualifier": "is",
                           "status": "selected", "update_annotation": "add"} for rid, kid in selected.items()])
    write_reaction_annotations(assessment, frame, output)

    def extract(path):
        document = load_model(path)
        return {r.getId(): set(re.findall(r"kegg\.reaction[/:](R\d{5})", r.getAnnotationString()))
                for r in document.getModel().getListOfReactions()}

    before, after = extract(assessment), extract(output)
    assert set(before) == set(after) == set(ALL)
    assert all(after[rid] == before[rid] | ({selected[rid]} if rid in selected else set()) for rid in ALL)
    return {"file": output.name, "selections_written": len(selected), "sha256": retrieval.sha256(output)}


def figures(out, recall, updated, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir()
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                               "axes.spines.top": False, "axes.spines.right": False})
    table(folder / "retrieval_figure_data.csv", recall)
    fig, ax = plt.subplots(figsize=(5.4, 3.3), layout="constrained")
    for i, (method, color) in enumerate((("BM25", "#9b6427"), ("Dense", "#437b74"), ("Fused", "#263d65"))):
        sub = [r for r in recall if r["method"] == method]
        bars = ax.bar([j + (i - 1) * .22 for j in range(3)], [r["hits"] for r in sub], .21, label=method, color=color)
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set(xticks=range(3), xticklabels=["Top 1", "Top 5", "Top 10"], ylim=(0, 17),
           ylabel="References offered (of 15)", title="May–Sershen retained retrieval")
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    save_figure(fig, folder / "retrieval")
    plt.close(fig)
    names = list(updated)
    colors = {"correct_positive": "#167064", "wrong_positive": "#b95044", "positive_abstention": "#8878ac",
              "appropriate_abstention": "#3e6593", "wrong_no_match": "#b95044",
              "schema_format_violation": "#c58e30", "semantic_evidence_violation": "#ad7067",
              "operational_failure": "#777777"}
    labels = dict(zip(OUTCOMES, ("Correct reference", "Incorrect selection", "Abstention on positive",
        "Appropriate abstention", "Incorrect selection", "Format violation", "Evidence violation", "Operational failure"), strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.5), layout="constrained")
    data, handles = [], {}
    for ax, (cohort, count, allowed) in zip(axes, (
        ("Reference-positive", 15, OUTCOMES[:3] + OUTCOMES[5:]),
        ("Reviewed no-match", 6, OUTCOMES[3:]),), strict=True):
        left = [0, 0]
        for cause in allowed:
            counts = [sum(row["model"] == m and row["cohort"] == cohort and row["updated_outcome"] == cause
                          for row in paired) for m in names]
            if any(counts):
                bars = ax.barh(range(2), counts, left=left, color=colors[cause], height=.52)
                handles.setdefault(labels[cause], bars[0])
                for i, n in enumerate(counts):
                    if n:
                        ax.text(left[i] + n / 2, i, n, ha="center", va="center", color="white", weight="bold")
            for model, n in zip(names, counts, strict=True):
                data.append({"cohort": cohort, "model": model, "outcome": cause, "count": n, "denominator": count})
            left = [a + b for a, b in zip(left, counts, strict=True)]
        assert left == [count, count]
        ax.set(title=f"{cohort} (n={count})", yticks=[0, 1], yticklabels=names, xlim=(0, count), xlabel="Reactions")
        ax.invert_yaxis()
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    save_figure(fig, folder / "selection_outcomes")
    plt.close(fig)
    table(folder / "selection_figure_data.csv", data)


def build(run, out):
    out.mkdir(parents=True, exist_ok=False)
    manifest = read(PLAN / "may_local_manifest.json")
    raw, seal_data = seal(run, manifest)
    write(out / "raw_inference_responses.json", raw)
    write(out / "inference_seal.json", {"models": seal_data, "local_attempts": 42, "provider_calls": 0,
                                       "raw_sha256": retrieval.sha256(out / "raw_inference_responses.json")})
    # Labels are first read here, after both revised raw journals have been sealed.
    for name, expected in read(PACKAGE / "artifact_checksums.json").items():
        require(PACKAGE / name, expected)
    refs = {r["reaction_id"]: set(filter(None, r["expected_kegg_ids"].split(";"))) for r in rows(PACKAGE / "evaluation_references.csv")}
    assert set(refs) == set(ALL) and {rid for rid in ALL if not refs[rid]} == NO_MATCH | {"v20"}
    evidence = {r["reaction_id"]: r for r in read(run / "retrieval_evidence.json")}
    assert set(evidence) == set(ALL) and evidence["v20"]["exclusion_reason"] == "biomass"
    assert "evidence" not in evidence["v20"]
    for name in ("MaySershenTBME2016.xml", "MaySershenTBME2016_reaction_assessment.xml", "final_species.csv",
                 "evaluation_references.csv", "reference_chemistry_review.csv", "no_match_review.md"):
        shutil.copyfile(PACKAGE / name, out / name)
    for name in ("resource_manifest.json", "may_input_manifest.json", "may_local_manifest.json",
                 "may_local_runtime_resources.json", "may_shared_evidence.json", "reg002_may_verification.json",
                 *(m["request_file"] for m in manifest["models"].values())):
        shutil.copyfile(PLAN / name, out / name)
    for name in ("retrieval_evidence.json", "retrieval_verification.json", "execution_timing.json",
                 "run_reg002.py", "evaluate_reg002.py", "finish_reg002.py", "METHODS.md",
                 "REPRODUCIBILITY.md", "proposed_publication_inventory.md", "launch_notes.json",
                 *(f"{m}.sqlite" for m in MODELS)):
        shutil.copyfile(run / name, out / name)
    write(out / "response_validation.json", {m: {rid: raw[m][rid]["strict"] for rid in IDS} for m in MODELS})
    cohort = {rid: "Deterministic exclusion" if rid == "v20" else "Reference-positive" if refs[rid]
              else "Reviewed no-match" for rid in ALL}
    table(out / "reaction_inventory.csv", [{"reaction_id": rid, "equation": evidence[rid]["reaction_equation"],
          "cohort": cohort[rid], "expected_kegg_ids": ";".join(sorted(refs[rid])),
          "eligible": rid != "v20", "exclusion_reason": evidence[rid].get("exclusion_reason", "")} for rid in ALL])
    recall = [{"method": method, "k": k, "hits": sum(bool(refs[rid] & set(evidence[rid][field][:k])) for rid in IDS),
               "denominator": 15} for method, field in (("BM25", "bm25_top100"), ("Dense", "dense_top100"),
               ("Fused", "fused_top10")) for k in (1, 5, 10)]
    assert [r["hits"] for r in recall] == [11, 12, 15, 9, 13, 15, 15, 15, 15]
    table(out / "retrieval_metrics.csv", recall)
    timing = read(run / "execution_timing.json")
    aggregate, matched, exports, transitions, paired, updated = [], [], [], [], [], {}
    for model, display in DISPLAY.items():
        requests = {r["reaction_id"]: r for r in records(PLAN / manifest["models"][model]["request_file"])}
        prior = {r["reaction_id"]: r for r in rows(PACKAGE / f"{display.lower()}_reaction_results.csv")}
        current = {rid: evaluate_response(model, rid, refs[rid], raw[model][rid], requests[rid],
                                          evidence[rid]["evidence"]) for rid in IDS}
        fields = list(current["v1"])
        current["v20"] = dict.fromkeys(fields, "") | {"model": display, "reaction_id": "v20",
                           "status": "exchange_skipped", "outcome": "biomass_excluded"}
        entries = [current[rid] | {"cohort": cohort[rid], "equation": evidence[rid]["reaction_equation"],
                    "expected_kegg_ids": ";".join(sorted(refs[rid]))} for rid in ALL]
        table(out / f"{display.lower()}_reaction_results.csv", entries)
        metrics = summarize(display, [current[rid] for rid in IDS])
        history = summarize(display, [{**prior[rid], "status": prior[rid]["validation_status"]} for rid in IDS])
        updated[display] = metrics
        aggregate.append(metrics | {**{f"{r['method'].lower()}_recall_at_{r['k']}_hits": r["hits"] for r in recall},
            **{k: round(sum(current[rid][k] for rid in IDS), 3) for k in
               ("input_tokens", "output_tokens", "request_seconds", "generation_seconds")},
            **{k: round(v, 3) for k, v in timing[model].items()}})
        matched.extend([{"run": "previous_matched", **history}, {"run": "updated", **metrics}])
        changes = Counter()
        for rid in ALL:
            before, after = prior[rid], current[rid]
            old_ok, now_ok = before["outcome"] in CORRECT, after["outcome"] in CORRECT
            transition = ("excluded" if rid == "v20" else "unchanged_correct" if old_ok and now_ok else
                          "correct_to_incorrect" if old_ok else "incorrect_to_correct" if now_ok else "unchanged_incorrect")
            changes[transition] += 1
            paired.append({"model": display, "reaction_id": rid, "cohort": cohort[rid],
                           "reference": ";".join(sorted(refs[rid])),
                           "previous_prediction": before["selected_kegg_id"], "updated_prediction": after["selected_kegg_id"],
                           "previous_abstained": before["validation_status"] == "abstained", "updated_abstained": after["abstained"],
                           "previous_outcome": before["outcome"], "updated_outcome": after["outcome"],
                           "correctness_transition": transition,
                           "previous_compliance": before["validation_status"] in {"selected", "abstained"},
                           "updated_compliance": after["compliant"]})
        transitions.append({"model": display, **{key: changes[key] for key in
                           ("incorrect_to_correct", "correct_to_incorrect", "unchanged_correct", "unchanged_incorrect", "excluded")}})
        exports.append(sbml(out, display, entries))
    table(out / "aggregate_metrics.csv", aggregate)
    table(out / "historical_matched_metrics.csv", matched)
    table(out / "correctness_transitions.csv", transitions)
    table(out / "paired_reaction_comparison.csv", paired)
    figures(out, recall, updated, paired)
    write(out / "execution_manifest.json", {"production_commit": COMMIT,
          "historical_publication": "ddcdf510e2a15601f1cf681d1bd0a601bc556e15", "total_local_attempts": 42,
          "authorization_scope": "Steps 5–6, one authorized local request per eligible reaction per model",
          "provider_calls": 0, "excluded_reactions": {"v20": "biomass"}, "models": seal_data, "timing": timing,
          "preflight_manifest_sha256": retrieval.sha256(out / "may_local_manifest.json"), "exports": exports,
          "inference_seal_sha256": retrieval.sha256(out / "inference_seal.json"),
          "reporter_sha256": retrieval.sha256(out / "evaluate_reg002.py"),
          "bridge_sha256": retrieval.sha256(out / "run_reg002.py")})
    print(json.dumps({"updated": aggregate, "matched": matched, "transitions": transitions}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.run.resolve(), args.out.resolve())
