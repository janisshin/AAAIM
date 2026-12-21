"""Seal, score and export the final frozen May local case study without inference."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys

import pandas as pd

from run_phase3e_may_local import COMMIT, MODELS, PLAN
from verify_phase3e_integration import CASE, MAY, PHASE, TREE, WORKTREES, csv_rows, grounded, read, records, require, retrieval, write
from core.reaction.species_evidence import load_model
from core.reaction.writer import write_reaction_annotations

DISPLAY = dict(zip(MODELS, ("Qwen", "MetaboLLM"), strict=True))
ORDER = [f"v{i}" for i in range(1, 23)]
NO_MATCH = {"v14", "v15", "v17", "v18", "v20", "v21", "v22"}


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def text(path, content):
    path.write_text(content.rstrip() + "\n", encoding="utf-8", newline="\n")


def seal(run, manifest):
    output, summary = {}, {}
    for model in MODELS:
        path = run / f"{model}.sqlite"
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            raw_identity, sha = db.execute("SELECT payload,hash FROM meta").fetchone()
            identity = json.loads(raw_identity)
            assert grounded.digest(identity) == sha
            assert identity["finalized_production_commit"] == COMMIT
            assert identity["model_request_file"] == manifest["models"][model]["request_file_sha256"]
            previous, started, finalized, captured = "", [], [], []
            for i, (ordinal, payload, checksum) in enumerate(db.execute("SELECT id,payload,hash FROM events ORDER BY id"), 1):
                event = json.loads(payload)
                assert ordinal == i and event["previous"] == previous and grounded.digest(event) == checksum
                previous = checksum
                if event["event"] == "started":
                    started.append(json.loads(event["key"])[-1])
                elif event["event"] == "completed":
                    finalized.append(json.loads(event["key"])[-1])
                elif event["event"] == "responded":
                    captured.append(json.loads(event["key"])[-1])
            assert started == captured == finalized == ORDER
            output[model] = {}
            for key, request_sha, state, payload, checksum in db.execute("SELECT * FROM responses"):
                rid = json.loads(key)[-1]
                record = json.loads(payload)
                assert state == "completed" and grounded.digest(record) == checksum
                assert record["request_sha256"] == request_sha and rid not in output[model]
                output[model][rid] = record
            assert set(output[model]) == set(ORDER)
            summary[model] = {"attempts": len(started), "raw_captures": len(captured), "terminal_records": len(finalized),
                              "event_chain_tip": previous, "database_sha256": retrieval.sha256(path), "identity": identity}
    return output, summary


def status_row(model, rid, raw, request, references, equation):
    validation = raw["strict"]
    transport = raw.get("transport", {})
    answer = validation.get("answer") or validation.get("parsed") or {}
    selected = answer.get("predicted_kegg_id") if validation["status"] == "selected" else None
    if validation["status"] == "selected":
        outcome = ("correct_positive" if selected in references else "wrong_positive") if references else "wrong_no_match"
    elif validation["status"] == "abstained":
        outcome = "positive_abstention" if references else "appropriate_abstention"
    elif ((transport.get("stop") == "eos" and validation.get("failure_category") != "transport_identity_failure")
          or validation.get("primary_failure") in {"parsing", "schema", "semantic"}):
        outcome = "contract_violation"
    else:
        outcome = "operational_failure"
    usage = transport.get("usage", {})
    return {"model": DISPLAY[model], "reaction_id": rid, "equation": equation,
            "reference_kegg_ids": ";".join(sorted(references)), "selected_kegg_id": selected,
            "selected_rank": answer.get("selected_evidence_rank"), "mcqa_letter": answer.get("letter"),
            "outcome": outcome, "validation_status": validation["status"],
            "termination": transport.get("stop") or raw.get("stopping_reason"),
            "request_sha256": request["request_sha256"], "journal_request_sha256": raw["request_sha256"],
            "input_tokens": usage.get("input_tokens", request["input_tokens"]),
            "output_tokens": usage.get("output_tokens", raw.get("output_tokens", 0)),
            "seconds": transport.get("seconds", raw.get("total_generation_seconds", 0)),
            "confidence": answer.get("confidence"), "reasoning_summary": answer.get("reasoning_summary"),
            "abstention_reason": answer.get("abstention_reason")}


def metrics(model, rows, recall, timing):
    counts = Counter(row["outcome"] for row in rows)
    correct = counts["correct_positive"]
    selected = correct + counts["wrong_positive"] + counts["wrong_no_match"]
    valid = selected + counts["positive_abstention"] + counts["appropriate_abstention"]
    assert valid + counts["contract_violation"] + counts["operational_failure"] == 22
    return {"model": DISPLAY[model], **{f"recall_at_{k}_hits": recall[k] for k in (1, 5, 10)},
            "positive_denominator": 15, "no_match_denominator": 7, "reactions": 22,
            **{key: counts[key] for key in ("correct_positive", "wrong_positive", "appropriate_abstention",
                                          "wrong_no_match", "positive_abstention", "contract_violation",
                                          "operational_failure")},
            "overall_correct": correct + counts["appropriate_abstention"], "valid_selections": selected,
            "precision": correct / selected if selected else None, "coverage": selected / 22,
            "response_compliance": valid / 22, "fully_compliant": valid,
            "input_tokens": sum(r["input_tokens"] for r in rows), "output_tokens": sum(r["output_tokens"] for r in rows),
            "request_compute_seconds": round(sum(r["seconds"] for r in rows), 3),
            **{key: round(value, 3) for key, value in timing.items()}}


def export_sbml(assessment, directory, model, rows):
    exported = {r["reaction_id"]: r["selected_kegg_id"] for r in rows if r["selected_kegg_id"]}
    frame = pd.DataFrame([{"id": rid, "annotation": "KEGG:" + kid, "qualifier": "is",
                           "status": "selected", "update_annotation": "add"} for rid, kid in exported.items()])
    path = directory / f"MaySershenTBME2016_{DISPLAY[model].lower()}_predicted.xml"
    write_reaction_annotations(assessment, frame, path)

    def identities(path):
        found = {}
        document = load_model(path)
        for reaction in document.getModel().getListOfReactions():
            ids = set()
            for term in reaction.getCVTerms() or ():
                for i in range(term.getNumResources()):
                    match = re.search(r"kegg\.reaction[/:](R\d{5})", term.getResourceURI(i))
                    if match:
                        ids.add(match[1])
            found[reaction.getId()] = ids
        return found

    before, after = identities(assessment), identities(path)
    assert before.keys() == after.keys() == set(ORDER)
    assert all(after[rid] == (before[rid] | ({exported[rid]} if rid in exported else set())) for rid in before)
    return {"path": path.name, "valid_predictions_written": len(exported), "sha256": retrieval.sha256(path)}


def figures(directory, recall_rows, aggregates):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    directory.mkdir()
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                               "axes.spines.top": False, "axes.spines.right": False})
    table(directory / "retrieval_figure_data.csv", recall_rows)
    fig, ax = plt.subplots(figsize=(5.4, 3.3), layout="constrained")
    palette = {"BM25": "#9b6427", "Dense": "#437b74", "Fused": "#263d65"}
    for i, (method, color) in enumerate(palette.items()):
        subset = [r for r in recall_rows if r["method"] == method]
        bars = ax.bar([j + (i - 1) * .22 for j in range(3)], [r["hits"] for r in subset], width=.21,
                      label=method, color=color)
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set(xticks=range(3), xticklabels=["Top 1", "Top 5", "Top 10"], ylim=(0, 17),
           ylabel="References offered (of 15)", title="May–Sershen retrieval")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    save_figure(fig, directory / "retrieval")
    plt.close(fig)

    definitions = (
        ("Reference-positive", 15, ("correct_positive", "wrong_positive", "positive_abstention")),
        ("Reviewed no-match", 7, ("appropriate_abstention", "wrong_no_match")),
    )
    palette = {"correct_positive": ("Correct reference", "#167064"), "wrong_positive": ("Incorrect selection", "#b95044"),
               "positive_abstention": ("Abstention on positive", "#8878ac"), "appropriate_abstention": ("Appropriate abstention", "#3e6593"),
               "wrong_no_match": ("Incorrect selection", "#b95044"), "contract_violation": ("Contract violation", "#e0aa43"),
               "operational_failure": ("Operational failure", "#929598")}
    figure_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), layout="constrained")
    handles = {}
    for axis, (cohort, n, keys) in zip(axes, definitions, strict=True):
        left = [0, 0]
        for key in (*keys, "contract_violation", "operational_failure"):
            note, color = palette[key]
            values = [r[key] for r in aggregates] if key in keys else [r[f"{cohort}_{key}"] for r in aggregates]
            if any(values):
                bars = axis.barh([0, 1], values, left=left, color=color, height=.53)
                handles.setdefault(note, bars[0])
                for i, value in enumerate(values):
                    if value:
                        axis.text(left[i] + value / 2, i, value, ha="center", va="center", color="white", weight="bold")
            for i, r in enumerate(aggregates):
                figure_rows.append({"cohort": cohort, "model": r["model"], "outcome": key, "count": values[i], "denominator": n})
            left = [before + value for before, value in zip(left, values, strict=True)]
        assert left == [n, n]
        axis.set(title=f"{cohort} (n={n})", yticks=[0, 1], yticklabels=[r["model"] for r in aggregates],
                 xlim=(0, n), xlabel="Reactions")
        axis.invert_yaxis()
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    save_figure(fig, directory / "selection_outcomes")
    plt.close(fig)
    table(directory / "selection_figure_data.csv", figure_rows)


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=350)


OUTCOMES = {"correct_positive": "correct selection", "wrong_positive": "incorrect positive selection",
            "wrong_no_match": "incorrect no-match selection", "appropriate_abstention": "appropriate abstention",
            "positive_abstention": "abstention on positive", "contract_violation": "contract violation",
            "operational_failure": "operational failure"}


def biological_review(out, evidence, combined, chemistry):
    notes = {r["reaction_id"]: r["quality_notes"] for r in chemistry}
    notes.update({
        "v6": "The model omits NAD(H) and NADP(H). The attached EC 1.2.1.16 is shared by R00713 and R00714. "
              "Exact manuscript agreement cannot establish cofactor discrimination from the supplied SBML.",
        "v14": "Lumped NADH respiration with a proton product. The proton-producing model equation and the "
               "water-producing NADH oxidase record describe different balances.",
        "v15": "The NAD+ reduction half-reaction omits a chemically matching donor. H is a proton, unlike molecular hydrogen.",
        "v16": "The accepted NADH oxidase record R10517 forms water and fits the simplified equation after scaling. "
               "R07171 forms peroxide, which the model does not encode. The original EC label still leaves "
               "the enzyme mechanism unresolved.",
        "v17": "An isolated NAD-to-NADH half-reaction has no explicit electron donor or balancing species.",
        "v18": "A lumped proton-producing FADH2/O2 step. Oxygen and the flavin pair alone do not justify a specific "
               "oxidase or a candidate that adds an unrelated substrate.",
        "v20": "Biomass is a model process. Consumption of 47 ATP does not identify hydrolysis products.",
        "v21": "Degrade is a placeholder. A proton-to-sink reaction does not establish a conjugate redox partner.",
        "v22": "ATP-to-Degrade is a drain. There is no explicit water, ADP or phosphate in this equation.",
    })
    lines = ["# Biological interpretation", "",
             "These judgments use the unchanged review rubric. Exact agreement counts the reaction-level reference.",
             "Selections on reviewed no-match rows are errors under that rubric even when they share participants.",
             "A conforming response does not by itself substantiate chemistry.", "",
             "| Reaction | Reviewed reference | Qwen | MetaboLLM | Interpretation |",
             "| --- | --- | --- | --- | --- |"]
    errors = []
    for row in combined:
        rid = row["reaction_id"]
        display = []
        for model_name in DISPLAY.values():
            model = model_name.lower()
            kid, status = row[f"{model}_selected_kegg_id"], row[f"{model}_outcome"]
            display.append(f"`{kid}` ({OUTCOMES[status]})" if kid else OUTCOMES[status])
            if status in {"wrong_positive", "wrong_no_match"}:
                candidate = next(e for e in evidence[rid]["evidence"] if e["kegg_id"] == kid)
                errors.append(f"- **{rid} · {model_name} · {kid}.** {candidate['definition']} "
                              f"Offered at rank {candidate['fused_rank']}. {notes[rid]}")
        lines.append(f"| {rid} | {row['reference_kegg_ids'] or 'Reviewed no-match'} | "
                     f"{display[0]} | {display[1]} | {notes[rid]} |")
    lines += ["", "## Candidate-level review of incorrect selections", "", *errors,
              "", "MetaboLLM used K on v18 and v21, the reduced-flavin oxygen step and the proton drain. "
              "It still selected candidates on five reviewed no-match reactions. Both ATP drains were assigned "
              "R00086 by both models despite missing hydrolysis products. Since all 22 outputs per model "
              "passed their format contracts, these are biological selection and abstention errors under the review rubric."]
    lines += ["", "## Reading the focal cases", "",
              "- **v3 and v4.** The same abbreviated isocitrate-to-2-oxoglutarate chemistry appears twice. "
              "The original modifier identifiers carry EC 1.1.1.42, which supports the NADP-dependent alternative. "
              "The cofactor is absent from the encoded equation. The two cases are repeated chemistry.",
              "- **v6.** Check the intended reference and the SBML-only interpretation separately. "
              "Choosing R00713 agrees with the reviewed NAD-dependent reference. Both offered dehydrogenase "
              "alternatives share the local EC, so an insufficiency judgment is biologically defensible.",
              "- **v13.** The reviewed glycine identity and NAD/NADH pair support comparison to reverse-oriented "
              "glycine dehydrogenase. Omitted ammonia, water and protons limit what the simplified equation establishes.",
              "- **v16.** MetaboLLM selected the rank-one reference R10517. Qwen selected the rank-two peroxide-forming "
              "R07171. The reviewed water-forming reference matches after scaling and accounting for omitted protons "
              "and water. The historical local EC points to respiratory complex I. The reduced equation cannot prove "
              "the mechanism or identify a specific quinone-mediated complex.",
              "", "Canonical labels disambiguate compressed symbols such as ICIT, GLX, GLY and SUCCSAL. Local EC can "
              "help distinguish v3/v4 and can be ambiguous or misleading on v6/v16. Both final models saw the same "
              "labels and EC claims. This single-pass comparison cannot isolate their effects, establish calibrated "
              "confidence or estimate robustness across models, runs or alternative prompts."]
    text(out / "biological_interpretation.md", "\n".join(lines))


def readme(out, results):
    lines = ["# May–Sershen final local reaction case study", "",
             "The two models each received one request on every eligible reaction, using the same frozen production "
             "evidence and historically supported model-specific output handling. The supplied species annotations "
             "were reviewed before this study. The study did not repeat species inference.", "",
             "## Final results", "",
             "| Measure | Qwen constrained JSON | MetaboLLM MCQA |", "| --- | ---: | ---: |"]
    measures = (("Fused Recall@1 / @5 / @10", lambda r: " / ".join(f"{r[f'recall_at_{k}_hits']}/15" for k in (1, 5, 10))),
                ("Correct selections on positives", lambda r: f"{r['correct_positive']}/15"),
                ("Incorrect selections on positives", lambda r: r["wrong_positive"]),
                ("Appropriate no-match abstentions", lambda r: f"{r['appropriate_abstention']}/7"),
                ("Incorrect selections on no-match", lambda r: r["wrong_no_match"]),
                ("Abstentions on positives", lambda r: r["positive_abstention"]),
                ("Response-contract violations", lambda r: r["contract_violation"]),
                ("Operational failures", lambda r: r["operational_failure"]),
                ("Overall correct", lambda r: f"{r['overall_correct']}/22"),
                ("Annotation precision", lambda r: f"{r['precision']:.1%}" if r["precision"] is not None else "NA"),
                ("Annotation coverage", lambda r: f"{r['coverage']:.1%}"),
                ("Response compliance", lambda r: f"{r['fully_compliant']}/22"),
                ("Input / output tokens", lambda r: f"{r['input_tokens']:,} / {r['output_tokens']:,}"),
                ("Preparation, load and execution", lambda r: f"{r['prepare_and_load_seconds'] + r['terminal_seconds']:.1f} s"))
    for label, formatter in measures:
        lines.append(f"| {label} | {formatter(results[0])} | {formatter(results[1])} |")
    lines += ["", "## Historical context", "",
              "| Run | Retrieval and output mechanism | Correct positives | Appropriate abstentions | Overall correct |",
              "| --- | --- | ---: | ---: | ---: |",
              "| Original archived GPT-6.1-terra | Original BM25+dense RRF, original TARGET, provider structured JSON | 6/15 | 7/7 | 13/22 |",
              "| Collaborator Phase 3D GPT report, run 1 | Biological retrieval enrichment, original TARGET, provider JSON | 12/15 | 7/7 | 19/22 |",
              "| Collaborator Phase 3D GPT report, runs 2 and 3 each | Same reported workflow | 11/15 | 7/7 | 18/22 |",
              "| Prior Phase 3E.3 Qwen S4 | T1 and S4, prompted JSON without grammar | 14/15 | 0/7 | 14/22 |",
              "| Prior Phase 3E.3 MetaboLLM S4 | T1 and S4, prompted JSON without grammar | 13/15 | 0/7 | 13/22 |"]
    for label, mechanism, r in zip(("Final Phase 3E Qwen", "Final Phase 3E MetaboLLM"),
                                   ("T1 and S4, Cook positional JSON grammar", "T1 and shared S4 evidence, historical MCQA"), results,
                                   strict=True):
        lines.append(f"| {label} | {mechanism} | {r['correct_positive']}/15 | {r['appropriate_abstention']}/7 | {r['overall_correct']}/22 |")
    lines += ["", "The original GPT trace had six positive references offered. The Phase 3D collaborator reports "
              "recorded 15 offered and three noncompliant attempted abstentions per run. The later raw traces were "
              "unavailable. Retrieval, prompts, checkpoints and output mechanisms vary across the historical results. "
              "They are descriptive comparisons and do not isolate a model effect.",
              "", "## Package contents", "",
              "- [Methods](METHODS.md) · [Biological interpretation](biological_interpretation.md) · [Reproducibility](REPRODUCIBILITY.md)",
              "- [Aggregate metrics](aggregate_metrics.csv) · [Paired reaction outcomes](reaction_comparison.csv) · "
              "[Qwen](qwen_reaction_results.csv) · [MetaboLLM](metabollm_reaction_results.csv)",
              "- [Retrieval rankings and evidence](retrieval_evidence.json) · [Retrieval metrics](retrieval_metrics.csv) · "
              "[Retrieval figure](figures/retrieval.pdf) · [Selection and abstention figure](figures/selection_outcomes.pdf)",
              "- [Raw responses](raw_inference_responses.json) · [Response validation](response_validation.json) · "
              "[Execution manifest](execution_manifest.json) · [Checksums](artifact_checksums.json)",
              "- [Qwen prediction SBML](MaySershenTBME2016_qwen_predicted.xml) · "
              "[MetaboLLM prediction SBML](MaySershenTBME2016_metabollm_predicted.xml) · [Reviewed species](final_species.csv)"]
    text(out / "README.md", "\n".join(lines))


def finish_package(root, out, aggregates):
    provenance = out / "provenance"
    provenance.mkdir()
    old = root / WORKTREES / "phase3e" / PHASE / "selector_enrichment"
    paths = {
        "original_may_pipeline_report.md": root / "MaySershen/MaySershenTBME2016_final.md",
        "collaborator_summary_audit.md": old / "may_sershen_failure_audit.md",
        "phase3e3_method_recommendation.md": old / "local/execution_reg001/method_recommendation.md",
        "run_phase3e_may_local.py": TREE / "scripts/run_phase3e_may_local.py",
        "report_phase3e_may_local.py": Path(__file__),
        "verify_phase3e_integration.py": TREE / "scripts/verify_phase3e_integration.py",
        "test_phase3e_may_bridge.py": TREE / "tests/test_phase3e_may_bridge.py",
    }
    for name, path in paths.items():
        shutil.copyfile(path, provenance / name)
    qwen, metabo = aggregates
    text(out / "proposed_goals_update.md", f"""# Proposed roadmap update

- [x] Complete Phase 3E.4 integration and offline verification.
- [x] Complete the final May–Sershen local case study using reviewed species
  inputs and identical T1 evidence. Qwen constrained JSON scored
  {qwen['correct_positive']}/15 correct positives and {qwen['appropriate_abstention']}/7
  appropriate no-match abstentions. MetaboLLM MCQA scored
  {metabo['correct_positive']}/15 and {metabo['appropriate_abstention']}/7.
- [x] Seal the 44 raw outcomes and assemble comparative tables, SBML prediction
  exports and figures. Preserve prior comparisons and the held-out seal.
- [ ] Review and approve the case-study package before publication.

Retain the residual biological no-match errors, simplified-equation/cofactor
limitations and use of reviewed species inputs as scientific findings.
The local case study used a single pass per model. GPT evaluation remains
outside the current scope and requires separate authorization.""")
    write(out / "artifact_checksums.json", {p.relative_to(out).as_posix(): retrieval.sha256(p)
          for p in sorted(out.rglob("*")) if p.is_file()})


def main(root, run, out):
    out.mkdir(parents=True, exist_ok=False)
    manifest = read(PLAN / "may_local_manifest.json")
    raw, summary = seal(run, manifest)
    write(out / "raw_inference_responses.json", raw)
    write(out / "inference_seal.json", {"models": summary, "total_attempts": 44, "provider_calls": 0,
                                        "raw_sha256": retrieval.sha256(out / "raw_inference_responses.json")})
    sources = read(PLAN / "may_input_manifest.json")
    for name, sha in sources.items():
        require(root / name, sha)
    truth = {r["reaction_id"]: set(filter(None, r["expected_kegg_ids"].split(";")))
             for r in csv_rows(root / CASE / "reaction_level_results.csv")
             if r["condition"] == "Baseline" and r["method"] == "rrf"}
    assert set(truth) == set(ORDER) and {rid for rid, ref in truth.items() if not ref} == NO_MATCH
    evidence = {r["reaction_id"]: r for r in read(run / "retrieval_evidence.json")}
    recalls = []
    for field, method in (("bm25_top100", "BM25"), ("dense_top100", "Dense"), ("fused_top10", "Fused")):
        for k in (1, 5, 10):
            recalls.append({"method": method, "k": k, "hits": sum(bool(truth[rid].intersection(row[field][:k]))
                          for rid, row in evidence.items()), "positives": 15})
    fused = {r["k"]: r["hits"] for r in recalls if r["method"] == "Fused"}
    assert fused == {1: 15, 5: 15, 10: 15}
    for name in ("retrieval_evidence.json", "retrieval_verification.json", "execution_timing.json"):
        shutil.copyfile(run / name, out / name)
    frozen_files = ("may_input_manifest.json", "may_local_manifest.json", "may_local_runtime_resources.json",
                    "may_shared_evidence.json", "resource_manifest.json", "may_local_plan.md")
    for name in (*frozen_files, *(info["request_file"] for info in manifest["models"].values())):
        shutil.copyfile(PLAN / name, out / name)
    for path in (root / CASE / "inputs").iterdir():
        if f"{CASE.as_posix()}/inputs/{path.name}" in sources:
            shutil.copyfile(path, out / path.name)
    for name in ("reference_chemistry_review.csv", "followup/no_match_review.md"):
        shutil.copyfile(root / CASE / name, out / Path(name).name)
    for name in ("METHODS.md", "REPRODUCIBILITY.md"):
        shutil.copyfile(run / name, out / name)
    table(out / "evaluation_references.csv", [{"reaction_id": rid, "expected_kegg_ids": ";".join(sorted(truth[rid])),
             "reference_positive": bool(truth[rid])} for rid in ORDER])
    timing = read(run / "execution_timing.json")
    by_model, aggregates, sbml, plot_data = {}, [], [], []
    for model in MODELS:
        shutil.copyfile(run / f"{model}.sqlite", out / f"{model}.sqlite")
        requests = {r["reaction_id"]: r for r in records(PLAN / manifest["models"][model]["request_file"])}
        rows = [status_row(model, rid, raw[model][rid], requests[rid], truth[rid], evidence[rid]["reaction_equation"])
                for rid in ORDER]
        by_model[model] = {r["reaction_id"]: r for r in rows}
        aggregate = metrics(model, rows, fused, timing[model])
        plots = dict(aggregate)
        for rid, source in requests.items():
            frozen = {key: value for key, value in source.items() if key != "request_sha256"}
            bound = {**frozen, "configuration_id": model, "model_id": MAY,
                     "frozen_request_sha256": source["request_sha256"]}
            assert raw[model][rid]["request_sha256"] == grounded.digest(bound)
        for cohort, membership in (("Reference-positive", set(ORDER) - NO_MATCH), ("Reviewed no-match", NO_MATCH)):
            for outcome in ("contract_violation", "operational_failure"):
                plots[f"{cohort}_{outcome}"] = sum(r["reaction_id"] in membership and r["outcome"] == outcome for r in rows)
        plot_data.append(plots)
        aggregates.append(aggregate)
        table(out / f"{DISPLAY[model].lower()}_reaction_results.csv", rows)
        sbml.append(export_sbml(out / "MaySershenTBME2016_reaction_assessment.xml", out, model, rows))
    write(out / "response_validation.json", {m: {rid: raw[m][rid]["strict"] for rid in ORDER} for m in MODELS})
    combined = [{"reaction_id": rid, "equation": evidence[rid]["reaction_equation"],
                 "reference_kegg_ids": ";".join(sorted(truth[rid])),
                 **{f"{DISPLAY[m].lower()}_{field}": by_model[m][rid][field]
                    for m in MODELS for field in ("selected_kegg_id", "selected_rank", "outcome", "termination", "request_sha256")}}
                for rid in ORDER]
    table(out / "reaction_comparison.csv", combined)
    table(out / "aggregate_metrics.csv", aggregates)
    table(out / "retrieval_metrics.csv", recalls)
    figures(out / "figures", recalls, plot_data)
    write(out / "execution_manifest.json", {"commit": COMMIT, "total_local_attempts": 44,
          "provider_calls": 0, "request_plan_sha256": retrieval.sha256(PLAN / "may_local_manifest.json"),
          "runner_sha256": retrieval.sha256(TREE / "scripts/run_phase3e_may_local.py"),
          "reporter_sha256": retrieval.sha256(Path(__file__)),
          "inference_seal_sha256": retrieval.sha256(out / "inference_seal.json"),
          "evaluation_references_sha256": retrieval.sha256(out / "evaluation_references.csv"),
          "timing": timing, "annotated_sbml": sbml})
    biological_review(out, evidence, combined, csv_rows(out / "reference_chemistry_review.csv"))
    readme(out, aggregates)
    finish_package(root, out, aggregates)
    print(json.dumps(aggregates, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.primary.resolve(), args.run.resolve(), args.output.resolve())
