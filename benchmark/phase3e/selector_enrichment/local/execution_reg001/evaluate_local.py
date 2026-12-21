"""Score the sealed local experiment, using reviewed May references only after freeze."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing

from execute_local import OUT, PREFLIGHT, PINS, GATE, preflight, utc
from preflight import account
from prepare import CASE, ARMS, grounded, dump_jsonl, jsonl, read, retrieval, require, save, write_csv
from evaluate import metrics, PAIRS, FOCUS


def freeze(primary):
    plans, _, evidence = preflight(primary)
    metadata = {}
    records = []
    for key, plan in plans.items():
        path = OUT / f"{key}.sqlite"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            bindings = db.execute("SELECT model,identity FROM binding").fetchall()
            if len(bindings) != 1 or bindings[0][0] != key:
                raise ValueError("Incorrect local model binding")
            identity = json.loads(bindings[0][1])
            if identity["plan_sha256"] != PINS[key] or identity["gate_sha256"] != GATE:
                raise ValueError("Ledger digest differs from the authorized plan")
            actual = db.execute("SELECT sequence,id,payload FROM results ORDER BY sequence").fetchall()
            if len(actual) != 110 or any(payload is None for _, _, payload in actual):
                raise ValueError(f"Unfinished results for {key}")
            for prescribed, (seq, execution_id, payload) in zip(plan, actual):
                row = json.loads(payload)
                if (seq != prescribed["sequence"] or execution_id != prescribed["execution_id"] or
                    any(row[k] != value for k, value in prescribed.items()) or row["smoke_only"] or
                    row["model_key"] != key or row["model_identity"] != identity):
                    raise ValueError("Raw row metadata drift")
                records.append(row)
            sessions = db.execute("SELECT started,finished,load_seconds FROM sessions ORDER BY started").fetchall()
        metadata[key] = {"plan_sha256": PINS[key], "sqlite_sha256": retrieval.sha256(path), "sessions": sessions,
                         "identity": identity}
    assert len(records) == len({r["execution_id"] for r in records}) == 220
    path = OUT / "raw_inference_records.jsonl.gz"
    seal_path = OUT / "inference_freeze.json"
    if seal_path.exists():
        seal = read(seal_path)
        require(path, seal["raw_sha256"])
        if seal["models"] != json.loads(json.dumps(metadata)) or list(jsonl(path)) != records:
            raise ValueError("Inference ledger changed after freezing")
    else:
        dump_jsonl(path, records)
        save(seal_path, {"finished_at": utc(), "raw_sha256": retrieval.sha256(path),
                         "primary_terminal_count": 220, "smoke_included": False,
                         "paid_requests": 0, "models": metadata})
    return records, evidence


def review_labels(primary, evidence):
    path = primary / CASE / "reaction_level_results.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        references = {r["reaction_id"]: set(filter(None, r["expected_kegg_ids"].split(";")))
                      for r in csv.DictReader(stream) if r["condition"] == "Baseline" and r["method"] == "rrf"}
    if references.keys() != evidence.keys() or sum(bool(r) for r in references.values()) != 15:
        raise ValueError("Reviewed May references or denominator differs")
    return references, retrieval.sha256(path)


def raw_diagnostic(row):
    raw = row.get("raw_text")
    try:
        data = json.loads(raw or "")
    except (TypeError, ValueError):
        data = {}
        # Diagnostic only. Strict status is already immutable in the raw record.
        if isinstance(raw, str):
            match = re.fullmatch(r"\s*```(?:json)?\s*(\{.*\})\s*```\s*", raw, re.S | re.I)
            if match:
                try:
                    data = json.loads(match[1])
                except ValueError:
                    pass
    if not isinstance(data, dict):
        data = {}
    intent = "abstain" if data.get("abstain") is True else (
        "select" if data.get("abstain") is False and isinstance(data.get("predicted_kegg_id"), str) else "unclear")
    if intent == "unclear" and "abstain" not in data and isinstance(data.get("predicted_kegg_id"), str):
        intent = "select"
    if (intent == "unclear" and data.get("abstain") is False and data.get("predicted_kegg_id") is None
        and isinstance(data.get("abstention_reason"), str) and data["abstention_reason"].strip()):
        intent = "contradictory_abstention"
    if intent == "unclear" and isinstance(raw, str):
        flags = set(re.findall(r'"abstain"\s*:\s*(true|false)\b', raw))
        ids = set(re.findall(r'"predicted_kegg_id"\s*:\s*"(R[0-9]{5})"', raw))
        if flags == {"true"}:
            intent = "abstain"
        elif flags == {"false"} and len(ids) == 1:
            intent = "select"
            data["predicted_kegg_id"] = next(iter(ids))
    errors = row["errors"]
    message = " | ".join(errors)
    issues = []
    if row["status"] == "schema_invalid":
        if not data:
            issues.append("malformed_json_or_nonobject")
        if data and "abstention_reason" not in data:
            issues.append("missing_abstention_reason")
        if not issues:
            issues.append("other_schema_failure")
    if row["status"] == "evidence_noncompliant":
        if "abstention must not select evidence" in message and data.get("supporting_evidence_ids"):
            issues.append("abstention_with_nonempty_support")
        if "selection does not match" in message:
            issues.append("selection_id_rank_or_support_mismatch")
        if not issues:
            issues.append("other_evidence_noncompliance")
    if row["termination"] == "generation_limit":
        issues.append("generation_limit")
    return intent, data, issues


def scored_rows(records, evidence, refs):
    scored = []
    for row in records:
        rid = row["reaction_id"]
        wanted = refs[rid]
        intent, raw, issues = raw_diagnostic(row)
        accepted = row.get("parsed") or {}
        status = row["status"]
        candidates = {e["kegg_id"]: e for e in evidence[rid]["evidence"]}
        predicted = accepted.get("predicted_kegg_id") if status == "selected" else None
        intended = raw.get("predicted_kegg_id") if intent == "select" else None
        if "selection_id_rank_or_support_mismatch" in issues:
            if intended is None:
                issues.append("missing_selected_id")
            elif intended not in candidates:
                issues.append("invalid_or_unoffered_id")
            elif raw.get("selected_evidence_rank") != candidates[intended]["fused_rank"]:
                issues.append("candidate_rank_mismatch")
            elif candidates[intended]["evidence_id"] not in (raw.get("supporting_evidence_ids") or []):
                issues.append("missing_selected_support")
        correct = bool(predicted and predicted in wanted)
        appropriate = not wanted and status == "abstained"
        outcome = ("correct_selection" if correct else "incorrect_selection" if predicted else
                   "appropriate_abstention" if appropriate else "valid_positive_abstention" if status == "abstained" else
                   status if status in ("schema_invalid", "evidence_noncompliant") else "incomplete"
                   if row["termination"] == "generation_limit" else "operational_failure")
        scored.append({k: row.get(k) for k in ("model_key", "arm", "reaction_id", "execution_id", "payload_sha256",
                        "candidate_sha256", "sequence", "input_tokens", "output_tokens", "seconds",
                        "peak_allocated_mib", "peak_reserved_mib", "termination", "status")} |
                      {"reference_positive": bool(wanted), "reference_ids": "|".join(sorted(wanted)),
                       "retrieved": bool(wanted & candidates.keys()), "selected": predicted,
                       "selected_evidence_rank": accepted.get("selected_evidence_rank"),
                       "confidence": accepted.get("confidence"),
                       "outcome": outcome, "correct_outcome": correct or appropriate, "attempted_abstention": intent == "abstain",
                       "schema_compliant": status in ("selected", "abstained", "evidence_noncompliant"),
                       "fully_compliant": status in ("selected", "abstained"),
                       "raw_intent": intent, "intended_id": intended, "intended_reference_match": bool(intended in wanted),
                       "contract_issues": "|".join(issues), "errors": "; ".join(row["errors"]),
                       "reasoning_summary": accepted.get("reasoning_summary") or raw.get("reasoning_summary"),
                       "abstention_reason": accepted.get("abstention_reason") or raw.get("abstention_reason"),
                       "measured_micro_usd": 0, "reserved_micro_usd": 0, "elapsed_seconds": row.get("seconds")})
    return scored


def summarize(rows):
    output = []
    gate = read(PREFLIGHT / "eligibility_gate.json")
    for key in PINS:
        for arm in ARMS:
            selected = [r for r in rows if (r["model_key"], r["arm"]) == (key, arm)]
            for population, group in (("all", selected),
                    ("reference_positive", [r for r in selected if r["reference_positive"]]),
                    ("reviewed_no_match", [r for r in selected if not r["reference_positive"]])):
                summary = metrics(group)
                summary.pop("unknown_cost_count")
                summary.update(model=key, arm=arm, population=population,
                    generation_limit=sum(r["termination"] == "generation_limit" for r in group),
                    attempted_abstentions=sum(r["attempted_abstention"] for r in group),
                    noncompliant_abstentions=sum(r["attempted_abstention"] and r["status"] != "abstained" for r in group),
                    peak_allocated_mib=max((r["peak_allocated_mib"] or 0 for r in group), default=0),
                    peak_reserved_mib=max((r["peak_reserved_mib"] or 0 for r in group), default=0))
                if population == "all":
                    summary.update(account(group, gate))
                output.append(summary)
    return output


def comparisons(rows):
    keyed = {(r["model_key"], r["arm"], r["reaction_id"]): r for r in rows}
    keys = sorted({r["reaction_id"] for r in rows}, key=lambda r: int(r[1:]))
    details = []
    groups = [(key, key, a, b) for key in PINS for a, b in PAIRS]
    groups.extend(("qwen", "metabollm", arm, arm) for arm in ARMS)
    summary = []
    for model_a, model_b, arm_a, arm_b in groups:
        block = []
        for rid in keys:
            a, b = keyed[model_a, arm_a, rid], keyed[model_b, arm_b, rid]
            block.append({"model_before": model_a, "model_after": model_b, "arm_before": arm_a, "arm_after": arm_b,
                "reaction_id": rid, "reference_positive": a["reference_positive"], "before_outcome": a["outcome"],
                "after_outcome": b["outcome"], "before_selected": a["selected"], "after_selected": b["selected"],
                "recovered": not a["correct_outcome"] and b["correct_outcome"],
                "lost": a["correct_outcome"] and not b["correct_outcome"],
                "new_correct_selection": a["outcome"] != "correct_selection" and b["outcome"] == "correct_selection",
                "new_incorrect_selection": a["outcome"] != "incorrect_selection" and b["outcome"] == "incorrect_selection",
                "new_valid_abstention": a["status"] != "abstained" and b["status"] == "abstained",
                "no_match_abstention_delta": int(b["outcome"] == "appropriate_abstention") - int(a["outcome"] == "appropriate_abstention"),
                "compliance_delta": int(b["fully_compliant"]) - int(a["fully_compliant"]),
                "input_delta": b["input_tokens"] - a["input_tokens"],
                "output_delta": (b["output_tokens"] - a["output_tokens"]
                                 if a["output_tokens"] is not None and b["output_tokens"] is not None else None)})
        details.extend(block)
        summary.append({"model_before": model_a, "model_after": model_b, "arm_before": arm_a, "arm_after": arm_b,
                        "n": len(block), **{column: sum(r[column] for r in block if r[column] is not None)
                            for column in ("recovered", "lost", "new_correct_selection", "new_incorrect_selection",
                                "new_valid_abstention", "no_match_abstention_delta", "compliance_delta",
                                "input_delta", "output_delta")}})
    return details, summary


def figure_set(rows, summary, paired):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    import numpy as np

    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    colors = ["#26456E", "#AD6240"]
    models = ["Qwen", "MetaboLLM"]
    x = np.arange(5)

    def finish(fig, name):
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    for name, cohort, metric, ymax, label in [
        ("positive_selections", "reference_positive", "correct_selection", 15, "Correct selections out of 15"),
        ("overall_correct", "all", "correct_outcomes", 22, "Correct outcomes out of 22"),
        ("schema_compliance", "all", "schema_compliance", 100, "Schema compliance (%)")]:
        fig, ax = plt.subplots(figsize=(6.6, 3.5), layout="constrained")
        for j, (key, model) in enumerate(zip(PINS, models)):
            items = [r for r in summary if r["model"] == key and r["population"] == cohort]
            y = [r[metric] * (100 if ymax == 100 else 1) for r in items]
            bars = ax.bar(x + (j - .5)*.32, y, .30, color=colors[j], label=model)
            ax.bar_label(bars, fmt="%.0f", padding=3)
        ax.set(xticks=x, xticklabels=ARMS, ylabel=label, ylim=(0, ymax * 1.18))
        ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.5, -.12))
        finish(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True, layout="constrained")
    for key, model, ax in zip(PINS, models, axes):
        items = [r for r in summary if r["model"] == key and r["population"] == "reviewed_no_match"]
        for j, (label, col) in enumerate((("Appropriate abstention", "appropriate_abstention"),
                                          ("Incorrect selection", "incorrect_selection"))):
            bars = ax.bar(x + (j - .5)*.32, [r[col] for r in items], .30, color=colors[j], label=label)
            ax.bar_label(bars, fmt="%.0f", padding=3)
        ax.set(title=model, xticks=x, xticklabels=ARMS, ylim=(0, 8.3))
    axes[0].set_ylabel("Reviewed no-match reactions out of 7")
    axes[-1].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12))
    finish(fig, "no_match_outcomes")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    limit = max(r[k] for r in paired for k in ("recovered", "lost")) + 2
    for key, model, ax in zip(PINS, models, axes):
        items = [r for r in paired if r["model_before"] == key == r["model_after"]]
        ax.bar(x-.16, [r["recovered"] for r in items], .31, color=colors[0], label="Recovered")
        ax.bar(x+.16, [-r["lost"] for r in items], .31, color=colors[1], label="Lost")
        ax.axhline(0, color="#555", lw=.8)
        ax.set(title=model, xticks=x, xticklabels=[f"{r['arm_before']}→{r['arm_after']}" for r in items],
               ylim=(-limit, limit))
    axes[0].set_ylabel("Paired reaction outcomes")
    axes[-1].legend(frameon=False)
    finish(fig, "paired_recovery_loss")

    ordered = ("correct_selection", "appropriate_abstention", "valid_positive_abstention",
               "incorrect_selection", "evidence_noncompliant", "schema_invalid", "incomplete", "operational_failure")
    palette = ["#285575", "#69A89C", "#B8D5D0", "#B45F38", "#8D6AA8", "#B2A1C9", "#D8B574", "#C8CDD1"]
    keyed = {(r["reaction_id"], r["model_key"], r["arm"]): r["outcome"] for r in rows}
    ids = sorted({r["reaction_id"] for r in rows}, key=lambda rid: int(rid[1:]))
    array = np.asarray([[ordered.index(keyed[rid, model, arm]) for model in PINS for arm in ARMS] for rid in ids])
    fig, ax = plt.subplots(figsize=(8.3, 7.3), layout="constrained")
    ax.imshow(array, cmap=ListedColormap(palette), aspect="auto", vmin=-.5, vmax=len(ordered)-.5)
    ax.set(xticks=range(10), xticklabels=ARMS * 2, yticks=range(22), yticklabels=ids)
    ax.axvline(4.5, color="white", lw=2)
    ax.text(.25, 1.02, "Qwen", ha="center", transform=ax.transAxes)
    ax.text(.75, 1.02, "MetaboLLM", ha="center", transform=ax.transAxes)
    ax.legend(handles=[Patch(facecolor=c, label=o.replace("_", " ")) for o, c in zip(ordered, palette)],
              frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.5, -.07))
    finish(fig, "reaction_outcomes")


def write_reports(primary):
    records, evidence = freeze(primary)
    refs, ref_hash = review_labels(primary, evidence)
    for name in ("manifest.json", "eligibility_gate.json"):
        (OUT / ("execution_plan_" + name)).write_bytes((PREFLIGHT / name).read_bytes())
    rows = scored_rows(records, evidence, refs)
    summary = summarize(rows)
    details, paired = comparisons(rows)
    write_csv(OUT / "parsed_predictions.csv", rows)
    write_csv(OUT / "reaction_outcomes.csv", rows)
    write_csv(OUT / "model_configuration_metrics.csv", summary, list(dict.fromkeys(k for row in summary for k in row)))
    write_csv(OUT / "paired_comparisons.csv", paired)
    write_csv(OUT / "reaction_regressions.csv", details)
    write_csv(OUT / "no_match_analysis.csv", [r for r in rows if not r["reference_positive"]])
    write_csv(OUT / "response_compliance_analysis.csv", rows)
    write_csv(OUT / "generation_termination_analysis.csv", [
        {"model": key, "arm": arm, "termination": term, "n": count}
        for key in PINS for arm in ARMS
        for term, count in Counter(r["termination"] for r in rows if (r["model_key"], r["arm"]) == (key, arm)).items()])
    write_csv(OUT / "priority_cases.csv", [r for r in rows if r["reaction_id"] in FOCUS])
    figure_set(rows, summary, paired)
    save(OUT / "provenance.json", {"protocol": "Phase 3E.3 corrected single-pass local selector",
        "plans": PINS, "gate_sha256": GATE, "inference_freeze_sha256": retrieval.sha256(OUT / "inference_freeze.json"),
        "reference_source_sha256": ref_hash, "raw_results_frozen_before_labels": True,
        "primary_terminal_count": len(rows), "smoke_used": False,
        "held_out_access": False, "paid_calls": 0, "report_time": utc()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    args = parser.parse_args()
    write_reports(args.primary.resolve())

