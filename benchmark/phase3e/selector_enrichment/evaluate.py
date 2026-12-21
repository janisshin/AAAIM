"""Analyze a completed authorized ledger. No inference or labeling is performed here."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import sqlite3

from ledger import load_plan
from prepare import ARMS, HERE, MODEL, grounded, read, write_csv

PAIRS = (("S0", "S1"), ("S1", "S2"), ("S2", "S3"), ("S3", "S4"), ("S0", "S4"))
FOCUS = {"v3", "v4", "v6", "v13"}


def response_status(raw, evidence):
    try:
        return grounded.classify_response(raw, evidence, MODEL)
    except (AttributeError, TypeError, ValueError) as error:
        return "provider_error", None, [type(error).__name__]


def predictions(plan, evidence, references, records):
    if set(references) != set(evidence) or sum(bool(r) for r in references.values()) != 15:
        raise ValueError("Reviewed reference denominator differs from the frozen case")
    result = []
    for req in plan:
        rid = req["reaction_id"]
        wanted = set(references[rid])
        frozen = evidence[rid]["evidence"]
        item = records[req["execution_id"]]
        raw = json.loads(item["raw"])
        status, answer, errors = response_status(raw, frozen) if item["outcome"] == "response" else (
            "provider_error", None, ["transport failure"])
        raw = raw if isinstance(raw, dict) else {}
        parsed = None
        if status in ("evidence_noncompliant", "selected", "abstained"):
            blocks = [block.get("text", "") for out in raw.get("output", []) if out.get("type") == "message"
                      for block in out.get("content", []) if block.get("type") == "output_text"]
            parsed = grounded.GroundedAnnotation.model_validate_json("".join(blocks), strict=True)
        attempted = bool(parsed and parsed.abstain)
        selected = answer["predicted_kegg_id"] if status == "selected" else ""
        correct = bool(selected and selected in wanted)
        appropriate = bool(not wanted and status == "abstained")
        usage = raw.get("usage") or {}
        outcome = ("correct_selection" if correct else "incorrect_selection" if selected else "appropriate_abstention"
                   if appropriate else "valid_positive_abstention" if status == "abstained" else status
                   if status in ("evidence_noncompliant", "schema_invalid") else "operational_failure")
        result.append({k: req[k] for k in ("arm", "repeat", "reaction_id", "execution_id", "payload_sha256")} |
                      {"reference_positive": bool(wanted), "reference_ids": "|".join(sorted(wanted)),
                       "retrieved": any(r["kegg_id"] in wanted for r in frozen), "selected": selected,
                       "selected_evidence_rank": answer["selected_evidence_rank"] if selected else "",
                       "status": status, "outcome": outcome, "correct_outcome": correct or appropriate,
                       "attempted_abstention": attempted, "schema_compliant": parsed is not None,
                       "errors": "|".join(errors), "returned_model": raw.get("model"),
                       "system_fingerprint": raw.get("system_fingerprint"), "provider_response_id": raw.get("id"),
                       "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
                       "measured_micro_usd": item["measured"],
                       "reserved_micro_usd": item["reserve"], "elapsed_seconds": item["elapsed"],
                       "biological_note": "Manuscript reference separate from defensible SBML-only abstention"
                       if rid in ("v6", "v13") else ""})
    return result


def metrics(rows):
    n = len(rows)
    counts = Counter(r["outcome"] for r in rows)
    selected = counts["correct_selection"] + counts["incorrect_selection"]
    positive = [r for r in rows if r["reference_positive"]]
    n_retrieved = sum(r["retrieved"] for r in positive)
    attempts = sum(r["attempted_abstention"] for r in rows)
    valid = sum(r["status"] == "abstained" for r in rows)
    divide = lambda a, b: a / b if b else None
    return {"n": n, "positive": len(positive), "no_match": n - len(positive),
            **{k: counts[k] for k in ("correct_selection", "incorrect_selection", "appropriate_abstention",
                                      "valid_positive_abstention", "evidence_noncompliant", "schema_invalid",
                                      "operational_failure")},
            "exact_positive_accuracy": divide(counts["correct_selection"], len(positive)),
            "accuracy_given_retrieval": divide(sum(r["outcome"] == "correct_selection" and r["retrieved"]
                                                   for r in positive), n_retrieved),
            "correct_outcomes": sum(r["correct_outcome"] for r in rows),
            "selection_precision": divide(counts["correct_selection"], selected),
            "selective_accuracy": divide(counts["correct_selection"], selected),
            "coverage": divide(selected, n), "abstention_compliance": divide(valid, attempts),
            "schema_compliance": divide(sum(r["schema_compliant"] for r in rows), n),
            "fully_compliant": divide(sum(r["status"] in ("selected", "abstained") for r in rows), n),
            **{k: sum(r[k] or 0 for r in rows) for k in ("input_tokens", "output_tokens", "measured_micro_usd",
                                                       "reserved_micro_usd", "elapsed_seconds")},
            "unknown_cost_count": sum(r["measured_micro_usd"] is None for r in rows)}


def paired_rows(predictions):
    rows = {(r["arm"], r["reaction_id"], r["repeat"]): r for r in predictions}
    keys = sorted({(r["reaction_id"], r["repeat"]) for r in predictions})
    paired = []
    for before, after in PAIRS:
        for rid, repeat in keys:
            a, b = (rows[arm, rid, repeat] for arm in (before, after))
            paired.append({"before": before, "after": after, "reaction_id": rid, "repeat": repeat,
                           "reference_positive": a["reference_positive"], "before_outcome": a["outcome"],
                           "after_outcome": b["outcome"], "correct_delta": int(b["correct_outcome"]) - int(a["correct_outcome"]),
                           "new_correct_selection": a["outcome"] != "correct_selection" and b["outcome"] == "correct_selection",
                           "new_incorrect_selection": a["outcome"] != "incorrect_selection" and b["outcome"] == "incorrect_selection",
                           "new_valid_abstention": a["status"] != "abstained" and b["status"] == "abstained",
                           "compliance_delta": int(b["status"] in ("abstained", "selected")) - int(a["status"] in (
                               "abstained", "selected"))})
    return paired


def figure(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, field, title in zip(axes, ("correct_outcomes", "evidence_noncompliant"),
                                ("Correct outcomes", "Evidence noncompliance")):
        for repeat in (1, 2, 3):
            rows = [r for r in report if r["repeat"] == repeat and r["cohort"] == "all"]
            ax.plot(np.arange(5), [r[field] for r in rows], marker="o", label=f"Repeat {repeat}")
        ax.set(xticks=np.arange(5), xticklabels=ARMS, ylabel="Reactions out of 22", title=title)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"selection_and_compliance.{suffix}", dpi=300)
    plt.close(fig)


def report(folder, ledger, references, out):
    manifest, plan, evidence = load_plan(folder)
    with sqlite3.connect("file:" + ledger.resolve().as_posix() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        scope = conn.execute("SELECT scope,digest FROM plan").fetchall()
        if [tuple(r) for r in scope] != [("phase3e3-may-v1", manifest["plan_sha256"])]:
            raise ValueError("Ledger scope or plan digest mismatch")
        records = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM units WHERE outcome IS NOT NULL")}
    if records.keys() != {r["execution_id"] for r in plan}:
        raise ValueError("Require one terminal outcome or explicit audited failure for every planned execution")
    rows = predictions(plan, evidence, read(references), records)
    out.mkdir(exist_ok=False)
    write_csv(out / "per_reaction_predictions.csv", rows)
    summary = []
    for arm in ARMS:
        for repeat in (1, 2, 3):
            group = [r for r in rows if r["arm"] == arm and r["repeat"] == repeat]
            for cohort, subset in (("all", group), ("reference_positive", [r for r in group if r["reference_positive"]]),
                                   ("reviewed_no_match", [r for r in group if not r["reference_positive"]])):
                summary.append({"arm": arm, "repeat": repeat, "cohort": cohort, **metrics(subset)})
    write_csv(out / "repeat_metrics.csv", summary)
    write_csv(out / "runtime_cost.csv", [{k: r[k] for k in ("arm", "repeat", "cohort", "input_tokens",
        "output_tokens", "measured_micro_usd", "reserved_micro_usd", "unknown_cost_count", "elapsed_seconds")}
        for r in summary if r["cohort"] == "all"])
    paired = paired_rows(rows)
    write_csv(out / "paired_comparisons.csv", paired)
    stability = []
    for key, group in groupby(sorted(rows, key=lambda r: (r["arm"], r["reaction_id"], r["repeat"])),
                              key=lambda r: (r["arm"], r["reaction_id"])):
        group = list(group)
        stability.append({"arm": key[0], "reaction_id": key[1],
                          "repeat_outcomes": "|".join(r["outcome"] for r in group),
                          "repeat_selections": "|".join(r["selected"] for r in group),
                          "stable_outcome": len({r["outcome"] for r in group}) == 1,
                          "correct_outcomes": sum(r["correct_outcome"] for r in group)})
    write_csv(out / "repeat_stability.csv", stability)
    reaction_rows = []
    for key, group in groupby(sorted(paired, key=lambda r: (r["before"], r["after"], r["reaction_id"])),
                              key=lambda r: (r["before"], r["after"], r["reaction_id"])):
        group = list(group)
        reaction_rows.append({"before": key[0], "after": key[1], "reaction_id": key[2],
                              **{k: sum(r[k] for r in group) for k in ("correct_delta", "new_correct_selection",
                                   "new_incorrect_selection", "new_valid_abstention", "compliance_delta")}})
    write_csv(out / "paired_by_reaction.csv", reaction_rows)
    write_csv(out / "focus_cases.csv", [r for r in rows if r["reaction_id"] in FOCUS])
    write_csv(out / "compliance_cases.csv", [r for r in rows if r["status"] not in ("selected", "abstained")],
              list(rows[0]))
    figure(summary, out)
    by_arm = defaultdict(list)
    for row in summary:
        if row["cohort"] == "all":
            by_arm[row["arm"]].append(row)
    lines = ["# Method review", "", "| Arm | Correct outcomes by repeat | Incorrect selections by repeat | Evidence violations by repeat |",
             "| --- | --- | --- | --- |"]
    for arm in ARMS:
        cells = [" / ".join(str(r[k]) for r in by_arm[arm]) for k in
                 ("correct_outcomes", "incorrect_selection", "evidence_noncompliant")]
        lines.append("| " + " | ".join([arm, *cells]) + " |")
    lines.extend(["", "Review the within-reaction transitions and the 15-positive and seven-no-match cohorts "
                  "before selecting the follow-up arm. Review SBML-only defensibility of v6 and v13 separately "
                  "from agreement with the reviewed reference. This output does not select an arm automatically."])
    (out / "method_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan-folder", default=HERE, type=Path)
    opts = parser.parse_args()
    report(opts.plan_folder, opts.ledger, opts.references, opts.output)

