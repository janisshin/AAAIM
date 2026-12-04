"""Generate comparisons, candidate audit tables, and editable SVG figures."""
import statistics

from run_followup import HERE, PARENT, load_jsonl, read_csv
from plot_results import Figure
import plot_results


def main():
    plot_results.HERE = HERE
    rows = read_csv(HERE / "metrics.csv")
    reaction_rows = read_csv(HERE / "reaction_level_results.csv")
    shared = [r for r in rows if r["group"] == "shared" and r["method"] == "rrf"]
    pairs = [r for r in rows if r["group"] != "shared"]
    panels = [
        ("Shared queries", shared),
        ("Prespecified and exploratory fusion pairs", pairs),
    ]
    for index, (title, results) in enumerate(panels):
        chart = Figure(1450, 610)
        chart.text(60, 45, title + " · Recall by rank cutoff", 29, bold=True)
        chart.text(60, 82, "15 reference-positive reaction rows · RRF · May–Sershen", 20)
        for step in range(0, 101, 20):
            y = 485 - 3.3 * step
            chart.line(125, y, 1370, y)
            chart.text(105, y, f"{step}%", 16, anchor="end")
        colors = ("#4175a4", "#267553", "#a96020")
        for j, cutoff in enumerate((1, 5, 10)):
            chart.rect(810 + 170*j, 105, 20, 20, colors[j])
            chart.text(840 + 170*j, 115, f"Recall@{cutoff}", 17)
        for j, row in enumerate(results):
            center = 170 + j * (1140 / (len(results) - 1))
            for offset, (cutoff, color) in enumerate(zip((1, 5, 10), colors)):
                value = float(row[f"recall_at_{cutoff}"])
                x, h = center + (offset - 1) * 26 - 11, 330 * value
                chart.rect(x, 485 - h, 22, h, color)
                chart.text(x + 11, 475 - h, round(15 * value), 14, anchor="middle")
            label = row["configuration"].replace("Exploratory ", "Expl. ").replace("Shared ", "")
            chart.text(center, 510, label, 15, anchor="middle")
        chart.text(60, 560, "Bar labels count retrieved references. Full metrics cover all three shared-query retrievers.", 17)
        chart.save(f"recall_{index + 1}")

        methods = ("bm25", "biencoder", "rrf") if index == 0 else ("rrf",)
        width = 240 + len(methods) * (len(results) * 62 + 30)
        heat = Figure(width, 810)
        heat.text(55, 45, title + " · Reference ranks", 28, bold=True)
        heat.text(55, 83, "Teal marks ranks 1–10. Exact ranks appear in the reaction-level table.", 18)
        by_key = {(r["configuration"], r["method"], r["reaction_id"]): r for r in reaction_rows
                  if r["expected_kegg_id"] and (r["group"] == "shared") == (index == 0)}
        ids = sorted({key[2] for key in by_key}, key=lambda r: int(r[1:]))
        for m, method in enumerate(methods):
            left = 170 + m * (len(results) * 62 + 30)
            heat.text(left, 120, method.upper(), 19, bold=True)
            for j, row in enumerate(results):
                name = row["configuration"]
                label = name.replace("Shared ", "S ").replace("Hybrid ", "H").replace("Exploratory ", "E")
                if label == "S baseline": label = "S Base"
                if label == "Baseline": label = "Base"
                x = left + j * 62
                heat.text(x + 30, 151, label, 13, anchor="middle")
                for i, rid in enumerate(ids):
                    record = by_key[name, method, rid]
                    rank = int(record["reference_rank"])
                    y = 175 + i * 39
                    if m == j == 0:
                        heat.text(155, y + 18, f"{rid}  {record['expected_kegg_id']}", 16, anchor="end")
                    fill = "#006068" if rank <= 5 else "#9bd0c7" if rank <= 10 else "#f5d293" if rank <= 50 else "#edf0f1"
                    heat.rect(x, y, 60, 37, fill)
                    heat.text(x + 30, y + 18, rank, 15, color="white" if rank <= 5 else "#253440", anchor="middle")
        heat.save(f"reference_ranks_{index + 1}")

    rrfs = [r for r in reaction_rows if r["method"] == "rrf" and r["expected_kegg_id"]]
    dropped = [r for r in rrfs if int(r["reference_rank"]) > 10
               and min(int(r["bm25_reference_rank"]), int(r["biencoder_reference_rank"])) <= 10]
    lines = ["# Fusion behavior", "",
             "RRF adds 1/(60 + rank) from each component when the candidate is among that component’s first 100. "
             "A missing component contributes zero. The tables use full component ranks even when their contribution is zero.", "",
             "## References excluded from the fused top ten", "",
             "| Group | Configuration | Reaction | Reference | BM25 rank | Dense rank | RRF rank | BM25 contribution | Dense contribution |",
             "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in dropped:
        lines.append(f"| {r['group']} | {r['configuration']} | {r['reaction_id']} | {r['expected_kegg_id']} | "
                     f"{r['bm25_reference_rank']} | {r['biencoder_reference_rank']} | {r['reference_rank']} | "
                     f"{float(r['bm25_rrf_contribution']):.6f} | {float(r['biencoder_rrf_contribution']):.6f} |")
    lines += ["", "## The two A failures across fusion pairs", "",
              "| Configuration | Reaction | BM25 | Dense | RRF | BM25 contribution | Dense contribution |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in rrfs:
        if r["reaction_id"] in {"v3", "v4"} and r["group"] != "shared":
            lines.append(f"| {r['configuration']} | {r['reaction_id']} | {r['bm25_reference_rank']} | "
                         f"{r['biencoder_reference_rank']} | {r['reference_rank']} | "
                         f"{float(r['bm25_rrf_contribution']):.6f} | {float(r['biencoder_rrf_contribution']):.6f} |")
    lines += ["", "## Rank degradation within and outside the top ten", "",
              "| Group | Configuration | RRF below best component | Median positions lost among degraded references |",
              "|---|---|---:|---:|"]
    for r in shared + pairs:
        relevant = [x for x in rrfs if (x["group"], x["configuration"]) == (r["group"], r["configuration"])]
        losses = [int(x["reference_rank"]) - min(int(x["bm25_reference_rank"]), int(x["biencoder_reference_rank"]))
                  for x in relevant]
        losses = [x for x in losses if x > 0]
        lines.append(f"| {r['group']} | {r['configuration']} | {len(losses)} | {statistics.median(losses) if losses else '—'} |")
    (HERE / "fusion_error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    no_match = [r for r in load_jsonl(HERE / "no_match_candidates.jsonl") if r["method"] == "rrf"]
    lines = ["# Candidate inspection for the seven no-match rows", "",
             "Rank-one candidates are shown for selected representations. The data file holds every top ten "
             "for all shared methods and fusion configurations. These candidates do not establish annotation precision.", "",
             "| Reaction | Configuration | Top candidate | Catalog definition |",
             "|---|---|---|---|"]
    for r in no_match:
        if r["configuration"] in {"Baseline", "AC", "ACE", "Hybrid 1", "Hybrid 5", "Exploratory 1", "Exploratory 2"}:
            definition = r["definitions"][0].replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {r['reaction_id']} | {r['configuration']} | {r['ranked_ids'][0]} | {definition} |")
    (HERE / "no_match_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
