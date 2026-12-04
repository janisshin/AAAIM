"""Dependency-free SVG figures; render_figures.ps1 creates high-resolution PNGs."""
import csv
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONDITIONS = ["Baseline", "A", "B", "C", "AB", "AC", "BC", "ABC"]
METHODS = ["bm25", "biencoder", "rrf"]
LABELS = ["BM25", "Fine-tuned bi-encoder", "RRF"]


class Figure:
    def __init__(self, width, height):
        self.width, self.height, self.items = width, height, []

    def rect(self, x, y, w, h, color, stroke=None, linewidth=1):
        self.items.append(dict(kind="rect", x=x, y=y, width=w, height=h, color=color, stroke=stroke, linewidth=linewidth))

    def line(self, x, y, x2, y2, color="#dce1e5", linewidth=1):
        self.items.append(dict(kind="line", x=x, y=y, x2=x2, y2=y2, color=color, linewidth=linewidth))

    def text(self, x, y, text, size=18, color="#253440", bold=False, anchor="start"):
        self.items.append(dict(kind="text", x=x, y=y, text=str(text), size=size, color=color, bold=bold, anchor=anchor))

    def save(self, stem):
        folder = HERE / "figures"
        folder.mkdir(exist_ok=True)
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}" role="img">',
                 f'<title>May–Sershen: {html.escape(stem.replace("_", " "))}</title>', '<rect width="100%" height="100%" fill="white"/>',
                 '<g font-family="Arial, Liberation Sans, sans-serif">']
        for item in self.items:
            if item["kind"] == "rect":
                stroke = f' stroke="{item["stroke"]}" stroke-width="{item["linewidth"]}"' if item["stroke"] else ""
                parts.append(f'<rect x="{item["x"]}" y="{item["y"]}" width="{item["width"]}" height="{item["height"]}" fill="{item["color"]}"{stroke}/>')
            elif item["kind"] == "line":
                parts.append(f'<line x1="{item["x"]}" y1="{item["y"]}" x2="{item["x2"]}" y2="{item["y2"]}" stroke="{item["color"]}" stroke-width="{item["linewidth"]}"/>')
            else:
                weight = "bold" if item["bold"] else "normal"
                parts.append(f'<text x="{item["x"]}" y="{item["y"]}" font-size="{item["size"]}" fill="{item["color"]}" font-weight="{weight}" text-anchor="{item["anchor"]}" dominant-baseline="central">{html.escape(item["text"])}</text>')
        parts.append("</g></svg>")
        (folder / f"{stem}.svg").write_text("\n".join(parts), encoding="utf-8")
        (folder / f"{stem}.scene.json").write_text(json.dumps({"width": self.width, "height": self.height, "items": self.items}, ensure_ascii=False), encoding="utf-8")


def main():
    with (HERE / "metrics.csv").open(encoding="utf-8") as f:
        values = {(r["condition"], r["method"]): float(r["recall_at_10"]) for r in csv.DictReader(f)}
    fig = Figure(1600, 790)
    fig.text(70, 48, "May–Sershen: reaction retrieval after query enrichment", 30, bold=True)
    fig.text(70, 90, "15 reference-positive reaction rows · Values above bars are counts out of 15", 20, color="#54616b")
    colors = ["#4477AA", "#EE6677", "#228833"]
    for j, (label, color) in enumerate(zip(LABELS, colors)):
        x = [850, 1040, 1370][j]
        fig.rect(x, 130, 22, 22, color)
        fig.text(x + 32, 141, label, 18)
    fig.text(70, 147, "Recall@10 (%)", 19, bold=True)
    left, bottom, chart_height = 120, 620, 410
    for value in (0, 20, 40, 60, 80, 100):
        y = bottom - value / 100 * chart_height
        fig.line(left, y, 1530, y)
        fig.text(left - 20, y, value, 18, anchor="end", color="#54616b")
    for i, condition in enumerate(CONDITIONS):
        center = 205 + i * 175
        for j, (method, color) in enumerate(zip(METHODS, colors)):
            height = values[condition, method] * chart_height
            x = center + (j - 1) * 38 - 17
            fig.rect(x, bottom - height, 34, height, color)
            fig.text(x + 17, bottom - height - 18, round(values[condition, method] * 15), 18, anchor="middle", bold=True)
        fig.text(center, bottom + 30, condition, 20, anchor="middle", bold=condition == "Baseline")
    fig.text(70, 703, "A: canonical ChEBI names     B: mapped KEGG compound IDs     C: original reaction-local EC numbers", 19)
    fig.text(70, 744, "Frozen catalog, documents and encoder. No LLM selection. Exploratory single-model case study.", 18, color="#54616b")
    fig.save("recall_at_10")
    rows = [json.loads(x) for x in (HERE / "rankings.jsonl").read_text(encoding="utf-8").splitlines()]
    ranks = {(x["reaction_id"], x["condition"], x["method"]): x["reference_rank"] for x in rows if x["reference_positive"]}
    ids = sorted({x[0] for x in ranks}, key=lambda x: int(x[1:]))
    refs = {r["reaction_id"]: r["expected_kegg_ids"][0] for r in rows if r["reference_positive"]}
    misses = {"v3", "v4", "v5", "v6", "v7", "v10", "v11", "v12", "v13"}
    palette = ["#005A60", "#238B8B", "#83C5BE", "#FFE3AD", "#F7BC75", "#EEEEEE"]
    heat = Figure(2200, 1235)
    heat.text(65, 48, "Reference ranks across query enrichment conditions", 32, bold=True)
    heat.text(65, 94, "* Original RRF top-10 miss. Teal cells mark top-10 retrieval; exact ranks above 100 are in the result tables.", 21, color="#54616b")
    top, cell_w, cell_h = 225, 74, 49
    for j, (method, label) in enumerate(zip(METHODS, LABELS)):
        left = 240 + j * 650
        heat.text(left + 4 * cell_w, 160, label, 25, bold=True, anchor="middle")
        for k, condition in enumerate(CONDITIONS):
            heat.text(left + (k + .5) * cell_w, top - 28, "Base" if condition == "Baseline" else condition, 20, anchor="middle")
        for i, rid in enumerate(ids):
            if j == 0:
                heat.text(left - 18, top + (i + .5) * cell_h, f"{rid}{'*' if rid in misses else ''}  {refs[rid]}", 20, anchor="end")
            for k, condition in enumerate(CONDITIONS):
                rank = ranks[rid, condition, method]
                bucket = 5 if rank is None or rank > 50 else 0 if rank == 1 else 1 if rank <= 5 else 2 if rank <= 10 else 3 if rank <= 20 else 4
                x, y = left + k * cell_w, top + i * cell_h
                heat.rect(x + 1, y + 1, cell_w - 2, cell_h - 2, palette[bucket], "#005A60" if rank and rank <= 10 else None)
                label_rank = "abs." if rank is None else str(rank) if rank <= 100 else ">100"
                heat.text(x + cell_w / 2, y + cell_h / 2, label_rank, 18, color="white" if rank and rank <= 5 else "#253440", anchor="middle")
    for j, (color, label) in enumerate(zip(palette, ["Rank 1", "Ranks 2–5", "Ranks 6–10", "Ranks 11–20", "Ranks 21–50", "Rank >50"])):
        x = 230 + j * 300
        heat.rect(x, 1020, 28, 28, color)
        heat.text(x + 40, 1034, label, 21)
    heat.text(65, 1108, "A: canonical names     B: KEGG compound IDs     C: original EC numbers", 22)
    heat.text(65, 1153, "The historical 256-token limit is fixed. AB and ABC truncate some inputs; Baseline, A, B, C, AC and BC do not truncate.", 20, color="#54616b")
    heat.text(65, 1195, "15 positive rows contain 13 distinct KEGG references. No-match reactions remain in the ranking files for qualitative review.", 20, color="#54616b")
    heat.save("reference_rank_heatmap")
    print("Created two editable SVG figures and deterministic render scenes")


if __name__ == "__main__":
    main()
