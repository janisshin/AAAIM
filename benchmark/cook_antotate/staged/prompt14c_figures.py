"""Render publication-safe plots from Prompt 14C aggregate metrics only."""

import json
import os
from pathlib import Path
import sys

from prompt14c_evaluate import FIGURES, KS, PRIVATE, REPO, RESULTS, require
from runner import file_sha


BLUE = "#326a94"
GREEN = "#278374"
GRAY = "#a9b3bc"
RUST = "#b3614e"


def figures():
    require(Path(sys.executable).resolve() == (REPO.parents[2] / "aaaim/Scripts/python.exe").resolve(),
            "Use primary aaaim Python")
    os.environ["MPLCONFIGDIR"] = str(PRIVATE / "matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
                         "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "svg.hashsalt": "cook-antotate-prompt14c", "savefig.facecolor": "white"})
    data = json.loads(RESULTS.read_text(encoding="utf-8"))["metrics"]
    n = data["populations"]["strict"]
    FIGURES.mkdir(exist_ok=True)
    saved = {}

    def save(fig, name):
        fig.savefig(FIGURES / (name + ".png"), dpi=320, bbox_inches="tight", metadata={"Software": "AAAIM Prompt 14C"})
        svg = FIGURES / (name + ".svg")
        fig.savefig(svg, bbox_inches="tight", metadata={"Date": None, "Creator": "AAAIM Prompt 14C"})
        # Matplotlib adds a trailing space on each continued SVG path line.
        svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().splitlines()) + b"\n")
        plt.close(fig)
        saved[name] = {ext: file_sha(FIGURES / (name + "." + ext)) for ext in ("png", "svg")}

    fig, (ax, tab) = plt.subplots(2, 1, figsize=(7.8, 5.2), gridspec_kw={"height_ratios": [4, 1]}, layout="constrained")
    series = [("bm25", "BM25 lexical", GRAY, "o", "-"),
              ("dense", "Fine-tuned dense", GREEN, "s", "-"),
              ("rrf", "RRF hybrid", BLUE, "D", "--")]
    table_rows = []
    for method, name, color, marker, style in series:
        scores = data["retrieval"][method]["recall"]
        ax.plot(KS, [scores[str(k)]["percent"] for k in KS], label=name, color=color, marker=marker,
                markerfacecolor="white", markersize=6, linewidth=2, linestyle=style)
        table_rows.append([name, *[f"{scores[str(k)]['numerator']}/{n}" for k in KS]])
    ax.set(xticks=KS, ylim=(45, 106), xlabel="Frozen retrieval depth k", ylabel="Recall@k (%)")
    ax.set_title(f"Reaction retrieval recall on strict references (n={n})", loc="left", weight="bold")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=.15)
    tab.axis("off")
    table = tab.table(cellText=table_rows, colLabels=["Method", "@1", "@3", "@5", "@10"],
                      colWidths=[.32, .17, .17, .17, .17], cellLoc="center", loc="center")
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e9edf0" if row == 0 else "#f5f7f8")
        if col == 0 and row > 0:
            cell.get_text().set_color(series[row-1][2] if row != 1 else "#536675")
    save(fig, "figure1_retrieval_recall")

    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    paired = data["paired"]
    choices = [paired["retrieval_only_accuracy"], paired["llm_accuracy"]]
    p = [item["percent"] for item in choices]
    errors = [[point - item["wilson_95_percent"][0] for point, item in zip(p, choices, strict=True)],
              [item["wilson_95_percent"][1] - point for point, item in zip(p, choices, strict=True)]]
    ax.bar(range(2), p, width=.52, color=[BLUE, GREEN], yerr=errors, capsize=5, error_kw={"ecolor": "#31404d"})
    for i, item in enumerate(choices):
        ax.text(i, 73, f"{item['numerator']}/{n}  ({item['percent']:.1f}%)", ha="center", color="white", weight="bold")
    ax.set(xticks=[0, 1], xticklabels=["RRF rank one", "RRF + Qwen selection"], ylim=(0, 110),
           ylabel="Exact-match accuracy (%)")
    ax.set_title(f"Frozen selection comparison on strict references (n={n})", loc="left", weight="bold")
    ax.set_axisbelow(True)
    ax.yaxis.grid(alpha=.15)
    fig.supxlabel(f"Paired difference +{paired['difference_percentage_points']:.2f} percentage points · descriptive 95% Wilson intervals",
                  fontsize=9)
    save(fig, "figure2_selection_accuracy")

    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    cells = paired["cells"]
    labels = ["Both\ncorrect", "Qwen only\ncorrect", "RRF rank one\nonly correct", "Neither\ncorrect"]
    bars = ax.bar(range(4), list(cells.values()), width=.6, color=[BLUE, GREEN, RUST, GRAY])
    ax.bar_label(bars, padding=3)
    ax.set(xticks=range(4), xticklabels=labels, ylabel=f"Paired reactions (n={n})", ylim=(0, max(cells.values())*1.15))
    ax.set_title("Paired changes after grounded Qwen selection", loc="left", weight="bold")
    ax.set_axisbelow(True)
    ax.yaxis.grid(alpha=.15)
    exact = paired["exact_mcnemar"]
    fig.supxlabel(f"{exact['llm_gains']} gains · {exact['llm_losses']} loss · exact two-sided McNemar p={exact['two_sided_p_value']:.3f}",
                  fontsize=9)
    save(fig, "figure3_paired_gains_losses")

    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    outcomes = data["failure_attribution"]
    labels = ["Correct final annotation", "Reference absent from RRF top ten", "Reference retrieved, wrong selection",
              "Reference retrieved, LLM abstained", "Reference retrieved, invalid response or execution failure"]
    bars = ax.barh(range(5), list(outcomes.values()), color=[GREEN, GRAY, RUST, GRAY, GRAY], height=.62)
    ax.bar_label(bars, labels=[f"{count}/{n}" for count in outcomes.values()], padding=4)
    ax.set(yticks=range(5), yticklabels=labels, xlim=(0, n+6), xlabel=f"Strict reference-evaluable reactions (n={n})")
    ax.invert_yaxis()
    ax.set_title("Reaction outcomes and preliminary failure attribution", loc="left", weight="bold")
    ax.set_axisbelow(True)
    ax.xaxis.grid(alpha=.15)
    save(fig, "figure4_outcome_attribution")

    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 5))
    ax.axis("off")
    counts = data["populations"]
    ax.set_title("Structural filtering and reference evaluation populations", loc="left", weight="bold")

    def box(x, y, label, count, color):
        ax.add_patch(FancyBboxPatch((x-1.82, y-.48), 3.64, .96, boxstyle="round,pad=0.04",
                                   facecolor=color, edgecolor="none"))
        ax.text(x, y+.12, label, ha="center", va="center", color="white", weight="bold", fontsize=10)
        ax.text(x, y-.17, count, ha="center", va="center", color="white", fontsize=9)

    for start, end in [((4.5, 3.72), (2.6, 2.98)), ((5.5, 3.72), (7.4, 2.98)),
                       ((6.9, 1.99), (4.8, 1.19)), ((7.6, 1.99), (8.0, 1.19))]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#697a86", "lw": 1.5})
    box(5, 4.22, "All model reactions", f"n={counts['total']}", "#536675")
    box(2.5, 2.48, "Structurally excluded sinks", f"{counts['structural']}/{counts['total']} · exchange_skipped", "#607583")
    box(7.5, 2.48, "Eligible transformations", f"{counts['eligible']}/{counts['total']} · {counts['eligible']}/{counts['eligible']} annotated", BLUE)
    box(4.1, .69, "Strict references", f"{counts['strict']}/{counts['eligible']} eligible · scored", GREEN)
    box(8, .69, "Unresolved references", f"{counts['unresolved']}/{counts['eligible']} eligible · coverage only", "#607583")
    save(fig, "figure5_population_flow")

    manifest = {"results_sha256": file_sha(RESULTS), "matplotlib": matplotlib.__version__, "figures": saved}
    (FIGURES / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    figures()
