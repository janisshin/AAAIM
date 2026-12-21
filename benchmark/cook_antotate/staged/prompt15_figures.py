"""Render aggregate-only supplementary plots for Prompt 15."""

import json
import os
from pathlib import Path
import sys

from prompt15_analysis import GROUPS, PRIVATE, REPO, RESULTS, STATUS, require
from runner import HERE, file_sha


FIGURES = HERE / "integrated_error_analysis_figures"
BLUE, GREEN, GRAY, RUST = "#326a94", "#278374", "#a9b3bc", "#b3614e"


def main():
    require(Path(sys.executable).resolve() == (REPO.parents[2] / "aaaim/Scripts/python.exe").resolve(), "Use primary aaaim Python")
    os.environ["MPLCONFIGDIR"] = str(PRIVATE / "matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "cook-antotate-prompt15"})
    data = json.loads(RESULTS.read_text(encoding="utf-8"))["analysis"]
    groups = data["by_availability"]
    FIGURES.mkdir(exist_ok=True)
    manifest = {}

    def save(fig, name):
        png, svg = FIGURES / f"{name}.png", FIGURES / f"{name}.svg"
        fig.savefig(png, dpi=320, bbox_inches="tight", metadata={"Software": "AAAIM Prompt 15"})
        fig.savefig(svg, bbox_inches="tight", metadata={"Date": None, "Creator": "AAAIM Prompt 15"})
        svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().splitlines()) + b"\n")
        plt.close(fig)
        manifest[name] = {"png": file_sha(png), "svg": file_sha(svg)}

    fig, ax = plt.subplots(figsize=(9.6, 4.9), layout="constrained")
    scores = (("bm25_top10", "BM25 top ten", GRAY), ("rrf_top10", "RRF top ten", BLUE),
              ("llm_final", "Qwen selection", GREEN))
    for i, (key, label, color) in enumerate(scores):
        values = [groups[g][key] for g in GROUPS]
        bars = ax.bar([j + (i-1)*.24 for j in range(4)], [r["percent"] for r in values], .23, label=label, color=color)
        ax.bar_label(bars, labels=[f"{r['numerator']}/{r['denominator']}" for r in values], fontsize=9, padding=3)
    ax.set(xticks=range(4), xticklabels=["No missing or observed\ndisagreement", "Missing only", "Disagreeing only", "Both"],
           ylim=(0, 115), ylabel="Strict-reference correctness or list hit (%)")
    ax.set_title("Retrieval and selection by upstream chemical evidence (49 scored reactions)", loc="left", weight="bold", pad=35)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3)
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    fig.supxlabel("Groups use distinct chemical species per reaction. Mapping-unevaluable annotations do not count as disagreements.", fontsize=9)
    save(fig, "supplement1_stratified_reaction_performance")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 5), layout="constrained")
    counts = data["participant_incidences"]
    tags = ("Chemical participants", "Catalyst pools")
    colors = (GREEN, RUST, GRAY, BLUE)
    states = ("Agrees with mapping", "Disagrees with mapping", "No activated annotation", "Activated, mapping unevaluable")
    offsets = [0, 0]
    for state, label, color in zip(STATUS, states, colors, strict=True):
        values = [counts[key].get(state, 0) for key in ("chemical", "catalyst")]
        bars = left.barh(range(2), values, left=offsets, color=color, label=label, height=.55)
        left.bar_label(bars, labels=[str(x) if x else "" for x in values], label_type="center",
                       color="#20303b" if color == GRAY else "white", fontsize=8)
        offsets = [a+b for a, b in zip(values, offsets, strict=True)]
    left.set(yticks=range(2), yticklabels=[f"{label}\n(n={n})" for label, n in zip(tags, offsets, strict=True)],
             xlabel="Participant incidences across 57 eligible reactions")
    left.invert_yaxis()
    left.legend(frameon=False, loc="lower right", fontsize=8)
    left.set_title("Species evidence by participant role", loc="left", fontsize=11)

    quartets = [groups[g] for g in GROUPS]
    bars = right.barh(range(4), [g["strict"] for g in quartets], color=BLUE, height=.58, label="Strict references")
    right.barh(range(4), [g["llm_final"]["numerator"] for g in quartets], color=GREEN,
               height=.29, label="Correct final selection")
    right.bar_label(bars, labels=[f"{g['llm_final']['numerator']}/{g['strict']}" for g in quartets], padding=4)
    right.set(yticks=range(4), yticklabels=["No missing or observed\ndisagreement", "Missing only", "Disagreeing only", "Both"],
              xlabel="Strict-reference reactions (n=49)", xlim=(0, 27))
    right.invert_yaxis()
    right.legend(frameon=False, loc="lower right", fontsize=8)
    right.set_title("Observed downstream outcomes", loc="left", fontsize=11)
    fig.supxlabel("Participant counts include repeated species across reactions. The downstream panel scores strict references only.", fontsize=9)
    save(fig, "supplement2_species_to_reaction_evidence")
    (FIGURES / "manifest.json").write_text(json.dumps({"results_sha256": file_sha(RESULTS),
        "matplotlib": matplotlib.__version__, "figures": manifest}, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
