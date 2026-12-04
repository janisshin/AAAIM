"""Generate PNG and editable SVG summaries from the sealed evaluation."""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
COLORS = ["#245d75", "#bc774b", "#5c9a89", "#756a9c"]


def main(plot_libs):
    if plot_libs:
        sys.path.append(str(plot_libs))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold"})
    out = HERE / "figures"
    out.mkdir(exist_ok=True)

    def save(fig, name):
        for suffix in ("png", "svg"):
            path = out / f"{name}.{suffix}"
            fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
            if suffix == "svg":
                lines = path.read_text(encoding="utf-8").splitlines()
                path.write_text("\n".join(line.rstrip() for line in lines) + "\n",
                                encoding="utf-8", newline="\n")
        plt.close(fig)

    training = pd.read_csv(HERE / "training_metrics.csv")
    fig, ax = plt.subplots(figsize=(6.7, 3.5))
    for (arm, rows), c in zip(training.groupby("arm"), COLORS):
        ax.plot(rows.epoch, rows.mean_training_loss, "o-", label=arm, color=c)
    ax.set(title="Training objective by epoch", xlabel="Completed epoch", ylabel="Mean contrastive loss", xticks=[1, 2, 3])
    ax.legend()
    save(fig, "training_curves")

    selection = json.loads((HERE / "checkpoint_selection.json").read_text(encoding="utf-8"))["selection"]
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.4), layout="constrained")
    for arm, c in zip(("Q1", "Q2"), COLORS):
        epoch = pd.DataFrame(selection[arm]["epochs"])
        best = selection[arm]["selected"]["epoch"]
        for field, ax, title in (("cluster_macro", axes[0], "Cluster macro"),
                                 ("reaction_micro", axes[1], "Reaction micro")):
            y = epoch[field].mul(100)
            ax.plot(epoch.epoch, y, "o-", label=arm, color=c)
            ax.scatter([best], [y.iloc[best]], s=90, facecolors="none", edgecolors=c)
            ax.set(title=title, xlabel="Epoch", ylabel="P1 fused Recall@10 (%)", xticks=[0, 1, 2, 3])
    axes[0].legend()
    save(fig, "checkpoint_performance")

    selected = [selection[a]["selected"]["configuration"] for a in ("Q1", "Q2")]
    choices = ["Q1_epoch0", "Q2_epoch0", *selected, "Phase3B_Q0", "Phase3B_Q1", "Phase3B_Q2"]
    choices = list(dict.fromkeys(choices))
    metrics = pd.read_csv(HERE / "validation_metrics.csv")
    coarse = metrics.query("cohort == 'all' and aggregation == 'reaction_micro' and policy == 'P1'")
    pivot = coarse.pivot(index="configuration", columns="method", values="recall_at_10").reindex(choices)
    fig, ax = plt.subplots(figsize=(9.6, 4.1))
    pivot.mul(100).plot.bar(rot=23, color=COLORS, ax=ax)
    ax.set(title="Matched P1 retrieval across checkpoints and query representations",
           xlabel="", ylabel="Validation Recall@10 (%)", ylim=(0, 100))
    save(fig, "retrieval_metrics")

    pairs = pd.read_csv(HERE / "paired_comparisons.csv").query(
        "cohort == 'all' and policy == 'P1' and method == 'rrf'").drop_duplicates(["before", "after"])
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    labels = [r.before + " → " + r.after for r in pairs.itertuples()]
    ax.barh(labels, pairs.recovered, color=COLORS[0], label="Recovered")
    ax.barh(labels, -pairs.lost, color=COLORS[1], label="Lost")
    ax.axvline(0, color="#454c52", linewidth=.8)
    ax.set(title="Paired changes in P1 fused Top 10", xlabel="Validation reactions")
    ax.legend()
    save(fig, "paired_recoveries_losses")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plot-libs", type=Path)
    main(ap.parse_args().plot_libs)
